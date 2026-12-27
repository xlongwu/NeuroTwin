# coding=utf-8
"""Q2 analyses: three-level individual fingerprints, population-mean replacement,
trait-state variance decomposition and individual time-scale hierarchy.

New forward passes are restricted to a deterministic evenly-spaced subset per
weight x cohort cell and are executed with frozen V8 weights, fixed test splits
and ``仅共享人口学`` conditioning.  All read-outs are model-internal mechanisms.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from contextlib import contextmanager
from pathlib import Path
import json
import math
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.interpretability import load_npz
from analysis.interpretability_common import (
    ARCHIVE,
    DEMO,
    NETWORKS,
    OUT,
    ROLES,
    SAMPLE_SEED,
    configure_threads,
    ensure_dirs,
    find_archive_cell,
    get_model_and_stats,
    load_archive_batches,
    load_ensemble_arrays,
    load_feature_arrays,
    validate_archive_identity,
    write_csv,
    write_json,
    collect_subject_batches,
)
from analysis.pathology_dynamics import anchor_cube, fc_edges, fingerprint, icc_absolute
from models.common import prefix_layernorm, prefix_linear, prepare_sc_matrix
from models.graph_prior import symmetric_sinkhorn

PROTOCOL = {
    '方案': 'V8机制与可解释性分析1217-Q2',
    'Q2.1三层指纹': '空间耦合FC/均值FC/系综FC/预测协方差；低秩协方差列空间L_h投影算子；复振子参数(freq_z_hz, rho_z)与谱摘要',
    '子空间指纹': '每锚点每时距取L_h[116,8]左奇异向量张成投影P=U U^T，锚点内对32时距平均；前4与后4锚点拆分双向Top-1与投影算子相似度I_diff',
    '群体均值替换': '固定同一8锚点test批次，分别以队列均值替换个体ΔA、条件编码c或L_h，其余输入保持个体不变；重采样种子固定20261010',
    'Q2.2方差分解': '平衡8锚点单向随机效应：trait=σ_between²/(σ_between²+σ_within²)；同时计算ICC(2,1)',
    '时间尺度层级': '真实96TR、均值预测延拓、S=24系综延拓的lag-1/ACW-0/ACW-50按7网络汇总；感官SMN/VN vs 联合DMN/FN',
    '抽样': '新建子空间与反事实单元：每权重×队列固定均匀抽取48名test被试（8锚点/人）',
    '边界': '同次扫描8锚点窗口而非跨天重测；所有指纹与替换均为冻结模型内动力学证据',
}


def _split_halves(anchor_values: np.ndarray, subjects_anchor: np.ndarray,
                  selected_subjects: list[str]) -> Dict[str, np.ndarray]:
    out = {}
    for subject in selected_subjects:
        mask = subjects_anchor.astype(str) == str(subject)
        cube = anchor_values[mask]
        if cube.shape[0] != 8:
            raise ValueError(f'{subject} 锚点数不完整：{cube.shape}')
        out[subject] = cube
    return out


def _fingerprint_from_cube(cube: np.ndarray) -> dict:
    """Split-half and first-anchor-vs-rest fingerprint statistics."""
    result = {}
    if cube.ndim == 3:
        feature_cube = cube
    else:
        feature_cube = cube[..., None]
    result.update({f'前四对后四_{k}': v for k, v in fingerprint(feature_cube).items()})
    pairs = []
    for q in range(1, 8):
        pair = np.stack([feature_cube[:, 0]] * 4 + [feature_cube[:, q]] * 4, axis=1)
        pairs.append(fingerprint(pair))
    result.update({f'首锚点对其余七_{k}': float(np.mean([p[k] for p in pairs]))
                   for k in pairs[0]})
    return result


def _subspace_retrieval(p_a: np.ndarray, p_b: np.ndarray) -> dict:
    """Top-1 retrieval and projection-operator similarity between split halves."""
    a = p_a.reshape(len(p_a), -1).astype(np.float64)
    b = p_b.reshape(len(p_b), -1).astype(np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    similarity = a @ b.T
    def acc(s):
        tied = np.isclose(s, s.max(1, keepdims=True), atol=1e-10, rtol=0)
        return float((tied.diagonal() / tied.sum(1)).mean())
    accuracy = (acc(similarity) + acc(similarity.T)) / 2
    off = ~np.eye(len(a), dtype=bool)
    self_sim = float(np.diag(similarity).mean())
    other_sim = float(similarity[off].mean())
    return {'识别率': accuracy, '混淆率': 1 - accuracy, '随机机会': 1 / len(a),
            '自相似度': self_sim, '他人相似度': other_sim, 'I_diff': self_sim - other_sim,
            '被试数': len(a)}


def _fingerprint_halves(halves_a: np.ndarray, halves_b: np.ndarray) -> dict:
    a = np.asarray(halves_a, dtype=np.float64).copy()
    b = np.asarray(halves_b, dtype=np.float64).copy()
    a -= a.mean(0, keepdims=True)
    b -= b.mean(0, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    similarity = a @ b.T
    def acc(s):
        tied = np.isclose(s, s.max(1, keepdims=True), atol=1e-10, rtol=0)
        return float((tied.diagonal() / tied.sum(1)).mean())
    accuracy = (acc(similarity) + acc(similarity.T)) / 2
    off = ~np.eye(len(a), dtype=bool)
    self_sim = float(np.diag(similarity).mean())
    other_sim = float(similarity[off].mean())
    return {'识别率': accuracy, '混淆率': 1 - accuracy, '随机机会': 1 / len(a),
            '自相似度': self_sim, '他人相似度': other_sim,
            'I_diff': self_sim - other_sim, '被试数': len(a)}


def _delta_a_tensor(model, x: torch.Tensor) -> torch.Tensor:
    normalized, _ = model.rev_norm(x, 'norm')
    x_grid = normalized[:, :, 0, :]
    sc = model.sc_prior
    z = prefix_layernorm(sc.node_norm, x_grid)
    dp = prefix_linear(sc.dp, z)
    dq = prefix_linear(sc.dq, z)
    da = torch.matmul(dp, dq.transpose(-1, -2)) / math.sqrt(max(1, sc.delta_rank))
    da = 0.5 * (da + da.transpose(-1, -2))
    return torch.nn.functional.softplus(sc.delta_scale) * da


@contextmanager
def _patched_delta_a(model, group_da: torch.Tensor):
    sc = model.sc_prior
    def forward(h, sc_matrix, adj_norm=None):
        nodes = h.mean(dim=2)
        z = prefix_layernorm(sc.node_norm, nodes)
        a_func = sc._functional_graph(nodes, normed=z)
        lam = sc._mix_lambda(nodes)
        if adj_norm is None:
            _, adj_norm = prepare_sc_matrix(sc_matrix, h)
        a = lam * adj_norm.to(dtype=h.dtype) + (1.0 - lam) * a_func
        a = (a + group_da.to(device=h.device, dtype=h.dtype)).clamp_min(0.0)
        eye = sc._eye if sc._eye.dtype == a.dtype else sc._eye.to(dtype=a.dtype)
        if h.shape[1] != sc.features:
            eye = torch.eye(h.shape[1], device=a.device, dtype=a.dtype).unsqueeze(0)
        a = symmetric_sinkhorn(
            a + sc.self_loop_eps * eye, iters=sc.sinkhorn_iters, eps=sc.eps)
        return {'A_eff': a, 'A_func': a_func, 'mode': sc.mode, 'lambda': lam}
    original = sc.forward
    sc.forward = forward
    try:
        yield
    finally:
        sc.forward = original


@contextmanager
def _patched_condition(model, group_cond: torch.Tensor):
    original = model._prepare_condition
    def prepare(condition, condition_epoch=None):
        return group_cond
    model._prepare_condition = prepare
    try:
        yield
    finally:
        model._prepare_condition = original


@contextmanager
def _patched_L(model, group_L: torch.Tensor):
    cov = model.cov_head
    original = cov.forward
    def forward(*args, **kwargs):
        out = original(*args, **kwargs)
        replaced = dict(out)
        replaced['L'] = group_L.to(device=out['L'].device, dtype=out['L'].dtype)
        replaced['L'] = replaced['L'].unsqueeze(0).expand_as(out['L']).clone()
        return replaced
    cov.forward = forward
    try:
        yield
    finally:
        cov.forward = original


def _fingerprints(pred: torch.Tensor, aux: dict) -> dict:
    mu = pred.detach().float().cpu()
    samples = aux['samples'].detach().float().cpu()
    b, s, f, h = samples.shape
    mean_fc = fc_edges(mu.numpy())
    ens_fc = fc_edges(samples.numpy().reshape(b * s, f, h)).reshape(b, s, -1).mean(1)
    L = aux['L'].detach().float().cpu()
    sigma = aux['sigma'].detach().float().cpu()
    cov = torch.matmul(L, L.transpose(-1, -2)) + torch.diag_embed(sigma.square())
    cov = cov.mean(dim=1)
    i, j = torch.triu_indices(f, f, 1)
    cov_edges = cov[:, i, j].numpy()
    mean_traj = mu.mean(dim=0).numpy()  # subject-mean [F, H]
    return {
        '均值预测FC': mean_fc,
        '系综平均FC': ens_fc,
        '预测协方差': cov_edges,
        '均值轨迹': mean_traj,
    }


def _split_fingerprint_features(features: np.ndarray) -> np.ndarray:
    return np.stack([features[:4].mean(0), features[4:].mean(0)], axis=0)


def _baseline_worker(task: dict) -> dict:
    configure_threads(task.get('threads', 4))
    source = task['source']
    data_root = Path(task['data_root'])
    model, _ = get_model_and_stats(source, data_root, device='cpu')
    x = task['x'].float()
    cond = {k: v.float() if v.dtype.is_floating_point else v for k, v in task['cond'].items()}
    with torch.inference_mode():
        pred, aux = model(x, condition=cond, num_samples=24, sample_seed=SAMPLE_SEED)
    fp = _fingerprints(pred, aux)
    L = aux['L'].detach().float().cpu()
    # Subspace projection per anchor: mean over 32 horizons of U_h U_h^T.
    projection = []
    for a in range(x.shape[0]):
        U, _, _ = torch.linalg.svd(L[a].float(), full_matrices=False)
        projection.append((U @ U.transpose(-1, -2)).mean(0))
    projection = torch.stack(projection)  # [8, F, F]
    P_A = projection[:4].mean(0).numpy().astype(np.float32)
    P_B = projection[4:].mean(0).numpy().astype(np.float32)
    P_full = projection.mean(0).numpy().astype(np.float32)
    osc = torch.cat([
        aux['freq_z_hz'].detach().float().cpu(),
        aux['rho_z'].detach().float().cpu(),
    ], -1).numpy().astype(np.float32)  # [8, 16]
    delta_a = _delta_a_tensor(model, x).detach().float().cpu()
    L_mean = L.mean(0).numpy().astype(np.float32)  # [H, F, r]
    cond_prepared = model._prepare_condition(cond).detach().float().cpu()
    save_path = Path(task['out_path'])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        'P_A': P_A, 'P_B': P_B, 'P_full': P_full, 'osc_fp': osc,
        'mean_fc_half': _split_fingerprint_features(fp['均值预测FC']).astype(np.float32),
        'ens_fc_half': _split_fingerprint_features(fp['系综平均FC']).astype(np.float32),
        'cov_half': _split_fingerprint_features(fp['预测协方差']).astype(np.float32),
        'mu_mean': fp['均值轨迹'].astype(np.float32),
    }
    temporary = save_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(save_path)
    return {
        'subject': task['subject'],
        'delta_a_mean': delta_a.mean(0).numpy().astype(np.float32),
        'L_mean': L_mean,
        'cond_mean': cond_prepared.mean(0).numpy().astype(np.float32),
    }


def _counterfactual_worker(task: dict) -> str:
    configure_threads(task.get('threads', 4))
    source = task['source']
    data_root = Path(task['data_root'])
    model, _ = get_model_and_stats(source, data_root, device='cpu')
    x = task['x'].float()
    cond = {k: v.float() if v.dtype.is_floating_point else v for k, v in task['cond'].items()}
    group = task['group']
    group_da = torch.from_numpy(group['delta_a']).float()
    group_L = torch.from_numpy(group['L']).float()
    group_cond = torch.from_numpy(group['cond']).float().unsqueeze(0).repeat(x.shape[0], 1)
    results = {}
    for condition, key in (('替换DeltaA', 'deltaA'), ('替换条件c', 'cond'), ('替换L', 'L')):
        started = time.monotonic()
        if condition == '替换DeltaA':
            context = _patched_delta_a(model, group_da)
        elif condition == '替换条件c':
            context = _patched_condition(model, group_cond)
        else:
            context = _patched_L(model, group_L)
        with torch.inference_mode(), context:
            pred, aux = model(x, condition=cond, num_samples=24, sample_seed=SAMPLE_SEED)
        fp = _fingerprints(pred, aux)
        results[key] = {
            'mean_fc_half': _split_fingerprint_features(fp['均值预测FC']).astype(np.float32),
            'ens_fc_half': _split_fingerprint_features(fp['系综平均FC']).astype(np.float32),
            'cov_half': _split_fingerprint_features(fp['预测协方差']).astype(np.float32),
            'mu_mean': fp['均值轨迹'].astype(np.float32),
        }
    save_path = Path(task['out_path'])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for condition, values in results.items():
        for key, value in values.items():
            payload[f'{condition}__{key}'] = value
    temporary = save_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **payload)
    temporary.replace(save_path)
    return str(save_path)


def compute_subspace_and_counterfactual(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/子空间与替换'
    root.mkdir(parents=True, exist_ok=True)
    write_json(out / '说明/Q2.1_子空间与反事实协议.json', {
        **PROTOCOL, '每单元被试数': ns.subjects, '每被试锚点数': 8,
        '重采样种子': SAMPLE_SEED,
    })
    for source in ROLES:
        for target in ROLES:
            cell = root / f'{source}_{target}'
            baseline_dir = cell / '基线'
            cf_dir = cell / '反事实'
            baseline_dir.mkdir(parents=True, exist_ok=True)
            cf_dir.mkdir(parents=True, exist_ok=True)
            batches, meta = collect_subject_batches(
                source, target, Path(ns.data_root), max_subjects=ns.subjects, spread=True)
            write_json(cell / '抽样协议.json', meta)
            # Stage A baseline.
            tasks = []
            for batch in batches:
                path = baseline_dir / f'{batch["subject"]}.npz'
                if path.exists():
                    continue
                tasks.append({
                    'source': source, 'target': target, 'data_root': str(ns.data_root),
                    'subject': batch['subject'], 'x': batch['x'], 'cond': batch['cond'],
                    'threads': ns.threads_per_worker, 'out_path': str(path),
                })
            group_sums = {'delta_a': None, 'L': None, 'cond': None}
            n_done = 0
            if tasks:
                with ProcessPoolExecutor(
                    max_workers=min(ns.workers, len(tasks)),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=configure_threads, initargs=(ns.threads_per_worker,),
                ) as pool:
                    for summary in pool.map(_baseline_worker, tasks):
                        for key, value in (
                            ('delta_a', summary['delta_a_mean'].astype(np.float64)),
                            ('L', summary['L_mean'].astype(np.float64)),
                            ('cond', summary['cond_mean'].astype(np.float64)),
                        ):
                            group_sums[key] = value if group_sums[key] is None else group_sums[key] + value
                        n_done += 1
            # If resumed, recompute group sums from existing baseline files if needed.
            if group_sums['delta_a'] is None:
                raise RuntimeError('基线反事实缓存已存在但缺少组均值；请清空该单元后重算')
            # If some baseline files were loaded from previous run, add them too.
            if len(tasks) < len(batches):
                for batch in batches:
                    path = baseline_dir / f'{batch["subject"]}.npz'
                    # Group statistics are not stored in baseline cache; derive only
                    # when a fresh run produced all summaries.  Require complete run.
                    if path.exists() and all(t['subject'] != batch['subject'] for t in tasks):
                        raise RuntimeError('检测到部分基线缓存与未完成组均值，不能混合复算')
            n_total = len(meta['选中被试ID'])
            group = {
                'delta_a': (group_sums['delta_a'] / n_done).astype(np.float32),
                'L': (group_sums['L'] / n_done).astype(np.float32),
                'cond': (group_sums['cond'] / n_done).astype(np.float32),
            }
            np.savez_compressed(cell / '群体均值.npz', **group)
            write_json(cell / '群体均值协议.json', {
                '被试数': n_done, '来源权重': source, '目标队列': target,
                '条件口径': DEMO,
            })
            # Stage B counterfactual.
            cf_tasks = []
            for batch in batches:
                path = cf_dir / f'{batch["subject"]}.npz'
                if path.exists():
                    continue
                cf_tasks.append({
                    'source': source, 'target': target, 'data_root': str(ns.data_root),
                    'subject': batch['subject'], 'x': batch['x'], 'cond': batch['cond'],
                    'group': group, 'threads': ns.threads_per_worker,
                    'out_path': str(path),
                })
            if cf_tasks:
                with ProcessPoolExecutor(
                    max_workers=min(ns.workers, len(cf_tasks)),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=configure_threads, initargs=(ns.threads_per_worker,),
                ) as pool:
                    done = 0
                    for path in pool.map(_counterfactual_worker, cf_tasks):
                        done += 1
                        if done % 16 == 0 or done == len(cf_tasks):
                            print(f'[Q2.1 反事实 {source}->{target}] {done}/{len(cf_tasks)}', flush=True)


def summarize_fingerprints(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    rows = []
    cf_rows = []
    # 1) Spatial coupling fingerprints from full cached ensemble runs.
    full_cache = {}
    for source in ROLES:
        for target in ROLES:
            keys = ['subjects', '指纹_真实历史FC', '指纹_均值预测FC',
                    '指纹_系综平均FC', '指纹_预测协方差']
            data, _ = load_ensemble_arrays(source, target, data_root, keys)
            anchor_subjects = data['subjects'].astype(str)
            for label in ('真实历史FC', '均值预测FC', '系综平均FC', '预测协方差'):
                cube = anchor_cube(anchor_subjects, data[f'指纹_{label}'])[1]
                stats = _fingerprint_from_cube(cube)
                for scope, prefix in (
                    ('前四对后四锚点均值', '前四对后四'),
                    ('首锚点对其余七锚点_双向均值', '首锚点对其余七'),
                ):
                    rows.append({
                        '来源权重': source, '目标队列': target,
                        '层级': '空间耦合指纹', '表征': label, '样本口径': '全部test被试',
                        '检索口径': scope,
                        '识别率': stats[f'{prefix}_识别率'],
                        'I_diff': stats[f'{prefix}_I_diff'],
                        '自相似度': stats[f'{prefix}_自相似度'],
                        '他人相似度': stats[f'{prefix}_他人相似度'],
                        '被试数': len(np.unique(anchor_subjects)),
                    })
            full_cache[(source, target)] = (anchor_subjects, data)

    # 2) Subspace, per-mode oscillator and counterfactual fingerprints on subset.
    root = out / '中间产物/子空间与替换'
    for source in ROLES:
        for target in ROLES:
            cell = root / f'{source}_{target}'
            baseline_files = sorted((cell / '基线').glob('*.npz'))
            cf_files = sorted((cell / '反事实').glob('*.npz'))
            if not baseline_files or not cf_files:
                raise FileNotFoundError(f'Q2.1 子集缓存缺失：{cell}')
            subjects = [p.stem for p in baseline_files]
            P_A, P_B, P_full, osc_fp = [], [], [], []
            base_fp = {k: [] for k in ('均值预测FC', '系综平均FC', '预测协方差')}
            base_traj = []
            for path in baseline_files:
                d = load_npz(path)
                P_A.append(d['P_A']); P_B.append(d['P_B']); P_full.append(d['P_full'])
                osc_fp.append(d['osc_fp'])
                base_fp['均值预测FC'].append(d['mean_fc_half'])
                base_fp['系综平均FC'].append(d['ens_fc_half'])
                base_fp['预测协方差'].append(d['cov_half'])
                base_traj.append(d['mu_mean'])
            P_A = np.stack(P_A); P_B = np.stack(P_B); P_full = np.stack(P_full)
            osc_cube = np.stack(osc_fp)  # [n, 8, 16]
            sub_stats = _subspace_retrieval(P_A, P_B)
            rows.append({
                '来源权重': source, '目标队列': target,
                '层级': '协方差子空间指纹', '表征': 'L_h投影子空间',
                '样本口径': '固定均匀子集', '检索口径': '前四对后四锚点均值',
                '识别率': sub_stats['识别率'], 'I_diff': sub_stats['I_diff'],
                '自相似度': sub_stats['自相似度'], '他人相似度': sub_stats['他人相似度'],
                '被试数': len(subjects),
            })
            osc_cube_half = osc_cube.reshape(len(subjects), 8, 16)
            osc_stats = fingerprint(osc_cube_half)
            rows.append({
                '来源权重': source, '目标队列': target,
                '层级': '时频振子指纹', '表征': '复振子逐模态freq+rho',
                '样本口径': '固定均匀子集', '检索口径': '前四对后四锚点均值',
                '识别率': osc_stats['识别率'], 'I_diff': osc_stats['I_diff'],
                '自相似度': osc_stats['自相似度'], '他人相似度': osc_stats['他人相似度'],
                '被试数': len(subjects),
            })
            # Same-subset FC reference for fair comparison.
            anchor_subjects, full = full_cache[(source, target)]
            selected = set(subjects)
            for label in ('真实历史FC', '均值预测FC', '系综平均FC', '预测协方差'):
                keep = np.asarray([s in selected for s in anchor_subjects])
                cube = anchor_cube(anchor_subjects[keep], full[f'指纹_{label}'][keep])[1]
                fp = fingerprint(cube)
                rows.append({
                    '来源权重': source, '目标队列': target,
                    '层级': '子集空间参考', '表征': label, '样本口径': '固定均匀子集',
                    '检索口径': '前四对后四锚点均值',
                    '识别率': fp['识别率'], 'I_diff': fp['I_diff'],
                    '自相似度': fp['自相似度'], '他人相似度': fp['他人相似度'],
                    '被试数': fp['被试数'],
                })
            # Counterfactual file alignment.
            by_subject = {p.stem: load_npz(p) for p in cf_files}
            conditions = (('替换DeltaA', 'deltaA'), ('替换条件c', 'cond'), ('替换L', 'L'))
            base_halves = {
                '均值预测FC': np.stack(base_fp['均值预测FC']),
                '系综平均FC': np.stack(base_fp['系综平均FC']),
                '预测协方差': np.stack(base_fp['预测协方差']),
            }
            metrics = {'均值预测FC': 'mean_fc_half', '系综平均FC': 'ens_fc_half',
                       '预测协方差': 'cov_half'}
            base_traj = np.stack(base_traj)
            def traj_diversity(traj):
                n = len(traj)
                out_vals = []
                for i in range(n):
                    diff = traj[i + 1:] - traj[i]
                    if len(diff):
                        out_vals.append(np.sqrt(np.mean(diff * diff, axis=(1, 2))).mean())
                return float(np.mean(out_vals)) if out_vals else np.nan
            base_div = traj_diversity(base_traj)
            for condition, condition_key in conditions:
                cond_payload = []
                for subject in subjects:
                    d = by_subject[subject]
                    cond_payload.append(d)
                for metric_label, key in metrics.items():
                    base_stat = _fingerprint_halves(
                        base_halves[metric_label][:, 0], base_halves[metric_label][:, 1])
                    replaced_halves = np.stack([d[f'{condition_key}__{key}'] for d in cond_payload])
                    rep_stat = _fingerprint_halves(replaced_halves[:, 0], replaced_halves[:, 1])
                    collapse = ((base_stat['I_diff'] - rep_stat['I_diff']) / base_stat['I_diff']
                                if abs(base_stat['I_diff']) > 1e-12 else np.nan)
                    cf_rows.append({
                        '来源权重': source, '目标队列': target, '替换对象': condition,
                        '指纹表征': metric_label,
                        '基线I_diff': base_stat['I_diff'], '替换I_diff': rep_stat['I_diff'],
                        'I_diff塌缩比例': collapse,
                        '基线识别率': base_stat['识别率'], '替换识别率': rep_stat['识别率'],
                        '被试数': len(subjects),
                    })
                cond_traj = np.stack([d[f'{condition_key}__mu_mean'] for d in cond_payload])
                cond_div = traj_diversity(cond_traj)
                cf_rows.append({
                    '来源权重': source, '目标队列': target, '替换对象': condition,
                    '指纹表征': '均值轨迹',
                    '基线I_diff': np.nan, '替换I_diff': np.nan,
                    'I_diff塌缩比例': (1.0 - cond_div / base_div if base_div > 1e-12 else np.nan),
                    '基线识别率': np.nan, '替换识别率': np.nan,
                    '被试数': len(subjects),
                })
            print(f'[Q2.1 汇总 {source}->{target}] {len(subjects)} 被试', flush=True)
    write_csv(out / '表格/Q2_三层级个体指纹.csv', rows)
    write_csv(out / '表格/Q2_群体均值替换反事实.csv', cf_rows)


def _variance_decomposition(cube: np.ndarray) -> dict:
    x = np.asarray(cube, dtype=np.float64)
    valid = np.isfinite(x).all(axis=1)
    x = x[valid]
    n, k = x.shape
    if n < 3 or k < 2:
        return {'n': n, 'k': k, 'trait_var': np.nan, 'state_var': np.nan,
                'trait_share': np.nan, 'ICC': np.nan}
    grand = x.mean()
    row_mean = x.mean(1)
    ss_between = k * np.square(row_mean - grand).sum()
    ss_within = np.square(x - row_mean[:, None]).sum()
    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (n * (k - 1))
    trait_var = max((ms_between - ms_within) / k, 0.0)
    state_var = ms_within
    trait_share = trait_var / (trait_var + state_var) if (trait_var + state_var) > 1e-15 else np.nan
    icc = float(icc_absolute(x[:, :, None])[0])
    return {'n': n, 'k': k, 'trait_var': trait_var, 'state_var': state_var,
            'trait_share': trait_share, 'ICC': icc}


def summarize_trait_state(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    rows = []
    hierarchy_rows = []
    hierarchy_summary = []
    hierarchy_rank = {name: i for i, name in enumerate(
        ('SMN', 'VN', 'DAN', 'SN', 'LN', 'FN', 'DMN'))}
    sensory = ('SMN', 'VN')
    association = ('DMN', 'FN')
    for source in ROLES:
        for target in ROLES:
            marker_keys = [
                '锚点_标记_短程MAE', '锚点_标记_PSD形状偏离', '锚点_标记_NLL',
                '锚点_标记_FC偏离', '锚点_标记_局灶方差', '锚点_标记_结构化方差',
                '锚点_标记_SVR', '锚点_标记_振子主频Hz均值', '锚点_标记_振子阻尼均值',
                '锚点_标记_Slow5占比', '锚点_标记_Slow4占比',
                '锚点_标记_相位reliability', '锚点_标记_oscillation_gate',
                '锚点_标记_动态残差绝对z', '锚点_标记_协方差有效秩',
            ]
            feature, _ = load_feature_arrays(
                source, target, data_root,
                ['anchor_subjects', *marker_keys])
            anchor_subjects = feature['anchor_subjects'].astype(str)
            for key in marker_keys:
                name = key.removeprefix('锚点_标记_')
                values = feature[key].astype(np.float64)
                if values.ndim == 1:
                    values = values[:, None]
                if values.shape[1] > 1:
                    values = np.nanmean(values, axis=1)
                else:
                    values = values[:, 0]
                cube = anchor_cube(anchor_subjects, values)[1]
                stat = _variance_decomposition(cube)
                rows.append({
                    '来源权重': source, '目标队列': target, '机制变量': name,
                    '机制族': ('瞬时残差' if name in ('短程MAE', 'PSD形状偏离', '动态残差绝对z')
                              else '均值轨迹' if name in ('NLL', 'FC偏离')
                              else '不确定性几何' if name in ('局灶方差', '结构化方差', 'SVR', '协方差有效秩')
                              else '振荡与时频'),
                    'n': stat['n'], '锚点数': stat['k'],
                    'trait_share': stat['trait_share'], 'state_share': 1 - stat['trait_share']
                    if np.isfinite(stat['trait_share']) else np.nan,
                    'ICC': stat['ICC'], '通过ICC门槛': bool(np.isfinite(stat['ICC']) and stat['ICC'] >= .5),
                })
            # Extension ACW/INT from ensemble cache.
            ext_keys = []
            for ext in ('真实延拓', '均值延拓', '系综延拓'):
                for metric in ('lag1', 'ACW0', 'ACW50'):
                    ext_keys.append(f'{ext}_{metric}')
            ens, _ = load_ensemble_arrays(
                source, target, data_root, ['subjects', *ext_keys])
            anchor_subjects_ens = ens['subjects'].astype(str)
            atlas = __import__('analysis.interpretability_common', fromlist=['load_atlas']).load_atlas(data_root)
            networks = atlas['对应网络'].astype(str).to_numpy()
            for ext in ('真实延拓', '均值延拓', '系综延拓'):
                for metric in ('lag1', 'ACW0', 'ACW50'):
                    arr = ens[f'{ext}_{metric}'].astype(np.float64)
                    for network in ('全脑', *NETWORKS):
                        sel = np.ones(len(networks), bool) if network == '全脑' else networks == network
                        values = np.nanmean(np.where(np.isfinite(arr[:, sel]), arr[:, sel], np.nan), axis=1)
                        cube = anchor_cube(anchor_subjects_ens, values)[1]
                        stat = _variance_decomposition(cube)
                        hierarchy_rows.append({
                            '来源权重': source, '目标队列': target, '延拓口径': ext,
                            '指标': metric, '网络': network,
                            'n': stat['n'], '均值': float(np.nanmean(cube)),
                            'trait_share': stat['trait_share'], 'ICC': stat['ICC'],
                        })
            # Hierarchy summary.
            network_means = {}
            for ext in ('真实延拓', '均值延拓', '系综延拓'):
                for metric in ('lag1', 'ACW0', 'ACW50'):
                    arr = ens[f'{ext}_{metric}'].astype(np.float64)
                    profile = []
                    iccs = []
                    contrasts = []
                    for network in NETWORKS:
                        sel = networks == network
                        values = np.nanmean(np.where(np.isfinite(arr[:, sel]), arr[:, sel], np.nan), axis=1)
                        subj, cube = anchor_cube(anchor_subjects_ens, values)
                        profile.append(float(np.nanmean(cube)))
                        iccs.append(float(icc_absolute(cube[:, :, None])[0]))
                        network_means[(ext, metric, network)] = cube.mean(1)
                    # hierarchy rank correlation across 7 network means
                    rho = float(stats.spearmanr(
                        [hierarchy_rank[n] for n in NETWORKS], profile).statistic)
                    for j, network in enumerate(NETWORKS):
                        if network in sensory:
                            contrasts.append(('sensory', profile[j]))
                    contrast_values = {}
                    # subject-level contrast using aligned subject order
                    # cube subject order is sorted unique anchor subjects; use same order
                    subj_order = anchor_cube(anchor_subjects_ens, np.zeros((len(anchor_subjects_ens), 1)))[0]
                    sens_idx = [NETWORKS.index(n) for n in sensory]
                    assoc_idx = [NETWORKS.index(n) for n in association]
                    # recompute subject means matrices
                    cube_mat = []
                    for network in NETWORKS:
                        sel = networks == network
                        values = np.nanmean(np.where(np.isfinite(arr[:, sel]), arr[:, sel], np.nan), axis=1)
                        cube_mat.append(anchor_cube(anchor_subjects_ens, values)[1].mean(1))
                    cube_mat = np.stack(cube_mat, axis=1)  # [n_subject, 7]
                    sens = np.nanmean(cube_mat[:, sens_idx], axis=1)
                    assoc = np.nanmean(cube_mat[:, assoc_idx], axis=1)
                    contrast = assoc - sens
                    hierarchy_summary.append({
                        '来源权重': source, '目标队列': target, '延拓口径': ext,
                        '指标': metric, '层级秩相关rho': rho,
                        '感官SMN_VN均值': float(np.nanmean(sens)),
                        '联合DMN_FN均值': float(np.nanmean(assoc)),
                        '联合减感官': float(np.nanmean(contrast)),
                        '量表层级被试间标准差': float(np.nanstd(contrast, ddof=1)),
                        '网络ICC中位数': float(np.nanmedian(iccs)),
                        '通过ICC网络数': int(np.sum(np.asarray(iccs) >= .5)),
                        '被试数': int(len(subj_order)),
                    })
            # Cross-leg comparison with real extension (network profile correlation).
            for ext in ('均值延拓', '系综延拓'):
                for metric in ('lag1', 'ACW0', 'ACW50'):
                    real_profile = np.array([np.nanmean(network_means[('真实延拓', metric, n)])
                                             for n in NETWORKS])
                    pred_profile = np.array([np.nanmean(network_means[(ext, metric, n)])
                                             for n in NETWORKS])
                    # subject-level profile PCC where subject order aligned
                    subj_real = np.stack([network_means[('真实延拓', metric, n)] for n in NETWORKS], 1)
                    subj_pred = np.stack([network_means[(ext, metric, n)] for n in NETWORKS], 1)
                    pcc = []
                    for i in range(len(subj_real)):
                        ok = np.isfinite(subj_real[i]) & np.isfinite(subj_pred[i])
                        if ok.sum() >= 4 and subj_real[i, ok].std() > 1e-12 and subj_pred[i, ok].std() > 1e-12:
                            pcc.append(np.corrcoef(subj_real[i, ok], subj_pred[i, ok])[0, 1])
                    hierarchy_summary.append({
                        '来源权重': source, '目标队列': target, '延拓口径': ext,
                        '指标': metric, '层级秩相关rho': np.nan,
                        '感官SMN_VN均值': np.nan, '联合DMN_FN均值': np.nan,
                        '联合减感官': np.nan, '量表层级被试间标准差': np.nan,
                        '网络ICC中位数': float(np.nanmedian(pcc)) if pcc else np.nan,
                        '通过ICC网络数': np.nan, '被试数': int(len(pcc)),
                        '与真实网络轮廓PCC中位数': float(np.nanmedian(pcc)) if pcc else np.nan,
                    })
            print(f'[Q2.2 汇总 {source}->{target}] 完成', flush=True)
    write_csv(out / '表格/Q2_特质状态方差分解.csv', rows)
    write_csv(out / '表格/Q2_个体时间尺度层级.csv', hierarchy_rows)
    write_csv(out / '表格/Q2_时间尺度层级汇总.csv', hierarchy_summary)
    write_json(out / '说明/Q2.2_特质状态与时间尺度协议.json', {
        '方案': 'V8机制与可解释性分析1217-Q2.2',
        '方差分解': '平衡8锚点单向随机效应；trait share = sigma_between^2/(sigma_between^2+sigma_within^2)',
        '信度': 'ICC(2,1)双向随机绝对一致单测量，门槛0.5',
        '时间尺度': '真实96TR、均值预测延拓、S=24系综延拓的lag-1/ACW-0/ACW-50，按全脑与7功能网络汇总',
        '层级定义': '感官网络SMN/VN vs 联合网络DMN/FN；网络序SMN,VN,DAN,SN,LN,FN,DMN',
        '样本': 'test全部被试；每被试8固定锚点；仅共享人口学条件',
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--threads_per_worker', type=int, default=4)
    parser.add_argument('--subjects', type=int, default=48)
    parser.add_argument('--stage', choices=['compute', 'summarize', 'all'], default='all')
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    ensure_dirs(args.out_dir)
    if args.stage in ('compute', 'all'):
        compute_subspace_and_counterfactual(args)
    if args.stage in ('summarize', 'all'):
        summarize_fingerprints(args)
        summarize_trait_state(args)
    print('[Q2] complete', flush=True)


if __name__ == '__main__':
    main()
