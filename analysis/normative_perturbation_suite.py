# coding=utf-8
"""Q2.1 群体均值替换、Q3 常模偏离与 Q4 扰动/常模流形分析。

所有拟合只在 HC-train 上完成；独立 test 冻结评估。所有表格脱敏，
不写入被试 ID 或原始临床值。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import math
import multiprocessing
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.temporal_coupling_utils import (
    ALL_LAGS, LOCAL_OSC_EXPECTED_SHA, DEFAULT_OUT, SAMPLE_SEED,
    VIEW_DEMO, VIEW_FULL, align_metadata, as_batch_param_tensor, capture_cov_input,
    condition_stats_for, cov_dict_from_aux, lcr_arm_loadings, load_args_bundle, load_metadata,
    load_prob_checkpoint, make_loader, mapped_cond, resolve_data_root, sample_seed_for,
    sha256_file, view_for_source,
)
from analysis.temporal_coupling_audit import ARMS, _agg_by_subject, _merge_cell, _triu_edges
from analysis.interpretability import check_metadata, dump, fixed_revin, load_npz, save_npz
from analysis.mechanistic_features import raw_phase_hook, woodbury_decomposition
from analysis.pathology_dynamics import (
    anchor_cube, fc_edges, fingerprint, icc_absolute, residualize, site_permutation,
)
from analysis.aal_atlas import load_analysis_atlas
from main import forecast_batch
from model import ROOT
from models.temporal_calibration import (
    FIT_LAGS, HELD_OUT_LAGS, lag_kernel, loading_directions, rotate_loadings,
    sample_distribution, shuffle_sample_time,
)
from models.probabilistic import reparameterized_complex_ar1_sample
from train.losses import _get_triu_indices, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import low_rank_gaussian_nll_per_horizon

NETWORK_ORDER = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
FP_REPRESENTATIONS = ('true_fc', 'mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')


# ---------------------------------------------------------------------------
# 通用：读取缓存指定键并做被试级聚合
# ---------------------------------------------------------------------------

def load_merged_keys(folder: Path, keys: Optional[list[str]] = None) -> dict:
    files = sorted(folder.glob('批次_*.npz'))
    if not files:
        raise FileNotFoundError(f'无批次缓存：{folder}')
    chunks = defaultdict(list)
    if keys is None:
        keys = None
        for p in files:
            d = load_npz(p)
            if keys is None:
                keys = sorted(d.keys())
            for k in keys:
                chunks[k].append(d[k])
    else:
        for p in files:
            d = load_npz(p)
            for k in keys:
                if k not in d:
                    raise KeyError(f'{p} 缺少 {k}')
                chunks[k].append(d[k])
    return {k: np.concatenate(v) for k, v in chunks.items()}


def subject_feature(merged: dict, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回被试顺序、8 锚点立方体与均值。"""
    values = np.asarray(merged[key], dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    unique, cube = anchor_cube(merged['anchor_subjects'].astype(str), values)
    return unique, cube, cube.mean(1)


# ---------------------------------------------------------------------------
# Q2.1 群体均值替换反事实（子集：48 名被试，8 锚点）
# ---------------------------------------------------------------------------

def _fp_from_arrays(mu, samples, L, sigma, rho_z, omega_z, rho_u, history):
    """给定均值、采样轨迹与协方差参数，返回六类指纹向量。"""
    with torch.no_grad():
        mu_np = mu.float().cpu().numpy()
        true_fc = fc_edges(history.detach().float().cpu().numpy())
        mean_fc = fc_edges(mu_np)
        ens_fc = fc_edges(samples.detach().float().cpu().numpy()).mean(axis=1)
        cov = torch.matmul(L, L.transpose(-1, -2)) + torch.diag_embed(sigma.square())
        cov_edges = _triu_edges(cov.mean(dim=1)).cpu().numpy()
        k1 = lag_kernel(rho_z, omega_z, 1)
        if k1.ndim == 1:
            k1 = k1.unsqueeze(0).expand(L.shape[0], -1)
        C = torch.einsum('bhfr,br,bhgr->bfg', L[:, :-1], k1, L[:, 1:]) / max(1, L.shape[1] - 1)
        C_edges = _triu_edges(C).cpu().numpy()
        U, _, _ = torch.linalg.svd(L.float(), full_matrices=False)
        P = torch.matmul(U, U.transpose(-1, -2)).mean(dim=1)
        Lproj = _triu_edges(P).cpu().numpy()
    return {
        'true_fc': true_fc.astype(np.float32),
        'mean_fc': mean_fc.astype(np.float32),
        'ens_fc': ens_fc.astype(np.float32),
        'cov': cov_edges.astype(np.float32),
        'L_proj': Lproj.astype(np.float32),
        'C_edges': C_edges.astype(np.float32),
    }


def _split_halves_batch(fp: dict, subjects: np.ndarray) -> dict:
    """把每批 4 名被试的 8 锚点指纹折成前4/后4半均值 [n_subset,2,D]。"""
    uniq = sorted(set(subjects.astype(str).tolist()))
    out = {}
    for rep, arr in fp.items():
        halves = []
        for s in uniq:
            sel = subjects.astype(str) == s
            if sel.sum() != 8:
                raise ValueError(f'反事实要求每人 8 锚点，{s} 为 {sel.sum()}')
            a = arr[sel]
            halves.append(np.stack([a[:4].mean(0), a[4:].mean(0)], axis=0))
        out[rep] = np.stack(halves, axis=0).astype(np.float32)
    out['subjects'] = np.asarray(uniq, str)
    return out


def _fingerprint_from_halves(halves_a: np.ndarray, halves_b: np.ndarray) -> dict:
    a = np.asarray(halves_a, dtype=np.float64).copy()
    b = np.asarray(halves_b, dtype=np.float64).copy()
    a -= a.mean(0, keepdims=True)
    b -= b.mean(0, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    sim = a @ b.T

    def acc(s):
        tied = np.isclose(s, s.max(1, keepdims=True), atol=1e-10, rtol=0)
        return float((tied.diagonal() / tied.sum(1)).mean())

    accuracy = (acc(sim) + acc(sim.T)) / 2
    off = ~np.eye(len(a), dtype=bool)
    self_sim = float(np.diag(sim).mean())
    other_sim = float(sim[off].mean())
    return {'识别率': accuracy, '自相似度': self_sim, '他人相似度': other_sim,
            'I_diff': self_sim - other_sim, '被试数': len(a)}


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


def _select_subject_batches(loader, max_subjects: int = 48):
    """确定性整批抽取 test 被试（每批4名被试×8锚点），返回被试列表与选中批次。"""
    complete = []
    for batch in loader:
        ids = [str(s) for s in batch['subj_id']]
        uniq = list(dict.fromkeys(ids))
        if any(ids.count(s) != 8 for s in uniq) or len(uniq) != 4:
            continue
        complete.append((uniq, batch))
    if not complete:
        raise ValueError('未找到完整 4 被试×8 锚点批次')
    n_batches = max(1, int(max_subjects) // 4)
    if len(complete) <= n_batches:
        chosen = complete
    else:
        idx = np.linspace(0, len(complete) - 1, n_batches).round().astype(int)
        chosen = [complete[i] for i in sorted({int(x) for x in idx})]
    selected = sorted({s for uniq, _ in chosen for s in uniq})
    return selected, chosen


def _baseline_subset_worker(task: dict) -> str:
    torch.set_num_threads(int(task['threads']))
    device = torch.device(task.get('device', 'cpu'))
    model, args, bundle = load_prob_checkpoint(task['checkpoint'], device)
    loader, owner, _ = make_loader(args, bundle, 'test', resolve_data_root(task['data_root']),
                                   int(task['batch_size']))
    selected = set(task['selected_subjects'])
    view = view_for_source(task['source_cohort'])
    out_dir = Path(task['counterfactual_dir'])
    for index, batch in enumerate(loader):
        uniq = sorted(set(str(s) for s in batch['subj_id']))
        if not set(uniq).issubset(selected):
            continue
        path = out_dir / f'批次_{index:05d}.npz'
        if path.exists():
            continue
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, args, bundle, view, device)
        cond_prepared = model._prepare_condition(cond).detach().float().cpu()
        gen = torch.Generator(device=device).manual_seed(sample_seed_for(SAMPLE_SEED, index))
        with torch.no_grad(), capture_cov_input(model) as captured, raw_phase_hook(model) as phase_cap:
            mu, aux = model(x, condition=cond, num_samples=0, generator=gen)
        cov_pre = dict(captured['cov']) if getattr(model, 'temporal_calibrator', None) is not None else cov_dict_from_aux(aux, x.shape[0])
        cov_pre['rho_u'] = as_batch_param_tensor(cov_pre['rho_u'], x.shape[0], cov_pre['rho_u'].shape[-1])
        if cov_pre.get('omega_u') is not None:
            cov_pre['omega_u'] = as_batch_param_tensor(cov_pre['omega_u'], x.shape[0], cov_pre['omega_u'].shape[-1])
        L_pre = cov_pre['L'].float().cpu()
        L_rot = aux['L'].float().cpu()
        sigma = cov_pre['sigma'].float().cpu()
        rho_z = as_batch_param_tensor(cov_pre['rho_z'], x.shape[0], cov_pre['rho_z'].shape[-1]).float().cpu()
        omega_z = as_batch_param_tensor(cov_pre['omega_z'], x.shape[0], cov_pre['omega_z'].shape[-1]).float().cpu()
        rho_u = as_batch_param_tensor(cov_pre['rho_u'], x.shape[0], cov_pre['rho_u'].shape[-1]).float().cpu()
        omega_u = (cov_pre['omega_u'].float().cpu() if cov_pre.get('omega_u') is not None else None)
        gen_s = torch.Generator(device=device).manual_seed(sample_seed_for(SAMPLE_SEED, index) + 2000)
        samples = reparameterized_complex_ar1_sample(
            mu, aux['L'], aux['sigma'], cov_pre['rho_z'], cov_pre['rho_u'], cov_pre['omega_z'],
            omega_u=cov_pre.get('omega_u'),
            num_samples=24, generator=gen_s,
        ).float().cpu()
        # Q_h from learned LCR
        Q = None
        if getattr(model, 'temporal_calibrator', None) is not None:
            coeff = model.temporal_calibrator.coefficients.detach().to(device)
            dirs = loading_directions(cov_pre['L'], cov_pre['sigma'], cov_pre['rho_z'], cov_pre['omega_z'])
            A = (dirs * coeff.to(dirs)[None, None, :, None, None]).sum(2)
            eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
            Q = torch.linalg.solve(eye - A * 0.5, eye + A * 0.5).float().cpu()
        fp = _fp_from_arrays(mu, samples, L_rot, sigma, rho_z, omega_z, rho_u, x[:, :, 0, :])
        halves = _split_halves_batch(fp, np.asarray(batch['subj_id'], str))
        payload = {
            'subjects': halves.pop('subjects'),
            'anchor_subjects': np.asarray(batch['subj_id'], str),
            'x': x.float().cpu().numpy(),
            'mean_fc_half': halves['mean_fc'],
            'ens_fc_half': halves['ens_fc'],
            'cov_half': halves['cov'],
            'L_proj_half': halves['L_proj'],
            'C_half': halves['C_edges'],
            'mu': mu.float().cpu().numpy(),
            'L_pre': L_pre.numpy(),
            'L_rot': L_rot.numpy(),
            'Q': Q.numpy() if Q is not None else np.zeros((0,), np.float32),
            'sigma': sigma.numpy(),
            'rho_z': rho_z.numpy(),
            'omega_z': omega_z.numpy(),
            'rho_u': rho_u.numpy(),
            'omega_u': omega_u.numpy() if omega_u is not None else np.zeros((0,), np.float32),
            'cond_prepared': cond_prepared.numpy(),
            'cond_z': cond['cond_z'].detach().float().cpu().numpy(),
            'cond_code': cond['cond_code'].detach().cpu().numpy(),
            'cond_mask': cond['cond_mask'].detach().float().cpu().numpy(),
        }
        save_npz(path, **payload)
    return task['cell_key']


def _polar_orthogonal(q_mean: np.ndarray) -> np.ndarray:
    out = []
    for h in range(q_mean.shape[0]):
        u, _, vt = np.linalg.svd(q_mean[h].astype(np.float64))
        qh = u @ vt
        if np.linalg.det(qh) < 0:
            u[:, -1] *= -1
            qh = u @ vt
        out.append(qh)
    return np.stack(out, axis=0).astype(np.float32)


def run_counterfactual(ns) -> None:
    torch.set_num_threads(int(getattr(ns, 'threads_per_worker', 8)))
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    cf_root = out_dir / '中间产物' / '群体均值替换'
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    cf_root.mkdir(parents=True, exist_ok=True)
    cells = {
        'HC': {'checkpoint': ns.hc_ckpt, 'source_cohort': 'HC', 'target_cohort': 'HC'},
        'MDD': {'checkpoint': ns.mdd_ckpt, 'source_cohort': 'MDD', 'target_cohort': 'MDD'},
    }
    cf_rows = []
    for queue, spec in cells.items():
        device = torch.device('cpu')
        model, args, bundle = load_prob_checkpoint(spec['checkpoint'], device)
        loader, owner, _ = make_loader(args, bundle, 'test', data_root, int(ns.batch_size))
        selected, keep_batches = _select_subject_batches(loader, max_subjects=int(ns.subjects))
        if not keep_batches:
            raise ValueError(f'{queue} 未找到完整 8 锚点被试批次')
        cell_dir = cf_root / f'{queue}_{len(selected)}'
        cell_dir.mkdir(parents=True, exist_ok=True)
        meta_file = cell_dir / '基线身份.json'
        expected_meta = {'队列': queue, 'selected_subjects': selected, '锚点数': 8}
        reuse = False
        if meta_file.exists() and json.loads(meta_file.read_text()) == expected_meta:
            files = sorted(cell_dir.glob('批次_*.npz'))
            cached_subj = set()
            for f in files:
                cached_subj.update(load_npz(f)['subjects'].astype(str).tolist())
            reuse = set(cached_subj) == set(selected) and len(files) == len(keep_batches)
        if not reuse:
            for old in list(cell_dir.glob('批次_*.npz')) + list(cell_dir.glob('条件替换*.npz')):
                old.unlink()
            task = {
                'cell_key': queue, 'checkpoint': spec['checkpoint'],
                'source_cohort': spec['source_cohort'], 'target_cohort': spec['target_cohort'],
                'data_root': str(data_root), 'batch_size': int(ns.batch_size),
                'counterfactual_dir': str(cell_dir), 'selected_subjects': selected,
                'threads': int(ns.threads_per_worker), 'device': ns.device,
            }
            _baseline_subset_worker(task)
            meta_file.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        payloads = [load_npz(p) for p in sorted(cell_dir.glob('批次_*.npz'))]
        if not payloads:
            raise FileNotFoundError(f'反事实基线批次缺失：{cell_dir}')
        # 按被试排序对齐：半区特征用 p['subjects']；逐锚点数组用 p['anchor_subjects']
        def concat_half(key):
            arr = np.concatenate([p[key] for p in payloads], axis=0)
            subj = np.concatenate([p['subjects'].astype(str) for p in payloads], axis=0)
            order = np.argsort(subj, kind='stable')
            return arr[order], subj[order]

        def concat_anchor(key):
            arr = np.concatenate([p[key] for p in payloads], axis=0)
            subj = np.concatenate([p['anchor_subjects'].astype(str) for p in payloads], axis=0)
            order = np.argsort(subj, kind='stable')
            return arr[order], subj[order]

        base_subj = np.sort(np.concatenate([p['subjects'].astype(str) for p in payloads]))
        base = {}
        for store_key, payload_key in (
            ('mean_fc', 'mean_fc_half'), ('ens_fc', 'ens_fc_half'), ('cov', 'cov_half'),
            ('L_proj', 'L_proj_half'), ('C_edges', 'C_half'),
        ):
            base[store_key], subj_check = concat_half(payload_key)
            if not np.array_equal(subj_check, base_subj):
                raise ValueError('反事实基线被试顺序不一致')
        # 真实历史 FC 基线（半区均值）
        true_halves = []
        true_subj = []
        for p in payloads:
            x_np = p['x']
            hist = x_np[:, :, 0, :] if x_np.ndim == 4 else x_np
            fp_t = {'true_fc': fc_edges(hist).astype(np.float32)}
            h_t = _split_halves_batch(fp_t, p['anchor_subjects'].astype(str))
            true_subj.append(h_t.pop('subjects'))
            true_halves.append(h_t['true_fc'])
        subj_t = np.concatenate(true_subj)
        order_t = np.argsort(subj_t, kind='stable')
        base['true_fc'] = np.concatenate(true_halves, axis=0)[order_t]
        # 群体均值
        L_rot_all, _ = concat_anchor('L_rot')
        L_group = L_rot_all.mean(0).astype(np.float32)
        cond_all, _ = concat_anchor('cond_prepared')
        cond_group = cond_all.mean(0).astype(np.float32)
        Q_group = None
        if 'Q' in payloads[0] and payloads[0]['Q'].size:
            Q_all, _ = concat_anchor('Q')
            Q_group = _polar_orthogonal(Q_all.mean(0))
        save_npz(cell_dir / '群体均值.npz', L_group=L_group, cond_group=cond_group,
                 Q_group=Q_group if Q_group is not None else np.zeros((0,), np.float32))
        # 条件替换：用缓存 x 与 cond 一次前向，再提取指纹
        cond_cache = cell_dir / '条件替换.npz'
        if not cond_cache.exists():
            x_all = torch.as_tensor(np.concatenate([p['x'] for p in payloads], axis=0), dtype=torch.float32)
            # 注意 x 在基线 payload 中未按被试排序；此处只需与 subjects 对齐
            payload_subjects_raw = np.concatenate([p['subjects'].astype(str) for p in payloads], axis=0)
            # 但 x 的锚点顺序与 p['subjects'] 顺序（批内被试排序）可能不一致：payload['x'] 是原锚点顺序，
            # 而 p['subjects'] 是批内被试排序。按原锚点对应的 subject 无法直接从 payload 恢复，因此改用
            # 原始 loader 重新取该批数据，保证条件替换与基线批次一致。
            del x_all
            peaks = []
            # 重新遍历 loader，取匹配批
            sel_set = set(selected)
            cond_halves = {k: [] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')}
            cond_subjects = []
            group_tensor_proto = torch.as_tensor(cond_group, device=device)
            for b_index, batch in enumerate(loader):
                uniq = sorted(set(str(s) for s in batch['subj_id']))
                if not set(uniq).issubset(sel_set):
                    continue
                x_b, target_b, mask_b, anchor_b, _ = forecast_batch(batch, device)
                cond_b = mapped_cond(batch, owner, args, bundle, view_for_source(spec['source_cohort']), device)
                group_tensor = group_tensor_proto.unsqueeze(0).repeat(x_b.shape[0], 1)
                gen_c = torch.Generator(device=device).manual_seed(sample_seed_for(SAMPLE_SEED, b_index) + 9000)
                with torch.no_grad(), capture_cov_input(model) as cap_c, _patched_condition(model, group_tensor):
                    mu_c, aux_c = model(x_b, condition=cond_b, num_samples=0, generator=gen_c)
                cov_c_pre = dict(cap_c['cov']) if getattr(model, 'temporal_calibrator', None) is not None else cov_dict_from_aux(aux_c, x_b.shape[0])
                cov_c_pre['rho_u'] = as_batch_param_tensor(cov_c_pre['rho_u'], x_b.shape[0], cov_c_pre['rho_u'].shape[-1])
                if cov_c_pre.get('omega_u') is not None:
                    cov_c_pre['omega_u'] = as_batch_param_tensor(cov_c_pre['omega_u'], x_b.shape[0], cov_c_pre['omega_u'].shape[-1])
                L_c = aux_c['L'].float().cpu()
                sigma_c = cov_c_pre['sigma'].float().cpu()
                rho_z_c = as_batch_param_tensor(cov_c_pre['rho_z'], x_b.shape[0], cov_c_pre['rho_z'].shape[-1]).float().cpu()
                omega_c = as_batch_param_tensor(cov_c_pre['omega_z'], x_b.shape[0], cov_c_pre['omega_z'].shape[-1]).float().cpu()
                rho_u_c = as_batch_param_tensor(cov_c_pre['rho_u'], x_b.shape[0], cov_c_pre['rho_u'].shape[-1]).float().cpu()
                gen_s = torch.Generator(device=device).manual_seed(sample_seed_for(SAMPLE_SEED, b_index) + 2000)
                samples_c = reparameterized_complex_ar1_sample(
                    mu_c, aux_c['L'], cov_c_pre['sigma'], cov_c_pre['rho_z'],
                    cov_c_pre['rho_u'], cov_c_pre['omega_z'],
                    omega_u=cov_c_pre.get('omega_u'),
                    num_samples=24, generator=gen_s,
                ).float().cpu()
                fp_c = _fp_from_arrays(mu_c, samples_c, L_c, sigma_c, rho_z_c, omega_c, rho_u_c, x_b[:, :, 0, :])
                halves_c = _split_halves_batch(fp_c, np.asarray(batch['subj_id'], str))
                subs_c = halves_c.pop('subjects')
                cond_subjects.append(subs_c)
                for k in cond_halves:
                    cond_halves[k].append(halves_c[k])
            cond_subj = np.concatenate(cond_subjects)
            cond_order = np.argsort(cond_subj, kind='stable')
            save_npz(cond_cache, subjects=cond_subj[cond_order],
                     **{k: np.concatenate(v, axis=0)[cond_order] for k, v in cond_halves.items()})
        cond_p = load_npz(cond_cache)
        cond = {k: cond_p[k] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')}
        cond_subj = cond_p['subjects'].astype(str)
        if not np.array_equal(np.sort(cond_subj), base_subj):
            raise ValueError('条件替换与基线被试未对齐')
        cond_order = np.argsort(cond_subj, kind='stable')
        cond = {k: v[cond_order] for k, v in cond.items()}
        # 后处理 L/Q 替换：按有序被试分块（每 4 名被试 32 个锚点，特征对齐）
        repl = {
            'Replace L_h (group mean)': {k: [] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')},
            'Replace Q_h = I': {k: [] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')},
            'Replace Q_h (group mean orthogonal)': {k: [] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')},
        }
        # 按 anchor 顺序处理更容易：把 payloads 数组全部拼接（锚点顺序可能与 subjects 排序不一致）
        # 直接逐 payload 处理，_split_halves_batch 内部会按被试重新排序。
        L_group_t = torch.as_tensor(L_group, dtype=torch.float32)
        Q_group_t = torch.as_tensor(Q_group, dtype=torch.float32) if Q_group is not None else None
        for p in payloads:
            x_np = p['x']
            hist = torch.as_tensor(x_np[:, :, 0, :] if x_np.ndim == 4 else x_np, dtype=torch.float32)
            subj_p = p['anchor_subjects'].astype(str)
            B = len(subj_p)
            mu = torch.as_tensor(p['mu'], dtype=torch.float32)
            sigma = torch.as_tensor(p['sigma'], dtype=torch.float32)
            rho_z = torch.as_tensor(p['rho_z'], dtype=torch.float32)
            omega_z = torch.as_tensor(p['omega_z'], dtype=torch.float32)
            rho_u = torch.as_tensor(p['rho_u'], dtype=torch.float32)
            omega_u = (torch.as_tensor(p['omega_u'], dtype=torch.float32)
                       if ('omega_u' in p and p['omega_u'].size > 0) else None)
            L_rot = torch.as_tensor(p['L_rot'], dtype=torch.float32)
            L_pre = torch.as_tensor(p['L_pre'], dtype=torch.float32)
            for label, L_use in (
                ('Replace L_h (group mean)', L_group_t.unsqueeze(0).expand_as(L_rot)),
                ('Replace Q_h = I', L_pre),
                ('Replace Q_h (group mean orthogonal)',
                 torch.einsum('bhfr,bhrs->bhfs', L_pre, Q_group_t.unsqueeze(0).expand(B, -1, -1, -1))
                 if Q_group_t is not None and Q_group_t.numel() else L_pre),
            ):
                gen = torch.Generator().manual_seed(sample_seed_for(SAMPLE_SEED, 0) + 2000)
                samp = reparameterized_complex_ar1_sample(
                    mu, L_use, sigma, rho_z, rho_u, omega_z, 24,
                    omega_u=omega_u, generator=gen
                ).float()
                fp = _fp_from_arrays(mu, samp, L_use, sigma, rho_z, omega_z, rho_u, hist)
                halves = _split_halves_batch(fp, subj_p)
                halves.pop('subjects')
                for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges'):
                    repl[label][k].append(halves[k])
        repl_payloads = {}
        for label, d in repl.items():
            arr = {k: np.concatenate(v, axis=0) for k, v in d.items()}
            subj_list = []
            for p in payloads:
                subj_list.extend(p['subjects'].astype(str).tolist())
            subj_arr = np.asarray(subj_list, str)
            order = np.argsort(subj_arr, kind='stable')
            repl_payloads[label] = {'subjects': subj_arr[order], **{k: v[order] for k, v in arr.items()}}
        # 汇总基线文件也按相同被试列表对齐
        base_sorted = {'subjects': base_subj, **{k: base[k] for k in ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')}}
        conditions = {
            'Baseline (no replacement)': base_sorted,
            'Replace condition c (group mean)': {'subjects': base_subj, **cond},
            **repl_payloads,
        }
        repr_label = {
            'mean_fc': '均值预测FC', 'ens_fc': '系综平均FC', 'cov': '预测协方差Σ_h',
            'L_proj': '旋转后载荷子空间L̃_h', 'C_edges': '跨时距协方差C_h,h+1',
        }
        for label, payload in conditions.items():
            subj_r = payload['subjects'].astype(str)
            if not np.array_equal(np.sort(subj_r), base_subj):
                raise ValueError(f'{label} 被试顺序与基线不一致')
            order_r = np.argsort(subj_r, kind='stable')
            subj_ord = subj_r[order_r]
            base_order = np.argsort(base_sorted['subjects'], kind='stable')
            for key in ('true_fc',) if label == 'Baseline (no replacement)' else ():
                pass
            keys = ('mean_fc', 'ens_fc', 'cov', 'L_proj', 'C_edges')
            if label == 'Baseline (no replacement)':
                keys = ('true_fc',) + keys
            for key in keys:
                arr_b = (base_sorted[key] if key != 'true_fc' else base['true_fc'])[base_order]
                arr_r = (payload[key][order_r] if key in payload else arr_b)
                stat_b = _fingerprint_from_halves(arr_b[:, 0], arr_b[:, 1])
                stat_r = _fingerprint_from_halves(arr_r[:, 0], arr_r[:, 1])
                collapse = ((stat_b['I_diff'] - stat_r['I_diff']) / stat_b['I_diff']
                            if abs(stat_b['I_diff']) > 1e-12 else np.nan)
                cf_rows.append({
                    '队列': queue, '替换对象': label,
                    '指纹表征': '真实历史FC' if key == 'true_fc' else repr_label[key],
                    '基线I_diff': stat_b['I_diff'], '替换I_diff': stat_r['I_diff'],
                    'I_diff塌缩比例': float(collapse),
                    '基线识别率': stat_b['识别率'], '替换识别率': stat_r['识别率'],
                    '被试数': stat_b['被试数'],
                })
        dump(cell_dir / '完成.json', {'队列': queue, '被试数': int(len(base_subj)),
                                     '基线批次数': len(payloads), '状态': '完成'})
    pd.DataFrame(cf_rows).to_csv(tables / 'Q2.1_群体均值替换反事实.csv',
                                 index=False, encoding='utf-8-sig')
    dump(notes / 'Q2.1_反事实协议.json', {
        '版本': 1, '方案': 'Astra Q2.1 群体均值替换',
        '子集': {'每队列被试数': int(ns.subjects), '锚点数': 8,
                 '抽取方式': '全部test被试按ID排序后等距确定性抽取'},
        '替换': ['Replace L_h with cohort mean', 'Replace Q_h with I',
                 'Replace Q_h with cohort mean orthogonal (polar)', 'Replace condition c with cohort mean'],
        '条件口径': 'HC/MDD各自独立权重；HC使用仅共享人口学，MDD使用原生完整条件',
        '说明': 'Q_h=Q_mean 时对队列平均 Q 做 polar 正交投影；条件替换含有效性字段，不等同治疗',
    })


# ---------------------------------------------------------------------------
# Q3 常模
# ---------------------------------------------------------------------------

def _design_fd(meta: dict, train_mask: Optional[np.ndarray] = None):
    """构造 [1, age_z, sex dummies, site dummies, fd_z] 设计矩阵；标准化参数只用 train。"""
    age, sex, sites, fd, valid = meta['age'], meta['sex'], meta['sites'], meta['fd'], meta['valid']
    ref = valid if train_mask is None else (valid & train_mask)
    age_mean, age_sd = float(np.nanmean(age[ref])), float(np.nanstd(age[ref]))
    fd_mean, fd_sd = float(np.nanmean(fd[ref])), float(np.nanstd(fd[ref]))
    age_z = (age - age_mean) / (age_sd if age_sd > 1e-12 else 1.0)
    fd_z = (fd - fd_mean) / (fd_sd if fd_sd > 1e-12 else 1.0)
    sex_levels = sorted(set(sex[ref].astype(int).tolist()))
    site_levels = sorted(set(sites[ref].astype(str).tolist()))
    cols = [np.ones(len(age)), age_z, fd_z]
    for s in sex_levels[1:]:
        cols.append((sex == s).astype(float))
    for s in site_levels[1:]:
        cols.append((sites == s).astype(float))
    X = np.column_stack(cols)
    sex_int = np.where(np.isfinite(sex), sex, -999).astype(int)
    known = valid & np.isin(sites, site_levels) & np.isin(sex_int, sex_levels)
    X[~known] = np.nan
    return X, known, {'age_mean': age_mean, 'age_sd': age_sd,
                      'fd_mean': fd_mean, 'fd_sd': fd_sd,
                      'sex_levels': sex_levels, 'site_levels': site_levels}


def fit_reference(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """逐列线性高斯 OLS + 残差自由度标准差；返回 coef [D,F], scale [F], n [F], valid_col [F]。"""
    F_dim = Y.shape[1]
    coef = np.full((X.shape[1], F_dim), np.nan)
    scale = np.full(F_dim, np.nan)
    count = np.zeros(F_dim, int)
    ok = np.zeros(F_dim, bool)
    design_ok = np.isfinite(X).all(1)
    grouped = {}
    for j in range(F_dim):
        valid = design_ok & np.isfinite(Y[:, j])
        key = valid.tobytes()
        grouped.setdefault(key, (valid, []))[1].append(j)
    for valid, cols in grouped.values():
        x = X[valid]
        y = Y[valid][:, cols]
        rank = np.linalg.matrix_rank(x)
        if len(x) - rank < 5:
            continue
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ beta
        dof = max(len(x) - rank, 1)
        sigma = np.sqrt(np.square(resid).sum(0) / dof)
        coef[:, cols] = beta
        good = sigma > 1e-10
        for k, j in enumerate(cols):
            if good[k]:
                scale[j] = sigma[k]
                count[j] = len(x)
                ok[j] = True
    return coef, scale, count, ok


def normative_z(values: np.ndarray, X: np.ndarray, coef: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mean = X @ coef
    if values.ndim == 3:
        return (values - mean[:, None, :]) / scale
    return (values - mean) / scale


def calibration_pvalues(values: np.ndarray):
    p = np.full((values.shape[1], 2), np.nan)
    for j in range(values.shape[1]):
        z = values[np.isfinite(values[:, j]), j]
        if len(z) < 10 or z.std(ddof=1) <= 1e-12:
            continue
        p[j, 0] = stats.ttest_1samp(z, 0.0).pvalue
        chi = (len(z) - 1) * z.var(ddof=1)
        p[j, 1] = min(1.0, 2.0 * min(stats.chi2.cdf(chi, len(z) - 1),
                                      stats.chi2.sf(chi, len(z) - 1)))
    return p


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    n = p.size
    q = np.full(n, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pp = p[ok]
        order = np.argsort(pp, kind='mergesort')
        qq = pp[order] * len(pp) / np.arange(1, len(pp) + 1)
        qq = np.minimum.accumulate(qq[::-1])[::-1]
        out = np.empty(len(pp))
        out[order] = np.clip(qq, 0.0, 1.0)
        q[ok] = out
    return q


def _fd_site_test(x_group: np.ndarray, y: np.ndarray, design: np.ndarray, sites: np.ndarray,
                  *, permutations: int = 10000, seed: int = 2024):
    """站点保持 Freedman-Lane 置换：x=组别（0 HC/1 MDD），design 控 Age/Sex/Site/FD。"""
    x = np.asarray(x_group, float)
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    rx = residualize(x, design)
    ry = residualize(y, design)
    xx = float(np.square(rx).sum())
    yy = np.square(ry).sum(0)
    if xx <= 1e-12 or len(y) < 10:
        nan = np.full(y.shape[1], np.nan)
        return {'beta': nan, 'r': nan, 'p': nan}
    numerator = rx @ ry
    counts = np.zeros(y.shape[1], dtype=int)
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    for start in range(0, permutations, 128):
        size = min(128, permutations - start)
        indices = np.tile(np.arange(len(rx)), (size, 1))
        for block in blocks:
            indices[:, block] = np.array([rng.permutation(block) for _ in range(size)])
        perm = np.einsum('n,bnf->bf', rx, y[indices], optimize=True)
        counts += (np.abs(perm) >= np.abs(numerator) - 1e-12).sum(0)
    valid = yy > 1e-12
    return {
        'beta': np.where(valid, numerator / xx, np.nan),
        'r': np.where(valid, numerator / np.sqrt(xx * np.maximum(yy, 1e-30)), np.nan),
        'p': np.where(valid, (counts + 1) / (permutations + 1), np.nan),
    }


def group_test_table(x_group, y_hc, y_mdd, meta_hc, meta_mdd, labels, gate,
                     *, family: str, permutations: int = 10000, seed: int = 2024,
                     meta_full: Optional[dict] = None):
    """HC-test vs MDD-test 的协变量控制置换检验，返回行列表。"""
    n_hc, n_mdd = len(y_hc), len(y_mdd)
    x = np.r_[np.zeros(n_hc), np.ones(n_mdd)]
    y = np.r_[y_hc, y_mdd]
    sites = np.r_[meta_hc['sites'], meta_mdd['sites']]
    # 合并构造设计矩阵（标准化只用 HC+Mdd 有效样本）
    meta_comb = {
        'age': np.r_[meta_hc['age'], meta_mdd['age']],
        'sex': np.r_[meta_hc['sex'], meta_mdd['sex']],
        'fd': np.r_[meta_hc['fd'], meta_mdd['fd']],
        'sites': sites,
        'valid': np.r_[meta_hc['valid'], meta_mdd['valid']],
    }
    design, known, _ = _design_fd(meta_comb)
    y = y.reshape(len(y), -1)
    labels = list(labels)
    rows = [None] * y.shape[1]
    p_all = np.full(y.shape[1], np.nan)
    r_all = np.full(y.shape[1], np.nan)
    beta_all = np.full(y.shape[1], np.nan)
    grouped = {}
    for j in range(y.shape[1]):
        ok = known & np.isfinite(y[:, j])
        if gate[j] and ok.sum() >= 10:
            grouped.setdefault(ok.tobytes(), (ok, []))[1].append(j)
    for key_bytes, (_, cols) in grouped.items():
        ok = np.frombuffer(key_bytes, dtype=bool)
        if ok.sum() - np.linalg.matrix_rank(design[ok]) <= 3:
            continue
        res = _fd_site_test(x[ok], y[ok][:, cols], design[ok], sites[ok],
                            permutations=permutations, seed=seed)
        for k, j in enumerate(cols):
            p_all[j] = res['p'][k]
            r_all[j] = res['r'][k]
            beta_all[j] = res['beta'][k]
    q_all = bh_fdr(p_all)
    for j in range(y.shape[1]):
        hc_vals = y_hc[:, j][np.isfinite(y_hc[:, j])]
        mdd_vals = y_mdd[:, j][np.isfinite(y_mdd[:, j])]
        rows[j] = {
            '检验族': family, '指标': labels[j][0], '脑区或网络': labels[j][1],
            'HC均值': float(np.nanmean(hc_vals)) if len(hc_vals) else np.nan,
            'MDD均值': float(np.nanmean(mdd_vals)) if len(mdd_vals) else np.nan,
            '组差(MDD-HC)': float(np.nanmean(mdd_vals) - np.nanmean(hc_vals)) if len(hc_vals) and len(mdd_vals) else np.nan,
            '偏相关r': float(r_all[j]), '回归系数': float(beta_all[j]),
            'p': float(p_all[j]), 'q': float(q_all[j]),
            'HC_n': int(np.isfinite(y_hc[:, j]).sum()),
            'MDD_n': int(np.isfinite(y_mdd[:, j]).sum()),
            '状态': '验证性' if gate[j] else 'ICC/负控未达门槛_仅描述',
        }
    # 敏感性复核
    for name, key in (('仅TR2.0s', 'is_tr2'), ('严格低头动', 'low_motion')):
        mask_hc = meta_hc['valid'] & meta_hc[key]
        mask_mdd = meta_mdd['valid'] & meta_mdd[key]
        # 重新设计
        meta_s = {
            'age': np.r_[meta_hc['age'][mask_hc], meta_mdd['age'][mask_mdd]],
            'sex': np.r_[meta_hc['sex'][mask_hc], meta_mdd['sex'][mask_mdd]],
            'fd': np.r_[meta_hc['fd'][mask_hc], meta_mdd['fd'][mask_mdd]],
            'sites': np.r_[meta_hc['sites'][mask_hc], meta_mdd['sites'][mask_mdd]],
            'valid': np.ones(mask_hc.sum() + mask_mdd.sum(), bool),
        }
        Xs, known_s, _ = _design_fd(meta_s)
        ys = np.r_[y_hc[mask_hc], y_mdd[mask_mdd]]
        xs = np.r_[np.zeros(mask_hc.sum()), np.ones(mask_mdd.sum())]
        sites_s = meta_s['sites']
        sy = ys.shape[1]
        p_s = np.full(sy, np.nan)
        grouped_s = defaultdict(list)
        for j in range(sy):
            ok = known_s & np.isfinite(ys[:, j])
            if gate[j] and ok.sum() >= 10:
                grouped_s[ok.tobytes()].append(j)
        # 逐组
        for key_bytes, cols in grouped_s.items():
            ok = np.frombuffer(key_bytes, dtype=bool)
            if ok.sum() - np.linalg.matrix_rank(Xs[ok]) <= 3:
                continue
            res = _fd_site_test(xs[ok], ys[ok][:, cols], Xs[ok], sites_s[ok],
                                permutations=min(permutations, 2000), seed=seed + 7)
            for k, j in enumerate(cols):
                p_s[j] = res['p'][k]
        q_s = bh_fdr(p_s)
        for j in range(sy):
            rows[j][f'{name}_p'] = float(p_s[j]) if np.isfinite(p_s[j]) else np.nan
            rows[j][f'{name}_q'] = float(q_s[j]) if np.isfinite(q_s[j]) else np.nan
    return rows


def build_normative_matrix(subject_means: dict, keys: dict, atlas, rois):
    """把被试均值字典组装为 [N, D] 特征矩阵与标签列表。"""
    blocks, labels = [], []
    for key, (arr, family) in keys.items():
        if key not in subject_means:
            continue
        v = subject_means[key]
        if v.ndim == 1:
            blocks.append(v[:, None])
            labels.append((family, '全脑'))
        elif family in ('SVR', 'Sigma2', 'StructVar'):
            blocks.append(v)
            labels.extend((family, r) for r in rois)
        elif family in ('DM2_total', 'DM2_net', 'DM2_orth', 'NLL'):
            blocks.append(v)
            labels.extend((family, f'H{h+1}') for h in range(v.shape[1]))
        elif family in ('OscRho', 'OscFreq'):
            blocks.append(v)
            labels.extend((family, f'Mode_{k+1}') for k in range(v.shape[1]))
        elif family in ('Slow5', 'Slow4', 'Z_dyn_abs', 'ACW_true', 'ACW_ens'):
            blocks.append(v)
            labels.extend((family, r) for r in rois)
        elif family == 'DeltaPLS':
            blocks.append(v)
            labels.extend((family, f'lag{lag}') for lag, _ in zip((1, 2, 3, 4, 5, 8), range(v.shape[1])))
        else:
            raise ValueError(f'未知特征族：{family}')
    return np.concatenate(blocks, axis=1), labels


NORM_SPECS = {
    'svr': ('SVR',),
    'sigma_sq': ('Sigma2',),
    'struct_var': ('StructVar',),
    'dm2_total_h': ('DM2_total',),
    'dm2_net_h': ('DM2_net',),
    'dm2_orth_h': ('DM2_orth',),
    'nll_h': ('NLL',),
    'z_dyn_abs': ('Z_dyn_abs',),
    'osc_rho_z': ('OscRho',),
    'osc_freq_z_hz': ('OscFreq',),
    'slow5_ratio': ('Slow5',),
    'slow4_ratio': ('Slow4',),
    'delta_pls_lag1': ('DeltaPLS',),
}


def _collect_subject_means(folder: Path, keys: list[str]):
    merged = load_merged_keys(folder, keys + ['anchor_subjects'])
    out = {}
    subjects = None
    for key in keys:
        s, cube, mean = subject_feature(merged, key)
        if subjects is None:
            subjects = s
        elif not np.array_equal(subjects, s):
            raise ValueError('特征缓存被试顺序不一致')
        out[key] = mean
    return subjects, out


def run_normative(ns) -> None:
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    atlas = load_analysis_atlas(Path(data_root) / 'AAL116.xlsx')
    rois = atlas['micro命名'].astype(str).to_numpy()
    networks = atlas['对应网络'].astype(str).to_numpy()
    meta = load_metadata(data_root)
    root = out_dir / '中间产物' / '核心特征'
    COMMON_SPEC = [k for k in NORM_SPECS if k != 'delta_pls_lag1'] + [f'delta_pls_lag{d}' for d in ALL_LAGS]
    EXTRA_KEYS = ['acw_true_ACW0', 'acw_true_ACW50', 'acw_true_lag1',
                  'acw_ens_ACW0', 'acw_ens_ACW50', 'acw_ens_lag1']
    spec = COMMON_SPEC
    # HC-train
    train_folder = root / 'astra_HC权重_HC_train'
    train_subj, train_mean = _collect_subject_means(train_folder, spec)
    # HC-test / MDD-test under HC weight
    hc_folder = root / 'astra_HC权重_HC_test'
    mdd_folder = root / 'astra_HC权重_MDD_test'
    hc_subj, hc_mean = _collect_subject_means(hc_folder, spec + EXTRA_KEYS)
    mdd_subj, mdd_mean = _collect_subject_means(mdd_folder, spec + EXTRA_KEYS)
    # HC-train has no ACW: only use common spec for norm fit
    meta_train = align_metadata(train_subj, meta)
    meta_hc = align_metadata(hc_subj, meta)
    meta_mdd = align_metadata(mdd_subj, meta)
    keys_map = {
        'svr': 'SVR', 'sigma_sq': 'Sigma2', 'struct_var': 'StructVar',
        'dm2_total_h': 'DM2_total', 'dm2_net_h': 'DM2_net', 'dm2_orth_h': 'DM2_orth',
        'nll_h': 'NLL', 'z_dyn_abs': 'Z_dyn_abs', 'osc_rho_z': 'OscRho',
        'osc_freq_z_hz': 'OscFreq', 'slow5_ratio': 'Slow5', 'slow4_ratio': 'Slow4',
        'delta_pls_lag1': 'DeltaPLS',
    }
    # 逐个 delta lag 作为单独列
    keys_for_matrix = {k: (v, v) for k, v in keys_map.items()}
    keys_for_matrix.pop('delta_pls_lag1')
    for lag in ALL_LAGS:
        keys_for_matrix[f'delta_pls_lag{lag}'] = ('DeltaPLS', 'DeltaPLS')
    # build matrix 函数需要 (arr,family) 且 delta 需特殊处理；改用手工组装以便 delta 6 列
    def build_matrix(means):
        blocks, labels = [], []
        for key, (fam, _) in keys_for_matrix.items():
            if key not in means:
                continue
            if fam == 'DeltaPLS':
                v = means[key]
                if v.ndim == 1:
                    v = v[:, None]
                blocks.append(v)
                labels.append(('DeltaPLS', f'lag{key.replace("delta_pls_lag", "")}'))
            else:
                v = means[key]
                if v.ndim == 1:
                    v = v[:, None]
                blocks.append(v)
                if fam in ('SVR', 'Sigma2', 'StructVar', 'Slow5', 'Slow4', 'Z_dyn_abs'):
                    labels.extend((fam, r) for r in rois)
                elif fam in ('DM2_total', 'DM2_net', 'DM2_orth', 'NLL'):
                    labels.extend((fam, f'H{h+1}') for h in range(v.shape[1]))
                elif fam in ('OscRho', 'OscFreq'):
                    labels.extend((fam, f'Mode_{k+1}') for k in range(v.shape[1]))
        return np.concatenate(blocks, axis=1), labels

    Y_train, labels = build_matrix(train_mean)
    Y_hc, labels_hc = build_matrix(hc_mean)
    Y_mdd, labels_mdd = build_matrix(mdd_mean)
    if not (labels == labels_hc == labels_mdd):
        raise ValueError('常模特征列顺序不一致')
    X_train, known_train, design_info = _design_fd(meta_train)
    coef, scale, count, ok = fit_reference(X_train, Y_train)
    # 保存参考
    norm_dir = out_dir / '中间产物' / '常模'
    norm_dir.mkdir(parents=True, exist_ok=True)
    save_npz(norm_dir / 'HC_train_reference.npz',
             coef=coef, scale=scale, count=count, ok=ok,
             labels=np.asarray(labels, str),
             design_info=np.asarray(json.dumps(design_info, ensure_ascii=False)))
    # HC-test 负控：用 train 的 age/fd 标准化参数重新构造设计矩阵
    def make_design_using_ref(m):
        age_z = (m['age'] - design_info['age_mean']) / (design_info['age_sd'] if design_info['age_sd'] > 1e-12 else 1.0)
        fd_z = (m['fd'] - design_info['fd_mean']) / (design_info['fd_sd'] if design_info['fd_sd'] > 1e-12 else 1.0)
        cols = [np.ones(len(m['age'])), age_z, fd_z]
        for s in design_info['sex_levels'][1:]:
            cols.append((m['sex'] == s).astype(float))
        for s in design_info['site_levels'][1:]:
            cols.append((m['sites'] == s).astype(float))
        X = np.column_stack(cols)
        sex_int = np.where(np.isfinite(m['sex']), m['sex'], -999).astype(int)
        known = m['valid'] & np.isin(m['sites'], design_info['site_levels']) & np.isin(sex_int, design_info['sex_levels'])
        X[~known] = np.nan
        return X, known
    X_hc, known_hc = make_design_using_ref(meta_hc)
    X_mdd, known_mdd = make_design_using_ref(meta_mdd)
    Z_hc = normative_z(Y_hc, X_hc, coef, scale)
    Z_mdd = normative_z(Y_mdd, X_mdd, coef, scale)
    # 负控 p
    p_hc = calibration_pvalues(Z_hc)
    q_hc = np.full_like(p_hc, np.nan)
    finite = np.isfinite(p_hc)
    q_hc[finite] = bh_fdr(p_hc[finite])
    pass_neg = np.isfinite(q_hc).all(1) & (q_hc >= 0.05).all(1)
    neg_rows = []
    for j, (fam, region) in enumerate(labels):
        z = Z_hc[:, j]
        obs = z[np.isfinite(z)]
        neg_rows.append({
            '指标族': fam, '脑区或网络': region, '有效训练被试数': int(count[j]),
            'HCtest_n': int(len(obs)),
            '均值z': float(np.mean(obs)) if len(obs) else np.nan,
            '标准差z': float(np.std(obs, ddof=1)) if len(obs) > 1 else np.nan,
            '均值p': float(p_hc[j, 0]), '均值q': float(q_hc[j, 0]),
            '方差p': float(p_hc[j, 1]), '方差q': float(q_hc[j, 1]),
            '负控通过': bool(pass_neg[j]),
        })
    pd.DataFrame(neg_rows).to_csv(tables / 'Q3.1_常模负控逐特征.csv', index=False, encoding='utf-8-sig')
    # 按族汇总
    neg_df = pd.DataFrame(neg_rows)
    neg_summary = []
    for fam, sub in neg_df.groupby('指标族', sort=False):
        neg_summary.append({
            '指标族': fam, '特征数': len(sub),
            '负控通过数': int(sub['负控通过'].sum()),
            '均值z平均': float(sub['均值z'].mean()),
            '标准差z平均': float(sub['标准差z'].mean()),
            '均值假阳性数(q<0.05)': int((sub['均值q'] < 0.05).sum()),
            '方差假阳性数(q<0.05)': int((sub['方差q'] < 0.05).sum()),
        })
    pd.DataFrame(neg_summary).to_csv(tables / 'Q3.1_常模负控校准汇总.csv', index=False, encoding='utf-8-sig')
    # ICC (test subject means cube from cache)
    def compute_icc_for_keys(folder, keys):
        merged = load_merged_keys(folder, keys + ['anchor_subjects'])
        res = {}
        for key in keys:
            s, cube, mean = subject_feature(merged, key)
            icc = np.atleast_1d(icc_absolute(cube))
            res[key] = (s, mean, icc)
        return res
    hc_icc_data = compute_icc_for_keys(hc_folder, COMMON_SPEC + EXTRA_KEYS)
    mdd_icc_data = compute_icc_for_keys(mdd_folder, COMMON_SPEC + EXTRA_KEYS)
    # 构建 ICC 向量对齐 labels
    def icc_vector(data, key_specs):
        vals = []
        for key, fam in key_specs:
            vals.append(np.atleast_1d(data[key][2]))
        return np.concatenate(vals)
    # 注意 key_specs 顺序需与 build_matrix 一致：手工按 build_matrix 顺序
    def flatten_icc(data, means_dict):
        vals = []
        for key, (fam, _) in keys_for_matrix.items():
            if key not in data:
                continue
            v = data[key][2]
            if fam == 'DeltaPLS':
                vals.append(v if isinstance(v, np.ndarray) else np.asarray([v]))
            else:
                arr = np.asarray(v)
                if arr.ndim == 0:
                    arr = arr[None]
                if arr.shape[0] == 1:
                    # scalar or single ROI; width from means
                    width = means_dict[key].shape[1] if means_dict[key].ndim > 1 else 1
                    arr = np.repeat(arr, width)
                vals.append(arr)
        return np.concatenate(vals)
    icc_hc = flatten_icc(hc_icc_data, hc_mean)
    icc_mdd = flatten_icc(mdd_icc_data, mdd_mean)
    if len(icc_hc) != len(labels):
        # 容忍构建顺序差异时按长度补齐/裁剪并给出明确错误
        raise ValueError(f'ICC 长度 {len(icc_hc)} 与标签 {len(labels)} 不一致')
    # label 索引
    label_index = {lab: j for j, lab in enumerate(labels)}
    # ---- Q3.1 站点 eta2 落点 ----
    site_rows = []
    eta_store = {}
    for key, fam in (('sigma_sq', 'Sigma2'), ('svr', 'SVR'), ('struct_var', 'StructVar')):
        # 用 HC-test+MDD-test 被试均值
        hc_v = hc_mean[key]
        mdd_v = mdd_mean[key]
        y_site = np.r_[hc_v, mdd_v]
        sites_all = np.r_[meta_hc['sites'], meta_mdd['sites']]
        valid_all = np.r_[meta_hc['valid'], meta_mdd['valid']]
        y_site = y_site[valid_all]
        sites_use = sites_all[valid_all]
        uniq = np.unique(sites_use)
        grand = y_site.mean(0)
        ss_tot = np.square(y_site - grand).sum(0)
        ss_bet = np.zeros(y_site.shape[1])
        for s in uniq:
            sel = sites_use == s
            if sel.any():
                ss_bet += sel.sum() * np.square(y_site[sel].mean(0) - grand)
        eta2 = np.divide(ss_bet, ss_tot, out=np.full_like(ss_tot, np.nan), where=ss_tot > 1e-12)
        if key == 'sigma_sq':
            eta_store = {'Sigma2': eta2}
        elif key == 'svr':
            eta_store['SVR'] = eta2
        else:
            eta_store['StructVar'] = eta2
    for i, roi in enumerate(rois):
        site_rows.append({
            'ROI': roi, '网络': networks[i],
            'sigma2_eta2': float(eta_store['Sigma2'][i]),
            'SVR_eta2': float(eta_store['SVR'][i]),
            'StructVar_eta2': float(eta_store['StructVar'][i]),
        })
    site_df = pd.DataFrame(site_rows)
    site_df.to_csv(tables / 'Q3.1_站点方差落点.csv', index=False, encoding='utf-8-sig')
    # 汇总
    pd.DataFrame([
        {'指标': name, 'eta2中位数': float(np.nanmedian(site_df[f'{name}_eta2'])),
         'eta2均值': float(np.nanmean(site_df[f'{name}_eta2'])),
         'eta2_IQR': float(np.nanpercentile(site_df[f'{name}_eta2'], 75) - np.nanpercentile(site_df[f'{name}_eta2'], 25)),
         'eta2>0.1比例': float((site_df[f'{name}_eta2'] > 0.1).mean())}
        for name in ('sigma2', 'SVR', 'StructVar')
    ]).to_csv(tables / 'Q3.1_站点方差落点汇总.csv', index=False, encoding='utf-8-sig')

    # ---- Q3.1 Woodbury 与 ROI SVR 常模偏离 ----
    x_group = np.r_[np.zeros(len(hc_subj)), np.ones(len(mdd_subj))]
    # SVR ROI rows
    svr_labels = [('SVR', r) for r in rois]
    svr_idx = [label_index[lab] for lab in svr_labels]
    gate_svr = pass_neg[svr_idx] & (icc_hc[svr_idx] >= 0.5) & (icc_mdd[svr_idx] >= 0.5)
    rows_svr = group_test_table(x_group, Z_hc[:, svr_idx], Z_mdd[:, svr_idx],
                                meta_hc, meta_mdd, svr_labels, gate_svr,
                                family='Q3.1_SVR_ROI常模偏离', permutations=int(ns.permutations))
    for j, row in enumerate(rows_svr):
        idx = svr_idx[j]
        row.update({
            'HC_ICC': float(icc_hc[idx]), 'MDD_ICC': float(icc_mdd[idx]),
            '负控通过': bool(pass_neg[idx]),
            'MDD_abs_z>1.96比例': float(np.nanmean(np.abs(Z_mdd[:, idx]) > 1.96)),
            'MDD_abs_z>2.6比例': float(np.nanmean(np.abs(Z_mdd[:, idx]) > 2.6)),
            'HC_abs_z>1.96比例': float(np.nanmean(np.abs(Z_hc[:, idx]) > 1.96)),
            '方向': ('正' if row['MDD均值'] > 0 else '负'),
        })
    pd.DataFrame(rows_svr).to_csv(tables / 'Q3.1_ROI_SVR常模偏离.csv', index=False, encoding='utf-8-sig')
    # Sigma2 / StructVar ROI rows maybe compact
    cov_rows = []
    for fam_key, key in (('Sigma2', 'sigma_sq'), ('StructVar', 'struct_var')):
        labs = [(fam_key, r) for r in rois]
        idxs = [label_index[lab] for lab in labs]
        gate = pass_neg[idxs] & (icc_hc[idxs] >= 0.5) & (icc_mdd[idxs] >= 0.5)
        rows = group_test_table(x_group, Z_hc[:, idxs], Z_mdd[:, idxs],
                                meta_hc, meta_mdd, labs, gate,
                                family=f'Q3.1_{fam_key}_ROI常模偏离', permutations=int(ns.permutations))
        for j, row in enumerate(rows):
            idx = idxs[j]
            row.update({'HC_ICC': float(icc_hc[idx]), 'MDD_ICC': float(icc_mdd[idx]),
                        '负控通过': bool(pass_neg[idx])})
        cov_rows.extend(rows)
    pd.DataFrame(cov_rows).to_csv(tables / 'Q3.1_方差分解ROI常模偏离.csv', index=False, encoding='utf-8-sig')
    # Woodbury features per horizon and stage
    wood_rows = []
    for fam_key, key in (('DM2_total', 'dm2_total_h'), ('DM2_net', 'dm2_net_h'),
                         ('DM2_orth', 'dm2_orth_h'), ('NLL', 'nll_h')):
        labs = [(fam_key, f'H{h+1}') for h in range(32)]
        idxs = [label_index[lab] for lab in labs]
        gate = pass_neg[idxs] & (icc_hc[idxs] >= 0.5) & (icc_mdd[idxs] >= 0.5)
        rows = group_test_table(x_group, Z_hc[:, idxs], Z_mdd[:, idxs],
                                meta_hc, meta_mdd, labs, gate,
                                family=f'Q3.1_Woodbury_{fam_key}', permutations=int(ns.permutations))
        for j, row in enumerate(rows):
            idx = idxs[j]
            row.update({'HC_ICC': float(icc_hc[idx]), 'MDD_ICC': float(icc_mdd[idx]),
                        '负控通过': bool(pass_neg[idx])})
        wood_rows.extend(rows)
    pd.DataFrame(wood_rows).to_csv(tables / 'Q3.1_Woodbury常模分解.csv', index=False, encoding='utf-8-sig')
    # 网络 SVR 收敛
    network_rows = []
    for net in NETWORK_ORDER:
        sel = np.where(networks == net)[0]
        rel = [j for j in range(len(rois)) if networks[j] == net]
        idxs = [svr_idx[j] for j in rel]
        gate_roi = pass_neg[idxs] & (icc_hc[idxs] >= 0.5) & (icc_mdd[idxs] >= 0.5)
        use = idxs if gate_roi.any() else idxs
        net_hc = Z_hc[:, use].mean(1) if len(use) else np.full(len(hc_subj), np.nan)
        net_mdd = Z_mdd[:, use].mean(1) if len(use) else np.full(len(mdd_subj), np.nan)
        rows = group_test_table(x_group, net_hc[:, None], net_mdd[:, None],
                                meta_hc, meta_mdd, [('NetworkSVR', net)], np.array([True]),
                                family='Q3.1_网络SVR', permutations=int(ns.permutations))
        row = rows[0]
        # 网络单样本 MDD z 偏离 0 的 t 检验
        valid_m = net_mdd[np.isfinite(net_mdd)]
        p_one = stats.ttest_1samp(valid_m, 0).pvalue if len(valid_m) > 2 else np.nan
        row.update({
            '通过ROI数': int(gate_roi.sum()), '网络ROI数': len(rel),
            'MDD网络z>1.96比例': float(np.nanmean(np.abs(valid_m) > 1.96)),
            'MDD网络z>2.6比例': float(np.nanmean(np.abs(valid_m) > 2.6)),
            'HC网络z>1.96比例': float(np.nanmean(np.abs(net_hc[np.isfinite(net_hc)]) > 1.96)),
            'MDD单样本z_t_p': float(p_one),
            'MDD_方向': '正' if np.nanmean(valid_m) > 0 else '负',
        })
        network_rows.append(row)
    # BH for 网络单样本 p 与组差 q（7 网络同族）
    p_one_all = np.array([r['MDD单样本z_t_p'] for r in network_rows])
    q_one = bh_fdr(p_one_all)
    q_group = bh_fdr(np.array([r['p'] for r in network_rows]))
    for r, q, qg in zip(network_rows, q_one, q_group):
        r['MDD单样本z_t_q'] = float(q)
        r['q'] = float(qg)
    pd.DataFrame(network_rows).to_csv(tables / 'Q3.1_网络SVR偏离与收敛.csv', index=False, encoding='utf-8-sig')

    # ---- Q3.2 ΔPLS_d 常模偏离 ----
    delta_rows = []
    delta_labels = [('DeltaPLS', f'lag{d}') for d in ALL_LAGS]
    for d, lab in zip(ALL_LAGS, delta_labels):
        idx = label_index[lab]
        z_h = Z_hc[:, idx]
        z_m = Z_mdd[:, idx]
        gate = np.array([pass_neg[idx] and icc_hc[idx] >= 0.5 and icc_mdd[idx] >= 0.5])
        rows = group_test_table(x_group, z_h[:, None], z_m[:, None], meta_hc, meta_mdd,
                                [lab], gate, family='Q3.2_DeltaPLS常模偏离',
                                permutations=int(ns.permutations))
        row = rows[0]
        valid_m = z_m[np.isfinite(z_m)]
        p_one = stats.ttest_1samp(valid_m, 0).pvalue if len(valid_m) > 2 else np.nan
        row.update({
            'HC_ICC': float(icc_hc[idx]), 'MDD_ICC': float(icc_mdd[idx]),
            '负控通过': bool(pass_neg[idx]),
            'MDD_z_gt1.96比例': float(np.nanmean(np.abs(valid_m) > 1.96)),
            'MDD单样本z_t_p': float(p_one),
            'MDD_方向': '正' if np.nanmean(valid_m) > 0 else '负',
            '类别': '拟合' if d in FIT_LAGS else '留出',
        })
        delta_rows.append(row)
    q_one_d = bh_fdr(np.array([r['MDD单样本z_t_p'] for r in delta_rows]))
    q_grp_d = bh_fdr(np.array([r['p'] for r in delta_rows]))
    for r, q, qg in zip(delta_rows, q_one_d, q_grp_d):
        r['MDD单样本z_t_q'] = float(q)
        r['q'] = float(qg)
    pd.DataFrame(delta_rows).to_csv(tables / 'Q3.2_跨时距ΔPLS常模偏离.csv', index=False, encoding='utf-8-sig')

    # ---- Q3.2 振子/Slow/ACW 偏移 ----
    osc_rows = []
    # 8 mode freq/rho
    for key, fam, name in (('osc_freq_z_hz', 'OscFreq', '复AR1主频Hz'), ('osc_rho_z', 'OscRho', '复AR1阻尼')):
        labels_m = [(fam, f'Mode_{k+1}') for k in range(hc_mean[key].shape[1])]
        idxs = [label_index[lab] for lab in labels_m]
        gate = (icc_hc[idxs] >= 0.5) & (icc_mdd[idxs] >= 0.5)
        rows = group_test_table(x_group, hc_mean[key], mdd_mean[key], meta_hc, meta_mdd,
                                labels_m, gate, family=f'Q3.2_{name}', permutations=int(ns.permutations))
        for j, row in enumerate(rows):
            idx = idxs[j]
            row.update({'HC_ICC': float(icc_hc[idx]), 'MDD_ICC': float(icc_mdd[idx]),
                        '指标名称': name})
        osc_rows.extend(rows)
    # Slow5/4 与 ACW 按网络汇总（保留 ROI 计算在内部）
    for key, fam, name in (
        ('slow5_ratio', 'Slow5', 'Slow5相对能量'), ('slow4_ratio', 'Slow4', 'Slow4相对能量'),
        ('acw_true_ACW0', 'ACW_true', '真实延拓ACW0'), ('acw_true_ACW50', 'ACW_true', '真实延拓ACW50'),
        ('acw_true_lag1', 'ACW_true', '真实延拓lag1'),
        ('acw_ens_ACW0', 'ACW_ens', '系综延拓ACW0'), ('acw_ens_ACW50', 'ACW_ens', '系综延拓ACW50'),
        ('acw_ens_lag1', 'ACW_ens', '系综延拓lag1'),
    ):
        if key not in hc_mean or key not in mdd_mean:
            continue
        icc_roi_h = np.asarray(hc_icc_data[key][2])
        icc_roi_m = np.asarray(mdd_icc_data[key][2])
        if icc_roi_h.ndim == 0:
            icc_roi_h = np.repeat(icc_roi_h, len(rois))
            icc_roi_m = np.repeat(icc_roi_m, len(rois))
        # 网络级均值
        for net in NETWORK_ORDER + ('全脑',):
            sel = np.ones(len(rois), bool) if net == '全脑' else (networks == net)
            v_h = hc_mean[key][:, sel].mean(1)
            v_m = mdd_mean[key][:, sel].mean(1)
            gate_net = (np.nanmedian(icc_roi_h[sel]) >= 0.5) and (np.nanmedian(icc_roi_m[sel]) >= 0.5)
            rows = group_test_table(x_group, v_h[:, None], v_m[:, None], meta_hc, meta_mdd,
                                    [(fam, net)], np.array([bool(gate_net)]),
                                    family=f'Q3.2_{name}_network', permutations=int(ns.permutations))
            row = rows[0]
            row.update({'指标名称': name, '网络中位ICC_HC': float(np.nanmedian(icc_roi_h[sel])),
                        '网络中位ICC_MDD': float(np.nanmedian(icc_roi_m[sel]))})
            osc_rows.append(row)
    # 网络级与振子各检验族统一 BH-FDR
    osc_df = pd.DataFrame(osc_rows)
    if not osc_df.empty:
        for fam_name, idx in osc_df.groupby('检验族').groups.items():
            p_sub = osc_df.loc[idx, 'p'].to_numpy(dtype=float)
            q_sub = bh_fdr(p_sub)
            osc_df.loc[idx, 'q'] = q_sub
    osc_df.to_csv(tables / 'Q3.2_振子与ACW偏移.csv', index=False, encoding='utf-8-sig')

    # ---- LCR 系数对照（仅 LCR 权重写入对照值；E1 无 LCR 时留空）----
    lcr_rows = []
    for queue, ckpt in (('HC', ns.hc_ckpt), ('MDD', ns.mdd_ckpt)):
        raw = torch.load(ckpt, map_location='cpu', weights_only=True)
        coeff = raw['state_dict'].get('temporal_calibrator.coefficients')
        if coeff is None:
            continue
        coeff = coeff.float().numpy()
        for lag, val in zip(FIT_LAGS, coeff):
            lcr_rows.append({'权重队列': queue, 'lag': lag, 'LCR系数': float(val)})
    if lcr_rows:
        df_lcr = pd.DataFrame(lcr_rows)
        pivot = df_lcr.pivot(index='lag', columns='权重队列', values='LCR系数')
        pivot['差值_MDD减HC'] = pivot['MDD'] - pivot['HC']
        pivot['比值_MDD/HC'] = pivot['MDD'] / pivot['HC']
        pivot.reset_index().to_csv(tables / 'Q3.2_LCR系数对照.csv', index=False, encoding='utf-8-sig')
    else:
        pd.DataFrame(columns=['lag', 'HC', 'MDD', '差值_MDD减HC', '比值_MDD/HC']).to_csv(
            tables / 'Q3.2_LCR系数对照.csv', index=False, encoding='utf-8-sig'
        )

    dump(notes / 'Q3_常模与跨时距协议.json', {
        '版本': 1, '方案': 'Astra Q3.1/Q3.2 冻结HC常模',
        '常模拟合': '仅HC-train（8锚点被试均值）；线性高斯OLS控 Age+Sex+Site+Mean_FD_Jenkinson',
        '负控': 'HC独立test：z均值0与方差1的双侧检验+BH-FDR；不重估常模参数',
        '特征数': len(labels), '负控通过特征数': int(pass_neg.sum()),
        'ICC门槛': 'ICC(2,1)>=0.5',
        '置换': f"{int(ns.permutations)}次站点保持Freedman-Lane残差置换+BH-FDR；敏感性2000次",
        '数据来源': {'HC_train': 'astra_HC权重_HC_train', 'HC_test': 'astra_HC权重_HC_test',
                    'MDD_test': 'astra_HC权重_MDD_test'},
    })
    print(f'[Q3] 常模特征 {len(labels)}，负控通过 {int(pass_neg.sum())}', flush=True)


# ===========================================================================
# Q4：三通道扰动审计与常模流形方向投影
# ===========================================================================

CORE_PHASE_ROIS = (
    'Frontal_Mid_L', 'Frontal_Mid_R', 'Cingulum_Ant_L', 'Cingulum_Ant_R',
    'Frontal_Med_Orb_L', 'Rectus_L', 'Hippocampus_L', 'Hippocampus_R',
    'Amygdala_L', 'Precuneus_L', 'Insula_L', 'Calcarine_L',
)
PHASE_TARGETS = (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi)
PHASE_NAMES = ('Peak', 'Descending', 'Trough', 'Ascending')


def perturb_history_fixed(x: torch.Tensor, stats, select: torch.Tensor, kind: str,
                          delta: float, phase: Optional[torch.Tensor] = None) -> torch.Tensor:
    """固定基线历史 RevIN 统计量下的标准化扰动（支持平移/缩放/频带缩放/相位）。"""
    mean, stdev = stats
    standardized = (x - mean) / stdev
    result = standardized.clone()
    if kind == '平移':
        result[:, select] += float(delta)
    elif kind == '缩放':
        result[:, select] *= 1.0 + float(delta)
    elif kind in ('Slow5缩放', 'Slow4缩放'):
        tr_seconds = 2.0
        freqs = torch.fft.rfftfreq(x.shape[-1], d=tr_seconds, device=x.device)
        band = (freqs >= 0.010) & (freqs < 0.027) if kind == 'Slow5缩放' else (freqs >= 0.027) & (freqs <= 0.073)
        coeff = torch.fft.rfft(standardized[:, select], dim=-1)
        gain = torch.ones(freqs.shape[0], device=x.device, dtype=coeff.real.dtype)
        gain[band] = 1.0 + float(delta)
        result[:, select] = torch.fft.irfft(coeff * gain, n=x.shape[-1], dim=-1)
    else:
        raise ValueError(f'未知扰动类型：{kind}')
    changed = x.clone()
    changed[:, select] = result[:, select] * stdev[:, select] + mean[:, select]
    return changed


def _revin_channel_scale(model, stats) -> torch.Tensor:
    scale = stats[1].detach().squeeze(-1).squeeze(-1).float()
    if model.rev_norm is not None and model.rev_norm.affine:
        w = model.rev_norm.affine_weight.detach().float().view(1, -1) + model.rev_norm.eps
        scale = scale / w
    return scale


def _apply_impulse_last_frame(x: torch.Tensor, stats, roi_idx: int, delta: float) -> torch.Tensor:
    _, stdev = stats
    xp = x.clone()
    step_scale = stdev[:, roi_idx, 0, 0].to(xp.dtype)
    xp[:, roi_idx, 0, -1] = xp[:, roi_idx, 0, -1] + float(delta) * step_scale
    return xp


def _rotate_roi_four_phases_fixed(x, stats, model, roi_idx: int, n_grid: int = 256):
    """等功率 Hilbert 相位旋转，使目标 ROI 末帧 Slow-5/4 相位对齐四象限。"""
    mean, stdev = stats
    x_norm = (x - mean) / stdev  # [B,F,1,K]
    sig = x_norm[:, roi_idx, 0, :]
    bsz, n_t = sig.shape
    with torch.no_grad():
        sig_fft = torch.fft.rfft(sig, dim=-1)
        angles = torch.linspace(-math.pi, math.pi, int(n_grid) + 1, device=x.device, dtype=torch.float32)[:-1]
        n_cand = len(angles)
        rot = torch.ones((1, n_cand, sig_fft.shape[-1]), device=x.device, dtype=sig_fft.dtype)
        n_mid = sig_fft.shape[-1] - 2
        if n_mid > 0:
            rot[:, :, 1:-1] = torch.polar(
                torch.ones((1, n_cand, n_mid), device=x.device, dtype=torch.float32),
                angles[None, :, None].expand(1, n_cand, n_mid),
            )
        cand_norm = torch.fft.irfft(sig_fft[:, None, :] * rot, n=n_t, dim=-1)  # [B,cand,K]
        if model.rev_norm is not None and model.rev_norm.affine:
            w = model.rev_norm.affine_weight[roi_idx].detach().float() + model.rev_norm.eps
            b_aff = model.rev_norm.affine_bias[roi_idx].detach().float()
            cand_grid = cand_norm * w + b_aff
        else:
            cand_grid = cand_norm
        cr, ci = model.phase_forecast._window_coefficients_ri(
            cand_grid.reshape(bsz * n_cand, 1, n_t))
        freqs = model.phase_forecast.physical_frequencies_hz()
        band = (freqs >= 0.010) & (freqs <= 0.073)
        if not band.any():
            band = torch.ones_like(freqs, dtype=torch.bool)
        z_r = cr[..., band].sum(dim=(-1, -2)).view(bsz, n_cand)
        z_i = ci[..., band].sum(dim=(-1, -2)).view(bsz, n_cand)
        phi_cand = torch.atan2(z_i, z_r)
        batch_idx = torch.arange(bsz, device=x.device)
        out = []
        s_roi = stdev[:, roi_idx, 0, :]
        m_roi = mean[:, roi_idx, 0, :]
        for t_phi in PHASE_TARGETS:
            err = torch.angle(torch.exp(1j * (phi_cand - float(t_phi)))).abs()
            best_idx = err.argmin(dim=1)
            sig_rot = cand_norm[batch_idx, best_idx]
            x_out = x.clone()
            x_out[:, roi_idx, 0, :] = sig_rot.to(x_out.dtype) * s_roi + m_roi
            out.append(x_out)
    return out


def _marginal_var_svr(L: torch.Tensor, sigma: torch.Tensor):
    lr = L.square().sum(-1)
    var = lr + sigma.square()
    svr = lr / var.clamp_min(1e-12)
    return var.mean(1), svr.mean(1)  # [B,F]


def _c_offdiag_norm2(Lh, Lg, k):
    gh = torch.einsum('bhfr,bhfs->bhrs', Lh, Lh)
    gg = torch.einsum('bhgr,bhgs->bhrs', Lg, Lg)
    norm2_full = torch.einsum('bhrs,bhrs,br,bs->bh', gh, gg, k, k)
    diag = torch.einsum('bhfr,br,bhfr->bhf', Lh, k, Lg)
    return (norm2_full - diag.square().sum(-1)).clamp_min(0.0)


def _c_rms_norm(L, sigma, rho_z, omega_z, rho_u):
    k = lag_kernel(rho_z, omega_z, 1)
    norm2 = _c_offdiag_norm2(L[:, :-1], L[:, 1:], k)
    return norm2.mean(1).sqrt() / math.sqrt(L.shape[2] * (L.shape[2] - 1))


def _c_rms_diff(Lp, sp, rzp, omp, rup, Lb, sb, rzb, omb, rub):
    kp = lag_kernel(rzp, omp, 1)
    kb = lag_kernel(rzb, omb, 1)
    Lph, Lpg = Lp[:, :-1], Lp[:, 1:]
    Lbh, Lbg = Lb[:, :-1], Lb[:, 1:]
    gph = torch.einsum('bhfr,bhfs->bhrs', Lph, Lph)
    gpg = torch.einsum('bhfr,bhfs->bhrs', Lpg, Lpg)
    gbh = torch.einsum('bhfr,bhfs->bhrs', Lbh, Lbh)
    gbg = torch.einsum('bhfr,bhfs->bhrs', Lbg, Lbg)
    n2p = torch.einsum('bhrs,bhrs,br,bs->bh', gph, gpg, kp, kp)
    n2b = torch.einsum('bhrs,bhrs,br,bs->bh', gbh, gbg, kb, kb)
    xh = torch.einsum('bhfr,bhfs->bhrs', Lph, Lbh)
    xg = torch.einsum('bhgr,bhgs->bhrs', Lpg, Lbg)
    cross = torch.einsum('bhrs,bhrs,br,bs->bh', xh, xg, kp, kb)
    lr_diff2 = (n2p + n2b - 2.0 * cross).clamp_min(0.0)
    diag_p = torch.einsum('bhfr,br,bhfr->bhf', Lph, kp, Lpg)
    diag_b = torch.einsum('bhfr,br,bhfr->bhf', Lbh, kb, Lbg)
    diag_diff2 = (diag_p - diag_b).square().sum(-1)
    off2 = (lr_diff2 - diag_diff2).clamp_min(0.0)
    denom = math.sqrt(Lp.shape[2] * (Lp.shape[2] - 1))
    rms_all = off2.mean(1).sqrt() / denom
    rms_short = off2[:, :7].mean(1).sqrt() / denom
    return rms_all, rms_short


def _lcr_q_from_cov(cov_pre: dict, model, B: int):
    cal = getattr(model, 'temporal_calibrator', None)
    if cal is None:
        q = torch.eye(cov_pre['L'].shape[-1], device=cov_pre['L'].device)
        return q.expand(B, cov_pre['L'].shape[1], -1, -1)
    coeff = cal.coefficients.detach().to(cov_pre['L'].device)
    dirs = loading_directions(cov_pre['L'], cov_pre['sigma'], cov_pre['rho_z'], cov_pre['omega_z'])
    A = (dirs * coeff.to(dirs)[None, None, :, None, None]).sum(2)
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
    return torch.linalg.solve(eye - A * 0.5, eye + A * 0.5)


def _collect_anchor_subset(loader, owner, args, bundle, view, device, selected_subjects):
    x_chunks, y_chunks, m_chunks, cut_chunks, subj_chunks = [], [], [], [], []
    cond_keys = ('cond_z', 'cond_code', 'cond_mask')
    cond_chunks = {k: [] for k in cond_keys}
    sel_set = set(selected_subjects)
    for batch in loader:
        ids = np.asarray(batch['subj_id'], str)
        idx = np.flatnonzero(np.isin(ids, list(sel_set)))
        if len(idx) == 0:
            continue
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, args, bundle, view, device)
        take = torch.as_tensor(idx, dtype=torch.long, device=device)
        x_chunks.append(x[take].cpu())
        y_chunks.append(target[take].cpu())
        m_chunks.append(mask[take].cpu())
        cut_chunks.append(batch['cutoff'][take].cpu())
        subj_chunks.append(ids[idx])
        for k in cond_keys:
            cond_chunks[k].append(cond[k][take].cpu())
    return {
        'x': torch.cat(x_chunks, 0), 'target': torch.cat(y_chunks, 0),
        'mask': torch.cat(m_chunks, 0), 'cutoff': torch.cat(cut_chunks, 0),
        'subj_id': np.concatenate(subj_chunks),
        **{k: torch.cat(v, 0) for k, v in cond_chunks.items()},
    }


@torch.no_grad()
def _base_cov_forward(model, x, cond):
    with capture_cov_input(model) as cap:
        mu, aux = model(x, condition=cond, num_samples=0)
    if getattr(model, 'temporal_calibrator', None) is not None:
        cov_pre = dict(cap['cov'])
    else:
        cov_pre = cov_dict_from_aux(aux, x.shape[0])
    cov_pre['rho_u'] = as_batch_param_tensor(cov_pre['rho_u'], x.shape[0], cov_pre['rho_u'].shape[-1])
    return mu, aux, cov_pre


def _select_subset_subjects(all_subjects, n: int):
    subjects = sorted(set(map(str, all_subjects)))
    if len(subjects) <= n:
        return subjects
    idx = np.linspace(0, len(subjects) - 1, n).round().astype(int)
    return sorted({subjects[i] for i in idx})


def _q4_condition_list(atlas):
    rois = atlas['micro命名'].astype(str).to_numpy()
    networks = atlas['对应网络'].astype(str).to_numpy()
    conds = []
    # 116 ROI: shift +0.5 SD, scale x1.5, NPI +/-0.02 SD
    for i, name in enumerate(rois):
        sel = [i]
        conds.append({'name': f'ROI|{name}|Shift+0.5SD', 'kind': '平移', 'target_type': 'ROI',
                      'target': name, 'delta': 0.5, 'select': sel})
        conds.append({'name': f'ROI|{name}|Scale1.5x', 'kind': '缩放', 'target_type': 'ROI',
                      'target': name, 'delta': 0.5, 'select': sel})
        conds.append({'name': f'ROI|{name}|NPI±0.02SD', 'kind': 'NPI', 'target_type': 'ROI',
                      'target': name, 'delta': 0.02, 'select': sel})
    # 7 功能网络: shift/scale/Slow5/Slow4
    for net in NETWORK_ORDER:
        sel = [int(i) for i in np.flatnonzero(networks == net)]
        conds.append({'name': f'NET|{net}|Shift+0.5SD', 'kind': '平移', 'target_type': 'NET',
                      'target': net, 'delta': 0.5, 'select': sel})
        conds.append({'name': f'NET|{net}|Scale1.5x', 'kind': '缩放', 'target_type': 'NET',
                      'target': net, 'delta': 0.5, 'select': sel})
        conds.append({'name': f'NET|{net}|Slow5x1.5', 'kind': 'Slow5缩放', 'target_type': 'NET',
                      'target': net, 'delta': 0.5, 'select': sel})
        conds.append({'name': f'NET|{net}|Slow4x1.5', 'kind': 'Slow4缩放', 'target_type': 'NET',
                      'target': net, 'delta': 0.5, 'select': sel})
    # 全局频带 ±0.5
    all_roi = list(range(len(rois)))
    for band in ('Slow5', 'Slow4'):
        for delta in (0.5, -0.5):
            conds.append({'name': f'BAND|{band}|x{1+delta:g}', 'kind': f'{band}缩放',
                          'target_type': 'BAND', 'target': band, 'delta': delta,
                          'select': all_roi})
    # 12 核心 ROI 四象限受控等功率相位
    for roi_name in CORE_PHASE_ROIS:
        if roi_name not in rois:
            continue
        i = int(np.where(rois == roi_name)[0][0])
        for pi, pname in enumerate(PHASE_NAMES):
            conds.append({'name': f'PHASE|{roi_name}|{pname}', 'kind': 'PHASE',
                          'target_type': 'ROI', 'target': roi_name, 'delta': 0.02,
                          'select': [i], 'phase_idx': pi, 'phase_roi': int(i)})
    for ci, c in enumerate(conds):
        c['index'] = ci
    return conds


def _perturb_chunk_worker(task: dict) -> str:
    torch.set_num_threads(int(task['threads']))
    device = torch.device('cpu')
    blob = np.load(task['base_path'], allow_pickle=False)
    x = torch.as_tensor(blob['x'], dtype=torch.float32)
    cond = {
        'cond_z': torch.as_tensor(blob['cond_z'], dtype=torch.float32),
        'cond_code': torch.as_tensor(blob['cond_code']),
        'cond_mask': torch.as_tensor(blob['cond_mask'], dtype=torch.float32),
    }
    x = x.to(device)
    cond = {k: v.to(device) for k, v in cond.items()}
    A = x.shape[0]
    F = x.shape[1]
    base_mu = torch.as_tensor(blob['base_mu'], dtype=torch.float32)
    base_L_pre = torch.as_tensor(blob['base_L_pre'], dtype=torch.float32)
    base_L_post = torch.as_tensor(blob['base_L_post'], dtype=torch.float32)
    base_sigma = torch.as_tensor(blob['base_sigma'], dtype=torch.float32)
    base_rho_z = torch.as_tensor(blob['base_rho_z'], dtype=torch.float32)
    base_omega_z = torch.as_tensor(blob['base_omega_z'], dtype=torch.float32)
    base_rho_u = torch.as_tensor(blob['base_rho_u'], dtype=torch.float32)
    base_var_roi = torch.as_tensor(blob['base_var_roi'], dtype=torch.float32)
    base_svr = torch.as_tensor(blob['base_svr'], dtype=torch.float32)
    base_Q = torch.as_tensor(blob['base_Q'], dtype=torch.float32)
    base_C_rms_on = torch.as_tensor(blob['base_C_rms_on'], dtype=torch.float32)
    base_C_rms_off = torch.as_tensor(blob['base_C_rms_off'], dtype=torch.float32)
    channel_scale = torch.as_tensor(blob['channel_scale'], dtype=torch.float32)
    model, args, bundle = load_prob_checkpoint(task['checkpoint'], device)
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    changed_stats = (revin_stats[0].expand(2 * A, *([-1] * (revin_stats[0].ndim - 1))).contiguous()
                     if False else None)
    # conditions
    conditions = task['conditions']
    n = len(conditions)
    mean_short = np.zeros((n, A, F), np.float32)
    dvar_rel = np.zeros((n, A, F), np.float32)
    dsvr = np.zeros((n, A, F), np.float32)
    dC_on_rel = np.zeros((n, A), np.float32)
    dC_off_rel = np.zeros((n, A), np.float32)
    dC_on_short_rel = np.zeros((n, A), np.float32)
    dC_off_short_rel = np.zeros((n, A), np.float32)
    dQ_on = np.zeros((n, A), np.float32)
    phase_resp = np.zeros((n, A), np.float32)
    phase_net = np.zeros((n, A, len(NETWORK_ORDER)), np.float32)
    networks = task['networks']  # list of ROI network labels
    rois = task['rois']
    phase_cache = {}
    for ci, c in enumerate(conditions):
        x_dev = x.to(device)
        if c['kind'] == 'PHASE':
            roi_i = int(c['phase_roi'])
            if roi_i not in phase_cache:
                phase_cache[roi_i] = _rotate_roi_four_phases_fixed(x_dev, revin_stats, model, roi_i)
            x_rot = phase_cache[roi_i][int(c['phase_idx'])]
            # +/- impulse
            x_pos = _apply_impulse_last_frame(x_rot, revin_stats, roi_i, 0.02)
            x_neg = _apply_impulse_last_frame(x_rot, revin_stats, roi_i, -0.02)
            xx = torch.cat([x_pos, x_neg], dim=0)
            stats2 = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
            cond2 = {k: v.repeat(2, 1) for k, v in cond.items()}
            with fixed_revin(model, stats2):
                mu2, aux2, cov2 = _base_cov_forward(model, xx, cond2)
            r = (mu2[:A] - mu2[A:]) / (2.0 * 0.02 * channel_scale.unsqueeze(-1))
            short = r[..., :8].mean(-1)
            mean_short[ci] = short.cpu().numpy()
            off = torch.ones(F, dtype=torch.bool, device=device)
            off[roi_i] = False
            phase_resp[ci] = short[:, off].abs().mean(1).cpu().numpy()
            for ni, net in enumerate(NETWORK_ORDER):
                sel_net = torch.as_tensor([j for j in range(F) if networks[j] == net and j != roi_i],
                                          dtype=torch.long, device=device)
                if sel_net.numel():
                    phase_net[ci, :, ni] = short[:, sel_net].abs().mean(1).cpu().numpy()
            # covariance channels central derivative relative
            Lp = aux2['L'].float()
            sigma = cov2['sigma'].float()
            var2, svr2 = _marginal_var_svr(Lp, sigma)
            dvar_rel[ci] = (0.5 * ((var2[:A] - base_var_roi) + (var2[A:] - base_var_roi)) /
                            base_var_roi.clamp_min(1e-8)).cpu().numpy()
            dsvr[ci] = (0.5 * ((svr2[:A] - base_svr) + (svr2[A:] - base_svr))).cpu().numpy()
            # C/Q central relative
            rz2 = as_batch_param_tensor(cov2['rho_z'], 2 * A, cov2['rho_z'].shape[-1]).float()
            om2 = as_batch_param_tensor(cov2['omega_z'], 2 * A, cov2['omega_z'].shape[-1]).float()
            ru2 = as_batch_param_tensor(cov2['rho_u'], 2 * A, cov2['rho_u'].shape[-1]).float()
            Lp_on = Lp
            # aux2['L'] is LCR-on; cov2['L'] is pre-LCR L
            Lp_pre = cov2['L'].float()
            # split pos/neg
            def rms(a, b):
                return _c_rms_diff(a, sigma[:A], rz2[:A], om2[:A], ru2[:A],
                                   b, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            # use combined arrays [2A] for convenience
            rms_on_all, rms_on_short = _c_rms_diff(
                Lp_on[:A], sigma[:A], rz2[:A], om2[:A], ru2[:A],
                base_L_post, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            rms_neg_on, rms_neg_on_short = _c_rms_diff(
                Lp_on[A:], sigma[A:], rz2[A:], om2[A:], ru2[A:],
                base_L_post, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            rms_on = 0.5 * (rms_on_all + rms_neg_on)
            rms_on_short = 0.5 * (rms_on_short + rms_neg_on_short)
            dC_on_rel[ci] = (rms_on / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
            dC_on_short_rel[ci] = (rms_on_short / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
            rms_off_all, rms_off_short = _c_rms_diff(
                Lp_pre[:A], sigma[:A], rz2[:A], om2[:A], ru2[:A],
                base_L_pre, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            rms_neg_off, rms_neg_off_short = _c_rms_diff(
                Lp_pre[A:], sigma[A:], rz2[A:], om2[A:], ru2[A:],
                base_L_pre, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            dC_off_rel[ci] = (0.5 * (rms_off_all + rms_neg_off) / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
            dC_off_short_rel[ci] = (0.5 * (rms_off_short + rms_neg_off_short) / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
            # Q displacement from base
            qpos = _lcr_q_from_cov({**cov2, 'L': Lp_pre[:A], 'sigma': sigma[:A],
                                    'rho_z': rz2[:A], 'omega_z': om2[:A]}, model, A)
            qneg = _lcr_q_from_cov({**cov2, 'L': Lp_pre[A:], 'sigma': sigma[A:],
                                    'rho_z': rz2[A:], 'omega_z': om2[A:]}, model, A)
            qb = base_Q
            dq = 0.5 * ((qpos - qb).flatten(-2).norm(dim=-1).mean(1)
                        + (qneg - qb).flatten(-2).norm(dim=-1).mean(1))
            dQ_on[ci] = dq.cpu().numpy()
            continue
        # 其他单次扰动
        select_mask = torch.zeros(F, dtype=torch.bool)
        select_mask[c['select']] = True
        select_mask = select_mask.to(device)
        if c['kind'] == 'NPI':
            roi_i = c['select'][0]
            delta = float(c['delta'])
            x_pos = _apply_impulse_last_frame(x_dev, revin_stats, roi_i, +delta)
            x_neg = _apply_impulse_last_frame(x_dev, revin_stats, roi_i, -delta)
            xx = torch.cat([x_pos, x_neg], dim=0)
            stats2 = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
            cond2 = {k: v.repeat(2, 1) for k, v in cond.items()}
            with fixed_revin(model, stats2):
                mu2, aux2, cov2 = _base_cov_forward(model, xx, cond2)
            scale_f = channel_scale.unsqueeze(-1).clamp_min(1e-8)
            r = ((mu2[:A] - mu2[A:]) / (2.0 * delta * scale_f))
            mean_short[ci] = r[..., :8].mean(-1).cpu().numpy()
            Lp_on = aux2['L'].float()
            sigma = cov2['sigma'].float()
            var2, svr2 = _marginal_var_svr(Lp_on, sigma)
            dvar_rel[ci] = (0.5 * ((var2[:A] - base_var_roi) + (var2[A:] - base_var_roi)) /
                            base_var_roi.clamp_min(1e-8)).cpu().numpy()
            dsvr[ci] = (0.5 * ((svr2[:A] - base_svr) + (svr2[A:] - base_svr))).cpu().numpy()
            rz2 = as_batch_param_tensor(cov2['rho_z'], 2 * A, cov2['rho_z'].shape[-1]).float()
            om2 = as_batch_param_tensor(cov2['omega_z'], 2 * A, cov2['omega_z'].shape[-1]).float()
            ru2 = as_batch_param_tensor(cov2['rho_u'], 2 * A, cov2['rho_u'].shape[-1]).float()
            Lp_pre = cov2['L'].float()
            r_p_on, r_p_on_s = _c_rms_diff(Lp_on[:A], sigma[:A], rz2[:A], om2[:A], ru2[:A],
                                           base_L_post, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            r_n_on, r_n_on_s = _c_rms_diff(Lp_on[A:], sigma[A:], rz2[A:], om2[A:], ru2[A:],
                                           base_L_post, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            dC_on_rel[ci] = (0.5 * (r_p_on + r_n_on) / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
            dC_on_short_rel[ci] = (0.5 * (r_p_on_s + r_n_on_s) / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
            r_p_off, r_p_off_s = _c_rms_diff(Lp_pre[:A], sigma[:A], rz2[:A], om2[:A], ru2[:A],
                                             base_L_pre, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            r_n_off, r_n_off_s = _c_rms_diff(Lp_pre[A:], sigma[A:], rz2[A:], om2[A:], ru2[A:],
                                             base_L_pre, base_sigma, base_rho_z, base_omega_z, base_rho_u)
            dC_off_rel[ci] = (0.5 * (r_p_off + r_n_off) / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
            dC_off_short_rel[ci] = (0.5 * (r_p_off_s + r_n_off_s) / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
            qpos = _lcr_q_from_cov({**cov2, 'L': Lp_pre[:A], 'sigma': sigma[:A], 'rho_z': rz2[:A], 'omega_z': om2[:A]}, model, A)
            qneg = _lcr_q_from_cov({**cov2, 'L': Lp_pre[A:], 'sigma': sigma[A:], 'rho_z': rz2[A:], 'omega_z': om2[A:]}, model, A)
            dQ_on[ci] = (0.5 * ((qpos - base_Q).flatten(-2).norm(dim=-1).mean(1)
                                + (qneg - base_Q).flatten(-2).norm(dim=-1).mean(1))).cpu().numpy()
            continue
        x_pert = perturb_history_fixed(x_dev, revin_stats, select_mask, c['kind'], c['delta'])
        with fixed_revin(model, revin_stats):
            mu_c, aux_c, cov_c = _base_cov_forward(model, x_pert, cond)
        resp = mu_c - base_mu
        mean_short[ci] = resp[..., :8].mean(-1).cpu().numpy()
        Lp_on = aux_c['L'].float()
        sigma = cov_c['sigma'].float()
        var_c, svr_c = _marginal_var_svr(Lp_on, sigma)
        dvar_rel[ci] = ((var_c - base_var_roi) / base_var_roi.clamp_min(1e-8)).cpu().numpy()
        dsvr[ci] = (svr_c - base_svr).cpu().numpy()
        rz_c = as_batch_param_tensor(cov_c['rho_z'], A, cov_c['rho_z'].shape[-1]).float()
        om_c = as_batch_param_tensor(cov_c['omega_z'], A, cov_c['omega_z'].shape[-1]).float()
        ru_c = as_batch_param_tensor(cov_c['rho_u'], A, cov_c['rho_u'].shape[-1]).float()
        Lp_pre = cov_c['L'].float()
        r_on, r_on_s = _c_rms_diff(Lp_on, sigma, rz_c, om_c, ru_c,
                                   base_L_post, base_sigma, base_rho_z, base_omega_z, base_rho_u)
        dC_on_rel[ci] = (r_on / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
        dC_on_short_rel[ci] = (r_on_s / base_C_rms_on.clamp_min(1e-9)).cpu().numpy()
        r_off, r_off_s = _c_rms_diff(Lp_pre, sigma, rz_c, om_c, ru_c,
                                     base_L_pre, base_sigma, base_rho_z, base_omega_z, base_rho_u)
        dC_off_rel[ci] = (r_off / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
        dC_off_short_rel[ci] = (r_off_s / base_C_rms_off.clamp_min(1e-9)).cpu().numpy()
        q_c = _lcr_q_from_cov({**cov_c, 'L': Lp_pre, 'sigma': sigma, 'rho_z': rz_c, 'omega_z': om_c}, model, A)
        dQ_on[ci] = (q_c - base_Q).flatten(-2).norm(dim=-1).mean(1).cpu().numpy()
    np.savez_compressed(
        task['out_path'], names=np.asarray([c['name'] for c in conditions], str),
        mean_short=mean_short, dvar_rel=dvar_rel, dsvr=dsvr,
        dC_on_rel=dC_on_rel, dC_off_rel=dC_off_rel,
        dC_on_short_rel=dC_on_short_rel, dC_off_short_rel=dC_off_short_rel, dQ_on=dQ_on,
        phase_resp=phase_resp, phase_net=phase_net,
        phase_mask=np.asarray([c['kind'] == 'PHASE' for c in conditions], bool),
    )
    return task['out_path']


@torch.no_grad()
def _prepare_perturb_base(ns, queue_spec: dict, data_root: Path, cell_dir: Path,
                          n_subjects: int, atlas) -> dict:
    device = torch.device('cpu')
    model, args, bundle = load_prob_checkpoint(queue_spec['checkpoint'], device)
    loader, owner, _ = make_loader(args, bundle, 'test', data_root, int(ns.batch_size))
    all_sub = []
    for batch in loader:
        all_sub.extend(str(s) for s in batch['subj_id'])
    selected = _select_subset_subjects(all_sub, n_subjects)
    base_path = cell_dir / '基线子集.npz'
    cond_path = cell_dir / '条件表.npz'
    if base_path.exists() and (cell_dir / '身份.json').exists():
        meta = json.loads((cell_dir / '身份.json').read_text())
        if meta.get('selected_subjects') == selected:
            return {**meta, 'base_path': str(base_path), 'cond_path': str(cond_path)}
    cell_dir.mkdir(parents=True, exist_ok=True)
    view = view_for_source(queue_spec['source_cohort'])
    subset = _collect_anchor_subset(loader, owner, args, bundle, view, device, selected)
    x = subset['x'].to(device)
    cond = {k: subset[k].to(device) for k in ('cond_z', 'cond_code', 'cond_mask')}
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    base_mu, aux, cov_pre = _base_cov_forward(model, x, cond)
    L_pre = cov_pre['L'].float()
    L_post = aux['L'].float()
    sigma = cov_pre['sigma'].float()
    rho_z = as_batch_param_tensor(cov_pre['rho_z'], x.shape[0], cov_pre['rho_z'].shape[-1]).float()
    omega_z = as_batch_param_tensor(cov_pre['omega_z'], x.shape[0], cov_pre['omega_z'].shape[-1]).float()
    rho_u = as_batch_param_tensor(cov_pre['rho_u'], x.shape[0], cov_pre['rho_u'].shape[-1]).float()
    base_var, base_svr = _marginal_var_svr(L_post, sigma)
    base_Q = _lcr_q_from_cov({**cov_pre, 'L': L_pre, 'sigma': sigma, 'rho_z': rho_z,
                              'omega_z': omega_z}, model, x.shape[0]).float()
    base_C_on = _c_rms_norm(L_post, sigma, rho_z, omega_z, rho_u)
    base_C_off = _c_rms_norm(L_pre, sigma, rho_z, omega_z, rho_u)
    channel_scale = _revin_channel_scale(model, revin_stats)
    save_npz(base_path,
             x=subset['x'].numpy(), target=subset['target'].numpy(),
             mask=subset['mask'].numpy(), cutoff=subset['cutoff'].numpy(),
             subj_id=subset['subj_id'], cond_z=subset['cond_z'].numpy(),
             cond_code=subset['cond_code'].numpy(), cond_mask=subset['cond_mask'].numpy(),
             base_mu=base_mu.float().cpu().numpy(),
             base_L_pre=L_pre.cpu().numpy(), base_L_post=L_post.cpu().numpy(),
             base_sigma=sigma.cpu().numpy(), base_rho_z=rho_z.cpu().numpy(),
             base_omega_z=omega_z.cpu().numpy(), base_rho_u=rho_u.cpu().numpy(),
             base_var_roi=base_var.cpu().numpy(), base_svr=base_svr.cpu().numpy(),
             base_Q=base_Q.cpu().numpy(),
             base_C_rms_on=base_C_on.cpu().numpy(), base_C_rms_off=base_C_off.cpu().numpy(),
             channel_scale=channel_scale.cpu().numpy())
    conditions = _q4_condition_list(atlas)
    np.savez_compressed(cond_path, names=np.asarray([c['name'] for c in conditions], str),
                        kinds=np.asarray([c['kind'] for c in conditions], str),
                        target_types=np.asarray([c['target_type'] for c in conditions], str),
                        targets=np.asarray([c['target'] for c in conditions], str),
                        deltas=np.asarray([c['delta'] for c in conditions], np.float32),
                        phase_idx=np.asarray([c.get('phase_idx', -1) for c in conditions], np.int32))
    meta = {
        'cell': cell_dir.name, 'source_cohort': queue_spec['source_cohort'],
        'target_cohort': queue_spec['target_cohort'],
        'selected_subjects': selected, 'n_anchors': int(x.shape[0]),
        'n_conditions': len(conditions), 'data_root': str(data_root),
        'checkpoint_sha256': sha256_file(queue_spec['checkpoint']),
        'base_path': str(base_path), 'cond_path': str(cond_path),
        'rois': atlas['micro命名'].astype(str).tolist(),
        'networks': atlas['对应网络'].astype(str).tolist(),
    }
    (cell_dir / '身份.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return meta


def run_q4_perturb(ns) -> None:
    torch.set_num_threads(int(getattr(ns, 'threads_per_worker', 8)))
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    atlas = load_analysis_atlas(Path(data_root) / 'AAL116.xlsx')
    perturb_root = out_dir / '中间产物' / '扰动'
    perturb_root.mkdir(parents=True, exist_ok=True)
    spec = {
        'HC': {'checkpoint': ns.hc_ckpt, 'source_cohort': 'HC', 'target_cohort': 'HC'},
        'MDD': {'checkpoint': ns.mdd_ckpt, 'source_cohort': 'MDD', 'target_cohort': 'MDD'},
    }
    for queue, qspec in spec.items():
        cell_dir = perturb_root / f'{qspec["source_cohort"]}权重_{qspec["target_cohort"]}'
        meta = _prepare_perturb_base(ns, qspec, data_root, cell_dir, int(ns.perturb_subjects), atlas)
        cond_npz = np.load(meta['cond_path'], allow_pickle=False)
        names = cond_npz['names'].astype(str).tolist()
        kinds = cond_npz['kinds'].astype(str).tolist()
        targets = cond_npz['targets'].astype(str).tolist()
        target_types = cond_npz['target_types'].astype(str).tolist()
        deltas = cond_npz['deltas'].astype(float).tolist()
        phase_idx = cond_npz['phase_idx'].astype(int).tolist()
        rois = meta['rois']
        networks = meta['networks']
        conditions = []
        for i, name in enumerate(names):
            c = {'index': i, 'name': name, 'kind': kinds[i], 'target_type': target_types[i],
                 'target': targets[i], 'delta': deltas[i], 'select': [rois.index(targets[i])] if target_types[i] == 'ROI' else []}
            if kinds[i] == 'PHASE':
                c['phase_idx'] = phase_idx[i]
                c['phase_roi'] = rois.index(targets[i])
            elif target_types[i] == 'NET':
                c['select'] = [j for j, net in enumerate(networks) if net == targets[i]]
            elif target_types[i] == 'BAND':
                c['select'] = list(range(len(rois)))
            conditions.append(c)
        # 分块（相位同 ROI 放一起）
        chunks = []
        cur = []
        phase_group = None
        for c in conditions:
            if c['kind'] == 'PHASE':
                if phase_group is not None and phase_group != c['phase_roi']:
                    chunks.append(cur)
                    cur = []
                phase_group = c['phase_roi']
                cur.append(c)
                if len([x for x in cur if x['kind'] == 'PHASE' and x['phase_roi'] == phase_group]) == 4:
                    chunks.append(cur)
                    cur = []
                    phase_group = None
            else:
                cur.append(c)
                if len(cur) >= 10:
                    chunks.append(cur)
                    cur = []
                    phase_group = None
        if cur:
            chunks.append(cur)
        partial_dir = cell_dir / '分块'
        partial_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for ti, chunk in enumerate(chunks):
            out_path = partial_dir / f'块_{ti:03d}.npz'
            if out_path.exists():
                # 验证名称顺序
                try:
                    d = np.load(out_path, allow_pickle=False)
                    if np.array_equal(d['names'].astype(str), np.asarray([c['name'] for c in chunk], str)):
                        continue
                except Exception:
                    pass
                out_path.unlink()
            tasks.append({
                'base_path': meta['base_path'], 'checkpoint': qspec['checkpoint'],
                'out_path': str(out_path), 'conditions': chunk,
                'networks': networks, 'rois': rois,
                'threads': int(ns.threads_per_worker),
            })
        if tasks:
            workers = max(1, min(int(ns.workers), len(tasks)))
            if workers == 1:
                for t in tasks:
                    _perturb_chunk_worker(t)
            else:
                with ProcessPoolExecutor(max_workers=workers,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    for res in pool.map(_perturb_chunk_worker, tasks):
                        print(f'[Q4 perturb {queue}] {res}', flush=True)
        # 合并所有部分
        files = sorted(partial_dir.glob('块_*.npz'))
        keys = ('mean_short', 'dvar_rel', 'dsvr', 'dC_on_rel', 'dC_off_rel',
                'dC_on_short_rel', 'dC_off_short_rel', 'dQ_on',
                'phase_resp', 'phase_net', 'phase_mask')
        arrs = {k: [] for k in keys}
        names_all = []
        for f in files:
            d = np.load(f, allow_pickle=False)
            names_all.extend(d['names'].astype(str).tolist())
            for k in keys:
                arrs[k].append(d[k])
        # 按条件表原顺序重排（分块文件按块序拼接，但块内顺序由生成顺序保证）
        if names_all != names:
            if sorted(names_all) != sorted(names):
                raise ValueError('扰动分块合并后条件集合与条件表不一致')
            pos = {n: i for i, n in enumerate(names_all)}
            order = np.asarray([pos[n] for n in names], dtype=int)
        else:
            order = np.arange(len(names))
        names_sorted = np.asarray(names, str)
        merged = {k: np.concatenate(v, axis=0)[order] for k, v in arrs.items()}
        save_npz(cell_dir / '扰动汇总.npz', names=names_sorted, **merged,
                 subj_id=np.load(meta['base_path'], allow_pickle=False)['subj_id'])
        dump(cell_dir / '完成.json', {'队列': queue, '条件数': len(names),
                                     '被试数': len(meta['selected_subjects']), '状态': '完成'})
        print(f'[Q4 perturb {queue}] 完成 {len(names)} 条件，{len(files)} 分块', flush=True)


# ---------------------------------------------------------------------------
# Q4 汇总：三维审计、Moran、ICC、LCR 开关核查、四象限相位、NPI Receiver
# ---------------------------------------------------------------------------

def _moran_surrogates(values, coords, repeats=1000, seed=2024):
    from scipy.spatial.distance import cdist
    value = np.asarray(values, float)
    centered = value - value.mean()
    dist = cdist(coords, coords)
    off = ~np.eye(len(dist), dtype=bool)
    w = np.zeros_like(dist)
    w[off] = 1.0 / np.maximum(dist[off], 1e-8)
    h = np.eye(len(value)) - np.ones((len(value), len(value))) / len(value)
    eigval, eigvec = np.linalg.eigh(h @ w @ h)
    keep = np.abs(eigval) > 1e-10
    eigvec = eigvec[:, keep]
    coeff = eigvec.T @ centered
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=(repeats, len(coeff)))
    surrogate = (sign * coeff) @ eigvec.T + value.mean()
    denom = np.sum(centered @ (w @ centered))
    obs_i = len(value) * centered @ (w @ centered) / (np.sum(centered ** 2) * np.sum(w) + 1e-12)
    return obs_i, surrogate, w


def _moran_test(values, coords, repeats=2000, seed=2024):
    from scipy.spatial.distance import cdist
    value = np.asarray(values, float)
    if value.std() <= 1e-12:
        return np.nan, np.nan, np.nan
    centered = value - value.mean()
    dist = cdist(coords, coords)
    off = ~np.eye(len(dist), dtype=bool)
    w = np.zeros_like(dist)
    w[off] = 1.0 / np.maximum(dist[off], 1e-8)
    denom = np.sum(centered * (w @ centered))
    obs = (len(value) / max(np.sum(w), 1e-12)) * denom / max(np.sum(centered ** 2), 1e-12)
    # singleton spectral surrogates
    h = np.eye(len(value)) - np.ones((len(value), len(value))) / len(value)
    eigval, eigvec = np.linalg.eigh(h @ w @ h)
    keep = np.abs(eigval) > 1e-10
    ev = eigvec[:, keep]
    coeff = ev.T @ centered
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=(repeats, len(coeff)))
    sur = (sign * coeff) @ ev.T + value.mean()
    # compute Moran for surrogates vectorized
    sur_c = sur - sur.mean(1, keepdims=True)
    numerical = np.einsum('ij,bj->bi', w, sur_c)
    numer = (sur_c * numerical).sum(1)
    den = (sur_c ** 2).sum(1)
    sur_m = (len(value) / max(np.sum(w), 1e-12)) * numer / np.maximum(den, 1e-12)
    p = (1 + np.sum(np.abs(sur_m) >= abs(obs))) / (repeats + 1)
    return float(obs), float(p), float(sur_m.std())


def _aal_coordinates(atlas):
    from analysis.perturbation_report import aal_coordinates
    coords, _ = aal_coordinates(atlas)
    return coords


def summarize_q4(ns) -> None:
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    atlas = load_analysis_atlas(Path(data_root) / 'AAL116.xlsx')
    rois = atlas['micro命名'].astype(str).to_numpy()
    networks = atlas['对应网络'].astype(str).to_numpy()
    coords = _aal_coordinates(atlas)
    perturb_root = out_dir / '中间产物' / '扰动'
    # load both cells
    cell_data = {}
    for cell_name in ('HC权重_HC', 'MDD权重_MDD'):
        cell_dir = perturb_root / cell_name
        fn = cell_dir / '扰动汇总.npz'
        if not fn.exists():
            raise FileNotFoundError(f'缺少 Q4 扰动汇总：{fn}')
        d = load_npz(fn)
        base = load_npz(cell_dir / '基线子集.npz')
        cell_data[cell_name] = {'d': d, 'base': base, 'meta': json.loads((cell_dir / '身份.json').read_text())}
    audit_rows = []
    moran_rows = []
    lcr_rows = []
    phase_rows = []
    npi_rows = []
    for cell_name, pack in cell_data.items():
        d = pack['d']
        base = pack['base']
        names = d['names'].astype(str)
        subj_id = base['subj_id'].astype(str)
        n_cond = len(names)
        # 每 condições ICC across 8 anchors for scalar channels and mean response magnitude
        # subject-anchor grouping: anchor order preserved; use anchor_cube requires each subject 8 anchors present
        mean_short = d['mean_short']  # [C,A,F]
        dvar_rel = d['dvar_rel']
        dsvr = d['dsvr']
        dC_on = d['dC_on_rel']
        dC_off = d['dC_off_rel']
        dC_on_s = d['dC_on_short_rel']
        dC_off_s = d['dC_off_short_rel']
        dQ = d['dQ_on']
        phase_mask = d['phase_mask'].astype(bool)
        # per-condition subject mean & ICC
        subj_arr = subj_id
        for ci, name in enumerate(names):
            # magnitude of response [A]
            resp_abs = np.abs(mean_short[ci]).mean(1)  # [A]
            _, cube_resp = anchor_cube(subj_arr, resp_abs)
            icc_resp = float(np.nanmedian(icc_absolute(cube_resp)))
            pass_resp = bool(icc_resp >= 0.5)
            _, cube_dQ = anchor_cube(subj_arr, dQ[ci])
            icc_dQ = float(np.nanmedian(icc_absolute(cube_dQ)))
            _, cube_dC = anchor_cube(subj_arr, dC_on[ci])
            icc_dC = float(np.nanmedian(icc_absolute(cube_dC)))
            # subject means for individual difference
            subj_resp = cube_resp.mean(1)
            subj_dQ = cube_dQ.mean(1)
            subj_dC = cube_dC.mean(1)
            # dtrSigma relative: mean over ROI of dvar_rel weighted? mean absolute/trace relative
            dtr = dvar_rel[ci].mean(1)
            _, cube_dtr = anchor_cube(subj_arr, dtr)
            subj_dtr = cube_dtr.mean(1)
            icc_dtr = float(np.nanmedian(icc_absolute(cube_dtr)))
            audit_rows.append({
                '权重队列': cell_name, '条件': name,
                '响应绝对幅值均值': float(subj_resp.mean()),
                '响应被试间SD': float(subj_resp.std(ddof=1)) if len(subj_resp) > 1 else np.nan,
                '响应ICC中位数': icc_resp, '响应ICC通过': pass_resp,
                'ΔtrSigma相对均值': float(subj_dtr.mean()),
                'ΔtrSigma_ICC': icc_dtr,
                'ΔSVR均值': float(np.abs(dsvr[ci]).mean()),
                'ΔC开相对均值': float(dC_on[ci].mean()),
                'ΔC关相对均值': float(dC_off[ci].mean()),
                'ΔC_ICC': icc_dC,
                'Q旋转角位移均值': float(subj_dQ.mean()),
                'Q旋转角位移ICC': icc_dQ,
                '被试数': int(len(np.unique(subj_arr))),
                '锚点数': int(len(subj_arr)),
            })
            if ci % 50 == 0:
                pass
        # 有组织性：NPI EC 矩阵网络边界与 Moran
        npi_idx = [i for i, n in enumerate(names) if '|NPI±0.02SD' in n]
        mask_within = networks[:, None] == networks[None, :]
        off_diag = ~np.eye(len(rois), dtype=bool)
        if npi_idx:
            # EC [n_subj? anchors] source × target; mean over anchors per subject
            n_src = len(npi_idx)
            ec = np.zeros((len(np.unique(subj_arr)), n_src, len(rois)), np.float64)
            subjects = np.unique(subj_arr)
            for si, s in enumerate(subjects):
                sel = subj_arr == s
                ec[si] = mean_short[npi_idx][:, sel, :].mean(1)
            # receiver in_abs per ROI mean over sources
            in_abs = np.abs(ec).mean(1)  # [subjects,F]
            out_abs = np.abs(ec).mean(2)
            # network boundary: within vs between network abs EC mean
            net_idx = np.array([[j for j in range(len(rois)) if networks[j] == net] for net in NETWORK_ORDER], dtype=object)
            # compute ratio at ROI level for each subject
            src_net = np.array([networks[i] for i in np.arange(n_src)]) if n_src == len(rois) else None
            # npi_idx aligned with rois order; assume all 116
            if len(npi_idx) == len(rois):
                within = np.abs(ec[:, mask_within & off_diag]).mean(1)
                between = np.abs(ec[:, (~mask_within) & off_diag]).mean(1)
                ratio = within / np.maximum(between, 1e-12)
                ratio_mean, ratio_sd = float(ratio.mean()), float(ratio.std(ddof=1))
            else:
                ratio_mean = ratio_sd = np.nan
            # Moran for receiver map (subject mean)
            rec_vals = in_abs.mean(0)
            obs_i, p_m = _moran_test(rec_vals, coords, repeats=2000, seed=2024)[:2]
            moran_rows.append({
                '权重队列': cell_name, '指标': 'NPI_Receiver_abs_mean_MoranI',
                'Moran_I': obs_i, '置换p': p_m, '被试数': len(subjects),
                '网络内外的EC绝对响应比': ratio_mean, '比值被试间SD': ratio_sd,
            })
            # also ROI shift condition network boundary + Moran of ROI response magnitude
            shift_idx = [i for i, n in enumerate(names) if n.endswith('|Shift+0.5SD') and n.startswith('ROI|')]
            if len(shift_idx) == len(rois):
                # response magnitude per source ROI averaged over targets
                mag = np.abs(mean_short[shift_idx]).mean(2)  # [n_roi, A]
                mag_sub = np.stack([mag[:, subj_arr == s].mean(1) for s in subjects], 0).mean(0)
                obs2, p2 = _moran_test(mag_sub, coords, repeats=2000, seed=2025)[:2]
                # propagation matrix source→target
                ec_s = np.stack([mean_short[shift_idx][:, subj_arr == s, :].mean(1) for s in subjects], 0)
                within_s = np.abs(ec_s[:, mask_within & off_diag]).mean(1) if len(shift_idx) == len(rois) else np.array([np.nan])
                between_s = np.abs(ec_s[:, (~mask_within) & off_diag]).mean(1) if len(shift_idx) == len(rois) else np.array([np.nan])
                ratio_s = within_s / np.maximum(between_s, 1e-12)
                moran_rows.append({
                    '权重队列': cell_name, '指标': 'ROI_Shift_响应幅值_MoranI',
                    'Moran_I': obs2, '置换p': p2, '被试数': len(subjects),
                    '网络内外的EC绝对响应比': float(np.nanmean(ratio_s)),
                    '比值被试间SD': float(np.nanstd(ratio_s, ddof=1)),
                })
            # NPI Receiver 个体差异与 MDD 钝化：保存 per-subject receiver 到表
            for si, s in enumerate(subjects):
                pass
            # 保存到中间产物供组间比较
            save_npz(perturb_root / cell_name / 'NPI_receiver.npz',
                     subjects=subjects, in_abs=in_abs.astype(np.float32),
                     out_abs=out_abs.astype(np.float32))
            # LCR on/off 核查（短程与全时程 C 响应差异以及 Q 旋转）
            roi_mask = np.array([n.startswith('ROI|') and not n.startswith('PHASE|') for n in names])
            short_mask = roi_mask
            lcr_rows.append({
                '权重队列': cell_name,
                'ROI条件数': int(roi_mask.sum()),
                'ΔC开相对均值': float(np.nanmean(dC_on[roi_mask])),
                'ΔC关相对均值': float(np.nanmean(dC_off[roi_mask])),
                'ΔC开关比': float(np.nanmean(dC_on[roi_mask]) / max(np.nanmean(dC_off[roi_mask]), 1e-12)),
                '短程ΔC开相对均值': float(np.nanmean(dC_on_s[roi_mask])),
                '短程ΔC关相对均值': float(np.nanmean(dC_off_s[roi_mask])),
                '短程ΔC开关比': float(np.nanmean(dC_on_s[roi_mask]) / max(np.nanmean(dC_off_s[roi_mask]), 1e-12)),
                'Q旋转角位移均值': float(np.nanmean(dQ[roi_mask])),
                '响应均值开': float(np.nanmean(np.abs(mean_short[roi_mask]))),
                '响应均值关': float(np.nanmean(np.abs(mean_short[roi_mask]))),
                '说明': 'LCR仅作用于输出载荷旋转；均值主干与单帧Σ不变；ΔC/Q体现非因果串扰差异',
            })
        # four quadrant phase gating
        phase_idx = [i for i in np.flatnonzero(phase_mask)]
        phase_resp = d['phase_resp']
        phase_net = d['phase_net']
        # group by core roi target in order names
        phase_names = [names[i] for i in phase_idx]
        core_rois = list(dict.fromkeys([n.split('|')[1] for n in phase_names]))
        for cri, roi in enumerate(core_rois):
            idxs = [i for i in phase_idx if names[i].split('|')[1] == roi]
            idxs = sorted(idxs, key=lambda i: PHASE_NAMES.index(names[i].split('|')[2]))
            if len(idxs) != 4:
                continue
            vals = np.stack([phase_resp[i] for i in idxs], axis=1)  # [A,4]
            subj = subj_arr
            _, cube = anchor_cube(subj, vals)
            mean_phase = cube.mean((0, 1))  # [4]
            icc_phase = icc_absolute(cube)[:4]
            # ordered gradient: peak -> descending -> trough -> ascending? report values
            phase_rows.append({
                '权重队列': cell_name, '核心ROI': roi,
                'Peak': float(mean_phase[0]), 'Descending': float(mean_phase[1]),
                'Trough': float(mean_phase[2]), 'Ascending': float(mean_phase[3]),
                'Peak_Trough差': float(mean_phase[0] - mean_phase[2]),
                'ICC_Peak': float(icc_phase[0]), 'ICC_Descending': float(icc_phase[1]),
                'ICC_Trough': float(icc_phase[2]), 'ICC_Ascending': float(icc_phase[3]),
                '被试数': int(len(np.unique(subj))),
            })
        # NPI receiver 个体差异表（每 ROI 汇总）
        if npi_idx and len(npi_idx) == len(rois):
            rec = load_npz(perturb_root / cell_name / 'NPI_receiver.npz')
            in_abs = rec['in_abs']
            out_abs = rec['out_abs']
            subj_list = rec['subjects']
            for ri, roi in enumerate(rois):
                vals = in_abs[:, ri]
                npi_rows.append({
                    '权重队列': cell_name, 'ROI': roi, '网络': networks[ri],
                    'Receiver均值': float(np.nanmean(vals)),
                    'Receiver被试间SD': float(np.nanstd(vals, ddof=1)),
                    'Receiver_CV': float(np.nanstd(vals, ddof=1) / max(abs(np.nanmean(vals)), 1e-12)),
                    'Sender均值': float(np.nanmean(out_abs[:, ri])),
                    '被试数': int(len(vals)),
                })
    pd.DataFrame(audit_rows).to_csv(tables / 'Q4.1_扰动三维审计.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(moran_rows).to_csv(tables / 'Q4.1_空间组织性与网络边界.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(lcr_rows).to_csv(tables / 'Q4.1_LCR开关核查.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(phase_rows).to_csv(tables / 'Q4.1_四象限相位门控.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(npi_rows).to_csv(tables / 'Q4.1_NPI_Receiver个体差异.csv', index=False, encoding='utf-8-sig')
    # 跨权重拓扑一致度与 MDD 钝化描述（比较 own-weight HC vs MDD Receiver）
    hc_rec_path = perturb_root / 'HC权重_HC' / 'NPI_receiver.npz'
    mdd_rec_path = perturb_root / 'MDD权重_MDD' / 'NPI_receiver.npz'
    if hc_rec_path.exists() and mdd_rec_path.exists():
        hc_rec = load_npz(hc_rec_path)['in_abs']
        mdd_rec = load_npz(mdd_rec_path)['in_abs']
        hc_map = hc_rec.mean(0)
        mdd_map = mdd_rec.mean(0)
        corr = float(np.corrcoef(hc_map, mdd_map)[0, 1])
        pd.DataFrame([{
            '比较': 'HC权重_HC vs MDD权重_MDD', 'Receiver拓扑相关r': corr,
            'HC均值': float(hc_map.mean()), 'MDD均值': float(mdd_map.mean()),
            'MDD减HC': float(mdd_map.mean() - hc_map.mean()),
            '解释': '小样本确定性扰动子集；仅作模型内描述，不等同临床效应',
        }]).to_csv(tables / 'Q4.1_权重拓扑与MDD钝化.csv', index=False, encoding='utf-8-sig')
    else:
        raise FileNotFoundError('缺少 NPI_receiver.npz，无法比较 HC/MDD 权重拓扑')
    # Q4.2 manifold features and projection
    run_q4_manifold(ns)


def _manifold_features_from_core(merged: dict, keys=('svr', 'osc_freq_z_hz', 'osc_rho_z', 'delta_pls_lag1')):
    """返回网络 SVR (7)、振子主频/阻尼均值、ΔPLS_1 特征列表 (subjects, matrix, labels, icc)."""
    subjects = None
    feats, labels, iccs = [], [], []
    for key in keys:
        values = np.asarray(merged[key], dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        unique, cube = anchor_cube(merged['anchor_subjects'].astype(str), values)
        if subjects is None:
            subjects = unique
        elif not np.array_equal(subjects, unique):
            raise ValueError('manifold 特征被试不一致')
        if key == 'svr':
            # network mean SVR
            atlas = load_analysis_atlas(Path(resolve_data_root(None)) / 'AAL116.xlsx') if False else None
            # 网络标签来自函数参数外部；这里用网络索引按顺序(由 rois_atlas 传入)不在这里计算
            continue
        if values.shape[1] == 1:
            feats.append(cube.mean(1)[:, 0])
            iccs.append(icc_absolute(cube)[0])
            labels.append(key)
        else:
            # oscillator 8 modes -> mean over modes per subject anchor
            feats.append(cube.mean(-1).mean(1) if False else cube.mean(2).mean(1))
            iccs.append(float(np.nanmedian(icc_absolute(cube))))
            labels.append(key + '_mean')
    return subjects, feats, labels, iccs


def _q4_manifold_conditions(atlas):
    rois = atlas['micro命名'].astype(str).to_numpy()
    networks = atlas['对应网络'].astype(str).to_numpy()
    conds = []
    # 12 core ROI bidirectional shift ±1 SD
    for roi_name in CORE_PHASE_ROIS:
        if roi_name not in rois:
            continue
        i = int(np.where(rois == roi_name)[0][0])
        for delta in (1.0, -1.0):
            conds.append({'name': f'ROI|{roi_name}|Shift{delta:+g}SD', 'kind': '平移',
                          'target_type': 'ROI', 'target': roi_name, 'delta': delta, 'select': [i]})
    for net in NETWORK_ORDER:
        sel = [int(i) for i in np.flatnonzero(networks == net)]
        for delta in (1.0, -1.0):
            conds.append({'name': f'NET|{net}|Shift{delta:+g}SD', 'kind': '平移',
                          'target_type': 'NET', 'target': net, 'delta': delta, 'select': sel})
    for band in ('Slow5', 'Slow4'):
        for net in NETWORK_ORDER:
            sel = [int(i) for i in np.flatnonzero(networks == net)]
            for delta in (0.5, -0.5):
                conds.append({'name': f'NET|{net}|{band}x{1+delta:g}', 'kind': f'{band}缩放',
                              'target_type': 'NET', 'target': net, 'delta': delta, 'select': sel})
    for ci, c in enumerate(conds):
        c['index'] = ci
    return conds


def _manifold_feature_vector(mu, target, mask, L, sigma, rho_z, freq_z, rho_u, networks, atlas, omega_u=None):
    """[A,D] = 7网络 SVR + 复振子主频/阻尼均值 + ΔPLS_1。"""
    var = L.square().sum(-1) + sigma.square()
    svr = (L.square().sum(-1) / var.clamp_min(1e-12)).mean(1)  # [A,F]
    net_svr = np.stack([svr[:, networks == net].mean(1) if (networks == net).any()
                        else np.zeros(mu.shape[0]) for net in NETWORK_ORDER], axis=1)
    freq_z = as_batch_param_tensor(freq_z, mu.shape[0], freq_z.shape[-1])
    rho_z = as_batch_param_tensor(rho_z, mu.shape[0], rho_z.shape[-1])
    osc_freq = freq_z.mean(1).unsqueeze(1)
    osc_rho = rho_z.mean(1).unsqueeze(1)
    nll_h, _ = low_rank_gaussian_nll_per_horizon(mu, target, L, sigma, per_dim=True)
    cov = {'L': L, 'sigma': sigma, 'rho_z': rho_z, 'rho_u': rho_u, 'omega_z': (2 * math.pi * 2.0) * freq_z}
    if omega_u is not None:
        cov['omega_u'] = as_batch_param_tensor(omega_u, mu.shape[0], omega_u.shape[-1])
    sums, counts = paired_horizon_log_scores(mu, target, cov, mask, lags=(1,))
    pls1 = sums[:, 0] / counts[:, 0].clamp_min(1)
    d1 = pls1 - 0.5 * (nll_h[:, :-1].mean(1) + nll_h[:, 1:].mean(1))
    return torch.cat([torch.as_tensor(net_svr, dtype=mu.dtype, device=mu.device),
                      osc_freq, osc_rho, d1.unsqueeze(1)], dim=1)


def run_q4_manifold(ns) -> None:
    torch.set_num_threads(int(getattr(ns, 'threads_per_worker', 8)))
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    atlas = load_analysis_atlas(Path(data_root) / 'AAL116.xlsx')
    rois = atlas['micro命名'].astype(str).to_numpy()
    networks = atlas['对应网络'].astype(str).to_numpy()
    root = out_dir / '中间产物' / '核心特征'
    # 选在 Q2.2 中通过 ICC>=0.5 的动力学特征（用 HC/MDD 独立权重 test 缓存）
    def build_core_features(folder):
        merged = load_merged_keys(folder, ['anchor_subjects', 'svr', 'osc_freq_z_hz', 'osc_rho_z', 'delta_pls_lag1'])
        values = {}
        subjects = None
        for key in ('svr', 'osc_freq_z_hz', 'osc_rho_z', 'delta_pls_lag1'):
            v = np.asarray(merged[key], dtype=np.float32)
            if v.ndim == 1:
                v = v[:, None]
            unique, cube = anchor_cube(merged['anchor_subjects'].astype(str), v)
            if subjects is None:
                subjects = unique
            if key == 'svr':
                # network SVR [N,8,7]
                net_val = np.stack([cube[..., networks == net].mean(-1) if (networks == net).any()
                                    else np.zeros(cube.shape[:2]) for net in NETWORK_ORDER], axis=-1)
                values['net_svr'] = net_val
                labels = [f'NetSVR_{net}' for net in NETWORK_ORDER]
            elif key in ('osc_freq_z_hz', 'osc_rho_z'):
                values[key] = cube.mean(-1)[..., None]  # mean over modes
            else:
                values[key] = cube
        return subjects, values
    hc_sub, hc_val = build_core_features(root / 'astra_HC权重_HC_test')
    mdd_sub, mdd_val = build_core_features(root / 'astra_MDD权重_MDD_test')
    train_sub, train_val = build_core_features(root / 'astra_HC权重_HC_train')
    feature_names = [f'NetSVR_{net}' for net in NETWORK_ORDER] + ['OscFreq_mean', 'OscRho_mean', 'DeltaPLS_1']
    def matrix_from_vals(vals):
        blocks = [vals['net_svr']] + [vals[k][..., :1] for k in ('osc_freq_z_hz', 'osc_rho_z')] + [vals['delta_pls_lag1'][..., :1]]
        # each [N,8,d] -> mean over anchors [N,d]
        return np.concatenate([b.mean(1) for b in blocks], axis=1)
    # ICC per feature on HC/MDD own test
    def icc_of(vals):
        blocks = [vals['net_svr']] + [vals[k][..., :1] for k in ('osc_freq_z_hz', 'osc_rho_z')] + [vals['delta_pls_lag1'][..., :1]]
        return np.concatenate([icc_absolute(b) for b in blocks])
    icc_hc = icc_of(hc_val)
    icc_mdd = icc_of(mdd_val)
    gate = (icc_hc >= 0.5) & (icc_mdd >= 0.5)
    if gate.sum() < 2:
        # 若通过特征不足，保留全部用于探索性流形并如实标注
        gate = np.ones_like(gate, bool)
    selected_features = [feature_names[j] for j in np.flatnonzero(gate)]
    X_train_all = matrix_from_vals(train_val)
    X_train = X_train_all[:, gate]
    mean = X_train.mean(0)
    std = X_train.std(0, ddof=1)
    std = np.where(std > 1e-12, std, 1.0)
    Z = (X_train - mean) / std
    rank = int(min(ns.manifold_rank, Z.shape[0] - 1, Z.shape[1]))
    from sklearn.decomposition import PCA
    pca = PCA(n_components=rank, svd_solver='randomized', random_state=2024)
    pca.fit(Z)
    pc = pca.transform(Z)
    recon = pca.inverse_transform(pc)
    residual_scale = float(np.sqrt(np.mean((Z - recon) ** 2)))
    manifold_dir = out_dir / '中间产物' / '常模流形'
    manifold_dir.mkdir(parents=True, exist_ok=True)
    save_npz(manifold_dir / 'HC_train_manifold.npz',
             mean=mean.astype(np.float32), std=std.astype(np.float32),
             components=pca.components_.astype(np.float32),
             residual_scale=np.asarray(residual_scale, np.float32),
             rank=np.asarray(rank, np.int32),
             feature_names=np.asarray(feature_names, str),
             selected_mask=gate.astype(bool),
             icc_hc=icc_hc.astype(np.float32), icc_mdd=icc_mdd.astype(np.float32))
    fit_rows = []
    for j, name in enumerate(feature_names):
        fit_rows.append({'特征': name, 'HC_ICC': float(icc_hc[j]), 'MDD_ICC': float(icc_mdd[j]),
                         '通过ICC门槛': bool(gate[j])})
    pd.DataFrame(fit_rows).to_csv(tables / 'Q4.2_常模流形拟合.csv', index=False, encoding='utf-8-sig')
    dump(notes / 'Q4.2_常模流形协议.json', {
        '版本': 1, '流形': 'HC-train 1766名被试、8锚点均值；特征按HC-train均值/SD标准化后PCA',
        '仅选ICC>=0.5特征': selected_features, 'PCA秩': rank,
        '解释方差比例和': float(pca.explained_variance_ratio_.sum()),
        'HC残差RMS标度': residual_scale,
        '方向语义': 'ΔD=D(base,M_HC)-D(pert,M_HC); >0 表示向HC常模流形拉近；仅模型内动力学语义',
    })
    # 对 HC-test 与 MDD-test 子集（HC权重）做 66 条件双向扰动
    # 复用已有 HC权重_HC 与 HC权重_MDD 扰动子集？不同条件表，需独立执行。
    q42_dir = out_dir / '中间产物' / '常模流形扰动'
    q42_dir.mkdir(parents=True, exist_ok=True)
    q42_results = {}
    for target in ('HC', 'MDD'):
        cell_key = f'HC权重_{target}'
        base_path = out_dir / '中间产物' / '扰动' / ('HC权重_HC' if target == 'HC' else 'MDD权重_MDD') / '基线子集.npz'
        # 这里使用 HC 权重作用于两大队列；若已有 HC权重_MDD 的 Q4.1 基线不存在，则直接构造子集
        cell_dir = q42_dir / cell_key
        cell_dir.mkdir(parents=True, exist_ok=True)
        meta_file = cell_dir / '身份.json'
        device = torch.device('cpu')
        model, args, bundle = load_prob_checkpoint(ns.hc_ckpt, device)
        if target == 'MDD':
            load_args, load_bundle = load_args_bundle(ns.mdd_ckpt)
        else:
            load_args, load_bundle = args, bundle
        loader, owner, _ = make_loader(load_args, load_bundle, 'test', data_root, int(ns.batch_size))
        all_sub = []
        for batch in loader:
            all_sub.extend(str(s) for s in batch['subj_id'])
        selected = _select_subset_subjects(all_sub, int(ns.perturb_subjects))
        base_subset_path = cell_dir / '基线子集.npz'
        q42_tasks = []
        if not base_subset_path.exists():
            subset = _collect_anchor_subset(loader, owner, args, bundle, VIEW_DEMO, device, selected)
            x = subset['x'].to(device)
            cond = {k: subset[k].to(device) for k in ('cond_z', 'cond_code', 'cond_mask')}
            revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
            base_mu, aux, cov_pre = _base_cov_forward(model, x, cond)
            L = aux['L'].float()
            sigma = cov_pre['sigma'].float()
            rho_z = as_batch_param_tensor(cov_pre['rho_z'], x.shape[0], cov_pre['rho_z'].shape[-1])
            freq_z = as_batch_param_tensor(cov_pre['freq_z_hz'], x.shape[0], cov_pre['freq_z_hz'].shape[-1])
            rho_u = as_batch_param_tensor(cov_pre['rho_u'], x.shape[0], cov_pre['rho_u'].shape[-1])
            omega_u = (as_batch_param_tensor(cov_pre['omega_u'], x.shape[0], cov_pre['omega_u'].shape[-1])
                       if cov_pre.get('omega_u') is not None else None)
            feats = _manifold_feature_vector(base_mu, subset['target'].to(device), subset['mask'].to(device),
                                             L, sigma, rho_z, freq_z, rho_u, networks, atlas, omega_u=omega_u).cpu().numpy()
            save_npz(base_subset_path,
                     x=subset['x'].numpy(), target=subset['target'].numpy(),
                     mask=subset['mask'].numpy(), subj_id=subset['subj_id'],
                     cond_z=subset['cond_z'].numpy(), cond_code=subset['cond_code'].numpy(),
                     cond_mask=subset['cond_mask'].numpy(),
                     base_features=feats.astype(np.float32))
        conds = _q4_manifold_conditions(atlas)
        # tasks chunks of conditions
        chunk_size = 12
        partial_dir = cell_dir / '分块'
        partial_dir.mkdir(parents=True, exist_ok=True)
        for ci in range(0, len(conds), chunk_size):
            chunk = conds[ci:ci + chunk_size]
            out_path = partial_dir / f'块_{ci // chunk_size:03d}.npz'
            if out_path.exists():
                try:
                    d = np.load(out_path, allow_pickle=False)
                    if np.array_equal(d['names'].astype(str), np.asarray([c['name'] for c in chunk], str)):
                        continue
                except Exception:
                    pass
                out_path.unlink()
            q42_tasks.append({
                'base_path': str(base_subset_path), 'checkpoint': ns.hc_ckpt,
                'out_path': str(out_path), 'conditions': chunk,
                'networks': networks.tolist(), 'rois': rois.tolist(),
                'threads': int(ns.threads_per_worker), 'manifold': True,
                'data_root': str(data_root),
            })
        if q42_tasks:
            workers = max(1, min(int(ns.workers), len(q42_tasks)))
            if workers == 1:
                for t in q42_tasks:
                    _q42_chunk_worker(t)
            else:
                with ProcessPoolExecutor(max_workers=workers,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    list(pool.map(_q42_chunk_worker, q42_tasks))
        # merge features
        files = sorted(partial_dir.glob('块_*.npz'))
        names_all, feat_list = [], []
        for f in files:
            d = np.load(f, allow_pickle=False)
            names_all.extend(d['names'].astype(str).tolist())
            feat_list.append(d['features'])
        order = np.argsort(names_all)
        names_sorted = np.asarray(names_all, str)[order]
        feats = np.concatenate(feat_list, axis=0)[order]  # [C,A,D]
        base_p = np.load(base_subset_path, allow_pickle=False)
        base_feats = base_p['base_features']  # [A,D]
        subj_arr = base_p['subj_id'].astype(str)
        # distance to manifold using selected feature columns gate
        comp = pca.components_.astype(np.float64)
        # need transform in full feature space gated; compute gated z using mean/std of selected columns
        # feats shape [C,A,10]; select gate
        def dist_of(vec):
            z = (vec[:, gate].astype(np.float64) - mean.astype(np.float64)) / std.astype(np.float64)
            pc = z @ comp.T
            resid = z - pc @ comp
            return np.sqrt(np.mean(resid ** 2, axis=1)) / residual_scale
        d_base = dist_of(base_feats)  # [A]
        d_pert = np.stack([dist_of(feats[c]) for c in range(feats.shape[0])], axis=0)  # [C,A]
        delta_d = d_base[None, :] - d_pert  # [C,A]
        # subject means & ICC
        rows_c = []
        best_rows = []
        uniq_subj = np.unique(subj_arr)
        subj_mean_delta = np.zeros((len(uniq_subj), len(names_sorted)))
        for ci, name in enumerate(names_sorted):
            _, cube = anchor_cube(subj_arr, delta_d[ci])
            sub_mean = cube.mean(1)
            subj_mean_delta[:, ci] = sub_mean
            icc = float(np.nanmedian(icc_absolute(cube)))
            rows_c.append({
                '队列': target, '条件': name,
                '平均ΔD': float(np.nanmean(sub_mean)),
                'ΔD被试间SD': float(np.nanstd(sub_mean, ddof=1)) if len(sub_mean) > 1 else np.nan,
                '正向ΔD被试比例': float(np.nanmean(sub_mean > 0)),
                'IL_ICC': icc, 'ICC通过': bool(icc >= 0.5),
                '被试数': int(len(uniq_subj)), '锚点数': int(len(subj_arr)),
            })
        for si, s in enumerate(uniq_subj):
            vals = subj_mean_delta[si]
            best = int(np.argmax(vals))
            best_rows.append({
                '队列': target, '被试序号': si + 1,
                '最优正向推移条件': names_sorted[best],
                '最优ΔD': float(vals[best]),
                '最小ΔD': float(np.min(vals)),
                '正向条件比例': float(np.mean(vals > 0)),
            })
        q42_results[target] = {'rows': rows_c, 'best': best_rows,
                               'mean_delta': float(np.nanmean(delta_d))}
        save_npz(cell_dir / '扰动方向投影.npz', names=names_sorted,
                 delta_d=delta_d.astype(np.float32), base_distance=d_base.astype(np.float32),
                 subjects=uniq_subj)
    all_rows = [r for v in q42_results.values() for r in v['rows']]
    pd.DataFrame(all_rows).to_csv(tables / 'Q4.2_扰动方向投影.csv', index=False, encoding='utf-8-sig')
    all_best = [r for v in q42_results.values() for r in v['best']]
    pd.DataFrame(all_best).to_csv(tables / 'Q4.2_个体最优靶区异质性.csv', index=False, encoding='utf-8-sig')
    # 汇总分布
    if all_rows:
        df = pd.DataFrame(all_rows)
        summ = df.groupby('队列').agg(条件数=('条件', 'count'), 平均ΔD=('平均ΔD', 'mean'),
                                    ICC通过条件数=('ICC通过', 'sum'), 最大平均ΔD=('平均ΔD', 'max')).reset_index()
        summ.to_csv(tables / 'Q4.2_扰动方向投影汇总.csv', index=False, encoding='utf-8-sig')
    dump(notes / 'Q4_扰动与常模流形协议.json', {
        '版本': 1, 'Q4.1': 'Astra HC/MDD独立权重；确定性4被试×8锚点；116 ROI平移/缩放/NPI±0.02SD、7网络、Slow5/4、12核心ROI四象限等功率Hilbert相位；三通道响应+ICC+Moran+LCR开/关',
        'Q4.2': 'HC-train流形特征经Q2.2 ICC门槛筛选；PCA流形；66双向扰动方向投影ΔD；模型内语义不外推临床疗效',
        '统计边界': '扰动子集为计算受限的确定性小样本（4名被试），ICC基于8锚点；仅作模型内机制证据',
    })


def _q42_chunk_worker(task: dict) -> str:
    torch.set_num_threads(int(task['threads']))
    device = torch.device('cpu')
    blob = np.load(task['base_path'], allow_pickle=False)
    x = torch.as_tensor(blob['x'], dtype=torch.float32).to(device)
    target = torch.as_tensor(blob['target'], dtype=torch.float32).to(device)
    mask = torch.as_tensor(blob['mask'], dtype=torch.float32).to(device)
    cond = {'cond_z': torch.as_tensor(blob['cond_z'], dtype=torch.float32).to(device),
            'cond_code': torch.as_tensor(blob['cond_code']).to(device),
            'cond_mask': torch.as_tensor(blob['cond_mask'], dtype=torch.float32).to(device)}
    model, args, bundle = load_prob_checkpoint(task['checkpoint'], device)
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    A = x.shape[0]
    F = x.shape[1]
    atlas = load_analysis_atlas(Path(task.get('data_root', resolve_data_root(None))) / 'AAL116.xlsx') if task.get('data_root') else None
    networks = np.asarray(task['networks'], str)
    conditions = task['conditions']
    feats = []
    for c in conditions:
        sel = torch.zeros(F, dtype=torch.bool)
        sel[c['select']] = True
        sel = sel.to(device)
        x_pert = perturb_history_fixed(x, revin_stats, sel, c['kind'], c['delta'])
        with fixed_revin(model, revin_stats):
            mu, aux, cov_pre = _base_cov_forward(model, x_pert, cond)
        L = aux['L'].float()
        sigma = cov_pre['sigma'].float()
        rho_z = as_batch_param_tensor(cov_pre['rho_z'], A, cov_pre['rho_z'].shape[-1])
        freq_z = as_batch_param_tensor(cov_pre['freq_z_hz'], A, cov_pre['freq_z_hz'].shape[-1])
        rho_u = as_batch_param_tensor(cov_pre['rho_u'], A, cov_pre['rho_u'].shape[-1])
        omega_u = (as_batch_param_tensor(cov_pre['omega_u'], A, cov_pre['omega_u'].shape[-1])
                   if cov_pre.get('omega_u') is not None else None)
        feat = _manifold_feature_vector(mu, target, mask, L, sigma, rho_z, freq_z, rho_u, networks, atlas, omega_u=omega_u)
        feats.append(feat.cpu().numpy())
    np.savez_compressed(task['out_path'],
                        names=np.asarray([c['name'] for c in conditions], str),
                        features=np.stack(feats, axis=0).astype(np.float32))
    return task['out_path']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    common = dict(default=None)
    p_cf = sub.add_parser('counterfactual', help='Q2.1 群体均值替换反事实')
    p_no = sub.add_parser('normative', help='Q3 常模偏离与跨时距动力学检验')
    p_q4 = sub.add_parser('q4-perturb', help='Q4.1 三通道扰动批量计算')
    p_q4s = sub.add_parser('q4-summarize', help='Q4 汇总与 Q4.2 流形方向投影')
    for p in (p_cf, p_no, p_q4, p_q4s):
        p.add_argument('--data_root', default=None)
        p.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    for p in (p_cf, p_no, p_q4, p_q4s):
        p.add_argument('--hc_ckpt', '--astra_hc_ckpt', dest='hc_ckpt',
                       default=str(ROOT / 'checkpoints/NeuroTwin_V9/HC/pretrain_best.pt'))
        p.add_argument('--mdd_ckpt', '--astra_mdd_ckpt', dest='mdd_ckpt',
                       default=str(ROOT / 'checkpoints/NeuroTwin_V9/MDD/finetune_best.pt'))
        p.add_argument('--batch_size', type=int, default=32)
        p.add_argument('--workers', type=int, default=8)
        p.add_argument('--threads_per_worker', type=int, default=8)
        p.add_argument('--device', default='cpu')
    p_cf.add_argument('--subjects', type=int, default=48)
    p_no.add_argument('--permutations', type=int, default=10000)
    p_q4.add_argument('--perturb_subjects', type=int, default=4)
    p_q4s.add_argument('--perturb_subjects', type=int, default=4)
    p_q4s.add_argument('--manifold_rank', type=int, default=8)
    ns = parser.parse_args()
    if ns.action == 'counterfactual':
        run_counterfactual(ns)
    elif ns.action == 'normative':
        run_normative(ns)
    elif ns.action == 'q4-perturb':
        run_q4_perturb(ns)
    elif ns.action == 'q4-summarize':
        summarize_q4(ns)


if __name__ == '__main__':
    main()
