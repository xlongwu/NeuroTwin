# coding=utf-8
"""跨时距依赖与振荡 Q1/Q2 机制审计：LCR 四臂剥离、跨时距置换、ΔPLS_d、双层指纹与特质–状态分解。

设计要点（与 跨时距依赖可解释性分析方案.md 对齐）：
- 冻结权重与数据协议只读；LCR 四臂在同一次主干前向上通过推理期 hook 复用，
  不修改模型源码或权重；
- 每批输出保存到 中间产物/核心特征/<cell>/批次_XXXXX.npz，可按批次断点续算；
- 仅 test 单元执行四臂/指纹/置换/路径分解，HC-train 与基线对照单元走轻量路径；
- 所有被试级汇总先在被试内对 8 锚点求均值，再在跨被试等权统计。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import multiprocessing
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from analysis.temporal_coupling_utils import (
    ALL_LAGS, LOCAL_OSC_EXPECTED_SHA, COHORT_MODE, DEFAULT_OUT, SAMPLE_SEED,
    VIEW_DEMO, VIEW_FULL, acf_markers_numpy, as_batch_param_tensor,
    capture_cov_input, condition_stats_for, continuation_acw_features,
    cov_dict_from_aux, delta_pls_from_scores, lcr_arm_loadings, load_prob_checkpoint,
    make_loader, load_args_bundle, mapped_cond, residual_acf1_error, resolve_data_root, sample_psd_fc_metrics,
    sample_seed_for, sha256_file, temporal_vs_metric, view_for_source,
)
from analysis.interpretability import fixed_revin, load_npz, save_npz, dump, check_metadata
from model import ROOT
from analysis.mechanistic_features import raw_phase_hook, woodbury_decomposition
from analysis.pathology_dynamics import anchor_cube, fc_edges, fingerprint, icc_absolute
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import lag_kernel, loading_directions, rotate_loadings, shuffle_sample_time
from train.losses import _get_triu_indices
from main import forecast_batch

ARMS = ('full', 'zero', 'kernel_free', 'random')
FINGERPRINT_KEYS = (
    'fp_true_fc', 'fp_mean_fc', 'fp_ens_fc', 'fp_cov_edges', 'fp_C_edges', 'fp_L_proj',
)


def _triu_edges(matrix: torch.Tensor) -> torch.Tensor:
    f = matrix.shape[-1]
    i, j = torch.triu_indices(f, f, 1, device=matrix.device)
    return matrix[..., i, j]


def _slow_band_ratios(model, phase_capture, B: int, F: int) -> tuple[np.ndarray, np.ndarray]:
    phase = phase_capture[0].float()  # [B,F,S,M,4]
    amplitude = phase[..., 2]  # [B,F,S,M]
    power = amplitude.square().mean(dim=2)  # [B,F,M]
    freqs = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()
    s5 = (freqs >= 0.010) & (freqs < 0.027)
    s4 = (freqs >= 0.027) & (freqs <= 0.073)
    total = power.sum(-1).clamp_min(1e-12)
    slow5 = (power[..., torch.as_tensor(s5, device=power.device)].sum(-1) / total
             if s5.any() else torch.zeros_like(total))
    slow4 = (power[..., torch.as_tensor(s4, device=power.device)].sum(-1) / total
             if s4.any() else torch.zeros_like(total))
    return slow5.cpu().numpy().astype(np.float32), slow4.cpu().numpy().astype(np.float32)


def _arm_metrics(mu, target, mask, history_tail, cov, samples):
    """单臂机制指标（每 anchor 标量）。"""
    nl, score, delta = delta_pls_from_scores(mu, target, cov, mask, lags=ALL_LAGS)
    out = {}
    lags = ALL_LAGS
    for j, lag in enumerate(lags):
        out[f'pls_lag{lag}'] = score[:, j].cpu().numpy()
        out[f'delta_pls_lag{lag}'] = delta[lag].cpu().numpy()
    out['pls_fit'] = score[:, :len([1, 2, 4])].nanmean(1).cpu().numpy()
    out['pls_heldout'] = score[:, len([1, 2, 4]):].nanmean(1).cpu().numpy()
    out['nll'] = nl.mean(1).cpu().numpy()
    out['mae_h1_32'] = (mu - target).abs().mean((1, 2)).cpu().numpy()
    acf = residual_acf1_error(mu, target, samples)
    for k, v in acf.items():
        out[k] = v.cpu().numpy()
    sm = sample_psd_fc_metrics(samples, target, mask)
    for k, v in sm.items():
        if k == 'sample_psd_shape_pcc_h1_32':
            continue
        out[k] = v.cpu().numpy()
    out['temporal_vs'] = temporal_vs_metric(samples, target, mask).cpu().numpy()
    es = energy_score_per_horizon_mean(samples, target, mask)
    out['energy_score'] = es.cpu().numpy()
    return out


def energy_score_per_horizon_mean(samples, target, mask):
    from train.prob_losses import energy_score_per_horizon

    es = energy_score_per_horizon(samples.float(), target.float())
    valid = (mask > 0).to(es.dtype)
    return (es * valid).sum(-1) / valid.sum(-1).clamp_min(1.0)


def _shuffle_invariance(samples: torch.Tensor, shuffled: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """样本均值与逐时距空间协方差置换前后最大绝对偏差 [B]。"""
    # 均值
    m1 = samples.float().mean(dim=1)
    m2 = shuffled.float().mean(dim=1)
    mean_diff = (m1 - m2).abs().amax(dim=(1, 2))
    # 空间协方差（按 horizon）
    def cov_across_samples(x):
        x = x.float().permute(0, 3, 1, 2)  # [B,H,S,F]
        xc = x - x.mean(2, keepdim=True)
        return torch.matmul(xc.transpose(-1, -2), xc) / max(1, x.shape[2] - 1)
    c1 = cov_across_samples(samples)
    c2 = cov_across_samples(shuffled)
    cov_diff = (c1 - c2).abs().amax(dim=(2, 3))
    return mean_diff.cpu().numpy(), cov_diff.cpu().numpy()


def binary_logit_safe(x: torch.Tensor) -> torch.Tensor:
    return x


def _path_features(model, mu, aux):
    alpha = model._horizon_alpha(mu).view(1, 1, -1)
    cpm = aux['cpm_prediction']
    oscillation = aux['oscillation_pred']
    gate = aux['oscillation_gate']
    terms = torch.stack((alpha * cpm, (1 - alpha) * oscillation, gate * oscillation), dim=-1)
    share = terms.abs() / terms.abs().sum(-1, keepdim=True).clamp_min(1e-12)
    return share, gate.mean(-1)


def extract_batch(model, args, bundle, owner, batch, source_cohort: str, view: str,
                  device: torch.device, batch_index: int, sample_seed: int,
                  opts: dict) -> dict:
    """单批前向与全部机制特征提取（CPU/GPU 共用）。"""
    x, target, mask, anchor, _ = forecast_batch(batch, device)
    if not torch.all(mask > 0):
        raise ValueError('Astra 机制分析要求固定完整 K64/H32 窗口')
    B, F, _, K = x.shape
    H = target.shape[-1]
    cond = mapped_cond(batch, owner, args, bundle, view, device)
    is_astra = getattr(model, 'temporal_calibrator', None) is not None
    seed = sample_seed_for(sample_seed, batch_index)
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        with capture_cov_input(model) as captured, raw_phase_hook(model) as phase_capture:
            mu, aux = model(
                x, condition=cond, num_samples=0,
                return_tokens=bool(opts.get('compute_path')),
                return_future_features=bool(opts.get('compute_path')),
                generator=gen,
            )
    if is_astra:
        cov_pre = dict(captured['cov'])
        # 确保 batch 维
        cov_pre['rho_u'] = as_batch_param_tensor(cov_pre['rho_u'], B, cov_pre['rho_u'].shape[-1])
        if cov_pre.get('omega_u') is not None:
            cov_pre['omega_u'] = as_batch_param_tensor(cov_pre['omega_u'], B, cov_pre['omega_u'].shape[-1])
        if cov_pre.get('freq_u_hz') is not None:
            cov_pre['freq_u_hz'] = as_batch_param_tensor(cov_pre['freq_u_hz'], B, cov_pre['freq_u_hz'].shape[-1])
        cov_pre['L'] = cov_pre['L']
        cov_base = {**cov_pre, 'L': aux['L']}
    else:
        cov_pre = cov_dict_from_aux(aux, B)
        cov_base = cov_pre
    sigma = cov_base['sigma'].float()
    L_base = cov_base['L'].float()
    history = x[:, :, 0, :].float()  # [B,F,K]
    history_tail = history[..., -32:]
    wb = woodbury_decomposition(mu, target, L_base, sigma)
    lr_var = L_base.square().sum(-1)  # [B,H,F]
    diag_var = sigma.square()
    svr_h = lr_var / (lr_var + diag_var).clamp_min(1e-12)
    low_rank_ratio = (lr_var / (lr_var + diag_var).clamp_min(1e-12)).mean((1, 2))
    slow5, slow4 = _slow_band_ratios(model, phase_capture, B, F)
    rho_z = as_batch_param_tensor(cov_base['rho_z'], B, cov_base['rho_z'].shape[-1])
    freq_z = as_batch_param_tensor(cov_base['freq_z_hz'], B, cov_base['freq_z_hz'].shape[-1])
    rho_u = as_batch_param_tensor(cov_base['rho_u'], B, cov_base['rho_u'].shape[-1])
    nl_h = wb['nll_per_dim']
    out = {
        'anchor_subjects': np.asarray(batch['subj_id'], str),
        'cutoff': batch['cutoff'].cpu().numpy().astype(np.int32),
        'low_rank_var_ratio': low_rank_ratio.cpu().numpy().astype(np.float32),
        'L_fro2': lr_var.mean((1, 2)).cpu().numpy().astype(np.float32),
        'sigma_sq': diag_var.mean(1).cpu().numpy().astype(np.float32),  # [B,F]
        'svr': svr_h.mean(1).cpu().numpy().astype(np.float32),  # [B,F]
        'svr_stage': torch.stack([
            svr_h[:, :8].mean(1), svr_h[:, 8:16].mean(1), svr_h[:, 16:].mean(1)
        ], dim=1).cpu().numpy().astype(np.float16),  # [B,3,F]
        'struct_var': lr_var.mean(1).cpu().numpy().astype(np.float32),  # [B,F]
        'nll_h': nl_h.cpu().numpy().astype(np.float32),
        'dm2_total_h': wb['dm2_total'].cpu().numpy().astype(np.float32),
        'dm2_net_h': wb['dm2_net'].cpu().numpy().astype(np.float32),
        'dm2_orth_h': wb['dm2_orth'].cpu().numpy().astype(np.float32),
        'nll': nl_h.mean(1).cpu().numpy().astype(np.float32),
        'mae_h1_8': (mu[..., :8] - target[..., :8]).abs().mean((1, 2)).cpu().numpy().astype(np.float32),
        'mae_h1_32': (mu - target).abs().mean((1, 2)).cpu().numpy().astype(np.float32),
        'z_dyn_abs': wb['z_dyn'].abs().mean(-1).cpu().numpy().astype(np.float32),
        'osc_rho_z': rho_z.cpu().numpy().astype(np.float32),
        'osc_freq_z_hz': freq_z.cpu().numpy().astype(np.float32),
        'osc_rho_u': rho_u.cpu().numpy().astype(np.float32),
        'slow5_ratio': slow5, 'slow4_ratio': slow4,
    }
    if cov_base.get('freq_u_hz') is not None:
        freq_u = as_batch_param_tensor(cov_base['freq_u_hz'], B, cov_base['freq_u_hz'].shape[-1])
        out['osc_freq_u_hz'] = freq_u.cpu().numpy().astype(np.float32)
    # 固定 lag 的 joint/marginal PLS 与 ΔPLS（每 anchor）
    nll_h_pls, score_j, delta_j = delta_pls_from_scores(mu, target, cov_base, mask, lags=ALL_LAGS)
    for j, lag in enumerate(ALL_LAGS):
        out[f'pls_lag{lag}'] = score_j[:, j].cpu().numpy().astype(np.float32)
        out[f'delta_pls_lag{lag}'] = delta_j[lag].cpu().numpy().astype(np.float32)
    out['pls_fit'] = score_j[:, :3].nanmean(1).cpu().numpy().astype(np.float32)
    out['pls_heldout'] = score_j[:, 3:].nanmean(1).cpu().numpy().astype(np.float32)

    # 采样与依赖通道
    samples_base = None
    if opts.get('compute_metrics') or opts.get('compute_acw') or opts.get('compute_fp') or opts.get('compute_shuffle'):
        gen_s = torch.Generator(device=device).manual_seed(seed + 2000)
        samples_base = reparameterized_complex_ar1_sample(
            mu, L_base, sigma, cov_base['rho_z'], cov_base['rho_u'],
            cov_base['omega_z'], omega_u=cov_base.get('omega_u'),
            num_samples=int(opts.get('num_samples', 24)),
            generator=gen_s,
        )
    if opts.get('compute_metrics'):
        met = _arm_metrics(mu, target, mask, history_tail, cov_base, samples_base)
        for k, v in met.items():
            out[k] = np.asarray(v, dtype=np.float32)
    if opts.get('compute_acw'):
        out.update(continuation_acw_features(history, target, mu, samples_base))
    if opts.get('compute_path'):
        share, gate_roi = _path_features(model, mu, aux)
        out['path_share_roi'] = share.cpu().numpy().astype(np.float16)  # [B,F,H,3]
        out['oscillation_gate_roi'] = gate_roi.cpu().numpy().astype(np.float32)  # [B,F]
        out['path_alpha'] = model._horizon_alpha(mu).view(1, 1, -1).expand(B, 1, -1)[:, 0].cpu().numpy().astype(np.float32)

    # Q1.1 四臂（仅 Astra test 单元）
    arm_samples = {}
    if opts.get('compute_arms'):
        if not is_astra:
            raise ValueError('四臂 LCR 分析仅适用于 Astra 权重')
        coefficients = model.temporal_calibrator.coefficients.detach().to(device)
        for ai, arm in enumerate(ARMS):
            gen_arm = torch.Generator(device=device).manual_seed(seed + 3000 + ai * 37) if arm == 'random' else None
            cov_arm = lcr_arm_loadings(cov_pre, coefficients, arm, gen_arm)
            gen_samp = torch.Generator(device=device).manual_seed(seed + 2000)
            samples_arm = reparameterized_complex_ar1_sample(
                mu, cov_arm['L'], cov_arm['sigma'], cov_arm['rho_z'], cov_arm['rho_u'],
                cov_arm['omega_z'], omega_u=cov_arm.get('omega_u'),
                num_samples=int(opts.get('num_samples', 24)),
                generator=gen_samp,
            )
            arm_samples[arm] = samples_arm
            met = _arm_metrics(mu, target, mask, history_tail, cov_arm, samples_arm)
            for k, v in met.items():
                out[f'arm_{arm}_{k}'] = np.asarray(v, dtype=np.float32)
            if 'lcr_Q' in cov_arm:
                q = cov_arm['lcr_Q'].float()
                eye = torch.eye(q.shape[-1], device=q.device)
                out[f'arm_{arm}_Q_dev'] = (q - eye).flatten(-2).norm(dim=-1).mean(1).cpu().numpy().astype(np.float32)
                out[f'arm_{arm}_A_fro'] = cov_arm['lcr_A_fro'].mean(1).cpu().numpy().astype(np.float32)
            else:
                out[f'arm_{arm}_Q_dev'] = np.zeros((B,), np.float32)
                out[f'arm_{arm}_A_fro'] = np.zeros((B,), np.float32)
    if opts.get('compute_shuffle'):
        if samples_base is None:
            raise ValueError('保空间破时间置换需要基础采样轨迹')
        gen_sh = torch.Generator(device=device).manual_seed(seed + 777)
        shuffled = shuffle_sample_time(samples_base, generator=gen_sh)
        md, cd = _shuffle_invariance(samples_base, shuffled)
        out['shuffle_mean_absdiff'] = md.astype(np.float32)
        out['shuffle_cov_absdiff'] = cd.astype(np.float32)
        for prefix, samp in (('before', samples_base), ('after', shuffled)):
            acf = residual_acf1_error(mu, target, samp)
            out[f'shuffle_{prefix}_residual_acf1_error'] = acf['residual_acf1_error'].cpu().numpy().astype(np.float32)
            sm = sample_psd_fc_metrics(samp, target, mask)
            out[f'shuffle_{prefix}_sample_psd_shape_pcc_h17_32'] = sm['sample_psd_shape_pcc_h17_32'].cpu().numpy().astype(np.float32)
            out[f'shuffle_{prefix}_sample_fc32_pcc'] = sm['sample_fc32_pcc'].cpu().numpy().astype(np.float32)
            out[f'shuffle_{prefix}_temporal_vs'] = temporal_vs_metric(samp, target, mask).cpu().numpy().astype(np.float32)
        out['shuffle_after_residual_acf1_error'] = residual_acf1_error(mu, target, shuffled)['residual_acf1_error'].cpu().numpy().astype(np.float32)

    # Q2.1 指纹特征（test 单元）
    if opts.get('compute_fp'):
        if samples_base is None:
            raise ValueError('指纹需要基础采样轨迹')
        with torch.no_grad():
            true_fc = fc_edges(history.cpu().numpy())
            mean_fc = fc_edges(mu.detach().cpu().numpy())
            ens_fc = fc_edges(samples_base.detach().cpu().numpy()).mean(axis=1)
            cov = torch.matmul(L_base, L_base.transpose(-1, -2)) + torch.diag_embed(sigma.square())
            cov_edges = _triu_edges(cov.mean(dim=1)).cpu().numpy()
            k1 = lag_kernel(cov_base['rho_z'], cov_base['omega_z'], 1)
            if k1.ndim == 1:
                k1 = k1.unsqueeze(0).expand(B, -1)
            C = torch.einsum('bhfr,br,bhgr->bfg', L_base[:, :-1], k1, L_base[:, 1:]) / max(1, H - 1)
            C_edges = _triu_edges(C).cpu().numpy()
            U, _, _ = torch.linalg.svd(L_base.float(), full_matrices=False)
            proj = torch.matmul(U, U.transpose(-1, -2)).mean(dim=1)  # [B,F,F]
            Lproj = _triu_edges(proj).cpu().numpy()
        out.update({
            'fp_true_fc': true_fc.astype(np.float32),
            'fp_mean_fc': mean_fc.astype(np.float32),
            'fp_ens_fc': ens_fc.astype(np.float32),
            'fp_cov_edges': cov_edges.astype(np.float32),
            'fp_C_edges': C_edges.astype(np.float32),
            'fp_L_proj': Lproj.astype(np.float32),
        })
    return out


def _cell_key(source_type: str, source_cohort: str, target_cohort: str, split: str) -> str:
    return f'{source_type}_{source_cohort}权重_{target_cohort}_{split}'


def _worker(task: dict) -> dict:
    """独立进程处理一批 batch 索引并落盘。"""
    torch.set_num_threads(int(task['threads']))
    device = torch.device(task.get('device', 'cpu'))
    data_root = resolve_data_root(task['data_root'])
    out_dir = Path(task['out_dir'])
    folder = out_dir / '中间产物' / '核心特征' / task['cell_key']
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = Path(task['checkpoint'])
    model, args, bundle = load_prob_checkpoint(ckpt, device)
    target_cp = task.get('target_checkpoint')
    if target_cp:
        target_args, target_bundle = load_args_bundle(target_cp)
        loader, owner, actual_hash = make_loader(target_args, target_bundle, task['split'], data_root, task['batch_size'])
    else:
        loader, owner, actual_hash = make_loader(args, bundle, task['split'], data_root, task['batch_size'])
    if task.get('expected_split_hash') and actual_hash != task['expected_split_hash']:
        raise ValueError(f'划分哈希 {actual_hash} != {task["expected_split_hash"]}')
    view = view_for_source(task['source_cohort'])
    opts = task['opts']
    source_args = args
    n_done = 0
    for index, batch in enumerate(loader):
        if index not in task['batch_indices']:
            continue
        path = folder / f'批次_{index:05d}.npz'
        if path.exists():
            n_done += 1
            continue
        data = extract_batch(
            model, source_args, bundle, owner, batch, task['source_cohort'], view,
            device, index, int(task.get('sample_seed', SAMPLE_SEED)), opts,
        )
        save_npz(path, **data)
        n_done += 1
        if task.get('verbose') and n_done % 4 == 0:
            print(f'[{task["cell_key"]}] 完成 {n_done}/{len(task["batch_indices"])} 批', flush=True)
    return {'cell_key': task['cell_key'], 'done': n_done, 'total': len(task['batch_indices'])}


def run_extract(ns) -> dict:
    out_dir = Path(ns.out_dir).resolve()
    data_root = resolve_data_root(ns.data_root)
    device = torch.device(ns.device)
    ckpt = Path(ns.checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f'找不到权重：{ckpt}')
    digest = sha256_file(ckpt)
    if ns.source_type == 'astra' and not getattr(ns, 'skip_expected_sha', False):
        expected = LOCAL_OSC_EXPECTED_SHA.get(ns.source_cohort)
        if expected and digest != expected:
            raise ValueError(f'Astra {ns.source_cohort} 权重 SHA256 不一致：{digest}')
    # 构建 loader：目标队列与来源权重不同时使用目标队列 checkpoint 的划分/条件表
    model, args, bundle = load_prob_checkpoint(ckpt, device)
    target_cp = Path(ns.target_checkpoint) if getattr(ns, 'target_checkpoint', None) else None
    if target_cp is None and ns.target_cohort != ns.source_cohort:
        raise ValueError('跨队列单元必须显式提供 --target_checkpoint 以使用目标队列固定划分')
    if target_cp is not None:
        target_args, target_bundle = load_args_bundle(target_cp)
        loader, owner, actual_hash = make_loader(target_args, target_bundle, ns.split, data_root, ns.batch_size)
    else:
        loader, owner, actual_hash = make_loader(args, bundle, ns.split, data_root, ns.batch_size)
    n_batches = len(loader)
    if ns.limit_batches:
        n_batches = min(n_batches, int(ns.limit_batches))
    key = _cell_key(ns.source_type, ns.source_cohort, ns.target_cohort, ns.split)
    folder = out_dir / '中间产物' / '核心特征' / key
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        '版本': 1, '单元': key, '来源类型': ns.source_type,
        '来源权重队列': ns.source_cohort, '目标队列': ns.target_cohort, 'split': ns.split,
        'split_label': '独立test' if ns.split == 'test' else ns.split,
        'split_hash': actual_hash, 'checkpoint': str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else ckpt.name,
        'checkpoint_sha256': digest, '数据根': str(data_root),
        '条件口径': view_for_source(ns.source_cohort),
        'batch_size': ns.batch_size, '锚点数': len(loader.dataset) if not ns.limit_batches else min(len(loader.dataset), n_batches * ns.batch_size),
        'sample_seed': int(ns.sample_seed), 'num_samples': int(ns.num_samples),
        '采样种子派生': '每批 seed = (sample_seed*1000003 + batch_index*7919 + 17) mod 2^31-1，跨臂共享',
        '选项': {k: bool(ns.__dict__.get(k)) for k in ('compute_arms', 'compute_shuffle', 'compute_fp', 'compute_path', 'compute_metrics', 'compute_acw')},
    }
    check_metadata(folder / '身份.json', protocol)
    # 并行调度：将待处理批索引均匀分给 workers
    to_process = [i for i in range(n_batches) if not (folder / f'批次_{i:05d}.npz').exists()]
    opts = {
        'compute_arms': bool(ns.compute_arms),
        'compute_shuffle': bool(ns.compute_shuffle),
        'compute_fp': bool(ns.compute_fp),
        'compute_path': bool(ns.compute_path),
        'compute_metrics': bool(ns.compute_metrics),
        'compute_acw': bool(ns.compute_acw),
        'num_samples': int(ns.num_samples),
    }
    result = {'cell_key': key, 'n_batches': n_batches, 'pending': len(to_process),
              'checkpoint_sha256': digest, 'split_hash': actual_hash}
    if not to_process:
        print(f'[{key}] 全部批次已存在', flush=True)
        return result
    workers = max(1, min(int(ns.workers), len(to_process)))
    chunks = [to_process[i::workers] for i in range(workers)]
    tasks = []
    for chunk in chunks:
        if not chunk:
            continue
        tasks.append({
            'source_type': ns.source_type, 'source_cohort': ns.source_cohort,
            'target_cohort': ns.target_cohort, 'split': ns.split,
            'checkpoint': str(ckpt), 'data_root': str(data_root),
            'out_dir': str(out_dir), 'cell_key': key, 'batch_size': int(ns.batch_size),
            'batch_indices': set(chunk), 'threads': int(ns.threads_per_worker),
            'device': ns.device, 'sample_seed': int(ns.sample_seed),
            'opts': opts, 'expected_split_hash': actual_hash,
            'target_checkpoint': str(target_cp) if target_cp is not None else None,
            'verbose': bool(ns.verbose),
        })
    started = time.monotonic()
    if workers == 1:
        for task in tasks:
            print(_worker(task), flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
        ) as pool:
            for res in pool.map(_worker, tasks):
                print(res, flush=True)
    print(f'[{key}] 完成 {len(to_process)} 批，用时 {time.monotonic() - started:.1f}s', flush=True)
    return result


# ---------------------------------------------------------------------------
# 合并缓存与 Q1/Q2 汇总
# ---------------------------------------------------------------------------

def _merge_cell(folder: Path) -> dict:
    files = sorted(folder.glob('批次_*.npz'))
    if not files:
        raise FileNotFoundError(f'无批次缓存：{folder}')
    chunks = defaultdict(list)
    keys = None
    for p in files:
        d = load_npz(p)
        if keys is None:
            keys = sorted(d.keys())
        for k in keys:
            if k not in d:
                raise KeyError(f'{p} 缺少 {k}')
            chunks[k].append(d[k])
    merged = {k: np.concatenate(v) for k, v in chunks.items()}
    return merged


def _agg_by_subject(merged: dict, key: str) -> dict:
    """将被试内 8 锚点聚合为 [n_subject,...] 的均值与 ICC 立方。"""
    subjects = merged['anchor_subjects'].astype(str)
    values = np.asarray(merged[key])
    unique, cube = anchor_cube(subjects, values)
    if values.ndim == 1:
        cube = cube[..., None]
    return {'subjects': unique, 'cube': cube, 'mean': cube.mean(1), 'icc': icc_absolute(cube)}


def _subject_mean_scalar(merged: dict, key: str):
    return _agg_by_subject(merged, key)


def summarize_q1q2(ns) -> None:
    out_dir = Path(ns.out_dir).resolve()
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    root = out_dir / '中间产物' / '核心特征'
    cache = {}
    for cell in ('astra_HC权重_HC_test', 'astra_MDD权重_MDD_test',
                 'v8_HC权重_HC_test', 'v8_MDD权重_MDD_test'):
        folder = root / cell
        if folder.is_dir() and any(folder.glob('批次_*.npz')):
            cache[cell] = _merge_cell(folder)
    if not cache:
        raise FileNotFoundError('未找到核心特征缓存，请先执行 extract')

    # ---- Q1.1 四臂剥离 ----
    arm_rows = []
    metric_names = (
        'pls_fit', 'pls_heldout', 'pls_lag1', 'pls_lag2', 'pls_lag4', 'pls_lag3', 'pls_lag5', 'pls_lag8',
        'residual_acf1_error', 'sample_psd_shape_pcc_h17_32', 'sample_fc32_pcc', 'temporal_vs', 'energy_score',
    )
    for cell, merged in cache.items():
        if not cell.startswith('astra') or not cell.endswith('_test'):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for arm in ARMS:
            key0 = f'arm_{arm}_pls_fit'
            if key0 not in merged:
                continue
            for metric in metric_names:
                key = f'arm_{arm}_{metric}'
                if key not in merged:
                    continue
                agg = _agg_by_subject(merged, key)
                vals = agg['mean'][:, 0]
                arm_rows.append({
                    '队列': queue, '臂': arm, '指标': metric,
                    '被试均值': float(np.nanmean(vals)),
                    '被试标准差': float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float('nan'),
                    'ICC中位数': float(np.nanmedian(agg['icc'])),
                    '被试数': len(agg['subjects']),
                })
    pd.DataFrame(arm_rows).to_csv(tables / 'Q1.1_LCR四臂剥离.csv', index=False, encoding='utf-8-sig')

    # 路径份额与低秩方差比
    path_rows = []
    for cell, merged in cache.items():
        if not cell.startswith('astra') or not cell.endswith('_test'):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        if 'path_share_roi' in merged:
            share = merged['path_share_roi'].astype(np.float64)  # [anchors,F,H,3]
            subjects = merged['anchor_subjects']
            unique, cube = anchor_cube(subjects, share)
            mean_sub = cube.mean((0, 1))  # [F,H,3]
            horizon_mean = mean_sub.mean(0)  # [H,3]
            for h in range(horizon_mean.shape[0]):
                for j, label in enumerate(('CPM', 'BaseOsc', 'GateOsc')):
                    path_rows.append({'队列': queue, '指标': '路径份额', '时距': h + 1,
                                      '成分': label, '数值': float(horizon_mean[h, j])})
            # 逐网络份额
            network_path = merged.get('meta_network_path')
        for key in ('low_rank_var_ratio', 'arm_full_Q_dev', 'arm_full_A_fro', 'arm_zero_Q_dev'):
            if key in merged:
                agg = _agg_by_subject(merged, key)
                path_rows.append({'队列': queue, '指标': key, '时距': '全时距',
                                  '成分': '全脑', '数值': float(np.nanmean(agg['mean'])),
                                  'ICC中位数': float(np.nanmedian(agg['icc']))})
    pd.DataFrame(path_rows).to_csv(tables / 'Q1.1_路径份额与低秩方差.csv', index=False, encoding='utf-8-sig')

    # 内部参数对比（rho_z/f_z/rho_u + beta/graph gate）
    param_rows = []
    for cell, merged in cache.items():
        if not cell.endswith('_test'):
            continue
        source = cell.split('_')[0]
        queue = cell.split('_')[1].replace('权重', '')
        queue = queue if source == 'astra' else queue + '_V8'
        for key in ('osc_rho_z', 'osc_freq_z_hz', 'osc_rho_u', 'osc_freq_u_hz'):
            if key in merged:
                arr = merged[key].astype(np.float64)  # [anchors,R]
                for r in range(arr.shape[1]):
                    param_rows.append({'队列': queue, '参数': key, '编号': r + 1,
                                       '均值': float(np.nanmean(arr[:, r])),
                                       '标准差': float(np.nanstd(arr[:, r]))})
        for key in ('low_rank_var_ratio', 'L_fro2'):
            if key in merged:
                arr = merged[key].astype(np.float64)
                param_rows.append({'队列': queue, '参数': key, '编号': 1,
                                   '均值': float(np.nanmean(arr)), '标准差': float(np.nanstd(arr))})
    pd.DataFrame(param_rows).to_csv(tables / 'Q1.1_内部机制参数.csv', index=False, encoding='utf-8-sig')

    # ---- Q1.2 ΔPLS_d 与保空间破时间置换 ----
    delta_rows = []
    for cell, merged in cache.items():
        if not (cell.startswith('astra') and cell.endswith('_test')):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for lag in ALL_LAGS:
            key = f'delta_pls_lag{lag}'
            if key not in merged:
                continue
            vals = merged[key].astype(np.float64)
            # subject-equal mean
            subjects = merged['anchor_subjects']
            unique, cube = anchor_cube(subjects, vals)
            sub_vals = cube.mean(1)
            delta_rows.append({
                '队列': queue, '滞后d': lag, '类别': '拟合' if lag in (1, 2, 4) else '留出',
                'ΔPLS均值': float(sub_vals.mean()), 'ΔPLS标准差': float(sub_vals.std(ddof=1)),
                '正值比例': float((sub_vals > 0).mean()),
                'ICC中位数': float(np.nanmedian(icc_absolute(cube))),
                '被试数': len(unique),
            })
            # V8 对照
            v8_cell = f'v8_{queue}权重_{queue}_test'
            if v8_cell in cache and f'delta_pls_lag{lag}' in cache[v8_cell]:
                vm = cache[v8_cell]
                _, cube_v = anchor_cube(vm['anchor_subjects'], vm[f'delta_pls_lag{lag}'].astype(np.float64))
                sub_v = cube_v.mean(1)
                delta_rows.append({
                    '队列': queue + '_V8', '滞后d': lag, '类别': '拟合' if lag in (1, 2, 4) else '留出',
                    'ΔPLS均值': float(sub_v.mean()), 'ΔPLS标准差': float(sub_v.std(ddof=1)),
                    '正值比例': float((sub_v > 0).mean()),
                    'ICC中位数': float(np.nanmedian(icc_absolute(cube_v))),
                    '被试数': len(sub_v),
                })
    pd.DataFrame(delta_rows).to_csv(tables / 'Q1.2_纯滞后依赖增益ΔPLS.csv', index=False, encoding='utf-8-sig')

    shuffle_rows = []
    for cell, merged in cache.items():
        if not (cell.startswith('astra') and cell.endswith('_test')):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for metric in ('residual_acf1_error', 'sample_psd_shape_pcc_h17_32', 'sample_fc32_pcc', 'temporal_vs'):
            k_before, k_after = f'shuffle_before_{metric}', f'shuffle_after_{metric}'
            if k_before not in merged:
                continue
            b = _agg_by_subject(merged, k_before)['mean'][:, 0]
            a = _agg_by_subject(merged, k_after)['mean'][:, 0]
            diff = a - b
            shuffle_rows.append({
                '队列': queue, '指标': metric, '原始均值': float(np.nanmean(b)),
                '置换均值': float(np.nanmean(a)), '置换减原始': float(np.nanmean(diff)),
                '被试数': len(b),
            })
        if 'shuffle_mean_absdiff' in merged:
            shuffle_rows.append({
                '队列': queue, '指标': '边际均值最大偏差', '原始均值': np.nan,
                '置换均值': float(np.nanmax(merged['shuffle_mean_absdiff'])), '置换减原始': np.nan,
                '被试数': len(np.unique(merged['anchor_subjects'])),
            })
        if 'shuffle_cov_absdiff' in merged:
            shuffle_rows.append({
                '队列': queue, '指标': '边际空间协方差最大偏差', '原始均值': np.nan,
                '置换均值': float(np.nanmax(merged['shuffle_cov_absdiff'])), '置换减原始': np.nan,
                '被试数': len(np.unique(merged['anchor_subjects'])),
            })
    pd.DataFrame(shuffle_rows).to_csv(tables / 'Q1.2_保空间破时间置换.csv', index=False, encoding='utf-8-sig')

    # ---- Q2.1 双层指纹 ----
    fp_rows = []
    fp_labels = {
        'fp_true_fc': 'True history FC',
        'fp_mean_fc': 'Mean predicted FC',
        'fp_ens_fc': 'Ensemble mean FC',
        'fp_cov_edges': 'Predicted covariance Sigma_h',
        'fp_L_proj': 'Rotated loading subspace L_h',
        'fp_C_edges': 'Cross-lag covariance C_h,h+1',
    }
    for cell, merged in cache.items():
        if not (cell.startswith('astra') and cell.endswith('_test')):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for key, label in fp_labels.items():
            if key not in merged:
                continue
            values = merged[key].astype(np.float64)
            unique, cube = anchor_cube(merged['anchor_subjects'], values)  # [N,8,D]
            # split-half and first-anchor-vs-rest
            fp = fingerprint(cube)
            pairs = []
            for q in range(1, 8):
                pair = np.stack([cube[:, 0]] * 4 + [cube[:, q]] * 4, axis=1)
                pairs.append(fingerprint(pair))
            fp2 = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}
            fp_rows.append({
                '队列': queue, '层级': '空间–跨时距指纹', '表征': label,
                '检索口径': '前四对后四锚点均值',
                '识别率': fp['识别率'], 'I_diff': fp['I_diff'],
                '自相似度': fp['自相似度'], '他人相似度': fp['他人相似度'],
                '被试数': fp['被试数'],
            })
            fp_rows.append({
                '队列': queue, '层级': '空间–跨时距指纹', '表征': label,
                '检索口径': '首锚点对其余七锚点_双向均值',
                '识别率': fp2['识别率'], 'I_diff': fp2['I_diff'],
                '自相似度': fp2['自相似度'], '他人相似度': fp2['他人相似度'],
                '被试数': fp['被试数'],
            })
    pd.DataFrame(fp_rows).to_csv(tables / 'Q2.1_双层个体指纹.csv', index=False, encoding='utf-8-sig')

    # ---- Q2.2 特质–状态方差分解 ----
    trait_keys = (
        'L_fro2', 'sigma_sq', 'svr', 'osc_rho_z', 'osc_freq_z_hz',
        'osc_rho_u', 'osc_freq_u_hz',
        'delta_pls_lag1', 'acw_true_ACW0', 'acw_true_ACW50', 'acw_true_lag1',
        'acw_ens_ACW0', 'acw_ens_ACW50', 'acw_ens_lag1',
    )
    trait_rows = []
    for cell, merged in cache.items():
        if not (cell.startswith('astra') and cell.endswith('_test')):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for key in trait_keys:
            if key not in merged:
                continue
            arr = merged[key].astype(np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            unique, cube = anchor_cube(merged['anchor_subjects'], arr)  # [N,8,D]
            for d in range(cube.shape[2]):
                c = cube[:, :, d]
                ok = np.isfinite(c).all(1)
                c = c[ok]
                n, k = c.shape
                if n < 3 or k < 2:
                    continue
                grand = c.mean()
                row_mean = c.mean(1)
                ms_between = k * np.square(row_mean - grand).sum() / (n - 1)
                ms_within = np.square(c - row_mean[:, None]).sum() / (n * (k - 1))
                trait_var = max((ms_between - ms_within) / k, 0.0)
                state_var = ms_within
                trait_rows.append({
                    '队列': queue, '指标': key, '维度索引': d + 1,
                    '特质方差': trait_var, '状态方差': state_var,
                    '特质方差占比': trait_var / (trait_var + state_var) if trait_var + state_var > 0 else np.nan,
                    'ICC': float(icc_absolute(c[:, :, None])[0]),
                    '通过ICC门槛': bool(icc_absolute(c[:, :, None])[0] >= 0.5),
                    '被试数': n,
                })
    pd.DataFrame(trait_rows).to_csv(tables / 'Q2.2_特质状态方差分解.csv', index=False, encoding='utf-8-sig')

    # ---- Q2.2 时间尺度层级 ----
    ts_rows = []
    net_order = ('SMN', 'VN', 'DAN', 'SN', 'LN', 'FN', 'DMN')
    for cell, merged in cache.items():
        if not (cell.startswith('astra') and cell.endswith('_test')):
            continue
        queue = cell.split('_')[1].replace('权重', '')
        for cond in ('true', 'mean', 'ens'):
            for metric in ('ACW0', 'ACW50', 'lag1'):
                key = f'acw_{cond}_{metric}'
                if key not in merged:
                    continue
                values = merged[key].astype(np.float64)
                unique, cube = anchor_cube(merged['anchor_subjects'], values)  # [N,8,F]
                subj_mean = cube.mean(1)  # [N,F]
                # 逐网络
                atlas_path = resolve_data_root(ns.data_root) / 'AAL116.xlsx'
                from analysis.aal_atlas import load_analysis_atlas
                atlas = load_analysis_atlas(atlas_path)
                networks = atlas['对应网络'].astype(str).to_numpy()
                for net in net_order:
                    sel = networks == net
                    v = subj_mean[:, sel].mean(1)
                    ts_rows.append({
                        '队列': queue, '延拓类型': cond, '指标': metric, '网络': net,
                        '均值': float(np.nanmean(v)), '标准差': float(np.nanstd(v, ddof=1)),
                        '被试数': int(len(v)),
                    })
                # 感官 vs 联合
                sensory = np.isin(networks, ['SMN', 'VN'])
                assoc = np.isin(networks, ['DMN', 'FN'])
                ts_rows.append({
                    '队列': queue, '延拓类型': cond, '指标': metric, '网络': 'Sensory(SMN+VN)',
                    '均值': float(np.nanmean(subj_mean[:, sensory].mean(1))),
                    '标准差': float(np.nanstd(subj_mean[:, sensory].mean(1), ddof=1)),
                    '被试数': int(len(subj_mean)),
                })
                ts_rows.append({
                    '队列': queue, '延拓类型': cond, '指标': metric, '网络': 'Association(DMN+FN)',
                    '均值': float(np.nanmean(subj_mean[:, assoc].mean(1))),
                    '标准差': float(np.nanstd(subj_mean[:, assoc].mean(1), ddof=1)),
                    '被试数': int(len(subj_mean)),
                })
    pd.DataFrame(ts_rows).to_csv(tables / 'Q2.2_时间尺度层级.csv', index=False, encoding='utf-8-sig')
    dump(notes / 'Q1Q2汇总协议.json', {
        '版本': 1, '分析': ['Q1.1 LCR四臂剥离与路径接力', 'Q1.2 保空间破时间置换与ΔPLS_d',
                         'Q2.1 空间-跨时距双层指纹', 'Q2.2 8锚点特质状态方差分解与时间尺度层级'],
        '统计': '先被试内8锚点均值，再跨被试等权；ICC(2,1)双向随机绝对一致',
        '被试数与来源': {cell: int(len(np.unique(m['anchor_subjects']))) for cell, m in cache.items()},
    })


def write_static_ar1_parameters(out_dir: Path, ckpts: dict) -> None:
    """从冻结权重读取共享/局域阻尼静态参数并汇总，与 V8 对照。"""
    import torch
    rows = []
    for label, path in ckpts.items():
        if not path or not Path(path).is_file():
            continue
        raw = torch.load(path, map_location='cpu', weights_only=True)
        sd = raw['state_dict']
        args = raw['config']['args']
        max_rho = float(args.get('max_rho', 0.98))
        freq_max = float(args.get('temporal_freq_max_hz', 0.15))
        params = {}
        if 'cov_head.rho_z_logits' in sd:
            params['rho_z'] = (max_rho * torch.sigmoid(sd['cov_head.rho_z_logits'].float())).numpy()
        if 'cov_head.freq_z_logits' in sd:
            params['freq_z_hz'] = (freq_max * torch.sigmoid(sd['cov_head.freq_z_logits'].float())).numpy()
        if 'cov_head.rho_u_logits' in sd:
            params['rho_u'] = (max_rho * torch.sigmoid(sd['cov_head.rho_u_logits'].float())).numpy()
        if 'cov_head.freq_u_logits' in sd:
            params['freq_u_hz'] = (freq_max * torch.sigmoid(sd['cov_head.freq_u_logits'].float())).numpy()
        for name, arr in params.items():
            arr = np.asarray(arr, dtype=np.float64).reshape(-1)
            rows.append({
                '模型': label, '参数': name, '均值': float(np.nanmean(arr)),
                '标准差': float(np.nanstd(arr)), '最小': float(np.nanmin(arr)),
                '最大': float(np.nanmax(arr)), '维度': int(arr.size),
            })
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / '表格' / 'Q1.1_静态AR1参数对照.csv',
                                  index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p_ext = sub.add_parser('extract', help='对单个 权重×目标队列×split 单元提取机制特征')
    p_ext.add_argument('--source_type', choices=['astra', 'v8'], default='astra')
    p_ext.add_argument('--source_cohort', choices=['HC', 'MDD'], required=True)
    p_ext.add_argument('--target_cohort', choices=['HC', 'MDD'], required=True)
    p_ext.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    p_ext.add_argument('--checkpoint', required=True)
    p_ext.add_argument('--target_checkpoint', default=None,
                       help='目标队列 checkpoint，仅用于读取目标队列固定划分与条件表')
    p_ext.add_argument('--data_root', default=None)
    p_ext.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    p_ext.add_argument('--batch_size', type=int, default=32)
    p_ext.add_argument('--workers', type=int, default=4)
    p_ext.add_argument('--threads_per_worker', type=int, default=8)
    p_ext.add_argument('--device', default='cpu')
    p_ext.add_argument('--sample_seed', type=int, default=SAMPLE_SEED)
    p_ext.add_argument('--num_samples', type=int, default=24)
    p_ext.add_argument('--limit_batches', type=int, default=None)
    p_ext.add_argument('--verbose', action='store_true')
    p_ext.add_argument('--skip_expected_sha', action='store_true',
                       help='允许使用无 LCR 消融权重复用跨时距依赖特征与常模流水线')
    for flag in ('compute_arms', 'compute_shuffle', 'compute_fp', 'compute_path',
                 'compute_metrics', 'compute_acw'):
        p_ext.add_argument('--' + flag, action='store_true')
    p_sum = sub.add_parser('summarize', help='由核心特征缓存汇总 Q1/Q2 表格')
    p_sum.add_argument('--data_root', default=None)
    p_sum.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    p_sum.add_argument('--primary_hc_ckpt', '--astra_hc_ckpt', dest='primary_hc_ckpt',
                       default=str(ROOT / 'checkpoints/NeuroTwin_V9/HC/pretrain_best.pt'))
    p_sum.add_argument('--primary_mdd_ckpt', '--astra_mdd_ckpt', dest='primary_mdd_ckpt',
                       default=str(ROOT / 'checkpoints/NeuroTwin_V9/MDD/finetune_best.pt'))
    p_sum.add_argument('--baseline_hc_ckpt', '--v8_hc_ckpt', dest='baseline_hc_ckpt', default=None)
    p_sum.add_argument('--baseline_mdd_ckpt', '--v8_mdd_ckpt', dest='baseline_mdd_ckpt', default=None)
    ns = parser.parse_args()
    if ns.action == 'extract':
        print(json.dumps(run_extract(ns), ensure_ascii=False, indent=2))
    elif ns.action == 'summarize':
        summarize_q1q2(ns)
        write_static_ar1_parameters(Path(ns.out_dir).resolve(), {
            'Primary_HC': ns.primary_hc_ckpt, 'Primary_MDD': ns.primary_mdd_ckpt,
            'Baseline_HC': ns.baseline_hc_ckpt, 'Baseline_MDD': ns.baseline_mdd_ckpt,
        })


if __name__ == '__main__':
    main()
