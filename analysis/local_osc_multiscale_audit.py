# coding=utf-8
"""Q1 多时间尺度表征机制 V9 原生分析模块（Q1.1 均值时空-频带接力 + Q1.2 双复振子七臂保边际核解耦）。

严格遵循《局域复振子与共享阻尼校准可解释性分析方案》第三节 Q1：
  - Q1.1：三路径归一化份额分解与重建守恒验证（中位误差 < 1e-4）、内部图偏置与时距门控/小波参数解剖、
          5 项冻结路径干预对照（全测试集），以及 116-ROI × 32-TR × 3 频带局部敏感性交互占比 R_inter(h, b)；
  - Q1.2：严格保单帧边际（NLL/Σ_h 偏差 < 1e-6）的七臂双复振子反事实核解耦（含非加性交互项 Δ_inter(d)
          与单列空间消融 L=0）、三随机种子 116-ROI 静态局域频阻皮层图谱，以及系综 Exact DMD 主频对齐。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
import torch
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import fixed_revin
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.shared_damping_val_scan import FIT_LAGS, HELD_OUT_LAGS, _cov_from_aux
from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    VIEW_FULL,
    mapped_cond,
    residual_acf1_error,
    sample_psd_fc_metrics,
    sha256_file,
)
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import (
    SharedDampingForecast,
    load_shared_damping_reference,
    shuffle_sample_time,
)
from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics, network_spectral_metrics, sample_long_horizon_metrics
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import low_rank_gaussian_nll_per_horizon, variogram_score_components

SUB_HORIZONS: tuple[tuple[str, int, int], ...] = (
    ('H1-4', 0, 4),
    ('H5-8', 4, 8),
    ('H9-12', 8, 12),
    ('H13-16', 12, 16),
    ('H17-24', 16, 24),
    ('H25-32', 24, 32),
)
BAND_RANGES: tuple[tuple[str, float, float], ...] = (
    ('Slow-5', 0.010, 0.027),
    ('Slow-4', 0.027, 0.073),
    ('Mid', 0.073, 0.250),
)


def _subj_mean(vals: np.ndarray, inv: np.ndarray, n_subj: int) -> np.ndarray:
    out = np.full(n_subj, np.nan, dtype=np.float64)
    for i in range(n_subj):
        s = vals[inv == i]
        f = s[np.isfinite(s)]
        if f.size:
            out[i] = float(f.mean())
    return out


def _band_filter_history(x_grid: torch.Tensor, f_lo: float, f_hi: float, *, tr: float = 2.0, keep_band: bool) -> torch.Tensor:
    """对 [B, F, K] 历史信号做零相移 rFFT 带通（keep_band=True）或带阻（keep_band=False）。"""
    k = x_grid.shape[-1]
    mean = x_grid.mean(dim=-1, keepdim=True)
    xc = (x_grid - mean).float()
    freqs = torch.fft.rfftfreq(k, d=tr, device=x_grid.device)
    band = (freqs >= f_lo) & (freqs < f_hi)
    spec = torch.fft.rfft(xc, dim=-1)
    if keep_band:
        spec = spec * band.to(spec.dtype)
        return torch.fft.irfft(spec, n=k, dim=-1).to(x_grid.dtype)
    spec = spec * (~band).to(spec.dtype)
    return (torch.fft.irfft(spec, n=k, dim=-1) + mean.float()).to(x_grid.dtype)


def _exact_dmd_dominant_freq_hz(traj: np.ndarray, *, tr: float = 2.0, rank: int = 8) -> float:
    """对单个 [F, T] 轨迹执行低秩 Exact DMD，返回主导复振荡模态物理频率 (Hz)。"""
    x = np.asarray(traj, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    x1, x2 = x[:, :-1], x[:, 1:]
    try:
        u, s, vt = np.linalg.svd(x1, full_matrices=False)
    except np.linalg.LinAlgError:
        return float('nan')
    r = min(rank, int(np.sum(s > 1e-8)))
    if r < 1:
        return float('nan')
    ur, sr, vtr = u[:, :r], s[:r], vt[:r, :]
    atilde = ur.T @ x2 @ vtr.T / sr[None, :]
    eigs, w = np.linalg.eig(atilde)
    freqs = np.abs(np.angle(eigs)) / (2.0 * math.pi * tr)
    # 选取物理生理有效频带 (0.005, 0.18 Hz) 内谱幅值权重最大的模态
    modes = x2 @ vtr.T @ (w / sr[:, None])
    amps, *_ = np.linalg.lstsq(modes, x[:, 0], rcond=None)
    weights = np.abs(amps) * np.abs(eigs)
    valid = (freqs > 0.005) & (freqs <= 0.18) & np.isfinite(weights)
    if not np.any(valid):
        return float('nan')
    best = int(np.argmax(np.where(valid, weights, -1.0)))
    return float(freqs[best])


def _stratified_subject_subset(subjects: np.ndarray, meta_df: pd.DataFrame, target_n: int = 32, seed: int = 20261225) -> np.ndarray:
    """按 Site_ID 分层抽取确定性代表子集。"""
    aligned = align_subject_metadata(subjects.tolist(), meta_df, strict=True)
    sites = aligned['Site_ID'].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    site_order = sorted(np.unique(sites).tolist())
    buckets = {s: rng.permutation(np.flatnonzero(sites == s)).tolist() for s in site_order}
    chosen = []
    while len(chosen) < min(target_n, len(subjects)):
        progressed = False
        for s in site_order:
            if buckets[s] and len(chosen) < target_n:
                chosen.append(buckets[s].pop(0))
                progressed = True
        if not progressed:
            break
    return np.sort(np.asarray(chosen, dtype=int))


@torch.no_grad()
def extract_static_parameters(model, cohort: str) -> tuple[list[dict], np.ndarray, dict]:
    """提取 V9 冻结模型内部图先验、Loop Core 时距门控、小波频点与尺度参数。"""
    rows = []
    lam = float(torch.sigmoid(model.sc_prior.lambda_logit.float()).item())
    rows.append({'队列': cohort, '模块': 'SoftAnatomicalPrior', '参数名': 'lambda_mix', '索引': 0, '数值': lam, '单位或类别': '全局混合权重'})
    if model.sc_prior.delta_scale is not None:
        ds = float(torch.nn.functional.softplus(model.sc_prior.delta_scale.float()).item())
        rows.append({'队列': cohort, '模块': 'SoftAnatomicalPrior', '参数名': 'delta_a_scale', '索引': 0, '数值': ds, '单位或类别': '低秩残差幅度'})

    for li, blk in enumerate(model.blocks):
        beta = blk.attn_roi.beta.detach().float().cpu().numpy()
        bsign = blk.attn_roi.beta_sign.detach().float().cpu().numpy()
        for hi in range(len(beta)):
            rows.append({'队列': cohort, '模块': f'Encoder_L{li+1}', '参数名': 'beta', '索引': hi, '数值': float(beta[hi]), '单位或类别': '正图偏置'})
            rows.append({'队列': cohort, '模块': f'Encoder_L{li+1}', '参数名': 'beta_sign', '索引': hi, '数值': float(bsign[hi]), '单位或类别': '有符号图偏置'})

    lc = model.cpm_head.loop_core
    gamma_lh = (2.0 * torch.sigmoid(lc.graph_horizon_logits.detach().float())).cpu().numpy()  # [3, 32]
    for step in range(lc.num_loops):
        bs = lc.beta_steps[step].detach().float().cpu().numpy()
        bss = lc.beta_sign_steps[step].detach().float().cpu().numpy()
        for hi in range(len(bs)):
            rows.append({'队列': cohort, '模块': f'LoopCore_S{step+1}', '参数名': 'beta_step', '索引': hi, '数值': float(bs[hi]), '单位或类别': '正图偏置'})
            rows.append({'队列': cohort, '模块': f'LoopCore_S{step+1}', '参数名': 'beta_sign_step', '索引': hi, '数值': float(bss[hi]), '单位或类别': '有符号图偏置'})
        for h_idx in range(gamma_lh.shape[1]):
            rows.append({'队列': cohort, '模块': f'LoopCore_S{step+1}', '参数名': 'gamma_graph', '索引': h_idx + 1, '数值': float(gamma_lh[step, h_idx]), '单位或类别': '时距门控'})

    w_freqs = model.phase_forecast.physical_frequencies_hz().detach().cpu().numpy()
    w_scales = model.phase_forecast.physical_scales_sec().detach().cpu().numpy()
    for mi, fhz in enumerate(w_freqs):
        band = 'Slow-5' if fhz < 0.027 else ('Slow-4' if fhz < 0.073 else 'Mid')
        rows.append({'队列': cohort, '模块': 'PhaseWavelet', '参数名': 'freq_hz', '索引': mi + 1, '数值': float(fhz), '单位或类别': band})
    for si, sec in enumerate(w_scales):
        rows.append({'队列': cohort, '模块': 'PhaseWavelet', '参数名': 'scale_sec', '索引': si + 1, '数值': float(sec), '单位或类别': '秒'})

    summary = {
        'lambda_mix': lam,
        'gamma_graph_min': float(gamma_lh.min()),
        'gamma_graph_max': float(gamma_lh.max()),
        'wavelet_freqs_hz': [float(v) for v in w_freqs],
        'wavelet_scales_sec': [float(v) for v in w_scales],
    }
    return rows, gamma_lh, summary


@torch.no_grad()
def run_q11_mean_and_interventions(
    base_model,
    loader,
    owner,
    margs,
    bundle: dict,
    cohort: str,
    device: torch.device,
) -> tuple[list[dict], list[dict], dict]:
    """Q1.1：三路径份额分解 + 重建守恒 + 5 项冻结路径干预（全独立测试集）。"""
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    tr_sec = float(getattr(margs, 'tr_seconds', 2.0))
    dfc_w = int(getattr(margs, 'dfc_window', 8))
    dfc_s = int(getattr(margs, 'dfc_stride', 4))

    recon_errs = []
    share_buf: dict[str, list[np.ndarray]] = defaultdict(list)
    int_buf: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    subj_list: list[str] = []

    # Cache original signed-bias parameters for clean zeroing intervention
    orig_enc_sign = [blk.attn_roi.beta_sign.detach().clone() for blk in base_model.blocks]
    orig_loop_sign = base_model.cpm_head.loop_core.beta_sign_steps.detach().clone()

    for batch in tqdm(loader, desc=f'Q1.1[{cohort}]', leave=False):
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, margs, bundle, view, device)
        tgt = target.float()
        ht = x[:, :, 0, -32:].float()
        complete = (mask > 0).all(dim=-1)

        # 1. Full forward with internal components
        mu, aux = base_model(x, condition=cond, num_samples=0, return_tokens=True, return_future_features=True)
        mu = mu.float()
        cpm_raw = aux['cpm_prediction'].float()
        osc = aux['oscillation_pred'].float()
        gate = aux['oscillation_gate'].float()
        alpha = base_model._horizon_alpha(cpm_raw).float().view(1, 1, -1)
        norm_stats = aux['norm_stats']

        p_cpm = alpha * cpm_raw
        p_base = (1.0 - alpha) * osc
        p_gate = gate * osc
        fused_norm = p_cpm + p_base + p_gate
        mu_rebuilt = base_model._fuse_and_denorm(cpm_raw, alpha.view(-1), osc, gate, norm_stats).float()
        recon_errs.append((mu - mu_rebuilt).abs().mean(dim=(1, 2)).cpu().numpy())

        for seg_lbl, s0, e0 in SUB_HORIZONS:
            c_e = p_cpm[..., s0:e0].norm(dim=(1, 2))
            b_e = p_base[..., s0:e0].norm(dim=(1, 2))
            g_e = p_gate[..., s0:e0].norm(dim=(1, 2))
            tot = (c_e + b_e + g_e).clamp_min(1e-8)
            p_osc = p_base[..., s0:e0] + p_gate[..., s0:e0]
            cancel = (p_cpm[..., s0:e0] + p_osc).norm(dim=(1, 2)) / (c_e + p_osc.norm(dim=(1, 2))).clamp_min(1e-8)
            share_buf[f'{seg_lbl}__cpm'].append((c_e / tot).masked_fill(~complete, float('nan')).cpu().numpy())
            share_buf[f'{seg_lbl}__base'].append((b_e / tot).masked_fill(~complete, float('nan')).cpu().numpy())
            share_buf[f'{seg_lbl}__gate'].append((g_e / tot).masked_fill(~complete, float('nan')).cpu().numpy())
            share_buf[f'{seg_lbl}__cancel'].append(cancel.masked_fill(~complete, float('nan')).cpu().numpy())

        # Helper to record mean metrics for each intervention arm
        def _record_arm(arm_name: str, pred_arm: torch.Tensor) -> None:
            st = h32_stage_metrics(pred_arm, tgt, mask, anchor, include_local=False)
            nm = network_spectral_metrics(pred_arm, tgt, mask, ht, tr_seconds=tr_sec, dfc_window=dfc_w, dfc_stride=dfc_s)
            i_h18 = H32_STAGE_LABELS.index('H1_8')
            i_h17 = H32_STAGE_LABELS.index('H17_32')
            i_h32 = H32_STAGE_LABELS.index('H1_32')
            int_buf[(arm_name, 'mae_h1_8')].append(st['mae'][:, i_h18].cpu().numpy())
            int_buf[(arm_name, 'mae_h1_32')].append(st['mae'][:, i_h32].cpu().numpy())
            int_buf[(arm_name, 'temporal_pcc_h1_8')].append(st['temporal_pcc'][:, i_h18].cpu().numpy())
            int_buf[(arm_name, 'mean_fc64_pcc')].append(nm['fc64_pcc'].cpu().numpy())
            int_buf[(arm_name, 'mean_psd_h17_32')].append(st['psd_shape_pcc'][:, i_h17].cpu().numpy())
            int_buf[(arm_name, 'mean_psd_h1_32')].append(st['psd_shape_pcc'][:, i_h32].cpu().numpy())

        _record_arm('完整V9基线', mu)
        # 2. Zero CPM path
        mu_nocpm = base_model._fuse_and_denorm(torch.zeros_like(cpm_raw), alpha.view(-1), osc, gate, norm_stats).float()
        _record_arm('关闭CPM路径', mu_nocpm)
        # 3. Zero mean wavelet oscillation path
        mu_noosc = base_model._fuse_and_denorm(cpm_raw, alpha.view(-1), torch.zeros_like(osc), torch.zeros_like(gate), norm_stats).float()
        _record_arm('关闭均值振荡路径', mu_noosc)

        # 4. Zero signed graph bias (beta_sign = 0)
        try:
            for blk in base_model.blocks:
                blk.attn_roi.beta_sign.zero_()
            base_model.cpm_head.loop_core.beta_sign_steps.zero_()
            mu_nosign, _ = base_model(x, condition=cond, num_samples=0)
        finally:
            for blk, ob in zip(base_model.blocks, orig_enc_sign):
                blk.attn_roi.beta_sign.copy_(ob)
            base_model.cpm_head.loop_core.beta_sign_steps.copy_(orig_loop_sign)
        _record_arm('置零有符号图偏置', mu_nosign.float())

        # 5 & 6. Filter out Slow-5 / Slow-4 from history under fixed original RevIN stats
        with fixed_revin(base_model, norm_stats):
            x_s5 = _band_filter_history(x[:, :, 0, :], 0.010, 0.027, tr=tr_sec, keep_band=False).unsqueeze(2)
            mu_nos5, _ = base_model(x_s5, condition=cond, num_samples=0)
            x_s4 = _band_filter_history(x[:, :, 0, :], 0.027, 0.073, tr=tr_sec, keep_band=False).unsqueeze(2)
            mu_nos4, _ = base_model(x_s4, condition=cond, num_samples=0)
        _record_arm('滤除历史Slow-5', mu_nos5.float())
        _record_arm('滤除历史Slow-4', mu_nos4.float())

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    recon_all = np.concatenate(recon_errs)
    recon_med = float(np.median(recon_all))
    recon_max = float(np.max(recon_all))
    if recon_med >= 1e-4:
        raise AssertionError(f'Q1.1 归一化路径重建中位误差超标: {recon_med:.3e} >= 1e-4')

    share_rows = []
    for seg_lbl, _, _ in SUB_HORIZONS:
        share_rows.append({
            '队列': cohort, '分析类型': '三路径份额分解', '分组或干预臂': seg_lbl,
            'CPM份额': float(np.nanmean(_subj_mean(np.concatenate(share_buf[f'{seg_lbl}__cpm']), inv, n_subj))),
            '基础振荡份额': float(np.nanmean(_subj_mean(np.concatenate(share_buf[f'{seg_lbl}__base']), inv, n_subj))),
            '振荡增益份额': float(np.nanmean(_subj_mean(np.concatenate(share_buf[f'{seg_lbl}__gate']), inv, n_subj))),
            '抵消保留比': float(np.nanmean(_subj_mean(np.concatenate(share_buf[f'{seg_lbl}__cancel']), inv, n_subj))),
            '重建中位误差': recon_med,
            'MAE_H1_8': np.nan, 'MAE_H1_32': np.nan, 'Temporal_PCC_H1_8': np.nan,
            'Mean_FC64_PCC': np.nan, 'Mean_PSD_H17_32': np.nan, 'Mean_PSD_H1_32': np.nan,
        })

    arm_names = ['完整V9基线', '关闭CPM路径', '关闭均值振荡路径', '置零有符号图偏置', '滤除历史Slow-5', '滤除历史Slow-4']
    int_rows = []
    for arm in arm_names:
        row = {
            '队列': cohort, '分析类型': '冻结路径干预', '分组或干预臂': arm,
            'CPM份额': np.nan, '基础振荡份额': np.nan, '振荡增益份额': np.nan,
            '抵消保留比': np.nan, '重建中位误差': recon_med,
        }
        for mk, col in (
            ('mae_h1_8', 'MAE_H1_8'), ('mae_h1_32', 'MAE_H1_32'),
            ('temporal_pcc_h1_8', 'Temporal_PCC_H1_8'),
            ('mean_fc64_pcc', 'Mean_FC64_PCC'),
            ('mean_psd_h17_32', 'Mean_PSD_H17_32'), ('mean_psd_h1_32', 'Mean_PSD_H1_32'),
        ):
            row[col] = float(np.nanmean(_subj_mean(np.concatenate(int_buf[(arm, mk)]), inv, n_subj)))
        int_rows.append(row)

    return share_rows, int_rows, {'recon_median': recon_med, 'recon_max': recon_max, 'n_subjects': n_subj}


@torch.no_grad()
def run_q11_horizon_band_operator(
    base_model,
    loader,
    owner,
    margs,
    bundle: dict,
    meta_df: pd.DataFrame,
    cohort: str,
    device: torch.device,
    *,
    n_subjects: int = 32,
    anchors_per_subj: int = 2,
    delta_sd: float = 0.05,
) -> tuple[np.ndarray, list[dict]]:
    """计算 116-ROI × 32-TR × 3 频带一阶敏感性跨区交互占比 R_inter(h, b)。"""
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    tr_sec = float(getattr(margs, 'tr_seconds', 2.0))

    # Collect all test samples first into CPU tensors to select exact stratified subset (32 subj × 2 anchors = 64)
    xs_all, conds_subjs, anchors_cnt = [], [], defaultdict(int)
    raw_batches = []
    all_subjs = []
    for batch in loader:
        all_subjs.extend(str(s) for s in batch['subj_id'])
        raw_batches.append(batch)
    uniq_subjs = np.unique(np.asarray(all_subjs, dtype=str))
    sel_idx = _stratified_subject_subset(uniq_subjs, meta_df, target_n=n_subjects, seed=20261225)
    sel_set = set(uniq_subjs[sel_idx].tolist())

    sel_x, sel_sid = [], []
    for batch in raw_batches:
        bx = batch['x'] if 'x' in batch else batch[0]
        # Use forecast_batch on CPU cleanly
        x_t, _, mask_t, _, _ = forecast_batch(batch, torch.device('cpu'))
        complete = (mask_t > 0).all(dim=-1)
        for bi, sid in enumerate(batch['subj_id']):
            s = str(sid)
            if s in sel_set and bool(complete[bi].item()) and anchors_cnt[s] < anchors_per_subj:
                anchors_cnt[s] += 1
                sel_x.append(x_t[bi])
                sel_sid.append(s)

    x_sub = torch.stack(sel_x, dim=0).to(device)  # [N_sel, F, 1, 64]
    cond_sub = mapped_cond({'subj_id': sel_sid}, owner, margs, bundle, view, device)
    n_sel, f_dim, _, k_len = x_sub.shape
    mu_base, aux_base = base_model(x_sub, condition=cond_sub, num_samples=0)
    mu_base = mu_base.float()
    norm_stats = aux_base['norm_stats']

    # Band-pass filtered history components for each band
    x_grid = x_sub[:, :, 0, :].float()  # [N, F, 64]
    hist_std = x_grid.std(dim=-1, keepdim=True).clamp_min(1e-5)  # [N, F, 1]
    r_inter_bh = np.zeros((len(BAND_RANGES), 32), dtype=np.float64)
    rows = []

    with fixed_revin(base_model, norm_stats):
        for bi_band, (bname, flo, fhi) in enumerate(BAND_RANGES):
            x_band = _band_filter_history(x_grid, flo, fhi, tr=tr_sec, keep_band=True)
            # Normalize band perturbation amplitude to delta_sd * hist_std per ROI
            b_rms = x_band.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
            pert_unit = x_band * (delta_sd * hist_std / b_rms)  # [N, F, 64]

            e_inter_h = torch.zeros((n_sel, 32), device=device, dtype=torch.float64)
            e_intra_h = torch.zeros((n_sel, 32), device=device, dtype=torch.float64)
            for j in tqdm(range(f_dim), desc=f'Q1.1-Op[{cohort}/{bname}]', leave=False):
                xp = x_sub.clone()
                xp[:, j, 0, :] = xp[:, j, 0, :] + pert_unit[:, j, :]
                mu_p, _ = base_model(xp, condition=cond_sub, num_samples=0)
                diff_sq = (mu_p.float() - mu_base).square().double()  # [N, F, 32]
                intra_j = diff_sq[:, j, :]                            # [N, 32]
                tot_j = diff_sq.sum(dim=1)                            # [N, 32]
                e_intra_h += intra_j
                e_inter_h += (tot_j - intra_j)

            ratio_nh = (e_inter_h / (e_inter_h + e_intra_h).clamp_min(1e-12)).cpu().numpy()  # [N, 32]
            # Subject-equal aggregation
            s_arr = np.asarray(sel_sid, dtype=str)
            u_s, inv_s = np.unique(s_arr, return_inverse=True)
            subj_r = np.stack([ratio_nh[inv_s == i].mean(axis=0) for i in range(len(u_s))], axis=0)  # [N_s, 32]
            mean_h = subj_r.mean(axis=0)
            sd_h = subj_r.std(axis=0, ddof=1)
            r_inter_bh[bi_band] = mean_h
            for h_idx in range(32):
                rows.append({
                    '队列': cohort, '频带': bname, '步号': h_idx + 1,
                    'R_inter均值': float(mean_h[h_idx]), 'R_inter标准差': float(sd_h[h_idx]),
                    '被试数': int(len(u_s)), '锚点数': int(n_sel),
                })

    return r_inter_bh, rows


@torch.no_grad()
def run_q12_kernel_ablation_and_dmd(
    base_model,
    cal_obj,
    loader,
    owner,
    margs,
    bundle: dict,
    cohort: str,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> tuple[list[dict], dict]:
    """Q1.2：七臂保单帧边际核解耦 + 单列空间消融 L=0 + 系综 Exact DMD 对齐。"""
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    tr_sec = float(getattr(margs, 'tr_seconds', 2.0))
    dfc_w = int(getattr(margs, 'dfc_window', 8))
    dfc_s = int(getattr(margs, 'dfc_stride', 4))

    arms = (
        'Arm0_完整校准',
        'Arm1_未校准',
        'Arm2_仅共享复振子',
        'Arm3_仅局域复振子',
        'Arm4_实局域无旋转',
        'Arm5_实共享无旋转',
        'Arm6_零时间耦合置换',
        '空间消融_无低秩L0',
    )
    buf: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    subj_list: list[str] = []
    max_nll_diff = {a: 0.0 for a in arms[:7]}

    # Collect DMD frequencies across first 2 anchors/subject for tractability (~436-502 anchors)
    dmd_true_list, dmd_ens_list, dmd_fz_list = [], [], []
    dmd_subj_cnt: dict[str, int] = defaultdict(int)

    for bi, batch in enumerate(tqdm(loader, desc=f'Q1.2[{cohort}]', leave=False)):
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, margs, bundle, view, device)
        b, f, h = target.shape
        tgt = target.float()
        ht = x[:, :, 0, -32:].float()
        complete = (mask > 0).all(dim=-1)

        # Single backbone forward -> raw aux, then calibrated aux via SharedDampingCalibrator
        mu, aux_raw = base_model(x, condition=cond, num_samples=0, return_temporal_logits=True)
        mu = mu.float()
        aux_cal = cal_obj(aux_raw)

        cov_raw = _cov_from_aux(aux_raw, b)
        cov_cal = _cov_from_aux(aux_cal, b)
        L = cov_cal['L'].float()
        sigma = cov_cal['sigma'].float()
        rz_cal = cov_cal['rho_z'].float()
        rz_raw = cov_raw['rho_z'].float()
        wz = cov_cal['omega_z'].float()
        ru = cov_cal['rho_u'].float()
        wu = cov_cal['omega_u'].float()
        zeros_z = torch.zeros_like(rz_cal)
        zeros_u = torch.zeros_like(ru)
        zeros_L = torch.zeros_like(L)

        # Reference single-frame NLL for marginal-invariance check
        nll_ref, _ = low_rank_gaussian_nll_per_horizon(mu, tgt, L, sigma, per_dim=True)
        nll_ref_b = nll_ref.mean(dim=-1)

        # Independent paired-horizon log score baseline (rho_z=0, rho_u=0)
        cov_ind = {'L': L, 'sigma': sigma, 'rho_z': zeros_z, 'omega_z': zeros_z, 'rho_u': zeros_u, 'omega_u': zeros_u}
        sums_ind, cnts_ind = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=ALL_LAGS, chunk_size=256)
        pls_ind = (sums_ind / cnts_ind.clamp_min(1)).masked_fill(cnts_ind == 0, float('nan'))

        arm_specs = {
            'Arm0_完整校准': (L, rz_cal, wz, ru, wu, False),
            'Arm1_未校准': (L, rz_raw, wz, ru, wu, False),
            'Arm2_仅共享复振子': (L, rz_cal, wz, zeros_u, None, False),
            'Arm3_仅局域复振子': (L, zeros_z, None, ru, wu, False),
            'Arm4_实局域无旋转': (L, rz_cal, wz, ru, None, False),
            'Arm5_实共享无旋转': (L, rz_cal, None, ru, wu, False),
            'Arm6_零时间耦合置换': (L, zeros_z, None, zeros_u, None, True),
            '空间消融_无低秩L0': (zeros_L, zeros_z, None, ru, wu, False),
        }

        for arm_name, (a_L, a_rz, a_wz, a_ru, a_wu, do_shuffle) in arm_specs.items():
            # Verify single-frame NLL invariance on Arms 0..6
            if arm_name != '空间消融_无低秩L0':
                nll_a, _ = low_rank_gaussian_nll_per_horizon(mu, tgt, a_L, sigma, per_dim=True)
                diff_max = float((nll_a.mean(dim=-1) - nll_ref_b).abs().max().item())
                max_nll_diff[arm_name] = max(max_nll_diff[arm_name], diff_max)

            gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)
            samp = reparameterized_complex_ar1_sample(
                mu, a_L, sigma, a_rz, a_ru, a_wz,
                num_samples=num_samples, omega_u=a_wu, generator=gen,
            )
            if do_shuffle:
                shuf_gen = torch.Generator(device=device).manual_seed(int(sample_seed) + 99991 + bi)
                samp = shuffle_sample_time(samp, generator=shuf_gen)

            cov_arm = {
                'L': a_L, 'sigma': sigma,
                'rho_z': a_rz,
                'omega_z': zeros_z if a_wz is None else a_wz,
                'rho_u': a_ru,
            }
            if a_wu is not None:
                cov_arm['omega_u'] = a_wu
            sums_a, cnts_a = paired_horizon_log_scores(mu, tgt, cov_arm, mask, lags=ALL_LAGS, chunk_size=256)
            pls_a = (sums_a / cnts_a.clamp_min(1)).masked_fill(cnts_a == 0, float('nan'))
            if arm_name == '空间消融_无低秩L0':
                cov_ind_l0 = {'L': zeros_L, 'sigma': sigma, 'rho_z': zeros_z, 'omega_z': zeros_z, 'rho_u': zeros_u}
                s_i0, c_i0 = paired_horizon_log_scores(mu, tgt, cov_ind_l0, mask, lags=ALL_LAGS, chunk_size=256)
                pls_i0 = (s_i0 / c_i0.clamp_min(1)).masked_fill(c_i0 == 0, float('nan'))
                gain_a = pls_i0 - pls_a
            else:
                gain_a = pls_ind - pls_a

            sm = sample_psd_fc_metrics(samp, tgt, mask)
            lh = sample_long_horizon_metrics(samp, tgt, mask, ht, tr_seconds=tr_sec, dfc_window=dfc_w, dfc_stride=dfc_s)
            acf = residual_acf1_error(mu, tgt, samp)
            _, _, _, vs_tp = variogram_score_components(samp, tgt, mask=mask, p=0.5, eps=1e-8)

            buf[(arm_name, 'sample_psd_h17_32')].append(sm['sample_psd_shape_pcc_h17_32'].cpu().numpy())
            buf[(arm_name, 'sample_psd_h1_32')].append(sm['sample_psd_shape_pcc_h1_32'].cpu().numpy())
            buf[(arm_name, 'sample_band_slow5_error')].append(lh['sample_band_slow5_error'].cpu().numpy())
            buf[(arm_name, 'sample_band_slow4_error')].append(lh['sample_band_slow4_error'].cpu().numpy())
            buf[(arm_name, 'residual_acf1_error')].append(acf['residual_acf1_error'].cpu().numpy())
            buf[(arm_name, 'vs_temporal')].append(vs_tp.masked_fill(~complete, float('nan')).cpu().numpy())
            buf[(arm_name, 'pls_heldout')].append(pls_a[:, len(FIT_LAGS):].nanmean(dim=-1).cpu().numpy())
            for j_lag, lag in enumerate(ALL_LAGS):
                buf[(arm_name, f'G_{lag}')].append(gain_a[:, j_lag].cpu().numpy())

            # Collect DMD for Arm0_完整校准 on up to 2 complete anchors per subject
            if arm_name == 'Arm0_完整校准':
                tgt_np = tgt.cpu().numpy()
                samp_np = samp[:, :6].cpu().numpy()  # 6 ensemble draws per anchor for fast low-variance median freq
                fz_np = cov_cal['freq_z_hz'].mean(dim=-1).cpu().numpy()
                for idx_b, sid in enumerate(batch['subj_id']):
                    s_str = str(sid)
                    if bool(complete[idx_b].item()) and dmd_subj_cnt[s_str] < 2:
                        dmd_subj_cnt[s_str] += 1
                        f_true = _exact_dmd_dominant_freq_hz(tgt_np[idx_b], tr=tr_sec)
                        f_samps = [_exact_dmd_dominant_freq_hz(samp_np[idx_b, si], tr=tr_sec) for si in range(samp_np.shape[1])]
                        f_ens = float(np.nanmedian(f_samps)) if np.any(np.isfinite(f_samps)) else float('nan')
                        dmd_true_list.append(f_true)
                        dmd_ens_list.append(f_ens)
                        dmd_fz_list.append(float(fz_np[idx_b]))

        subj_list.extend(str(s) for s in batch['subj_id'])

    # Strict invariance check across Arms 0..6
    for a_name, dmax in max_nll_diff.items():
        if dmax >= 1e-6:
            raise AssertionError(f'Q1.2 保边际核消融单帧 NLL 守恒失败 [{cohort}/{a_name}]: max|diff|={dmax:.3e}')

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    rows = []
    arm_g: dict[str, dict[int, float]] = {}
    for arm_name in arms:
        row = {
            '队列': cohort, '反事实臂': arm_name,
            '保单帧边际': arm_name != '空间消融_无低秩L0',
            '单帧NLL最大偏差': max_nll_diff.get(arm_name, np.nan),
        }
        arm_g[arm_name] = {}
        for mk in ('sample_psd_h17_32', 'sample_psd_h1_32', 'sample_band_slow5_error',
                   'sample_band_slow4_error', 'residual_acf1_error', 'vs_temporal', 'pls_heldout'):
            row[mk] = float(np.nanmean(_subj_mean(np.concatenate(buf[(arm_name, mk)]), inv, n_subj)))
        for lag in ALL_LAGS:
            gv = float(np.nanmean(_subj_mean(np.concatenate(buf[(arm_name, f'G_{lag}')]), inv, n_subj)))
            row[f'G_{lag}'] = gv
            arm_g[arm_name][lag] = gv
        rows.append(row)

    # Append explicit nonlinear interaction row: Full - Shared - Local
    inter_row = {'队列': cohort, '反事实臂': '非加性交互_Full减Shared减Local', '保单帧边际': True, '单帧NLL最大偏差': 0.0}
    for lag in ALL_LAGS:
        inter_row[f'G_{lag}'] = arm_g['Arm0_完整校准'][lag] - arm_g['Arm2_仅共享复振子'][lag] - arm_g['Arm3_仅局域复振子'][lag]
    rows.append(inter_row)

    dt = np.asarray(dmd_true_list, dtype=np.float64)
    de = np.asarray(dmd_ens_list, dtype=np.float64)
    dfz = np.asarray(dmd_fz_list, dtype=np.float64)
    ok_te = np.isfinite(dt) & np.isfinite(de)
    ok_ef = np.isfinite(de) & np.isfinite(dfz)
    dmd_summary = {
        'cohort': cohort,
        'n_anchors': int(len(dt)),
        'true_dmd_median_hz': float(np.nanmedian(dt)),
        'ens_dmd_median_hz': float(np.nanmedian(de)),
        'explicit_fz_median_hz': float(np.nanmedian(dfz)),
        'corr_ens_vs_true_dmd': float(stats.pearsonr(de[ok_te], dt[ok_te])[0]) if ok_te.sum() > 5 else float('nan'),
        'corr_ens_vs_explicit_fz': float(stats.pearsonr(de[ok_ef], dfz[ok_ef])[0]) if ok_ef.sum() > 5 else float('nan'),
    }
    return rows, dmd_summary


def analyze_local_osc_cortical_map(
    ckpts_by_seed: dict[str, tuple[str, str]],
    atlas: pd.DataFrame,
    device: torch.device,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """提取三随机种子 116-ROI 静态局域复振子 (rho_u, freq_u_hz) 皮层分布与跨种子一致度。"""
    nets = atlas['对应网络'].astype(str).to_numpy()
    names = atlas['micro命名'].astype(str).to_numpy()
    rows = []
    cache_arrays: dict[str, np.ndarray] = {}

    for cohort_idx, cohort in enumerate(('HC', 'MDD')):
        seed_ru, seed_fu = {}, {}
        for s_tag, pair in ckpts_by_seed.items():
            ckpt = pair[cohort_idx]
            if not Path(ckpt).is_file():
                continue
            mdl, _, _, _ = _load_prob_checkpoint(ckpt, device)
            _, ru = mdl.cov_head.rho_values()
            fu = mdl.cov_head.local_freq_values()
            seed_ru[s_tag] = ru.detach().cpu().numpy()
            seed_fu[s_tag] = fu.detach().cpu().numpy()
            del mdl

        ru0, fu0 = seed_ru['Seed-0'], seed_fu['Seed-0']
        cache_arrays[f'{cohort}_rho_u_116'] = ru0
        cache_arrays[f'{cohort}_freq_u_hz_116'] = fu0

        # Cross-seed Spearman consistency
        s_tags = list(seed_fu.keys())
        for i in range(len(s_tags)):
            for j in range(i + 1, len(s_tags)):
                r_fu = float(stats.spearmanr(seed_fu[s_tags[i]], seed_fu[s_tags[j]])[0])
                r_ru = float(stats.spearmanr(seed_ru[s_tags[i]], seed_ru[s_tags[j]])[0])
                rows.append({
                    '队列': cohort, '维度': '跨种子空间一致性', '类别': f'{s_tags[i]}_vs_{s_tags[j]}',
                    'ROI数': 116, 'freq_u_Hz均值': r_fu, 'freq_u_Hz中位': np.nan, 'freq_u_Hz标准差': np.nan,
                    'rho_u均值': r_ru, 'rho_u中位': np.nan, 'rho_u标准差': np.nan,
                })

        # Left-Right hemisphere symmetry across L/R paired AAL ROIs
        l_idx, r_idx = [], []
        name_to_idx = {n: idx for idx, n in enumerate(names)}
        for idx, n in enumerate(names):
            if n.endswith('_L'):
                pair_n = n[:-2] + '_R'
                if pair_n in name_to_idx:
                    l_idx.append(idx)
                    r_idx.append(name_to_idx[pair_n])
        if l_idx:
            sym_fu = float(stats.spearmanr(fu0[l_idx], fu0[r_idx])[0])
            sym_ru = float(stats.spearmanr(ru0[l_idx], ru0[r_idx])[0])
            rows.append({
                '队列': cohort, '维度': '左右半球对称性', '类别': f'L_vs_R({len(l_idx)}对)',
                'ROI数': len(l_idx), 'freq_u_Hz均值': sym_fu, 'freq_u_Hz中位': np.nan, 'freq_u_Hz标准差': np.nan,
                'rho_u均值': sym_ru, 'rho_u中位': np.nan, 'rho_u标准差': np.nan,
            })

        # 7 functional network summary
        for net in list(dict.fromkeys(nets.tolist())):
            m = (nets == net)
            rows.append({
                '队列': cohort, '维度': '七大功能网络', '类别': net,
                'ROI数': int(m.sum()),
                'freq_u_Hz均值': float(fu0[m].mean()), 'freq_u_Hz中位': float(np.median(fu0[m])), 'freq_u_Hz标准差': float(fu0[m].std(ddof=1)),
                'rho_u均值': float(ru0[m].mean()), 'rho_u中位': float(np.median(ru0[m])), 'rho_u标准差': float(ru0[m].std(ddof=1)),
            })
            cache_arrays[f'{cohort}_net_{net}_freq_u'] = fu0[m]
            cache_arrays[f'{cohort}_net_{net}_rho_u'] = ru0[m]

    return rows, cache_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--seed1_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/HC/pretrain_best.pt')
    parser.add_argument('--seed1_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/MDD/finetune_best.pt')
    parser.add_argument('--seed2_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/HC/pretrain_best.pt')
    parser.add_argument('--seed2_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/MDD/finetune_best.pt')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准可解释性分析'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    figs = args.out_dir / '图片'
    for d in (tables, notes, inter, figs):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    meta_df = load_subject_metadata(Path(args.data_root))

    q11_path_rows, q11_op_rows, q11_param_rows = [], [], []
    q12_ablation_rows = []
    dmd_summaries = []
    q1_cache: dict[str, np.ndarray] = {}
    q1_meta: dict = {'Q1.1重建守恒': {}, 'Q1.1静态参数摘要': {}, 'Q1.2_DMD对齐': []}

    for cohort, ckpt, ref_key in (
        ('HC', args.hc_ckpt, 'HC-train'),
        ('MDD', args.mdd_ckpt, 'MDD-train'),
    ):
        sha = sha256_file(Path(ckpt))
        base_model, margs, bundle, _ = _load_prob_checkpoint(ckpt, device)
        loader, owner, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
        cal_obj = load_shared_damping_reference(
            args.cal_ref, ref_key=ref_key, alpha=0.0, enabled=True,
            model=base_model, expected_sha256=sha, expected_split_hash=split_h,
        ).to(device)

        p_rows, gamma_lh, p_summ = extract_static_parameters(base_model, cohort)
        q11_param_rows.extend(p_rows)
        q1_cache[f'{cohort}_gamma_graph_3x32'] = gamma_lh
        q1_meta['Q1.1静态参数摘要'][cohort] = p_summ

        sh_rows, in_rows, recon_info = run_q11_mean_and_interventions(
            base_model, loader, owner, margs, bundle, cohort, device
        )
        q11_path_rows.extend(sh_rows)
        q11_path_rows.extend(in_rows)
        q1_meta['Q1.1重建守恒'][cohort] = recon_info

        r_inter_bh, op_rows = run_q11_horizon_band_operator(
            base_model, loader, owner, margs, bundle, meta_df, cohort, device
        )
        q11_op_rows.extend(op_rows)
        q1_cache[f'{cohort}_R_inter_3x32'] = r_inter_bh

        ab_rows, dmd_s = run_q12_kernel_ablation_and_dmd(
            base_model, cal_obj, loader, owner, margs, bundle, cohort, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed,
        )
        q12_ablation_rows.extend(ab_rows)
        dmd_summaries.append(dmd_s)

        del base_model, cal_obj
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    q1_meta['Q1.2_DMD对齐'] = dmd_summaries

    cort_rows, cort_cache = analyze_local_osc_cortical_map(
        {
            'Seed-0': (args.hc_ckpt, args.mdd_ckpt),
            'Seed-1': (args.seed1_hc, args.seed1_mdd),
            'Seed-2': (args.seed2_hc, args.seed2_mdd),
        },
        atlas, device,
    )
    q1_cache.update(cort_cache)
    for ds in dmd_summaries:
        cort_rows.append({
            '队列': ds['cohort'], '维度': 'Exact_DMD模态对齐', '类别': f'有效锚点({ds["n_anchors"]})',
            'ROI数': ds['n_anchors'],
            'freq_u_Hz均值': ds['ens_dmd_median_hz'],
            'freq_u_Hz中位': ds['true_dmd_median_hz'],
            'freq_u_Hz标准差': ds['explicit_fz_median_hz'],
            'rho_u均值': ds['corr_ens_vs_true_dmd'],
            'rho_u中位': ds['corr_ens_vs_explicit_fz'],
            'rho_u标准差': np.nan,
        })

    pd.DataFrame(q11_path_rows).to_csv(tables / 'Q1_均值路径分解与干预对照.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(q11_op_rows).to_csv(tables / 'Q1_时距频带跨区交互占比与内部参数.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(q11_param_rows).to_csv(tables / 'Q1_内部图偏置与小波参数明细.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(q12_ablation_rows).to_csv(tables / 'Q1_双复振子七臂保边际核消融.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cort_rows).to_csv(tables / 'Q1_局域复振子皮层参数与DMD对齐.csv', index=False, encoding='utf-8-sig')

    np.savez_compressed(inter / 'Q1_绘图缓存.npz', **q1_cache)
    (notes / 'Q1_机制审计摘要.json').write_text(json.dumps(q1_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Q1 multiscale mechanism audit complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
