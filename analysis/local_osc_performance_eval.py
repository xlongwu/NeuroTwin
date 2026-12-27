# coding=utf-8
"""NeuroTwin 局域复振子与共享阻尼校准方案统一 FP32 性能评估入口。

严格遵循《模型性能对比方案》与《局域复振子与共享阻尼校准性能分析方案》：
  - P1：全时距核心八指标主表（严格隔离 Table 1 均值轨与 Table 2 采样轨及 FC64/FC32 窗口）；
  - P2：三段分时距（H1-8 / H9-16 / H17-32）与逐时距（h=1..32）连续演化及被试 Bootstrap 区间；
  - P3：多置信水平概率校准曲线、20-bin PIT 均匀性、统一口径方差比 R_var(h)=PredVar/EmpVar、
        经验空间协方差非对角 PCC 与跨时距联合动力学（PLS / G_d / ACF1 / Slow-4/5 / 有限窗 FC）；
  - P4：四级递进消融链（配对 Wilcoxon + t-CI + Bootstrap CI + BH-FDR + 不变量守恒硬断言）、
        三随机种子稳定性复核，以及 7 网络、主要采集站点、仅 TR=2.0 s 与低头动分层敏感性。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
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
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.prob_eval import (
    _bh_fdr,
    _build_cohort_loader_for_ckpt,
    _load_prob_checkpoint,
    empirical_spatial_cov_summary,
)
from analysis.shared_damping_val_scan import (
    FIT_LAGS,
    HELD_OUT_LAGS,
    _cov_from_aux,
    _effective_temporal_sample_size,
    _pcc_1d_torch,
)
from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    VIEW_FULL,
    mapped_cond,
    residual_acf1_error,
    sample_psd_fc_metrics,
)
from main import forecast_batch
from model import default_data_root
from models.probabilistic import DEFAULT_SAMPLE_SEED
from models.temporal_calibration import SharedDampingForecast, load_shared_damping_reference
from train.forecast_metrics import (
    H32_STAGE_LABELS,
    h32_stage_metrics,
    horizon_metrics,
    network_spectral_metrics,
    sample_long_horizon_metrics,
)
from train.losses import _get_triu_indices, _valid_horizon_mask, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import compute_probabilistic_horizon_metrics, variogram_score_components

NOMINAL_LEVELS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
PIT_BINS: int = 20
STAGE_SLICES: tuple[tuple[str, int, int], ...] = (
    ('H1-8', 0, 8),
    ('H9-16', 8, 16),
    ('H17-32', 16, 32),
    ('H1-32', 0, 32),
)
INVARIANT_UNDER_CAL: frozenset[str] = frozenset({
    'mae_h1_32',
    'rmse_h1_32',
    'temporal_pcc_h1_32',
    'mean_fc32_pcc',
    'mean_fc64_pcc',
    'mean_psd_pcc_h1_32',
    'nll',
    'mahalanobis_ratio',
    'gauss_coverage_90',
    'low_rank_var_ratio',
    'mae_h1_8',
    'rmse_h1_8',
})
LOWER_IS_BETTER: frozenset[str] = frozenset({
    'mae_h1_32', 'rmse_h1_32', 'crps', 'energy_score', 'variogram_score',
    'nll', 'pls_fit', 'pls_heldout', 'residual_acf1_error',
    'sample_band_slow4_error', 'sample_band_slow5_error',
    'mae_h1_8', 'rmse_h1_8', 'mae_h9_16', 'crps_h9_16', 'es_h17_32', 'vs_h17_32',
})


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _subj_mean_1d(values: np.ndarray, subj_inv: np.ndarray, n_subj: int) -> np.ndarray:
    out = np.full(n_subj, np.nan, dtype=np.float64)
    for idx in range(n_subj):
        sel = values[subj_inv == idx]
        fin = sel[np.isfinite(sel)]
        if fin.size:
            out[idx] = float(fin.mean())
    return out


def _subj_mean_2d(values: np.ndarray, subj_inv: np.ndarray, n_subj: int) -> np.ndarray:
    cols = values.shape[1]
    out = np.full((n_subj, cols), np.nan, dtype=np.float64)
    for idx in range(n_subj):
        sel = values[subj_inv == idx]
        if sel.size:
            with np.errstate(invalid='ignore'):
                out[idx] = np.nanmean(sel, axis=0)
    return out


def _pcc_last_dim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a - a.mean(dim=-1, keepdim=True)
    bc = b - b.mean(dim=-1, keepdim=True)
    denom = (ac.square().sum(dim=-1) * bc.square().sum(dim=-1)).sqrt().clamp_min(1e-8)
    return (ac * bc).sum(dim=-1) / denom


def _stage_sample_fc_psd(
    samples: torch.Tensor,
    target: torch.Tensor,
    complete: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """段内 [start, end) 逐轨迹 Sample FC PCC 与 Sample PSD PCC 的样本均值（[B]）。"""
    b, s_num, f, _ = samples.shape
    seg_s = samples[..., start:end].float()
    seg_t = target[..., start:end].float()
    iu = _get_triu_indices(f, samples.device)
    fc_t = correlation_matrix(seg_t)[:, iu[0], iu[1]]
    fc_s = correlation_matrix(seg_s.reshape(b * s_num, f, end - start))[:, iu[0], iu[1]].reshape(b, s_num, -1)
    fc_pcc = _pcc_last_dim(fc_s, fc_t.unsqueeze(1)).nanmean(dim=1)

    varying = seg_t.std(dim=-1, correction=0) > 1e-8
    ps = torch.fft.rfft(seg_s - seg_s.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
    pt = torch.fft.rfft(seg_t - seg_t.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
    psd_roi = _pcc_last_dim(ps, pt.unsqueeze(1))  # [B, S, F]
    psd_pcc = psd_roi.masked_fill(~varying.unsqueeze(1), float('nan')).nanmean(dim=-1).nanmean(dim=1)
    return (
        fc_pcc.masked_fill(~complete, float('nan')),
        psd_pcc.masked_fill(~complete, float('nan')),
    )


def _crps_per_roi(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐 ROI 无偏 S(S-1) 经验 CRPS [B, F]（跨全 H 步均值）。"""
    b, s_num, f, h = samples.shape
    samp = samples.float()
    tgt = target.float()
    term1 = (samp - tgt.unsqueeze(1)).abs().mean(dim=1)  # [B, F, H]
    sorted_x, _ = torch.sort(samp, dim=1)
    coeff = 2.0 * torch.arange(s_num, device=samp.device, dtype=torch.float32) - float(s_num - 1)
    term2 = (sorted_x * coeff.view(1, s_num, 1, 1)).sum(dim=1) / float(s_num * (s_num - 1))
    return (term1 - term2).mean(dim=-1)  # [B, F]


def _bootstrap_ci_mean(diff: np.ndarray, *, n_boot: int = 2000, seed: int = 20261225) -> tuple[float, float]:
    n = int(diff.size)
    if n < 2:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


@torch.no_grad()
def evaluate_model_full(
    model,
    loader,
    owner,
    args,
    bundle: dict,
    cohort: str,
    device: torch.device,
    *,
    num_samples: int = 24,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    collect_roi_and_example: bool = False,
    desc: str = '',
) -> dict:
    """单次 FP32 前向计算 P1–P4 全部逐被试、逐时距、校准与诊断指标。"""
    model.eval()
    tr_seconds = float(getattr(args, 'tr_seconds', 2.0))
    dfc_window = int(getattr(args, 'dfc_window', 8))
    dfc_stride = int(getattr(args, 'dfc_stride', 4))
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL

    z_levels = {
        tau: float(stats.norm.ppf(0.5 + 0.5 * tau))
        for tau in NOMINAL_LEVELS
    }
    q_grid = []
    for tau in NOMINAL_LEVELS:
        q_grid.extend([0.5 - 0.5 * tau, 0.5 + 0.5 * tau])
    q_tensor = torch.tensor(q_grid, device=device, dtype=torch.float32)

    buf_1d: dict[str, list[np.ndarray]] = defaultdict(list)
    buf_h: dict[str, list[np.ndarray]] = defaultdict(list)
    buf_roi: dict[str, list[np.ndarray]] = defaultdict(list)
    subj_list: list[str] = []

    emp_var_sum = None
    pred_tot_sum = None
    pred_lr_sum = None
    pred_diag_sum = None
    pred_cov_sum = None
    samp_cov_sum = None
    res_sum = None
    res_outer_sum = None
    n_complete_total = 0
    pit_counts = np.zeros(PIT_BINS, dtype=np.int64)
    example_pack: Optional[dict[str, np.ndarray]] = None

    for bi, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, args, bundle, view, device)
        b, f, h = target.shape
        history_tail = x[:, :, 0, -32:].float()
        gen = torch.Generator(device=device).manual_seed(int(sample_seed) + bi)

        mu, aux = model(x, condition=cond, num_samples=num_samples, generator=gen)
        mu = mu.float()
        tgt = target.float()
        samples = aux['samples'].float()
        cov = _cov_from_aux(aux, b)
        L = cov['L'].float()       # [B, H, F, r]
        sigma = cov['sigma'].float()  # [B, H, F]
        valid = _valid_horizon_mask(mask, b, h, device)
        complete = valid.all(dim=-1)

        # ── P1 & P2: Mean stage & horizon metrics ────────────────────────
        stages = h32_stage_metrics(mu, tgt, mask, anchor, include_local=False)
        for st_lbl, st_key in (
            ('H1', 'h1'), ('H1_8', 'h1_8'), ('H9_16', 'h9_16'),
            ('H17_32', 'h17_32'), ('H1_32', 'h1_32'),
        ):
            idx = H32_STAGE_LABELS.index(st_lbl)
            buf_1d[f'mae_{st_key}'].append(stages['mae'][:, idx].cpu().numpy())
            buf_1d[f'rmse_{st_key}'].append(stages['rmse'][:, idx].cpu().numpy())
            if st_lbl != 'H1':
                buf_1d[f'temporal_pcc_{st_key}'].append(stages['temporal_pcc'][:, idx].cpu().numpy())
                buf_1d[f'mean_fc_pcc_{st_key}'].append(stages['fc_pcc'][:, idx].cpu().numpy())
                buf_1d[f'mean_psd_pcc_{st_key}'].append(stages['psd_shape_pcc'][:, idx].cpu().numpy())
        buf_1d['mean_fc32_pcc'].append(stages['fc_pcc'][:, H32_STAGE_LABELS.index('H1_32')].cpu().numpy())

        hm = horizon_metrics(mu, tgt, mask, anchor)
        buf_h['mae_h'].append(hm['mae'].cpu().numpy())
        buf_h['rmse_h'].append(hm['rmse'].cpu().numpy())
        buf_h['spatial_pcc_h'].append(hm['spatial_pcc'].cpu().numpy())

        net_mean = network_spectral_metrics(
            mu, tgt, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        buf_1d['mean_fc64_pcc'].append(net_mean['fc64_pcc'].cpu().numpy())

        # ── P1 & P2: Sample track metrics ────────────────────────────────
        lh = sample_long_horizon_metrics(
            samples, tgt, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        sm = sample_psd_fc_metrics(samples, tgt, mask)
        buf_1d['sample_fc32_pcc'].append(sm['sample_fc32_pcc'].cpu().numpy())
        buf_1d['sample_fc64_pcc'].append(lh['sample_fc64_pcc'].cpu().numpy())
        buf_1d['sample_psd_pcc_h1_32'].append(sm['sample_psd_shape_pcc_h1_32'].cpu().numpy())
        buf_1d['sample_psd_pcc_h17_32'].append(sm['sample_psd_shape_pcc_h17_32'].cpu().numpy())
        buf_1d['sample_band_slow4_error'].append(lh['sample_band_slow4_error'].cpu().numpy())
        buf_1d['sample_band_slow5_error'].append(lh['sample_band_slow5_error'].cpu().numpy())
        buf_1d['sample_dfc_pattern_pcc'].append(lh['sample_dfc_pattern_pcc'].cpu().numpy())

        prob_h, prob_s = compute_probabilistic_horizon_metrics(mu, L, sigma, samples, tgt, mask)
        buf_h['crps_h'].append(prob_h['crps'].cpu().numpy())
        buf_h['es_h'].append(prob_h['energy_score'].cpu().numpy())
        buf_h['vs_spatial_h'].append(prob_h['vs_spatial'].cpu().numpy())

        buf_1d['crps'].append(np.nanmean(prob_h['crps'].cpu().numpy(), axis=1))
        buf_1d['energy_score'].append(np.nanmean(prob_h['energy_score'].cpu().numpy(), axis=1))
        buf_1d['variogram_score'].append(prob_s['variogram_score'].cpu().numpy())
        buf_1d['vs_spatial'].append(prob_s['vs_spatial'].cpu().numpy())
        buf_1d['vs_temporal'].append(prob_s['vs_temporal'].cpu().numpy())
        buf_1d['nll'].append(np.nanmean(prob_h['nll'].cpu().numpy(), axis=1))
        buf_1d['mahalanobis_ratio'].append(np.nanmean(prob_h['mahalanobis_ratio'].cpu().numpy(), axis=1))
        buf_1d['gauss_coverage_90'].append(np.nanmean(prob_h['gauss_coverage_90'].cpu().numpy(), axis=1))
        buf_1d['coverage_90'].append(np.nanmean(prob_h['coverage_90'].cpu().numpy(), axis=1))
        buf_1d['low_rank_var_ratio'].append(np.nanmean(prob_h['low_rank_var_ratio'].cpu().numpy(), axis=1))

        # Stage-restricted sample CRPS / ES / VS / FC / PSD
        for st_lbl, s0, e0 in (('h1_8', 0, 8), ('h9_16', 8, 16), ('h17_32', 16, 32)):
            buf_1d[f'crps_{st_lbl}'].append(np.nanmean(prob_h['crps'][:, s0:e0].cpu().numpy(), axis=1))
            buf_1d[f'es_{st_lbl}'].append(np.nanmean(prob_h['energy_score'][:, s0:e0].cpu().numpy(), axis=1))
            _, _, vs_sp_st, vs_tp_st = variogram_score_components(
                samples[..., s0:e0], tgt[..., s0:e0], mask=mask[:, s0:e0], p=0.5, eps=1e-8
            )
            vs_sp_m = torch.where(complete, vs_sp_st.mean(dim=-1), vs_sp_st.new_full((b,), float('nan')))
            vs_tot_st = 0.5 * (vs_sp_m + vs_tp_st.masked_fill(~complete, float('nan')))
            buf_1d[f'vs_{st_lbl}'].append(vs_tot_st.cpu().numpy())
            sfc_st, spsd_st = _stage_sample_fc_psd(samples, tgt, complete, s0, e0)
            buf_1d[f'sample_fc_pcc_{st_lbl}'].append(sfc_st.cpu().numpy())
            if st_lbl != 'h17_32':
                buf_1d[f'sample_psd_pcc_{st_lbl}'].append(spsd_st.cpu().numpy())

        # ── P3: Calibration curves, PIT, Variance decomposition & Spatial Cov ──
        lr_var_bhf = L.square().sum(dim=-1)       # [B, H, F]
        diag_var_bhf = sigma.square()             # [B, H, F]
        tot_var_bhf = lr_var_bhf + diag_var_bhf   # [B, H, F]
        std_bfh = tot_var_bhf.transpose(1, 2).clamp_min(1e-12).sqrt()  # [B, F, H]
        err_bfh = tgt - mu
        abs_z = (err_bfh.abs() / std_bfh)

        # Analytic Gaussian coverage across nominal levels
        valid_bfh = valid.unsqueeze(1).expand(b, f, h)
        for tau in NOMINAL_LEVELS:
            tag = f'{int(round(tau * 100)):02d}'
            hit_g = (abs_z <= z_levels[tau]).float().masked_fill(~valid_bfh, float('nan'))
            buf_1d[f'gauss_cov_{tag}'].append(torch.nanmean(hit_g, dim=(1, 2)).cpu().numpy())

        # Empirical quantile coverage across nominal levels
        q_vals = torch.quantile(samples, q_tensor, dim=1)  # [2*L, B, F, H]
        for idx_t, tau in enumerate(NOMINAL_LEVELS):
            tag = f'{int(round(tau * 100)):02d}'
            lo = q_vals[2 * idx_t]
            hi = q_vals[2 * idx_t + 1]
            hit_e = ((tgt >= lo) & (tgt <= hi)).float().masked_fill(~valid_bfh, float('nan'))
            buf_1d[f'emp_cov_{tag}'].append(torch.nanmean(hit_e, dim=(1, 2)).cpu().numpy())

        # 20-bin PIT histogram on valid entries
        if valid.any():
            z_signed = (err_bfh / std_bfh)[valid_bfh]
            pit_u = 0.5 * (1.0 + torch.erf(z_signed / math.sqrt(2.0)))
            pit_idx = torch.clamp((pit_u * PIT_BINS).long(), 0, PIT_BINS - 1)
            pit_counts += torch.bincount(pit_idx, minlength=PIT_BINS).cpu().numpy()

        # Horizon-wise variance & full spatial covariance accumulation on complete anchors
        if complete.any():
            e_c = err_bfh[complete].transpose(1, 2).double()  # [Bc, H, F]
            L_c = L[complete].double()                         # [Bc, H, F, r]
            s_c = sigma[complete].double()                     # [Bc, H, F]
            lr_c = L_c.square().sum(dim=-1)
            dg_c = s_c.square()
            ev = e_c.square().sum(dim=0).cpu().numpy()         # [H, F]
            pv = (lr_c + dg_c).sum(dim=0).cpu().numpy()
            pl = lr_c.sum(dim=0).cpu().numpy()
            pd_ = dg_c.sum(dim=0).cpu().numpy()
            emp_var_sum = ev if emp_var_sum is None else emp_var_sum + ev
            pred_tot_sum = pv if pred_tot_sum is None else pred_tot_sum + pv
            pred_lr_sum = pl if pred_lr_sum is None else pred_lr_sum + pl
            pred_diag_sum = pd_ if pred_diag_sum is None else pred_diag_sum + pd_

            pred_cov_batch = (
                torch.matmul(L_c, L_c.transpose(-1, -2)) + torch.diag_embed(dg_c)
            ).sum(dim=0).cpu().numpy()  # [H, F, F]
            s_res_c = (samples[complete] - mu[complete].unsqueeze(1)).double()  # [Bc, S, F, H]
            s_res_c = s_res_c.permute(0, 3, 1, 2)  # [Bc, H, S, F]
            s_res_c = s_res_c - s_res_c.mean(dim=2, keepdim=True)
            samp_cov_batch = (
                torch.matmul(s_res_c.transpose(-1, -2), s_res_c) / float(max(num_samples - 1, 1))
            ).sum(dim=0).cpu().numpy()
            r_sum_batch = e_c.sum(dim=0).cpu().numpy()
            r_out_batch = torch.matmul(e_c.transpose(0, 1).transpose(-1, -2), e_c.transpose(0, 1)).cpu().numpy()

            pred_cov_sum = pred_cov_batch if pred_cov_sum is None else pred_cov_sum + pred_cov_batch
            samp_cov_sum = samp_cov_batch if samp_cov_sum is None else samp_cov_sum + samp_cov_batch
            res_sum = r_sum_batch if res_sum is None else res_sum + r_sum_batch
            res_outer_sum = r_out_batch if res_outer_sum is None else res_outer_sum + r_out_batch
            n_complete_total += int(complete.sum().item())

        # ── P3: Cross-horizon dynamics & finite-window FC diagnostics ────
        acf = residual_acf1_error(mu, tgt, samples)
        buf_1d['residual_acf1_error'].append(acf['residual_acf1_error'].cpu().numpy())
        buf_1d['residual_acf1_sample'].append(acf['residual_acf1_sample'].cpu().numpy())
        buf_1d['residual_acf1_true'].append(acf['residual_acf1_true'].cpu().numpy())

        iu = _get_triu_indices(f, device)
        fc_true = correlation_matrix(tgt)[:, iu[0], iu[1]]
        fc_s = correlation_matrix(samples.reshape(b * num_samples, f, h))[:, iu[0], iu[1]].reshape(b, num_samples, -1)
        fc_mean = fc_s.mean(dim=1)
        buf_1d['pcc_mean_fc32'].append(_pcc_1d_torch(fc_mean, fc_true).masked_fill(~complete, float('nan')).cpu().numpy())
        buf_1d['fc32_sample_dispersion'].append(
            fc_s.std(dim=1, correction=1).mean(dim=-1).masked_fill(~complete, float('nan')).cpu().numpy()
        )
        s_neff = _effective_temporal_sample_size(samples - mu.unsqueeze(1), max_lag=10).mean(dim=(1, 2))
        t_neff = _effective_temporal_sample_size(tgt - mu, max_lag=10).mean(dim=-1)
        buf_1d['n_eff_time_sample'].append(s_neff.masked_fill(~complete, float('nan')).cpu().numpy())
        buf_1d['n_eff_time_true'].append(t_neff.masked_fill(~complete, float('nan')).cpu().numpy())

        buf_1d['rho_z_mean'].append(cov['rho_z'].mean(dim=-1).cpu().numpy())
        buf_1d['rho_u_mean'].append(cov['rho_u'].mean(dim=-1).cpu().numpy())
        buf_1d['freq_z_mean_hz'].append(cov['freq_z_hz'].mean(dim=-1).cpu().numpy())
        if 'freq_u_hz' in cov:
            buf_1d['freq_u_mean_hz'].append(cov['freq_u_hz'].mean(dim=-1).cpu().numpy())

        sums, cnts = paired_horizon_log_scores(mu, tgt, cov, mask, lags=ALL_LAGS, chunk_size=256)
        pls = (sums / cnts.clamp_min(1)).masked_fill(cnts == 0, float('nan'))
        cov_ind = {
            'L': L, 'sigma': sigma,
            'rho_z': torch.zeros_like(cov['rho_z']),
            'omega_z': torch.zeros_like(cov['omega_z']),
            'rho_u': torch.zeros_like(cov['rho_u']),
        }
        if 'omega_u' in cov:
            cov_ind['omega_u'] = torch.zeros_like(cov['omega_u'])
        sums_i, cnts_i = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=ALL_LAGS, chunk_size=256)
        pls_i = (sums_i / cnts_i.clamp_min(1)).masked_fill(cnts_i == 0, float('nan'))
        gain = pls_i - pls
        fit_idx = list(range(len(FIT_LAGS)))
        ho_idx = list(range(len(FIT_LAGS), len(ALL_LAGS)))
        buf_1d['pls_fit'].append(pls[:, fit_idx].nanmean(dim=-1).cpu().numpy())
        buf_1d['pls_heldout'].append(pls[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        buf_1d['pls_indep_heldout'].append(pls_i[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        buf_1d['g_fit'].append(gain[:, fit_idx].nanmean(dim=-1).cpu().numpy())
        buf_1d['g_heldout'].append(gain[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        for j, lag in enumerate(ALL_LAGS):
            buf_1d[f'G_{lag}'].append(gain[:, j].cpu().numpy())

        # ── P4: Per-ROI metrics & anonymized representative example ──────
        if collect_roi_and_example:
            mae_roi = (tgt - mu).abs().mean(dim=-1).masked_fill(~complete.unsqueeze(-1), float('nan'))
            crps_roi = _crps_per_roi(samples, tgt).masked_fill(~complete.unsqueeze(-1), float('nan'))
            ps_full = torch.fft.rfft(samples - samples.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
            pt_full = torch.fft.rfft(tgt - tgt.mean(dim=-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
            psd_roi = _pcc_last_dim(ps_full, pt_full.unsqueeze(1)).nanmean(dim=1)
            psd_roi = psd_roi.masked_fill(~complete.unsqueeze(-1), float('nan'))
            buf_roi['mae_roi'].append(mae_roi.cpu().numpy())
            buf_roi['crps_roi'].append(crps_roi.cpu().numpy())
            buf_roi['sample_psd_roi'].append(psd_roi.cpu().numpy())

            if example_pack is None and complete.any():
                c_idx = int(torch.where(complete)[0][0].item())
                example_pack = {
                    'history': x[c_idx, :, 0, :].float().cpu().numpy(),  # [F, 64]
                    'target': tgt[c_idx].cpu().numpy(),                  # [F, 32]
                    'mu': mu[c_idx].cpu().numpy(),                       # [F, 32]
                    'samples': samples[c_idx].cpu().numpy(),             # [S, F, 32]
                }

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    per_subj = {k: _subj_mean_1d(np.concatenate(v), inv, n_subj) for k, v in buf_1d.items()}
    per_subj_h = {k: _subj_mean_2d(np.concatenate(v, axis=0), inv, n_subj) for k, v in buf_h.items()}
    per_subj_roi = {k: _subj_mean_2d(np.concatenate(v, axis=0), inv, n_subj) for k, v in buf_roi.items()}
    summary = {k: float(np.nanmean(v)) for k, v in per_subj.items()}

    # Calibration curve & error
    cal_curve = []
    ce_g_list, ce_e_list = [], []
    for tau in NOMINAL_LEVELS:
        tag = f'{int(round(tau * 100)):02d}'
        gc = summary[f'gauss_cov_{tag}']
        ec = summary[f'emp_cov_{tag}']
        ce_g_list.append(abs(gc - tau))
        ce_e_list.append(abs(ec - tau))
        cal_curve.append({'nominal': tau, 'gauss_cov': gc, 'emp_cov': ec})
    summary['gauss_cal_error'] = float(np.mean(ce_g_list))
    summary['emp_cal_error'] = float(np.mean(ce_e_list))

    # PIT density
    pit_total = int(pit_counts.sum())
    pit_density = (pit_counts.astype(np.float64) / max(pit_total, 1)) * PIT_BINS

    # Unified variance ratio R_var(h) = PredVar(h) / EmpVar(h) + low-rank & diagonal split
    var_h = {}
    if emp_var_sum is not None and n_complete_total > 0:
        emp_h = np.maximum(emp_var_sum, 1e-12)
        pred_h = np.maximum(pred_tot_sum, 1e-12)
        r_pred_emp = (pred_tot_sum / emp_h).mean(axis=1)  # [H]
        r_lr_emp = (pred_lr_sum / emp_h).mean(axis=1)     # [H]
        r_dg_emp = (pred_diag_sum / emp_h).mean(axis=1)   # [H]
        r_emp_pred = (emp_var_sum / pred_h).mean(axis=1)  # [H] inverse for traceability
        var_h = {
            'pred_div_emp': r_pred_emp,
            'lr_div_emp': r_lr_emp,
            'diag_div_emp': r_dg_emp,
            'emp_div_pred': r_emp_pred,
        }
        summary['h1_var_ratio_pred_div_emp'] = float(r_pred_emp[0])
        summary['h1_lr_div_emp'] = float(r_lr_emp[0])
        summary['h1_diag_div_emp'] = float(r_dg_emp[0])
        summary['h1_32_var_ratio_pred_div_emp'] = float(r_pred_emp.mean())
        summary['h1_var_ratio_emp_div_pred'] = float(r_emp_pred[0])
        summary['h1_32_var_ratio_emp_div_pred'] = float(r_emp_pred.mean())

    # Spatial covariance off-diagonal PCC
    cov_summary = {}
    if pred_cov_sum is not None and n_complete_total > 1:
        cov_summary = empirical_spatial_cov_summary(
            pred_cov_sum, samp_cov_sum, res_sum, res_outer_sum, n_complete_total
        )
        summary['spatial_cov_offdiag_pcc'] = float(cov_summary['stage_summary']['H1_32']['cov_offdiag_pcc'])
        summary['spatial_corr_offdiag_pcc'] = float(cov_summary['stage_summary']['H1_32']['corr_offdiag_pcc'])

    return {
        'subjects': uniq,
        'per_subj': per_subj,
        'per_subj_h': per_subj_h,
        'per_subj_roi': per_subj_roi,
        'summary': summary,
        'cal_curve': cal_curve,
        'pit_density': pit_density,
        'var_h': var_h,
        'example': example_pack,
    }


def _paired_comparison_table(
    cohort: str,
    model_a: str,
    ps_a: dict[str, np.ndarray],
    model_b: str,
    ps_b: dict[str, np.ndarray],
    metrics: list[str],
    *,
    check_invariance: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    pvals = []
    p_indices = []
    invariance_max_diffs: dict[str, float] = {}
    for m in metrics:
        if m not in ps_a or m not in ps_b:
            continue
        a = np.asarray(ps_a[m], dtype=np.float64)
        b = np.asarray(ps_b[m], dtype=np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        if not ok.any():
            continue
        a, b = a[ok], b[ok]
        diff = a - b
        n = int(diff.size)
        ma, mb = float(a.mean()), float(b.mean())
        md = float(diff.mean())
        rel = (md / abs(mb) * 100.0) if abs(mb) > 1e-12 else float('nan')
        max_abs = float(np.max(np.abs(diff)))

        if check_invariance and m in INVARIANT_UNDER_CAL:
            invariance_max_diffs[m] = max_abs
            if max_abs >= 1e-6:
                raise AssertionError(
                    f'校准守恒断言失败 [{cohort}] {m}: max|diff|={max_abs:.3e} >= 1e-6'
                )
            rows.append({
                '队列': cohort, '对比': f'{model_a} vs {model_b}', '指标': m,
                '被试数': n, '模型A均值': ma, '模型B均值': mb,
                '配对差值': md, '相对变化%': rel,
                't95CI下限': 0.0, 't95CI上限': 0.0,
                'Boot95CI下限': 0.0, 'Boot95CI上限': 0.0,
                'Wilcoxon_p': float('nan'), 'BH_q': float('nan'),
                '备注': f'数学严格不变(max|diff|={max_abs:.3e})',
            })
            continue

        if n >= 2:
            half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / math.sqrt(n))
            boot_lo, boot_hi = _bootstrap_ci_mean(diff)
            wp = float(stats.wilcoxon(a, b)[1]) if np.any(np.abs(diff) > 0) else 1.0
        else:
            half, boot_lo, boot_hi, wp = (float('nan'),) * 4

        rows.append({
            '队列': cohort, '对比': f'{model_a} vs {model_b}', '指标': m,
            '被试数': n, '模型A均值': ma, '模型B均值': mb,
            '配对差值': md, '相对变化%': rel,
            't95CI下限': md - half, 't95CI上限': md + half,
            'Boot95CI下限': boot_lo, 'Boot95CI上限': boot_hi,
            'Wilcoxon_p': wp, 'BH_q': float('nan'),
            '备注': f'max|diff|={max_abs:.3e}' if max_abs < 1e-5 else '',
        })
        if np.isfinite(wp):
            pvals.append(wp)
            p_indices.append(len(rows) - 1)

    if pvals:
        qs = _bh_fdr(np.asarray(pvals, dtype=np.float64))
        for idx, q in zip(p_indices, qs):
            rows[idx]['BH_q'] = float(q)
    return pd.DataFrame(rows), invariance_max_diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline_hc', default='checkpoints/正式概率方案/HC/pretrain_best.pt')
    parser.add_argument('--baseline_mdd', default='checkpoints/正式概率方案/MDD/finetune_best.pt')
    parser.add_argument('--pls_hc', default='checkpoints/Astra消融_E1_PLS/HC/pretrain_best.pt')
    parser.add_argument('--pls_mdd', default='checkpoints/Astra消融_E1_PLS/MDD/finetune_best.pt')
    parser.add_argument('--v9_hc', default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--v9_mdd', default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--v9_cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--seed1_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/HC/pretrain_best.pt')
    parser.add_argument('--seed1_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-1_2025/MDD/finetune_best.pt')
    parser.add_argument('--seed1_cal_ref', default='')
    parser.add_argument('--seed2_hc', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/HC/pretrain_best.pt')
    parser.add_argument('--seed2_mdd', default='checkpoints/NeuroTwin_V9_多随机种子/Seed-2_2026/MDD/finetune_best.pt')
    parser.add_argument('--seed2_cal_ref', default='')
    parser.add_argument('--data_root', default=os.environ.get('DATA_ROOT', str(default_data_root())))
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准性能评估'))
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
    roi_networks = atlas['对应网络'].astype(str).to_numpy()
    unique_networks = list(dict.fromkeys(roi_networks.tolist()))
    meta_df = load_subject_metadata(Path(args.data_root))

    ablation_specs = [
        ('基础概率基线', args.baseline_hc, args.baseline_mdd, None),
        ('PLS联合训练', args.pls_hc, args.pls_mdd, None),
        ('局域复振子未校准', args.v9_hc, args.v9_mdd, None),
        ('局域复振子校准版', args.v9_hc, args.v9_mdd, args.v9_cal_ref),
    ]
    seed_specs = []
    if args.seed1_cal_ref and Path(args.seed1_cal_ref).is_file():
        seed_specs.append(('Seed-1_2025', args.seed1_hc, args.seed1_mdd, args.seed1_cal_ref))
    if args.seed2_cal_ref and Path(args.seed2_cal_ref).is_file():
        seed_specs.append(('Seed-2_2026', args.seed2_hc, args.seed2_mdd, args.seed2_cal_ref))

    pair_metrics = [
        'mae_h1_32', 'rmse_h1_32', 'temporal_pcc_h1_32',
        'mean_fc64_pcc', 'mean_fc32_pcc', 'mean_psd_pcc_h1_32',
        'crps', 'energy_score', 'variogram_score',
        'sample_fc64_pcc', 'sample_fc32_pcc', 'sample_psd_pcc_h1_32', 'sample_psd_pcc_h17_32',
        'mae_h1_8', 'rmse_h1_8', 'temporal_pcc_h1_8',
        'mae_h9_16', 'temporal_pcc_h9_16', 'crps_h9_16',
        'sample_fc_pcc_h17_32', 'es_h17_32', 'vs_h17_32',
        'nll', 'mahalanobis_ratio', 'gauss_coverage_90', 'coverage_90', 'low_rank_var_ratio',
        'pls_fit', 'pls_heldout', 'g_fit', 'g_heldout',
        'G_1', 'G_2', 'G_3', 'G_4', 'G_5', 'G_8',
        'residual_acf1_error', 'sample_band_slow4_error', 'sample_band_slow5_error',
        'sample_dfc_pattern_pcc', 'pcc_mean_fc32', 'fc32_sample_dispersion', 'n_eff_time_sample',
    ]

    protocol_info: dict = {
        '评估协议': {
            '精度': 'FP32',
            '输入输出': 'K=64 -> H=32 (TR=2.0 s)',
            '锚点数': 8,
            '采样数': int(args.num_samples),
            '采样种子': int(args.sample_seed),
            '聚合顺序': '逐锚点计算 -> 被试内平均 -> 跨被试等权平均',
            '校准方法': 'remove_mean_neg (alpha=0.0)',
        },
        '模型身份': {},
        '不变量守恒断言': {},
    }
    strat_rows: list[dict] = []
    plot_cache: dict[str, np.ndarray] = {}

    for cohort in ('HC', 'MDD'):
        ref_key = 'HC-train' if cohort == 'HC' else 'MDD-train'
        results_map: dict[str, dict] = {}
        subj_ref = None
        protocol_info['模型身份'][cohort] = []

        all_specs = ablation_specs + seed_specs
        for mname, hc_p, mdd_p, cal_p in all_specs:
            ckpt = hc_p if cohort == 'HC' else mdd_p
            sha = _sha256(ckpt)
            model, margs, bundle, _ = _load_prob_checkpoint(ckpt, device)
            loader, owner, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
            if cal_p is not None:
                cal = load_shared_damping_reference(
                    cal_p, ref_key=ref_key, alpha=0.0, enabled=True,
                    model=model, expected_sha256=sha, expected_split_hash=split_h,
                )
                model = SharedDampingForecast(model, cal, verify_binding=False).to(device).eval()
                cal_label = f'{ref_key}(alpha=0.0, sha={_sha256(cal_p)[:12]})'
            else:
                cal_label = '无'

            res = evaluate_model_full(
                model, loader, owner, margs, bundle, cohort, device,
                num_samples=args.num_samples, sample_seed=args.sample_seed,
                collect_roi_and_example=(mname in ('基础概率基线', '局域复振子校准版')),
                desc=f'{mname}[{cohort}]',
            )
            if subj_ref is None:
                subj_ref = res['subjects']
            elif not np.array_equal(subj_ref, res['subjects']):
                raise ValueError(f'{mname} [{cohort}] 测试集被试顺序与基准不一致')

            results_map[mname] = res
            protocol_info['模型身份'][cohort].append({
                '模型': mname, '权重路径': str(ckpt), '权重SHA256': sha,
                'split_hash': split_h, '被试数': int(len(subj_ref)), '校准': cal_label,
            })

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        # ── Table 1: Deterministic forecasting (Mean track) ──────────────
        t1_rows = []
        for mname, _, _, _ in ablation_specs:
            s = results_map[mname]['summary']
            t1_rows.append({
                '模型': mname, '被试数': len(subj_ref),
                'MAE ↓': s['mae_h1_32'],
                'RMSE ↓': s['rmse_h1_32'],
                'Temporal PCC ↑': s['temporal_pcc_h1_32'],
                'Mean FC64 PCC ↑': s['mean_fc64_pcc'],
                'Mean FC32 PCC ↑': s['mean_fc32_pcc'],
                'Mean PSD PCC (H1-32) ↑': s['mean_psd_pcc_h1_32'],
            })
        pd.DataFrame(t1_rows).to_csv(tables / f'表1_确定性预测核心指标_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 2: Probabilistic forecasting (Sample track) ────────────
        t2_rows = []
        for mname, _, _, _ in ablation_specs:
            s = results_map[mname]['summary']
            t2_rows.append({
                '模型': mname, '被试数': len(subj_ref),
                'CRPS ↓': s['crps'],
                'Energy Score ↓': s['energy_score'],
                'Variogram Score ↓': s['variogram_score'],
                'Sample FC64 PCC ↑': s['sample_fc64_pcc'],
                'Sample FC32 PCC ↑': s['sample_fc32_pcc'],
                'Sample PSD PCC (H1-32) ↑': s['sample_psd_pcc_h1_32'],
                'Sample PSD PCC (H17-32) ↑': s['sample_psd_pcc_h17_32'],
            })
        pd.DataFrame(t2_rows).to_csv(tables / f'表2_概率预测核心指标_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 3: Paired ablation chain statistical tests ─────────────
        pair_frames = []
        comparisons = [
            ('局域复振子校准版', '基础概率基线', False),
            ('PLS联合训练', '基础概率基线', False),
            ('局域复振子未校准', 'PLS联合训练', False),
            ('局域复振子校准版', '局域复振子未校准', True),
            ('局域复振子校准版', 'PLS联合训练', False),
        ]
        for ma, mb, chk_inv in comparisons:
            df_p, inv_diffs = _paired_comparison_table(
                cohort, ma, results_map[ma]['per_subj'], mb, results_map[mb]['per_subj'],
                pair_metrics, check_invariance=chk_inv,
            )
            pair_frames.append(df_p)
            if chk_inv:
                protocol_info['不变量守恒断言'][cohort] = inv_diffs
        pd.concat(pair_frames, ignore_index=True).to_csv(
            tables / f'表3_消融链配对统计检验_{cohort}.csv', index=False, encoding='utf-8-sig'
        )

        # ── Table 4: Stage-wise (H1-8/H9-16/H17-32/H1-32) & Horizon-wise ─
        t4_rows = []
        for mname, _, _, _ in ablation_specs:
            s = results_map[mname]['summary']
            for st_lbl, st_key in (('H1-8', 'h1_8'), ('H9-16', 'h9_16'), ('H17-32', 'h17_32'), ('H1-32', 'h1_32')):
                t4_rows.append({
                    '粒度': '三段汇总', '模型': mname, '时距': st_lbl, '步号': np.nan,
                    'MAE': s[f'mae_{st_key}'], 'RMSE': s[f'rmse_{st_key}'],
                    'Temporal_PCC': s[f'temporal_pcc_{st_key}'],
                    'Spatial_PCC': np.nan,
                    'Mean_FC_PCC': s[f'mean_fc_pcc_{st_key}'],
                    'Mean_PSD_PCC': s[f'mean_psd_pcc_{st_key}'],
                    'Sample_FC_PCC': s['sample_fc32_pcc'] if st_key == 'h1_32' else s[f'sample_fc_pcc_{st_key}'],
                    'Sample_PSD_PCC': s['sample_psd_pcc_h1_32'] if st_key == 'h1_32' else s[f'sample_psd_pcc_{st_key}'],
                    'CRPS': s['crps'] if st_key == 'h1_32' else s[f'crps_{st_key}'],
                    'ES': s['energy_score'] if st_key == 'h1_32' else s[f'es_{st_key}'],
                    'VS': s['variogram_score'] if st_key == 'h1_32' else s[f'vs_{st_key}'],
                    '相对基线差值_MAE': np.nan, 'Boot95CI下限_MAE': np.nan, 'Boot95CI上限_MAE': np.nan,
                    '相对基线差值_CRPS': np.nan, 'Boot95CI下限_CRPS': np.nan, 'Boot95CI上限_CRPS': np.nan,
                })
            ph = results_map[mname]['per_subj_h']
            base_ph = results_map['基础概率基线']['per_subj_h']
            for h_idx in range(32):
                d_mae = ph['mae_h'][:, h_idx] - base_ph['mae_h'][:, h_idx]
                d_crps = ph['crps_h'][:, h_idx] - base_ph['crps_h'][:, h_idx]
                if mname == '局域复振子校准版':
                    m_lo, m_hi = _bootstrap_ci_mean(d_mae[np.isfinite(d_mae)], seed=202600 + h_idx)
                    c_lo, c_hi = _bootstrap_ci_mean(d_crps[np.isfinite(d_crps)], seed=202700 + h_idx)
                else:
                    m_lo = m_hi = c_lo = c_hi = np.nan
                t4_rows.append({
                    '粒度': '逐时距曲线', '模型': mname, '时距': f'H{h_idx + 1}', '步号': h_idx + 1,
                    'MAE': float(np.nanmean(ph['mae_h'][:, h_idx])),
                    'RMSE': float(np.nanmean(ph['rmse_h'][:, h_idx])),
                    'Temporal_PCC': np.nan,
                    'Spatial_PCC': float(np.nanmean(ph['spatial_pcc_h'][:, h_idx])),
                    'Mean_FC_PCC': np.nan, 'Mean_PSD_PCC': np.nan,
                    'Sample_FC_PCC': np.nan, 'Sample_PSD_PCC': np.nan,
                    'CRPS': float(np.nanmean(ph['crps_h'][:, h_idx])),
                    'ES': float(np.nanmean(ph['es_h'][:, h_idx])),
                    'VS': float(np.nanmean(ph['vs_spatial_h'][:, h_idx])),
                    '相对基线差值_MAE': float(np.nanmean(d_mae)) if mname != '基础概率基线' else 0.0,
                    'Boot95CI下限_MAE': m_lo, 'Boot95CI上限_MAE': m_hi,
                    '相对基线差值_CRPS': float(np.nanmean(d_crps)) if mname != '基础概率基线' else 0.0,
                    'Boot95CI下限_CRPS': c_lo, 'Boot95CI上限_CRPS': c_hi,
                })
        pd.DataFrame(t4_rows).to_csv(tables / f'表4_分时距三段与逐时距演化_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 5: Calibration curve, PIT & horizon variance decomposition ──
        t5_rows = []
        for mname, _, _, _ in ablation_specs:
            r = results_map[mname]
            s = r['summary']
            for item in r['cal_curve']:
                t5_rows.append({
                    '类型': '校准曲线', '模型': mname, '水平或步号': item['nominal'],
                    '标称覆盖率': item['nominal'],
                    '解析高斯覆盖率': item['gauss_cov'],
                    '经验采样覆盖率': item['emp_cov'],
                    'PIT密度': np.nan,
                    '总方差比_Pred除Emp': np.nan, '低秩方差除Emp': np.nan, '对角方差除Emp': np.nan,
                    '方差比倒数_Emp除Pred': np.nan,
                    '汇总NLL': s['nll'], 'Mahalanobis比': s['mahalanobis_ratio'],
                    '空间协方差非对角PCC': s.get('spatial_cov_offdiag_pcc', np.nan),
                    '解析校准误差CE': s['gauss_cal_error'], '经验校准误差CE': s['emp_cal_error'],
                })
            for b_idx, dens in enumerate(r['pit_density']):
                t5_rows.append({
                    '类型': 'PIT分箱', '模型': mname, '水平或步号': (b_idx + 0.5) / PIT_BINS,
                    '标称覆盖率': np.nan, '解析高斯覆盖率': np.nan, '经验采样覆盖率': np.nan,
                    'PIT密度': float(dens),
                    '总方差比_Pred除Emp': np.nan, '低秩方差除Emp': np.nan, '对角方差除Emp': np.nan,
                    '方差比倒数_Emp除Pred': np.nan,
                    '汇总NLL': np.nan, 'Mahalanobis比': np.nan, '空间协方差非对角PCC': np.nan,
                    '解析校准误差CE': np.nan, '经验校准误差CE': np.nan,
                })
            vh = r['var_h']
            for h_idx in range(32):
                t5_rows.append({
                    '类型': '逐时距方差分解', '模型': mname, '水平或步号': h_idx + 1,
                    '标称覆盖率': np.nan, '解析高斯覆盖率': np.nan, '经验采样覆盖率': np.nan,
                    'PIT密度': np.nan,
                    '总方差比_Pred除Emp': float(vh['pred_div_emp'][h_idx]),
                    '低秩方差除Emp': float(vh['lr_div_emp'][h_idx]),
                    '对角方差除Emp': float(vh['diag_div_emp'][h_idx]),
                    '方差比倒数_Emp除Pred': float(vh['emp_div_pred'][h_idx]),
                    '汇总NLL': np.nan, 'Mahalanobis比': np.nan, '空间协方差非对角PCC': np.nan,
                    '解析校准误差CE': np.nan, '经验校准误差CE': np.nan,
                })
        pd.DataFrame(t5_rows).to_csv(tables / f'表5_概率校准曲线与PIT诊断_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 6: Cross-horizon dynamics & finite-window FC diagnostics ─
        diag_cols = [
            'G_1', 'G_2', 'G_4', 'G_3', 'G_5', 'G_8', 'g_fit', 'g_heldout',
            'pls_fit', 'pls_heldout', 'pls_indep_heldout',
            'residual_acf1_error', 'residual_acf1_sample', 'residual_acf1_true',
            'sample_psd_pcc_h17_32', 'sample_band_slow4_error', 'sample_band_slow5_error',
            'sample_dfc_pattern_pcc', 'sample_fc32_pcc', 'pcc_mean_fc32',
            'fc32_sample_dispersion', 'n_eff_time_sample', 'n_eff_time_true',
            'nll', 'mahalanobis_ratio', 'gauss_coverage_90', 'coverage_90',
            'h1_var_ratio_pred_div_emp', 'h1_lr_div_emp', 'h1_diag_div_emp',
            'h1_32_var_ratio_pred_div_emp', 'h1_var_ratio_emp_div_pred',
            'low_rank_var_ratio', 'spatial_cov_offdiag_pcc',
            'rho_z_mean', 'rho_u_mean', 'freq_z_mean_hz', 'freq_u_mean_hz',
        ]
        t6_rows = []
        for mname, _, _, _ in ablation_specs:
            s = results_map[mname]['summary']
            row = {'模型': mname, '被试数': len(subj_ref)}
            for k in diag_cols:
                row[k] = s.get(k, float('nan'))
            t6_rows.append(row)
        pd.DataFrame(t6_rows).to_csv(tables / f'表6_跨时距联合动力学与有限窗FC诊断_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 7: Three-seed stability summary ────────────────────────
        seed_metrics = [
            ('mae_h1_32', 'MAE ↓'),
            ('rmse_h1_32', 'RMSE ↓'),
            ('temporal_pcc_h1_32', 'Temporal PCC ↑'),
            ('mean_fc64_pcc', 'Mean FC64 PCC ↑'),
            ('mean_psd_pcc_h1_32', 'Mean PSD PCC (H1-32) ↑'),
            ('sample_fc64_pcc', 'Sample FC64 PCC ↑'),
            ('sample_psd_pcc_h1_32', 'Sample PSD PCC (H1-32) ↑'),
            ('sample_psd_pcc_h17_32', 'Sample PSD PCC (H17-32) ↑'),
            ('crps', 'CRPS ↓'),
            ('energy_score', 'Energy Score ↓'),
            ('variogram_score', 'Variogram Score ↓'),
            ('pls_heldout', 'PLS_heldout ↓'),
            ('residual_acf1_error', 'Residual ACF1 误差 ↓'),
            ('G_4', 'G_4 ↑'),
            ('G_5', 'G_5 ↑'),
            ('G_8', 'G_8 ↑'),
        ]
        t7_rows = []
        seed_keys = ['局域复振子校准版'] + [sp[0] for sp in seed_specs]
        base_s = results_map['基础概率基线']['summary']
        for mk, lbl in seed_metrics:
            vals = [results_map[sk]['summary'].get(mk, float('nan')) for sk in seed_keys]
            arr = np.asarray(vals, dtype=np.float64)
            mean_v = float(np.nanmean(arr))
            sd_v = float(np.nanstd(arr, ddof=1)) if np.sum(np.isfinite(arr)) > 1 else 0.0
            bv = float(base_s.get(mk, float('nan')))
            if mk in LOWER_IS_BETTER:
                n_imp = int(np.sum(arr < bv))
            else:
                n_imp = int(np.sum(arr > bv))
            row = {
                '指标代码': mk, '指标': lbl,
                '基础基线': bv,
                'Seed-0_2024': vals[0],
                'Seed-1_2025': vals[1] if len(vals) > 1 else np.nan,
                'Seed-2_2026': vals[2] if len(vals) > 2 else np.nan,
                'Mean': mean_v, 'SD': sd_v,
                'Mean±SD': f'{mean_v:.5f} ± {sd_v:.5f}',
                '相对基线改善种子数': f'{n_imp}/{len(vals)}',
            }
            t7_rows.append(row)
        pd.DataFrame(t7_rows).to_csv(tables / f'表7_三随机种子稳定性汇总_{cohort}.csv', index=False, encoding='utf-8-sig')

        # ── Table 8: 7-network, site, TR=2.0s & low-motion stratification ─
        base_ps = results_map['基础概率基线']['per_subj']
        cal_ps = results_map['局域复振子校准版']['per_subj']
        base_roi = results_map['基础概率基线']['per_subj_roi']
        cal_roi = results_map['局域复振子校准版']['per_subj_roi']

        for net in unique_networks:
            mask_net = (roi_networks == net)
            b_mae = float(np.nanmean(base_roi['mae_roi'][:, mask_net]))
            c_mae = float(np.nanmean(cal_roi['mae_roi'][:, mask_net]))
            b_crps = float(np.nanmean(base_roi['crps_roi'][:, mask_net]))
            c_crps = float(np.nanmean(cal_roi['crps_roi'][:, mask_net]))
            b_psd = float(np.nanmean(base_roi['sample_psd_roi'][:, mask_net]))
            c_psd = float(np.nanmean(cal_roi['sample_psd_roi'][:, mask_net]))
            strat_rows.append({
                '队列': cohort, '分层维度': '七大功能网络', '分层类别': net,
                '被试数或ROI数': int(mask_net.sum()),
                '基线_MAE': b_mae, '校准版_MAE': c_mae, '差值_MAE': c_mae - b_mae,
                '基线_CRPS': b_crps, '校准版_CRPS': c_crps, '差值_CRPS': c_crps - b_crps,
                '基线_ES': np.nan, '校准版_ES': np.nan, '差值_ES': np.nan,
                '基线_VS': np.nan, '校准版_VS': np.nan, '差值_VS': np.nan,
                '基线_SamplePSD': b_psd, '校准版_SamplePSD': c_psd, '差值_SamplePSD': c_psd - b_psd,
                '基线_PLS留出': np.nan, '校准版_PLS留出': np.nan, '差值_PLS留出': np.nan,
            })

        aligned = align_subject_metadata(subj_ref.tolist(), meta_df, strict=True)
        site_col = aligned['Site_ID'].astype(str) if 'Site_ID' in aligned.columns else aligned['Site'].astype(str)
        tr2_mask = aligned['Is_TR_2s'].to_numpy(dtype=bool)
        lm_mask = aligned['Uniform_LowMotion_Pass'].to_numpy(dtype=bool)

        for sub_name, smask in (
            ('全部测试集', np.ones(len(subj_ref), dtype=bool)),
            ('仅TR=2.0s', tr2_mask),
            ('低头动子集', lm_mask),
        ):
            def _sub_stat(ps_d: dict, key: str) -> float:
                v = ps_d[key][smask]
                return float(np.nanmean(v)) if smask.any() else float('nan')

            strat_rows.append({
                '队列': cohort, '分层维度': '采集协议敏感性', '分层类别': sub_name,
                '被试数或ROI数': int(smask.sum()),
                '基线_MAE': _sub_stat(base_ps, 'mae_h1_32'), '校准版_MAE': _sub_stat(cal_ps, 'mae_h1_32'),
                '差值_MAE': _sub_stat(cal_ps, 'mae_h1_32') - _sub_stat(base_ps, 'mae_h1_32'),
                '基线_CRPS': _sub_stat(base_ps, 'crps'), '校准版_CRPS': _sub_stat(cal_ps, 'crps'),
                '差值_CRPS': _sub_stat(cal_ps, 'crps') - _sub_stat(base_ps, 'crps'),
                '基线_ES': _sub_stat(base_ps, 'energy_score'), '校准版_ES': _sub_stat(cal_ps, 'energy_score'),
                '差值_ES': _sub_stat(cal_ps, 'energy_score') - _sub_stat(base_ps, 'energy_score'),
                '基线_VS': _sub_stat(base_ps, 'variogram_score'), '校准版_VS': _sub_stat(cal_ps, 'variogram_score'),
                '差值_VS': _sub_stat(cal_ps, 'variogram_score') - _sub_stat(base_ps, 'variogram_score'),
                '基线_SamplePSD': _sub_stat(base_ps, 'sample_psd_pcc_h1_32'),
                '校准版_SamplePSD': _sub_stat(cal_ps, 'sample_psd_pcc_h1_32'),
                '差值_SamplePSD': _sub_stat(cal_ps, 'sample_psd_pcc_h1_32') - _sub_stat(base_ps, 'sample_psd_pcc_h1_32'),
                '基线_PLS留出': _sub_stat(base_ps, 'pls_heldout'),
                '校准版_PLS留出': _sub_stat(cal_ps, 'pls_heldout'),
                '差值_PLS留出': _sub_stat(cal_ps, 'pls_heldout') - _sub_stat(base_ps, 'pls_heldout'),
            })
            plot_cache[f'{cohort}_subset_{sub_name}_crps'] = cal_ps['crps'][smask].astype(np.float64)
            plot_cache[f'{cohort}_subset_{sub_name}_spsd'] = cal_ps['sample_psd_pcc_h1_32'][smask].astype(np.float64)

        # Major sites (N >= 10)
        site_counts = site_col.value_counts()
        major_sites = site_counts[site_counts >= 10].index.tolist()
        for site_id in major_sites:
            smask = (site_col.to_numpy() == site_id)
            strat_rows.append({
                '队列': cohort, '分层维度': '主要采集站点(N>=10)', '分层类别': str(site_id),
                '被试数或ROI数': int(smask.sum()),
                '基线_MAE': float(np.nanmean(base_ps['mae_h1_32'][smask])),
                '校准版_MAE': float(np.nanmean(cal_ps['mae_h1_32'][smask])),
                '差值_MAE': float(np.nanmean(cal_ps['mae_h1_32'][smask] - base_ps['mae_h1_32'][smask])),
                '基线_CRPS': float(np.nanmean(base_ps['crps'][smask])),
                '校准版_CRPS': float(np.nanmean(cal_ps['crps'][smask])),
                '差值_CRPS': float(np.nanmean(cal_ps['crps'][smask] - base_ps['crps'][smask])),
                '基线_ES': float(np.nanmean(base_ps['energy_score'][smask])),
                '校准版_ES': float(np.nanmean(cal_ps['energy_score'][smask])),
                '差值_ES': float(np.nanmean(cal_ps['energy_score'][smask] - base_ps['energy_score'][smask])),
                '基线_VS': float(np.nanmean(base_ps['variogram_score'][smask])),
                '校准版_VS': float(np.nanmean(cal_ps['variogram_score'][smask])),
                '差值_VS': float(np.nanmean(cal_ps['variogram_score'][smask] - base_ps['variogram_score'][smask])),
                '基线_SamplePSD': float(np.nanmean(base_ps['sample_psd_pcc_h1_32'][smask])),
                '校准版_SamplePSD': float(np.nanmean(cal_ps['sample_psd_pcc_h1_32'][smask])),
                '差值_SamplePSD': float(np.nanmean(cal_ps['sample_psd_pcc_h1_32'][smask] - base_ps['sample_psd_pcc_h1_32'][smask])),
                '基线_PLS留出': float(np.nanmean(base_ps['pls_heldout'][smask])),
                '校准版_PLS留出': float(np.nanmean(cal_ps['pls_heldout'][smask])),
                '差值_PLS留出': float(np.nanmean(cal_ps['pls_heldout'][smask] - base_ps['pls_heldout'][smask])),
            })
            plot_cache[f'{cohort}_site_{site_id}_crps'] = cal_ps['crps'][smask].astype(np.float64)
            plot_cache[f'{cohort}_site_{site_id}_spsd'] = cal_ps['sample_psd_pcc_h1_32'][smask].astype(np.float64)

        # Save anonymized per-subject distribution arrays for Fig 3 violin panels & Fig 2 representative trajectory
        for mname, _, _, _ in ablation_specs:
            ps = results_map[mname]['per_subj']
            for k in ('residual_acf1_error', 'sample_psd_pcc_h17_32', 'sample_fc32_pcc', 'pcc_mean_fc32'):
                plot_cache[f'{cohort}__{mname}__{k}'] = ps[k].astype(np.float64)
            if mname in ('基础概率基线', '局域复振子校准版') and results_map[mname]['example'] is not None:
                ex = results_map[mname]['example']
                for ek, ev in ex.items():
                    plot_cache[f'{cohort}__{mname}__ex_{ek}'] = ev.astype(np.float32)

    pd.DataFrame(strat_rows).to_csv(tables / '表8_七网络与站点协议分层敏感性.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(inter / '性能评估绘图缓存.npz', **plot_cache)
    (notes / '模型身份与评估协议.json').write_text(
        json.dumps(protocol_info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Local-oscillator calibrated unified performance evaluation complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
