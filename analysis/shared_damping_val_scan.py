# coding=utf-8
"""Validation-split scan of shared damping conditional offset (d_rho) for the frozen local-oscillator model.

Strictly uses `--split val` ONLY (hard guard rejects `test`):
  logit(rho_z / rho_max) = a_z + delta_a_z'
Three intervention modes across alpha in {0.0, 0.25, 0.5, 0.75, 1.0}:
  - scale_all:       a_z + alpha * delta_a_z
  - scale_neg:       a_z + max(delta_a_z, 0) + alpha * min(delta_a_z, 0)
  - remove_mean_neg: a_z + delta_a_z - (1 - alpha) * min(mean_val(delta_a_z), 0)
Evaluates time structure, joint dependence, spatial structure (incl. PCC(E[FC]),
FC dispersion, effective temporal sample size), individual specificity
(shared rho_z ICC, Ensemble FC / C_{h,h+1} / rho_z I_diff), and conditioning
preservation metrics under bit-identical random noise streams.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-drho-val-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from analysis.temporal_coupling_utils import (
    residual_acf1_error,
    sample_psd_fc_metrics,
    temporal_vs_metric,
)
from analysis.pathology_dynamics import anchor_cube, fc_edges, fingerprint, icc_absolute
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from main import forecast_batch
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import lag_kernel
from train.forecast_metrics import sample_long_horizon_metrics
from train.losses import _get_triu_indices, _valid_horizon_mask, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from utils.common import split_label

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MODES = ('scale_all', 'scale_neg', 'remove_mean_neg')
MODE_LABELS = {
    'scale_all': '整体缩放',
    'scale_neg': '仅缩放负偏移',
    'remove_mean_neg': '去群体均值负偏移',
}
DIAG_LAGS = (1, 2, 3, 4, 5, 8)
FIT_LAGS = (1, 2, 4)
HELD_OUT_LAGS = (3, 5, 8)
COHORTS = (('HC', 'pretrain'), ('MDD', 'finetune'))


def _configure_fonts() -> None:
    for p in (
        '/usr/share/fonts/truetype/arphic/uming.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    ):
        if Path(p).is_file():
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    plt.rcParams['font.sans-serif'] = ['AR PL UMing CN', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42


def _batch_param(val: torch.Tensor, batch: int) -> torch.Tensor:
    return val.unsqueeze(0).expand(batch, -1) if val.ndim == 1 else val


def _cov_from_aux(aux: dict, batch: int) -> dict:
    out = {
        'L': aux['L'].float(),
        'sigma': aux['sigma'].float(),
        'rho_z': _batch_param(aux['rho_z'].float(), batch),
        'rho_u': _batch_param(aux['rho_u'].float(), batch),
        'omega_z': _batch_param(aux['omega_z'].float(), batch),
        'freq_z_hz': _batch_param(aux['freq_z_hz'].float(), batch),
    }
    if aux.get('omega_u') is not None:
        out['omega_u'] = _batch_param(aux['omega_u'].float(), batch)
    else:
        out['omega_u'] = torch.zeros_like(out['rho_u'])
    return out


def _apply_d_rho_mode(
    a_z: torch.Tensor,
    delta_a: torch.Tensor,
    mean_neg: torch.Tensor,
    mode: str,
    alpha: float,
    max_rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (new_delta_a, new_rho_z)."""
    if mode == 'scale_all':
        new_d = alpha * delta_a
    elif mode == 'scale_neg':
        pos = torch.clamp_min(delta_a, 0.0)
        neg = torch.clamp_max(delta_a, 0.0)
        new_d = pos + alpha * neg
    elif mode == 'remove_mean_neg':
        new_d = delta_a - (1.0 - alpha) * mean_neg.unsqueeze(0)
    else:
        raise ValueError(f'未知模式: {mode}')
    rho_z = max_rho * torch.sigmoid(a_z.unsqueeze(0) + new_d)
    return new_d, rho_z


def _pcc_1d_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    den = (a.square().sum(-1) * b.square().sum(-1)).sqrt().clamp_min(1e-12)
    return (a * b).sum(-1) / den


def _effective_temporal_sample_size(resid: torch.Tensor, max_lag: int = 10) -> torch.Tensor:
    """Bartlett-window effective sample size N_eff on [..., F, H] centered residuals."""
    x = resid - resid.mean(dim=-1, keepdim=True)
    h = x.shape[-1]
    var = x.square().sum(dim=-1).clamp_min(1e-12)
    denom = torch.ones_like(var)
    for d in range(1, min(max_lag, h - 1) + 1):
        rho_d = (x[..., :-d] * x[..., d:]).sum(dim=-1) / var
        denom = denom + 2.0 * (1.0 - d / float(h)) * rho_d
    # Keep positive denominator >= 1e-2 before capping to [1, H]
    n_eff = float(h) / denom.clamp_min(1e-2)
    return n_eff.clamp(min=1.0, max=float(h))


def _subj_mean_dict(subj_arr: np.ndarray, values: np.ndarray) -> dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    out = {}
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    for ui, sid in enumerate(uniq):
        v = vals[inv == ui]
        ok = np.isfinite(v)
        out[str(sid)] = float(v[ok].mean()) if ok.any() else float('nan')
    return out


def _split_half_idiff(subj_arr: np.ndarray, feats: np.ndarray) -> tuple[float, float]:
    """Compute (I_diff, id_rate) using first-4 vs last-4 anchors per complete 8-anchor subject."""
    _, cube = anchor_cube(subj_arr, feats.astype(np.float64))
    if cube.shape[1] < 8 or cube.shape[0] < 3:
        return float('nan'), float('nan')
    ok = np.isfinite(cube).all(axis=(1, 2))
    if ok.sum() < 3:
        return float('nan'), float('nan')
    res = fingerprint(cube[ok])
    return float(res['I_diff']), float(res.get('识别率', res.get('identification_rate', res.get('accuracy', float('nan')))))


@torch.no_grad()
def run_cohort_scan(
    cohort: str,
    expected_mode: str,
    ckpt_path: str,
    data_root: str,
    device: torch.device,
    batch_size: int,
    num_samples: int,
    sample_seed: int,
    split: str,
) -> tuple[list[dict], list[dict], dict]:
    if split != 'val':
        raise ValueError(f'任务 A 严格仅允许使用验证集 val，禁止使用 {split}')
    model, margs, bundle, _ = _load_prob_checkpoint(ckpt_path, device)
    if getattr(margs, 'mode', None) != expected_mode:
        raise ValueError(f'{ckpt_path} expected mode={expected_mode}, got {getattr(margs, "mode", None)}')
    loader, _, s_hash = _build_cohort_loader_for_ckpt(margs, bundle, 'val', data_root)
    max_rho = float(model.cov_head.max_rho)
    a_z = model.cov_head.rho_z_logits.detach().float().to(device)  # [R]
    r_dim = int(a_z.shape[0])

    # Pass 1: exact val delta_a statistics & negative cohort mean per mode
    d_all_chunks = []
    for batch in tqdm(loader, desc=f'Pass1[{cohort}/val]', leave=False):
        x, _, _, _, cond = forecast_batch(batch, device)
        _, aux = model(x, condition=cond, num_samples=0)
        rz = _batch_param(aux['rho_z'].float(), x.shape[0])
        rz_logit = torch.logit((rz / max_rho).clamp(1e-5, 1.0 - 1e-5))
        d_all_chunks.append((rz_logit - a_z.unsqueeze(0)).cpu())
    d_all = torch.cat(d_all_chunks, dim=0)  # [N_anchor, R]
    mean_d = d_all.mean(dim=0)
    mean_neg = torch.clamp_max(mean_d, 0.0).to(device)
    orig_var_mode = d_all.var(dim=0, unbiased=True)
    orig_d_np = d_all.numpy()

    stat_summary = {
        'cohort': cohort,
        'split': 'val',
        'split_hash': s_hash,
        'n_anchors': int(d_all.shape[0]),
        'base_rho_z_mean': float((max_rho * torch.sigmoid(a_z)).mean().item()),
        'delta_a_mean': [float(v) for v in mean_d.tolist()],
        'delta_a_mean_overall': float(mean_d.mean().item()),
        'delta_a_std_overall': float(d_all.std().item()),
        'neg_fraction': float((d_all < 0).float().mean().item()),
        'modes_with_neg_mean': int((mean_d < 0).sum().item()),
        'total_modes': r_dim,
    }
    print(
        f'[{cohort}/val] N={d_all.shape[0]}, base_rho_z={stat_summary["base_rho_z_mean"]:.4f}, '
        f'mean(d_a)={stat_summary["delta_a_mean_overall"]:.4f}, '
        f'neg_frac={stat_summary["neg_fraction"]:.3f}, neg_mean_modes={stat_summary["modes_with_neg_mean"]}/{r_dim}',
        flush=True,
    )

    # Deduplicate (mode, alpha=1.0) -> compute once as ('scale_all', 1.0) and copy
    configs = [(m, a) for m in MODES for a in ALPHAS if not (a == 1.0 and m != MODES[0])]
    buf = {cfg: defaultdict(list) for cfg in configs}
    buf_pls = {cfg: defaultdict(list) for cfg in configs}
    buf_indep = defaultdict(list)
    buf_d = {cfg: [] for cfg in configs}
    buf_rz = {cfg: [] for cfg in configs}
    buf_fp_ensfc = {cfg: [] for cfg in configs}
    buf_fp_C = {cfg: [] for cfg in configs}
    subj_ids = []
    true_neff_list = []

    for bi, batch in enumerate(tqdm(loader, desc=f'Pass2[{cohort}/val]', leave=False)):
        x, target, mask, _, cond = forecast_batch(batch, device)
        b, f, h = target.shape
        history = x[:, :, 0, :].float()
        subj_ids.extend([str(s) for s in batch['subj_id']])
        mu, aux = model(x, condition=cond, num_samples=0)
        mu = mu.float()
        tgt = target.float()
        cov_base = _cov_from_aux(aux, b)
        L = cov_base['L']
        rz_orig_logit = torch.logit((cov_base['rho_z'] / max_rho).clamp(1e-5, 1.0 - 1e-5))
        delta_a = rz_orig_logit - a_z.unsqueeze(0)
        iu = _get_triu_indices(f, device)
        fc_true = correlation_matrix(tgt)[:, iu[0], iu[1]]  # [B, E]
        fc_true_std = fc_true.std(dim=-1, correction=0)
        complete = _valid_horizon_mask(mask, b, h, device).all(dim=-1)
        true_res = tgt - mu
        true_neff_list.append(_effective_temporal_sample_size(true_res, max_lag=10).mean(dim=-1).cpu().numpy())

        # Independent paired PLS once
        cov_ind = {
            'L': L, 'sigma': cov_base['sigma'],
            'rho_z': torch.zeros_like(cov_base['rho_z']),
            'omega_z': torch.zeros_like(cov_base['omega_z']),
            'rho_u': torch.zeros_like(cov_base['rho_u']),
            'omega_u': torch.zeros_like(cov_base['omega_u']),
        }
        s_i, c_i = paired_horizon_log_scores(mu, tgt, cov_ind, mask, lags=DIAG_LAGS, chunk_size=256)
        for j, lag in enumerate(DIAG_LAGS):
            buf_indep[lag].append((s_i[:, j] / c_i[:, j].clamp_min(1)).masked_fill(c_i[:, j] == 0, float('nan')).cpu().numpy())

        seed = sample_seed + bi
        for cfg in configs:
            mode, alpha = cfg
            new_d, new_rz = _apply_d_rho_mode(a_z, delta_a, mean_neg, mode, alpha, max_rho)
            buf_d[cfg].append(new_d.cpu().numpy())
            buf_rz[cfg].append(new_rz.cpu().numpy())
            cov_a = {
                'L': L, 'sigma': cov_base['sigma'],
                'rho_z': new_rz, 'omega_z': cov_base['omega_z'],
                'rho_u': cov_base['rho_u'], 'omega_u': cov_base['omega_u'],
            }
            s_a, c_a = paired_horizon_log_scores(mu, tgt, cov_a, mask, lags=DIAG_LAGS, chunk_size=256)
            for j, lag in enumerate(DIAG_LAGS):
                buf_pls[cfg][lag].append((s_a[:, j] / c_a[:, j].clamp_min(1)).masked_fill(c_a[:, j] == 0, float('nan')).cpu().numpy())

            gen = torch.Generator(device=device).manual_seed(seed)
            samples = reparameterized_complex_ar1_sample(
                mu, L, cov_base['sigma'], new_rz, cov_base['rho_u'], cov_base['omega_z'],
                omega_u=cov_base['omega_u'], num_samples=num_samples, generator=gen,
            )  # [B, S, F, H]

            acf = residual_acf1_error(mu, tgt, samples)
            sm = sample_psd_fc_metrics(samples, tgt, mask)
            lh = sample_long_horizon_metrics(samples, tgt, mask, history[..., -32:])
            tvs = temporal_vs_metric(samples, tgt, mask)

            # Spatial FC structure: PCC(E[FC]) & FC dispersion & N_eff
            fc_s = correlation_matrix(samples.reshape(b * num_samples, f, h))[:, iu[0], iu[1]].reshape(b, num_samples, -1)
            fc_mean = fc_s.mean(dim=1)  # E[FC]
            pcc_efc = _pcc_1d_torch(fc_mean, fc_true).masked_fill(~complete, float('nan'))
            fc_disp_s = fc_s.std(dim=1, correction=1).mean(dim=-1).masked_fill(~complete, float('nan'))  # across-sample dispersion
            fc_edge_std_ratio = (fc_mean.std(dim=-1, correction=0) / fc_true_std.clamp_min(1e-8)).masked_fill(~complete, float('nan'))
            fc_s_edge_std_ratio = (fc_s.std(dim=-1, correction=0).mean(dim=1) / fc_true_std.clamp_min(1e-8)).masked_fill(~complete, float('nan'))
            s_neff = _effective_temporal_sample_size(samples - mu.unsqueeze(1), max_lag=10).mean(dim=(1, 2))

            buf[cfg]['residual_acf1_sample'].append(acf['residual_acf1_sample'].cpu().numpy())
            buf[cfg]['residual_acf1_error'].append(acf['residual_acf1_error'].cpu().numpy())
            buf[cfg]['sample_psd_shape_pcc_h1_32'].append(sm['sample_psd_shape_pcc_h1_32'].cpu().numpy())
            buf[cfg]['sample_psd_shape_pcc_h17_32'].append(sm['sample_psd_shape_pcc_h17_32'].cpu().numpy())
            buf[cfg]['sample_band_slow4_error'].append(lh['sample_band_slow4_error'].cpu().numpy())
            buf[cfg]['sample_band_slow5_error'].append(lh['sample_band_slow5_error'].cpu().numpy())
            buf[cfg]['sample_fc64_pcc'].append(lh['sample_fc64_pcc'].cpu().numpy())
            buf[cfg]['sample_fc32_pcc'].append(sm['sample_fc32_pcc'].cpu().numpy())
            buf[cfg]['sample_dfc_pattern_pcc'].append(lh['sample_dfc_pattern_pcc'].cpu().numpy())
            buf[cfg]['pcc_mean_fc32'].append(pcc_efc.cpu().numpy())
            buf[cfg]['fc32_sample_dispersion'].append(fc_disp_s.cpu().numpy())
            buf[cfg]['fc32_mean_edge_std_ratio'].append(fc_edge_std_ratio.cpu().numpy())
            buf[cfg]['fc32_sample_edge_std_ratio'].append(fc_s_edge_std_ratio.cpu().numpy())
            buf[cfg]['n_eff_time'].append(s_neff.cpu().numpy())
            buf[cfg]['temporal_vs'].append(tvs.cpu().numpy())

            # Fingerprints: Ensemble mean FC32 & Cross-lag C_{h,h+1}
            buf_fp_ensfc[cfg].append(fc_mean.cpu().numpy().astype(np.float32))
            k1 = lag_kernel(new_rz, cov_base['omega_z'], 1)
            C = torch.einsum('bhfr,br,bhgr->bfg', L[:, :-1], k1, L[:, 1:]) / max(1, h - 1)
            buf_fp_C[cfg].append(C[:, iu[0], iu[1]].cpu().numpy().astype(np.float32))

    subj_arr = np.asarray(subj_ids, dtype=str)
    stat_summary['true_n_eff_time'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.concatenate(true_neff_list)).values())))
    indep_lag = {lag: np.concatenate(buf_indep[lag]) for lag in DIAG_LAGS}
    orig_cfg = (MODES[0], 1.0)
    orig_rz_arr = np.concatenate(buf_rz[orig_cfg], axis=0)
    _, orig_rz_cube = anchor_cube(subj_arr, orig_rz_arr.astype(np.float64))
    orig_icc_med = float(np.nanmedian(icc_absolute(orig_rz_cube)))

    summary_rows, lag_rows = [], []
    for mode in MODES:
        for alpha in ALPHAS:
            cfg = (MODES[0], 1.0) if alpha == 1.0 else (mode, alpha)
            new_d_np = np.concatenate(buf_d[cfg], axis=0)
            new_rz_np = np.concatenate(buf_rz[cfg], axis=0)

            # Conditioning preservation vs original delta_a
            var_ratios, corrs = [], []
            for m in range(r_dim):
                ov = float(orig_var_mode[m].item())
                nv = float(np.var(new_d_np[:, m], ddof=1))
                var_ratios.append(nv / ov if ov > 1e-12 else float('nan'))
                if np.std(new_d_np[:, m]) > 1e-12 and np.std(orig_d_np[:, m]) > 1e-12:
                    corrs.append(float(np.corrcoef(orig_d_np[:, m], new_d_np[:, m])[0, 1]))
                else:
                    corrs.append(0.0)
            mae_shift = float(np.mean(np.abs(new_d_np - orig_d_np)))

            # Individual specificity: ICC(rho_z), I_diff(EnsFC32), I_diff(C_{h,h+1}), I_diff(rho_z)
            _, rz_cube = anchor_cube(subj_arr, new_rz_np.astype(np.float64))
            icc_vals = icc_absolute(rz_cube)
            icc_med = float(np.nanmedian(icc_vals)) if np.isfinite(icc_vals).any() else 0.0
            icc_pass = float(np.nanmean(np.nan_to_num(icc_vals, nan=-1.0) >= 0.5))
            idiff_ensfc, idrate_ensfc = _split_half_idiff(subj_arr, np.concatenate(buf_fp_ensfc[cfg], axis=0))
            idiff_C, idrate_C = _split_half_idiff(subj_arr, np.concatenate(buf_fp_C[cfg], axis=0))
            idiff_rz, _ = _split_half_idiff(subj_arr, new_rz_np) if np.std(new_rz_np) > 1e-10 else (0.0, 0.0)

            row = {
                '队列': cohort, '模式': mode, '模式名称': MODE_LABELS[mode], 'alpha': alpha,
                'rho_z均值': float(new_rz_np.mean()), 'rho_z标准差': float(new_rz_np.std()),
                'd_a均值': float(new_d_np.mean()),
                'd_a方差保留比': float(np.nanmean(var_ratios)),
                'd_a相关保留': float(np.nanmean(corrs)),
                'd_a平均绝对偏移': mae_shift,
                'rho_z_ICC中位': icc_med,
                'rho_z_ICC保留比': icc_med / orig_icc_med if orig_icc_med > 1e-8 else float('nan'),
                'rho_z_ICC通过率': icc_pass,
                'I_diff_EnsFC32': idiff_ensfc,
                '识别率_EnsFC32': idrate_ensfc,
                'I_diff_C_hh1': idiff_C,
                '识别率_C_hh1': idrate_C,
                'I_diff_rho_z': idiff_rz,
            }
            for k, chunks in buf[cfg].items():
                sm = _subj_mean_dict(subj_arr, np.concatenate(chunks))
                row[k] = float(np.nanmean(list(sm.values())))

            pls_a = {lag: np.concatenate(buf_pls[cfg][lag]) for lag in DIAG_LAGS}
            g_a = {lag: indep_lag[lag] - pls_a[lag] for lag in DIAG_LAGS}
            row['PLS_fit'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([pls_a[l] for l in FIT_LAGS], 1), 1)).values())))
            row['PLS_heldout'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([pls_a[l] for l in HELD_OUT_LAGS], 1), 1)).values())))
            row['G_fit'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([g_a[l] for l in FIT_LAGS], 1), 1)).values())))
            row['G_heldout'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([g_a[l] for l in HELD_OUT_LAGS], 1), 1)).values())))
            for lag in DIAG_LAGS:
                gk = float(np.nanmean(list(_subj_mean_dict(subj_arr, g_a[lag]).values())))
                row[f'G_{lag}'] = gk
                lag_rows.append({
                    '队列': cohort, '模式': mode, '模式名称': MODE_LABELS[mode], 'alpha': alpha,
                    '滞后d': lag, 'G_k': gk,
                    'PLS_joint': float(np.nanmean(list(_subj_mean_dict(subj_arr, pls_a[lag]).values()))),
                })
            summary_rows.append(row)

    del model, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary_rows, lag_rows, stat_summary


def _make_figure(out_pdf: Path, df: pd.DataFrame) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09, wspace=0.28, hspace=0.35)
    fig.suptitle('A-E3 共享阻尼条件偏移（d_rho）验证集扫描（alpha in {0, 0.25, 0.5, 0.75, 1}）', fontsize=13.8, fontweight='bold')

    m_colors = {'scale_all': '#1f77b4', 'scale_neg': '#ff7f0e', 'remove_mean_neg': '#2ca02c'}
    panels = [
        (0, 0, 'residual_acf1_error', '残差 ACF1 误差 (越低越好)', '(A) 时间结构: 残差 ACF1 误差'),
        (0, 1, 'sample_psd_shape_pcc_h17_32', '远期 H17-32 PSD PCC (越高越好)', '(B) 时间结构: 远期采样 PSD'),
        (0, 2, 'sample_band_slow5_error', 'Slow-5 误差 (越低越好)', '(C) 频带误差: Slow-5'),
        (1, 0, 'pcc_mean_fc32', 'PCC(E[FC32], FC_true)', '(D) 空间结构: PCC(E[FC32])'),
        (1, 1, 'n_eff_time', '有效时间样本量 N_eff (H=32)', '(E) 有效时间样本量 N_eff'),
        (1, 2, 'd_a方差保留比', 'Var(d_a\') / Var(d_a)', '(F) 个体条件化偏移方差保留比'),
    ]
    for ri, ci, col, yl, title in panels:
        ax = axes[ri, ci]
        for mode in MODES:
            for coh, ls, mk in (('HC', '-', 'o'), ('MDD', '--', 's')):
                sub = df[(df['队列'] == coh) & (df['模式'] == mode)].sort_values('alpha')
                ax.plot(sub['alpha'], sub[col], color=m_colors[mode], linestyle=ls, marker=mk, markersize=4.2,
                        linewidth=1.6, label=f'{MODE_LABELS[mode]} ({coh})' if coh == 'HC' else None)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel('alpha（1.0 = 原 E3，0.0 = 完整干预）')
        ax.set_ylabel(yl)
        ax.set_xticks(list(ALPHAS))
        ax.grid(alpha=0.25)
        if ri == 0 and ci == 0:
            ax.legend(fontsize=7.3, loc='upper left', frameon=True)
        elif ri == 1 and ci == 2:
            ax.legend(fontsize=7.3, loc='lower right', frameon=True)
            ax.set_ylim(-0.05, 1.12)
        if col == 'sample_band_slow5_error':
            pass
    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', '--e3_hc_ckpt', dest='hc_ckpt',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', '--e3_mdd_ckpt', dest='mdd_ckpt',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--split', default='val')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/共享阻尼条件偏移验证集扫描'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()
    if args.split != 'val':
        raise SystemExit(f'错误：共享阻尼偏移扫描严格仅允许使用验证集 val，拒绝 --split {args.split}')

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    all_rows, all_lags, all_stats = [], [], []
    ckpts = {'HC': args.hc_ckpt, 'MDD': args.mdd_ckpt}
    for cohort, mode in COHORTS:
        rows, lrows, st = run_cohort_scan(
            cohort, mode, ckpts[cohort], args.data_root, device,
            args.batch_size, args.num_samples, args.sample_seed, args.split,
        )
        all_rows.extend(rows)
        all_lags.extend(lrows)
        all_stats.append(st)

    df = pd.DataFrame(all_rows)
    ldf = pd.DataFrame(all_lags)
    df.to_csv(tables / '共享阻尼扫描汇总.csv', index=False, encoding='utf-8-sig')
    ldf.to_csv(tables / '共享阻尼扫描逐lag增益.csv', index=False, encoding='utf-8-sig')
    (notes / '扫描协议与偏移统计.json').write_text(json.dumps({
        '任务': 'Task A 冻结 A-E3 共享阻尼条件偏移验证集扫描',
        '划分': 'val (严格禁用 test)',
        'alpha网格': list(ALPHAS),
        '模式': list(MODES),
        '采样数': args.num_samples,
        '随机种子': args.sample_seed,
        '配对噪声': '显式传递非 None omega_u，全部 (mode, alpha) 共享逐张量一致噪声流',
        '队列统计': all_stats,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    _make_figure(figs / '图1_共享阻尼条件偏移验证集扫描.pdf', df)
    print(f'Task A val scan complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
