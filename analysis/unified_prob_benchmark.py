# coding=utf-8
"""Unified FP32 independent test-set evaluation & paired statistical comparison across probabilistic model variants.

Protocol (authoritative: docs/方案计划/固定基准/模型性能对比方案.md):
  - External AAL116 dataset, fixed split hashes (HC 218, MDD 251)
  - 8 fixed complete anchors/subject, K=64 -> H=32, TR=2.0 s
  - S=24, sample_seed=20261010, identical per-batch RNG stream
  - Subject-equal aggregation: anchor -> subject mean -> cohort mean
  - Core 8 metrics strictly separating Mean track vs Sample track and window length
  - Paired stats (Wilcoxon signed-rank, 95% CI, BH-FDR q) comparing the calibrated
    local-oscillator model against the probabilistic baseline, PLS-only, uncalibrated
    local-oscillator, and optional archived external comparator
  - Specialized dynamics diagnostics written to separate CSV tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    VIEW_FULL,
    mapped_cond,
    residual_acf1_error,
    sample_psd_fc_metrics,
)
from analysis.shared_damping_val_scan import (
    FIT_LAGS,
    HELD_OUT_LAGS,
    _batch_param,
    _cov_from_aux,
    _effective_temporal_sample_size,
    _pcc_1d_torch,
)
from analysis.prob_eval import (
    _bh_fdr,
    _build_cohort_loader_for_ckpt,
    _load_prob_checkpoint,
)
from main import forecast_batch
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import SharedDampingForecast, load_shared_damping_reference
from train.forecast_metrics import (
    H32_STAGE_LABELS,
    h32_stage_metrics,
    network_spectral_metrics,
    sample_long_horizon_metrics,
)
from train.losses import _get_triu_indices, _valid_horizon_mask, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import compute_probabilistic_horizon_metrics

INVARIANT_UNDER_RHO_Z_CAL = {
    'mae_h1_32',
    'rmse_h1_32',
    'temporal_pcc_h1_32',
    'mean_fc32_pcc',
    'mean_fc64_pcc',
    'mean_psd_pcc_h1_32',
    'nll',
    'mahalanobis_ratio',
    'gauss_coverage_90',
    'h1_diag_ratio',
    'h1_32_diag_ratio',
    'low_rank_var_ratio',
}


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _subj_mean(values: np.ndarray, subj_inv: np.ndarray, n_subj: int) -> np.ndarray:
    out = np.full(n_subj, np.nan, dtype=np.float64)
    for idx in range(n_subj):
        sel = values[subj_inv == idx]
        fin = sel[np.isfinite(sel)]
        if fin.size:
            out[idx] = float(fin.mean())
    return out


@torch.no_grad()
def evaluate_model_cohort(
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
    desc: str = '',
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Run unified evaluation and return (unique_subjects, per_subject_dict, scalar_summary)."""
    model.eval()
    tr_seconds = float(getattr(args, 'tr_seconds', 2.0))
    dfc_window = int(getattr(args, 'dfc_window', 8))
    dfc_stride = int(getattr(args, 'dfc_stride', 4))
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL

    buf: dict[str, list[np.ndarray]] = defaultdict(list)
    subj_list: list[str] = []
    # For H1 & H1-32 spatial cov diagonal ratio
    emp_diag_sum = None
    pred_diag_sum = None
    n_complete_total = 0

    for bi, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        x, target, mask, anchor, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, args, bundle, view, device)
        b, f, h = target.shape
        history_tail = x[:, :, 0, -32:].float()
        seed = int(sample_seed) + bi
        gen = torch.Generator(device=device).manual_seed(seed)

        # Forward with unified sample stream (SharedDampingForecast automatically calibrates rho_z before sampling)
        mu, aux = model(x, condition=cond, num_samples=num_samples, generator=gen)
        mu = mu.float()
        tgt = target.float()
        samples = aux['samples'].float()
        cov = _cov_from_aux(aux, b)
        L = cov['L']
        sigma = cov['sigma']

        stages = h32_stage_metrics(mu, tgt, mask, anchor, include_local=False)
        idx_h1_32 = H32_STAGE_LABELS.index('H1_32')
        buf['mae_h1_32'].append(stages['mae'][:, idx_h1_32].cpu().numpy())
        buf['rmse_h1_32'].append(stages['rmse'][:, idx_h1_32].cpu().numpy())
        buf['temporal_pcc_h1_32'].append(stages['temporal_pcc'][:, idx_h1_32].cpu().numpy())
        buf['mean_fc32_pcc'].append(stages['fc_pcc'][:, idx_h1_32].cpu().numpy())
        buf['mean_psd_pcc_h1_32'].append(stages['psd_shape_pcc'][:, idx_h1_32].cpu().numpy())

        net_mean = network_spectral_metrics(
            mu, tgt, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        buf['mean_fc64_pcc'].append(net_mean['fc64_pcc'].cpu().numpy())

        lh = sample_long_horizon_metrics(
            samples, tgt, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        sm = sample_psd_fc_metrics(samples, tgt, mask)
        buf['sample_fc32_pcc'].append(sm['sample_fc32_pcc'].cpu().numpy())
        buf['sample_fc64_pcc'].append(lh['sample_fc64_pcc'].cpu().numpy())
        buf['sample_psd_pcc_h1_32'].append(sm['sample_psd_shape_pcc_h1_32'].cpu().numpy())
        buf['sample_psd_pcc_h17_32'].append(sm['sample_psd_shape_pcc_h17_32'].cpu().numpy())
        buf['sample_band_slow4_error'].append(lh['sample_band_slow4_error'].cpu().numpy())
        buf['sample_band_slow5_error'].append(lh['sample_band_slow5_error'].cpu().numpy())
        buf['sample_dfc_pattern_pcc'].append(lh['sample_dfc_pattern_pcc'].cpu().numpy())

        prob_h, prob_s = compute_probabilistic_horizon_metrics(mu, L, sigma, samples, tgt, mask)
        buf['crps'].append(np.nanmean(prob_h['crps'].cpu().numpy(), axis=1))
        buf['energy_score'].append(np.nanmean(prob_h['energy_score'].cpu().numpy(), axis=1))
        buf['variogram_score'].append(prob_s['variogram_score'].cpu().numpy())
        buf['nll'].append(np.nanmean(prob_h['nll'].cpu().numpy(), axis=1))
        buf['mahalanobis_ratio'].append(np.nanmean(prob_h['mahalanobis_ratio'].cpu().numpy(), axis=1))
        buf['gauss_coverage_90'].append(np.nanmean(prob_h['gauss_coverage_90'].cpu().numpy(), axis=1))
        buf['coverage_90'].append(np.nanmean(prob_h['coverage_90'].cpu().numpy(), axis=1))
        buf['low_rank_var_ratio'].append(np.nanmean(prob_h['low_rank_var_ratio'].cpu().numpy(), axis=1))

        # Per-anchor spatial variance diagonal ratios (H1 & H1-32)
        complete = _valid_horizon_mask(mask, b, h, device).all(dim=-1)
        pred_diag = (L.square().sum(-1) + sigma.square())  # [B, H, F]
        emp_diag = (tgt - mu).transpose(1, 2).square()     # [B, H, F]
        if complete.any():
            ed = emp_diag[complete].sum(0).double().cpu().numpy()
            pd_ = pred_diag[complete].sum(0).double().cpu().numpy()
            emp_diag_sum = ed if emp_diag_sum is None else emp_diag_sum + ed
            pred_diag_sum = pd_ if pred_diag_sum is None else pred_diag_sum + pd_
            n_complete_total += int(complete.sum().item())

        # Residual ACF1 & PCC(E[FC32]) & FC dispersion & N_eff
        acf = residual_acf1_error(mu, tgt, samples)
        buf['residual_acf1_error'].append(acf['residual_acf1_error'].cpu().numpy())
        buf['residual_acf1_sample'].append(acf['residual_acf1_sample'].cpu().numpy())
        buf['residual_acf1_true'].append(acf['residual_acf1_true'].cpu().numpy())

        iu = _get_triu_indices(f, device)
        fc_true = correlation_matrix(tgt)[:, iu[0], iu[1]]
        fc_s = correlation_matrix(samples.reshape(b * num_samples, f, h))[:, iu[0], iu[1]].reshape(b, num_samples, -1)
        fc_mean = fc_s.mean(dim=1)
        pcc_efc = _pcc_1d_torch(fc_mean, fc_true).masked_fill(~complete, float('nan'))
        fc_disp = fc_s.std(dim=1, correction=1).mean(dim=-1).masked_fill(~complete, float('nan'))
        buf['pcc_mean_fc32'].append(pcc_efc.cpu().numpy())
        buf['fc32_sample_dispersion'].append(fc_disp.cpu().numpy())

        s_neff = _effective_temporal_sample_size(samples - mu.unsqueeze(1), max_lag=10).mean(dim=(1, 2))
        t_neff = _effective_temporal_sample_size(tgt - mu, max_lag=10).mean(dim=-1)
        buf['n_eff_time_sample'].append(s_neff.masked_fill(~complete, float('nan')).cpu().numpy())
        buf['n_eff_time_true'].append(t_neff.masked_fill(~complete, float('nan')).cpu().numpy())

        # Effective rho_z / rho_u / freq_z / freq_u
        buf['rho_z_mean'].append(cov['rho_z'].mean(dim=-1).cpu().numpy())
        buf['rho_u_mean'].append(cov['rho_u'].mean(dim=-1).cpu().numpy())
        buf['freq_z_mean_hz'].append(cov['freq_z_hz'].mean(dim=-1).cpu().numpy())
        if 'freq_u_hz' in cov:
            buf['freq_u_mean_hz'].append(cov['freq_u_hz'].mean(dim=-1).cpu().numpy())

        # Exact paired-horizon log scores (PLS & G_1..G_8)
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
        buf['pls_fit'].append(pls[:, fit_idx].nanmean(dim=-1).cpu().numpy())
        buf['pls_heldout'].append(pls[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        buf['pls_indep_heldout'].append(pls_i[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        buf['pls_gain_heldout'].append(gain[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        buf['g_fit'].append(gain[:, fit_idx].nanmean(dim=-1).cpu().numpy())
        buf['g_heldout'].append(gain[:, ho_idx].nanmean(dim=-1).cpu().numpy())
        for j, lag in enumerate(ALL_LAGS):
            buf[f'G_{lag}'].append(gain[:, j].cpu().numpy())

        subj_list.extend(str(s) for s in batch['subj_id'])

    subj_arr = np.asarray(subj_list, dtype=str)
    uniq, inv = np.unique(subj_arr, return_inverse=True)
    n_subj = len(uniq)
    per_subj = {k: _subj_mean(np.concatenate(chunks), inv, n_subj) for k, chunks in buf.items()}
    summary = {k: float(np.nanmean(v)) for k, v in per_subj.items()}
    if emp_diag_sum is not None and pred_diag_sum is not None and n_complete_total > 0:
        ratio_hf = (emp_diag_sum / np.maximum(pred_diag_sum, 1e-12))
        summary['h1_diag_ratio'] = float(np.mean(ratio_hf[0]))
        summary['h1_32_diag_ratio'] = float(np.mean(ratio_hf))
    else:
        summary['h1_diag_ratio'] = float('nan')
        summary['h1_32_diag_ratio'] = float('nan')
    return uniq, per_subj, summary


def _paired_table(
    cohort: str,
    primary_name: str,
    primary_sub: dict[str, np.ndarray],
    base_name: str,
    base_sub: dict[str, np.ndarray],
    metrics: list[str],
    *,
    is_cal_vs_orig: bool = False,
) -> pd.DataFrame:
    rows = []
    pvals = []
    p_indices = []
    for m in metrics:
        if m not in primary_sub or m not in base_sub:
            continue
        a = np.asarray(primary_sub[m], dtype=np.float64)
        b = np.asarray(base_sub[m], dtype=np.float64)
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

        if is_cal_vs_orig and m in INVARIANT_UNDER_RHO_Z_CAL:
            rows.append({
                '队列': cohort, '对比': f'{primary_name} vs {base_name}', '指标': m,
                '被试数': n, f'{primary_name}均值': ma, f'{base_name}均值': mb,
                '配对差值': md, '相对变化%': rel, '95%CI下限': 0.0, '95%CI上限': 0.0,
                'Wilcoxon_p': float('nan'), 'BH_q': float('nan'),
                '备注': f'数学严格不变(max|diff|={max_abs:.3e})',
            })
            continue

        if n >= 2:
            half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / math.sqrt(n))
            wp = float(stats.wilcoxon(a, b)[1]) if np.any(np.abs(diff) > 0) else 1.0
        else:
            half, wp = float('nan'), float('nan')
        rows.append({
            '队列': cohort, '对比': f'{primary_name} vs {base_name}', '指标': m,
            '被试数': n, f'{primary_name}均值': ma, f'{base_name}均值': mb,
            '配对差值': md, '相对变化%': rel, '95%CI下限': md - half, '95%CI上限': md + half,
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
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline_hc', '--v8_hc', dest='baseline_hc',
                        default='checkpoints/正式概率方案/HC/pretrain_best.pt')
    parser.add_argument('--baseline_mdd', '--v8_mdd', dest='baseline_mdd',
                        default='checkpoints/正式概率方案/MDD/finetune_best.pt')
    parser.add_argument('--pls_hc', '--e1_hc', dest='pls_hc',
                        default='checkpoints/Astra消融_E1_PLS/HC/pretrain_best.pt')
    parser.add_argument('--pls_mdd', '--e1_mdd', dest='pls_mdd',
                        default='checkpoints/Astra消融_E1_PLS/MDD/finetune_best.pt')
    parser.add_argument('--local_osc_hc', '--e3_hc', dest='local_osc_hc',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--local_osc_mdd', '--e3_mdd', dest='local_osc_mdd',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--comparator_npz', '--ge6_npz', dest='comparator_npz', default='',
                        help='可选：只读导出的外部对比模型逐被试结果 .npz')
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/NeuroTwin_V9_最终验证/统一性能评估'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    notes = args.out_dir / '说明'
    inter = args.out_dir / '中间产物'
    for d in (tables, notes, inter):
        d.mkdir(parents=True, exist_ok=True)

    models_spec = [
        ('V8', args.baseline_hc, args.baseline_mdd, False),
        ('A-E1', args.pls_hc, args.pls_mdd, False),
        ('A-E3', args.local_osc_hc, args.local_osc_mdd, False),
        ('A-E3-Cal', args.local_osc_hc, args.local_osc_mdd, True),
    ]

    core_metrics = [
        ('mae_h1_32', 'MAE ↓'),
        ('rmse_h1_32', 'RMSE ↓'),
        ('temporal_pcc_h1_32', 'Temporal PCC ↑'),
        ('mean_fc32_pcc', 'Mean FC32 PCC ↑'),
        ('mean_fc64_pcc', 'Mean FC64 PCC ↑'),
        ('mean_psd_pcc_h1_32', 'Mean PSD PCC (H1-32) ↑'),
        ('sample_fc32_pcc', 'Sample FC32 PCC ↑'),
        ('sample_fc64_pcc', 'Sample FC64 PCC ↑'),
        ('sample_psd_pcc_h1_32', 'Sample PSD PCC (H1-32) ↑'),
        ('sample_psd_pcc_h17_32', 'Sample PSD PCC (H17-32) ↑'),
        ('crps', 'CRPS ↓'),
        ('energy_score', 'Energy Score ↓'),
        ('variogram_score', 'Variogram Score ↓'),
    ]
    diag_keys = [
        'G_1', 'G_2', 'G_4', 'G_3', 'G_5', 'G_8', 'g_fit', 'g_heldout',
        'pls_fit', 'pls_heldout', 'pls_indep_heldout', 'pls_gain_heldout',
        'sample_psd_pcc_h17_32', 'sample_band_slow4_error', 'sample_band_slow5_error',
        'residual_acf1_error', 'residual_acf1_sample', 'residual_acf1_true',
        'pcc_mean_fc32', 'sample_fc32_pcc', 'fc32_sample_dispersion',
        'n_eff_time_sample', 'n_eff_time_true',
        'nll', 'gauss_coverage_90', 'coverage_90', 'mahalanobis_ratio',
        'h1_diag_ratio', 'h1_32_diag_ratio', 'low_rank_var_ratio',
        'rho_z_mean', 'rho_u_mean', 'freq_z_mean_hz', 'freq_u_mean_hz',
    ]
    pair_metric_list = [k for k, _ in core_metrics] + [
        'nll', 'mahalanobis_ratio', 'gauss_coverage_90', 'coverage_90',
        'pls_fit', 'pls_heldout', 'g_fit', 'g_heldout',
        'G_1', 'G_2', 'G_3', 'G_4', 'G_5', 'G_8',
        'residual_acf1_error', 'sample_band_slow4_error', 'sample_band_slow5_error',
        'sample_dfc_pattern_pcc', 'pcc_mean_fc32', 'fc32_sample_dispersion', 'n_eff_time_sample',
    ]

    comparator_data = (
        np.load(args.comparator_npz, allow_pickle=False)
        if args.comparator_npz and Path(args.comparator_npz).is_file()
        else None
    )
    all_summaries = {}

    for cohort in ('HC', 'MDD'):
        all_summaries[cohort] = {}
        per_subj_map: dict[str, dict[str, np.ndarray]] = {}
        subj_ref = None
        main_rows, diag_rows = [], []
        ident_rows = []
        ref_key = 'HC-train' if cohort == 'HC' else 'MDD-train'

        for mname, hc_p, mdd_p, use_cal in models_spec:
            ckpt = hc_p if cohort == 'HC' else mdd_p
            sha = _sha256(ckpt)
            model, margs, bundle, _ = _load_prob_checkpoint(ckpt, device)
            loader, owner, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
            if use_cal:
                cal = load_shared_damping_reference(
                    args.cal_ref, ref_key=ref_key, alpha=0.0, enabled=True,
                    model=model, expected_sha256=sha, expected_split_hash=split_h,
                )
                model = SharedDampingForecast(model, cal, verify_binding=False).to(device).eval()

            uniq, ps, summ = evaluate_model_cohort(
                model, loader, owner, margs, bundle, cohort, device,
                num_samples=args.num_samples, sample_seed=args.sample_seed,
                desc=f'{mname}[{cohort}-test]',
            )
            if subj_ref is None:
                subj_ref = uniq
            elif not np.array_equal(subj_ref, uniq):
                raise ValueError(f'{mname} [{cohort}] 被试顺序与基准不一致')

            per_subj_map[mname] = ps
            all_summaries[cohort][mname] = summ
            ident_rows.append({
                '队列': cohort, '模型': mname, '权重路径': str(ckpt), '权重SHA256': sha,
                'split_hash': split_h, '被试数': len(uniq), '校准': f'{ref_key}(alpha=0.0)' if use_cal else '无',
            })

            mrow = {'模型': mname, '被试数': len(uniq)}
            for k, lbl in core_metrics:
                mrow[lbl] = summ.get(k, float('nan'))
            main_rows.append(mrow)

            drow = {'模型': mname, '被试数': len(uniq)}
            for k in diag_keys:
                drow[k] = summ.get(k, float('nan'))
            diag_rows.append(drow)

            # Free GPU memory between models
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        # Optional archived external comparator per-subject results
        if comparator_data is not None and f'{cohort}_subjects' in comparator_data:
            g_subjs = comparator_data[f'{cohort}_subjects'].astype(str)
            if not np.array_equal(g_subjs, subj_ref):
                raise ValueError(f'外部对比模型 [{cohort}] 被试顺序与主评估基准不一致')
            g_ps = {}
            for k in comparator_data.files:
                if k.startswith(f'{cohort}_') and k != f'{cohort}_subjects' and not k.startswith(f'{cohort}_scalar_'):
                    g_ps[k[len(cohort) + 1:]] = comparator_data[k].astype(np.float64)
            g_summ = {k: float(np.nanmean(v)) for k, v in g_ps.items()}
            for k in ('h1_diag_ratio', 'h1_32_diag_ratio'):
                sk = f'{cohort}_scalar_{k}'
                if sk in comparator_data:
                    g_summ[k] = float(comparator_data[sk].item())
            per_subj_map['G-E6'] = g_ps
            all_summaries[cohort]['G-E6'] = g_summ
            mrow = {'模型': 'G-E6', '被试数': len(g_subjs)}
            for k, lbl in core_metrics:
                mrow[lbl] = g_summ.get(k, float('nan'))
            main_rows.append(mrow)
            drow = {'模型': 'G-E6', '被试数': len(g_subjs)}
            for k in diag_keys:
                drow[k] = g_summ.get(k, float('nan'))
            diag_rows.append(drow)

        pd.DataFrame(main_rows).to_csv(tables / f'核心八指标主表_{cohort}.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(diag_rows).to_csv(tables / f'专项动力学诊断_{cohort}.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(ident_rows).to_csv(tables / f'模型身份与协议_{cohort}.csv', index=False, encoding='utf-8-sig')

        # Save per-subject arrays for Seed-0 reuse in T5
        save_dict = {f'subjects': subj_ref}
        for mname, ps in per_subj_map.items():
            safe = mname.replace('-', '_')
            for k, v in ps.items():
                save_dict[f'{safe}__{k}'] = v.astype(np.float64)
        np.savez_compressed(inter / f'统一评估逐被试_{cohort}.npz', **save_dict)

        # Paired tests
        pt_frames = []
        for base_name in ('V8', 'A-E1', 'A-E3', 'G-E6'):
            if base_name not in per_subj_map:
                continue
            pt_frames.append(_paired_table(
                cohort, 'A-E3-Cal', per_subj_map['A-E3-Cal'], base_name, per_subj_map[base_name],
                pair_metric_list, is_cal_vs_orig=(base_name == 'A-E3'),
            ))
        pd.concat(pt_frames, ignore_index=True).to_csv(
            tables / f'配对统计检验_{cohort}.csv', index=False, encoding='utf-8-sig'
        )

    (notes / '统一评估汇总.json').write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Unified benchmark evaluation complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
