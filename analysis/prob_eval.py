# coding=utf-8
"""正式概率方案统一评估：两阶段 HC 预训练与 MDD 微调的信号、网络、协方差及概率指标报告。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Optional

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-prob-eval-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
from tqdm import tqdm

from main import build_data_loader, forecast_batch, split_hash
from model import (build_model_from_args, load_model_config, normalize_checkpoint_args,
                   registered_weight_path, resolve_checkpoint_data_paths)
from train.forecast_metrics import (
    H32_STAGE_LABELS,
    h32_stage_metrics,
    horizon_metrics,
    network_spectral_metrics,
    sample_long_horizon_metrics,
)
from train.optim import read_checkpoint
from train.prob_losses import compute_probabilistic_horizon_metrics
from train.paired_horizon import paired_horizon_log_scores, paired_horizon_metrics
from models.temporal_calibration import (
    FIT_LAGS,
    HELD_OUT_LAGS,
    SharedDampingForecast,
    load_shared_damping_reference,
)
from utils.common import split_label
from utils.condition_schema import ConditionStats, schema_for

EPS = 1e-8


def _configure_fonts() -> None:
    linux_registered = []
    for font_path in (
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/arphic/uming.ttc',
    ):
        if Path(font_path).is_file():
            try:
                font_manager.fontManager.addfont(font_path)
                linux_registered.append(font_manager.FontProperties(fname=font_path).get_name())
            except Exception:
                pass
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = linux_registered + [
        'Noto Sans CJK SC', 'AR PL UMing CN', 'DejaVu Sans',
    ]
    chosen = list(dict.fromkeys(name for name in candidates if name in available)) or ['DejaVu Sans']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = chosen
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = 8.5
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False


def _save_pdf(fig, path: Path, tight: bool = True) -> None:
    if path.suffix.lower() != '.pdf':
        raise ValueError(f'正式图片仅允许保存为 .pdf，收到 {path}')
    if tight:
        fig.tight_layout()
    fig.savefig(path, format='pdf', bbox_inches='tight')
    plt.close(fig)


def _subject_mean(values: np.ndarray, subj_inv: np.ndarray) -> np.ndarray:
    uniq = np.unique(subj_inv)
    return np.array([values[subj_inv == u].mean() for u in uniq], dtype=np.float64)


def _describe_subject_values(vals: np.ndarray, subj_inv: np.ndarray) -> dict:
    ok = np.isfinite(vals)
    if not ok.any():
        return {'mean': float('nan'), 'std': float('nan'), 'median': float('nan'),
                'task_mean': float('nan'), 'n_tasks': 0, 'n_subjects': 0}
    s_vals = _subject_mean(vals[ok], subj_inv[ok])
    return {
        'mean': float(s_vals.mean()),
        'std': float(s_vals.std(ddof=0)),
        'median': float(np.median(s_vals)),
        'task_mean': float(vals[ok].mean()),
        'n_tasks': int(ok.sum()),
        'n_subjects': int(len(s_vals)),
    }


def _bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p, kind='mergesort')
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def _corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
    if denom <= EPS:
        return float('nan')
    return float((ac * bc).sum() / denom)


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return cov / (d[:, None] * d[None, :] + 1e-12)


def _load_prob_checkpoint(path, device: torch.device):
    """严格加载两阶段概率预测模型权重。"""
    raw = read_checkpoint(path)
    args = normalize_checkpoint_args(raw['config'])
    bundle = raw['config']['condition']
    model = build_model_from_args(args, device, bundle)
    model.load_state_dict(raw['state_dict'], strict=True)
    return model.eval(), args, bundle, raw['config']


def _build_cohort_loader_for_ckpt(args, bundle: dict, split: str, data_root: Optional[str] = None):
    """为两阶段单队列 checkpoint 重建带划分哈希校验的 val/test DataLoader。"""
    resolve_checkpoint_data_paths(args, data_root=data_root)
    base_stats = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    owner = build_data_loader(args, base_stats=base_stats, inherit_all=True)
    actual_hash = split_hash(owner, args)
    if bundle.get('split_hash') and bundle['split_hash'] != actual_hash:
        raise ValueError(f'评估划分哈希 {actual_hash} 与 checkpoint {bundle["split_hash"]} 不一致')
    if split == 'val':
        return owner.get_val(), owner, actual_hash
    if split == 'test':
        return owner.get_test(), owner, actual_hash
    raise ValueError(f'未知 split: {split}')


def empirical_spatial_cov_summary(
    pred_cov_sum: np.ndarray,
    samp_cov_sum: np.ndarray,
    res_sum: np.ndarray,
    res_outer_sum: np.ndarray,
    n_complete: int,
) -> dict:
    """汇总逐时距与分阶段经验空间协方差校准指标。"""
    if n_complete <= 1:
        raise ValueError(f'计算经验空间协方差至少需要 2 个完整样本，收到 {n_complete}')
    h, f, _ = pred_cov_sum.shape
    iu = np.triu_indices(f, 1)

    mean_pred_cov = pred_cov_sum / float(n_complete)
    mean_samp_cov = samp_cov_sum / float(n_complete)
    res_mean = res_sum / float(n_complete)
    emp_cov = (res_outer_sum / float(n_complete)) - (
        res_mean[:, :, None] * res_mean[:, None, :]
    )

    per_h_rows = []
    for hi in range(h):
        cp = mean_pred_cov[hi]
        cs = mean_samp_cov[hi]
        ce = emp_cov[hi]
        rp = _cov_to_corr(cp)
        rs = _cov_to_corr(cs)
        re = _cov_to_corr(ce)

        diag_ratio = float(np.diag(cp).mean() / max(float(np.diag(ce).mean()), 1e-12))
        samp_diag_ratio = float(np.diag(cs).mean() / max(float(np.diag(ce).mean()), 1e-12))
        frob_rel = float(np.linalg.norm(cp - ce) / max(float(np.linalg.norm(ce)), 1e-12))
        per_h_rows.append({
            'horizon': f'H{hi + 1}',
            'cov_diag_ratio': diag_ratio,
            'sample_cov_diag_ratio': samp_diag_ratio,
            'cov_offdiag_pcc': _corr_1d(cp[iu], ce[iu]),
            'corr_offdiag_pcc': _corr_1d(rp[iu], re[iu]),
            'sample_cov_offdiag_pcc': _corr_1d(cs[iu], ce[iu]),
            'sample_corr_offdiag_pcc': _corr_1d(rs[iu], re[iu]),
            'cov_frobenius_rel': frob_rel,
        })

    stage_ranges = {'H1': (0, 1), 'H1_8': (0, 8), 'H9_16': (8, 16), 'H17_32': (16, h), 'H1_32': (0, h)}
    stage_summary = {}
    for sname, (lo, hi) in stage_ranges.items():
        if hi <= lo:
            continue
        sub = per_h_rows[lo:hi]
        stage_summary[sname] = {
            k: float(np.nanmean([r[k] for r in sub]))
            for k in per_h_rows[0] if k != 'horizon'
        }

    return {
        'per_horizon': per_h_rows,
        'stage_summary': stage_summary,
        'emp_cov_mean': emp_cov.mean(axis=0),
        'pred_cov_mean': mean_pred_cov.mean(axis=0),
        'samp_cov_mean': mean_samp_cov.mean(axis=0),
        'n_complete_anchors': int(n_complete),
    }


@torch.no_grad()
def evaluate_cohort_arrays(
    model,
    data_loader,
    device: torch.device,
    args,
    *,
    num_samples: int,
    sample_seed: int,
    save_arrays: bool = False,
    include_pls: bool = False,
) -> dict:
    """在单个队列（HC 或 MDD）上运行固定 S=24 概率推理与全量信号/网络/概率评估。"""
    model.eval()
    include_pls = include_pls or getattr(args, 'use_lcr', False) or getattr(args, 'lambda_pls', 0.0) > 0
    amp = device.type == 'cuda' and bool(getattr(args, 'amp', False))
    gen = torch.Generator(device=device).manual_seed(int(sample_seed))
    tr_seconds = float(getattr(args, 'tr_seconds', 2.0))
    dfc_window = int(getattr(args, 'dfc_window', 8))
    dfc_stride = int(getattr(args, 'dfc_stride', 4))

    stage_buf = defaultdict(list)
    step_buf = defaultdict(list)
    net_buf = defaultdict(list)
    net_samp_buf = defaultdict(list)
    prob_h_buf = defaultdict(list)
    prob_s_buf = defaultdict(list)
    subjects: list[str] = []

    f = int(model.features)
    h = int(model.cpm_horizon)
    pred_cov_sum = np.zeros((h, f, f), dtype=np.float64)
    samp_cov_sum = np.zeros((h, f, f), dtype=np.float64)
    res_sum = np.zeros((h, f), dtype=np.float64)
    res_outer_sum = np.zeros((h, f, f), dtype=np.float64)
    n_complete = 0

    raw_arrays = defaultdict(list) if save_arrays else None
    example_traj = None

    for batch in tqdm(data_loader, desc='ProbEval inference', leave=False):
        x, target, mask, anchor, cond = forecast_batch(batch, device)
        history_tail = x[:, :, 0, -32:]
        with torch.amp.autocast('cuda', enabled=amp):
            mu, aux = model(
                x,
                condition=cond,
                num_samples=int(num_samples),
                generator=gen,
            )
            samples = aux['samples']

        stages = h32_stage_metrics(mu, target, mask, anchor, include_local=True)
        steps = horizon_metrics(mu, target, mask, anchor)
        net_mean = network_spectral_metrics(
            mu, target, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        bsz, s_num, _, _ = samples.shape
        net_samp = sample_long_horizon_metrics(
            samples, target, mask, history_tail,
            tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
        )
        from analysis.astra_analysis_utils import sample_psd_fc_metrics
        net_samp.update(sample_psd_fc_metrics(samples, target, mask))
        prob_h, prob_s = compute_probabilistic_horizon_metrics(
            mu, aux['L'], aux['sigma'], samples, target, mask
        )
        if include_pls:
            scores = paired_horizon_log_scores(mu, target, aux, mask, lags=FIT_LAGS + HELD_OUT_LAGS)
            prob_s.update(paired_horizon_metrics(*scores))

        for k, v in stages.items():
            stage_buf[k].append(v.cpu().numpy())
        for k, v in steps.items():
            step_buf[k].append(v.cpu().numpy())
        for k, v in net_mean.items():
            net_buf[k].append(v.cpu().numpy())
        for k, v in net_samp.items():
            net_samp_buf[k].append(v.cpu().numpy())
        for k, v in prob_h.items():
            prob_h_buf[k].append(v.cpu().numpy())
        for k, v in prob_s.items():
            prob_s_buf[k].append(v.cpu().numpy())
        subjects.extend(map(str, batch['subj_id']))

        complete = (mask > 0).all(dim=-1)
        if complete.any():
            L_c = aux['L'][complete].float()
            sig_c = aux['sigma'][complete].float()
            res_c = (target[complete].float() - mu[complete].float()).permute(0, 2, 1)
            samp_res_c = (samples[complete].float() - mu[complete].float().unsqueeze(1)).permute(0, 3, 1, 2)
            samp_res_c = samp_res_c - samp_res_c.mean(dim=2, keepdim=True)

            pred_cov_batch = torch.matmul(L_c, L_c.transpose(-1, -2)) + torch.diag_embed(sig_c.square())
            samp_cov_batch = torch.matmul(samp_res_c.transpose(-1, -2), samp_res_c) / float(max(s_num - 1, 1))
            res_outer_batch = res_c.unsqueeze(-1) * res_c.unsqueeze(-2)

            pred_cov_sum += pred_cov_batch.sum(dim=0).cpu().numpy()
            samp_cov_sum += samp_cov_batch.sum(dim=0).cpu().numpy()
            res_sum += res_c.sum(dim=0).cpu().numpy()
            res_outer_sum += res_outer_batch.sum(dim=0).cpu().numpy()
            n_complete += int(complete.sum().item())

            if example_traj is None:
                idx0 = int(torch.nonzero(complete, as_tuple=False)[0].item())
                example_traj = {
                    'mu': mu[idx0].float().cpu().numpy(),
                    'target': target[idx0].float().cpu().numpy(),
                    'samples': samples[idx0].float().cpu().numpy(),
                    'anchor': anchor[idx0].float().cpu().numpy(),
                }

        if raw_arrays is not None:
            raw_arrays['mu'].append(mu.float().cpu().numpy())
            raw_arrays['target'].append(target.float().cpu().numpy())
            raw_arrays['mask'].append(mask.cpu().numpy())
            raw_arrays['samples'].append(samples.float().cpu().numpy())
            raw_arrays['L'].append(aux['L'].float().cpu().numpy())
            raw_arrays['sigma'].append(aux['sigma'].float().cpu().numpy())

    subj_arr = np.asarray(subjects, dtype=str)
    _, subj_inv = np.unique(subj_arr, return_inverse=True)

    stage_arr = {k: np.concatenate(v, axis=0) for k, v in stage_buf.items()}
    step_arr = {k: np.concatenate(v, axis=0) for k, v in step_buf.items()}
    net_arr = {k: np.concatenate(v, axis=0) for k, v in net_buf.items()}
    net_samp_arr = {k: np.concatenate(v, axis=0) for k, v in net_samp_buf.items()}
    prob_h_arr = {k: np.concatenate(v, axis=0) for k, v in prob_h_buf.items()}
    prob_s_arr = {k: np.concatenate(v, axis=0) for k, v in prob_s_buf.items()}

    signal_summary = {}
    for metric, arr in stage_arr.items():
        signal_summary[metric] = {}
        for j, label in enumerate(H32_STAGE_LABELS):
            signal_summary[metric][label] = _describe_subject_values(arr[:, j], subj_inv)

    horizon_summary = {}
    for merged in (step_arr, prob_h_arr):
        for metric, arr in merged.items():
            horizon_summary[metric] = [
                _describe_subject_values(arr[:, hi], subj_inv)
                for hi in range(h)
            ]

    network_summary = {}
    for metric, vals in {**net_arr, **net_samp_arr}.items():
        network_summary[metric] = _describe_subject_values(vals, subj_inv)

    prob_summary = {}
    for metric, arr in prob_h_arr.items():
        row_mean = np.nanmean(arr, axis=1)
        prob_summary[metric] = {
            'H1_32': _describe_subject_values(row_mean, subj_inv),
            'H1_8': _describe_subject_values(np.nanmean(arr[:, :8], axis=1), subj_inv),
            'H9_16': _describe_subject_values(np.nanmean(arr[:, 8:16], axis=1), subj_inv),
            'H17_32': _describe_subject_values(np.nanmean(arr[:, 16:], axis=1), subj_inv),
        }
    for metric, vals in prob_s_arr.items():
        prob_summary[metric] = {'H1_32': _describe_subject_values(vals, subj_inv)}

    cov_summary = empirical_spatial_cov_summary(
        pred_cov_sum, samp_cov_sum, res_sum, res_outer_sum, n_complete
    )
    rho_z, rho_u = model.cov_head.rho_values()
    freq_z = model.cov_head.freq_values()
    freq_u = model.cov_head.local_freq_values()

    arrays_out = None
    if raw_arrays is not None:
        arrays_out = {k: np.concatenate(v, axis=0) for k, v in raw_arrays.items()}
        arrays_out['subjects'] = subj_arr

    return {
        'n_subjects': int(len(np.unique(subj_arr))),
        'n_anchors': int(len(subj_arr)),
        'subjects': subj_arr,
        'subj_inv': subj_inv,
        'stage_arrays': stage_arr,
        'step_arrays': step_arr,
        'net_arrays': {**net_arr, **net_samp_arr},
        'prob_h_arrays': prob_h_arr,
        'prob_s_arrays': prob_s_arr,
        'signal_summary': signal_summary,
        'horizon_summary': horizon_summary,
        'network_summary': network_summary,
        'prob_summary': prob_summary,
        'cov_summary': cov_summary,
        'temporal_kernel': getattr(model, 'temporal_kernel', 'ar1'),
        'rho_z_mean': float(rho_z.mean().cpu()),
        'rho_u_mean': float(rho_u.mean().cpu()),
        'freq_z_mean_hz': float(freq_z.mean().cpu()) if freq_z is not None else None,
        'freq_u_mean_hz': float(freq_u.mean().cpu()) if freq_u is not None else None,
        'example_traj': example_traj,
        'raw_arrays': arrays_out,
    }


def _write_cohort_tables(tables_dir: Path, queue: str, res: dict) -> None:
    rows = []
    for metric, stages in res['signal_summary'].items():
        for stage, info in stages.items():
            rows.append({'队列': queue, '类别': '信号保真', '指标': metric, '阶段': stage, **info})
    for metric, info in res['network_summary'].items():
        rows.append({'队列': queue, '类别': '网络与谱保真', '指标': metric, '阶段': 'H1_32/64TR', **info})
    pd.DataFrame(rows).to_csv(
        tables_dir / f'信号与网络指标_{queue}.csv', index=False, encoding='utf-8-sig'
    )

    prows = []
    for metric, stages in res['prob_summary'].items():
        for stage, info in stages.items():
            prows.append({'队列': queue, '指标': metric, '阶段': stage, **info})
    pd.DataFrame(prows).to_csv(
        tables_dir / f'概率评估汇总_{queue}.csv', index=False, encoding='utf-8-sig'
    )

    hrows = []
    h_len = len(next(iter(res['horizon_summary'].values())))
    for hi in range(h_len):
        row = {'队列': queue, '时距': f'H{hi + 1}', 'h': hi + 1}
        for metric, items in res['horizon_summary'].items():
            row[f'{metric}_mean'] = items[hi]['mean']
            row[f'{metric}_std'] = items[hi]['std']
        hrows.append(row)
    pd.DataFrame(hrows).to_csv(
        tables_dir / f'逐时距概率与误差曲线_{queue}.csv', index=False, encoding='utf-8-sig'
    )

    crows = []
    for sname, info in res['cov_summary']['stage_summary'].items():
        crows.append({'队列': queue, '汇总类型': '阶段均值', '范围': sname, **info})
    for row in res['cov_summary']['per_horizon']:
        crows.append({'队列': queue, '汇总类型': '逐时距', '范围': row['horizon'],
                      **{k: v for k, v in row.items() if k != 'horizon'}})
    pd.DataFrame(crows).to_csv(
        tables_dir / f'经验空间协方差校准_{queue}.csv', index=False, encoding='utf-8-sig'
    )


def _write_paired_comparison(
    tables_dir: Path,
    queue: str,
    primary: dict,
    baseline: dict,
    primary_name: str,
    baseline_name: str,
) -> pd.DataFrame:
    if not np.array_equal(primary['subjects'], baseline['subjects']):
        raise ValueError(f'{queue} 对比模型被试/锚点顺序不一致，无法执行配对检验')
    subj_inv = primary['subj_inv']

    candidates = [
        ('mae_h1_8', primary['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_8')],
         baseline['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_8')]),
        ('mae_h1_32', primary['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_32')],
         baseline['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('rmse_h1_32', primary['stage_arrays']['rmse'][:, H32_STAGE_LABELS.index('H1_32')],
         baseline['stage_arrays']['rmse'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('temporal_pcc_h1_32', primary['stage_arrays']['temporal_pcc'][:, H32_STAGE_LABELS.index('H1_32')],
         baseline['stage_arrays']['temporal_pcc'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('fc_pcc_h1_32', primary['stage_arrays']['fc_pcc'][:, H32_STAGE_LABELS.index('H1_32')],
         baseline['stage_arrays']['fc_pcc'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('psd_shape_pcc_h1_32', primary['stage_arrays']['psd_shape_pcc'][:, H32_STAGE_LABELS.index('H1_32')],
         baseline['stage_arrays']['psd_shape_pcc'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('fc64_pcc', primary['net_arrays']['fc64_pcc'], baseline['net_arrays']['fc64_pcc']),
        ('dfc_pattern_pcc', primary['net_arrays']['dfc_pattern_pcc'], baseline['net_arrays']['dfc_pattern_pcc']),
        ('dfc_variability_ratio', primary['net_arrays']['dfc_variability_ratio'],
         baseline['net_arrays']['dfc_variability_ratio']),
        ('nll', np.nanmean(primary['prob_h_arrays']['nll'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['nll'], axis=1)),
        ('crps', np.nanmean(primary['prob_h_arrays']['crps'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['crps'], axis=1)),
        ('energy_score', np.nanmean(primary['prob_h_arrays']['energy_score'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['energy_score'], axis=1)),
        ('variogram_score', primary['prob_s_arrays']['variogram_score'],
         baseline['prob_s_arrays']['variogram_score']),
        ('pinball', np.nanmean(primary['prob_h_arrays']['pinball'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['pinball'], axis=1)),
        ('interval_score_90', np.nanmean(primary['prob_h_arrays']['interval_score_90'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['interval_score_90'], axis=1)),
        ('coverage_90', np.nanmean(primary['prob_h_arrays']['coverage_90'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['coverage_90'], axis=1)),
        ('width_90', np.nanmean(primary['prob_h_arrays']['width_90'], axis=1),
         np.nanmean(baseline['prob_h_arrays']['width_90'], axis=1)),
    ]
    for net_key in (
        'sample_fc32_pcc',
        'sample_fc64_pcc',
        'sample_dfc_pattern_pcc',
        'sample_dfc_variability_ratio',
        'sample_band_slow4_error',
        'sample_band_slow5_error',
        'sample_psd_shape_pcc_h1_32',
        'sample_psd_shape_pcc_h17_32',
        'sample_std_ratio_h17_32',
    ):
        if net_key in primary['net_arrays'] and net_key in baseline['net_arrays']:
            candidates.append((net_key, primary['net_arrays'][net_key], baseline['net_arrays'][net_key]))
    for key in ('pls_fit', 'pls_heldout', *(f'pls_lag{d}' for d in FIT_LAGS + HELD_OUT_LAGS)):
        if key in primary['prob_s_arrays'] and key in baseline['prob_s_arrays']:
            candidates.append((key, primary['prob_s_arrays'][key], baseline['prob_s_arrays'][key]))
    if 'residual_acf1_error' in primary['prob_s_arrays'] and 'residual_acf1_error' in baseline['prob_s_arrays']:
        candidates.append((
            'residual_acf1_error',
            primary['prob_s_arrays']['residual_acf1_error'],
            baseline['prob_s_arrays']['residual_acf1_error'],
        ))

    primary_col = f'{primary_name}_均值'
    baseline_col = f'{baseline_name}_均值'
    if primary_col == baseline_col:
        primary_col = f'{primary_name}_主模型均值'
        baseline_col = f'{baseline_name}_对照均值'

    rows = []
    for name, a_vals, b_vals in candidates:
        ok = np.isfinite(a_vals) & np.isfinite(b_vals)
        if not ok.any():
            continue
        sa = _subject_mean(a_vals[ok], subj_inv[ok])
        sb = _subject_mean(b_vals[ok], subj_inv[ok])
        diff = sa - sb
        n = int(diff.size)
        if n >= 2:
            half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / math.sqrt(n))
            _, t_p = stats.ttest_rel(sa, sb)
            w_p = float(stats.wilcoxon(sa, sb)[1]) if np.any(np.abs(diff) > 0) else 1.0
        else:
            half, t_p, w_p = float('nan'), float('nan'), float('nan')
        rows.append({
            '队列': queue,
            '指标': name,
            primary_col: float(sa.mean()),
            baseline_col: float(sb.mean()),
            '配对差值(主-对照)': float(diff.mean()),
            '95%CI下限': float(diff.mean() - half),
            '95%CI上限': float(diff.mean() + half),
            '配对t_p': float(t_p),
            'Wilcoxon_p': float(w_p),
            '被试数': n,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df['BH_q'] = _bh_fdr(df['Wilcoxon_p'].to_numpy())
    df.to_csv(tables_dir / f'模型对比配对检验_{queue}.csv', index=False, encoding='utf-8-sig')
    return df


def _make_figures(results: dict[str, dict], figures_dir: Path) -> None:
    _configure_fonts()
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = {'HC': '#2E5EAA', 'MDD': '#C4513B'}
    queues = [q for q in ('HC', 'MDD') if q in results]
    if not queues:
        return

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8), sharex=True)
    panels = [
        ('mae', 'MAE', 'MAE'),
        ('energy_score', 'Energy Score', 'Energy Score'),
        ('coverage_90', '90% 预测区间覆盖率', '经验覆盖率'),
        ('width_90', '90% 预测区间宽度', '区间宽度'),
    ]
    for ax, (metric, title, ylabel), letter in zip(axes.flat, panels, 'abcd'):
        for q in queues:
            items = results[q]['horizon_summary'][metric]
            x = np.arange(1, len(items) + 1)
            y = np.array([it['mean'] for it in items], dtype=float)
            s = np.array([it['std'] for it in items], dtype=float)
            ax.fill_between(x, y - s, y + s, color=colors[q], alpha=0.10, lw=0)
            ax.plot(x, y, color=colors[q], lw=1.6, label=q)
        if metric == 'coverage_90':
            ax.axhline(0.90, color='#444444', ls='--', lw=0.9, label='名义水平 0.90')
        ax.set_ylabel(ylabel)
        ax.set_title(f'({letter}) {title}', loc='left', fontsize=9.5, fontweight='bold')
        ax.grid(axis='y', color='#DCDCDC', lw=0.5, alpha=0.75)
        ax.legend(loc='best', fontsize=7.5)
    axes[1, 0].set_xlabel('预测时距 H (TR)')
    axes[1, 1].set_xlabel('预测时距 H (TR)')
    _save_pdf(fig, figures_dir / '图1_逐时距概率校准与误差曲线.pdf')

    n_q = len(queues)
    fig, axes = plt.subplots(n_q, 3, figsize=(9.0, 3.0 * n_q), squeeze=False)
    for r_idx, q in enumerate(queues):
        cs = results[q]['cov_summary']
        emp = cs['emp_cov_mean']
        pred = cs['pred_cov_mean']
        vmax = max(float(np.abs(emp).max()), float(np.abs(pred).max()), 1e-4)
        axes[r_idx, 0].imshow(emp, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')
        axes[r_idx, 0].set_title(f'{q} 经验残差空间协方差', fontsize=9, fontweight='bold')
        axes[r_idx, 1].imshow(pred, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')
        axes[r_idx, 1].set_title(f'{q} 预测平均空间协方差', fontsize=9, fontweight='bold')

        iu = np.triu_indices(emp.shape[0], 1)
        x_e = emp[iu]
        y_p = pred[iu]
        if x_e.size > 4000:
            rng = np.random.default_rng(2024)
            pick = rng.choice(x_e.size, size=4000, replace=False)
            x_e, y_p = x_e[pick], y_p[pick]
        ax_s = axes[r_idx, 2]
        ax_s.scatter(x_e, y_p, s=4, alpha=0.35, color=colors[q], edgecolors='none')
        lim = [float(min(x_e.min(), y_p.min())), float(max(x_e.max(), y_p.max()))]
        ax_s.plot(lim, lim, 'k--', lw=0.8)
        off_pcc = cs['stage_summary']['H1_32']['cov_offdiag_pcc']
        corr_pcc = cs['stage_summary']['H1_32']['corr_offdiag_pcc']
        ax_s.text(0.04, 0.95, f'Cov PCC={off_pcc:.3f}\nCorr PCC={corr_pcc:.3f}',
                  transform=ax_s.transAxes, va='top', fontsize=7.5)
        ax_s.set_xlabel('经验残差非对角协方差')
        ax_s.set_ylabel('预测非对角协方差')
        ax_s.set_title(f'{q} 非对角协方差一致性', fontsize=9, fontweight='bold')
    _save_pdf(fig, figures_dir / '图2_经验空间协方差与相关性对比.pdf')

    fig, axes = plt.subplots(1, n_q, figsize=(4.5 * n_q, 3.6), squeeze=False)
    for idx, q in enumerate(queues):
        ax = axes[0, idx]
        ex = results[q]['example_traj']
        if ex is None:
            continue
        roi = int(np.argmax(ex['target'].var(axis=-1)))
        h_steps = np.arange(1, ex['mu'].shape[-1] + 1)
        samp = ex['samples'][:, roi, :]
        q05, q25, q75, q95 = np.quantile(samp, [0.05, 0.25, 0.75, 0.95], axis=0)
        ax.fill_between(h_steps, q05, q95, color=colors[q], alpha=0.16, label='90% 预测区间')
        ax.fill_between(h_steps, q25, q75, color=colors[q], alpha=0.30, label='50% 预测区间')
        ax.plot(h_steps, ex['mu'][roi], color=colors[q], lw=1.6, label='预测均值')
        ax.plot(h_steps, ex['target'][roi], color='#222222', lw=1.4, ls='--', label='真实轨迹')
        acf_t = results[q]['prob_summary']['residual_acf1_true']['H1_32']['mean']
        acf_s = results[q]['prob_summary']['residual_acf1_sample']['H1_32']['mean']
        ax.set_title(f'{q} 示例轨迹(ROI {roi + 1}) | 残差ACF1 真={acf_t:.3f} / 采={acf_s:.3f}',
                     fontsize=8.5, fontweight='bold')
        ax.set_xlabel('预测时距 H (TR)')
        ax.set_ylabel('校准信号幅值')
        ax.legend(loc='best', fontsize=7)
        ax.grid(axis='y', color='#DCDCDC', lw=0.5, alpha=0.75)
    _save_pdf(fig, figures_dir / '图3_残差自相关与轨迹概率区间示例.pdf')


def _write_cohort_compare_table(tables_dir: Path, hc: dict, mdd: dict, suffix: str = '') -> None:
    rows = []
    checks = [
        ('mae_h1_8', hc['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_8')],
         mdd['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_8')]),
        ('mae_h1_32', hc['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_32')],
         mdd['stage_arrays']['mae'][:, H32_STAGE_LABELS.index('H1_32')]),
        ('fc64_pcc', hc['net_arrays']['fc64_pcc'], mdd['net_arrays']['fc64_pcc']),
        ('dfc_pattern_pcc', hc['net_arrays']['dfc_pattern_pcc'], mdd['net_arrays']['dfc_pattern_pcc']),
        ('nll', np.nanmean(hc['prob_h_arrays']['nll'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['nll'], axis=1)),
        ('energy_score', np.nanmean(hc['prob_h_arrays']['energy_score'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['energy_score'], axis=1)),
        ('variogram_score', hc['prob_s_arrays']['variogram_score'],
         mdd['prob_s_arrays']['variogram_score']),
        ('coverage_90', np.nanmean(hc['prob_h_arrays']['coverage_90'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['coverage_90'], axis=1)),
        ('width_90', np.nanmean(hc['prob_h_arrays']['width_90'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['width_90'], axis=1)),
        ('interval_score_90', np.nanmean(hc['prob_h_arrays']['interval_score_90'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['interval_score_90'], axis=1)),
        ('pinball', np.nanmean(hc['prob_h_arrays']['pinball'], axis=1),
         np.nanmean(mdd['prob_h_arrays']['pinball'], axis=1)),
    ]
    for name, hv, mv in checks:
        sh = _subject_mean(hv[np.isfinite(hv)], hc['subj_inv'][np.isfinite(hv)])
        sm = _subject_mean(mv[np.isfinite(mv)], mdd['subj_inv'][np.isfinite(mv)])
        _, p = stats.ttest_ind(sm, sh, equal_var=False) if sh.size >= 2 and sm.size >= 2 else (0.0, float('nan'))
        rows.append({
            '指标': name,
            'HC均值': float(sh.mean()),
            'MDD均值': float(sm.mean()),
            '差值(MDD-HC)': float(sm.mean() - sh.mean()),
            'Welch_p': float(p),
            'HC被试数': int(sh.size),
            'MDD被试数': int(sm.size),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df['BH_q'] = _bh_fdr(df['Welch_p'].to_numpy())
    name_tag = f'_{suffix}' if suffix else ''
    df.to_csv(tables_dir / f'HC_MDD队列对比{name_tag}.csv', index=False, encoding='utf-8-sig')


def _write_markdown_report(path: Path, summary: dict) -> None:
    proto = summary['protocol']
    lines = [
        '# 两阶段概率预测统一评估说明',
        '',
        '## 1. 评估协议与模型身份',
        '',
        f"- 训练范式：`{proto.get('training_paradigm', 'two_stage')}`；"
        f"低秩维度 `cov_rank={proto['cov_rank']}`；跨时距平稳 AR(1) 潜变量",
        f"- 固定采样数：`S={proto['num_samples']}`；协议采样种子：`{proto['sample_seed']}`",
        '- 波形级数据增强：关闭；聚合口径：先按锚点计算，再在被试内求均值，最后跨被试等权汇总。',
    ]
    for q, ident in proto.get('checkpoints', {}).items():
        cal_info = f"，校准参考：`{ident['cal_ref']}`（`{ident['cal_key']}`, `alpha={ident['cal_alpha']}`）" if ident.get('cal_ref') else ''
        lines.append(
            f"- `{q}` 权重：`{ident['path']}`（SHA256：`{ident['sha256']}`，划分哈希：`{ident['split_hash']}`{cal_info}）"
        )
    lines.extend([
        '',
        '## 2. 核心指标摘要',
        '',
        '| 划分 | 队列 | 被试数 | MAE (H1-32) | 64TR FC PCC | dFC Pattern PCC | NLL/dim | ES | VS | Cov90 | Width90 | IS90 | Pinball | 空间Cov非对角PCC |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for sp, sp_map in summary['results'].items():
        for q, r in sp_map.items():
            sig = r['signal_summary']
            net = r['network_summary']
            prob = r['prob_summary']
            cov = r['cov_summary_stage']['H1_32']
            lines.append(
                f"| {sp} | {q} | {r['n_subjects']} "
                f"| {sig['mae']['H1_32']['mean']:.4f} "
                f"| {net['fc64_pcc']['mean']:.4f} "
                f"| {net['dfc_pattern_pcc']['mean']:.4f} "
                f"| {prob['nll']['H1_32']['mean']:.4f} "
                f"| {prob['energy_score']['H1_32']['mean']:.4f} "
                f"| {prob['variogram_score']['H1_32']['mean']:.4f} "
                f"| {prob['coverage_90']['H1_32']['mean']:.4f} "
                f"| {prob['width_90']['H1_32']['mean']:.4f} "
                f"| {prob['interval_score_90']['H1_32']['mean']:.4f} "
                f"| {prob['pinball']['H1_32']['mean']:.4f} "
                f"| {cov['cov_offdiag_pcc']:.4f} |"
            )
    lines.extend(['', '详细逐时距、分阶段、空间协方差与队列对比表见 `表格/`；可视化图件见 `图片/`（PDF）。', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def evaluate_two_stage_probabilistic(
    *,
    hc_ckpt=None,
    mdd_ckpt=None,
    out_dir,
    splits: tuple[str, ...] = ('test',),
    compare_hc_ckpt=None,
    compare_mdd_ckpt=None,
    num_samples: Optional[int] = None,
    sample_seed: Optional[int] = None,
    device=None,
    save_arrays: bool = False,
    data_root: Optional[str] = None,
    include_pls: bool = False,
    hc_cal_ref: Optional[str | Path] = None,
    mdd_cal_ref: Optional[str | Path] = None,
    hc_cal_key: str = 'HC-train',
    mdd_cal_key: str = 'MDD-train',
    cal_alpha: float = 0.0,
) -> dict:
    """统一评估两阶段（HC pretrain / MDD finetune）概率模型并按正式目录规范落盘交付物。"""
    cohort_ckpts = {}
    if hc_ckpt:
        cohort_ckpts['HC'] = str(hc_ckpt)
    if mdd_ckpt:
        cohort_ckpts['MDD'] = str(mdd_ckpt)
    if not cohort_ckpts:
        raise ValueError('至少需要提供一个 checkpoint（hc_ckpt 或 mdd_ckpt）')
    compare_ckpts = {'HC': compare_hc_ckpt, 'MDD': compare_mdd_ckpt}

    out = Path(out_dir)
    tables_dir = out / '表格'
    figures_dir = out / '图片'
    docs_dir = out / '说明'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    inter_dir = (out / '中间产物') if save_arrays else None
    if inter_dir is not None:
        inter_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    loaded = {}
    ident_rows = []
    ckpt_identities = {}
    eff_samples = None
    eff_seed = None
    cov_rank = None

    cal_refs = {'HC': (hc_cal_ref, hc_cal_key), 'MDD': (mdd_cal_ref, mdd_cal_key)}
    for q, path in cohort_ckpts.items():
        model, args, bundle, cfg = _load_prob_checkpoint(path, dev)
        expected_mode = 'pretrain' if q == 'HC' else 'finetune'
        if getattr(args, 'mode', None) != expected_mode:
            raise ValueError(f'{q} 权重期望 mode={expected_mode}，收到 {getattr(args, "mode", None)}')
        torch.set_num_threads(int(getattr(args, 'num_threads', 4)))
        s_val = int(num_samples if num_samples is not None else getattr(args, 'num_samples', 24))
        seed_val = int(sample_seed if sample_seed is not None else getattr(args, 'sample_seed', 20261010))
        eff_samples = s_val if eff_samples is None else eff_samples
        eff_seed = seed_val if eff_seed is None else eff_seed
        cov_rank = int(model.cov_rank)

        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        cal_path, cal_key = cal_refs[q]
        if cal_path:
            calibrator = load_shared_damping_reference(
                cal_path,
                ref_key=cal_key,
                alpha=cal_alpha,
                enabled=True,
                model=model,
                expected_sha256=sha,
                expected_split_hash=bundle.get('split_hash'),
            )
            model = SharedDampingForecast(model, calibrator, verify_binding=False).to(dev).eval()
        loaded[q] = (model, args, bundle, cfg)
        ckpt_identities[q] = {
            'path': str(path),
            'sha256': sha,
            'split_hash': bundle.get('split_hash'),
            'cal_ref': str(cal_path) if cal_path else None,
            'cal_key': cal_key if cal_path else None,
            'cal_alpha': float(cal_alpha) if cal_path else None,
        }
        ident_rows.append({
            '队列': q,
            '模型名称': str(getattr(args, 'name', '') or f'正式概率_{q}'),
            '训练模式': args.mode,
            '条件分组': str(getattr(args, 'condition_group', '')),
            '权重路径': str(path),
            '权重SHA256': sha,
            'cov_rank': cov_rank,
            'LCR': getattr(args, 'use_lcr', False),
            'lambda_pls': getattr(args, 'lambda_pls', 0.0),
            '校准参考': str(cal_path) if cal_path else '',
            '校准键': cal_key if cal_path else '',
            'cal_alpha': float(cal_alpha) if cal_path else float('nan'),
            '采样数S': eff_samples,
            '采样种子': eff_seed,
            'split_hash': bundle.get('split_hash'),
            '无数据增强': True,
        })
    pd.DataFrame(ident_rows).to_csv(tables_dir / '模型与协议身份.csv', index=False, encoding='utf-8-sig')

    include_pls = include_pls or any(getattr(args, 'use_lcr', False) or getattr(args, 'lambda_pls', 0.0) > 0
                                     for _, args, _, _ in loaded.values())
    all_reports = {}
    for sp in splits:
        sp_label = split_label(sp)
        sp_results = {}
        for q, (model, args, bundle, _) in loaded.items():
            loader, _, actual_hash = _build_cohort_loader_for_ckpt(args, bundle, sp, data_root=data_root)
            ckpt_identities[q]['split_hash'] = actual_hash
            q_tag = f'{q}_{sp_label}' if len(splits) > 1 or sp != 'test' else q
            res = evaluate_cohort_arrays(
                model, loader, dev, args,
                num_samples=eff_samples, sample_seed=eff_seed, save_arrays=save_arrays,
                include_pls=include_pls,
            )
            sp_results[q] = res
            _write_cohort_tables(tables_dir, q_tag, res)
            if inter_dir is not None and res['raw_arrays'] is not None:
                np.savez_compressed(inter_dir / f'预测与采样数组_{q_tag}.npz', **res['raw_arrays'])

            cmp_path = compare_ckpts.get(q)
            if cmp_path:
                cmp_model, cmp_args, cmp_bundle, _ = _load_prob_checkpoint(cmp_path, dev)
                if cmp_bundle.get('split_hash') and cmp_bundle['split_hash'] != actual_hash:
                    raise ValueError(f'{q} 对照权重划分哈希与主模型不一致')
                if cmp_bundle.get('stats') != bundle.get('stats'):
                    cmp_loader, _, cmp_hash = _build_cohort_loader_for_ckpt(
                        cmp_args, cmp_bundle, sp, data_root=data_root
                    )
                    if cmp_hash != actual_hash:
                        raise ValueError(f'{q} 对照评估划分哈希 {cmp_hash} 与主模型 {actual_hash} 不一致')
                else:
                    cmp_loader = loader
                cmp_res = evaluate_cohort_arrays(
                    cmp_model, cmp_loader, dev, cmp_args,
                    num_samples=eff_samples, sample_seed=eff_seed, save_arrays=False,
                    include_pls=include_pls,
                )
                primary_label = str(getattr(args, 'name', '') or 'primary')
                cmp_label = str(getattr(cmp_args, 'name', '') or 'baseline')
                _write_paired_comparison(tables_dir, q_tag, res, cmp_res, primary_label, cmp_label)

        if 'HC' in sp_results and 'MDD' in sp_results:
            _write_cohort_compare_table(tables_dir, sp_results['HC'], sp_results['MDD'], sp_label if sp != 'test' else '')
        if sp == 'test' or len(splits) == 1:
            _make_figures(sp_results, figures_dir)

        all_reports[sp] = {
            q: {
                'n_subjects': r['n_subjects'],
                'n_anchors': r['n_anchors'],
                'temporal_kernel': r['temporal_kernel'],
                'rho_z_mean': r['rho_z_mean'],
                'rho_u_mean': r['rho_u_mean'],
                'freq_z_mean_hz': r['freq_z_mean_hz'],
                'freq_u_mean_hz': r.get('freq_u_mean_hz'),
                'signal_summary': r['signal_summary'],
                'network_summary': r['network_summary'],
                'prob_summary': r['prob_summary'],
                'cov_summary_stage': r['cov_summary']['stage_summary'],
            }
            for q, r in sp_results.items()
        }

    summary_payload = {
        'protocol': {
            'training_paradigm': 'two_stage',
            'cov_rank': cov_rank,
            'num_samples': eff_samples,
            'sample_seed': eff_seed,
            'include_pls': include_pls,
            'checkpoints': ckpt_identities,
            'splits': list(splits),
            'queues': list(cohort_ckpts.keys()),
        },
        'results': all_reports,
    }
    (docs_dir / '指标汇总.json').write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    _write_markdown_report(docs_dir / '概率评估说明.md', summary_payload)
    return summary_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', default='')
    parser.add_argument('--mdd_ckpt', default='')
    parser.add_argument('--compare_hc_ckpt', default='')
    parser.add_argument('--compare_mdd_ckpt', default='')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--splits', default='test')
    parser.add_argument('--num_samples', type=int, default=None)
    parser.add_argument('--sample_seed', type=int, default=None)
    parser.add_argument('--data_root', default='')
    parser.add_argument('--device', default='')
    parser.add_argument('--save_arrays', action='store_true')
    parser.add_argument('--include_pls', action='store_true', help='对 V8 等基线也计算拟合和留出 lag 的 PLS')
    parser.add_argument('--hc_cal_ref', default='', help='HC 权重绑定的 A-E3-Cal 固定训练参考 JSON')
    parser.add_argument('--mdd_cal_ref', default='', help='MDD 权重绑定的 A-E3-Cal 固定训练参考 JSON')
    parser.add_argument('--hc_cal_key', default='HC-train', help='HC 参考向量键')
    parser.add_argument('--mdd_cal_key', default='MDD-train', help='MDD 参考向量键')
    parser.add_argument('--cal_alpha', type=float, default=0.0, help='remove_mean_neg 校准强度 alpha (0.0=完全去除训练负均值)')
    ns = parser.parse_args()

    splits = tuple(s.strip() for s in ns.splits.split(',') if s.strip())
    cfg = load_model_config()
    hc_ckpt = ns.hc_ckpt or (None if ns.mdd_ckpt else str(registered_weight_path(cfg, 'pretrain')))
    mdd_ckpt = ns.mdd_ckpt or (None if ns.hc_ckpt else str(registered_weight_path(cfg, 'finetune')))
    res = evaluate_two_stage_probabilistic(
        hc_ckpt=hc_ckpt,
        mdd_ckpt=mdd_ckpt,
        out_dir=ns.out_dir,
        splits=splits,
        compare_hc_ckpt=ns.compare_hc_ckpt or None,
        compare_mdd_ckpt=ns.compare_mdd_ckpt or None,
        num_samples=ns.num_samples,
        sample_seed=ns.sample_seed,
        device=ns.device or None,
        save_arrays=ns.save_arrays,
        data_root=ns.data_root or None,
        include_pls=ns.include_pls,
        hc_cal_ref=ns.hc_cal_ref or None,
        mdd_cal_ref=ns.mdd_cal_ref or None,
        hc_cal_key=ns.hc_cal_key,
        mdd_cal_key=ns.mdd_cal_key,
        cal_alpha=ns.cal_alpha,
    )
    print(json.dumps(res['protocol'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
