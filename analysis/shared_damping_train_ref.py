# coding=utf-8
"""Fixed training-reference shared damping calibration (`remove_mean_neg`).

Computes exact training-set reference vectors mu_m^- = min(E_train[Delta a_{z,m}], 0):
  - HC-train under HC weight  (official unified reference for HC-normative analysis!)
  - MDD-train under MDD weight (for MDD own-weight inference check!)
No new training; no refitting on val or test. Evaluates on val splits ONLY:
  1. HC weight  x HC-val   (using HC-train ref, plus cross-check with MDD-train ref)
  2. HC weight  x MDD-val  (using HC-train ref — exact HC-normative deployment path!)
  3. MDD weight x MDD-val  (using MDD-train ref, plus cross-check with HC-train ref)
Compares orig (alpha=1.0) vs remove_mean_neg alpha in {0.0, 0.25, 0.5}.
Saves fixed training-reference calibration JSON, CSV tables, and a 6-panel Chinese PDF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-ae3cal-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from analysis.temporal_coupling_utils import (
    VIEW_DEMO,
    VIEW_FULL,
    mapped_cond,
    residual_acf1_error,
    sample_psd_fc_metrics,
    temporal_vs_metric,
)
from analysis.shared_damping_val_scan import (
    DIAG_LAGS,
    FIT_LAGS,
    HELD_OUT_LAGS,
    _batch_param,
    _cov_from_aux,
    _effective_temporal_sample_size,
    _pcc_1d_torch,
    _split_half_idiff,
    _subj_mean_dict,
)
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from main import build_data_loader, forecast_batch, split_hash
from model import resolve_checkpoint_data_paths
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from models.temporal_calibration import lag_kernel
from train.forecast_metrics import sample_long_horizon_metrics
from train.losses import _get_triu_indices, _valid_horizon_mask, correlation_matrix
from train.paired_horizon import paired_horizon_log_scores
from utils.condition_schema import ConditionStats, schema_for

CAL_ALPHAS = (1.0, 0.5, 0.25, 0.0)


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


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _build_split_loader(args, bundle: dict, split: str, data_root: str):
    resolve_checkpoint_data_paths(args, data_root=data_root)
    base_stats = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    owner = build_data_loader(args, base_stats=base_stats, inherit_all=True)
    actual_hash = split_hash(owner, args)
    if bundle.get('split_hash') and bundle['split_hash'] != actual_hash:
        raise ValueError(f'split_hash mismatch: {actual_hash} vs {bundle["split_hash"]}')
    if split == 'train':
        return owner.get_train(), owner, actual_hash
    if split == 'val':
        return owner.get_val(), owner, actual_hash
    raise ValueError(f'Task A 仅允许 train/val，拒绝 {split}')


@torch.no_grad()
def compute_train_reference(
    model,
    loader,
    device: torch.device,
    label: str,
) -> dict:
    """Compute exact training-set mean(delta_a_z) and mu_m^- = min(mean, 0)."""
    max_rho = float(model.cov_head.max_rho)
    a_z = model.cov_head.rho_z_logits.detach().float().to(device)  # [R]
    r_dim = int(a_z.shape[0])
    sum_d = torch.zeros(r_dim, dtype=torch.float64, device=device)
    sum_d2 = torch.zeros(r_dim, dtype=torch.float64, device=device)
    neg_cnt = 0
    total_cnt = 0
    n_anchors = 0
    for batch in tqdm(loader, desc=f'TrainRef[{label}]', leave=False):
        x, _, _, _, cond = forecast_batch(batch, device)
        _, aux = model(x, condition=cond, num_samples=0)
        rz = _batch_param(aux['rho_z'].float(), x.shape[0])
        rz_logit = torch.logit((rz / max_rho).clamp(1e-5, 1.0 - 1e-5))
        d = (rz_logit - a_z.unsqueeze(0)).double()
        sum_d += d.sum(0)
        sum_d2 += d.square().sum(0)
        neg_cnt += int((d < 0).sum().item())
        total_cnt += int(d.numel())
        n_anchors += int(x.shape[0])
    mean_d = (sum_d / max(n_anchors, 1)).cpu()
    var_d = ((sum_d2 / max(n_anchors, 1)) - mean_d.to(device).square()).clamp_min(0.0).cpu()
    mean_neg = torch.clamp_max(mean_d, 0.0)
    return {
        'label': label,
        'n_anchors': int(n_anchors),
        'max_rho': max_rho,
        'base_rho_z_logits': [float(v) for v in a_z.cpu().tolist()],
        'base_rho_z_mean': float((max_rho * torch.sigmoid(a_z)).mean().item()),
        'delta_a_mean': [float(v) for v in mean_d.tolist()],
        'delta_a_std': [float(v) for v in var_d.sqrt().tolist()],
        'mu_neg': [float(v) for v in mean_neg.tolist()],
        'delta_a_mean_overall': float(mean_d.mean().item()),
        'delta_a_std_overall': float(var_d.sqrt().mean().item()),
        'neg_fraction': float(neg_cnt / max(total_cnt, 1)),
    }


@torch.no_grad()
def eval_val_with_refs(
    scenario: str,
    model,
    loader,
    refs: dict[str, list[float]],
    device: torch.device,
    *,
    num_samples: int,
    sample_seed: int,
    cond_fn=None,
) -> tuple[list[dict], list[dict]]:
    """Evaluate orig (alpha=1.0) and remove_mean_neg alpha in {0.5, 0.25, 0.0} for each fixed ref."""
    max_rho = float(model.cov_head.max_rho)
    a_z = model.cov_head.rho_z_logits.detach().float().to(device)
    r_dim = int(a_z.shape[0])

    cfgs = [('orig', 1.0)]
    for rname in refs:
        for alpha in (0.5, 0.25, 0.0):
            cfgs.append((rname, alpha))

    buf = {c: defaultdict(list) for c in cfgs}
    buf_pls = {c: defaultdict(list) for c in cfgs}
    buf_indep = defaultdict(list)
    buf_d = {c: [] for c in cfgs}
    buf_rz = {c: [] for c in cfgs}
    buf_fp_ens = {c: [] for c in cfgs}
    buf_fp_C = {c: [] for c in cfgs}
    subj_ids = []
    true_neff = []

    ref_tensors = {rn: torch.tensor(rv, dtype=torch.float32, device=device) for rn, rv in refs.items()}

    for bi, batch in enumerate(tqdm(loader, desc=f'Eval[{scenario}]', leave=False)):
        x, target, mask, _, cond = forecast_batch(batch, device)
        if cond_fn is not None:
            cond = cond_fn(batch)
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
        fc_true = correlation_matrix(tgt)[:, iu[0], iu[1]]
        fc_true_std = fc_true.std(dim=-1, correction=0)
        complete = _valid_horizon_mask(mask, b, h, device).all(dim=-1)
        true_neff.append(_effective_temporal_sample_size(tgt - mu, max_lag=10).mean(dim=-1).cpu().numpy())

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
        for cfg in cfgs:
            rname, alpha = cfg
            if rname == 'orig':
                new_d = delta_a
            else:
                new_d = delta_a - (1.0 - alpha) * ref_tensors[rname].unsqueeze(0)
            new_rz = max_rho * torch.sigmoid(a_z.unsqueeze(0) + new_d)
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
            )
            acf = residual_acf1_error(mu, tgt, samples)
            sm = sample_psd_fc_metrics(samples, tgt, mask)
            lh = sample_long_horizon_metrics(samples, tgt, mask, history[..., -32:])
            tvs = temporal_vs_metric(samples, tgt, mask)
            fc_s = correlation_matrix(samples.reshape(b * num_samples, f, h))[:, iu[0], iu[1]].reshape(b, num_samples, -1)
            fc_mean = fc_s.mean(dim=1)
            pcc_efc = _pcc_1d_torch(fc_mean, fc_true).masked_fill(~complete, float('nan'))
            fc_disp = fc_s.std(dim=1, correction=1).mean(dim=-1).masked_fill(~complete, float('nan'))
            fc_er = (fc_mean.std(dim=-1, correction=0) / fc_true_std.clamp_min(1e-8)).masked_fill(~complete, float('nan'))
            s_neff = _effective_temporal_sample_size(samples - mu.unsqueeze(1), max_lag=10).mean(dim=(1, 2))

            buf[cfg]['residual_acf1_error'].append(acf['residual_acf1_error'].cpu().numpy())
            buf[cfg]['residual_acf1_sample'].append(acf['residual_acf1_sample'].cpu().numpy())
            buf[cfg]['sample_psd_shape_pcc_h1_32'].append(sm['sample_psd_shape_pcc_h1_32'].cpu().numpy())
            buf[cfg]['sample_psd_shape_pcc_h17_32'].append(sm['sample_psd_shape_pcc_h17_32'].cpu().numpy())
            buf[cfg]['sample_band_slow4_error'].append(lh['sample_band_slow4_error'].cpu().numpy())
            buf[cfg]['sample_band_slow5_error'].append(lh['sample_band_slow5_error'].cpu().numpy())
            buf[cfg]['sample_fc64_pcc'].append(lh['sample_fc64_pcc'].cpu().numpy())
            buf[cfg]['sample_fc32_pcc'].append(sm['sample_fc32_pcc'].cpu().numpy())
            buf[cfg]['sample_dfc_pattern_pcc'].append(lh['sample_dfc_pattern_pcc'].cpu().numpy())
            buf[cfg]['pcc_mean_fc32'].append(pcc_efc.cpu().numpy())
            buf[cfg]['fc32_sample_dispersion'].append(fc_disp.cpu().numpy())
            buf[cfg]['fc32_mean_edge_std_ratio'].append(fc_er.cpu().numpy())
            buf[cfg]['n_eff_time'].append(s_neff.cpu().numpy())
            buf[cfg]['temporal_vs'].append(tvs.cpu().numpy())
            buf_fp_ens[cfg].append(fc_mean.cpu().numpy().astype(np.float32))
            k1 = lag_kernel(new_rz, cov_base['omega_z'], 1)
            C = torch.einsum('bhfr,br,bhgr->bfg', L[:, :-1], k1, L[:, 1:]) / max(1, h - 1)
            buf_fp_C[cfg].append(C[:, iu[0], iu[1]].cpu().numpy().astype(np.float32))

    subj_arr = np.asarray(subj_ids, dtype=str)
    true_neff_val = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.concatenate(true_neff)).values())))
    indep_lag = {lag: np.concatenate(buf_indep[lag]) for lag in DIAG_LAGS}
    orig_d = np.concatenate(buf_d[('orig', 1.0)], axis=0)
    orig_var = np.var(orig_d, axis=0, ddof=1)

    rows, lrows = [], []
    for cfg in cfgs:
        rname, alpha = cfg
        nd = np.concatenate(buf_d[cfg], axis=0)
        nrz = np.concatenate(buf_rz[cfg], axis=0)
        v_ret = float(np.mean(np.var(nd, axis=0, ddof=1) / np.maximum(orig_var, 1e-12)))
        c_ret = float(np.mean([np.corrcoef(orig_d[:, m], nd[:, m])[0, 1] for m in range(r_dim)]))
        _, rz_cube = anchor_cube(subj_arr, nrz.astype(np.float64))
        icc_vals = icc_absolute(rz_cube)
        icc_med = float(np.nanmedian(icc_vals)) if np.isfinite(icc_vals).any() else 0.0
        id_ens, _ = _split_half_idiff(subj_arr, np.concatenate(buf_fp_ens[cfg], axis=0))
        id_C, _ = _split_half_idiff(subj_arr, np.concatenate(buf_fp_C[cfg], axis=0))
        id_rz, _ = _split_half_idiff(subj_arr, nrz)
        row = {
            '场景': scenario, '参考来源': rname, 'alpha': alpha,
            'rho_z均值': float(nrz.mean()), 'd_a均值': float(nd.mean()),
            'd_a方差保留比': v_ret, 'd_a相关保留': c_ret,
            'rho_z_ICC中位': icc_med,
            'I_diff_rho_z': id_rz, 'I_diff_EnsFC32': id_ens, 'I_diff_C_hh1': id_C,
            '真实N_eff': true_neff_val,
        }
        for k, chunks in buf[cfg].items():
            row[k] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.concatenate(chunks)).values())))
        pls_a = {lag: np.concatenate(buf_pls[cfg][lag]) for lag in DIAG_LAGS}
        g_a = {lag: indep_lag[lag] - pls_a[lag] for lag in DIAG_LAGS}
        row['PLS_fit'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([pls_a[l] for l in FIT_LAGS], 1), 1)).values())))
        row['PLS_heldout'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([pls_a[l] for l in HELD_OUT_LAGS], 1), 1)).values())))
        row['G_fit'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([g_a[l] for l in FIT_LAGS], 1), 1)).values())))
        row['G_heldout'] = float(np.nanmean(list(_subj_mean_dict(subj_arr, np.nanmean(np.stack([g_a[l] for l in HELD_OUT_LAGS], 1), 1)).values())))
        for lag in DIAG_LAGS:
            gk = float(np.nanmean(list(_subj_mean_dict(subj_arr, g_a[lag]).values())))
            row[f'G_{lag}'] = gk
            lrows.append({'场景': scenario, '参考来源': rname, 'alpha': alpha, '滞后d': lag, 'G_k': gk})
        rows.append(row)
    return rows, lrows


def _make_figure(out_pdf: Path, df: pd.DataFrame) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.10, wspace=0.28, hspace=0.35)
    fig.suptitle('A-E3-Cal 固定训练参考验证集校准对比（orig / alpha=0, 0.25, 0.5）', fontsize=13.5, fontweight='bold')

    sc_colors = {
        'HC权重_HCval(HC-train参考)': '#1f77b4',
        'HC权重_MDDval(HC-train参考)': '#17becf',
        'MDD权重_MDDval(MDD-train参考)': '#d62728',
        'HC权重_HCval(MDD-train交叉)': '#ff7f0e',
        'MDD权重_MDDval(HC-train交叉)': '#9467bd',
    }
    # Build scenario+ref key
    df = df.copy()
    df['曲线'] = df.apply(lambda r: f'{r["场景"]}({r["参考来源"]})' if r['参考来源'] != 'orig' else f'{r["场景"]}(orig)', axis=1)
    plot_items = [
        ('HC权重_HCval', 'HC-train', 'HC权重×HCval (HC-train)', '#1f77b4', '-'),
        ('HC权重_HCval', 'MDD-train', 'HC权重×HCval (MDD-train交叉)', '#ff7f0e', '--'),
        ('HC权重_MDDval', 'HC-train', 'HC权重×MDDval (HC-train)', '#17becf', '-'),
        ('MDD权重_MDDval', 'MDD-train', 'MDD权重×MDDval (MDD-train)', '#d62728', '-'),
        ('MDD权重_MDDval', 'HC-train', 'MDD权重×MDDval (HC-train交叉)', '#9467bd', '--'),
    ]
    panels = [
        (0, 0, 'residual_acf1_error', '残差 ACF1 误差 (越低越好)', '(A) 时间结构: ACF1 误差'),
        (0, 1, 'sample_psd_shape_pcc_h17_32', '远期 H17-32 PSD PCC', '(B) 时间结构: 远期采样 PSD'),
        (0, 2, 'sample_band_slow5_error', 'Slow-5 误差 (越低越好)', '(C) 频带误差: Slow-5'),
        (1, 0, 'pcc_mean_fc32', 'PCC(E[FC32], FC_true)', '(D) 空间结构: PCC(E[FC32])'),
        (1, 1, 'I_diff_rho_z', 'I_diff (rho_z 指纹)', '(E) 共享振子指纹 I_diff(rho_z)'),
        (1, 2, 'rho_z_ICC中位', 'rho_z ICC(2,1) 中位数', '(F) 共享阻尼信度 ICC'),
    ]
    for ri, ci, col, yl, title in panels:
        ax = axes[ri, ci]
        for sc, ref_k, lbl, color, ls in plot_items:
            sub = df[(df['场景'] == sc) & (df['参考来源'].isin([ref_k, 'orig']))].sort_values('alpha')
            if sub.empty:
                continue
            ax.plot(sub['alpha'], sub[col], color=color, linestyle=ls, marker='o', markersize=4, linewidth=1.6,
                    label=lbl if (ri == 0 and ci == 0) else None)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel('alpha（1.0=原 E3，0.0=全去训练均值负偏移）')
        ax.set_ylabel(yl)
        ax.set_xticks([0.0, 0.25, 0.5, 1.0])
        ax.grid(alpha=0.25)
        if ri == 0 and ci == 0:
            ax.legend(fontsize=6.8, loc='upper left', frameon=True)
    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hc_ckpt', '--e3_hc_ckpt', dest='hc_ckpt',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', '--e3_mdd_ckpt', dest='mdd_ckpt',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/A-E3-Cal_固定训练参考校准'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    # Load both models
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    mdd_model, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, device)

    # 1. Exact training-set references
    hc_tr_loader, _, hc_hash = _build_split_loader(hc_args, hc_bundle, 'train', args.data_root)
    mdd_tr_loader, _, mdd_hash = _build_split_loader(mdd_args, mdd_bundle, 'train', args.data_root)
    hc_ref = compute_train_reference(hc_model, hc_tr_loader, device, 'HC-train(HC权重)')
    mdd_ref = compute_train_reference(mdd_model, mdd_tr_loader, device, 'MDD-train(MDD权重)')
    print(f'[HC-train ref] mean={hc_ref["delta_a_mean_overall"]:.4f}, neg_frac={hc_ref["neg_fraction"]:.4f}', flush=True)
    print(f'[MDD-train ref] mean={mdd_ref["delta_a_mean_overall"]:.4f}, neg_frac={mdd_ref["neg_fraction"]:.4f}', flush=True)

    # Compare train-ref vs prior val-ref if available
    prev_val_json = Path('results/Astra消融_E3_局域复振子/共享阻尼条件偏移验证集扫描/说明/扫描协议与偏移统计.json')
    train_vs_val = {}
    if prev_val_json.is_file():
        pv = json.loads(prev_val_json.read_text())['队列统计']
        for item, ref_d in zip(pv, (hc_ref, mdd_ref)):
            diff = np.abs(np.array(item['delta_a_mean']) - np.array(ref_d['delta_a_mean']))
            train_vs_val[item['cohort']] = {
                'val_mean_overall': item['delta_a_mean_overall'],
                'train_mean_overall': ref_d['delta_a_mean_overall'],
                'max_mode_abs_diff': float(diff.max()),
                'mean_mode_abs_diff': float(diff.mean()),
            }

    # 2. Evaluate applicability on val splits ONLY
    hc_val_loader, hc_owner, _ = _build_split_loader(hc_args, hc_bundle, 'val', args.data_root)
    mdd_val_loader, mdd_owner, _ = _build_split_loader(mdd_args, mdd_bundle, 'val', args.data_root)
    # Build MDD-val under HC weight (uses HC weight + hc3 VIEW_DEMO mapped condition + MDD val split!)
    mdd_val_hcw_loader, mdd_val_hcw_owner, _ = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'val', args.data_root)

    all_rows, all_lags = [], []
    for sc, mdl, ldr, rmap, cfn in (
        ('HC权重_HCval', hc_model, hc_val_loader, {'HC-train': hc_ref['mu_neg'], 'MDD-train': mdd_ref['mu_neg']},
         lambda b: mapped_cond(b, hc_owner, hc_args, hc_bundle, VIEW_DEMO, device)),
        ('HC权重_MDDval', hc_model, mdd_val_hcw_loader, {'HC-train': hc_ref['mu_neg']},
         lambda b: mapped_cond(b, mdd_val_hcw_owner, hc_args, hc_bundle, VIEW_DEMO, device)),
        ('MDD权重_MDDval', mdd_model, mdd_val_loader, {'MDD-train': mdd_ref['mu_neg'], 'HC-train': hc_ref['mu_neg']},
         lambda b: mapped_cond(b, mdd_owner, mdd_args, mdd_bundle, VIEW_FULL, device)),
    ):
        rs, lrs = eval_val_with_refs(
            sc, mdl, ldr, rmap, device, num_samples=args.num_samples, sample_seed=args.sample_seed, cond_fn=cfn
        )
        all_rows.extend(rs)
        all_lags.extend(lrs)

    df = pd.DataFrame(all_rows)
    ldf = pd.DataFrame(all_lags)
    df.to_csv(tables / '固定训练参考验证集评估.csv', index=False, encoding='utf-8-sig')
    ldf.to_csv(tables / '固定训练参考逐lag增益.csv', index=False, encoding='utf-8-sig')

    # Save reference JSON (fixed training-reference shared damping calibration artifact)
    cal_payload = {
        '版本名': 'local_osc_calibrated',
        '历史代号': 'A-E3-Cal',
        '方法': 'remove_mean_neg: logit(rho_z/rho_max) = logit(rho_z_orig/rho_max) - (1 - alpha) * mu_train^-',
        '推荐alpha': 0.0,
        '备选alpha': 0.25,
        '常模分析统一参考': 'HC-train',
        '权重身份': {
            'HC': {'path': args.hc_ckpt, 'sha256': _sha256(args.hc_ckpt), 'split_hash': hc_hash},
            'MDD': {'path': args.mdd_ckpt, 'sha256': _sha256(args.mdd_ckpt), 'split_hash': mdd_hash},
        },
        '参考向量': {
            'HC-train': hc_ref,
            'MDD-train': mdd_ref,
        },
        '训练参考与验证均值差异': train_vs_val,
        '适用范围说明': 'HC 权重及统一 HC 常模分析始终使用 HC-train 参考；MDD 自身权重使用 MDD-train 参考（不可混用，因两阶段偏移均值分别为 -1.14 与 -0.84）。',
    }
    (notes / '共享阻尼校准参考.json').write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    _make_figure(figs / '图1_共享阻尼固定训练参考验证集评估.pdf', df)
    print(f'Shared damping train-reference calibration complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
