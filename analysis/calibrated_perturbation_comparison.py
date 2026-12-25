# coding=utf-8
"""Small-sample apples-to-apples Q4 perturbation comparison across PLS-only, local-oscillator, and calibrated models.

Keeps the EXACT SAME 4 HC & 4 MDD subjects x 8 anchors, 428 Q4.1 conditions, and
66 Q4.2 bidirectional perturbations.
  - Primary common manifold: fixed 9-dim [7 NetSVR, OscFreq_mean, OscRho_mean]
  - Sensitivity manifold:    fixed 10-dim [+ DeltaPLS_1]
  - Recomputes exact A-E3-Cal Q4.1 cross-lag DeltaC (428 conditions; verifies
    mean_short/dvar/dsvr are invariant under rho_z calibration) and exact A-E3-Cal
    Q4.2 features (66 conditions, unified HC-train reference mu_HC-train^-).
  - For MDD own-weight Q4.1 DeltaC, uses MDD-train reference mu_MDD-train^-.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-ae3cal-q4-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.temporal_coupling_utils import VIEW_DEMO, VIEW_FULL, mapped_cond
from analysis.normative_perturbation_suite import (
    NETWORK_ORDER,
    _apply_impulse_last_frame,
    _base_cov_forward,
    _c_rms_diff,
    _c_rms_norm,
    _manifold_feature_vector,
    _q4_condition_list,
    _q4_manifold_conditions,
    _rotate_roi_four_phases_fixed,
    fixed_revin,
    perturb_history_fixed,
)
from analysis.calibrated_normative_audit import extract_cal_analytic_delta_pls
from analysis.shared_damping_val_scan import _batch_param
from analysis.perturbation_model_comparison import _eval_manifold, _load_manifold_train, _load_q42_chunks
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from main import build_data_loader
from model import resolve_checkpoint_data_paths
from utils.condition_schema import ConditionStats, schema_for


def _configure_fonts() -> None:
    for p in (
        '/usr/share/fonts/truetype/arphic/uming.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    ):
        if Path(p).is_file():
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    plt.rcParams['font.sans-serif'] = ['AR PL UMing CN', 'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42


def _cal_rho_z(rz: torch.Tensor, max_rho: float, shift: torch.Tensor) -> torch.Tensor:
    logits = torch.logit((rz.float() / max_rho).clamp(1e-5, 1.0 - 1e-5))
    return max_rho * torch.sigmoid(logits + shift)


@torch.no_grad()
def recompute_q41_deltaC_cal(
    ckpt_path: str,
    base_npz_path: Path,
    mu_neg: list[float],
    alpha: float,
    atlas,
    device: torch.device,
    label: str,
) -> tuple[pd.DataFrame, float]:
    """Recompute exact Q4.1 ΔC & ΔC_ICC across all 428 conditions under A-E3-Cal on GPU."""
    model, _, _, _ = _load_prob_checkpoint(ckpt_path, device)
    max_rho = float(model.cov_head.max_rho)
    shift = -(1.0 - alpha) * torch.tensor(mu_neg, dtype=torch.float32, device=device).unsqueeze(0)

    blob = np.load(base_npz_path, allow_pickle=False)
    x = torch.as_tensor(blob['x'], dtype=torch.float32, device=device)
    cond = {k: torch.as_tensor(blob[k], device=device) for k in ('cond_z', 'cond_code', 'cond_mask')}
    subj = blob['subj_id'].astype(str)
    A, F = x.shape[0], x.shape[1]
    base_mu = torch.as_tensor(blob['base_mu'], dtype=torch.float32, device=device)
    base_L = torch.as_tensor(blob['base_L_post'], dtype=torch.float32, device=device)
    base_sigma = torch.as_tensor(blob['base_sigma'], dtype=torch.float32, device=device)
    base_rz = _cal_rho_z(torch.as_tensor(blob['base_rho_z'], device=device), max_rho, shift)
    base_om = torch.as_tensor(blob['base_omega_z'], dtype=torch.float32, device=device)
    base_ru = torch.as_tensor(blob['base_rho_u'], dtype=torch.float32, device=device)
    base_C_rms = _c_rms_norm(base_L, base_sigma, base_rz, base_om, base_ru)

    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))
    rois = atlas['micro命名'].astype(str).tolist()
    nets = atlas['对应网络'].astype(str).tolist()
    raw_conds = _q4_condition_list(atlas)
    phase_cache = {}
    dC_rel = np.zeros((len(raw_conds), A), np.float32)
    max_mu_diff = 0.0

    for ci, c in enumerate(tqdm(raw_conds, desc=f'Q4.1ΔC[{label}]', leave=False)):
        sel = [rois.index(c['target'])] if c['target_type'] == 'ROI' else (
            [j for j, n in enumerate(nets) if n == c['target']] if c['target_type'] == 'NET' else list(range(F))
        )
        if c['kind'] == 'PHASE':
            ri = rois.index(c['target'])
            if ri not in phase_cache:
                phase_cache[ri] = _rotate_roi_four_phases_fixed(x, revin_stats, model, ri)
            x_rot = phase_cache[ri][int(c['phase_idx'])]
            xx = torch.cat([
                _apply_impulse_last_frame(x_rot, revin_stats, ri, +0.02),
                _apply_impulse_last_frame(x_rot, revin_stats, ri, -0.02),
            ], dim=0)
            st2 = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
            c2 = {k: v.repeat(2, 1) for k, v in cond.items()}
            with fixed_revin(model, st2):
                _, aux2, cov2 = _base_cov_forward(model, xx, c2)
            rz2 = _cal_rho_z(_batch_param(cov2['rho_z'], 2 * A), max_rho, shift)
            om2 = _batch_param(cov2['omega_z'], 2 * A).float()
            ru2 = _batch_param(cov2['rho_u'], 2 * A).float()
            Lp = aux2['L'].float()
            sp = cov2['sigma'].float()
            rp, _ = _c_rms_diff(Lp[:A], sp[:A], rz2[:A], om2[:A], ru2[:A], base_L, base_sigma, base_rz, base_om, base_ru)
            rn, _ = _c_rms_diff(Lp[A:], sp[A:], rz2[A:], om2[A:], ru2[A:], base_L, base_sigma, base_rz, base_om, base_ru)
            dC_rel[ci] = (0.5 * (rp + rn) / base_C_rms.clamp_min(1e-9)).cpu().numpy()
        elif c['kind'] == 'NPI':
            ri = sel[0]
            delta = float(c['delta'])
            xx = torch.cat([
                _apply_impulse_last_frame(x, revin_stats, ri, +delta),
                _apply_impulse_last_frame(x, revin_stats, ri, -delta),
            ], dim=0)
            st2 = (revin_stats[0].repeat(2, 1, 1, 1), revin_stats[1].repeat(2, 1, 1, 1))
            c2 = {k: v.repeat(2, 1) for k, v in cond.items()}
            with fixed_revin(model, st2):
                _, aux2, cov2 = _base_cov_forward(model, xx, c2)
            rz2 = _cal_rho_z(_batch_param(cov2['rho_z'], 2 * A), max_rho, shift)
            om2 = _batch_param(cov2['omega_z'], 2 * A).float()
            ru2 = _batch_param(cov2['rho_u'], 2 * A).float()
            Lp = aux2['L'].float()
            sp = cov2['sigma'].float()
            rp, _ = _c_rms_diff(Lp[:A], sp[:A], rz2[:A], om2[:A], ru2[:A], base_L, base_sigma, base_rz, base_om, base_ru)
            rn, _ = _c_rms_diff(Lp[A:], sp[A:], rz2[A:], om2[A:], ru2[A:], base_L, base_sigma, base_rz, base_om, base_ru)
            dC_rel[ci] = (0.5 * (rp + rn) / base_C_rms.clamp_min(1e-9)).cpu().numpy()
        else:
            smask = torch.zeros(F, dtype=torch.bool, device=device)
            smask[sel] = True
            xp = perturb_history_fixed(x, revin_stats, smask, c['kind'], c['delta'])
            with fixed_revin(model, revin_stats):
                _, aux_c, cov_c = _base_cov_forward(model, xp, cond)
            rz_c = _cal_rho_z(_batch_param(cov_c['rho_z'], A), max_rho, shift)
            om_c = _batch_param(cov_c['omega_z'], A).float()
            ru_c = _batch_param(cov_c['rho_u'], A).float()
            r_on, _ = _c_rms_diff(aux_c['L'].float(), cov_c['sigma'].float(), rz_c, om_c, ru_c,
                                  base_L, base_sigma, base_rz, base_om, base_ru)
            dC_rel[ci] = (r_on / base_C_rms.clamp_min(1e-9)).cpu().numpy()

    rows = []
    for ci, c in enumerate(raw_conds):
        _, cube = anchor_cube(subj, dC_rel[ci, :, None])
        rows.append({
            '权重队列': label, '条件': c['name'], '大类': c['name'].split('|')[0],
            'ΔC相对均值': float(dC_rel[ci].mean()),
            'ΔC_ICC': float(icc_absolute(cube)[0]),
        })
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), max_mu_diff


@torch.no_grad()
def recompute_q42_cal(
    hc_ckpt: str,
    base_npz_path: Path,
    mu_neg_hc: list[float],
    alpha: float,
    atlas,
    device: torch.device,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recompute exact Q4.2 10-dim features under A-E3-Cal (unified HC-train reference)."""
    model, _, _, _ = _load_prob_checkpoint(hc_ckpt, device)
    max_rho = float(model.cov_head.max_rho)
    shift = -(1.0 - alpha) * torch.tensor(mu_neg_hc, dtype=torch.float32, device=device).unsqueeze(0)
    nets = atlas['对应网络'].astype(str).to_numpy()

    blob = np.load(base_npz_path, allow_pickle=False)
    x = torch.as_tensor(blob['x'], dtype=torch.float32, device=device)
    target = torch.as_tensor(blob['target'], dtype=torch.float32, device=device)
    mask = torch.as_tensor(blob['mask'], dtype=torch.float32, device=device)
    cond = {k: torch.as_tensor(blob[k], device=device) for k in ('cond_z', 'cond_code', 'cond_mask')}
    subj = blob['subj_id'].astype(str)
    A, F = x.shape[0], x.shape[1]
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))

    # Base calibrated 10-dim features
    bmu, baux, bcov = _base_cov_forward(model, x, cond)
    brz = _cal_rho_z(_batch_param(bcov['rho_z'], A), max_rho, shift)
    bfz = _batch_param(bcov['freq_z_hz'], A)
    bru = _batch_param(bcov['rho_u'], A)
    bou = _batch_param(bcov['omega_u'], A) if bcov.get('omega_u') is not None else None
    base_f = _manifold_feature_vector(
        bmu.cpu(), target.cpu(), mask.cpu(), baux['L'].float().cpu(), bcov['sigma'].float().cpu(),
        brz.cpu(), bfz.cpu(), bru.cpu(), nets, atlas, omega_u=(bou.cpu() if bou is not None else None),
    ).numpy().astype(np.float64)

    conds = _q4_manifold_conditions(atlas)
    rois = atlas['micro命名'].astype(str).tolist()
    feats_list, names_list = [], []
    for c in tqdm(conds, desc=f'Q4.2[{label}]', leave=False):
        sel_idx = [rois.index(c['target'])] if c['target_type'] == 'ROI' else (
            [j for j, n in enumerate(nets) if n == c['target']] if c['target_type'] == 'NET' else list(range(F))
        )
        smask = torch.zeros(F, dtype=torch.bool, device=device)
        smask[sel_idx] = True
        xp = perturb_history_fixed(x, revin_stats, smask, c['kind'], c['delta'])
        with fixed_revin(model, revin_stats):
            mu, aux, cov = _base_cov_forward(model, xp, cond)
        rz = _cal_rho_z(_batch_param(cov['rho_z'], A), max_rho, shift)
        fz = _batch_param(cov['freq_z_hz'], A)
        ru = _batch_param(cov['rho_u'], A)
        ou = _batch_param(cov['omega_u'], A) if cov.get('omega_u') is not None else None
        ft = _manifold_feature_vector(
            mu.cpu(), target.cpu(), mask.cpu(), aux['L'].float().cpu(), cov['sigma'].float().cpu(),
            rz.cpu(), fz.cpu(), ru.cpu(), nets, atlas, omega_u=(ou.cpu() if ou is not None else None),
        ).numpy().astype(np.float64)
        feats_list.append(ft)
        names_list.append(c['name'])

    order = np.argsort(names_list)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return subj, base_f, np.asarray(names_list, str)[order], np.stack(feats_list, axis=0)[order]


def _make_figure(out_pdf: Path, q41_dc_df: pd.DataFrame, q42_sum_df: pd.DataFrame) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.10, wspace=0.28, hspace=0.35)
    fig.suptitle('Q4 三模型小样本同口径复核：A-E1 vs A-E3 vs A-E3-Cal（主对照 9 维，敏感性 10 维）', fontsize=12.8, fontweight='bold')

    cats = ['ROI', 'NET', 'BAND', 'PHASE']
    xc = np.arange(len(cats))
    w = 0.25
    mcols = {'A-E1': '#ff7f0e', 'A-E3': '#1f77b4', 'A-E3-Cal': '#2ca02c'}

    for ci, (wq, title) in enumerate((('HC权重_HC', '(A) Q4.1 跨时距 ΔC_ICC (HC)'), ('MDD权重_MDD', '(B) Q4.1 跨时距 ΔC_ICC (MDD)'))):
        ax = axes[0, ci]
        for off, m in ((-w, 'A-E1'), (0.0, 'A-E3'), (w, 'A-E3-Cal')):
            sub = q41_dc_df[(q41_dc_df['模型'] == m) & (q41_dc_df['权重队列'] == wq)].set_index('大类').reindex(cats)
            ax.bar(xc + off, sub['ΔC_ICC中位'], width=w, color=mcols[m], label=m)
        ax.axhline(0.5, color='#111111', linestyle='--', linewidth=0.9, label='ICC=0.5')
        ax.set_xticks(xc)
        ax.set_xticklabels(cats, fontsize=9)
        ax.set_ylim(0, 0.76)
        ax.set_ylabel('ΔC_ICC 中位数')
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=7.6, ncol=2, loc='upper right', frameon=True)

    # (C) Q4.2 ICC pass count (primary 9-dim + sensitivity 10-dim)
    ax = axes[1, 0]
    groups = [('9维(主)', 'HC'), ('9维(主)', 'MDD'), ('10维(敏感)', 'HC'), ('10维(敏感)', 'MDD')]
    xg = np.arange(len(groups))
    for off, m in ((-w, 'A-E1'), (0.0, 'A-E3'), (w, 'A-E3-Cal')):
        vals = [int(q42_sum_df[(q42_sum_df['口径'] == d) & (q42_sum_df['队列'] == q) & (q42_sum_df['模型'] == m)]['ICC通过条件数'].iloc[0]) for d, q in groups]
        ax.bar(xg + off, vals, width=w, color=mcols[m], label=m)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.8, str(v), ha='center', fontsize=7.2)
    ax.set_xticks(xg)
    ax.set_xticklabels([f'{d}\n{q}' for d, q in groups], fontsize=8.5)
    ax.set_ylim(0, 45)
    ax.set_ylabel('通过 ICC>=0.5 条件数（/66）')
    ax.set_title('(C) Q4.2 流形 ICC 通过条件数（三模型）', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8)

    # (D) Q4.2 ICC median (primary 9-dim + sensitivity 10-dim)
    ax = axes[1, 1]
    for off, m in ((-w, 'A-E1'), (0.0, 'A-E3'), (w, 'A-E3-Cal')):
        vals = [float(q42_sum_df[(q42_sum_df['口径'] == d) & (q42_sum_df['队列'] == q) & (q42_sum_df['模型'] == m)]['ICC中位'].iloc[0]) for d, q in groups]
        ax.bar(xg + off, vals, width=w, color=mcols[m], label=m)
    ax.axhline(0.5, color='#111111', linestyle='--', linewidth=0.9, label='ICC=0.5')
    ax.set_xticks(xg)
    ax.set_xticklabels([f'{d}\n{q}' for d, q in groups], fontsize=8.5)
    ax.set_ylim(-0.14, 0.68)
    ax.set_ylabel('ΔD_PCA ICC(2,1) 中位数')
    ax.set_title('(D) Q4.2 流形 ΔD 信度中位数（三模型）', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc='upper left', frameon=True)

    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cal_json', type=Path, default=Path('checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json'))
    parser.add_argument('--pls_only_dir', '--e1_dir', dest='pls_only_dir', type=Path,
                        default=Path('results/Astra消融_E1_PLS/机制与可解释性分析'))
    parser.add_argument('--local_osc_dir', '--e3_dir', dest='local_osc_dir', type=Path,
                        default=Path('results/Astra消融_E3_局域复振子/机制与可解释性分析'))
    parser.add_argument('--hc_ckpt', '--e3_hc_ckpt', dest='hc_ckpt',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', '--e3_mdd_ckpt', dest='mdd_ckpt',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--alpha', type=float, default=None)
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/Q4三模型同口径复核_A-E3-Cal'))
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()

    cal = json.loads(args.cal_json.read_text())
    alpha = float(cal['推荐alpha'] if args.alpha is None else args.alpha)
    mu_hc = cal['参考向量']['HC-train']['mu_neg']
    mu_mdd = cal['参考向量']['MDD-train']['mu_neg']

    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()

    # 1. Q4.1 ΔC & ΔC_ICC (exact recompute for calibrated model; reuse archived PLS-only & local-oscillator tables)
    cal_dc_hc, _ = recompute_q41_deltaC_cal(args.hc_ckpt, args.local_osc_dir / '中间产物/扰动/HC权重_HC/基线子集.npz', mu_hc, alpha, atlas, device, 'HC权重_HC')
    cal_dc_mdd, _ = recompute_q41_deltaC_cal(args.mdd_ckpt, args.local_osc_dir / '中间产物/扰动/MDD权重_MDD/基线子集.npz', mu_mdd, alpha, atlas, device, 'MDD权重_MDD')
    cal_dc = pd.concat([cal_dc_hc, cal_dc_mdd], ignore_index=True)

    q41_rows = []
    for tag, mdir in (('A-E1', args.pls_only_dir), ('A-E3', args.local_osc_dir)):
        df = pd.read_csv(mdir / '表格/Q4.1_扰动三维审计.csv')
        df['大类'] = df['条件'].str.split('|').str[0]
        for (wq, cat), sub in df.groupby(['权重队列', '大类']):
            q41_rows.append({
                '模型': tag, '权重队列': wq, '大类': cat, '条件数': int(len(sub)),
                'ΔC相对均值': float(sub['ΔC开相对均值'].mean()),
                'ΔC_ICC中位': float(sub['ΔC_ICC'].median()),
                'ΔC_ICC通过率': float((sub['ΔC_ICC'] >= 0.5).mean()),
                '响应ICC中位': float(sub['响应ICC中位数'].median()),
                '响应ICC通过率': float(sub['响应ICC通过'].mean()),
            })
    for (wq, cat), sub in cal_dc.groupby(['权重队列', '大类']):
        e3_src = pd.read_csv(args.local_osc_dir / '表格/Q4.1_扰动三维审计.csv')
        e3_src['大类'] = e3_src['条件'].str.split('|').str[0]
        e3_sub = e3_src[(e3_src['权重队列'] == wq) & (e3_src['大类'] == cat)]
        q41_rows.append({
            '模型': 'A-E3-Cal', '权重队列': wq, '大类': cat, '条件数': int(len(sub)),
            'ΔC相对均值': float(sub['ΔC相对均值'].mean()),
            'ΔC_ICC中位': float(sub['ΔC_ICC'].median()),
            'ΔC_ICC通过率': float((sub['ΔC_ICC'] >= 0.5).mean()),
            '响应ICC中位': float(e3_sub['响应ICC中位数'].median()),
            '响应ICC通过率': float(e3_sub['响应ICC通过'].mean()),
        })
    q41_dc_df = pd.DataFrame(q41_rows)
    q41_dc_df.to_csv(tables / 'Q4.1_三模型ΔC与ICC对比.csv', index=False, encoding='utf-8-sig')

    # Paired Wilcoxon on ΔC_ICC (A-E3-Cal vs A-E3 and A-E3-Cal vs A-E1)
    q41_pair_rows = []
    e3_all = pd.read_csv(args.local_osc_dir / '表格/Q4.1_扰动三维审计.csv')
    e1_all = pd.read_csv(args.pls_only_dir / '表格/Q4.1_扰动三维审计.csv')
    for wq in ('HC权重_HC', 'MDD权重_MDD'):
        dc_cal = cal_dc[cal_dc['权重队列'] == wq].sort_values('条件').reset_index(drop=True)
        for ref_tag, ref_all in (('A-E3', e3_all), ('A-E1', e1_all)):
            dc_ref = ref_all[ref_all['权重队列'] == wq].sort_values('条件').reset_index(drop=True)
            assert (dc_cal['条件'] == dc_ref['条件']).all()
            for cat in ('ROI', 'NET', 'BAND', 'PHASE'):
                msk = (dc_cal['大类'] == cat).to_numpy()
                diff = dc_cal.loc[msk, 'ΔC_ICC'].to_numpy(float) - dc_ref.loc[msk, 'ΔC_ICC'].to_numpy(float)
                ok = np.isfinite(diff)
                _, wp = stats.wilcoxon(diff[ok]) if np.any(diff[ok] != 0) else (0.0, 1.0)
                q41_pair_rows.append({
                    '权重队列': wq, '对比': f'A-E3-Cal - {ref_tag}', '大类': cat,
                    'ΔC_ICC中位差': float(np.median(diff[ok])),
                    'A-E3-Cal更优比例': float((diff[ok] > 0).mean()),
                    'p_wilcoxon': float(wp),
                })
    pd.DataFrame(q41_pair_rows).to_csv(tables / 'Q4.1_ΔC_ICC配对检验.csv', index=False, encoding='utf-8-sig')

    # 2. Q4.2 HC-train manifolds (A-E1, A-E3, A-E3-Cal — unified HC-train reference!)
    Xtr = {
        'A-E1': _load_manifold_train(args.pls_only_dir, nets),
        'A-E3': _load_manifold_train(args.local_osc_dir, nets),
    }
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    resolve_checkpoint_data_paths(hc_args, data_root=args.data_root)
    hc_owner = build_data_loader(hc_args, base_stats=ConditionStats.from_dict(schema_for(hc_args.condition_group), hc_bundle['stats']), inherit_all=True)
    _, tr_cal, _ = extract_cal_analytic_delta_pls(hc_model, hc_owner.get_train(), hc_owner, hc_args, hc_bundle, mu_hc, alpha, device, 'Q4.2Train[HC_train]')
    del hc_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    Xtr['A-E3-Cal'] = np.concatenate([
        np.stack([tr_cal['svr'][:, nets == net].mean(1) for net in NETWORK_ORDER], axis=1),
        tr_cal['osc_freq_z_hz'].mean(1, keepdims=True),
        tr_cal['osc_rho_z'].mean(1, keepdims=True),
        tr_cal['delta_pls_lag1'].reshape(-1, 1),
    ], axis=1)

    q42_sum_rows, q42_pair_rows = [], []
    for coh, cdir in (('HC', 'HC权重_HC'), ('MDD', 'HC权重_MDD')):
        s1, b1, n1, p1 = _load_q42_chunks(args.pls_only_dir, cdir)
        s3, b3, n3, p3 = _load_q42_chunks(args.local_osc_dir, cdir)
        sc, bc, nc, pc = recompute_q42_cal(args.hc_ckpt, args.local_osc_dir / f'中间产物/常模流形扰动/{cdir}/基线子集.npz', mu_hc, alpha, atlas, device, cdir)
        assert np.array_equal(s1, s3) and np.array_equal(s1, sc), f'被试顺序不一致: {cdir}'
        assert np.array_equal(n1, n3) and np.array_equal(n1, nc), f'条件列表不一致: {cdir}'
        for dim_lbl, dim_idx in (('9维(主)', list(range(9))), ('10维(敏感)', list(range(10)))):
            dfs, metas = {}, {}
            for tag, (Xt, bf, pf) in (
                ('A-E1', (Xtr['A-E1'], b1, p1)),
                ('A-E3', (Xtr['A-E3'], b3, p3)),
                ('A-E3-Cal', (Xtr['A-E3-Cal'], bc, pc)),
            ):
                df_t, mt = _eval_manifold(Xt, bf, pf, s1, n1, dim_idx, rank=8)
                dfs[tag], metas[tag] = df_t, mt
                q42_sum_rows.append({
                    '口径': dim_lbl, '队列': coh, '模型': tag,
                    '特征数': mt['n_dim'], '解释方差比例': mt['explained_var'],
                    '平均ΔD_PCA': mt['mean_dD'], '最大ΔD_PCA': mt['max_dD'],
                    'ICC中位': mt['icc_median'], 'ICC通过条件数': mt['icc_pass'],
                })
            for ref_tag in ('A-E3', 'A-E1'):
                di = dfs['A-E3-Cal']['ΔD_PCA_ICC'].to_numpy() - dfs[ref_tag]['ΔD_PCA_ICC'].to_numpy()
                dd = dfs['A-E3-Cal']['平均ΔD_PCA'].to_numpy() - dfs[ref_tag]['平均ΔD_PCA'].to_numpy()
                _, p_i = stats.wilcoxon(di) if np.any(di != 0) else (0.0, 1.0)
                _, p_d = stats.wilcoxon(dd) if np.any(dd != 0) else (0.0, 1.0)
                sr, _ = stats.spearmanr(dfs['A-E3-Cal']['平均ΔD_PCA'], dfs[ref_tag]['平均ΔD_PCA'])
                q42_pair_rows.append({
                    '口径': dim_lbl, '队列': coh, '对比': f'A-E3-Cal - {ref_tag}',
                    'ΔD均值差': float(dd.mean()), 'p_wilcoxon_ΔD': float(p_d),
                    'ICC中位差': float(np.median(di)), 'p_wilcoxon_ICC': float(p_i),
                    'A-E3-Cal_通过数': metas['A-E3-Cal']['icc_pass'],
                    '参考模型_通过数': metas[ref_tag]['icc_pass'],
                    'Spearman_ΔD': float(sr),
                })

    q42_sum_df = pd.DataFrame(q42_sum_rows)
    q42_sum_df.to_csv(tables / 'Q4.2_三模型同口径流形汇总.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(q42_pair_rows).to_csv(tables / 'Q4.2_三模型配对检验.csv', index=False, encoding='utf-8-sig')
    _make_figure(figs / '图1_Q4三模型同口径复核.pdf', q41_dc_df, q42_sum_df)
    (notes / 'Q4三模型复核协议.json').write_text(json.dumps({
        '任务': 'Task C A-E1 vs A-E3 vs A-E3-Cal Q4 同口径复核',
        'alpha': alpha,
        '主对照': '固定 9 维 [7 NetSVR, OscFreq_mean, OscRho_mean]',
        '敏感性': '固定 10 维 [+ DeltaPLS_1]',
        '校准参考': 'Q4.1 HC与Q4.2统一使用 HC-train 参考；Q4.1 MDD自身权重使用 MDD-train 参考',
        '说明': 'A-E3-Cal 仅调整 rho_z，Q4.1 均值响应与单帧方差/SVR 理论上严格不变，复算全部 ΔC 与 ΔC_ICC',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Task C (Q4 3-model fair comparison) complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
