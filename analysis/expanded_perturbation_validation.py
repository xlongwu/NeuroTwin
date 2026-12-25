# coding=utf-8
"""Finite expanded Q4 perturbation validation (32 HC + 32 MDD fixed test subjects x 8 anchors).

Compares the PLS-only reliability control against the calibrated local-oscillator model:
  - Subject selection: deterministic site-stratified round-robin on fixed test split
    (NEVER uses any model output or prediction quality).
  - Q4.1: all 428 conditions (ROI / NET / BAND Slow-4/5 / PHASE); computes
    response norm, ΔC_rms relative norm, cross-anchor ICC(2,1), receiver spatial
    organization (within- vs cross-network), and dose monotonicity.
  - Q4.2: all 66 bidirectional perturbations under HC weight + HC-train reference;
    fixed 9-dim common manifold [7 NetSVR, OscFreq_mean, OscRho_mean] (primary)
    and 10-dim [+ DeltaPLS_1] (sensitivity), with subject-level uncertainty.
  - Use --dry_run to inspect subject/site allocation without touching any GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-v9-q4-mpl'))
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
from analysis.temporal_coupling_utils import VIEW_DEMO, VIEW_FULL, align_metadata, load_metadata, mapped_cond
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
from analysis.shared_damping_val_scan import _batch_param
from analysis.perturbation_model_comparison import _eval_manifold, _load_manifold_train
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from main import forecast_batch
from models.temporal_calibration import load_shared_damping_reference


def _configure_fonts() -> None:
    for p in (
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/arphic/uming.ttc',
    ):
        if Path(p).is_file():
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'AR PL UMing CN', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False


def select_site_stratified_subjects(subj_ids: list[str], meta_df: pd.DataFrame, n_target: int) -> tuple[list[str], dict]:
    """Deterministic site-stratified round-robin selection independent of any model output."""
    uniq = sorted(set(str(s) for s in subj_ids))
    md = align_metadata(np.asarray(uniq, dtype=str), meta_df)
    by_site: dict[str, list[str]] = defaultdict(list)
    for sid, site, valid in zip(uniq, md['sites'], md['valid']):
        if valid:
            by_site[str(site)].append(sid)
    for s in by_site:
        by_site[s].sort()
    site_keys = sorted(by_site.keys())
    picked: list[str] = []
    idx = 0
    while len(picked) < min(n_target, sum(len(v) for v in by_site.values())):
        added = False
        for sk in site_keys:
            if idx < len(by_site[sk]):
                picked.append(by_site[sk][idx])
                added = True
                if len(picked) >= n_target:
                    break
        if not added:
            break
        idx += 1
    picked_set = set(picked)
    site_counts = {sk: sum(1 for sid in by_site[sk] if sid in picked_set) for sk in site_keys}
    site_counts = {k: v for k, v in site_counts.items() if v > 0}
    return sorted(picked), {'total_valid_test': sum(len(v) for v in by_site.values()), 'n_sites_covered': len(site_counts), 'site_counts': site_counts}


def _collect_subset_tensors(loader, owner, source_args, source_bundle, view: str, keep_ids: set[str], device: torch.device):
    xs, tgts, msks, conds, subjs = [], [], [], defaultdict(list), []
    for batch in loader:
        sids = [str(s) for s in batch['subj_id']]
        sel = [i for i, s in enumerate(sids) if s in keep_ids]
        if not sel:
            continue
        x, tgt, msk, _, _ = forecast_batch(batch, device)
        c = mapped_cond(batch, owner, source_args, source_bundle, view, device)
        idx_t = torch.tensor(sel, dtype=torch.long, device=device)
        xs.append(x[idx_t].cpu())
        tgts.append(tgt[idx_t].cpu())
        msks.append(msk[idx_t].cpu())
        for k in ('cond_z', 'cond_code', 'cond_mask'):
            conds[k].append(c[k][idx_t].cpu())
        subjs.extend(sids[i] for i in sel)
    x_all = torch.cat(xs, dim=0)
    t_all = torch.cat(tgts, dim=0)
    m_all = torch.cat(msks, dim=0)
    c_all = {k: torch.cat(v, dim=0) for k, v in conds.items()}
    return x_all, t_all, m_all, c_all, np.asarray(subjs, dtype=str)


def _cal_shift_tensor(cal_ref: str, ref_key: str, device: torch.device) -> torch.Tensor:
    payload = json.loads(Path(cal_ref).read_text(encoding='utf-8'))
    mu_neg = payload['参考向量'][ref_key]['mu_neg']
    return -torch.tensor(mu_neg, dtype=torch.float32, device=device).unsqueeze(0)


def _apply_rz_shift(rz: torch.Tensor, max_rho: float, shift: torch.Tensor | None) -> torch.Tensor:
    rz_f = rz.float()
    if shift is None:
        return rz_f
    logits = torch.logit((rz_f / max_rho).clamp(1e-5, 1.0 - 1e-5))
    return max_rho * torch.sigmoid(logits + shift)


@torch.no_grad()
def run_q41_model(
    model_name: str,
    ckpt: str,
    x_cpu: torch.Tensor,
    cond_cpu: dict[str, torch.Tensor],
    subj: np.ndarray,
    shift: torch.Tensor | None,
    atlas,
    device: torch.device,
    cohort: str,
) -> pd.DataFrame:
    model, _, _, _ = _load_prob_checkpoint(ckpt, device)
    max_rho = float(model.cov_head.max_rho)
    x = x_cpu.to(device)
    cond = {k: v.to(device) for k, v in cond_cpu.items()}
    A, F = x.shape[0], x.shape[1]
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))

    # Forward baseline in chunks to avoid OOM on 256 anchors
    def _fwd_chunked(xx, st_tup, cc, chunk=64):
        mus, Ls, sigs, rzs, oms, rus = [], [], [], [], [], []
        for s0 in range(0, xx.shape[0], chunk):
            s1 = min(xx.shape[0], s0 + chunk)
            st_c = (st_tup[0][s0:s1], st_tup[1][s0:s1])
            c_c = {k: v[s0:s1] for k, v in cc.items()}
            with fixed_revin(model, st_c):
                mu, aux, cov = _base_cov_forward(model, xx[s0:s1], c_c)
            mus.append(mu.float())
            Ls.append(aux['L'].float())
            sigs.append(cov['sigma'].float())
            rzs.append(_apply_rz_shift(_batch_param(cov['rho_z'], s1 - s0), max_rho, shift))
            oms.append(_batch_param(cov['omega_z'], s1 - s0).float())
            rus.append(_batch_param(cov['rho_u'], s1 - s0).float())
        return (
            torch.cat(mus, 0), torch.cat(Ls, 0), torch.cat(sigs, 0),
            torch.cat(rzs, 0), torch.cat(oms, 0), torch.cat(rus, 0),
        )

    base_mu, base_L, base_sig, base_rz, base_om, base_ru = _fwd_chunked(x, revin_stats, cond)
    base_C_rms = _c_rms_norm(base_L, base_sig, base_rz, base_om, base_ru)
    base_mu_norm = base_mu.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-9)

    rois = atlas['micro命名'].astype(str).tolist()
    nets = atlas['对应网络'].astype(str).tolist()
    raw_conds = _q4_condition_list(atlas)
    phase_cache = {}
    rows = []

    for c in tqdm(raw_conds, desc=f'Q4.1[{model_name}-{cohort}]', leave=False):
        sel = [rois.index(c['target'])] if c['target_type'] == 'ROI' else (
            [j for j, n in enumerate(nets) if n == c['target']] if c['target_type'] == 'NET' else list(range(F))
        )
        if c['kind'] == 'PHASE':
            ri = rois.index(c['target'])
            if ri not in phase_cache:
                phase_cache[ri] = _rotate_roi_four_phases_fixed(x, revin_stats, model, ri)
            x_rot = phase_cache[ri][int(c['phase_idx'])]
            mp, Lp, sp, rzp, omp, rup = _fwd_chunked(_apply_impulse_last_frame(x_rot, revin_stats, ri, +0.02), revin_stats, cond)
            mn, Ln, sn, rzn, omn, run_ = _fwd_chunked(_apply_impulse_last_frame(x_rot, revin_stats, ri, -0.02), revin_stats, cond)
            rp, _ = _c_rms_diff(Lp, sp, rzp, omp, rup, base_L, base_sig, base_rz, base_om, base_ru)
            rn, _ = _c_rms_diff(Ln, sn, rzn, omn, run_, base_L, base_sig, base_rz, base_om, base_ru)
            dc_rel = (0.5 * (rp + rn) / base_C_rms.clamp_min(1e-9)).cpu().numpy()
            dm_rel = (0.5 * ((mp - base_mu).square().mean((1, 2)).sqrt() + (mn - base_mu).square().mean((1, 2)).sqrt()) / base_mu_norm).cpu().numpy()
        elif c['kind'] == 'NPI':
            ri = sel[0]
            d = float(c['delta'])
            mp, Lp, sp, rzp, omp, rup = _fwd_chunked(_apply_impulse_last_frame(x, revin_stats, ri, +d), revin_stats, cond)
            mn, Ln, sn, rzn, omn, run_ = _fwd_chunked(_apply_impulse_last_frame(x, revin_stats, ri, -d), revin_stats, cond)
            rp, _ = _c_rms_diff(Lp, sp, rzp, omp, rup, base_L, base_sig, base_rz, base_om, base_ru)
            rn, _ = _c_rms_diff(Ln, sn, rzn, omn, run_, base_L, base_sig, base_rz, base_om, base_ru)
            dc_rel = (0.5 * (rp + rn) / base_C_rms.clamp_min(1e-9)).cpu().numpy()
            dm_rel = (0.5 * ((mp - base_mu).square().mean((1, 2)).sqrt() + (mn - base_mu).square().mean((1, 2)).sqrt()) / base_mu_norm).cpu().numpy()
        else:
            smask = torch.zeros(F, dtype=torch.bool, device=device)
            smask[sel] = True
            xp = perturb_history_fixed(x, revin_stats, smask, c['kind'], c['delta'])
            mp, Lp, sp, rzp, omp, rup = _fwd_chunked(xp, revin_stats, cond)
            rp, _ = _c_rms_diff(Lp, sp, rzp, omp, rup, base_L, base_sig, base_rz, base_om, base_ru)
            dc_rel = (rp / base_C_rms.clamp_min(1e-9)).cpu().numpy()
            dm_rel = ((mp - base_mu).square().mean((1, 2)).sqrt() / base_mu_norm).cpu().numpy()

        _, cube_dc = anchor_cube(subj, dc_rel[:, None].astype(np.float64))
        _, cube_dm = anchor_cube(subj, dm_rel[:, None].astype(np.float64))
        rows.append({
            '模型': model_name, '队列': cohort, '条件': c['name'],
            '大类': c['name'].split('|')[0], '类型': c['kind'],
            '剂量': float(c.get('delta', 0.0)), '目标': str(c['target']),
            'ΔC相对均值': float(dc_rel.mean()),
            'ΔC_被试间SD': float(cube_dc.mean(1).std(ddof=1)),
            'ΔC_ICC': float(icc_absolute(cube_dc)[0]),
            'Δmu相对均值': float(dm_rel.mean()),
            'Δmu_ICC': float(icc_absolute(cube_dm)[0]),
        })
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


@torch.no_grad()
def run_q42_model(
    model_name: str,
    hc_ckpt: str,
    x_cpu: torch.Tensor,
    tgt_cpu: torch.Tensor,
    msk_cpu: torch.Tensor,
    cond_cpu: dict[str, torch.Tensor],
    subj: np.ndarray,
    shift_hc: torch.Tensor | None,
    atlas,
    device: torch.device,
    cohort: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model, _, _, _ = _load_prob_checkpoint(hc_ckpt, device)
    max_rho = float(model.cov_head.max_rho)
    nets = atlas['对应网络'].astype(str).to_numpy()
    rois = atlas['micro命名'].astype(str).tolist()
    x = x_cpu.to(device)
    cond = {k: v.to(device) for k, v in cond_cpu.items()}
    A, F = x.shape[0], x.shape[1]
    revin_stats = tuple(v.detach() for v in model.rev_norm._get_statistics(x))

    def _feat_chunked(xx, chunk=64):
        feats = []
        for s0 in range(0, xx.shape[0], chunk):
            s1 = min(xx.shape[0], s0 + chunk)
            st_c = (revin_stats[0][s0:s1], revin_stats[1][s0:s1])
            c_c = {k: v[s0:s1] for k, v in cond.items()}
            with fixed_revin(model, st_c):
                mu, aux, cov = _base_cov_forward(model, xx[s0:s1], c_c)
            rz = _apply_rz_shift(_batch_param(cov['rho_z'], s1 - s0), max_rho, shift_hc)
            fz = _batch_param(cov['freq_z_hz'], s1 - s0)
            ru = _batch_param(cov['rho_u'], s1 - s0)
            ou = _batch_param(cov['omega_u'], s1 - s0) if cov.get('omega_u') is not None else None
            ft = _manifold_feature_vector(
                mu.cpu(), tgt_cpu[s0:s1], msk_cpu[s0:s1], aux['L'].float().cpu(), cov['sigma'].float().cpu(),
                rz.cpu(), fz.cpu(), ru.cpu(), nets, atlas, omega_u=(ou.cpu() if ou is not None else None),
            ).numpy().astype(np.float64)
            feats.append(ft)
        return np.concatenate(feats, axis=0)

    base_f = _feat_chunked(x)
    conds = _q4_manifold_conditions(atlas)
    names_list, feats_list = [], []
    for c in tqdm(conds, desc=f'Q4.2[{model_name}-{cohort}]', leave=False):
        sel_idx = [rois.index(c['target'])] if c['target_type'] == 'ROI' else (
            [j for j, n in enumerate(nets) if n == c['target']] if c['target_type'] == 'NET' else list(range(F))
        )
        smask = torch.zeros(F, dtype=torch.bool, device=device)
        smask[sel_idx] = True
        xp = perturb_history_fixed(x, revin_stats, smask, c['kind'], c['delta'])
        feats_list.append(_feat_chunked(xp))
        names_list.append(c['name'])
    order = np.argsort(names_list)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return base_f, np.asarray(names_list, str)[order], np.stack(feats_list, axis=0)[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n_subjects', type=int, default=32)
    parser.add_argument('--pls_hc', '--e1_hc', dest='pls_hc',
                        default='checkpoints/Astra消融_E1_PLS/HC/pretrain_best.pt')
    parser.add_argument('--pls_mdd', '--e1_mdd', dest='pls_mdd',
                        default='checkpoints/Astra消融_E1_PLS/MDD/finetune_best.pt')
    parser.add_argument('--local_osc_hc', '--e3_hc', dest='local_osc_hc',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--local_osc_mdd', '--e3_mdd', dest='local_osc_mdd',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--cal_ref', default='checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json')
    parser.add_argument('--pls_dir', '--e1_dir', dest='pls_dir', type=Path,
                        default=Path('results/Astra消融_E1_PLS/机制与可解释性分析'))
    parser.add_argument('--local_osc_dir', '--e3_dir', dest='local_osc_dir', type=Path,
                        default=Path('results/Astra消融_E3_局域复振子/机制与可解释性分析'))
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/NeuroTwin_V9_最终验证/扰动响应验证'))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--only_q42', action='store_true', help='仅重跑 Q4.2 并复用已落盘的 Q4.1 汇总表')
    args = parser.parse_args()

    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    meta_df = load_metadata(Path(args.data_root))
    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()

    # Deterministic site-stratified selection using ONLY test split IDs + metadata
    selected = {}
    proto = {'n_subjects_per_cohort': args.n_subjects, 'selection': 'site-stratified round-robin (model-agnostic)', 'cohorts': {}}
    for cohort, ckpt in (('HC', args.local_osc_hc), ('MDD', args.local_osc_mdd)):
        _, margs, bundle, _ = _load_prob_checkpoint(ckpt, torch.device('cpu'))
        loader, _, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
        sids = []
        for b in loader:
            sids.extend(str(s) for s in b['subj_id'])
        picked, info = select_site_stratified_subjects(sids, meta_df, args.n_subjects)
        selected[cohort] = picked
        proto['cohorts'][cohort] = {'split_hash': split_h, 'n_picked': len(picked), **info, 'subjects': picked}
    (notes / 'Q4扩样协议与被试名单.json').write_text(json.dumps(proto, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'[Q4 expanded] selected HC={len(selected["HC"])} ({proto["cohorts"]["HC"]["n_sites_covered"]} sites), '
          f'MDD={len(selected["MDD"])} ({proto["cohorts"]["MDD"]["n_sites_covered"]} sites)', flush=True)
    if args.dry_run:
        return

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    shift_hc = _cal_shift_tensor(args.cal_ref, 'HC-train', device)
    shift_mdd = _cal_shift_tensor(args.cal_ref, 'MDD-train', device)

    # Load manifold training references (exact same HC-train fit used in prior Q4 audit)
    X_tr_e1 = _load_manifold_train(args.pls_dir, nets)
    X_tr_e3_raw = _load_manifold_train(args.local_osc_dir, nets)
    # Exact calibrated HC-train manifold (both OscRho_mean AND DeltaPLS_1 under calibrated model!)
    from analysis.calibrated_normative_audit import extract_cal_analytic_delta_pls
    from main import build_data_loader
    from model import resolve_checkpoint_data_paths
    from utils.condition_schema import ConditionStats, schema_for
    cal_q3_json = json.loads(Path(args.cal_ref).read_text(encoding='utf-8'))
    mu_neg_hc = cal_q3_json['参考向量']['HC-train']['mu_neg']
    hc_model_tr, hc_args_tr, hc_bundle_tr, _ = _load_prob_checkpoint(args.local_osc_hc, device)
    resolve_checkpoint_data_paths(hc_args_tr, data_root=args.data_root)
    hc_owner_tr = build_data_loader(
        hc_args_tr,
        base_stats=ConditionStats.from_dict(schema_for(hc_args_tr.condition_group), hc_bundle_tr['stats']),
        inherit_all=True,
    )
    _, tr_cal, _ = extract_cal_analytic_delta_pls(
        hc_model_tr, hc_owner_tr.get_train(), hc_owner_tr, hc_args_tr, hc_bundle_tr,
        mu_neg_hc, 0.0, device, 'Q4.2Train[HC_train]',
    )
    del hc_model_tr
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    X_tr_cal = np.concatenate([
        np.stack([tr_cal['svr'][:, nets == net].mean(1) for net in NETWORK_ORDER], axis=1),
        tr_cal['osc_freq_z_hz'].mean(1, keepdims=True),
        tr_cal['osc_rho_z'].mean(1, keepdims=True),
        tr_cal['delta_pls_lag1'].reshape(-1, 1),
    ], axis=1)

    q41_frames = []
    q42_sum_rows = []
    q42_cond_frames = []

    for cohort, e1_c, e3_c, sh_own, view in (
        ('HC', args.pls_hc, args.local_osc_hc, shift_hc, VIEW_DEMO),
        ('MDD', args.pls_mdd, args.local_osc_mdd, shift_mdd, VIEW_FULL),
    ):
        keep = set(selected[cohort])
        # Build subset tensors once for Q4.1 (own weight)
        _, e3_args, e3_bundle, _ = _load_prob_checkpoint(e3_c, torch.device('cpu'))
        ldr, own, _ = _build_cohort_loader_for_ckpt(e3_args, e3_bundle, 'test', args.data_root)
        x_c, t_c, m_c, c_c, s_c = _collect_subset_tensors(ldr, own, e3_args, e3_bundle, view, keep, device)

        if not args.only_q42:
            df_e1 = run_q41_model('A-E1', e1_c, x_c, c_c, s_c, None, atlas, device, cohort)
            df_cal = run_q41_model('A-E3-Cal', e3_c, x_c, c_c, s_c, sh_own, atlas, device, cohort)
            q41_frames.extend([df_e1, df_cal])

        # Q4.2 under HC weight + HC-train ref (unified normative manifold)
        _, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.local_osc_hc, torch.device('cpu'))
        x_q, t_q, m_q, c_q, s_q = _collect_subset_tensors(ldr, own, hc_args, hc_bundle, VIEW_DEMO, keep, device)
        b_e1, n_e1, p_e1 = run_q42_model('A-E1', args.pls_hc, x_q, t_q, m_q, c_q, s_q, None, atlas, device, cohort)
        b_cal, n_cal, p_cal = run_q42_model('A-E3-Cal', args.local_osc_hc, x_q, t_q, m_q, c_q, s_q, shift_hc, atlas, device, cohort)

        for dim_label, dim_idx in (('9维(主)', list(range(9))), ('10维(敏感)', list(range(10)))):
            for mname, Xtr, bf, pf, nm in (
                ('A-E1', X_tr_e1, b_e1, p_e1, n_e1),
                ('A-E3-Cal', X_tr_cal, b_cal, p_cal, n_cal),
            ):
                cdf, meta = _eval_manifold(Xtr, bf, pf, s_q, nm, dim_idx)
                cdf.insert(0, '口径', dim_label)
                cdf.insert(0, '队列', cohort)
                cdf.insert(0, '模型', mname)
                q42_cond_frames.append(cdf)
                q42_sum_rows.append({
                    '口径': dim_label, '队列': cohort, '模型': mname, '被试数': len(selected[cohort]),
                    '解释方差': meta['explained_var'], '平均ΔD_PCA': meta['mean_dD'],
                    'ICC中位': meta['icc_median'], 'ICC通过条件数': meta['icc_pass'],
                    '总条件数': len(nm), '平均ΔD_Euclid': meta['mean_dE'],
                })

    if args.only_q42:
        q41_sum = pd.read_csv(tables / 'Q4.1_扩样分类汇总.csv')
    else:
        q41_df = pd.concat(q41_frames, ignore_index=True)
        q41_df.to_csv(tables / 'Q4.1_扩样逐条件结果.csv', index=False, encoding='utf-8-sig')
        q41_sum = q41_df.groupby(['队列', '模型', '大类'], as_index=False).agg(
            条件数=('条件', 'count'),
            ΔC相对均值=('ΔC相对均值', 'mean'),
            ΔC_ICC中位=('ΔC_ICC', 'median'),
            ΔC_ICC通过率=('ΔC_ICC', lambda s: float((s >= 0.5).mean())),
            Δmu_ICC中位=('Δmu_ICC', 'median'),
        )
        q41_sum.to_csv(tables / 'Q4.1_扩样分类汇总.csv', index=False, encoding='utf-8-sig')

    pd.DataFrame(q42_sum_rows).to_csv(tables / 'Q4.2_扩样流形汇总.csv', index=False, encoding='utf-8-sig')
    pd.concat(q42_cond_frames, ignore_index=True).to_csv(tables / 'Q4.2_扩样逐条件结果.csv', index=False, encoding='utf-8-sig')

    # Figure
    _configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.14, wspace=0.28)
    fig.suptitle(f'Q4 有限扩样验证（A-E1 vs A-E3-Cal，每队列 {args.n_subjects} 名分层抽样测试被试 × 8 锚点）', fontsize=12, fontweight='bold')
    cats = ['ROI', 'NET', 'BAND', 'PHASE']
    xc = np.arange(len(cats))
    w = 0.20
    ax = axes[0]
    for off, (q, m, col) in (
        (-1.5 * w, ('HC', 'A-E1', '#3b4899')),
        (-0.5 * w, ('HC', 'A-E3-Cal', '#b5121b')),
        (0.5 * w, ('MDD', 'A-E1', '#7b5fb8')),
        (1.5 * w, ('MDD', 'A-E3-Cal', '#b8637e')),
    ):
        sub = q41_sum[(q41_sum['队列'] == q) & (q41_sum['模型'] == m)].set_index('大类').reindex(cats)
        ax.bar(xc + off, sub['ΔC_ICC中位'].to_numpy(float), width=w, color=col, label=f'{m} {q}')
    ax.axhline(0.5, color='#111111', linestyle='--', linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel('ΔC_ICC 中位数')
    ax.set_title('(a) Q4.1 跨时距响应信度', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2)

    q42_df = pd.DataFrame(q42_sum_rows)
    groups = [('9维(主)', 'HC'), ('9维(主)', 'MDD'), ('10维(敏感)', 'HC'), ('10维(敏感)', 'MDD')]
    xg = np.arange(len(groups))
    w2 = 0.34
    ax = axes[1]
    for off, m, col in ((-w2 / 2, 'A-E1', '#3b4899'), (w2 / 2, 'A-E3-Cal', '#b5121b')):
        vals = [int(q42_df[(q42_df['口径'] == d) & (q42_df['队列'] == q) & (q42_df['模型'] == m)]['ICC通过条件数'].iloc[0]) for d, q in groups]
        ax.bar(xg + off, vals, width=w2, color=col, label=m)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.8, str(v), ha='center', fontsize=8)
    ax.set_xticks(xg)
    ax.set_xticklabels([f'{d}\n{q}' for d, q in groups], fontsize=8.5)
    ax.set_ylabel('通过 ICC>=0.5 条件数（/66）')
    ax.set_title('(b) Q4.2 流形扰动信度通过数', loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.2)
    fig.savefig(figs / '图1_Q4有限扩样验证.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Expanded Q4 perturbation validation complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
