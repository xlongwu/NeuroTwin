# coding=utf-8
"""Single-seed evaluation & key Q1/Q2/Q3 audit for the calibrated local-oscillator model, plus 3-seed aggregator.

Single-seed mode (--seed_tag ... --hc_ckpt ... --mdd_ckpt ... --cal_ref ...):
  - Core 8 metrics & specialized diagnostics (uncalibrated vs calibrated shared damping)
  - Q1: G_1..G_8, PLS_heldout, ACF1, far PSD, local freq/rho_u distributions
  - Q2: cross-lag cov fingerprint (I_diff), shared oscillator freq/damping & lag1/2 ICC(2,1)
  - Q3: lag2 & lag1 ΔPLS normative deviation (HC-train ref unified, Age/Sex/Site/FD,
        site-preserving permutation, TR=2.0s & low-motion sensitivity)

Aggregate mode (--aggregate):
  - Combines Seed-0, Seed-1, Seed-2 JSONs into Mean ± SD CSV tables (HC & MDD separate).
  - Never pools the 3 seeds as 3x independent subjects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    VIEW_FULL,
    align_metadata,
    load_metadata,
    mapped_cond,
)
from analysis.normative_perturbation_suite import (
    _design_fd,
    _fd_site_test,
    fit_reference,
    normative_z,
)
from analysis.calibrated_normative_audit import _apply_design, extract_cal_analytic_delta_pls
from analysis.shared_damping_val_scan import _cov_from_aux, _split_half_idiff
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.prob_eval import _bh_fdr, _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from analysis.unified_prob_benchmark import evaluate_model_cohort
from main import build_data_loader, forecast_batch
from model import resolve_checkpoint_data_paths
from models.probabilistic import DEFAULT_SAMPLE_SEED
from models.temporal_calibration import (
    SharedDampingForecast,
    cross_lag_covariance,
    load_shared_damping_reference,
)
from train.losses import _get_triu_indices
from utils.condition_schema import ConditionStats, schema_for


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def _q2_fingerprints_and_icc(model, loader, owner, args, bundle, cohort: str, device: torch.device, desc: str) -> dict:
    view = VIEW_DEMO if cohort == 'HC' else VIEW_FULL
    subjs, vec_C, vec_cov, vec_fz, vec_rz = [], [], [], [], []
    f_dim = int(model.features)
    iu = _get_triu_indices(f_dim, device)
    for batch in tqdm(loader, desc=desc, leave=False):
        x, _, _, _, _ = forecast_batch(batch, device)
        cond = mapped_cond(batch, owner, args, bundle, view, device)
        b = x.shape[0]
        _, aux = model(x, condition=cond, num_samples=0)
        cov = _cov_from_aux(aux, b)
        L, sigma = cov['L'], cov['sigma']
        # Horizon-averaged predicted spatial covariance off-diagonal
        Sigma_mean = (torch.matmul(L, L.transpose(-1, -2)) + torch.diag_embed(sigma.square())).mean(dim=1)
        vec_cov.append(Sigma_mean[:, iu[0], iu[1]].cpu().numpy().astype(np.float32))
        # Exact lag-1 cross-lag covariance off-diagonal
        C1 = cross_lag_covariance(L, sigma, cov['rho_z'], cov['rho_u'], cov['omega_z'], 1, omega_u=cov.get('omega_u'))
        vec_C.append(C1[:, iu[0], iu[1]].cpu().numpy().astype(np.float32))
        vec_fz.append(cov['freq_z_hz'].cpu().numpy().astype(np.float32))
        vec_rz.append(cov['rho_z'].cpu().numpy().astype(np.float32))
        subjs.extend(str(s) for s in batch['subj_id'])
    sa = np.asarray(subjs, dtype=str)
    id_cov, _ = _split_half_idiff(sa, np.concatenate(vec_cov, axis=0))
    id_C1, _ = _split_half_idiff(sa, np.concatenate(vec_C, axis=0))
    id_fz, _ = _split_half_idiff(sa, np.concatenate(vec_fz, axis=0))
    id_rz, _ = _split_half_idiff(sa, np.concatenate(vec_rz, axis=0))
    _, fz_cube = anchor_cube(sa, np.concatenate(vec_fz, axis=0).astype(np.float64))
    _, rz_cube = anchor_cube(sa, np.concatenate(vec_rz, axis=0).astype(np.float64))
    return {
        'I_diff_pred_cov': float(id_cov),
        'I_diff_C_lag1': float(id_C1),
        'I_diff_freq_z': float(id_fz),
        'I_diff_rho_z': float(id_rz),
        'ICC_freq_z_median': float(np.nanmedian(icc_absolute(fz_cube))),
        'ICC_rho_z_median': float(np.nanmedian(icc_absolute(rz_cube))),
    }


def _q3_delta_pls_check(hc_model, hc_args, hc_bundle, mdd_ckpt: str, cal_ref: str, data_root: str, device: torch.device) -> dict:
    ref_json = json.loads(Path(cal_ref).read_text(encoding='utf-8'))
    mu_neg_hc = ref_json['参考向量']['HC-train']['mu_neg']

    # HC-train loader
    args_tr = type(hc_args)(**vars(hc_args))
    resolve_checkpoint_data_paths(args_tr, data_root=data_root)
    base_stats = ConditionStats.from_dict(schema_for(args_tr.condition_group), hc_bundle['stats'])
    owner_tr = build_data_loader(args_tr, base_stats=base_stats, inherit_all=True)
    tr_loader = owner_tr.get_train()
    # HC-test loader
    hc_te_loader, owner_hc, _ = _build_cohort_loader_for_ckpt(hc_args, hc_bundle, 'test', data_root)
    # MDD-test loader (using MDD split under HC weight)
    _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(mdd_ckpt, torch.device('cpu'))
    md_te_loader, owner_md, _ = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', data_root)

    tr_s, tr_m, _ = extract_cal_analytic_delta_pls(hc_model, tr_loader, owner_tr, hc_args, hc_bundle, mu_neg_hc, 0.0, device, 'Q3-Seed[HC-tr]')
    hc_s, hc_m, hc_icc = extract_cal_analytic_delta_pls(hc_model, hc_te_loader, owner_hc, hc_args, hc_bundle, mu_neg_hc, 0.0, device, 'Q3-Seed[HC-te]')
    md_s, md_m, md_icc = extract_cal_analytic_delta_pls(hc_model, md_te_loader, owner_md, hc_args, hc_bundle, mu_neg_hc, 0.0, device, 'Q3-Seed[MDD-te]')

    meta_df = load_metadata(Path(data_root))
    m_tr = align_metadata(tr_s, meta_df)
    m_hc = align_metadata(hc_s, meta_df)
    m_md = align_metadata(md_s, meta_df)
    X_tr, ok_tr, dinfo = _design_fd(m_tr)
    X_hc, ok_hc = _apply_design(m_hc, dinfo)
    X_md, ok_md = _apply_design(m_md, dinfo)
    X_all = np.concatenate([X_hc[ok_hc], X_md[ok_md]], axis=0)
    grp = np.concatenate([np.zeros(ok_hc.sum(), int), np.ones(ok_md.sum(), int)])
    sites = np.concatenate([m_hc['sites'][ok_hc], m_md['sites'][ok_md]])
    is_tr2 = np.concatenate([m_hc['is_tr2'][ok_hc], m_md['is_tr2'][ok_md]])
    low_m = np.concatenate([m_hc['low_motion'][ok_hc], m_md['low_motion'][ok_md]])

    out = {}
    for key, label in (('delta_pls_lag1', 'lag1_DeltaPLS'), ('delta_pls_lag2', 'lag2_DeltaPLS')):
        y_tr = np.asarray(tr_m[key], np.float64).reshape(-1, 1)
        y_hc = np.asarray(hc_m[key], np.float64).reshape(-1, 1)
        y_md = np.asarray(md_m[key], np.float64).reshape(-1, 1)
        coef, scale, _, _ = fit_reference(X_tr[ok_tr], y_tr[ok_tr])
        z_hc = normative_z(y_hc, X_hc, coef, scale)[ok_hc, 0]
        z_md = normative_z(y_md, X_md, coef, scale)[ok_md, 0]
        z_all = np.concatenate([z_hc, z_md], axis=0)
        r_all = _fd_site_test(grp, z_all, X_all, sites, permutations=10000, seed=2024)
        r_tr2 = _fd_site_test(grp[is_tr2], z_all[is_tr2], X_all[is_tr2], sites[is_tr2], permutations=2000, seed=2025)
        r_lm = _fd_site_test(grp[low_m], z_all[low_m], X_all[low_m], sites[low_m], permutations=2000, seed=2026)
        out[label] = {
            'hc_mean': float(z_hc.mean()),
            'mdd_mean': float(z_md.mean()),
            'diff_mdd_minus_hc': float(z_md.mean() - z_hc.mean()),
            'partial_r': float(np.asarray(r_all['r']).reshape(-1)[0]),
            'p_perm': float(np.asarray(r_all['p']).reshape(-1)[0]),
            'tr2s_r': float(np.asarray(r_tr2['r']).reshape(-1)[0]),
            'tr2s_p': float(np.asarray(r_tr2['p']).reshape(-1)[0]),
            'low_motion_r': float(np.asarray(r_lm['r']).reshape(-1)[0]),
            'low_motion_p': float(np.asarray(r_lm['p']).reshape(-1)[0]),
            'hc_icc': float(np.asarray(hc_icc[key]).reshape(-1)[0]),
            'mdd_icc': float(np.asarray(md_icc[key]).reshape(-1)[0]),
        }
    return out


def run_single_seed(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {'seed_tag': args.seed_tag, 'hc_ckpt': args.hc_ckpt, 'mdd_ckpt': args.mdd_ckpt, 'cal_ref': args.cal_ref, 'cohorts': {}}

    for cohort, ckpt, ref_key in (
        ('HC', args.hc_ckpt, 'HC-train'),
        ('MDD', args.mdd_ckpt, 'MDD-train'),
    ):
        sha = _sha256(ckpt)
        model, margs, bundle, _ = _load_prob_checkpoint(ckpt, device)
        loader, owner, split_h = _build_cohort_loader_for_ckpt(margs, bundle, 'test', args.data_root)
        cal = load_shared_damping_reference(
            args.cal_ref, ref_key=ref_key, alpha=0.0, enabled=True,
            model=model, expected_sha256=sha, expected_split_hash=split_h,
        )
        # Raw A-E3
        _, _, sum_raw = evaluate_model_cohort(
            model, loader, owner, margs, bundle, cohort, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed,
            desc=f'{args.seed_tag}-E3[{cohort}]',
        )
        # Calibrated A-E3-Cal
        wrapped = SharedDampingForecast(model, cal, verify_binding=False).to(device).eval()
        _, _, sum_cal = evaluate_model_cohort(
            wrapped, loader, owner, margs, bundle, cohort, device,
            num_samples=args.num_samples, sample_seed=args.sample_seed,
            desc=f'{args.seed_tag}-E3Cal[{cohort}]',
        )
        # Local static oscillator param distribution
        rho_u = model.cov_head.rho_values()[1].detach().cpu().numpy()
        freq_u = model.cov_head.local_freq_values().detach().cpu().numpy()
        q2_cal = _q2_fingerprints_and_icc(wrapped, loader, owner, margs, bundle, cohort, device, f'{args.seed_tag}-Q2[{cohort}]')
        res['cohorts'][cohort] = {
            'seed': int(getattr(margs, 'seed', -1)),
            'sha256': sha,
            'split_hash': split_h,
            'raw': sum_raw,
            'cal': sum_cal,
            'local_params': {
                'rho_u_mean': float(rho_u.mean()), 'rho_u_std': float(rho_u.std()),
                'rho_u_min': float(rho_u.min()), 'rho_u_max': float(rho_u.max()),
                'freq_u_mean_hz': float(freq_u.mean()), 'freq_u_std_hz': float(freq_u.std()),
                'freq_u_min_hz': float(freq_u.min()), 'freq_u_max_hz': float(freq_u.max()),
            },
            'q2': q2_cal,
        }
        del wrapped, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Q3 lag1/lag2 ΔPLS normative deviation (HC weight + HC-train ref)
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    res['q3'] = _q3_delta_pls_check(hc_model, hc_args, hc_bundle, args.mdd_ckpt, args.cal_ref, args.data_root, device)
    del hc_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    out_path = out_dir / f'{args.seed_tag}_复核汇总.json'
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Seed review complete -> {out_path}', flush=True)


def run_aggregate(args):
    out_dir = Path(args.out_dir)
    tables = out_dir / '表格'
    notes = out_dir / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)

    payloads = [json.loads(Path(p).read_text(encoding='utf-8')) for p in args.inputs]
    tags = [p['seed_tag'] for p in payloads]

    core_cols = [
        'mae_h1_32', 'rmse_h1_32', 'temporal_pcc_h1_32',
        'mean_fc32_pcc', 'mean_fc64_pcc', 'mean_psd_pcc_h1_32',
        'sample_fc32_pcc', 'sample_fc64_pcc', 'sample_psd_pcc_h1_32', 'sample_psd_pcc_h17_32',
        'crps', 'energy_score', 'variogram_score',
    ]
    q1_cols = [
        'G_1', 'G_2', 'G_3', 'G_4', 'G_5', 'G_8', 'g_fit', 'g_heldout',
        'pls_fit', 'pls_heldout', 'residual_acf1_error', 'sample_psd_pcc_h17_32',
        'sample_band_slow4_error', 'sample_band_slow5_error', 'rho_z_mean',
    ]

    for cohort in ('HC', 'MDD'):
        rows = []
        for k in core_cols:
            vals = [float(p['cohorts'][cohort]['cal'][k]) for p in payloads]
            r = {'指标': k}
            for t, v in zip(tags, vals):
                r[t] = v
            r['Mean'] = float(np.mean(vals))
            r['SD'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            r['Mean±SD'] = f'{r["Mean"]:.5f} ± {r["SD"]:.5f}'
            rows.append(r)
        pd.DataFrame(rows).to_csv(tables / f'三种子核心八指标_{cohort}.csv', index=False, encoding='utf-8-sig')

        q1_rows = []
        for k in q1_cols:
            vals_raw = [float(p['cohorts'][cohort]['raw'][k]) for p in payloads]
            vals_cal = [float(p['cohorts'][cohort]['cal'][k]) for p in payloads]
            r = {'指标': k, 'A-E3_Mean': float(np.mean(vals_raw)), 'A-E3_SD': float(np.std(vals_raw, ddof=1)) if len(vals_raw) > 1 else 0.0}
            for t, v in zip(tags, vals_cal):
                r[f'{t}_Cal'] = v
            r['Cal_Mean'] = float(np.mean(vals_cal))
            r['Cal_SD'] = float(np.std(vals_cal, ddof=1)) if len(vals_cal) > 1 else 0.0
            r['Cal减Raw_Mean'] = float(np.mean(np.array(vals_cal) - np.array(vals_raw)))
            q1_rows.append(r)
        for lp in ('rho_u_mean', 'rho_u_std', 'freq_u_mean_hz', 'freq_u_std_hz'):
            vals = [float(p['cohorts'][cohort]['local_params'][lp]) for p in payloads]
            r = {'指标': lp}
            for t, v in zip(tags, vals):
                r[f'{t}_Cal'] = v
            r['Cal_Mean'] = float(np.mean(vals))
            r['Cal_SD'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            q1_rows.append(r)
        pd.DataFrame(q1_rows).to_csv(tables / f'三种子Q1动力学与校准_{cohort}.csv', index=False, encoding='utf-8-sig')

        q2_rows = []
        for k in ('I_diff_pred_cov', 'I_diff_C_lag1', 'I_diff_freq_z', 'I_diff_rho_z', 'ICC_freq_z_median', 'ICC_rho_z_median'):
            vals = [float(p['cohorts'][cohort]['q2'][k]) for p in payloads]
            r = {'指标': k}
            for t, v in zip(tags, vals):
                r[t] = v
            r['Mean'] = float(np.mean(vals))
            r['SD'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            q2_rows.append(r)
        pd.DataFrame(q2_rows).to_csv(tables / f'三种子Q2指纹与信度_{cohort}.csv', index=False, encoding='utf-8-sig')

    q3_rows = []
    for k in ('lag2_DeltaPLS', 'lag1_DeltaPLS'):
        for p in payloads:
            d = p['q3'][k]
            q3_rows.append({'种子': p['seed_tag'], '指标': k, **d})
    q3_df = pd.DataFrame(q3_rows)
    q3_df['q_perm_within_seed'] = np.nan
    for _, idx in q3_df.groupby('种子').groups.items():
        q3_df.loc[idx, 'q_perm_within_seed'] = _bh_fdr(q3_df.loc[idx, 'p_perm'].to_numpy(float))
    q3_df.to_csv(tables / '三种子Q3_DeltaPLS复核.csv', index=False, encoding='utf-8-sig')
    (notes / '三种子汇总摘要.json').write_text(json.dumps({'seeds': tags, 'n_seeds': len(tags)}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'3-seed aggregate complete -> {out_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--inputs', nargs='*', default=[])
    parser.add_argument('--seed_tag', default='Seed-0')
    parser.add_argument('--hc_ckpt', default='')
    parser.add_argument('--mdd_ckpt', default='')
    parser.add_argument('--cal_ref', default='')
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', default='results/NeuroTwin_V9_最终验证/多随机种子验证')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num_samples', type=int, default=24)
    parser.add_argument('--sample_seed', type=int, default=DEFAULT_SAMPLE_SEED)
    args = parser.parse_args()
    if args.aggregate:
        run_aggregate(args)
    else:
        run_single_seed(args)


if __name__ == '__main__':
    main()
