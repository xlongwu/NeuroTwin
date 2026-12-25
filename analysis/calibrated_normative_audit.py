# coding=utf-8
"""Q3 before-vs-after shared damping calibration normative audit + leak-free in-fold CV.

ALWAYS uses the unified HC-train reference vector mu_HC-train^- from
shared_damping_reference.json for HC-train, HC-test, and MDD-test under HC weight.
Checks:
  1. lag 1 & lag 2 DeltaPLS normative deviations (A-E3 vs A-E3-Cal, 10,000 site-preserving perms)
  2. OscFreq Mode_6, 2, 3 (confirm exact invariance under rho_z calibration) & OscRho shift
  3. VN / SMN (and all 7 RSNs) correlations with lag 1/2 DeltaPLS (before vs after)
  4. DMN extreme negative SVR (and Cingulum_Post_R)
  5. Global structured variance common factor (GlobalSVR / SVR_PC1) mediation check
  6. Leak-free 5-fold Stratified CV preprocessing (covariate residualization + z-score
     fit STRICTLY inside each training fold!).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-ae3cal-q3-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from analysis.aal_atlas import load_analysis_atlas
from analysis.temporal_coupling_utils import (
    ALL_LAGS,
    VIEW_DEMO,
    align_metadata,
    load_metadata,
    mapped_cond,
)
from analysis.normative_perturbation_suite import (
    NETWORK_ORDER,
    _collect_subject_means,
    _design_fd,
    _fd_site_test,
    bh_fdr,
    calibration_pvalues,
    fit_reference,
    normative_z,
)
from analysis.shared_damping_val_scan import _batch_param, _cov_from_aux
from analysis.joint_network_temporal_normative import _corr_pair, _partial_resid
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from analysis.prob_eval import _build_cohort_loader_for_ckpt, _load_prob_checkpoint
from main import build_data_loader, forecast_batch
from model import resolve_checkpoint_data_paths
from train.paired_horizon import paired_horizon_log_scores
from train.prob_losses import low_rank_gaussian_nll_per_horizon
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


def _apply_design(mdict: dict, dinfo: dict) -> tuple[np.ndarray, np.ndarray]:
    age_z = (mdict['age'] - dinfo['age_mean']) / max(dinfo['age_sd'], 1e-12)
    fd_z = (mdict['fd'] - dinfo['fd_mean']) / max(dinfo['fd_sd'], 1e-12)
    cols = [np.ones(len(age_z)), age_z, fd_z]
    for s in dinfo['sex_levels'][1:]:
        cols.append((mdict['sex'] == s).astype(float))
    for s in dinfo['site_levels'][1:]:
        cols.append((mdict['sites'] == s).astype(float))
    X = np.column_stack(cols)
    si = np.where(np.isfinite(mdict['sex']), mdict['sex'], -999).astype(int)
    ok = mdict['valid'] & np.isin(mdict['sites'], dinfo['site_levels']) & np.isin(si, dinfo['sex_levels'])
    X[~ok] = np.nan
    return X, ok


def _valid_lag_marginal(nll_h: torch.Tensor, mask: torch.Tensor, lag: int) -> torch.Tensor:
    w = (mask[:, :-lag] > 0) & (mask[:, lag:] > 0)
    wf = w.to(nll_h.dtype)
    num = ((nll_h[:, :-lag] + nll_h[:, lag:]) * 0.5 * wf).sum(1)
    den = wf.sum(1).clamp_min(1.0)
    return torch.where(wf.sum(1) > 0, num / den, torch.full_like(num, float('nan')))


@torch.no_grad()
def extract_cal_analytic_delta_pls(
    model,
    loader,
    owner,
    hc_args,
    hc_bundle: dict,
    mu_neg: list[float],
    alpha: float,
    device: torch.device,
    desc: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute exact subject means & 8-anchor cubes for DeltaPLS_lag* and OscRho under A-E3-Cal (num_samples=0)."""
    max_rho = float(model.cov_head.max_rho)
    a_z = model.cov_head.rho_z_logits.detach().float().to(device)
    shift = -(1.0 - alpha) * torch.tensor(mu_neg, dtype=torch.float32, device=device).unsqueeze(0)

    subj_list = []
    acc = {f'delta_pls_lag{d}': [] for d in ALL_LAGS}
    acc['osc_rho_z'] = []
    acc['osc_rho_z_orig'] = []
    acc['osc_freq_z_hz'] = []
    acc['svr'] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        x, target, mask, _, _ = forecast_batch(batch, device)
        b = x.shape[0]
        cond = mapped_cond(batch, owner, hc_args, hc_bundle, VIEW_DEMO, device)
        mu, aux = model(x, condition=cond, num_samples=0)
        mu = mu.float()
        tgt = target.float()
        cov = _cov_from_aux(aux, b)
        rz_orig = cov['rho_z']
        rz_orig_logit = torch.logit((rz_orig / max_rho).clamp(1e-5, 1.0 - 1e-5))
        rz_cal = max_rho * torch.sigmoid(rz_orig_logit + shift)
        cov_cal = {**cov, 'rho_z': rz_cal}

        nll_h, _ = low_rank_gaussian_nll_per_horizon(mu, tgt, cov['L'], cov['sigma'], per_dim=True)
        sums, counts = paired_horizon_log_scores(mu, tgt, cov_cal, mask, lags=ALL_LAGS, chunk_size=256)
        scores = (sums / counts.clamp_min(1)).masked_fill(counts == 0, float('nan'))
        for j, lag in enumerate(ALL_LAGS):
            marg = _valid_lag_marginal(nll_h, mask, lag)
            acc[f'delta_pls_lag{lag}'].append((scores[:, j] - marg).cpu().numpy().astype(np.float32))

        lr_var = cov['L'].square().sum(-1)
        svr = (lr_var / (lr_var + cov['sigma'].square()).clamp_min(1e-12)).mean(1)
        acc['svr'].append(svr.cpu().numpy().astype(np.float32))
        acc['osc_rho_z'].append(rz_cal.cpu().numpy().astype(np.float32))
        acc['osc_rho_z_orig'].append(rz_orig.cpu().numpy().astype(np.float32))
        acc['osc_freq_z_hz'].append(cov['freq_z_hz'].cpu().numpy().astype(np.float32))
        subj_list.extend([str(s) for s in batch['subj_id']])

    subj_arr = np.asarray(subj_list, dtype=str)
    means, iccs = {}, {}
    uniq = None
    for k, chunks in acc.items():
        arr = np.concatenate(chunks, axis=0)
        if arr.ndim == 1:
            arr = arr[:, None]
        u, cube = anchor_cube(subj_arr, arr)
        uniq = u
        means[k] = cube.mean(1)
        iccs[k] = icc_absolute(cube)
    return uniq, means, iccs


def _leak_free_cv_auc(raw_X: np.ndarray, cov_X_raw: np.ndarray, site_str: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 2024) -> tuple[float, np.ndarray]:
    """Strictly leak-free CV: fit site/age/sex/FD OLS residualizer AND z-scaler ONLY inside each train fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(raw_X, y):
        # Build covariate matrix strictly from train-fold categories/means/stds
        age_tr, fd_tr = cov_X_raw[tr, 0], cov_X_raw[tr, 2]
        am, asd = age_tr.mean(), max(age_tr.std(), 1e-8)
        fm, fsd = fd_tr.mean(), max(fd_tr.std(), 1e-8)
        s_tr = site_str[tr]
        site_lv = sorted(set(s_tr.tolist()))
        sex_lv = sorted(set(cov_X_raw[tr, 1].astype(int).tolist()))

        def _mk_cov(idx):
            cols = [np.ones(len(idx)), (cov_X_raw[idx, 0] - am) / asd, (cov_X_raw[idx, 2] - fm) / fsd]
            for lv in sex_lv[1:]:
                cols.append((cov_X_raw[idx, 1].astype(int) == lv).astype(float))
            for lv in site_lv[1:]:
                cols.append((site_str[idx] == lv).astype(float))
            return np.column_stack(cols)

        Ctr = _mk_cov(tr)
        Cva = _mk_cov(va)
        Xtr_r = np.zeros((len(tr), raw_X.shape[1]), dtype=np.float64)
        Xva_r = np.zeros((len(va), raw_X.shape[1]), dtype=np.float64)
        for j in range(raw_X.shape[1]):
            beta = np.linalg.lstsq(Ctr, raw_X[tr, j], rcond=None)[0]
            Xtr_r[:, j] = raw_X[tr, j] - Ctr @ beta
            Xva_r[:, j] = raw_X[va, j] - Cva @ beta
        mu = Xtr_r.mean(0)
        sd = np.where(Xtr_r.std(0) > 1e-8, Xtr_r.std(0), 1.0)
        Xtr_z = (Xtr_r - mu) / sd
        Xva_z = (Xva_r - mu) / sd
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(Xtr_z, y[tr])
        probs[va] = clf.predict_proba(Xva_z)[:, 1]
    return float(roc_auc_score(y, probs)), probs


def _build_norm_table(tr_m, hc_m, md_m, tr_s, hc_s, md_s, meta_df, rois, nets):
    def _mat(m):
        cols = [
            np.asarray(m['svr'], np.float64),
            np.asarray(m['osc_freq_z_hz'], np.float64),
            np.asarray(m['osc_rho_z'], np.float64),
        ] + [np.asarray(m[f'delta_pls_lag{d}'], np.float64).reshape(-1, 1) for d in ALL_LAGS]
        return np.concatenate(cols, axis=1)

    Y_tr, Y_hc, Y_md = _mat(tr_m), _mat(hc_m), _mat(md_m)
    m_tr = align_metadata(tr_s, meta_df)
    m_hc = align_metadata(hc_s, meta_df)
    m_md = align_metadata(md_s, meta_df)
    X_tr, ok_tr, dinfo = _design_fd(m_tr)
    X_hc, ok_hc = _apply_design(m_hc, dinfo)
    X_md, ok_md = _apply_design(m_md, dinfo)
    coef, scale, _, _ = fit_reference(X_tr[ok_tr], Y_tr[ok_tr])
    Z_hc = normative_z(Y_hc, X_hc, coef, scale)[ok_hc]
    Z_md = normative_z(Y_md, X_md, coef, scale)[ok_md]
    Z_all = np.concatenate([Z_hc, Z_md], axis=0)
    X_all = np.concatenate([X_hc[ok_hc], X_md[ok_md]], axis=0)
    grp = np.concatenate([np.zeros(ok_hc.sum(), int), np.ones(ok_md.sum(), int)])
    sites = np.concatenate([m_hc['sites'][ok_hc], m_md['sites'][ok_md]])
    age = np.concatenate([m_hc['age'][ok_hc], m_md['age'][ok_md]])
    sex = np.concatenate([m_hc['sex'][ok_hc], m_md['sex'][ok_md]])
    fd = np.concatenate([m_hc['fd'][ok_hc], m_md['fd'][ok_md]])
    is_tr2 = np.concatenate([m_hc['is_tr2'][ok_hc], m_md['is_tr2'][ok_md]])
    low_m = np.concatenate([m_hc['low_motion'][ok_hc], m_md['low_motion'][ok_md]])

    n_roi = len(rois)
    Z_svr = Z_all[:, :n_roi]
    Z_freq = Z_all[:, n_roi:n_roi + 8]
    Z_rho = Z_all[:, n_roi + 8:n_roi + 16]
    Z_d = Z_all[:, n_roi + 16:]

    df = pd.DataFrame({
        'Group': grp, 'Age': age, 'Sex': sex, 'FD': fd, 'Site': sites,
        'Is_TR_2s': is_tr2, 'LowMotion': low_m,
        'DeltaPLS_lag1': Z_d[:, 0], 'DeltaPLS_lag2': Z_d[:, 1],
        'DeltaPLS_lag4': Z_d[:, 2], 'DeltaPLS_lag3': Z_d[:, 3],
        'DeltaPLS_lag5': Z_d[:, 4], 'DeltaPLS_lag8': Z_d[:, 5],
        'OscFreq_Mode2': Z_freq[:, 1], 'OscFreq_Mode3': Z_freq[:, 2],
        'OscFreq_Mode5': Z_freq[:, 4], 'OscFreq_Mode6': Z_freq[:, 5],
        'OscFreq_M623_mean': Z_freq[:, [5, 1, 2]].mean(axis=1),
        'OscRho_mean': Z_rho.mean(axis=1),
        'GlobalSVR': Z_svr.mean(axis=1),
    })
    net_svr_mat = []
    for net in NETWORK_ORDER:
        v = Z_svr[:, nets == net].mean(axis=1)
        df[f'NetSVR_{net}'] = v
        net_svr_mat.append(v)
    net_svr_mat = np.column_stack(net_svr_mat)
    # PC1 of 7-RSN SVR (global structured variance common factor)
    pca1 = PCA(n_components=1).fit(net_svr_mat)
    pc1 = pca1.transform(net_svr_mat)[:, 0]
    if np.corrcoef(pc1, df['GlobalSVR'])[0, 1] < 0:
        pc1 = -pc1
    df['SVR_PC1'] = pc1
    df['DMN_ExtremeNeg'] = (df['NetSVR_DMN'] < -1.96).astype(int)
    pcc_i = int(np.where(rois == 'Cingulum_Post_R')[0][0])
    df['ROI_Cingulum_Post_R_SVR'] = Z_svr[:, pcc_i]
    raw_meta = np.column_stack([age, sex, fd])
    return df, X_all, Z_hc, float(pca1.explained_variance_ratio_[0]), raw_meta, sites, grp


def _norm_dev_rows(df, X_all, sites, grp, icc_hc, icc_md, tag: str, cols_spec):
    rows = []
    for col, lbl, ih, im in cols_spec:
        y = df[col].to_numpy(float)
        res = _fd_site_test(grp, y, X_all, sites, permutations=10000, seed=2024)
        # TR=2.0s & low-motion sensitivities
        m_tr2 = df['Is_TR_2s'].to_numpy(bool)
        m_lm = df['LowMotion'].to_numpy(bool)
        r_tr2 = _fd_site_test(grp[m_tr2], y[m_tr2], X_all[m_tr2], sites[m_tr2], permutations=2000, seed=2025)
        r_lm = _fd_site_test(grp[m_lm], y[m_lm], X_all[m_lm], sites[m_lm], permutations=2000, seed=2026)
        rows.append({
            '模型': tag, '指标': lbl,
            'HC均值': float(y[grp == 0].mean()), 'MDD均值': float(y[grp == 1].mean()),
            '组差_MDD减HC': float(y[grp == 1].mean() - y[grp == 0].mean()),
            '偏相关r': float(np.asarray(res['r']).reshape(-1)[0]),
            'p_perm': float(np.asarray(res['p']).reshape(-1)[0]),
            'TR2s_p': float(np.asarray(r_tr2['p']).reshape(-1)[0]),
            '低头动_p': float(np.asarray(r_lm['p']).reshape(-1)[0]),
            'HC_ICC': float(ih), 'MDD_ICC': float(im),
        })
    return rows


def _make_figure(out_pdf: Path, dev_df: pd.DataFrame, glob_df: pd.DataFrame, cv_df: pd.DataFrame) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=180)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.10, wspace=0.30, hspace=0.36)
    fig.suptitle('A-E3 vs A-E3-Cal Q3 校准前后复核（统一 HC-train 参考 + 严格折内 CV）', fontsize=13.2, fontweight='bold')

    # (A) Core normative deviations (group diff MDD-HC)
    ax = axes[0, 0]
    items = ['lag1 ΔPLS', 'lag2 ΔPLS', 'OscFreq M6', 'OscFreq M2', 'OscFreq M3', 'DMN SVR']
    x = np.arange(len(items))
    w = 0.36
    v0 = [float(dev_df[(dev_df['模型'] == 'A-E3') & (dev_df['指标'] == k)]['组差_MDD减HC'].iloc[0]) for k in items]
    v1 = [float(dev_df[(dev_df['模型'] == 'A-E3-Cal') & (dev_df['指标'] == k)]['组差_MDD减HC'].iloc[0]) for k in items]
    ax.bar(x - w/2, v0, width=w, color='#ff7f0e', label='A-E3')
    ax.bar(x + w/2, v1, width=w, color='#1f77b4', label='A-E3-Cal')
    ax.axhline(0.0, color='#333333', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(items, fontsize=8, rotation=16)
    ax.set_ylabel('常模 z 组差 (MDD - HC)')
    ax.set_title('(A) 核心常模偏离对比（校准前后）', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.2)

    # (B) VN/SMN/DMN correlations with lag1/lag2 before vs after controlling GlobalSVR/SVR_PC1
    ax = axes[0, 1]
    sub_g = glob_df[(glob_df['模型'] == 'A-E3-Cal') & (glob_df['样本口径'] == 'MDD_控协变量')]
    nets_p = ['NetSVR_VN', 'NetSVR_SMN', 'NetSVR_DMN']
    nlabs = ['VN SVR', 'SMN SVR', 'DMN SVR']
    xg = np.arange(len(nets_p))
    for off, col_k, lbl, color in (
        (-w/2, 'r_不控SVR_PC1', '不控全局 SVR_PC1', '#1f77b4'),
        (w/2, 'r_控SVR_PC1', '控全局 SVR_PC1 后', '#d62728'),
    ):
        vals = [float(sub_g[(sub_g['时间指标'] == 'DeltaPLS_lag2') & (sub_g['网络'] == n)][col_k].iloc[0]) for n in nets_p]
        ax.bar(xg + off, vals, width=w, color=color, label=lbl)
        for i, v in enumerate(vals):
            ax.text(i + off, v + (0.01 if v >= 0 else -0.025), f'{v:+.2f}', ha='center', fontsize=7.5)
    ax.axhline(0.0, color='#333333', linewidth=0.8)
    ax.set_xticks(xg)
    ax.set_xticklabels(nlabs, fontsize=9)
    ax.set_ylim(-0.30, 0.14)
    ax.set_ylabel('MDD 偏相关 r（与 lag2 ΔPLS）')
    ax.set_title('(B) A-E3-Cal: 控全局 SVR 共同因子前后', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8)

    # (C) Leak-free in-fold CV AUC: single & full & leave-one-out
    ax = axes[1, 0]
    sub_c = cv_df[cv_df['模型'] == 'A-E3-Cal'].copy()
    sub_c = sub_c.sort_values('去一法delta_AUC', ascending=True)
    cols_c = ['#d62728' if v > 0 else '#7f7f7f' for v in sub_c['去一法delta_AUC']]
    ax.barh(range(len(sub_c)), sub_c['去一法delta_AUC'], color=cols_c, alpha=0.88)
    ax.set_yticks(range(len(sub_c)))
    ax.set_yticklabels(sub_c['指标名称'], fontsize=8.5)
    ax.axvline(0.0, color='#333333', linewidth=0.8)
    ax.set_xlabel('严格折内 5 折 CV 去一法 delta_AUC')
    ax.set_title(f'(C) A-E3-Cal 折内 CV (联合 AUC={sub_c["联合AUC_折内5折"].iloc[0]:.4f})', fontsize=10.5)
    ax.grid(axis='x', alpha=0.25)

    # (D) Leak-free CV AUC comparison A-E3 vs A-E3-Cal
    ax = axes[1, 1]
    labels_d = ['lag1 ΔPLS', 'lag2 ΔPLS', 'OscFreq M6', 'OscFreq M2', 'OscFreq M3', 'DMN SVR', '6项联合']
    x_d = np.arange(len(labels_d))
    def _aucs(tag):
        sc = cv_df[cv_df['模型'] == tag]
        vals = [float(sc[sc['指标名称'] == l]['单指标AUC_折内5折'].iloc[0]) for l in labels_d[:-1]]
        vals.append(float(sc['联合AUC_折内5折'].iloc[0]))
        return vals
    a0, a1 = _aucs('A-E3'), _aucs('A-E3-Cal')
    ax.bar(x_d - w/2, a0, width=w, color='#ff7f0e', label='A-E3')
    ax.bar(x_d + w/2, a1, width=w, color='#1f77b4', label='A-E3-Cal')
    ax.axhline(0.5, color='#111111', linestyle='--', linewidth=0.8)
    ax.set_xticks(x_d)
    ax.set_xticklabels(labels_d, fontsize=7.6, rotation=18)
    ax.set_ylim(0.46, 0.65)
    ax.set_ylabel('严格折内 5 折 ROC-AUC')
    ax.set_title('(D) 折内无泄漏 CV 诊断 AUC（校准前后）', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.2)

    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cal_json', type=Path, default=Path('checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json'))
    parser.add_argument('--hc_ckpt', '--e3_hc_ckpt', dest='hc_ckpt',
                        default='checkpoints/NeuroTwin_V9/HC/pretrain_best.pt')
    parser.add_argument('--mdd_ckpt', '--e3_mdd_ckpt', dest='mdd_ckpt',
                        default='checkpoints/NeuroTwin_V9/MDD/finetune_best.pt')
    parser.add_argument('--alpha', type=float, default=None, help='覆盖校准 JSON 中的推荐 alpha')
    parser.add_argument('--local_osc_dir', '--e3_dir', dest='local_osc_dir', type=Path,
                        default=Path('results/Astra消融_E3_局域复振子/机制与可解释性分析'))
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/Q3校准前后复核_A-E3-Cal'))
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()

    cal = json.loads(args.cal_json.read_text())
    alpha = float(cal['推荐alpha'] if args.alpha is None else args.alpha)
    mu_neg_hc = cal['参考向量']['HC-train']['mu_neg']  # UNIFIED HC-train reference!

    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    rois = atlas['micro命名'].astype(str).to_numpy()
    nets = atlas['对应网络'].astype(str).to_numpy()
    meta_df = load_metadata(args.data_root)

    # 1. Load cached local-oscillator HC-weight subject means & ICCs
    core = args.local_osc_dir / '中间产物/核心特征'
    spec = ['svr', 'osc_freq_z_hz', 'osc_rho_z'] + [f'delta_pls_lag{d}' for d in ALL_LAGS]
    tr_s, tr_e3 = _collect_subject_means(core / 'astra_HC权重_HC_train', spec)
    hc_s, hc_e3 = _collect_subject_means(core / 'astra_HC权重_HC_test', spec)
    md_s, md_e3 = _collect_subject_means(core / 'astra_HC权重_MDD_test', spec)

    # 2. Extract exact calibrated analytic DeltaPLS & OscRho under unified HC-train reference
    hc_model, hc_args, hc_bundle, _ = _load_prob_checkpoint(args.hc_ckpt, device)
    _, mdd_args, mdd_bundle, _ = _load_prob_checkpoint(args.mdd_ckpt, device)
    resolve_checkpoint_data_paths(hc_args, data_root=args.data_root)
    hc_owner = build_data_loader(hc_args, base_stats=ConditionStats.from_dict(schema_for(hc_args.condition_group), hc_bundle['stats']), inherit_all=True)
    mdd_test_ldr, mdd_owner, _ = _build_cohort_loader_for_ckpt(mdd_args, mdd_bundle, 'test', args.data_root)

    tr_sc, tr_cal, tr_icc = extract_cal_analytic_delta_pls(hc_model, hc_owner.get_train(), hc_owner, hc_args, hc_bundle, mu_neg_hc, alpha, device, 'Q3Cal[HC_train]')
    hc_sc, hc_cal, hc_icc = extract_cal_analytic_delta_pls(hc_model, hc_owner.get_test(), hc_owner, hc_args, hc_bundle, mu_neg_hc, alpha, device, 'Q3Cal[HC_test]')
    md_sc, md_cal, md_icc = extract_cal_analytic_delta_pls(hc_model, mdd_test_ldr, mdd_owner, hc_args, hc_bundle, mu_neg_hc, alpha, device, 'Q3Cal[MDD_test]')
    assert np.array_equal(tr_s, tr_sc) and np.array_equal(hc_s, hc_sc) and np.array_equal(md_s, md_sc), 'Subject alignment mismatch!'

    # Verify exact invariance of SVR and OscFreq
    svr_diff = float(np.max(np.abs(hc_cal['svr'] - hc_e3['svr'])))
    freq_diff = float(np.max(np.abs(hc_cal['osc_freq_z_hz'] - hc_e3['osc_freq_z_hz'])))
    print(f'[Invariance check] max|dSVR|={svr_diff:.2e}, max|dFreq|={freq_diff:.2e}', flush=True)

    # Also compute A-E3 ICCs for lag1/lag2/freq from cached arrays
    from analysis.normative_perturbation_suite import load_merged_keys
    def _icc_from_cache(folder, key):
        m = load_merged_keys(folder, ['anchor_subjects', key])
        v = np.asarray(m[key], np.float64)
        if v.ndim == 1:
            v = v[:, None]
        _, cube = anchor_cube(m['anchor_subjects'].astype(str), v)
        return icc_absolute(cube)

    e3_hc_icc_l1 = float(_icc_from_cache(core / 'astra_HC权重_HC_test', 'delta_pls_lag1')[0])
    e3_md_icc_l1 = float(_icc_from_cache(core / 'astra_HC权重_MDD_test', 'delta_pls_lag1')[0])
    e3_hc_icc_l2 = float(_icc_from_cache(core / 'astra_HC权重_HC_test', 'delta_pls_lag2')[0])
    e3_md_icc_l2 = float(_icc_from_cache(core / 'astra_HC权重_MDD_test', 'delta_pls_lag2')[0])

    # Build normative DataFrames
    df_e3, X_all, _, pc1_var_e3, raw_meta, sites, grp = _build_norm_table(tr_e3, hc_e3, md_e3, tr_s, hc_s, md_s, meta_df, rois, nets)
    df_cal, _, _, pc1_var_cal, _, _, _ = _build_norm_table(tr_cal, hc_cal, md_cal, tr_sc, hc_sc, md_sc, meta_df, rois, nets)

    # 3. Normative deviations before vs after (lag1, lag2, OscFreq M6/2/3, DMN SVR, OscRho_mean)
    dev_rows = []
    cols_e3 = [
        ('DeltaPLS_lag1', 'lag1 ΔPLS', e3_hc_icc_l1, e3_md_icc_l1),
        ('DeltaPLS_lag2', 'lag2 ΔPLS', e3_hc_icc_l2, e3_md_icc_l2),
        ('OscFreq_Mode6', 'OscFreq M6', float('nan'), float('nan')),
        ('OscFreq_Mode2', 'OscFreq M2', float('nan'), float('nan')),
        ('OscFreq_Mode3', 'OscFreq M3', float('nan'), float('nan')),
        ('NetSVR_DMN', 'DMN SVR', float('nan'), float('nan')),
        ('OscRho_mean', 'OscRho 均值', float('nan'), float('nan')),
    ]
    cols_cal = [
        ('DeltaPLS_lag1', 'lag1 ΔPLS', float(hc_icc['delta_pls_lag1'][0]), float(md_icc['delta_pls_lag1'][0])),
        ('DeltaPLS_lag2', 'lag2 ΔPLS', float(hc_icc['delta_pls_lag2'][0]), float(md_icc['delta_pls_lag2'][0])),
        ('OscFreq_Mode6', 'OscFreq M6', float(hc_icc['osc_freq_z_hz'][5]), float(md_icc['osc_freq_z_hz'][5])),
        ('OscFreq_Mode2', 'OscFreq M2', float(hc_icc['osc_freq_z_hz'][1]), float(md_icc['osc_freq_z_hz'][1])),
        ('OscFreq_Mode3', 'OscFreq M3', float(hc_icc['osc_freq_z_hz'][2]), float(md_icc['osc_freq_z_hz'][2])),
        ('NetSVR_DMN', 'DMN SVR', float(np.median(hc_icc['svr'][nets == 'DMN'])), float(np.median(md_icc['svr'][nets == 'DMN']))),
        ('OscRho_mean', 'OscRho 均值', float(np.median(hc_icc['osc_rho_z'])), float(np.median(md_icc['osc_rho_z']))),
    ]
    # fill E3 freq/rho/DMN ICC cleanly
    cols_e3[2] = ('OscFreq_Mode6', 'OscFreq M6', cols_cal[2][2], cols_cal[2][3])
    cols_e3[3] = ('OscFreq_Mode2', 'OscFreq M2', cols_cal[3][2], cols_cal[3][3])
    cols_e3[4] = ('OscFreq_Mode3', 'OscFreq M3', cols_cal[4][2], cols_cal[4][3])
    cols_e3[5] = ('NetSVR_DMN', 'DMN SVR', cols_cal[5][2], cols_cal[5][3])
    cols_e3[6] = ('OscRho_mean', 'OscRho 均值', float(np.median(_icc_from_cache(core / 'astra_HC权重_HC_test', 'osc_rho_z'))), float(np.median(_icc_from_cache(core / 'astra_HC权重_MDD_test', 'osc_rho_z'))))

    dev_rows.extend(_norm_dev_rows(df_e3, X_all, sites, grp, None, None, 'A-E3', cols_e3))
    dev_rows.extend(_norm_dev_rows(df_cal, X_all, sites, grp, None, None, 'A-E3-Cal', cols_cal))
    dev_df = pd.DataFrame(dev_rows)
    dev_df.to_csv(tables / 'Q3_校准前后常模偏离对比.csv', index=False, encoding='utf-8-sig')

    # 4. Global structured variance common factor (SVR_PC1) mediation check
    glob_rows = []
    for tag, dframe in (('A-E3', df_e3), ('A-E3-Cal', df_cal)):
        for scope, msk in (('All_控协变量', np.ones(len(dframe), bool)), ('MDD_控协变量', grp == 1)):
            Xs = X_all[msk]
            keep_c = [0, 1, 2] + [c for c in range(3, Xs.shape[1]) if Xs[:, c].std() > 0]
            Xs = Xs[:, keep_c]
            pc1 = dframe.loc[msk, 'SVR_PC1'].to_numpy(float)
            Xs_pc = np.column_stack([Xs, pc1])
            for tv in ('DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_M623_mean'):
                y0 = _partial_resid(dframe.loc[msk, tv].to_numpy(float), Xs)
                y1 = _partial_resid(dframe.loc[msk, tv].to_numpy(float), Xs_pc)
                for net in ('NetSVR_VN', 'NetSVR_SMN', 'NetSVR_DMN', 'NetSVR_DAN', 'NetSVR_LN', 'NetSVR_SN', 'NetSVR_FN'):
                    n0 = _partial_resid(dframe.loc[msk, net].to_numpy(float), Xs)
                    n1 = _partial_resid(dframe.loc[msk, net].to_numpy(float), Xs_pc)
                    r0, p0, n_obs = _corr_pair(y0, n0)
                    r1, p1, _ = _corr_pair(y1, n1)
                    glob_rows.append({
                        '模型': tag, '样本口径': scope, '时间指标': tv, '网络': net,
                        'r_不控SVR_PC1': r0, 'p_不控SVR_PC1': p0,
                        'r_控SVR_PC1': r1, 'p_控SVR_PC1': p1,
                        'SVR_PC1解释方差': pc1_var_e3, '被试数': n_obs,
                    })
    glob_df = pd.DataFrame(glob_rows)
    glob_df.to_csv(tables / '全脑SVR共同因子控制分析.csv', index=False, encoding='utf-8-sig')

    # 5. Strictly leak-free 5-fold Stratified CV (in-fold residualization + standardization)
    sig_cols = [
        ('DeltaPLS_lag1', 'lag1 ΔPLS'),
        ('DeltaPLS_lag2', 'lag2 ΔPLS'),
        ('OscFreq_Mode6', 'OscFreq M6'),
        ('OscFreq_Mode2', 'OscFreq M2'),
        ('OscFreq_Mode3', 'OscFreq M3'),
        ('NetSVR_DMN', 'DMN SVR'),
    ]
    cv_rows = []
    for tag, dframe in (('A-E3', df_e3), ('A-E3-Cal', df_cal)):
        raw_X = np.column_stack([dframe[c].to_numpy(float) for c, _ in sig_cols])
        auc_full, _ = _leak_free_cv_auc(raw_X, raw_meta, sites, grp)
        for j, (ck, clbl) in enumerate(sig_cols):
            keep = [i for i in range(len(sig_cols)) if i != j]
            auc_drop, _ = _leak_free_cv_auc(raw_X[:, keep], raw_meta, sites, grp)
            auc_s, _ = _leak_free_cv_auc(raw_X[:, [j]], raw_meta, sites, grp)
            cv_rows.append({
                '模型': tag, '指标': ck, '指标名称': clbl,
                '单指标AUC_折内5折': auc_s,
                '联合AUC_折内5折': auc_full,
                '去一法delta_AUC': auc_full - auc_drop,
            })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(tables / '折内无泄漏CV诊断预测.csv', index=False, encoding='utf-8-sig')

    _make_figure(figs / '图1_Q3校准前后复核与折内CV.pdf', dev_df, glob_df, cv_df)
    (notes / 'Q3复核协议.json').write_text(json.dumps({
        '任务': 'Task B Q3 校准前后复核 + 折内无泄漏 CV',
        '统一参考': 'HC-train (mu_HC-train^-)',
        'alpha': alpha,
        '不变性核查': {'max_abs_dSVR': svr_diff, 'max_abs_dFreq': freq_diff},
        'SVR_PC1解释方差': pc1_var_e3,
        'CV修复': 'Age/Sex/Site/FD OLS 残差化与均值/标准差标准化全部严格限制在训练折内拟合，避免验证折信息泄漏',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Task B (Q3 before/after A-E3-Cal) complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
