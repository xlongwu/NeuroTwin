# coding=utf-8
"""Joint network-temporal dynamics normative analysis for the local-oscillator model (CPU-only, cached features).

Examines the four focal MDD normative deviations:
  1. lag 1 DeltaPLS normative z-score
  2. lag 2 DeltaPLS normative z-score
  3. Three negative-control-passing OscFreq shifts (Mode_6, Mode_2, Mode_3; Mode_5 sensitivity)
  4. DMN extreme negative SVR (plus all 7 RSNs & 116 ROIs for spatial localization)
Answers whether MDD's short-range temporal dependence abnormality links to structured
fluctuation abnormality (SVR) in specific networks, or represents independent dimensions.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-q3-joint-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from analysis.aal_atlas import load_analysis_atlas
from analysis.temporal_coupling_utils import align_metadata, load_metadata
from analysis.normative_perturbation_suite import (
    ALL_LAGS, NETWORK_ORDER, _collect_subject_means, _design_fd, bh_fdr, fit_reference, normative_z,
)

os.environ.setdefault('OMP_NUM_THREADS', '4')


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


def _partial_resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    r = np.full_like(y, np.nan, dtype=np.float64)
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    r[ok] = y[ok] - X[ok] @ beta
    return r


def _corr_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 6 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return float('nan'), float('nan'), n
    r, p = stats.pearsonr(a[ok], b[ok])
    return float(r), float(p), n


def _site_eta2(vals: np.ndarray, sites: np.ndarray) -> float:
    ok = np.isfinite(vals)
    v, s = vals[ok], sites[ok]
    grand = v.mean()
    ss_tot = float(np.square(v - grand).sum())
    if ss_tot <= 1e-12:
        return float('nan')
    ss_bet = sum(float((s == st).sum() * (v[s == st].mean() - grand) ** 2) for st in set(s.tolist()))
    return ss_bet / ss_tot


def _cv_auc(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 2024) -> float:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X[tr], y[tr])
        probs[va] = clf.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, probs))


def _load_norm_z_df(out_root: Path, data_root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    atlas = load_analysis_atlas(data_root / 'AAL116.xlsx')
    rois = atlas['micro命名'].astype(str).to_numpy()
    nets = atlas['对应网络'].astype(str).to_numpy()
    meta = load_metadata(data_root)
    core = out_root / '中间产物/核心特征'
    spec = ['svr', 'sigma_sq', 'struct_var', 'osc_freq_z_hz', 'osc_rho_z'] + [f'delta_pls_lag{d}' for d in ALL_LAGS]
    tr_s, tr_m = _collect_subject_means(core / 'astra_HC权重_HC_train', spec)
    hc_s, hc_m = _collect_subject_means(core / 'astra_HC权重_HC_test', spec)
    md_s, md_m = _collect_subject_means(core / 'astra_HC权重_MDD_test', spec)

    def _mat(m):
        cols, names = [], []
        for k in ('svr', 'sigma_sq', 'struct_var', 'osc_freq_z_hz', 'osc_rho_z'):
            arr = np.asarray(m[k], np.float64)
            cols.append(arr)
            for j in range(arr.shape[1]):
                names.append(f'{k}__{j}')
        for d in ALL_LAGS:
            arr = np.asarray(m[f'delta_pls_lag{d}'], np.float64).reshape(-1, 1)
            cols.append(arr)
            names.append(f'delta_pls_lag{d}__0')
        return np.concatenate(cols, axis=1), names

    Y_tr, fnames = _mat(tr_m)
    Y_hc, _ = _mat(hc_m)
    Y_md, _ = _mat(md_m)
    meta_tr = align_metadata(tr_s, meta)
    meta_hc = align_metadata(hc_s, meta)
    meta_md = align_metadata(md_s, meta)
    X_tr, ok_tr, dinfo = _design_fd(meta_tr)

    def _apply_design(mdict):
        age_z = (mdict['age'] - dinfo['age_mean']) / dinfo['age_sd']
        fd_z = (mdict['fd'] - dinfo['fd_mean']) / dinfo['fd_sd']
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

    X_hc, ok_hc = _apply_design(meta_hc)
    X_md, ok_md = _apply_design(meta_md)
    coef, scale, _, col_ok = fit_reference(X_tr[ok_tr], Y_tr[ok_tr])
    Z_hc = normative_z(Y_hc, X_hc, coef, scale)
    Z_md = normative_z(Y_md, X_md, coef, scale)
    Z_all = np.concatenate([Z_hc[ok_hc], Z_md[ok_md]], axis=0)
    X_all = np.concatenate([X_hc[ok_hc], X_md[ok_md]], axis=0)
    idx_map = {n: i for i, n in enumerate(fnames)}

    def _combine(m_hc, m_md, key):
        return np.concatenate([mdict[key][ok] for mdict, ok in ((meta_hc, ok_hc), (meta_md, ok_md))])

    df = pd.DataFrame({
        'Subject_ID': np.concatenate([hc_s[ok_hc], md_s[ok_md]]),
        'Group': np.concatenate([np.zeros(ok_hc.sum(), int), np.ones(ok_md.sum(), int)]),
        'Age': _combine(meta_hc, meta_md, 'age'),
        'Sex': _combine(meta_hc, meta_md, 'sex'),
        'FD': _combine(meta_hc, meta_md, 'fd'),
        'Site': _combine(meta_hc, meta_md, 'sites'),
        'Is_TR_2s': _combine(meta_hc, meta_md, 'is_tr2'),
        'LowMotion': _combine(meta_hc, meta_md, 'low_motion'),
        'DeltaPLS_lag1': Z_all[:, idx_map['delta_pls_lag1__0']],
        'DeltaPLS_lag2': Z_all[:, idx_map['delta_pls_lag2__0']],
        'DeltaPLS_lag3': Z_all[:, idx_map['delta_pls_lag3__0']],
        'DeltaPLS_lag4': Z_all[:, idx_map['delta_pls_lag4__0']],
        'OscFreq_Mode2': Z_all[:, idx_map['osc_freq_z_hz__1']],
        'OscFreq_Mode3': Z_all[:, idx_map['osc_freq_z_hz__2']],
        'OscFreq_Mode5': Z_all[:, idx_map['osc_freq_z_hz__4']],
        'OscFreq_Mode6': Z_all[:, idx_map['osc_freq_z_hz__5']],
        'OscRho_Mode1': Z_all[:, idx_map['osc_rho_z__0']],
        'OscRho_Mode4': Z_all[:, idx_map['osc_rho_z__3']],
    })
    df['OscFreq_M623_mean'] = df[['OscFreq_Mode6', 'OscFreq_Mode2', 'OscFreq_Mode3']].mean(axis=1)
    # 7 RSN SVR / sigma_sq / struct_var (mean across ROI z-scores in each network)
    svr_cols = [idx_map[f'svr__{i}'] for i in range(len(rois))]
    sig_cols = [idx_map[f'sigma_sq__{i}'] for i in range(len(rois))]
    str_cols = [idx_map[f'struct_var__{i}'] for i in range(len(rois))]
    Z_svr = Z_all[:, svr_cols]
    for net in NETWORK_ORDER:
        sel = nets == net
        df[f'NetSVR_{net}'] = Z_svr[:, sel].mean(axis=1)
        df[f'NetSigma2_{net}'] = Z_all[:, sig_cols][:, sel].mean(axis=1)
        df[f'NetStructVar_{net}'] = Z_all[:, str_cols][:, sel].mean(axis=1)
    df['GlobalSVR'] = Z_svr.mean(axis=1)
    df['Other6SVR'] = Z_svr[:, nets != 'DMN'].mean(axis=1)
    pcc_r_idx = int(np.where(rois == 'Cingulum_Post_R')[0][0])
    df['ROI_Cingulum_Post_R_SVR'] = Z_svr[:, pcc_r_idx]
    df['DMN_ExtremeNeg_Flag'] = (df['NetSVR_DMN'] < -1.96).astype(int)
    return df, Z_svr, rois, nets


def _make_figure(out_pdf: Path, corr_df: pd.DataFrame, net_df: pd.DataFrame, diag_df: pd.DataFrame, reg_df: pd.DataFrame) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.10, wspace=0.34, hspace=0.36)
    fig.suptitle('A-E3 Q3 网络与时间动力学联合分析（独立测试集 HC=216, MDD=249）', fontsize=13.5, fontweight='bold')

    # (A) Within-subject partial r matrix (All, covariate-controlled)
    ax = axes[0, 0]
    vars_a = ['DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_Mode6', 'OscFreq_Mode2', 'OscFreq_Mode3', 'NetSVR_DMN', 'ROI_Cingulum_Post_R_SVR']
    short_a = ['lag1 ΔPLS', 'lag2 ΔPLS', 'Freq M6', 'Freq M2', 'Freq M3', 'DMN SVR', 'PCC_R SVR']
    mat = np.eye(len(vars_a))
    qmat = np.ones((len(vars_a), len(vars_a)))
    sub_c = corr_df[corr_df['样本口径'] == 'All_控协变量']
    for _, r in sub_c.iterrows():
        if r['变量A'] in vars_a and r['变量B'] in vars_a:
            ia, ib = vars_a.index(r['变量A']), vars_a.index(r['变量B'])
            mat[ia, ib] = mat[ib, ia] = float(r['r'])
            qmat[ia, ib] = qmat[ib, ia] = float(r['BH_q'])
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-0.8, vmax=0.8)
    ax.set_xticks(range(len(short_a)))
    ax.set_yticks(range(len(short_a)))
    ax.set_xticklabels(short_a, fontsize=8, rotation=24, ha='right')
    ax.set_yticklabels(short_a, fontsize=8)
    ax.set_title('(A) 四项核心异常被试内偏相关（All 控协变量）', fontsize=10.5)
    for i in range(len(vars_a)):
        for j in range(len(vars_a)):
            if i == j:
                txt = '1.00'
                tc = 'white'
            else:
                star = '*' if qmat[i, j] < 0.05 else ''
                txt = f'{mat[i, j]:+.2f}{star}'
                tc = 'white' if abs(mat[i, j]) > 0.45 else '#111111'
            ax.text(j, i, txt, ha='center', va='center', fontsize=7, color=tc)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # (B) Temporal markers vs 7-RSN SVR (MDD)
    ax = axes[0, 1]
    t_vars = ['DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_M623_mean']
    t_lbls = ['lag1 ΔPLS', 'lag2 ΔPLS', 'Freq M6/2/3均值']
    sub_n = net_df[net_df['样本口径'] == 'MDD_控协变量']
    mat_n = np.zeros((len(t_vars), len(NETWORK_ORDER)))
    qn = np.ones_like(mat_n)
    for i, tv in enumerate(t_vars):
        for j, net in enumerate(NETWORK_ORDER):
            rr = sub_n[(sub_n['时间指标'] == tv) & (sub_n['网络或ROI'] == f'NetSVR_{net}')]
            if not rr.empty:
                mat_n[i, j] = float(rr['r'].iloc[0])
                qn[i, j] = float(rr['BH_q'].iloc[0])
    im2 = ax.imshow(mat_n, cmap='RdBu_r', vmin=-0.5, vmax=0.5, aspect='auto')
    ax.set_xticks(range(len(NETWORK_ORDER)))
    ax.set_xticklabels(NETWORK_ORDER, fontsize=8.5)
    ax.set_yticks(range(len(t_lbls)))
    ax.set_yticklabels(t_lbls, fontsize=8.5)
    ax.set_title('(B) MDD 内时间异常与 7-RSN SVR 关联', fontsize=10.5)
    for i in range(len(t_vars)):
        for j in range(len(NETWORK_ORDER)):
            star = '*' if qn[i, j] < 0.05 else ''
            tc = 'white' if abs(mat_n[i, j]) > 0.30 else '#111111'
            ax.text(j, i, f'{mat_n[i, j]:+.2f}{star}', ha='center', va='center', fontsize=8, color=tc)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)

    # (C) Independent diagnosis contribution (standardized logit beta & p)
    ax = axes[1, 0]
    sub_d = diag_df[diag_df['模型'] == '联合模型_控协变量'].copy()
    sub_d = sub_d.sort_values('标准化beta')
    cols_d = ['#d62728' if p < 0.05 else '#7f7f7f' for p in sub_d['p_wald']]
    ax.barh(range(len(sub_d)), sub_d['标准化beta'], color=cols_d, alpha=0.88)
    ax.set_yticks(range(len(sub_d)))
    ax.set_yticklabels(sub_d['指标名称'], fontsize=8.5)
    ax.axvline(0.0, color='#333333', linewidth=0.9)
    ax.set_xlabel('标准化 Logistic 回归系数 beta（控 Age/Sex/Site/FD）')
    ax.set_title('(C) 诊断预测独立贡献（红: Wald p<0.05）', fontsize=10.5)
    ax.grid(axis='x', alpha=0.25)
    for i, (_, r) in enumerate(sub_d.iterrows()):
        x_t = r['标准化beta'] + (0.015 if r['标准化beta'] >= 0 else -0.015)
        ha = 'left' if r['标准化beta'] >= 0 else 'right'
        ax.text(x_t, i, f'p={r["p_wald"]:.3f}', va='center', ha=ha, fontsize=7.2)
    xlim = max(abs(float(sub_d['标准化beta'].min())), abs(float(sub_d['标准化beta'].max()))) + 0.16
    ax.set_xlim(-xlim, xlim)

    # (D) Semi-partial R2 explaining lag1 & lag2 DeltaPLS
    ax = axes[1, 1]
    targets = ['DeltaPLS_lag1', 'DeltaPLS_lag2']
    preds = ['OscFreq_M623_mean', 'NetSVR_DMN', 'Other6SVR', 'Group']
    plabs = ['Freq M6/2/3', 'DMN SVR', '其余6网 SVR', 'MDD 诊断']
    xp = np.arange(len(preds))
    w = 0.35
    for off, tgt, lbl, col in ((-w/2, 'DeltaPLS_lag1', '解释 lag1 ΔPLS', '#1f77b4'), (w/2, 'DeltaPLS_lag2', '解释 lag2 ΔPLS', '#ff7f0e')):
        vals = []
        for pr in preds:
            rr = reg_df[(reg_df['因变量'] == tgt) & (reg_df['自变量'] == pr)]
            vals.append(float(rr['半偏R2'].iloc[0]) if not rr.empty else 0.0)
        ax.bar(xp + off, vals, width=w, color=col, label=lbl)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.002, f'{v:.3f}', ha='center', fontsize=6.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs, fontsize=8.5)
    ax.set_ylabel('半偏 R²（控 Age/Sex/Site/FD）')
    ax.set_title('(D) 预测 lag1 / lag2 ΔPLS 的独立方差贡献', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local_osc_dir', '--e3_out_dir', dest='local_osc_dir', type=Path,
                        default=Path('results/Astra消融_E3_局域复振子/机制与可解释性分析'))
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/Q3网络与时间动力学联合分析'))
    args = parser.parse_args()

    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    df, Z_svr, rois, nets = _load_norm_z_df(args.local_osc_dir, Path(args.data_root))
    sites = df['Site'].astype(str).to_numpy()
    site_dummies = pd.get_dummies(df['Site'].astype(str), drop_first=True, dtype=float).to_numpy()
    cov_X = np.column_stack([
        np.ones(len(df)),
        (df['Age'].to_numpy() - df['Age'].mean()) / max(df['Age'].std(), 1e-8),
        (df['Sex'].to_numpy() - df['Sex'].mean()) / max(df['Sex'].std(), 1e-8),
        (df['FD'].to_numpy() - df['FD'].mean()) / max(df['FD'].std(), 1e-8),
        site_dummies,
    ])
    cov_X_nosite = cov_X[:, :4]

    # 1. Within-subject correlations among focal signals
    focal = ['DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_Mode6', 'OscFreq_Mode2', 'OscFreq_Mode3',
             'OscFreq_Mode5', 'OscFreq_M623_mean', 'NetSVR_DMN', 'ROI_Cingulum_Post_R_SVR']
    corr_rows = []
    for scope, mask, use_res in (
        ('All_原始', np.ones(len(df), bool), False),
        ('All_控协变量', np.ones(len(df), bool), True),
        ('MDD_原始', df['Group'].to_numpy() == 1, False),
        ('MDD_控协变量', df['Group'].to_numpy() == 1, True),
        ('HC_原始', df['Group'].to_numpy() == 0, False),
        ('HC_控协变量', df['Group'].to_numpy() == 0, True),
    ):
        sub = df.loc[mask]
        Xs = cov_X[mask]
        if Xs.shape[1] > 4:
            # Drop constant site columns inside subgroup
            keep_c = [0, 1, 2, 3] + [c for c in range(4, Xs.shape[1]) if Xs[:, c].std() > 0]
            Xs = Xs[:, keep_c]
        arrs = {v: (_partial_resid(sub[v].to_numpy(float), Xs) if use_res else sub[v].to_numpy(float)) for v in focal}
        tmp = []
        for i in range(len(focal)):
            for j in range(i + 1, len(focal)):
                r, p, n = _corr_pair(arrs[focal[i]], arrs[focal[j]])
                tmp.append({'样本口径': scope, '变量A': focal[i], '变量B': focal[j], 'r': r, 'p': p, '被试数': n})
        qs = bh_fdr(np.array([t['p'] for t in tmp]))
        for t, q in zip(tmp, qs):
            t['BH_q'] = float(q)
            corr_rows.append(t)
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(tables / '四项核心异常被试内关联.csv', index=False, encoding='utf-8-sig')

    # 2. Network & ROI localization against 7 RSN SVRs & 116 ROIs
    t_vars = ['DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_Mode6', 'OscFreq_Mode2', 'OscFreq_Mode3', 'OscFreq_M623_mean']
    net_rows = []
    for scope, mask in (('All_控协变量', np.ones(len(df), bool)), ('MDD_控协变量', df['Group'].to_numpy() == 1), ('HC_控协变量', df['Group'].to_numpy() == 0)):
        Xs = cov_X[mask]
        keep_c = [0, 1, 2, 3] + [c for c in range(4, Xs.shape[1]) if Xs[:, c].std() > 0]
        Xs = Xs[:, keep_c]
        tmp = []
        for tv in t_vars:
            yt = _partial_resid(df.loc[mask, tv].to_numpy(float), Xs)
            for net in NETWORK_ORDER:
                yn = _partial_resid(df.loc[mask, f'NetSVR_{net}'].to_numpy(float), Xs)
                r, p, n = _corr_pair(yt, yn)
                tmp.append({'样本口径': scope, '时间指标': tv, '层级': 'RSN', '网络或ROI': f'NetSVR_{net}', 'r': r, 'p': p, '被试数': n})
        qs = bh_fdr(np.array([x['p'] for x in tmp]))
        for x, q in zip(tmp, qs):
            x['BH_q'] = float(q)
            net_rows.append(x)
    net_df = pd.DataFrame(net_rows)
    net_df.to_csv(tables / '网络与ROI定位_SVR关联.csv', index=False, encoding='utf-8-sig')

    # ROI-level correlation with lag1/lag2 DeltaPLS (MDD, covariate-controlled)
    roi_rows = []
    m_mdd = df['Group'].to_numpy() == 1
    Xm = cov_X[m_mdd]
    keep_cm = [0, 1, 2, 3] + [c for c in range(4, Xm.shape[1]) if Xm[:, c].std() > 0]
    Xm = Xm[:, keep_cm]
    for tv in ('DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_M623_mean'):
        yt = _partial_resid(df.loc[m_mdd, tv].to_numpy(float), Xm)
        tmp = []
        for ri, rname in enumerate(rois):
            yr = _partial_resid(Z_svr[m_mdd, ri], Xm)
            r, p, n = _corr_pair(yt, yr)
            tmp.append({'时间指标': tv, 'ROI名称': rname, '网络': nets[ri], 'r_MDD偏相关': r, 'p': p, '被试数': n})
        qs = bh_fdr(np.array([x['p'] for x in tmp]))
        for x, q in zip(tmp, qs):
            x['BH_q'] = float(q)
            roi_rows.append(x)
    pd.DataFrame(roi_rows).to_csv(tables / 'ROI级SVR关联_MDD.csv', index=False, encoding='utf-8-sig')

    # 3. Independent contribution predicting MDD vs HC diagnosis (Logistic + OLS LPM)
    y_grp = df['Group'].to_numpy(int)
    sig_cols = [
        ('DeltaPLS_lag1', 'lag1 ΔPLS'),
        ('DeltaPLS_lag2', 'lag2 ΔPLS'),
        ('OscFreq_Mode6', 'OscFreq Mode6'),
        ('OscFreq_Mode2', 'OscFreq Mode2'),
        ('OscFreq_Mode3', 'OscFreq Mode3'),
        ('NetSVR_DMN', 'DMN SVR'),
    ]
    Z_sig = np.column_stack([
        (df[c].to_numpy(float) - df[c].mean()) / max(df[c].std(), 1e-8) for c, _ in sig_cols
    ])
    # Full covariate-residualized logistic (exact Newton-Raphson MLE + Fisher SE/Wald z)
    def _fit_logit(X_feat: np.ndarray, y: np.ndarray):
        X = np.column_stack([np.ones(len(y)), X_feat])
        beta = np.zeros(X.shape[1], dtype=np.float64)
        for _ in range(50):
            eta = np.clip(X @ beta, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-12)
            grad = X.T @ (y - p)
            hess = (X * w[:, None]).T @ X
            step = np.linalg.solve(hess + 1e-9 * np.eye(X.shape[1]), grad)
            beta += step
            if np.max(np.abs(step)) < 1e-9:
                break
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        cov = np.linalg.pinv((X * w[:, None]).T @ X)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        z = beta / se
        pval = 2.0 * stats.norm.sf(np.abs(z))
        return beta, se, z, pval

    Z_res = np.column_stack([_partial_resid(Z_sig[:, j], cov_X) for j in range(Z_sig.shape[1])])
    Z_res = (Z_res - Z_res.mean(0)) / np.maximum(Z_res.std(0), 1e-8)
    l_beta, l_se, l_z, l_p = _fit_logit(Z_res, y_grp.astype(np.float64))
    # Full-model CV AUC & leave-one-out delta AUC (on covariate-residualized signals)
    auc_full = _cv_auc(Z_res, y_grp)
    diag_rows = []
    for j, (ck, clbl) in enumerate(sig_cols):
        keep = [i for i in range(len(sig_cols)) if i != j]
        auc_drop = _cv_auc(Z_res[:, keep], y_grp)
        s_beta, _, _, s_p = _fit_logit(Z_res[:, [j]], y_grp.astype(np.float64))
        diag_rows.append({
            '模型': '联合模型_控协变量', '指标': ck, '指标名称': clbl,
            '标准化beta': float(l_beta[j + 1]),
            'SE': float(l_se[j + 1]),
            'z_wald': float(l_z[j + 1]),
            'p_wald': float(l_p[j + 1]),
            '单指标beta': float(s_beta[1]),
            '单指标p': float(s_p[1]),
            '单指标AUC_5折': _cv_auc(Z_res[:, [j]], y_grp),
            '联合AUC_5折': auc_full,
            '去一法delta_AUC': auc_full - auc_drop,
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(tables / '协变量控制后独立贡献_诊断预测.csv', index=False, encoding='utf-8-sig')

    # 4. Semi-partial R2 regression explaining lag1 & lag2 DeltaPLS
    reg_rows = []
    preds = ['OscFreq_M623_mean', 'NetSVR_DMN', 'Other6SVR', 'Group']
    for tgt in ('DeltaPLS_lag1', 'DeltaPLS_lag2'):
        yv = df[tgt].to_numpy(float)
        P = np.column_stack([df[p].to_numpy(float) for p in preds])
        X_full = np.column_stack([cov_X, P])
        b_full = np.linalg.lstsq(X_full, yv, rcond=None)[0]
        r2_full = 1.0 - float(np.square(yv - X_full @ b_full).sum() / np.square(yv - yv.mean()).sum())
        n, k = X_full.shape
        rss_full = float(np.square(yv - X_full @ b_full).sum())
        # OLS standard errors for full model
        cov_b = (rss_full / max(n - k, 1)) * np.linalg.pinv(X_full.T @ X_full)
        se_full = np.sqrt(np.maximum(np.diag(cov_b), 0.0))
        for j, pr in enumerate(preds):
            col_i = cov_X.shape[1] + j
            keep = [i for i in range(X_full.shape[1]) if i != col_i]
            X_red = X_full[:, keep]
            b_red = np.linalg.lstsq(X_red, yv, rcond=None)[0]
            r2_red = 1.0 - float(np.square(yv - X_red @ b_red).sum() / np.square(yv - yv.mean()).sum())
            t_v = float(b_full[col_i] / se_full[col_i]) if se_full[col_i] > 1e-12 else float('nan')
            p_v = float(2.0 * stats.t.sf(abs(t_v), df=max(n - k, 1))) if np.isfinite(t_v) else float('nan')
            reg_rows.append({
                '因变量': tgt, '自变量': pr, '回归系数': float(b_full[col_i]),
                't值': t_v, 'p值': p_v, '半偏R2': r2_full - r2_red, '全模型R2': r2_full,
            })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(tables / '协变量控制后独立贡献_回归分解.csv', index=False, encoding='utf-8-sig')

    # 5. Site sensitivity & TR=2.0s / LowMotion / Leave-one-site-out
    sens_rows = []
    key_pairs = [
        ('DeltaPLS_lag1', 'DeltaPLS_lag2'),
        ('DeltaPLS_lag1', 'NetSVR_DMN'),
        ('DeltaPLS_lag2', 'NetSVR_DMN'),
        ('DeltaPLS_lag1', 'OscFreq_M623_mean'),
        ('DeltaPLS_lag2', 'OscFreq_M623_mean'),
        ('OscFreq_M623_mean', 'NetSVR_DMN'),
    ]
    for ka in ('DeltaPLS_lag1', 'DeltaPLS_lag2', 'OscFreq_Mode6', 'OscFreq_Mode2', 'OscFreq_Mode3', 'NetSVR_DMN'):
        sens_rows.append({
            '分析项': '站点方差eta2', '变量A': ka, '变量B': '-',
            '口径': '全样本(z)', '数值': _site_eta2(df[ka].to_numpy(float), sites), 'p': float('nan'), '被试数': len(df),
        })
    for va, vb in key_pairs:
        for lbl, msk in (
            ('全样本_控协变量', np.ones(len(df), bool)),
            ('MDD_控协变量', df['Group'].to_numpy() == 1),
            ('仅TR2.0s_控协变量', df['Is_TR_2s'].to_numpy(bool)),
            ('严格低头动_控协变量', df['LowMotion'].to_numpy(bool)),
        ):
            Xs = cov_X[msk]
            keep_c = [0, 1, 2, 3] + [c for c in range(4, Xs.shape[1]) if Xs[:, c].std() > 0]
            Xs = Xs[:, keep_c]
            ra = _partial_resid(df.loc[msk, va].to_numpy(float), Xs)
            rb = _partial_resid(df.loc[msk, vb].to_numpy(float), Xs)
            r, p, n = _corr_pair(ra, rb)
            sens_rows.append({'分析项': '偏相关敏感性', '变量A': va, '变量B': vb, '口径': lbl, '数值': r, 'p': p, '被试数': n})
        # Leave-one-site-out (sites with >= 5 subjects)
        loso_r = []
        for st in sorted(set(sites.tolist())):
            msk = sites != st
            Xs = cov_X[msk]
            keep_c = [0, 1, 2, 3] + [c for c in range(4, Xs.shape[1]) if Xs[:, c].std() > 0]
            Xs = Xs[:, keep_c]
            ra = _partial_resid(df.loc[msk, va].to_numpy(float), Xs)
            rb = _partial_resid(df.loc[msk, vb].to_numpy(float), Xs)
            r, _, _ = _corr_pair(ra, rb)
            loso_r.append(r)
        sens_rows.append({
            '分析项': 'LOSO最小r', '变量A': va, '变量B': vb, '口径': '逐站点留一',
            '数值': float(np.nanmin(loso_r)), 'p': float('nan'), '被试数': len(loso_r),
        })
        sens_rows.append({
            '分析项': 'LOSO最大r', '变量A': va, '变量B': vb, '口径': '逐站点留一',
            '数值': float(np.nanmax(loso_r)), 'p': float('nan'), '被试数': len(loso_r),
        })
    pd.DataFrame(sens_rows).to_csv(tables / '站点与敏感性分析.csv', index=False, encoding='utf-8-sig')

    _make_figure(figs / '图1_Q3网络与时间动力学联合分析.pdf', corr_df, net_df, diag_df, reg_df)
    print(f'Task B Q3 joint analysis complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
