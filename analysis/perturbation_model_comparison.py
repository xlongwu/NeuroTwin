# coding=utf-8
"""Apples-to-apples Q4 perturbation comparison between PLS-only and local-oscillator models (CPU-only, cached arrays).

Strictly aligns:
  - Exact same 4 HC and 4 MDD subjects x 8 anchors
  - Exact same 428 Q4.1 perturbation conditions
  - Exact same 66 Q4.2 bidirectional perturbations
  - Exact same manifold feature dimensions evaluated under BOTH:
      (a) Unified 9-dim common set:  [7 NetSVR, OscFreq_mean, OscRho_mean]
      (b) Unified 10-dim common set: [7 NetSVR, OscFreq_mean, OscRho_mean, DeltaPLS_1]
  - Also evaluates standardized Euclidean delta-distance alongside PCA residual-RMS delta-D.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-q4-fair-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from analysis.aal_atlas import load_analysis_atlas
from analysis.normative_perturbation_suite import NETWORK_ORDER, _collect_subject_means
from analysis.pathology_dynamics import anchor_cube, icc_absolute

FEATURE_NAMES = [f'NetSVR_{n}' for n in NETWORK_ORDER] + ['OscFreq_mean', 'OscRho_mean', 'DeltaPLS_1']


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


def _load_manifold_train(model_dir: Path, nets: np.ndarray) -> np.ndarray:
    core = model_dir / '中间产物/核心特征/astra_HC权重_HC_train'
    _, m = _collect_subject_means(core, ['svr', 'osc_freq_z_hz', 'osc_rho_z', 'delta_pls_lag1'])
    net_svr = np.stack([m['svr'][:, nets == net].mean(1) for net in NETWORK_ORDER], axis=1)
    freq = np.asarray(m['osc_freq_z_hz'], np.float64).mean(1, keepdims=True)
    rho = np.asarray(m['osc_rho_z'], np.float64).mean(1, keepdims=True)
    d1 = np.asarray(m['delta_pls_lag1'], np.float64).reshape(-1, 1)
    return np.concatenate([net_svr, freq, rho, d1], axis=1)


def _load_q42_chunks(model_dir: Path, cohort_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_dir = model_dir / '中间产物/常模流形扰动' / cohort_dir
    zb = np.load(base_dir / '基线子集.npz', allow_pickle=False)
    subj = zb['subj_id'].astype(str)
    base_f = zb['base_features'].astype(np.float64)  # [32, 10]
    names_all, feats_all = [], []
    for p in sorted((base_dir / '分块').glob('*.npz')):
        z = np.load(p, allow_pickle=False)
        names_all.extend(z['names'].astype(str).tolist())
        feats_all.append(z['features'].astype(np.float64))
    feats = np.concatenate(feats_all, axis=0)  # [66, 32, 10]
    order = np.argsort(names_all)
    return subj, base_f, np.asarray(names_all, str)[order], feats[order]


def _eval_manifold(
    X_train_full: np.ndarray,
    base_f_full: np.ndarray,
    pert_f_full: np.ndarray,
    subj: np.ndarray,
    names: np.ndarray,
    dim_idx: list[int],
    rank: int = 8,
) -> tuple[pd.DataFrame, dict]:
    X_tr = X_train_full[:, dim_idx]
    mean = X_tr.mean(0)
    std = np.where(X_tr.std(0, ddof=1) > 1e-12, X_tr.std(0, ddof=1), 1.0)
    Z_tr = (X_tr - mean) / std
    r_use = int(min(rank, Z_tr.shape[0] - 1, Z_tr.shape[1]))
    pca = PCA(n_components=r_use, svd_solver='randomized', random_state=2024).fit(Z_tr)
    recon = pca.inverse_transform(pca.transform(Z_tr))
    res_scale = float(np.sqrt(np.mean((Z_tr - recon) ** 2)))

    def _dist_pca(arr):
        z = (arr[..., dim_idx] - mean) / std
        z_flat = z.reshape(-1, len(dim_idx))
        rc = pca.inverse_transform(pca.transform(z_flat))
        d = np.sqrt(np.mean((z_flat - rc) ** 2, axis=-1)) / max(res_scale, 1e-12)
        return d.reshape(arr.shape[:-1])

    def _dist_euclid(arr):
        z = (arr[..., dim_idx] - mean) / std
        return np.sqrt(np.mean(z ** 2, axis=-1))

    d_base = _dist_pca(base_f_full)  # [32]
    d_pert = _dist_pca(pert_f_full)  # [66, 32]
    dD = d_base[None, :] - d_pert

    e_base = _dist_euclid(base_f_full)
    e_pert = _dist_euclid(pert_f_full)
    dE = e_base[None, :] - e_pert

    rows = []
    for ci, name in enumerate(names):
        _, cube = anchor_cube(subj, dD[ci, :, None])
        icc = float(icc_absolute(cube)[0])
        _, ecube = anchor_cube(subj, dE[ci, :, None])
        e_icc = float(icc_absolute(ecube)[0])
        rows.append({
            '条件': str(name),
            '平均ΔD_PCA': float(dD[ci].mean()),
            'ΔD_PCA_SD': float(dD[ci].std(ddof=1)),
            'ΔD_PCA_ICC': icc,
            '通过ICC门槛': bool(icc >= 0.5),
            '平均ΔD_Euclid': float(dE[ci].mean()),
            'ΔD_Euclid_ICC': e_icc,
            '正方向比例': float((dD[ci] > 0).mean()),
        })
    df = pd.DataFrame(rows)
    meta = {
        'n_dim': len(dim_idx),
        'pca_rank': r_use,
        'explained_var': float(pca.explained_variance_ratio_.sum()),
        'res_scale': res_scale,
        'mean_dD': float(df['平均ΔD_PCA'].mean()),
        'icc_median': float(np.nanmedian(df['ΔD_PCA_ICC'])),
        'icc_pass': int(df['通过ICC门槛'].sum()),
        'max_dD': float(df['平均ΔD_PCA'].max()),
        'mean_dE': float(df['平均ΔD_Euclid'].mean()),
    }
    return df, meta


def _make_figure(out_pdf: Path, q41_cmp: pd.DataFrame, q42_sum: pd.DataFrame, cond_pairs: dict) -> None:
    _configure_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.10, wspace=0.28, hspace=0.35)
    fig.suptitle('Q4 同口径复核：A-E1 vs A-E3（相同 4 被试×8 锚点、428/66 条件、统一 9 维与 10 维流形）', fontsize=12.8, fontweight='bold')

    # (A) Q4.1 ICC median by category
    ax = axes[0, 0]
    cats = ['ROI', 'NET', 'BAND', 'PHASE']
    xc = np.arange(len(cats))
    w = 0.20
    for off, (m, q, lbl, col) in (
        (-1.5*w, ('E1', 'HC权重_HC', 'E1 HC', '#fdae6b')),
        (-0.5*w, ('E3', 'HC权重_HC', 'E3 HC', '#1f77b4')),
        (0.5*w, ('E1', 'MDD权重_MDD', 'E1 MDD', '#fb9a99')),
        (1.5*w, ('E3', 'MDD权重_MDD', 'E3 MDD', '#d62728')),
    ):
        sub = q41_cmp[(q41_cmp['模型'] == m) & (q41_cmp['权重队列'] == q)].set_index('大类').reindex(cats)
        ax.bar(xc + off, sub['响应ICC中位'], width=w, color=col, label=lbl)
    ax.axhline(0.5, color='#111111', linestyle='--', linewidth=0.9, label='ICC=0.5 门槛')
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(-0.08, 0.62)
    ax.set_ylabel('响应 ICC(2,1) 中位数')
    ax.set_title('(A) Q4.1 四类扰动响应信度对比', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc='upper right', frameon=True)

    # (B) Q4.2 unified 9-dim & 10-dim ICC pass count (out of 66)
    ax = axes[0, 1]
    groups = [('9维', 'HC'), ('9维', 'MDD'), ('10维', 'HC'), ('10维', 'MDD')]
    xg = np.arange(len(groups))
    w2 = 0.35
    v1 = [int(q42_sum[(q42_sum['口径'] == d) & (q42_sum['队列'] == q) & (q42_sum['模型'] == 'E1')]['ICC通过条件数'].iloc[0]) for d, q in groups]
    v3 = [int(q42_sum[(q42_sum['口径'] == d) & (q42_sum['队列'] == q) & (q42_sum['模型'] == 'E3')]['ICC通过条件数'].iloc[0]) for d, q in groups]
    ax.bar(xg - w2/2, v1, width=w2, color='#ff7f0e', label='E1')
    ax.bar(xg + w2/2, v3, width=w2, color='#1f77b4', label='E3')
    for i, (a, b) in enumerate(zip(v1, v3)):
        ax.text(i - w2/2, a + 0.8, str(a), ha='center', fontsize=8)
        ax.text(i + w2/2, b + 0.8, str(b), ha='center', fontsize=8)
    ax.set_xticks(xg)
    ax.set_xticklabels([f'{d} ({q})' for d, q in groups], fontsize=8.8)
    ax.set_ylim(0, 42)
    ax.set_ylabel('通过 ICC>=0.5 条件数（/66）')
    ax.set_title('(B) Q4.2 同口径流形 ICC 通过条件数', fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.5)

    # (C) Scatter E1 vs E3 delta-D (unified 9-dim, HC & MDD)
    ax = axes[1, 0]
    for q, col in (('HC', '#1f77b4'), ('MDD', '#d62728')):
        d1, d3 = cond_pairs[('9维', q)]
        r, _ = stats.spearmanr(d1['平均ΔD_PCA'], d3['平均ΔD_PCA'])
        ax.scatter(d1['平均ΔD_PCA'], d3['平均ΔD_PCA'], s=22, alpha=0.75, color=col, label=f'{q} (Spearman rho={r:.3f})')
    lim_lo = min(float(cond_pairs[('9维', 'HC')][0]['平均ΔD_PCA'].min()), float(cond_pairs[('9维', 'MDD')][1]['平均ΔD_PCA'].min())) - 0.1
    lim_hi = max(float(cond_pairs[('9维', 'HC')][0]['平均ΔD_PCA'].max()), float(cond_pairs[('9维', 'MDD')][1]['平均ΔD_PCA'].max())) + 0.1
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color='#333333', linestyle='--', linewidth=0.9)
    ax.set_xlabel('E1 平均 ΔD (9维同口径)')
    ax.set_ylabel('E3 平均 ΔD (9维同口径)')
    ax.set_title('(C) Q4.2 统一 9 维 ΔD 一致性 (66 条件)', fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc='upper left')

    # (D) Scatter E1 vs E3 delta-D (unified 10-dim, HC & MDD)
    ax = axes[1, 1]
    for q, col in (('HC', '#1f77b4'), ('MDD', '#d62728')):
        d1, d3 = cond_pairs[('10维', q)]
        r, _ = stats.spearmanr(d1['平均ΔD_PCA'], d3['平均ΔD_PCA'])
        ax.scatter(d1['平均ΔD_PCA'], d3['平均ΔD_PCA'], s=22, alpha=0.75, color=col, label=f'{q} (Spearman rho={r:.3f})')
    lim_lo = min(float(cond_pairs[('10维', 'HC')][0]['平均ΔD_PCA'].min()), float(cond_pairs[('10维', 'MDD')][1]['平均ΔD_PCA'].min())) - 0.15
    lim_hi = max(float(cond_pairs[('10维', 'HC')][0]['平均ΔD_PCA'].max()), float(cond_pairs[('10维', 'MDD')][1]['平均ΔD_PCA'].max())) + 0.15
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color='#333333', linestyle='--', linewidth=0.9)
    ax.set_xlabel('E1 平均 ΔD (10维同口径)')
    ax.set_ylabel('E3 平均 ΔD (10维同口径)')
    ax.set_title('(D) Q4.2 统一 10 维 ΔD 一致性 (含 ΔPLS_1)', fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc='upper left')

    fig.savefig(out_pdf, format='pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pls_only_dir', '--e1_dir', dest='pls_only_dir', type=Path,
                        default=Path('results/Astra消融_E1_PLS/机制与可解释性分析'))
    parser.add_argument('--local_osc_dir', '--e3_dir', dest='local_osc_dir', type=Path,
                        default=Path('results/Astra消融_E3_局域复振子/机制与可解释性分析'))
    parser.add_argument('--data_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--out_dir', type=Path, default=Path('results/Astra消融_E3_局域复振子/Q4同口径复核'))
    args = parser.parse_args()

    tables = args.out_dir / '表格'
    figs = args.out_dir / '图片'
    notes = args.out_dir / '说明'
    for d in (tables, figs, notes):
        d.mkdir(parents=True, exist_ok=True)

    atlas = load_analysis_atlas(Path(args.data_root) / 'AAL116.xlsx')
    nets = atlas['对应网络'].astype(str).to_numpy()

    # 1. Verify exact identity of Q4.1 subjects & conditions
    align_info = {}
    for qdir in ('HC权重_HC', 'MDD权重_MDD'):
        id1 = json.loads((args.pls_only_dir / f'中间产物/扰动/{qdir}/身份.json').read_text())
        id3 = json.loads((args.local_osc_dir / f'中间产物/扰动/{qdir}/身份.json').read_text())
        assert id1['selected_subjects'] == id3['selected_subjects'], f'被试不一致: {qdir}'
        assert id1['n_conditions'] == id3['n_conditions'], f'条件数不一致: {qdir}'
        align_info[qdir] = {'subjects': id1['selected_subjects'], 'n_conditions': id1['n_conditions']}

    # Q4.1 comparison table
    q41_rows = []
    q41_detail = {}
    for tag, mdir in (('E1', args.pls_only_dir), ('E3', args.local_osc_dir)):
        df = pd.read_csv(mdir / '表格/Q4.1_扰动三维审计.csv')
        df['大类'] = df['条件'].str.split('|').str[0]
        q41_detail[tag] = df
        for (wq, cat), sub in df.groupby(['权重队列', '大类']):
            q41_rows.append({
                '模型': tag, '权重队列': wq, '大类': cat, '条件数': int(len(sub)),
                '响应幅值中位': float(sub['响应绝对幅值均值'].median()),
                '响应ICC中位': float(sub['响应ICC中位数'].median()),
                '响应ICC通过率': float(sub['响应ICC通过'].mean()),
                'ΔtrSigma_ICC中位': float(sub['ΔtrSigma_ICC'].median()),
                'ΔC_ICC中位': float(sub['ΔC_ICC'].median()),
            })
    q41_cmp = pd.DataFrame(q41_rows)
    q41_cmp.to_csv(tables / 'Q4.1_同口径响应与ICC对比.csv', index=False, encoding='utf-8-sig')

    # Paired Q4.1 response ICC test (E3 vs E1)
    q41_pair_rows = []
    for wq in ('HC权重_HC', 'MDD权重_MDD'):
        d1 = q41_detail['E1'][q41_detail['E1']['权重队列'] == wq].sort_values('条件').reset_index(drop=True)
        d3 = q41_detail['E3'][q41_detail['E3']['权重队列'] == wq].sort_values('条件').reset_index(drop=True)
        assert (d1['条件'] == d3['条件']).all(), 'Q4.1 条件名不一致'
        for cat in ('ROI', 'NET', 'BAND', 'PHASE'):
            s1, s3 = d1[d1['大类'] == cat], d3[d3['大类'] == cat]
            a = s3['响应ICC中位数'].to_numpy(float)
            b = s1['响应ICC中位数'].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            diff = a[ok] - b[ok]
            _, wp = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            q41_pair_rows.append({
                '权重队列': wq, '大类': cat, '条件数': int(ok.sum()),
                'E1_ICC中位': float(np.median(b[ok])), 'E3_ICC中位': float(np.median(a[ok])),
                '中位差_E3减E1': float(np.median(diff)), '均值差_E3减E1': float(diff.mean()),
                'E3优于E1比例': float((diff > 0).mean()), 'p_wilcoxon': float(wp),
            })
    pd.DataFrame(q41_pair_rows).to_csv(tables / 'Q4.1_ICC配对检验_E3对比E1.csv', index=False, encoding='utf-8-sig')

    # 2. Q4.2 Unified 9-dim and 10-dim comparisons
    Xtr = {
        'E1': _load_manifold_train(args.pls_only_dir, nets),
        'E3': _load_manifold_train(args.local_osc_dir, nets),
    }
    q42_sum_rows, q42_pair_rows = [], []
    cond_pairs = {}
    all_cond_tables = []
    for dim_label, dim_idx in (('9维', list(range(9))), ('10维', list(range(10)))):
        for coh, cdir in (('HC', 'HC权重_HC'), ('MDD', 'HC权重_MDD')):
            s1, b1, n1, p1 = _load_q42_chunks(args.pls_only_dir, cdir)
            s3, b3, n3, p3 = _load_q42_chunks(args.local_osc_dir, cdir)
            assert np.array_equal(s1, s3), f'Q4.2 被试/锚点顺序不一致: {cdir}'
            assert np.array_equal(n1, n3), f'Q4.2 条件列表不一致: {cdir}'
            df1, m1 = _eval_manifold(Xtr['E1'], b1, p1, s1, n1, dim_idx, rank=8)
            df3, m3 = _eval_manifold(Xtr['E3'], b3, p3, s3, n3, dim_idx, rank=8)
            cond_pairs[(dim_label, coh)] = (df1, df3)
            for tag, m, df_t in (('E1', m1, df1), ('E3', m3, df3)):
                q42_sum_rows.append({
                    '口径': dim_label, '队列': coh, '模型': tag,
                    '特征数': m['n_dim'], 'PCA秩': m['pca_rank'],
                    '解释方差比例': m['explained_var'], 'HC残差RMS标度': m['res_scale'],
                    '平均ΔD_PCA': m['mean_dD'], '最大ΔD_PCA': m['max_dD'],
                    'ICC中位': m['icc_median'], 'ICC通过条件数': m['icc_pass'],
                    '平均ΔD_Euclid': m['mean_dE'],
                })
                dft = df_t.copy()
                dft.insert(0, '模型', tag)
                dft.insert(0, '队列', coh)
                dft.insert(0, '口径', dim_label)
                all_cond_tables.append(dft)
            # Paired comparison across 66 conditions
            diff_d = df3['平均ΔD_PCA'].to_numpy() - df1['平均ΔD_PCA'].to_numpy()
            diff_icc = df3['ΔD_PCA_ICC'].to_numpy() - df1['ΔD_PCA_ICC'].to_numpy()
            _, p_d = stats.wilcoxon(diff_d) if np.any(diff_d != 0) else (0.0, 1.0)
            _, p_icc = stats.wilcoxon(diff_icc) if np.any(diff_icc != 0) else (0.0, 1.0)
            sr_d, sp_d = stats.spearmanr(df1['平均ΔD_PCA'], df3['平均ΔD_PCA'])
            top1_e1 = set(df1.sort_values('平均ΔD_PCA', ascending=False)['条件'].head(10))
            top1_e3 = set(df3.sort_values('平均ΔD_PCA', ascending=False)['条件'].head(10))
            q42_pair_rows.append({
                '口径': dim_label, '队列': coh, '条件数': len(df1),
                'E1_平均ΔD': m1['mean_dD'], 'E3_平均ΔD': m3['mean_dD'],
                'dD均值差_E3减E1': float(diff_d.mean()), 'p_wilcoxon_ΔD': float(p_d),
                'E1_ICC中位': m1['icc_median'], 'E3_ICC中位': m3['icc_median'],
                'ICC中位差_E3减E1': float(np.median(diff_icc)), 'p_wilcoxon_ICC': float(p_icc),
                'E1_通过数': m1['icc_pass'], 'E3_通过数': m3['icc_pass'],
                'Spearman_ΔD': float(sr_d), 'Top10靶区重合数': len(top1_e1 & top1_e3),
            })

    q42_sum_df = pd.DataFrame(q42_sum_rows)
    q42_pair_df = pd.DataFrame(q42_pair_rows)
    q42_sum_df.to_csv(tables / 'Q4.2_同口径流形汇总.csv', index=False, encoding='utf-8-sig')
    q42_pair_df.to_csv(tables / 'Q4.2_同口径配对检验_E3对比E1.csv', index=False, encoding='utf-8-sig')
    pd.concat(all_cond_tables, ignore_index=True).to_csv(tables / 'Q4.2_同口径逐条件明细.csv', index=False, encoding='utf-8-sig')

    (notes / '对齐核验.json').write_text(json.dumps({
        'Q4.1对齐': align_info,
        '流形特征全集': FEATURE_NAMES,
        '统一9维': FEATURE_NAMES[:9],
        '统一10维': FEATURE_NAMES[:10],
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    _make_figure(figs / '图1_Q4同口径复核_E1对比E3.pdf', q41_cmp, q42_sum_df, cond_pairs)
    print(f'Task C Q4 fair comparison complete -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
