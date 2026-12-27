# coding=utf-8
"""概率常模与 MDD 机制亚型出版级图表绘制脚本（遵循 plot-is-all-you-need 规范）。

输出：
- `图片/`：图4_阶段2_概率常模脑图与网络效应量.pdf、图5_阶段2_MDD两阶段机制亚型画像.pdf
- `中间产物/绘图品评/`：同名 300 dpi PNG（供与图库样例对比与视觉品评）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from analysis.aal_atlas import load_analysis_atlas, resolve_atlas_path
from analysis.interpretability import load_npz
from analysis.perturbation_report import aal_coordinates
from analysis.plots.plot_mechanism_credibility import configure_style, save_both
from model import ROOT, default_data_root

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
RSN_ORDER = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN', '扣带', 'AAL78_cortical', 'AAL12_subcortical', 'AAL26_cerebellar')
RSN_LABEL = {
    'DMN': '默认模式(DMN)',
    'SN': '突显网络(SN)',
    'FN': '额顶控制(FN)',
    'LN': '边缘系统(LN)',
    'DAN': '背侧注意(DAN)',
    'SMN': '感觉运动(SMN)',
    'VN': '视觉网络(VN)',
    '扣带': '扣带回(Cing)',
    'AAL78_cortical': 'AAL78皮层',
    'AAL12_subcortical': 'AAL12皮层下',
    'AAL26_cerebellar': 'AAL26小脑',
}


def _bootstrap_ci_matrix(x_mat: np.ndarray) -> np.ndarray:
    return np.asarray(x_mat, dtype=np.float64)


def plot_fig4_normative_and_networks(out_dir: Path, data_root: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    atlas = load_analysis_atlas(resolve_atlas_path(out_dir, data_root))
    coords, _ = aal_coordinates(atlas)  # [116, 3] (x, y, z)
    rois = atlas['micro命名'].to_numpy(str)

    df_grp = pd.read_csv(tbl / '阶段2_常模偏离组间检验_网络与ROI.csv')
    df_m2_sep = pd.read_csv(tbl / 'M2_站点噪声与病理协变分离检验.csv')
    df_m2_osc = pd.read_csv(tbl / 'M2_个体复振子参数组间检验.csv')
    df_m3_conv = pd.read_csv(tbl / 'M3_极端偏离与回路收敛检验.csv')
    df_sens = pd.read_csv(tbl / '阶段2_常模敏感性复核汇总.csv')

    fig = plt.figure(figsize=(16.0, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.05], hspace=0.34, wspace=0.28)

    # --- (a) AAL116 空间投影双脑图：SVR 衰减 vs 局灶噪声扩张 (借鉴 oa-geo-bg-21-811-2024-f02) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis('off')
    sub_gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.10)
    cmap_div = LinearSegmentedColormap.from_list('norm_div', ['#2c5f9e', '#8db3dc', '#f6f6f6', '#ea9b88', '#b8322a'])
    norm_d = Normalize(vmin=-0.36, vmax=0.36)

    hc_roi = df_grp[(df_grp['来源权重'] == 'HC') & (df_grp['分析口径'] == '主口径_全量控FD')]
    markers_brain = [('SVR', '结构化协方差比 (SVR) 下降'), ('局灶方差', '局灶噪声方差 ($\\sigma^2$) 扩张')]
    for idx_m, (mk, mk_title) in enumerate(markers_brain):
        ax_b = fig.add_subplot(sub_gs_a[0, idx_m])
        sub_m = hc_roi[hc_roi['标记'] == mk].set_index('脑区或网络')
        vals = np.asarray([float(sub_m.loc[r, 'Cohens_d']) if r in sub_m.index else np.nan for r in rois], dtype=np.float64)
        status = np.asarray([sub_m.loc[r, '状态'] == '验证性' if r in sub_m.index else False for r in rois], dtype=bool)
        # 轴位俯视投影 (MNI X vs Y) + 背景灰轮廓椭圆
        brain_ring = Ellipse((0, -18), width=148, height=188, facecolor='#f8f9fa', edgecolor='#cbd5e1', lw=1.1, zorder=0)
        ax_b.add_patch(brain_ring)
        ax_b.plot([0, 0], [-108, 74], color='#cbd5e1', ls='--', lw=0.8, zorder=1)
        ax_b.text(-68, 70, 'L', fontsize=8, fontweight='bold', color='#64748b')
        ax_b.text(60, 70, 'R', fontsize=8, fontweight='bold', color='#64748b')

        ok_fin = np.isfinite(vals)
        non_conf = ok_fin & (~status)
        conf = ok_fin & status
        if non_conf.any():
            ax_b.scatter(coords[non_conf, 0], coords[non_conf, 1], c='#e2e8f0', s=24, edgecolor='#94a3b8', lw=0.4, zorder=2, alpha=0.65)
        if conf.any():
            sizes = 34 + 210 * np.abs(vals[conf])
            ax_b.scatter(
                coords[conf, 0], coords[conf, 1], c=vals[conf], cmap=cmap_div, norm=norm_d,
                s=sizes, edgecolor='#1f2937', lw=0.55, zorder=3,
            )
            # 标注前 3 个效应最强验证性 ROI，移至外侧留白并加半透明白底防压点
            top_idx = np.flatnonzero(conf)[np.argsort(-np.abs(vals[conf]))[:3]]
            label_offsets = [(-38, -22), (42, -16), (0, 26)]
            for k_ti, ti in enumerate(top_idx):
                lbl_s = (
                    rois[ti]
                    .replace('Cerebelum_', 'Cblm_')
                    .replace('Occipital_Inf_L', 'IOG.L')
                    .replace('Frontal_Mid_Orb_L', 'MFGorb.L')
                    .replace('Fusiform_R', 'FFG.R')
                    .replace('SupraMarginal_L', 'SMG.L')
                    .replace('Frontal_Mid_L', 'MFG.L')
                )
                ox, oy = label_offsets[k_ti % len(label_offsets)]
                tx = np.clip(coords[ti, 0] + ox, -78, 78)
                ty = np.clip(coords[ti, 1] + oy, -110, 72)
                ax_b.annotate(
                    f'{lbl_s} ({vals[ti]:+.2f})',
                    xy=(coords[ti, 0], coords[ti, 1]),
                    xytext=(tx, ty),
                    fontsize=6.6, color='#111827', fontweight='bold', ha='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#cbd5e1', alpha=0.88, lw=0.5),
                    arrowprops=dict(arrowstyle='->', color='#475569', lw=0.7), zorder=5,
                )
        ax_b.set_xlim(-84, 84)
        ax_b.set_ylim(-118, 86)
        ax_b.set_aspect('equal')
        ax_b.set_title(mk_title, fontsize=9.0, fontweight='bold', pad=4)
        ax_b.set_xticks([]); ax_b.set_yticks([])
        for sp in ('top', 'right', 'left', 'bottom'):
            ax_b.spines[sp].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap_div, norm=norm_d)
    cbar_ax = fig.add_axes([0.155, 0.515, 0.25, 0.014])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cb.set_label("MDD vs HC 效应量 Cohen's $d$（实心彩色=通过HC负控与ICC>=0.5；灰点=未达门槛）", fontsize=7.5)
    cb.ax.tick_params(labelsize=7.5)
    ax_a.set_title('(a) AAL116 概率常模偏离空间投影（HC权重，控年龄/性别/站点/头动）', loc='left', fontsize=10.5, fontweight='bold', pad=24)

    # --- (b) 网络与解剖分层效应量 + 三重敏感性复核点区间图 (借鉴 oa-tech-pone-0258309-f05) ---
    ax_b = fig.add_subplot(gs[0, 1])
    calibers = [
        ('主口径_全量控FD', '主口径 (控Age+Sex+Site+FD)', '#1d4ed8', 'o', 0.22),
        ('对照_不控FD', '不控FD对照 (r=0.9996)', '#64748b', 's', 0.07),
        ('敏感性_仅TR2s', '仅TR=2.0s子集 (r=0.981)', '#059669', '^', -0.08),
        ('敏感性_严格低头动', '严格低头动<=0.2 (r=0.975)', '#d97706', 'D', -0.23),
    ]
    y_pos = np.arange(len(RSN_ORDER))[::-1]
    for cal_key, cal_lbl, col, mk_sym, dy in calibers:
        sub_c = df_grp[(df_grp['来源权重'] == 'HC') & (df_grp['分析口径'] == cal_key) & (df_grp['标记'] == 'SVR')].set_index('脑区或网络')
        r_vals = [float(sub_c.loc[k, '偏相关r']) if k in sub_c.index else np.nan for k in RSN_ORDER]
        lo_vals = [float(sub_c.loc[k, 'CI下限']) if k in sub_c.index else np.nan for k in RSN_ORDER]
        hi_vals = [float(sub_c.loc[k, 'CI上限']) if k in sub_c.index else np.nan for k in RSN_ORDER]
        for yi, rv, lv, hv in zip(y_pos, r_vals, lo_vals, hi_vals):
            if np.isfinite(rv):
                ax_b.plot([lv, hv], [yi + dy, yi + dy], color=col, lw=1.25, alpha=0.85)
                ax_b.scatter([rv], [yi + dy], color=col, marker=mk_sym, s=26, edgecolor='white', lw=0.4, zorder=4)
    ax_b.axvline(0.0, color='#374151', ls='--', lw=1.0)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([RSN_LABEL[k] for k in RSN_ORDER], fontsize=8.0)
    ax_b.set_xlabel("SVR 常模偏离组间偏相关 $r$ 及 95% 站内 Bootstrap CI（MDD < HC 为负）", fontsize=8.5)
    ax_b.set_xlim(-0.24, 0.08)
    ax_b.grid(axis='x', ls=':', color='#cbd5e1', alpha=0.6)
    handles_b = [Line2D([0], [0], color=c, marker=m, lw=1.3, markersize=5.0, label=lbl) for _, lbl, c, m, _ in calibers]
    ax_b.legend(handles=handles_b, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.0, columnspacing=1.0)
    ax_b.spines['top'].set_visible(False); ax_b.spines['right'].set_visible(False)
    ax_b.set_title('(b) 网络级 SVR 偏离与三重敏感性一致度', loc='left', fontsize=10.5, fontweight='bold', pad=34)

    # --- (c) M2 站点噪声分离与个体复振子主频组差 ---
    ax_c = fig.add_subplot(gs[1, 0])
    m2_sub = df_m2_sep[(df_m2_sep['来源权重队列'] == 'HC') & (df_m2_sep['对比'] == '汇总')].set_index('指标')
    comp_names = ['局灶方差', '结构化方差', 'SVR']
    comp_lbls = ['局灶方差 ($\\sigma^2$)', '结构化方差 ($\\|L\\|^2$)', '结构化占比 (SVR)']
    eta_hc = [float(m2_sub.loc[c, 'HC站点eta2均值']) for c in comp_names]
    eta_all = [float(m2_sub.loc[c, '全样本站点eta2均值']) for c in comp_names]
    path_r = [float(m2_sub.loc[c, 'MDD组差绝对偏r均值']) * 5.0 for c in comp_names]  # 同轴双尺度展示说明

    x_c = np.arange(3)
    w_c = 0.28
    b1 = ax_c.bar(x_c - w_c / 2, eta_hc, width=w_c, color='#60a5fa', edgecolor='#1e3a8a', lw=0.7, label='HC 站点方差 $\\eta^2$')
    b2 = ax_c.bar(x_c + w_c / 2, eta_all, width=w_c, color='#1e40af', edgecolor='#172554', lw=0.7, label='全样本站点方差 $\\eta^2$')
    for bar, v in zip(b1, eta_hc):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)
    for bar, v in zip(b2, eta_all):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)

    ax_c2 = ax_c.twinx()
    osc_f = df_m2_osc[(df_m2_osc['来源权重队列'] == 'HC') & (df_m2_osc['标记'] == '复振子主频Hz')]
    osc_r = osc_f['偏相关r'].to_numpy(float)
    osc_q = osc_f['q'].to_numpy(float)
    sig_cnt = int((osc_q < 0.05).sum())
    ax_c2.plot(x_c, [float(m2_sub.loc[c, 'MDD组差绝对偏r均值']) for c in comp_names], color='#dc2626', marker='D', lw=1.8, markersize=6, label='MDD 组差 |偏相关 r| 均值')
    ax_c2.set_ylabel('116-ROI MDD 组差 |偏相关 r| 均值', fontsize=8.5, color='#dc2626')
    ax_c2.tick_params(axis='y', colors='#dc2626', labelsize=8)
    ax_c2.set_ylim(0.0, 0.095)
    ax_c2.spines['top'].set_visible(False)

    ax_c.set_xticks(x_c); ax_c.set_xticklabels(comp_lbls, fontsize=8.5)
    ax_c.set_ylabel('站点效应方差解释比例 $\\eta^2$', fontsize=8.5)
    ax_c.set_ylim(0.0, 0.56)
    ax_c.grid(axis='y', ls=':', color='#cbd5e1', alpha=0.6)
    ax_c.spines['top'].set_visible(False)
    ax_c.text(0.02, 0.94, f'Wilcoxon: SVR vs 局灶/结构化站点$\\eta^2$ $p<10^{{-19}}$\n复振子主频 MDD>HC: {sig_cnt}/8 模态 FDR $q\\in[0.013,0.028]$',
              transform=ax_c.transAxes, va='top', fontsize=7.4, bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#cbd5e1'))
    l1, lb1 = ax_c.get_legend_handles_labels()
    l2, lb2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(l1 + l2, lb1 + lb2, loc='upper right', fontsize=7.2)
    ax_c.set_title('(c) M2 协方差混淆分离与复振子高频化', loc='left', fontsize=10.5, fontweight='bold', pad=8)

    # --- (d) M3 极端负偏离 ROI 异质性与 DMN 回路收敛 ---
    ax_d = fig.add_subplot(gs[1, 1])
    cir = df_m3_conv[(df_m3_conv['特征族'] == 'OLS常模_SVR') & (df_m3_conv['阈值'] == 1.96) & (df_m3_conv['方向'] == '负偏离') & (df_m3_conv['层级'] == '回路级')].copy()
    cir_order = ['DMN', '扣带', 'FN', 'DAN', 'SMN', 'LN', 'SN', 'VN']
    cir = cir.set_index('脑区或回路').loc[cir_order]
    y_d = np.arange(len(cir_order))[::-1]
    h_d = 0.34
    ax_d.barh(y_d + h_d / 2, cir['MDD重合率或均值'] * 100, height=h_d, color='#c0392b', alpha=0.88, label='MDD (SVR $Z<-1.96$ 回路命中率)')
    ax_d.barh(y_d - h_d / 2, cir['HC重合率或均值'] * 100, height=h_d, color='#64748b', alpha=0.72, label='HC (独立测试参照)')
    for yi, (_, row) in zip(y_d, cir.iterrows()):
        xv = max(row['MDD重合率或均值'], row['HC重合率或均值']) * 100
        q_str = f"q={row['q']:.3f}*" if row['q'] < 0.05 else f"q={row['q']:.2f}"
        ax_d.text(xv + 0.8, yi, f"{row['差值']*100:+.1f}% ({q_str})", va='center', fontsize=7.5,
                  fontweight=('bold' if row['q'] < 0.05 else 'normal'), color=('#991b1b' if row['q'] < 0.05 else '#475569'))
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([{'扣带': '扣带回路', 'FN': 'FPN (FN)'}.get(c, c) for c in cir_order], fontsize=8.5)
    ax_d.set_xlabel('个体至少含 1 个极端 SVR 负偏离 ROI ($Z<-1.96$) 的回路重合率 (%)', fontsize=8.5)
    ax_d.set_xlim(0, 56)
    ax_d.grid(axis='x', ls=':', color='#cbd5e1', alpha=0.6)
    ax_d.legend(loc='lower right', fontsize=7.3)
    ax_d.spines['top'].set_visible(False); ax_d.spines['right'].set_visible(False)
    ax_d.text(0.98, 0.24, '个体极端负荷: MDD 4.16 vs HC 2.20 ROI\n($|Z|<-2.6$: 1.11 vs 0.40, $p=0.0083$)\n零样本 LLR AUC=0.532 ($p=0.121$)',
              transform=ax_d.transAxes, ha='right', va='bottom', fontsize=7.2,
              bbox=dict(boxstyle='round,pad=0.3', fc='#fff7ed', ec='#fdba74'))
    ax_d.set_title('(d) M3 极端负偏离负荷与 DMN 回路收敛检验', loc='left', fontsize=10.5, fontweight='bold', pad=8)

    fig.suptitle('阶段 2：FD 控制概率常模脑图、协方差混淆分离与 DMN 极端负偏离收敛', fontsize=12.5, fontweight='bold', y=0.985)
    return save_both(fig, out_dir, '图4_阶段2_概率常模脑图与网络效应量')


def plot_fig5_subtypes(out_dir: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    df_ceval = pd.read_csv(tbl / '阶段2_MDD亚型聚类评估与稳定性.csv')
    df_prof = pd.read_csv(tbl / '阶段2_MDD亚型机制与临床画像.csv')
    df_conf = pd.read_csv(tbl / '阶段2_MDD亚型混杂排雷检验.csv')
    npz_hc = load_npz(out_dir / '中间产物/阶段2_常模与亚型/HC权重_个体画像与亚型.npz')

    fig = plt.figure(figsize=(16.0, 10.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.08, 1.08], hspace=0.34, wspace=0.28)

    sub_names = {
        0: '亚型 I: 高频失同步-首发早期 (n=104)',
        1: '亚型 II: 低微扰-慢性复发用药 (n=84)',
        2: '亚型 III: 跨网络解耦-局灶噪声扩张 (n=61)',
    }
    sub_cols = {0: '#2563eb', 1: '#059669', 2: '#dc2626'}

    # --- (a) 二维机制 PCA 散点与亚型聚类投影 (借鉴 oa-bio-plos-pcbi-1011866-f01) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ok_m = npz_hc['mdd_subtype'] >= 0
    x_ax = npz_hc['z_mdd_axes'][ok_m]
    lbls = npz_hc['mdd_subtype'][ok_m]
    pca = PCA(n_components=2, random_state=2024)
    pts = pca.fit_transform(x_ax)
    evr = pca.explained_variance_ratio_ * 100

    for c in (0, 1, 2):
        sel = lbls == c
        ax_a.scatter(pts[sel, 0], pts[sel, 1], color=sub_cols[c], alpha=0.68, s=26, edgecolor='white', lw=0.4, label=sub_names[c], zorder=3)
        mu = pts[sel].mean(axis=0)
        cov = np.cov(pts[sel].T)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order]
        ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        w, h = 2.0 * 1.5 * np.sqrt(np.maximum(vals, 1e-8))
        ell = Ellipse(xy=mu, width=w, height=h, angle=ang, edgecolor=sub_cols[c], facecolor=sub_cols[c], alpha=0.10, lw=1.5, ls='--', zorder=2)
        ax_a.add_patch(ell)
        ax_a.scatter([mu[0]], [mu[1]], color=sub_cols[c], marker='*', s=130, edgecolor='#111827', lw=0.7, zorder=5)

    ax_a.axhline(0, color='#cbd5e1', lw=0.8, zorder=1)
    ax_a.axvline(0, color='#cbd5e1', lw=0.8, zorder=1)
    ax_a.set_xlabel(f'机制主成分 PC1 ({evr[0]:.1f}% 方差)', fontsize=8.5)
    ax_a.set_ylabel(f'机制主成分 PC2 ({evr[1]:.1f}% 方差)', fontsize=8.5)
    ax_a.legend(loc='upper left', fontsize=7.5)
    ax_a.text(0.98, 0.04, 'HC 权重 Bootstrap ARI = 0.737\nMDD 权重 Bootstrap ARI = 0.836\n跨权重一致度 ARI = 0.758\n偏离总负荷无差异 (L2 p>=0.88)',
              transform=ax_a.transAxes, ha='right', va='bottom', fontsize=7.3,
              bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#94a3b8'))
    ax_a.spines['top'].set_visible(False); ax_a.spines['right'].set_visible(False)
    ax_a.set_title('(a) 全量有效 MDD (n=249) 机制四轴空间分型投影', loc='left', fontsize=10.5, fontweight='bold', pad=8)

    # --- (b) 三亚型机制轴与网络 FC 偏离指纹 (分组轮廓点线 + IQR) ---
    ax_b = fig.add_subplot(gs[0, 1])
    hc_prof = df_prof[df_prof['来源权重'] == 'HC']
    ax_items = [
        ('机制轴Z', '局部时间尺度失稳', '时间尺度失稳'),
        ('机制轴Z', '多尺度相位与频带失同步', '相位频带失同步'),
        ('机制轴Z', '跨网络协同耦合衰减', '跨网络协同衰减'),
        ('机制轴Z', '局灶噪声与轨迹残差扩张', '局灶噪声扩张'),
        ('网络Z_FC偏离', 'DMN', 'DMN FC偏离'),
        ('网络Z_FC偏离', 'FN', 'FN FC偏离'),
        ('网络Z_FC偏离', 'SMN', 'SMN FC偏离'),
    ]
    y_b = np.arange(len(ax_items))[::-1]
    ax_b.axvline(0, color='#374151', ls='--', lw=0.9)
    for c, dy, mk in ((0, 0.18, 'o'), (1, 0.0, 's'), (2, -0.18, '^')):
        sub_lbl = f'Subtype_{c + 1}'
        meds, q1, q3 = [], [], []
        for cat, feat, _ in ax_items:
            r = hc_prof[(hc_prof['亚型'] == sub_lbl) & (hc_prof['类别'] == cat) & (hc_prof['特征'] == feat)].iloc[0]
            m = float(r['中位数或比例'])
            iqr = float(r['IQR'])
            meds.append(m); q1.append(m - 0.5 * iqr); q3.append(m + 0.5 * iqr)
        ax_b.plot(meds, y_b + dy, color=sub_cols[c], marker=mk, lw=1.4, markersize=5.2, label=sub_names[c].split(' (')[0], zorder=4)
        for xi, lo, hi, yi in zip(meds, q1, q3, y_b + dy):
            ax_b.plot([lo, hi], [yi, yi], color=sub_cols[c], lw=1.1, alpha=0.55)
    for yi, (cat, feat, _) in zip(y_b, ax_items):
        qv = float(hc_prof[(hc_prof['亚型'] == 'Subtype_1') & (hc_prof['类别'] == cat) & (hc_prof['特征'] == feat)].iloc[0]['组间检验q'])
        tag = f'q={qv:.1e}' if qv < 1e-3 else f'q={qv:.4f}'
        ax_b.text(1.88, yi, tag, va='center', ha='left', fontsize=7.0, color='#111827')

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, _, lbl in ax_items], fontsize=8.2)
    ax_b.set_xlim(-1.45, 2.55)
    ax_b.set_xlabel('相对 HC-train 常模标准化偏差 Z（中位数 ± 0.5×IQR）', fontsize=8.5)
    ax_b.grid(axis='x', ls=':', color='#cbd5e1', alpha=0.6)
    ax_b.legend(loc='lower center', bbox_to_anchor=(0.45, 1.01), ncol=3, fontsize=7.1, columnspacing=0.9)
    ax_b.spines['top'].set_visible(False); ax_b.spines['right'].set_visible(False)
    ax_b.set_title('(b) 三亚型机制轴与网络 FC 偏离指纹分化', loc='left', fontsize=10.5, fontweight='bold', pad=24)

    # --- (c) 三亚型临床特征验证（首发率 / 用药率 / 病程）---
    ax_c = fig.add_subplot(gs[1, 0])
    sub_gs_c = gs[1, 0].subgridspec(1, 2, wspace=0.35)
    ax_c.axis('off')
    ax_c1 = fig.add_subplot(sub_gs_c[0, 0])
    x_c1 = np.arange(3)
    fe_vals = [float(hc_prof[(hc_prof['亚型'] == f'Subtype_{c+1}') & (hc_prof['特征'] == 'FirstEpisode')].iloc[0]['中位数或比例']) * 100 for c in (0, 1, 2)]
    med_vals = [float(hc_prof[(hc_prof['亚型'] == f'Subtype_{c+1}') & (hc_prof['特征'] == 'OnMedication')].iloc[0]['中位数或比例']) * 100 for c in (0, 1, 2)]
    w1 = 0.34
    b_fe = ax_c1.bar(x_c1 - w1 / 2, fe_vals, width=w1, color=['#2563eb', '#059669', '#dc2626'], alpha=0.88, label='首发比例 (%)')
    b_md = ax_c1.bar(x_c1 + w1 / 2, med_vals, width=w1, color=['#93c5fd', '#6ee7b7', '#fca5a5'], edgecolor='#374151', lw=0.6, hatch='//', label='正在用药比例 (%)')
    for bar, v in zip(b_fe, fe_vals):
        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=7.2)
    for bar, v in zip(b_md, med_vals):
        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=7.2)
    ax_c1.set_xticks(x_c1); ax_c1.set_xticklabels(['亚型 I', '亚型 II', '亚型 III'], fontsize=8.2)
    ax_c1.set_ylim(0, 114)
    ax_c1.set_ylabel('临床构成比例 (%)', fontsize=8.2)
    ax_c1.text(0.03, 0.97, '首发 q=0.0090*\n用药 q=0.0470*', transform=ax_c1.transAxes, va='top', fontsize=7.2, fontweight='bold')
    ax_c1.legend(loc='upper right', fontsize=6.7)
    ax_c1.spines['top'].set_visible(False); ax_c1.spines['right'].set_visible(False)

    ax_c2 = fig.add_subplot(sub_gs_c[0, 1])
    dur_med = [float(hc_prof[(hc_prof['亚型'] == f'Subtype_{c+1}') & (hc_prof['特征'] == 'IllnessDuration_Months')].iloc[0]['中位数或比例']) for c in (0, 1, 2)]
    dur_iqr = [float(hc_prof[(hc_prof['亚型'] == f'Subtype_{c+1}') & (hc_prof['特征'] == 'IllnessDuration_Months')].iloc[0]['IQR']) for c in (0, 1, 2)]
    hamd_med = [float(hc_prof[(hc_prof['亚型'] == f'Subtype_{c+1}') & (hc_prof['特征'] == 'HAMD17_Total')].iloc[0]['中位数或比例']) for c in (0, 1, 2)]
    bars_d = ax_c2.bar(x_c1, dur_med, width=0.52, color=[sub_cols[c] for c in (0, 1, 2)], alpha=0.82)
    for bar, v, iq, hm in zip(bars_d, dur_med, dur_iqr, hamd_med):
        ax_c2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.0f}月\n(HAMD={hm:.0f})', ha='center', fontsize=7.1)
    ax_c2.set_xticks(x_c1); ax_c2.set_xticklabels(['亚型 I', '亚型 II', '亚型 III'], fontsize=8.2)
    ax_c2.set_ylim(0, 50)
    ax_c2.set_ylabel('病程中位数 (月)', fontsize=8.2)
    ax_c2.text(0.04, 0.96, '病程 KW p=0.0225\n(q=0.075)\nHAMD 无组差 p=0.28', transform=ax_c2.transAxes, va='top', fontsize=7.2)
    ax_c2.spines['top'].set_visible(False); ax_c2.spines['right'].set_visible(False)
    ax_c.set_title('(c) 亚型临床病期与用药特征外部印证', loc='left', fontsize=10.5, fontweight='bold', pad=16)

    # --- (d) 聚类算法/K 值稳定性对比 + 混杂排雷门控 ---
    ax_d = fig.add_subplot(gs[1, 1])
    sub_gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.45)
    ax_d.axis('off')
    ax_d1 = fig.add_subplot(sub_gs_d[0, 0])
    ce_hc = df_ceval[(df_ceval['来源权重'] == 'HC') & (df_ceval['聚类范围'] == '全量有效MDD')]
    for algo, col, sym in (('KMeans', '#1d4ed8', 'o'), ('Ward', '#059669', 's'), ('GMM', '#9333ea', '^')):
        s = ce_hc[ce_hc['算法'] == algo].sort_values('K')
        ax_d1.plot(s['K'], s['Bootstrap_ARI均值'], color=col, marker=sym, lw=1.5, label=f'{algo} Boot')
    s_km = ce_hc[ce_hc['算法'] == 'KMeans'].sort_values('K')
    ax_d1.plot(s_km['K'], s_km['跨权重ARI'], color='#dc2626', marker='*', markersize=8, ls='--', lw=1.4, label='KMeans 跨权重')
    ax_d1.set_xticks([2, 3, 4]); ax_d1.set_xlabel('聚类数 K', fontsize=8.2)
    ax_d1.set_ylabel('稳定性 / 一致性 ARI', fontsize=8.2)
    ax_d1.set_ylim(0.0, 0.95)
    ax_d1.axhline(0.7, color='#64748b', ls=':', lw=0.8)
    ax_d1.legend(loc='upper right', fontsize=6.6)
    ax_d1.spines['top'].set_visible(False); ax_d1.spines['right'].set_visible(False)

    ax_d2 = fig.add_subplot(sub_gs_d[0, 1])
    cf_hc = df_conf[df_conf['来源权重'] == 'HC'].copy()
    cf_labels = {
        'Mean_FD_Jenkinson': '头动 FD_Jenk',
        'Mean_FD_Power': '头动 FD_Power',
        'Max_Trans_mm': '最大平移',
        'Max_Rot_deg': '最大旋转',
        'Version': 'V1/V2预处理',
        'Scanner_Vendor_Clean': '设备厂商',
        'Field_Strength_Label': '场强 1.5/3T',
        'Site_ID': '采集站点',
    }
    y_cf = np.arange(len(cf_hc))[::-1]
    neg_log_q = -np.log10(np.maximum(cf_hc['q'].to_numpy(float), 1e-6))
    ax_d2.barh(y_cf, neg_log_q, color='#64748b', alpha=0.82, height=0.58)
    ax_d2.axvline(-np.log10(0.05), color='#dc2626', ls='--', lw=1.2, label='FDR q=0.05 警戒线')
    for yi, (_, rr) in zip(y_cf, cf_hc.iterrows()):
        ax_d2.text(neg_log_q[len(cf_hc) - 1 - yi] + 0.04, yi, f"q={rr['q']:.2f}", va='center', fontsize=6.8)
    ax_d2.set_yticks(y_cf)
    ax_d2.set_yticklabels([cf_labels.get(c, c) for c in cf_hc['混杂因素']], fontsize=7.5)
    ax_d2.set_xlabel('$-\\log_{10}(\\mathrm{FDR}\\ q)$（全项 < 1.30 即无混杂）', fontsize=7.8)
    ax_d2.set_xlim(0, 1.65)
    ax_d2.legend(loc='upper right', bbox_to_anchor=(1.0, 0.98), fontsize=6.6)
    ax_d2.spines['top'].set_visible(False); ax_d2.spines['right'].set_visible(False)
    ax_d.set_title('(d) 聚类算法稳定性比较与亚型混杂排雷（全项不显著）', loc='left', fontsize=10.5, fontweight='bold', pad=16)

    fig.suptitle('阶段 2：两阶段“常模偏离 → 动力学机制”MDD 三亚型画像与临床/混杂检验', fontsize=12.5, fontweight='bold', y=0.985)
    return save_both(fig, out_dir, '图5_阶段2_MDD两阶段机制亚型画像')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--data_root', type=Path, default=default_data_root())
    ns = ap.parse_args()
    configure_style()
    out_dir = ns.out_dir.resolve()
    plot_fig4_normative_and_networks(out_dir, ns.data_root.resolve())
    plot_fig5_subtypes(out_dir)


if __name__ == '__main__':
    main()
