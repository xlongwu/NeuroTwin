# coding=utf-8
"""全脑 NPI 有向有效连接与相位门控出版级图表绘制脚本（遵循 plot-is-all-you-need 规范）。

输出：
- `图片/`：图6_阶段3_NPI有向有效连接与环路不对称性.pdf、图7_阶段3_相位门控微扰响应与全窗收敛.pdf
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
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.aal_atlas import load_analysis_atlas, resolve_atlas_path
from analysis.npi_perturbation import CONTROLLED_PHASE_ROIS, PHASE_NAMES
from analysis.perturbation_report import aal_coordinates
from analysis.plots.plot_mechanism_credibility import configure_style, save_both
from model import ROOT, default_data_root

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
RSN7 = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')
RSN7_SHORT = {'DMN': 'DMN', 'SN': 'SN', 'FN': 'FN', 'LN': 'LN', 'DAN': 'DAN', 'SMN': 'SMN', 'VN': 'VN'}
ROI_CN = {
    'Frontal_Mid_L': '左额中回 (DLPFC)',
    'Frontal_Mid_R': '右额中回 (DLPFC)',
    'Cingulum_Ant_L': '左前扣带回 (ACC)',
    'Cingulum_Ant_R': '右前扣带回 (ACC)',
    'Frontal_Med_Orb_L': '左眶内额上回',
    'Rectus_L': '左直回 (sgACC代理)',
    'Hippocampus_L': '左海马',
    'Hippocampus_R': '右海马',
    'Amygdala_L': '左杏仁核',
    'Precuneus_L': '左楔前叶',
    'Insula_L': '左脑岛',
    'Calcarine_L': '左距状裂皮层',
}


def _load_npz_mean(npz_root: Path, weight_tag: str, cohort: str) -> dict[str, np.ndarray]:
    with np.load(npz_root / f'正式概率方案_{weight_tag}_{cohort}/汇总.npz', allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def plot_fig6_directed_ec(out_dir: Path, data_root: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    npz_root = out_dir / '中间产物/阶段3_NPI有效连接'
    atlas = load_analysis_atlas(resolve_atlas_path(out_dir, data_root))
    coords, _ = aal_coordinates(atlas)
    rois = atlas['micro命名'].to_numpy(str)

    df_net = pd.read_csv(tbl / '阶段3_NPI有效连接_网络间有向流与不对称性.csv')
    df_node = pd.read_csv(tbl / '阶段3_NPI有效连接_节点拓扑与组间检验.csv')
    df_circ = pd.read_csv(tbl / '阶段3_NPI有效连接_临床环路与半衰期检验.csv')

    fig = plt.figure(figsize=(16.4, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.02, 1.16], hspace=0.40, wspace=0.30)

    # --- (a) 7x7 网络间有向有效连接强度 (HC权重为主，标注 p 与 BH-FDR q) ---
    ax_a = fig.add_subplot(gs[0, 0])
    sub_net = df_net[(df_net['来源权重'] == 'HC') & (df_net['标记'] == '网络EC绝对强度')].set_index('脑区或网络')
    mat_d = np.zeros((7, 7), dtype=np.float64)
    mat_p = np.ones((7, 7), dtype=np.float64)
    mat_q = np.ones((7, 7), dtype=np.float64)
    for i, s in enumerate(RSN7):
        for j, t in enumerate(RSN7):
            key = f'{s}->{t}'
            if key in sub_net.index:
                mat_d[i, j] = float(sub_net.loc[key, 'Cohens_d'])
                mat_p[i, j] = float(sub_net.loc[key, 'p'])
                mat_q[i, j] = float(sub_net.loc[key, 'q'])

    cmap_ec = LinearSegmentedColormap.from_list('ec_div', ['#2166ac', '#74add1', '#f7f7f7', '#f4a582', '#b2182b'])
    im = ax_a.imshow(mat_d, cmap=cmap_ec, vmin=-0.36, vmax=0.36, aspect='equal')
    for i in range(7):
        for j in range(7):
            val = mat_d[i, j]
            p_v, q_v = mat_p[i, j], mat_q[i, j]
            txt_col = '#ffffff' if abs(val) > 0.22 else '#1f2937'
            star = '**' if q_v < 0.05 else ('*' if p_v < 0.05 else '')
            ax_a.text(j, i, f'{val:+.2f}{star}', ha='center', va='center', fontsize=8.0, fontweight='bold' if star else 'normal', color=txt_col)
            if q_v < 0.05:
                ax_a.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor='#111827', lw=1.8))

    ax_a.set_xticks(range(7))
    ax_a.set_xticklabels([RSN7_SHORT[s] for s in RSN7], fontsize=8.8)
    ax_a.set_yticks(range(7))
    ax_a.set_yticklabels([RSN7_SHORT[s] for s in RSN7], fontsize=8.8)
    ax_a.set_xlabel('接收目标网络 (Receiver)', fontsize=9.2)
    ax_a.set_ylabel('扰动源网络 (Sender)', fontsize=9.2)
    cbar_a = fig.colorbar(im, ax=ax_a, fraction=0.044, pad=0.03, shrink=0.88)
    cbar_a.set_label("组差 Cohen's $d$ (MDD $-$ HC)", fontsize=8.3)
    ax_a.text(
        0.0, -0.18, '注：* $p<0.05$；黑框 ** 为 BH-FDR $q<0.05$（LN→SMN：$d=+0.34, p=0.0002, q=0.028$；MDD 权重复现 $d=+0.32, p=0.0014$）',
        transform=ax_a.transAxes, fontsize=7.6, color='#475569',
    )
    ax_a.set_title('(a) 7×7 网络间有向 EC 绝对强度组差（HC 权重）', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    # --- (b) 全脑 AAL116 Receiver_绝对接收 双权重空间投影脑图 ---
    ax_b_wrap = fig.add_subplot(gs[0, 1])
    ax_b_wrap.axis('off')
    sub_gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.10)
    cmap_rec = LinearSegmentedColormap.from_list('rec_div', ['#1d4e89', '#6ea8d9', '#f7f7f7', '#eb9b86', '#b8322a'])
    norm_r = Normalize(vmin=-0.26, vmax=0.26)

    rec_hc_vec = df_node[(df_node['来源权重'] == 'HC') & (df_node['标记'] == 'Receiver_绝对接收')].set_index('脑区或网络')
    rec_mdd_vec = df_node[(df_node['来源权重'] == 'MDD') & (df_node['标记'] == 'Receiver_绝对接收')].set_index('脑区或网络')
    v_hc = np.array([float(rec_hc_vec.loc[r, 'Cohens_d']) for r in rois], dtype=np.float64)
    v_mdd = np.array([float(rec_mdd_vec.loc[r, 'Cohens_d']) for r in rois], dtype=np.float64)
    rho_cross, p_cross = spearmanr(v_hc, v_mdd)

    for idx_w, (w_tag, w_title, sub_df, vals) in enumerate([
        ('HC', 'HC 权重（116/116 ICC≥0.5）', rec_hc_vec, v_hc),
        ('MDD', 'MDD 权重（116/116 ICC≥0.5）', rec_mdd_vec, v_mdd),
    ]):
        ax_b = fig.add_subplot(sub_gs_b[0, idx_w])
        ax_b.add_patch(Ellipse((0, -18), width=148, height=188, facecolor='#f8f9fa', edgecolor='#cbd5e1', lw=1.1, zorder=0))
        ax_b.plot([0, 0], [-108, 74], color='#cbd5e1', ls='--', lw=0.8, zorder=1)
        ax_b.text(-68, 70, 'L', fontsize=8, fontweight='bold', color='#64748b')
        ax_b.text(60, 70, 'R', fontsize=8, fontweight='bold', color='#64748b')

        sizes = 34 + 260 * np.abs(vals)
        ax_b.scatter(coords[:, 0], coords[:, 1], c=vals, cmap=cmap_rec, norm=norm_r, s=sizes, edgecolor='#1f2937', lw=0.55, zorder=3)

        p_arr = np.array([float(sub_df.loc[r, 'p']) for r in rois], dtype=np.float64)
        top_idx = np.argsort(p_arr)[:4]
        # 按脑区左右/前后位置分置外周四个角落，确保标注互不重叠
        outer_slots = [(-86, 56), (-90, -18), (-82, -88), (82, -78)]
        order_by_y = sorted(top_idx, key=lambda idx_r: -coords[idx_r, 1])
        slot_assign = {order_by_y[0]: outer_slots[0], order_by_y[1]: outer_slots[1]}
        rem = sorted(order_by_y[2:], key=lambda idx_r: coords[idx_r, 0])
        slot_assign[rem[0]] = outer_slots[2]
        slot_assign[rem[1]] = outer_slots[3]
        for ti in top_idx:
            tx, ty = slot_assign[ti]
            ha = 'right' if tx < 0 else 'left'
            lbl = (
                rois[ti]
                .replace('Frontal_Mid_Orb_L', 'F_Mid_Orb_L')
                .replace('Cerebelum_9_L', 'Cereb_9_L')
                .replace('Temporal_Inf_L', 'Temp_Inf_L')
                .replace('Occipital_Inf_L', 'Occip_Inf_L')
            )
            ax_b.annotate(
                f'{lbl}\nd={vals[ti]:+.2f}',
                xy=(coords[ti, 0], coords[ti, 1]),
                xytext=(tx, ty),
                fontsize=6.8, color='#111827', ha=ha, va='center',
                bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#cbd5e1', alpha=0.92),
                arrowprops=dict(arrowstyle='-', color='#64748b', lw=0.65),
                zorder=5,
            )

        ax_b.set_xlim(-142, 134)
        ax_b.set_ylim(-124, 94)
        ax_b.set_aspect('equal')
        ax_b.axis('off')
        ax_b.set_title(w_title, fontsize=9.3, fontweight='bold', pad=4)

    sm_b = plt.cm.ScalarMappable(cmap=cmap_rec, norm=norm_r)
    sm_b.set_array([])
    cax_b = fig.add_axes([0.59, 0.505, 0.27, 0.015])
    cb_b = fig.colorbar(sm_b, cax=cax_b, orientation='horizontal')
    cb_b.set_label("Receiver 绝对接收敏感度组差 Cohen's $d$（全脑 100% 负向，双权重 $\\rho=0.964$）", fontsize=8.0)
    cb_b.ax.tick_params(labelsize=7.5)
    ax_b_wrap.set_title('(b) 全脑节点接收敏感度空间投影（双权重跨区一致性 $p=1.2\\times 10^{-67}$）', fontsize=10.8, fontweight='bold', loc='left', pad=14)

    # --- (c) 临床环路与网络净流不对称性森林图 ---
    ax_c = fig.add_subplot(gs[1, 0])
    forest_specs = [
        ('net', '网络EC绝对强度', 'LN->SMN', 'LN → SMN 绝对流 *FDR'),
        ('net', '网络EC绝对强度', 'LN->VN', 'LN → VN 绝对流'),
        ('net', '网络净流不对称(绝对)', 'DMN->LN_minus_LN->DMN', 'DMN vs LN 净流不对称'),
        ('net', '网络净流不对称(绝对)', 'LN->SMN_minus_SMN->LN', 'LN vs SMN 净流不对称'),
        ('net', '网络EC绝对强度', 'LN->DAN', 'LN → DAN 绝对流'),
        ('circ', '全脑指标', '全脑H16残余能量比', '全脑 H16 残余能量比'),
        ('circ', '全脑指标', '全局EC不对称度均值', '全局 EC 不对称度均值'),
        ('circ', '临床环路有向EC', 'Limbic->DMN_绝对', 'Limbic → DMN（绝对）'),
        ('circ', '临床环路有向EC', 'DLPFC->Limbic_绝对', 'DLPFC → Limbic（绝对）'),
    ][::-1]

    y_pos = np.arange(len(forest_specs))
    ax_c.axvline(0.0, color='#475569', ls='--', lw=1.0, zorder=1)
    for w_idx, (w_tag, col_w, dy_off) in enumerate([('HC', '#2b5c8f', 0.14), ('MDD', '#c84b31', -0.14)]):
        for i, (src_t, mk_t, key_t, _) in enumerate(forest_specs):
            src_df = df_net if src_t == 'net' else df_circ
            row = src_df[(src_df['来源权重'] == w_tag) & (src_df['标记'] == mk_t) & (src_df['脑区或网络'] == key_t)]
            if row.empty:
                continue
            r0 = row.iloc[0]
            pr, lo, hi, p_val, q_val = float(r0['偏相关r']), float(r0['CI下限']), float(r0['CI上限']), float(r0['p']), float(r0['q'])
            yy = i + dy_off
            ax_c.plot([lo, hi], [yy, yy], color=col_w, lw=1.8, alpha=0.88, zorder=2)
            ax_c.scatter([pr], [yy], color=col_w, s=46 if q_val < 0.05 else 34, edgecolor='white', lw=0.6, zorder=3)
            if w_tag == 'HC':
                sig_txt = f'$q$={q_val:.3f}' if q_val < 0.1 else f'$p$={p_val:.3f}'
                ax_c.text(0.305, i, sig_txt, va='center', ha='left', fontsize=7.6,
                          fontweight='bold' if q_val < 0.05 else 'normal',
                          color='#b2182b' if q_val < 0.05 else ('#1f2937' if p_val < 0.05 else '#64748b'))

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([x[3] for x in forest_specs], fontsize=8.4)
    ax_c.set_xlim(-0.24, 0.39)
    ax_c.axvline(0.295, color='#e2e8f0', lw=0.8)
    ax_c.text(0.305, len(forest_specs) - 0.35, 'HC权重检验', fontsize=7.6, color='#475569', fontweight='bold')
    ax_c.set_xlabel('控年龄/性别/站点/FD 偏相关 $r$（± 95% Bootstrap CI）', fontsize=9.2)
    ax_c.grid(axis='x', linestyle=':', alpha=0.45)
    ax_c.legend(
        handles=[
            Line2D([0], [0], color='#2b5c8f', marker='o', lw=1.8, markersize=5.5, label='HC 权重'),
            Line2D([0], [0], color='#c84b31', marker='o', lw=1.8, markersize=5.5, label='MDD 权重'),
        ],
        loc='lower left', frameon=True, framealpha=0.9, fontsize=8.0,
    )
    ax_c.set_title('(c) 跨网络流、全局不对称与经典环路森林图', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    # --- (d) 脉冲微扰级联时空传播能量曲线 (tau=1..32 TR) ---
    ax_d = fig.add_subplot(gs[1, 1])
    tau = np.arange(1, 33)
    style_map = [
        ('HC权重', 'HC', '#2b5c8f', '-', 'HC 权重 · HC 队列 (n=218)'),
        ('HC权重', 'MDD', '#6ea8d9', '--', 'HC 权重 · MDD 队列 (n=251)'),
        ('MDD权重', 'HC', '#b2182b', '-', 'MDD 权重 · HC 队列 (n=218)'),
        ('MDD权重', 'MDD', '#f4a582', '--', 'MDD 权重 · MDD 队列 (n=251)'),
    ]
    for w_tag, coh, col_l, ls, lbl in style_map:
        d_npz = _load_npz_mean(npz_root, w_tag, coh)
        ecurve = d_npz['energy_curve_mean']  # [N, 32]
        med = np.median(ecurve, axis=0)
        q25 = np.percentile(ecurve, 25, axis=0)
        q75 = np.percentile(ecurve, 75, axis=0)
        ax_d.plot(tau, med, color=col_l, ls=ls, lw=2.0, label=lbl, zorder=3)
        if coh == 'HC':
            ax_d.fill_between(tau, q25, q75, color=col_l, alpha=0.10, zorder=1)

    ax_d.axvline(9, color='#94a3b8', ls=':', lw=1.0)
    ax_d.axvline(16, color='#94a3b8', ls=':', lw=1.0)
    ax_d.annotate(
        '传播峰值 ($\\tau=9$ TR)', xy=(9.0, 0.0765), xytext=(1.5, 0.078),
        fontsize=7.9, color='#1e293b', fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='#475569', lw=0.85),
    )
    ax_d.text(17.0, 0.036, 'H16 残余比:\nHC>MDD ($d=-0.25/-0.29$)\n半衰期 $\\approx 1.75\\text{--}1.87$ TR', fontsize=7.8, color='#334155',
              bbox=dict(boxstyle='round,pad=0.28', fc='#f8fafc', ec='#cbd5e1', alpha=0.94))
    ax_d.set_xlabel('微扰后推演步长 $\\tau$ (TR)', fontsize=9.2)
    ax_d.set_ylabel('全脑 L2 差分响应幅度（中位数与 IQR）', fontsize=9.2)
    ax_d.set_xlim(1, 32)
    ax_d.set_ylim(0.0, 0.088)
    ax_d.grid(axis='both', linestyle=':', alpha=0.45)
    ax_d.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.0)
    ax_d.set_title('(d) 脉冲级联传播能量演化与 H16 阻尼衰减曲线', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    fig.suptitle(
        '图 6：阶段 3 全脑 NPI 有向有效连接（δ=0.02 SD）网络不对称性、节点接收敏感度与级联衰减',
        fontsize=12.6, fontweight='bold', y=0.985,
    )
    return save_both(fig, out_dir, '图6_阶段3_NPI有向有效连接与环路不对称性')


def plot_fig7_phase_and_robustness(out_dir: Path, data_root: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    npz_root = out_dir / '中间产物/阶段3_NPI有效连接'

    df_nat = pd.read_csv(tbl / '阶段3_NPI有效连接_自然相位门控汇总.csv')
    df_ctrl = pd.read_csv(tbl / '阶段3_NPI有效连接_受控12ROI相位门控检验.csv')
    df_moran = pd.read_csv(tbl / '阶段3_NPI有效连接_空间先验收敛.csv')
    df_sens = pd.read_csv(tbl / '阶段3_NPI有效连接_敏感性复核.csv')

    fig = plt.figure(figsize=(16.4, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.05], hspace=0.40, wspace=0.28)

    # --- (a) 全脑自然相位四象限微扰门控响应 (Raincloud / 提琴 + 中位数折线) ---
    ax_a = fig.add_subplot(gs[0, 0])
    sub_gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.18)
    ax_a.axis('off')
    for idx_w, (w_tag, w_title) in enumerate([('HC', 'HC 权重（Friedman $p<10^{-28}$）'), ('MDD', 'MDD 权重（波峰 $q=0.044$）')]):
        ax_p = fig.add_subplot(sub_gs_a[0, idx_w])
        d_hc = _load_npz_mean(npz_root, f'{w_tag}权重', 'HC')['nat_phase_mean']   # [218, 4]
        d_mdd = _load_npz_mean(npz_root, f'{w_tag}权重', 'MDD')['nat_phase_mean']  # [251, 4]
        med_hc, med_mdd = np.median(d_hc, axis=0), np.median(d_mdd, axis=0)
        xs = np.arange(4)

        vp_hc = ax_p.violinplot([d_hc[:, k] for k in range(4)], positions=xs - 0.16, widths=0.26, showmeans=False, showmedians=False, showextrema=False)
        vp_mdd = ax_p.violinplot([d_mdd[:, k] for k in range(4)], positions=xs + 0.16, widths=0.26, showmeans=False, showmedians=False, showextrema=False)
        for b in vp_hc['bodies']:
            b.set_facecolor('#2b5c8f')
            b.set_alpha(0.32)
        for b in vp_mdd['bodies']:
            b.set_facecolor('#c84b31')
            b.set_alpha(0.32)

        ax_p.boxplot([d_hc[:, k] for k in range(4)], positions=xs - 0.16, widths=0.12, patch_artist=True,
                     showfliers=False, boxprops=dict(fc='#2b5c8f', alpha=0.55, lw=0.8),
                     medianprops=dict(color='white', lw=1.4), whiskerprops=dict(color='#2b5c8f', lw=0.9),
                     capprops=dict(color='#2b5c8f', lw=0.9))
        ax_p.boxplot([d_mdd[:, k] for k in range(4)], positions=xs + 0.16, widths=0.12, patch_artist=True,
                     showfliers=False, boxprops=dict(fc='#c84b31', alpha=0.55, lw=0.8),
                     medianprops=dict(color='white', lw=1.4), whiskerprops=dict(color='#c84b31', lw=0.9),
                     capprops=dict(color='#c84b31', lw=0.9))

        ax_p.plot(xs - 0.16, med_hc, color='#1e3a8a', lw=1.8, marker='o', ms=4.5, label='HC 队列' if idx_w == 0 else None, zorder=4)
        ax_p.plot(xs + 0.16, med_mdd, color='#991b1b', lw=1.8, marker='s', ms=4.2, label='MDD 队列' if idx_w == 0 else None, zorder=4)

        if w_tag == 'MDD':
            ax_p.annotate('*$q$=0.044 ($d=-0.125$)', xy=(0.16, 0.0365), xytext=(0.45, 0.0462),
                          ha='left', fontsize=7.6, fontweight='bold', color='#991b1b',
                          arrowprops=dict(arrowstyle='->', color='#991b1b', lw=0.9))

        ax_p.set_xticks(xs)
        ax_p.set_xticklabels(PHASE_NAMES, fontsize=8.4)
        ax_p.set_ylim((0.015, 0.042) if w_tag == 'HC' else (0.018, 0.051))
        ax_p.set_ylabel('全脑自然相位响应幅度' if idx_w == 0 else '', fontsize=8.8)
        ax_p.grid(axis='y', linestyle=':', alpha=0.45)
        ax_p.set_title(w_title, fontsize=9.1, fontweight='bold', pad=6)
        if idx_w == 0:
            ax_p.legend(loc='lower right', fontsize=7.8, frameon=True, framealpha=0.9)

    ax_a.set_title('(a) 全脑自然相位四象限门控效应（下降沿最高 > 波谷最低）', fontsize=10.8, fontweight='bold', loc='left', pad=22)

    # --- (b) 受控 12-ROI 相位调制指数 (PMI) 与四相位 Friedman -log10(p) ---
    ax_b = fig.add_subplot(gs[0, 1])
    sub_pmi = df_ctrl[df_ctrl['标记'] == '相位调制指数PMI']
    hc_pmi = sub_pmi[sub_pmi['来源权重'] == 'HC'].set_index('脑区或网络')
    mdd_pmi = sub_pmi[sub_pmi['来源权重'] == 'MDD'].set_index('脑区或网络')

    rois_ord = list(CONTROLLED_PHASE_ROIS)[::-1]
    yy = np.arange(len(rois_ord))
    h_p_hc = -np.log10(np.clip([float(hc_pmi.loc[r, 'HC四相位Friedman_p']) for r in rois_ord], 1e-6, 1.0))
    m_p_hc = -np.log10(np.clip([float(mdd_pmi.loc[r, 'HC四相位Friedman_p']) for r in rois_ord], 1e-6, 1.0))
    m_p_mdd = -np.log10(np.clip([float(mdd_pmi.loc[r, 'MDD四相位Friedman_p']) for r in rois_ord], 1e-6, 1.0))

    ax_b.axvline(-np.log10(0.05), color='#b2182b', ls='--', lw=1.1, label='$p=0.05$ 相位门控阈值')
    ax_b.barh(yy + 0.22, h_p_hc, height=0.22, color='#2b5c8f', alpha=0.88, label='HC权重 · HC队列')
    ax_b.barh(yy, m_p_hc, height=0.22, color='#6ea8d9', alpha=0.88, label='MDD权重 · HC队列')
    ax_b.barh(yy - 0.22, m_p_mdd, height=0.22, color='#c84b31', alpha=0.85, label='MDD权重 · MDD队列')

    for i, r in enumerate(rois_ord):
        pmi_hc = float(hc_pmi.loc[r, 'HC均值'])
        pmi_mdd = float(mdd_pmi.loc[r, 'MDD均值'])
        max_x = max(h_p_hc[i], m_p_hc[i], m_p_mdd[i])
        tx = max(max_x + 0.06, 1.36) if 1.00 <= max_x <= 1.33 else max_x + 0.06
        ax_b.text(tx, i, f'PMI {pmi_hc:.2f}/{pmi_mdd:.2f}', va='center', fontsize=7.3, color='#334155')

    ax_b.set_yticks(yy)
    ax_b.set_yticklabels([ROI_CN[r] for r in rois_ord], fontsize=8.0)
    ax_b.set_xlim(0, 4.15)
    ax_b.set_xlabel('四相位反演 Friedman 检验 $-\\log_{10}(p)$（附注均态 PMI 探索描述）', fontsize=8.9)
    ax_b.grid(axis='x', linestyle=':', alpha=0.45)
    ax_b.legend(loc='center right', bbox_to_anchor=(0.985, 0.56), fontsize=7.6, frameon=True, framealpha=0.94)
    ax_b.set_title('(b) 受控 12 个核心 ROI 四相位门控检验与调制指数', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    # --- (c) 空间先验收敛 (Moran Spatial Null vs Observed |r|) ---
    ax_c = fig.add_subplot(gs[1, 0])
    df_moran = df_moran.copy()
    df_moran['标签'] = df_moran['来源权重'] + ' · ' + df_moran['空间范围'].str.replace('AAL', '') + ' · ' + df_moran['先验环路'].str.replace('_LN', '').str.replace('_sgACC代理', '/sgACC')
    df_moran = df_moran.iloc[::-1].reset_index(drop=True)
    ym = np.arange(len(df_moran))
    for i, row in df_moran.iterrows():
        lo, hi = float(row['零分布2.5%']), float(row['零分布97.5%'])
        obs = float(row['绝对偏r与先验相关r'])
        pv, qv = float(row['空间置换p']), float(row['空间BH_q'])
        col_m = '#2b5c8f' if row['来源权重'] == 'HC' else '#c84b31'
        ax_c.plot([lo, hi], [i, i], color='#94a3b8', lw=4.5, alpha=0.45, solid_capstyle='round', zorder=1)
        ax_c.scatter([obs], [i], color='#b2182b' if pv < 0.05 else col_m, s=56 if pv < 0.05 else 42, edgecolor='white', lw=0.7, zorder=3)
        ax_c.text(hi + 0.02, i, f'r={obs:.2f}, p={pv:.3f}', va='center', fontsize=7.5,
                  fontweight='bold' if pv < 0.05 else 'normal',
                  color='#b2182b' if pv < 0.05 else '#475569')

    ax_c.axvline(0.0, color='#475569', ls='--', lw=0.9)
    ax_c.set_yticks(ym)
    ax_c.set_yticklabels(df_moran['标签'], fontsize=7.8)
    ax_c.set_xlim(-0.37, 0.56)
    ax_c.set_xlabel('空间自相关零分布 95% 区间（灰条）vs 实测 |偏r| 与环路先验相关 $r$', fontsize=8.8)
    ax_c.grid(axis='x', linestyle=':', alpha=0.45)
    ax_c.set_title('(c) Receiver 异常脑图与经典环路先验空间置换收敛检验', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    # --- (d) 阶段 3 多重敏感性复核与 δ=0.02 镜像线性度门禁 ---
    ax_d = fig.add_subplot(gs[1, 1])
    sens_keys = ['仅TR2s', '严格低头动', '仅V2', '仅V1']
    sens_lbls = ['仅 TR=2.0s', '严格低头动\n(FD≤0.2)', '仅 V2 队列\n(6mm+AROMA)', '仅 V1 队列\n(DPARSF 4mm)']
    xs_s = np.arange(len(sens_keys))
    hc_s = df_sens[df_sens['来源权重'] == 'HC'].set_index('敏感性口径')
    mdd_s = df_sens[df_sens['来源权重'] == 'MDD'].set_index('敏感性口径')

    vals_hc = [float(hc_s.loc[k, '偏相关r_Spearman_rho']) for k in sens_keys]
    vals_mdd = [float(mdd_s.loc[k, '偏相关r_Spearman_rho']) for k in sens_keys]
    b1 = ax_d.bar(xs_s - 0.17, vals_hc, width=0.32, color='#2b5c8f', alpha=0.88, label='HC 权重 (129 有效指标)')
    b2 = ax_d.bar(xs_s + 0.17, vals_mdd, width=0.32, color='#c84b31', alpha=0.88, label='MDD 权重 (218 有效指标)')

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_d.text(bar.get_x() + bar.get_width() / 2, h - 0.055, f'{h:.3f}', ha='center', va='center', fontsize=8.0, fontweight='bold', color='white')

    ax_d.axhline(0.70, color='#64748b', ls='--', lw=1.0)
    ax_d.text(3.45, 0.72, '稳健参考线 0.70', ha='right', fontsize=7.8, color='#334155')
    ax_d.set_xticks(xs_s)
    ax_d.set_xticklabels(sens_lbls, fontsize=8.3)
    ax_d.set_ylim(0.0, 1.18)
    ax_d.set_ylabel('与全量主口径偏相关 $r$ 的 Spearman $\\rho$', fontsize=9.0)
    ax_d.grid(axis='y', linestyle=':', alpha=0.45)
    ax_d.legend(loc='upper right', fontsize=8.0, frameon=True, framealpha=0.92)

    v12_hc = float(hc_s.loc['V1vsV2一致度', '显著项同向率'])
    v12_mdd = float(mdd_s.loc['V1vsV2一致度', '显著项同向率'])
    note_txt = (
        f'注：V1 vs V2 同向率 {v12_hc:.1%} (HC) / {v12_mdd:.1%} (MDD)；'
        'δ=0.02 SD 线性度 0.896–0.900 (HC) / 0.878–0.882 (MDD)，远超 0.70 门禁（δ=1.0 为 -0.038）'
    )
    ax_d.text(0.0, -0.21, note_txt, transform=ax_d.transAxes, fontsize=7.4, color='#334155')
    ax_d.set_title('(d) 协议/头动/预处理敏感性与脉冲线性度验证', fontsize=10.8, fontweight='bold', loc='left', pad=10)

    fig.suptitle(
        '图 7：阶段 3 相位门控微扰响应、空间自相关先验收敛与跨协议敏感性稳健性验证',
        fontsize=12.6, fontweight='bold', y=0.985,
    )
    return save_both(fig, out_dir, '图7_阶段3_相位门控微扰响应与全窗收敛')


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='绘制阶段 3 NPI 有向有效连接与相位门控图表')
    ap.add_argument('--data_root', type=str, default=str(default_data_root()))
    ap.add_argument('--out_dir', type=str, default=str(DEFAULT_OUT))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    out_dir = Path(args.out_dir)
    data_root = Path(args.data_root)
    p6_pdf, p6_png = plot_fig6_directed_ec(out_dir, data_root)
    p7_pdf, p7_png = plot_fig7_phase_and_robustness(out_dir, data_root)
    print(f'[阶段3绘图] 完成: {p6_pdf} | {p6_png}')
    print(f'[阶段3绘图] 完成: {p7_pdf} | {p7_png}')


if __name__ == '__main__':
    main()
