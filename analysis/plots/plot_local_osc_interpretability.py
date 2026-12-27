# coding=utf-8
"""局域复振子与共享阻尼校准方案可解释性分析（Q1–Q4）出版级中文 PDF 绘图脚本。

严格遵循《局域复振子与共享阻尼校准可解释性分析方案》与 plot-is-all-you-need 样板规范：
  - 图 1（Q1）：stacked-percent-bars-ribbons + oa-geo-tc-20-5365-2026-f06 + oa-geo-essd-17-965-2025-f17 + raincloud-median-badges
  - 图 2（Q2）：oa-bio-plos-pcbi-1008657-f06 + oa-geo-hess-30-629-2026-f07 + stacked-bars-two-part-rank + 分组梯度对比
  - 图 3（Q3）：oa-bio-plos-pbio-3002856-f06 + grouped-stacked-rounded-bars + oa-bio-plos-pcbi-1011915-f03 + oa-bio-plos-pcbi-1007396-f02
  - 图 4（Q4）：oa-tech-pone-0255450-f01 + interaction-ring-waterfall + oa-tech-pone-0116670-f16 + raincloud-median-badges + oa-geo-hess-30-629-2026-f07

归档规约：图片/ 目录严格仅保存中文命名 .pdf 矢量图；可选审图 PNG 仅输出至 中间产物/可视化草图/。
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Optional

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-local-osc-interp-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.plots.plot_local_osc_performance import (
    HC_COLOR,
    MDD_COLOR,
    RAINCLOUD_PALETTE,
    _configure_fonts,
    _draw_raincloud_column,
    _save_figure,
)

RSN_ORDER = ['DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN']


def make_fig1_q1_multiscale(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图1（Q1）：多时间尺度时空交互与双复振子表征机制。"""
    tdir = out_dir / '表格'
    df_path = pd.read_csv(tdir / 'Q1_均值路径分解与干预对照.csv')
    df_ab = pd.read_csv(tdir / 'Q1_双复振子七臂保边际核消融.csv')
    df_cort = pd.read_csv(tdir / 'Q1_局域复振子皮层参数与DMD对齐.csv')
    cache = np.load(out_dir / '中间产物/Q1_绘图缓存.npz')

    fig = plt.figure(figsize=(15.6, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25, left=0.055, right=0.975, top=0.90, bottom=0.07)
    fig.suptitle('Q1 多时间尺度表征机制：均值路径时空–频带接力与残差双复振子保边际解耦', fontsize=13.2, fontweight='bold')

    # (a) stacked-percent-bars-ribbons: 6 sub-horizons mean 3-path share (HC)
    ax_a = fig.add_subplot(gs[0, 0])
    sh = df_path[(df_path['队列'] == 'HC') & (df_path['分析类型'] == '三路径份额分解')]
    segs = ['H1-4', 'H5-8', 'H9-12', 'H13-16', 'H17-24', 'H25-32']
    sh = sh.set_index('分组或干预臂').reindex(segs)
    cpm = sh['CPM份额'].to_numpy(float) * 100.0
    base = sh['基础振荡份额'].to_numpy(float) * 100.0
    gate = sh['振荡增益份额'].to_numpy(float) * 100.0
    xs = np.arange(len(segs))
    bw = 0.56
    cols = ['#27348b', '#7f9fcb', '#f4665b']
    pale = ['#c7d0e8', '#dce6f3', '#fbd3cf']
    lbls = ['CPM 时空主干 α(h)·x_CPM', '基础小波振荡 (1−α(h))·x_osc', '振荡修正增益 g(h)·x_osc']
    bottoms = [np.zeros_like(cpm), cpm, cpm + base]
    heights = [cpm, base, gate]
    for ci, (bt, ht, c, pc, lb) in enumerate(zip(bottoms, heights, cols, pale, lbls)):
        # Pale connecting ribbons between adjacent bars
        for j in range(len(segs) - 1):
            x0, x1 = xs[j] + bw / 2, xs[j + 1] - bw / 2
            poly = Polygon(
                [(x0, bt[j]), (x1, bt[j + 1]), (x1, bt[j + 1] + ht[j + 1]), (x0, bt[j] + ht[j])],
                closed=True, facecolor=pc, edgecolor='none', alpha=0.72, zorder=1,
            )
            ax_a.add_patch(poly)
        ax_a.bar(xs, ht, bottom=bt, width=bw, color=c, edgecolor='white', linewidth=0.9, label=lb, zorder=3)
        for j in range(len(segs)):
            if ht[j] >= 7.0:
                tc = 'white' if ci == 0 else '#111111'
                ax_a.text(xs[j], bt[j] + ht[j] / 2, f'{ht[j]:.0f}%', ha='center', va='center',
                          fontsize=8.2, fontweight='bold', color=tc, zorder=4)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(segs, fontsize=8.5)
    ax_a.set_ylim(0, 116)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel('归一化路径 L2 能量占比 (%)', fontsize=8.6)
    ax_a.set_title('(a) 均值预测三路径随预测时距接力（HC，重建中位误差<1e-4）', loc='left', fontsize=9.8, fontweight='bold')
    ax_a.legend(fontsize=7.3, loc='upper center', ncol=3, frameon=True, framealpha=0.92)

    # (b) oa-geo-tc-20-5365-2026-f06: Top gamma_graph(l,h) + Bottom R_inter(h,b) heatmap sharing H1..32
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.65], hspace=0.10)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    gamma = cache['HC_gamma_graph_3x32']  # [3, 32]
    r_inter = cache['HC_R_inter_3x32']    # [3, 32]
    hs = np.arange(1, 33)
    for si, (col_s, lbl_s) in enumerate((('#27348b', 'Loop 第1轮'), ('#7b5fb8', 'Loop 第2轮'), ('#b5121b', 'Loop 第3轮'))):
        ax_b1.plot(hs, gamma[si], color=col_s, lw=1.7, label=lbl_s)
    ax_b1.axhline(1.0, color='#666666', ls=':', lw=0.8)
    ax_b1.set_ylim(0.45, 1.45)
    ax_b1.set_ylabel('图门控 γ(l,h)', fontsize=8.2)
    ax_b1.set_title('(b) Loop Core 时距自适应图门控与“时距 × 频带”跨区交互占比 R_inter', loc='left', fontsize=9.8, fontweight='bold')
    ax_b1.grid(alpha=0.22)
    ax_b1.legend(fontsize=7.4, ncol=3, loc='upper right', frameon=True, framealpha=0.92)
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    im = ax_b2.imshow(r_inter, aspect='auto', cmap='viridis', extent=[0.5, 32.5, 2.5, -0.5], vmin=0.0, vmax=max(0.5, float(r_inter.max())))
    ax_b2.set_yticks([0, 1, 2])
    ax_b2.set_yticklabels(['Slow-5\n(0.010–0.027 Hz)', 'Slow-4\n(0.027–0.073 Hz)', 'Mid\n(≥0.073 Hz)'], fontsize=8.0)
    ax_b2.set_xticks([1, 8, 16, 24, 32])
    ax_b2.set_xlabel('预测时距 h (TR, 1 TR=2 s)', fontsize=8.5)
    cb = fig.colorbar(im, ax=ax_b2, fraction=0.032, pad=0.02)
    cb.set_label('跨区交互占比 R_inter', fontsize=8.0)

    # (c) oa-geo-essd-17-965-2025-f17: Diverging stacked contribution bars + black net-gain dots (HC & MDD)
    ax_c = fig.add_subplot(gs[1, 0])
    ab_hc = df_ab[df_ab['队列'] == 'HC'].set_index('反事实臂')
    lags = [1, 2, 4, 3, 5, 8]
    lx = np.arange(len(lags))
    g_sh = np.array([float(ab_hc.loc['Arm2_仅共享复振子', f'G_{l}']) for l in lags])
    g_lo = np.array([float(ab_hc.loc['Arm3_仅局域复振子', f'G_{l}']) for l in lags])
    g_in = np.array([float(ab_hc.loc['非加性交互_Full减Shared减Local', f'G_{l}']) for l in lags])
    g_fu = np.array([float(ab_hc.loc['Arm0_完整校准', f'G_{l}']) for l in lags])
    g_no = np.array([float(ab_hc.loc['Arm4_实局域无旋转', f'G_{l}']) for l in lags])

    ax_c.axvspan(2.5, 5.5, color='#f8f1f1', alpha=0.85, zorder=0)
    ax_c.axhline(0.0, color='#111111', lw=0.95, zorder=1)
    pos_b = np.zeros(len(lags))
    neg_b = np.zeros(len(lags))
    for vals, col, lb in (
        (g_sh, '#3b4899', '共享复振子净贡献 (仅共享臂)'),
        (g_lo, '#5aa78e', '局域复振子净贡献 (仅局域臂)'),
        (g_in, '#e78ac3', '两核非加性协同交互项'),
    ):
        p_v = np.maximum(vals, 0.0)
        n_v = np.minimum(vals, 0.0)
        ax_c.bar(lx, p_v, bottom=pos_b, width=0.52, color=col, edgecolor='white', lw=0.6, label=lb, zorder=3)
        ax_c.bar(lx, n_v, bottom=neg_b, width=0.52, color=col, edgecolor='white', lw=0.6, zorder=3)
        pos_b += p_v
        neg_b += n_v
    ax_c.scatter(lx, g_fu, s=56, color='#111111', zorder=5, label='完整 V9 校准净增益 G_d')
    ax_c.plot(lx, g_no, color='#b5121b', ls='--', marker='x', markersize=5.5, lw=1.3, zorder=4, label='关闭局域旋转 (ω_u=0 实 AR1)')
    ax_c.set_xticks(lx)
    ax_c.set_xticklabels([f'lag {l}\n({"拟合" if l in (1,2,4) else "留出"})' for l in lags], fontsize=8.2)
    ax_c.set_ylabel('纯时间依赖增益 G_d (↑)', fontsize=8.6)
    ax_c.set_title('(c) 七臂保边际核解耦：共享/局域复振子与非加性交互贡献（HC）', loc='left', fontsize=9.8, fontweight='bold')
    ax_c.grid(axis='y', alpha=0.25)
    ax_c.legend(fontsize=7.4, loc='upper right', frameon=True)

    # (d) raincloud-median-badges: 116-ROI static local freq_u_hz across 7 RSN networks
    ax_d = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(20261225)
    for ni, net in enumerate(RSN_ORDER):
        arr = cache[f'HC_net_{net}_freq_u']
        _draw_raincloud_column(ax_d, float(ni), arr, RAINCLOUD_PALETTE[ni % len(RAINCLOUD_PALETTE)], rng=rng, width=0.35, show_badge=True)
    # Cross-seed consistency annotation
    cs_sub = df_cort[(df_cort['队列'] == 'HC') & (df_cort['维度'] == '跨种子空间一致性')]
    cs_rho = float(cs_sub['freq_u_Hz均值'].mean()) if not cs_sub.empty else np.nan
    ax_d.axhspan(0.020, 0.027, color='#eef5fc', alpha=0.70, zorder=0)
    ax_d.axhspan(0.027, 0.056, color='#fdf4f0', alpha=0.45, zorder=0)
    ax_d.axhline(0.027, color='#3b4899', ls=':', lw=0.95, zorder=1)
    ax_d.set_ylim(0.021, 0.055)
    ax_d.text(6.45, 0.0235, 'Slow-5 (<0.027 Hz)', fontsize=7.5, color='#3b4899', ha='right', fontweight='bold')
    ax_d.text(6.45, 0.0515, 'Slow-4 (0.027–0.073 Hz)', fontsize=7.5, color='#b5121b', ha='right', fontweight='bold')
    ax_d.text(
        0.02, 0.96, f'注：静态 ROI 群体参数（非被试个体频率）\n三随机种子空间一致 Spearman ρ = {cs_rho:.3f}',
        transform=ax_d.transAxes, va='top', ha='left', fontsize=7.6,
        bbox=dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='#d0d7de', alpha=0.92),
    )
    ax_d.set_xticks(np.arange(len(RSN_ORDER)))
    ax_d.set_xticklabels(RSN_ORDER, fontsize=8.6, fontweight='bold')
    ax_d.set_ylabel('116-ROI 静态局域固有主频 f_u (Hz)', fontsize=8.6)
    ax_d.set_title('(d) 局域复振子固有主频七网络皮层分布（HC 主权重，N=116 ROI）', loc='left', fontsize=9.8, fontweight='bold')
    ax_d.grid(axis='y', alpha=0.25)

    _save_figure(fig, out_dir / '图片/图1_Q1多时间尺度时空交互与双复振子机制.pdf', preview_dir)


def make_fig2_q2_individuality(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图2（Q2）：个体特异性指纹、组件替换反事实与特质–状态层级验证。"""
    tdir = out_dir / '表格'
    df_fp = pd.read_csv(tdir / 'Q2_四层级个体指纹与无重叠核验.csv')
    df_rep = pd.read_csv(tdir / 'Q2_组件群体均值替换反事实.csv')
    df_ts = pd.read_csv(tdir / 'Q2_特质状态方差分解与ICC准入表.csv')
    df_acw = pd.read_csv(tdir / 'Q2_个体化皮层时间尺度层级.csv')
    cache = np.load(out_dir / '中间产物/Q2_绘图缓存.npz')

    fig = plt.figure(figsize=(15.8, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25, left=0.06, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('Q2 个体特异性与非平均化：四层级脑指纹、组件替换定位与特质–状态时间尺度层级', fontsize=13.2, fontweight='bold')

    # (a) oa-bio-plos-pcbi-1008657-f06: Self vs Other similarity boxplots across 4 levels (HC)
    ax_a = fig.add_subplot(gs[0, 0])
    layers = [
        ('层级1_真实历史FC', '真实历史\nFC'),
        ('层级1_均值预测FC32', '均值预测\nFC32'),
        ('层级1_系综平均FC32', '系综平均\nFC32'),
        ('层级2_预测空间协方差Σ', '空间协方差\nΣ_h'),
        ('层级2_低秩载荷子空间L', '载荷子空间\nL_h'),
        ('层级3_跨时距协方差C_lag1', '跨时距\nC_lag1'),
        ('层级4_共享阻尼偏移Δa_z', '阻尼偏移\nΔa_z'),
        ('层级4_共享复振子参数', '共享振子\n(ρ_z,f_z)'),
        ('层级4_小波物理谱摘要', '小波谱\n摘要'),
    ]
    fp_hc = df_fp[df_fp['队列'] == 'HC'].set_index('表征层级')
    xs = np.arange(len(layers))
    for li, (lkey, _) in enumerate(layers):
        s_v = cache[f'HC__fp_self__{lkey}']
        o_v = cache[f'HC__fp_other__{lkey}']
        bp1 = ax_a.boxplot([s_v], positions=[li - 0.17], widths=0.28, patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor=HC_COLOR, alpha=0.55, edgecolor=HC_COLOR),
                           medianprops=dict(color='#111111', lw=1.4), whiskerprops=dict(color=HC_COLOR), capprops=dict(color=HC_COLOR))
        bp2 = ax_a.boxplot([o_v], positions=[li + 0.17], widths=0.28, patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor='#cbd5e1', alpha=0.85, edgecolor='#64748b'),
                           medianprops=dict(color='#444444', lw=1.4), whiskerprops=dict(color='#64748b'), capprops=dict(color='#64748b'))
        idiff = float(fp_hc.loc[lkey, 'I_diff'])
        top1 = float(fp_hc.loc[lkey, '识别率']) * 100.0
        whis_top = max(float(bp1['caps'][1].get_ydata()[0]), float(bp2['caps'][1].get_ydata()[0]))
        ax_a.text(li, whis_top + 0.035,
                  f'I={idiff:.2f}\n{top1:.0f}%', ha='center', va='bottom', fontsize=6.5, fontweight='bold', color=MDD_COLOR if idiff > 0.4 else '#333333')
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in layers], fontsize=7.2)
    ax_a.set_ylim(-0.18, 1.24)
    ax_a.set_ylabel('折半锚点 Pearson 相似度', fontsize=8.5)
    ax_a.set_title('(a) 四层级个体动力学指纹（深蓝=同人配对，浅灰=异人平均；顶部标 I_diff 与 Top-1）', loc='left', fontsize=9.4, fontweight='bold')
    ax_a.grid(axis='y', alpha=0.25)

    # (b) oa-geo-hess-30-629-2026-f07: Baseline-split green/red background dot plot for component replacement (HC)
    ax_b = fig.add_subplot(gs[0, 1])
    rep_hc = df_rep[df_rep['队列'] == 'HC'].set_index('替换臂')
    metric_rows = [
        ('I_diff_均值FC32', '均值 FC32 I_diff'),
        ('I_diff_系综FC32', '系综 FC32 I_diff'),
        ('I_diff_空间协方差Σ', '空间协方差 Σ I_diff'),
        ('I_diff_跨时距C_lag1', '跨时距 C_lag1 I_diff'),
    ]
    arm_styles = [
        ('完整未替换', 'D', '#111111', '完整未替换（基准）'),
        ('替换ΔA为群体均值', 'o', '#3b4899', '替换 ΔA'),
        ('替换条件c为群体均值', '^', '#5aa78e', '替换条件 c'),
        ('替换载荷L为群体均值', 's', '#b5121b', '替换载荷 L_h'),
        ('固定载荷仅替共享振子', 'P', '#7b5fb8', '固定 L_h 仅替共享振子'),
    ]
    ys = np.arange(len(metric_rows))[::-1]
    for y_i, (mcol, mlbl) in zip(ys, metric_rows):
        bv = float(rep_hc.loc['完整未替换', mcol])
        ax_b.barh(y_i, bv, left=0.0, height=0.68, color='#ffd6d6', alpha=0.65, zorder=0)
        ax_b.barh(y_i, 0.72 - bv, left=bv, height=0.68, color='#d6f5d6', alpha=0.65, zorder=0)
        ax_b.plot([bv, bv], [y_i - 0.34, y_i + 0.34], color='#222222', ls='--', lw=1.0, zorder=2)
        for a_name, mk, col, albl in arm_styles:
            val = float(rep_hc.loc[a_name, mcol])
            ax_b.scatter([val], [y_i], marker=mk, s=78, color=col, edgecolor='white', lw=0.6, zorder=4,
                         label=albl if y_i == ys[0] else None)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([mlbl for _, mlbl in metric_rows], fontsize=8.4)
    ax_b.set_xlim(-0.02, 0.70)
    ax_b.set_ylim(-1.35, 3.60)
    ax_b.set_xlabel('个体差分可辨识度 I_diff（粉底=低于未替换基准塌缩区）', fontsize=8.4)
    ax_b.set_title('(b) 组件级群体均值替换反事实（N=64 站点分层，均值严格来自 HC-train）', loc='left', fontsize=9.4, fontweight='bold')
    ax_b.grid(axis='x', alpha=0.25)
    ax_b.legend(fontsize=7.2, loc='lower center', ncol=3, frameon=True, framealpha=0.95)

    # (c) stacked-bars-two-part-rank: Trait vs State variance share sorted descending + ICC=0.5 threshold
    ax_c = fig.add_subplot(gs[1, 0])
    keep_feats = [
        '共享振子主频均值', '振荡门控gate均值', '局灶方差σ^2', '结构化方差||L||^2',
        '单帧Woodbury_NLL', '全脑SVR', '共享振子阻尼均值', 'ΔPLS_lag2', 'ΔPLS_lag1',
        '系综延拓_ACW50', '系综延拓_lag1', '小波Slow5能量占比', '小波Slow4能量占比',
        'Woodbury_D_net^2', 'Woodbury_D_orth^2', '瞬时预测残差MAE',
    ]
    ts_hc = df_ts[(df_ts['队列'] == 'HC') & (df_ts['特征'].isin(keep_feats))].sort_values('ICC', ascending=True)
    y_ts = np.arange(len(ts_hc))
    trait_v = ts_hc['特质方差占比'].to_numpy(float) * 100.0
    state_v = ts_hc['状态方差占比'].to_numpy(float) * 100.0
    iccs = ts_hc['ICC'].to_numpy(float)
    ax_c.barh(y_ts, trait_v, height=0.68, color='#29b6e6', edgecolor='none', label='被试间特质方差占比 (Trait)')
    ax_c.barh(y_ts, state_v, left=trait_v, height=0.68, color='#f2a59d', edgecolor='none', label='锚点内状态方差占比 (State)')
    ax_c.axvline(50.0, color='#b5121b', linestyle='--', linewidth=1.3, label='ICC = 0.50 准入硬门槛')
    for yi, (tv, icc_v) in enumerate(zip(trait_v, iccs)):
        ax_c.text(101.0, yi, f'ICC={icc_v:.2f}', va='center', ha='left', fontsize=7.0,
                  fontweight='bold' if icc_v >= 0.5 else 'normal', color='#111111' if icc_v >= 0.5 else '#777777')
    ax_c.set_yticks(y_ts)
    ax_c.set_yticklabels(ts_hc['特征'].tolist(), fontsize=7.6)
    ax_c.set_xlim(0, 121)
    ax_c.set_ylim(-0.7, len(ts_hc) + 1.45)
    ax_c.set_xlabel('8 锚点扫内方差占比 (%)（注：单次扫描内信度，非跨日重测）', fontsize=8.3)
    ax_c.set_title('(c) 8 锚点特质–状态方差分解与 Q3 准入信度分层（HC）', loc='left', fontsize=9.4, fontweight='bold')
    ax_c.legend(fontsize=7.1, loc='upper center', ncol=3, frameon=True, framealpha=0.94)

    # (d) 7-network ACW-50 S-A Cortical Hierarchy: True 96 TR vs Mean vs Ensemble continuation
    ax_d = fig.add_subplot(gs[1, 1])
    net_order_sa = ['SMN', 'VN', 'DAN', 'SN', 'LN', 'FN', 'DMN']  # Sensory -> Association gradient
    acw_hc = df_acw[(df_acw['队列'] == 'HC') & (df_acw['指标'] == 'ACW50')]
    x_n = np.arange(len(net_order_sa))
    n_hc_subj = int(df_fp[df_fp['队列'] == 'HC']['被试数'].iloc[0])
    for seq_lbl, pref, col, mk, off in (
        ('真实96TR', 'true', '#111111', 'o', -0.18),
        ('均值延拓96TR', 'mean', '#64748b', 's', 0.0),
        ('系综延拓96TR', 'ens', '#b5121b', '^', +0.18),
    ):
        means = [float(acw_hc[(acw_hc['序列类型'] == seq_lbl) & (acw_hc['网络'] == n)]['均值'].iloc[0]) for n in net_order_sa]
        sds = [float(acw_hc[(acw_hc['序列类型'] == seq_lbl) & (acw_hc['网络'] == n)]['跨被试SD'].iloc[0]) for n in net_order_sa]
        ci95 = [1.96 * s / math.sqrt(max(n_hc_subj, 1)) for s in sds]
        ax_d.errorbar(x_n + off, means, yerr=ci95, fmt=mk + '-', color=col, lw=1.8, markersize=5.8, capsize=3.0, label=seq_lbl)
    d_lo, d_hi = ax_d.get_ylim()
    ax_d.set_ylim(d_lo - 0.015, d_hi + 0.032)
    ax_d.axvspan(-0.5, 1.5, color='#eef5fc', alpha=0.65, zorder=0)
    ax_d.axvspan(4.5, 6.5, color='#fdf2f2', alpha=0.65, zorder=0)
    ax_d.text(0.5, ax_d.get_ylim()[1] - 0.004, '感觉皮层\n(短时间尺度)', ha='center', va='top', fontsize=7.6, color='#27348b', fontweight='bold')
    ax_d.text(5.5, ax_d.get_ylim()[1] - 0.004, '高阶联合皮层\n(长时间尺度)', ha='center', va='top', fontsize=7.6, color='#b5121b', fontweight='bold')
    ax_d.set_xticks(x_n)
    ax_d.set_xticklabels(net_order_sa, fontsize=8.5, fontweight='bold')
    ax_d.set_ylabel('内在时间尺度 ACW-50 (TR, 均值±95% CI)', fontsize=8.4)
    ax_d.set_title('(d) 感觉—联合皮层（S-A）内在时间尺度梯度保留（HC，96 TR）', loc='left', fontsize=9.4, fontweight='bold')
    ax_d.grid(axis='y', alpha=0.25)
    ax_d.legend(fontsize=7.8, loc='lower right', frameon=True)

    _save_figure(fig, out_dir / '图片/图2_Q2个体特异性指纹与特质状态层级验证.pdf', preview_dir)


def make_fig3_q3_normative(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图3（Q3）：MDD 健康常模偏离的网络级与时间尺度特征。"""
    tdir = out_dir / '表格'
    df_neg = pd.read_csv(tdir / 'Q3_HC负控校准与站点方差审计.csv')
    df_net = pd.read_csv(tdir / 'Q3_七网络空间偏离与回路收敛.csv')
    df_ts = pd.read_csv(tdir / 'Q3_预注册时间尺度偏离与四重稳健性.csv')
    df_jt = pd.read_csv(tdir / 'Q3_网络与时间偏离联合回归分解.csv')
    cache = np.load(out_dir / '中间产物/Q3_绘图缓存.npz')

    fig = plt.figure(figsize=(15.8, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.27, left=0.09, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('Q3 MDD 常模偏离特征：冻结 V9 HC 常模（HC-train 校准 + hc3 共享人口学，10,000 次站点保持置换）', fontsize=12.8, fontweight='bold')

    # (a) oa-bio-plos-pbio-3002856-f06: Horizontal bootstrap density forest plot of key metrics
    ax_a = fig.add_subplot(gs[0, 0])
    forest_items = [
        ('ΔPLS_lag2_校准', 'ΔPLS lag2 (4s)', '#b5121b', '跨时距依赖'),
        ('ΔPLS_lag1_校准', 'ΔPLS lag1 (2s)', '#b5121b', '跨时距依赖'),
        ('OscFreq_M6', '共享振子主频 M6', '#7b5fb8', '共享复振子'),
        ('OscFreq_M2', '共享振子主频 M2', '#7b5fb8', '共享复振子'),
        ('OscFreq_M3', '共享振子主频 M3', '#7b5fb8', '共享复振子'),
        ('OscRho_均值_校准', '共享振子阻尼均值', '#7b5fb8', '共享复振子'),
        ('DMN_SVR', 'DMN 网络 SVR', '#27348b', '空间协同网络'),
        ('全脑_SVR', '全脑 SVR', '#27348b', '空间协同网络'),
        ('系综延拓_ACW50', '系综延拓 ACW-50', '#5aa78e', '时间尺度/稳定谱'),
        ('稳定谱_最大实部', '局部稳定谱 max Re(λ)', '#5aa78e', '时间尺度/稳定谱'),
    ]
    ts_idx = df_ts.set_index('指标')
    ax_a.axvline(0.0, color='#111111', linestyle='--', linewidth=0.95)
    yf = np.arange(len(forest_items))[::-1]
    seen_grp = set()
    for yi, (k, lbl, col, grp_lbl) in zip(yf, forest_items):
        if f'boot_r__{k}' not in cache or k not in ts_idx.index:
            continue
        bsamp = cache[f'boot_r__{k}']
        bsamp = bsamp[np.isfinite(bsamp)]
        grid = np.linspace(float(bsamp.min()) - 0.02, float(bsamp.max()) + 0.02, 120)
        kde = stats.gaussian_kde(bsamp)(grid)
        kde = kde / max(float(kde.max()), 1e-12) * 0.34
        ax_a.fill_between(grid, yi - kde, yi + kde, color=col, alpha=0.35, edgecolor='none',
                          label=grp_lbl if grp_lbl not in seen_grp else None)
        seen_grp.add(grp_lbl)
        r_obs = float(ts_idx.loc[k, '偏相关r'])
        q_v = float(ts_idx.loc[k, '族内BH_q'])
        icc_v = float(ts_idx.loc[k, 'HC_ICC'])
        q25, q75 = np.percentile(bsamp, [25, 75])
        q025, q975 = np.percentile(bsamp, [2.5, 97.5])
        ax_a.plot([q025, q975], [yi, yi], color='#111111', lw=1.1, zorder=4)
        ax_a.plot([q25, q75], [yi, yi], color='#111111', lw=2.8, zorder=5)
        ax_a.scatter([r_obs], [yi], s=38, color='#111111', zorder=6)
        q_str = f'q={q_v:.3f}' if (np.isfinite(q_v) and q_v >= 0.001) else (f'q={q_v:.1e}' if np.isfinite(q_v) else 'q=NA')
        ax_a.text(0.285, yi, f'{q_str} | ICC={icc_v:.2f}', va='center', ha='left', fontsize=6.9,
                  fontweight='bold' if (np.isfinite(q_v) and q_v < 0.05) else 'normal')
    ax_a.set_yticks(yf)
    ax_a.set_yticklabels([x[1] for x in forest_items], fontsize=7.9)
    ax_a.set_xlim(-0.24, 0.45)
    ax_a.set_xlabel('控 Age+Sex+Site+Mean_FD 偏相关 r（右侧=MDD 高于 HC）', fontsize=8.3)
    ax_a.set_title('(a) 预注册常模偏离重抽样密度森林图（粗/细线=50%/95% CI）', loc='left', fontsize=9.5, fontweight='bold')
    ax_a.grid(axis='x', alpha=0.22)
    ax_a.legend(fontsize=7.2, loc='lower left', frameon=True)

    # (b) Split into clean side-by-side (b1) 7-network extreme convergence + (b2) site variance eta^2 audit
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.30)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    conv = df_net[(df_net['分析项'] == '七网络回路极值收敛(>=1ROI)') & (df_net['方向与阈值'] == '负向极端(z<-τ)|τ=1.96')].set_index('网络').reindex(RSN_ORDER)
    roi_ceil = df_net[(df_net['分析项'] == '单ROI极值重合上限') & (df_net['方向与阈值'] == '负向极端(z<-τ)|τ=1.96')].iloc[0]
    xn = np.arange(len(RSN_ORDER))
    w = 0.36
    ax_b1.bar(xn - w / 2, conv['HC均值或比例'].to_numpy(float) * 100.0, width=w, color=HC_COLOR, edgecolor='white', label='HC-test (N=218)')
    ax_b1.bar(xn + w / 2, conv['MDD均值或比例'].to_numpy(float) * 100.0, width=w, color=MDD_COLOR, edgecolor='white', label='MDD-test (N=251)')
    ax_b1.axhline(float(roi_ceil['MDD均值或比例']) * 100.0, color='#111111', ls='--', lw=1.1,
                  label=f'单 ROI 最大重合 ({float(roi_ceil["MDD均值或比例"])*100:.1f}%)')
    for i_n, net in enumerate(RSN_ORDER):
        q_c = float(conv.loc[net, 'BH_q_7net'])
        top_y = max(float(conv.loc[net, 'HC均值或比例']), float(conv.loc[net, 'MDD均值或比例'])) * 100.0
        if np.isfinite(q_c) and q_c < 0.05:
            ax_b1.text(i_n, top_y + 1.2, f'*q={q_c:.3f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=MDD_COLOR)
    ax_b1.set_xticks(xn)
    ax_b1.set_xticklabels(RSN_ORDER, fontsize=7.8, fontweight='bold')
    ax_b1.set_ylim(0, 52)
    ax_b1.set_ylabel('极端负 SVR (z<−1.96) 比例 (%)', fontsize=8.1)
    ax_b1.set_title('(b1) 负向极值回路收敛', loc='left', fontsize=9.2, fontweight='bold')
    ax_b1.grid(axis='y', alpha=0.25)
    ax_b1.legend(fontsize=6.8, loc='upper right', frameon=True, framealpha=0.94)

    sa = df_neg[df_neg['分析类型'] == '站点与头动方差审计'].set_index('指标族或特征')
    s_keys = [
        ('结构化方差_L2', r'$\|L\|^2$'),
        ('局灶方差_sigma2', r'$\sigma^2$'),
        ('全脑_SVR', '全脑SVR'),
        ('DMN_SVR', 'DMN SVR'),
        ('系综延拓_ACW50', 'ACW-50'),
        ('ΔPLS_lag2_校准', 'ΔPLS lag2'),
        ('OscFreq_M6', 'OscFreq M6'),
    ]
    s_vals = [float(sa.loc[k, '站点方差解释率eta2']) for k, _ in s_keys]
    ys_a = np.arange(len(s_keys))
    s_cols = ['#64748b', '#64748b', '#27348b', '#27348b', '#5aa78e', '#b5121b', '#7b5fb8']
    ax_b2.barh(ys_a, s_vals, color=s_cols, height=0.62, edgecolor='white')
    for yi, sv in enumerate(s_vals):
        ax_b2.text(sv + 0.02, yi, f'{sv:.2f}', va='center', ha='left', fontsize=7.0, fontweight='bold')
    ax_b2.set_yticks(ys_a)
    ax_b2.set_yticklabels([l for _, l in s_keys], fontsize=7.4)
    ax_b2.set_xlim(0, 1.12)
    ax_b2.set_xlabel(r'原始特征站点方差解释率 $\eta^2$', fontsize=8.0)
    ax_b2.set_title('(b2) 站点方差暴露审计', loc='left', fontsize=9.2, fontweight='bold')
    ax_b2.grid(axis='x', alpha=0.22)

    # (c) oa-bio-plos-pcbi-1011915-f03: Robustness numeric heatmap across 7 check columns
    ax_c = fig.add_subplot(gs[1, 0])
    rob_keys = [
        ('ΔPLS_lag2_校准', 'ΔPLS lag2'),
        ('ΔPLS_lag1_校准', 'ΔPLS lag1'),
        ('OscFreq_M6', 'OscFreq M6'),
        ('OscFreq_M2', 'OscFreq M2'),
        ('OscFreq_M3', 'OscFreq M3'),
        ('DMN_SVR', 'DMN SVR'),
        ('OscRho_均值_校准', 'OscRho 均值'),
    ]
    rob_cols = [
        ('偏相关r', 'p_perm', '主测试集'),
        ('未校准偏相关r', '未校准p', '校准前'),
        ('TR2s_r', 'TR2s_p', '仅TR=2s'),
        ('低头动_r', '低头动_p', '低头动'),
        ('LOSO最小幅值r', None, 'LOSO最小'),
        ('Seed1_r', 'Seed1_p', 'Seed-1'),
        ('Seed2_r', 'Seed2_p', 'Seed-2'),
    ]
    mat_r = np.full((len(rob_keys), len(rob_cols)), np.nan)
    mat_p = np.full((len(rob_keys), len(rob_cols)), np.nan)
    for ri, (rk, _) in enumerate(rob_keys):
        if rk not in ts_idx.index:
            continue
        for ci, (rc, pc, _) in enumerate(rob_cols):
            mat_r[ri, ci] = float(ts_idx.loc[rk, rc])
            if pc is not None:
                mat_p[ri, ci] = float(ts_idx.loc[rk, pc])
    im_c = ax_c.imshow(mat_r, cmap='RdBu_r', vmin=-0.22, vmax=0.22, aspect='auto')
    for ri in range(mat_r.shape[0]):
        for ci in range(mat_r.shape[1]):
            val = mat_r[ri, ci]
            pv = mat_p[ri, ci]
            if np.isfinite(val):
                star = '**' if (np.isfinite(pv) and pv < 0.01) else ('*' if (np.isfinite(pv) and pv < 0.05) else '')
                txt_c = 'white' if abs(val) > 0.13 else '#111111'
                ax_c.text(ci, ri, f'{val:+.3f}{star}', ha='center', va='center', fontsize=7.4, fontweight='bold', color=txt_c)
            else:
                ax_c.text(ci, ri, '—', ha='center', va='center', fontsize=7.4, color='#888888')
    ax_c.set_xticks(np.arange(len(rob_cols)))
    ax_c.set_xticklabels([x[2] for x in rob_cols], fontsize=8.0, rotation=15)
    ax_c.set_yticks(np.arange(len(rob_keys)))
    ax_c.set_yticklabels([x[1] for x in rob_keys], fontsize=8.2)
    ax_c.set_title('(c) 校准前后与四重稳健性复核矩阵（格内为偏相关 r；* p<0.05, ** p<0.01）', loc='left', fontsize=9.4, fontweight='bold')
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.036, pad=0.02)
    cb_c.set_label('偏相关 r', fontsize=8.0)

    # (d) oa-bio-plos-pcbi-1007396-f02: Overlapping HC vs MDD density of lead ΔPLS_lag2 + Joint Semi-partial R2
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1])
    z_hc = cache['z_hc__ΔPLS_lag2_校准']
    z_md = cache['z_mdd__ΔPLS_lag2_校准']
    z_hc = z_hc[np.isfinite(z_hc)]
    z_md = z_md[np.isfinite(z_md)]
    xg = np.linspace(-3.5, 4.0, 200)
    ax_d1.plot(xg, stats.norm.pdf(xg, 0, 1), color='#555555', ls=':', lw=1.2, label='理想常模 N(0,1)')
    d_h = stats.gaussian_kde(z_hc)(xg)
    d_m = stats.gaussian_kde(z_md)(xg)
    ax_d1.fill_between(xg, d_h, color=HC_COLOR, alpha=0.25)
    ax_d1.plot(xg, d_h, color=HC_COLOR, lw=1.9, label=f'HC-test (均值={z_hc.mean():+.2f})')
    ax_d1.fill_between(xg, d_m, color=MDD_COLOR, alpha=0.25)
    ax_d1.plot(xg, d_m, color=MDD_COLOR, lw=1.9, label=f'MDD-test (均值={z_md.mean():+.2f})')
    ax_d1.axvline(z_hc.mean(), color=HC_COLOR, ls='--', lw=1.0)
    ax_d1.axvline(z_md.mean(), color=MDD_COLOR, ls='--', lw=1.0)
    ax_d1.set_xlabel('ΔPLS lag2 常模偏离 z 值', fontsize=8.2)
    ax_d1.set_ylabel('概率密度', fontsize=8.2)
    ax_d1.set_title('(d1) 主发现密度位移与负控', loc='left', fontsize=9.1, fontweight='bold')
    ax_d1.legend(fontsize=7.0, loc='upper right', frameon=True)
    ax_d1.grid(alpha=0.2)

    df_jt_s = df_jt.sort_values('半偏R2', ascending=True)
    yj = np.arange(len(df_jt_s))
    ax_d2.barh(yj, df_jt_s['半偏R2'].to_numpy(float) * 100.0, height=0.6,
               color=['#b5121b' if 'ΔPLS' in s else ('#7b5fb8' if 'Osc' in s else '#27348b') for s in df_jt_s['自变量']])
    for yi, (sr2, pv) in enumerate(zip(df_jt_s['半偏R2'] * 100.0, df_jt_s['p值'])):
        ax_d2.text(sr2 + 0.06, yi, f'{sr2:.2f}%' + ('*' if pv < 0.05 else ''), va='center', fontsize=7.0)
    ax_d2.set_yticks(yj)
    ax_d2.set_yticklabels([s.replace('_校准', '') for s in df_jt_s['自变量']], fontsize=7.4)
    ax_d2.set_xlim(0, max(2.6, float(df_jt_s['半偏R2'].max()) * 100.0 * 1.32))
    ax_d2.set_xlabel('独立半偏 R² (%)', fontsize=8.2)
    ax_d2.set_title('(d2) 网络×时间联合归因', loc='left', fontsize=9.1, fontweight='bold')
    ax_d2.grid(axis='x', alpha=0.2)

    _save_figure(fig, out_dir / '图片/图3_Q3抑郁症常模偏离的网络与时间尺度特征.pdf', preview_dir)


def make_fig4_q4_perturbation(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图4（Q4）：多尺度虚拟扰动响应组织与个体化靶点信度边界。"""
    tdir = out_dir / '表格'
    df_org = pd.read_csv(tdir / 'Q4_三通道多尺度扰动组织与Moran检验.csv')
    df_q41 = pd.read_csv(tdir / 'Q4_逐条件三通道扰动明细.csv')
    df_q42 = pd.read_csv(tdir / 'Q4_常模流形方向投影与靶点边界.csv')
    cache = np.load(out_dir / '中间产物/Q4_绘图缓存.npz')
    q4_meta = json.loads((out_dir / '说明/Q4_扰动审计摘要.json').read_text(encoding='utf-8'))

    fig = plt.figure(figsize=(15.8, 10.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25, left=0.055, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('Q4 多尺度虚拟扰动响应特性：有组织空间传播、剂量与相位门控及个体靶点信度边界（32 站点分层扩样）', fontsize=12.6, fontweight='bold')

    # (a) oa-tech-pone-0255450-f01: Dual side-by-side 116x116 heatmaps ordered by 7 RSN networks
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.34)
    nets = cache['roi_networks'].astype(str)
    order = np.concatenate([np.flatnonzero(nets == n) for n in RSN_ORDER])
    bounds = np.cumsum([int(np.sum(nets == n)) for n in RSN_ORDER])
    mids = [0.5 * ((bounds[i - 1] if i > 0 else 0) + bounds[i]) for i in range(len(RSN_ORDER))]
    ec_mu = cache['ec_mu_hc_116'][np.ix_(order, order)]
    ec_dc = cache['ec_dc_hc_116'][np.ix_(order, order)]
    np.fill_diagonal(ec_mu, np.nan)
    np.fill_diagonal(ec_dc, np.nan)
    org_hc = df_org[df_org['场景'] == 'HC权重_HC队列'].iloc[0]

    for pi, (mat, cmap, title, cb_lbl) in enumerate((
        (ec_mu, 'Blues', f'(a1) NPI 均值传播 E_ij (网内外比={org_hc["均值网内外比值"]:.2f})', '均值响应 |Δμ|'),
        (ec_dc, 'Reds', f'(a2) 跨时距耦合响应 ΔC_ij (Moran I={org_hc["Receiver_Moran_I"]:.2f}, p={org_hc["Receiver_Moran_p"]:.3f})', '跨时距 |ΔC_diag|'),
    )):
        ax = fig.add_subplot(gs_a[pi])
        vmax = float(np.nanpercentile(mat, 98))
        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax, aspect='equal')
        for b_line in bounds[:-1]:
            ax.axhline(b_line - 0.5, color='#333333', lw=0.55, alpha=0.7)
            ax.axvline(b_line - 0.5, color='#333333', lw=0.55, alpha=0.7)
        ax.set_xticks(mids)
        ax.set_xticklabels(RSN_ORDER, fontsize=6.8, rotation=45, ha='right')
        ax.set_yticks(mids)
        if pi == 0:
            ax.set_yticklabels(RSN_ORDER, fontsize=6.8)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc='left', fontsize=8.3, fontweight='bold')
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6.4)
        cb.set_label(cb_lbl, fontsize=7.0)

    # (b) interaction-ring-waterfall (7-network directed ring) + oa-tech-pone-0116670-f16 (dose & phase curves)
    gs_b = gs[0, 1].subgridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)
    for ri_idx, (c_lbl, nmat, rvec, cmap_n, edge_c) in enumerate((
        ('HC 7网络交互环', cache['net_mat_hc_7x7'], cache['recv_hc_116'], plt.cm.Blues, '#3b4899'),
        ('MDD 7网络交互环', cache['net_mat_mdd_7x7'], cache['recv_mdd_116'], plt.cm.Oranges, '#b5121b'),
    )):
        ax_r = fig.add_subplot(gs_b[0, ri_idx])
        angles = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi, 7, endpoint=False)
        px, py = np.cos(angles), np.sin(angles)
        off_vals = nmat[~np.eye(7, dtype=bool)]
        vmin_e, vmax_e = float(off_vals.min()), float(off_vals.max())
        for i in range(7):
            for j in range(7):
                if i == j:
                    continue
                norm_w = (nmat[i, j] - vmin_e) / max(vmax_e - vmin_e, 1e-8)
                ax_r.plot([px[j], px[i]], [py[j], py[i]], color=edge_c, alpha=0.15 + 0.72 * norm_w,
                          lw=0.5 + 2.8 * norm_w, zorder=1)
        net_recv = np.array([float(rvec[nets == n].mean()) for n in RSN_ORDER])
        nr_norm = (net_recv - net_recv.min()) / max(net_recv.max() - net_recv.min(), 1e-8)
        ax_r.scatter(px, py, s=110 + 180 * nr_norm, c=nr_norm, cmap=cmap_n, edgecolor='#222222', lw=0.8, zorder=3)
        for i, n in enumerate(RSN_ORDER):
            ax_r.text(1.30 * px[i], 1.28 * py[i], n, ha='center', va='center', fontsize=7.6, fontweight='bold')
        ax_r.set_xlim(-1.55, 1.55)
        ax_r.set_ylim(-1.45, 1.50)
        ax_r.axis('off')
        ax_r.set_title(f'(b{ri_idx+1}) {c_lbl}', loc='left', fontsize=8.6, fontweight='bold')

    # Bottom-left of (b): Dose monotonicity curve across Slow-5 / Slow-4 / 7-Net
    ax_b3 = fig.add_subplot(gs_b[1, 0])
    hc_q41 = df_q41[df_q41['队列'] == 'HC']
    for sub_t, col, lbl in (
        ('Slow-5_scale', '#27348b', 'Slow-5 缩放'),
        ('Slow-4_scale', '#b5121b', 'Slow-4 缩放'),
        ('shift', '#5aa78e', '7网络平移(均值)'),
        ('scale', '#7b5fb8', '7网络缩放(均值)'),
    ):
        if sub_t in ('Slow-5_scale', 'Slow-4_scale'):
            sub = hc_q41[hc_q41['扰动类型'] == sub_t].groupby('剂量')['均值通道_Δmu均值'].mean().sort_index()
        else:
            sub = hc_q41[(hc_q41['扰动大类'] == '七网络_多剂量') & (hc_q41['扰动类型'] == sub_t)].groupby('剂量')['均值通道_Δmu均值'].mean().sort_index()
        ax_b3.plot(sub.index.to_numpy(float), sub.to_numpy(float), marker='o', markersize=4.5, lw=1.6, color=col, label=lbl)
    ax_b3.set_xticks([-1.0, -0.5, 0.5, 1.0])
    ax_b3.set_ylim(0.02, 0.31)
    ax_b3.set_xlabel('扰动剂量 δ (SD)', fontsize=7.8)
    ax_b3.set_ylabel('短程均值响应 |Δμ|', fontsize=7.8)
    ax_b3.set_title('(b3) 剂量单调响应曲线', loc='left', fontsize=8.6, fontweight='bold')
    ax_b3.grid(alpha=0.22)
    ax_b3.legend(fontsize=6.4, loc='upper center', ncol=2, frameon=True, framealpha=0.92)

    # Bottom-right of (b): 4-quadrant phase gating gradient (HC vs MDD)
    ax_b4 = fig.add_subplot(gs_b[1, 1])
    q_order = ['波峰_0deg', '下降沿_90deg', '波谷_180deg', '上升沿_270deg']
    q_short = ['波峰\n0°', '下降沿\n90°', '波谷\n180°', '上升沿\n270°']
    for coh, col, mk in (('HC', HC_COLOR, 'o'), ('MDD', MDD_COLOR, '^')):
        sp = df_q41[(df_q41['队列'] == coh) & (df_q41['扰动大类'] == '四象限受控相位')]
        vals = [float(sp[sp['扰动类型'] == ql]['均值通道_Δmu均值'].mean()) for ql in q_order]
        ax_b4.plot(np.arange(4), vals, marker=mk, markersize=5.2, lw=1.7, color=col, label=coh)
    ax_b4.set_xticks(np.arange(4))
    ax_b4.set_xticklabels(q_short, fontsize=7.4)
    ax_b4.set_ylabel('等功率短程 |Δμ|', fontsize=7.8)
    ax_b4.set_title('(b4) 四象限相位门控', loc='left', fontsize=8.6, fontweight='bold')
    ax_b4.grid(alpha=0.22)
    ax_b4.legend(fontsize=7.2, loc='best', frameon=True)

    # (c) raincloud-median-badges: 8-anchor ICC(2,1) across 4 categories (Mean & Cross-horizon ΔC channels)
    ax_c = fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(20261225)
    cats = [('ROI_平移缩放', 'ROI\n平移'), ('七网络_多剂量', '七网络\n多剂量'), ('频带选择性', '频带\n选择性'), ('四象限受控相位', '四象限\n相位')]
    hc_cats = cache['HC__cond_cats'].astype(str)
    hc_dmu = cache['HC__icc_dmu']
    hc_dc = cache['HC__icc_dc']
    ax_c.axhline(0.5, color='#b5121b', ls='--', lw=1.2, label='ICC = 0.50 门槛')
    pos_x, x_lbls = [], []
    for ci, (ck, clbl) in enumerate(cats):
        m = (hc_cats == ck)
        p1, p2 = ci * 2.2, ci * 2.2 + 0.85
        _draw_raincloud_column(ax_c, p1, hc_dmu[m], '#27348b', rng=rng, width=0.30, show_badge=True)
        _draw_raincloud_column(ax_c, p2, hc_dc[m], '#b5121b', rng=rng, width=0.30, show_badge=True)
        pr1 = float(np.mean(hc_dmu[m] >= 0.5)) * 100.0
        pr2 = float(np.mean(hc_dc[m] >= 0.5)) * 100.0
        ax_c.text(p1, 1.02, f'{pr1:.0f}%', ha='center', fontsize=6.8, color='#27348b', fontweight='bold')
        ax_c.text(p2, 1.02, f'{pr2:.0f}%', ha='center', fontsize=6.8, color='#b5121b', fontweight='bold')
        pos_x.extend([p1, p2])
        x_lbls.extend([f'{clbl}\n(Δμ)', f'{clbl}\n(ΔC)'])
    ax_c.set_xticks(pos_x)
    ax_c.set_xticklabels(x_lbls, fontsize=7.0)
    ax_c.set_ylim(-0.08, 1.12)
    ax_c.set_ylabel('8 锚点重测信度 ICC(2,1)', fontsize=8.4)
    ax_c.set_title('(c) 32 站点扩样条件级 ICC 雨云分布（深蓝=均值 Δμ，深红=跨时距 ΔC；顶标达标率）', loc='left', fontsize=9.2, fontweight='bold')
    ax_c.grid(axis='y', alpha=0.25)

    # (d) oa-geo-hess-30-629-2026-f07: Normative manifold shift ΔD baseline-split dot-interval plot
    ax_d = fig.add_subplot(gs[1, 1])
    m9 = df_q42[df_q42['流形口径'] == '主口径_9维高信度流形']
    # Show Top 5 positive pull + Top 5 negative push (excluding phase_shuffle outlier, annotated in box)
    m9_md = m9[m9['队列'] == 'MDD'].copy()
    ps_row = m9_md[m9_md['条件ID'].str.contains('phase_shuffle')]
    m9_md_ns = m9_md[~m9_md['条件ID'].str.contains('phase_shuffle')]
    top_pos = m9_md_ns.sort_values('平均ΔD', ascending=False).head(5)['条件ID'].tolist()
    top_neg = m9_md_ns.sort_values('平均ΔD', ascending=True).head(5)['条件ID'].tolist()
    top_conds = top_pos + top_neg[::-1]
    m9_hc_idx = m9[m9['队列'] == 'HC'].set_index('条件ID')
    m9_md_idx = m9[m9['队列'] == 'MDD'].set_index('条件ID')

    yd = np.arange(len(top_conds))[::-1]
    all_x = [0.0]
    for yi, cid in zip(yd, top_conds):
        for df_idx, col, mk, dy in ((m9_hc_idx, HC_COLOR, 'o', +0.14), (m9_md_idx, MDD_COLOR, '^', -0.14)):
            row = df_idx.loc[cid]
            val, lo, hi = float(row['平均ΔD']), float(row['ΔD_95CI下限']), float(row['ΔD_95CI上限'])
            all_x.extend([lo, hi])
            ax_d.errorbar(val, yi + dy, xerr=[[max(0, val - lo)], [max(0, hi - val)]],
                          fmt=mk, color=col, ecolor=col, markersize=5.2, lw=1.3, capsize=2.2, zorder=4,
                          label=('HC 32人' if col == HC_COLOR else 'MDD 32人') if yi == yd[0] else None)
    xmin, xmax = min(all_x) - 0.04, max(all_x) + 0.06
    for yi in yd:
        ax_d.barh(yi, 0.0 - xmin, left=xmin, height=0.72, color='#ffd8d8', alpha=0.45, zorder=0)
        ax_d.barh(yi, xmax - 0.0, left=0.0, height=0.72, color='#d8f5d8', alpha=0.45, zorder=0)
    ax_d.axvline(0.0, color='#111111', ls='--', lw=1.0, zorder=2)
    ax_d.axhline(4.5, color='#64748b', ls=':', lw=0.9, zorder=2)
    for yi, cid in zip(yd, top_conds):
        icc_md = float(m9_md_idx.loc[cid, 'ΔD_ICC'])
        ax_d.text(xmax + 0.015, yi, f'ICC={icc_md:.2f}', va='center', ha='left', fontsize=6.9,
                  fontweight='bold' if icc_md >= 0.5 else 'normal', color='#111111' if icc_md >= 0.5 else '#666666')
    if not ps_row.empty:
        ps_val = float(ps_row['平均ΔD'].iloc[0])
        ps_icc = float(ps_row['ΔD_ICC'].iloc[0])
        ax_d.text(
            0.02, 0.54,
            f'极端离群负对照（未绘入横轴）:\nphase_shuffle ΔD={ps_val:.2f} (ICC={ps_icc:.2f})',
            transform=ax_d.transAxes, va='bottom', ha='left', fontsize=6.8,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#b5121b', alpha=0.92),
        )
    n_pass_md = int(m9[m9['队列'] == 'MDD']['通过ICC门槛'].sum())
    n_tot_c = int(len(m9[m9['队列'] == 'MDD']))
    top1_rep = float(m9[m9['队列'] == 'MDD']['个体Top1靶点折半重现率'].iloc[0]) * 100.0
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([c.replace('NET::', '').replace('BAND::', '').replace('PHASE::', '') for c in top_conds], fontsize=7.2)
    ax_d.set_xlim(xmin, xmax + (xmax - xmin) * 0.25)
    ax_d.set_xlabel('常模距离推移 ΔD（右绿=拉近 HC 流形，左红=推离；冻结模型内证据，非临床疗效）', fontsize=7.6)
    ax_d.set_title(f'(d) Q4.2 常模流形方向投影边界（9维流形 MDD ICC≥0.5: {n_pass_md}/{n_tot_c}, 靶点折半重现={top1_rep:.1f}%）',
                   loc='left', fontsize=8.6, fontweight='bold')
    ax_d.grid(axis='x', alpha=0.22)
    ax_d.legend(fontsize=7.3, loc='upper left', frameon=True, framealpha=0.94)

    _save_figure(fig, out_dir / '图片/图4_Q4多尺度虚拟扰动响应组织与信度边界.pdf', preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准可解释性分析'))
    parser.add_argument('--preview_png_dir', type=Path, default=None,
                        help='可选：在 Appraisal 审图阶段导出临时 PNG 至 中间产物/可视化草图/')
    args = parser.parse_args()
    _configure_fonts()
    make_fig1_q1_multiscale(args.out_dir, args.preview_png_dir)
    make_fig2_q2_individuality(args.out_dir, args.preview_png_dir)
    make_fig3_q3_normative(args.out_dir, args.preview_png_dir)
    make_fig4_q4_perturbation(args.out_dir, args.preview_png_dir)
    print(f'All 4 interpretability PDF figures generated -> {args.out_dir / "图片"}', flush=True)


if __name__ == '__main__':
    main()
