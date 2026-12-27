# coding=utf-8
"""脑动力学四大科学问题可解释性分析（Q1–Q4）出版级中文 PDF 绘图脚本。

严格遵循《脑动力学四大科学问题可解释性分析方案》与 plot-is-all-you-need 样板规范：
  - 图 1（Q1）：oa-geo-bg-21-3305-2024-f02（实测带状对照时序曲线）+ oa-tech-pone-0258309-f05（点区间与显著性深浅）
               + oa-geo-essd-17-965-2025-f17（七网络发散柱与净差）+ 保单帧边际时间核留出/拟合双轨消融
  - 图 2（Q2）：oa-bio-plos-pcbi-1008657-f06（站点排序非重叠相似度热图）+ oa-geo-hess-30-629-2026-f07（输入参照基准带点图）
               + oa-tech-pone-0258309-f05（匹配他人/群体替换本人留出优势）+ oa-bio-plos-pbio-3002856-f06（8锚点ICC森林图）
  - 图 3（Q3）：raincloud-median-badges（留出校准+个体分布雨云图）+ oa-bio-plos-pbio-3002856-f06（控全脑PC1前后七网络密度森林图）
               + oa-geo-bg-21-3305-2024-f02（两组逐lag曲线+被试散点）+ oa-bio-plos-pcbi-1011915-f03（7网络×6lag热图+三块半偏R²）
  - 图 4（Q4）：oa-tech-pone-0255450-f01（RSN排序116×116有向传播热图）+ oa-tech-pone-0258309-f05（等能量网络/频带净差+机制消融）
               + oa-geo-esd-17-1365-2026-f05（三通道正负向剂量响应与等能量对照）+ oa-bio-plos-pcbi-1008657-f06（非重叠跨窗复现矩阵与对比）

归档规约：图片/ 目录严格仅保存中文命名 .pdf 矢量图；审图 PNG 仅输出至 中间产物/可视化草图/。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Optional

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-four-q-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.plots.plot_local_osc_performance import (
    HC_COLOR,
    MDD_COLOR,
    _configure_fonts,
    _draw_raincloud_column,
    _save_figure,
)

RSN_ORDER = ['DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN']
ALL_LAGS = [1, 2, 4, 3, 5, 8]

# Palettes extracted directly from inspected plot-is-all-you-need gallery cards
PAL_SIG_DEEP = '#27408b'      # oa-tech-pone-0258309-f05 significant deep navy
PAL_SIG_LIGHT = '#87ceeb'     # oa-tech-pone-0258309-f05 non-sig sky blue
PAL_OBS_DARK = '#334155'      # charcoal observed reference
PAL_MEAN_WARM = '#cd843e'     # oa-geo-esd-17-1365-2026-f05 warm amber
PAL_WINE = '#7f0000'          # oa-geo-esd-17-1365-2026-f05 wine red
PAL_SAGE = '#77ad78'          # oa-bio-plos-pbio-3002856-f06 sage green
PAL_ROSE = '#c98986'          # oa-bio-plos-pbio-3002856-f06 dusty rose
PAL_PERI = '#7494ea'          # oa-bio-plos-pbio-3002856-f06 periwinkle blue


def _p_stars(q: float) -> str:
    if not np.isfinite(q):
        return ''
    if q < 1e-3:
        return '***'
    if q < 1e-2:
        return '**'
    if q < 0.05:
        return '*'
    return ''


def _draw_horizontal_density(
    ax: plt.Axes,
    y_center: float,
    samples: np.ndarray,
    color: str,
    *,
    height: float = 0.34,
    alpha: float = 0.45,
    point_est: Optional[float] = None,
    ci_lo: Optional[float] = None,
    ci_hi: Optional[float] = None,
    marker: str = 'o',
    edge_color: str = '#111827',
) -> None:
    """仿 oa-bio-plos-pbio-3002856-f06 横向对称密度 + 黑色中心点与 95% 区间。"""
    v = np.asarray(samples, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size >= 10 and np.std(v) > 1e-12:
        lo_g, hi_g = np.percentile(v, [0.5, 99.5])
        grid = np.linspace(lo_g, hi_g, 120)
        dens = stats.gaussian_kde(v)(grid)
        dens = dens / max(dens.max(), 1e-12) * height
        ax.fill_between(grid, y_center - dens, y_center + dens, color=color, alpha=alpha, linewidth=0.0, zorder=2)
    pt = float(np.mean(v)) if point_est is None else float(point_est)
    lo = float(np.percentile(v, 2.5)) if ci_lo is None else float(ci_lo)
    hi = float(np.percentile(v, 97.5)) if ci_hi is None else float(ci_hi)
    q25, q75 = (np.percentile(v, [25, 75]) if v.size >= 5 else (lo, hi))
    ax.plot([lo, hi], [y_center, y_center], color=edge_color, lw=1.35, zorder=4)
    if v.size >= 5:
        ax.plot([q25, q75], [y_center, y_center], color=edge_color, lw=3.2, solid_capstyle='round', zorder=4)
    ax.scatter([pt], [y_center], s=36, color=edge_color, marker=marker, zorder=5)


def make_fig1_q1(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图 1（Q1）：时空交互与振荡协同的多时间尺度表征机制。"""
    tdir = out_dir / '表格'
    df_1a = pd.read_csv(tdir / '补表1A_真实与生成动力学参照_七网络.csv')
    df_1b = pd.read_csv(tdir / '补表1B_均值路径四条件交互_时距与网络.csv')
    df_1c = pd.read_csv(tdir / '补表1C_频带移除与等能量对照交互变化.csv')
    df_1d = pd.read_csv(tdir / '补表1D_七臂保边际时间核消融复核.csv')
    cache = np.load(out_dir / '中间产物/Q1_缓存.npz')

    fig = plt.figure(figsize=(16.4, 10.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25, left=0.055, right=0.98, top=0.90, bottom=0.08)
    fig.suptitle('图 1（Q1）时空交互与振荡协同的多时间尺度表征机制', fontsize=13.5, fontweight='bold', y=0.965)

    # (a) 真实与生成时间依赖：lag 1-8 ACF 曲线 + 实测 IQR 色带 (oa-geo-bg-21-3305-2024-f02)
    ax_a = fig.add_subplot(gs[0, 0])
    lags = np.arange(1, 9)
    obs_hc = cache['HC__acf_obs_all']
    mu_hc = cache['HC__acf_mu_all']
    smp_hc = cache['HC__acf_smp_all']
    obs_md = cache['MDD__acf_obs_all']
    smp_md = cache['MDD__acf_smp_all']

    q25_o, q75_o = np.nanpercentile(obs_hc, [25, 75], axis=0)
    ax_a.fill_between(lags, q25_o, q75_o, color='#cbd5e1', alpha=0.55, label='观测 BOLD 四分位带 (HC)', zorder=1)
    ax_a.plot(lags, np.nanmean(obs_hc, axis=0), color=PAL_OBS_DARK, ls='--', lw=2.0, marker='s', ms=4.5, label='观测真实 BOLD (HC)', zorder=3)
    ax_a.plot(lags, np.nanmean(smp_hc, axis=0), color=HC_COLOR, lw=2.2, marker='o', ms=5.0, label='校准采样 S=24 (HC)', zorder=4)
    ax_a.plot(lags, np.nanmean(mu_hc, axis=0), color=PAL_MEAN_WARM, lw=2.0, ls='-.', marker='^', ms=4.8, label='条件均值轨迹 (HC)', zorder=3)
    ax_a.plot(lags, np.nanmean(obs_md, axis=0), color='#94a3b8', ls=':', lw=1.6, label='观测真实 BOLD (MDD)', zorder=2)
    ax_a.plot(lags, np.nanmean(smp_md, axis=0), color=MDD_COLOR, lw=1.7, ls='-', alpha=0.85, marker='D', ms=4.0, label='校准采样 S=24 (MDD)', zorder=3)
    ax_a.axhline(0.0, color='#9ca3af', lw=0.8, ls=':')

    r1a_hc = df_1a[(df_1a['队列'] == 'HC') & (df_1a['网络'] == '全脑')].iloc[0]
    r1a_md = df_1a[(df_1a['队列'] == 'MDD') & (df_1a['网络'] == '全脑')].iloc[0]
    box_txt = (
        f"全脑 8-TR 方差 (观测/均值/采样):\n"
        f"HC: {r1a_hc['观测8TR方差']:.2f} / {r1a_hc['均值8TR方差']:.2f} / {r1a_hc['采样8TR方差']:.2f}  (FC32: 采样{r1a_hc['采样未来FC32']:.3f})\n"
        f"MDD: {r1a_md['观测8TR方差']:.2f} / {r1a_md['均值8TR方差']:.2f} / {r1a_md['采样8TR方差']:.2f}  (FC32: 采样{r1a_md['采样未来FC32']:.3f})"
    )
    ax_a.text(0.03, 0.05, box_txt, transform=ax_a.transAxes, fontsize=7.6, va='bottom',
              bbox=dict(boxstyle='round,pad=0.35', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=0.94))
    ax_a.set_xticks(lags)
    ax_a.set_xlabel('滞后步长 lag (TR)', fontsize=8.8)
    ax_a.set_ylabel('全脑平均自相关 ACF(lag)', fontsize=8.8)
    ax_a.set_title('(a) 真实与生成时间依赖及方差恢复参照（HC n=218, MDD n=251）', loc='left', fontsize=9.8, fontweight='bold')
    ax_a.legend(fontsize=7.3, loc='upper right', ncol=2, frameon=True, framealpha=0.92)

    # (b) 四条件配对交互随时距变化 (oa-tech-pone-0258309-f05)
    ax_b = fig.add_subplot(gs[0, 1])
    segs = ['H1-8', 'H9-16', 'H17-32']
    x_pos = np.arange(len(segs))
    for ci, (coh, off, mk, col_main) in enumerate((('HC', -0.14, 'o', HC_COLOR), ('MDD', +0.14, '^', MDD_COLOR))):
        sub = df_1b[(df_1b['队列'] == coh) & (df_1b['范围'] == '全脑')].set_index('时距').reindex(segs)
        y_int = sub['MAE交互Δ_inter'].to_numpy(float)
        lo_int = sub['MAE交互CI下'].to_numpy(float)
        hi_int = sub['MAE交互CI上'].to_numpy(float)
        qs = sub['三时距BH_q'].to_numpy(float)
        c_on = sub['振荡开_关图偏置MAE代价'].to_numpy(float)
        c_off = sub['振荡关_关图偏置MAE代价'].to_numpy(float)
        for j in range(len(segs)):
            sig = np.isfinite(qs[j]) and qs[j] < 0.05
            c_pt = col_main if sig else PAL_SIG_LIGHT
            ax_b.errorbar(x_pos[j] + off, y_int[j], yerr=[[y_int[j] - lo_int[j]], [hi_int[j] - y_int[j]]],
                          fmt=mk, color=c_pt, ecolor=c_pt, elinewidth=1.8, capsize=3.8, ms=7.2,
                          markeredgecolor='#111827' if sig else c_pt, markeredgewidth=0.7, zorder=4)
            st = _p_stars(qs[j])
            if st:
                y_txt = hi_int[j] if y_int[j] >= 0 else lo_int[j]
                va_t = 'bottom' if y_int[j] >= 0 else 'top'
                ax_b.text(x_pos[j] + off, y_txt + (0.00015 if y_int[j] >= 0 else -0.00015),
                          f'{y_int[j]:+.4f}{st}', ha='center', va=va_t, fontsize=7.4, color=col_main, fontweight='bold')
            else:
                ax_b.text(x_pos[j] + off, lo_int[j] - 0.00035, f'{y_int[j]:+.4f} (ns)', ha='center', va='top',
                          fontsize=7.2, color='#64748b')
        # Add subtle background bar showing standalone sign-bias cost (osc on vs osc off) in secondary note
        if coh == 'HC':
            cost_note = 'HC 去图偏置代价(振荡开→关): ' + ', '.join(f'{segs[j]} {c_on[j]:+.4f}→{c_off[j]:+.4f}' for j in range(3))
            ax_b.text(0.02, 0.04, cost_note, transform=ax_b.transAxes, fontsize=7.3, color='#334155',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#e2e8f0'))

    ax_b.axhline(0.0, color='#64748b', lw=1.0, ls='--')
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(['近端 H1-8', '中程 H9-16', '远期 H17-32'], fontsize=8.8)
    ax_b.set_ylabel('图偏置 × 均值振荡 MAE 交互 $\\Delta_{\\mathrm{inter}}$\n（正=协同放大，负=冗余补偿）', fontsize=8.4)
    ax_b.set_title('(b) 固定融合权重下四条件配对交互随时距变化（2,000 Bootstrap 95% CI）', loc='left', fontsize=9.8, fontweight='bold')
    ax_b.legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=HC_COLOR, markeredgecolor='#111827', ms=7.0, label='HC 交互 (深色=BH q<0.05)'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=MDD_COLOR, markeredgecolor='#111827', ms=7.0, label='MDD 交互 (深色=BH q<0.05)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=PAL_SIG_LIGHT, markeredgecolor=PAL_SIG_LIGHT, ms=7.0, label='浅色=区间跨零不显著 (ns)'),
    ], fontsize=7.3, loc='upper right', frameon=True, framealpha=0.92)
    ax_b.margins(y=0.22)

    # (c) 七网络与频带移除等能量对照净差 Δ(Δ_inter) (oa-geo-essd-17-965-2025-f17 style)
    ax_c = fig.add_subplot(gs[1, 0])
    nets_lbl = ['全脑'] + RSN_ORDER
    xn = np.arange(len(nets_lbl))
    bw = 0.34
    for bi, (bname, shift_x, col_b) in enumerate((('Slow-5', -bw / 2, PAL_SIG_DEEP), ('Slow-4', +bw / 2, PAL_MEAN_WARM))):
        sub_c = df_1c[(df_1c['队列'] == 'HC') & (df_1c['目标频带'] == bname)].set_index('网络').reindex(nets_lbl)
        vals = sub_c['频带特异净差(目标减对照)'].to_numpy(float)
        lo = sub_c['净差CI下'].to_numpy(float)
        hi = sub_c['净差CI上'].to_numpy(float)
        qs = sub_c['七网络BH_q'].to_numpy(float)
        e_t = float(sub_c['移除目标频带能量占比'].iloc[0]) * 100.0
        e_c = float(sub_c['等能量对照移除占比'].iloc[0]) * 100.0
        ax_c.bar(xn + shift_x, vals, width=bw, color=col_b, alpha=0.84, edgecolor='#1f2937', lw=0.6,
                 label=f'{bname} 净差（移除能量 {e_t:.1f}% vs 对照 {e_c:.1f}%）', zorder=3)
        ax_c.errorbar(xn + shift_x, vals, yerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)],
                      fmt='none', ecolor='#111827', elinewidth=1.0, capsize=2.2, zorder=4)
        for j in range(1, len(nets_lbl)):
            st = _p_stars(qs[j])
            if st:
                yv = hi[j] if vals[j] >= 0 else lo[j]
                ax_c.text(xn[j] + shift_x, yv, st, ha='center', va='bottom' if vals[j] >= 0 else 'top',
                          fontsize=8.0, fontweight='bold', color='#111827')
    ax_c.axhline(0.0, color='#64748b', lw=0.9, ls='--')
    ax_c.axvline(0.5, color='#94a3b8', lw=0.8, ls=':')
    ax_c.set_xticks(xn)
    ax_c.set_xticklabels(nets_lbl, fontsize=8.4)
    ax_c.set_ylabel('交互变化频带特异净差（目标减等能量对照）', fontsize=8.4)
    ax_c.set_title('(c) 历史 Slow-5 / Slow-4 移除相对精确等能量非目标频段对照（HC）', loc='left', fontsize=9.8, fontweight='bold')
    ax_c.legend(fontsize=7.5, loc='best', frameon=True, framealpha=0.92)
    ax_c.margins(y=0.20)

    # (d) 七臂保单帧边际时间核消融：留出 lag 3/5/8 vs 拟合 lag 1/2/4 (oa-tech-pone-0258309-f05)
    ax_d = fig.add_subplot(gs[1, 1])
    arm_order = ['Arm0_完整校准', 'Arm1_未校准', 'Arm2_仅共享复振子', 'Arm3_仅局域复振子',
                 'Arm4_关闭局域旋转', 'Arm5_关闭共享旋转', 'Arm6_零时间耦合']
    arm_short = ['完整校准', '未校准', '仅共享', '仅局域', '关局域旋转', '关共享旋转', '零时间耦合']
    sub_d = df_1d[df_1d['队列'] == 'HC'].set_index('时间核臂').reindex(arm_order)
    y_idx = np.arange(len(arm_order))
    ho_ref = float(sub_d.loc['Arm0_完整校准', '留出PLS_lag358均值'])
    ft_ref = float(sub_d.loc['Arm0_完整校准', '拟合PLS_lag124均值'])
    d_ho = sub_d['相对完整校准留出PLS增量'].to_numpy(float)
    d_lo = sub_d['留出增量CI下'].to_numpy(float)
    d_hi = sub_d['留出增量CI上'].to_numpy(float)
    d_ft = sub_d['拟合PLS_lag124均值'].to_numpy(float) - ft_ref
    max_nll_dev = float(sub_d['单帧NLL最大偏差'].max())

    ax_d.axvline(0.0, color='#64748b', lw=1.0, ls='--')
    ax_d.errorbar(d_ho, y_idx - 0.14, xerr=[np.maximum(d_ho - d_lo, 0), np.maximum(d_hi - d_ho, 0)],
                  fmt='o', color=HC_COLOR, ecolor=HC_COLOR, elinewidth=1.6, capsize=3.0, ms=6.2,
                  label='留出 lag 3, 5, 8 相对完整校准增量（主）', zorder=4)
    ax_d.scatter(d_ft, y_idx + 0.14, s=42, marker='D', color=PAL_MEAN_WARM, edgecolor='#111827', lw=0.6,
                 label='拟合 lag 1, 2, 4 相对完整校准增量（参考）', zorder=4)
    for j in range(len(arm_order)):
        acf_e = float(sub_d.iloc[j]['采样ACF1至8绝对误差'])
        psd_p = float(sub_d.iloc[j]['采样远期PSD相关_H17_32'])
        x_end = max(d_hi[j], d_ft[j], 0.0)
        ax_d.text(x_end + 0.002, y_idx[j], f'ACF误={acf_e:.3f}, PSD={psd_p:.3f}',
                  va='center', ha='left', fontsize=7.1, color='#334155')
    ax_d.set_yticks(y_idx)
    ax_d.set_yticklabels(arm_short, fontsize=8.4)
    ax_d.invert_yaxis()
    ax_d.set_xlabel('成对负对数似然相对完整校准增量 $\\Delta$PLS（正值=恶化，越低越优）', fontsize=8.3)
    ax_d.set_title(f'(d) 保单帧边际七臂时间核消融（单帧NLL最大偏差={max_nll_dev:.1e}）', loc='left', fontsize=9.8, fontweight='bold')
    ax_d.legend(fontsize=7.3, loc='upper right', frameon=True, framealpha=0.94)
    xmax_d = max(float(np.nanmax(d_hi)), float(np.nanmax(d_ft)))
    xmin_d = min(float(np.nanmin(d_lo)), float(np.nanmin(d_ft)), -0.005)
    ax_d.set_xlim(xmin_d - 0.008, xmax_d * 1.72 + 0.015)

    _save_figure(fig, out_dir / '图片/图1_Q1时空交互与振荡协同机制.pdf', preview_dir)


def make_fig2_q2(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图 2（Q2）：个体动力学特异性识别、输入参照对比与本人留出预测价值。"""
    tdir = out_dir / '表格'
    df_2a = pd.read_csv(tdir / '补表2A_非重叠96TR与折半个体指纹及输入参照.csv')
    df_2b = pd.read_csv(tdir / '补表2B_本人匹配他人与群体组件替换预测价值.csv')
    df_2c = pd.read_csv(tdir / '补表2C_统一HC权重hc3复核与八锚点ICC.csv')
    cache = np.load(out_dir / '中间产物/Q2_缓存.npz')

    fig = plt.figure(figsize=(16.6, 11.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28, left=0.06, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('图 2（Q2）个体动力学特异性：严格非重叠识别、输入参照边界与组件替换预测价值', fontsize=13.5, fontweight='bold', y=0.965)

    # (a) 严格非重叠 96-TR 相似度矩阵 (HC & MDD side-by-side inset in gs[0,0], oa-bio-plos-pcbi-1008657-f06)
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.14)
    for idx_m, (pref, sc_tag, title_m) in enumerate((
        ('HC', 'HC_自权重_hc3', 'HC 非重叠 96-TR'),
        ('MDD', 'MDD_自权重_完整条件', 'MDD 非重叠 96-TR'),
    )):
        ax_m = fig.add_subplot(gs_a[0, idx_m])
        sim_m = cache[f'{pref}__sim__低秩载荷投影_P=UU^T']
        vmin_m, vmax_m = np.percentile(sim_m, [5, 99.5])
        im = ax_m.imshow(sim_m, cmap='YlGnBu', aspect='equal', vmin=vmin_m, vmax=vmax_m, interpolation='nearest')
        row_fp = df_2a[(df_2a['场景'] == sc_tag) & (df_2a['表征层级'] == '低秩载荷投影_P=UU^T')].iloc[0]
        ax_m.set_title(f"{'(a) ' if idx_m == 0 else ''}{title_m} (n={int(row_fp['非重叠96TR人数'])})\n"
                       f"载荷投影 $P=UU^T$: 同站 $I_{{\\mathrm{{diff}}}}$={row_fp['非重叠_I_diff同站点']:+.3f}, Top1={row_fp['非重叠_Top1全集']*100:.1f}%",
                       fontsize=8.3, fontweight='bold', loc='left')
        ax_m.set_xlabel('窗 2 被试（按站点排序）', fontsize=7.8)
        if idx_m == 0:
            ax_m.set_ylabel('窗 1 被试（按站点排序）', fontsize=7.8)
        else:
            ax_m.set_yticks([])
        cbar = fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7.0)
        if idx_m == 1:
            cbar.set_label('余弦相似度', fontsize=7.5)

    # (b) 与输入参照的层级对比 (oa-geo-hess-30-629-2026-f07 style)
    ax_b = fig.add_subplot(gs[0, 1])
    layers_order = [
        '参照_仅人口学(年龄性别站点)', '参照_共享校准前缀统计', '参照_单窗历史均值标准差', '参照_真实历史FC64',
        '均值轨迹_FC32', '采样轨迹_FC32', '单帧空间协方差_Σ', '低秩载荷投影_P=UU^T',
        '跨时距协方差_C_lag1', '跨时距协方差_C_lag2', '共享复振子参数',
    ]
    layer_lbls = [
        '输入参照：仅人口学', '输入参照：32TR校准前缀', '输入参照：单窗历史尺度', '输入参照：真实历史 FC64',
        '模型：均值轨迹 FC32', '模型：采样轨迹 FC32', '模型：单帧协方差 Σ', '模型：载荷投影 $UU^T$',
        '模型：跨时距 $C_{\\mathrm{lag1}}$', '模型：跨时距 $C_{\\mathrm{lag2}}$', '模型：共享复振子参数',
    ]
    hc_fp = df_2a[df_2a['场景'] == 'HC_自权重_hc3'].set_index('表征层级').reindex(layers_order)
    md_fp = df_2a[df_2a['场景'] == 'MDD_自权重_完整条件'].set_index('表征层级').reindex(layers_order)
    m3_fp = df_2a[df_2a['场景'] == 'MDD_统一HC权重_hc3'].set_index('表征层级').reindex(layers_order)
    ys = np.arange(len(layers_order))

    fc64_ref = float(hc_fp.loc['参照_真实历史FC64', '非重叠_I_diff同站点'])
    ax_b.axhspan(-0.5, 3.5, color='#f1f5f9', alpha=0.85, zorder=0)
    ax_b.axvline(fc64_ref, color='#64748b', ls='--', lw=1.0, zorder=1, label=f'HC 真实历史 FC64 基准 ({fc64_ref:.3f})')
    ax_b.axvline(0.0, color='#94a3b8', ls=':', lw=0.9, zorder=1)
    for sc_df, dy, mk, col, lb in (
        (hc_fp, -0.18, 'o', HC_COLOR, 'HC (自权重 hc3)'),
        (md_fp, 0.0, 's', MDD_COLOR, 'MDD (自权重 完整条件)'),
        (m3_fp, +0.18, '^', '#7b5fb8', 'MDD (统一 HC 权重 hc3)'),
    ):
        v = sc_df['非重叠_I_diff同站点'].to_numpy(float)
        lo = sc_df['非重叠_I_diffCI下'].to_numpy(float)
        hi = sc_df['非重叠_I_diffCI上'].to_numpy(float)
        ax_b.errorbar(v, ys + dy, xerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)],
                      fmt=mk, color=col, ecolor=col, elinewidth=1.2, capsize=2.2, ms=5.0, label=lb, zorder=3)
    for j in range(len(layers_order)):
        t1_hc = float(hc_fp.iloc[j]['非重叠_Top1同站点']) * 100.0
        x_end_b = max(float(hc_fp.iloc[j]['非重叠_I_diffCI上']), float(md_fp.iloc[j]['非重叠_I_diffCI上']))
        if np.isfinite(t1_hc) and j >= 3 and j != 10:
            ax_b.text(x_end_b + 0.005, ys[j], f'Top1={t1_hc:.1f}%', va='center', ha='left', fontsize=6.9, color='#334155')
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(layer_lbls, fontsize=7.9)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.012, 0.305)
    ax_b.set_xlabel('严格非重叠 96-TR 同站点 $I_{\\mathrm{diff}}$（95% Bootstrap CI；右标 HC 同站 Top-1）', fontsize=8.3)
    ax_b.set_title('(b) 模型动力学表征 vs 输入参照（含统一 HC 权重 hc3 去临床捷径复核）', loc='left', fontsize=9.6, fontweight='bold')
    ax_b.legend(fontsize=6.8, loc='lower left', bbox_to_anchor=(0.015, 0.08), frameon=True, framealpha=0.94)

    # (c) 组件替换本人留出预测优势（匹配他人 vs 训练群体均值）(oa-tech-pone-0258309-f05)
    ax_c = fig.add_subplot(gs[1, 0])
    comp_order = ['空间载荷 L_h', '对角尺度 σ_h', '共享复振子 (ρ_z,ω_z)', '整组联合 (L,σ,ρ_z,ω_z)']
    comp_short = ['空间载荷 $L_h$', '对角尺度 $\\sigma_h$', '共享振子 $(\\rho_z,\\omega_z)$', '整组联合替换']
    xc = np.arange(len(comp_order))
    series_c = [
        ('HC_自权重_hc3', '匹配他人(K<=3)', -0.24, 'o', HC_COLOR, 'HC vs 匹配他人'),
        ('HC_自权重_hc3', '训练集群体均值', -0.08, 'D', PAL_SIG_LIGHT, 'HC vs 训练群体'),
        ('MDD_自权重_完整条件', '匹配他人(K<=3)', +0.08, 's', MDD_COLOR, 'MDD vs 匹配他人'),
        ('MDD_统一HC权重_hc3', '匹配他人(K<=3)', +0.24, '^', '#7b5fb8', 'MDD(HC权重hc3) vs 匹配他人'),
    ]
    ax_c.axhline(0.0, color='#64748b', lw=1.0, ls='--')
    for sc_t, d_src, dx, mk, col, lb in series_c:
        sub_r = df_2b[(df_2b['场景'] == sc_t) & (df_2b['对照来源'] == d_src)].set_index('替换组件').reindex(comp_order)
        val = sub_r['本人留出PLS优势(正=本人优)'].to_numpy(float)
        lo = sub_r['PLS优势CI下'].to_numpy(float)
        hi = sub_r['PLS优势CI上'].to_numpy(float)
        qs = sub_r['组件族BH_q'].to_numpy(float)
        ax_c.errorbar(xc + dx, val, yerr=[np.maximum(val - lo, 0), np.maximum(hi - val, 0)],
                      fmt=mk, color=col, ecolor=col, elinewidth=1.5, capsize=3.0, ms=6.0,
                      markeredgecolor='#111827', markeredgewidth=0.5, label=lb, zorder=4)
        for j in range(len(comp_order)):
            st = _p_stars(qs[j])
            if st and val[j] > 0.001 and sc_t in ('HC_自权重_hc3', 'MDD_自权重_完整条件') and d_src == '匹配他人(K<=3)':
                ax_c.text(xc[j] + dx, hi[j] + 0.005, st, ha='center', va='bottom', fontsize=7.6, color=col, fontweight='bold')
    ax_c.text(xc[2], 0.018, '≈0 (无个人预测增益)', ha='center', va='bottom', fontsize=7.4, color='#475569')
    # Annotate static local kernel group ablation cleanly
    loc_hc = df_2b[(df_2b['场景'] == 'HC_自权重_hc3') & (df_2b['对照来源'] == '群体消融对照')].iloc[0]
    loc_md = df_2b[(df_2b['场景'] == 'MDD_自权重_完整条件') & (df_2b['对照来源'] == '群体消融对照')].iloc[0]
    ax_c.text(0.02, 0.96,
              f"静态局域复振子仅作群体消融对照：\nHC 留出ΔPLS={loc_hc['本人留出PLS优势(正=本人优)']:+.4f}, MDD={loc_md['本人留出PLS优势(正=本人优)']:+.4f}",
              transform=ax_c.transAxes, fontsize=7.3, va='top',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=0.92))
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(comp_short, fontsize=8.4)
    ax_c.set_ylim(-0.04, 0.39)
    ax_c.set_ylabel('本人相对替换条件的留出 lag 3,5,8 PLS 优势\n（正值 = 本人参数预测更优）', fontsize=8.3)
    ax_c.set_title('(c) 同站点协变量匹配他人与群体替换后的本人预测优势（主终点）', loc='left', fontsize=9.6, fontweight='bold')
    ax_c.legend(fontsize=7.0, loc='upper center', bbox_to_anchor=(0.64, 0.98), frameon=True, framealpha=0.94)

    # (d) 8 锚点特质信度 ICC(2,1) 阶梯图 (oa-bio-plos-pbio-3002856-f06 style)
    ax_d = fig.add_subplot(gs[1, 1])
    hc_icc = df_2c[df_2c['场景'] == 'HC_自权重_hc3'].sort_values('ICC', ascending=False)
    md_icc = df_2c[df_2c['场景'] == 'MDD_自权重_完整条件'].set_index('特征').reindex(hc_icc['特征'])
    feats = hc_icc['特征'].tolist()
    yi = np.arange(len(feats))
    ax_d.axvline(0.50, color='#d97706', ls='--', lw=1.1, label='个体层最低准入门槛 ICC=0.50')
    ax_d.axvline(0.75, color='#15803d', ls=':', lw=1.1, label='高特质稳定线 ICC=0.75')
    ax_d.axvspan(0.0, 0.50, color='#fef2f2', alpha=0.5, zorder=0)
    for df_i, dy, mk, col, lb in ((hc_icc, -0.16, 'o', HC_COLOR, 'HC 8锚点 ICC'), (md_icc.reset_index(), +0.16, '^', MDD_COLOR, 'MDD 8锚点 ICC')):
        v = df_i['ICC'].to_numpy(float)
        lo = df_i['ICC_95CI下限'].to_numpy(float)
        hi = df_i['ICC_95CI上限'].to_numpy(float)
        ax_d.errorbar(v, yi + dy, xerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)],
                      fmt=mk, color=col, ecolor=col, elinewidth=1.2, capsize=2.2, ms=4.8, label=lb, zorder=3)
    ax_d.set_yticks(yi)
    ax_d.set_yticklabels([f.replace('||L||^2', '$\\|L\\|^2$').replace('σ^2', '$\\sigma^2$') for f in feats], fontsize=7.6)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.0, 1.03)
    ax_d.set_xlabel('8 锚点特质信度 ICC(2,1)（2,000 Bootstrap 95% CI）', fontsize=8.4)
    ax_d.set_title('(d) Q3/Q4 个体层特征准入信度阶梯（区分特质与窗状态）', loc='left', fontsize=9.6, fontweight='bold')
    ax_d.legend(fontsize=7.0, loc='lower left', frameon=True, framealpha=0.92)

    _save_figure(fig, out_dir / '图片/图2_Q2个体动力学特异性与预测价值.pdf', preview_dir)


def make_fig3_q3(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图 3（Q3）：MDD 相对健康常模的空间共同偏离、时间滞后偏离与网络×时间联合定位。"""
    tdir = out_dir / '表格'
    df_3a = pd.read_csv(tdir / '补表3A_HC留出常模校准与缺失站点审计.csv')
    df_3b = pd.read_csv(tdir / '补表3B_全脑与七网络SVR及双方式共同因子控制.csv')
    df_3c = pd.read_csv(tdir / '补表3C_网络内边际逐Lag_DeltaPLS与14单元校正.csv')
    df_3d = pd.read_csv(tdir / '补表3D_空间时间分块回归与四重稳健性复核.csv')
    cache = np.load(out_dir / '中间产物/Q3_缓存.npz')

    fig = plt.figure(figsize=(16.8, 11.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25, left=0.055, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('图 3（Q3）MDD 相对健康常模的空间共享方差与时间跨滞后联合偏离（冻结 HC 权重 + hc3）',
                 fontsize=13.3, fontweight='bold', y=0.965)

    # (a) HC 留出校准与被试个体分布雨云图 (raincloud-median-badges)
    ax_a = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(20261226)
    rc_items = [
        (0.0, cache['z_hcval__全脑_SVR'], '#64748b', 'HC-val\n全脑SVR'),
        (1.0, cache['z_hctest__全脑_SVR'], HC_COLOR, 'HC-test\n全脑SVR'),
        (2.0, cache['z_mddtest__全脑_SVR'], MDD_COLOR, 'MDD-test\n全脑SVR'),
        (3.4, cache['z_hcval__全脑_ΔPLS_lag2_校准'], '#64748b', 'HC-val\nΔPLS lag2'),
        (4.4, cache['z_hctest__全脑_ΔPLS_lag2_校准'], HC_COLOR, 'HC-test\nΔPLS lag2'),
        (5.4, cache['z_mddtest__全脑_ΔPLS_lag2_校准'], MDD_COLOR, 'MDD-test\nΔPLS lag2'),
    ]
    ax_a.axhspan(-1.96, 1.96, color='#f1f5f9', alpha=0.8, zorder=0)
    ax_a.axhline(0.0, color='#475569', lw=0.9, ls='--', zorder=1)
    ax_a.axhline(1.96, color='#94a3b8', lw=0.8, ls=':', zorder=1)
    ax_a.axhline(-1.96, color='#94a3b8', lw=0.8, ls=':', zorder=1)
    for pos, arr, col, _ in rc_items:
        _draw_raincloud_column(ax_a, pos, arr, col, rng=rng, width=0.34, show_badge=True)
    ax_a.axvline(2.7, color='#cbd5e1', lw=1.0, ls='-')
    c_te = df_3a[df_3a['留出划分'] == 'HC-test']
    c_va = df_3a[df_3a['留出划分'] == 'HC-val']
    ax_a.text(0.02, 0.96,
              f"HC-test 校准合格={int(c_te['校准合格'].sum())}/{len(c_te)} (95%覆盖={c_te['95%中心覆盖率(|z|<=1.96)'].mean()*100:.1f}%)\n"
              f"HC-val 校准合格={int(c_va['校准合格'].sum())}/{len(c_va)}；散点呈显著个体分布重叠",
              transform=ax_a.transAxes, fontsize=7.4, va='top',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffffff', edgecolor='#cbd5e1', alpha=0.93))
    ax_a.set_xticks([x[0] for x in rc_items])
    ax_a.set_xticklabels([x[3] for x in rc_items], fontsize=7.8)
    ax_a.set_ylim(-4.2, 4.8)
    ax_a.set_ylabel('相对 HC-train 常模标准分 $z$', fontsize=8.6)
    ax_a.set_title('(a) 健康标尺独立留出校准与被试个体常模分布（灰色带 = $\\pm 1.96$）', loc='left', fontsize=9.6, fontweight='bold')

    # (b) 控制全脑共同趋势前后的七网络 SVR 密度森林图 (oa-bio-plos-pbio-3002856-f06)
    ax_b = fig.add_subplot(gs[0, 1])
    sub_b = df_3b[df_3b['网络或范围'].isin(RSN_ORDER)].set_index('网络或范围').reindex(RSN_ORDER)
    wb_b = df_3b[df_3b['网络或范围'] == '全脑_SVR'].iloc[0]
    y_b = np.arange(len(RSN_ORDER))
    ax_b.axvline(0.0, color='#475569', lw=1.0, ls='--', zorder=1)
    for i, net in enumerate(RSN_ORDER):
        r_row = sub_b.loc[net]
        _draw_horizontal_density(ax_b, i - 0.16, cache[f'boot_svr_raw__{net}'], PAL_ROSE, height=0.22, alpha=0.58,
                                 point_est=r_row['原始偏相关r'], ci_lo=r_row['原始CI下'], ci_hi=r_row['原始CI上'],
                                 marker='o', edge_color=MDD_COLOR)
        _draw_horizontal_density(ax_b, i + 0.16, cache[f'boot_svr_pc1__{net}'], PAL_PERI, height=0.22, alpha=0.55,
                                 point_est=r_row['控PC1偏相关r'], ci_lo=r_row['控PC1_CI下'], ci_hi=r_row['控PC1_CI上'],
                                 marker='s', edge_color=HC_COLOR)
        st_r = _p_stars(r_row['原始BH_q_7网'])
        st_p = _p_stars(r_row['控PC1_q'])
        ax_b.text(0.165, i, f"原:{r_row['原始偏相关r']:+.3f}{st_r} | 控PC1:{r_row['控PC1偏相关r']:+.3f}{st_p} | 控6网:{r_row['控其余6网均值r']:+.3f}",
                  va='center', ha='left', fontsize=7.0, color='#334155')
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(RSN_ORDER, fontsize=8.6, fontweight='bold')
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.28, 0.43)
    ax_b.set_xlabel('MDD 相对 HC 协变量控制偏相关 $r$（负值 = MDD 共享方差降低）', fontsize=8.3)
    ax_b.set_title(f"(b) 七网络 SVR 偏离：原始 vs 控全脑共同因子（全脑 r={wb_b['原始偏相关r']:+.3f}, p={wb_b['原始p_perm']:.4f}）",
                   loc='left', fontsize=9.4, fontweight='bold')
    ax_b.legend(handles=[
        Patch(facecolor=PAL_ROSE, edgecolor=MDD_COLOR, alpha=0.65, label='原始偏相关（控年龄/性别/站点/FD）'),
        Patch(facecolor=PAL_PERI, edgecolor=HC_COLOR, alpha=0.65, label='额外控制 HC-train 七网络 PC1 后'),
    ], fontsize=7.3, loc='lower left', frameon=True, framealpha=0.92)

    # (c) 两组逐 lag 曲线 + 个体散点 (oa-geo-bg-21-3305-2024-f02)
    ax_c = fig.add_subplot(gs[1, 0])
    lag_disp = [1, 2, 4, 3, 5, 8]
    xl = np.arange(len(lag_disp))
    ax_c.axvspan(-0.45, 2.45, color='#fffbeb', alpha=0.75, zorder=0)
    ax_c.axvspan(2.55, 5.45, color='#f0f9ff', alpha=0.75, zorder=0)
    ax_c.axvline(2.5, color='#94a3b8', lw=1.0, ls=':')
    ax_c.axhline(0.0, color='#64748b', lw=0.9, ls='--')
    hc_m, hc_lo, hc_hi = [], [], []
    md_m, md_lo, md_hi = [], [], []
    for li, lag in enumerate(lag_disp):
        zh = cache[f'z_hc_wb_dpls_lag{lag}']
        zm = cache[f'z_mdd_wb_dpls_lag{lag}']
        zh = zh[np.isfinite(zh)]
        zm = zm[np.isfinite(zm)]
        # Faint subject-level jittered scatter behind group means
        ax_c.scatter(xl[li] - 0.14 + rng.uniform(-0.07, 0.07, len(zh)), np.clip(zh, -3.5, 3.5),
                     s=6, color=HC_COLOR, alpha=0.14, edgecolors='none', zorder=1)
        ax_c.scatter(xl[li] + 0.14 + rng.uniform(-0.07, 0.07, len(zm)), np.clip(zm, -3.5, 3.5),
                     s=6, color=MDD_COLOR, alpha=0.14, edgecolors='none', zorder=1)
        hc_m.append(float(zh.mean())); hc_lo.append(float(zh.mean() - 1.96 * zh.std(ddof=1) / np.sqrt(len(zh)))); hc_hi.append(float(zh.mean() + 1.96 * zh.std(ddof=1) / np.sqrt(len(zh))))
        md_m.append(float(zm.mean())); md_lo.append(float(zm.mean() - 1.96 * zm.std(ddof=1) / np.sqrt(len(zm)))); md_hi.append(float(zm.mean() + 1.96 * zm.std(ddof=1) / np.sqrt(len(zm))))
        rw_l = df_3c[(df_3c['层级'] == '全脑') & (df_3c['lag'] == lag)].iloc[0]
        st_l = _p_stars(rw_l['BH_q'] if pd.notna(rw_l['BH_q']) else rw_l['p_perm'])
        ax_c.text(xl[li], 1.15, f"r={rw_l['偏相关r']:+.3f}{st_l}", ha='center', va='bottom', fontsize=7.4,
                  color=MDD_COLOR if rw_l['p_perm'] < 0.05 else '#475569', fontweight='bold' if rw_l['p_perm'] < 0.05 else 'normal')

    ax_c.fill_between(xl, hc_lo, hc_hi, color=HC_COLOR, alpha=0.18, zorder=2)
    ax_c.fill_between(xl, md_lo, md_hi, color=MDD_COLOR, alpha=0.18, zorder=2)
    ax_c.plot(xl, hc_m, color=HC_COLOR, lw=2.1, marker='o', ms=6.0, label='HC-test 均值 ± 95% CI（含个体散点）', zorder=4)
    ax_c.plot(xl, md_m, color=MDD_COLOR, lw=2.1, marker='s', ms=6.0, label='MDD-test 均值 ± 95% CI（升高=健康耦合收益下降）', zorder=4)
    ax_c.text(1.0, 1.52, '拟合 lag 1, 2, 4', ha='center', va='top', fontsize=8.0, color='#92400e', fontweight='bold')
    ax_c.text(4.0, 1.52, '留出 lag 3, 5, 8', ha='center', va='top', fontsize=8.0, color='#0369a1', fontweight='bold')
    ax_c.set_xticks(xl)
    ax_c.set_xticklabels([f'lag {d}' for d in lag_disp], fontsize=8.6)
    ax_c.set_ylim(-3.1, 1.72)
    ax_c.set_ylabel('全脑 $\\Delta$PLS 常模标准分 $z$', fontsize=8.6)
    ax_c.set_title('(c) 全脑跨滞后 $\\Delta$PLS 逐 lag 曲线（拟合与留出分列，叠加个体分布）', loc='left', fontsize=9.6, fontweight='bold')
    ax_c.legend(fontsize=7.3, loc='lower left', frameon=True, framealpha=0.92)

    # (d) 左: 7网络 × 6lag 精确边际 ΔPLS 热图；右: 三块分块回归半偏 R² (oa-bio-plos-pcbi-1011915-f03)
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    mat_r = np.zeros((len(RSN_ORDER), len(lag_disp)), dtype=float)
    mat_q = np.full((len(RSN_ORDER), len(lag_disp)), np.nan, dtype=float)
    for ri, net in enumerate(RSN_ORDER):
        for ci, lag in enumerate(lag_disp):
            rw = df_3c[(df_3c['层级'] == net) & (df_3c['lag'] == lag)].iloc[0]
            mat_r[ri, ci] = float(rw['偏相关r'])
            mat_q[ri, ci] = float(rw['BH_q']) if pd.notna(rw['BH_q']) else np.nan
    lim = max(0.16, float(np.nanmax(np.abs(mat_r))) * 1.15)
    im_d = ax_d1.imshow(mat_r, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    for ri in range(len(RSN_ORDER)):
        for ci in range(len(lag_disp)):
            st = _p_stars(mat_q[ri, ci]) if ci < 2 else ''
            txt_c = 'white' if abs(mat_r[ri, ci]) > lim * 0.58 else '#111827'
            ax_d1.text(ci, ri, f'{mat_r[ri, ci]:+.2f}{st}', ha='center', va='center', fontsize=7.0, color=txt_c,
                       fontweight='bold' if st else 'normal')
    ax_d1.axvline(1.5, color='#111827', lw=1.4, ls='-')
    ax_d1.set_xticks(np.arange(len(lag_disp)))
    ax_d1.set_xticklabels([f'L{d}' for d in lag_disp], fontsize=8.0)
    ax_d1.set_yticks(np.arange(len(RSN_ORDER)))
    ax_d1.set_yticklabels(RSN_ORDER, fontsize=8.2)
    ax_d1.set_xlabel('滞后 lag（左两列 = 14单元主族）', fontsize=7.8)
    ax_d1.set_title('(d) 网络边际 $\\Delta$PLS 偏相关', loc='left', fontsize=9.2, fontweight='bold')
    cb_d = fig.colorbar(im_d, ax=ax_d1, fraction=0.055, pad=0.04)
    cb_d.ax.tick_params(labelsize=7.0)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    blk_short = ['全脑 SVR\n(PC1)', '7网络剩余\n空间(6df)', '时间特征\n($\\Delta$PLS+振子)']
    yb = np.arange(len(df_3d))
    sr2 = df_3d['独立半偏R2'].to_numpy(float) * 100.0
    sr_lo = df_3d['半偏R2_CI下'].to_numpy(float) * 100.0
    sr_hi = df_3d['半偏R2_CI上'].to_numpy(float) * 100.0
    ov2 = df_3d['共享重叠R2(单独减独立)'].to_numpy(float) * 100.0
    cols_b = [HC_COLOR, PAL_SAGE, MDD_COLOR]
    ax_d2.barh(yb, sr2, height=0.52, color=cols_b, alpha=0.88, edgecolor='#111827', lw=0.6, label='独立半偏 $R^2$')
    ax_d2.barh(yb, ov2, left=sr2, height=0.52, color='#cbd5e1', alpha=0.72, edgecolor='#64748b', lw=0.5, label='共享重叠 $R^2$')
    ax_d2.errorbar(sr2, yb, xerr=[np.maximum(sr2 - sr_lo, 0), np.maximum(sr_hi - sr2, 0)],
                   fmt='none', ecolor='#111827', elinewidth=1.2, capsize=2.5, zorder=4)
    for j in range(len(df_3d)):
        pv = float(df_3d.iloc[j]['p值'])
        ax_d2.text(max(sr_hi[j], sr2[j] + ov2[j]) + 0.35, yb[j], f"{sr2[j]:.2f}%{_p_stars(pv)}",
                   va='center', ha='left', fontsize=7.2, fontweight='bold', color='#111827')
    ax_d2.set_yticks(yb)
    ax_d2.set_yticklabels(blk_short, fontsize=7.6)
    ax_d2.invert_yaxis()
    ax_d2.set_xlabel('协变量残差化解释方差 (%)', fontsize=7.8)
    ax_d2.set_title(f"三块联合回归 (总 $R^2$={df_3d['全模型R2'].iloc[0]*100:.2f}%)", loc='left', fontsize=8.8, fontweight='bold')
    ax_d2.set_xlim(0.0, max(float(np.nanmax(sr_hi)), float(np.nanmax(sr2 + ov2))) * 1.55 + 0.8)
    ax_d2.legend(fontsize=6.8, loc='lower right', frameon=True, framealpha=0.92)

    _save_figure(fig, out_dir / '图片/图3_Q3抑郁症常模空间与时间联合偏离.pdf', preview_dir)


def make_fig4_q4(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图 4（Q4）：多尺度虚拟扰动传播组织、等能量对照选择性、三通道剂量响应与非重叠跨窗复现。"""
    tdir = out_dir / '表格'
    df_4a = pd.read_csv(tdir / '补表4A_单脑区116ROI传播组织与距离分层零模型.csv')
    df_4b = pd.read_csv(tdir / '补表4B_七网络与频带相位扰动及精确等能量对照.csv')
    df_4c = pd.read_csv(tdir / '补表4C_扰动下模块消融机制定位.csv')
    df_4d = pd.read_csv(tdir / '补表4D_非重叠跨窗个体复现与跨窗Top1验证.csv')
    cache = np.load(out_dir / '中间产物/Q4_缓存.npz', allow_pickle=True)
    q4_sum = json.loads((out_dir / '说明/Q4_实验摘要.json').read_text(encoding='utf-8'))

    fig = plt.figure(figsize=(16.8, 11.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25, left=0.055, right=0.98, top=0.90, bottom=0.07)
    fig.suptitle('图 4（Q4）多尺度虚拟扰动传播组织、等能量选择性、机制消融与非重叠跨窗复现',
                 fontsize=13.4, fontweight='bold', y=0.965)

    # (a) RSN 排序的 116×116 源区 × 接收区有向传播矩阵 (oa-tech-pone-0255450-f01)
    ax_a = fig.add_subplot(gs[0, 0])
    nets = cache['nets'].astype(str)
    order, bounds, centers, labels_b = [], [], [], []
    cur = 0
    for n in RSN_ORDER:
        ix = np.flatnonzero(nets == n)
        order.extend(ix.tolist())
        centers.append(cur + len(ix) / 2.0)
        labels_b.append(n)
        cur += len(ix)
        bounds.append(cur - 0.5)
    rest = np.flatnonzero(~np.isin(nets, RSN_ORDER))
    if rest.size:
        order.extend(rest.tolist())
        centers.append(cur + len(rest) / 2.0)
        labels_b.append('其余')
    ord_arr = np.asarray(order, dtype=int)
    mat_h1 = cache['hc_mat_h1'][np.ix_(ord_arr, ord_arr)].copy()
    np.fill_diagonal(mat_h1, np.nan)
    vmin_a = float(np.nanpercentile(mat_h1, 5.0))
    vmax_a = float(np.nanpercentile(mat_h1, 98.5))
    cmap_a = plt.cm.YlOrRd.copy()
    cmap_a.set_bad('#e2e8f0')
    im_a = ax_a.imshow(mat_h1, cmap=cmap_a, vmin=vmin_a, vmax=vmax_a, aspect='equal', interpolation='nearest')
    for b_line in bounds:
        ax_a.axhline(b_line, color='white', lw=0.9)
        ax_a.axvline(b_line, color='white', lw=0.9)
    ax_a.set_xticks(centers)
    ax_a.set_xticklabels(labels_b, fontsize=7.6, rotation=30, ha='right')
    ax_a.set_yticks(centers)
    ax_a.set_yticklabels(labels_b, fontsize=7.6)
    ax_a.set_xlabel('接收脑区（列汇总 = 接收敏感性）', fontsize=8.2)
    ax_a.set_ylabel('扰动源区（行汇总 = 源区影响力）', fontsize=8.2)
    r4a = df_4a[(df_4a['队列与口径'] == 'HC_冻结HC权重') & (df_4a['读出通道与时距'] == '均值传播_H1-8')].iloc[0]
    r4a_s = df_4a[(df_4a['队列与口径'] == 'HC_冻结HC权重') & (df_4a['读出通道与时距'] == '单帧共享方差比_ΔSVR')].iloc[0]
    ax_a.set_title(f"(a) 116-ROI 源区→接收区有向传播（H1-8, HC n={int(r4a['有效人数'])}）\n"
                   f"网内/网间: 均值={r4a['网内外比值']:.2f}x, ΔSVR={r4a_s['网内外比值']:.2f}x (距离分层 p=0.001, 跨权重 r={q4_sum['cross_weight_r_h1']:.3f})",
                   loc='left', fontsize=8.5, fontweight='bold')
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.03)
    cb_a.set_label('H1-8 均值响应范数 (5–98.5%)', fontsize=7.4)
    cb_a.ax.tick_params(labelsize=6.8)

    # (b) 左上下分轴: 7网络等能量净差(上) + 频带等能量净差(下)；右: 三通道扰动机制消融 (oa-tech-pone-0258309-f05)
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.30, 1.05], wspace=0.34)
    gs_b1 = gs_b[0, 0].subgridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.45)

    # Top: 7 networks shift +0.5SD target minus equal-L2 random ROI control
    ax_b1_top = fig.add_subplot(gs_b1[0, 0])
    net_ids = [f'NET::{n}::shift::+0.50' for n in RSN_ORDER]
    sub_net = df_4b[(df_4b['队列'] == 'HC') & (df_4b['条件ID'].isin(net_ids))].set_index('条件ID').reindex(net_ids)
    yn = np.arange(len(RSN_ORDER))
    vn = sub_net['Δmu净差(目标减对照)'].to_numpy(float)
    lon = sub_net['Δmu净差CI下'].to_numpy(float)
    hin = sub_net['Δmu净差CI上'].to_numpy(float)
    qn = sub_net['Δmu净差BH_q'].to_numpy(float)
    ax_b1_top.axvline(0.0, color='#64748b', lw=0.9, ls='--')
    ax_b1_top.barh(yn, vn, height=0.58, color=HC_COLOR, alpha=0.84, edgecolor='#111827', lw=0.55)
    ax_b1_top.errorbar(vn, yn, xerr=[np.maximum(vn - lon, 0), np.maximum(hin - vn, 0)],
                       fmt='none', ecolor='#111827', elinewidth=1.0, capsize=2.0)
    for j in range(len(RSN_ORDER)):
        st = _p_stars(qn[j])
        if st:
            xp = hin[j] if vn[j] >= 0 else lon[j]
            ax_b1_top.text(xp, yn[j], f' {st}', va='center', ha='left' if vn[j] >= 0 else 'right', fontsize=7.5, fontweight='bold')
    ax_b1_top.set_yticks(yn)
    ax_b1_top.set_yticklabels([f'{n} (+0.5SD)' for n in RSN_ORDER], fontsize=7.3)
    ax_b1_top.invert_yaxis()
    ax_b1_top.set_xlabel('七网络相对等能量随机ROI净差 $\\Delta\\mu$', fontsize=7.3)
    ax_b1_top.set_title('(b) 等 L2 能量网络与频带选择性（能量比=1.000）', loc='left', fontsize=8.8, fontweight='bold')
    ax_b1_top.margins(x=0.25)

    # Bottom: Slow-5 & Slow-4 scale 1.5x vs equal-L2 non-target frequency control
    ax_b1_bot = fig.add_subplot(gs_b1[1, 0])
    bd_ids = ['BAND::Slow-5::scale::1.50', 'BAND::Slow-4::scale::1.50']
    sub_bd = df_4b[(df_4b['队列'] == 'HC') & (df_4b['条件ID'].isin(bd_ids))].set_index('条件ID').reindex(bd_ids)
    ybd = np.arange(2)
    vbd = sub_bd['Δmu净差(目标减对照)'].to_numpy(float)
    lobd = sub_bd['Δmu净差CI下'].to_numpy(float)
    hibd = sub_bd['Δmu净差CI上'].to_numpy(float)
    qbd = sub_bd['Δmu净差BH_q'].to_numpy(float)
    ax_b1_bot.axvline(0.0, color='#64748b', lw=0.9, ls='--')
    ax_b1_bot.barh(ybd, vbd, height=0.55, color=PAL_MEAN_WARM, alpha=0.88, edgecolor='#111827', lw=0.55)
    ax_b1_bot.errorbar(vbd, ybd, xerr=[np.maximum(vbd - lobd, 0), np.maximum(hibd - vbd, 0)],
                       fmt='none', ecolor='#111827', elinewidth=1.0, capsize=2.0)
    for j in range(2):
        st = _p_stars(qbd[j])
        ax_b1_bot.text(lobd[j] - 0.005, ybd[j], f'{vbd[j]:+.3f}{st}', va='center', ha='right', fontsize=7.0, fontweight='bold')
    ax_b1_bot.set_yticks(ybd)
    ax_b1_bot.set_yticklabels(['Slow-5 (1.5x)', 'Slow-4 (1.5x)'], fontsize=7.3)
    ax_b1_bot.invert_yaxis()
    ax_b1_bot.set_xlim(float(np.min(lobd)) * 1.45, 0.02)
    ax_b1_bot.set_xlabel('频带相对等能量异频对照净差 $\\Delta\\mu$', fontsize=7.3)

    # Right: Mechanism ablation across 3 channels (dmu_h1, dsvr_abs, dc1)
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    arms_m = ['ZeroSignBias_去图偏置', 'Arm4_关闭局域旋转', 'Arm6_零时间耦合']
    arm_s = ['去图偏置', '关局域旋转', '零时间耦合']
    hc_4c = df_4c[df_4c['队列'] == 'HC']
    xm = np.arange(len(arms_m))
    bw_m = 0.25
    mu_rel = [float(hc_4c[(hc_4c['消融模块'] == a) & (hc_4c['读出指标'] == 'dmu_h1')]['相对变化率'].mean()) * 100.0 for a in arms_m]
    sv_rel = [float(hc_4c[(hc_4c['消融模块'] == a) & (hc_4c['读出指标'] == 'dsvr_abs')]['相对变化率'].mean()) * 100.0 for a in arms_m]
    dc_rel = [float(hc_4c[(hc_4c['消融模块'] == a) & (hc_4c['读出指标'] == 'dc1')]['相对变化率'].mean()) * 100.0 for a in arms_m]
    ax_b2.axhline(0.0, color='#64748b', lw=0.9, ls='--')
    ax_b2.bar(xm - bw_m, mu_rel, width=bw_m, color=HC_COLOR, alpha=0.88, edgecolor='#111827', lw=0.5, label='均值 $\\Delta\\mu$')
    ax_b2.bar(xm, sv_rel, width=bw_m, color=PAL_SAGE, alpha=0.88, edgecolor='#111827', lw=0.5, label='协方差 $|\\Delta\\mathrm{SVR}|$')
    ax_b2.bar(xm + bw_m, dc_rel, width=bw_m, color=MDD_COLOR, alpha=0.88, edgecolor='#111827', lw=0.5, label='跨时距 $\\Delta C_{\\mathrm{lag1}}$')
    for j in range(len(arms_m)):
        for offset, val_m, col_m in ((-bw_m, mu_rel[j], HC_COLOR), (0.0, sv_rel[j], '#2f6f3e'), (+bw_m, dc_rel[j], MDD_COLOR)):
            if abs(val_m) >= 0.5 or j == 0:
                ax_b2.text(xm[j] + offset, val_m + (1.8 if val_m >= 0 else -2.2), f'{val_m:+.0f}%',
                           ha='center', va='bottom' if val_m >= 0 else 'top', fontsize=6.5, fontweight='bold', color=col_m)
    ax_b2.set_xticks(xm)
    ax_b2.set_xticklabels(arm_s, fontsize=7.6)
    ax_b2.set_ylim(-118, 22)
    ax_b2.set_ylabel('扰动响应相对完整模型变化 (%)', fontsize=7.7)
    ax_b2.set_title('扰动下模块消融（10核心条件）', loc='left', fontsize=8.8, fontweight='bold')
    ax_b2.legend(fontsize=6.6, loc='lower left', frameon=True, framealpha=0.94)

    # (c) 三通道正负向剂量响应曲线（目标 vs 精确等能量对照, oa-geo-esd-17-1365-2026-f05）
    gs_c = gs[1, 0].subgridspec(1, 3, wspace=0.28)
    sub_sh = df_4b[(df_4b['队列'] == 'HC') & (df_4b['类别'] == '七网络_平移')]
    doses_plot = [-1.0, -0.5, 0.0, 0.5, 1.0]
    ch_specs = [
        ('目标Δmu_H1_8', '对照Δmu_H1_8', '均值通道 $\\Delta\\mu_{\\mathrm{H1\\text{-}8}}$', HC_COLOR),
        ('目标|ΔSVR|', '对照|ΔSVR|', '协方差通道 $|\\Delta\\mathrm{SVR}|$', PAL_SAGE),
        ('目标ΔC_lag1', '对照ΔC_lag1', '跨时距通道 $\\Delta C_{\\mathrm{lag1}}$', MDD_COLOR),
    ]
    for ci, (tcol, ccol, ctitle, ccol_line) in enumerate(ch_specs):
        ax_ch = fig.add_subplot(gs_c[0, ci])
        yt, yc = [], []
        for dv in doses_plot:
            if dv == 0.0:
                yt.append(0.0); yc.append(0.0)
            else:
                g = sub_sh[sub_sh['剂量'] == dv]
                yt.append(float(g[tcol].mean()))
                yc.append(float(g[ccol].mean()))
        ax_ch.axvspan(-0.55, 0.55, color='#ecfdf5', alpha=0.85, zorder=0, label='严格域内剂量' if ci == 0 else None)
        ax_ch.plot(doses_plot, yt, color=ccol_line, lw=2.1, marker='o', ms=5.0, label='七网络平均' if ci == 0 else None, zorder=3)
        ax_ch.plot(doses_plot, yc, color='#64748b', lw=1.6, ls='--', marker='s', ms=4.2, label='等能量随机ROI对照' if ci == 0 else None, zorder=2)
        ax_ch.axvline(0.0, color='#94a3b8', lw=0.8, ls=':')
        ax_ch.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax_ch.set_xticklabels(['-1', '-0.5', '0', '+0.5', '+1'], fontsize=7.5)
        ax_ch.set_ylim(-max(yt + yc) * 0.04, max(yt + yc) * (1.28 if ci == 0 else 1.12))
        ax_ch.set_xlabel('平移剂量 (SD)', fontsize=7.6)
        ax_ch.set_title(f"{'(c) ' if ci == 0 else ''}{ctitle}", loc='left', fontsize=8.4, fontweight='bold')
        if ci == 0:
            ax_ch.legend(fontsize=6.5, loc='upper center', frameon=True, framealpha=0.94)

    # (d) 严格非重叠跨窗个体复现：左 相似度矩阵（底置水平色条防碰撞）；右 同人 vs 异人 & ICC 点区间图
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 1.42], wspace=0.46)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    sim_q4 = cache['HC__sim__116ROI_接收敏感性_Δmu']
    im_q4 = ax_d1.imshow(sim_q4, cmap='YlGnBu', aspect='equal', vmin=np.percentile(sim_q4, 5), vmax=np.percentile(sim_q4, 99), interpolation='nearest')
    r_rec = df_4d[(df_4d['队列'] == 'HC') & (df_4d['特征与通道'] == '116ROI_接收敏感性_Δmu')].iloc[0]
    ax_d1.set_title(f"(d) 窗1 vs 窗2 接收敏感性\n(HC n={int(r_rec['非重叠人数'])}, $I_{{\\mathrm{{diff}}}}$={r_rec['I_diff(全异人)']:+.3f})",
                    loc='left', fontsize=8.4, fontweight='bold')
    ax_d1.set_xlabel('窗 2（锚点 7）', fontsize=7.6)
    ax_d1.set_ylabel('窗 1（锚点 0）', fontsize=7.6)
    cb_q4 = fig.colorbar(im_q4, ax=ax_d1, orientation='horizontal', fraction=0.055, pad=0.18)
    cb_q4.set_label('去群均余弦相似度', fontsize=7.0)
    cb_q4.ax.tick_params(labelsize=6.6)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    rep_keys = ['116ROI_接收敏感性_Δmu', '116ROI_源区影响力_Δmu', '网络频带65条件_Δmu_H1_8', '网络频带65条件_ΔSVR', '网络频带65条件_ΔC_lag1']
    rep_lbls = ['接收敏感性', '源区影响力', '65条件 Δμ', '65条件 ΔSVR', '65条件 ΔC1']
    hc_4d = df_4d[df_4d['队列'] == 'HC'].set_index('特征与通道').reindex(rep_keys)
    md_4d = df_4d[df_4d['队列'] == 'MDD'].set_index('特征与通道').reindex(rep_keys)
    yr = np.arange(len(rep_keys))
    ax_d2.axvline(0.0, color='#64748b', lw=0.9, ls='--')
    for ddf, dy, mk, col, lb in ((hc_4d, -0.15, 'o', HC_COLOR, 'HC 非重叠 $I_{\\mathrm{diff}}$'), (md_4d, +0.15, '^', MDD_COLOR, 'MDD 非重叠 $I_{\\mathrm{diff}}$')):
        v = ddf['I_diff(全异人)'].to_numpy(float)
        lo = ddf['I_diff_CI下'].to_numpy(float)
        hi = ddf['I_diff_CI上'].to_numpy(float)
        ax_d2.errorbar(v, yr + dy, xerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)],
                       fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.4, ms=5.2, label=lb, zorder=4)
    for j in range(len(rep_keys)):
        icc_h = float(hc_4d.iloc[j]['8锚点ICC中位数'])
        p_h = float(hc_4d.iloc[j]['置换p'])
        x_end = max(float(hc_4d.iloc[j]['I_diff_CI上']), float(md_4d.iloc[j]['I_diff_CI上']), 0.0)
        ax_d2.text(x_end + 0.018, yr[j], f'ICC={icc_h:.2f}{_p_stars(p_h)}', va='center', ha='left', fontsize=7.0, color='#334155')
    ax_d2.set_yticks(yr)
    ax_d2.set_yticklabels(rep_lbls, fontsize=7.6)
    ax_d2.invert_yaxis()
    ax_d2.set_xlim(-0.14, 0.80)
    ax_d2.set_xlabel('去群均非重叠跨窗 $I_{\\mathrm{diff}}$（95% CI）', fontsize=7.8)
    ax_d2.set_title('同人复现 vs 异人对照（流形距离入补表4E）', loc='left', fontsize=8.3, fontweight='bold', pad=22)
    ax_d2.legend(fontsize=6.8, loc='lower center', bbox_to_anchor=(0.48, 1.005), ncol=2, frameon=True, framealpha=0.94)

    _save_figure(fig, out_dir / '图片/图4_Q4多尺度虚拟扰动传播组织与个体复现.pdf', preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析'))
    parser.add_argument('--preview_dir', type=Path, default=Path('results/脑动力学四大科学问题可解释性分析/中间产物/可视化草图'))
    parser.add_argument('--only', nargs='*', type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    args = parser.parse_args()

    _configure_fonts()
    dispatch = {1: make_fig1_q1, 2: make_fig2_q2, 3: make_fig3_q3, 4: make_fig4_q4}
    for num in args.only:
        dispatch[num](args.out_dir, args.preview_dir)
        print(f'Rendered Figure {num} -> {args.out_dir / "图片"}', flush=True)


if __name__ == '__main__':
    main()
