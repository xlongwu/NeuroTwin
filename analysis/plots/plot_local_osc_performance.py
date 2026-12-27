# coding=utf-8
"""局域复振子与共享阻尼校准方案性能分析出版级中文 PDF 绘图脚本。

严格遵循《局域复振子与共享阻尼校准性能分析方案》与 plot-is-all-you-need 样板规范：
  - 图 1：model-results-panel + oa-tech-pone-0258309-f05（核心八指标配对差值点区间 + 显著性深浅）
  - 图 2：oa-geo-essd-17-965-2025-f05 + oa-geo-bg-21-3305-2024-f02（逐时距贴线折线 + 三段汇总 + 轨迹包络）
  - 图 3：oa-geo-hess-30-629-2026-f12 + oa-geo-esd-17-1365-2026-f05（概率校准曲线 + PIT/方差分解 + G_d + 小提琴）
  - 图 4：oa-tech-pone-0258309-f05 + raincloud-median-badges（多种子稳定点估 + 跨站点/协议雨云分布）

归档规约：图片/ 目录严格只保存中文命名 .pdf 矢量图；可选审图 PNG 仅输出至 中间产物/可视化草图/。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
from typing import Optional

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-local-osc-perf-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

MODEL_ORDER = ['基础概率基线', 'PLS联合训练', '局域复振子未校准', '局域复振子校准版']
SHORT_NAMES = {
    '基础概率基线': '基础基线',
    'PLS联合训练': '+PLS',
    '局域复振子未校准': '+局域复振子',
    '局域复振子校准版': '+共享阻尼校准',
}
MODEL_COLORS = {
    '基础概率基线': '#64748b',
    'PLS联合训练': '#3b4899',
    '局域复振子未校准': '#7b5fb8',
    '局域复振子校准版': '#b5121b',
}
HC_COLOR = '#27348b'
HC_LIGHT = '#abddf1'
MDD_COLOR = '#b5121b'
MDD_LIGHT = '#ceaebe'
RAINCLOUD_PALETTE = [
    '#27348b', '#2997c9', '#3b4899', '#2eb1d0', '#5ec8e3',
    '#7b5fb8', '#7db9ee', '#8bd2e7', '#b8637e', '#b5121b',
    '#4f81bd', '#5aa78e',
]


def _configure_fonts() -> None:
    chosen = []
    for p in (
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/arphic/uming.ttc',
    ):
        if Path(p).is_file():
            try:
                font_manager.fontManager.addfont(p)
                chosen.append(font_manager.FontProperties(fname=p).get_name())
            except Exception:
                pass
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = list(dict.fromkeys(chosen + ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']))
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.linewidth'] = 0.85
    plt.rcParams['xtick.major.width'] = 0.8
    plt.rcParams['ytick.major.width'] = 0.8


def _save_figure(fig: plt.Figure, pdf_path: Path, preview_dir: Optional[Path]) -> None:
    if pdf_path.suffix.lower() != '.pdf':
        raise ValueError(f'正式图件必须保存为 .pdf，收到 {pdf_path}')
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f'{pdf_path.stem}.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def _draw_raincloud_column(
    ax: plt.Axes,
    pos: float,
    vals: np.ndarray,
    color: str,
    *,
    rng: np.random.Generator,
    width: float = 0.34,
    show_badge: bool = True,
) -> None:
    v = vals[np.isfinite(vals)]
    if v.size < 3:
        return
    # Left jittered scatter
    jitter = rng.uniform(-width * 0.92, -width * 0.18, size=v.size)
    ax.scatter(pos + jitter, v, s=11, color=color, alpha=0.58, edgecolors='none', zorder=3)
    # Right half-violin KDE
    vmin, vmax = float(np.percentile(v, 1)), float(np.percentile(v, 99))
    span = max(vmax - vmin, 1e-6)
    grid = np.linspace(vmin - 0.12 * span, vmax + 0.12 * span, 160)
    try:
        kde = stats.gaussian_kde(v)
        dens = kde(grid)
        dens = dens / max(float(dens.max()), 1e-12) * width
        ax.fill_betweenx(grid, pos + 0.04, pos + 0.04 + dens, color=color, alpha=0.35, edgecolor=color, linewidth=0.9, zorder=2)
    except Exception:
        pass
    med = float(np.median(v))
    q25, q75 = float(np.percentile(v, 25)), float(np.percentile(v, 75))
    ax.plot([pos, pos], [q25, q75], color='#222222', linewidth=1.8, zorder=4)
    if show_badge:
        ax.scatter([pos], [med], s=320, facecolor='white', edgecolor='#111111', linewidth=1.1, zorder=5)
        ax.text(pos, med, f'{med:.3f}', ha='center', va='center', fontsize=5.7, fontweight='bold', color='#b5121b', zorder=6)
    else:
        ax.scatter([pos], [med], s=28, facecolor='white', edgecolor='#111111', linewidth=1.0, zorder=5)


def make_fig1_core8_ablation(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图1：核心八指标与渐进消融总览（相对基础基线的配对差值点区间 + 绝对均值标注）。"""
    tdir = out_dir / '表格'
    p_hc = pd.read_csv(tdir / '表3_消融链配对统计检验_HC.csv')
    p_md = pd.read_csv(tdir / '表3_消融链配对统计检验_MDD.csv')
    t1_hc = pd.read_csv(tdir / '表1_确定性预测核心指标_HC.csv').set_index('模型')
    t1_md = pd.read_csv(tdir / '表1_确定性预测核心指标_MDD.csv').set_index('模型')
    t2_hc = pd.read_csv(tdir / '表2_概率预测核心指标_HC.csv').set_index('模型')
    t2_md = pd.read_csv(tdir / '表2_概率预测核心指标_MDD.csv').set_index('模型')

    # Compare each upgraded stage against baseline (plus Sample FC64 explicit panel -> 2x4 + 1? Use 3x3 clean grid = 9 panels: 8 core + Sample FC64!)
    panels = [
        ('mae_h1_32', 'MAE (↓)', t1_hc, t1_md, 'MAE ↓', False),
        ('rmse_h1_32', 'RMSE (↓)', t1_hc, t1_md, 'RMSE ↓', False),
        ('temporal_pcc_h1_32', 'Temporal PCC (↑)', t1_hc, t1_md, 'Temporal PCC ↑', True),
        ('mean_fc64_pcc', 'Mean FC64 PCC (↑)', t1_hc, t1_md, 'Mean FC64 PCC ↑', True),
        ('sample_fc64_pcc', 'Sample FC64 PCC (↑ 权衡透明呈现)', t2_hc, t2_md, 'Sample FC64 PCC ↑', True),
        ('sample_psd_pcc_h1_32', 'Sample PSD PCC H1–32 (↑)', t2_hc, t2_md, 'Sample PSD PCC (H1-32) ↑', True),
        ('crps', 'CRPS (↓)', t2_hc, t2_md, 'CRPS ↓', False),
        ('energy_score', 'Energy Score (↓)', t2_hc, t2_md, 'Energy Score ↓', False),
        ('variogram_score', 'Variogram Score (↓)', t2_hc, t2_md, 'Variogram Score ↓', False),
    ]
    # Note: 表3 has 'PLS联合训练 vs 基础概率基线' and '局域复振子校准版 vs 基础概率基线';
    # For '局域复振子未校准 vs 基础概率基线', derive directly from Table 1/2 or add paired CI from available rows.
    # Let's plot all 4 stages in absolute value as paired HC/MDD dot-connected trajectory OR plot paired delta vs baseline!
    # Check which contrasts exist in 表3:
    #   'PLS联合训练 vs 基础概率基线'
    #   '局域复振子校准版 vs 基础概率基线'
    #   '局域复振子未校准 vs PLS联合训练'
    #   '局域复振子校准版 vs 局域复振子未校准'
    # Even better: compute exact per-stage delta relative to baseline using 表3 + 性能评估绘图缓存?
    # Wait: let's show TWO rich visual layers per panel cleanly:
    #   Top sub-row? No, 3x3 grid with x = ['+PLS\nvs 基线', '+局域复振子\nvs +PLS', '+阻尼校准\nvs 未校准', '完整V9\nvs 基线']!
    # Look how scientifically informative that is! Every single step of the 4-stage ablation chain + total gain has exact Wilcoxon BH_q & 95% Boot CI right from 表3!
    contrasts = [
        ('PLS联合训练 vs 基础概率基线', '+PLS\nvs 基线'),
        ('局域复振子未校准 vs PLS联合训练', '+局域振子\nvs +PLS'),
        ('局域复振子校准版 vs 局域复振子未校准', '+校准\nvs 未校准'),
        ('局域复振子校准版 vs 基础概率基线', '完整V9\nvs 基线'),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.2, 10.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.10, wspace=0.28, hspace=0.44)
    fig.suptitle(
        '核心八指标渐进消融配对差值总览（HC N=218 / MDD N=251，FP32，S=24；误差棒为 95% 配对 Bootstrap CI）',
        fontsize=13.0, fontweight='bold',
    )

    x_pos = np.arange(len(contrasts))
    off = 0.16
    for idx, (mkey, title, thc, tmd, abs_col, higher_good) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        ax.axhline(0.0, color='#444444', linestyle='--', linewidth=0.95, zorder=1)
        ax.axvspan(2.55, 3.45, color='#f7eff0', alpha=0.85, zorder=0)

        y_all = [0.0]
        for ci, (cname, _) in enumerate(contrasts):
            for cohort_idx, (df_p, marker, dark_c, light_c, dx) in enumerate((
                (p_hc, 'o', HC_COLOR, HC_LIGHT, -off),
                (p_md, '^', MDD_COLOR, MDD_LIGHT, +off),
            )):
                sub = df_p[(df_p['对比'] == cname) & (df_p['指标'] == mkey)]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                val = float(row['配对差值'])
                lo = float(row['Boot95CI下限'])
                hi = float(row['Boot95CI上限'])
                q = float(row['BH_q']) if pd.notna(row['BH_q']) else np.nan
                is_inv = isinstance(row['备注'], str) and ('严格不变' in row['备注'])
                sig = (np.isfinite(q) and q < 0.05)
                col = '#888888' if is_inv else (dark_c if sig else light_c)
                yerr = [[max(0.0, val - lo)], [max(0.0, hi - val)]] if np.isfinite(lo) and np.isfinite(hi) else None
                if yerr is not None and not is_inv:
                    ax.errorbar(
                        x_pos[ci] + dx, val, yerr=yerr, fmt=marker, markersize=6.2,
                        color=col, ecolor=col, elinewidth=1.4, capsize=2.5, zorder=4,
                    )
                else:
                    ax.scatter([x_pos[ci] + dx], [val], marker=marker, s=36, color=col, zorder=4)
                y_all.extend([val, lo if np.isfinite(lo) else val, hi if np.isfinite(hi) else val])

        # Annotate V9 vs Baseline absolute means cleanly in corner box
        hc_base = float(thc.loc['基础概率基线', abs_col])
        hc_v9 = float(thc.loc['局域复振子校准版', abs_col])
        md_base = float(tmd.loc['基础概率基线', abs_col])
        md_v9 = float(tmd.loc['局域复振子校准版', abs_col])
        note = f'HC: {hc_base:.4f}→{hc_v9:.4f}\nMDD: {md_base:.4f}→{md_v9:.4f}'
        ax.text(
            0.02, 0.96, note, transform=ax.transAxes, va='top', ha='left', fontsize=7.2,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#d0d7de', alpha=0.9),
        )

        ymin, ymax = min(y_all), max(y_all)
        span = max(ymax - ymin, 1e-4)
        ax.set_ylim(ymin - 0.20 * span, ymax + 0.36 * span)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in contrasts], fontsize=7.8)
        ax.get_xticklabels()[3].set_fontweight('bold')
        ax.get_xticklabels()[3].set_color(MDD_COLOR)
        ax.set_title(f'({chr(97 + idx)}) {title}', loc='left', fontsize=9.8, fontweight='bold')
        ax.set_ylabel('配对差值 Δ', fontsize=8.5)
        ax.grid(axis='y', color='#e2e6ec', linewidth=0.55)
        ax.set_axisbelow(True)

    # Unified bottom legend (shape=cohort, darkness=significance, gray=strict invariant)
    handles = [
        plt.Line2D([0], [0], marker='o', color=HC_COLOR, lw=1.4, markersize=6.5, label='HC 队列（显著 BH q<0.05）'),
        plt.Line2D([0], [0], marker='o', color=HC_LIGHT, lw=1.4, markersize=6.5, label='HC 队列（不显著 q≥0.05）'),
        plt.Line2D([0], [0], marker='^', color=MDD_COLOR, lw=1.4, markersize=6.5, label='MDD 队列（显著 BH q<0.05）'),
        plt.Line2D([0], [0], marker='^', color=MDD_LIGHT, lw=1.4, markersize=6.5, label='MDD 队列（不显著 q≥0.05）'),
        plt.Line2D([0], [0], marker='s', color='#888888', lw=0, markersize=6.0, label='校准严格不变量（max|Δ|<1e-6）'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=True, fontsize=8.3, bbox_to_anchor=(0.5, 0.01))
    _save_figure(fig, out_dir / '图片/专题图1_核心八指标与渐进消融总览.pdf', preview_dir)


def make_fig2_horizon_and_trajectory(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图2：分时距预测退化、三段动力学汇总与典型被试轨迹包络。"""
    tdir = out_dir / '表格'
    h_hc = pd.read_csv(tdir / '表4_分时距三段与逐时距演化_HC.csv')
    h_md = pd.read_csv(tdir / '表4_分时距三段与逐时距演化_MDD.csv')
    cache = np.load(out_dir / '中间产物/性能评估绘图缓存.npz')

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28,
                  left=0.055, right=0.985, top=0.90, bottom=0.10)
    fig.suptitle(
        '分时距预测退化曲线、三段动力学汇总与典型被试轨迹概率包络（HC / MDD 独立测试集）',
        fontsize=13.0, fontweight='bold',
    )

    # Top row: 4 horizon curves (h=1..32) on HC with direct end-of-line labels (oa-geo-essd-17-965-2025-f05)
    top_specs = [
        ('MAE', 'MAE (↓)', '(a) 逐时距 MAE 演化（HC）', '相对基线差值_MAE', 'Boot95CI下限_MAE', 'Boot95CI上限_MAE'),
        ('Spatial_PCC', 'Spatial PCC (↑)', '(b) 逐时距空间 PCC 演化（HC）', None, None, None),
        ('CRPS', 'CRPS (↓)', '(c) 逐时距 CRPS 演化（HC）', '相对基线差值_CRPS', 'Boot95CI下限_CRPS', 'Boot95CI上限_CRPS'),
        ('ES', 'Energy Score (↓)', '(d) 逐时距 Energy Score 演化（HC）', None, None, None),
    ]
    hc_cur = h_hc[h_hc['粒度'] == '逐时距曲线']
    for ci, (col, yl, title, dcol, lo_c, hi_c) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, ci])
        ax.axvspan(1, 8.5, color='#eef2f7', alpha=0.65, zorder=0)
        ax.axvspan(16.5, 32, color='#f9f2f2', alpha=0.55, zorder=0)
        y_end_vals = []
        for m in MODEL_ORDER:
            sub = hc_cur[hc_cur['模型'] == m].sort_values('步号')
            xs = sub['步号'].to_numpy(float)
            ys = sub[col].to_numpy(float)
            lw = 2.2 if m == '局域复振子校准版' else 1.35
            ls = '--' if m == '局域复振子未校准' else '-'
            ax.plot(xs, ys, color=MODEL_COLORS[m], linewidth=lw, linestyle=ls, label=SHORT_NAMES[m], zorder=4 if lw > 2 else 3)
            ax.scatter([xs[-1]], [ys[-1]], s=24, facecolor='white', edgecolor=MODEL_COLORS[m], linewidth=1.2, zorder=5)
            y_end_vals.append((ys[-1], m))
        # Separated leader-line end labels so Baseline & V9 never overlap
        base_end = [v for v, m in y_end_vals if m == '基础概率基线'][0]
        v9_end = [v for v, m in y_end_vals if m == '局域复振子校准版'][0]
        ymin_raw, ymax_raw = ax.get_ylim()
        span_y = max(ymax_raw - ymin_raw, 1e-6)
        ax.set_ylim(ymin_raw - 0.10 * span_y, ymax_raw + 0.19 * span_y)
        ymin, ymax = ax.get_ylim()
        sep = 0.068 * (ymax - ymin)
        if base_end >= v9_end:
            y_base_lbl, y_v9_lbl = base_end + sep, v9_end - sep
        else:
            y_base_lbl, y_v9_lbl = base_end - sep, v9_end + sep
        ax.annotate(
            f'基线 {base_end:.3f}', xy=(32.0, base_end), xytext=(33.0, y_base_lbl),
            color=MODEL_COLORS['基础概率基线'], fontsize=7.2, va='center', fontweight='bold',
            arrowprops=dict(arrowstyle='-', color=MODEL_COLORS['基础概率基线'], lw=0.75, alpha=0.8),
        )
        ax.annotate(
            f'V9 {v9_end:.3f}', xy=(32.0, v9_end), xytext=(33.0, y_v9_lbl),
            color=MODEL_COLORS['局域复振子校准版'], fontsize=7.2, va='center', fontweight='bold',
            arrowprops=dict(arrowstyle='-', color=MODEL_COLORS['局域复振子校准版'], lw=0.85, alpha=0.9),
        )

        ax.set_xlim(1, 40.5)
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_xlabel('预测时距 h (TR, 1 TR=2 s)', fontsize=8.3)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.set_title(title, loc='left', fontsize=9.6, fontweight='bold')
        ax.grid(alpha=0.25)
        # Stage labels placed cleanly in reserved upper headroom above all curves
        ax.text(4.5, ymax - 0.025 * (ymax - ymin), '短程\nH1–8', ha='center', va='top', fontsize=7.2, color='#556070')
        ax.text(12.5, ymax - 0.025 * (ymax - ymin), '中程\nH9–16', ha='center', va='top', fontsize=7.2, color='#556070')
        ax.text(24.0, ymax - 0.025 * (ymax - ymin), '长程\nH17–32', ha='center', va='top', fontsize=7.2, color='#8a4046')
        if ci == 0:
            ax.legend(fontsize=7.1, loc='lower right', frameon=True, framealpha=0.94)

    # Bottom-left (cols 0-1): 3-stage comparison (H1-8, H9-16, H17-32) for HC & MDD (V9 vs Baseline)
    ax_st = fig.add_subplot(gs[1, 0:2])
    st_hc = h_hc[h_hc['粒度'] == '三段汇总']
    st_md = h_md[h_md['粒度'] == '三段汇总']
    stage_items = [
        ('H1-8', 'MAE', 'H1–8\nMAE (↓)'),
        ('H1-8', 'Temporal_PCC', 'H1–8\nTemp.PCC (↑)'),
        ('H9-16', 'MAE', 'H9–16\nMAE (↓)'),
        ('H9-16', 'CRPS', 'H9–16\nCRPS (↓)'),
        ('H17-32', 'Sample_PSD_PCC', 'H17–32\nSamp.PSD (↑)'),
        ('H17-32', 'ES', 'H17–32\nES (↓)'),
        ('H17-32', 'VS', 'H17–32\nVS (↓)'),
    ]
    sx = np.arange(len(stage_items))
    w = 0.20
    for j, (df_st, m_name, offset, col, hatch, lbl) in enumerate((
        (st_hc, '基础概率基线', -1.5 * w, '#94a3b8', '', 'HC 基线'),
        (st_hc, '局域复振子校准版', -0.5 * w, HC_COLOR, '', 'HC V9校准'),
        (st_md, '基础概率基线', +0.5 * w, '#d8b4bc', '', 'MDD 基线'),
        (st_md, '局域复振子校准版', +1.5 * w, MDD_COLOR, '', 'MDD V9校准'),
    )):
        vals = [
            float(df_st[(df_st['模型'] == m_name) & (df_st['时距'] == st)][mk].iloc[0])
            for st, mk, _ in stage_items
        ]
        bars = ax_st.bar(sx + offset, vals, width=w, color=col, edgecolor='white', linewidth=0.5, label=lbl)
        if m_name == '局域复振子校准版':
            for b_obj, v_num in zip(bars, vals):
                ax_st.text(b_obj.get_x() + b_obj.get_width() / 2, v_num + 0.012, f'{v_num:.3f}',
                           ha='center', va='bottom', fontsize=6.4, rotation=90, color=col, fontweight='bold')
    ax_st.set_xticks(sx)
    ax_st.set_xticklabels([lbl for _, _, lbl in stage_items], fontsize=8.0)
    ax_st.set_ylim(0, 1.08)
    ax_st.set_ylabel('阶段窗口指标值', fontsize=8.5)
    ax_st.set_title('(e) 三段分时距核心指标对照（H1–8 / H9–16 / H17–32，16 TR 窗仅同长度比较）', loc='left', fontsize=9.6, fontweight='bold')
    ax_st.grid(axis='y', alpha=0.25)
    ax_st.set_axisbelow(True)
    ax_st.legend(fontsize=7.6, ncol=4, loc='upper right', frameon=True)

    # Bottom-right (cols 2-3): Anonymized representative trajectory with 50%/90% S=24 ribbon (oa-geo-bg-21-3305-2024-f02)
    ax_tr = fig.add_subplot(gs[1, 2:4])
    hist = cache['HC__局域复振子校准版__ex_history']   # [F, 64]
    tgt = cache['HC__局域复振子校准版__ex_target']     # [F, 32]
    mu_v9 = cache['HC__局域复振子校准版__ex_mu']       # [F, 32]
    samp_v9 = cache['HC__局域复振子校准版__ex_samples']  # [S, F, 32]
    # Pick a representative ROI near 25th percentile MAE (clear dynamic oscillation)
    roi_mae = np.abs(tgt - mu_v9).mean(axis=1)
    roi_idx = int(np.argsort(roi_mae)[len(roi_mae) // 4])
    t_hist = np.arange(-31, 1)  # last 32 TR of history for visual clarity
    t_fut = np.arange(1, 33)
    h_seg = hist[roi_idx, -32:]
    y_true = tgt[roi_idx]
    y_mu = mu_v9[roi_idx]
    y_s = samp_v9[:, roi_idx, :]
    q05, q25, q75, q95 = np.percentile(y_s, [5, 25, 75, 95], axis=0)

    ax_tr.axvline(0.5, color='#222222', linestyle=':', linewidth=1.1)
    ax_tr.plot(t_hist, h_seg, color='#475569', linewidth=1.35, label='历史观测（末 32 TR）')
    ax_tr.fill_between(t_fut, q05, q95, color='#f3a894', alpha=0.38, label='V9 采样 90% 预测区间 (S=24)')
    ax_tr.fill_between(t_fut, q25, q75, color='#b5121b', alpha=0.25, label='V9 采样 50% 预测区间 (S=24)')
    for s_i in range(min(3, y_s.shape[0])):
        ax_tr.plot(t_fut, y_s[s_i], color='#7b5fb8', alpha=0.42, linewidth=0.85,
                   label='单条采样轨迹示例 (3/24)' if s_i == 0 else None)
    ax_tr.plot(t_fut, y_mu, color='#27348b', linewidth=1.7, linestyle='--', label='预测条件均值 μ')
    ax_tr.plot(t_fut, y_true, color='#111111', linewidth=1.75, label='真实未来观测 Y')
    tr_ymin, tr_ymax = ax_tr.get_ylim()
    ax_tr.set_ylim(tr_ymin - 0.85, tr_ymax + 0.25)
    ax_tr.set_xlabel('相对预测起点时间步 (TR, 1 TR=2 s)', fontsize=8.3)
    ax_tr.set_ylabel('校准后 BOLD 信号 (z 尺度)', fontsize=8.5)
    ax_tr.set_title(f'(f) 匿名示例被试单脑区轨迹预测包络（ROI #{roi_idx + 1}，均值平滑 vs. 系综振荡）', loc='left', fontsize=9.6, fontweight='bold')
    ax_tr.grid(alpha=0.22)
    ax_tr.legend(fontsize=7.0, ncol=3, loc='lower center', frameon=True, framealpha=0.94)

    _save_figure(fig, out_dir / '图片/专题图2_分时距预测退化与三段动力学演化.pdf', preview_dir)


def make_fig3_calibration_and_dynamics(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图3：概率校准曲线、PIT 与方差分解、多滞后增益 G_d 及有限窗动力学诊断。"""
    tdir = out_dir / '表格'
    c_hc = pd.read_csv(tdir / '表5_概率校准曲线与PIT诊断_HC.csv')
    c_md = pd.read_csv(tdir / '表5_概率校准曲线与PIT诊断_MDD.csv')
    d_hc = pd.read_csv(tdir / '表6_跨时距联合动力学与有限窗FC诊断_HC.csv').set_index('模型')
    d_md = pd.read_csv(tdir / '表6_跨时距联合动力学与有限窗FC诊断_MDD.csv').set_index('模型')
    cache = np.load(out_dir / '中间产物/性能评估绘图缓存.npz')

    fig = plt.figure(figsize=(15.2, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25, left=0.06, right=0.98, top=0.90, bottom=0.08)
    fig.suptitle(
        '概率校准诊断、H1–32 方差分解、多滞后时间依赖增益与有限窗 FC 权衡解析',
        fontsize=13.0, fontweight='bold',
    )

    # (a) Calibration curve + bottom residual subplot (oa-geo-esd-17-1365-2026-f05 style)
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.08)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)
    cal_v9_hc = c_hc[(c_hc['类型'] == '校准曲线') & (c_hc['模型'] == '局域复振子校准版')]
    cal_v9_md = c_md[(c_md['类型'] == '校准曲线') & (c_md['模型'] == '局域复振子校准版')]
    cal_bs_hc = c_hc[(c_hc['类型'] == '校准曲线') & (c_hc['模型'] == '基础概率基线')]
    nom = cal_v9_hc['标称覆盖率'].to_numpy(float)
    ax_a1.plot([0.05, 0.98], [0.05, 0.98], color='#111111', linestyle='--', linewidth=1.0, label='理想校准 45°')
    ax_a1.plot(nom, cal_v9_hc['解析高斯覆盖率'], marker='o', markersize=4.5, color=HC_COLOR, lw=1.9, label='HC V9 解析高斯')
    ax_a1.plot(nom, cal_v9_md['解析高斯覆盖率'], marker='^', markersize=4.5, color=MDD_COLOR, lw=1.9, label='MDD V9 解析高斯')
    ax_a1.plot(nom, cal_v9_hc['经验采样覆盖率'], marker='o', markersize=4.0, color=HC_COLOR, lw=1.3, ls=':', label='HC V9 经验分位 (S=24)')
    ax_a1.plot(nom, cal_v9_md['经验采样覆盖率'], marker='^', markersize=4.0, color=MDD_COLOR, lw=1.3, ls=':', label='MDD V9 经验分位 (S=24)')
    ax_a1.set_ylabel('观测覆盖率', fontsize=8.6)
    ax_a1.set_title('(a) 边际概率校准曲线与覆盖残差（解析高斯 vs. S=24 经验分位）', loc='left', fontsize=9.8, fontweight='bold')
    ax_a1.grid(alpha=0.25)
    ax_a1.legend(fontsize=7.3, loc='upper left', frameon=True, framealpha=0.92)
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    ax_a2.axhline(0.0, color='#111111', linestyle='--', linewidth=0.85)
    ax_a2.plot(nom, cal_v9_hc['解析高斯覆盖率'].to_numpy(float) - nom, color=HC_COLOR, lw=1.6, marker='o', markersize=3.5, label='HC V9')
    ax_a2.plot(nom, cal_v9_md['解析高斯覆盖率'].to_numpy(float) - nom, color=MDD_COLOR, lw=1.6, marker='^', markersize=3.5, label='MDD V9')
    ax_a2.plot(nom, cal_bs_hc['解析高斯覆盖率'].to_numpy(float) - nom, color='#64748b', lw=1.2, ls='--', label='HC 基线')
    ax_a2.set_xlabel('标称置信水平 τ', fontsize=8.5)
    ax_a2.set_ylabel('观测−标称', fontsize=8.0)
    ax_a2.grid(alpha=0.25)
    ax_a2.legend(fontsize=6.6, ncol=3, loc='lower left', frameon=True, framealpha=0.9)

    # (b) Left: PIT 20-bin histogram; Right: Horizon variance ratio R_var(h)=PredVar/EmpVar with LR vs Diag split
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.30)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    pit_hc = c_hc[(c_hc['类型'] == 'PIT分箱') & (c_hc['模型'] == '局域复振子校准版')]
    pit_md = c_md[(c_md['类型'] == 'PIT分箱') & (c_md['模型'] == '局域复振子校准版')]
    xb = pit_hc['水平或步号'].to_numpy(float)
    ax_b1.axhline(1.0, color='#111111', linestyle='--', linewidth=0.95, label='均匀理想=1.0')
    ax_b1.bar(xb - 0.011, pit_hc['PIT密度'].to_numpy(float), width=0.022, color=HC_COLOR, alpha=0.78, label='HC V9')
    ax_b1.bar(xb + 0.011, pit_md['PIT密度'].to_numpy(float), width=0.022, color=MDD_COLOR, alpha=0.72, label='MDD V9')
    ax_b1.set_xlim(0, 1)
    ax_b1.set_xlabel('PIT 分位数 u', fontsize=8.3)
    ax_b1.set_ylabel('经验概率密度', fontsize=8.3)
    ax_b1.set_title('(b1) 20 分箱 PIT 均匀性', loc='left', fontsize=9.4, fontweight='bold')
    ax_b1.grid(axis='y', alpha=0.25)
    ax_b1.legend(fontsize=7.2, loc='lower center', frameon=True)

    vh = c_hc[(c_hc['类型'] == '逐时距方差分解') & (c_hc['模型'] == '局域复振子校准版')].sort_values('水平或步号')
    hs = vh['水平或步号'].to_numpy(float)
    ax_b2.axhline(1.0, color='#111111', linestyle='--', linewidth=0.95)
    ax_b2.fill_between(hs, 0, vh['低秩方差除Emp'].to_numpy(float), color='#3b4899', alpha=0.45, label=r'低秩 ($LL^T$)/Emp')
    ax_b2.fill_between(hs, vh['低秩方差除Emp'].to_numpy(float), vh['总方差比_Pred除Emp'].to_numpy(float),
                       color='#f3a894', alpha=0.55, label=r'对角 ($\sigma^2$)/Emp')
    ax_b2.plot(hs, vh['总方差比_Pred除Emp'].to_numpy(float), color=MDD_COLOR, lw=1.9, label='总方差比 Pred/Emp')
    h1_r = float(vh['总方差比_Pred除Emp'].iloc[0])
    ax_b2.annotate(f'H1={h1_r:.2f}', xy=(1, h1_r), xytext=(5.5, h1_r * 0.96),
                   arrowprops=dict(arrowstyle='->', color='#222222', lw=0.8), fontsize=7.6, fontweight='bold')
    ax_b2.set_xlabel('预测时距 h (TR)', fontsize=8.3)
    ax_b2.set_ylabel('方差比 PredVar / EmpVar', fontsize=8.2)
    ax_b2.set_title('(b2) 逐时距方差比拆解 (HC)', loc='left', fontsize=9.4, fontweight='bold')
    ax_b2.set_xticks([1, 8, 16, 24, 32])
    ax_b2.grid(alpha=0.25)
    ax_b2.legend(fontsize=7.0, loc='upper right', frameon=True)

    # (c) Multi-lag pure temporal gain G_d across fit (1,2,4) & held-out (3,5,8)
    ax_c = fig.add_subplot(gs[1, 0])
    lags = [1, 2, 4, 3, 5, 8]
    lx = np.arange(len(lags))
    ax_c.axvspan(2.5, 5.5, color='#f8f1f1', alpha=0.85, zorder=0)
    ax_c.axhline(0.0, color='#111111', linestyle='--', linewidth=1.0, zorder=1)
    for m in MODEL_ORDER:
        yh = [float(d_hc.loc[m, f'G_{l}']) for l in lags]
        ym = [float(d_md.loc[m, f'G_{l}']) for l in lags]
        lw = 2.3 if m == '局域复振子校准版' else 1.4
        ax_c.plot(lx, yh, marker='o', markersize=4.8, lw=lw, color=MODEL_COLORS[m], label=f'{SHORT_NAMES[m]} (HC)')
        ax_c.plot(lx, ym, marker='^', markersize=4.4, lw=lw * 0.85, ls='--', color=MODEL_COLORS[m], alpha=0.72)
    ax_c.set_xticks(lx)
    ax_c.set_xticklabels([f'lag {l}\n({"拟合" if l in (1,2,4) else "留出"})' for l in lags], fontsize=8.2)
    ax_c.set_ylabel(r'纯时间依赖增益 $G_d = \mathrm{PLS}_{\mathrm{indep}} - \mathrm{PLS}$ (↑)', fontsize=8.4)
    ax_c.set_title('(c) 多滞后纯时间依赖增益（实线=HC，虚线=MDD；右侧灰底为留出滞后）', loc='left', fontsize=9.6, fontweight='bold')
    ax_c.grid(alpha=0.25)
    c_handles, _ = ax_c.get_legend_handles_labels()
    c_handles.append(plt.Line2D([0], [0], color='#444444', lw=1.4, ls='--', marker='^', markersize=4.4, label='同色虚线 = MDD 队列'))
    ax_c.legend(handles=c_handles, fontsize=7.3, ncol=2, loc='upper right', frameon=True)

    # (d) Violin panels: Residual ACF1 error, Far Sample PSD H17-32, and Finite-Window Sample FC32 vs PCC(E[FC32])
    gs_d = gs[1, 1].subgridspec(1, 3, wspace=0.36)
    v_specs = [
        ('residual_acf1_error', '残差 ACF1 误差 (↓)', '(d1) 时间连续性 (HC)'),
        ('sample_psd_pcc_h17_32', '远期 Sample PSD (↑)', '(d2) 远期频谱 (HC)'),
        ('fc_tradeoff', 'FC32 相关系数 (↑)', '(d3) 有限窗 FC (HC)'),
    ]
    for vi, (vkey, yl, title) in enumerate(v_specs):
        ax_v = fig.add_subplot(gs_d[vi])
        if vkey != 'fc_tradeoff':
            data_list = [cache[f'HC__{m}__{vkey}'] for m in MODEL_ORDER]
            cols = [MODEL_COLORS[m] for m in MODEL_ORDER]
            lbls = ['基线', '+PLS', '+局域', 'V9校准']
        else:
            data_list = [
                cache['HC__基础概率基线__sample_fc32_pcc'],
                cache['HC__局域复振子校准版__sample_fc32_pcc'],
                cache['HC__基础概率基线__pcc_mean_fc32'],
                cache['HC__局域复振子校准版__pcc_mean_fc32'],
            ]
            cols = ['#64748b', '#b5121b', '#3b4899', '#27348b']
            lbls = ['基线\n单轨FC', 'V9\n单轨FC', '基线\n均值FC', 'V9\n均值FC']
        parts = ax_v.violinplot(data_list, positions=np.arange(len(data_list)), widths=0.72, showmeans=False, showextrema=False)
        for body, c in zip(parts['bodies'], cols):
            body.set_facecolor(c)
            body.set_edgecolor(c)
            body.set_alpha(0.32)
        v_lo, v_hi = ax_v.get_ylim()
        v_off = 0.018 * max(v_hi - v_lo, 1e-4)
        for pi, (arr, c) in enumerate(zip(data_list, cols)):
            med = float(np.nanmedian(arr))
            ax_v.plot([pi - 0.18, pi + 0.18], [med, med], color=c, lw=2.2, zorder=4)
            ax_v.text(
                pi, med + v_off, f'{med:.3f}', ha='center', va='bottom', fontsize=6.6, color=c, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.78), zorder=5,
            )
        ax_v.set_xticks(np.arange(len(lbls)))
        ax_v.set_xticklabels(lbls, fontsize=7.2, rotation=15)
        ax_v.set_ylabel(yl, fontsize=8.0)
        ax_v.set_title(title, loc='left', fontsize=8.9, fontweight='bold')
        ax_v.grid(axis='y', alpha=0.25)

    _save_figure(fig, out_dir / '图片/专题图3_概率校准曲线与跨时距联合动力学诊断.pdf', preview_dir)


def make_fig4_multiseed_and_stratified(out_dir: Path, preview_dir: Optional[Path]) -> None:
    """图4：三随机种子稳定性复核与跨站点/协议雨云分布图。"""
    tdir = out_dir / '表格'
    s_hc = pd.read_csv(tdir / '表7_三随机种子稳定性汇总_HC.csv').set_index('指标代码')
    s_md = pd.read_csv(tdir / '表7_三随机种子稳定性汇总_MDD.csv').set_index('指标代码')
    strat = pd.read_csv(tdir / '表8_七网络与站点协议分层敏感性.csv')
    cache = np.load(out_dir / '中间产物/性能评估绘图缓存.npz')

    fig = plt.figure(figsize=(15.6, 9.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.25], hspace=0.36, wspace=0.22,
                  left=0.055, right=0.985, top=0.90, bottom=0.09)
    fig.suptitle(
        'V9 三随机种子初始化稳定性复核（n=3 独立种子）与跨采集站点/协议敏感性雨云图',
        fontsize=13.0, fontweight='bold',
    )

    # Left column: 3-seed stability normalized relative change vs baseline across 10 key metrics (HC top, MDD bottom)
    show_keys = [
        ('mae_h1_32', 'MAE ↓'),
        ('rmse_h1_32', 'RMSE ↓'),
        ('temporal_pcc_h1_32', 'Temp.PCC ↑'),
        ('mean_fc64_pcc', 'Mean FC64 ↑'),
        ('sample_psd_pcc_h1_32', 'Samp.PSD ↑'),
        ('crps', 'CRPS ↓'),
        ('energy_score', 'ES ↓'),
        ('variogram_score', 'VS ↓'),
        ('pls_heldout', 'PLS_ho ↓'),
        ('residual_acf1_error', 'ACF1误差 ↓'),
    ]
    lower_set = {'mae_h1_32', 'rmse_h1_32', 'crps', 'energy_score', 'variogram_score', 'pls_heldout', 'residual_acf1_error'}
    for ri, (cohort, df_s, c_main, panel_tag) in enumerate((
        ('HC', s_hc, HC_COLOR, '(a) HC 三随机种子相对基线净改善（%，正值=优于基线）'),
        ('MDD', s_md, MDD_COLOR, '(b) MDD 三随机种子相对基线净改善（%，正值=优于基线）'),
    )):
        ax = fig.add_subplot(gs[ri, 0])
        ax.axvline(0.0, color='#111111', linestyle='--', linewidth=0.95)
        ys = np.arange(len(show_keys))[::-1]
        seed_cols = [('Seed-0_2024', 'o', '#b5121b', 'Seed 2024 (主)'),
                     ('Seed-1_2025', 's', '#3b4899', 'Seed 2025'),
                     ('Seed-2_2026', '^', '#5aa78e', 'Seed 2026')]
        for y_i, (mk, _) in zip(ys, show_keys):
            base_v = float(df_s.loc[mk, '基础基线'])
            sign = -1.0 if mk in lower_set else 1.0
            pcts = []
            for sc, mk_shp, sc_col, sc_lbl in seed_cols:
                val = float(df_s.loc[mk, sc])
                if np.isfinite(val) and abs(base_v) > 1e-12:
                    pct = sign * (val - base_v) / abs(base_v) * 100.0
                    pcts.append(pct)
                    ax.scatter([pct], [y_i], marker=mk_shp, s=42, color=sc_col, alpha=0.9, zorder=4,
                               label=sc_lbl if y_i == ys[0] else None)
            if pcts:
                m_pct, s_pct = float(np.mean(pcts)), float(np.std(pcts, ddof=1)) if len(pcts) > 1 else 0.0
                ax.plot([m_pct - s_pct, m_pct + s_pct], [y_i, y_i], color='#222222', lw=2.0, alpha=0.65, zorder=3)
                ax.text(max(pcts) + 0.8, y_i, f'{m_pct:+.2f}% ± {s_pct:.2f}%', va='center', ha='left', fontsize=7.2, color='#222222')
        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for _, lbl in show_keys], fontsize=8.1)
        ax.set_xlabel('相对基础基线改善幅度 (%)', fontsize=8.4)
        ax.set_xlim(-3.0, 62.0)
        ax.set_title(panel_tag, loc='left', fontsize=9.5, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        if ri == 0:
            ax.legend(fontsize=7.6, loc='upper right', frameon=True, framealpha=0.94)

    # Right column: Raincloud distributions across protocol subsets & major sites (N>=10)
    rng = np.random.default_rng(20261225)
    for ri, (cohort, metric_suffix, yl, panel_tag) in enumerate((
        ('HC', 'crps', '被试级 CRPS (↓)', '(c) HC 协议子集与主要站点 (N≥10) CRPS 雨云分布'),
        ('MDD', 'spsd', '被试级 Sample PSD PCC (↑)', '(d) MDD 协议子集与主要站点 (N≥10) Sample PSD 雨云分布'),
    )):
        ax = fig.add_subplot(gs[ri, 1])
        sub_sites = strat[(strat['队列'] == cohort) & (strat['分层维度'] == '主要采集站点(N>=10)')].sort_values('被试数或ROI数', ascending=False)
        groups = [
            ('全部测试集', f'{cohort}_subset_全部测试集_{metric_suffix}', int(strat[(strat['队列'] == cohort) & (strat['分层类别'] == '全部测试集')]['被试数或ROI数'].iloc[0])),
            ('仅TR=2s', f'{cohort}_subset_仅TR=2.0s_{metric_suffix}', int(strat[(strat['队列'] == cohort) & (strat['分层类别'] == '仅TR=2.0s')]['被试数或ROI数'].iloc[0])),
            ('低头动', f'{cohort}_subset_低头动子集_{metric_suffix}', int(strat[(strat['队列'] == cohort) & (strat['分层类别'] == '低头动子集')]['被试数或ROI数'].iloc[0])),
        ]
        for _, r_row in sub_sites.head(7).iterrows():
            sid = str(r_row['分层类别'])
            groups.append((sid, f'{cohort}_site_{sid}_{metric_suffix}', int(r_row['被试数或ROI数'])))

        # Subtle vertical divider between protocol subsets and individual sites
        ax.axvline(2.5, color='#94a3b8', linestyle=':', linewidth=1.0)
        for gi, (glbl, ckey, n_cnt) in enumerate(groups):
            if ckey not in cache:
                continue
            col = '#b5121b' if gi == 0 else ('#27348b' if gi in (1, 2) else RAINCLOUD_PALETTE[gi % len(RAINCLOUD_PALETTE)])
            _draw_raincloud_column(ax, float(gi), cache[ckey], col, rng=rng, width=0.35, show_badge=(n_cnt >= 10))
        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels([f'{g[0]}\n(n={g[2]})' for g in groups], fontsize=7.5)
        ax.set_ylabel(yl, fontsize=8.4)
        ax.set_title(panel_tag, loc='left', fontsize=9.5, fontweight='bold')
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)

    _save_figure(fig, out_dir / '图片/专题图4_多种子稳定性与跨站点头动敏感性复核.pdf', preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=Path('results/局域复振子校准性能评估'))
    parser.add_argument('--preview_png_dir', type=Path, default=None,
                        help='可选：在 Appraisal 审图阶段导出临时 PNG 至 中间产物/可视化草图/')
    args = parser.parse_args()
    _configure_fonts()
    make_fig1_core8_ablation(args.out_dir, args.preview_png_dir)
    make_fig2_horizon_and_trajectory(args.out_dir, args.preview_png_dir)
    make_fig3_calibration_and_dynamics(args.out_dir, args.preview_png_dir)
    make_fig4_multiseed_and_stratified(args.out_dir, args.preview_png_dir)
    print(f'All 4 performance PDF figures generated -> {args.out_dir / "图片"}', flush=True)


if __name__ == '__main__':
    main()
