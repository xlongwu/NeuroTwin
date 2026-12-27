# coding=utf-8
"""机制可信度验收出版级图表绘制脚本（遵循 plot-is-all-you-need 样板规范）。

仅读取 `results/正式可解释与病理分析/表格/` 下的脱敏汇总 CSV，不修改模型或中间缓存。
输出：
- `图片/`：3 张中文命名 PDF 矢量图
- `中间产物/绘图品评/`：同名 300 dpi PNG（用于与图库样板并排对比品评）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from model import ROOT

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'


def configure_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Noto Sans CJK HK', 'Noto Sans CJK SC', 'AR PL UMing CN', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': 8.5,
        'axes.linewidth': 1.0,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'legend.frameon': False,
        'savefig.dpi': 300,
    })


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    pdf_dir = out_dir / '图片'
    png_dir = out_dir / '中间产物/绘图品评'
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f'{stem}.pdf'
    png_path = png_dir / f'{stem}.png'
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[出图] {pdf_path} | {png_path}', flush=True)
    return pdf_path, png_path


# ----------------------------------------------------------------------------
# 图 1：路径贡献与条件结构拆解
# 借鉴图库：stacked-percent-bars-ribbons / oa-tech-pone-0258309-f05 / stacked-bars-two-part-rank
# ----------------------------------------------------------------------------
def plot_fig1_path_and_structure(out_dir: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    df_share = pd.read_csv(tbl / '路径份额_汇总.csv')
    df_abl = pd.read_csv(tbl / '阶段1_结构路径贡献拆解.csv')
    df_cond = pd.read_csv(tbl / '阶段1_条件置换与通道屏蔽汇总.csv')

    fig = plt.figure(figsize=(14.8, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.15], wspace=0.32)

    # --- (a) 预测路径时距流向堆叠柱（借鉴 stacked-percent-bars-ribbons） ---
    ax_a = fig.add_subplot(gs[0, 0])
    stages = ['H1–8', 'H9–16', 'H17–32']
    groups = [('HC', 'HC', 'HC'), ('MDD', 'MDD', 'MDD')]
    bar_labels, cpm_v, osc_v, gate_v = [], [], [], []
    for src, tgt, tag in groups:
        sub = df_share[(df_share['来源权重'] == src) & (df_share['目标队列'] == tgt)]
        for st in stages:
            row = sub[sub['阶段'] == st].iloc[0]
            bar_labels.append(f'{tag}\n{st}')
            cpm_v.append(row['CPM份额'] * 100.0)
            osc_v.append(row['基础振荡份额'] * 100.0)
            gate_v.append(row['门控份额'] * 100.0)
    pct = np.vstack([cpm_v, osc_v, gate_v])  # bottom -> top
    dark = ['#f4665b', '#7f9fcb', '#fdd163']
    pale = ['#fbb7b0', '#c3d2e6', '#fdebb9']
    comp_labels = ['CPM 主体', '基础振荡', '校正门控']
    x = np.arange(len(bar_labels))
    w = 0.56
    top = np.cumsum(pct, axis=0)
    bot = top - pct
    for k in range(3):
        ax_a.bar(x, pct[k], w, bottom=bot[k], color=dark[k], ec='white', lw=0.7, zorder=3)
        for seg_start, seg_end in ((0, 3), (3, 6)):
            for a in range(seg_start, seg_end - 1):
                ax_a.fill_between(
                    [x[a] + w / 2, x[a + 1] - w / 2],
                    [bot[k, a], bot[k, a + 1]],
                    [top[k, a], top[k, a + 1]],
                    color=pale[k], lw=0, zorder=2,
                )
        for xi, b_val, p_val in zip(x, bot[k], pct[k]):
            if p_val >= 5.5:
                ax_a.text(
                    xi, b_val + p_val / 2, f'{p_val:.0f}%',
                    ha='center', va='center', fontsize=7.0, fontweight='bold', zorder=4,
                )
    ax_a.axvline(2.5, color='#555555', ls='--', lw=0.8, zorder=4)
    ax_a.set_xlim(-0.5, len(x) - 0.5)
    ax_a.set_ylim(0, 100)
    ax_a.set_xticks(x, bar_labels, fontsize=7.2)
    ax_a.set_ylabel('绝对贡献占比 (%)', fontweight='bold')
    ax_a.legend(
        handles=[Patch(fc=c, label=l) for c, l in zip(dark[::-1], comp_labels[::-1])],
        loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.5, handlelength=1.0, columnspacing=0.9,
    )
    ax_a.text(-0.14, 1.08, '(a) 路径份额随时距演化', transform=ax_a.transAxes, fontsize=9.5, fontweight='bold')
    for sp in ax_a.spines.values():
        sp.set_linewidth(1.2)

    # --- (b) 结构路径消融点区间图（借鉴 oa-tech-pone-0258309-f05） ---
    ax_b = fig.add_subplot(gs[0, 1])
    cfgs = [
        ('关闭有符号图偏置', '去有符号图'),
        ('关闭全部图先验', '去全部图先验'),
        ('切断跨区交互_仅自注意力', '断跨区交互'),
        ('关闭多尺度相位演化', '去多尺度相位'),
        ('关闭多尺度卷积状态', '去多尺度卷积'),
        ('仅历史自回归_无跨区无相位', '仅历史自回归'),
    ]
    sub_abl = df_abl[df_abl['指标'] == 'NLL_H1_32']
    ax_b.axhline(0.0, color='#999999', lw=0.9, zorder=1)
    y_pos = np.arange(len(cfgs))
    for idx, (cfg_raw, cfg_lbl) in enumerate(cfgs):
        for cohort, marker, offset in (('HC', 'o', -0.15), ('MDD', '^', 0.15)):
            row = sub_abl[
                (sub_abl['来源权重'] == cohort)
                & (sub_abl['目标队列'] == cohort)
                & (sub_abl['结构配置'] == cfg_raw)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            delta = float(r['相对完整模型Δ均值'])
            # 用横截面近似 SE 作为误差区间参考
            se = float(r['标准差']) / np.sqrt(max(int(r['被试数']), 1))
            sig = bool(float(r['q']) < 0.05)
            col = '#27408b' if sig else '#87ceeb'
            ax_b.errorbar(
                idx + offset, delta, yerr=1.96 * se,
                fmt=marker, color=col, ecolor=col, elinewidth=1.4, ms=6.0, capsize=2.5, zorder=3,
            )
    ax_b.set_xticks(y_pos, [lbl for _, lbl in cfgs], rotation=22, ha='right', fontsize=7.4)
    ax_b.set_ylabel('ΔNLL (H1–32，相对完整模型)', fontweight='bold')
    ax_b.set_yscale('symlog', linthresh=0.05)
    ax_b.set_ylim(-0.02, 22.0)
    yticks = [0.0, 0.05, 0.2, 1.0, 5.0, 15.0]
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(['0', '0.05', '0.2', '1', '5', '15'])
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    legend_b = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27408b', ms=6, label='HC (q<0.05)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#27408b', ms=6, label='MDD (q<0.05)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#87ceeb', ms=6, label='不显著'),
    ]
    ax_b.legend(handles=legend_b, loc='upper left', fontsize=7.2, ncol=1)
    ax_b.text(-0.12, 1.08, '(b) 屏蔽核心结构后 NLL 恶化', transform=ax_b.transAxes, fontsize=9.5, fontweight='bold')

    # --- (c) 条件置换与分通道屏蔽横向双段堆叠柱（借鉴 stacked-bars-two-part-rank） ---
    ax_c = fig.add_subplot(gs[0, 2])
    mdd_cond = df_cond[df_cond['队列'] == 'MDD']
    rows_c = []
    pairs_c = [
        ('整体_置零', '全部', 'dmu_full_zero_rel', 'dL_full_zero_rel', '全部条件置零'),
        ('跨被试置换_完整条件', '全部', 'dmu_full_swap_rel', 'dL_full_swap_rel', '跨被试置换(全)'),
        ('跨被试置换_仅人口学', '全部', 'dmu_demo_swap_rel', 'dL_demo_swap_rel', '跨被试置换(人口学)'),
    ]
    for exp, ch, k_mu, k_l, label in pairs_c:
        v_mu = mdd_cond[(mdd_cond['实验类型'] == exp) & (mdd_cond['通道'] == ch) & (mdd_cond['指标'] == k_mu)]['中位数'].values[0] * 100.0
        v_l = mdd_cond[(mdd_cond['实验类型'] == exp) & (mdd_cond['通道'] == ch) & (mdd_cond['指标'] == k_l)]['中位数'].values[0] * 100.0
        rows_c.append((label, v_mu, v_l))
    ch_names = {'Age': 'Age(年龄)', 'Sex': 'Sex(性别)', 'education': '教育年限',
                'episode': '首发/复发', 'illness': '病程', 'medication': '用药状态',
                'HAMD': 'HAMD评分', 'HAMA': 'HAMA评分'}
    for ch, lbl in ch_names.items():
        sub_ch = mdd_cond[(mdd_cond['实验类型'] == '单通道屏蔽') & (mdd_cond['通道'] == ch)]
        if sub_ch.empty:
            continue
        v_mu = sub_ch[sub_ch['指标'] == 'dmu_rel']['中位数'].values[0] * 100.0
        v_l = sub_ch[sub_ch['指标'] == 'dL_rel']['中位数'].values[0] * 100.0
        rows_c.append((f'屏蔽 {lbl}', v_mu, v_l))
    rows_c.sort(key=lambda t: t[1] + t[2])  # 升序排列使最大值在顶部
    labels_c = [r[0] for r in rows_c]
    mu_vals = np.array([r[1] for r in rows_c])
    l_vals = np.array([r[2] for r in rows_c])
    yc = np.arange(len(rows_c))
    ax_c.barh(yc, mu_vals, height=0.62, color='#29b6e6', label='均值相对改变 Δμ (%)')
    ax_c.barh(yc, l_vals, left=mu_vals, height=0.62, color='#f2a59d', label='协方差因子改变 ΔL (%)')
    for idx_y, (m_v, l_v) in enumerate(zip(mu_vals, l_vals)):
        if m_v + l_v < 0.05:
            ax_c.text(0.08, idx_y, '中位数=0（多数缺失）', va='center', fontsize=6.6, color='#666666')
    ax_c.set_yticks(yc, labels_c, fontsize=7.3)
    ax_c.set_xlabel('输出相对改变量中位数 (%)', fontweight='bold')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.spines['left'].set_visible(False)
    ax_c.tick_params(axis='y', length=0)
    # 顶部通栏横线风格（借鉴 stacked-bars-two-part-rank）
    ax_c.plot([0, 1], [1.03, 1.03], transform=ax_c.transAxes, color='#111111', lw=1.4, clip_on=False)
    ax_c.text(0.5, 1.06, '(c) MDD 条件置换与通道屏蔽敏感性', transform=ax_c.transAxes,
              ha='center', fontsize=9.2, fontweight='bold')
    ax_c.legend(loc='lower right', fontsize=7.2)

    return save_both(fig, out_dir, '图1_阶段1_路径贡献与条件结构拆解')


# ----------------------------------------------------------------------------
# 图 2：归因忠实度与 Top-K 单调性验收
# 借鉴图库：oa-tech-pone-0116670-f16（敏感性多曲线）
# ----------------------------------------------------------------------------
def plot_fig2_faithfulness_curves(out_dir: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    df_roi = pd.read_csv(tbl / '阶段1_TopK脑区屏蔽忠实度.csv')
    df_edge = pd.read_csv(tbl / '阶段1_TopK图边屏蔽忠实度.csv')
    df_sum = pd.read_csv(tbl / '阶段1_忠实度单调性汇总.csv')

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=False)
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    order_styles = {
        'MoRF_IG': ('#d62728', '-', 'o', 'MoRF (IG排序)'),
        'MoRF_遮挡': ('#ff7f0e', '-', 's', 'MoRF (遮挡排序)'),
        'MoRF_边权': ('#d62728', '-', 'o', 'MoRF (边权排序)'),
        'Random_ROI': ('#1f77b4', '--', '^', '随机屏蔽'),
        'Random_边': ('#1f77b4', '--', '^', '随机屏蔽'),
        'LeRF_IG': ('#2ca02c', ':', 'd', 'LeRF (最低先遮)'),
        'LeRF_边权': ('#2ca02c', ':', 'd', 'LeRF (最低先遮)'),
    }

    panels = [
        (axes[0, 0], df_roi, '脑区屏蔽', 'NLL_H1_32', 'NLL_H1_18', '被屏蔽脑区数 K (共116)', 'ΔNLL (相对K=0)', '(a) Top-K 脑区屏蔽：概率校准恶化 (HC→HC / MDD→MDD)'),
        (axes[0, 1], df_roi, '脑区屏蔽', 'sample_FC64_PCC', None, '被屏蔽脑区数 K (共116)', '采样 FC64 PCC', '(b) Top-K 脑区屏蔽：长程功能连接保真度衰减'),
        (axes[1, 0], df_edge, '图边屏蔽', 'NLL_H1_32', 'NLL_H1_18', '被屏蔽跨区边比例 (%)', 'ΔNLL (相对K=0)', '(c) Top-K% 图边屏蔽：概率校准恶化 (H=18 与 H=32)'),
        (axes[1, 1], df_edge, '图边屏蔽', 'sample_FC64_PCC', None, '被屏蔽跨区边比例 (%)', '采样 FC64 PCC', '(d) Top-K% 图边屏蔽：长程功能连接保真度衰减'),
    ]

    for ax, df_src, kind_name, m_main, m_sub, xlabel, ylabel, title in panels:
        # 聚合跨4个单元均值（重点标出同队列代表，或4单元等权平均曲线）
        sub = df_src[(df_src['来源权重'] == df_src['目标队列']) & (df_src['指标'] == m_main)]
        agg = sub.groupby(['顺序', '屏蔽量'], as_index=False)[['均值', '相对K0增量均值']].mean()
        for seq_name in agg['顺序'].unique():
            col, ls, mk, lbl = order_styles[seq_name]
            d_seq = agg[agg['顺序'] == seq_name].sort_values('屏蔽量')
            y_val = d_seq['相对K0增量均值'] if m_main.startswith('NLL') else d_seq['均值']
            ax.plot(d_seq['屏蔽量'], y_val, color=col, ls=ls, marker=mk, ms=4.2, lw=1.7, label=f'{lbl} (H=32)')
            if m_sub is not None and seq_name.startswith('MoRF'):
                sub18 = df_src[(df_src['来源权重'] == df_src['目标队列']) & (df_src['指标'] == m_sub)]
                d18 = sub18[sub18['顺序'] == seq_name].groupby('屏蔽量', as_index=False)['相对K0增量均值'].mean().sort_values('屏蔽量')
                ax.plot(d18['屏蔽量'], d18['相对K0增量均值'], color=col, ls='-.', lw=1.2, alpha=0.75, label=f'{lbl} (H=18)')

        # 在左下或右上角标注单调性 rho 与 q 值
        sum_sub = df_sum[(df_sum['类型'] == kind_name) & (df_sum['来源权重'] == df_sum['目标队列']) & (df_sum['指标'] == m_main)]
        txt_lines = []
        for morf_t, grp in sum_sub.groupby('MoRF策略'):
            rho_m = grp['单调性Spearman_rho'].mean()
            q_max = grp['q_vs_Random'].max()
            short_m = morf_t.replace('MoRF_', '')
            txt_lines.append(f'{short_m}: ρ={rho_m:.3f}, q≤{q_max:.1e}')
        loc_x, loc_y, va_align, ha_align = (0.03, 0.95, 'top', 'left') if m_main.startswith('NLL') else (0.03, 0.06, 'bottom', 'left')
        if kind_name == '脑区屏蔽' and not m_main.startswith('NLL'):
            loc_x, loc_y, va_align, ha_align = (0.97, 0.95, 'top', 'right')
        ax.text(loc_x, loc_y, '\n'.join(txt_lines), transform=ax.transAxes, va=va_align, ha=ha_align, fontsize=7.1,
                bbox=dict(fc='white', ec='#cccccc', lw=0.6, alpha=0.92, pad=2.5), zorder=6)
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_title(title, loc='left', fontsize=8.8, fontweight='bold', pad=6)
        ax.grid(color='#eaeaea', lw=0.5)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_linewidth(1.0)
        if kind_name == '脑区屏蔽' and m_main.startswith('NLL'):
            leg_loc = 'lower right'
        elif kind_name == '脑区屏蔽':
            leg_loc = 'lower left'
        elif kind_name == '图边屏蔽' and m_main.startswith('NLL'):
            leg_loc = 'upper left'
            # 将注释框下移到中左空白区，避免和 upper left 图例重叠
        else:
            leg_loc = 'lower left'
        if kind_name == '图边屏蔽' and m_main.startswith('NLL'):
            for txt in ax.texts:
                txt.set_position((0.03, 0.62))
                txt.set_va('center')
        elif kind_name == '图边屏蔽' and not m_main.startswith('NLL'):
            for txt in ax.texts:
                txt.set_position((0.03, 0.30))
                txt.set_va('bottom')
        leg = ax.legend(loc=leg_loc, fontsize=6.8, frameon=True, facecolor='white', framealpha=0.90, edgecolor='#dddddd')
        leg.set_zorder(6)

    return save_both(fig, out_dir, '图2_阶段1_归因忠实度与TopK单调性验收')


# ----------------------------------------------------------------------------
# 图 3：跨站点归因稳健性与合成真值前向验收
# 借鉴图库：bubble-matrix-upper / raincloud-median-badges / oa-tech-pone-0258309-f05
# ----------------------------------------------------------------------------
def plot_fig3_site_and_synthetic(out_dir: Path) -> tuple[Path, Path]:
    tbl = out_dir / '表格'
    df_site = pd.read_csv(tbl / '阶段1_跨站点归因稳健性_分站点.csv')
    df_pw = pd.read_csv(tbl / '阶段1_跨站点两两秩相关矩阵.csv')
    df_syn = pd.read_csv(tbl / '阶段1_合成真值前向验收.csv')

    fig = plt.figure(figsize=(15.4, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.30)

    # --- (a) 上三角跨站点相关性气泡矩阵（借鉴 bubble-matrix-upper） ---
    ax_a = fig.add_subplot(gs[0, 0])
    pw_ig = df_pw[(df_pw['来源权重'] == 'MDD') & (df_pw['目标队列'] == 'MDD') & (df_pw['特征'] == 'IG份额')]
    site_cnt = df_site[(df_site['来源权重'] == 'MDD') & (df_site['目标队列'] == 'MDD') & (df_site['特征'] == 'IG份额')]
    top_sites = site_cnt.sort_values('被试数', ascending=False).head(12)['站点'].tolist()
    n_s = len(top_sites)
    mat = np.eye(n_s)
    for _, r in pw_ig.iterrows():
        if r['站点A'] in top_sites and r['站点B'] in top_sites:
            i, j = top_sites.index(r['站点A']), top_sites.index(r['站点B'])
            mat[i, j] = mat[j, i] = float(r['Spearman_rho'])
    cmap = LinearSegmentedColormap.from_list('bwr_site', ['#2a2ad0', '#9aa0ee', '#f7f4f4', '#f09a8c', '#c8141e'])
    norm = Normalize(vmin=0.0, vmax=1.0)
    iu, ju = np.triu_indices(n_s, 1)
    vals_u = np.clip(mat[iu, ju], 0.0, 1.0)
    sizes = 12 + 165 * norm(vals_u)
    ax_a.scatter(ju, iu, s=sizes, c=vals_u, cmap=cmap, norm=norm, edgecolors='#333333', linewidths=0.35, zorder=3)
    ax_a.set_xlim(-0.6, n_s - 0.4)
    ax_a.set_ylim(n_s - 0.4, -0.6)
    ax_a.set_xticks(range(n_s), top_sites, rotation=45, ha='right', fontsize=7.0)
    ax_a.set_yticks(range(n_s), top_sites, fontsize=7.0)
    ax_a.grid(color='#e6e6e6', lw=0.5)
    ax_a.set_axisbelow(True)
    ax_a.set_title('(a) 跨站点两两秩相关 (Top-12 站点)', loc='left', fontsize=9.2, fontweight='bold', pad=8)
    # 左下角嵌入图例（色条 + 气泡尺寸示例）
    cax = ax_a.inset_axes([0.5, 5.6, 0.52, 4.8], transform=ax_a.transData)
    cb = fig.colorbar(ScalarMappable(norm, cmap), cax=cax, ticks=[])
    cb.outline.set_linewidth(0.6)
    ax_a.text(0.0, 5.0, 'Spearman ρ', fontsize=7.0, fontweight='bold')
    for t in (0.2, 0.5, 0.8, 1.0):
        yy = 10.4 - 4.8 * norm(t)
        ax_a.scatter(2.1, yy, s=12 + 165 * norm(t), c=[cmap(norm(t))], edgecolors='#333333', lw=0.35, zorder=3, clip_on=False)
        ax_a.text(2.8, yy, f'{t:.1f}', va='center', fontsize=6.5)

    # --- (b) 留一站点稳健性雨云图（借鉴 raincloud-median-badges） ---
    ax_b = fig.add_subplot(gs[0, 1])
    rain_specs = [
        ('HC', 'HC', 'IG份额', 'HC→HC\nIG', '#0a6aa8'),
        ('HC', 'MDD', 'IG份额', 'HC→MDD\nIG', '#12a5c8'),
        ('MDD', 'HC', 'IG份额', 'MDD→HC\nIG', '#3dbfe0'),
        ('MDD', 'MDD', 'IG份额', 'MDD→MDD\nIG', '#ea0a6e'),
        ('HC', 'HC', '遮挡份额', 'HC→HC\n遮挡', '#7ed0e4'),
        ('HC', 'MDD', '遮挡份额', 'HC→MDD\n遮挡', '#a9e3f1'),
        ('MDD', 'HC', '遮挡份额', 'MDD→HC\n遮挡', '#f48b8b'),
        ('MDD', 'MDD', '遮挡份额', 'MDD→MDD\n遮挡', '#74b3f0'),
    ]
    rng = np.random.default_rng(2024)
    x_lbls = []
    for idx, (src, tgt, feat, lbl, col) in enumerate(rain_specs):
        sub_s = df_site[
            (df_site['来源权重'] == src) & (df_site['目标队列'] == tgt)
            & (df_site['特征'] == feat) & np.isfinite(df_site['留一站点Spearman_rho'])
        ]
        vals = sub_s['留一站点Spearman_rho'].to_numpy(dtype=float)
        x_lbls.append(lbl)
        if len(vals) < 3:
            continue
        yy = np.linspace(max(-0.2, vals.min() - 0.1), min(1.02, vals.max() + 0.08), 160)
        dens = gaussian_kde(vals)(yy)
        ax_b.fill_betweenx(yy, idx + 0.04, idx + 0.04 + dens / max(dens.max(), 1e-8) * 0.35, color=col, alpha=0.88, lw=0, zorder=2)
        ax_b.scatter(idx - 0.06 - rng.random(len(vals)) * 0.22, vals, s=7, color=col, linewidths=0, zorder=3)
        med = float(np.median(vals))
        ax_b.scatter(idx + 0.04, med, s=165, fc='white', ec='black', lw=0.8, zorder=4)
        ax_b.text(idx + 0.04, med, f'{med:.2f}', ha='center', va='center', fontsize=5.6, color='#d0021b', fontweight='bold', zorder=5)
    ax_b.axhline(0.6, color='#888888', ls=':', lw=0.9, zorder=1)
    ax_b.set_xticks(range(len(rain_specs)), x_lbls, fontsize=6.8)
    ax_b.set_xlim(-0.55, len(rain_specs) - 0.45)
    ax_b.set_ylim(-0.15, 1.05)
    ax_b.set_ylabel('留一站点 Spearman ρ', fontweight='bold')
    ax_b.set_title('(b) 分站点归因秩相关稳健性 (n>=3 站点)', loc='left', fontsize=9.2, fontweight='bold', pad=8)
    ax_b.tick_params(length=0)
    for sp in ax_b.spines.values():
        sp.set_linestyle((0, (4, 3)))
        sp.set_color('#9a9a9a')
        sp.set_linewidth(0.8)

    # --- (c) 合成真值 S1 / S2 / S3 前向验收对照 ---
    ax_c = fig.add_subplot(gs[0, 2])
    syn_pick = [
        ('S1_定向耦合驱动', '真源定位_遮挡AUROC', 'S1 真源定位\nAUROC'),
        ('S1_定向耦合驱动', '真源定位_IG_AUROC', 'S1 IG定位\nAUROC'),
        ('S1_定向耦合驱动', '真源定位_遮挡Precision@6', 'S1 前6源命中率\nPrec@6'),
        ('S2_双频段相位外推', '振荡分支H1_8_Temporal_PCC', 'S2 相位外推\nPCC(H1–8)'),
        ('S2_双频段相位外推', 'Slow5组_Slow5相对功率占比', 'S2 Slow-5\n功率占比'),
        ('S3_低秩空间协方差', '预测空间Cov非对角PCC', 'S3 空间协方差\n非对角PCC'),
        ('S3_低秩空间协方差', '结构化方差占比SVR', 'S3 结构方差占比\nSVR'),
    ]
    yc = np.arange(len(syn_pick))[::-1]
    real_v, ctrl_v, y_names = [], [], []
    for sc, mk, lbl in syn_pick:
        r = df_syn[(df_syn['场景'] == sc) & (df_syn['指标'] == mk)].iloc[0]
        real_v.append(float(r['真实输入值']))
        ctrl_v.append(float(r['负对照值']))
        y_names.append(lbl)
    h = 0.34
    ax_c.barh(yc + h / 2, real_v, height=h, color='#27408b', label='结构真值输入')
    ax_c.barh(yc - h / 2, ctrl_v, height=h, color='#b8cce4', label='随机/置乱负对照')
    for yy, rv in zip(yc, real_v):
        ax_c.text(rv + 0.02, yy + h / 2, f'{rv:.3f}', va='center', fontsize=6.8, color='#27408b', fontweight='bold')
    ax_c.set_yticks(yc, y_names, fontsize=7.2)
    ax_c.set_xlim(0, 1.18)
    ax_c.set_xlabel('验收指标得分', fontweight='bold')
    ax_c.set_title('(c) 已知真值合成序列前向验收', loc='left', fontsize=9.2, fontweight='bold')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.legend(loc='lower right', fontsize=7.2)

    return save_both(fig, out_dir, '图3_阶段1_跨站点归因稳健性与合成真值验收')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ns = ap.parse_args()
    out_dir = ns.out_dir.resolve()
    configure_style()
    plot_fig1_path_and_structure(out_dir)
    plot_fig2_faithfulness_curves(out_dir)
    plot_fig3_site_and_synthetic(out_dir)


if __name__ == '__main__':
    main()
