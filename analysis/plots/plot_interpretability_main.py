# coding=utf-8
"""Generate the four English, Times New Roman bold 14pt PDF main figures.

All panel texts are English.  Every `matplotlib.text.Text` artist is forced to
Times New Roman, bold, fontsize 14 before saving; only PDF deliverables are
written into ``results/V8机制与可解释性分析/图片``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import numpy as np
import pandas as pd

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability_common import NETWORKS, OUT, ROLES
from analysis.perturbation_report import aal_coordinates

FONT = 'Times New Roman'
FONT_SIZE = 14
TABLE = None
IMAGE = None
FONT_FILES = [
    Path.home() / '.fonts/Times_New_Roman.ttf',
    Path.home() / '.fonts/Times_New_Roman_Bold.ttf',
]
DATA_ROOT = None
COLORS = ['#4C78A8', '#F58518', '#54A24B', '#E45756',
          '#B279A2', '#72B7B2', '#EECA3B', '#79706E']
UNITS = [('HC', 'HC'), ('HC', 'MDD'), ('MDD', 'HC'), ('MDD', 'MDD')]
UNIT_LABELS = {u: f'{u[0]}->{u[1]}' for u in UNITS}
NET_ORDER = ('SMN', 'VN', 'DAN', 'SN', 'LN', 'FN', 'DMN')
MARKER_EN = {
    '短程MAE': 'Short-horizon MAE', 'PSD形状偏离': 'PSD shape deviation',
    'NLL': 'NLL', 'FC偏离': 'FC deviation', '局灶方差': 'Focal variance',
    '结构化方差': 'Structured variance', 'SVR': 'SVR',
    '振子主频Hz均值': 'Oscillator mean frequency', '振子阻尼均值': 'Oscillator damping',
    'Slow5占比': 'Slow-5 ratio', 'Slow4占比': 'Slow-4 ratio',
    '相位reliability': 'Phase reliability', 'oscillation_gate': 'Oscillation gate',
    '动态残差绝对z': '|Dynamic residual z|', '协方差有效秩': 'Covariance effective rank',
}
PHASE_EN = {'波峰': 'Peak', '下降沿': 'Descending', '波谷': 'Trough', '上升沿': 'Ascending'}


def setup_style() -> None:
    for path in FONT_FILES:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [FONT],
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
        'legend.title_fontsize': FONT_SIZE,
        'figure.titlesize': FONT_SIZE,
        'axes.linewidth': 1.0,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def _read(name: str) -> pd.DataFrame:
    path = TABLE / name
    if not path.exists():
        raise FileNotFoundError(f'缺少绘图表格：{path}')
    return pd.read_csv(path, encoding='utf-8-sig')


def _finalize(fig, stem: str) -> None:
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT)
        text.set_fontweight('bold')
        text.set_fontsize(FONT_SIZE)
    fig.savefig(IMAGE / f'{stem}.pdf', bbox_inches='tight')
    # Temporary PNG only for local visual appraisal; never placed in 图片.
    fig.savefig(Path('/tmp') / f'{stem}.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def _clean_axes(ax, grid_axis: str = 'both') -> None:
    ax.grid(True, axis=grid_axis, alpha=.25, linewidth=.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)


def _panel_label(ax, letter: str, title: str) -> None:
    ax.set_title(f'({letter}) {title}', loc='left', pad=10)


def _coord_matrix(atlas: pd.DataFrame):
    coords, _ = aal_coordinates(atlas)
    return coords


def plot_figure1() -> None:
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(2, 2, hspace=.34, wspace=.28)
    # (a) horizon x band heatmap
    ax = fig.add_subplot(gs[0, 0])
    d = _read('Q1_时距频带耦合算子.csv')
    bands = ['Slow5', 'Slow4', 'MidHigh']
    mat = np.zeros((3, 32))
    for bi, band in enumerate(bands):
        sub = d[d['频带'] == band]
        for h in range(1, 33):
            vals = sub[sub['时距'] == f'H{h}']['R_inter']
            mat[bi, h - 1] = vals.mean()
    im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=max(.15, mat.max()))
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Slow-5', 'Slow-4', 'Mid/High'])
    ax.set_xticks([0, 7, 15, 23, 31])
    ax.set_xticklabels(['H1', 'H8', 'H16', 'H24', 'H32'])
    ax.set_xlabel('Forecast horizon')
    ax.set_ylabel('Frequency band')
    _panel_label(ax, 'a', 'Horizon-band inter-ROI share R_inter')
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    cb.set_label('R_inter')
    # (b) graph horizon gate + three path shares
    sub = gs[0, 1].subgridspec(2, 1, hspace=.55)
    ax1 = fig.add_subplot(sub[0])
    params = _read('Q1_内部机制参数.csv')
    gate = params[params['参数类型'] == 'graph_horizon_gate'].copy()
    gate['step'] = gate['索引'].str.extract(r'step(\d+)')[0].astype(int)
    gate['h'] = gate['索引'].str.extract(r'H(\d+)')[0].astype(int)
    for wi, w in enumerate(ROLES):
        vals = gate[gate['来源权重'] == w].groupby('h')['数值'].mean()
        ax1.plot(vals.index, vals.values, marker='o', markersize=3,
                 color=COLORS[wi], label=f'{w} weight')
    summary = _read('Q1_内部机制摘要.csv')
    note = '\n'.join(
        f"{r['来源权重']}: beta_sign negative {int(r['encoder_beta_sign_negative_heads'])}"
        f"+{int(r['loop_beta_sign_negative'])}/{int(r['loop_beta_sign_total'])}"
        for _, r in summary.iterrows())
    ax1.text(.98, .06, note, transform=ax1.transAxes, fontsize=FONT_SIZE,
             ha='right', va='bottom')
    ax1.set_xlabel('Forecast horizon')
    ax1.set_ylabel('Graph gate gamma')
    ax1.legend(loc='upper right', frameon=False)
    _clean_axes(ax1)
    _panel_label(ax1, 'b', 'Graph gate and path shares')
    ax2 = fig.add_subplot(sub[1])
    path = _read('Q1_路径份额.csv')
    stages = ['H1-8', 'H9-16', 'H17-32']
    stage_src = ['H1–8', 'H9–16', 'H17–32']
    x = np.arange(3)
    bottom = np.zeros(3)
    for comp, cname in (('CPM份额', 'CPM'), ('基础振荡份额', 'Base oscillation'),
                        ('门控份额', 'Gated oscillation')):
        vals = []
        for st in stage_src:
            vals.append(path[path['阶段'] == st][comp].mean())
        vals = np.asarray(vals)
        ax2.bar(x, vals, bottom=bottom, color=COLORS[['CPM份额', '基础振荡份额', '门控份额'].index(comp)],
                label=cname, width=.55)
        bottom += vals
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages)
    ax2.set_ylabel('Share')
    ax2.set_ylim(0, 1.25)
    ax2.legend(loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, 1.18))
    _clean_axes(ax2)
    # (c) permutation
    ax = fig.add_subplot(gs[1, 0])
    perm = _read('Q1_保空间置换汇总.csv')
    metrics = ['原始采样', '跨时距置换', '实AR1']
    metric_labels = ['Original', 'Time-permuted', 'Real AR(1)']
    x = np.arange(4)
    width = .24
    for mi, (scope, label) in enumerate(zip(metrics, metric_labels)):
        vals = []
        for s, t in UNITS:
            sub = perm[(perm['来源权重'] == s) & (perm['目标队列'] == t)
                       & (perm['口径'] == scope) & (perm['指标'] == 'PSD_PCC_H17_32')]
            vals.append(float(sub['均值'].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + (mi - 1) * width, vals, width, color=COLORS[mi], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([UNIT_LABELS[u] for u in UNITS])
    ax.set_ylabel('PSD PCC (H17-32)')
    ax.set_ylim(0, 0.68)
    ax.legend(loc='upper right', frameon=False)
    _clean_axes(ax)
    _panel_label(ax, 'c', 'Preserved-space temporal permutation')
    inv = perm[perm['口径'] == '保空间破时间置换不变性']['均值']
    if len(inv):
        ax.text(.02, .93, f'Max spatial covariance deviation: {inv.max():.1e}',
                transform=ax.transAxes)
    # (d) DMD alignment
    ax = fig.add_subplot(gs[1, 1])
    dmd = _read('Q1_系综DMD模态逐被试.csv')
    summ = _read('Q1_系综DMD与AR1对齐汇总.csv')
    for ui, (s, t) in enumerate(UNITS):
        sub = dmd[(dmd['来源权重'] == s) & (dmd['目标队列'] == t)]
        ax.scatter(sub['AR1主导模态主频Hz'], sub['系综DMD主频Hz中位数'],
                   s=16, alpha=.45, color=COLORS[ui], label=UNIT_LABELS[(s, t)])
    lim = [0, .16]
    ax.plot(lim, lim, '--', color='black', linewidth=1)
    ax.set_xlim(lim); ax.set_ylim(0, .25)
    ax.set_xlabel('AR(1) dominant mode frequency (Hz)')
    ax.set_ylabel('Ensemble DMD median frequency (Hz)')
    r_text = '\n'.join(
        f"{r['单元']}: r={float(r['与AR1主导模态频率相关r']):.2f}"
        for _, r in summ.iterrows())
    ax.text(.98, .04, r_text, transform=ax.transAxes, ha='right', va='bottom')
    ax.legend(loc='upper right', frameon=False, ncol=2)
    _clean_axes(ax)
    _panel_label(ax, 'd', 'Ensemble DMD vs. AR(1) modal frequency')
    _finalize(fig, '主图1_时空振荡耦合与频带分解')


def plot_figure2() -> None:
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(2, 2, hspace=.36, wspace=.30)
    # (a) three-level fingerprint
    ax = fig.add_subplot(gs[0, 0])
    fp = _read('Q2_三层级个体指纹.csv')
    specs = [
        ('空间耦合指纹', '均值预测FC', 'Mean predicted FC'),
        ('空间耦合指纹', '系综平均FC', 'Ensemble FC'),
        ('空间耦合指纹', '真实历史FC', 'Real history FC'),
        ('协方差子空间指纹', 'L_h投影子空间', 'Covariance subspace'),
        ('时频振子指纹', '复振子逐模态freq+rho', 'Oscillator modes'),
    ]
    x = np.arange(4)
    width = .15
    for si, (level, name, label) in enumerate(specs):
        vals = []
        for s, t in UNITS:
            sub = fp[(fp['来源权重'] == s) & (fp['目标队列'] == t)
                     & (fp['层级'] == level) & (fp['表征'] == name)
                     & (fp['检索口径'] == '前四对后四锚点均值')]
            vals.append(float(sub['I_diff'].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + (si - 2) * width, vals, width, color=COLORS[si], label=label)
    ax.set_xticks(x); ax.set_xticklabels([UNIT_LABELS[u] for u in UNITS])
    ax.set_ylabel('Individual I_diff')
    ax.set_ylim(0, .75)
    ax.legend(loc='upper right', ncol=2, frameon=False)
    _clean_axes(ax)
    _panel_label(ax, 'a', 'Three-level individual fingerprint')
    # (b) population mean replacement collapse
    ax = fig.add_subplot(gs[0, 1])
    cf = _read('Q2_群体均值替换反事实.csv')
    objs = ['替换DeltaA', '替换条件c', '替换L']
    obj_labels = ['Mean DeltaA', 'Mean condition c', 'Mean L_h']
    metrics = ['均值预测FC', '系综平均FC', '预测协方差']
    metric_labels = ['Mean predicted FC', 'Ensemble FC', 'Predicted covariance']
    x = np.arange(3); width = .24
    for mi, (metric, label) in enumerate(zip(metrics, metric_labels)):
        vals = []
        for obj in objs:
            sub = cf[(cf['替换对象'] == obj) & (cf['指纹表征'] == metric)]
            vals.append(float(sub['I_diff塌缩比例'].mean()) if len(sub) else np.nan)
        ax.bar(x + (mi - 1) * width, vals, width, color=COLORS[mi], label=label)
    ax.axhline(0, color='black', linewidth=.8)
    ax.set_xticks(x); ax.set_xticklabels(obj_labels)
    ax.set_ylabel('I_diff collapse ratio')
    ax.set_ylim(-0.03, 1.15)
    ax.legend(loc='upper left', frameon=False)
    _clean_axes(ax)
    _panel_label(ax, 'b', 'Population-mean replacement counterfactual')
    # (c) trait-state and ICC
    ax = fig.add_subplot(gs[1, 0])
    ts = _read('Q2_特质状态方差分解.csv')
    agg = ts.groupby('机制变量').agg(trait=('trait_share', 'mean'), icc=('ICC', 'mean')).sort_values('icc')
    labels = [MARKER_EN.get(k, k) for k in agg.index]
    y = np.arange(len(agg))
    ax.barh(y, agg['trait'], color='#9ECAE1', label='Trait variance share')
    ax.scatter(agg['icc'], y, color='#E45756', zorder=3, label='ICC(2,1)')
    ax.axvline(.5, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Variance share / ICC')
    ax.legend(loc='lower right', frameon=False)
    _clean_axes(ax, 'x')
    _panel_label(ax, 'c', 'Trait-state decomposition and 8-anchor ICC')
    # (d) time-scale hierarchy
    ax = fig.add_subplot(gs[1, 1])
    acw = _read('Q2_个体时间尺度层级.csv')
    for ei, (ext, label) in enumerate((('真实延拓', 'Real 96 TR'),
                                       ('均值延拓', 'Mean extension'),
                                       ('系综延拓', 'S=24 ensemble'))):
        vals = []
        for net in NET_ORDER:
            sub = acw[(acw['延拓口径'] == ext) & (acw['指标'] == 'ACW0')
                      & (acw['网络'] == net)]['均值']
            vals.append(float(sub.mean()))
        ax.plot(range(len(NET_ORDER)), vals, marker='o', color=COLORS[ei], label=label)
    ax.set_xticks(range(len(NET_ORDER))); ax.set_xticklabels(NET_ORDER)
    ax.set_ylabel('ACW-0 (TR)')
    ax.set_xlabel('Functional network')
    ax.legend(loc='upper left', frameon=False)
    _clean_axes(ax)
    _panel_label(ax, 'd', 'Individual time-scale hierarchy')
    _finalize(fig, '主图2_个体指纹与特质状态层级')


def plot_figure3() -> None:
    atlas = load_analysis_atlas(DATA_ROOT / 'AAL116.xlsx')
    coords = _coord_matrix(atlas)
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(2, 2, hspace=.40, wspace=.30)
    # (a) site eta2 vs ROI pathology partial r
    ax = fig.add_subplot(gs[0, 0])
    site = _read('Q3_站点噪声与病理协同分离.csv')
    markers = ['局灶方差', '结构化方差', 'SVR']
    marker_labels = ['Focal variance', 'Structured variance', 'SVR']
    hc_rows = site[site['队列或口径'].str.contains('HC-test', na=False)]
    roi_rows = site[site['队列或口径'] == 'ROI组间偏r绝对值均值']
    eta = [float(hc_rows[f'{m}_站点eta2'].mean()) for m in markers]
    roi_r = [float(roi_rows[f'{m}_abs_r均值'].mean()) for m in markers]
    x = np.arange(3); width = .34
    ax.bar(x - width / 2, eta, width, color=COLORS[0], label='Site eta2 (HC test)')
    ax.bar(x + width / 2, roi_r, width, color=COLORS[2], label='Mean |ROI partial r|')
    ax.set_xticks(x); ax.set_xticklabels(marker_labels)
    ax.set_ylabel('Effect magnitude')
    ax.set_ylim(0, max(eta + roi_r) * 1.3)
    ax.legend(loc='upper right', frameon=False)
    _clean_axes(ax)
    _panel_label(ax, 'a', 'Site noise vs. pathology synergy')
    # (b) SVR map + extreme DMN convergence
    sub = gs[0, 1].subgridspec(1, 2, wspace=.62, width_ratios=[1.20, 1])
    ax_map = fig.add_subplot(sub[0])
    roi_tbl = _read('Q3_ROI_SVR常模偏离.csv')
    rois = atlas['micro命名'].astype(str).to_numpy()
    vals = np.full(len(rois), np.nan)
    if '标记' in roi_tbl.columns:
        sub_roi = roi_tbl[(roi_tbl['标记'].astype(str) == 'SVR')
                          & (roi_tbl['脑区或网络'].astype(str).isin(rois))]
    else:
        sub_roi = roi_tbl[roi_tbl['脑区或网络'].astype(str).isin(rois)]
    if '偏相关r' in sub_roi.columns:
        agg_r = sub_roi.groupby('脑区或网络')['偏相关r'].mean()
        for i, roi in enumerate(rois):
            if roi in agg_r.index:
                vals[i] = float(agg_r[roi])
    sc = ax_map.scatter(coords[:, 0], coords[:, 1], c=vals, cmap='RdBu_r',
                        s=55, edgecolors='black', linewidths=.3)
    ax_map.set_title('(b) SVR deviation map')
    ax_map.set_xlabel('MNI x (mm)'); ax_map.set_ylabel('MNI y (mm)')
    cb = fig.colorbar(sc, ax=ax_map, fraction=.042, pad=.025)
    cb.set_label('Partial r')
    ax_map.grid(False)
    ax_rec = fig.add_subplot(sub[1])
    ext = _read('Q3_极端SVR回路收敛.csv')
    if '特征族' in ext.columns:
        net_ext = ext[(ext['特征族'].astype(str).str.contains('SVR'))
                      & (ext['阈值'] == 1.96)
                      & (ext['方向'].astype(str).str.contains('负偏离'))
                      & (ext['层级'].astype(str).str.contains('回路'))]
        order = [n for n in NETWORKS if n in set(net_ext['脑区或回路'].astype(str))]
        mdd = []
        hc = []
        for net in order:
            row = net_ext[net_ext['脑区或回路'].astype(str) == net].iloc[0]
            mdd.append(float(row['MDD重合率或均值']))
            hc.append(float(row['HC重合率或均值']))
        x = np.arange(len(order)); width = .35
        ax_rec.bar(x - width / 2, mdd, width, color=COLORS[3], label='MDD')
        ax_rec.bar(x + width / 2, hc, width, color=COLORS[0], label='HC')
        ax_rec.set_xticks(x); ax_rec.set_xticklabels(order, rotation=45, ha='right')
        ax_rec.set_ylabel('Extreme neg. SVR rate')
        ax_rec.legend(loc='upper right', frameon=False)
        _clean_axes(ax_rec, 'y')
        ax_rec.set_title('(b2) DMN convergence')
    # (c) oscillator modes and stability spectrum
    sub = gs[1, 0].subgridspec(1, 2, wspace=.42)
    ax_osc = fig.add_subplot(sub[0])
    osc = _read('Q3_振子模态组差与信度.csv')
    osc_f = osc[osc['标记'].astype(str).str.contains('主频')].copy()
    modes = [f'Mode_{i}' for i in range(1, 9)]
    x = np.arange(8); width = .35
    for wi, w in enumerate(('HC', 'MDD')):
        vals = []
        for mode in modes:
            sub_row = osc_f[(osc_f['来源权重'] == w) & (osc_f['脑区或网络'] == mode)]
            vals.append(float(sub_row['偏相关r'].iloc[0]) if len(sub_row) else np.nan)
        ax_osc.bar(x + (wi - .5) * width, vals, width, color=COLORS[wi],
                   label=f'{w} weight')
    ax_osc.axhline(0, color='black', linewidth=.8)
    ax_osc.set_xticks(x); ax_osc.set_xticklabels([str(i) for i in range(1, 9)])
    ax_osc.set_xlabel('Oscillator mode'); ax_osc.set_ylabel('Partial r')
    ax_osc.legend(loc='upper right', frameon=False)
    _clean_axes(ax_osc)
    _panel_label(ax_osc, 'c', 'Oscillator mode and stability spectrum')
    ax_stab = fig.add_subplot(sub[1])
    stab = _read('Q3_短程稳定谱组差.csv')
    metric_names = ['最大实部', '平均对数模长']
    metric_labels = ['Max real part', 'Mean log modulus']
    x = np.arange(2); width = .35
    for wi, w in enumerate(('HC', 'MDD')):
        vals = []
        for metric in metric_names:
            sub_row = stab[(stab['来源权重'] == w) & (stab['标记'] == metric)]
            vals.append(float(sub_row['偏相关r'].iloc[0]) if len(sub_row) else np.nan)
        ax_stab.bar(x + (wi - .5) * width, vals, width, color=COLORS[wi],
                    label=f'{w} weight')
    ax_stab.axhline(0, color='black', linewidth=.8)
    ax_stab.set_xticks(x); ax_stab.set_xticklabels(metric_labels)
    ax_stab.set_ylabel('Partial r')
    ax_stab.legend(loc='upper right', frameon=False)
    _clean_axes(ax_stab)
    ax_stab.set_title('(c2) Stability spectrum')
    # (d) band and ACW network deviations
    ax = fig.add_subplot(gs[1, 1])
    band = _read('Q3_频带网络偏离.csv')
    acw = _read('Q3_ACW时间尺度组间.csv')
    rows = ['Slow5占比', 'Slow4占比', 'ACW0', 'ACW50']
    row_labels = ['Slow-5 ratio', 'Slow-4 ratio', 'ACW-0', 'ACW-50']
    mat = np.full((4, len(NET_ORDER)), np.nan)
    for ri, marker in enumerate(rows):
        src = band if marker.startswith('Slow') else acw
        for ni, net in enumerate(NET_ORDER):
            sub = src[(src['标记'] == marker) & (src['脑区或网络'] == net)]
            r = pd.to_numeric(sub['偏相关r'], errors='coerce')
            mat[ri, ni] = float(r.mean()) if len(r) else np.nan
    vmax = max(.15, np.nanmax(np.abs(mat)))
    im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(4)); ax.set_yticklabels(row_labels)
    ax.set_xticks(range(len(NET_ORDER))); ax.set_xticklabels(NET_ORDER, rotation=35, ha='right')
    ax.set_ylabel('Time-scale marker'); ax.set_xlabel('Functional network')
    ax.text(.50, .80, 'Slow-5/Slow-4: ICC<0.5 (descriptive only)',
            transform=ax.transAxes, ha='center', va='center')
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    cb.set_label('Mean partial r')
    _panel_label(ax, 'd', 'Band and ACW time-scale deviation')
    _finalize(fig, '主图3_常模偏离与时间尺度稳定谱')


def plot_figure4() -> None:
    atlas = load_analysis_atlas(DATA_ROOT / 'AAL116.xlsx')
    coords = _coord_matrix(atlas)
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(2, 2, hspace=.40, wspace=.30)
    # (a) Moran null and ICC
    ax = fig.add_subplot(gs[0, 0])
    org = _read('Q4_空间组织与Moran零模型.csv')
    sub = org[org['检验类型'].astype(str).str.contains('Moran空间自相关')].copy()
    metrics = sub['指标'].unique().tolist()
    x = np.arange(4); width = .34
    for mi, metric in enumerate(metrics):
        obs, lo, hi, pvals = [], [], [], []
        for s, t in UNITS:
            row = sub[(sub['来源权重'] == s) & (sub['目标队列'] == t)
                      & (sub['指标'] == metric)]
            if len(row):
                r0 = row.iloc[0]
                obs.append(float(r0['观察值'])); lo.append(float(r0['零分布2.5%']))
                hi.append(float(r0['零分布97.5%'])); pvals.append(float(r0['p']))
            else:
                obs.append(np.nan); lo.append(np.nan); hi.append(np.nan); pvals.append(np.nan)
        label = 'Receiver' if 'Receiver' in metric else 'Sender'
        ax.bar(x + (mi - .5) * width, obs, width, color=COLORS[mi], label=label)
        ax.scatter(x + (mi - .5) * width, lo, marker='_', s=120, color='black')
        ax.scatter(x + (mi - .5) * width, hi, marker='_', s=120, color='black')
    ax.set_xticks(x); ax.set_xticklabels([UNIT_LABELS[u] for u in UNITS])
    ax.set_ylabel("Moran's I")
    ax.set_ylim(-.05, .26)
    ax.legend(loc='upper right', frameon=False, ncol=2)
    _clean_axes(ax)
    _panel_label(ax, 'a', 'Spatial organization and null test')
    recv = _read('Q4_ROI接收敏感性.csv')
    rois = set(atlas['micro命名'].astype(str))
    recv_roi = recv[(recv['来源权重'].astype(str) == 'HC')
                    & recv['脑区或网络'].astype(str).isin(rois)]
    if len(recv_roi):
        pass_n = int((pd.to_numeric(recv_roi['HC_ICC'], errors='coerce') >= .5).sum())
        ax.text(.02, .06, f'Receiver ICC>=0.5: {pass_n}/{len(recv_roi)} (HC weight)',
                transform=ax.transAxes)
    # (b) Receiver map + phase ordering
    sub = gs[0, 1].subgridspec(1, 2, wspace=.62, width_ratios=[1.20, 1])
    ax_map = fig.add_subplot(sub[0])
    rvals = np.full(len(rois), np.nan)
    recv_roi = recv[(recv['标记'].astype(str) == 'Receiver_绝对接收')
                    & (recv['脑区或网络'].astype(str).isin(rois))].copy()
    recv_roi['均值'] = 0.5 * (pd.to_numeric(recv_roi['HC均值'], errors='coerce')
                              + pd.to_numeric(recv_roi['MDD均值'], errors='coerce'))
    agg = recv_roi.groupby('脑区或网络')['均值'].mean()
    for i, name in enumerate(atlas['micro命名'].astype(str)):
        if name in agg.index:
            rvals[i] = float(agg[name])
    sc = ax_map.scatter(coords[:, 0], coords[:, 1], c=rvals, cmap='viridis',
                        s=55, edgecolors='black', linewidths=.3)
    ax_map.set_title('(b) NPI Receiver map')
    ax_map.set_xlabel('MNI x (mm)'); ax_map.set_ylabel('MNI y (mm)')
    cb = fig.colorbar(sc, ax=ax_map, fraction=.042, pad=.025)
    cb.set_label('Receiver')
    ax_map.grid(False)
    cons = org[org['检验类型'].astype(str).str.contains('跨权重ROI')]
    if len(cons):
        r0 = cons.iloc[0]
        ax_map.text(.02, .02, f'Cross-weight rho={float(r0["观察值"]):.3f}',
                    transform=ax_map.transAxes)
    ax_ph = fig.add_subplot(sub[1])
    phase = _read('Q4_四相位门控.csv')
    nat = phase[phase['检测口径'] == '自然相位'].copy()
    for ui, (s, t) in enumerate(UNITS):
        vals = []
        for ph in ('波峰', '下降沿', '波谷', '上升沿'):
            row = nat[(nat['来源权重'] == s) & (nat['相位'] == ph)]
            if len(row):
                r0 = row.iloc[0]
                col = 'HC均值' if t == 'HC' else 'MDD均值'
                vals.append(float(r0[col]))
            else:
                vals.append(np.nan)
        ax_ph.plot(range(4), vals, marker='o', color=COLORS[ui], label=UNIT_LABELS[(s, t)])
    ax_ph.set_xticks(range(4))
    ax_ph.set_xticklabels(['Peak', 'Descending', 'Trough', 'Ascending'], rotation=25, ha='right')
    ax_ph.set_ylabel('Phase response')
    ax_ph.legend(loc='upper right', frameon=False, ncol=1)
    _clean_axes(ax_ph)
    ax_ph.set_title('(b2) Four-phase ordering')
    # (c) individual response variability
    ax = fig.add_subplot(gs[1, 0])
    dose = _read('Q4_剂量单调与个体变异.csv')
    sub = dose[dose['指标'] == '短程绝对响应'].copy()
    kinds = ['平移', '缩放', 'Slow5缩放', 'Slow4缩放']
    kind_labels = ['Translation', 'Scale', 'Slow-5 scale', 'Slow-4 scale']
    data = []
    for kind in kinds:
        d = sub[sub['扰动类型'] == kind]
        vals = np.asarray(sorted(d['被试间CV'].dropna().values, key=lambda x: 0))
        data.append(d['被试间CV'].dropna().values)
    bp = ax.boxplot(data, patch_artist=True, widths=.55)
    for patch, color in zip(bp['boxes'], COLORS[:4]):
        patch.set_facecolor(color); patch.set_alpha(.55)
    for median in bp['medians']:
        median.set_color('black'); median.set_linewidth(1.5)
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(kind_labels, rotation=20, ha='right')
    ax.set_ylabel('Between-subject CV')
    _clean_axes(ax, 'y')
    _panel_label(ax, 'c', 'Individual response variability')
    # (d) normative-shift projection and target heterogeneity
    sub = gs[1, 1].subgridspec(1, 2, wspace=.40)
    ax_proj = fig.add_subplot(sub[0])
    proj = _read('Q4_常模流形扰动投影.csv')
    roi_proj = proj[proj['目标类型'] == 'ROI'].copy()
    data = []
    for s, t in UNITS:
        d = roi_proj[(roi_proj['来源权重'] == s) & (roi_proj['目标队列'] == t)]
        data.append(d['平均ΔD'].dropna().values if len(d) else np.array([np.nan]))
    bp = ax_proj.boxplot(data, patch_artist=True, widths=.55)
    for patch, ui in zip(bp['boxes'], range(4)):
        patch.set_facecolor(COLORS[ui]); patch.set_alpha(.55)
    for median in bp['medians']:
        median.set_color('black'); median.set_linewidth(1.5)
    ax_proj.axhline(0, color='black', linestyle='--', linewidth=1)
    ax_proj.set_xticks(range(1, 5)); ax_proj.set_xticklabels([UNIT_LABELS[u] for u in UNITS],
                                                             rotation=40, ha='right')
    ax_proj.set_ylabel('Mean Delta D across ROI targets')
    _clean_axes(ax_proj, 'y')
    _panel_label(ax_proj, 'd', 'Normative-shift projection')
    ax_best = fig.add_subplot(sub[1])
    best = _read('Q4_个体最优靶区异质性.csv')
    summ = _read('Q4_常模流形扰动汇总.csv')
    x = np.arange(4)
    for ui, (s, t) in enumerate(UNITS):
        d = best[(best['来源权重'] == s) & (best['目标队列'] == t)]
        vals = pd.to_numeric(d['最优平均ΔD'], errors='coerce').dropna().values
        ax_best.scatter(np.full(len(vals), ui) + np.linspace(-.12, .12, len(vals)),
                        vals, color=COLORS[ui], s=45, zorder=3)
    ax_best.axhline(0, color='black', linestyle='--', linewidth=1)
    ax_best.set_xticks(x); ax_best.set_xticklabels([UNIT_LABELS[u] for u in UNITS],
                                                   rotation=40, ha='right')
    ax_best.set_ylabel('Best subject mean Delta D')
    _clean_axes(ax_best, 'y')
    ax_best.set_title('(d2) Optimal ROI heterogeneity')
    _finalize(fig, '主图4_扰动组织性与常模流形投影')


def main() -> None:
    global TABLE, IMAGE, DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--data_root', type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    DATA_ROOT = args.data_root.resolve()
    TABLE = out / '表格'
    IMAGE = out / '图片'
    IMAGE.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_figure1()
    plot_figure2()
    plot_figure3()
    plot_figure4()
    print('[plots 1217] four PDF figures complete', flush=True)


if __name__ == '__main__':
    main()
