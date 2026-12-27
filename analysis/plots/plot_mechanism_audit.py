"""Real-result publication panels for the frozen probabilistic mechanism audit.
Gallery references: model-results-panel (layout and palette), oa-geo-bg-21-811-2024-f02
(diverging spatial maps), oa-geo-esd-17-1365-2026-f05 (response curves), and
stacked-bars-two-part-rank (horizontal comparison).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import nibabel as nib

from analysis.aal_atlas import load_analysis_atlas
from analysis.mechanism_audit import OUT
from analysis.perturbation_report import aal_coordinates
from analysis.plots.plot_mechanism_credibility import configure_style

BLUE, RED, PURPLE, GRAY = '#27348b', '#b5121b', '#7b5fb8', '#717682'
DIV = LinearSegmentedColormap.from_list(
    'audit_div', [BLUE, '#9ca5d7', '#f7f7f7', '#e8a099', RED]
)
SEQ = LinearSegmentedColormap.from_list('audit_seq', ['#f5f5fb', '#a7b0df', BLUE])
NATIVE = [('HC', 'HC'), ('MDD', 'MDD')]
CELLS = [('HC', 'HC'), ('HC', 'MDD'), ('MDD', 'HC'), ('MDD', 'MDD')]
COLORS = {'HC': BLUE, 'MDD': RED}


def read(out, name):
    return pd.read_csv(out / '表格' / f'{name}.csv')


FONT_SIZE = 14


def apply_english_style():
    plt.rcParams.update(
        {
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'Liberation Serif', 'Nimbus Roman', 'DejaVu Serif'],
            'mathtext.fontset': 'stix',
            'font.weight': 'bold',
            'axes.labelweight': 'bold',
            'axes.titleweight': 'bold',
            'font.size': FONT_SIZE,
            'axes.labelsize': FONT_SIZE,
            'axes.titlesize': FONT_SIZE,
            'xtick.labelsize': FONT_SIZE,
            'ytick.labelsize': FONT_SIZE,
            'legend.fontsize': FONT_SIZE,
        }
    )


def bold_all_text(fig):
    for text in fig.findobj(Text):
        text.set_fontweight('bold')
        text.set_fontsize(FONT_SIZE)


def title(ax, text):
    ax.set_title(text, loc='left', fontweight='bold', fontsize=FONT_SIZE, pad=5)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#d9dbe0', lw=0.45, alpha=0.6)
    ax.set_axisbelow(True)


def save(fig, out, stem, preview):
    bold_all_text(fig)
    directory = out / '图片'
    directory.mkdir(exist_ok=True, parents=True)
    fig.savefig(directory / f'{stem}.pdf', bbox_inches='tight')
    if preview is not None:
        preview.mkdir(exist_ok=True, parents=True)
        fig.savefig(preview / f'{stem}.png', dpi=135, bbox_inches='tight')
    plt.close(fig)


def plot_m1(out, preview):
    structure = read(out, 'M1_结构路径消融')
    prob = read(out, 'M1_概率路径消融')
    wave = read(out, 'M1_频带消融')
    param = read(out, 'M1_内部结构参数')
    fusion = read(out, 'M1_逐时距路径融合')
    audit = read(out, 'M1_M2_冻结推理与时距置换')
    fig = plt.figure(figsize=(18, 11.5), layout='constrained')
    gs = fig.add_gridspec(3, 4, height_ratios=[1.18, 1, 0.92])
    names = [
        'Signed bias',
        'All graph priors',
        'Cross-ROI interaction',
        'Phase evolution',
        'Multi-scale conv',
        'Low-rank covariance',
        'Complex oscillator',
        'All AR(1)',
        'Slow-5',
        'Slow-4',
    ]
    structural = ['关闭有符号图偏置', '关闭全部图先验', '切断跨区交互_仅自注意力', '关闭多尺度相位演化', '关闭多尺度卷积状态']
    probabilistic = ['仅对角_L置零', '关闭复振子_omega置零', '关闭AR1_rho置零']
    for j, (sm, pm, wm, lab) in enumerate(
        [
            ('NLL_H1_32', 'ΔNLL', 'NLL', 'Δ NLL'),
            ('sample_PSD_PCC_H17_32', 'Δ采样_H17_32_PSD形状PCC', 'PSD', 'Δ Sampling PSD PCC'),
        ]
    ):
        ax = fig.add_subplot(gs[:2, j])
        y = np.arange(len(names))
        for k, (s, t) in enumerate(CELLS):
            st = structure[
                (structure['来源权重'] == s)
                & (structure['目标队列'] == t)
                & (structure['指标'] == sm)
            ].set_index('结构配置')
            pr = prob[(prob['来源权重'] == s) & (prob['目标队列'] == t)].set_index('路径口径')
            wa = wave[(wave['权重'] == s) & (wave['队列'] == t)].set_index('指标')
            vals = (
                list(st.loc[structural, '相对完整模型Δ均值'])
                + list(pr.loc[probabilistic, pm])
                + list(wa.loc[[f'Slow5_{wm}', f'Slow4_{wm}'], '均值'])
            )
            ax.scatter(
                vals,
                y + (k - 1.5) * 0.15,
                s=24,
                marker='o' if t == 'HC' else 'D',
                facecolors=COLORS[s] if s == t else 'white',
                edgecolors=COLORS[s],
                linewidth=0.9,
                label=f'{s}→{t}',
            )
        ax.axvline(0, c=GRAY, lw=0.8, ls='--')
        ax.set_yticks(y, names if j == 0 else [''] * len(names))
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.grid(axis='y', lw=0.5, color='#ececf0')
        ax.set_axisbelow(True)
        title(ax, '(a) Frozen-path ablation' if j == 0 else '(a) Spectral change')
        if j == 0:
            ax.legend(loc='lower right', fontsize=FONT_SIZE)
    ax = fig.add_subplot(gs[0, 2])
    for s in ('HC', 'MDD'):
        d = param[(param['权重'] == s) & (param['参数'] == 'graph_horizon_gate')].copy()
        d[['step', 'h']] = d['索引'].str.split('-', expand=True).astype(int)
        for step, g in d.groupby('step'):
            ax.plot(
                g['h'],
                g['值'],
                color=COLORS[s],
                ls=['-', '--', ':'][step - 1],
                lw=1.4,
                label=f'{s} · {step}',
            )
    ax.set(xlabel='Future horizon (TR)', ylabel='Graph gate γ')
    ax.legend(fontsize=FONT_SIZE, ncol=2)
    clean(ax)
    title(ax, '(b) Loop Core graph gate')
    ax = fig.add_subplot(gs[0, 3])
    for s, t in NATIVE:
        d = fusion[(fusion['来源权重'] == s) & (fusion['目标队列'] == t)]
        h = d['时距'].str[1:].astype(int)
        for col, ls in [('CPM份额', '-'), ('基础振荡份额', '--'), ('门控份额', ':')]:
            ax.plot(h, d[col], color=COLORS[s], ls=ls, lw=1.4)
    ax.plot(h, d['alpha'], color=GRAY, lw=1.1, ls='-.')
    ax.legend(
        handles=[
            Line2D([0], [0], color=GRAY, ls=ls, label=l)
            for l, ls in [
                ('CPM', '-'),
                ('Oscillation', '--'),
                ('Correction', ':'),
                ('α', '-.'),
            ]
        ],
        fontsize=FONT_SIZE,
        ncol=2,
    )
    ax.set(xlabel='Future horizon (TR)', ylabel='Path share')
    clean(ax)
    title(ax, '(b) Mean-path fusion')
    ax = fig.add_subplot(gs[1, 2:])
    for s, row in [('Initial', 0), ('HC', 1), ('MDD', 2)]:
        field = 'wavelet_init_freq_Hz' if s == 'Initial' else 'wavelet_freq_Hz'
        d = param[
            (param['权重'] == ('HC' if s == 'Initial' else s)) & (param['参数'] == field)
        ]
        ax.scatter(
            d['值'],
            np.full(len(d), row),
            color=COLORS.get(s, GRAY),
            s=26,
            marker='|' if s == 'Initial' else 'o',
        )
    ax.axvspan(0.01, 0.027, color='#dbe5f6', alpha=0.65)
    ax.axvspan(0.027, 0.073, color='#f2e0dc', alpha=0.6)
    ax.set(xlim=(0.008, 0.15), ylim=(-0.5, 2.5), xlabel='Wavelet physical frequency (Hz)')
    ax.set_yticks([0, 1, 2], ['Initial', 'HC', 'MDD'])
    ax.text(0.018, 2.4, 'Slow-5', ha='center', va='top', fontsize=FONT_SIZE)
    ax.text(0.05, 2.4, 'Slow-4', ha='center', va='top', fontsize=FONT_SIZE)
    clean(ax)
    title(ax, '(b) Learned frequency basis')
    views = ['原始采样', '跨时距置换', '实AR1']
    temporal_gs = gs[2, :].subgridspec(1, 5)
    for j, (metric, lab) in enumerate(
        [
            ('VS_temporal', 'Temporal VS ↓'),
            ('残差ACF1', 'Residual lag-1'),
            ('PSD_PCC_H17_32', 'H17–32 PSD PCC ↑'),
            ('dFC_PCC', 'Future-only dFC PCC ↑'),
            ('经验覆盖率90', '90% empirical coverage'),
        ]
    ):
        ax = fig.add_subplot(temporal_gs[0, j])
        for i, (s, t) in enumerate(NATIVE):
            g = (
                audit[
                    (audit['权重'] == s)
                    & (audit['队列'] == t)
                    & (audit['指标'] == metric)
                    & audit['口径'].isin(views)
                ]
                .set_index('口径')
                .loc[views]
            )
            v = g['均值'].to_numpy()
            ax.errorbar(
                np.arange(3) + (i - 0.5) * 0.20,
                v,
                yerr=[v - g['下限'], g['上限'] - v],
                marker='o',
                ls='-',
                color=COLORS[s],
                lw=1.3,
                capsize=2,
                label=s,
            )
        ax.set_xticks(range(3), ['Original', 'Permuted', 'Real AR(1)'])
        ax.set_ylabel(lab)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        clean(ax)
        title(ax, '(c) Horizon permutation' if j == 0 else lab)
        if j == 4:
            ax.legend(fontsize=FONT_SIZE)
    fig.suptitle('NeuroTwin internal mechanism and spatiotemporal decoupling', fontweight='bold', fontsize=FONT_SIZE)
    save(fig, out, '主图1_内部机制与时空解耦', preview)


def plot_m2(out, preview):
    weight = read(out, 'M2_模块权重偏移')
    cka = read(out, 'M2_逐层表征相似性')
    audit = read(out, 'M1_M2_冻结推理与时距置换')
    probe = read(out, 'M2_跨站点冻结线性探针')
    osc = read(out, 'M2_个体振子组差')
    fp = read(out, 'M2_个体动态指纹')
    fig = plt.figure(figsize=(18, 11), layout='constrained')
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1.05])
    ax = fig.add_subplot(gs[0, 0])
    modules = [
        'sc_prior',
        'blocks.0',
        'blocks.1',
        'blocks.2',
        'blocks.3',
        'cpm_head.loop_core',
        'phase_forecast',
        'cpm_head.film',
        'cov_head.factor_proj',
        'cov_head.diag_proj',
        'cov_head.temporal_cond_net',
    ]
    w = weight.set_index('模块').loc[modules]
    v = w['相对偏移'] * 100
    ax.barh(
        np.arange(len(w)),
        v,
        color=[GRAY if x < 0.001 else PURPLE for x in v],
        height=0.58,
    )
    ax.set_xscale('log')
    ax.set_yticks(
        range(len(w)),
        [
            'Graph prior',
            'Block 1',
            'Block 2',
            'Block 3',
            'Block 4',
            'Loop Core',
            'Wavelet',
            'FiLM',
            'L projection',
            'σ projection',
            'Temporal cond',
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel('Relative weight shift (%) · log')
    ax.spines[['top', 'right']].set_visible(False)
    title(ax, '(a) Fine-tuned parameter shift')
    ax = fig.add_subplot(gs[0, 1])
    layers = ['Block 1', 'Block 2', 'Block 3', 'Block 4', 'Future', 'Cov head']
    for t in ('HC', 'MDD'):
        d = cka[(cka['比较'] == '跨权重同被试') & (cka['队列'] == t)].set_index('层').loc[layers]
        ax.plot(
            range(len(layers)),
            d['Linear_CKA'],
            marker='o',
            color=COLORS[t],
            lw=1.8,
            label=f'{t}-test',
        )
    ax.set_xticks(range(len(layers)), ['B1', 'B2', 'B3', 'B4', 'Future', 'Cov'])
    ax.set(ylim=(0.96, 1.002), ylabel='Linear CKA')
    ax.legend()
    clean(ax)
    title(ax, '(a) Layer-wise CKA similarity')
    ax = fig.add_subplot(gs[0, 2])
    metrics = ['MAE', 'NLL', 'SVR', '低秩有效秩', '振子主频Hz']
    views = ['仅共享人口学', '屏蔽评分', '完整条件_描述性']
    records, row_labels = [], []
    for s, t in CELLS:
        for view in views if s == t == 'MDD' else views[:1]:
            g = audit[
                (audit['权重'] == s) & (audit['队列'] == t) & (audit['口径'] == view)
            ].set_index('指标')
            records.append([g.loc[m, '均值'] for m in metrics])
            row_labels.append(
                f'{s}→{t}'
                + (
                    '·No scales'
                    if view == views[1]
                    else '·Full'
                    if view == views[2]
                    else '·Demo'
                )
            )
    x = np.array(records)
    z = (x - x.min(0)) / np.maximum(x.max(0) - x.min(0), 1e-10)
    ax.imshow(z, cmap=SEQ, aspect='auto', vmin=0, vmax=1)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            ax.text(
                j,
                i,
                f'{x[i,j]:.3f}',
                ha='center',
                va='center',
                fontsize=FONT_SIZE,
                color='white' if z[i, j] > 0.65 else '#172033',
            )
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=FONT_SIZE)
    ax.set_xticks(
        range(len(metrics)),
        ['MAE', 'NLL', 'SVR', 'Rank', 'f (Hz)'],
        rotation=25,
        ha='right',
    )
    ax.tick_params(length=0)
    title(ax, '(b) Weight × condition evaluation')
    ax = fig.add_subplot(gs[1, 0])
    d = osc[osc['标记'].str.contains('主频|频率|freq', regex=True)]
    for s in ('HC', 'MDD'):
        g = d[d['来源权重队列'] == s].sort_values('脑区或网络')
        v = (g['MDD均值'] - g['HC均值']) * 1000
        x = np.arange(len(g)) + (-0.16 if s == 'HC' else 0.16)
        ax.bar(x, v, width=0.29, color=COLORS[s], label=s)
        for xx, vv, q in zip(x, v, g['q']):
            if q < 0.05:
                ax.text(
                    xx,
                    vv + (0.08 if vv >= 0 else -0.08),
                    '*',
                    ha='center',
                    va='bottom' if vv >= 0 else 'top',
                )
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(range(8), [str(i) for i in range(1, 9)])
    ax.set(xlabel='Complex oscillator mode', ylabel='MDD–HC (mHz)')
    ax.legend(title='Weight')
    clean(ax)
    title(ax, '(c) Oscillator frequency difference')
    ax = fig.add_subplot(gs[1, 1])
    modes = ['FC', '隐藏表征', '概率动力学', 'FC加概率']
    p = probe[probe['折'].astype(str) == 'OOF']
    x = np.arange(len(modes))
    for k, s in enumerate(('HC', 'MDD')):
        d = p[p['权重'] == s].set_index('表征').loc[modes]
        ax.bar(x + (k - 0.5) * 0.32, d['AUC'], 0.29, color=COLORS[s], label=s)
        for xx, v in zip(x + (k - 0.5) * 0.32, d['AUC']):
            ax.text(xx, v + 0.012, f'{v:.2f}', ha='center', fontsize=FONT_SIZE)
    ax.axhline(0.5, c=GRAY, ls='--', lw=0.8)
    ax.set_xticks(x, ['Static FC', 'Hidden', 'Dynamics', 'FC+Dyn'], rotation=20, ha='right')
    ax.set(ylim=(0, 1), ylabel='Held-out-site OOF AUC')
    ax.legend()
    clean(ax)
    title(ax, '(c) Cross-site frozen linear probe')
    ax = fig.add_subplot(gs[1, 2])
    representations = ['真实历史FC', '均值预测FC', '系综平均FC']
    x = np.arange(len(representations))
    for i, (s, t) in enumerate(NATIVE):
        d = (
            fp[(fp['来源权重队列'] == s) & (fp['目标队列'] == t) & (fp['检索口径'] == '前四对后四锚点均值')]
            .set_index('表征')
            .loc[representations]
        )
        ax.bar(x + (i - 0.5) * 0.32, d['I_diff'], 0.29, color=COLORS[s], label=t)
    ax.set_xticks(x, ['True history', 'Mean FC', 'Ensemble FC'])
    ax.set_ylabel('I_diff')
    ax.legend()
    clean(ax)
    title(ax, '(c) Individual dynamic fingerprint')
    fig.suptitle('HC→MDD transfer mechanism and frozen representations', fontweight='bold', fontsize=FONT_SIZE)
    save(fig, out, '主图2_迁移机制与表征差异', preview)


def brain_projection(
    ax, coords, mask_grid, extent, values, cmap, norm, selected=None, edges=None
):
    ax.contour(
        mask_grid.T,
        levels=[0.5],
        extent=extent,
        colors=['#c3c7cf'],
        linewidths=0.75,
        origin='lower',
    )
    ax.axvline(0, c='#d4d6dc', ls='--', lw=0.6, zorder=0)
    if edges:
        for i, j, c in edges:
            ax.plot(
                coords[[i, j], 0],
                coords[[i, j], 1],
                color=c,
                lw=0.75,
                alpha=0.48,
                zorder=1,
            )
    valid = (
        np.isfinite(values)
        if selected is None
        else np.isfinite(values) & np.asarray(selected)
    )
    ax.scatter(
        coords[~valid, 0],
        coords[~valid, 1],
        s=10,
        c='#d8dbe2',
        edgecolors='none',
        zorder=2,
    )
    dots = ax.scatter(
        coords[valid, 0],
        coords[valid, 1],
        s=25,
        c=np.asarray(values)[valid],
        cmap=cmap,
        norm=norm,
        edgecolors='white',
        linewidths=0.35,
        zorder=3,
    )
    ax.set_aspect('equal')
    ax.set(xlim=(-78, 78), ylim=(-108, 80))
    ax.axis('off')
    ax.text(-68, 67, 'L', c=GRAY, fontsize=FONT_SIZE)
    ax.text(60, 67, 'R', c=GRAY, fontsize=FONT_SIZE)
    return dots


def plot_i(out, data_root, preview):
    atlas = load_analysis_atlas(data_root / 'AAL116.xlsx')
    rois = atlas['micro命名'].to_numpy(str)
    coords, atlas_path = aal_coordinates(atlas)
    image = nib.as_closest_canonical(nib.load(atlas_path))
    proj = (np.asarray(image.dataobj) > 0).any(2)
    lo = nib.affines.apply_affine(image.affine, [0, 0, 0])
    hi = nib.affines.apply_affine(image.affine, np.asarray(image.shape[:3]) - 1)
    extent = [lo[0], hi[0], lo[1], hi[1]]
    attr = read(out, 'I1_组级脑区归因')
    edge = read(out, 'I1_组级正负功能边')
    normative = read(out, 'I1_概率常模脑区网络')
    recv = read(out, 'I1_接收敏感性')
    phase = read(out, 'I1_自然四相位门控')
    conv = read(out, 'I1_极端SVR回路收敛')
    condition = read(out, 'I2_条件置换与逐字段屏蔽')
    responses = read(out, 'I2_人口学反事实响应')
    sens = read(out, 'I2_人口学敏感脑区')
    directions = read(out, 'I2_人口学方向一致性')
    faith = read(out, 'I1_图边屏蔽曲线')
    fig = plt.figure(figsize=(20, 17), layout='constrained')
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 0.75])
    ax = fig.add_subplot(gs[0, 0])
    d = faith[
        (faith['来源权重'] == 'HC') & (faith['目标队列'] == 'HC') & (faith['指标'] == 'NLL_H1_32')
    ]
    for mode, c, ls, label in [
        ('MoRF_边权', RED, '-', 'Top edges'),
        ('Random_边', GRAY, '--', 'Random'),
        ('LeRF_边权', BLUE, ':', 'Low edges'),
    ]:
        g = d[d['顺序'] == mode]
        ax.plot(g['屏蔽量'], g['相对K0增量均值'], marker='o', color=c, ls=ls, label=label)
    ax.set(xlabel='Masked edges (%)', ylabel='Δ NLL')
    ax.legend(fontsize=FONT_SIZE)
    clean(ax)
    title(ax, '(a) Top-K faithfulness')
    attr_vals = [
        attr[attr['权重→目标'] == f'HC→{t}'].sort_values('ROI序号')['IG份额'].values * 100
        for t in ('HC', 'MDD')
    ]
    nor = Normalize(0, max(v.max() for v in attr_vals))
    lookup = {r: i for i, r in enumerate(rois)}
    for k, t in enumerate(('HC', 'MDD')):
        ax = fig.add_subplot(gs[0, k + 1])
        e = edge[(edge['权重'] == 'HC') & (edge['队列'] == t) & (edge['排序'] <= 8)]
        ls = [
            (lookup[r.ROI1], lookup[r.ROI2], RED if r.符号 == '正' else BLUE)
            for r in e.itertuples()
        ]
        m = brain_projection(ax, coords, proj, extent, attr_vals[k], SEQ, nor, edges=ls)
        title(ax, f'(a) {t} group IG / signed FC')
        fig.colorbar(m, ax=ax, shrink=0.62, label='IG share (%)')
    ax = fig.add_subplot(gs[0, 3])
    d = conv[
        (conv['方向'] == '负偏离') & (conv['脑区或回路'] == 'DMN') & np.isclose(conv['阈值'], 1.96)
    ].iloc[0]
    v = np.asarray([d['HC重合率或均值'], d['MDD重合率或均值']]) * 100
    ax.bar([0, 1], v, color=[BLUE, RED], width=0.55)
    ax.set_xticks([0, 1], ['HC', 'MDD'])
    ax.set(ylabel='Extreme negative deviation overlap (%)', ylim=(0, max(v) * 1.36))
    ax.text(0.5, max(v) * 1.12, f'q = {d["q"]:.3f}', ha='center')
    clean(ax)
    title(ax, '(b) DMN circuit convergence')
    for j, (name, frame, label) in enumerate(
        [('SVR', normative, 'SVR normative deviation'), ('Receiver_绝对接收', recv, 'Perturbation receiver sensitivity')]
    ):
        for k, s in enumerate(('HC', 'MDD')):
            ax = fig.add_subplot(gs[1, j * 2 + k])
            d = (
                frame[(frame['来源权重'] == s) & (frame['标记'] == name)]
                .set_index('脑区或网络')
                .reindex(rois)
            )
            v = d['Cohens_d'].to_numpy(float)
            passed = d['状态'].eq('验证性').values
            scale = max(0.05, np.nanmax(np.abs(frame[frame['标记'] == name]['Cohens_d'])))
            m = brain_projection(
                ax,
                coords,
                proj,
                extent,
                v,
                DIV,
                TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale),
                selected=passed,
            )
            title(ax, f'(b) {s} weights · {label}')
            fig.colorbar(m, ax=ax, shrink=0.62, label="Cohen's d")
    ax = fig.add_subplot(gs[2, 0])
    order = ['波谷', '波峰', '上升沿', '下降沿']
    for s, t in CELLS:
        d = (
            phase[(phase['来源权重'] == s) & (phase['目标队列'] == t)]
            .set_index('相位象限')
            .loc[order]
        )
        ax.plot(
            range(4),
            d['响应均值'],
            marker='o',
            color=COLORS[s],
            ls='-' if t == 'HC' else '--',
            label=f'{s}→{t}',
        )
    ax.set_xticks(range(4), ['Trough', 'Peak', 'Rising', 'Falling'], rotation=20, ha='right')
    ax.set_ylabel('Response strength')
    ax.legend(fontsize=FONT_SIZE)
    clean(ax)
    title(ax, '(b) Natural phase gating')
    fields = [
        'Sex',
        'Age',
        'education',
        'episode',
        'illness',
        'medication',
        'HAMD',
        'HAMA',
    ]
    d = condition[condition['实验类型'] == '单通道屏蔽']
    for j, (name, label, factor) in enumerate(
        [
            ('dmu_rel', 'Δμ / signal scale (%)', 100),
            ('dL_rel', 'ΔL / ||L|| (%)', 100),
            ('d_freq_z_hz', '|Δf| (mHz)', 1000),
        ]
    ):
        ax = fig.add_subplot(gs[2, j + 1])
        y = np.arange(len(fields))
        for k, s in enumerate(('HC', 'MDD')):
            g = d[(d['队列'] == s) & (d['指标'] == name)].set_index('通道').reindex(fields)
            ax.barh(
                y + (k - 0.5) * 0.3,
                g['均值'] * factor,
                height=0.28,
                color=COLORS[s],
                label=s,
            )
        ax.set_yticks(y, fields if j == 0 else [''] * len(y))
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        title(ax, '(c) Per-field masking' if j == 0 else label)
        if j == 2:
            ax.legend(fontsize=FONT_SIZE, loc='lower right')
    for j, field in enumerate(['Age', 'Sex', 'education']):
        ax = fig.add_subplot(gs[3, j])
        d = responses[
            (responses['字段'] == field)
            & (responses['指标'] == 'SVR')
            & (responses['网络'] == '全脑')
            & (responses['干预值'].astype(str) != 'observed_flip')
        ].copy()
        d['干预值'] = pd.to_numeric(d['干预值'])
        for s, t in CELLS:
            g = d[(d['权重'] == s) & (d['队列'] == t)].sort_values('干预值')
            v, x = g['变化'].to_numpy() * 100, g['干预值'].to_numpy()
            ax.plot(
                x,
                v,
                color=COLORS[s],
                ls='-' if t == 'HC' else '--',
                marker='o',
                ms=3,
                label=f'{s}→{t}',
            )
            ax.fill_between(
                x,
                g['下限'].to_numpy() * 100,
                g['上限'].to_numpy() * 100,
                color=COLORS[s],
                alpha=0.10,
            )
        ax.axhline(0, c=GRAY, lw=0.7, ls=':')
        ax.set_xlabel({'Age': 'Age (years)', 'Sex': 'Sex training code', 'education': 'Education (years)'}[field])
        ax.set_ylabel('ΔSVR (pp)')
        if field == 'Sex':
            ax.set_xticks([1, 2])
        clean(ax)
        title(ax, f'(d) {field} counterfactual')
        if j == 0:
            ax.legend(fontsize=FONT_SIZE)
    ax = fig.add_subplot(gs[3, 3])
    d = (
        sens[
            (sens['权重'] == 'MDD')
            & (sens['队列'] == 'MDD')
            & (sens['字段'] == 'Age')
            & (sens['指标'] == 'SVR')
        ]
        .set_index('位置')
        .reindex(rois)
    )
    v = d['端点变化'].to_numpy() * 100
    scale = max(np.nanmax(np.abs(v)), 1e-8)
    m = brain_projection(
        ax,
        coords,
        proj,
        extent,
        v,
        DIV,
        TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale),
    )
    fig.colorbar(m, ax=ax, shrink=0.62, label='ΔSVR (pp)')
    title(ax, '(d) Age-sensitive ROIs')
    for j, metric in enumerate(['SVR', '预测方差']):
        ax = fig.add_subplot(gs[4, j * 2 : (j + 1) * 2])
        d = directions[
            (directions['权重'] == 'MDD')
            & (directions['队列'] == 'MDD')
            & (directions['指标'] == metric)
            & (directions['网络'] != '全脑')
        ]
        data = d.pivot(index='字段', columns='网络', values='端点变化').reindex(
            ['Age', 'Sex', 'education']
        )
        val = data.to_numpy() * (100 if metric == 'SVR' else 1)
        scale = max(np.nanmax(np.abs(val)), 1e-8)
        m = ax.imshow(val, cmap=DIV, vmin=-scale, vmax=scale, aspect='auto')
        for r in range(val.shape[0]):
            for c in range(val.shape[1]):
                ax.text(
                    c,
                    r,
                    f'{val[r,c]:.2g}',
                    ha='center',
                    va='center',
                    fontsize=FONT_SIZE,
                    color='white' if abs(val[r, c]) > 0.68 * scale else '#172033',
                )
        ax.set_xticks(range(data.shape[1]), data.columns)
        ax.set_yticks(range(data.shape[0]), data.index)
        ax.tick_params(length=0)
        fig.colorbar(
            m,
            ax=ax,
            shrink=0.65,
            label='ΔSVR (pp)' if metric == 'SVR' else 'Δ network variance sum',
        )
        title(ax, f'(d) MDD weights→MDD · {"SVR" if metric == "SVR" else "Pred. variance"}')
    fig.suptitle(
        'Disease brain attribution, perturbation sensitivity, and demographic counterfactuals',
        fontweight='bold',
        fontsize=FONT_SIZE,
    )
    fig.text(
        0.5,
        -0.009,
        'Axial projection of ROI centroids · IG overlaid with positive (red) / negative (blue) historical FC edges · Grey dots mark ROIs not passing validation',
        ha='center',
        fontsize=FONT_SIZE,
        color=GRAY,
    )
    save(fig, out, '主图3_疾病脑图与人口学反事实', preview)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, default=OUT)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--preview-dir', type=Path)
    p.add_argument('--figure', choices=['all', '1', '2', '3'], default='all')
    ns = p.parse_args()
    configure_style()
    apply_english_style()
    if ns.figure in ('all', '1'):
        plot_m1(ns.out_dir, ns.preview_dir)
    if ns.figure in ('all', '2'):
        plot_m2(ns.out_dir, ns.preview_dir)
    if ns.figure in ('all', '3'):
        plot_i(ns.out_dir, ns.data_root, ns.preview_dir)


if __name__ == '__main__':
    main()
