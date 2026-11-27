"""I1 输入归因：四单元验收、表格、图件；负结果归档，不改变预登记参数。

python -m analysis.attribution_acceptance --stage all
只在四个“权重×目标队列”归因全量完成后生成验证性结论；未通过项只作描述。
"""
import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-attribution-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import DEFAULT_OUT, dump, load_npz
from analysis.interpretability_report import write_csv
from analysis.next_point_eval import bh_fdr
from analysis.pathology_dynamics import anchor_cube, icc_absolute, split_half_rank
from model import default_data_root
from utils.site_subset import parse_site

STAGE_ROOT = Path('中间产物/阶段一/归因')
SHARES = ('IG', '遮挡', '注意力')
NETWORK_COLORS = {'SMN': '#7F9FCB', 'DMN': '#F4665B', 'DAN': '#E3B23C', 'VN': '#6FAE7E',
                  'LN': '#9B7FBF', 'SN': '#D98C5F', 'FN': '#7C8B99'}
UNIT_COLORS = ('#4C78A8', '#F58518', '#54A24B', '#B279A2')
RANDOM_KEYS = ('随机化_输入时间置乱', '随机化_CPM头', '随机化_主干逆序1',
               '随机化_主干逆序2', '随机化_主干逆序3', '随机化_主干逆序4')


def normalized_ranks(values):
    ranks = rankdata(values, axis=-1)
    ranks = ranks - ranks.mean(-1, keepdims=True)
    return ranks / np.maximum(np.linalg.norm(ranks, axis=-1, keepdims=True), 1e-12)


def alignment_test(a, b, repeats=10000):
    left, right = normalized_ranks(a), normalized_ranks(b)
    observed = float((left * right).sum(1).mean())
    rng = np.random.default_rng(2024)
    exceed = 0
    for start in range(0, repeats, 128):
        count = min(128, repeats - start)
        order = np.stack([rng.permutation(a.shape[1]) for _ in range(count)])
        values = np.einsum('nf,nbf->b', left, right[:, order], optimize=True) / len(left)
        exceed += int((values >= observed - 1e-12).sum())
    return observed, (exceed + 1) / (repeats + 1)


def site_signflip(values, subjects, repeats=10000):
    sites = np.asarray([parse_site(s) for s in subjects])
    sums = np.array([values[sites == s].sum() for s in np.unique(sites)])
    observed = float(values.mean())
    rng = np.random.default_rng(2024)
    null = (rng.choice([-1., 1.], (repeats, len(sums))) @ sums) / len(values)
    return observed, float((1 + np.sum(null >= observed - 1e-12)) / (repeats + 1))


def unit_folders(out):
    root = out / STAGE_ROOT
    folders = []
    for folder in sorted(root.glob('*_权重*_目标*')):
        if not (folder / '归因完成.json').exists():
            raise ValueError(f'I1 尚未全量完成：{folder.name}')
        folders.append(folder)
    if len(folders) != 4:
        raise ValueError(f'I1 需要 4 个权重×队列单元，当前 {len(folders)} 个')
    return folders


def read_unit(folder):
    identity = json.loads((folder / '身份.json').read_text(encoding='utf-8'))
    chunks = defaultdict(list)
    for path in sorted(folder.glob('归因批次_*.npz')):
        data = load_npz(path)
        for key, value in data.items():
            chunks[key].append(value)
    return identity, {key: np.concatenate(value) for key, value in chunks.items()}


def unit_label(identity):
    return f'{identity["来源权重"]["队列"]}→{identity["目标队列"]}'


def network_permutation(values, network, repeats=10000):
    """对均匀分配做 ROI 标签置换；values 为被试平均份额 [F]。"""
    rng = np.random.default_rng(2024)
    rows = []
    for name in dict.fromkeys(network):
        select = network == name
        size = int(select.sum())
        observed = float(values[select].sum())
        expected = size / len(network)
        indices = np.argsort(rng.random((repeats, len(network))), axis=1)[:, :size]
        null = values[indices].sum(1)
        p = float((1 + np.sum(np.abs(null - expected) >= abs(observed - expected))) / (repeats + 1))
        rows.append({'网络': name, '份额': observed, '均匀期望': expected,
                     '偏离': observed - expected, '倍数': observed / max(expected, 1e-12), 'p': p})
    q = bh_fdr(np.array([row['p'] for row in rows]))
    for row, value in zip(rows, q):
        row['q'] = value
    return rows


def analyse_unit(identity, data, atlas):
    subjects, ig_cube = anchor_cube(data['subjects'], data['IG'].mean(-1))
    ig_share = ig_cube / np.maximum(ig_cube.sum(-1, keepdims=True), 1e-30)
    _, occ_cube = anchor_cube(data['subjects'], np.abs(data['短程_ΔMAE']).mean(-1))
    occ_share = occ_cube / np.maximum(occ_cube.sum(-1, keepdims=True), 1e-30)
    _, attn_cube = anchor_cube(data['subjects'], data['注意力'].mean(1))
    attn_share = attn_cube / np.maximum(attn_cube.sum(-1, keepdims=True), 1e-30)
    ig, occ, attn = ig_share.mean(1), occ_share.mean(1), attn_share.mean(1)
    error = np.abs(data['completeness残差'])
    delta = np.abs(data['目标损失差'])
    keep = delta > 1e-6
    completeness = {
        '绝对中位数': float(np.median(error)),
        '相对中位数': float(np.median(error[keep] / delta[keep])),
        '可评价锚点数': int(keep.sum()),
        '总锚点数': int(len(error)),
    }
    local = []
    effect, p = alignment_test(ig, occ)
    local.append({'检验': 'IG与遮挡排名对齐', '效应': effect, 'p': p,
                  '置换': '所有被试共享ROI标签置换，10000次，单侧正相关'})
    effect_a, p_a = alignment_test(attn, occ)
    local.append({'检验': '注意力与遮挡排名对齐', '效应': effect_a, 'p': p_a,
                  '置换': '所有被试共享ROI标签置换，10000次，单侧正相关'})
    original = (normalized_ranks(ig) * normalized_ranks(occ)).sum(1)
    for key in RANDOM_KEYS:
        if key not in data:
            continue
        _, cube = anchor_cube(data['subjects'], data[key])
        share = cube / np.maximum(cube.sum(-1, keepdims=True), 1e-30)
        correlation = (normalized_ranks(share.mean(1)) * normalized_ranks(occ)).sum(1)
        effect_r, p_r = site_signflip(original - correlation, subjects)
        local.append({'检验': key + '_与遮挡一致性下降', '效应': effect_r, 'p': p_r,
                      '置换': '以站点为簇的配对符号翻转，10000次，单侧下降'})
    q = bh_fdr(np.array([row['p'] for row in local]))
    for row, value in zip(local, q):
        row['q'] = value
    stability = float(np.nanmedian(split_half_rank(ig_cube)))
    roi_icc = icc_absolute(ig_share)
    network = atlas['对应网络'].to_numpy(str)
    network_rows = []
    for method, values in (('IG', ig), ('遮挡', occ), ('注意力', attn)):
        for row in network_permutation(values.mean(0), network):
            network_rows.append({'方法': method, **row})
    faith = bool(local[0]['效应'] > 0 and local[0]['q'] < .05)
    attention = bool(local[1]['效应'] > 0 and local[1]['q'] < .05)
    sanity_rows = local[2:]
    sanity = bool(sanity_rows) and all(row['效应'] > 0 and row['q'] < .05 for row in sanity_rows)
    network_ok = bool(any(row['q'] < .05 and row['偏离'] > 0
                          for row in network_rows if row['方法'] == 'IG'))
    complete_ok = bool(completeness['相对中位数'] <= 1e-3)
    stable_ok = bool(stability >= .6)
    accepted = bool(complete_ok and faith and sanity and stable_ok and network_ok)
    summary = {
        '来源权重': identity['来源权重']['队列'], '目标队列': identity['目标队列'],
        '被试数': len(subjects), '锚点数': int(len(data['subjects'])),
        **{f'completeness_{k}': v for k, v in completeness.items()},
        'completeness达标': complete_ok,
        'IG对齐效应': local[0]['效应'], 'IG对齐q': local[0]['q'], 'IG对齐达标': faith,
        '注意力对齐效应': local[1]['效应'], '注意力对齐q': local[1]['q'],
        '注意力对齐达标': attention,
        'split_half_Spearman中位数': stability, 'split_half达标': stable_ok,
        'ROI份额ICC中位数': float(np.nanmedian(roi_icc)),
        'ROI份额ICC_ge_0.5比例': float(np.mean(roi_icc >= .5)),
        '随机化一致性下降最小效应': min((row['效应'] for row in sanity_rows), default=np.nan),
        '随机化一致性下降最大q': max((row['q'] for row in sanity_rows), default=np.nan),
        '随机化达标': sanity,
        '网络集中达标': network_ok,
        'I1整体验收': accepted,
        '未通过处理': ('归因保留描述性；不进入验证性病理检验'
                     if not accepted else '个体标记仍需各自 ICC≥0.5'),
    }
    return {'subjects': subjects, 'ig': ig, 'occ': occ, 'attn': attn,
            'ig_cube': ig_cube, 'ig_share': ig_share, 'roi_icc': roi_icc,
            'local': local, 'network': network_rows, 'summary': summary,
            'completeness': completeness}


def write_tables(out, results, atlas):
    acceptance, local_rows, roi_rows, network_rows, block_rows, matrix_rows = (
        [], [], [], [], [], [])
    names = atlas['中文名称'].fillna(atlas['micro命名']).to_numpy()
    network = atlas['对应网络'].to_numpy(str)
    for label, (identity, data, result) in results.items():
        acceptance.append(result['summary'])
        for row in result['local']:
            local_rows.append({'权重→目标': label, '来源权重': identity['来源权重']['队列'],
                               '目标队列': identity['目标队列'], **row})
        for roi in range(len(atlas)):
            roi_rows.append({'权重→目标': label, 'ROI序号': roi + 1, '中文名称': names[roi],
                             '网络': network[roi], 'IG份额': result['ig'][:, roi].mean(),
                             '遮挡重要度份额': result['occ'][:, roi].mean(),
                             '注意力份额': result['attn'][:, roi].mean(),
                             'IG份额ICC': result['roi_icc'][roi],
                             '通过ICC门槛': bool(result['roi_icc'][roi] >= .5)})
        for row in result['network']:
            network_rows.append({'权重→目标': label, **row})
        ig_block = data['IG'].reshape(len(data['IG']), 116, 8, 8).mean(-1).mean(0)
        occ_block = np.abs(data['短程_ΔMAE']).mean(0)
        for method, values in (('IG', ig_block), ('遮挡', occ_block)):
            profile = values.mean(0)
            share = profile / max(profile.sum(), 1e-12)
            for block in range(8):
                block_rows.append({'权重→目标': label, '方法': method, '块序号': block + 1,
                                   '块起点TR': block * 8 - 63, '块终点TR': block * 8 - 56,
                                   '平均重要度': profile[block], '时间份额': share[block]})
            for roi in range(116):
                for block in range(8):
                    matrix_rows.append({'权重→目标': label, '方法': method, 'ROI序号': roi + 1,
                                        '中文名称': names[roi], '网络': network[roi],
                                        '块序号': block + 1, '重要度': values[roi, block]})
    write_csv(out / '表格/I1_归因验收.csv', acceptance)
    write_csv(out / '表格/I1_归因faithfulness与sanity.csv', local_rows)
    write_csv(out / '表格/I1_脑区重要性.csv', roi_rows)
    write_csv(out / '表格/I1_网络重要性.csv', network_rows)
    write_csv(out / '表格/I1_历史时间块重要性.csv', block_rows)
    write_csv(out / '表格/I1_脑区时间块矩阵.csv', matrix_rows)


# ----------------------------------------------------------------------------
# 图件
# ----------------------------------------------------------------------------
def configure_fonts():
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['AR PL UMing CN']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = 8.5
    plt.rcParams['axes.linewidth'] = .8
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['savefig.dpi'] = 300


def style_axis(ax, grid_axis='y'):
    if grid_axis:
        ax.grid(axis=grid_axis, color='#DCDCDC', lw=.5, alpha=.75)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, length=3, width=.7)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'[图] {path}', flush=True)


def figure_alignment(results, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
    for ax, (label, (_, _, result)) in zip(axes.ravel(), results.items()):
        x, y = result['ig'].mean(0) * 100, result['occ'].mean(0) * 100
        rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
        ax.scatter(x, y, s=8, color='#4C78A8', alpha=.62, linewidths=0)
        limit = max(x.max(), y.max()) * 1.06
        ax.plot([0, limit], [0, limit], color='#B0B0B0', lw=.8, ls='--')
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_title(f'{label}｜Spearman ρ={rho:.3f}', loc='left', fontsize=8.8,
                     fontweight='bold', pad=5)
        style_axis(ax, grid_axis='both')
    for ax in axes[1]:
        ax.set_xlabel('IG 份额（%）')
    for ax in axes[:, 0]:
        ax.set_ylabel('遮挡 absΔMAE 份额（%）')
    save(fig, out_dir / '图5_IG与遮挡脑区重要度对齐.pdf')


def figure_block_heatmap(results, atlas, out_dir):
    order = [index for name in ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
             for index in np.where(atlas['对应网络'].to_numpy() == name)[0]]
    edges = [0] + list(np.cumsum([int(np.sum(atlas['对应网络'].to_numpy() == name))
                                  for name in ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')]))
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 9.8), sharey=True, sharex=True)
    images = {}
    for column, (label, (_, data, _)) in enumerate(results.items()):
        ig_block = data['IG'].reshape(len(data['IG']), 116, 8, 8).mean(-1).mean(0)
        occ_block = np.abs(data['短程_ΔMAE']).mean(0)
        for row, (method, values) in enumerate((('IG', ig_block), ('遮挡', occ_block))):
            ax = axes[row, column]
            normalized = values / max(values.sum(), 1e-12) * 100
            images[row] = ax.imshow(normalized[order], aspect='auto', cmap='Blues',
                                    interpolation='nearest')
            if column == 0:
                ax.set_ylabel('ROI（按网络排序）', fontsize=8)
            if row == 1:
                ax.set_xlabel('历史时间块（1=最早，8=最近，每块 8 TR）', fontsize=7.6)
            ax.set_xticks(range(8))
            ax.set_xticklabels([str(b + 1) for b in range(8)], fontsize=7.2)
            ax.set_yticks([])
            ax.set_title(f'{"(a)" if row == 0 else "(b)"} {label}｜{method}',
                         loc='left', fontsize=8.2, fontweight='bold', pad=4)
            for edge in edges[1:-1]:
                ax.axhline(edge - .5, color='white', lw=.7)
            ax.tick_params(length=0)
    for row, name in ((0, 'IG'), (1, '遮挡')):
        cbar = fig.colorbar(images[row], ax=axes[row, :].tolist(), location='right',
                            shrink=.72, pad=.012)
        cbar.set_label(f'{name} 份额（%）', fontsize=7.4)
        cbar.ax.tick_params(labelsize=6.8)
        cbar.outline.set_linewidth(.5)
    fig.subplots_adjust(left=.05, right=.96, top=.95, bottom=.07, hspace=.24, wspace=.10)
    fig.savefig(out_dir / '图6_脑区历史时间块归因热图.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'[图] {out_dir / "图6_脑区历史时间块归因热图.pdf"}', flush=True)


def figure_network(results, out_dir):
    networks = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), sharey=True)
    width = .18
    for ax, method in zip(axes, SHARES):
        for offset, (label, (_, _, result)) in zip(np.linspace(-1.5, 1.5, 4), results.items()):
            rows = {row['网络']: row for row in result['network'] if row['方法'] == method}
            values = [rows[name]['份额'] * 100 for name in networks]
            ax.bar(np.arange(7) + offset * width, values, width,
                   color=UNIT_COLORS[list(results).index(label)], label=label)
        expected = [rows[name]['均匀期望'] * 100 for name in networks]
        ax.scatter(np.arange(7), expected, marker='_', s=260, color='#222222',
                   linewidths=1.2, zorder=5, label='均匀期望')
        ax.set_xticks(range(7))
        ax.set_xticklabels(networks, fontsize=7.5)
        ax.set_title(f'({"abc"[SHARES.index(method)]}) {method}', loc='left',
                     fontsize=9, fontweight='bold', pad=6)
        if ax is axes[0]:
            ax.set_ylabel('网络份额（%）')
        style_axis(ax)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc='upper center', ncol=5, bbox_to_anchor=(.5, 1.03),
               fontsize=7.5, handlelength=1.2)
    save(fig, out_dir / '图7_网络级归因份额与均匀期望.pdf')


def figure_reliability(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1))
    labels = list(results)
    for index, label in enumerate(labels):
        _, _, result = results[label]
        stability = split_half_rank(result['ig_cube'])
        axes[0].scatter(np.full(len(stability), index) + np.linspace(-.16, .16, len(stability)),
                        stability, s=6, color=UNIT_COLORS[index], alpha=.5, linewidths=0)
        axes[0].plot([index - .28, index + .28], [np.nanmedian(stability)] * 2,
                     color=UNIT_COLORS[index], lw=2)
    axes[0].axhline(.6, color='#666666', lw=.9, ls='--')
    axes[0].text(.02, .62, '门槛 0.6', transform=axes[0].transAxes, fontsize=7, color='#666666')
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=7.2)
    axes[0].set_ylabel('8 锚点 split-half Spearman')
    axes[0].set_ylim(0, 1)
    axes[0].set_title('(a) 归因排名稳定性', loc='left', fontsize=9, fontweight='bold', pad=6)
    style_axis(axes[0])
    for index, label in enumerate(labels):
        _, _, result = results[label]
        median_icc = float(np.nanmedian(result['roi_icc']))
        if np.isfinite(median_icc):
            axes[1].bar(index, median_icc, .55, color=UNIT_COLORS[index])
            axes[1].text(index, median_icc + .03,
                         f'残差\n{result["completeness"]["相对中位数"]:.1e}',
                         ha='center', va='bottom', fontsize=6.4, color='#555555')
    axes[1].axhline(.5, color='#666666', lw=.9, ls='--')
    axes[1].text(.02, .52, 'ICC 门槛 0.5', transform=axes[1].transAxes, fontsize=7,
                 color='#666666')
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, fontsize=7.2)
    axes[1].set_ylabel('ICC(2,1) 中位数')
    axes[1].set_ylim(0, 1)
    axes[1].set_title('(b) 逐 ROI IG 份额信度（标注 completeness 相对残差）',
                      loc='left', fontsize=8.4, fontweight='bold', pad=6)
    style_axis(axes[1])
    save(fig, out_dir / '图8_归因锚点信度与完整性.pdf')


def write_figures(out, results, atlas):
    configure_fonts()
    out_dir = out / '图片'
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_alignment(results, out_dir)
    figure_block_heatmap(results, atlas, out_dir)
    figure_network(results, out_dir)
    figure_reliability(results, out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--data_root', default=str(default_data_root()))
    parser.add_argument('--stage', choices=['tables', 'figures', 'all'], default='all')
    ns = parser.parse_args()
    out = ns.out_dir.resolve()
    folders = unit_folders(out)
    atlas = load_analysis_atlas(Path(ns.data_root) / 'AAL116.xlsx')
    results = {}
    for folder in folders:
        identity, data = read_unit(folder)
        name = unit_label(identity)
        print(f'[读取] {name}：{len(data["subjects"])} 锚点', flush=True)
        results[name] = (identity, data, analyse_unit(identity, data, atlas))
    if ns.stage in ('tables', 'all'):
        write_tables(out, results, atlas)
        dump(out / '说明/I1_归因验收统计口径.json', {
            '判据': 'completeness 相对残差中位数≤1e-3；IG 与遮挡正对齐 q<0.05；'
                    '随机化对照一致性下降 q<0.05；8 锚点 split-half ρ≥0.6；网络集中性置换 q<0.05',
            '置换': '10000 次；seed 2024；ROI 对齐共享标签置换；sanity 按站点簇配对符号翻转；逐单元 BH-FDR',
            '注意力': '只报告与遮挡的排名对齐及末层置换输出改变量，不凭注意力热图认定机制',
            '未通过': '归因只作描述，不进入验证性病理检验；阴性结果不筛除',
        })
    if ns.stage in ('figures', 'all'):
        write_figures(out, results, atlas)
    print('I1 验收、表格与图件完成', flush=True)


if __name__ == '__main__':
    main()
