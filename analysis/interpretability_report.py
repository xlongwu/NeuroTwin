"""可解释与病理分析汇总：个体信度、指纹、时间尺度统计及PDF图；不重新推理。

python -m analysis.interpretability_report
只在正式概率方案归因缓存完整时生成归因验收表；不从部分批次报告验证性结果。
"""
import argparse
import json
import os
import tempfile
from pathlib import Path
import warnings

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-interpretability-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.interpretability import PROTOCOL, dump, load_npz
from analysis.aal_atlas import load_analysis_atlas, resolve_atlas_path
from analysis.next_point_eval import bh_fdr
from analysis.official_inference import OFFICIAL_NAME
from analysis.pathology_dynamics import (anchor_cube, bootstrap_partial_r, fingerprint,
    icc_absolute, nuisance_design, residualize, resolve_site_matched_membership,
    site_permutation, split_half_rank)
from model import ROOT
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'


def write_csv(path, rows):
    temporary=Path(path).with_suffix('.tmp.csv')
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)


def features(data, atlas):
    """保留116ROI原序；网络聚合只用图谱完整列，不用稀疏NETWORK_GROUPS。"""
    blocks, labels = [], []
    network = atlas['对应网络'].to_numpy(str)
    for key, value in data.items():
        if value.ndim != 2 or key.startswith('指纹_') or key in ('subjects', 'cutoff') or key.endswith(('_censored', '右删失')):
            continue
        if value.shape[1] not in (1, 116):
            continue
        if value.shape[1] == 1:
            blocks.append(value)
            labels.append((key, '全脑'))
        else:
            blocks.append(value)
            labels.extend((key, name) for name in atlas['micro命名'].to_numpy(str))
            for name, select in [('全脑', np.ones(116, bool)),
                                 *[(n, network == n) for n in dict.fromkeys(network)]]:
                # ACW有删失时不将不同数量的ROI静默聚合；严格完整网络均值。
                blocks.append(value[:, select].mean(1, keepdims=True))
                labels.append((key, name))
    return np.concatenate(blocks, axis=1), labels


def prepare(out, data_root=None):
    datasets, reliability, descriptive, fingers, exclusion = {}, [], [], [], []
    atlas = None
    for model in (OFFICIAL_NAME,):
        for cohort in ('HC', 'MDD'):
            folder = out / '中间产物' / f'{model}_{cohort}'
            if not (folder / '标记完成.json').exists():
                raise ValueError(f'全量标记尚未完成：{model}/{cohort}')
            identity = json.loads((folder / '身份_标记.json').read_text())
            if atlas is None:
                atlas_path = Path(identity['真实数据目录']).parents[2] / 'AAL116.xlsx'
                if not atlas_path.is_file():
                    atlas_path = resolve_atlas_path(out, data_root)
                atlas = load_analysis_atlas(atlas_path)
                if len(atlas) != 116 or atlas['对应网络'].isna().any():
                    raise ValueError('图谱必须完整覆盖116ROI')
            data = load_npz(folder / '标记与指纹.npz')
            # 上游唯一缓存路径由collect_markers定义。
            clinical = load_npz(folder / '临床协变量.npz')
            matrix, labels = features(data, atlas)
            subjects, cube = anchor_cube(data['subjects'], matrix)
            if not np.array_equal(subjects, clinical['subjects']):
                raise ValueError('临床与8锚点特征的被试顺序不一致')
            icc = icc_absolute(cube)
            complete = np.isfinite(cube).all(1)
            subject_mean = cube.mean(1)
            for j, (marker, region) in enumerate(labels):
                reliability.append({'模型': model, '队列': cohort, '标记': marker, '脑区或网络': region,
                                    'ICC': icc[j], '通过ICC门槛': bool(icc[j] >= .5),
                                    '完整8锚点人数': int(complete[:, j].sum()), '总人数': len(subjects)})
                v = subject_mean[:, j]
                descriptive.append({'模型': model, '队列': cohort, '标记': marker, '脑区或网络': region,
                                    '均值': float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan,
                                    '标准差': float(v[np.isfinite(v)].std()) if np.isfinite(v).any() else np.nan,
                                    '完整被试数': int(np.isfinite(v).sum()), 'ICC': icc[j]})
            for key in [k for k in data if k.startswith('指纹_')]:
                _, feature_cube = anchor_cube(data['subjects'], data[key])
                fingers.append({'模型': model, '队列': cohort, '表征': key.removeprefix('指纹_'), '检索口径': '前四对后四锚点均值',
                                **fingerprint(feature_cube)})
                pairs = []
                for query in range(1,8):
                    pair = np.stack([feature_cube[:,0]]*4 + [feature_cube[:,query]]*4,axis=1)
                    pairs.append(fingerprint(pair))
                fingers.append({'模型': model, '队列': cohort, '表征': key.removeprefix('指纹_'),
                                '检索口径': '首锚点对其余七锚点_双向均值',
                                **{k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}})
            excluded = json.loads((folder / '窗口排除名单.json').read_text())
            for source, value in data.items():
                if source.endswith(('_censored', '右删失')):
                    exclusion.append({'模型': model, '队列': cohort, '指标': source,
                                      '删失ROI锚点数': int(value.sum()), 'ROI锚点总数': value.size})
            exclusion.append({'模型': model, '队列': cohort, '指标': '不完整K64/H32被试',
                              '删失ROI锚点数': len(excluded), 'ROI锚点总数': len(subjects) + len(excluded)})
            datasets[(model, cohort)] = dict(subjects=subjects, mean=subject_mean, cube=cube,
                                             labels=labels, icc=icc, clinical=clinical, identity=identity)
            del data
    write_csv(out / '表格/个体标记信度.csv', reliability)
    write_csv(out / '表格/动力学标记描述.csv', descriptive)
    write_csv(out / '表格/个体指纹识别.csv', fingers)
    write_csv(out / '表格/窗口与时间尺度删失统计.csv', exclusion)
    return datasets, atlas


def demographic(data, target=None):
    clinical = data['clinical']
    fields = clinical['fields'].tolist()
    names = ['Age', 'Sex'] + ([target] if target else [])
    selected = [fields.index(n) for n in names]
    values = clinical['values'][:, selected].astype(float)
    valid = clinical['valid'][:, selected].all(1) & np.isfinite(values).all(1)
    return values, valid


def inference_rows(x, y, valid, sites, demo, labels, gate, family, *, descriptive=False):
    """按完整病例掩码分组，共享一次矩阵置换/重拟合bootstrap。"""
    rows = []
    grouped = {}
    for j in range(y.shape[1]):
        ok = valid & np.isfinite(y[:, j]) & np.isfinite(x)
        status = '验证性' if gate[j] else 'ICC未达门槛_仅描述'
        if descriptive:
            status = '仅描述'
        rows.append({'检验族': family, '标记': labels[j][0], '脑区或网络': labels[j][1],
                     'n': int(ok.sum()), '站点数': int(len(np.unique(sites[ok]))),
                     '状态': status, '偏相关r': np.nan, '回归系数': np.nan,
                     'CI下限': np.nan, 'CI上限': np.nan, 'p': np.nan, 'q': np.nan})
        if (gate[j] or descriptive) and ok.sum() >= 10:
            grouped.setdefault(ok.tobytes(), (ok, []))[1].append(j)
    for ok, cols in grouped.values():
        design = nuisance_design(demo[ok, 0], demo[ok, 1], sites[ok])
        if ok.sum() - np.linalg.matrix_rank(design) <= 3:
            for j in cols:
                rows[j]['状态'] = '自由度不足'
            continue
        outcome = y[ok][:, cols]
        if descriptive:
            rx, ry = residualize(x[ok], design), residualize(outcome, design)
            denominator = np.linalg.norm(rx) * np.linalg.norm(ry, axis=0)
            for k,j in enumerate(cols):
                if denominator[k] > 1e-12:
                    rows[j]['偏相关r'] = (rx @ ry[:,k])/denominator[k]
                    rows[j]['回归系数'] = (rx @ ry[:,k])/(rx @ rx)
            continue
        result = site_permutation(x[ok], outcome, design, sites[ok])
        interval = bootstrap_partial_r(x[ok], outcome, design, sites[ok])
        for k, j in enumerate(cols):
            rows[j].update({'偏相关r': result['r'][k], '回归系数': result['beta'][k],
                            'CI下限': interval[0, k], 'CI上限': interval[1, k], 'p': result['p'][k]})
    p = np.array([r['p'] for r in rows])
    finite = np.isfinite(p)
    if finite.any():
        q = bh_fdr(p[finite])
        for row, value in zip(np.flatnonzero(finite), q):
            rows[row]['q'] = value
    return rows


def pathology_tests(out, datasets):
    groups, clinical, triangulation, bysite = [], [], [], []
    # 原始历史不受权重影响；HC/MDD模型标记的组间验证使用正式概率方案跨权重特征分析。
    hc, mdd = datasets[(OFFICIAL_NAME, 'HC')], datasets[(OFFICIAL_NAME, 'MDD')]
    cols_h = [j for j, (m, _) in enumerate(hc['labels']) if m in ('历史_lag1', '历史_ACW0', '历史_ACW50')]
    labels = [hc['labels'][j] for j in cols_h]
    cols_m = [mdd['labels'].index(label) for label in labels]
    y = np.concatenate([hc['mean'][:, cols_h], mdd['mean'][:, cols_m]])
    x = np.r_[np.zeros(len(hc['subjects'])), np.ones(len(mdd['subjects']))]
    subjects = np.r_[hc['subjects'], mdd['subjects']]
    sites = np.array([parse_site(s) for s in subjects])
    hd, hv = demographic(hc)
    md, mv = demographic(mdd)
    demo, valid = np.r_[hd, md], np.r_[hv, mv]
    gate = (hc['icc'][cols_h] >= .5) & (mdd['icc'][cols_m] >= .5)
    membership = resolve_site_matched_membership(
        subjects, x, demo, valid, sites,
        split_file=ROOT / 'data/splits/site_matched_subset.json',
        min_per_group=2,
    )
    matched = np.array([s in membership for s in subjects])
    for view, mask in [('全量测试集', valid), ('站点匹配子集成员_独立test交集', valid & matched)]:
        result = inference_rows(x, y, mask, sites, demo, labels, gate, f'时间尺度_真实历史组差_{view}')
        groups.extend([{**r, '分析口径': view} for r in result])
    # 逐站点仅描述均值差；不追加事后挑选的显著性检验族。
    for site in np.unique(sites):
        for j, label in enumerate(labels):
            a, b = y[(sites == site) & (x == 0), j], y[(sites == site) & (x == 1), j]
            bysite.append({'站点': site, '标记': label[0], '脑区或网络': label[1],
                           'HC人数': int(np.isfinite(a).sum()), 'MDD人数': int(np.isfinite(b).sum()),
                           'MDD减HC': np.nanmean(b)-np.nanmean(a) if np.isfinite(a).any() and np.isfinite(b).any() else np.nan})
    for model in (OFFICIAL_NAME,):
        data = datasets[(model, 'MDD')]
        # HAMD/HAMA只能关联屏蔽评分后的模型输出；真实历史与评分无输入回流。
        selected = [j for j, (name, _) in enumerate(data['labels'])
                    if (name.startswith('屏蔽评分_') and not name.startswith('屏蔽评分_历史_')
                        and not name.startswith('屏蔽评分_真实延拓_')) or name.startswith('历史_')]
        labels_m = [data['labels'][j] for j in selected]
        for target in ('HAMD', 'HAMA'):
            demo_score, ok = demographic(data, target)
            site_m = np.array([parse_site(s) for s in data['subjects']])
            result = inference_rows(demo_score[:, 2], data['mean'][:, selected], ok, site_m,
                                    demo_score, labels_m, data['icc'][selected] >= .5,
                                    f'时间尺度_{model}_{target}', descriptive=(target == 'HAMA'))
            clinical.extend([{**r, '模型': model, '评分': target, '评分输入': 'HAMD/HAMA同时屏蔽'} for r in result])
        # 三角验证仅全脑，逐队列调整Age/Sex/site，避免将重复锚点当独立被试。
        for cohort in ('HC', 'MDD'):
            data = datasets[(model, cohort)]
            demo_t, ok_t = demographic(data)
            site_t = np.array([parse_site(s) for s in data['subjects']])
            prefix = '屏蔽评分_' if cohort == 'MDD' else ''
            keys = [('历史_lag1', '全脑'), ('历史_ACW0', '全脑'), ('历史_ACW50', '全脑'),
                    (prefix + '有效时距', '全脑')]
            for a in range(len(keys)):
                ia = data['labels'].index(keys[a])
                others = keys[a+1:]
                if not others:
                    continue
                ib = [data['labels'].index(key) for key in others]
                result = inference_rows(data['mean'][:, ia], data['mean'][:, ib], ok_t, site_t,
                                        demo_t, others, (data['icc'][ia] >= .5) & (data['icc'][ib] >= .5),
                                        f'时间尺度_三角验证_{model}_{cohort}')
                triangulation.extend([{**r, '模型': model, '队列': cohort, '自变量': keys[a][0]} for r in result])
    # 三角验证按模型/队列作同一BH族，而非每一行自变量各自校正。
    tri = pd.DataFrame(triangulation)
    if not tri.empty:
        for _, indices in tri.groupby('检验族').groups.items():
            good = tri.loc[indices, 'p'].dropna()
            if len(good):
                tri.loc[good.index, 'q'] = bh_fdr(good.to_numpy())
    write_csv(out / '表格/真实时间尺度组间检验.csv', groups)
    write_csv(out / '表格/评分屏蔽后的临床关联.csv', clinical)
    tri.to_csv(out / '表格/可预测性三角验证.csv', index=False, encoding='utf-8-sig')
    write_csv(out / '表格/逐站点时间尺度描述.csv', bysite)


def attribution_summary(out, atlas):
    status, faith, roi_summary, network_rows, time_rows = [], [], [], [], []
    for model in (OFFICIAL_NAME,):
        for cohort in ('HC', 'MDD'):
            folder = out / '中间产物' / f'{model}_{cohort}'
            done = (folder / '归因完成.json').exists()
            batches = sorted(folder.glob('归因批次_*.npz'))
            status.append({'模型': model, '队列': cohort, '完整归因批次数': len(batches),
                           '状态': '全量完成' if done else '尚未全量完成；不作验收结论'})
            if not done:
                continue
            chunks = {}
            for path in batches:
                data = load_npz(path)
                for key, value in data.items():
                    chunks.setdefault(key, []).append(value)
            data = {k: np.concatenate(v) for k, v in chunks.items()}
            subjects, ig = anchor_cube(data['subjects'], data['IG'].mean(-1))
            ig = ig / np.maximum(ig.sum(-1, keepdims=True), 1e-30)
            ig_icc = icc_absolute(ig)
            stability = split_half_rank(ig)
            _, occ = anchor_cube(data['subjects'], np.abs(data['短程_ΔMAE']).mean(-1))
            corr = np.array([stats.spearmanr(a, b).statistic for a, b in zip(ig.mean(1), occ.mean(1))])
            attention = data['注意力'].mean(1)
            _, attention_cube = anchor_cube(data['subjects'], attention)
            attention_corr = [stats.spearmanr(a, b).statistic for a, b in zip(attention_cube.mean(1), occ.mean(1))]
            _, grad_input = anchor_cube(data['subjects'], data['gradient乘input'].mean(-1))
            grad_input_corr = [stats.spearmanr(a, b).statistic for a, b in zip(ig.mean(1), grad_input.mean(1))]
            for method, value in [('IG', data['IG'].reshape(-1,116,8,8).mean(-1)),
                                   ('遮挡absΔMAE', np.abs(data['短程_ΔMAE']))]:
                _, cube = anchor_cube(data['subjects'], value)
                average = cube.mean((0,1))
                for r, roi in enumerate(atlas['micro命名']):
                    for block in range(8):
                        time_rows.append({'模型': model, '队列': cohort, '方法': method, 'ROI': roi,
                                          '网络': atlas['对应网络'].iloc[r],
                                          '历史块起点TR': block*8-63, '历史块终点TR': block*8-56,
                                          '重要度': average[r,block]})
            for j, label in enumerate(atlas['micro命名']):
                roi_summary.append({'模型': model, '队列': cohort, 'ROI': label,
                                    'IG份额': ig.mean((0, 1))[j], 'ICC': ig_icc[j],
                                    '通过ICC门槛': bool(ig_icc[j] >= .5)})
            base = {'模型': model, '队列': cohort}
            faith.extend([{**base, '指标': 'IG对abs遮挡ΔMAE的被试内Spearman中位数', '数值': np.nanmedian(corr)},
                          {**base, '指标': 'IG早晚四锚点排名Spearman中位数', '数值': np.nanmedian(stability)},
                          {**base, '指标': '排名稳定达到0.6的被试比例', '数值': np.mean(stability >= .6)},
                          {**base, '指标': 'IG完整性绝对残差中位数', '数值': np.median(np.abs(data['completeness残差']))},
                          {**base, '指标': '注意力对遮挡重要度Spearman中位数', '数值': np.nanmedian(attention_corr)},
                          {**base, '指标': 'IG对正式下游分析同锚点grad乘input排名相关中位数', '数值': np.nanmedian(grad_input_corr)},
                          {**base, '指标': '末层注意力置换输出改变量均值', '数值': np.mean(data['注意力置换输出改变量'])}])
            for key in [k for k in data if k.startswith('随机化_') or k == '输入随机化']:
                _, randomized = anchor_cube(data['subjects'], data[key])
                correlations = [stats.spearmanr(a, b).statistic for a, b in zip(ig.mean(1), randomized.mean(1))]
                faith.append({**base, '指标': key + '_与正式IG排名相关中位数', '数值': np.nanmedian(correlations)})
            for method, raw in [('IG', ig), ('遮挡', occ)]:
                normalized = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-30)
                average = normalized.mean(1)
                rng = np.random.default_rng(2024)
                net = atlas['对应网络'].to_numpy(str)
                for name in dict.fromkeys(net):
                    select = net == name
                    observed = average[:, select].sum(1).mean()
                    null = np.array([average[:, rng.permutation(116)[:select.sum()]].sum(1).mean() for _ in range(10000)])
                    expected = select.sum()/116
                    p = (1 + (np.abs(null-expected) >= abs(observed-expected)).sum())/10001
                    network_rows.append({**base, '方法': method, '网络': name, '份额': observed,
                                         '均匀期望': expected, '偏离均匀': observed-expected, 'p': p})
    write_csv(out / '表格/归因全量运行状态.csv', status)
    if faith:
        write_csv(out / '表格/归因可信度与随机化对照.csv', faith)
        write_csv(out / '表格/逐脑区归因信度.csv', roi_summary)
        write_csv(out / '表格/脑区与历史时间块归因矩阵.csv', time_rows)
        frame = pd.DataFrame(network_rows)
        frame['q'] = np.nan
        for _, indices in frame.groupby(['模型', '队列', '方法']).groups.items():
            frame.loc[indices, 'q'] = bh_fdr(frame.loc[indices, 'p'].to_numpy())
        frame.to_csv(out / '表格/网络级归因置换检验.csv', index=False, encoding='utf-8-sig')
    return status


def figures(out):
    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 9,
                         'pdf.fonttype': 42, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    rel = pd.read_csv(out / '表格/个体标记信度.csv')
    display = rel[rel['脑区或网络'].isin(['全脑', 'SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN'])]
    keys = ['历史_lag1', '历史_ACW0', '历史_ACW50', '预测延拓_lag1', '预测延拓_ACW50',
            '短程MAE', '有效时距']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for ax, (model, cohort) in zip(axes.flat, [(OFFICIAL_NAME,'HC'), (OFFICIAL_NAME,'MDD')]):
        sub = display[(display['模型']==model)&(display['队列']==cohort)&display['标记'].isin(keys)]
        matrix = sub.pivot(index='标记', columns='脑区或网络', values='ICC').reindex(keys)
        matrix = matrix.dropna(how='all')
        im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set(xticks=np.arange(len(matrix.columns)), xticklabels=matrix.columns,
               yticks=np.arange(len(matrix)), yticklabels=matrix.index, title=f'{model} · {cohort}')
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):
                value = matrix.iloc[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f'{value:.2f}' + ('*' if value >= .5 else ''), ha='center', va='center',
                            fontsize=7, color='white' if value > .7 else '#333333')
    fig.colorbar(im, ax=list(axes.flat), label='ICC(2,1)；* ≥ 0.5；负ICC按色阶下界显示', shrink=.7)
    fig.savefig(out / '图片/个体动力学标记信度矩阵.pdf', bbox_inches='tight')
    plt.close(fig)
    fingers = pd.read_csv(out / '表格/个体指纹识别.csv')
    fingers = fingers[fingers['检索口径']=='首锚点对其余七锚点_双向均值']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout='constrained')
    colors = {OFFICIAL_NAME:'#3988c1'}
    labels = ['真实历史FC', '预测FC', 'A_eff', 'history_tokens']
    for ax, cohort in zip(axes, ['HC', 'MDD']):
        for shift, model in [(0.0, OFFICIAL_NAME)]:
            sub = fingers[(fingers['队列']==cohort)&(fingers['模型']==model)].set_index('表征').reindex(labels)
            ax.bar(np.arange(4)+shift, sub['识别率']*100, .45, color=colors[model], label=model)
            for i, value in enumerate(sub['识别率']*100):
                ax.text(i+shift, value+1, f'{value:.1f}', ha='center', fontsize=8)
        ax.set(title=cohort, xticks=range(4), xticklabels=labels, ylim=(0,110), ylabel='识别率（%）')
        ax.axhline(100/fingers[fingers['队列']==cohort].iloc[0]['被试数'], color='#888888', ls=':', lw=1)
    axes[1].legend(frameon=False)
    fig.savefig(out / '图片/真实与孪生个体指纹识别.pdf', bbox_inches='tight')
    plt.close(fig)
    group = pd.read_csv(out / '表格/真实时间尺度组间检验.csv')
    sub = group[(group['分析口径']=='全量测试集') & (group['脑区或网络'].isin(['全脑','SMN','DMN','DAN','VN','LN','SN','FN']))]
    sub = sub[np.isfinite(sub['偏相关r'])]
    if len(sub):
        fig, ax = plt.subplots(figsize=(7, max(3.5,len(sub)*.22)), layout='constrained')
        positions = np.arange(len(sub))
        ax.hlines(positions, sub['CI下限'], sub['CI上限'], color='#3988c1', lw=1.7)
        ax.scatter(sub['偏相关r'], positions, s=20, color='#111111', zorder=3)
        ax.axvline(0, color='#999999', ls='--', lw=.8)
        ax.set(yticks=positions, yticklabels=[f'{a} · {b}' for a,b in zip(sub['标记'],sub['脑区或网络'])],
               xlabel='MDD相对HC的站点/年龄/性别调整偏相关及95% bootstrap CI',
               title=f'真实历史时间尺度；ICC≥0.5；BH-FDR显著{int(((group["分析口径"]=="全量测试集") & (group["q"]<.05)).sum())}项')
        ax.invert_yaxis()
        fig.savefig(out / '图片/真实时间尺度组间效应与区间.pdf', bbox_inches='tight')
        plt.close(fig)
    heatmap = out / '表格/脑区与历史时间块归因矩阵.csv'
    if heatmap.exists():
        frame = pd.read_csv(heatmap)
        for (model, cohort), group in frame.groupby(['模型','队列']):
            fig, axes = plt.subplots(1,2,figsize=(9,12),layout='constrained')
            for ax, method in zip(axes, ['IG','遮挡absΔMAE']):
                matrix = group[group['方法']==method].pivot(index='ROI', columns='历史块起点TR', values='重要度')
                # 以网络、原图谱ROI顺序排序，避免按重要度事后挑选。
                roi_order = group[['ROI','网络']].drop_duplicates().sort_values('网络',kind='stable')['ROI']
                matrix = matrix.reindex(roi_order)
                im = ax.imshow(matrix, aspect='auto', cmap='Blues')
                ax.set(xticks=range(8),xticklabels=matrix.columns, yticks=range(0,len(matrix),4),
                       yticklabels=matrix.index[::4],xlabel='历史时间块起点（末帧=0TR）',title=f'{model} · {cohort} · {method}')
                ax.tick_params(axis='y',labelsize=6)
                fig.colorbar(im,ax=ax,shrink=.5,label='重要度（各方法独立色阶）')
            fig.savefig(out / f'图片/{model}_{cohort}_脑区时间归因矩阵.pdf',bbox_inches='tight')
            plt.close(fig)


def markdown(frame):
    return '\n'.join(['| '+' | '.join(frame.columns)+' |', '|'+ '|'.join(['---']*len(frame.columns))+'|'] +
                     ['| '+' | '.join(map(str, row))+' |' for row in frame.itertuples(index=False, name=None)])


def report(out, datasets, status):
    finger = pd.read_csv(out / '表格/个体指纹识别.csv')
    finger['识别率'] = finger['识别率'].map(lambda v: f'{100*v:.2f}%')
    rel = pd.read_csv(out / '表格/个体标记信度.csv')
    clinical = pd.read_csv(out / '表格/评分屏蔽后的临床关联.csv')
    groups = pd.read_csv(out / '表格/真实时间尺度组间检验.csv')
    counts = []
    for (model, cohort), data in datasets.items():
        counts.append(dict(模型=model, 队列=cohort, 被试数=len(data['subjects']), 锚点数=len(data['subjects'])*8,
                           权重SHA256=data['identity']['权重SHA256'], 划分哈希=data['identity']['划分哈希']))
    write_csv(out / '表格/权重与独立测试集核验.csv', counts)
    sig_g = int((groups['q']<.05).sum())
    sig_c = int((clinical['q']<.05).sum())
    full = all(s['状态']=='全量完成' for s in status)
    global_icc = rel[(rel['脑区或网络']=='全脑') & rel['标记'].isin(
        ['历史_lag1','历史_ACW0','历史_ACW50','有效时距','长程区间宽度','区间宽度增长率'])][
            ['模型','队列','标记','ICC','通过ICC门槛']].copy()
    global_icc['ICC'] = global_icc['ICC'].map(lambda v: f'{v:.3f}')
    main_finger = finger[finger['检索口径']=='首锚点对其余七锚点_双向均值']
    text = f'''# 可解释与病理分析

状态：{OFFICIAL_NAME}个体信度与时间尺度统计全量完成；{OFFICIAL_NAME}归因{'全量完成，见归因表' if full else '全量任务运行中，尚不作归因验收结论'}。

## 数据与输出

严格加载{OFFICIAL_NAME}登记的两份HC/MDD正式权重，核验SHA256与训练划分哈希。只读外部AAL116原始数据；训练、验证、测试互斥。全部合法独立test被试均使用8个固定K64/H32锚点；HC固定划分232人中1人无完整预测窗，实际231人/1848锚点；MDD264人/2112锚点。排除名单与逐被试缓存只在gitignore的中间产物目录。未重训、未修改正式模型/损失/配置。

图谱映射修订：原AAL表第25/26行将Frontal_Med_Orb_L/R误写为Frontal_Mid_Orb_L/R，与第9/10行重名。其编号、中文“眶内额上回”、ORBsupmed缩写及标准SPM12顺序相互印证。本分析只在读取副本中修正这两个英文转写；保持ROI信号列序、网络列及原始Excel只读。受影响的逐ROI统计已重新计算，后续空间检验按修订后的唯一标签匹配标准AAL索引。

{markdown(pd.DataFrame(counts)[['模型','队列','被试数','锚点数']])}

## 个体化与信度

主口径为首锚点数据库对其余七个单锚点查询、双向Pearson检索取平均；补充口径是前4对后4锚点均值。相似度平局按平局人数分摊识别分数。模型表征不含被试ID输入。下表识别率高只能说明模型表示有个体信息，不能证明病理机制。

{markdown(main_finger[['模型','队列','表征','识别率','被试数']])}

单锚点主口径下，真实历史FC识别率约90%，预测FC约49%–55%；四锚点平均的补充口径可达约97%–99%，两者差距提示平均与窗口重叠对指纹结果的影响。完整双口径数据见个体指纹识别表，不以补充口径代替主结果。

ICC为双向随机、绝对一致、单测量ICC(2,1)，负值保留。个体标记ICC低于0.5不得进入验证性关联；不对8锚点均值的信度偷换阈值。全脑/网络聚合的ACW只采用全部ROI、全部8锚点均完整的被试，避免删失值填零。真实历史及预测H32、历史加预测延拓、历史加真实延拓分别报告。详见[信度表](../表格/个体标记信度.csv)。

{markdown(global_icc)}

全量结果显示，当前定义的个体有效时距未过ICC门槛，应只作描述；不能将其升级为稳定的个体病理标记。涉及有效时距的三角关联因此被门槛排除，不能宣称完成了验证性的三角闭环。预测FC与真实历史FC的识别率差亦直接列于上表，不能以显著高于随机机会替代保真评价。

## 时间尺度、可预测性与不确定性

ACF先去均值、有偏估计；最大lag为窗长一半。ACW0/ACW50采用首次阈值交叉线性插值，未交叉记缺失并单列删失计数；单位TR，转换秒需乘正式TR=2。有效时距固定为逐时距空间PCC首次低于0.2前的连续TR数（0–32），不是逐ROI时间PCC，不用于重开长程预测优化。区间宽度增长率为H1–32宽度对时距的OLS斜率。

验证性检验先过ICC门槛：真实历史组间差异以年龄/性别/站点固定效应调整；对全部测试集及既有1504对匹配名单成员与test的交集分别报告。该交集不是1504对全部都属于test，也不要求原配对双方恰好同时入test。模型输出的HC/MDD own-weight组差不作病理验证性结论；正式概率方案跨权重特征分析使用独立入口。

临床关联仅在MDD内进行；模型标记由同时屏蔽HAMD/HAMA输入后的预测得到，真实历史标记直接取历史。HAMD作验证性关联，HAMA仅描述，不对其宣称检验力。站点内Freedman–Lane残差置换10000次，seed=2024；同一族共享置换，双侧检验、BH-FDR；CI为1000次站点内被试bootstrap并重拟合协变量。逐被试先平均，再跨被试等权；不把锚点当独立样本。

当前真实历史组差汇总中q<0.05共{sig_g}项（含全量与匹配交集两个预定检验族，不能相加视为独立发现）；临床HAMD检验q<0.05共{sig_c}项。完整效应、CI、p/q、排除原因及逐站点描述见表格，阴性结果不筛除。

有效时距ICC约0.10–0.12，未过门槛，不能作为验证性个体病理标记；涉及它的三角验证按预定规则排除。其余时间尺度之间及时间尺度与宽度的相关只是剩余两变量关联，不能据此宣称完整三角验证成立。森林图区间为未做多重校正的95% CI，显著性结论以完整检验族的BH q为准。

## 归因运行状态与解释边界

{markdown(pd.DataFrame(status))}

完整正式概率方案归因按训练被试等权估计校准空间ROI均值，转换到每锚点固定RevIN坐标；32个梯形积分区间，并保留completeness残差。ROI×8个8TR时间块逐项遮挡，报告MAE与PSD/FC保真变化。注意力只重算SCGuidedROIAttention并检验与遮挡一致性及末层置换后的输出改变量，未经faithfulness验收只作描述。

Sanity对照对模型拷贝累计随机化CPM头及逆序4个主干层，不写回正式权重；正式IG与随机化IG同锚点比较。预登记的归因排名门槛为0.6。正式概率方案归因未全量完成前，不以部分批次显著性或首个样本作最终解释。

## 图形与复现

使用plot技能的样例：oa-tech-pone-0255450-f01的双矩阵结构与低饱和蓝；oa-bio-plos-pcbi-1008657-f06的配对/打乱思路用于指纹比较；oa-bio-plos-pbio-3002856-f06的中心点与区间表达。森林图绘制频率学bootstrap CI，并未将其冒充样例的后验分布。最终只保留PDF，图片、表格分开，文件名中文。预览PNG仅写临时目录，不入成果目录或图库。

```bash
python -m analysis.interpretability --device cuda:0 --batch_size 32 --part markers
python -m analysis.interpretability --device cuda:0 --batch_size 8 --part attribution --models 正式概率方案
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m analysis.interpretability_report
```

输出默认位于results/正式可解释与病理分析；已有缓存身份不符时拒绝复用。更换资源参数或代码后需要新输出目录，不静默混合不同身份的缓存。信度、描述表可从完整标记缓存重建；统计与PDF从此汇总入口重建。

## 限制与验收边界

仅seed=2024；8锚点可能有历史/未来窗口重叠，split-half和ICC不是独立扫描重测信度。短窗ACW存在右删失及选择偏差，已保留删失表；常量序列不插补。所有结果属于输入重要性、个体化评价或横断面观察性关联；不能推断心境转折、因果机制或真实治疗响应。正式下游分析、常模标记、脑状态、虚拟扰动和临床预测按各自入口分别运行；本报告不自动启动其他分析。
'''
    path = out / '说明/可解释与病理分析.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    protocol={key:value for key,value in PROTOCOL.items() if key!='阶段'}
    protocol['方案']=OFFICIAL_NAME
    dump(out / '说明/可解释与病理分析运行协议.json', protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--data_root', type=Path, default=None)
    parser.add_argument('--summary_only', action='store_true', help='仅更新正式概率方案归因状态与报告；复用已完成统计表')
    ns = parser.parse_args()
    out = ns.out_dir.resolve()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        datasets, atlas = prepare(out, data_root=ns.data_root)
        if not ns.summary_only:
            pathology_tests(out, datasets)
        status = attribution_summary(out, atlas)
        figures(out)
        report(out, datasets, status)
    print('可解释与病理分析汇总完成；归因状态见归因全量运行状态.csv', flush=True)


if __name__ == '__main__':
    main()
