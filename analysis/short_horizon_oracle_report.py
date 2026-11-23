"""复核末锚点H32缓存的H1–8正对照，不重新拟合或推理。"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from analysis import next_point_eval as npe
from analysis.long_horizon_ceiling import temporal_roi, write_csv
from analysis.long_horizon_personal_oracle import DEFAULT_OUT as SOURCE_OUT, SUBSETS
from model import ROOT
from utils.condition_schema import file_sha256

OUT = ROOT / 'results/训练数据分析/短程可预测性末锚点评价_20261116'
REPORT = ROOT / '废弃方案与文件/docs/分析结果/短程可预测性末锚点评价_20261116.md'
METHODS = ('被试内岭回归', '类比top1', '类比top5', 'P0', '概率分段保真排序中位数',
           '概率分段保真真中位数通道', '历史纯概率排序中位数')


def summarize(source: Path) -> tuple[dict, list[dict], list[dict]]:
    previous_path = source / '评价/末锚点诊断汇总.json'
    previous = json.loads(previous_path.read_text())
    result = {'原末锚点汇总SHA256': file_sha256(previous_path), '评价阶段': 'H1_8',
              '拟合与lambda选择阶段': 'H1–32，保持原诊断', '新拟合次数': 0, '新推理次数': 0,
              '原始阶段指标回归绝对容差': 1e-7, '队列': {}}
    rows, comparisons = [], []
    for cohort, original in previous['队列'].items():
        array_path = source / f'中间产物/{cohort}末锚点预测.npz'
        detail_path = source / f'中间产物/{cohort}逐被试拟合详情.json'
        details = {row['被试']: row for row in json.loads(detail_path.read_text())}
        with np.load(array_path) as saved:
            data = {key: saved[key] for key in saved.files}
        subjects = data['subjects']
        counts = np.array([details[str(sid)]['保留窗口数'] for sid in subjects])
        if not np.array_equal(counts, data['cutoff']-94):
            raise ValueError('保留窗数与末H32锚点T−127关系不一致')
        if len(np.unique(subjects)) != len(subjects) or not (data['mask'] > 0).all():
            raise ValueError('缓存应为每被试一个完整H32锚点')
        cohort_result = {'人数': len(subjects), '预测缓存SHA256': file_sha256(array_path),
                         '拟合详情SHA256': file_sha256(detail_path), '子集': {}}
        for label, selected in zip(SUBSETS, (np.ones(len(subjects), dtype=bool), counts >= 64)):
            methods = {}
            for name in METHODS:
                roi = temporal_roi(data[name][selected], data['target'][selected],
                                   data['mask'][selected], bounds=(0, 8))
                per_subject = np.nanmean(roi, axis=1)
                stats = npe.aggregate_columns({'temporal_pcc': per_subject[:, None]},
                                               subjects[selected], ['H1_8'])['temporal_pcc']['H1_8']
                registered = original['子集'][label]['方法'][name]['H1_8']
                difference = abs(stats['mean']-registered['mean'])
                if (difference > 1e-7 or (stats['n_subjects'], stats['n_tasks']) !=
                        (registered['n_subjects'], registered['n_tasks'])):
                    raise ValueError(f'H1–8缓存回归失败：{cohort}/{label}/{name}')
                methods[name] = stats
                rows.append({'队列': cohort, '子集': label, '方法': name, **stats})
                comparisons.append({'队列': cohort, '子集': label, '方法': name,
                                    '缓存重算': stats['mean'], '原登记阶段均值': registered['mean'],
                                    '绝对差': difference})
            means = {name: stats['mean'] for name, stats in methods.items()}
            oracle = max(means['被试内岭回归'], means['类比top5'])
            historical = means['历史纯概率排序中位数']
            best = max(METHODS[3:], key=means.get)
            cohort_result['子集'][label] = {'人数': int(selected.sum()), '方法': methods, 'O': oracle,
                                          '同视图历史纯概率M': historical, 'O减历史M': oracle-historical,
                                          '同视图最好模型': best, '最好模型PCC': means[best],
                                          'O减最好模型': oracle-means[best]}
        result['队列'][cohort] = cohort_result
    result['回归最大绝对差'] = max(row['绝对差'] for row in comparisons)
    return result, rows, comparisons


def write_report(path: Path, out: Path, result: dict) -> None:
    lines = ['# 短程H1–8末锚点oracle正对照（2026-11-16）', '',
             '相同末锚点上，现有模型的H1–8 Temporal PCC约0.8，而原被试内岭回归仅约0.16。'
             '因此这组oracle对已知可预测的短程也提取不足，原长程低O不能单独支持“数据边界已确认”。', '',
             '| 队列 | 子集 | 人数 | 岭回归 | 类比top-1 | 类比top-5 | P0 | 保真排序/真通道 | 历史纯概率 |',
             '|---|---|---|---|---|---|---|---|---|']
    for cohort, item in result['队列'].items():
        for label, subset in item['子集'].items():
            means = {name: stats['mean'] for name, stats in subset['方法'].items()}
            lines.append(f'| {cohort} | {label} | {subset["人数"]} | '
                         f'{means["被试内岭回归"]:.4f} | {means["类比top1"]:.4f} | {means["类比top5"]:.4f} | '
                         f'{means["P0"]:.4f} | {means["概率分段保真排序中位数"]:.4f}/'
                         f'{means["概率分段保真真中位数通道"]:.4f} | {means["历史纯概率排序中位数"]:.4f} |')
    lines += ['', 'O仍取队列均值层面的max(被试内岭回归,类比top-5)，不逐被试挑优。'
              '短程最好模型为P0，因此并列与历史M、最好模型的差值。', '',
              '| 队列 | 子集 | O | O−历史M | O−最好模型 |', '|---|---|---|---|---|']
    for cohort, item in result['队列'].items():
        for label, subset in item['子集'].items():
            lines.append(f'| {cohort} | {label} | {subset["O"]:.4f} | {subset["O减历史M"]:+.4f} | '
                         f'{subset["O减最好模型"]:+.4f} |')
    lines += ['', '本次是原H32 oracle的短程正对照：保持末个完整H32锚点（0基T−33）、'
              '评价目标隔离区间a−31至a+95、步长1、每被试T−127个保留窗及原λ。'
              '只评价已有H32输出的前8步；λ仍按H32任务选择，结果不能视为专门为H1–8优化后的最佳线性表现。'
              'n≥64子集也保持原预测与相同被试。', '',
              'Temporal PCC复用正式算子：沿8个时间点逐ROI计算相关，排除真值常量ROI，'
              '对有效ROI平均，再被试等权。8点与16点有限窗相关的统计性质不同，'
              '不直接用两阶段的差值估计可预测信号衰减，也不套用长程O≤0.25/≥0.35阈值。', '',
              '事实：短程模型明显优于这组oracle，n≥64筛选没有消除差距。'
              '推断：有限样本、窗口相关性、正则化及任务选择等可能限制估计器；'
              '本次不能区分这些原因，也不能推翻长程确实困难的观测。'
              '可靠结论是当前oracle未通过短程正对照，不能作为长程理论上限的估计。', '',
              f'28项H1–8队列/子集/方法均值及人数与原分阶段JSON回归通过，最大绝对差为'
              f'{result["回归最大绝对差"]:.3g}。本次未拟合、未推理，未改动原产物或正式协议。', '',
              '```bash', 'python -m analysis.short_horizon_oracle_report', '```', '',
              '输出目录已存在会拒绝覆盖；重跑请指定新的`--out_dir`和`--report`。', '']
    relative = Path(os.path.relpath(out.resolve(), path.parent.resolve())).as_posix()
    lines += [f'- [指标表]({relative}/表格/短程同锚点指标.csv)',
              f'- [回归表]({relative}/表格/短程指标回归.csv)',
              f'- [评价JSON]({relative}/评价/短程诊断汇总.json)',
              '- [原末锚点方案](../方案计划/长程可预测性末锚点修订方案.md)',
              '- [原末锚点长程报告](长程可预测性末锚点补充_20261116.md)', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_dir', type=Path, default=SOURCE_OUT)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--report', type=Path, default=REPORT)
    ns = parser.parse_args()
    if ns.out_dir.exists():
        raise FileExistsError('短程评价目录已存在，请指定新的--out_dir')
    torch.set_num_threads(4)
    result, rows, comparisons = summarize(ns.source_dir)
    for folder in ('评价', '表格'):
        (ns.out_dir / folder).mkdir(parents=True, exist_ok=True)
    write_csv(ns.out_dir/'表格/短程同锚点指标.csv', rows)
    write_csv(ns.out_dir/'表格/短程指标回归.csv', comparisons)
    (ns.out_dir/'评价/短程诊断汇总.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    write_report(ns.report, ns.out_dir, result)
    print(f'H1–8缓存重算完成；28项回归最大差={result["回归最大绝对差"]:.3g}；无拟合或推理')


if __name__ == '__main__':
    main()
