"""A3：验证集拟合 H1 非对称半宽缩放，测试集只评价；不改变正式输出协议。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis import next_point_eval as npe
from analysis.official_inference import COHORTS, cached_inference, load_official
from analysis.probabilistic_eval import interval_metrics
from model import ROOT
from utils.common import set_seed

DEFAULT_OUT = ROOT / 'results/模型优化/短程H1区间校准_20261116'
LABELS = [f'H{h}' for h in range(1, 33)]


def scale_h1(pred: np.ndarray, scale: float) -> np.ndarray:
    """围绕 q50 缩放两侧半宽，保留 q50 以及 H2–32 的每个元素。"""
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('半宽缩放必须是有限非负数')
    result = pred.copy()
    median = pred[:, :, 0, 1]
    result[:, :, 0, 0] = median - scale * (median - pred[:, :, 0, 0])
    result[:, :, 0, 2] = median + scale * (pred[:, :, 0, 2] - median)
    return result


def h1_coverage(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                subjects: np.ndarray, scale: float) -> float:
    median = pred[:, :, 0, 1]
    lower = median - scale * (median - pred[:, :, 0, 0])
    upper = median + scale * (pred[:, :, 0, 2] - median)
    covered = ((lower <= target[:, :, 0]) & (target[:, :, 0] <= upper)).mean(1)
    covered = np.where(mask[:, 0] > 0, covered, np.nan)
    return npe.aggregate_columns({'coverage': covered[:, None]}, subjects, ['H1'])['coverage']['H1']['mean']


def fit_h1_scale(data: dict, nominal: float = 0.8) -> float:
    """验证集被试等权覆盖率的单调二分；无测试集输入。"""
    pred, target, mask, subjects = (data[key] for key in ('pred', 'target', 'mask', 'subjects'))
    if np.any(pred[..., 0] > pred[..., 1]) or np.any(pred[..., 1] > pred[..., 2]):
        raise ValueError('输入分位数必须已排序')
    lo, hi = 0., 1.
    while h1_coverage(pred, target, mask, subjects, hi) < nominal:
        hi *= 2
        if hi > 1024:
            raise ValueError('H1 区间扩大后仍无法达到名义覆盖，检查零宽区间')
    for _ in range(32):
        mid = (lo + hi) / 2
        if h1_coverage(pred, target, mask, subjects, mid) < nominal:
            lo = mid
        else:
            hi = mid
    return hi


def summarize(data: dict, scale: float) -> tuple[dict, dict]:
    calibrated = scale_h1(data['pred'], scale)
    invariants = {'中位数逐位不变': bool(np.array_equal(calibrated[..., 1], data['pred'][..., 1])),
                  'H2至32逐位不变': bool(np.array_equal(calibrated[:, :, 1:], data['pred'][:, :, 1:])),
                  '分位顺序保持': bool(np.all(calibrated[..., 0] <= calibrated[..., 1]) and
                                   np.all(calibrated[..., 1] <= calibrated[..., 2]))}
    blocks = {name: npe.aggregate_columns(interval_metrics(pred, data['target'], data['mask']),
                                          data['subjects'], LABELS)
              for name, pred in [('原始', data['pred']), ('H1校准', calibrated)]}
    return blocks, invariants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--report', type=Path, default=ROOT / '废弃方案与文件/docs/分析结果/短程H1区间校准试点_20261116.md')
    ns = parser.parse_args()
    out = ns.out_dir.resolve()
    for sub in ('中间产物', '表格', '评价'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows, results = [], {}
    for cohort in COHORTS:
        model, args, bundle, identity = load_official('概率分段保真', cohort, ns.device, ns.batch_size)
        set_seed(args.seed)
        val = cached_inference(model, args, bundle, identity, 'val', ns.device, out / '中间产物')
        scale = fit_h1_scale(val)
        val_blocks, val_checks = summarize(val, scale)
        val_n = len(np.unique(val['subjects']))
        del val
        test = cached_inference(model, args, bundle, identity, 'test', ns.device, out / '中间产物')
        test_blocks, test_checks = summarize(test, scale)
        result = {**identity, '校准方式': '仅验证集H1拟合标量；围绕q50缩放非对称半宽；H2–32保持',
                  '正式协议是否改变': False, '名义覆盖率': 0.8, 'H1宽度系数': scale,
                  '验证被试数': val_n, '测试被试数': len(np.unique(test['subjects'])),
                  'val': val_blocks, 'test': test_blocks,
                  '逐位检查': {'val': val_checks, 'test': test_checks}}
        raw_cov = test_blocks['原始']['coverage']['H1']['mean']
        new_cov = test_blocks['H1校准']['coverage']['H1']['mean']
        result['试点通过'] = bool(abs(new_cov - 0.8) <= 0.05 and abs(new_cov - 0.8) < abs(raw_cov - 0.8)
                                     and all(val_checks.values()) and all(test_checks.values()))
        results[cohort] = result
        (out / f'评价/{cohort}短程校准.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for split, blocks in [('val', val_blocks), ('test', test_blocks)]:
            for view, block in blocks.items():
                for h in range(1, 33):
                    rows.append({'队列': cohort, '划分': split, '口径': view, '时距': h,
                                 'H1宽度系数': scale,
                                 **{metric: block[metric][f'H{h}']['mean'] for metric in block}})
        print(f'[{cohort}] H1缩放={scale:.5f} test覆盖 {raw_cov:.5f}→{new_cov:.5f} 试点通过={result["试点通过"]}', flush=True)
        del model, test
    with (out / '表格/短程校准逐时距指标.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_report(ns.report, results)


def write_report(path: Path, results: dict) -> None:
    lines = ['# 短程 H1 区间校准试点（2026-11-16）', '',
             '当前概率分段保真权重保持不变，仅在各队列验证集拟合 H1 宽度缩放；测试集只评价。此配方未登记为正式输出协议。', '',
             '| 队列 | 验证/测试人数 | H1系数 | 验证覆盖 原始→校准 | 测试覆盖 原始→校准 | 测试H1宽度 原始→校准 | 试点通过 |',
             '|---|---|---|---|---|---|---|']
    for cohort, result in results.items():
        def pair(split, metric):
            return ' → '.join(f'{result[split][view][metric]["H1"]["mean"]:.4f}' for view in ('原始', 'H1校准'))
        lines.append(f'| {cohort} | {result["验证被试数"]}/{result["测试被试数"]} | {result["H1宽度系数"]:.4f} | '
                     f'{pair("val", "coverage")} | {pair("test", "coverage")} | {pair("test", "width")} | {result["试点通过"]} |')
    lines += ['', '验收条件事先写入方案：测试 H1 覆盖距名义 0.8 不超过 0.05，且比未校准更接近名义；'
              '中位数逐位不变、H2–32 逐位不变、分位顺序保持。两队列验证集和测试集的逐位检查均见评价 JSON。', '',
              '校准围绕原 q50 分别缩放左右半宽，因此保留原非对称性和中位数；只修改 H1 端点，'
              '点预测和 H2–32 统计保真按构造不变。此处保留的是原中位数，不将其替换为 P0。', '',
              '覆盖率按锚点内 ROI 平均、被试内锚点平均、跨被试等权计算。'
              '验证集为已有模型选模所用验证集，因此是事后校准试点，并非具有独立校准集保证的 conformal 方法。'
              '当前为单训练 seed、固定队列内标量，跨站点或分布迁移需另行验证；H1与H2之间的区间宽度过渡未作平滑处理。', '',
              '来源与复现：', '',
              '- [预先记录的方案](../方案计划/短程H1区间校准方案.md)',
              '- [HC评价](../../results/模型优化/短程H1区间校准_20261116/评价/HC短程校准.json)',
              '- [MDD评价](../../results/模型优化/短程H1区间校准_20261116/评价/MDD短程校准.json)',
              '- [逐时距表格](../../results/模型优化/短程H1区间校准_20261116/表格/短程校准逐时距指标.csv)', '',
              '```bash', f'python -m analysis.short_interval_calibration --device {results["HC"]["运行设备"]}', '```', '',
              f'本次最终评价使用 {results["HC"]["运行设备"]}。每队列权重均经正式配置 SHA256 与契约校验，'
              '数据位置、固定划分、条件统计量、随机种子均沿用权重元数据；未读取旧模型推理缓存。'
              '含逐锚点预测及被试标识的缓存仅写入被 gitignore 排除的中间产物目录。', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
