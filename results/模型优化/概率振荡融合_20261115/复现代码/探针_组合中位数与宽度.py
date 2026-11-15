# coding=utf-8
"""只读探针：P0 点预测作 median + 概率臂半宽，检验"统计保真 + 校准区间"能否同时成立。

不训练、不改配置、不改权重；仅在同一测试集锚点上组合两个既有臂的输出：
    lo/hi = P0点预测 ∓ (q90-q10)/2，median = P0点预测
组合前逐锚点校验 subjects/target/anchor/mask 完全一致，否则直接报错（不静默兜底）。
统计保真按构造等于 P0对照；本探针只回答覆盖率与宽度是否仍达标。

用法（仓库根目录，三臂训练完成后）：
    python results/模型优化/概率振荡融合_20261115/复现代码/探针_组合中位数与宽度.py --device cuda:1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]

P0_ARM = ROOT / 'results/模型优化/长程P1半自回归_20261114'
PROB_ARMS = [('纯概率', ROOT / 'results/模型优化/长程概率预测_20261114', '概率'),
             ('概率振荡', EXP, '概率振荡')]
COHORTS = [('HC', 'base_best.pt'), ('MDD', 'finetuned_best.pt')]
LABELS = [f'H{i}' for i in range(1, 33)]


def infer(rel, device):
    from analysis import next_point_eval as npe
    from model import load_model_checkpoint
    from utils.common import set_seed
    set_seed(2024)
    model, args, bundle = load_model_checkpoint(str(rel), device)
    args.data_root = str(ROOT / args.data_root)
    loader, _, _ = npe.build_next_point_loader(args, 'test', condition_bundle=bundle)
    return npe.run_inference(model, loader, torch.device(device))


def assert_aligned(ref, other):
    if not np.array_equal(ref['subjects'], other['subjects']):
        raise ValueError('两臂被试顺序不一致，无法逐锚点组合')
    for key in ('target', 'anchor'):
        if not np.allclose(ref[key], other[key], atol=1e-6):
            raise ValueError(f'两臂 {key} 不一致，无法逐锚点组合')
    if not np.array_equal(ref['mask'], other['mask']):
        raise ValueError('两臂 mask 不一致，无法逐锚点组合')


def stage(agg, metric, lo, hi):
    return float(np.nanmean([agg[metric][f'H{h}']['mean'] for h in range(lo, hi + 1)]))


def main():
    from analysis import next_point_eval as npe
    from analysis.probabilistic_eval import interval_metrics
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--cohorts', default='HC,MDD')
    ns = parser.parse_args()
    (EXP / '表格').mkdir(parents=True, exist_ok=True)
    (EXP / '评价').mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, best in COHORTS:
        if cohort not in ns.cohorts.split(','):
            continue
        p0 = infer(P0_ARM / f'对照_{cohort}' / best, ns.device)
        for arm, arm_root, prefix in PROB_ARMS:
            ckpt = arm_root / f'{prefix}_{cohort}' / best
            if not ckpt.is_file():
                raise SystemExit(f'缺少权重 {ckpt}（请先完成训练）')
            q = infer(ckpt, ns.device)
            assert_aligned(p0, q)
            half = (q['pred'][..., 2] - q['pred'][..., 0]) / 2.0
            comb = np.stack([p0['pred'] - half, p0['pred'], p0['pred'] + half], axis=-1)
            agg = npe.aggregate_columns(interval_metrics(comb, q['target'], q['mask']),
                                        q['subjects'], LABELS)
            own = npe.aggregate_columns(interval_metrics(q['pred'], q['target'], q['mask']),
                                        q['subjects'], LABELS)
            row = dict(队列=cohort, 宽度来源=arm,
                       组合_cov_H17_32=stage(agg, 'coverage', 17, 32),
                       组合_cov_H1=agg['coverage']['H1']['mean'],
                       组合_cov_H32=agg['coverage']['H32']['mean'],
                       组合_width_H1=agg['width']['H1']['mean'],
                       组合_width_H32=agg['width']['H32']['mean'],
                       组合_增宽倍数=agg['width']['H32']['mean'] / agg['width']['H1']['mean'],
                       组合_medianMAE_H17_32=stage(agg, 'median_mae', 17, 32),
                       原臂_cov_H17_32=stage(own, 'coverage', 17, 32),
                       原臂_增宽倍数=own['width']['H32']['mean'] / own['width']['H1']['mean'])
            rows.append(row)
            payload = dict(protocol=dict(kind='read_only_combination', split='test',
                                         median_source=str(P0_ARM / f'对照_{cohort}' / best),
                                         width_source=str(ckpt), nominal_coverage=0.8,
                                         aggregation='per anchor → within subject mean → equal subject mean'),
                           summary=row, interval_metrics=agg)
            (EXP / '评价' / f'组合探针_{cohort}_{arm}.json').write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'[{cohort}/{arm}] 组合 cov H17–32={row["组合_cov_H17_32"]:.4f}'
                  f'（原臂 {row["原臂_cov_H17_32"]:.4f}）'
                  f' 增宽={row["组合_增宽倍数"]:.3f}×（原臂 {row["原臂_增宽倍数"]:.3f}×）', flush=True)
    path = EXP / '表格' / '组合探针汇总.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'[表格] {path}')


if __name__ == '__main__':
    main()