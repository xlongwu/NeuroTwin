"""Within-scan repeatability and AAL network dependence of the joint model."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.joint_forecast import subject_values
from analysis.pathology_dynamics import icc_absolute
from model import load_joint_checkpoint
from train.forecast_metrics import STAGES, STAGE_LABELS
from train.joint_forecast import point


@torch.no_grad()
def reliability_rows(model, cache, cohort):
    indices = defaultdict(list)
    for idx, subject in enumerate(cache['subjects']):
        indices[subject].append(idx)
    pairs = []
    for anchors in indices.values():
        first = min(anchors, key=cache['cutoffs'].__getitem__)
        last = max(anchors, key=cache['cutoffs'].__getitem__)
        if cache['cutoffs'][last] - cache['cutoffs'][first] >= 64:
            pairs.append((first, last))
    if len(pairs) < 3:
        raise ValueError(f'{cohort} 非重叠历史窗配对不足')
    profile = model.dynamics.profile(cache['history'][torch.tensor(pairs)])
    correction = model.dynamics.adjustments(profile)
    rows = []
    for name, data in (('历史幅度', profile[..., 0, :]), ('历史lag1', profile[..., 1, :]),
                       ('个体载荷修正', correction[..., 0, :]),
                       ('个体阻尼修正', correction[..., 1, :])):
        for factor, icc in enumerate(icc_absolute(data.numpy()), 1):
            rows.append(dict(队列=cohort, 特征=name, 因子=factor, 有效配对人数=len(pairs),
                             划分总人数=len(indices), ICC=float(icc) if math.isfinite(icc) else '',
                             达到0点5=bool(icc >= .5)))
    return rows


def edge_groups(networks, seed):
    first, second = torch.triu_indices(len(networks), len(networks), 1)
    within = np.asarray(networks)[first.numpy()] == np.asarray(networks)[second.numpy()]
    rng = np.random.default_rng(seed)
    for name, eligible in (('网络内', within), ('网络间', ~within)):
        available = np.flatnonzero(eligible)
        indices = np.sort(rng.choice(available, size=min(len(available), 128), replace=False))
        yield name, (first[indices], second[indices])


@torch.no_grad()
def network_rows(model, cache, cohort, groups, samples, seed):
    metrics = defaultdict(list)
    for idx in torch.arange(len(cache['subjects'])).split(32):
        center = point(model, cache, idx, 'cpu')
        dist = model.dynamics(center, model.dynamics.profile(cache['history'][idx]))
        truth = cache['target'][idx]
        for name, independent in (('个体联合', False), ('边际相同独立', True)):
            generator = torch.Generator().manual_seed(seed + int(idx[0]))
            trajectories = dist.sample(samples, generator, independent=independent)
            for network, (first, second) in groups:
                observed = (truth[:, first] - truth[:, second]).abs().sqrt()
                predicted = (trajectories[:, :, first] - trajectories[:, :, second]).abs().sqrt().mean(0)
                per_step = (observed - predicted).square().mean(1)
                values = torch.stack([per_step[:, start:end].mean(-1) for start, end in STAGES], -1)
                metrics[name, network].append(values.numpy())
    rows = []
    for (name, network), parts in metrics.items():
        averages = subject_values(np.concatenate(parts), cache['subjects'])
        pair_count = len(dict(groups)[network][0])
        for stage, means in zip(STAGE_LABELS, averages.T):
            rows.append(dict(队列=cohort, 模型=name, 边类型=network, 阶段=stage,
                             ROI对数=pair_count, 人数=len(means), 变差分数=float(means.mean())))
    return rows


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--atlas', type=Path, help='项目指定 AAL116.xlsx，提供时另评网络内外变差分数')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, _, _ = load_joint_checkpoint(args.run / 'joint_best.pt')
    reliability, networks = [], []
    groups = None
    if args.atlas is not None:
        groups = tuple(edge_groups(load_analysis_atlas(args.atlas)['对应网络'], 2024))
    for cohort in ('HC', 'MDD'):
        cache = torch.load(args.run / '中间产物' / f'{cohort}_test.pt', map_location='cpu',
                           weights_only=True, mmap=True)
        reliability.extend(reliability_rows(model, cache, cohort))
        if groups is not None:
            networks.extend(network_rows(model, cache, cohort, groups, 24, 2024))
    destination = args.run / '评价'
    write_rows(destination / '非重叠历史窗个体参数信度.csv', reliability)
    if networks:
        write_rows(destination / '网络内外变差分数.csv', networks)


if __name__ == '__main__':
    main()
