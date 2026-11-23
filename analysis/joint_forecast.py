"""Held-out short-point, marginal and joint-trajectory evaluation."""
from collections import defaultdict
import csv
import json
import math

import numpy as np
import torch

from main import condition_batch
from model import ROOT, load_model_checkpoint, load_model_config, verify_checkpoint_hash
from train.forecast_metrics import STAGES, STAGE_LABELS, h32_stage_metrics, horizon_metrics
from train.losses import fc_pattern_pcc
from train.joint_forecast import COHORT, MODES, take, point
from utils.condition_schema import ConditionStats, schema_for


def variogram_pairs(rois, device):
    """Fixed spatial edges and temporal lags, registered before evaluation."""
    roi = torch.arange(rois, device=device)
    for lag in (1, 2, 4, 8):
        start = torch.arange(32 - lag, device=device)
        yield ((roi[:, None] * 32 + start).flatten(),
               (roi[:, None] * 32 + start + lag).flatten())
    adjacent = roi[roi.remainder(2) == 0]
    for first, second in ((adjacent, adjacent + 1), (roi, (roi + 39) % rois)):
        time = torch.arange(32, device=device)
        yield ((first[:, None] * 32 + time).flatten(),
               (second[:, None] * 32 + time).flatten())


def variogram_score(samples, truth):
    """Power-0.5 variogram loss, separately averaged over time and space."""
    samples, truth = samples.flatten(-2), truth.flatten(-2)
    rois = truth.shape[-1] // 32
    scores = []
    for first, second in variogram_pairs(rois, truth.device):
        observed = (truth[:, first] - truth[:, second]).abs().sqrt()
        predicted = (samples[..., first] - samples[..., second]).abs().sqrt().mean(0)
        scores.append((observed - predicted).square().mean(-1))
    return {'时序变差分数': torch.stack(scores[:4], -1).mean(-1),
            '空间变差分数': torch.stack(scores[4:], -1).mean(-1)}


def segment_metrics(values):
    return torch.stack([values[:, low:high].mean(-1) for low, high in STAGES], -1)


def add_point(result, pred, target, keep=('mae', 'temporal_pcc', 'std_ratio', 'fc_pcc',
                                           'acf1_error', 'psd_shape_pcc', 'delta_mae'), anchor=None):
    mask = torch.ones_like(target[:, 0], dtype=torch.bool)
    computed = h32_stage_metrics(pred.contiguous(), target, mask, anchor)
    for name in keep:
        result[name] = computed[name]
    return result


def add_marginals(result, quantiles, target):
    lo, _, hi = quantiles.unbind(-1)
    q = quantiles.new_tensor([.1, .5, .9])
    err = target[..., None] - quantiles
    interval = hi - lo + 10 * ((lo - target).relu() + (target - hi).relu())
    result.update(coverage=segment_metrics(((target >= lo) & (target <= hi)).float().mean(1)),
                  width=segment_metrics((hi - lo).mean(1)),
                  interval_score=segment_metrics(interval.mean(1)),
                  pinball=segment_metrics(torch.maximum(err * q, err * (q - 1)).mean((1, -1))))


def add_trajectory(result, distribution, samples, truth, hist, *, independent=False):
    anchor = hist[..., -1]
    mask = torch.ones_like(truth[:, 0], dtype=torch.bool)
    aggregate = defaultdict(list)
    keep = ('std_ratio', 'fc_pcc', 'acf1_error', 'psd_shape_pcc', 'log_psd_mae')
    covariances = []
    for sample in samples.unbind(0):
        points = h32_stage_metrics(sample, truth, mask, anchor)
        for key in keep:
            aggregate[key].append(points[key])
        late = sample[..., 16:] - sample[..., 16:].mean(-1, keepdim=True)
        covariances.append(late @ late.transpose(-1, -2) / 16)
    for key, rows in aggregate.items():
        result[f'样本_{key}'] = torch.stack(rows).mean(0)
    if not independent:
        result['联合NLL'] = segment_metrics(distribution.nll(truth))
    vario = variogram_score(samples, truth)
    result.update({k: v.unsqueeze(-1) for k, v in vario.items()})
    covariance = torch.stack(covariances).mean(0)
    denom = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).sqrt()
    predicted = covariance / (denom[..., None] * denom[:, None, :])
    centered = truth[..., 16:] - truth[..., 16:].mean(-1, keepdim=True)
    true_sd = centered.square().mean(-1).clamp_min(1e-8).sqrt()
    target_fc = (centered @ centered.transpose(-1, -2) / 16
                 / (true_sd[..., None] * true_sd[:, None, :]))
    i, j = torch.triu_indices(truth.shape[1], truth.shape[1], offset=1, device=truth.device)
    p, t = predicted[:, i, j], target_fc[:, i, j]
    p, t = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
    r = (p * t).sum(-1) / (p.square().sum(-1) * t.square().sum(-1)).sqrt().clamp_min(1e-8)
    result['H17_32共变匹配'] = r[:, None]


@torch.no_grad()
def baseline_predictions(name, mode, owner, split, args, data):
    cfg = load_model_config(ROOT / 'configs/neurotwin_probabilistic.json' if name == '现行概率' else None)
    weight = cfg['weights'][mode]
    path = ROOT / weight['path']
    verify_checkpoint_hash(path, weight['sha256'])
    model, saved, bundle = load_model_checkpoint(path, args.device)
    file = f'Rest-meta-MDD-V1V2-Merged-{COHORT[mode]}.xlsx'
    from utils.dataloader import load_condition_table
    table = load_condition_table(args.data_root, file, saved.condition_group)
    stats = ConditionStats.from_dict(schema_for(saved.condition_group), bundle['stats'])
    subjects, predictions = data['subjects'], []
    for idx in torch.arange(len(subjects)).split(args.cache_batch):
        history, = take(data, idx, args.device, 'history')
        values, mask = table.align([subjects[i] for i in idx.tolist()])
        z, codes = stats.encode(values, mask)
        batch = dict(cond_z=torch.from_numpy(z), cond_code=torch.from_numpy(codes),
                     cond_mask=torch.from_numpy(mask.astype(np.float32)))
        predictions.append(model(history.unsqueeze(2), condition=condition_batch(batch, args.device))[0].cpu())
    return torch.cat(predictions)


def subject_values(metrics, subjects):
    grouped = defaultdict(list)
    for idx, sid in enumerate(subjects):
        grouped[sid].append(idx)
    averages = []
    for idx in grouped.values():
        rows = metrics[idx]
        count = np.isfinite(rows).sum(0)
        averages.append(np.divide(np.nansum(rows, axis=0), count,
                                  out=np.full(rows.shape[1], np.nan), where=count > 0))
    return np.stack(averages)


def finite(value):
    return float(value) if math.isfinite(value) else None


def summarize_pair(table, distribution, reference, key, subjects, rng):
    observed = subject_values(table[distribution][key], subjects)
    comparator = subject_values(table[reference][key], subjects)
    delta = observed - comparator
    grouped_sites = defaultdict(list)
    for idx, sid in enumerate(dict.fromkeys(subjects)):
        grouped_sites[sid.split('-')[0]].append(idx)
    # Stratified paired bootstrap, one row per subject. Fixed sites are not
    # resampled and the resulting interval is conditional on these sites.
    selected = np.concatenate([rng.choice(indices, size=(1000, len(indices)), replace=True)
                               for indices in grouped_sites.values()], axis=1)
    usable = np.isfinite(delta).any(0)
    estimates = np.full((3, delta.shape[1]), np.nan)
    means = np.nanmean(delta[selected][..., usable], axis=1)
    estimates[0, usable] = np.nanmean(delta[:, usable], 0)
    estimates[1:, usable] = np.nanquantile(means, [.025, .975], axis=0)
    return dict(模型=distribution, 参照=reference, 指标=key, 人数=len(delta),
                差值=estimates[0].tolist(),
                区间下限=estimates[1].tolist(),
                区间上限=estimates[2].tolist())


@torch.no_grad()
def evaluate_training_run(model, owners, args, cache, encode, epochs, *,
                          modes=MODES, point_path_label='冻结P0中心'):
    stage_rows, step_rows, site_rows, pair_rows = [], [], [], []
    gates = {}
    rng = np.random.default_rng(args.seed)
    for split in ('val', 'test'):
        for owner, mode in zip(owners, modes, strict=True):
            data = encode(model, owner, mode, split, cache, args)
            subjects = data['subjects']
            cohort = COHORT[mode]
            baselines = {name: baseline_predictions(name, mode, owner, split, args, data)
                         for name in ('现行P0', '现行概率')}
            all_metrics, steps = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
            for idx in torch.arange(len(subjects)).split(args.cache_batch):
                hist, truth = take(data, idx, args.device, 'history', 'target')
                center = point(model, data, idx, args.device)
                profile = model.dynamics.profile(hist)
                personalized = model.dynamics(center, profile)
                population = model.dynamics(center)
                predictions = {point_path_label: data['point'][idx].to(args.device),
                               '历史均值': hist.mean(-1, keepdim=True).expand_as(truth),
                               '现行P0': baselines['现行P0'][idx].to(args.device),
                               '现行概率': baselines['现行概率'][idx, ..., 1].to(args.device),
                               '联合模型中心': center}
                batch = {}
                for name, pred in predictions.items():
                    batch[name] = add_point({}, pred, truth, anchor=hist[..., -1])
                    for key, val in horizon_metrics(pred, truth, torch.ones_like(truth[:, 0]),
                                                    hist[..., -1]).items():
                        steps[name][key].append(val.cpu().numpy())
                add_marginals(batch['现行概率'], baselines['现行概率'][idx].to(args.device), truth)
                hist_ref = fc_pattern_pcc(hist[..., -16:], truth[..., 16:])
                batch['最近历史FC'] = {'H17_32共变匹配': hist_ref[:, None]}
                for name, dist, independently in (
                    ('个体联合', personalized, False), ('群体联合', population, False),
                    ('边际相同独立', personalized, True)
                ):
                    generator = torch.Generator(device=args.device).manual_seed(args.seed + int(idx[0]))
                    sample = dist.sample(args.samples, generator, independent=independently)
                    batch[name] = {}
                    q = dist.quantiles()
                    add_marginals(batch[name], q, truth)
                    steps[name]['coverage'].append(((truth >= q[..., 0]) & (truth <= q[..., 2]))
                                                   .float().mean(1).cpu().numpy())
                    steps[name]['width'].append((q[..., 2] - q[..., 0]).mean(1).cpu().numpy())
                    add_trajectory(batch[name], dist, sample, truth, hist, independent=independently)
                for name, metrics in batch.items():
                    for key, value in metrics.items():
                        all_metrics[name][key].append(value.cpu().numpy())
            table = {name: {key: np.concatenate(rows) for key, rows in metrics.items()}
                     for name, metrics in all_metrics.items()}
            for name, metrics in table.items():
                for key, rows in metrics.items():
                    values = subject_values(rows, subjects)
                    labels = STAGE_LABELS if values.shape[1] != 1 else ('H17_32' if key.startswith('H17') else 'H1_32',)
                    for stage, column in zip(labels, values.T):
                        valid = np.isfinite(column)
                        if valid.any():
                            stage_rows.append(dict(划分=split, 队列=cohort, 模型=name, 阶段=stage,
                                                   指标=key, 均值=float(column[valid].mean()), 人数=int(valid.sum())))
            for name, metrics in steps.items():
                for key, rows in metrics.items():
                    values = subject_values(np.concatenate(rows), subjects)
                    for h, column in enumerate(values.T, 1):
                        valid = np.isfinite(column)
                        if valid.any():
                            step_rows.append(dict(划分=split, 队列=cohort, 模型=name, 时距=h,
                                                  指标=key, 均值=float(column[valid].mean()), 人数=int(valid.sum())))
            if split == 'test':
                for name, other, keys in (
                    ('个体联合', '边际相同独立', ('时序变差分数', '空间变差分数')),
                    ('个体联合', '群体联合', ('联合NLL', 'H17_32共变匹配')),
                    ('个体联合', '最近历史FC', ('H17_32共变匹配',)),
                    ('联合模型中心', '现行P0', ('mae', 'temporal_pcc')),
                ):
                    for key in keys:
                        row = summarize_pair(table, name, other, key, subjects, rng)
                        # H1-only Temporal PCC is undefined.
                        pair_rows.append(dict(队列=cohort, **{
                            k: [finite(x) for x in v] if isinstance(v, list) else v for k, v in row.items()}))
                groups = defaultdict(list)
                for index, sid in enumerate(subjects):
                    groups[sid.split('-')[0]].append(index)
                for site, idx in sorted(groups.items()):
                    subset = [subjects[i] for i in idx]
                    for name, metric, stage in (
                        ('联合模型中心', 'mae', 1), ('现行P0', 'mae', 1),
                        ('个体联合', 'coverage', 3), ('个体联合', '联合NLL', 4),
                        ('群体联合', '联合NLL', 4), ('个体联合', 'H17_32共变匹配', 0),
                        ('群体联合', 'H17_32共变匹配', 0),
                    ):
                        values = subject_values(table[name][metric][idx, stage, None], subset)
                        site_rows.append(dict(队列=cohort, 站点前缀=site, 模型=name, 指标=metric,
                                              阶段=STAGE_LABELS[stage] if metric != 'H17_32共变匹配' else 'H17_32',
                                              人数=len(values), 均值=finite(np.nanmean(values))))
                def average(name, key, stage):
                    return float(subject_values(table[name][key], subjects)[:, stage].mean())
                short = average('联合模型中心', 'mae', 1)
                reference = average('现行P0', 'mae', 1)
                coverage = average('个体联合', 'coverage', 3)
                gates[cohort] = dict(H1到8相对MAE变化=short / reference - 1,
                                     短程保护=short <= 1.05 * reference, 长程覆盖=coverage,
                                     长程校准=abs(coverage-.8) <= .05)
            print(f'[评价] {cohort} {split} {len(set(subjects))} 人 / {len(subjects)} 锚点', flush=True)
    destination = args.out / '评价'
    destination.mkdir(exist_ok=True)
    for filename, records in (('分阶段指标.csv', stage_rows), ('逐时距指标.csv', step_rows),
                              ('测试集分站点指标.csv', site_rows)):
        with (destination / filename).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = dict(阶段权重=epochs, 测试护栏=gates, 配对差值=pair_rows,
                   测试集身份='清洗后固定留出开发对照，沿用已被研究使用的被试划分',
                   变差选边='按 AAL 列序的预定邻接对与循环错位对，以及同 ROI 的 1/2/4/8 TR 时滞')
    (destination / '联合训练评估汇总.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'[完成] {destination}', flush=True)
