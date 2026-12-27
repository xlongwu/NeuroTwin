"""Exact frozen-model demographic counterfactuals on the eight-anchor test cohorts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.mechanism_audit import OUT, ROLES, DEMO, write_table, subject_summary
from analysis.mechanistic_features import mapped_condition
from analysis.official_inference import (
    OFFICIAL_NAME,
    load_registered,
    registered_target_loader,
)
from main import forecast_batch
from utils.condition_schema import ConditionStats, schema_for


@contextmanager
def reuse_history(model):
    """Only for repeated eval forwards on exactly the same history batch.

    The encoder, multiscale and phase pathways and CPM history memory do not
    consume conditions. Cache their original method results for this batch.
    The FiLM, CPM loops and covariance head still execute for every intervention.
    """

    def once(method):
        result = []

        def forward(*args, **kwargs):
            if not result:
                result.append(method(*args, **kwargs))
            return result[0]

        return forward

    methods = [
        (model, '_encode_with_signed'),
        (model.multiscale_encoder, 'forward'),
        (model.phase_forecast, 'forward'),
        (model.cpm_head.dynamic_adapter, 'forward'),
    ]
    methods.extend(
        (layer['attn'].kv_proj, 'forward') for layer in model.cpm_head.layers
    )
    with ExitStack() as stack:
        for module, name in methods:
            stack.enter_context(
                patch.object(module, name, new=once(getattr(module, name)))
            )
        yield


def training_levels(owner, condition_stats):
    table = owner.base_dataset.condition_table
    values, valid = table.align(owner.train_subjects)
    names = [spec.name for spec in table.specs]
    levels = {}
    for field, q in [
        ('Age', [0.1, 0.3, 0.5, 0.7, 0.9]),
        ('education', [0.1, 0.5, 0.9]),
    ]:
        j = names.index(field)
        levels[field] = np.unique(
            np.quantile(values[valid[:, j].astype(bool), j], q)
        ).tolist()
    levels['Sex'] = list(condition_stats.get('Sex').codes)
    if len(levels['Sex']) != 2:
        raise ValueError(
            'Binary sex intervention requires two observed training categories'
        )
    return levels


def set_field(condition, st, name, value):
    j = [spec.name for spec in st.specs].index(name)
    out = {key: t.clone() for key, t in condition.items()}
    n = len(out['cond_z'])
    values = np.zeros((n, st.k))
    mask = np.zeros_like(values, dtype=np.uint8)
    values[:, j] = value
    mask[:, j] = 1
    z, code = st.encode(values, mask)
    device = out['cond_z'].device
    out['cond_z'][:, j] = torch.as_tensor(z[:, j], device=device)
    out['cond_code'][:, j] = torch.as_tensor(code[:, j], device=device)
    out['cond_mask'][:, j] = 1
    return out


def measurements(mu, aux):
    lr = aux['L'].float().square().sum(-1)
    var = lr + aux['sigma'].float().square()
    return {
        'SVR': (lr / var.clamp_min(1e-12)).mean(1),
        '预测方差': var.mean(1),
        '振子主频Hz': aux['freq_z_hz'],
        '均值': mu.mean(-1),
    }


def interval(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (len(v), float('nan'), float('nan'), float('nan'))
    m = v.mean()
    ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return len(v), m, m - ci, m + ci


@torch.inference_mode()
def run_cell(source, target, ns):
    model, args, bundle, identity = load_registered(
        OFFICIAL_NAME, source, ns.device, ns.batch_size, data_root=ns.data_root
    )
    st = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    loader, _, owner, _, target_bundle = registered_target_loader(
        OFFICIAL_NAME, target, 'test', ns.batch_size, data_root=ns.data_root
    )
    if target == 'HC':
        hc_owner = owner
    else:
        _, _, hc_owner, _, _ = registered_target_loader(
            OFFICIAL_NAME, 'HC', 'test', ns.batch_size, data_root=ns.data_root
        )
    levels = training_levels(hc_owner, st)
    torch.set_num_threads(ns.threads)
    atlas = load_analysis_atlas(ns.data_root / 'AAL116.xlsx')
    networks = atlas['对应网络'].astype(str).to_numpy()
    rois = atlas['micro命名'].to_numpy(str)
    table = owner.base_dataset.condition_table
    device = torch.device(ns.device)
    fields = ['Age', 'Sex', 'education']
    ids = []
    observed = defaultdict(list)
    deltas = defaultdict(list)
    for k, batch in enumerate(loader):
        x, y, mask, *_ = forecast_batch(batch, device)
        if not torch.all(mask > 0):
            raise ValueError('Incomplete test anchor')
        ids.extend(map(str, batch['subj_id']))
        baseline = mapped_condition(batch['subj_id'], table, st, DEMO, device)
        with reuse_history(model):
            mu, aux = model(x, condition=baseline)
            ref = measurements(mu, aux)
            for name, value in ref.items():
                observed[name].append(value.cpu().numpy())
            for field in fields:
                for value in levels[field]:
                    c = set_field(baseline, st, field, value)
                    p, a = model(x, condition=c)
                    measurements_cf = measurements(p, a)
                    for name, arr in measurements_cf.items():
                        deltas[field, value, name].append(
                            (arr - ref[name]).cpu().numpy()
                        )
                    deltas[field, value, '均值绝对变化'].append(
                        (p - mu).abs().mean(-1).cpu().numpy()
                    )
        if k == 0:
            # Numerically verify the shortcut against ordinary uncached execution.
            plain_p, plain_a = model(x, condition=c)
            torch.testing.assert_close(plain_p, p)
            for name in ('L', 'sigma', 'rho_z', 'freq_z_hz'):
                torch.testing.assert_close(plain_a[name], a[name])
        if (k + 1) % 8 == 0 or k + 1 == len(loader):
            print(f'I2 {source}->{target}: {k+1}/{len(loader)}', flush=True)
    unique = np.unique(ids)
    native, valid = table.align(unique)
    names = [spec.name for spec in table.specs]
    baseline_subjects = {
        name: subject_summary(ids, np.concatenate(v))[0] for name, v in observed.items()
    }
    delta_subjects = {
        key: subject_summary(ids, np.concatenate(v))[0] for key, v in deltas.items()
    }
    rows, roi_rows, direction_rows = [], [], []
    regions = [('全脑', np.ones(len(rois), bool))] + [
        (net, networks == net) for net in sorted(set(networks))
    ]
    for (field, value, name), v in delta_subjects.items():
        masks = [('全脑', np.ones(v.shape[1], bool))] if name == '振子主频Hz' else regions
        for region, sel in masks:
            # Trace is a sum of marginal variances; SVR/mean are ROI averages.
            vector = v[:, sel].sum(1) if name == '预测方差' else v[:, sel].mean(1)
            n, m, lo, hi = interval(vector)
            rows.append(
                dict(
                    权重=source,
                    队列=target,
                    字段=field,
                    干预值=value,
                    指标=name,
                    网络=region,
                    n=n,
                    变化=m,
                    下限=lo,
                    上限=hi,
                )
            )
    for field in fields:
        j = names.index(field)
        available = valid[:, j].astype(bool)
        low, high = levels[field][0], levels[field][-1]
        for name in baseline_subjects:
            change = (
                delta_subjects[field, high, name] - delta_subjects[field, low, name]
            )
            if field == 'Sex':
                # Endpoint difference estimates the common high-minus-low effect.
                # The observed-to-opposite flip is a separate signed paired contrast.
                flip = np.where(
                    (native[:, j] == low)[:, None],
                    delta_subjects[field, high, name],
                    delta_subjects[field, low, name],
                )
                flip[~available] = np.nan
                for region, sel in (
                    [('全脑', np.ones(change.shape[1], bool))]
                    if name == '振子主频Hz'
                    else regions
                ):
                    v = flip[:, sel].sum(1) if name == '预测方差' else flip[:, sel].mean(1)
                    n, m, lo, hi = interval(v)
                    rows.append(
                        dict(
                            权重=source,
                            队列=target,
                            字段=field,
                            干预值='observed_flip',
                            指标=name,
                            网络=region,
                            n=n,
                            变化=m,
                            下限=lo,
                            上限=hi,
                        )
                    )
            real = baseline_subjects[name]
            labels = (
                [f'Mode {i+1}' for i in range(change.shape[1])]
                if name == '振子主频Hz'
                else rois
            )
            for k, label in enumerate(labels):
                n, m, lo, hi = interval(change[:, k])
                r, p = stats.spearmanr(native[available, j], real[available, k])
                roi_rows.append(
                    dict(
                        权重=source,
                        队列=target,
                        字段=field,
                        低值=low,
                        高值=high,
                        指标=name,
                        位置=label,
                        n=n,
                        端点变化=m,
                        下限=lo,
                        上限=hi,
                        真实横断面rho=r,
                        真实p=p,
                        方向一致=bool(np.sign(m) == np.sign(r)),
                    )
                )
            selectors = (
                [('全脑', np.ones(change.shape[1], bool))]
                if name == '振子主频Hz'
                else regions
            )
            for region, sel in selectors:
                cf = change[:, sel].sum(1) if name == '预测方差' else change[:, sel].mean(1)
                real_region = (
                    real[:, sel].sum(1) if name == '预测方差' else real[:, sel].mean(1)
                )
                n, m, lo, hi = interval(cf[available])
                r, p = stats.spearmanr(native[available, j], real_region[available])
                direction_rows.append(
                    dict(
                        权重=source,
                        队列=target,
                        字段=field,
                        指标=name,
                        网络=region,
                        n=n,
                        端点变化=m,
                        下限=lo,
                        上限=hi,
                        真实横断面rho=r,
                        真实p=p,
                        方向一致=bool(np.sign(m) == np.sign(r)),
                    )
                )
    ns.work_dir.mkdir(exist_ok=True, parents=True)
    for suffix, records in [
        ('responses', rows),
        ('roi', roi_rows),
        ('direction', direction_rows),
    ]:
        pd.DataFrame(records).to_csv(
            ns.work_dir / f'demographic-{source}-{target}-{suffix}.csv', index=False
        )
    protocol = dict(
        权重=identity['权重SHA256'],
        划分=target_bundle['split_hash'],
        锚点数=len(ids),
        被试数=len(unique),
        条件口径=DEMO,
        训练分位点=levels,
        分位参照='HC训练集',
        设备=ns.device,
    )
    (ns.work_dir / f'demographic-{source}-{target}.json').write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2)
    )


def summarize(ns):
    for suffix, name in [
        ('responses', 'I2_人口学反事实响应'),
        ('roi', 'I2_人口学敏感脑区'),
        ('direction', 'I2_人口学方向一致性'),
    ]:
        frame = pd.concat(
            [
                pd.read_csv(ns.work_dir / f'demographic-{s}-{t}-{suffix}.csv')
                for s in ROLES
                for t in ROLES
            ],
            ignore_index=True,
        )
        write_table(ns.out_dir, name, frame)
    protocols = [
        json.loads((ns.work_dir / f'demographic-{s}-{t}.json').read_text())
        for s in ROLES
        for t in ROLES
    ]
    (ns.out_dir / '说明').mkdir(parents=True, exist_ok=True)
    (ns.out_dir / '说明/人口学反事实协议.json').write_text(
        json.dumps(protocols, ensure_ascii=False, indent=2)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=OUT)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='cpu')
    p.add_argument('--cell', nargs=2, choices=ROLES)
    p.add_argument('--summary', action='store_true')
    ns = p.parse_args()
    if ns.summary:
        summarize(ns)
    elif ns.cell is None:
        p.error('--cell SOURCE TARGET is required for inference')
    else:
        run_cell(*ns.cell, ns)


if __name__ == '__main__':
    main()
