"""Frozen probabilistic baseline mechanism audit, using the registered independent eight-anchor test splits."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch

from analysis.mechanistic_features import mapped_condition
from analysis.official_inference import (
    OFFICIAL_NAME,
    load_registered,
    registered_target_loader,
)
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from main import forecast_batch
from model import ROOT
from models.phase_forecast import LocalGlobalPhaseForecast
from models.probabilistic import DEFAULT_SAMPLE_SEED, reparameterized_complex_ar1_sample
from train.forecast_metrics import sample_long_horizon_metrics
from train.prob_losses import low_rank_gaussian_nll_per_horizon
from utils.condition_schema import ConditionStats, schema_for

OUT = ROOT / 'results/V8机制与可解释性分析'
ARCHIVE = ROOT / '废弃方案与文件/results/正式可解释与病理分析'
ROLES = ('HC', 'MDD')
DEMO = '仅共享人口学'


def write_table(out: Path, name: str, rows) -> None:
    folder = out / '表格'
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / f'{name}.csv', index=False, encoding='utf-8-sig')


@torch.no_grad()
def export_parameters(out: Path, data_root: Path) -> None:
    models = {
        role: load_registered(OFFICIAL_NAME, role, 'cpu', data_root=data_root)[0]
        for role in ROLES
    }
    init_phase = LocalGlobalPhaseForecast()
    rows, deltas = [], []
    for role, model in models.items():

        def add(parameter, values):
            for index, value in np.ndenumerate(values.detach().cpu().numpy()):
                rows.append(
                    dict(
                        权重=role,
                        参数=parameter,
                        索引='-'.join(str(i + 1) for i in index),
                        值=float(value),
                    )
                )

        add('lambda', model.sc_prior.lambda_logit.sigmoid())
        add(
            'delta_scale_softplus',
            torch.nn.functional.softplus(model.sc_prior.delta_scale),
        )
        for j, block in enumerate(model.blocks, 1):
            add(f'block{j}_beta', block.attn_roi.beta)
            add(f'block{j}_beta_sign', block.attn_roi.beta_sign)
        loop = model.cpm_head.loop_core
        add('loop_beta', loop.beta_steps)
        add('loop_beta_sign', loop.beta_sign_steps)
        add('graph_horizon_gate', 2 * loop.graph_horizon_logits.sigmoid())
        add('alpha', model._horizon_alpha_buf.flatten())
        add('wavelet_freq_Hz', model.phase_forecast.physical_frequencies_hz())
        add('wavelet_scale_sec', model.phase_forecast.physical_scales_sec())
        add('wavelet_init_freq_Hz', init_phase.physical_frequencies_hz())
        add('wavelet_init_scale_sec', init_phase.physical_scales_sec())
        rz, ru = model.cov_head.rho_values()
        add('rho_z_base', rz)
        add('rho_u', ru)
        add('freq_z_base_Hz', model.cov_head.freq_values())
    hc, mdd = (dict(model.named_parameters()) for model in models.values())
    groups = defaultdict(list)
    for name in hc.keys() & mdd.keys():
        if hc[name].shape != mdd[name].shape:
            continue
        parts = name.split('.')
        group = (
            '.'.join(parts[:2])
            if parts[0] in ('blocks', 'cov_head', 'cpm_head', 'conditioner')
            else parts[0]
        )
        groups[group].append(name)
    for group, names in sorted(groups.items()):
        a = torch.cat([hc[k].detach().double().flatten() for k in sorted(names)])
        b = torch.cat([mdd[k].detach().double().flatten() for k in sorted(names)])
        deltas.append(
            dict(
                模块=group,
                参数数=a.numel(),
                HC范数=a.norm().item(),
                MDD范数=b.norm().item(),
                相对偏移=(b - a).norm().item() / a.norm().item()
                if a.norm() > 0
                else np.nan,
                余弦相似度=torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
            )
        )
    for role, own, other in [('HC', hc, mdd), ('MDD', mdd, hc)]:
        for name in sorted(own.keys() - other.keys()):
            deltas.append(dict(模块=name, 参数数=own[name].numel(), 新增权重=role))
    write_table(out, 'M1_内部结构参数', rows)
    write_table(out, 'M2_模块权重偏移', deltas)


def horizon_permutation(
    samples: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Permute whole ROI vectors independently at every anchor and horizon."""
    b, s, f, h = samples.shape
    order = torch.rand((b, s, h), generator=generator, device=samples.device).argsort(
        dim=1
    )
    return samples.gather(1, order[:, :, None, :].expand(b, s, f, h))


def temporal_metrics(samples, mu, target, mask, history):
    # Same p=0.5 temporal variogram as train.prob_losses, without computing the unused spatial term.
    h = target.shape[-1]
    i, j = torch.triu_indices(h, h, 1, device=target.device)
    parts = []
    for start in range(0, len(i), 64):
        a, b = i[start : start + 64], j[start : start + 64]
        pred = ((samples[..., a] - samples[..., b]).square() + 1e-8).pow(0.25).mean(1)
        real = ((target[..., a] - target[..., b]).square() + 1e-8).pow(0.25)
        parts.append((pred - real).square().mean(1))
    vs = torch.cat(parts, dim=-1).mean(-1)
    resid = samples - mu[:, None]
    resid = resid - resid.mean(-1, keepdim=True)
    acf = (
        (resid[..., 1:] * resid[..., :-1]).sum(-1)
        / resid.square().sum(-1).clamp_min(1e-12)
    ).mean((1, 2))
    true_resid = target - mu
    true_resid -= true_resid.mean(-1, keepdim=True)
    true_acf = (
        (true_resid[..., 1:] * true_resid[..., :-1]).sum(-1)
        / true_resid.square().sum(-1).clamp_min(1e-12)
    ).mean(1)
    net = sample_long_horizon_metrics(samples, target, mask, history)
    q = torch.quantile(
        samples, torch.tensor([0.05, 0.95], device=samples.device), dim=1
    )
    coverage = ((target >= q[0]) & (target <= q[1])).float().mean((1, 2))
    return dict(
        VS_temporal=vs,
        残差ACF1=acf,
        ACF1误差=(acf - true_acf).abs(),
        PSD_PCC_H17_32=net['sample_psd_shape_pcc_h17_32'],
        dFC_PCC=net['sample_dfc_pattern_pcc'],
        dFC方差比=net['sample_dfc_variability_ratio'],
        经验覆盖率90=coverage,
    )


def marginal_invariance(a, b):
    x, y = a.double().permute(0, 3, 1, 2), b.double().permute(0, 3, 1, 2)
    mx, my = x.mean(2), y.mean(2)
    xc, yc = x - mx[:, :, None], y - my[:, :, None]
    covx = xc.transpose(-1, -2) @ xc / (x.shape[2] - 1)
    covy = yc.transpose(-1, -2) @ yc / (x.shape[2] - 1)
    return torch.stack(
        [
            (mx - my).abs().amax((1, 2)),
            (covx.diagonal(dim1=-2, dim2=-1) - covy.diagonal(dim1=-2, dim2=-1))
            .abs()
            .amax((1, 2)),
            (covx - covy).abs().amax((1, 2, 3)),
        ],
        dim=1,
    )


def prediction_metrics(mu, aux, target):
    L, sigma = aux['L'].float(), aux['sigma'].float()
    lr = L.square().sum(-1)
    eig = torch.linalg.eigvalsh(L.transpose(-1, -2) @ L).clamp_min(0)
    p = eig / eig.sum(-1, keepdim=True).clamp_min(1e-12)
    nll, _ = low_rank_gaussian_nll_per_horizon(mu, target, L, sigma, per_dim=True)
    return dict(
        MAE=(mu - target).abs().mean((1, 2)),
        NLL=nll.mean(-1),
        SVR=(lr / (lr + sigma.square()).clamp_min(1e-12)).mean((1, 2)),
        低秩有效秩=(-((p * p.clamp_min(1e-12).log()).sum(-1))).exp().mean(-1),
        振子主频Hz=aux['freq_z_hz'].mean(-1),
    )


def subject_summary(ids, values):
    _, cube = anchor_cube(np.asarray(ids), np.asarray(values))
    means = cube.mean(1)
    return means, icc_absolute(cube)


@torch.inference_mode()
def run_cell(source, target, ns):
    model, args, bundle, identity = load_registered(
        OFFICIAL_NAME, source, ns.device, ns.batch_size, data_root=ns.data_root
    )
    torch.set_num_threads(ns.threads)
    loader, _, owner, _, target_bundle = registered_target_loader(
        OFFICIAL_NAME, target, 'test', ns.batch_size, data_root=ns.data_root
    )
    table = owner.base_dataset.condition_table
    st = ConditionStats.from_dict(schema_for(args.condition_group), bundle['stats'])
    device = torch.device(ns.device)
    gen = torch.Generator(device=device).manual_seed(DEFAULT_SAMPLE_SEED)
    permutation_gen = torch.Generator(device=device).manual_seed(
        DEFAULT_SAMPLE_SEED + 1
    )
    metrics, representations, ids, invariance = (
        defaultdict(list),
        defaultdict(list),
        [],
        [],
    )
    captured = {}

    def hook(name):
        def capture(module, inp, output):
            captured[name] = output.mean(2).flatten(1).float().cpu().numpy()

        return capture

    handles = [
        block.register_forward_hook(hook(f'Block {i+1}'))
        for i, block in enumerate(model.blocks)
    ]
    handles.append(model.cov_head.mlp.register_forward_hook(hook('Cov head')))
    for k, batch in enumerate(loader):
        x, y, mask, *_ = forecast_batch(batch, device)
        if not torch.all(mask > 0):
            raise ValueError('Incomplete test anchor')
        cond = mapped_condition(batch['subj_id'], table, st, DEMO, device)
        paired_gen = torch.Generator(device=device)
        paired_gen.set_state(gen.get_state())
        mu, aux = model(
            x,
            condition=cond,
            return_tokens=True,
            return_future_features=True,
            num_samples=24,
            generator=gen,
        )
        captured['Future'] = (
            aux['future_features'].mean(2).flatten(1).float().cpu().numpy()
        )
        for name, value in captured.items():
            representations[name].append(value)
        ids.extend(map(str, batch['subj_id']))
        for name, value in prediction_metrics(mu, aux, y).items():
            metrics[(DEMO, name)].append(value.cpu().numpy())
        # Actual data-dependent quantities, before any conditional intervention.
        gate = aux['oscillation_gate'].mean(1)
        metrics[(DEMO, 'correction_gate')].append(gate.cpu().numpy())
        for name in ('rho_z', 'freq_z_hz'):
            metrics[(DEMO, name)].append(aux[name].cpu().numpy())
        graph = model.sc_prior
        grid = x if model.rev_norm is None else model.rev_norm(x, 'norm')[0]
        z = graph.node_norm(grid[:, :, 0])
        da = graph.dp(z) @ graph.dq(z).transpose(-1, -2) / (graph.delta_rank**0.5)
        da = (
            (da + da.transpose(-1, -2))
            * 0.5
            * torch.nn.functional.softplus(graph.delta_scale)
        )
        metrics[(DEMO, 'delta_A_RMS')].append(
            da.square().mean((1, 2)).sqrt().cpu().numpy()
        )
        samples = aux['samples']
        shuffled = horizon_permutation(samples, permutation_gen)
        real = reparameterized_complex_ar1_sample(
            mu,
            aux['L'],
            aux['sigma'],
            aux['rho_z'],
            aux['rho_u'],
            None,
            24,
            generator=paired_gen,
        )
        invariance.append(marginal_invariance(samples, shuffled).cpu().numpy())
        for condition, s in [('原始采样', samples), ('跨时距置换', shuffled), ('实AR1', real)]:
            for name, value in temporal_metrics(
                s, mu, y, mask, x[:, :, 0, -32:]
            ).items():
                metrics[(condition, name)].append(value.cpu().numpy())
        if source == target == 'MDD':
            for view in ('屏蔽评分', '完整条件_描述性'):
                c = mapped_condition(batch['subj_id'], table, st, view, device)
                p, a = model(x, condition=c)
                for name, value in prediction_metrics(p, a, y).items():
                    metrics[(view, name)].append(value.cpu().numpy())
        if (k + 1) % 16 == 0 or k + 1 == len(loader):
            print(f'M1/M2 {source}->{target}: {k+1}/{len(loader)}', flush=True)
    for handle in handles:
        handle.remove()
    rows = []
    for (view, name), chunks in metrics.items():
        values = np.concatenate(chunks)
        means, icc = subject_summary(ids, values)
        if means.ndim == 1:
            means = means[:, None]
        for j in range(means.shape[1]):
            v = means[:, j]
            se = v.std(ddof=1) / np.sqrt(len(v))
            ci = stats.t.ppf(0.975, len(v) - 1) * se
            r = dict(
                权重=source,
                队列=target,
                口径=view,
                指标=name,
                索引=j + 1,
                n=len(v),
                均值=v.mean(),
                下限=v.mean() - ci,
                上限=v.mean() + ci,
                ICC=float(np.ravel(icc)[j]),
            )
            if view != '原始采样' and ('原始采样', name) in metrics:
                base, _ = subject_summary(ids, np.concatenate(metrics[('原始采样', name)]))
                base = base.reshape(len(v), -1)[:, j]
                r.update(配对差值=(v - base).mean(), 配对p=stats.ttest_rel(v, base).pvalue)
            elif view != DEMO and (DEMO, name) in metrics:
                base, _ = subject_summary(ids, np.concatenate(metrics[(DEMO, name)]))
                base = base.reshape(len(v), -1)[:, j]
                r.update(配对差值=(v - base).mean(), 配对p=stats.ttest_rel(v, base).pvalue)
            rows.append(r)
    ns.work_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        ns.work_dir / f'mechanism-{source}-{target}.csv', index=False
    )
    unique = np.unique(ids)
    repr_subject = {
        name: anchor_cube(np.asarray(ids), np.concatenate(arr))[1]
        .mean(1)
        .astype(np.float32)
        for name, arr in representations.items()
    }
    np.savez(
        ns.work_dir / f'cka-{source}-{target}.npz', subjects=unique, **repr_subject
    )
    checks = np.concatenate(invariance).max(0)
    protocol = dict(
        权重=identity['权重SHA256'],
        划分=target_bundle['split_hash'],
        锚点数=len(ids),
        被试数=len(unique),
        采样种子=DEFAULT_SAMPLE_SEED,
        设备=ns.device,
        样本均值最大误差=float(checks[0]),
        边际方差最大误差=float(checks[1]),
        空间协方差最大误差=float(checks[2]),
    )
    (ns.work_dir / f'mechanism-{source}-{target}.json').write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2)
    )
    print(f'Finished {source}->{target}: {len(ids)} anchors', flush=True)


def linear_cka(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a -= a.mean(0)
    b -= b.mean(0)
    ga = a @ a.T
    gb = b @ b.T
    return float((ga * gb).sum() / (np.linalg.norm(ga) * np.linalg.norm(gb)))


def summarize(ns):
    rows = []
    checks = []
    cka = []
    for t in ROLES:
        with np.load(ns.work_dir / f'cka-HC-{t}.npz') as a, np.load(
            ns.work_dir / f'cka-MDD-{t}.npz'
        ) as b:
            if not np.array_equal(a['subjects'], b['subjects']):
                raise ValueError('CKA subjects mismatch')
            for key in a.files:
                if key != 'subjects':
                    cka.append(
                        dict(
                            比较='跨权重同被试',
                            队列=t,
                            层=key,
                            Linear_CKA=linear_cka(a[key], b[key]),
                        )
                    )
    for s in ROLES:
        with np.load(ns.work_dir / f'cka-{s}-HC.npz') as a, np.load(
            ns.work_dir / f'cka-{s}-MDD.npz'
        ) as b:
            for key in a.files:
                if key == 'subjects':
                    continue
                x, y = a[key].astype('float64'), b[key].astype('float64')
                delta = np.linalg.norm(x.mean(0) - y.mean(0)) ** 2
                variance = ((x - x.mean(0)) ** 2).sum(1).mean() + (
                    (y - y.mean(0)) ** 2
                ).sum(1).mean()
                cka.append(
                    dict(
                        比较='同权重跨队列', 权重=s, 层=key, 线性MMD平方=delta, 相对组内方差=delta / variance
                    )
                )
        for t in ROLES:
            rows.append(pd.read_csv(ns.work_dir / f'mechanism-{s}-{t}.csv'))
            checks.append(
                json.loads((ns.work_dir / f'mechanism-{s}-{t}.json').read_text())
            )
    frame = pd.concat(rows, ignore_index=True)
    from analysis.prob_eval import _bh_fdr

    frame['配对q'] = np.nan
    for _, idx in frame.groupby(['权重', '队列', '口径']).groups.items():
        valid = frame.loc[idx, '配对p'].dropna().index
        if len(valid):
            frame.loc[valid, '配对q'] = _bh_fdr(frame.loc[valid, '配对p'].values)
    write_table(ns.out_dir, 'M1_M2_冻结推理与时距置换', frame)
    write_table(ns.out_dir, 'M2_逐层表征相似性', cka)
    (ns.out_dir / '说明').mkdir(parents=True, exist_ok=True)
    (ns.out_dir / '说明/冻结推理协议.json').write_text(
        json.dumps(checks, ensure_ascii=False, indent=2)
    )


def checked_feature_cell(source, target, split, archive, data_root):
    """Check archived feature identity before reading any arrays for a new analysis."""
    from analysis.official_inference import _source_fingerprint, _checkpoint
    from utils.condition_schema import file_sha256

    folder = archive / '中间产物/特征' / f'{OFFICIAL_NAME}_{source}权重_{target}_{DEMO}_{split}'
    identity = json.loads((folder / '身份.json').read_text())
    complete = json.loads((folder / '完成.json').read_text())
    _, s, b = _checkpoint(OFFICIAL_NAME, source)
    _, t, d = _checkpoint(OFFICIAL_NAME, target)
    source_id = identity['来源权重']
    expected = {
        '权重SHA256': s['sha256'],
        '源码指纹': _source_fingerprint(),
        '配置SHA256': file_sha256(ROOT / 'configs/neurotwin.json'),
    }
    if (
        any(source_id[k] != v for k, v in expected.items())
        or identity['目标划分哈希'] != d['config']['condition']['split_hash']
        or identity['图谱SHA256'] != file_sha256(data_root / 'AAL116.xlsx')
        or identity['代码SHA256']
        != file_sha256(ROOT / 'analysis/mechanistic_features.py')
        or identity['目标条件表SHA256'] != d['config']['condition']['meta']['merged_sha256']
    ):
        raise ValueError(f'Archive identity mismatch: {folder}')
    if (
        identity['条件口径'] != DEMO
        or complete['被试数'] != complete['固定划分人数']
        or complete['锚点数'] != 8 * complete['被试数']
    ):
        raise ValueError(f'Incomplete feature cache: {folder}')
    return folder, complete


def load_cached_features(source, target, split, ns, probe=False):
    folder, complete = checked_feature_cell(
        source, target, split, ns.archive, ns.data_root
    )
    keys = [
        'subjects',
        '真实历史FC',
        'A_eff',
        '标记_NLL',
        '标记_SVR',
        '标记_结构化方差',
        '标记_局灶方差',
        '标记_协方差有效秩',
        'osc_freq_z_hz',
        'osc_rho_z',
    ]
    if probe:
        keys += [
            'history_tokens',
            'future_features',
            'L_roi_norm',
            'cov_mode_net_align',
            '标记_协方差谱熵',
        ]
    values = defaultdict(list)
    for path in sorted(folder.glob('批次_*.npz')):
        with np.load(path) as data:
            for key in keys:
                v = data[key]
                if key in ('history_tokens', 'future_features'):
                    # The cache preserves ROI × channels and averages over anchor/time;
                    # use the ROI mean to keep a fixed compact linear probe.
                    v = v.reshape(len(v), 116, -1).mean(1)
                values[key].append(v)
    result = {key: np.concatenate(chunks) for key, chunks in values.items()}
    if (
        len(result['subjects']) != complete['被试数']
        or len(np.unique(result['subjects'])) != complete['被试数']
    ):
        raise ValueError(f'Incomplete/duplicate feature subjects: {folder}')
    return result


def run_probe(ns):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from utils.site_subset import parse_site
    from threadpoolctl import threadpool_limits

    rows = []
    for source in ROLES:
        cache = {}
        for split in ('train', 'val', 'test'):
            cells = [
                load_cached_features(source, t, split, ns, probe=True) for t in ROLES
            ]
            cat = {
                key: np.concatenate([cell[key] for cell in cells]) for key in cells[0]
            }
            y = np.concatenate(
                [np.full(len(cell['subjects']), i) for i, cell in enumerate(cells)]
            )
            sites = np.array([parse_site(s) for s in cat['subjects']])
            fc = cat['真实历史FC']
            hidden = np.column_stack([cat['history_tokens'], cat['future_features']])
            dynamics = np.column_stack(
                [
                    cat[k].reshape(len(y), -1)
                    for k in (
                        '标记_SVR',
                        'L_roi_norm',
                        '标记_协方差有效秩',
                        '标记_协方差谱熵',
                        'cov_mode_net_align',
                        'osc_rho_z',
                        'osc_freq_z_hz',
                    )
                ]
            )
            cache[split] = dict(
                subjects=cat['subjects'],
                y=y,
                sites=sites,
                FC=fc,
                隐藏表征=hidden,
                概率动力学=dynamics,
                FC加概率=np.column_stack([fc, dynamics]),
            )
        fit = {
            k: np.concatenate([cache['train'][k], cache['val'][k]])
            for k in cache['train']
        }
        test = cache['test']
        folds = list(GroupKFold(5).split(test['y'], test['y'], test['sites']))
        if set(fit['subjects']) & set(test['subjects']):
            raise ValueError('Test leakage')
        with threadpool_limits(limits=4):
            for mode in ('FC', '隐藏表征', '概率动力学', 'FC加概率'):
                oof = np.full(len(test['y']), np.nan)
                decisions = np.zeros(len(oof), dtype=int)
                for fold, (_, idx) in enumerate(folds, 1):
                    hold = np.unique(test['sites'][idx])
                    train = ~np.isin(fit['sites'], hold)
                    estimator = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=1, class_weight='balanced', max_iter=1000, solver='lbfgs'
                        ),
                    )
                    estimator.fit(fit[mode][train], fit['y'][train])
                    score = estimator.predict_proba(test[mode][idx])[:, 1]
                    oof[idx] = score
                    decisions[idx] = estimator.predict(test[mode][idx])
                    y = test['y'][idx]
                    rows.append(
                        dict(
                            权重=source,
                            表征=mode,
                            折=fold,
                            训练人数=train.sum(),
                            测试人数=len(idx),
                            测试站点数=len(hold),
                            测试HC=(y == 0).sum(),
                            测试MDD=(y == 1).sum(),
                            AUC=roc_auc_score(y, score) if len(set(y)) == 2 else np.nan,
                            平衡准确率=balanced_accuracy_score(y, decisions[idx])
                            if len(set(y)) == 2
                            else np.nan,
                        )
                    )
                rows.append(
                    dict(
                        权重=source,
                        表征=mode,
                        折='OOF',
                        测试人数=len(oof),
                        测试站点数=len(np.unique(test['sites'])),
                        测试HC=(test['y'] == 0).sum(),
                        测试MDD=(test['y'] == 1).sum(),
                        AUC=roc_auc_score(test['y'], oof),
                        平衡准确率=balanced_accuracy_score(test['y'], decisions),
                    )
                )
            print(f'Probe {source}: all held-out site folds complete', flush=True)
        del cache, fit, test
    write_table(ns.out_dir, 'M2_跨站点冻结线性探针', rows)


def archive_analysis(ns):
    from analysis.aal_atlas import load_analysis_atlas
    from analysis.metadata_registry import load_subject_metadata, align_subject_metadata
    from utils.site_subset import parse_site
    from utils.condition_schema import file_sha256
    from analysis.prob_eval import _bh_fdr

    table = ns.archive / '表格'
    atlas = load_analysis_atlas(ns.data_root / 'AAL116.xlsx')
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    i, j = np.triu_indices(len(rois), 1)
    meta = load_subject_metadata(ns.data_root)
    edge_rows = []
    boundary_rows = []
    manifest = []
    paired_rows = []
    comparisons = {}
    for source in ROLES:
        for target in ROLES:
            cached = load_cached_features(source, target, 'test', ns)
            # This is the subject-averaged analogue of the Top-K edge score; sign is
            # the average observed signed FC, not a directed physiological effect.
            A = cached['A_eff']
            fc = cached['真实历史FC']
            score = (A / A.max(1, keepdims=True) + np.abs(fc)).mean(0)
            sign = fc.mean(0)
            for label, selector in [('正', sign > 0), ('负', sign < 0)]:
                idx = np.flatnonzero(selector)
                idx = idx[np.argsort(-score[idx])[:20]]
                for rank, k in enumerate(idx, 1):
                    edge_rows.append(
                        dict(
                            权重=source,
                            队列=target,
                            符号=label,
                            排序=rank,
                            ROI1=rois[i[k]],
                            ROI2=rois[j[k]],
                            网络1=nets[i[k]],
                            网络2=nets[j[k]],
                            历史FC=sign[k],
                            组级边评分=score[k],
                            组内网络=bool(nets[i[k]] == nets[j[k]]),
                        )
                    )
            subj = cached['subjects']
            aligned = align_subject_metadata(subj, meta)
            structure = (
                ns.archive
                / '中间产物/阶段1_可信度/结构消融'
                / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
                / '汇总.npz'
            )
            with np.load(structure) as z:
                mae = (
                    pd.Series(
                        z['values'][
                            :,
                            list(z['configs']).index('完整模型'),
                            list(z['metric_keys']).index('MAE_H1_32'),
                        ],
                        index=z['subjects'],
                    )
                    .loc[subj]
                    .values
                )
            comparisons[source, target] = pd.DataFrame(
                {
                    'MAE': mae,
                    'NLL': cached['标记_NLL'].mean(1),
                    'SVR': cached['标记_SVR'].mean(1),
                    '低秩有效秩': cached['标记_协方差有效秩'].mean(1),
                    '振子主频Hz': cached['osc_freq_z_hz'].mean(1),
                },
                index=subj,
            )
            npi_path = (
                ns.archive
                / '中间产物/阶段3_NPI有效连接'
                / f'{OFFICIAL_NAME}_{source}权重_{target}'
                / '汇总.npz'
            )
            with np.load(npi_path) as npi:
                receiver = (
                    pd.DataFrame(npi['in_abs_mean'], index=npi['subjects'])
                    .loc[subj]
                    .to_numpy()
                )
            markers = {
                'NLL': cached['标记_NLL'],
                'SVR': cached['标记_SVR'],
                '振子主频Hz': cached['osc_freq_z_hz'],
                'Receiver': receiver,
            }
            for name, mat in markers.items():
                v = mat.mean(1)
                sites = np.asarray([parse_site(s) for s in subj])
                for field in ('Age', 'Sex', 'Education_Years', 'Mean_FD_Jenkinson'):
                    x = aligned[field].to_numpy(float)
                    ok = np.isfinite(x) & np.isfinite(v)
                    r, p = stats.spearmanr(x[ok], v[ok])
                    boundary_rows.append(
                        dict(
                            权重=source,
                            队列=target,
                            指标=name,
                            边界=field,
                            n=ok.sum(),
                            统计量='Spearman',
                            值=r,
                            p=p,
                        )
                    )
                grand = v.mean()
                ss = ((v - grand) ** 2).sum()
                eta = (
                    sum(
                        (sites == s).sum() * (v[sites == s].mean() - grand) ** 2
                        for s in np.unique(sites)
                    )
                    / ss
                )
                boundary_rows.append(
                    dict(
                        权重=source,
                        队列=target,
                        指标=name,
                        边界='Site',
                        n=len(v),
                        统计量='eta²',
                        值=eta,
                    )
                )
                for label, keep in [
                    ('仅TR2s', aligned['Is_TR_2s'].values),
                    ('严格低头动', aligned['Uniform_LowMotion_Pass'].values),
                    ('仅V1', aligned['Version'].values == 'V1'),
                    ('仅V2', aligned['Version'].values == 'V2'),
                ]:
                    full = mat.mean(0)
                    sub = mat[keep].mean(0)
                    r = (
                        stats.spearmanr(full, sub).statistic
                        if len(full) > 1
                        else np.nan
                    )
                    boundary_rows.append(
                        dict(
                            权重=source,
                            队列=target,
                            指标=name,
                            边界=label,
                            n=keep.sum(),
                            统计量='组均值空间/模态Spearman',
                            值=r,
                            全量均值=float(full.mean()),
                            子集均值=float(sub.mean()),
                        )
                    )
    for target in ROLES:
        a, b = comparisons['HC', target].align(
            comparisons['MDD', target], join='inner', axis=0
        )
        if len(a) != len(comparisons['HC', target]) or len(b) != len(
            comparisons['MDD', target]
        ):
            raise ValueError('Paired subject mismatch')
        for name in a.columns:
            d = b[name] - a[name]
            tcrit = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            paired_rows.append(
                dict(
                    队列=target,
                    指标=name,
                    n=len(d),
                    HC权重均值=a[name].mean(),
                    MDD权重均值=b[name].mean(),
                    MDD减HC权重=d.mean(),
                    下限=d.mean() - tcrit,
                    上限=d.mean() + tcrit,
                    配对p=stats.ttest_rel(a[name], b[name]).pvalue,
                )
            )
    paired = pd.DataFrame(paired_rows)
    paired['配对q'] = _bh_fdr(paired['配对p'].values)
    write_table(ns.out_dir, 'M2_固定被试跨权重配对', paired)
    write_table(ns.out_dir, 'I1_组级正负功能边', edge_rows)
    b = pd.DataFrame(boundary_rows)
    b['q'] = np.nan
    for _, idx in b.groupby(['权重', '队列']).groups.items():
        valid = b.loc[idx, 'p'].dropna().index
        b.loc[valid, 'q'] = _bh_fdr(b.loc[valid, 'p'].values)
    write_table(ns.out_dir, 'I2_人口学与采集边界', b)
    selected = {
        '阶段1_结构路径贡献拆解': 'M1_结构路径消融',
        '路径消融_指标': 'M1_概率路径消融',
        '路径份额_逐时距': 'M1_逐时距路径融合',
        '路径分解_验收': 'M1_路径重建验收',
        '小波删除与DMD_被试汇总': 'M1_频带消融',
        '阶段1_合成真值前向验收': 'M1_合成真值验收',
        'M2_个体复振子参数组间检验': 'M2_个体振子组差',
        'M1_系综个体指纹识别': 'M2_个体动态指纹',
        '阶段1_忠实度单调性汇总': 'I1_归因忠实度',
        '阶段1_TopK图边屏蔽忠实度': 'I1_图边屏蔽曲线',
        '阶段1_TopK脑区屏蔽忠实度': 'I1_脑区屏蔽曲线',
        '归因_脑区重要性': 'I1_组级脑区归因',
        '阶段1_跨站点归因稳健性_汇总': 'I1_归因跨站点稳健性',
        '阶段2_常模偏离组间检验_网络与ROI': 'I1_概率常模脑区网络',
        'M3_极端偏离与回路收敛检验': 'I1_极端SVR回路收敛',
        '阶段2_MDD亚型聚类评估与稳定性': 'I1_机制异质性稳定性',
        '阶段2_MDD亚型机制与临床画像': 'I1_四轴机制画像',
        '阶段3_NPI有效连接_节点拓扑与组间检验': 'I1_接收敏感性',
        '阶段3_NPI有效连接_自然相位门控汇总': 'I1_自然四相位门控',
        '常模标记信度': 'I1_概率指标信度',
        '阶段2_常模敏感性复核汇总': 'I2_常模采集敏感性',
        '阶段3_NPI有效连接_敏感性复核': 'I2_微扰采集敏感性',
        '阶段1_分层协议一致性汇总': 'I2_归因采集敏感性',
        '阶段1_条件置换与通道屏蔽汇总': 'I2_条件置换与逐字段屏蔽',
        'M1_FiLM条件使用量汇总': 'I2_FiLM与DeltaE审计',
        'M3_零样本对比似然比LLR': 'I1_整体似然比边界',
    }
    filters = {
        '小波删除与DMD_被试汇总': lambda d: d[d['指标'].str.startswith('Slow')],
        '阶段2_常模偏离组间检验_网络与ROI': lambda d: d[
            (d['分析口径'] == '主口径_全量控FD') & d['标记'].isin(['SVR', '局灶方差', '结构化方差', 'NLL'])
        ],
        'M3_极端偏离与回路收敛检验': lambda d: d[d['特征族'] == 'OLS常模_SVR'],
        '阶段3_NPI有效连接_节点拓扑与组间检验': lambda d: d[d['标记'] == 'Receiver_绝对接收'],
        '常模标记信度': lambda d: d[
            d['标记'].isin(['SVR', '局灶方差', '结构化方差', '短程MAE', '动态残差z', 'NLL'])
        ],
        '阶段2_MDD亚型聚类评估与稳定性': lambda d: d[d['被选为主方案'] == True],
        '阶段2_MDD亚型机制与临床画像': lambda d: d[d['类别'] == '机制轴Z'],
        '阶段1_分层协议一致性汇总': lambda d: d[
            d['比较维度'].isin(['预处理版本_V1vsV2', 'TR敏感性_2s_vs_全量', '严格低头动_vs_全量'])
        ],
    }
    for old, new in selected.items():
        path = table / f'{old}.csv'
        d = pd.read_csv(path)
        if old in filters:
            d = filters[old](d)
        write_table(ns.out_dir, new, d)
        manifest.append(
            dict(
                输出=f'{new}.csv',
                来源=str(path.relative_to(ROOT)),
                SHA256=file_sha256(path),
                行数=len(d),
            )
        )
    (ns.out_dir / '说明').mkdir(parents=True, exist_ok=True)
    (ns.out_dir / '说明/归档结果复用来源.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, default=OUT)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--cell', nargs=2, choices=ROLES)
    p.add_argument(
        '--part',
        choices=['parameters', 'cell', 'summary', 'archive', 'probe'],
        required=True,
    )
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    ns = p.parse_args()
    if ns.part == 'cell' and ns.cell is None:
        p.error('--cell SOURCE TARGET is required for --part cell')
    if ns.part == 'parameters':
        export_parameters(ns.out_dir, ns.data_root)
    elif ns.part == 'cell':
        run_cell(*ns.cell, ns)
    elif ns.part == 'archive':
        archive_analysis(ns)
    elif ns.part == 'probe':
        run_probe(ns)
    else:
        summarize(ns)


if __name__ == '__main__':
    main()
