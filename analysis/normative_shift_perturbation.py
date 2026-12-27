# coding=utf-8
"""Q4.2 normative-shift perturbation analysis on the frozen HC manifold.

A low-rank Gaussian/PCA normative manifold is fit strictly on ``HC`` train
predictions of each frozen source weight.  For a deterministic test subset, the
analysis applies bidirectional ROI translation and network-level Slow-5/Slow-4
band perturbations and measures how much the predicted FC moves toward the HC
manifold.  Positive ``ΔD`` means the perturbation moves the twin closer to the
HC normative manifold in this model-internal dynamics space; it is not a
clinical treatment effect.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch

from analysis.interpretability import fixed_revin, load_npz
from analysis.interpretability_common import (
    ARCHIVE,
    NETWORKS,
    OUT,
    ROLES,
    configure_threads,
    ensure_dirs,
    find_archive_cell,
    get_model_and_stats,
    load_feature_arrays,
    load_atlas,
    write_csv,
    write_json,
    collect_subject_batches,
)
from analysis.pathology_dynamics import fc_edges, icc_absolute
from analysis.virtual_perturbation import perturb_history
from analysis.interpretability_common import expand_revin_stats

PROTOCOL = {
    '方案': 'V8机制与可解释性分析1217-Q4.2',
    '常模流形': '每份权重在HC-train 1766名被试冻结预测FC（6670边）标准化后拟合rank=32 PCA子空间；距离D=正交残差RMS/HC-train残差RMS',
    '扰动': '12个预登记核心ROI平移δ=±1SD、7网络平移δ=±1SD、7网络Slow5/Slow4缩放δ=±1；固定基线历史RevIN统计量',
    '方向投影': 'ΔD=D(base,M_HC)-D(pert,M_HC)，正值表示向HC常模流形拉近',
    '抽样': '每权重×队列均匀抽取3名test被试×8固定锚点，逐锚点评估并对8锚点计算ICC(2,1)；ROI条件为12个预登记核心脑区',
    '边界': '模型内冻结动力学流形推移语义；不外推真实临床神经调控疗效；小样本子集用于机制方向演示',
}
DELTAS = (1.0, -1.0)


def fit_normative_manifolds(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/常模流形'
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for source in ROLES:
        data, _ = load_feature_arrays(
            source, 'HC', Path(ns.data_root),
            ['subjects', '预测FC'], split='train')
        fc = data['预测FC'].astype(np.float64)
        if fc.ndim != 2 or fc.shape[1] != 6670:
            raise ValueError(f'预测FC维度异常：{fc.shape}')
        mean = fc.mean(0)
        std = fc.std(0, ddof=1)
        std = np.where(std > 1e-12, std, 1.0)
        z = (fc - mean) / std
        rank = int(min(ns.pca_rank, z.shape[0] - 1, z.shape[1]))
        pca = PCA(n_components=rank, svd_solver='randomized', random_state=2024)
        pca.fit(z)
        pc = pca.transform(z)
        recon = pca.inverse_transform(pc)
        resid = z - recon
        residual_scale = float(np.sqrt(np.mean(resid ** 2)))
        if residual_scale <= 1e-12:
            raise ValueError('HC-train 常模残差尺度为零')
        path = root / f'{source}_HC_train_manifold.npz'
        np.savez_compressed(
            path, mean=mean.astype(np.float32), std=std.astype(np.float32),
            components=pca.components_.astype(np.float32),
            residual_scale=np.asarray(residual_scale, np.float32),
            rank=np.asarray(rank, np.int32),
            explained_variance_ratio=np.asarray(
                pca.explained_variance_ratio_, np.float32),
        )
        summary[source] = {
            '被试数': int(fc.shape[0]), '特征维度': int(fc.shape[1]),
            'PCA秩': rank, '解释方差比例和': float(pca.explained_variance_ratio_.sum()),
            'HC残差RMS标度': residual_scale,
            '常模拟合划分': 'HC-train',
        }
    write_json(out / '说明/Q4.2_常模流形拟合协议.json', {
        **PROTOCOL, '流形拟合': summary,
    })
    return summary


def _conditions(data_root: Path, atlas: pd.DataFrame):
    from analysis.npi_perturbation import CONTROLLED_PHASE_ROIS
    networks = atlas['对应网络'].astype(str).to_numpy()
    roi_names = atlas['micro命名'].astype(str).to_numpy()
    conditions = []
    # 12 pre-registered core ROI translations both directions (12 x 2 = 24).
    for roi_name in CONTROLLED_PHASE_ROIS:
        if roi_name not in roi_names:
            continue
        roi = int(np.where(roi_names == roi_name)[0][0])
        mask = np.zeros(116, dtype=bool)
        mask[roi] = True
        for delta in DELTAS:
            conditions.append({
                'kind': '平移', 'target_type': 'ROI', 'target': roi_name,
                'band': '全频带', 'delta': delta, 'select': mask,
            })
    # Network shift both directions (7 x 2 = 14) and Slow5/Slow4 scaling (7 x 2 x 2 = 28).
    for network in NETWORKS:
        mask = networks == network
        for delta in DELTAS:
            conditions.append({
                'kind': '平移', 'target_type': '网络', 'target': network,
                'band': '全频带', 'delta': delta, 'select': mask,
            })
    for band in ('Slow5缩放', 'Slow4缩放'):
        for network in NETWORKS:
            mask = networks == network
            for delta in DELTAS:
                conditions.append({
                    'kind': band, 'target_type': '网络', 'target': network,
                    'band': band.replace('缩放', ''), 'delta': delta, 'select': mask,
                })
    return conditions


def _distance(fc: np.ndarray, manifold: dict) -> np.ndarray:
    z = (fc - manifold['mean']) / manifold['std']
    comp = manifold['components']
    pc = z @ comp.T
    recon = pc @ comp
    resid = z - recon
    return np.sqrt(np.mean(resid ** 2, axis=1)) / manifold['residual_scale']


def _shift_worker(task: dict) -> str:
    configure_threads(task.get('threads', 4))
    model, _ = get_model_and_stats(task['source'], Path(task['data_root']), device='cpu')
    x = task['x'].float()  # [1,116,1,64]
    cond = task['cond']
    stats = model.rev_norm._get_statistics(x)
    with torch.inference_mode(), fixed_revin(model, stats):
        base_pred, _ = model(x, condition=cond, num_samples=0)
    base_fc = fc_edges(base_pred[0].float().cpu().numpy()[None])  # [1,6670]
    with np.load(task['manifold_path']) as m:
        manifold = {
            'mean': m['mean'].astype(np.float64),
            'std': m['std'].astype(np.float64),
            'components': m['components'].astype(np.float64),
            'residual_scale': float(m['residual_scale']),
        }
    base_dist = float(_distance(base_fc, manifold)[0])
    conditions = _conditions(Path(task['data_root']), load_atlas(Path(task['data_root'])))
    changed = []
    for c in conditions:
        changed.append(perturb_history(
            x, stats, torch.as_tensor(c['select']), c['kind'], float(c['delta'])).detach().cpu())
    x_cat = torch.cat(changed, dim=0)
    from analysis.interpretability_common import repeat_condition
    cond_cat = repeat_condition(cond, len(conditions))
    stats_cat = expand_revin_stats(stats, len(conditions))
    with torch.inference_mode(), fixed_revin(model, stats_cat):
        pred, _ = model(x_cat, condition=cond_cat, num_samples=0)
    fc = fc_edges(pred.float().cpu().numpy())
    dist = _distance(fc, manifold)
    delta_d = base_dist - dist
    save_path = Path(task['out_path'])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_path.with_suffix('.tmp.npz'),
        subject=task['subject'], anchor_index=task['anchor_index'],
        base_distance=np.float32(base_dist),
        delta_d=delta_d.astype(np.float32),
        kind=np.asarray([c['kind'] for c in conditions], str),
        target_type=np.asarray([c['target_type'] for c in conditions], str),
        target=np.asarray([c['target'] for c in conditions], str),
        band=np.asarray([c['band'] for c in conditions], str),
        delta=np.asarray([c['delta'] for c in conditions], np.float32),
    )
    save_path.with_suffix('.tmp.npz').replace(save_path)
    return str(save_path)


def compute_shifts(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    # Build a conditions protocol JSON once, with target masks not serialized.
    atlas = load_atlas(data_root)
    cond_specs = [{k: v for k, v in c.items() if k != 'select'}
                  for c in _conditions(data_root, atlas)]
    write_json(out / '说明/Q4.2_扰动条件表.json', {
        '条件数': len(cond_specs), '条件': cond_specs,
        '说明': 'ROI_001..ROI_116按AAL116 micro编号顺序',
    })
    root = out / '中间产物/常模流形扰动'
    root.mkdir(parents=True, exist_ok=True)
    for source in ROLES:
        manifold_path = out / '中间产物/常模流形' / f'{source}_HC_train_manifold.npz'
        if not manifold_path.exists():
            raise FileNotFoundError(f'请先拟合常模流形：{manifold_path}')
        for target in ROLES:
            cell = root / f'{source}_{target}'
            cell.mkdir(parents=True, exist_ok=True)
            batches, meta = collect_subject_batches(
                source, target, data_root, max_subjects=ns.subjects_per_cell, spread=True)
            write_json(cell / '抽样协议.json', meta)
            tasks = []
            for batch in batches:
                for a in range(batch['x'].shape[0]):
                    path = cell / f'{batch["subject"]}_{a:02d}.npz'
                    if path.exists():
                        continue
                    cond_a = {k: v[a:a + 1].contiguous() for k, v in batch['cond'].items()}
                    tasks.append({
                        'source': source, 'target': target,
                        'data_root': str(data_root), 'subject': batch['subject'],
                        'anchor_index': int(batch['anchor_index'][a]),
                        'x': batch['x'][a:a + 1].contiguous(), 'cond': cond_a,
                        'manifold_path': str(manifold_path),
                        'threads': ns.threads_per_worker, 'out_path': str(path),
                    })
            if tasks:
                started = time.monotonic()
                with ProcessPoolExecutor(
                    max_workers=min(ns.workers, len(tasks)),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=configure_threads, initargs=(ns.threads_per_worker,),
                ) as pool:
                    done = 0
                    for path in pool.map(_shift_worker, tasks):
                        done += 1
                        if done % 8 == 0 or done == len(tasks):
                            print(f'[Q4.2 {source}->{target}] {done}/{len(tasks)} '
                                  f'{time.monotonic()-started:.1f}s', flush=True)


def summarize_shifts(ns) -> None:
    out = Path(ns.out_dir)
    root = out / '中间产物/常模流形扰动'
    rows = []
    best_rows = []
    summary_rows = []
    for source in ROLES:
        for target in ROLES:
            files = sorted((root / f'{source}_{target}').glob('*.npz'))
            if not files:
                raise FileNotFoundError(f'Q4.2 缓存缺失：{source}->{target}')
            by_subject = {}
            for path in files:
                data = load_npz(path)
                by_subject.setdefault(str(data['subject']), []).append(data)
            subjects = sorted(by_subject)
            anchor_ids = sorted({
                int(d['anchor_index'])
                for records in by_subject.values() for d in records
            })
            first = load_npz(files[0])
            kinds = [str(x) for x in first['kind']]
            targets = [str(x) for x in first['target']]
            target_types = [str(x) for x in first['target_type']]
            bands = [str(x) for x in first['band']]
            deltas = [float(x) for x in first['delta']]
            n_cond = len(kinds)
            cube = np.full((len(subjects), len(anchor_ids), n_cond), np.nan)
            base_d = np.full((len(subjects), len(anchor_ids)), np.nan)
            for si, subject in enumerate(subjects):
                records = {int(d['anchor_index']): d for d in by_subject[subject]}
                for ai, anchor in enumerate(anchor_ids):
                    if anchor in records:
                        cube[si, ai] = records[anchor]['delta_d']
                        base_d[si, ai] = float(records[anchor]['base_distance'])
            icc = icc_absolute(cube)
            mean_dd = np.nanmean(cube, axis=(0, 1))
            summary_rows.append({
                '来源权重': source, '目标队列': target,
                '被试数': len(subjects), '锚点数': len(anchor_ids),
                '基线距常模流形D均值': float(np.nanmean(base_d)),
                '基线距常模流形D标准差': float(np.nanstd(base_d, ddof=1)),
                '最大平均正向推移ΔD': float(np.nanmax(mean_dd)),
                '平均ΔD绝对值中位数': float(np.nanmedian(np.abs(mean_dd))),
                '条件ICC中位数': float(np.nanmedian(icc)),
                '条件ICC≥0.5比例': float(np.mean(icc >= .5)),
                '正向推移条件比例': float(np.mean(mean_dd > 0)),
            })
            for ci in range(n_cond):
                rows.append({
                    '来源权重': source, '目标队列': target,
                    '扰动类型': kinds[ci], '目标类型': target_types[ci],
                    '靶区': targets[ci], '频带': bands[ci], 'δ': deltas[ci],
                    '平均ΔD': float(mean_dd[ci]),
                    'ΔD被试间标准差': float(np.nanstd(np.nanmean(cube[:, :, ci], axis=1), ddof=1))
                    if len(subjects) > 1 else np.nan,
                    'ICC': float(icc[ci]),
                    '通过ICC门槛': bool(icc[ci] >= .5),
                })
            # Subject-level best positive target (ROI translation only).
            roi_idx = [i for i in range(n_cond) if target_types[i] == 'ROI' and kinds[i] == '平移']
            for si, subject in enumerate(subjects):
                subject_mean = np.nanmean(cube[si], axis=0)
                best_ci = max(roi_idx, key=lambda j: subject_mean[j] if np.isfinite(subject_mean[j]) else -np.inf)
                best_rows.append({
                    '来源权重': source, '目标队列': target,
                    '被试序号': si + 1,
                    '最优正向ROI': targets[best_ci],
                    '最优δ': deltas[best_ci],
                    '最优平均ΔD': float(subject_mean[best_ci]),
                    '最优条件ICC': float(icc[best_ci]),
                    '最优ROI方向可辨': bool(subject_mean[best_ci] > 0),
                })
                summary_rows[-1]['最优ROI一致人数'] = 0
            # Aggregate heterogeneity counts into the last summary row.
            best_targets = [r['最优正向ROI'] for r in best_rows
                            if r['来源权重'] == source and r['目标队列'] == target]
            unique_targets = sorted(set(best_targets))
            summary_rows[-1]['最高正向推移靶区唯一数'] = len(unique_targets)
            summary_rows[-1]['最高靶区众数占比'] = (
                max(best_targets.count(t) for t in unique_targets) / len(best_targets)
                if best_targets else np.nan)
            summary_rows[-1].pop('最优ROI一致人数', None)
    write_csv(out / '表格/Q4_常模流形扰动投影.csv', rows)
    write_csv(out / '表格/Q4_个体最优靶区异质性.csv', best_rows)
    write_csv(out / '表格/Q4_常模流形扰动汇总.csv', summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--threads_per_worker', type=int, default=4)
    parser.add_argument('--subjects_per_cell', type=int, default=3)
    parser.add_argument('--pca_rank', type=int, default=32)
    parser.add_argument('--stage', choices=['fit', 'compute', 'summarize', 'all'], default='all')
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    ensure_dirs(args.out_dir)
    if args.stage in ('fit', 'all'):
        fit_normative_manifolds(args)
    if args.stage in ('compute', 'all'):
        compute_shifts(args)
    if args.stage in ('summarize', 'all'):
        summarize_shifts(args)
    print('[Q4.2] complete', flush=True)


if __name__ == '__main__':
    main()
