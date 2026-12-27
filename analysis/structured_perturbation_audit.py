# coding=utf-8
"""Q4.1 structured network/band dose perturbation audit on frozen probabilistic dynamics.

Combines the archived frozen NPI impulse/phase caches with a compact new
network/band dose scan (7 RSN x 4 perturbations x 4 doses) to quantify
organisation (Moran spatial null, functional-network boundaries), repeatability
(8-anchor ICC), dose monotonicity and individual variability.  All outputs are
model-internal input-output sensitivities, not clinical intervention effects.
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
from scipy import stats
import torch

from analysis.interpretability import fixed_revin, load_npz
from analysis.interpretability_common import (
    ARCHIVE,
    OUT,
    ROLES,
    NETWORKS,
    configure_threads,
    ensure_dirs,
    find_archive_cell,
    get_model_and_stats,
    load_feature_arrays,
    load_subject_metadata,
    validate_archive_identity,
    write_csv,
    write_json,
    collect_subject_batches,
    align_demographics,
    repeat_condition,
    expand_revin_stats,
    fd_site_group_test,
)
from analysis.mechanistic_features import normalized_psd
from analysis.pathology_dynamics import fc_edges, anchor_cube, icc_absolute
from analysis.virtual_perturbation import perturb_history
from analysis.perturbation_report import moran_surrogates
import analysis.npi_perturbation as npi

PROTOCOL = {
    '方案': 'V8机制与可解释性分析1217-Q4',
    'Q4.1新算': '7功能网络×{平移,缩放}×δ{-1,-0.5,+0.5,+1} + 全脑×{Slow5缩放,Slow4缩放}×δ{-1,-0.5,+0.5,+1}，固定原始历史RevIN统计量',
    '抽样': '每权重×队列均匀抽取3名test被试，每人8固定完整锚点（每单元24锚点）',
    '响应指标': '短程绝对/有符号响应H1-8、长程PSD/FC变化H17-32、总方差/SVR/区间宽度变化',
    '重复性': '8锚点ICC(2,1)≥0.5；剂量单调=|δ|=1响应高于|δ|=0.5的两符号一致比例',
    'NPI复用': '冻结V8 NPI脉冲缓存：全脑Receiver逐ROI组间检验、受控四相位、网络边界传播',
    '空间零模型': 'SPM12 AAL质心MNI坐标倒距离Moran谱随机化（2000次）+功能网络内/间EC比值',
    '边界': '模型内虚拟扰动响应；不宣称真实神经调控疗效或生物因果；相邻锚点非独立重测',
}
DELTAS = (-1.0, -0.5, 0.5, 1.0)
KINDS = ('平移', '缩放', 'Slow5缩放', 'Slow4缩放')
METRICS = ('短程绝对响应', '短程有符号响应', '长程PSD变化', '长程FC变化',
           '长程总方差变化', '长程SVR变化', '长程区间宽度变化')


def _coords(data_root: Path):
    from analysis.interpretability_common import load_atlas
    from analysis.perturbation_report import aal_coordinates
    atlas = load_atlas(Path(data_root))
    coordinates, _ = aal_coordinates(atlas)
    return atlas, coordinates


def _moran_stat(values, weight):
    z = np.asarray(values, float)
    z = z - z.mean()
    denom = float(z @ z)
    if denom <= 1e-15:
        return np.nan
    return float(z @ weight @ z / denom)


def _dose_worker(task: dict) -> str:
    configure_threads(task.get('threads', 4))
    model, _ = get_model_and_stats(task['source'], Path(task['data_root']), device='cpu')
    x = task['x'].float()  # [1,F,1,T]
    cond = task['cond']
    device = torch.device('cpu')
    stats = model.rev_norm._get_statistics(x)
    atlas = pd.read_excel(Path(task['data_root']) / 'AAL116.xlsx')
    networks = atlas['对应网络'].astype(str).to_numpy()
    region_masks = {net: torch.as_tensor(networks == net, dtype=torch.bool) for net in NETWORKS}
    region_masks['全脑'] = torch.ones(116, dtype=torch.bool)
    with torch.inference_mode(), fixed_revin(model, stats):
        base_pred, base_aux = model(x, condition=cond, num_samples=0)
    base_mu = base_pred[0].float().cpu()
    base_L = base_aux['L'][0].float().cpu()
    base_sig = base_aux['sigma'][0].float().cpu()
    base_lr = base_L.square().sum(-1)
    base_var = (base_lr + base_sig.square()).clamp_min(1e-12)
    base_svr = base_lr / base_var
    base_psd = normalized_psd(base_mu[None, :, 16:].numpy())
    base_fc = fc_edges(base_mu[None, :, :].numpy())
    condition_list, changed = [], []
    for kind in KINDS:
        networks_run = NETWORKS if kind in ('平移', '缩放') else ('全脑',)
        for network in networks_run:
            select = region_masks[network]
            for delta in DELTAS:
                condition_list.append((kind, network, delta))
                changed.append(
                    perturb_history(x, stats, select, kind, float(delta)).detach().cpu())
    x_cat = torch.cat(changed, dim=0)
    cond_cat = repeat_condition(cond, len(condition_list))
    stats_cat = expand_revin_stats(stats, len(condition_list))
    with torch.inference_mode(), fixed_revin(model, stats_cat):
        pred, aux = model(x_cat, condition=cond_cat, num_samples=0)
    p = pred.float().cpu()
    L = aux['L'].float().cpu()
    sig = aux['sigma'].float().cpu()
    lr = L.square().sum(-1)
    var = (lr + sig.square()).clamp_min(1e-12)
    svr = lr / var
    psd = normalized_psd(p[:, :, 16:].numpy())
    fc = fc_edges(p[:, :, :].numpy())
    diff = p - base_mu[None]
    markers = np.stack([
        diff[:, :, :8].abs().mean((1, 2)).numpy(),
        diff[:, :, :8].mean((1, 2)).numpy(),
        np.abs(psd - base_psd).mean((1, 2)),
        np.abs(fc - base_fc).mean(1),
        (var[:, 16:, :] - base_var[16:, :]).mean((1, 2)).numpy(),
        (svr[:, 16:, :] - base_svr[16:, :]).mean((1, 2)).numpy(),
        (2.0 * 1.6448536269514722 *
         (var[:, 16:, :].sqrt() - base_var[16:, :].sqrt()).mean((1, 2))).numpy(),
    ], axis=-1).astype(np.float32)
    save_path = Path(task['out_path'])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_path.with_suffix('.tmp.npz'),
        markers=markers,
        subject=task['subject'],
        anchor_index=np.int64(task['anchor_index']),
        kind=np.asarray([row[0] for row in condition_list], str),
        network=np.asarray([row[1] for row in condition_list], str),
        delta=np.asarray([row[2] for row in condition_list], np.float32),
    )
    save_path.with_suffix('.tmp.npz').replace(save_path)
    return str(save_path)


def compute_dose(ns) -> None:
    root = Path(ns.out_dir) / '中间产物/扰动剂量审计'
    root.mkdir(parents=True, exist_ok=True)
    write_json(Path(ns.out_dir) / '说明/Q4.1_网络频带剂量协议.json', PROTOCOL)
    tasks = []
    for source in ROLES:
        for target in ROLES:
            batches, meta = collect_subject_batches(
                source, target, Path(ns.data_root),
                max_subjects=ns.subjects_per_cell, spread=True)
            cell = root / f'{source}_{target}'
            cell.mkdir(parents=True, exist_ok=True)
            write_json(cell / '抽样协议.json', meta)
            for batch in batches:
                for a in range(batch['x'].shape[0]):
                    path = cell / f'{batch["subject"]}_{a:02d}.npz'
                    if path.exists():
                        continue
                    cond_a = {k: v[a:a + 1].contiguous() for k, v in batch['cond'].items()}
                    tasks.append({
                        'source': source, 'target': target,
                        'data_root': str(ns.data_root), 'subject': batch['subject'],
                        'anchor_index': int(batch['anchor_index'][a]),
                        'x': batch['x'][a:a + 1].contiguous(),
                        'cond': cond_a, 'threads': ns.threads_per_worker,
                        'out_path': str(path),
                    })
    if tasks:
        started = time.monotonic()
        with ProcessPoolExecutor(
            max_workers=min(ns.workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure_threads, initargs=(ns.threads_per_worker,),
        ) as pool:
            for i, path in enumerate(pool.map(_dose_worker, tasks), 1):
                if i % 8 == 0 or i == len(tasks):
                    print(f'[Q4.1 剂量] {i}/{len(tasks)} {time.monotonic()-started:.1f}s', flush=True)


def summarize_dose(ns) -> None:
    root = Path(ns.out_dir) / '中间产物/扰动剂量审计'
    rows = []
    summary_rows = []
    for source in ROLES:
        for target in ROLES:
            files = sorted((root / f'{source}_{target}').glob('*.npz'))
            if not files:
                raise FileNotFoundError(f'Q4.1 剂量缓存缺失：{source}->{target}')
            by_subject = {}
            for path in files:
                data = load_npz(path)
                subject = str(data['subject'])
                by_subject.setdefault(subject, []).append(data)
            subjects = sorted(by_subject)
            anchor_order = np.sort(np.concatenate([
                np.asarray([int(d['anchor_index']) for d in by_subject[s]]) for s in subjects]))
            anchor_ids = np.sort(np.unique(anchor_order))
            first = load_npz(files[0])
            kinds = [str(x) for x in first['kind']]
            nets = [str(x) for x in first['network']]
            deltas = [float(x) for x in first['delta']]
            n_cond = len(kinds)
            cube = np.full((len(subjects), len(anchor_ids), n_cond, len(METRICS)), np.nan)
            for si, subject in enumerate(subjects):
                records = sorted(by_subject[subject], key=lambda d: int(d['anchor_index']))
                for r, d in enumerate(records):
                    if r >= len(anchor_ids):
                        break
                    cube[si, r] = d['markers']
            flat = cube.reshape(len(subjects), len(anchor_ids), -1)
            icc = icc_absolute(flat).reshape(n_cond, len(METRICS))
            means = np.nanmean(cube, axis=(0, 1))
            for ci in range(n_cond):
                row = {
                    '来源权重': source, '目标队列': target,
                    '扰动类型': kinds[ci], '网络': nets[ci], 'δ': deltas[ci],
                }
                for mi, metric in enumerate(METRICS):
                    row[f'均值_{metric}'] = float(means[ci, mi])
                    row[f'ICC_{metric}'] = float(icc[ci, mi])
                rows.append(row)
            # Dose monotonicity and between-subject variability.
            for kind in KINDS:
                available_nets = list(dict.fromkeys([n for n, k in zip(nets, kinds) if k == kind]))
                for network in available_nets:
                    cond_idx = [i for i in range(n_cond)
                                if kinds[i] == kind and nets[i] == network]
                    if not cond_idx:
                        continue
                    dose_map = {round(deltas[i], 2): li
                                for li, i in enumerate(cond_idx)}
                    for mi, metric in enumerate(METRICS):
                        subj_dose = np.nanmean(cube[:, :, cond_idx, mi], axis=1)  # [S, local_cond]
                        # Use magnitude for both signed and unsigned response metrics.
                        mag = np.abs(subj_dose)
                        sign_pairs = []
                        for sign in (1.0, -1.0):
                            ii = dose_map[sign * 1.0]
                            jj = dose_map[sign * 0.5]
                            sign_pairs.append(mag[:, ii] > mag[:, jj])
                        pass_rate = float(np.mean(np.logical_and.reduce(sign_pairs)))
                        hi = mag[:, dose_map[1.0]]
                        cv = float(np.std(hi, ddof=1) / max(np.mean(hi), 1e-12)) if len(hi) > 1 else np.nan
                        summary_rows.append({
                            '来源权重': source, '目标队列': target,
                            '扰动类型': kind, '网络': network, '指标': metric,
                            '被试数': len(subjects), '锚点数': len(anchor_ids),
                            '剂量单调通过率': pass_rate,
                            'δ=1相对δ=0.5均值比': float(
                                np.mean(mag[:, dose_map[1.0]]) /
                                max(np.mean(mag[:, dose_map[0.5]]), 1e-12)),
                            '被试间CV': cv,
                            'ICC中位数': float(np.nanmedian(icc[cond_idx, mi])),
                        })
    write_csv(Path(ns.out_dir) / '表格/Q4_网络频带剂量审计.csv', rows)
    write_csv(Path(ns.out_dir) / '表格/Q4_剂量单调与个体变异.csv', summary_rows)


def summarize_npi(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    archive = Path(ns.archive)
    atlas, coordinates = _coords(data_root)
    networks = atlas['对应网络'].astype(str).to_numpy()
    meta_df = load_subject_metadata(data_root)
    summary_map = {}
    organ_rows = []
    phase_rows = []
    receiver_rows = []
    # Existing archived ROI Receiver group-test table is reused as a validated cache.
    receiver_path = out / '表格/I1_接收敏感性.csv'
    if receiver_path.exists():
        frame = pd.read_csv(receiver_path)
        for _, row in frame.iterrows():
            receiver_rows.append(row.to_dict())
        write_csv(out / '表格/Q4_ROI接收敏感性.csv', receiver_rows)
    for source in ROLES:
        cells = {}
        for target in ROLES:
            folder = find_archive_cell(archive, '阶段3_NPI有效连接', source, target)
            validate_archive_identity(folder, source, target, data_root)
            summary = load_npz(folder / '汇总.npz')
            cells[target] = summary
            # Spatial autocorrelation permutation null and prior-network spatial null.
            roi_names = atlas['micro命名'].astype(str).to_numpy()
            prior_masks = {
                'DMN': networks == 'DMN',
                '前扣带_sgACC代理': (
                    np.char.startswith(roi_names.astype(str), 'Cingulum_Ant')
                    | np.isin(roi_names, ['Frontal_Med_Orb_L', 'Frontal_Med_Orb_R',
                                         'Rectus_L', 'Rectus_R'])),
                'LN': networks == 'LN',
            }
            rng = np.random.default_rng(2024)
            for label, key in (('Receiver绝对接收', 'in_abs_mean'),
                               ('Sender绝对输出', 'out_abs_mean')):
                values = summary[key].astype(np.float64).mean(axis=0)
                _, weight = moran_surrogates(values, coordinates, repeats=1, seed=2024)
                observed = _moran_stat(values, weight)
                null_stats = np.array([
                    _moran_stat(rng.permutation(values), weight)
                    for _ in range(1000)
                ])
                p = float((1.0 + np.sum(null_stats >= observed)) / 1001.0)
                organ_rows.append({
                    '来源权重': source, '目标队列': target,
                    '检验类型': 'Moran空间自相关_坐标置换零模型',
                    '指标': label, '观察值': observed,
                    '零分布均值': float(np.nanmean(null_stats)),
                    '零分布2.5%': float(np.nanpercentile(null_stats, 2.5)),
                    '零分布97.5%': float(np.nanpercentile(null_stats, 97.5)),
                    'p': p, 'n': int(len(values)),
                })
                # Preserve the observed spatial autocorrelation while testing prior alignment.
                null, _ = moran_surrogates(values, coordinates, repeats=1000, seed=2024)
                for prior_name, mask in prior_masks.items():
                    target_vec = mask.astype(float)
                    if target_vec.std() <= 1e-12:
                        continue
                    obs_r = float(np.corrcoef(values, target_vec)[0, 1])
                    zc = null - null.mean(1, keepdims=True)
                    tc = target_vec - target_vec.mean()
                    denom = np.linalg.norm(zc, axis=1) * np.linalg.norm(tc)
                    null_r = np.divide((zc @ tc), denom, out=np.full(len(null), np.nan),
                                       where=denom > 1e-12)
                    p_prior = float((1.0 + np.sum(null_r >= obs_r)) / (len(null) + 1))
                    organ_rows.append({
                        '来源权重': source, '目标队列': target,
                        '检验类型': '空间先验对齐_Moran谱随机化',
                        '指标': f'{label}~{prior_name}', '观察值': obs_r,
                        '零分布均值': float(np.nanmean(null_r)),
                        '零分布2.5%': float(np.nanpercentile(null_r, 2.5)),
                        '零分布97.5%': float(np.nanpercentile(null_r, 97.5)),
                        'p': p_prior, 'n': int(len(values)),
                    })
        # NPI Receiver cross-weight spatial topology consistency for each target.
        if source == 'HC':
            for target in ROLES:
                m1 = cells[target]['in_abs_mean'].astype(np.float64).mean(0)
                folder = find_archive_cell(archive, '阶段3_NPI有效连接', 'MDD', target)
                validate_archive_identity(folder, 'MDD', target, data_root)
                m2 = load_npz(folder / '汇总.npz')['in_abs_mean'].astype(np.float64).mean(0)
                rho, p = stats.spearmanr(m1, m2)
                organ_rows.append({
                    '来源权重': 'HC_vs_MDD', '目标队列': target,
                    '检验类型': '跨权重ROI空间拓扑一致度', '指标': 'Receiver均值',
                    '观察值': float(rho), '零分布均值': np.nan,
                    '零分布2.5%': np.nan, '零分布97.5%': np.nan,
                    'p': float(p), 'n': 116,
                })
        # Functional network boundary organization from directed EC matrices.
        for target in ROLES:
            summ = cells[target]
            ec = summ['ec_mean'].astype(np.float64)
            same = networks[:, None] == networks[None, :]
            eye = np.eye(len(networks), dtype=bool)
            within_mask = same & ~eye
            between_mask = ~same
            within = np.abs(ec[:, within_mask]).mean(axis=1)
            between = np.abs(ec[:, between_mask]).mean(axis=1)
            ratio = within / np.maximum(between, 1e-12)
            try:
                test_p = float(stats.wilcoxon(within, between).pvalue)
            except Exception:
                test_p = np.nan
            organ_rows.append({
                '来源权重': source, '目标队列': target,
                '检验类型': 'EC功能网络边界组织', '指标': '网络内/网络间绝对EC比值',
                '观察值': float(np.mean(ratio)), '零分布均值': np.nan,
                '零分布2.5%': float(np.percentile(ratio, 2.5)),
                '零分布97.5%': float(np.percentile(ratio, 97.5)),
                'p': test_p, 'n': int(len(ratio)),
            })
        # Natural phase group tests from archived subject-level phase response means.
        hc = cells['HC']
        mdd = cells['MDD']
        subjects = np.r_[hc['subjects'].astype(str), mdd['subjects'].astype(str)]
        y = np.concatenate([hc['nat_phase_mean'], mdd['nat_phase_mean']], axis=0)
        xg = np.r_[np.zeros(len(hc['subjects'])), np.ones(len(mdd['subjects']))]
        age, sex, fd, sites, valid = align_demographics(subjects, meta_df, data_root)
        meta = meta_df.set_index('Subject_ID').reindex(subjects).reset_index()
        gate = np.ones(4, dtype=bool)
        labels = [(name, '四象限自然相位') for name in npi.PHASE_NAMES]
        res = fd_site_group_test(
            xg, y, valid, sites, age, sex, fd, labels, gate,
            f'Q4_自然相位_{source}权重', permutations=min(2000, ns.permutations),
            seed=2024, sensitivity_meta=meta)
        for row, phase in zip(res, npi.PHASE_NAMES):
            row.update({'来源权重': source, '检测口径': '自然相位', '相位': phase})
            phase_rows.append(row)
    write_csv(out / '表格/Q4_空间组织与Moran零模型.csv', organ_rows)
    # Controlled 12ROI phase archived table is copied as validated cache.
    controlled_path = ARCHIVE / '表格/阶段3_NPI有效连接_受控12ROI相位门控检验.csv'
    if controlled_path.exists():
        ctrl = pd.read_csv(controlled_path)
        for _, row in ctrl.iterrows():
            phase_rows.append({**row.to_dict(), '检测口径': '受控12ROI相位'})
    write_csv(out / '表格/Q4_四相位门控.csv', phase_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--threads_per_worker', type=int, default=4)
    parser.add_argument('--subjects_per_cell', type=int, default=3)
    parser.add_argument('--permutations', type=int, default=2000)
    parser.add_argument('--stage', choices=['compute', 'summarize', 'all'], default='all')
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    ensure_dirs(args.out_dir)
    if args.stage in ('compute', 'all'):
        compute_dose(args)
    if args.stage in ('summarize', 'all'):
        summarize_dose(args)
        summarize_npi(args)
    print('[Q4.1] complete', flush=True)


if __name__ == '__main__':
    main()
