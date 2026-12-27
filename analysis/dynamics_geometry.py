"""基础概率模型真实窗口 LEiDA 参照与动力学几何。"""
import argparse
import json
import pickle
import shutil
from pathlib import Path
import numpy as np
import torch
from analysis import brain_states as states
from analysis.mechanistic_features import target_loader, OFFICIAL_NAME


def real_batches(root, out, cohort, split):
    loader, _, _, bundle = target_loader(OFFICIAL_NAME, cohort, split, 64, root)
    src = out/'中间产物/特征'/f'{OFFICIAL_NAME}_HC权重_{cohort}_仅共享人口学_{split}'
    meta = json.loads((src/'身份.json').read_text())
    if bundle['split_hash'] != meta['目标划分哈希']:
        raise ValueError('固定划分不一致')
    for i, batch in enumerate(loader):
        with np.load(src/f'批次_{i:05}.npz') as cache:
            np.testing.assert_array_equal(cache['anchor_subjects'], batch['subj_id'])
            np.testing.assert_array_equal(cache['cutoff'], batch['cutoff'])
        if not batch['future_mask'].all():
            raise ValueError('窗口不完整')
        yield batch, torch.cat((batch['x'][:, :, 0], batch['future']), -1).numpy()


def fit_reference(root, out, work):
    for split in ('train', 'val'):
        for cohort, dest in zip(('HC','MDD'), states.canonical_folders(work, split)):
            dest.mkdir(exist_ok=True, parents=True)
            src = out/'中间产物/特征'/dest.name
            for name in ('身份.json','完成.json'):
                (dest/name).write_bytes((src/name).read_bytes())
            for i, (_, series) in enumerate(real_batches(root,out,cohort,split)):
                np.savez(dest/f'批次_{i:05}.npz', 窗口_真实=series)
    (work/'表格').mkdir(exist_ok=True)
    states.train_leida(work)



def markov(labels, k):
    # 96 帧稀疏计数，使用每行总量 0.5 的均匀先验保证可达。
    counts = np.bincount(labels[:-1]*k+labels[1:],minlength=k*k).reshape(k,k)
    p = counts + 0.5/k
    p /= p.sum(1, keepdims=True)
    pi = np.linalg.solve(np.eye(k)-p.T+1,np.ones(k))
    flux = pi[:,None]*p
    entropy = (flux*np.log(flux/flux.T)).sum()
    z = np.linalg.inv(np.eye(k)-p+pi)
    mfpt = (np.diag(z)-z)/pi
    relax = -1/np.log(np.sort(abs(np.linalg.eigvals(p)))[-2])
    return np.r_[relax,entropy,mfpt[~np.eye(k,dtype=bool)].mean(),pi]


def evaluate(root, out, work):
    ref = work/'中间产物/状态参照'
    with (ref/'LEiDA冻结模型.pkl').open('rb') as stream:
        model = pickle.load(stream)
    shutil.copyfile(work/'表格/LEiDA状态数与重复稳定性.csv',out/'表格/动力学几何_LEiDA状态选择.csv')
    shutil.copyfile(ref/'LEiDA完成.json',out/'说明/动力学几何_LEiDA冻结参数.json')
    for cohort in ('HC','MDD'):
        ids, scores = [], []
        for batch, series in real_batches(root,out,cohort,'test'):
            phase = np.angle(states.signal.hilbert(states.filtered_windows(series),axis=-1))
            labels = model.predict(states.leida_vectors(phase).reshape(-1,116)).reshape(-1,96)
            scores.extend(markov(row,model.n_clusters) for row in labels)
            ids.extend(batch['subj_id'])
        subjects,cube = states.anchor_cube(np.asarray(ids),np.array(scores))
        names = ['松弛时间TR','熵产生率','平均首次通过时间TR']+[f'稳态概率{i+1}' for i in range(model.n_clusters)]
        np.savez(work/f'{cohort}.npz',subjects=subjects,cube=cube,names=names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data_root', 'out_dir', 'work'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--evaluate_only', action='store_true')
    parser.add_argument('--stage', choices=['leida', 'stability', 'all'], default='leida')
    parser.add_argument('--archive', type=Path, default=None)
    args = parser.parse_args()
    if args.stage in ('leida', 'all'):
        if not args.evaluate_only:
            fit_reference(args.data_root, args.out_dir, args.work)
        evaluate(args.data_root, args.out_dir, args.work)
    if args.stage in ('stability', 'all'):
        from model import ROOT as _ROOT
        archive = args.archive or (_ROOT / '废弃方案与文件/results/正式可解释与病理分析')
        stability_spectrum(archive, args.data_root, args.out_dir)


def stability_spectrum(archive, data_root, out_dir, *, permutations=10000, seed=2024):
    """Q3.2 短程线性响应矩阵 J 的主导稳定谱（复特征值统计）与组间审计。

    使用冻结 V8 NPI 脉冲协议缓存的逐锚点 ``ec_h1_8`` 矩阵 J（历史末帧 ±0.02 SD
    脉冲在 H1–8 的归一化线性响应），不重新训练或修改权重。逐锚点计算
    max Re(λ_k)、谱半径 max|λ_k| 与平均对数模长 mean log|λ_k|，并按8锚点计算
    ICC(2,1)，随后控 Age + Sex + Site + Mean_FD_Jenkinson 做站点保持置换检验。
    """
    import json
    from analysis.interpretability import load_npz, save_npz, dump
    from analysis.interpretability_common import (
        ARCHIVE, DEMO, ROLES, find_archive_cell, load_subject_metadata,
        validate_archive_identity, write_csv, align_demographics, fd_site_group_test,
    )
    from analysis.pathology_dynamics import anchor_cube, icc_absolute
    metrics = ('最大实部', '谱半径', '平均对数模长')
    intermediate = Path(out_dir) / '中间产物/短程稳定谱'
    intermediate.mkdir(parents=True, exist_ok=True)
    per_cell = {}
    icc_rows = []
    for source in ROLES:
        for target in ROLES:
            folder = find_archive_cell(Path(archive), '阶段3_NPI有效连接', source, target)
            validate_archive_identity(folder, source, target, Path(data_root))
            chunks = {'subjects': [], 'ec': []}
            for path in sorted(folder.glob('批次_*.npz')):
                data = load_npz(path)
                chunks['subjects'].append(data['subjects'].astype(str))
                chunks['ec'].append(data['ec_h1_8'].astype(np.float64))
            subjects = np.concatenate(chunks['subjects'])
            ec = np.concatenate(chunks['ec'])
            eig = torch.linalg.eigvals(torch.from_numpy(ec).to(torch.complex128)).numpy()
            max_real = eig.real.max(axis=1)
            radius = np.abs(eig).max(axis=1)
            mean_log = np.log(np.maximum(np.abs(eig), 1e-12)).mean(axis=1)
            anchor_metrics = np.stack([max_real, radius, mean_log], axis=-1).astype(np.float32)
            unique, cube = anchor_cube(subjects, anchor_metrics)
            icc = icc_absolute(cube)
            save_npz(intermediate / f'{source}_{target}.npz',
                     subjects=unique, cube=cube.astype(np.float32), icc=icc,
                     metric_names=np.asarray(metrics, str))
            for j, metric in enumerate(metrics):
                icc_rows.append({
                    '来源权重': source, '目标队列': target, '指标': metric,
                    'ICC': float(icc[j]), '通过ICC门槛': bool(icc[j] >= .5),
                    '被试数': int(len(unique)), '锚点数': int(8),
                })
            per_cell[(source, target)] = dict(subjects=unique, cube=cube, icc=icc)
    write_csv(Path(out_dir) / '表格/Q3_短程稳定谱ICC.csv', icc_rows)

    meta_df = load_subject_metadata(Path(data_root))
    rows = []
    for source in ROLES:
        hc = per_cell[(source, 'HC')]
        mdd = per_cell[(source, 'MDD')]
        subjects = np.r_[hc['subjects'], mdd['subjects']]
        y = np.concatenate([hc['cube'].mean(1), mdd['cube'].mean(1)], axis=0)
        x_group = np.r_[np.zeros(len(hc['subjects'])), np.ones(len(mdd['subjects']))]
        age, sex, fd, sites, valid = align_demographics(subjects, meta_df, Path(data_root))
        meta = meta_df.set_index('Subject_ID').reindex(subjects).reset_index()
        gate = (hc['icc'] >= .5) & (mdd['icc'] >= .5)
        labels = [(m, '全脑') for m in metrics]
        res = fd_site_group_test(
            x_group, y, valid, sites, age, sex, fd, labels, gate,
            f'Q3_稳定谱_{source}权重', permutations=permutations, seed=seed,
            sensitivity_meta=meta)
        for row, label in zip(res, labels):
            j = metrics.index(label[0])
            row.update({
                '来源权重': source, '脑区或网络': label[1],
                'HC_ICC': float(hc['icc'][j]), 'MDD_ICC': float(mdd['icc'][j]),
                'HC均值': float(np.nanmean(y[hc['subjects'].shape[0]:][:, j]) if False else
                                np.nanmean(y[x_group == 0, j])),
                'MDD均值': float(np.nanmean(y[x_group == 1, j])),
            })
        rows.extend(res)
    write_csv(Path(out_dir) / '表格/Q3_短程稳定谱组差.csv', rows)
    return rows
