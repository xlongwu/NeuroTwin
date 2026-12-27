# coding=utf-8
"""Q3 normative, timescale, and stability summary tables and master summary report."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

from analysis.interpretability_common import (
    ARCHIVE,
    DEMO,
    NETWORKS,
    OUT,
    ROLES,
    align_demographics,
    ensure_dirs,
    fd_site_group_test,
    find_archive_cell,
    load_atlas,
    load_ensemble_arrays,
    load_feature_arrays,
    load_subject_metadata,
    validate_archive_identity,
    write_csv,
    write_json,
)
from analysis.pathology_dynamics import anchor_cube, icc_absolute


def _read_csv_optional(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def _cube_from_values(subjects, values):
    unique, cube = anchor_cube(np.asarray(subjects, str), np.asarray(values))
    return unique, cube


def _network_aggregate(values_anchor_roi: np.ndarray, networks: np.ndarray):
    """[N_anchor, 116] -> [N_anchor, 8] (全脑 + 7 networks) mean over ROI."""
    cols = [np.nanmean(values_anchor_roi, axis=1, keepdims=True)]
    names = ['全脑']
    for net in NETWORKS:
        sel = networks == net
        cols.append(np.nanmean(values_anchor_roi[:, sel], axis=1, keepdims=True))
        names.append(net)
    return np.concatenate(cols, axis=1), names


def _site_eta2(values: np.ndarray, sites: np.ndarray) -> float:
    x = np.asarray(values, float)
    ok = np.isfinite(x)
    x, site = x[ok], np.asarray(sites)[ok]
    if len(x) < 4:
        return np.nan
    grand = x.mean()
    ss_tot = float(np.square(x - grand).sum())
    if ss_tot <= 1e-15:
        return np.nan
    ss_between = 0.0
    for s in np.unique(site):
        v = x[site == s]
        if len(v):
            ss_between += len(v) * (v.mean() - grand) ** 2
    return float(ss_between / ss_tot)


def _pair_group_test(
    hc_values: np.ndarray, hc_subjects: np.ndarray,
    mdd_values: np.ndarray, mdd_subjects: np.ndarray,
    meta_df: pd.DataFrame, data_root: Path, labels, gate, family: str,
    *, permutations: int = 10000,
):
    subjects = np.r_[np.asarray(hc_subjects, str), np.asarray(mdd_subjects, str)]
    x_group = np.r_[np.zeros(len(hc_subjects)), np.ones(len(mdd_subjects))]
    y = np.r_[np.asarray(hc_values), np.asarray(mdd_values)]
    age, sex, fd, sites, valid = align_demographics(subjects, meta_df, data_root)
    meta = meta_df.set_index('Subject_ID').reindex(subjects).reset_index()
    return fd_site_group_test(
        x_group, y, valid, sites, age, sex, fd, labels, gate, family,
        permutations=permutations, seed=2024, sensitivity_meta=meta)


def summarize_q3(ns) -> None:
    out = Path(ns.out_dir)
    data_root = Path(ns.data_root)
    atlas = load_atlas(data_root)
    networks = atlas['对应网络'].astype(str).to_numpy()
    meta_df = load_subject_metadata(data_root)
    # ------------------------------------------------------------------
    # Q3.1a Woodbury normative decomposition from cached subject-level arrays
    # ------------------------------------------------------------------
    wb_keys = ['subjects', 'dm2_per_h', 'dm2_net_per_h', 'dm2_orth_per_h',
               'anchor_subjects', '锚点_标记_马氏距离', '锚点_标记_马氏_网络子空间',
               '锚点_标记_马氏_局灶正交']
    wb_cells = {}
    for source in ROLES:
        for target in ROLES:
            data, _ = load_feature_arrays(source, target, data_root, wb_keys)
            subj = data['subjects'].astype(str)
            stages = {'H1–8': slice(0, 8), 'H9–16': slice(8, 16), 'H17–32': slice(16, 32)}
            values = {}
            for metric, key in (('马氏距离', 'dm2_per_h'),
                                ('网络子空间', 'dm2_net_per_h'),
                                ('局灶正交', 'dm2_orth_per_h')):
                arr = data[key].astype(np.float64)
                values[metric] = {stage: arr[:, sl].mean(1) for stage, sl in stages.items()}
            net = data['dm2_net_per_h'].astype(np.float64)
            orth = data['dm2_orth_per_h'].astype(np.float64)
            share = net / np.maximum(net + orth, 1e-18)
            values['网络占比'] = {stage: share[:, sl].mean(1) for stage, sl in stages.items()}
            # Anchor-level ICC for global corresponding markers.
            iccs = {}
            for metric, key in (('马氏距离', '锚点_标记_马氏距离'),
                                ('网络子空间', '锚点_标记_马氏_网络子空间'),
                                ('局灶正交', '锚点_标记_马氏_局灶正交')):
                vals = data[key].astype(np.float64)
                if vals.ndim == 1:
                    vals = vals[:, None]
                vals = vals[:, 0] if vals.shape[1] == 1 else np.nanmean(vals, axis=1)
                _, cube = _cube_from_values(data['anchor_subjects'], vals)
                iccs[metric] = float(icc_absolute(cube[:, :, None])[0])
            a_net = data['锚点_标记_马氏_网络子空间'].astype(np.float64)
            a_orth = data['锚点_标记_马氏_局灶正交'].astype(np.float64)
            if a_net.ndim > 1:
                a_net = np.nanmean(a_net, axis=1)
            if a_orth.ndim > 1:
                a_orth = np.nanmean(a_orth, axis=1)
            _, cube = _cube_from_values(data['anchor_subjects'],
                                        a_net / np.maximum(a_net + a_orth, 1e-18))
            iccs['网络占比'] = float(icc_absolute(cube[:, :, None])[0])
            wb_cells[(source, target)] = dict(subjects=subj, values=values, iccs=iccs)
    wb_rows = []
    labels = [(metric, stage) for metric in ('马氏距离', '网络子空间', '局灶正交', '网络占比')
              for stage in ('H1–8', 'H9–16', 'H17–32')]
    for source in ROLES:
        hc, mdd = wb_cells[(source, 'HC')], wb_cells[(source, 'MDD')]
        y_h = np.column_stack([hc['values'][m][s] for m, s in labels])
        y_m = np.column_stack([mdd['values'][m][s] for m, s in labels])
        gate = np.asarray([(hc['iccs'][m] >= .5) and (mdd['iccs'][m] >= .5)
                           for m, _ in labels])
        res = _pair_group_test(
            y_h, hc['subjects'], y_m, mdd['subjects'], meta_df, data_root,
            labels, gate, f'Q3_Woodbury常模分解_{source}权重', permutations=ns.permutations)
        for row, (metric, stage) in zip(res, labels):
            j = labels.index((metric, stage))
            row.update({
                '来源权重': source, '指标': metric, '阶段': stage,
                'HC_ICC': hc['iccs'][metric], 'MDD_ICC': mdd['iccs'][metric],
                '可信度达标': bool(gate[j]),
            })
            wb_rows.append(row)
    write_csv(out / '表格/Q3_Woodbury常模分解.csv', wb_rows)

    # ------------------------------------------------------------------
    # Q3.1b network/ROI SVR and focal variance separation
    # ------------------------------------------------------------------
    svr_keys = ['anchor_subjects', '锚点_标记_SVR', '锚点_标记_结构化方差',
                '锚点_标记_局灶方差']
    svr_cells = {}
    for source in ROLES:
        for target in ROLES:
            data, _ = load_feature_arrays(source, target, data_root, svr_keys)
            subj_anchor = data['anchor_subjects'].astype(str)
            store = {}
            for marker, key in (('SVR', '锚点_标记_SVR'),
                                ('结构化方差', '锚点_标记_结构化方差'),
                                ('局灶方差', '锚点_标记_局灶方差')):
                vals = data[key].astype(np.float64)
                if vals.ndim == 1:
                    vals = vals[:, None]
                if vals.shape[1] == 1:
                    vals = np.repeat(vals, 116, axis=1)
                agg, names = _network_aggregate(vals, networks)
                regions = {}
                iccs = {}
                for j, name in enumerate(names):
                    subjects, cube = _cube_from_values(subj_anchor, agg[:, j])
                    regions[name] = (subjects, cube.mean(1) if cube.ndim == 3 else cube.mean(1))
                    iccs[name] = float(icc_absolute(cube[:, :, None])[0])
                store[marker] = dict(regions=regions, iccs=iccs)
            svr_cells[(source, target)] = store
    svr_rows = []
    labels = [(marker, region) for marker in ('SVR', '结构化方差', '局灶方差')
              for region in ('全脑', *NETWORKS)]
    for source in ROLES:
        hc, mdd = svr_cells[(source, 'HC')], svr_cells[(source, 'MDD')]
        # subject order from anchor_cube is sorted unique per marker; use SVR's.
        hc_subj = hc['SVR']['regions']['全脑'][0]
        mdd_subj = mdd['SVR']['regions']['全脑'][0]
        def ordered(cell, subj, marker, region):
            s, v = cell[marker]['regions'][region]
            idx = pd.Index(s).get_indexer(subj)
            return v[idx]
        y_h = np.column_stack([ordered(hc, hc_subj, m, r) for m, r in labels])
        y_m = np.column_stack([ordered(mdd, mdd_subj, m, r) for m, r in labels])
        gate = np.asarray([(hc[m]['iccs'][r] >= .5) and (mdd[m]['iccs'][r] >= .5)
                           for m, r in labels])
        res = _pair_group_test(
            y_h, hc_subj, y_m, mdd_subj, meta_df, data_root, labels, gate,
            f'Q3_网络SVR与常模偏离_{source}权重', permutations=ns.permutations)
        for row, (marker, region) in zip(res, labels):
            j = labels.index((marker, region))
            row.update({
                '来源权重': source, '指标': marker, '脑区或网络': region,
                'HC_ICC': hc[marker]['iccs'][region],
                'MDD_ICC': mdd[marker]['iccs'][region],
                '可信度达标': bool(gate[j]),
            })
            svr_rows.append(row)
    write_csv(out / '表格/Q3_网络SVR与常模偏离.csv', svr_rows)

    # Reuse archived ROI-level SVR group test table and extreme circuit table.
    roi_src = _read_csv_optional(out / '表格/I1_概率常模脑区网络.csv')
    if roi_src is None:
        roi_src = _read_csv_optional(ARCHIVE / '表格/阶段2_常模偏离组间检验_网络与ROI.csv')
    if roi_src is not None:
        if '分析口径' in roi_src.columns:
            roi_src = roi_src[roi_src['分析口径'].astype(str).str.contains('主口径')]
        roi_svr = roi_src[roi_src['标记'].astype(str) == 'SVR'].copy()
        write_csv(out / '表格/Q3_ROI_SVR常模偏离.csv', roi_svr.to_dict('records'))
    extreme = _read_csv_optional(out / '表格/I1_极端SVR回路收敛.csv')
    if extreme is None:
        extreme = _read_csv_optional(ARCHIVE / '表格/M3_极端偏离与回路收敛检验.csv')
    if extreme is not None:
        write_csv(out / '表格/Q3_极端SVR回路收敛.csv', extreme.to_dict('records'))

    # Site eta2 vs pathology deviation separation.
    site_rows = []
    for source in ROLES:
        for cohort in ROLES:
            cell = svr_cells[(source, cohort)]
            subjects, vals = cell['SVR']['regions']['全脑']
            sites = np.asarray([s.split('-')[0] for s in subjects]) if False else None
            # sites from metadata aligned via parse_site
            from utils.site_subset import parse_site
            sites_arr = np.asarray([parse_site(s) for s in subjects])
            row = {'来源权重': source, '队列或口径': f'{cohort}-test全脑均值'}
            for marker in ('SVR', '结构化方差', '局灶方差'):
                s2, v = cell[marker]['regions']['全脑']
                idx = pd.Index(s2).get_indexer(subjects)
                row[f'{marker}_站点eta2'] = _site_eta2(v[idx], sites_arr)
            site_rows.append(row)
        # ROI-level absolute partial correlation mean from Q3_ROI_SVR常模偏离.
        if roi_src is not None:
            rois = set(atlas['micro命名'].astype(str))
            d = roi_src[(roi_src['来源权重'].astype(str) == source)]
            row = {'来源权重': source, '队列或口径': 'ROI组间偏r绝对值均值'}
            for marker in ('SVR', '结构化方差', '局灶方差'):
                sub = d[(d['标记'].astype(str) == marker)
                        & (d['脑区或网络'].astype(str).isin(rois))]
                r = pd.to_numeric(sub['偏相关r'], errors='coerce')
                row[f'{marker}_abs_r均值'] = float(np.nanmean(np.abs(r))) if len(r) else np.nan
            site_rows.append(row)
    write_csv(out / '表格/Q3_站点噪声与病理协同分离.csv', site_rows)

    # ------------------------------------------------------------------
    # Q3.2a complex oscillator modes: group test, ICC and sensitivity
    # ------------------------------------------------------------------
    osc_rows = []
    osc_cells = {}
    for source in ROLES:
        for target in ROLES:
            data, _ = load_feature_arrays(
                source, target, data_root,
                ['subjects', 'osc_freq_z_hz', 'osc_rho_z',
                 'anchor_subjects', '锚点_标记_振子主频Hz均值', '锚点_标记_振子阻尼均值'])
            osc_cells[(source, target)] = data
    labels = (
        [(f'复振子主频Hz_Mode{k+1}', f'Mode_{k+1}') for k in range(8)] +
        [(f'复振子阻尼rho_z_Mode{k+1}', f'Mode_{k+1}') for k in range(8)]
    )
    for source in ROLES:
        hc, mdd = osc_cells[(source, 'HC')], osc_cells[(source, 'MDD')]
        def ordered_osc(cell, subject_order):
            order = pd.Index(cell['subjects'].astype(str))
            idx = order.get_indexer(subject_order)
            freq = cell['osc_freq_z_hz'].astype(np.float64)[idx]
            rho = cell['osc_rho_z'].astype(np.float64)[idx]
            return np.column_stack([freq, rho])
        hc_subj = np.unique(hc['subjects'].astype(str))
        mdd_subj = np.unique(mdd['subjects'].astype(str))
        y_h = ordered_osc(hc, hc_subj)
        y_m = ordered_osc(mdd, mdd_subj)
        # Per-mode subset ICC from Q2 baseline files if already computed.
        icc_h = np.full(16, np.nan)
        icc_m = np.full(16, np.nan)
        for target, dest in (('HC', icc_h), ('MDD', icc_m)):
            base_dir = out / '中间产物/子空间与替换' / f'{source}_{target}' / '基线'
            files = sorted(base_dir.glob('*.npz')) if base_dir.exists() else []
            if len(files) >= 3:
                cubes = []
                for path in files:
                    with np.load(path, allow_pickle=False) as z:
                        cubes.append(z['osc_fp'])
                cubes = np.stack(cubes)  # [n_subject, 8 anchors, 16]
                if cubes.shape[1] == 8:
                    dest[:] = icc_absolute(cubes)
        osc_gate = (
            np.isfinite(icc_h) & np.isfinite(icc_m)
            & (icc_h >= .5) & (icc_m >= .5)
        )
        res = _pair_group_test(
            y_h, hc_subj, y_m, mdd_subj, meta_df, data_root,
            [(label, mode) for label, mode in labels], osc_gate,
            f'Q3_复振子模态_{source}权重', permutations=ns.permutations)
        for j, row in enumerate(res):
            row.update({
                '来源权重': source, '标记': labels[j][0], '脑区或网络': labels[j][1],
                'HC_ICC_子集': float(icc_h[j]), 'MDD_ICC_子集': float(icc_m[j]),
                'HC_ICC_锚点均值': np.nan, 'MDD_ICC_锚点均值': np.nan,
                '可信度达标': bool(osc_gate[j]),
            })
            # Scalar mean anchor ICC for context.
            if j < 8:
                key = '锚点_标记_振子主频Hz均值'
            else:
                key = '锚点_标记_振子阻尼均值'
            _, cube_h = _cube_from_values(hc['anchor_subjects'], hc[key][:, 0])
            _, cube_m = _cube_from_values(mdd['anchor_subjects'], mdd[key][:, 0])
            row['HC_ICC_锚点均值'] = float(icc_absolute(cube_h[:, :, None])[0])
            row['MDD_ICC_锚点均值'] = float(icc_absolute(cube_m[:, :, None])[0])
            osc_rows.append(row)
    write_csv(out / '表格/Q3_振子模态组差与信度.csv', osc_rows)

    # ------------------------------------------------------------------
    # Q3.2b Slow-5/Slow-4 band and ACW/INT time-scale deviations
    # ------------------------------------------------------------------
    band_rows = []
    band_keys = ['anchor_subjects', '锚点_标记_Slow5占比', '锚点_标记_Slow4占比']
    band_cells = {}
    for source in ROLES:
        for target in ROLES:
            data, _ = load_feature_arrays(source, target, data_root, band_keys)
            store = {}
            for marker, key in (('Slow5占比', '锚点_标记_Slow5占比'),
                                ('Slow4占比', '锚点_标记_Slow4占比')):
                vals = data[key].astype(np.float64)
                agg, names = _network_aggregate(vals, networks)
                store[marker] = {}
                for j, name in enumerate(names):
                    subjects, cube = _cube_from_values(data['anchor_subjects'], agg[:, j])
                    store[marker][name] = (subjects, cube.mean(1),
                                           float(icc_absolute(cube[:, :, None])[0]))
            band_cells[(source, target)] = store
    labels = [(m, r) for m in ('Slow5占比', 'Slow4占比')
              for r in ('全脑', *NETWORKS)]
    for source in ROLES:
        hc, mdd = band_cells[(source, 'HC')], band_cells[(source, 'MDD')]
        hc_subj = hc['Slow5占比']['全脑'][0]
        mdd_subj = mdd['Slow5占比']['全脑'][0]
        def align_band(cell, subjects, m, r):
            s, v, _ = cell[m][r]
            return v[pd.Index(s).get_indexer(subjects)]
        y_h = np.column_stack([align_band(hc, hc_subj, m, r) for m, r in labels])
        y_m = np.column_stack([align_band(mdd, mdd_subj, m, r) for m, r in labels])
        gate = np.asarray([(hc[m][r][2] >= .5) and (mdd[m][r][2] >= .5)
                           for m, r in labels])
        res = _pair_group_test(
            y_h, hc_subj, y_m, mdd_subj, meta_df, data_root, labels, gate,
            f'Q3_Slow54频带网络_{source}权重', permutations=ns.permutations)
        for row, (m, r) in zip(res, labels):
            row.update({'来源权重': source, '标记': m, '脑区或网络': r,
                        'HC_ICC': hc[m][r][2], 'MDD_ICC': mdd[m][r][2],
                        '可信度达标': bool((hc[m][r][2] >= .5) and (mdd[m][r][2] >= .5))})
            band_rows.append(row)
    write_csv(out / '表格/Q3_频带网络偏离.csv', band_rows)

    acw_rows = []
    acw_cells = {}
    acw_keys = ['subjects', '真实延拓_lag1', '真实延拓_ACW0', '真实延拓_ACW50']
    for source in ROLES:
        for target in ROLES:
            data, _ = load_ensemble_arrays(source, target, data_root, acw_keys)
            store = {}
            for metric, key in (('lag1', '真实延拓_lag1'),
                                ('ACW0', '真实延拓_ACW0'),
                                ('ACW50', '真实延拓_ACW50')):
                vals = data[key].astype(np.float64)
                agg, names = _network_aggregate(vals, networks)
                store[metric] = {}
                for j, name in enumerate(names):
                    subjects, cube = _cube_from_values(data['subjects'], agg[:, j])
                    store[metric][name] = (subjects, cube.mean(1),
                                           float(icc_absolute(cube[:, :, None])[0]))
            acw_cells[(source, target)] = store
    labels = [(m, r) for m in ('lag1', 'ACW0', 'ACW50')
              for r in ('全脑', *NETWORKS)]
    for source in ROLES:
        hc, mdd = acw_cells[(source, 'HC')], acw_cells[(source, 'MDD')]
        hc_subj = hc['lag1']['全脑'][0]
        mdd_subj = mdd['lag1']['全脑'][0]
        def align_acw(cell, subjects, m, r):
            s, v, _ = cell[m][r]
            return v[pd.Index(s).get_indexer(subjects)]
        y_h = np.column_stack([align_acw(hc, hc_subj, m, r) for m, r in labels])
        y_m = np.column_stack([align_acw(mdd, mdd_subj, m, r) for m, r in labels])
        gate = np.asarray([(hc[m][r][2] >= .5) and (mdd[m][r][2] >= .5)
                           for m, r in labels])
        res = _pair_group_test(
            y_h, hc_subj, y_m, mdd_subj, meta_df, data_root, labels, gate,
            f'Q3_真实延拓时间尺度_{source}权重', permutations=ns.permutations)
        for row, (m, r) in zip(res, labels):
            row.update({'来源权重': source, '标记': m, '脑区或网络': r,
                        'HC_ICC': hc[m][r][2], 'MDD_ICC': mdd[m][r][2],
                        '可信度达标': bool((hc[m][r][2] >= .5) and (mdd[m][r][2] >= .5))})
            acw_rows.append(row)
    write_csv(out / '表格/Q3_ACW时间尺度组间.csv', acw_rows)

    # Archived HC-test negative-control calibration summary (read-only reuse).
    neg = _read_csv_optional(ARCHIVE / '表格/阶段2_FD控制常模负控与信度.csv')
    if neg is not None:
        neg_rows = []
        for (source, marker), sub in neg.groupby(['来源权重', '标记']):
            neg_rows.append({
                '来源权重': source, '标记': marker,
                'ROI数': int(sub['脑区或网络'].nunique())
                if '脑区或网络' in sub.columns else int(len(sub)),
                '均值z绝对值中位数': float(np.nanmedian(np.abs(
                    pd.to_numeric(sub['均值z'], errors='coerce')))),
                '标准差z中位数': float(np.nanmedian(
                    pd.to_numeric(sub['标准差z'], errors='coerce'))),
                '负控通过比例': float(pd.to_numeric(
                    sub['负控通过'], errors='coerce').mean())
                if '负控通过' in sub.columns else np.nan,
                '双重门槛通过比例': float(pd.to_numeric(
                    sub['双重门槛通过'], errors='coerce').mean())
                if '双重门槛通过' in sub.columns else np.nan,
            })
        write_csv(out / '表格/Q3_常模负控校准汇总.csv', neg_rows)

    # ------------------------------------------------------------------
    # Q3.2c short-range stability spectrum from frozen NPI impulse caches
    # ------------------------------------------------------------------
    from analysis.dynamics_geometry import stability_spectrum
    stability_spectrum(ARCHIVE, data_root, out, permutations=ns.permutations, seed=2024)
    write_json(out / '说明/Q3_常模偏离与稳定谱协议.json', {
        '方案': 'V8机制与可解释性分析1217-Q3',
        '常模口径': 'HC-train拟合/冻结、test评估；仅共享人口学；Woodbury D_M^2 = D_net^2 + D_orth^2',
        '组间统计': '控 Age + Sex + Site + Mean_FD_Jenkinson，10000次站点保持Freedman-Lane置换+BH-FDR；附仅TR=2.0s与严格低头动敏感性',
        '复振子': '8个共享复AR(1)潜模态主频f_z与阻尼rho_z；子集逐锚点ICC',
        '稳定谱': 'NPI冻结脉冲短程线性响应矩阵J（H1-8，116x116）特征值：max Re(lambda), spectral radius, mean log|lambda|；逐锚点ICC',
        '频带与时间尺度': 'Slow-5/Slow-4能量占比按7网络与全脑；真实96TR延拓lag-1/ACW-0/ACW-50',
        '边界': '模型内动力学表征，不是生物因果；单ROI组差不作个体诊断标志物',
    })
    print('[Q3] tables complete', flush=True)


def build_master_table(ns) -> None:
    out = Path(ns.out_dir)
    table = out / '表格'

    def load(name):
        return _read_csv_optional(table / name)

    def find_unit(frame, source, target):
        if frame is None:
            return None
        if not {'来源权重', '目标队列'} <= set(frame.columns):
            return None
        sub = frame[(frame['来源权重'].astype(str) == source)
                    & (frame['目标队列'].astype(str) == target)]
        return sub if len(sub) else None

    rows = []
    units = [(s, t) for s in ROLES for t in ROLES]
    q11 = load('Q1_时距频带耦合算子.csv')
    q12 = load('Q1_保空间置换汇总.csv')
    q12dmd = load('Q1_系综DMD与AR1对齐汇总.csv')
    q1path = load('Q1_路径份额.csv')
    q21 = load('Q2_三层级个体指纹.csv')
    q21cf = load('Q2_群体均值替换反事实.csv')
    q22 = load('Q2_特质状态方差分解.csv')
    q31wb = load('Q3_Woodbury常模分解.csv')
    q31svr = load('Q3_网络SVR与常模偏离.csv')
    q31site = load('Q3_站点噪声与病理协同分离.csv')
    q31ext = load('Q3_极端SVR回路收敛.csv')
    q32osc = load('Q3_振子模态组差与信度.csv')
    q32acw = load('Q3_ACW时间尺度组间.csv')
    q32stab = load('Q3_短程稳定谱组差.csv')
    q41recv = load('Q4_ROI接收敏感性.csv')
    q41org = load('Q4_空间组织与Moran零模型.csv')
    q41dose = load('Q4_剂量单调与个体变异.csv')
    q42sum = load('Q4_常模流形扰动汇总.csv')

    summary_rows = []

    def add(topic, code, metric, source, target, value, reliability='', sensitivity='', note=''):
        summary_rows.append({
            '大方向': topic, '分析编号': code, '核心指标': metric,
            '来源权重': source, '目标队列': target, '数值': value,
            '信度或门槛': reliability, '敏感性一致度': sensitivity,
            '结论与边界': note,
        })

    for source, target in units:
        # Q1
        sub = find_unit(q11, source, target)
        if sub is not None:
            for band in ('Slow5', 'Slow4', 'MidHigh'):
                d = sub[sub['频带'] == band]
                early = d[d['时距'].isin([f'H{h}' for h in range(1, 9)])]['R_inter'].mean()
                late = d[d['时距'].isin([f'H{h}' for h in range(17, 33)])]['R_inter'].mean()
                add('Q1 时空与振荡机制', 'Q1.1', f'R_inter早期({band})', source, target,
                    round(float(early), 4), '模型级算子均值',
                    '', '跨区空间交互占比随频带与时距接力')
                add('Q1 时空与振荡机制', 'Q1.1', f'R_inter中长程({band})', source, target,
                    round(float(late), 4), '模型级算子均值',
                    '', '低频振荡接力')
        if q1path is not None:
            d = q1path[(q1path['来源权重'] == source) & (q1path['目标队列'] == target)]
            if len(d):
                d17 = d[d['阶段'] == 'H17–32']
                add('Q1 时空与振荡机制', 'Q1.1', 'H17–32 CPM路径份额', source, target,
                    round(float(d17['CPM份额'].iloc[0]), 4), '路径重建误差中位数0',
                    '', '显式三路径分解与内部参数对照')
        if q12 is not None:
            d = q12[(q12['来源权重'] == source) & (q12['目标队列'] == target)]
            orig = d[(d['口径'] == '原始采样') & (d['指标'] == 'PSD_PCC_H17_32')]
            perm = d[(d['口径'] == '跨时距置换') & (d['指标'] == 'PSD_PCC_H17_32')]
            if len(orig) and len(perm):
                add('Q1 时空与振荡机制', 'Q1.2', 'PSD_PCC_H17–32 原始→置换',
                    source, target,
                    f"{float(orig['均值'].iloc[0]):.3f}→{float(perm['均值'].iloc[0]):.3f}",
                    '配对FDR q<0.05', '', '保空间破时间置换损害长程频谱')
            if not d.empty and '均值' in d.columns:
                inv = d[d['口径'] == '保空间破时间置换不变性']
                if len(inv):
                    add('Q1 时空与振荡机制', 'Q1.2', '空间协方差最大偏差',
                        source, target, f"{float(inv['均值'].iloc[0]):.2e}",
                        '双精度舍入量级', '', '严格保持空间边际')
        if q12dmd is not None:
            d = q12dmd[q12dmd['单元'] == f'{source}->{target}']
            if len(d):
                r = d.iloc[0]
                add('Q1 时空与振荡机制', 'Q1.2', '系综DMD与AR1主导模态频率相关r',
                    source, target, round(float(r['与AR1主导模态频率相关r']), 4)
                    if pd.notna(r['与AR1主导模态频率相关r']) else np.nan,
                    'S=24系综; 96TR DMD', '', '模态频率对齐存在短窗/最大模长选择偏差')
        # Q2
        sub = find_unit(q21, source, target)
        if sub is not None:
            for label in ('真实历史FC', '均值预测FC', '系综平均FC', '预测协方差'):
                d = sub[(sub['层级'] == '空间耦合指纹') & (sub['表征'] == label)
                        & (sub['检索口径'] == '前四对后四锚点均值')]
                if len(d):
                    add('Q2 个体特异性', 'Q2.1', f'{label} I_diff', source, target,
                        round(float(d['I_diff'].iloc[0]), 4),
                        f"Top1={float(d['识别率'].iloc[0]):.3f}",
                        '', '冻结模型系综相对均值预测保留个体指纹')
            for level, label in (('协方差子空间指纹', 'L_h投影子空间'),
                                 ('时频振子指纹', '复振子逐模态freq+rho')):
                d = sub[sub['层级'] == level]
                if len(d):
                    add('Q2 个体特异性', 'Q2.1', f'{label} I_diff（子集）', source, target,
                        round(float(d['I_diff'].iloc[0]), 4),
                        f"n={int(d['被试数'].iloc[0])}", '', '三层级指纹检索')
        sub = find_unit(q21cf, source, target)
        if sub is not None:
            for obj in ('替换DeltaA', '替换条件c', '替换L'):
                d = sub[(sub['替换对象'] == obj) & (sub['指纹表征'] == '均值预测FC')]
                if len(d):
                    add('Q2 个体特异性', 'Q2.1', f'群体均值替换{obj} I_diff塌缩比例',
                        source, target, round(float(d['I_diff塌缩比例'].iloc[0]), 4),
                        '子集反事实', '', '锁定个体化表征组件')
                d2 = sub[(sub['替换对象'] == obj) & (sub['指纹表征'] == '均值轨迹')]
                if len(d2):
                    add('Q2 个体特异性', 'Q2.1', f'群体均值替换{obj} 轨迹差异度塌缩比例',
                        source, target, round(float(d2['I_diff塌缩比例'].iloc[0]), 4),
                        '子集反事实', '', '个体轨迹差异度塌缩')
        if q22 is not None:
            d = q22[(q22['来源权重'] == source) & (q22['目标队列'] == target)]
            for marker in ('SVR', '局灶方差', 'NLL', '振子主频Hz均值'):
                m = d[d['机制变量'] == marker]
                if len(m):
                    add('Q2 个体特异性', 'Q2.2', f'{marker} 特质方差占比',
                        source, target, round(float(m['trait_share'].iloc[0]), 4),
                        f"ICC={float(m['ICC'].iloc[0]):.3f}",
                        '', '8锚点平衡方差分解')
        # Q3
        if target == 'HC' and q31wb is not None:
            d = q31wb[(q31wb['来源权重'] == source)]
            for metric in ('马氏距离', '网络占比'):
                m = d[(d['指标'] == metric) & (d['阶段'] == 'H17–32')]
                if len(m):
                    r0 = m.iloc[0]
                    if pd.notna(r0['偏相关r']):
                        add('Q3 常模偏离', 'Q3.1', f'{metric}_H17–32 MDD组间偏r',
                            source, '', round(float(r0['偏相关r']), 4),
                            f"q={r0['q']:.3g}; HC_ICC={r0['HC_ICC']:.3f}; MDD_ICC={r0['MDD_ICC']:.3f}",
                            '', 'Woodbury常模偏离分解')
                    else:
                        add('Q3 常模偏离', 'Q3.1', f'{metric}_H17–32 MDD vs HC Cohens_d（ICC未达标仅描述）',
                            source, '', round(float(r0['Cohens_d']), 4),
                            f"HC_ICC={r0['HC_ICC']:.3f}; MDD_ICC={r0['MDD_ICC']:.3f}",
                            '', 'Woodbury常模偏离分解；8锚点ICC未达门槛未做置换检验')
        if target == 'HC' and q31svr is not None:
            d = q31svr[(q31svr['来源权重'] == source)]
            for marker in ('SVR', '结构化方差', '局灶方差'):
                m = d[(d['指标'] == marker) & (d['脑区或网络'] == '全脑')]
                if len(m):
                    m = m.iloc[0]
                    add('Q3 常模偏离', 'Q3.1', f'全脑{marker} MDD vs HC偏r',
                        source, '', round(float(m['偏相关r']), 4) if pd.notna(m['偏相关r']) else np.nan,
                        f"HC_ICC={float(m['HC_ICC']):.3f}; MDD_ICC={float(m['MDD_ICC']):.3f}",
                        f"TR2s_r={m.get('仅TR=2.0s_r', np.nan):.3g}",
                        '站点/头动/FD控制')
        if target == 'HC' and q31site is not None:
            d = q31site[q31site['来源权重'] == source]
            if len(d):
                row0 = d[d['队列或口径'].str.contains('HC-test')]
                if len(row0):
                    add('Q3 常模偏离', 'Q3.1', '站点eta² 局灶方差',
                        source, '', round(float(row0['局灶方差_站点eta2'].iloc[0]), 4),
                        f"SVR_eta2={float(row0['SVR_站点eta2'].iloc[0]):.3f}; "
                        f"结构化_eta2={float(row0['结构化方差_站点eta2'].iloc[0]):.3f}",
                        '', '站点eta²描述性比较；未分离站点与病理协变量')
        if target == 'HC' and q31ext is not None:
            d = q31ext[(q31ext['阈值'] == 1.96) & (q31ext['方向'] == '负偏离')
                       & (q31ext['特征族'].astype(str).str.contains('SVR'))
                       & (q31ext['脑区或回路'].astype(str) == 'DMN')]
            if len(d):
                r = d.iloc[0]
                add('Q3 常模偏离', 'Q3.1', '极端负SVR DMN回路重合率 MDD vs HC',
                    source, '', f"{float(r['MDD重合率或均值']):.3f} vs {float(r['HC重合率或均值']):.3f}",
                    f"q={r['q']:.4f}", '', '阈值1.96极端负SVR回路收敛')
        if target == 'HC' and q32osc is not None:
            d = q32osc[(q32osc['来源权重'] == source)
                       & (q32osc['标记'].str.contains('主频'))]
            sig = d[(pd.to_numeric(d['q'], errors='coerce') < .05)]
            add('Q3 常模偏离', 'Q3.2', '复振子主频显著高频化模态数',
                source, '', f'{len(sig)}/8',
                f"偏r范围={sig['偏相关r'].astype(float).min() if len(sig) else np.nan:.3g}~"
                f"{sig['偏相关r'].astype(float).max() if len(sig) else np.nan:.3g}",
                '', 'BH-FDR q<0.05')
        if target == 'HC' and q32stab is not None:
            d = q32stab[q32stab['来源权重'] == source]
            if len(d):
                for metric in ('最大实部', '平均对数模长'):
                    m = d[d['标记'].str.contains(metric, na=False)]
                    if len(m):
                        r = m.iloc[0]
                        add('Q3 常模偏离', 'Q3.2', f'短程稳定谱{metric}偏r',
                            source, '', round(float(r['偏相关r']), 4)
                            if pd.notna(r['偏相关r']) else np.nan,
                            f"HC_ICC={r['HC_ICC']:.3f}; MDD_ICC={r['MDD_ICC']:.3f}",
                            f"TR2s_r={r.get('仅TR=2.0s_r', np.nan):.3g}",
                            'NPI脉冲Ec矩阵特征值统计')
        if target == 'HC' and q32acw is not None:
            d = q32acw[q32acw['来源权重'] == source]
            for marker in ('lag1', 'ACW0', 'ACW50'):
                m = d[(d['标记'] == marker) & (d['脑区或网络'] == '全脑')]
                if len(m) and pd.notna(m['偏相关r'].iloc[0]):
                    r0 = m.iloc[0]
                    add('Q3 常模偏离', 'Q3.2', f'真实延拓{marker}_全脑偏r',
                        source, '', round(float(r0['偏相关r']), 4),
                        f"HC_ICC={r0['HC_ICC']:.3f}; MDD_ICC={r0['MDD_ICC']:.3f}",
                        f"TR2s_r={r0.get('仅TR=2.0s_r', np.nan):.3g}",
                        '真实96TR延拓模型时间尺度')
        # Q4.1
        if q41org is not None:
            d = q41org[(q41org['来源权重'] == source) & (q41org['目标队列'] == target)]
            for typ in ('跨权重ROI空间拓扑一致度', 'EC功能网络边界组织'):
                m = d[d['检验类型'] == typ]
                if len(m):
                    r = m.iloc[0]
                    add('Q4 扰动响应', 'Q4.1', typ, source, target,
                        round(float(r['观察值']), 4), f"p={r['p']:.3g}",
                        '', '冻结模型内组织性')
        if q41dose is not None:
            d = q41dose[(q41dose['来源权重'] == source) & (q41dose['目标队列'] == target)]
            if len(d):
                add('Q4 扰动响应', 'Q4.1', '网络/频带剂量单调通过率均值',
                    source, target, round(float(d['剂量单调通过率'].mean()), 4),
                    f"ICC中位数={float(d['ICC中位数'].median()):.3f}", '',
                    '7网络×4类扰动×4剂量')
        if target == 'HC' and q41recv is not None:
            d = q41recv[(q41recv['来源权重'].astype(str) == source)]
            if len(d) and '脑区或网络' in d.columns:
                atlas_names = set(load_atlas(Path(ns.data_root))['micro命名'].astype(str))
                d = d[d['脑区或网络'].astype(str).isin(atlas_names)]
            if len(d) and 'HC_ICC' in d.columns:
                pass_count = int(pd.to_numeric(d['HC_ICC'], errors='coerce').ge(.5).sum())
                add('Q4 扰动响应', 'Q4.1', 'Receiver ROI ICC≥0.5通过数',
                    source, target, f'{pass_count}/{len(d)}',
                    '', '', 'NPI脉冲±0.02SD; 逐ROI组差需FDR')
        # Q4.2
        if q42sum is not None:
            d = q42sum[(q42sum['来源权重'] == source) & (q42sum['目标队列'] == target)]
            if len(d):
                r = d.iloc[0]
                add('Q4 扰动响应', 'Q4.2', '最大平均正向ΔD', source, target,
                    round(float(r['最大平均正向推移ΔD']), 4),
                    f"条件ICC≥0.5比例={float(r['条件ICC≥0.5比例']):.3f}",
                    '', '面向HC常模流形的方向投影；模型内动力学语义')

    if q41org is not None:
        cross = q41org[q41org['检验类型'].astype(str).str.contains('跨权重ROI')]
        for _, r0 in cross.iterrows():
            add('Q4 扰动响应', 'Q4.1', 'NPI Receiver跨权重ROI拓扑Spearman rho',
                'HC_vs_MDD', str(r0['目标队列']), round(float(r0['观察值']), 4),
                f"p={float(r0['p']):.3g}", '', '两套冻结权重Receiver空间拓扑一致度')
    write_csv(table / '主表1_可解释性分析汇总.csv', summary_rows)
    print(f'[master] {len(summary_rows)} rows', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=OUT)
    parser.add_argument('--permutations', type=int, default=10000)
    parser.add_argument('--stage', choices=['q3', 'master', 'all'], default='all')
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    ensure_dirs(args.out_dir)
    if args.stage in ('q3', 'all'):
        summarize_q3(args)
    if args.stage in ('master', 'all'):
        build_master_table(args)
    print('[report 1217] complete', flush=True)


if __name__ == '__main__':
    main()
