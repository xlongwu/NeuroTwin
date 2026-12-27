# coding=utf-8
"""概率常模建模与 MDD 机制亚型发现（FD 控制：均值偏离 vs 不确定性扩张）。

仅使用已提取的 ``中间产物/特征/`` 冻结表征及 ``metadata_registry`` 只读元信息，零重训、零测试集泄露。
所有常模参数与机制轴标准化均严格仅在 HC-train 上拟合；逐被试结果仅存入 ``中间产物/``，
``表格/`` 仅输出脱敏汇总表。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from analysis.aal_atlas import atlas_anatomical_masks, load_analysis_atlas, resolve_atlas_path, roi_display_names
from analysis.interpretability import dump, load_npz, save_npz
from analysis.interpretability_report import features as expand_region_features, write_csv
from analysis.metadata_registry import align_subject_metadata, load_subject_metadata
from analysis.next_point_eval import bh_fdr
from analysis.normative_markers import calibration_pvalues, fit_gaussian_reference, normative_z
from analysis.official_inference import OFFICIAL_NAME
from analysis.pathology_dynamics import anchor_cube, bootstrap_partial_r, icc_absolute, residualize, site_permutation
from model import ROOT, default_data_root
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'

MEAN_AXIS_MARKERS: tuple[str, ...] = (
    '动态残差z',
    '动态残差绝对z',
    'FC偏离',
    'PSD形状偏离',
    'NLL',
    'NLL_H1_8',
    'NLL_H17_32',
    '短程MAE',
)

UNC_AXIS_MARKERS: tuple[str, ...] = (
    '结构化方差',
    '局灶方差',
    'SVR',
    '协方差有效秩',
    '协方差谱熵',
    '马氏距离',
    '马氏_网络子空间',
    '马氏_局灶正交',
)

PHASE_SCALE_MARKERS: tuple[str, ...] = (
    'Slow5占比',
    'Slow4占比',
    '相位reliability',
    'oscillation_gate',
    '历史_lag1',
    '历史_ACW0',
    '历史_ACW50',
)

MECHANISM_AXES: Dict[str, tuple[str, ...]] = {
    '局部时间尺度失稳': ('历史_ACW0', '历史_ACW50', '历史_lag1'),
    '多尺度相位与频带失同步': ('Slow5占比', 'Slow4占比', '相位reliability', 'oscillation_gate', 'PSD形状偏离'),
    '跨网络协同耦合衰减': ('FC偏离', 'SVR', '结构化方差', '马氏_网络子空间', '协方差有效秩'),
    '局灶噪声与轨迹残差扩张': ('局灶方差', '马氏_局灶正交', '动态残差绝对z', 'NLL'),
}

RSN_NETWORKS: tuple[str, ...] = ('DMN', 'SN', 'FN', 'LN', 'DAN', 'SMN', 'VN')


@dataclass
class FDNormativeReference:
    """在 HC-train 拟合的站点/年龄/性别/(可选)Mean_FD_Jenkinson 线性高斯常模参照。"""

    age_mean: float
    age_scale: float
    fd_mean: float
    fd_scale: float
    sexes: np.ndarray
    sites: np.ndarray
    use_fd: bool = True

    @classmethod
    def fit(
        cls,
        age: np.ndarray,
        sex: np.ndarray,
        fd: np.ndarray,
        sites: np.ndarray,
        valid: np.ndarray,
        *,
        use_fd: bool = True,
    ) -> 'FDNormativeReference':
        ok = np.asarray(valid, bool) & np.isfinite(age) & np.isfinite(sex)
        if use_fd:
            ok = ok & np.isfinite(fd)
        if ok.sum() < 15:
            raise ValueError('HC-train 有效协变量样本不足以拟合常模参照')
        a_sub = age[ok].astype(np.float64)
        a_std = float(a_sub.std())
        if a_std <= 1e-12:
            raise ValueError('HC-train 年龄方差为零')
        if use_fd:
            f_sub = fd[ok].astype(np.float64)
            f_mean = float(f_sub.mean())
            f_std = float(f_sub.std())
            if f_std <= 1e-12:
                raise ValueError('HC-train Mean_FD 方差为零')
        else:
            f_mean, f_std = 0.0, 1.0
        return cls(
            age_mean=float(a_sub.mean()),
            age_scale=a_std,
            fd_mean=f_mean,
            fd_scale=f_std,
            sexes=np.unique(sex[ok]),
            sites=np.unique(sites[ok]),
            use_fd=bool(use_fd),
        )

    def transform(
        self,
        age: np.ndarray,
        sex: np.ndarray,
        fd: np.ndarray,
        sites: np.ndarray,
        valid: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        known = np.isfinite(age) & np.isfinite(sex) & np.isin(sites, self.sites) & np.isin(sex, self.sexes)
        if self.use_fd:
            known = known & np.isfinite(fd)
        if valid is not None:
            known = known & np.asarray(valid, bool)
        cols = [
            np.ones(len(age), dtype=np.float64),
            (age.astype(np.float64) - self.age_mean) / self.age_scale,
            *[(sex == s).astype(np.float64) for s in self.sexes[1:]],
            *[(sites == s).astype(np.float64) for s in self.sites[1:]],
        ]
        if self.use_fd:
            cols.insert(2, (fd.astype(np.float64) - self.fd_mean) / self.fd_scale)
        design = np.column_stack(cols)
        design[~known] = np.nan
        return design, known


def cohens_d_and_cliffs_delta(x_hc: np.ndarray, x_mdd: np.ndarray) -> tuple[float, float]:
    """计算 MDD 相对 HC 的 Cohen's d（合并标准差）与非参数 Cliff's δ。"""
    a = np.asarray(x_hc, dtype=np.float64)
    b = np.asarray(x_mdd, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float('nan'), float('nan')
    va = float(a.var(ddof=1))
    vb = float(b.var(ddof=1))
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    d = float((b.mean() - a.mean()) / pooled) if pooled > 1e-12 else float('nan')
    u_stat = float(stats.mannwhitneyu(b, a, alternative='two-sided').statistic)
    delta = float((2.0 * u_stat) / (len(a) * len(b)) - 1.0)
    return d, delta


def build_nuisance_design(
    age: np.ndarray,
    sex: np.ndarray,
    sites: np.ndarray,
    fd: Optional[np.ndarray] = None,
) -> np.ndarray:
    """构建带/不带 Mean_FD 的站点独热协变量设计矩阵。"""
    cols = [
        np.ones(len(age), dtype=np.float64),
        age.astype(np.float64),
        *[(sex == s).astype(np.float64) for s in np.unique(sex)[1:]],
        *[(sites == s).astype(np.float64) for s in np.unique(sites)[1:]],
    ]
    if fd is not None:
        cols.insert(2, fd.astype(np.float64))
    return np.column_stack(cols)


def fd_controlled_group_inference(
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    sites: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    fd: Optional[np.ndarray],
    labels: Sequence[tuple[str, str]],
    gate: np.ndarray,
    family: str,
    *,
    permutations: int = 10000,
    seed: int = 2024,
) -> list[dict]:
    """控 Age/Sex/Site/(Mean_FD) 的 Freedman-Lane 站点保持置换检验 + Cohen's d + Cliff's δ。"""
    rows: list[dict] = []
    grouped: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    x_arr = np.asarray(x, dtype=np.float64)
    for j in range(y.shape[1]):
        ok = valid & np.isfinite(y[:, j]) & np.isfinite(x_arr)
        is_g0 = ok & (x_arr == 0)
        is_g1 = ok & (x_arr == 1)
        d_val, cliff_val = cohens_d_and_cliffs_delta(y[is_g0, j], y[is_g1, j])
        rows.append({
            '检验族': family,
            '标记': labels[j][0],
            '脑区或网络': labels[j][1],
            'n': int(ok.sum()),
            'n_HC': int(is_g0.sum()),
            'n_MDD': int(is_g1.sum()),
            '站点数': int(len(np.unique(sites[ok]))),
            '状态': '验证性' if gate[j] else 'ICC未达门槛_仅描述',
            'HC均值': float(np.nanmean(y[is_g0, j])) if is_g0.any() else float('nan'),
            'MDD均值': float(np.nanmean(y[is_g1, j])) if is_g1.any() else float('nan'),
            'Cohens_d': d_val,
            'Cliffs_delta': cliff_val,
            '偏相关r': float('nan'),
            '回归系数': float('nan'),
            'CI下限': float('nan'),
            'CI上限': float('nan'),
            'p': float('nan'),
            'q': float('nan'),
        })
        if gate[j] and is_g0.sum() >= 5 and is_g1.sum() >= 5 and ok.sum() >= 12:
            grouped.setdefault(ok.tobytes(), (ok, []))[1].append(j)

    for ok, cols in grouped.values():
        design = build_nuisance_design(age[ok], sex[ok], sites[ok], fd=fd[ok] if fd is not None else None)
        if ok.sum() - np.linalg.matrix_rank(design) <= 3:
            for j in cols:
                rows[j]['状态'] = '自由度不足'
            continue
        outcome = y[ok][:, cols]
        res = site_permutation(x_arr[ok], outcome, design, sites[ok], permutations=permutations, seed=seed)
        ci = bootstrap_partial_r(x_arr[ok], outcome, design, sites[ok], repeats=1000, seed=seed)
        for k, j in enumerate(cols):
            rows[j].update({
                '偏相关r': float(res['r'][k]),
                '回归系数': float(res['beta'][k]),
                'CI下限': float(ci[0, k]),
                'CI上限': float(ci[1, k]),
                'p': float(res['p'][k]),
            })

    p_arr = np.asarray([r['p'] for r in rows], dtype=np.float64)
    finite = np.isfinite(p_arr)
    if finite.any():
        q_arr = bh_fdr(p_arr[finite])
        for idx, qv in zip(np.flatnonzero(finite), q_arr):
            rows[idx]['q'] = float(qv)
    return rows


def _load_feature_cell(folder: Path, atlas: pd.DataFrame, meta_df: pd.DataFrame) -> dict:
    if not (folder / '完成.json').exists():
        raise FileNotFoundError(f'特征单元尚未全量完成: {folder}')
    clinical = load_npz(folder / '临床协变量.npz')
    chunks: dict[str, list[np.ndarray]] = {}
    for path in sorted(folder.glob('批次_*.npz')):
        batch = load_npz(path)
        for key, value in batch.items():
            if key == 'anchor_subjects' or key.startswith('锚点_标记_'):
                chunks.setdefault(key, []).append(value)
    data = {key: np.concatenate(val) for key, val in chunks.items()}
    raw = {key.removeprefix('锚点_标记_'): val for key, val in data.items() if key != 'anchor_subjects'}

    matrix, labels = expand_region_features(raw, atlas)
    # 额外补充解剖分层（扣带 / AAL78皮层 / AAL12皮层下 / AAL26小脑），仅对 116-ROI 标记生效
    rois = atlas['micro命名'].to_numpy(str)
    anat = atlas_anatomical_masks(atlas)
    anat['扣带'] = np.char.startswith(rois, 'Cingulum')
    extra_blocks, extra_labels = [], []
    for mk, val in raw.items():
        if val.ndim == 2 and val.shape[1] == 116 and not mk.endswith(('_censored', '右删失')):
            for mask_name, mask_arr in anat.items():
                if mask_arr.any():
                    extra_blocks.append(val[:, mask_arr].mean(1, keepdims=True))
                    extra_labels.append((mk, mask_name))
    if extra_blocks:
        matrix = np.concatenate([matrix, *extra_blocks], axis=1)
        labels.extend(extra_labels)

    subjects, cube = anchor_cube(data['anchor_subjects'], matrix)
    if not np.array_equal(subjects, clinical['subjects']):
        order = [clinical['subjects'].tolist().index(s) for s in subjects]
        clinical = {
            k: v[order] if k in ('subjects', 'values', 'valid') else v
            for k, v in clinical.items()
        }
    meta = align_subject_metadata(subjects.tolist(), meta_df, strict=True)
    age = meta['Age'].to_numpy(np.float64)
    sex = meta['Sex'].to_numpy(np.float64)
    fd_jenk = meta['Mean_FD_Jenkinson'].to_numpy(np.float64)
    fd_pow = meta['Mean_FD_Power'].to_numpy(np.float64)
    sites = np.asarray([parse_site(s) for s in subjects])
    valid_cov = np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd_jenk)
    return {
        'subjects': subjects,
        'cube': cube,
        'mean': cube.mean(1),
        'labels': labels,
        'clinical': clinical,
        'meta': meta,
        'age': age,
        'sex': sex,
        'fd_jenk': fd_jenk,
        'fd_pow': fd_pow,
        'sites': sites,
        'valid_cov': valid_cov,
    }


def _axis_scores_from_z(
    z_mat: np.ndarray,
    labels: Sequence[tuple[str, str]],
    pass_mask: np.ndarray,
    atlas: pd.DataFrame,
    ref_mean: Optional[np.ndarray] = None,
    ref_std: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, list[str], dict[str, str], np.ndarray, np.ndarray]:
    """根据已通过负控且尽量通过 ICC 的标记构造 4 大动力学机制轴得分，按 HC-train 参数标准化。"""
    rois = atlas['micro命名'].to_numpy(str)
    label_idx = {lb: idx for idx, lb in enumerate(labels)}
    axis_cols: list[np.ndarray] = []
    axis_names = list(MECHANISM_AXES.keys())
    axis_notes: dict[str, str] = {}

    for ax_name, marker_list in MECHANISM_AXES.items():
        used_vectors = []
        used_tags = []
        fallback_vectors = []
        for mk in marker_list:
            if (mk, '全脑') in label_idx:
                idx = label_idx[(mk, '全脑')]
                vec = z_mat[:, idx]
                if pass_mask[idx]:
                    used_vectors.append(vec)
                    used_tags.append(f'{mk}(验证性)')
                else:
                    fallback_vectors.append((vec, f'{mk}(描述性降级)'))
            else:
                roi_indices = [label_idx[(mk, r)] for r in rois if (mk, r) in label_idx]
                ok_indices = [i for i in roi_indices if pass_mask[i]]
                if ok_indices:
                    used_vectors.append(np.nanmean(z_mat[:, ok_indices], axis=1))
                    used_tags.append(f'{mk}({len(ok_indices)}ROI验证性)')
                elif roi_indices:
                    fallback_vectors.append((np.nanmean(z_mat[:, roi_indices], axis=1), f'{mk}(描述性降级)'))
        if used_vectors:
            raw_score = np.nanmean(np.column_stack(used_vectors), axis=1)
            axis_notes[ax_name] = '验证性:' + ','.join(used_tags)
        elif fallback_vectors:
            raw_score = np.nanmean(np.column_stack([v for v, _ in fallback_vectors]), axis=1)
            axis_notes[ax_name] = '描述性回退:' + ','.join(t for _, t in fallback_vectors)
        else:
            raise ValueError(f'机制轴 {ax_name} 未匹配到任何特征')
        axis_cols.append(raw_score)

    raw_mat = np.column_stack(axis_cols).astype(np.float64)
    if ref_mean is None or ref_std is None:
        mu = np.nanmean(raw_mat, axis=0)
        sd = np.nanstd(raw_mat, axis=0, ddof=1)
        sd = np.where(sd > 1e-12, sd, 1.0)
    else:
        mu, sd = ref_mean, ref_std
    z_axes = (raw_mat - mu) / sd
    return z_axes, axis_names, axis_notes, mu, sd


def _cluster_fit_predict(x_fit: np.ndarray, algo: str, k: int, seed: int = 2024) -> np.ndarray:
    if algo == 'Ward':
        return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(x_fit)
    if algo == 'GMM':
        return GaussianMixture(n_components=k, covariance_type='full', n_init=5, random_state=seed).fit_predict(x_fit)
    if algo == 'KMeans':
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x_fit)
    raise ValueError(f'未知聚类算法: {algo}')


def _bootstrap_cluster_ari(
    x_feat: np.ndarray,
    base_labels: np.ndarray,
    algo: str,
    k: int,
    *,
    repeats: int = 200,
    frac: float = 0.8,
    seed: int = 2024,
) -> tuple[float, float]:
    n = len(x_feat)
    if n < k + 5:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    m = max(k + 3, int(round(n * frac)))
    aris = []
    for rep in range(repeats):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        sub_lbl = _cluster_fit_predict(x_feat[idx], algo, k, seed=seed + rep)
        aris.append(float(adjusted_rand_score(base_labels[idx], sub_lbl)))
    return float(np.nanmean(aris)), float(np.nanstd(aris, ddof=1))


def _canonical_subtype_order(labels: np.ndarray, axis_mat: np.ndarray) -> np.ndarray:
    """按综合机制偏离强度从低到高确定性重编号亚型标签（0, 1, ..., K-1）。"""
    uniq = sorted(np.unique(labels).tolist())
    severity = [float(np.nanmean(np.abs(axis_mat[labels == c]))) for c in uniq]
    order = [uniq[i] for i in np.argsort(severity)]
    mapping = {old: new for new, old in enumerate(order)}
    return np.asarray([mapping[int(v)] for v in labels], dtype=int)


def run_normative_subtyping(
    out_dir: Path,
    data_root: Path,
    *,
    permutations: int = 10000,
    bootstrap_repeats: int = 200,
    seed: int = 2024,
) -> dict:
    atlas = load_analysis_atlas(resolve_atlas_path(out_dir, data_root))
    rois = atlas['micro命名'].to_numpy(str)
    nets = atlas['对应网络'].to_numpy(str)
    names_cn = roi_display_names(atlas)
    meta_df = load_subject_metadata(data_root=data_root)

    feat_root = out_dir / '中间产物/特征'
    sub_out = out_dir / '中间产物/阶段2_常模与亚型'
    sub_out.mkdir(parents=True, exist_ok=True)

    calib_rows: list[dict] = []
    group_rows: list[dict] = []
    sens_rows: list[dict] = []
    cluster_eval_rows: list[dict] = []
    subtype_profile_rows: list[dict] = []
    subtype_confound_rows: list[dict] = []

    subtype_labels_by_source: dict[str, dict] = {}
    axis_by_source: dict[str, dict] = {}

    for source in ('HC', 'MDD'):
        cells = {
            (cohort, split): _load_feature_cell(
                feat_root / f'{OFFICIAL_NAME}_{source}权重_{cohort}_仅共享人口学_{split}',
                atlas,
                meta_df,
            )
            for cohort in ('HC', 'MDD')
            for split in ('train', 'val', 'test')
        }
        train = cells[('HC', 'train')]
        labels = train['labels']

        # 拟合主常模（含 Mean_FD_Jenkinson）与基线对照常模（不含 FD）
        ref_fd = FDNormativeReference.fit(
            train['age'], train['sex'], train['fd_jenk'], train['sites'], train['valid_cov'], use_fd=True
        )
        ref_nofd = FDNormativeReference.fit(
            train['age'], train['sex'], train['fd_jenk'], train['sites'], train['valid_cov'], use_fd=False
        )
        design_tr_fd, _ = ref_fd.transform(train['age'], train['sex'], train['fd_jenk'], train['sites'], train['valid_cov'])
        design_tr_nofd, _ = ref_nofd.transform(train['age'], train['sex'], train['fd_jenk'], train['sites'], train['valid_cov'])

        coef_fd, scale_fd, ntrain_fd = fit_gaussian_reference(design_tr_fd, train['mean'])
        coef_nofd, scale_nofd, _ = fit_gaussian_reference(design_tr_nofd, train['mean'])

        for key, cell in cells.items():
            if cell['labels'] != labels:
                raise ValueError('阶段 2 特征列与 HC-train 不一致')
            des_fd, known_fd = ref_fd.transform(
                cell['age'], cell['sex'], cell['fd_jenk'], cell['sites'], cell['valid_cov']
            )
            des_nofd, known_nofd = ref_nofd.transform(
                cell['age'], cell['sex'], cell['fd_jenk'], cell['sites'], cell['valid_cov']
            )
            z_fd_cube = normative_z(cell['cube'], des_fd, coef_fd, scale_fd)
            z_nofd_cube = normative_z(cell['cube'], des_nofd, coef_nofd, scale_nofd)
            cell['z_fd'] = z_fd_cube.mean(1)
            cell['z_nofd'] = z_nofd_cube.mean(1)
            cell['icc_fd'] = icc_absolute(z_fd_cube)
            cell['raw_icc'] = icc_absolute(cell['cube'])
            cell['known_fd'] = known_fd
            cell['known_nofd'] = known_nofd

        # HC-val 与 HC-test 负控校准检验
        p_blocks = np.stack([
            calibration_pvalues(cells[('HC', 'val')]['z_fd']),
            calibration_pvalues(cells[('HC', 'test')]['z_fd']),
        ])
        q_blocks = np.full_like(p_blocks, np.nan)
        fin = np.isfinite(p_blocks)
        if fin.any():
            q_blocks[fin] = bh_fdr(p_blocks[fin])
        neg_pass = np.isfinite(q_blocks).all((0, 2)) & (q_blocks >= 0.05).all((0, 2))

        hc_t, mdd_t = cells[('HC', 'test')], cells[('MDD', 'test')]
        icc_gate = (hc_t['icc_fd'] >= 0.5) & (mdd_t['icc_fd'] >= 0.5) & (hc_t['raw_icc'] >= 0.5) & (mdd_t['raw_icc'] >= 0.5)
        full_gate = neg_pass & icc_gate

        roi_to_meta = {
            rois[i]: (nets[i], names_cn[i]) for i in range(len(rois))
        }
        for split_i, split in enumerate(('val', 'test')):
            hc_c = cells[('HC', split)]
            for j, (mk, reg) in enumerate(labels):
                zv = hc_c['z_fd'][:, j]
                obs = zv[np.isfinite(zv)]
                net_lbl, cn_lbl = roi_to_meta.get(reg, (reg, reg))
                calib_rows.append({
                    '来源权重': source, '负控划分': split, '标记': mk, '脑区或网络': reg,
                    '网络': net_lbl, '中文名称': cn_lbl, 'n': int(len(obs)),
                    '均值z': float(np.mean(obs)) if len(obs) else float('nan'),
                    '标准差z': float(np.std(obs, ddof=1)) if len(obs) > 1 else float('nan'),
                    '均值p': float(p_blocks[split_i, j, 0]), '均值q': float(q_blocks[split_i, j, 0]),
                    '方差p': float(p_blocks[split_i, j, 1]), '方差q': float(q_blocks[split_i, j, 1]),
                    '负控通过': bool(neg_pass[j]),
                    'HC_test_ICC': float(hc_t['icc_fd'][j]),
                    'MDD_test_ICC': float(mdd_t['icc_fd'][j]),
                    '双重门槛通过': bool(full_gate[j]),
                })

        # 组间检验：主口径（全量控 FD）+ 基线无 FD + 仅 TR=2.0s + 严格低头动 + V1 vs V2 分层
        x_grp = np.r_[np.zeros(len(hc_t['subjects'])), np.ones(len(mdd_t['subjects']))]
        y_fd = np.r_[hc_t['z_fd'], mdd_t['z_fd']]
        y_nofd = np.r_[hc_t['z_nofd'], mdd_t['z_nofd']]
        sites_all = np.r_[hc_t['sites'], mdd_t['sites']]
        age_all = np.r_[hc_t['age'], mdd_t['age']]
        sex_all = np.r_[hc_t['sex'], mdd_t['sex']]
        fd_all = np.r_[hc_t['fd_jenk'], mdd_t['fd_jenk']]
        valid_fd = np.r_[hc_t['known_fd'], mdd_t['known_fd']]
        valid_nofd = np.r_[hc_t['known_nofd'], mdd_t['known_nofd']]
        is_tr2 = np.r_[hc_t['meta']['Is_TR_2s'].to_numpy(bool), mdd_t['meta']['Is_TR_2s'].to_numpy(bool)]
        low_mot = np.r_[hc_t['meta']['Uniform_LowMotion_Pass'].to_numpy(bool), mdd_t['meta']['Uniform_LowMotion_Pass'].to_numpy(bool)]
        is_v1 = np.r_[hc_t['meta']['Version'].to_numpy(str) == 'V1', mdd_t['meta']['Version'].to_numpy(str) == 'V1']
        is_v2 = np.r_[hc_t['meta']['Version'].to_numpy(str) == 'V2', mdd_t['meta']['Version'].to_numpy(str) == 'V2']

        def _tag_axis(mk: str) -> str:
            if mk in MEAN_AXIS_MARKERS:
                return '轨迹均值偏离'
            if mk in UNC_AXIS_MARKERS:
                return '不确定性与协方差扩张'
            if mk in PHASE_SCALE_MARKERS:
                return '相位与时间尺度机制'
            return '其他特征'

        # 重点检验核心标记子集（大幅降低无需计算的全零/冗余列耗时，同时覆盖全部两轴与机制标记）
        focus_markers = set(MEAN_AXIS_MARKERS) | set(UNC_AXIS_MARKERS) | set(PHASE_SCALE_MARKERS)
        sel_idx = [j for j, (mk, _) in enumerate(labels) if mk in focus_markers]
        sel_labels = [labels[j] for j in sel_idx]
        sel_gate = full_gate[sel_idx]

        main_rows = fd_controlled_group_inference(
            x_grp, y_fd[:, sel_idx], valid_fd, sites_all, age_all, sex_all, fd_all,
            sel_labels, sel_gate, f'阶段2_FD控制常模_{source}权重',
            permutations=permutations, seed=seed,
        )
        for j, r in enumerate(main_rows):
            net_lbl, cn_lbl = roi_to_meta.get(r['脑区或网络'], (r['脑区或网络'], r['脑区或网络']))
            r.update({
                '来源权重': source,
                '分析口径': '主口径_全量控FD',
                '偏离轴': _tag_axis(r['标记']),
                '网络': net_lbl,
                '中文名称': cn_lbl,
                'HC_ICC': float(hc_t['icc_fd'][sel_idx[j]]),
                'MDD_ICC': float(mdd_t['icc_fd'][sel_idx[j]]),
                '负控通过': bool(neg_pass[sel_idx[j]]),
            })
        group_rows.extend(main_rows)

        # 对照与三重敏感性复核（同样运行在核心验证性列，确保可比性）
        sens_configs = (
            ('对照_不控FD', y_nofd[:, sel_idx], valid_nofd, None),
            ('敏感性_仅TR2s', y_fd[:, sel_idx], valid_fd & is_tr2, fd_all),
            ('敏感性_严格低头动', y_fd[:, sel_idx], valid_fd & low_mot, fd_all),
            ('分层_仅V1_DPARSF', y_fd[:, sel_idx], valid_fd & is_v1, fd_all),
            ('分层_仅V2_DPABISurf', y_fd[:, sel_idx], valid_fd & is_v2, fd_all),
        )
        main_df = pd.DataFrame(main_rows)
        main_pass = main_df[main_df['状态'] == '验证性']
        sens_store: dict[str, pd.DataFrame] = {'主口径_全量控FD': main_df}
        for cname, ym, vm, fd_vec in sens_configs:
            sub_rows = fd_controlled_group_inference(
                x_grp, ym, vm, sites_all, age_all, sex_all, fd_vec,
                sel_labels, sel_gate, f'阶段2_{cname}_{source}权重',
                permutations=2000, seed=seed,
            )
            for r in sub_rows:
                r.update({'来源权重': source, '分析口径': cname, '偏离轴': _tag_axis(r['标记'])})
            group_rows.extend(sub_rows)
            sens_store[cname] = pd.DataFrame(sub_rows)

        # 汇总敏感性一致性
        for cname in ('对照_不控FD', '敏感性_仅TR2s', '敏感性_严格低头动', '分层_仅V1_DPARSF', '分层_仅V2_DPABISurf'):
            df_c = sens_store[cname]
            merged = main_pass[['标记', '脑区或网络', 'Cohens_d', '偏相关r', 'q']].merge(
                df_c[['标记', '脑区或网络', 'Cohens_d', '偏相关r', 'q']],
                on=['标记', '脑区或网络'], suffixes=('_主', '_比'),
            )
            ok_d = np.isfinite(merged['Cohens_d_主']) & np.isfinite(merged['Cohens_d_比'])
            ok_r = np.isfinite(merged['偏相关r_主']) & np.isfinite(merged['偏相关r_比'])
            rho_d = float(stats.spearmanr(merged.loc[ok_d, 'Cohens_d_主'], merged.loc[ok_d, 'Cohens_d_比']).statistic) if ok_d.sum() >= 5 else float('nan')
            rho_r = float(stats.spearmanr(merged.loc[ok_r, '偏相关r_主'], merged.loc[ok_r, '偏相关r_比']).statistic) if ok_r.sum() >= 5 else float('nan')
            sig_m = merged['q_主'] < 0.05
            sign_agree = float(np.mean(np.sign(merged.loc[sig_m & ok_r, '偏相关r_主']) == np.sign(merged.loc[sig_m & ok_r, '偏相关r_比']))) if (sig_m & ok_r).any() else float('nan')
            sens_rows.append({
                '来源权重': source, '敏感性口径': cname,
                '有效验证性指标数': int(ok_r.sum()),
                '主口径FDR显著数': int(sig_m.sum()),
                'Cohens_d_Spearman_rho': rho_d,
                '偏相关r_Spearman_rho': rho_r,
                '显著项同向率': sign_agree,
            })
        # 追加 V1 vs V2 直接配对对比
        df_v1, df_v2 = sens_store['分层_仅V1_DPARSF'], sens_store['分层_仅V2_DPABISurf']
        m_v = df_v1[df_v1['状态'] == '验证性'][['标记', '脑区或网络', 'Cohens_d', '偏相关r']].merge(
            df_v2[['标记', '脑区或网络', 'Cohens_d', '偏相关r']], on=['标记', '脑区或网络'], suffixes=('_V1', '_V2')
        )
        ok_vr = np.isfinite(m_v['偏相关r_V1']) & np.isfinite(m_v['偏相关r_V2'])
        sens_rows.append({
            '来源权重': source, '敏感性口径': 'V1vsV2直接效应一致度',
            '有效验证性指标数': int(ok_vr.sum()),
            '主口径FDR显著数': int(len(m_v)),
            'Cohens_d_Spearman_rho': float(stats.spearmanr(m_v.loc[ok_vr, 'Cohens_d_V1'], m_v.loc[ok_vr, 'Cohens_d_V2']).statistic) if ok_vr.sum() >= 5 else float('nan'),
            '偏相关r_Spearman_rho': float(stats.spearmanr(m_v.loc[ok_vr, '偏相关r_V1'], m_v.loc[ok_vr, '偏相关r_V2']).statistic) if ok_vr.sum() >= 5 else float('nan'),
            '显著项同向率': float(np.mean(np.sign(m_v.loc[ok_vr, '偏相关r_V1']) == np.sign(m_v.loc[ok_vr, '偏相关r_V2']))) if ok_vr.any() else float('nan'),
        })

        # ------------------------------------------------------------------
        # 两阶段机制二次归因与无监督 MDD 亚型分型
        # ------------------------------------------------------------------
        z_hc_tr_ax, ax_names, ax_notes, ax_mu, ax_sd = _axis_scores_from_z(
            cells[('HC', 'train')]['z_fd'], labels, full_gate, atlas
        )
        z_hc_ax, _, _, _, _ = _axis_scores_from_z(
            hc_t['z_fd'], labels, full_gate, atlas, ref_mean=ax_mu, ref_std=ax_sd
        )
        z_mdd_ax, _, _, _, _ = _axis_scores_from_z(
            mdd_t['z_fd'], labels, full_gate, atlas, ref_mean=ax_mu, ref_std=ax_sd
        )

        # 第一阶段：偏离负担定量（均值轴与不确定性轴 116-ROI L2 范数）
        label_idx = {lb: i for i, lb in enumerate(labels)}
        dyn_cols = [label_idx[('动态残差绝对z', r)] for r in rois]
        svr_cols = [label_idx[('SVR', r)] for r in rois]
        mean_l2_hc = np.linalg.norm(np.nan_to_num(hc_t['z_fd'][:, dyn_cols], nan=0.0), axis=1) / np.sqrt(116.0)
        mean_l2_mdd = np.linalg.norm(np.nan_to_num(mdd_t['z_fd'][:, dyn_cols], nan=0.0), axis=1) / np.sqrt(116.0)
        unc_l2_hc = np.linalg.norm(np.nan_to_num(hc_t['z_fd'][:, svr_cols], nan=0.0), axis=1) / np.sqrt(116.0)
        unc_l2_mdd = np.linalg.norm(np.nan_to_num(mdd_t['z_fd'][:, svr_cols], nan=0.0), axis=1) / np.sqrt(116.0)
        total_dev_mdd = np.sqrt(0.5 * (mean_l2_mdd ** 2 + unc_l2_mdd ** 2))
        extreme_cnt_mdd = (np.abs(mdd_t['z_fd'][:, dyn_cols]) > 2.6).sum(axis=1) + (np.abs(mdd_t['z_fd'][:, svr_cols]) > 2.6).sum(axis=1)
        high_dev_thr = float(np.nanpercentile(total_dev_mdd, 66.67))
        high_dev_mask = np.isfinite(total_dev_mdd) & ((total_dev_mdd >= high_dev_thr) | (extreme_cnt_mdd >= 2))

        axis_by_source[source] = {
            'hc_subjects': hc_t['subjects'],
            'mdd_subjects': mdd_t['subjects'],
            'z_hc_ax': z_hc_ax,
            'z_mdd_ax': z_mdd_ax,
            'ax_names': ax_names,
            'mean_l2_mdd': mean_l2_mdd,
            'unc_l2_mdd': unc_l2_mdd,
            'total_dev_mdd': total_dev_mdd,
            'high_dev_mask': high_dev_mask,
            'hc_valid': hc_t['known_fd'],
            'mdd_valid': mdd_t['known_fd'],
            'mdd_meta': mdd_t['meta'],
            'hc_z': hc_t['z_fd'],
            'mdd_z': mdd_t['z_fd'],
            'labels': labels,
        }

        # 有效样本（未知站点不填零，单独标记 -1）
        mdd_ok = mdd_t['known_fd'] & np.isfinite(z_mdd_ax).all(1)
        x_clus = z_mdd_ax[mdd_ok]
        for scope_name, scope_mask in (('全量有效MDD', mdd_ok), ('高偏离MDD子集', mdd_ok & high_dev_mask)):
            x_sub = z_mdd_ax[scope_mask]
            if len(x_sub) < 15:
                continue
            for algo in ('Ward', 'GMM', 'KMeans'):
                for k_val in (2, 3, 4):
                    lbl_sub = _canonical_subtype_order(_cluster_fit_predict(x_sub, algo, k_val, seed=seed), x_sub)
                    sil = float(silhouette_score(x_sub, lbl_sub))
                    ch = float(calinski_harabasz_score(x_sub, lbl_sub))
                    db = float(davies_bouldin_score(x_sub, lbl_sub))
                    ari_m, ari_sd = _bootstrap_cluster_ari(
                        x_sub, lbl_sub, algo, k_val, repeats=bootstrap_repeats, seed=seed
                    )
                    cluster_eval_rows.append({
                        '来源权重': source, '聚类范围': scope_name, '算法': algo, 'K': k_val,
                        'n': int(len(x_sub)), 'Silhouette': sil, 'Calinski_Harabasz': ch,
                        'Davies_Bouldin': db, 'Bootstrap_ARI均值': ari_m, 'Bootstrap_ARI标准差': ari_sd,
                        '跨权重ARI': float('nan'), '各簇人数': ','.join(str(int((lbl_sub == c).sum())) for c in range(k_val)),
                    })

        # 主聚类分配暂存于中间字典，待双权重完成即计算跨权重 ARI 与统一最优 (算法, K)
        subtype_labels_by_source[source] = {
            'ok_mask': mdd_ok,
            'high_dev_mask': high_dev_mask,
            'x_clus': x_clus,
            'ax_notes': ax_notes,
            'ax_mu': ax_mu,
            'ax_sd': ax_sd,
            'mean_l2_hc': mean_l2_hc,
            'unc_l2_hc': unc_l2_hc,
        }

    # 补充全量有效 MDD 的跨权重 ARI 并确定最优 K 与算法
    df_ceval = pd.DataFrame(cluster_eval_rows)
    for idx, row in df_ceval[df_ceval['聚类范围'] == '全量有效MDD'].iterrows():
        algo, k_val = row['算法'], int(row['K'])
        s_hc = axis_by_source['HC']['mdd_subjects']
        s_mdd = axis_by_source['MDD']['mdd_subjects']
        ok_both = axis_by_source['HC']['mdd_valid'] & axis_by_source['MDD']['mdd_valid']
        if np.array_equal(s_hc, s_mdd) and ok_both.sum() >= 20:
            l_hc = _canonical_subtype_order(
                _cluster_fit_predict(axis_by_source['HC']['z_mdd_ax'][ok_both], algo, k_val, seed=seed),
                axis_by_source['HC']['z_mdd_ax'][ok_both],
            )
            l_mdd = _canonical_subtype_order(
                _cluster_fit_predict(axis_by_source['MDD']['z_mdd_ax'][ok_both], algo, k_val, seed=seed),
                axis_by_source['MDD']['z_mdd_ax'][ok_both],
            )
            df_ceval.at[idx, '跨权重ARI'] = float(adjusted_rand_score(l_hc, l_mdd))

    # 选择主权重（HC权重全量有效MDD）中 Silhouette + 0.5 * Bootstrap_ARI + 0.5 * 跨权重ARI 最高配置
    cand = df_ceval[(df_ceval['来源权重'] == 'HC') & (df_ceval['聚类范围'] == '全量有效MDD')].copy()
    cand['_score'] = cand['Silhouette'].fillna(0.0) + 0.5 * cand['Bootstrap_ARI均值'].fillna(0.0) + 0.5 * cand['跨权重ARI'].fillna(0.0)
    best_row = cand.sort_values('_score', ascending=False).iloc[0]
    best_algo, best_k = str(best_row['算法']), int(best_row['K'])
    discrete_flag = bool((best_row['Silhouette'] >= 0.15) or (best_row['跨权重ARI'] >= 0.25))
    df_ceval['被选为主方案'] = (df_ceval['聚类范围'] == '全量有效MDD') & (df_ceval['算法'] == best_algo) & (df_ceval['K'] == best_k)
    df_ceval['结构性质判定'] = '存在可复现亚型分化' if discrete_flag else '连续谱/弱离散分化(以维度+亚型联合呈现)'

    # 为 HC 与 MDD 两套权重分别生成最终亚型标签、机制/网络/临床画像及混杂排雷检验
    clinical_cols = (
        ('HAMD17_Total', '连续'),
        ('HAMA_Total', '连续'),
        ('IllnessDuration_Months', '连续'),
        ('AgeOfOnset', '连续'),
        ('EpisodeCount', '连续'),
        ('Age', '连续'),
        ('Education_Years', '连续'),
        ('Sex', '二元比例_Sex2'),
        ('FirstEpisode', '二元比例_1'),
        ('OnMedication', '二元比例_1'),
    )
    confound_cont_cols = ('Mean_FD_Jenkinson', 'Mean_FD_Power', 'Max_Trans_mm', 'Max_Rot_deg')
    confound_cat_cols = ('Version', 'Scanner_Vendor_Clean', 'Field_Strength_Label', 'Site_ID')

    for source in ('HC', 'MDD'):
        ax_info = axis_by_source[source]
        st_info = subtype_labels_by_source[source]
        ok_mask = st_info['ok_mask']
        full_labels = np.full(len(ax_info['mdd_subjects']), -1, dtype=int)
        sub_lbl = _canonical_subtype_order(
            _cluster_fit_predict(st_info['x_clus'], best_algo, best_k, seed=seed),
            st_info['x_clus'],
        )
        full_labels[ok_mask] = sub_lbl

        # 保存逐被试个体画像至中间产物/阶段2_常模与亚型/
        save_npz(
            sub_out / f'{source}权重_个体画像与亚型.npz',
            hc_subjects=ax_info['hc_subjects'],
            mdd_subjects=ax_info['mdd_subjects'],
            hc_valid=ax_info['hc_valid'],
            mdd_valid=ax_info['mdd_valid'],
            hc_z=ax_info['hc_z'],
            mdd_z=ax_info['mdd_z'],
            labels=np.asarray(ax_info['labels'], str),
            z_hc_axes=ax_info['z_hc_ax'],
            z_mdd_axes=ax_info['z_mdd_ax'],
            axis_names=np.asarray(ax_info['ax_names'], str),
            mean_l2_mdd=ax_info['mean_l2_mdd'],
            unc_l2_mdd=ax_info['unc_l2_mdd'],
            total_dev_mdd=ax_info['total_dev_mdd'],
            high_dev_mask=ax_info['high_dev_mask'],
            mdd_subtype=full_labels,
            best_algo=np.asarray(best_algo),
            best_k=np.asarray(best_k),
        )

        # 机制轴 + 核心网络偏离 + 临床表型画像
        mdd_meta = ax_info['mdd_meta']
        lbl_list = ax_info['labels']
        # 收集每个特征向量及 Kruskal-Wallis 检验
        feat_series: list[tuple[str, str, np.ndarray, str]] = []
        for ai, aname in enumerate(ax_info['ax_names']):
            feat_series.append(('机制轴Z', aname, ax_info['z_mdd_ax'][:, ai], '连续'))
        feat_series.append(('常模偏离负荷', '均值轨迹偏离L2', ax_info['mean_l2_mdd'], '连续'))
        feat_series.append(('常模偏离负荷', '不确定性SVR偏离L2', ax_info['unc_l2_mdd'], '连续'))
        for mk_net in ('动态残差绝对z', 'SVR', 'FC偏离'):
            for net in RSN_NETWORKS:
                if (mk_net, net) in lbl_list:
                    ji = lbl_list.index((mk_net, net))
                    feat_series.append((f'网络Z_{mk_net}', net, ax_info['mdd_z'][:, ji], '连续'))
        for col, kind in clinical_cols:
            if col in mdd_meta.columns:
                feat_series.append(('临床与人口学', col, mdd_meta[col].to_numpy(np.float64), kind))

        kw_p_raw = []
        tmp_prof = []
        for cat, fname, vals, kind in feat_series:
            groups_ok = [vals[(full_labels == c) & np.isfinite(vals)] for c in range(best_k)]
            nonempty = [g for g in groups_ok if len(g) >= 2]
            if len(nonempty) >= 2:
                try:
                    if kind == '连续':
                        _, pv = stats.kruskal(*nonempty)
                    else:
                        target_val = 2.0 if kind == '二元比例_Sex2' else 1.0
                        tab = np.array([[int((g == target_val).sum()), int((g != target_val).sum())] for g in nonempty])
                        _, pv, _, _ = stats.chi2_contingency(tab)
                    pv = float(pv)
                except ValueError:
                    pv = float('nan')
            else:
                pv = float('nan')
            for c in range(best_k):
                gc = groups_ok[c]
                if kind == '连续':
                    center = float(np.median(gc)) if len(gc) else float('nan')
                    spread = float(np.percentile(gc, 75) - np.percentile(gc, 25)) if len(gc) else float('nan')
                else:
                    target_val = 2.0 if kind == '二元比例_Sex2' else 1.0
                    center = float(np.mean(gc == target_val)) if len(gc) else float('nan')
                    spread = float('nan')
                tmp_prof.append({
                    '来源权重': source, '算法': best_algo, 'K': best_k,
                    '亚型': f'Subtype_{c + 1}', '亚型人数': int((full_labels == c).sum()),
                    '类别': cat, '特征': fname, '度量': kind,
                    '有效n': int(len(gc)), '中位数或比例': center, 'IQR': spread,
                    '组间检验p': pv,
                })
                kw_p_raw.append(pv if c == 0 else float('nan'))

        # 按特征去重做 BH-FDR，然后回填
        df_tmp = pd.DataFrame(tmp_prof)
        for cat in df_tmp['类别'].unique():
            sub_f = df_tmp[(df_tmp['类别'] == cat) & (df_tmp['亚型'] == 'Subtype_1')]
            p_f = sub_f['组间检验p'].to_numpy(np.float64)
            fin_f = np.isfinite(p_f)
            q_map = {}
            if fin_f.any():
                qf = bh_fdr(p_f[fin_f])
                for feat_name, qv in zip(sub_f['特征'].to_numpy()[fin_f], qf):
                    q_map[feat_name] = float(qv)
            df_tmp.loc[df_tmp['类别'] == cat, '组间检验q'] = df_tmp.loc[df_tmp['类别'] == cat, '特征'].map(q_map)
        subtype_profile_rows.extend(df_tmp.to_dict('records'))

        # 混杂排雷检验（头动连续变量 KW；V1/V2、厂商、场强、站点 卡方 + Cramer's V）
        tmp_conf = []
        for mc in confound_cont_cols:
            vals = mdd_meta[mc].to_numpy(np.float64)
            gs = [vals[(full_labels == c) & np.isfinite(vals)] for c in range(best_k)]
            h_stat, pv = stats.kruskal(*[g for g in gs if len(g) >= 2]) if sum(len(g) >= 2 for g in gs) >= 2 else (np.nan, np.nan)
            tmp_conf.append({
                '来源权重': source, '算法': best_algo, 'K': best_k,
                '混杂因素': mc, '检验类型': 'Kruskal-Wallis',
                'n': int(sum(len(g) for g in gs)),
                '统计量': float(h_stat), '效应量Cramers_V': float('nan'), 'p': float(pv),
            })
        for cc in confound_cat_cols:
            sub_ok = ok_mask & mdd_meta[cc].notna().to_numpy()
            if sub_ok.sum() >= 10:
                tab = pd.crosstab(full_labels[sub_ok], mdd_meta.loc[sub_ok, cc].astype(str))
                chi2, pv, _, _ = stats.chi2_contingency(tab)
                n_tot = float(tab.to_numpy().sum())
                min_dim = max(min(tab.shape) - 1, 1)
                cramer_v = float(np.sqrt(chi2 / (n_tot * min_dim)))
                tmp_conf.append({
                    '来源权重': source, '算法': best_algo, 'K': best_k,
                    '混杂因素': cc, '检验类型': 'Chi2',
                    'n': int(n_tot), '统计量': float(chi2), '效应量Cramers_V': cramer_v, 'p': float(pv),
                })
        p_c = np.asarray([r['p'] if np.isfinite(r['p']) else 1.0 for r in tmp_conf], dtype=np.float64)
        for r, qv in zip(tmp_conf, bh_fdr(p_c)):
            r['q'] = float(qv)
        subtype_confound_rows.extend(tmp_conf)

    (out_dir / '表格').mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / '表格/阶段2_FD控制常模负控与信度.csv', calib_rows)
    write_csv(out_dir / '表格/阶段2_常模偏离组间检验_网络与ROI.csv', group_rows)
    write_csv(out_dir / '表格/阶段2_常模敏感性复核汇总.csv', sens_rows)
    write_csv(out_dir / '表格/阶段2_MDD亚型聚类评估与稳定性.csv', df_ceval.to_dict('records'))
    write_csv(out_dir / '表格/阶段2_MDD亚型机制与临床画像.csv', subtype_profile_rows)
    write_csv(out_dir / '表格/阶段2_MDD亚型混杂排雷检验.csv', subtype_confound_rows)

    dump(out_dir / '说明/阶段2_常模与亚型协议.json', {
        '主口径': 'Age + Sex + Site + Mean_FD_Jenkinson（仅在 HC-train 拟合）',
        '对照口径': 'Age + Sex + Site',
        '敏感性复核': ['仅TR=2.0s', '严格低头动(<=3mm/3deg且FD_Jenk<=0.2)', 'V1_vs_V2分层'],
        '最优聚类': {'算法': best_algo, 'K': best_k, '离散分化判定': discrete_flag},
        '置换次数': permutations,
        'Bootstrap次数': bootstrap_repeats,
    })
    return {'best_algo': best_algo, 'best_k': best_k, 'discrete_flag': discrete_flag}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--data_root', type=Path, default=default_data_root())
    ap.add_argument('--permutations', type=int, default=10000)
    ap.add_argument('--bootstrap_repeats', type=int, default=200)
    ap.add_argument('--seed', type=int, default=2024)
    ns = ap.parse_args(argv)
    run_normative_subtyping(
        ns.out_dir.resolve(),
        ns.data_root.resolve(),
        permutations=ns.permutations,
        bootstrap_repeats=ns.bootstrap_repeats,
        seed=ns.seed,
    )


if __name__ == '__main__':
    main()
