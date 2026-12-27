# coding=utf-8
"""Shared frozen-model, batch, and archive helpers for mechanistic interpretability analyses.

All utilities are read-only with respect to weights, model code and raw data.
Batch tensors are kept in memory; only derived per-anchor summaries are written
to ``中间产物``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability import dump, fixed_revin, load_npz, save_npz
from analysis.mechanistic_features import mapped_condition
from analysis.official_inference import (
    OFFICIAL_NAME,
    _checkpoint,
    _evaluation_args,
    _source_fingerprint,
    load_registered,
    registered_target_loader,
)
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from model import ROOT, default_data_root
from utils.condition_schema import ConditionStats, file_sha256, schema_for

OUT = ROOT / 'results/V8机制与可解释性分析'
ARCHIVE = ROOT / '废弃方案与文件/results/正式可解释与病理分析'
ROLES = ('HC', 'MDD')
DEMO = '仅共享人口学'
NETWORKS = ('SMN', 'DMN', 'DAN', 'VN', 'LN', 'SN', 'FN')
TR_SECONDS = 2.0
SAMPLE_SEED = 20261010

_MODELS: Dict[Tuple[str, str, str], Tuple] = {}
_STATS: Dict[Tuple[str, str, str], ConditionStats] = {}


def ensure_dirs(out: Path) -> None:
    for name in ('表格', '图片', '说明', '中间产物'):
        (out / name).mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    temp = path.with_suffix('.tmp.csv')
    frame.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, value)


def configure_threads(threads: int) -> None:
    torch.set_num_threads(max(1, int(threads)))


def get_model_and_stats(source: str, data_root: Path,
                        device: str = 'cpu') -> Tuple[torch.nn.Module, ConditionStats]:
    key = (source, str(Path(data_root).resolve()), device)
    if key not in _MODELS:
        model, args, bundle, identity = load_registered(
            OFFICIAL_NAME, source, device, 8, data_root=data_root)
        stats = ConditionStats.from_dict(
            schema_for(args.condition_group), bundle['stats'])
        _MODELS[key] = (model.eval(), args, bundle, identity)
        _STATS[key] = stats
    model, _, _, _ = _MODELS[key]
    return model, _STATS[key]


def model_identity(source: str, data_root: Path, device: str = 'cpu') -> dict:
    key = (source, str(Path(data_root).resolve()), device)
    if key in _MODELS:
        return _MODELS[key][3]
    _, _, _, identity = load_registered(OFFICIAL_NAME, source, device, 8, data_root=data_root)
    return identity


def _select_subject_indices(n: int, max_subjects: Optional[int], spread: bool) -> np.ndarray:
    if max_subjects is None or max_subjects >= n:
        return np.arange(n)
    if spread:
        idx = np.linspace(0, n - 1, int(max_subjects)).round().astype(int)
        return np.unique(idx)
    return np.arange(int(max_subjects))


def collect_subject_batches(
    source: str,
    target: str,
    data_root: Path,
    *,
    split: str = 'test',
    max_subjects: Optional[int] = None,
    spread: bool = True,
    anchor_indices: Optional[Sequence[int]] = None,
) -> Tuple[List[dict], dict]:
    """Load frozen target test batches (8 fixed anchors per subject) into CPU tensors.

    Condition codes are mapped to the source weight's frozen schema/statistics with
    the ``仅共享人口学`` view; target split identity is verified by the loader.
    """
    data_root = Path(data_root)
    model, args, bundle, source_identity = load_registered(
        OFFICIAL_NAME, source, 'cpu', 8, data_root=data_root)
    st = ConditionStats.from_dict(
        schema_for(args.condition_group), bundle['stats'])
    loader, _, owner, target_args, target_bundle = registered_target_loader(
        OFFICIAL_NAME, target, split, 8, data_root=data_root)
    table = owner.base_dataset.condition_table
    cols = None if anchor_indices is None else list(map(int, anchor_indices))
    raw_batches = []
    for batch in loader:
        ids = [str(x) for x in batch['subj_id']]
        if len(set(ids)) != 1:
            raise ValueError('batch_size=8 必须对应单个被试的完整 8 锚点')
        x = batch['x'].float().cpu()
        cond = mapped_condition(batch['subj_id'], table, st, DEMO, 'cpu')
        cutoff = batch['cutoff'].cpu().numpy()
        if cols is not None:
            x = x[cols]
            cond = {k: v[cols] for k, v in cond.items()}
            cutoff = cutoff[cols]
        raw_batches.append({
            'x': x.contiguous(),
            'cond': {k: v.contiguous() for k, v in cond.items()},
            'subject': ids[0],
            'anchor_index': np.arange(len(cutoff), dtype=np.int16) if cols is None
            else np.asarray(cols, dtype=np.int16),
            'cutoff': cutoff,
        })
    if not raw_batches:
        raise ValueError(f'空批次：{source}->{target}/{split}')
    idx = _select_subject_indices(len(raw_batches), max_subjects, spread)
    selected = [raw_batches[i] for i in idx]
    meta = {
        '来源权重': source, '目标队列': target, 'split': split,
        '条件口径': DEMO, '每被试锚点数': 8,
        'source模型': source_identity,
        '目标划分哈希': target_bundle['split_hash'],
        '目标条件表SHA256': table.merged_sha256,
        '被试总数': len(raw_batches), '选中被试数': len(selected),
        '选中锚点': None if cols is None else cols,
        '选中被试ID': [b['subject'] for b in selected],
    }
    return selected, meta


def expand_batch_tensor(value: torch.Tensor, n: int) -> torch.Tensor:
    if value.ndim == 1:
        return value.reshape(1, -1).repeat(n, 1)
    return value.repeat(n, *([1] * (value.ndim - 2)), 1)


def repeat_condition(cond: dict, n: int) -> dict:
    """Tile a single-anchor condition dict to ``n`` identical copies."""
    out = {}
    for key, value in cond.items():
        if value.ndim == 1:
            out[key] = value.reshape(1, -1).repeat(n, 1)
        else:
            out[key] = value.repeat(n, *([1] * (value.ndim - 2)), 1)
    return out


def find_archive_cell(
    archive_root: Path,
    family: str,
    source: str,
    target: str,
    *,
    extra: str = '',
) -> Path:
    """Resolve an archived cell folder with the naming used by the V8 archive."""
    base = Path(archive_root) / '中间产物' / family
    if family == '特征':
        split_name = extra or 'test'
        path = base / f'{OFFICIAL_NAME}_{source}权重_{target}_{DEMO}_{split_name}'
    elif family == '小波与几何_完整':
        path = base / f'{source}权重_{target}'
    elif family == '阶段3_NPI有效连接':
        path = base / f'{OFFICIAL_NAME}_{source}权重_{target}'
    elif family == '路径分解':
        path = base / f'{OFFICIAL_NAME}_权重{source}_目标{target}'
    elif family == '系综动力学':
        path = base / f'{OFFICIAL_NAME}_{source}权重_{target}'
    else:
        path = base / family / f'{OFFICIAL_NAME}_{source}权重_{target}'
    if not path.is_dir():
        raise FileNotFoundError(f'缺少归档单元：{path}')
    return path


def validate_archive_identity(folder: Path, source: str, target: str,
                              data_root: Path, *, split: Optional[str] = None) -> dict:
    """Verify archived output was produced by the same frozen weights/configuration."""
    meta_path = folder / '身份.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'缺少身份元数据：{meta_path}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    _, registered, payload = _checkpoint(OFFICIAL_NAME, source)
    _, _, target_payload = _checkpoint(OFFICIAL_NAME, target)
    src_identity = meta.get('来源权重') or meta
    expected = {
        '权重SHA256': registered['sha256'],
        '配置SHA256': file_sha256(ROOT / 'configs/neurotwin.json'),
        '源码指纹': _source_fingerprint(),
    }
    for key, value in expected.items():
        if src_identity.get(key) != value:
            raise ValueError(f'归档身份不一致 {folder} 字段 {key}')
    target_hash = target_payload['config']['condition']['split_hash']
    recorded_hash = meta.get('目标划分哈希', meta.get('目标划分'))
    if recorded_hash is None:
        recorded_hash = meta.get('来源权重', {}).get('划分哈希')
    # NPI stores target hash under 身份 source? Its own meta uses split hash of source only.
    if recorded_hash is not None and meta.get('目标队列') in (source, target) and recorded_hash != target_hash:
        # NPI identity records target split under 来源权重? Actually target cohort is meta 目标队列.
        if meta.get('目标队列') == target:
            raise ValueError(f'归档目标划分哈希不一致：{folder}')
    atlas_path = Path(data_root) / 'AAL116.xlsx'
    if meta.get('图谱SHA256') and meta['图谱SHA256'] != file_sha256(atlas_path):
        raise ValueError(f'归档图谱哈希不一致：{folder}')
    return meta


def load_archive_batches(folder: Path, keys: Sequence[str]) -> Dict[str, np.ndarray]:
    chunks = {k: [] for k in keys}
    files = sorted(Path(folder).glob('批次_*.npz'))
    if not files:
        raise FileNotFoundError(f'无批次缓存：{folder}')
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            for key in keys:
                if key not in data.files:
                    raise KeyError(f'{path} 缺少数组 {key}')
                chunks[key].append(data[key].copy())
    return {key: np.concatenate(value) for key, value in chunks.items()}


def load_feature_arrays(source: str, target: str, data_root: Path,
                        keys: Sequence[str], *, split: str = 'test') -> Tuple[Dict[str, np.ndarray], Path]:
    from analysis.mechanism_audit import checked_feature_cell

    folder, _ = checked_feature_cell(source, target, split, ARCHIVE, Path(data_root))
    keys = list(keys)
    data = load_archive_batches(folder, keys)
    return data, folder


def load_ensemble_arrays(source: str, target: str, data_root: Path,
                         keys: Sequence[str]) -> Tuple[Dict[str, np.ndarray], Path]:
    folder = find_archive_cell(ARCHIVE, '系综动力学', source, target)
    validate_archive_identity(folder, source, target, data_root)
    if not (folder / '完成.json').is_file():
        raise ValueError(f'系综动力学归档未完成：{folder}')
    data = load_archive_batches(folder, list(keys))
    clinical = load_npz(folder / '临床协变量.npz')
    data['临床被试'] = clinical['subjects']
    return data, folder


def load_clinical(source: str, target: str, data_root: Path,
                  split: str = 'test') -> Dict[str, np.ndarray]:
    folder, _ = __import__('analysis.mechanism_audit', fromlist=['checked_feature_cell']).checked_feature_cell(
        source, target, split, ARCHIVE, Path(data_root))
    return load_npz(folder / '临床协变量.npz')


def load_atlas(data_root: Path) -> pd.DataFrame:
    return load_analysis_atlas(Path(data_root) / 'AAL116.xlsx')


def subject_mean_cube(subjects: np.ndarray, anchor_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique subjects, cube [n_subject, 8, ...], and subject means."""
    unique, cube = anchor_cube(np.asarray(subjects), np.asarray(anchor_values))
    return unique, cube, cube.mean(1)


def icc_floor(values: np.ndarray, threshold: float = .5) -> np.ndarray:
    return icc_absolute(values) >= threshold


def load_subject_metadata(data_root: Path) -> pd.DataFrame:
    from analysis.metadata_registry import load_subject_metadata as _load

    return _load(Path(data_root))


def align_demographics(subjects: Sequence[str], meta: pd.DataFrame, data_root: Path):
    from analysis.metadata_registry import align_subject_metadata
    from utils.site_subset import parse_site

    aligned = align_subject_metadata(list(map(str, subjects)), meta, strict=True)
    age = aligned['Age'].to_numpy(np.float64)
    sex = aligned['Sex'].to_numpy(np.float64)
    fd = aligned['Mean_FD_Jenkinson'].to_numpy(np.float64)
    sites = np.asarray([parse_site(s) for s in subjects])
    valid = np.isfinite(age) & np.isfinite(sex) & np.isfinite(fd)
    return age, sex, fd, sites, valid


def fd_site_group_test(
    x_group: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    sites: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    fd: np.ndarray,
    labels: Sequence[Tuple[str, str]],
    gate: np.ndarray,
    family: str,
    *,
    permutations: int = 10000,
    seed: int = 2024,
    sensitivity_meta: Optional[pd.DataFrame] = None,
) -> List[dict]:
    from analysis.normative_subtyping import fd_controlled_group_inference

    rows = fd_controlled_group_inference(
        x_group, y, valid, sites, age, sex, fd, labels, gate, family,
        permutations=permutations, seed=seed)
    if sensitivity_meta is not None:
        is_tr2 = sensitivity_meta['Is_TR_2s'].to_numpy(bool)
        low_motion = sensitivity_meta['Uniform_LowMotion_Pass'].to_numpy(bool)
        for name, mask in (
            ('仅TR=2.0s', valid & is_tr2),
            ('严格低头动', valid & low_motion),
        ):
            sub = fd_controlled_group_inference(
                x_group, y, mask, sites, age, sex, fd, labels, gate,
                family + '_' + name, permutations=min(permutations, 2000), seed=seed)
            for row, extra in zip(rows, sub):
                row[name + '_r'] = extra['偏相关r']
                row[name + '_p'] = extra['p']
                row[name + '_n'] = extra['n']
    return rows


def expand_revin_stats(stats, n: int):
    """Broadcast fixed RevIN statistics to a perturbed batch of size n."""
    return tuple(t.expand(n, *([-1] * (t.ndim - 1))).contiguous() for t in stats)


def rms_band_component(history_grid: torch.Tensor, band: str) -> torch.Tensor:
    """Unit-RMS band-filtered component per ROI along the last (time) axis.

    Args:
        history_grid: [B, F, T] standardized pre-affine history (may be batch=1).
    """
    freqs = torch.fft.rfftfreq(history_grid.shape[-1], d=TR_SECONDS,
                               device=history_grid.device)
    if band == 'Slow5':
        mask = (freqs >= 0.010) & (freqs < 0.027)
    elif band == 'Slow4':
        mask = (freqs >= 0.027) & (freqs <= 0.073)
    elif band == 'MidHigh':
        mask = (freqs > 0.073) & (freqs < 0.25)
    elif band == 'Broadband':
        mask = (freqs > 0.0) & (freqs < 0.25)
    else:
        raise ValueError(f'未知频带：{band}')
    coeff = torch.fft.rfft(history_grid, dim=-1)
    band_coeff = torch.zeros_like(coeff)
    band_coeff[..., mask] = coeff[..., mask]
    comp = torch.fft.irfft(band_coeff, n=history_grid.shape[-1], dim=-1)
    rms = comp.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return comp / rms


BANDS = ('Slow5', 'Slow4', 'MidHigh')
