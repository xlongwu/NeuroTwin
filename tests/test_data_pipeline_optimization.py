# coding=utf-8
"""数据管线优化的确定性契约测试。"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import utils.dataloader as dataloader_module
from utils.augmentation import BrainSignalAugmentation
from utils.condition_schema import (HC_FIELDS, MDD_FIELDS, MDD_NEW_GROUP,
                                   fit_condition_stats, load_merged_conditions)
from utils.dataloader import (NeuroTwinDataLoader, NeuroTwinNextPointDataset,
                              load_condition_table)


def _npy_header(shape, fortran_order: bool = False, version=(1, 0)) -> bytes:
    buffer = io.BytesIO()
    header = {
        'descr': np.dtype(np.float32).str,
        'fortran_order': fortran_order,
        'shape': tuple(shape),
    }
    if version == (1, 0):
        np.lib.format.write_array_header_1_0(buffer, header)
    else:
        np.lib.format.write_array_header_2_0(buffer, header)
    return buffer.getvalue()


def _write_header_only_npz(path: Path, shape=(11, 3), fortran_order: bool = False,
                           member: str = 'bold.npy', version=(1, 0)) -> None:
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(member, _npy_header(shape, fortran_order, version))


def _bare_raw_probe(root: Path, num_rois: int = 3) -> NeuroTwinNextPointDataset:
    dataset = object.__new__(NeuroTwinNextPointDataset)
    dataset.bold_source = 'raw'
    dataset.raw_dir = root
    dataset.raw_suffix = '.npz'
    dataset.num_rois = num_rois
    return dataset


def test_raw_npz_probe_reads_header_only_and_never_loads_payload(tmp_path, monkeypatch):
    path = tmp_path / 'ROISignals_S001.npz'
    _write_header_only_npz(path)  # 故意不写任何 BOLD payload
    monkeypatch.setattr(
        dataloader_module.np, 'load',
        lambda *args, **kwargs: pytest.fail('header-only probe 不得调用 np.load'))

    assert _bare_raw_probe(tmp_path)._probe_series_length('S001') == 11


@pytest.mark.parametrize('version', [(1, 0), (2, 0)])
def test_raw_npz_probe_supports_npy_header_versions(tmp_path, version):
    _write_header_only_npz(tmp_path / 'ROISignals_S001.npz', version=version)
    assert _bare_raw_probe(tmp_path)._probe_series_length('S001') == 11


def test_raw_npz_probe_reports_missing_member_with_context(tmp_path):
    path = tmp_path / 'ROISignals_S001.npz'
    _write_header_only_npz(path, member='other.npy')

    with pytest.raises(ValueError) as error:
        _bare_raw_probe(tmp_path)._probe_series_length('S001')
    message = str(error.value)
    assert 'S001' in message and 'bold.npy' in message and str(path) in message


@pytest.mark.parametrize(('shape', 'fortran_order', 'match'), [
    ((11,), False, '二维'),
    ((11, 3), True, 'C order'),
    ((11, 2), False, 'num_rois=3'),
])
def test_raw_npz_probe_validates_header_layout(tmp_path, shape, fortran_order, match):
    path = tmp_path / 'ROISignals_S001.npz'
    _write_header_only_npz(path, shape=shape, fortran_order=fortran_order)

    with pytest.raises(ValueError) as error:
        _bare_raw_probe(tmp_path)._probe_series_length('S001')
    message = str(error.value)
    assert match in message
    assert 'S001' in message and 'bold.npy' in message and str(path) in message


def test_raw_npz_probe_wraps_malformed_header_with_context(tmp_path):
    path = tmp_path / 'ROISignals_S001.npz'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('bold.npy', b'not-an-npy-header')

    with pytest.raises(ValueError) as error:
        _bare_raw_probe(tmp_path)._probe_series_length('S001')
    message = str(error.value)
    assert 'S001' in message and 'bold.npy' in message and str(path) in message


def test_condition_table_reads_excel_once_and_optional_df_is_reused(tmp_path, monkeypatch):
    path = tmp_path / 'merged.xlsx'
    frame = pd.DataFrame({
        'ID': ['S001', 'S002'],
        'Sex': [1, 2],
        'Age': [30.0, 40.0],
        'education': [12.0, None],
        'Dataset': ['V1', 'V2'],
        'site': ['A', 'B'],
    })
    frame.to_excel(path, index=False)
    real_read = pd.read_excel
    calls = []

    def counted_read(*args, **kwargs):
        calls.append(args[0])
        return real_read(*args, **kwargs)

    monkeypatch.setattr(pd, 'read_excel', counted_read)
    table = load_condition_table(tmp_path, path.name, 'hc3')
    assert calls == [path]
    assert table.ids == ['S001', 'S002']
    assert table.aux['Dataset'].tolist() == ['V1', 'V2']
    assert table.aux['site'].tolist() == ['A', 'B']

    calls.clear()
    values, mask, ids, audit = load_merged_conditions(path, HC_FIELDS, df=frame)
    assert calls == []
    np.testing.assert_array_equal(values, table.values)
    np.testing.assert_array_equal(mask, table.mask)
    assert ids == table.ids and audit.n_rows == 2


def _raw_fixture(tmp_path: Path):
    root = tmp_path / 'data'
    raw_dir = root / 'AAL116_data' / 'Data' / 'MDD'
    raw_dir.mkdir(parents=True)
    ids = ['S000', 'S001', 'S002']
    rng = np.random.RandomState(17)
    bold = {}
    controls = {}
    for sid in ids:
        bold[sid] = rng.randn(10, 3).astype(np.float32)
        np.savez(raw_dir / f'ROISignals_{sid}.npz', bold=bold[sid])
        controls[sid] = rng.randn(10, 3).astype(np.float32)
        np.savez(tmp_path / f'controls_{sid}.npz', u=controls[sid])
    manifest = tmp_path / 'controls.csv'
    pd.DataFrame({
        'subject_id': ids,
        'controls_path': [f'controls_{sid}.npz' for sid in ids],
    }).to_csv(manifest, index=False)
    pd.DataFrame({
        'ID': ids,
        'Sex': [1, 2, 1],
        'Age': [30.0, 40.0, 50.0],
        'education': [12.0, None, 16.0],
        'episode': [-1, 1, None],
        'illness': [5.0, 10.0, None],
        'medication': [-9999, 1, None],
        'HAMD': [20.0, None, 30.0],
        'HAMA': [None, 12.0, 14.0],
        'Dataset': ['V1', 'V2', 'V1'],
        'site': ['A', 'B', 'A'],
    }).to_excel(root / 'Rest-meta-MDD-V1V2-Merged-MDD.xlsx', index=False)
    return root, ids, bold, controls, manifest


@pytest.fixture
def raw_dataset(tmp_path):
    root, ids, bold, controls, manifest = _raw_fixture(tmp_path)
    dataset = NeuroTwinNextPointDataset(
        data_root=root,
        mode='finetune',
        context_min=2,
        context_max=4,
        offsets=[1, 2],
        pathology_fields=['HAMD'],
        condition_group='mdd8',
        bold_source='raw',
        num_rois=3,
        graph_source='history_fc',
        calibration_length=2,
        stable_window_length=2,
        clinical_target_field='HAMD',
        control_manifest=str(manifest),
        subject_cache_size=3,
    )
    stats = fit_condition_stats(
        MDD_FIELDS, dataset.cond_values, dataset.cond_mask, np.array([0, 1]))
    dataset.attach_condition_stats(stats)
    return dataset, ids, bold, controls


def _normalized_raw_series(bold: np.ndarray, calibration_length: int = 2) -> np.ndarray:
    x = np.ascontiguousarray(bold[:, :3].T)
    cal = x[:, :calibration_length]
    mu0 = cal.mean(axis=1, keepdims=True)
    s0 = np.sqrt(cal.var(axis=1, keepdims=True) + 1e-6)
    return ((x - mu0) / s0).astype(np.float32, copy=False)


def _assert_tensor_contract(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('cutoff', [2, 5])
def test_cached_sample_matches_legacy_values_strides_and_is_write_isolated(raw_dataset, cutoff):
    dataset, ids, bold, controls = raw_dataset
    subj_pos, context_len, future_steps = 0, 3, 8
    series = _normalized_raw_series(bold[ids[subj_pos]])
    future_end = min(future_steps, series.shape[1] - 1 - cutoff)
    expected_future = np.zeros((3, future_steps), dtype=np.float32)
    expected_future[:, :future_end] = series[:, cutoff + 1:cutoff + 1 + future_end]
    expected_controls = np.zeros((future_steps, 3), dtype=np.float32)
    expected_controls[:future_end] = controls[ids[subj_pos]][cutoff + 1:cutoff + 1 + future_end]

    sample = dataset.make_sample(subj_pos, context_len, cutoff, future_steps=future_steps)
    expected = {
        'x': torch.tensor(series[:, cutoff - context_len + 1:cutoff + 1][:, None, :],
                          dtype=torch.float32),
        'y': torch.tensor(series[:, [cutoff + 1, cutoff + 2]], dtype=torch.float32),
        'x_last': torch.tensor(series[:, cutoff], dtype=torch.float32),
        'sc': torch.eye(3, dtype=torch.float32),
        'target_mask': torch.ones(2, dtype=torch.float32),
        'calibration_bold': torch.tensor(series[:, None, :2], dtype=torch.float32),
        'stable_bold_b': (torch.tensor(series[:, None, 2:4], dtype=torch.float32)
                          if cutoff + 1 >= 4 else torch.zeros(3, 1, 2, dtype=torch.float32)),
        'stable_pair_valid': torch.tensor(cutoff + 1 >= 4),
        'clinical_target': torch.tensor(float(dataset.clinical_targets[subj_pos])),
        'clinical_target_mask': torch.tensor(float(dataset.clinical_target_mask[subj_pos])),
        'controls': torch.tensor(expected_controls, dtype=torch.float32),
        'future': torch.tensor(expected_future, dtype=torch.float32),
        'future_mask': torch.tensor([1.0] * future_end + [0.0] * (future_steps - future_end)),
        'cond_z': torch.tensor(dataset.cond_z[subj_pos], dtype=torch.float32),
        'cond_code': torch.tensor(dataset.cond_code[subj_pos], dtype=torch.int64),
        'cond_mask': torch.tensor(dataset.cond_mask[subj_pos], dtype=torch.float32),
        'cond_raw': torch.tensor(dataset.cond_values[subj_pos], dtype=torch.float32),
        'subject_index': torch.tensor(subj_pos, dtype=torch.int64),
    }
    # 原实现对这些输出显式做过 C-order 复制；advanced indexing 的中间结果
    # 可能保留 Fortran-like stride，因此预期也应统一为 contiguous。
    expected = {key: value.contiguous() for key, value in expected.items()}
    for key, value in expected.items():
        _assert_tensor_contract(sample[key], value)
    assert sample['subj_id'] == ids[subj_pos]
    assert sample['context_len'] == context_len and sample['cutoff'] == cutoff

    entry = dataset._get_subject(ids[subj_pos])
    public_item = dataset[subj_pos]
    assert not any(key.endswith('_t') for key in public_item)
    np.testing.assert_array_equal(public_item['series'], entry['series'])
    assert entry['series_t'].dtype == torch.float32
    assert entry['sc_t'].dtype == torch.float32
    assert entry['cal_bold_t'].dtype == torch.float32
    assert entry['cond_code_t'].dtype == torch.int64
    assert entry['subject_index_t'].dtype == torch.int64
    cache_contract = {
        'x': entry['series_t'],
        'y': entry['series_t'],
        'x_last': entry['series_t'],
        'sc': entry['sc_t'],
        'calibration_bold': entry['cal_bold_t'],
        'cond_z': entry['cond_z_t'],
        'cond_code': entry['cond_code_t'],
        'cond_mask': entry['cond_mask_t'],
        'cond_raw': entry['cond_raw_t'],
        'subject_index': entry['subject_index_t'],
        'clinical_target': entry['clinical_target_t'],
        'clinical_target_mask': entry['clinical_target_mask_t'],
    }
    cache_snapshot = {
        key: (value.clone() if isinstance(value, torch.Tensor) else value.copy())
        for key, value in entry.items()
        if isinstance(value, (torch.Tensor, np.ndarray))
    }
    disabled = BrainSignalAugmentation(
        noise_std=0.0, scale_std=0.0, channel_drop_prob=0.0, time_mask_prob=0.0)
    assert disabled(sample['x']) is sample['x']
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            if key in cache_contract:
                assert value.data_ptr() != cache_contract[key].data_ptr()
            value.zero_()
    for key, value in cache_snapshot.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(entry[key], value, rtol=0, atol=0, equal_nan=True)
        else:
            np.testing.assert_array_equal(entry[key], value)

    repeated = dataset.make_sample(subj_pos, context_len, cutoff, future_steps=future_steps)
    for key, value in expected.items():
        _assert_tensor_contract(repeated[key], value)


def test_condition_stats_update_refreshes_existing_subject_cache(raw_dataset):
    dataset, ids, _, _ = raw_dataset
    subj_pos = 0
    entry = dataset._get_subject(ids[subj_pos])
    previous = dataset.make_sample(subj_pos, 3, 5, future_steps=2)
    previous_cond = {key: previous[key].clone()
                     for key in ('cond_z', 'cond_code', 'cond_mask', 'cond_raw')}

    dataset.condition_control = 'static_new'
    stats = fit_condition_stats(
        MDD_FIELDS, dataset.cond_values, dataset.cond_mask, np.array([1, 2]),
        extra_codes={'episode': [2.0], 'medication': [0.0]})
    dataset.attach_condition_stats(stats)

    assert dataset._get_subject(ids[subj_pos]) is entry
    current = {
        'cond_z_t': dataset.cond_z,
        'cond_code_t': dataset.cond_code,
        'cond_mask_t': dataset.cond_mask,
        'cond_raw_t': dataset.cond_values,
    }
    dtypes = {'cond_z_t': torch.float32, 'cond_code_t': torch.int64,
              'cond_mask_t': torch.float32, 'cond_raw_t': torch.float32}
    for cache_key, array in current.items():
        expected = torch.tensor(array[subj_pos], dtype=dtypes[cache_key])
        _assert_tensor_contract(entry[cache_key], expected)
    sample = dataset.make_sample(subj_pos, 3, 5, future_steps=2)
    current_rows = {
        'cond_z': dataset.cond_z,
        'cond_code': dataset.cond_code,
        'cond_mask': dataset.cond_mask,
        'cond_raw': dataset.cond_values,
    }
    row_dtypes = {'cond_z': torch.float32, 'cond_code': torch.int64,
                  'cond_mask': torch.float32, 'cond_raw': torch.float32}
    for key, array in current_rows.items():
        expected = torch.tensor(array[subj_pos], dtype=row_dtypes[key])
        _assert_tensor_contract(sample[key], expected)
        torch.testing.assert_close(previous[key], previous_cond[key], rtol=0, atol=0, equal_nan=True)
    names = [spec.name for spec in MDD_FIELDS]
    new_indices = [names.index(name) for name in MDD_NEW_GROUP]
    assert torch.all(sample['cond_mask'][new_indices] == 1)


class _LengthView:
    def __init__(self, size: int):
        self.size = size

    def __len__(self):
        return self.size

    def lengths(self):
        return [3] * self.size


@pytest.mark.parametrize(('size', 'batch_size', 'shuffle', 'expected_workers'), [
    (4, 4, False, 0),
    (4, 5, False, 0),
    (4, 3, False, 4),
    (4, 5, True, 4),
])
def test_bucketed_loader_worker_parameters(tmp_path, monkeypatch, size, batch_size,
                                           shuffle, expected_workers):
    owner = object.__new__(NeuroTwinDataLoader)
    owner.num_workers = 4
    owner.persistent_workers = True
    owner.prefetch_factor = 2
    owner.pin_memory = False
    owner.sampling_seed = 13
    owner.seed = 7
    owner.loader_generator = torch.Generator().manual_seed(7)
    captured = {}

    def fake_loader(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(dataloader_module, 'DataLoader', fake_loader)
    owner._make_bucketed_loader(_LengthView(size), batch_size, shuffle)
    assert captured['num_workers'] == expected_workers
    assert captured['persistent_workers'] is (expected_workers > 0)
    assert captured['prefetch_factor'] == (2 if expected_workers > 0 else None)


def _legacy_augmentation(x: torch.Tensor, config: dict) -> torch.Tensor:
    x = x.clone()
    f, _, s = x.shape
    if config['enable_scale'] and config['scale_std'] > 0:
        scale = 1.0 + torch.randn(f, 1, 1, device=x.device, dtype=x.dtype) * config['scale_std']
        x = x * scale.clamp(0.8, 1.2)
    if config['enable_noise'] and config['noise_std'] > 0:
        x = x + torch.randn_like(x) * config['noise_std']
    if config['enable_channel_drop'] and config['channel_drop_prob'] > 0:
        mask = (torch.rand(f, 1, 1, device=x.device) > config['channel_drop_prob']).to(x.dtype)
        x = x * mask
    if (config['enable_time_mask'] and config['time_mask_prob'] > 0
            and torch.rand(1).item() < config['time_mask_prob']):
        max_mask = max(1, int(round(s * config['max_mask_ratio'])))
        mask_len = int(torch.randint(1, max_mask + 1, (1,)).item())
        start = int(torch.randint(0, max(1, s - mask_len + 1), (1,)).item())
        fill_value = x.mean(dim=-1, keepdim=True)
        x[:, :, start:start + mask_len] = fill_value.expand(-1, -1, mask_len)
    return x


def _augmentation_config(**overrides):
    config = dict(noise_std=0.03, scale_std=0.05, channel_drop_prob=0.03,
                  time_mask_prob=1.0, max_mask_ratio=0.25, enable_noise=True,
                  enable_scale=True, enable_channel_drop=True, enable_time_mask=True)
    config.update(overrides)
    return config


@pytest.mark.parametrize('overrides', [
    {'scale_std': 0.0, 'channel_drop_prob': 0.0, 'time_mask_prob': 0.0},
    {'noise_std': 0.0, 'channel_drop_prob': 0.0, 'time_mask_prob': 0.0},
    {'noise_std': 0.0, 'scale_std': 0.0, 'time_mask_prob': 0.0},
    {'noise_std': 0.0, 'scale_std': 0.0, 'channel_drop_prob': 0.0},
    {},
])
def test_augmentation_rng_order_and_values_match_legacy(overrides):
    config = _augmentation_config(**overrides)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7.0
    original = x.clone()
    torch.manual_seed(2024)
    expected = _legacy_augmentation(x, config)
    expected_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(2024)
    actual = BrainSignalAugmentation(**config)(x)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert actual.data_ptr() != x.data_ptr()


def test_augmentation_all_disabled_returns_same_object_without_rng():
    x = torch.randn(2, 1, 4)
    augmentation = BrainSignalAugmentation(
        noise_std=0.0, scale_std=0.0, channel_drop_prob=0.0, time_mask_prob=0.0)
    torch.manual_seed(11)
    before = torch.random.get_rng_state().clone()
    assert augmentation(x) is x
    assert torch.equal(torch.random.get_rng_state(), before)


def test_noise_only_augmentation_does_not_clone(monkeypatch):
    config = _augmentation_config(
        noise_std=0.03, scale_std=0.0, channel_drop_prob=0.0, time_mask_prob=0.0)
    x = torch.randn(2, 1, 4)
    original = x.clone()
    torch.manual_seed(23)
    expected = _legacy_augmentation(x, config)
    augmentation = BrainSignalAugmentation(**config)

    def forbidden_clone(*args, **kwargs):
        pytest.fail('纯加性噪声分支不得调用 clone')

    torch.manual_seed(23)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'clone', forbidden_clone)
        actual = augmentation(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert actual.data_ptr() != x.data_ptr()
