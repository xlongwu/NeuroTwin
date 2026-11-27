import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.official_downstream import first_anchor_indices, partial_correlation, point
from analysis.official_inference import CONFIGS, OFFICIAL_NAME, cached_inference


def test_partial_correlation_removes_common_linear_confound():
    # 正交分量给出已知真偏相关，公共干扰很强时仍应恢复它。
    rng = np.random.RandomState(2024)
    q, _ = np.linalg.qr(np.column_stack([np.ones(80), rng.normal(size=(80, 3))]))
    nuisance = q[:, :2]
    x = 20 * q[:, 1] + q[:, 2]
    y = 30 * q[:, 1] + 0.6 * q[:, 2] + 0.8 * q[:, 3]
    result = partial_correlation(x, y, nuisance)
    assert abs(result['partial_r'] - 0.6) < 1e-10
    assert result['dof'] == 77
    assert result['p'] < 1e-6


def test_constant_residual_is_reported_as_unestimable():
    result = partial_correlation(np.ones(10), np.arange(10.), np.ones((10, 1)))
    assert result['partial_r'] is None
    assert result['p'] is None
    assert result['状态'] == '自由度不足或残差常量'


def test_one_fixed_anchor_per_subject_without_reordering():
    view = SimpleNamespace(tasks=[(5, 63, 0), (5, 83, 0), (9, 63, 0), (9, 84, 0)])
    assert first_anchor_indices(view) == [0, 2]


def test_point_model_shape_passthrough():
    pred = torch.arange(16.).reshape(2, 2, 4)
    assert torch.equal(point(pred), pred)


def test_only_formal_probabilistic_scheme_is_registered():
    assert list(CONFIGS) == [OFFICIAL_NAME]
    assert OFFICIAL_NAME == '正式概率方案'


def test_cached_inference_rejects_identity_mismatch(tmp_path):
    identity = {'模型': OFFICIAL_NAME, '队列': 'HC'}
    stem = f'{identity["模型"]}_{identity["队列"]}_test'
    np.savez(tmp_path / f'{stem}.npz', pred=np.zeros(1, dtype=np.float32))
    (tmp_path / f'{stem}.json').write_text(
        json.dumps({'缓存协议': 'retired'}, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError, match='缓存身份不一致'):
        cached_inference(None, None, None, identity, 'test', 'cpu', tmp_path)
