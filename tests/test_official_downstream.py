from types import SimpleNamespace

import numpy as np
import torch

from analysis.official_downstream import first_anchor_indices, partial_correlation, point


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


def test_point_model_and_probabilistic_median_shapes():
    pred = torch.arange(48.).reshape(2, 2, 4, 3)
    assert torch.equal(point(pred), pred[..., 1])
    assert torch.equal(point(pred[..., 0]), pred[..., 0])
