# coding=utf-8
"""概率预测变体（分位数回归）：默认等价、输出形状、pinball 损失、续训兼容。"""
import pytest
import torch

from main import _resume_argument_mismatches, parse_args
from models.tfm import QUANTILES, NeuroTwinTFM
from train.losses import QuantileLoss


def small_model(flag=False, **kw):
    return NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                        num_layers=1, num_heads=2, cpm_horizon=32,
                        dropout=0.0, probabilistic=flag, **kw)


def test_off_output_3d_and_out_proj_shape():
    off = small_model(False).eval()
    assert off.cpm_head.out_proj.weight.shape[0] == 1
    assert off.probabilistic is False
    with torch.no_grad():
        pred, _ = off(torch.randn(2, 4, 1, 64))
    assert pred.ndim == 3 and pred.shape == (2, 4, 32)


def test_on_output_shape_and_sorted():
    on = small_model(True).eval()
    assert on.cpm_head.out_proj.weight.shape[0] == len(QUANTILES)
    assert on.quantiles == QUANTILES
    with torch.no_grad():
        pred, _ = on(torch.randn(2, 4, 1, 64))
    assert pred.shape == (2, 4, 32, len(QUANTILES))
    assert (pred[..., 0] <= pred[..., 1]).all()
    assert (pred[..., 1] <= pred[..., 2]).all()


def test_keyset_same_only_out_proj_shape_differs():
    torch.manual_seed(0); off = small_model(False)
    torch.manual_seed(0); on = small_model(True)
    assert set(off.state_dict()) == set(on.state_dict())
    assert off.cpm_head.out_proj.weight.shape != on.cpm_head.out_proj.weight.shape


def test_off_bit_identical_same_seed():
    torch.manual_seed(0); a = small_model(False).eval()
    torch.manual_seed(0); b = small_model(False).eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        pa, _ = a(x); pb, _ = b(x)
    assert torch.equal(pa, pb)


def test_quantile_loss_pinball_hand_computed():
    crit = QuantileLoss()
    pred = torch.tensor([[[[0., 1., 2.]]]])
    target = torch.tensor([[[1.5]]])
    loss, stats = crit(pred, target, torch.ones(1, 1), None)
    assert abs(float(loss) - 0.15) < 1e-6
    assert abs(float(stats['loss_pinball_q10']) - 0.15) < 1e-6
    assert abs(float(stats['loss_pinball_q50']) - 0.25) < 1e-6
    assert abs(float(stats['loss_pinball_q90']) - 0.05) < 1e-6


def test_quantile_loss_empty_state_and_weights():
    crit = QuantileLoss()
    assert crit.state_dict() == {}
    assert list(crit.parameters()) == []
    assert crit.get_loss_weights() == {}


def test_quantile_loss_requires_median():
    with pytest.raises(ValueError, match='中位数'):
        QuantileLoss((0.1, 0.9))


def test_quantile_loss_zero_mask_finite():
    crit = QuantileLoss()
    pred = torch.randn(2, 4, 32, 3)
    loss, _ = crit(pred, torch.randn(2, 4, 32), torch.zeros(2, 32), None)
    assert torch.isfinite(loss)


def test_quantile_loss_rejects_3d_pred():
    crit = QuantileLoss()
    with pytest.raises(ValueError, match='QuantileLoss'):
        crit(torch.randn(2, 4, 32), torch.randn(2, 4, 32), torch.ones(2, 32), None)


def test_probabilistic_semi_ar_combo_raises():
    with pytest.raises(ValueError, match='组合'):
        small_model(True, semi_autoregressive=True)


def test_checkpoint_strict_roundtrip():
    torch.manual_seed(0); on = small_model(True).eval()
    restored = small_model(True)
    restored.load_state_dict(on.state_dict(), strict=True)
    restored.eval()
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        a, _ = on(x); b, _ = restored(x)
    assert torch.equal(a, b)


def test_revin_denorm_finite_and_sorted():
    on = small_model(True).eval()  # use_revin 默认 True
    with torch.no_grad():
        pred, _ = on(torch.randn(2, 4, 1, 64))
    assert torch.isfinite(pred).all()
    assert (pred[..., 0] <= pred[..., 2]).all()


def test_cli_default_none_and_parse():
    assert parse_args([]).probabilistic is None
    assert parse_args(['--probabilistic', 'True']).probabilistic is True


def test_resume_compatible_with_legacy_state():
    saved = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150}
    current = {'seed': 2024, 'batch_size': 64, 'train_epochs': 150, 'probabilistic': None}
    assert _resume_argument_mismatches(saved, current) == {}
    current['probabilistic'] = True
    assert 'probabilistic' in _resume_argument_mismatches(saved, current)