"""正式概率方案七项保真损失、有效掩码和 H1 差分语义。"""
import pytest
import torch
from model import load_model_config
from train.losses import (ForecastFidelityLoss, masked_l1, masked_l1_per_sample, fc_mse,
                          frequency_l1, temporal_difference_huber, temporal_pcc_loss)


def batch():
    torch.manual_seed(2024)
    return (torch.randn(3, 4, 32, requires_grad=True), torch.randn(3, 4, 32),
            torch.ones(3, 32), torch.randn(3, 4), torch.randn(3, 4, 32))


def test_seven_terms_use_learnable_clamped_homoscedastic_weights():
    p, t, m, a, h = batch()
    weights = load_model_config()['loss']
    criterion = ForecastFidelityLoss(**weights)
    loss, stats = criterion(p, t, m, a, history_tail=h)
    expected = sum(
        0.5 * (
            torch.exp(-criterion.log_variances[k].clamp(-criterion.log_var_clamp, criterion.log_var_clamp))
            * stats['loss_' + k]
            + criterion.log_variances[k].clamp(-criterion.log_var_clamp, criterion.log_var_clamp)
        )
        for k in ('rec', 'fc', 'dfc', 'freq', 'delta', 'corr', 'local_corr')
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(p.grad).all()
    assert all(v.grad is not None and torch.isfinite(v.grad) for v in criterion.log_variances.values())


def test_optimizer_updates_and_restores_uncertainty_parameters():
    from types import SimpleNamespace
    from train.optim import build_optimizer
    model = torch.nn.Linear(2, 2)
    criterion = ForecastFidelityLoss(**load_model_config()['loss'])
    args = SimpleNamespace(lr_peak=.01, backbone_lr_scale=1., cpm_lr_scale=1., weight_decay=.01)
    optimizer = build_optimizer(model, criterion, args)
    before = {k: v.detach().clone() for k, v in criterion.log_variances.items()}
    p, t, m, a, h = batch()
    criterion(p, t, m, a, history_tail=h)[0].backward()
    optimizer.step()
    assert all(not torch.equal(before[k], v) for k, v in criterion.log_variances.items())
    restored = ForecastFidelityLoss(**load_model_config()['loss'])
    restored.load_state_dict(criterion.state_dict(), strict=True)
    assert restored.get_loss_weights() == criterion.get_loss_weights()


def test_masks_preserve_reconstruction_and_exclude_incomplete_fc_fft():
    p, t, m, _, _ = batch()
    m.zero_(); m[0] = 1; m[1, :3] = 1
    torch.testing.assert_close(fc_mse(p, t, m), fc_mse(p[:1], t[:1]))
    torch.testing.assert_close(frequency_l1(p, t, m), frequency_l1(p[:1], t[:1]))
    expected = ((p - t).abs() * m[:, None, :]).sum() / (m.sum() * 4)
    torch.testing.assert_close(masked_l1(p, t, m), expected)
    assert masked_l1_per_sample(p, t, m).shape == (3,)


def test_all_horizons_have_equal_reconstruction_gradient():
    p = torch.zeros(2, 3, 32, requires_grad=True); t = torch.ones_like(p)
    masked_l1(p, t).backward()
    torch.testing.assert_close(p.grad, torch.full_like(p, -1 / p.numel()))


def test_delta_h1_starts_at_observed_anchor():
    p = torch.zeros(1, 1, 32, requires_grad=True); t = torch.zeros_like(p); t[..., 0] = 1
    loss = temporal_difference_huber(p, t, context_last=torch.zeros(1, 1))
    assert loss.item() == pytest.approx(1 / 32)


def test_empty_mask_and_constant_targets_have_finite_gradients():
    p, t, m, a, h = batch(); m.zero_()
    loss, _ = ForecastFidelityLoss(**load_model_config()['loss'])(p, t, m, a, history_tail=h)
    assert loss.item() == 0
    (loss + temporal_pcc_loss(p, torch.zeros_like(t))).backward()
    assert torch.isfinite(p.grad).all()


def test_perfect_forecast_has_zero_raw_seven_term_loss():
    _, t, m, a, h = batch()
    _, stats = ForecastFidelityLoss(**load_model_config()['loss'])(t, t, m, a, history_tail=h)
    assert all(abs(float(v)) < 1e-5 for k, v in stats.items() if k != 'loss_total')


def test_temporal_pcc_affine_and_masked_gradient():
    target = torch.tensor([[[1., 2., 4., 7.]]])
    assert temporal_pcc_loss(3 * target + 8, target).item() == pytest.approx(0, abs=1e-6)
    assert temporal_pcc_loss(-target, target).item() == pytest.approx(2, abs=1e-6)

    pred = torch.tensor([[[1., 7., 3., 9., 2.]]], requires_grad=True)
    t_masked = torch.tensor([[[2., -1., 5., 4., 6.]]])
    mask = torch.tensor([[1., 0., 1., 0., 1.]])
    got = temporal_pcc_loss(pred, t_masked, mask)
    expected = 1 - torch.corrcoef(torch.stack((pred[0, 0, [0, 2, 4]], t_masked[0, 0, [0, 2, 4]])))[0, 1]
    torch.testing.assert_close(got, expected)
    got.backward()
    assert pred.grad[0, 0, [1, 3]].abs().sum() == 0
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
