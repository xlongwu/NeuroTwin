# coding=utf-8
"""P0 长程优化回归：分段损失、主路径切换、分段选模与默认逐位等价。"""
from types import SimpleNamespace

import pytest
import torch

import main as main_mod
from model import build_model_from_args, load_model_config
from models.tfm import NeuroTwinTFM
from train.losses import (ForecastFidelityLoss, SEGMENT_BOUNDS, SEGMENT_PROFILES,
                          _huber_elementwise, complete_sequence_mask, fc_mse,
                          frequency_l1, masked_l1, psd_shape_l1,
                          temporal_difference_huber, temporal_pcc_loss)

LOSS_CFG = load_model_config()['loss']
SIX_KEYS = {'rec', 'fc', 'freq', 'delta', 'corr', 'local_corr'}


def batch(seed=2024, b=3, f=4):
    torch.manual_seed(seed)
    return (torch.randn(b, f, 32, requires_grad=True), torch.randn(b, f, 32),
            torch.ones(b, 32), torch.randn(b, f))


def small_model(long_phase_primary=None):
    return NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                        num_layers=1, num_heads=2, cpm_horizon=32,
                        long_phase_primary=long_phase_primary)


def _corr_valid(y, m):
    w = m.float()[:, None, :]
    count = w.sum(-1).clamp_min(1)
    centered = (y.float() - (y.float() * w).sum(-1, keepdim=True) / count[..., None]) * w
    return bool(((w.sum(-1) >= 3) & (centered.square().sum(-1) / count > 1e-8)).any())


def reference_default_forward(c, pred, target, mask, context_last):
    """改动前默认路径的独立重建（分量函数 + 自适应加权 + active 门控）。"""
    h = pred.shape[-1]
    weights = None
    if (c.horizon_weight_start, c.horizon_weight_end) != (1., 1.):
        weights = torch.linspace(c.horizon_weight_start, c.horizon_weight_end,
                                 h, device=pred.device, dtype=pred.dtype)
    raw = dict(rec=masked_l1(pred, target, mask, horizon_weights=weights),
               fc=fc_mse(pred, target, mask),
               freq=frequency_l1(pred, target, mask))
    raw['delta'] = temporal_difference_huber(
        pred.float(), target.float(), mask, context_last.float(), c.huber_delta)
    raw['corr'] = temporal_pcc_loss(pred, target, mask)
    raw['local_corr'] = torch.stack([
        temporal_pcc_loss(pred[..., s:s + c.local_corr_window],
                          target[..., s:s + c.local_corr_window],
                          mask[:, s:s + c.local_corr_window])
        for s in range(0, 33 - c.local_corr_window, c.local_corr_stride)]).mean()
    valid = bool((mask > 0).any())
    complete = bool(complete_sequence_mask(mask, h).any())
    active = {'rec': valid, 'fc': complete, 'freq': complete, 'delta': valid,
              'corr': _corr_valid(target, mask),
              'local_corr': any(_corr_valid(target[..., s:s + c.local_corr_window],
                                            mask[:, s:s + c.local_corr_window])
                                for s in range(0, 33 - c.local_corr_window, c.local_corr_stride))}
    total = pred.sum() * 0.0
    for name, value in raw.items():
        if active[name]:
            s = c.log_variances[name]
            total = total + .5 * (torch.exp(-s) * value + s)
    return total, raw


def test_default_loss_bit_exact_against_reference():
    p, t, m, a = batch()
    c = ForecastFidelityLoss(**LOSS_CFG)
    got, stats = c(p, t, m, a)
    expected, raw = reference_default_forward(c, p, t, m, a)
    assert torch.equal(got, expected)
    for key in SIX_KEYS:
        assert torch.equal(stats['loss_' + key], raw[key].detach())


def test_default_loss_bit_exact_with_partial_mask():
    p, t, m, a = batch()
    m[0, 20:] = 0.0
    m[1, 5:] = 0.0
    c = ForecastFidelityLoss(**LOSS_CFG)
    got, _ = c(p, t, m, a)
    expected, _ = reference_default_forward(c, p, t, m, a)
    assert torch.equal(got, expected)


def test_temporal_difference_huber_matches_pre_refactor_inline():
    """wrapper 必须与重构前的内联实现逐位一致（含/不含 context_last、部分掩码）。"""
    torch.manual_seed(7)
    pred, target = torch.randn(2, 3, 32), torch.randn(2, 3, 32)
    mask = torch.ones(2, 32)
    mask[0, 10:] = 0.0
    for context_last in (None, torch.randn(2, 3)):
        b, f, h = pred.shape
        if context_last is not None:
            prev_p = torch.cat([context_last.unsqueeze(-1), pred[:, :, :-1]], dim=-1)
            prev_t = torch.cat([context_last.unsqueeze(-1), target[:, :, :-1]], dim=-1)
        else:
            zero_col = pred.new_zeros(b, f, 1)
            prev_p = torch.cat([zero_col, pred[:, :, :-1]], dim=-1)
            prev_t = torch.cat([zero_col, target[:, :, :-1]], dim=-1)
        m = mask.to(pred.dtype)
        prev_valid = torch.zeros_like(m)
        prev_valid[:, 1:] = m[:, :-1]
        if context_last is not None:
            prev_valid[:, 0] = 1.0
        w3 = (m * prev_valid).view(b, 1, h)
        hub = _huber_elementwise(pred - prev_p, target - prev_t, 1.0)
        expected = (hub * w3).sum() / (w3.sum().clamp_min(1e-8) * f)
        got = temporal_difference_huber(pred, target, mask, context_last, 1.0)
        assert torch.equal(got, expected)


def test_segmented_keeps_six_log_variance_keys():
    c0 = ForecastFidelityLoss(**LOSS_CFG)
    c1 = ForecastFidelityLoss(**LOSS_CFG, segmented=True)
    assert set(c0.log_variances.keys()) == set(c1.log_variances.keys()) == SIX_KEYS
    sd0, sd1 = c0.state_dict(), c1.state_dict()
    assert set(sd0) == set(sd1)
    for key in sd0:
        assert torch.equal(sd0[key], sd1[key])


def test_segmented_long_horizon_rec_zero_weight():
    p, t, m, a = batch()
    c = ForecastFidelityLoss(**LOSS_CFG, segmented=True)
    _, s1 = c(p, t, m, a)
    p2 = p.detach().clone()
    p2[..., 16:] += 3.0
    _, s2 = c(p2, t, m, a)
    assert torch.equal(s1['loss_rec'], s2['loss_rec'])
    p.grad = None
    loss, _ = c(p, t, m, a)
    loss.backward()
    rec_only = masked_l1(p, t, m, horizon_weights=torch.cat([
        torch.full((b - a_,), mult) for (a_, b), mult in
        zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['rec'])]))
    g = torch.autograd.grad(rec_only, p, retain_graph=True)[0]
    assert torch.equal(g[..., 16:], torch.zeros_like(g[..., 16:]))


def test_segmented_delta_h9_anchors_to_previous_prediction():
    from train.losses import _temporal_difference_elements
    p = torch.zeros(1, 2, 32)
    p[..., 7] = 2.0
    p[..., 8] = 5.0
    t = torch.zeros(1, 2, 32)
    a = torch.zeros(1, 2)
    hub, w3 = _temporal_difference_elements(p, t, torch.ones(1, 32), a, 1.0)
    # h=9 差分 = (p[8]-p[7]) - (t[8]-t[7]) = 3 → Huber(3)=2.5；
    # 若段首错锚到 x_t，则 e = p[8]-t[8] = 5 → 4.5，两者可区分。
    assert abs(float(hub[0, 0, 8]) - 2.5) < 1e-6
    a2 = torch.full((1, 2), 100.0)
    hub2, _ = _temporal_difference_elements(p, t, torch.ones(1, 32), a2, 1.0)
    # h≥2 的 prev 来自轨迹自身，与 x_t 无关
    assert torch.equal(hub[..., 1:], hub2[..., 1:])
    # h=1 误差 = (p[0]-x_t)-(t[0]-x_t) = p[0]-t[0]，x_t 两侧相消，值与 x_t 无关
    assert torch.equal(hub[..., 0], hub2[..., 0])
    # context_last 的可观测作用：h=1 有效性权重（提供时监督 h=1，缺省时跳过）
    assert float(w3[0, 0, 0]) == 1.0
    _, w3_none = _temporal_difference_elements(p, t, torch.ones(1, 32), None, 1.0)
    assert float(w3_none[0, 0, 0]) == 0.0


def test_segmented_perfect_prediction_near_zero():
    p, t, m, a = batch()
    c = ForecastFidelityLoss(**LOSS_CFG, segmented=True)
    _, stats = c(t.clone(), t, m, a)
    for key, value in stats.items():
        if key.startswith('loss_') and key != 'loss_total':
            assert float(value) < 1e-5, (key, float(value))


def test_segmented_freq_long_includes_psd_shape():
    p, t, m, _ = batch()
    c = ForecastFidelityLoss(**LOSS_CFG, segmented=True)
    expected = []
    for (a_, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['freq']):
        term = frequency_l1(p[..., a_:b], t[..., a_:b], m[:, a_:b])
        if a_ == SEGMENT_BOUNDS[-1][0]:
            term = term + psd_shape_l1(p[..., a_:b], t[..., a_:b])
        expected.append(mult * term)
    expected = torch.stack(expected).sum()
    got = c._segmented_freq(p, t, m)
    assert torch.equal(got, expected)
    # 长程段确实含 PSD 分量：去掉后应不相等
    amp_only = torch.stack([
        mult * frequency_l1(p[..., a_:b], t[..., a_:b], m[:, a_:b])
        for (a_, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['freq'])]).sum()
    assert not torch.equal(got, amp_only)


def test_psd_shape_l1_shift_invariant():
    x = torch.sin(torch.linspace(0, 8 * 3.14159, 16)).view(1, 1, 16).repeat(1, 3, 1)
    shifted = torch.roll(x, 4, dims=-1)
    assert float(psd_shape_l1(x, shifted)) < 1e-5


def test_segmented_requires_h32():
    p, t, m, a = batch()
    c = ForecastFidelityLoss(**LOSS_CFG, segmented=True)
    with pytest.raises(ValueError, match='H32'):
        c(p[..., :16], t[..., :16], m[:, :16], a)


def test_long_phase_primary_off_bit_exact_and_keys_unchanged():
    torch.manual_seed(0)
    m0, m1 = small_model(), small_model(long_phase_primary=False)
    m1.load_state_dict(m0.state_dict(), strict=True)
    assert set(m0.state_dict()) == set(small_model(True).state_dict())
    x = torch.randn(2, 4, 1, 64)
    m0.eval(); m1.eval()
    with torch.no_grad():
        p0, _ = m0(x)
        p1, _ = m1(x)
    assert torch.equal(p0, p1)


def test_long_phase_primary_alpha_values_and_on_changes_output():
    h = torch.arange(1, 33).float() / 32
    alpha = 1 - 0.8 * torch.sigmoid((h - 0.4) * 10)
    assert abs(float(alpha[0]) - 0.9805) < 1e-3
    assert abs(float(alpha[7]) - 0.8541) < 1e-3
    assert abs(float(alpha[31]) - 0.2020) < 1e-3
    torch.manual_seed(0)
    m0, m2 = small_model(), small_model(long_phase_primary=True)
    m2.load_state_dict(m0.state_dict(), strict=True)
    x = torch.randn(2, 4, 1, 64)
    m0.eval(); m2.eval()
    with torch.no_grad():
        p0, _ = m0(x)
        p2, _ = m2(x)
    assert not torch.equal(p0, p2)
    assert torch.isfinite(p2).all()


def test_long_phase_primary_checkpoint_roundtrip():
    torch.manual_seed(0)
    model = small_model(long_phase_primary=True)
    args = SimpleNamespace(num_rois=4, context_max=64, tfm_patch_len=8, tfm_dim=16,
                           tfm_layers=1, tfm_heads=2, cpm_horizon=32,
                           long_phase_primary=True)
    restored = build_model_from_args(args, torch.device('cpu'), None)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.long_phase_primary is True
    x = torch.randn(1, 4, 1, 64)
    model.eval(); restored.eval()
    with torch.no_grad():
        assert torch.equal(model(x)[0], restored(x)[0])
    # 旧权重 args 无该旗标 → 缺省 False（反射重建兼容）
    legacy = SimpleNamespace(num_rois=4, context_max=64, tfm_patch_len=8, tfm_dim=16,
                             tfm_layers=1, tfm_heads=2, cpm_horizon=32)
    legacy_model = build_model_from_args(legacy, torch.device('cpu'), None)
    assert legacy_model.long_phase_primary is False
    legacy_model.load_state_dict(model.state_dict(), strict=True)


def _eval_args(protocol):
    return SimpleNamespace(selection_protocol=protocol, selection_corr_weight=0.15)


def _eval_once(protocol, monkeypatch=None, drop_psd=False):
    torch.manual_seed(3)
    model = small_model().eval()
    criterion = ForecastFidelityLoss(**LOSS_CFG)
    batch_ = dict(x=torch.randn(2, 4, 1, 64), future=torch.randn(2, 4, 32),
                  future_mask=torch.ones(2, 32), x_last=torch.randn(2, 4),
                  subj_id=['s0', 's1'])
    if drop_psd:
        original = main_mod.h32_stage_metrics

        def without_psd(*a, **k):
            out = original(*a, **k)
            out.pop('psd_shape_pcc')
            return out
        monkeypatch.setattr(main_mod, 'h32_stage_metrics', without_psd)
    return main_mod.evaluate_tfm(model, [batch_], criterion, torch.device('cpu'),
                                 _eval_args(protocol))


def test_staged_selection_formula():
    metrics = _eval_once('staged')
    expected = (0.5 * metrics['metric_mae_h1_8'] + 0.3 * metrics['metric_mae_h9_16']
                + 0.2 * (1 - metrics['metric_psd_shape_pcc_h17_32'])
                + 0.15 * (1 - metrics['metric_temporal_pcc_h1_8']))
    assert metrics['metric_selection_h32'] == pytest.approx(expected, abs=1e-12)


def test_original_selection_unchanged_and_protocols_differ():
    original = _eval_once(None)
    explicit = _eval_once('original')
    staged = _eval_once('staged')
    expected = (original['metric_mae_h1_32']
                + 0.15 * (1 - original['metric_temporal_pcc_h1_32']))
    assert original['metric_selection_h32'] == pytest.approx(expected, abs=1e-12)
    assert original['metric_selection_h32'] == explicit['metric_selection_h32']
    assert staged['metric_selection_h32'] != original['metric_selection_h32']


def test_staged_selection_missing_psd_is_finite_worst_case(monkeypatch):
    metrics = _eval_once('staged', monkeypatch=monkeypatch, drop_psd=True)
    assert 'metric_psd_shape_pcc_h17_32' not in metrics
    expected = (0.5 * metrics['metric_mae_h1_8'] + 0.3 * metrics['metric_mae_h9_16']
                + 0.2 * 1.0 + 0.15 * (1 - metrics['metric_temporal_pcc_h1_8']))
    assert metrics['metric_selection_h32'] == pytest.approx(expected, abs=1e-12)
    assert torch.isfinite(torch.tensor(metrics['metric_selection_h32']))