# coding=utf-8
"""概率分段保真损失：off 逐位等价、长程去 q50 pinball、无参数、门控边界、aux/CLI 集成。"""
import numpy as np
import pytest
import torch

import main as main_mod
from analysis.probabilistic_eval import (decode_permutation, permutation_counts,
                                         quantile_permutation, summarize_permutation_counts)
from main import _resume_argument_mismatches, parse_args
from model import load_model_config
from models.tfm import QUANTILES, NeuroTwinTFM
from train.losses import (QuantileLoss, _temporal_difference_elements, fc_mse,
                          frequency_l1, psd_shape_l1, temporal_difference_huber,
                          temporal_pcc_loss)

LOSS_CFG = load_model_config()['loss']
FID_KEYS = ('freq', 'fc', 'delta', 'corr', 'local_corr')
ZERO_FID = {f'lambda_{k}': 0.0 for k in FID_KEYS}


def batch(seed=2024, b=3, f=4, h=32, q=3):
    torch.manual_seed(seed)
    return (torch.randn(b, f, h, q, requires_grad=True), torch.randn(b, f, h),
            torch.ones(b, h), torch.randn(b, f))


def partial_mask(b=3, h=32):
    m = torch.ones(b, h)
    m[0, 20:] = 0.0
    m[1, 5:] = 0.0
    return m


def reference_off(pred, target, mask, crit):
    """改动前 QuantileLoss 的独立重建：全 H pinball 按有效元素归一后 Q 平均。"""
    qn = len(crit.quantiles)
    e = target.unsqueeze(-1) - pred
    levels = torch.tensor(crit.quantiles).view(1, 1, 1, qn)
    pb = torch.maximum(levels * e, (levels - 1.0) * e)
    w = (pred.new_ones(pred.shape[0], 1, pred.shape[2], 1) if mask is None
         else mask.to(pred.dtype)[:, None, :, None])
    per_q = (pb * w).sum(dim=(0, 1, 2)) / (w.sum().clamp_min(1e-8) * pred.shape[1])
    return per_q.mean(), per_q


def reference_on(pred, target, mask, context_last, crit):
    """分段保真口径的独立重建：段内 pinball + P0 长程剖面固定倍数保真。"""
    qn = len(crit.quantiles)
    f = pred.shape[1]
    e = target.unsqueeze(-1) - pred
    levels = torch.tensor(crit.quantiles).view(1, 1, 1, qn)
    pb = torch.maximum(levels * e, (levels - 1.0) * e)
    w = mask.to(pred.dtype)[:, None, :, None]
    per_q = (pb * w).sum(dim=(0, 1, 2)) / (w.sum().clamp_min(1e-8) * f)
    i50 = crit.quantiles.index(0.5)
    outer = [i for i in range(qn) if i != i50]
    ww = w[..., :16, 0]
    used = per_q[outer].mean() + 0.5 * (pb[..., :16, i50] * ww).sum() / (
        ww.sum().clamp_min(1e-8) * f)

    m = pred[..., i50]
    raw = dict(
        freq=frequency_l1(m[..., 16:32], target[..., 16:32], mask[:, 16:32])
        + psd_shape_l1(m[..., 16:32], target[..., 16:32]),
        fc=fc_mse(m[..., 16:32], target[..., 16:32], mask[:, 16:32]))
    hub, w3 = _temporal_difference_elements(m, target, mask, context_last, crit.huber_delta)
    raw['delta'] = (hub[..., 16:32] * w3[..., 16:32]).sum() / (
        w3[..., 16:32].sum().clamp_min(1e-8) * f)
    raw['corr'] = temporal_pcc_loss(m, target, mask)
    win, stride = crit.local_corr_window, crit.local_corr_stride
    raw['local_corr'] = torch.stack([
        temporal_pcc_loss(m[..., s:s + win], target[..., s:s + win], mask[:, s:s + win])
        for s in range(0, 33 - win, stride)]).mean()

    def corr_valid(y, mk):
        wv = mk.float()[:, None, :]
        count = wv.sum(-1).clamp_min(1)
        centered = (y.float() - (y.float() * wv).sum(-1, keepdim=True) / count[..., None]) * wv
        return bool(((wv.sum(-1) >= 3) & (centered.square().sum(-1) / count > 1e-8)).any())

    valid = bool((mask > 0).any())
    complete = bool((mask > 0).all(dim=1).any())
    active = {'freq': complete, 'fc': complete, 'delta': valid,
              'corr': corr_valid(target, mask),
              'local_corr': any(corr_valid(target[..., s:s + win], mask[:, s:s + win])
                                for s in range(0, 33 - win, stride))}
    mult = {'freq': 10.0, 'fc': 5.0, 'delta': 1.0 / 3.0, 'corr': 1.0, 'local_corr': 1.0}
    fid = pred.sum() * 0.0
    for name in FID_KEYS:
        if active[name]:
            fid = fid + crit.fidelity_weights[name] * mult[name] * raw[name]
    return used + fid, used, raw, fid


def test_off_bit_exact_against_reference():
    for mask in (torch.ones(3, 32), partial_mask(), None):
        p, t, _, a = batch()
        crit = QuantileLoss(segmented_fidelity=False)
        got, stats = crit(p, t, mask, a)
        expected, per_q = reference_off(p, t, mask, crit)
        assert torch.equal(got, expected)
        assert torch.equal(stats['loss_pinball'], expected.detach())
        for i, q in enumerate(crit.quantiles):
            assert torch.equal(stats[f'loss_pinball_q{int(round(q * 100))}'], per_q[i].detach())


def test_off_bit_exact_ignores_fidelity_coefficients():
    p, t, m, a = batch()
    base = QuantileLoss()
    gated_off = QuantileLoss(segmented_fidelity=False, lambda_freq=9.0, huber_delta=3.0)
    assert torch.equal(base(p, t, m, a)[0], gated_off(p, t, m, a)[0])
    assert set(base(p, t, m, a)[1]) == set(gated_off(p, t, m, a)[1])


def test_off_allows_non_h32():
    p, t, m, a = batch(h=8)
    loss, _ = QuantileLoss()(p, t, m, a)
    assert torch.isfinite(loss)


def test_on_bit_exact_against_reference():
    for mask in (torch.ones(3, 32), partial_mask()):
        for context_last in (None, torch.randn(3, 4)):
            p, t, _, _ = batch()
            crit = QuantileLoss(segmented_fidelity=True)
            got, stats = crit(p, t, mask, context_last)
            expected, used, raw, fid = reference_on(p, t, mask, context_last, crit)
            assert torch.equal(got, expected)
            assert torch.equal(stats['loss_pinball_used'], used.detach())
            assert torch.equal(stats['loss_fid'], fid.detach())
            for key in FID_KEYS:
                assert torch.equal(stats[f'loss_fid_{key}'], raw[key].detach())


def test_on_mask_none_equals_explicit_ones():
    p, t, _, a = batch()
    crit = QuantileLoss(segmented_fidelity=True)
    assert torch.equal(crit(p, t, None, a)[0], crit(p, t, torch.ones(3, 32), a)[0])


def test_on_keeps_full_horizon_pinball_diagnostics():
    p, t, m, a = batch()
    m = partial_mask()
    off_stats = QuantileLoss()(p, t, m, a)[1]
    on_stats = QuantileLoss(segmented_fidelity=True)(p, t, m, a)[1]
    for key in ('loss_pinball', 'loss_pinball_q10', 'loss_pinball_q50', 'loss_pinball_q90'):
        assert torch.equal(on_stats[key], off_stats[key])
    assert not torch.equal(on_stats['loss_total'], off_stats['loss_total'])


def test_zero_fidelity_removes_long_horizon_median_gradient():
    """长程 q50 pinball 已移除：系数全 0 时 median 的 H17–32 梯度精确为 0。"""
    p, t, m, a = batch()
    crit = QuantileLoss(segmented_fidelity=True, **ZERO_FID)
    crit(p, t, m, a)[0].backward()
    g = p.grad
    assert torch.equal(g[..., 16:32, 1], torch.zeros_like(g[..., 16:32, 1]))
    assert g[..., :16, 1].abs().sum() > 0          # 短程 q50 保持
    assert g[..., 16:32, 0].abs().sum() > 0        # 端点长程保持
    assert g[..., 16:32, 2].abs().sum() > 0


def test_fidelity_terms_supervise_long_horizon_median():
    p, t, m, a = batch()
    QuantileLoss(segmented_fidelity=True)(p, t, m, a)[0].backward()
    assert p.grad[..., 16:32, 1].abs().sum() > 0


def test_each_fidelity_term_contributes():
    p, t, m, a = batch()
    base = QuantileLoss(segmented_fidelity=True, **ZERO_FID)(p, t, m, a)[0]
    for key in FID_KEYS:
        crit = QuantileLoss(segmented_fidelity=True, **{**ZERO_FID, f'lambda_{key}': 0.5})
        loss, stats = crit(p, t, m, a)
        assert loss > base
        assert stats[f'loss_fid_{key}'] > 0


def test_default_coefficients_match_p0_config():
    crit = QuantileLoss(segmented_fidelity=True)
    assert crit.fidelity_weights == {k: LOSS_CFG[f'lambda_{k}'] for k in FID_KEYS}
    assert crit.huber_delta == LOSS_CFG['huber_delta']
    assert crit.local_corr_window == LOSS_CFG['local_corr_window']
    assert crit.local_corr_stride == LOSS_CFG['local_corr_stride']


def test_no_learnable_parameters_in_both_modes():
    for flag in (False, True):
        crit = QuantileLoss(segmented_fidelity=flag)
        assert crit.state_dict() == {}
        assert crit.get_loss_weights() == {}
        assert list(crit.parameters()) == []


def test_zero_mask_loss_is_exactly_zero_and_finite():
    p, t, _, a = batch()
    for flag in (False, True):
        loss, stats = QuantileLoss(segmented_fidelity=flag)(p, t, torch.zeros(3, 32), a)
        assert torch.isfinite(loss) and float(loss) == 0.0
        assert torch.isfinite(stats['loss_total'])


def test_incomplete_samples_drop_freq_and_fc():
    p, t, _, a = batch()
    m = partial_mask()          # 两个样本均不足 H32，第三样本完整
    m[2, 30:] = 0.0             # 全部样本不完整 → complete 门控关闭
    full = QuantileLoss(segmented_fidelity=True)
    dropped = QuantileLoss(segmented_fidelity=True, lambda_freq=0.0, lambda_fc=0.0)
    assert torch.equal(full(p, t, m, a)[0], dropped(p, t, m, a)[0])


def test_h_not_32_raises_when_gated():
    p, t, m, a = batch(h=16)
    with pytest.raises(ValueError, match='H32'):
        QuantileLoss(segmented_fidelity=True)(p, t, m, a)


def test_median_index_found_by_value_not_position():
    p, t, m, a = batch()
    permuted = p.detach()[..., [1, 0, 2]].clone().requires_grad_(True)
    crit = QuantileLoss(quantiles=(0.5, 0.1, 0.9), segmented_fidelity=True, **ZERO_FID)
    crit(permuted, t, m, a)[0].backward()
    assert torch.equal(permuted.grad[..., 16:32, 0],
                       torch.zeros_like(permuted.grad[..., 16:32, 0]))
    assert permuted.grad[..., 16:32, 1].abs().sum() > 0


def test_long_segment_delta_anchors_to_h16_not_context():
    """H17 的差分锚在预测 H16，故 context_last（只影响 H1）不改变长程段。"""
    p, t, m, _ = batch()
    crit = QuantileLoss(segmented_fidelity=True)
    a_none = crit(p, t, m, None)[1]['loss_fid_delta']
    a_given = crit(p, t, m, torch.randn(3, 4))[1]['loss_fid_delta']
    assert torch.equal(a_none, a_given)
    # 若误把长程段当作独立窗口（H17 前补零）则值不同，用以证明全 H 计算后切段。
    naive = temporal_difference_huber(p.detach()[..., 16:32, 1], t[..., 16:32],
                                      m[:, 16:32], None, crit.huber_delta)
    assert not torch.equal(a_none, naive)


@pytest.mark.parametrize('kwargs', [
    {'lambda_freq': -0.1}, {'lambda_fc': float('nan')}, {'lambda_corr': float('inf')},
    {'huber_delta': 0.0}, {'local_corr_window': 2}, {'local_corr_stride': 0},
    {'local_corr_stride': 17},
])
def test_invalid_coefficients_raise(kwargs):
    with pytest.raises(ValueError):
        QuantileLoss(segmented_fidelity=True, **kwargs)


def prob_model(use_revin=True, **kw):
    return NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                        num_layers=1, num_heads=2, cpm_horizon=32, dropout=0.0,
                        use_revin=use_revin, probabilistic=True, **kw).eval()


def test_aux_unsorted_is_pre_sort_denorm_output():
    model = prob_model()
    with torch.no_grad():
        pred, aux = model(torch.randn(2, 4, 1, 64))
    unsorted = aux['quantiles_unsorted']
    assert unsorted.shape == (2, 4, 32, len(QUANTILES))
    assert torch.equal(pred, unsorted.sort(dim=-1).values)
    assert torch.isfinite(unsorted).all()


def test_aux_unsorted_equals_prediction_without_revin():
    model = prob_model(use_revin=False)
    with torch.no_grad():
        pred, aux = model(torch.randn(2, 4, 1, 64))
    assert torch.equal(pred, aux['quantiles_unsorted'])


def test_aux_key_absent_for_point_model():
    model = NeuroTwinTFM(features=4, context_max=64, patch_len=8, dim=16,
                         num_layers=1, num_heads=2, cpm_horizon=32, dropout=0.0).eval()
    with torch.no_grad():
        pred, aux = model(torch.randn(2, 4, 1, 64))
    assert pred.ndim == 3 and 'quantiles_unsorted' not in aux


def test_aux_addition_keeps_keyset_and_forward_bit_identical():
    torch.manual_seed(0); a = prob_model()
    torch.manual_seed(0); b = prob_model()
    assert set(a.state_dict()) == set(b.state_dict())
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(2, 4, 1, 64)
    with torch.no_grad():
        pa, auxa = a(x); pb, auxb = b(x)
    assert torch.equal(pa, pb)
    assert torch.equal(auxa['quantiles_unsorted'], auxb['quantiles_unsorted'])


def test_aux_unsorted_available_in_all_mixing_modes():
    for kw in ({}, {'probabilistic_oscillation': True}, {'long_phase_primary': True}):
        with torch.no_grad():
            pred, aux = prob_model(**kw)(torch.randn(2, 4, 1, 64))
        assert torch.equal(pred, aux['quantiles_unsorted'].sort(dim=-1).values)


def test_fidelity_cli_default_none_and_coefficients_from_config():
    assert parse_args([]).probabilistic_fidelity is None
    on = parse_args(['--probabilistic_fidelity', 'True'])
    assert on.probabilistic_fidelity is True
    for key in FID_KEYS:
        assert getattr(on, f'lambda_{key}') == LOSS_CFG[f'lambda_{key}']
    assert on.huber_delta == LOSS_CFG['huber_delta']


def test_fidelity_resume_compatible_with_legacy_state():
    saved = {'seed': 2024, 'train_epochs': 150, 'probabilistic': True}
    current = {**saved, 'probabilistic_fidelity': None}
    assert _resume_argument_mismatches(saved, current) == {}
    current['probabilistic_fidelity'] = True
    assert 'probabilistic_fidelity' in _resume_argument_mismatches(saved, current)
    current['lambda_freq'] = LOSS_CFG['lambda_freq'] * 2
    assert 'lambda_freq' in _resume_argument_mismatches(saved, current)


@pytest.mark.parametrize('extra', [
    [],
    ['--probabilistic_oscillation', 'True'],
    ['--long_phase_primary', 'True'],
])
def test_fidelity_cli_rejects_invalid_combinations(extra):
    args = parse_args(['--probabilistic_fidelity', 'True'] + extra)
    with pytest.raises(ValueError, match='probabilistic_fidelity'):
        main_mod.main(args)


def test_quantile_permutation_recovers_known_order():
    # 构造已知置换：head 通道顺序为 (q90, q10, q50) → 排序置换 [1,2,0]，中位数通道 2。
    base = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4, 1)
    unsorted = np.concatenate([base + 20, base, base + 10], axis=-1)
    got = quantile_permutation(unsorted)
    assert got['modal_permutation'] == [1, 2, 0]
    assert got['median_channel'] == 2
    assert got['escape'] == 0.0
    assert got['n_elements'] == 2 * 3 * 4


def test_quantile_permutation_escape_fraction():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 5, 6, 3)).astype(np.float32)
    a = np.sort(a, axis=-1)                     # 全部元素已是 head 顺序 (q10,q50,q90)
    a[0, 0, 0] = a[0, 0, 0][[2, 0, 1]]          # 单个元素置换 → 逸出 1/120
    got = quantile_permutation(a)
    assert got['modal_permutation'] == [0, 1, 2]
    assert got['median_channel'] == 1
    assert got['escape'] == pytest.approx(1 / 120)


def test_quantile_permutation_rejects_wrong_shape():
    with pytest.raises(ValueError, match='quantile_permutation'):
        quantile_permutation(np.zeros((2, 3, 4)))


def test_permutation_counts_accumulate_across_batches():
    """诊断脚本按批累加计数，结果须与一次性整表计算一致。"""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(6, 4, 5, 3)).astype(np.float32)
    whole = quantile_permutation(a)
    counts = np.zeros(3 ** 3, dtype=np.int64)
    for chunk in np.split(a, 3):
        counts += permutation_counts(chunk)
    assert counts.sum() == whole['n_elements']
    assert summarize_permutation_counts(counts, 3) == whole


def test_decode_permutation_roundtrip():
    for code, expected in [(5, [0, 1, 2]), (7, [0, 2, 1]), (11, [1, 0, 2]),
                           (15, [1, 2, 0]), (19, [2, 0, 1]), (21, [2, 1, 0])]:
        assert decode_permutation(code, 3) == expected