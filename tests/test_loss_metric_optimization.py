"""损失/阶段指标优化的旧实现对照与同步边界回归。"""
import pytest
import torch

import train.forecast_metrics as forecast_metrics
import train.losses as losses
from train.losses import (ForecastFidelityLoss, QuantileLoss, SEGMENT_BOUNDS,
                          SEGMENT_PROFILES, _temporal_difference_elements,
                          masked_l1, psd_shape_l1, temporal_difference_huber)


def _old_correlation_matrix(series, eps=1e-6):
    x = series.float()
    centered = x - x.mean(dim=-1, keepdim=True)
    std = (centered.square().mean(dim=-1) + eps).sqrt()
    cov = torch.bmm(centered, centered.transpose(1, 2)) / x.shape[-1]
    return cov / (std.unsqueeze(-1) * std.unsqueeze(-2) + eps)


def _old_fc_mse_per_sample(pred, target, eps=1e-6):
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p, t = _old_correlation_matrix(pred), _old_correlation_matrix(target)
        f = pred.shape[1]
        off_diag = 1.0 - torch.eye(f, device=p.device, dtype=p.dtype)
        return ((p - t) ** 2 * off_diag).sum(dim=(1, 2)) / max(f * (f - 1), 1)


def _old_fc_pattern_pcc(pred, target, eps=1e-8):
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p, t = _old_correlation_matrix(pred), _old_correlation_matrix(target)
        f = pred.shape[1]
        iu = torch.triu_indices(f, f, offset=1, device=p.device)
        a, b = p[:, iu[0], iu[1]], t[:, iu[0], iu[1]]
        a, b = a - a.mean(dim=1, keepdim=True), b - b.mean(dim=1, keepdim=True)
        denom = ((a.square().sum(dim=1) + eps).sqrt()
                 * (b.square().sum(dim=1) + eps).sqrt())
        return (a * b).sum(dim=1) / denom


def _old_frequency_l1_per_sample(pred, target):
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = torch.fft.rfft(pred.float(), dim=-1, norm='ortho').abs()
        t = torch.fft.rfft(target.float(), dim=-1, norm='ortho').abs()
        return (p - t).abs().mean(dim=(1, 2))


def _old_complete(mask, horizon):
    return (mask[:, :horizon] > 0).all(dim=1)


def _old_fc_mse(pred, target, mask=None, eps=1e-6):
    valid = (torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
             if mask is None else _old_complete(mask, pred.shape[-1]))
    if not bool(valid.any()):
        return pred.new_zeros(())
    return _old_fc_mse_per_sample(pred[valid], target[valid], eps).mean()


def _old_frequency_l1(pred, target, mask=None):
    valid = (torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
             if mask is None else _old_complete(mask, pred.shape[-1]))
    if not bool(valid.any()):
        return pred.new_zeros(())
    return _old_frequency_l1_per_sample(pred[valid], target[valid]).mean()


def _old_temporal_pcc_loss(pred, target, mask=None, eps=1e-8):
    b, _, h = pred.shape
    p, t = pred.float(), target.float()
    w = p.new_ones(b, 1, h) if mask is None else mask.to(p)[:, None, :]
    n = w.sum(-1)
    count = n.clamp_min(1.0)
    p_mean, t_mean = (p * w).sum(-1) / count, (t * w).sum(-1) / count
    pc, tc = (p - p_mean[..., None]) * w, (t - t_mean[..., None]) * w
    p_ss, t_ss = pc.square().sum(-1), tc.square().sum(-1)
    valid = (n >= 3) & (t_ss / count > eps)
    denom = (p_ss + eps).sqrt() * (t_ss + eps).sqrt() + eps
    corr = ((pc * tc).sum(-1) / denom).clamp(-1.0, 1.0)
    return ((1.0 - corr) * valid).sum() / valid.sum().clamp_min(1)


def _old_corr_valid(y, m):
    w = m.float()[:, None, :]
    count = w.sum(-1).clamp_min(1)
    centered = (y.float() - (y.float() * w).sum(-1, keepdim=True) / count[..., None]) * w
    return bool(((w.sum(-1) >= 3) & (centered.square().sum(-1) / count > 1e-8)).any())


def _old_fidelity_forward(c, pred, target, mask, context_last):
    h = pred.shape[-1]
    if c.segmented:
        seg_w = torch.cat([
            torch.full((b - a,), mult, device=pred.device, dtype=pred.dtype)
            for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['rec'])])
        raw = dict(
            rec=masked_l1(pred, target, mask, horizon_weights=seg_w),
            fc=torch.stack([
                mult * _old_fc_mse(pred[..., a:b], target[..., a:b], mask[:, a:b])
                for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['fc'])]).sum(),
            freq=torch.stack([
                mult * (_old_frequency_l1(pred[..., a:b], target[..., a:b], mask[:, a:b])
                        + (psd_shape_l1(pred[..., a:b], target[..., a:b])
                           if a == SEGMENT_BOUNDS[-1][0] else 0.0))
                for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['freq'])]).sum())
    else:
        weights = None
        if (c.horizon_weight_start, c.horizon_weight_end) != (1., 1.):
            weights = torch.linspace(c.horizon_weight_start, c.horizon_weight_end,
                                     h, device=pred.device, dtype=pred.dtype)
        raw = dict(rec=masked_l1(pred, target, mask, horizon_weights=weights),
                   fc=_old_fc_mse(pred, target, mask),
                   freq=_old_frequency_l1(pred, target, mask))
    valid = bool((mask > 0).any())
    complete = bool(_old_complete(mask, h).any())
    total = pred.sum() * 0.0
    if c.segmented:
        hub, w3 = _temporal_difference_elements(
            pred.float(), target.float(), mask, context_last.float(), c.huber_delta)
        f = pred.shape[1]
        raw['delta'] = torch.stack([
            mult * (hub[..., a:b] * w3[..., a:b]).sum()
            / (w3[..., a:b].sum().clamp_min(1e-8) * f)
            for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['delta'])]).sum()
    else:
        raw['delta'] = temporal_difference_huber(
            pred.float(), target.float(), mask, context_last.float(), c.huber_delta)
    raw['corr'] = _old_temporal_pcc_loss(pred, target, mask)
    win = c.local_corr_window
    starts = range(0, 33 - win, c.local_corr_stride)
    raw['local_corr'] = torch.stack([
        _old_temporal_pcc_loss(pred[..., s:s + win], target[..., s:s + win],
                               mask[:, s:s + win]) for s in starts]).mean()
    active = {'rec': valid, 'fc': complete, 'freq': complete, 'delta': valid,
              'corr': _old_corr_valid(target, mask),
              'local_corr': any(_old_corr_valid(target[..., s:s + win], mask[:, s:s + win])
                                for s in starts)}
    for name, value in raw.items():
        if active[name]:
            s = c.log_variances[name]
            total = total + .5 * (torch.exp(-s) * value + s)
    return total, raw


def _old_quantile_forward(c, pred, target, mask, context_last):
    pred, target = pred.float(), target.float()
    qn = len(c.quantiles)
    e = target.unsqueeze(-1) - pred
    levels = torch.tensor(c.quantiles, device=pred.device).view(1, 1, 1, qn)
    pinball = torch.maximum(levels * e, (levels - 1.0) * e)
    w = (pred.new_ones(pred.shape[0], 1, pred.shape[2], 1) if mask is None
         else mask.to(pred.dtype)[:, None, :, None])
    denom = w.sum().clamp_min(1e-8) * pred.shape[1]
    per_q = (pinball * w).sum(dim=(0, 1, 2)) / denom
    total = per_q.mean()
    stats = {f'loss_pinball_q{int(round(q * 100))}': per_q[i].detach()
             for i, q in enumerate(c.quantiles)}
    stats['loss_pinball'] = total.detach()
    if c.segmented_fidelity:
        if mask is None:
            mask = pred.new_ones(pred.shape[0], pred.shape[2])
        if context_last is not None:
            context_last = context_last.float()
        i50 = c.quantiles.index(0.5)
        outer = [i for i in range(qn) if i != i50]
        f = pred.shape[1]

        def seg_pb(idx, a, b):
            ww = w[..., a:b, 0]
            return (pinball[..., a:b, idx] * ww).sum() / (ww.sum().clamp_min(1e-8) * f)

        used = per_q[outer].mean() + 0.5 * seg_pb(i50, 0, 16)
        m = pred[..., i50]
        a, b = SEGMENT_BOUNDS[-1]
        raw = dict(
            freq=_old_frequency_l1(m[..., a:b], target[..., a:b], mask[:, a:b])
            + psd_shape_l1(m[..., a:b], target[..., a:b]),
            fc=_old_fc_mse(m[..., a:b], target[..., a:b], mask[:, a:b]))
        hub, w3 = _temporal_difference_elements(m, target, mask, context_last, c.huber_delta)
        raw['delta'] = (hub[..., a:b] * w3[..., a:b]).sum() / (
            w3[..., a:b].sum().clamp_min(1e-8) * f)
        raw['corr'] = _old_temporal_pcc_loss(m, target, mask)
        win, stride = c.local_corr_window, c.local_corr_stride
        starts = range(0, 33 - win, stride)
        raw['local_corr'] = torch.stack([
            _old_temporal_pcc_loss(m[..., s:s + win], target[..., s:s + win],
                                   mask[:, s:s + win]) for s in starts]).mean()
        valid = bool((mask > 0).any())
        complete = bool(_old_complete(mask, 32).any())
        active = {'freq': complete, 'fc': complete, 'delta': valid,
                  'corr': _old_corr_valid(target, mask),
                  'local_corr': any(_old_corr_valid(target[..., s:s + win], mask[:, s:s + win])
                                    for s in starts)}
        mult = {'freq': SEGMENT_PROFILES['freq'][-1], 'fc': SEGMENT_PROFILES['fc'][-1],
                'delta': SEGMENT_PROFILES['delta'][-1], 'corr': 1.0, 'local_corr': 1.0}
        fid = pred.sum() * 0.0
        for name, value in raw.items():
            if active[name]:
                fid = fid + c.fidelity_weights[name] * mult[name] * value
        total = used + fid
        stats['loss_pinball_used'] = used.detach()
        stats.update({f'loss_fid_{k}': v.detach() for k, v in raw.items()})
        stats['loss_fid'] = fid.detach()
    stats['loss_total'] = total.detach()
    return total, stats


def _old_h32_stage_metrics(pred, target, mask, anchor, direction_deadzone=0.05,
                           *, include_local=False):
    complete = (mask > 0).all(-1)
    pred, target, anchor = pred.float(), target.float(), anchor.float()
    names = ('mae', 'rmse', 'temporal_pcc', 'std_ratio', 'delta_mae', 'delta_pcc',
             'direction_accuracy', 'acf1_error', 'psd_shape_pcc', 'log_psd_mae',
             'fc_mse', 'fc_pcc', 'freq_l1')
    metrics = {name: [] for name in names}
    delta_p = torch.diff(torch.cat((anchor.unsqueeze(-1), pred), -1), dim=-1)
    delta_t = torch.diff(torch.cat((anchor.unsqueeze(-1), target), -1), dim=-1)

    def pcc(a, b):
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        return (a * b).sum(-1) / (a.square().sum(-1) * b.square().sum(-1)).sqrt().clamp_min(1e-8)

    stages = forecast_metrics.STAGES + (((16, 24), (24, 32)) if include_local else ())
    for start, end in stages:
        p, t = pred[..., start:end], target[..., start:end]
        err = p - t
        values = {'mae': err.abs().mean((1, 2)), 'rmse': err.square().mean((1, 2)).sqrt()}
        dp, dt = delta_p[..., start:end], delta_t[..., start:end]
        values['delta_mae'] = (dp - dt).abs().mean((1, 2))
        meaningful = dt.abs() > direction_deadzone
        direction = (dp.sign() == dt.sign()).to(p.dtype)
        values['direction_accuracy'] = (
            (direction * meaningful).sum((1, 2)) / meaningful.sum((1, 2)).clamp_min(1))
        values['direction_accuracy'] = values['direction_accuracy'].masked_fill(
            ~meaningful.flatten(1).any(-1), float('nan'))
        if end - start > 1:
            values['fc_mse'] = _old_fc_mse_per_sample(p, t)
            values['fc_pcc'] = _old_fc_pattern_pcc(p, t)
            values['freq_l1'] = _old_frequency_l1_per_sample(p, t)
            varying = t.std(-1, correction=0) > 1e-8

            def roi_mean(value):
                return value.masked_fill(~varying, float('nan')).nanmean(-1)

            values['temporal_pcc'] = roi_mean(pcc(p, t))
            values['std_ratio'] = roi_mean(
                p.std(-1, correction=0) / t.std(-1, correction=0).clamp_min(1e-8))
            values['delta_pcc'] = pcc(dp, dt).masked_fill(
                dt.std(-1, correction=0) <= 1e-8, float('nan')).nanmean(-1)
            pc, tc = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
            acp = (pc[..., 1:] * pc[..., :-1]).sum(-1) / pc.square().sum(-1).clamp_min(1e-8)
            act = (tc[..., 1:] * tc[..., :-1]).sum(-1) / tc.square().sum(-1).clamp_min(1e-8)
            values['acf1_error'] = roi_mean((acp - act).abs())
            pp = torch.fft.rfft(pc, dim=-1, norm='ortho').abs().square()[..., 1:]
            tp = torch.fft.rfft(tc, dim=-1, norm='ortho').abs().square()[..., 1:]
            values['psd_shape_pcc'] = roi_mean(pcc(pp, tp))
            values['log_psd_mae'] = roi_mean(
                (pp.clamp_min(1e-8).log() - tp.clamp_min(1e-8).log()).abs().mean(-1))
        for key in metrics:
            val = values.get(key, pred.new_full((pred.shape[0],), float('nan')))
            metrics[key].append(val.masked_fill(~complete, float('nan')))
    return {key: torch.stack(values, -1) for key, values in metrics.items()}


def _mask(name, batch=4, horizon=32, device='cpu'):
    m = torch.ones(batch, horizon, device=device)
    if name == 'empty':
        m.zero_()
    elif name == 'partial':
        m[1, 20:] = 0
        m[2, ::2] = 0
        m[3] = 0
    elif name == 'horizon':
        m.zero_()
        m[0, :3] = 1
        m[1, :8] = 1
        m[2, ::3] = 1
    return m


def _batch(dtype=torch.float32, device='cpu', batch=4, features=5, horizon=32,
           quantiles=3, seed=2024):
    torch.manual_seed(seed)
    pred = torch.randn(batch, features, horizon, quantiles, dtype=dtype, device=device)
    target = torch.randn(batch, features, horizon, dtype=dtype, device=device)
    anchor = torch.randn(batch, features, dtype=dtype, device=device)
    target[0, 0] = 0.0
    target[1, 1] = 2.0
    return pred, target, anchor


def _fidelity(segmented=False):
    return ForecastFidelityLoss(lambda_rec=1.0, lambda_fc=0.02, lambda_freq=0.02,
                                lambda_delta=0.3, lambda_corr=0.2,
                                lambda_local_corr=0.03, horizon_weight_end=1.5,
                                segmented=segmented)


def _tolerance(dtype):
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    if dtype == torch.float64:
        return 2e-5, 2e-6
    return 2e-5, 2e-6


def _assert_close(got, expected):
    rtol, atol = _tolerance(got.dtype if got.is_floating_point() else expected.dtype)
    torch.testing.assert_close(got, expected, rtol=rtol, atol=atol,
                               check_dtype=False, equal_nan=True)


def _assert_gradients(got, expected, inputs):
    if not got.requires_grad or not expected.requires_grad:
        return
    got_grads = torch.autograd.grad(got, inputs, allow_unused=True, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, inputs, allow_unused=True, retain_graph=True)
    for actual, reference in zip(got_grads, expected_grads):
        if actual is None and reference is None:
            continue
        if actual is None:
            actual = torch.zeros_like(reference)
        if reference is None:
            reference = torch.zeros_like(actual)
        _assert_close(actual, reference)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('mask_name', ['none', 'full', 'partial', 'empty', 'horizon'])
@pytest.mark.parametrize('kind', ['fc', 'freq'])
def test_masked_fc_frequency_matches_old(dtype, mask_name, kind):
    pred, target, _ = _batch(dtype=dtype)
    pred = pred[..., 0].requires_grad_()
    mask = None if mask_name == 'none' else _mask(mask_name)
    fn, old_fn = ((losses.fc_mse, _old_fc_mse) if kind == 'fc'
                  else (losses.frequency_l1, _old_frequency_l1))
    got, expected = fn(pred, target, mask), old_fn(pred, target, mask)
    _assert_close(got, expected)
    if mask_name != 'empty':
        _assert_gradients(got, expected, (pred,))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('kind', ['fc', 'freq'])
def test_incomplete_nan_samples_are_excluded_like_old(dtype, kind):
    pred, target, _ = _batch(dtype=dtype)
    pred = pred[..., 0].requires_grad_()
    mask = _mask('partial')
    invalid = ~_old_complete(mask, pred.shape[-1])
    pred = pred.masked_fill(invalid[:, None, None], float('nan')).detach().requires_grad_()
    target = target.masked_fill(invalid[:, None, None], float('nan'))
    fn, old_fn = ((losses.fc_mse, _old_fc_mse) if kind == 'fc'
                  else (losses.frequency_l1, _old_frequency_l1))
    got, expected = fn(pred, target, mask), old_fn(pred, target, mask)
    _assert_close(got, expected)
    _assert_gradients(got, expected, (pred,))
    got.backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad[invalid], torch.zeros_like(pred.grad[invalid]))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('kind', ['fc', 'freq'])
def test_empty_mask_excludes_nan_and_keeps_zero_gradient(dtype, kind):
    pred, target, _ = _batch(dtype=dtype)
    pred = pred[..., 0].detach().fill_(float('nan')).requires_grad_()
    target = target.detach().fill_(float('nan'))
    fn = losses.fc_mse if kind == 'fc' else losses.frequency_l1
    loss = fn(pred, target, _mask('empty'))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad, torch.zeros_like(pred.grad))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('kind', ['fc', 'freq'])
def test_empty_masked_loss_has_connected_finite_zero_gradient(dtype, kind):
    pred, target, _ = _batch(dtype=dtype)
    pred = pred[..., 0].requires_grad_()
    fn = losses.fc_mse if kind == 'fc' else losses.frequency_l1
    loss = fn(pred, target, _mask('empty'))
    assert loss.item() == 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad, torch.zeros_like(pred.grad))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('segmented', [False, True])
@pytest.mark.parametrize('mask_name', ['full', 'partial', 'empty', 'horizon'])
def test_fidelity_matches_old(dtype, segmented, mask_name):
    pred, target, anchor = _batch(dtype=dtype)
    pred = pred[..., 0].requires_grad_()
    mask = _mask(mask_name)
    criterion = _fidelity(segmented)
    got, stats = criterion(pred, target, mask, anchor)
    expected, raw = _old_fidelity_forward(criterion, pred, target, mask, anchor)
    _assert_close(got, expected)
    for key, value in raw.items():
        _assert_close(stats['loss_' + key], value.detach())
    _assert_close(stats['loss_total'], got.detach())
    inputs = (pred, *criterion.log_variances.values())
    _assert_gradients(got, expected, inputs)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('segmented', [False, True])
@pytest.mark.parametrize('mask_name', ['full', 'partial', 'empty', 'horizon'])
def test_quantile_matches_old(dtype, segmented, mask_name):
    pred, target, anchor = _batch(dtype=dtype)
    pred.requires_grad_()
    mask = _mask(mask_name)
    criterion = QuantileLoss(segmented_fidelity=segmented)
    got, stats = criterion(pred, target, mask, anchor)
    expected, old_stats = _old_quantile_forward(criterion, pred, target, mask, anchor)
    _assert_close(got, expected)
    assert stats.keys() == old_stats.keys()
    for key in stats:
        _assert_close(stats[key], old_stats[key])
    _assert_gradients(got, expected, (pred,))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('include_local', [False, True])
@pytest.mark.parametrize('mask_name', ['full', 'partial', 'empty'])
def test_h32_stage_metrics_matches_old(device, dtype, include_local, mask_name):
    pred, target, anchor = _batch(dtype=dtype, device=device)
    pred = pred[..., 0]
    mask = _mask(mask_name, device=device)
    got = forecast_metrics.h32_stage_metrics(pred, target, mask, anchor,
                                             include_local=include_local)
    expected = _old_h32_stage_metrics(pred, target, mask, anchor,
                                      include_local=include_local)
    assert got.keys() == expected.keys()
    stages = len(forecast_metrics.STAGES) + (2 if include_local else 0)
    for key in got:
        assert got[key].shape == (pred.shape[0], stages)
        _assert_close(got[key], expected[key])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('kind', ['fc', 'freq', 'fidelity', 'quantile'])
def test_bf16_autocast_matches_old(device, kind):
    pred, target, anchor = _batch(device=device)
    mask = _mask('horizon', device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        if kind in ('fc', 'freq'):
            pred = pred[..., 0].requires_grad_()
            fn, old_fn = ((losses.fc_mse, _old_fc_mse) if kind == 'fc'
                          else (losses.frequency_l1, _old_frequency_l1))
            got, expected = fn(pred, target, mask), old_fn(pred, target, mask)
        elif kind == 'fidelity':
            pred = pred[..., 0].requires_grad_()
            criterion = _fidelity(segmented=True)
            got, _ = criterion(pred, target, mask, anchor)
            expected, _ = _old_fidelity_forward(criterion, pred, target, mask, anchor)
        else:
            pred.requires_grad_()
            criterion = QuantileLoss(segmented_fidelity=True)
            got, _ = criterion(pred, target, mask, anchor)
            expected, _ = _old_quantile_forward(criterion, pred, target, mask, anchor)
    _assert_close(got, expected)
    _assert_gradients(got, expected, (pred,))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('mask_name', ['empty', 'partial'])
@pytest.mark.parametrize('kind', ['fc', 'freq', 'fidelity', 'quantile'])
def test_forward_uses_no_host_reads_or_boolean_indexing(monkeypatch, device, mask_name, kind):
    pred, target, anchor = _batch(device=device)
    mask = _mask(mask_name, device=device)
    if kind in ('fc', 'freq', 'fidelity'):
        pred = pred[..., 0].requires_grad_()
    else:
        pred.requires_grad_()
    criterion = _fidelity(segmented=True) if kind == 'fidelity' else QuantileLoss(
        segmented_fidelity=True)
    original_getitem = torch.Tensor.__getitem__

    def forbidden(*args, **kwargs):
        raise AssertionError('loss forward must not read a tensor on the host')

    def static_getitem(self, index):
        tensors = index if isinstance(index, tuple) else (index,)
        if any(isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in tensors):
            raise AssertionError('loss forward must not use boolean dynamic indexing')
        return original_getitem(self, index)

    with monkeypatch.context() as patcher:
        for name in ('__bool__', 'item', 'cpu', 'tolist', 'numpy', 'nonzero'):
            patcher.setattr(torch.Tensor, name, forbidden)
        patcher.setattr(torch.Tensor, '__getitem__', static_getitem)
        if kind == 'fc':
            result = losses.fc_mse(pred, target, mask)
        elif kind == 'freq':
            result = losses.frequency_l1(pred, target, mask)
        elif kind == 'fidelity':
            result = criterion(pred, target, mask, anchor)[0]
        else:
            result = criterion(pred, target, mask, anchor)[0]
        result.backward()
    assert torch.isfinite(result)
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


@pytest.mark.parametrize('kind', ['fc', 'freq', 'fidelity', 'quantile'])
def test_native_bf16_matches_old(kind):
    pred, target, anchor = _batch(dtype=torch.bfloat16)
    mask = _mask('horizon')
    if kind in ('fc', 'freq', 'fidelity'):
        pred = pred[..., 0].requires_grad_()
    else:
        pred.requires_grad_()
    if kind in ('fc', 'freq'):
        fn, old_fn = ((losses.fc_mse, _old_fc_mse) if kind == 'fc'
                      else (losses.frequency_l1, _old_frequency_l1))
        got, expected = fn(pred, target, mask), old_fn(pred, target, mask)
    elif kind == 'fidelity':
        criterion = _fidelity(segmented=True)
        got, _ = criterion(pred, target, mask, anchor)
        expected, _ = _old_fidelity_forward(criterion, pred, target, mask, anchor)
    else:
        criterion = QuantileLoss(segmented_fidelity=True)
        got, _ = criterion(pred, target, mask, anchor)
        expected, _ = _old_quantile_forward(criterion, pred, target, mask, anchor)
    _assert_close(got, expected)
    _assert_gradients(got, expected, (pred,))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('kind', ['fidelity', 'quantile'])
def test_empty_composite_loss_has_finite_zero_gradients(dtype, kind):
    pred, target, anchor = _batch(dtype=dtype)
    if kind == 'fidelity':
        pred = pred[..., 0].requires_grad_()
        criterion = _fidelity(segmented=True)
        parameters = tuple(criterion.log_variances.values())
    else:
        pred.requires_grad_()
        criterion = QuantileLoss(segmented_fidelity=True)
        parameters = ()
    loss = criterion(pred, target, _mask('empty'), anchor)[0]
    assert loss.item() == 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad, torch.zeros_like(pred.grad))
    for parameter in parameters:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_caches_track_device_dtype_without_persistent_state(device):
    device = torch.empty(0, device=device).device
    criterion = _fidelity(segmented=True)
    expected_keys = {f'log_variances.{name}' for name in criterion.log_variances}
    assert set(criterion.state_dict()) == expected_keys
    assert QuantileLoss().state_dict() == {}
    for dtype in (torch.float32, torch.float64, torch.bfloat16):
        weights = losses._segment_weight_vector('rec', device, dtype)
        assert weights is losses._segment_weight_vector('rec', device, dtype)
        assert weights.device == device and weights.dtype == dtype
        torch.testing.assert_close(weights, torch.cat([
            torch.full((b - a,), mult, device=device, dtype=dtype)
            for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['rec'])]))
        off_diag = losses._off_diagonal_mask(5, device, dtype)
        assert off_diag is losses._off_diagonal_mask(5, device, dtype)
        assert off_diag.device == device and off_diag.dtype == dtype
        indices = losses._upper_triangle_indices(5, device)
        assert indices is losses._upper_triangle_indices(5, device)
        assert indices.device == device and indices.dtype == torch.int64
        expected = torch.triu_indices(5, 5, offset=1, device=device)
        assert torch.equal(indices, expected)
    pred, target, anchor = _batch(device=device)
    criterion(pred[..., 0], target, _mask('partial', device=device), anchor)
    assert set(criterion.state_dict()) == expected_keys
    assert QuantileLoss().state_dict() == {}


def test_h32_builds_one_fc_batch_per_multi_point_stage(monkeypatch):
    pred, target, anchor = _batch()
    original = forecast_metrics.correlation_matrix
    calls = []

    def counted(series, *args, **kwargs):
        calls.append(series.shape)
        return original(series, *args, **kwargs)

    monkeypatch.setattr(forecast_metrics, 'correlation_matrix', counted)
    forecast_metrics.h32_stage_metrics(pred[..., 0], target, _mask('partial'), anchor,
                                       include_local=True)
    stages = forecast_metrics.STAGES + ((16, 24), (24, 32))
    expected = sum(end - start > 1 for start, end in stages)
    assert len(calls) == expected
    assert all(shape == (2 * pred.shape[0], pred.shape[1], end - start)
               for shape, (start, end) in zip(calls, ((s, e) for s, e in stages if e - s > 1)))


@pytest.mark.parametrize('kind', ['fidelity', 'quantile'])
def test_temporal_validity_is_reused_by_composite_gates(monkeypatch, kind):
    pred, target, anchor = _batch()
    mask = _mask('horizon')
    original = losses._temporal_pcc_loss_with_valid
    calls = []

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[1])
        return result

    monkeypatch.setattr(losses, '_temporal_pcc_loss_with_valid', counted)
    if kind == 'fidelity':
        criterion = _fidelity(segmented=True)
        criterion(pred[..., 0], target, mask, anchor)
    else:
        criterion = QuantileLoss(segmented_fidelity=True)
        criterion(pred, target, mask, anchor)
    # 全窗一次，16/8 局部窗口三次；门控直接使用返回的 valid，不重算目标方差。
    assert len(calls) == 4
