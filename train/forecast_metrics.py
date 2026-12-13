"""Fixed-anchor H32 trajectory diagnostics shared by validation and evaluation."""
import torch
from train.losses import correlation_matrix, frequency_l1_per_sample, _get_off_diag, _get_triu_indices


STAGES = ((0, 1), (0, 8), (8, 16), (16, 32), (0, 32))
STAGE_LABELS = tuple('H1' if end == 1 else f'H{start + 1}_{end}' for start, end in STAGES)
H32_STAGE_LABELS = STAGE_LABELS + ('H17_24', 'H25_32')


def _pcc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.square().sum(-1) * b.square().sum(-1)).sqrt().clamp_min(1e-8)


@torch.no_grad()
def h32_stage_metrics(pred: torch.Tensor, target: torch.Tensor,
                      mask: torch.Tensor, anchor: torch.Tensor,
                      direction_deadzone: float = 0.05, *, include_local: bool = False) -> dict:
    """Return [B, stages] metrics; use only anchors with all 32 real targets.

    Temporal metrics are computed per ROI then averaged. Undefined target
    variance is excluded; a constant prediction against varying truth has PCC 0.
    PSD diagnostics use all non-DC rFFT bins within each stage.
    """
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 32:
        raise ValueError('H32 metrics require matching [B,F,32] predictions and targets')
    if mask.shape != (pred.shape[0], 32) or anchor.shape != pred.shape[:2]:
        raise ValueError('H32 metrics require mask [B,32] and anchor [B,F]')
    complete = (mask > 0).all(-1)
    pred, target, anchor = pred.float(), target.float(), anchor.float()
    metrics = {name: [] for name in ('mae', 'rmse', 'temporal_pcc', 'std_ratio', 'delta_mae',
               'delta_pcc', 'direction_accuracy', 'acf1_error', 'psd_shape_pcc', 'log_psd_mae',
               'fc_mse', 'fc_pcc', 'freq_l1')}
    delta_p = torch.diff(torch.cat((anchor.unsqueeze(-1), pred), -1), dim=-1)
    delta_t = torch.diff(torch.cat((anchor.unsqueeze(-1), target), -1), dim=-1)
    f = pred.shape[1]
    off_diag = _get_off_diag(f, pred.device, pred.dtype)
    off_diag_denom = max(f * (f - 1), 1)
    iu = _get_triu_indices(f, pred.device)
    for start, end in STAGES + (((16, 24), (24, 32)) if include_local else ()):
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
            fc_p = correlation_matrix(p)
            fc_t = correlation_matrix(t)
            values['fc_mse'] = ((fc_p - fc_t).square() * off_diag).sum(dim=(1, 2)) / off_diag_denom
            a_u, b_u = fc_p[:, iu[0], iu[1]], fc_t[:, iu[0], iu[1]]
            a_u = a_u - a_u.mean(dim=1, keepdim=True)
            b_u = b_u - b_u.mean(dim=1, keepdim=True)
            values['fc_pcc'] = (a_u * b_u).sum(dim=1) / (
                (a_u.square().sum(dim=1) + 1e-8).sqrt() * (b_u.square().sum(dim=1) + 1e-8).sqrt())
            values['freq_l1'] = frequency_l1_per_sample(p, t)
            varying = t.std(-1, correction=0) > 1e-8
            def roi_mean(value):
                return value.masked_fill(~varying, float('nan')).nanmean(-1)
            values['temporal_pcc'] = roi_mean(_pcc(p, t))
            values['std_ratio'] = roi_mean(p.std(-1, correction=0) / t.std(-1, correction=0).clamp_min(1e-8))
            values['delta_pcc'] = _pcc(dp, dt).masked_fill(
                dt.std(-1, correction=0) <= 1e-8, float('nan')).nanmean(-1)
            # Biased lag-1 ACF on centered signals, with a shared T denominator.
            pc, tc = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
            acp = (pc[..., 1:] * pc[..., :-1]).sum(-1) / pc.square().sum(-1).clamp_min(1e-8)
            act = (tc[..., 1:] * tc[..., :-1]).sum(-1) / tc.square().sum(-1).clamp_min(1e-8)
            values['acf1_error'] = roi_mean((acp - act).abs())
            pp = torch.fft.rfft(pc, dim=-1, norm='ortho').abs().square()[..., 1:]
            tp = torch.fft.rfft(tc, dim=-1, norm='ortho').abs().square()[..., 1:]
            values['psd_shape_pcc'] = roi_mean(_pcc(pp, tp))
            values['log_psd_mae'] = roi_mean((pp.clamp_min(1e-8).log() - tp.clamp_min(1e-8).log()).abs().mean(-1))
        for key in metrics:
            val = values.get(key, pred.new_full((pred.shape[0],), float('nan')))
            metrics[key].append(val.masked_fill(~complete, float('nan')))
    return {key: torch.stack(values, -1) for key, values in metrics.items()}


@torch.no_grad()
def horizon_metrics(pred: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor, anchor: torch.Tensor,
                    direction_deadzone: float = 0.05) -> dict:
    """逐锚点、逐 horizon 指标 [B,H]；空间 PCC 沿 ROI 轴计算。"""
    p, t, anchor = pred.float(), target.float(), anchor.float()
    dp = torch.diff(torch.cat((anchor[..., None], p), -1), dim=-1)
    dt = torch.diff(torch.cat((anchor[..., None], t), -1), dim=-1)
    valid = mask > 0
    pairs = valid & torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), -1)
    meaningful = dt.abs() > direction_deadzone
    direction = ((dp.sign() == dt.sign()) & meaningful).sum(1) / meaningful.sum(1).clamp_min(1)
    out = {'mae': (p-t).abs().mean(1), 'rmse': (p-t).square().mean(1).sqrt(),
           'spatial_pcc': _pcc(p.transpose(1, 2), t.transpose(1, 2)),
           'delta_mae': (dp-dt).abs().mean(1),
           'direction_accuracy': direction.masked_fill(~meaningful.any(1), float('nan'))}
    return {k: v.masked_fill(~(pairs if k in ('delta_mae', 'direction_accuracy') else valid),
                              float('nan')) for k, v in out.items()}


@torch.no_grad()
def network_spectral_metrics(pred: torch.Tensor, target: torch.Tensor,
                             mask: torch.Tensor, history_tail: torch.Tensor,
                             tr_seconds: float = 2.0, dfc_window: int = 8,
                             dfc_stride: int = 4) -> dict:
    """计算选模与评价所需的 64 TR FC、滑窗 dFC 与 Slow-4/Slow-5 相对功率误差（每项 [B]）。"""
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 32:
        raise ValueError('Network/spectral metrics require matching [B,F,32] predictions and targets')
    if mask.shape != (pred.shape[0], 32):
        raise ValueError('Network/spectral metrics require mask [B,32]')
    if history_tail.ndim != 3 or history_tail.shape[:2] != pred.shape[:2] or history_tail.shape[-1] < 1:
        raise ValueError('Network/spectral metrics require history_tail [B,F,L>=1]')
    complete = (mask > 0).all(-1)
    b, f, h = pred.shape
    p, t, ht = pred.float(), target.float(), history_tail.float()

    # 1. 64 TR 拼接静态 FC
    p_cat = torch.cat((ht, p), dim=-1)
    t_cat = torch.cat((ht, t), dim=-1)
    fc_p = correlation_matrix(p_cat)
    fc_t = correlation_matrix(t_cat)
    off_diag = _get_off_diag(f, p.device, p.dtype)
    fc64_mse = ((fc_p - fc_t).square() * off_diag).sum(dim=(1, 2)) / max(f * (f - 1), 1)
    iu = _get_triu_indices(f, p.device)
    fc64_pcc = _pcc(fc_p[:, iu[0], iu[1]], fc_t[:, iu[0], iu[1]])

    # 2. H1-32 滑窗动态 FC（8 TR 窗 / 4 TR 步长，与 rsfmri_intrinsic_eval 同口径）
    w, s = int(dfc_window), int(dfc_stride)
    pw = p.unfold(-1, w, s).permute(0, 2, 1, 3)   # [B, W, F, w]
    tw = t.unfold(-1, w, s).permute(0, 2, 1, 3)
    n_win = pw.shape[1]
    wfp = correlation_matrix(pw.reshape(b * n_win, f, w))
    wft = correlation_matrix(tw.reshape(b * n_win, f, w))
    ep = wfp[:, iu[0], iu[1]].reshape(b, n_win, -1)
    et = wft[:, iu[0], iu[1]].reshape(b, n_win, -1)
    dfc_pattern_pcc = _pcc(ep, et).mean(dim=-1)
    sd_p = ep.std(dim=1, correction=0)
    sd_t = et.std(dim=1, correction=0)
    dfc_variability_pcc = _pcc(sd_p, sd_t)
    dfc_variability_ratio = sd_p.mean(dim=-1) / sd_t.mean(dim=-1).clamp_min(1e-8)

    # 3. H1-32 Slow-5 / Slow-4 相对功率绝对误差
    freqs = torch.fft.rfftfreq(h, d=float(tr_seconds), device=p.device, dtype=torch.float32)
    total_sel = (freqs >= 0.010) & (freqs <= 0.250)
    pp = torch.fft.rfft(p - p.mean(-1, keepdim=True), dim=-1, norm='ortho').abs().square()
    tp = torch.fft.rfft(t - t.mean(-1, keepdim=True), dim=-1, norm='ortho').abs().square()
    total_p = pp[..., total_sel].sum(dim=-1).clamp_min(1e-8)
    total_t = tp[..., total_sel].sum(dim=-1).clamp_min(1e-8)
    slow5_sel = (freqs >= 0.010) & (freqs < 0.027)
    slow4_sel = (freqs >= 0.027) & (freqs < 0.073)
    band_slow5_error = (
        (pp[..., slow5_sel].sum(-1) / total_p - tp[..., slow5_sel].sum(-1) / total_t).abs().mean(-1)
        if slow5_sel.any() else p.new_full((b,), float('nan'))
    )
    band_slow4_error = (
        (pp[..., slow4_sel].sum(-1) / total_p - tp[..., slow4_sel].sum(-1) / total_t).abs().mean(-1)
        if slow4_sel.any() else p.new_full((b,), float('nan'))
    )

    out = {
        'fc64_pcc': fc64_pcc,
        'fc64_mse': fc64_mse,
        'dfc_pattern_pcc': dfc_pattern_pcc,
        'dfc_variability_pcc': dfc_variability_pcc,
        'dfc_variability_ratio': dfc_variability_ratio,
        'band_slow5_error': band_slow5_error,
        'band_slow4_error': band_slow4_error,
    }
    return {k: v.masked_fill(~complete, float('nan')) for k, v in out.items()}


@torch.no_grad()
def sample_long_horizon_metrics(
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    history_tail: torch.Tensor,
    tr_seconds: float = 2.0,
    dfc_window: int = 8,
    dfc_stride: int = 4,
) -> dict:
    """基于采样轨迹 [B, S, F, 32] 计算长程网络/频谱及 H17-32 PSD/std 指标（每项 [B]）。"""
    if samples.ndim != 4 or samples.shape[2:] != target.shape[1:] or target.ndim != 3 or target.shape[-1] != 32:
        raise ValueError(
            f'sample_long_horizon_metrics 期望 samples [B,S,F,32] 与 target [B,F,32]，'
            f'收到 {tuple(samples.shape)} vs {tuple(target.shape)}'
        )
    b, s_num, f, h = samples.shape
    if target.shape[0] != b:
        raise ValueError(f'samples/target batch 大小不一致: {b} vs {target.shape[0]}')
    if mask.shape != (b, 32):
        raise ValueError(f'mask 期望 [B={b}, 32]，收到 {tuple(mask.shape)}')
    if history_tail.ndim != 3 or history_tail.shape[:2] != (b, f) or history_tail.shape[-1] < 1:
        raise ValueError(f'history_tail 期望 [B={b}, F={f}, L>=1]，收到 {tuple(history_tail.shape)}')

    samp_f = samples.float()
    tgt_f = target.float()
    samp_flat = samp_f.reshape(b * s_num, f, h)
    tgt_flat = tgt_f.unsqueeze(1).expand(b, s_num, f, h).reshape(b * s_num, f, h)
    mask_flat = mask.unsqueeze(1).expand(b, s_num, h).reshape(b * s_num, h)
    ht_len = history_tail.shape[-1]
    ht_flat = history_tail.float().unsqueeze(1).expand(b, s_num, f, ht_len).reshape(b * s_num, f, ht_len)

    net_flat = network_spectral_metrics(
        samp_flat, tgt_flat, mask_flat, ht_flat,
        tr_seconds=tr_seconds, dfc_window=dfc_window, dfc_stride=dfc_stride,
    )
    out = {
        f'sample_{k}': v.reshape(b, s_num).nanmean(dim=1)
        for k, v in net_flat.items()
    }

    complete = (mask > 0).all(-1)
    p_tail = samp_f[..., 16:]  # [B, S, F, 16]
    t_tail = tgt_f[..., 16:]   # [B, F, 16]
    varying = t_tail.std(-1, correction=0) > 1e-8  # [B, F]

    pc = p_tail - p_tail.mean(-1, keepdim=True)
    tc = t_tail - t_tail.mean(-1, keepdim=True)
    pp = torch.fft.rfft(pc, dim=-1, norm='ortho').abs().square()[..., 1:]
    tp = torch.fft.rfft(tc, dim=-1, norm='ortho').abs().square()[..., 1:]
    psd_pcc = _pcc(pp, tp.unsqueeze(1))  # [B, S, F]
    psd_pcc_s = psd_pcc.masked_fill(~varying.unsqueeze(1), float('nan')).nanmean(dim=-1)  # [B, S]
    out['sample_psd_shape_pcc_h17_32'] = psd_pcc_s.nanmean(dim=1).masked_fill(~complete, float('nan'))

    std_ratio = p_tail.std(-1, correction=0) / t_tail.std(-1, correction=0).clamp_min(1e-8).unsqueeze(1)
    std_ratio_s = std_ratio.masked_fill(~varying.unsqueeze(1), float('nan')).nanmean(dim=-1)
    out['sample_std_ratio_h17_32'] = std_ratio_s.nanmean(dim=1).masked_fill(~complete, float('nan'))
    return out
