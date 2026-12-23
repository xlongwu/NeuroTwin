# coding=utf-8
"""V2 七项预测损失：平滑时距加权重建、64 TR 静态 FC、滑窗 dFC、复合频域与时序相关约束。"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

def _valid_horizon_mask(mask: Optional[torch.Tensor], b: int, h: int,
                        device: torch.device) -> torch.Tensor:
    if mask is None:
        return torch.ones((b, h), device=device, dtype=torch.bool)
    if mask.shape != (b, h):
        raise ValueError(f'mask 期望 [B={b}, H={h}]，收到 {tuple(mask.shape)}')
    return mask > 0


def spatial_pcc(pred: torch.Tensor, target: torch.Tensor,
                eps: float = 1e-8) -> torch.Tensor:
    """逐 (样本, 偏移) 的**空间** PCC：在 ROI 维比较两种全脑 pattern。

    pred/target: [B, F, H, 1]。返回 [B, H]。

    与沿时间轴定义的 temporal PCC 语义不同：next-timepoint 的单步目标
    ``x_(t+δ) ∈ R^F`` 只有一个时间点，沿 ROI 维的相关才对应“预测的空间
    pattern 是否与真实一致”（时序轨迹口径在 rollout 指标里单独计算）。
    """
    p = pred[..., 0]
    t = target[..., 0]
    pc = p - p.mean(dim=1, keepdim=True)
    tc = t - t.mean(dim=1, keepdim=True)
    n_p = ((pc ** 2).sum(dim=1) + eps).sqrt()
    n_t = ((tc ** 2).sum(dim=1) + eps).sqrt()
    return (pc * tc).sum(dim=1) / (n_p * n_t + eps)


_OFF_DIAG_CACHE: dict[tuple, torch.Tensor] = {}
_TRIU_CACHE: dict[tuple, torch.Tensor] = {}


def _get_off_diag(f: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (f, device, dtype)
    cached = _OFF_DIAG_CACHE.get(key)
    if cached is None:
        if len(_OFF_DIAG_CACHE) >= 16:
            _OFF_DIAG_CACHE.clear()
        cached = 1.0 - torch.eye(f, device=device, dtype=dtype)
        _OFF_DIAG_CACHE[key] = cached
    return cached


def _get_triu_indices(f: int, device: torch.device) -> torch.Tensor:
    key = (f, device)
    cached = _TRIU_CACHE.get(key)
    if cached is None:
        if len(_TRIU_CACHE) >= 16:
            _TRIU_CACHE.clear()
        cached = torch.triu_indices(f, f, offset=1, device=device)
        _TRIU_CACHE[key] = cached
    return cached


def _temporal_pcc_loss_with_valid(pred: torch.Tensor, target: torch.Tensor,
                                  mask: torch.Tensor = None,
                                  eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.ndim != 3 or pred.shape != target.shape:
        raise ValueError('temporal PCC pred/target must share [B,F,H]')
    b, _, h = pred.shape
    if mask is not None and mask.shape != (b, h):
        raise ValueError('temporal PCC mask must be [B,H]')
    # Use float32 for stable variances/norms under autocast.
    p, t = pred.float(), target.float()
    w = p.new_ones(b, 1, h) if mask is None else mask.to(p)[:, None, :]
    n = w.sum(-1)
    count = n.clamp_min(1.0)
    p_mean = (p * w).sum(-1) / count
    t_mean = (t * w).sum(-1) / count
    pc, tc = (p - p_mean[..., None]) * w, (t - t_mean[..., None]) * w
    p_ss, t_ss = pc.square().sum(-1), tc.square().sum(-1)
    valid = (n >= 3) & (t_ss / count > eps)
    denom = (p_ss + eps).sqrt() * (t_ss + eps).sqrt() + eps
    corr = ((pc * tc).sum(-1) / denom).clamp(-1.0, 1.0)
    loss = ((1.0 - corr) * valid).sum() / valid.sum().clamp_min(1)
    return loss, valid.any()


def temporal_pcc_loss(pred: torch.Tensor, target: torch.Tensor,
                      mask: torch.Tensor = None, eps: float = 1e-8) -> torch.Tensor:
    """Mean 1-PCC over valid (sample, ROI) future trajectories [B,F,H].

    At least three observed future points and nonconstant targets are required.
    Constant predictions remain supervised. Observed context is not appended.
    Each valid ROI/trajectory has equal weight, independent of missing horizons.
    """
    return _temporal_pcc_loss_with_valid(pred, target, mask, eps)[0]


def masked_l1(pred: torch.Tensor, target: torch.Tensor,
              mask: torch.Tensor = None, eps: float = 1e-8,
              horizon_weights: torch.Tensor = None) -> torch.Tensor:
    """Masked element-wise L1 over ``[B, F, H]`` futures.

    ``mask`` is ``[B, H]`` and marks which horizons have a real target. The
    normalization is per valid element, so partial futures do not down-weight
    the remaining observations.
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'masked_l1 expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    if mask is None and horizon_weights is None:
        return (pred - target).abs().mean()
    if mask is not None and tuple(mask.shape) != (pred.shape[0], pred.shape[2]):
        raise ValueError(
            f'masked_l1 mask must be [B,{pred.shape[2]}], got {tuple(mask.shape)}')
    w = (pred.new_ones(pred.shape[0], 1, pred.shape[2]) if mask is None
         else mask.to(pred.dtype)[:, None, :])
    if horizon_weights is not None:
        w = w * horizon_weights.to(pred).view(1, 1, -1)
    return ((pred - target).abs() * w).sum() / (
        w.sum().clamp_min(eps) * pred.shape[1])


def masked_l1_per_sample(pred: torch.Tensor, target: torch.Tensor,
                         mask: torch.Tensor = None,
                         eps: float = 1e-8) -> torch.Tensor:
    """Per-sample masked L1 ``[B]`` for ``[B,F,H]`` tensors."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'masked_l1_per_sample expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    err = (pred - target).abs()
    if mask is None:
        return err.mean(dim=(1, 2))
    if tuple(mask.shape) != (pred.shape[0], pred.shape[2]):
        raise ValueError(
            f'masked_l1_per_sample mask must be [B,{pred.shape[2]}], got '
            f'{tuple(mask.shape)}')
    w = mask.to(pred.dtype)[:, None, :]
    return (err * w).sum(dim=(1, 2)) / (
        w.sum(dim=(1, 2)).clamp_min(eps) * pred.shape[1])


def complete_sequence_mask(mask: torch.Tensor, horizon: int) -> torch.Tensor:
    """Samples with every one of the first ``horizon`` future steps observed."""
    if mask is None:
        raise ValueError('complete_sequence_mask requires an explicit [B,H] mask')
    if mask.ndim != 2 or mask.shape[1] < horizon:
        raise ValueError(
            f'complete_sequence_mask expects [B,H>= {horizon}], got {tuple(mask.shape)}')
    return (mask[:, :horizon] > 0).all(dim=1)


def correlation_matrix(series: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-sample Pearson FC matrix from ``[B, F, T]`` time series."""
    if series.ndim != 3:
        raise ValueError(f'correlation_matrix expects [B,F,T], got {tuple(series.shape)}')
    x = series.float()
    centered = x - x.mean(dim=-1, keepdim=True)
    std = (centered.square().mean(dim=-1) + eps).sqrt()
    cov = torch.bmm(centered, centered.transpose(1, 2)) / x.shape[-1]
    return cov / (std.unsqueeze(-1) * std.unsqueeze(-2) + eps)


def fc_mse_per_sample(pred: torch.Tensor, target: torch.Tensor,
                      eps: float = 1e-6) -> torch.Tensor:
    """Per-sample FC-matrix MSE ``[B]``; off-diagonal edges only."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'fc_mse_per_sample expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = correlation_matrix(pred, eps)
        t = correlation_matrix(target, eps)
        f = pred.shape[1]
        off_diag = _get_off_diag(f, p.device, p.dtype)
        return ((p - t).square() * off_diag).sum(dim=(1, 2)) / max(f * (f - 1), 1)


def fc_mse(pred: torch.Tensor, target: torch.Tensor,
           mask: torch.Tensor = None, eps: float = 1e-6) -> torch.Tensor:
    """Mean squared error between predicted and true Pearson FC matrices.

    Only samples with a fully observed future contribute: an FC matrix from a
    truncated window is not comparable across subjects. Off-diagonal edges are
    averaged; the diagonal is always one and carries no information.
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'fc_mse expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    per_sample = fc_mse_per_sample(pred, target, eps)
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, pred.shape[-1])
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def frequency_l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample L1 distance between orthonormal rFFT magnitudes ``[B]``."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'frequency_l1_per_sample expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = torch.fft.rfft(pred.float(), dim=-1, norm='ortho').abs()
        t = torch.fft.rfft(target.float(), dim=-1, norm='ortho').abs()
        return (p - t).abs().mean(dim=(1, 2))


def frequency_l1(pred: torch.Tensor, target: torch.Tensor,
                 mask: torch.Tensor = None) -> torch.Tensor:
    """L1 distance between orthonormal rFFT magnitudes of future trajectories.

    The transform is applied along time for each ROI; DC is included because a
    short BOLD window can carry a non-zero mean level that should be matched.
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'frequency_l1 expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    per_sample = frequency_l1_per_sample(pred, target)
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, pred.shape[-1])
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def psd_shape_l1(pred: torch.Tensor, target: torch.Tensor,
                 eps: float = 1e-8) -> torch.Tensor:
    """归一化功率谱形状 L1（相位不变）。

    中心化 rFFT 功率去 DC、逐 ROI 归一化后比较形状，口径与
    forecast_metrics 的 psd_shape_pcc 一致但用 L1；供长程分段损失约束
    频谱形状而不约束逐点波形。
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'psd_shape_l1 expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p, t = pred.float(), target.float()
        p = torch.fft.rfft(p - p.mean(-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
        t = torch.fft.rfft(t - t.mean(-1, keepdim=True), dim=-1, norm='ortho').abs().square()[..., 1:]
        p = p / p.sum(-1, keepdim=True).clamp_min(eps)
        t = t / t.sum(-1, keepdim=True).clamp_min(eps)
        return (p - t).abs().mean()


def smooth_rec_weights(horizon: int = 32, device=None,
                       dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """平滑时域重建权重：H1≈0.990 / H8≈0.858 / H16≈0.198 / H32≈0.0004。"""
    h = torch.arange(1, int(horizon) + 1, device=device, dtype=dtype)
    return torch.sigmoid((12.5 - h) / 2.5)


def smooth_delta_weights(horizon: int = 32, device=None,
                         dtype: torch.dtype = torch.float32,
                         far_floor: float = 0.25) -> torch.Tensor:
    """平滑一阶差分权重：floor + (1 - floor) * sigmoid((12.5 - h) / 3.0)。"""
    floor = float(far_floor)
    if not math.isfinite(floor) or not 0.0 <= floor <= 1.0:
        raise ValueError(f'far_floor 必须位于 [0, 1]，收到 {far_floor}')
    h = torch.arange(1, int(horizon) + 1, device=device, dtype=dtype)
    return floor + (1.0 - floor) * torch.sigmoid((12.5 - h) / 3.0)


def smooth_stat_weights(horizon: int = 32, device=None,
                        dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """平滑长程谱过渡权重：1 - smooth_rec_weights(h)。"""
    return 1.0 - smooth_rec_weights(horizon=horizon, device=device, dtype=dtype)


def complex_fft_l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐样本正交 rFFT 复数实部+虚部 L1 误差 ``[B]``（保留相位信息，无零点奇异）。"""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'complex_fft_l1_per_sample expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = torch.fft.rfft(pred.float(), dim=-1, norm='ortho')
        t = torch.fft.rfft(target.float(), dim=-1, norm='ortho')
        return 0.5 * ((p.real - t.real).abs() + (p.imag - t.imag).abs()).mean(dim=(1, 2))


def complex_fft_l1(pred: torch.Tensor, target: torch.Tensor,
                   mask: torch.Tensor = None) -> torch.Tensor:
    """完整观测未来轨迹的复数 rFFT 误差（同时约束幅值与相位）。"""
    per_sample = complex_fft_l1_per_sample(pred, target)
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, pred.shape[-1])
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def smooth_weighted_psd_l1(pred: torch.Tensor, target: torch.Tensor,
                           horizon_weights: torch.Tensor,
                           mask: torch.Tensor = None,
                           eps: float = 1e-8) -> torch.Tensor:
    """时距平滑加权下的相位不变归一化 PSD L1。"""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'smooth_weighted_psd_l1 expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    if horizon_weights.ndim != 1 or horizon_weights.shape[0] != pred.shape[-1]:
        raise ValueError(
            f'horizon_weights 期望长度 {pred.shape[-1]}，收到 {tuple(horizon_weights.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        w = horizon_weights.to(device=pred.device, dtype=torch.float32).clamp_min(0.0).sqrt().view(1, 1, -1)
        p = (pred.float() - pred.float().mean(-1, keepdim=True)) * w
        t = (target.float() - target.float().mean(-1, keepdim=True)) * w
        pp = torch.fft.rfft(p, dim=-1, norm='ortho').abs().square()[..., 1:]
        tp = torch.fft.rfft(t, dim=-1, norm='ortho').abs().square()[..., 1:]
        pp = pp / pp.sum(-1, keepdim=True).clamp_min(eps)
        tp = tp / tp.sum(-1, keepdim=True).clamp_min(eps)
        per_sample = (pp - tp).abs().mean(dim=(1, 2))
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, pred.shape[-1])
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


RSFMRI_BANDS = (
    (0.010, 0.027),   # slow-5
    (0.027, 0.073),   # slow-4
    (0.073, 0.150),   # mid
    (0.150, 0.250),   # high
)


def band_relative_power_l1(pred: torch.Tensor, target: torch.Tensor,
                           mask: torch.Tensor = None,
                           tr_seconds: float = 2.0,
                           eps: float = 1e-8) -> torch.Tensor:
    """H1–32 生理频带（Slow-5/Slow-4/Mid/High）相对功率 L1（与评估同口径）。"""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'band_relative_power_l1 expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    if tr_seconds <= 0:
        raise ValueError(f'tr_seconds 必须 > 0，收到 {tr_seconds}')
    h = pred.shape[-1]
    with torch.autocast(device_type=pred.device.type, enabled=False):
        freqs = torch.fft.rfftfreq(h, d=float(tr_seconds), device=pred.device, dtype=torch.float32)
        total_sel = (freqs >= 0.010) & (freqs <= 0.250)
        if not total_sel.any():
            return pred.new_zeros((), dtype=torch.float32)
        p = pred.float() - pred.float().mean(-1, keepdim=True)
        t = target.float() - target.float().mean(-1, keepdim=True)
        pp = torch.fft.rfft(p, dim=-1, norm='ortho').abs().square()
        tp = torch.fft.rfft(t, dim=-1, norm='ortho').abs().square()
        total_p = pp[..., total_sel].sum(dim=-1).clamp_min(eps)
        total_t = tp[..., total_sel].sum(dim=-1).clamp_min(eps)
        errs = []
        for low, high in RSFMRI_BANDS:
            sel = (freqs >= low) & (freqs < high)
            if not sel.any():
                continue
            rel_p = pp[..., sel].sum(dim=-1) / total_p
            rel_t = tp[..., sel].sum(dim=-1) / total_t
            errs.append((rel_p - rel_t).abs())
        if not errs:
            return pred.new_zeros((), dtype=torch.float32)
        per_sample = torch.stack(errs, dim=0).mean(dim=(0, 2))
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, h)
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def concat_static_fc_loss(pred: torch.Tensor, target: torch.Tensor,
                          history_tail: torch.Tensor,
                          mask: torch.Tensor = None,
                          eps: float = 1e-6) -> torch.Tensor:
    """历史 32 TR + 未来 32 TR 拼接后的 64 TR 静态 FC MSE + 0.5*(1 - FC PCC)。"""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'concat_static_fc_loss expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    if history_tail is None or history_tail.ndim != 3 or history_tail.shape[:2] != pred.shape[:2] or history_tail.shape[-1] < 1:
        raise ValueError(
            f'history_tail 期望 [B,{pred.shape[1]},L_hist>=1]，收到 '
            f'{None if history_tail is None else tuple(history_tail.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        ht = history_tail.float()
        p_cat = torch.cat((ht, pred.float()), dim=-1)
        t_cat = torch.cat((ht, target.float()), dim=-1)
        per_sample = fc_mse_per_sample(p_cat, t_cat, eps) + 0.5 * (1.0 - fc_pattern_pcc(p_cat, t_cat))
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, pred.shape[-1])
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def sliding_window_dfc_loss(pred: torch.Tensor, target: torch.Tensor,
                            history_tail: torch.Tensor = None,
                            mask: torch.Tensor = None,
                            window: int = 8, stride: int = 4,
                            eps: float = 1e-6) -> torch.Tensor:
    """滑窗动态 FC 损失：同时约束各窗口上三角边拓扑与跨窗边变异性。"""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'sliding_window_dfc_loss expects matching [B,F,H], got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    w = int(window)
    s = int(stride)
    if w < 3 or not 1 <= s <= w:
        raise ValueError(f'dfc window/stride 非法: window={w}, stride={s}')
    b, f, h = pred.shape
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p_seq, t_seq = pred.float(), target.float()
        overlap = w - s
        if history_tail is not None and overlap > 0:
            if history_tail.ndim != 3 or history_tail.shape[:2] != (b, f) or history_tail.shape[-1] < overlap:
                raise ValueError(
                    f'history_tail 期望 [B,{f},>={overlap}]，收到 {tuple(history_tail.shape)}')
            ht = history_tail[..., -overlap:].float()
            p_seq = torch.cat((ht, p_seq), dim=-1)
            t_seq = torch.cat((ht, t_seq), dim=-1)
        if p_seq.shape[-1] < w:
            raise ValueError(f'滑窗长度 {w} 大于序列长度 {p_seq.shape[-1]}')
        pw = p_seq.unfold(-1, w, s).permute(0, 2, 1, 3)   # [B, W, F, w]
        tw = t_seq.unfold(-1, w, s).permute(0, 2, 1, 3)
        n_win = pw.shape[1]
        fp = correlation_matrix(pw.reshape(b * n_win, f, w), eps)
        ft = correlation_matrix(tw.reshape(b * n_win, f, w), eps)
        iu = _get_triu_indices(f, pred.device)
        ep = fp[:, iu[0], iu[1]].reshape(b, n_win, -1)
        et = ft[:, iu[0], iu[1]].reshape(b, n_win, -1)
        win_mse = (ep - et).square().mean(dim=(1, 2))
        if n_win > 1:
            vp = (ep.var(dim=1, unbiased=False) + eps).sqrt()
            vt = (et.var(dim=1, unbiased=False) + eps).sqrt()
            var_l1 = (vp - vt).abs().mean(dim=-1)
            per_sample = win_mse + 0.5 * var_l1
        else:
            per_sample = win_mse
    if mask is None:
        return per_sample.mean()
    valid = complete_sequence_mask(mask, h)
    zero = per_sample.new_zeros(())
    return torch.where(valid, per_sample, zero).sum() / valid.to(per_sample.dtype).sum().clamp_min(1.0)


def fc_pattern_pcc(pred: torch.Tensor, target: torch.Tensor,
                   eps: float = 1e-8) -> torch.Tensor:
    """Per-sample Pearson correlation between upper-triangle FC edges ``[B]``."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'fc_pattern_pcc expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = correlation_matrix(pred)
        t = correlation_matrix(target)
        f = pred.shape[1]
        iu = _get_triu_indices(f, p.device)
        a, b = p[:, iu[0], iu[1]], t[:, iu[0], iu[1]]
        a = a - a.mean(dim=1, keepdim=True)
        b = b - b.mean(dim=1, keepdim=True)
        denom = ((a.square().sum(dim=1) + eps).sqrt()
                 * (b.square().sum(dim=1) + eps).sqrt())
        return (a * b).sum(dim=1) / denom


def _huber_elementwise(pred: torch.Tensor, target: torch.Tensor,
                       delta: float) -> torch.Tensor:
    """逐元素 Huber：|e|≤δ 取 0.5e²，否则 δ(|e|−0.5δ)（与 F.huber_loss 同式）。"""
    e = (pred - target).abs()
    return torch.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta))


def _temporal_difference_elements(pred: torch.Tensor, target: torch.Tensor,
                                  mask: torch.Tensor = None,
                                  context_last: torch.Tensor = None,
                                  huber_delta: float = 1.0) -> tuple:
    """一阶时间差分 Huber 的逐元素值与有效性权重（全窗与分段归约共用）。

    返回 ``(hub, w3)``：hub [B,F,H] 逐元素 Huber 值，w3 [B,1,H] 相邻有效性权重。
    差分锚定：h=1 用 context_last（x_t），h≥2 用轨迹自身前一帧——分段归约时
    必须在全 H 上算 prev 再切段，否则段首差分会错锚到 x_t。

    Args:
        pred/target: [B, F, H] 预测与真值（同一空间，H 为预测步数）。
        mask:        [B, H] 各 horizon 是否有真值；None = 全有效。
        context_last:[B, F] context 末位 ``x_t``（真值）；None 时第一步差分不可得，
                     仅从 h=2 起监督（用于轨迹头，其 h=1 已由 one-step 项监督）。

    差分定义（第一步用真实历史末帧，其后用预测轨迹自身的前一帧）::

        Δŷ_1 = ŷ_1 − x_t ；Δŷ_h = ŷ_h − ŷ_(h−1)（h ≥ 2）
        Δy_1 = y_1 − x_t ；Δy_h = y_h − y_(h−1)（h ≥ 2）

    相邻有效性：horizon h 与其前一帧的真值须同时存在才计入（h=1 只需自身有效）。
    所有真值缺失时整项为零（按元素数归一，不引入常数项）。
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"时间差分 pred/target 形状不一致：{tuple(pred.shape)} vs "
            f"{tuple(target.shape)}")
    if pred.ndim != 3:
        raise ValueError(f"时间差分 pred 期望 [B,F,H]，收到 {tuple(pred.shape)}")
    b, f, h = pred.shape
    if context_last is not None and tuple(context_last.shape) != (b, f):
        raise ValueError(
            f"context_last 期望 [B,{f}]，收到 {tuple(context_last.shape)}")

    # 前一帧参考（预测与真值各一份）：有 x_t 时 h=1 用真值末帧，否则补零占位
    if context_last is not None:
        prev_p = torch.cat([context_last.unsqueeze(-1), pred[:, :, :-1]], dim=-1)
        prev_t = torch.cat([context_last.unsqueeze(-1), target[:, :, :-1]], dim=-1)
    else:
        zero_col = pred.new_zeros(b, f, 1)
        prev_p = torch.cat([zero_col, pred[:, :, :-1]], dim=-1)
        prev_t = torch.cat([zero_col, target[:, :, :-1]], dim=-1)

    if mask is None:
        m = pred.new_ones(b, h)
    else:
        if tuple(mask.shape) != (b, h):
            raise ValueError(
                f"时间差分 mask 形状 {tuple(mask.shape)} 与 [B,{h}] 不一致")
        m = mask.to(pred.dtype)
    # 前一帧有效性：h≥2 取决于 h−1；h=1 取决于是否提供 x_t
    prev_valid = torch.zeros_like(m)
    prev_valid[:, 1:] = m[:, :-1]
    if context_last is not None:
        prev_valid[:, 0] = 1.0
    w3 = (m * prev_valid).view(b, 1, h)

    hub = _huber_elementwise(pred - prev_p, target - prev_t, huber_delta)
    return hub, w3


def temporal_difference_huber(pred: torch.Tensor, target: torch.Tensor,
                              mask: torch.Tensor = None,
                              context_last: torch.Tensor = None,
                              huber_delta: float = 1.0,
                              eps: float = 1e-8) -> torch.Tensor:
    """一阶时间差分 Huber（时间动力学约束），全窗按有效元素归一。

    差分定义：Δŷ_1 = ŷ_1 − x_t，Δŷ_h = ŷ_h − ŷ_(h−1)（h≥2）；真值同理。
    相邻有效性：horizon h 与其前一帧真值须同时存在才计入（h=1 只需自身有效）。
    所有真值缺失时整项为零（按元素数归一，不引入常数项）。
    """
    hub, w3 = _temporal_difference_elements(pred, target, mask, context_last, huber_delta)
    return (hub * w3).sum() / (w3.sum().clamp_min(eps) * pred.shape[1])


class ForecastFidelityLoss(nn.Module):
    """七项保真预测损失（重建、64 TR 静态 FC、滑窗 dFC、频域/频带、差分及全局/局部相关）。"""

    def __init__(self, lambda_rec: float, lambda_fc: float, lambda_freq: float,
                 lambda_delta: float, lambda_corr: float, lambda_local_corr: float,
                 huber_delta: float = 1.0, local_corr_window: int = 16,
                 local_corr_stride: int = 8, lambda_dfc: float = 0.08,
                 dfc_window: int = 8, dfc_stride: int = 4,
                 *, tr_seconds: float = 2.0, log_var_clamp: float = 4.0,
                 delta_far_floor: float = 0.05):
        super().__init__()
        self.tr_seconds = float(tr_seconds)
        self.dfc_window = int(dfc_window)
        self.dfc_stride = int(dfc_stride)
        self.log_var_clamp = float(log_var_clamp)
        self.delta_far_floor = float(delta_far_floor)
        if not math.isfinite(self.delta_far_floor) or not 0.0 <= self.delta_far_floor <= 1.0:
            raise ValueError(f'delta_far_floor 必须位于 [0, 1]，收到 {delta_far_floor}')
        self.weights = dict(rec=lambda_rec, fc=lambda_fc, dfc=float(lambda_dfc),
                            freq=lambda_freq, delta=lambda_delta, corr=lambda_corr,
                            local_corr=lambda_local_corr)
        if any(not math.isfinite(v) or v <= 0 for v in self.weights.values()):
            raise ValueError('不确定性权重的初始值必须为正且有限')
        if self.tr_seconds <= 0 or not math.isfinite(self.tr_seconds):
            raise ValueError(f'tr_seconds 必须为正且有限，收到 {tr_seconds}')
        if self.dfc_window < 3 or not 1 <= self.dfc_stride <= self.dfc_window:
            raise ValueError(f'dfc_window/dfc_stride 非法: {dfc_window}/{dfc_stride}')
        if not math.isfinite(self.log_var_clamp) or self.log_var_clamp <= 0:
            raise ValueError(f'log_var_clamp 必须为正且有限，收到 {log_var_clamp}')
        self.log_variances = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(-math.log(2 * weight), dtype=torch.float32))
            for name, weight in self.weights.items()})
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError('huber_delta 必须为正且有限')
        self.huber_delta = float(huber_delta)
        if not 3 <= local_corr_window <= 32 or not 1 <= local_corr_stride <= local_corr_window:
            raise ValueError('local_corr_window/stride 必须形成有效的H32时间相关窗口')
        self.local_corr_window, self.local_corr_stride = local_corr_window, local_corr_stride
        self.register_buffer('_rec_w', smooth_rec_weights(32), persistent=False)
        self.register_buffer('_delta_w', smooth_delta_weights(32, far_floor=self.delta_far_floor), persistent=False)
        self.register_buffer('_stat_w', smooth_stat_weights(32), persistent=False)

    def get_loss_weights(self) -> dict:
        return {
            name: float((0.5 * torch.exp(-value.detach().clamp(-self.log_var_clamp, self.log_var_clamp))).cpu())
            for name, value in self.log_variances.items()
        }

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor, context_last: torch.Tensor,
                history_tail: torch.Tensor = None,
                *, samples: Optional[torch.Tensor] = None,
                mean_only: bool = False,
                detach_uncertainty: bool = False) -> tuple:
        if pred.ndim != 3 or pred.shape != target.shape:
            raise ValueError('预测和目标必须同为 [B,F,H]')
        if mask.shape != (pred.shape[0], pred.shape[-1]):
            raise ValueError('future mask 必须为 [B,H]')
        if pred.shape[-1] != 32:
            raise ValueError('七项保真损失需要 H32')
        if history_tail is None or history_tail.shape != (pred.shape[0], pred.shape[1], 32):
            raise ValueError(
                f'七项保真损失需要 history_tail [B,{pred.shape[1]},32]，收到 '
                f'{None if history_tail is None else tuple(history_tail.shape)}')
        valid_any = (mask > 0).any()
        complete_any = complete_sequence_mask(mask, pred.shape[-1]).any()
        total = pred.sum() * 0.0
        zero = total.detach()
        hub, w3 = _temporal_difference_elements(
            pred.float(), target.float(), mask, context_last.float(), self.huber_delta)
        b, f, _ = pred.shape

        rec_w = self._rec_w if self._rec_w.dtype == pred.dtype else self._rec_w.to(pred.dtype)
        w_delta = w3 * self._delta_w.view(1, 1, 32)
        if samples is None and not mean_only:
            psd_long = psd_shape_l1(pred[..., 16:], target[..., 16:]) if complete_any else zero.float()
            raw = dict(
                rec=masked_l1(pred, target, mask, horizon_weights=rec_w),
                fc=concat_static_fc_loss(pred, target, history_tail, mask),
                dfc=sliding_window_dfc_loss(
                    pred, target, history_tail=history_tail, mask=mask,
                    window=self.dfc_window, stride=self.dfc_stride),
                freq=(
                    complex_fft_l1(pred[..., :16], target[..., :16], mask[:, :16])
                    + 2.0 * smooth_weighted_psd_l1(pred, target, self._stat_w, mask)
                    + 2.0 * psd_long
                    + 2.0 * band_relative_power_l1(pred, target, mask, tr_seconds=self.tr_seconds)
                ),
                delta=(hub * w_delta).sum() / (w_delta.sum().clamp_min(1e-8) * f),
            )
            if not complete_any:
                raw['freq'] = zero.float()

            raw['corr'], corr_any = _temporal_pcc_loss_with_valid(pred, target, mask)
            local_pairs = [
                _temporal_pcc_loss_with_valid(pred[..., s:s + self.local_corr_window],
                                              target[..., s:s + self.local_corr_window],
                                              mask[:, s:s + self.local_corr_window])
                for s in range(0, 33 - self.local_corr_window, self.local_corr_stride)]
            raw['local_corr'] = torch.stack([pair[0] for pair in local_pairs]).mean()
            local_corr_any = torch.stack([pair[1] for pair in local_pairs]).any()
            active = {'rec': valid_any, 'fc': complete_any, 'dfc': complete_any,
                      'freq': complete_any, 'delta': valid_any,
                      'corr': corr_any, 'local_corr': local_corr_any}
            for name, value in raw.items():
                raw_s = self.log_variances[name].detach() if detach_uncertainty else self.log_variances[name]
                s = raw_s.clamp(-self.log_var_clamp, self.log_var_clamp)
                term = .5 * (torch.exp(-s) * value + s)
                total = total + torch.where(active[name], term, zero.to(term.dtype))
            stats = {f'loss_{key}': value.detach() for key, value in raw.items()}
            stats['loss_total'] = total.detach()
            return total, stats

        # 正式解耦路径：均值守短中程轨迹与一阶动力学，采样轨承担长程谱与 FC/dFC 生理结构。
        short_complete_any = complete_sequence_mask(mask[:, :16], 16).any()
        freq_short = (
            complex_fft_l1(pred[..., :16], target[..., :16], mask[:, :16])
            if short_complete_any else zero.float()
        )
        corr, corr_any = _temporal_pcc_loss_with_valid(pred[..., :16], target[..., :16], mask[:, :16])
        local_pairs = [
            _temporal_pcc_loss_with_valid(pred[..., s:s + 8], target[..., s:s + 8], mask[:, s:s + 8])
            for s in (0, 4, 8)
        ]
        local_corr = torch.stack([pair[0] for pair in local_pairs]).mean()
        local_corr_any = torch.stack([pair[1] for pair in local_pairs]).any()
        raw = dict(
            rec=masked_l1(pred, target, mask, horizon_weights=rec_w),
            delta=(hub * w_delta).sum() / (w_delta.sum().clamp_min(1e-8) * f),
            corr=corr,
            local_corr=local_corr,
        )
        extra_stats: dict[str, torch.Tensor] = {'loss_freq_short': freq_short.detach()}
        if mean_only:
            raw['freq'] = freq_short
            active = {
                'rec': valid_any,
                'delta': valid_any,
                'corr': corr_any,
                'local_corr': local_corr_any,
                'freq': short_complete_any,
            }
        else:
            if samples is None or samples.ndim != 4 or samples.shape[0] != b or samples.shape[2:] != (f, 32):
                raise ValueError(
                    f'解耦保真损失需要 samples [B={b}, S_sub>=1, F={f}, 32]，收到 '
                    f'{None if samples is None else tuple(samples.shape)}'
                )
            s_sub = samples.shape[1]
            if s_sub < 1:
                raise ValueError(f'samples 第二维至少需要 1 条轨迹，收到 {s_sub}')
            samp_flat = samples.reshape(b * s_sub, f, 32)
            tgt_flat = target.unsqueeze(1).expand(b, s_sub, f, 32).reshape(b * s_sub, f, 32)
            mask_flat = mask.unsqueeze(1).expand(b, s_sub, 32).reshape(b * s_sub, 32)
            ht_flat = history_tail.unsqueeze(1).expand(b, s_sub, f, 32).reshape(b * s_sub, f, 32)

            fc_loss = concat_static_fc_loss(samp_flat, tgt_flat, ht_flat, mask_flat)
            dfc_loss = sliding_window_dfc_loss(
                samp_flat, tgt_flat, history_tail=ht_flat, mask=mask_flat,
                window=self.dfc_window, stride=self.dfc_stride)
            if complete_any:
                complete_samp = complete_sequence_mask(mask_flat, 32)
                psd_long = psd_shape_l1(samp_flat[complete_samp, :, 16:], tgt_flat[complete_samp, :, 16:])
                band_power = band_relative_power_l1(samp_flat, tgt_flat, mask_flat, tr_seconds=self.tr_seconds)
                stat_psd = smooth_weighted_psd_l1(samp_flat, tgt_flat, self._stat_w, mask_flat)
                freq_loss = freq_short + 2.0 * stat_psd + 2.0 * psd_long + 2.0 * band_power
            else:
                psd_long = zero.float()
                band_power = zero.float()
                freq_loss = zero.float()
            raw['fc'] = fc_loss
            raw['dfc'] = dfc_loss
            raw['freq'] = freq_loss
            extra_stats['loss_psd_long'] = psd_long.detach()
            extra_stats['loss_band_power'] = band_power.detach()
            active = {
                'rec': valid_any,
                'fc': complete_any,
                'dfc': complete_any,
                'freq': complete_any,
                'delta': valid_any,
                'corr': corr_any,
                'local_corr': local_corr_any,
            }

        for name, value in raw.items():
            raw_s = self.log_variances[name].detach() if detach_uncertainty else self.log_variances[name]
            s = raw_s.clamp(-self.log_var_clamp, self.log_var_clamp)
            term = .5 * (torch.exp(-s) * value + s)
            total = total + torch.where(active[name], term, zero.to(term.dtype))
        stats = {f'loss_{key}': value.detach() for key, value in raw.items()}
        stats.update(extra_stats)
        stats['loss_total'] = total.detach()
        return total, stats
