# coding=utf-8
"""V2六项预测损失：时距加权重建、FC、频域、差分及全局/局部相关。"""
import math
from functools import lru_cache

import torch
import torch.nn as nn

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


def _temporal_pcc_loss_with_valid(pred: torch.Tensor, target: torch.Tensor,
                                  mask: torch.Tensor = None,
                                  eps: float = 1e-8) -> tuple:
    """返回时距 PCC 损失及 [B,F] 有效轨迹 mask，供损失与门控复用。"""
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
    return loss, valid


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


@lru_cache(maxsize=128)
def _off_diagonal_mask(features: int, device: torch.device,
                       dtype: torch.dtype) -> torch.Tensor:
    """缓存 FC 非对角权重；键包含 device/dtype，且不进入 state_dict。"""
    return 1.0 - torch.eye(features, device=device, dtype=dtype)


@lru_cache(maxsize=128)
def _upper_triangle_indices(features: int, device: torch.device) -> torch.Tensor:
    """缓存 FC 上三角边索引；键包含 device，且不进入 state_dict。"""
    return torch.triu_indices(features, features, offset=1, device=device)


def _fc_mse_and_pattern_pcc_from_matrices(p: torch.Tensor, t: torch.Tensor,
                                          eps: float = 1e-8) -> tuple:
    """由同一对 FC 矩阵同时计算 per-sample MSE 与模式 PCC。"""
    f = p.shape[1]
    off_diag = _off_diagonal_mask(f, p.device, p.dtype)
    mse = ((p - t) ** 2 * off_diag).sum(dim=(1, 2)) / max(f * (f - 1), 1)
    iu = _upper_triangle_indices(f, p.device)
    a, b = p[:, iu[0], iu[1]], t[:, iu[0], iu[1]]
    a, b = a - a.mean(dim=1, keepdim=True), b - b.mean(dim=1, keepdim=True)
    denom = ((a.square().sum(dim=1) + eps).sqrt()
             * (b.square().sum(dim=1) + eps).sqrt())
    return mse, (a * b).sum(dim=1) / denom


def fc_mse_per_sample(pred: torch.Tensor, target: torch.Tensor,
                      eps: float = 1e-6) -> torch.Tensor:
    """Per-sample FC-matrix MSE ``[B]``; off-diagonal edges only."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(
            f'fc_mse_per_sample expects matching [B,F,H] tensors, got '
            f'{tuple(pred.shape)} vs {tuple(target.shape)}')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = correlation_matrix(pred)
        t = correlation_matrix(target)
        f = pred.shape[1]
        off_diag = _off_diagonal_mask(f, p.device, p.dtype)
        return ((p - t) ** 2 * off_diag).sum(dim=(1, 2)) / max(f * (f - 1), 1)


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
    if mask is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    else:
        valid = complete_sequence_mask(mask, pred.shape[-1])
    # 先屏蔽不完整样本，避免其 NaN 进入 FC 计算；固定形状归约不读取 mask 到主机。
    valid_bf = valid[:, None, None]
    p = torch.where(valid_bf, pred, torch.zeros((), device=pred.device, dtype=pred.dtype))
    t = torch.where(valid_bf, target, torch.zeros((), device=target.device, dtype=target.dtype))
    values = fc_mse_per_sample(p, t, eps)
    return values.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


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
    if mask is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    else:
        valid = complete_sequence_mask(mask, pred.shape[-1])
    valid_bf = valid[:, None, None]
    p = torch.where(valid_bf, pred, torch.zeros((), device=pred.device, dtype=pred.dtype))
    t = torch.where(valid_bf, target, torch.zeros((), device=target.device, dtype=target.dtype))
    values = frequency_l1_per_sample(p, t)
    return values.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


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
        iu = _upper_triangle_indices(f, p.device)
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
    """一阶时间差分 Huber（P0「时间动力学」约束），全窗按有效元素归一。

    差分定义：Δŷ_1 = ŷ_1 − x_t，Δŷ_h = ŷ_h − ŷ_(h−1)（h≥2）；真值同理。
    相邻有效性：horizon h 与其前一帧真值须同时存在才计入（h=1 只需自身有效）。
    所有真值缺失时整项为零（按元素数归一，不引入常数项）。
    """
    hub, w3 = _temporal_difference_elements(pred, target, mask, context_last, huber_delta)
    return (hub * w3).sum() / (w3.sum().clamp_min(eps) * pred.shape[1])


# 时距分段损失 profile（长程预测逐项优化方案 P0-A 表）：倍数相对基础 λ。
# H1–8 波形可预测保持 L1；H9–16 过渡；H17–32 去 L1、只约束相位不变统计量。
# corr/local_corr 本身是统计量，保持全 H32 不变。
SEGMENT_BOUNDS = ((0, 8), (8, 16), (16, 32))
SEGMENT_PROFILES = {
    'rec': (1.0, 0.3, 0.0),
    'freq': (1.0, 5.0, 10.0),
    'fc': (1.0, 2.5, 5.0),
    'delta': (1.0, 2.0 / 3.0, 1.0 / 3.0),
}


@lru_cache(maxsize=32)
def _segment_weight_vector(profile: str, device: torch.device,
                           dtype: torch.dtype) -> torch.Tensor:
    """缓存分段剖面权重；device/dtype 变化时自动重建，不进入 state_dict。"""
    return torch.cat([
        torch.full((b - a,), mult, device=device, dtype=dtype)
        for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES[profile])])


class ForecastFidelityLoss(nn.Module):
    """六项预测损失，使用可学习同方差对数方差进行自适应加权。

    ``segmented=True`` 启用 P0-A 时距分段（SEGMENT_PROFILES）：长程去 L1、
    提升谱/FC 约束，H17–32 的 freq 项并入 PSD 形状 L1。log_variances 六键
    不变，分段倍数 fold 进各项标量；默认 False 与原版逐位一致。
    """

    def __init__(self, lambda_rec: float, lambda_fc: float, lambda_freq: float,
                 lambda_delta: float, lambda_corr: float, lambda_local_corr: float,
                 huber_delta: float = 1.0, horizon_weight_start: float = 1.,
                 horizon_weight_end: float = 1.5, local_corr_window: int = 16,
                 local_corr_stride: int = 8, segmented: bool = False):
        super().__init__()
        self.segmented = bool(segmented)
        self.weights = dict(rec=lambda_rec, fc=lambda_fc, freq=lambda_freq,
                            delta=lambda_delta, corr=lambda_corr,
                            local_corr=lambda_local_corr)
        if any(not math.isfinite(v) or v <= 0 for v in self.weights.values()):
            raise ValueError('不确定性权重的初始值必须为正且有限')
        self.log_variances = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(-math.log(2 * weight), dtype=torch.float32))
            for name, weight in self.weights.items()})
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError('huber_delta 必须为正且有限')
        self.huber_delta = float(huber_delta)
        if any(not math.isfinite(v) or v <= 0 for v in (horizon_weight_start, horizon_weight_end)):
            raise ValueError('horizon 权重必须为正且有限')
        if not 3 <= local_corr_window <= 32 or not 1 <= local_corr_stride <= local_corr_window:
            raise ValueError('local_corr_window/stride 必须形成有效的H32时间相关窗口')
        self.horizon_weight_start, self.horizon_weight_end = horizon_weight_start, horizon_weight_end
        self.local_corr_window, self.local_corr_stride = local_corr_window, local_corr_stride

    def get_loss_weights(self) -> dict:
        return {name: float((0.5 * torch.exp(-value.detach())).cpu())
                for name, value in self.log_variances.items()}

    def _segmented_freq(self, pred: torch.Tensor, target: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
        """分段谱约束：H1–16 rFFT 幅值 L1，H17–32 幅值 L1 + PSD 形状 L1。

        PSD 形状 L1 是相位不变统计量（口径同 forecast_metrics.psd_shape_pcc），
        替代长程逐点波形约束；倍数 10 来自 SEGMENT_PROFILES['freq'] 长程档。
        """
        terms = []
        for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['freq']):
            term = frequency_l1(pred[..., a:b], target[..., a:b], mask[:, a:b])
            if a == SEGMENT_BOUNDS[-1][0]:
                term = term + psd_shape_l1(pred[..., a:b], target[..., a:b])
            terms.append(mult * term)
        return torch.stack(terms).sum()

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor, context_last: torch.Tensor) -> tuple:
        if pred.ndim != 3 or pred.shape != target.shape:
            raise ValueError('预测和目标必须同为 [B,F,H]')
        if mask.shape != (pred.shape[0], pred.shape[-1]):
            raise ValueError('future mask 必须为 [B,H]')
        if self.segmented:
            if pred.shape[-1] != 32:
                raise ValueError('分段损失需要 H32')
            seg_w = _segment_weight_vector('rec', pred.device, pred.dtype)
            raw = dict(
                rec=masked_l1(pred, target, mask, horizon_weights=seg_w),
                fc=torch.stack([
                    mult * fc_mse(pred[..., a:b], target[..., a:b], mask[:, a:b])
                    for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['fc'])]).sum(),
                freq=self._segmented_freq(pred, target, mask))
        else:
            weights = None
            if (self.horizon_weight_start, self.horizon_weight_end) != (1., 1.):
                weights = torch.linspace(self.horizon_weight_start, self.horizon_weight_end,
                                         pred.shape[-1], device=pred.device, dtype=pred.dtype)
            raw = dict(rec=masked_l1(pred, target, mask, horizon_weights=weights),
                       fc=fc_mse(pred, target, mask),
                       freq=frequency_l1(pred, target, mask))
        valid = (mask > 0).any()
        complete = complete_sequence_mask(mask, pred.shape[-1]).any()
        total = pred.sum() * 0.0
        if self.segmented:
            hub, w3 = _temporal_difference_elements(
                pred.float(), target.float(), mask, context_last.float(), self.huber_delta)
            f = pred.shape[1]
            raw['delta'] = torch.stack([
                mult * (hub[..., a:b] * w3[..., a:b]).sum()
                / (w3[..., a:b].sum().clamp_min(1e-8) * f)
                for (a, b), mult in zip(SEGMENT_BOUNDS, SEGMENT_PROFILES['delta'])]).sum()
        else:
            raw['delta'] = temporal_difference_huber(
                pred.float(), target.float(), mask, context_last.float(), self.huber_delta)
        raw['corr'], corr_valid = _temporal_pcc_loss_with_valid(pred, target, mask)
        if pred.shape[-1] != 32:
            raise ValueError('局部时间 PCC 需要 H32')
        local_losses, local_valids = [], []
        for s in range(0, 33-self.local_corr_window, self.local_corr_stride):
            loss, window_valid = _temporal_pcc_loss_with_valid(
                pred[..., s:s+self.local_corr_window],
                target[..., s:s+self.local_corr_window],
                mask[:, s:s+self.local_corr_window])
            local_losses.append(loss)
            local_valids.append(window_valid)
        raw['local_corr'] = torch.stack(local_losses).mean()
        active = {'rec': valid, 'fc': complete, 'freq': complete,
                  'delta': valid, 'corr': corr_valid.any(),
                  'local_corr': torch.stack(local_valids).any()}
        for name, value in raw.items():
            s = self.log_variances[name]
            # 设备端门控复刻 Python if：未激活项及其对数方差梯度都为零。
            gated_value = torch.where(active[name], value, torch.zeros_like(value))
            gate = active[name].to(s.dtype)
            total = total + .5 * (torch.exp(-s) * gated_value + s * gate)
        stats = {f'loss_{key}': value.detach() for key, value in raw.items()}
        stats['loss_total'] = total.detach()
        return total, stats


class QuantileLoss(nn.Module):
    """概率预测变体的分位数（pinball）损失，替代 ForecastFidelityLoss。

    ``pred [B,F,H,Q]``、``target [B,F,H]``、``mask [B,H]``。无学习权重
    （``state_dict()`` 为空），中位数 0.5 须在 quantiles 中。按 mask 有效元素
    归一（口径同 masked_l1），再在 Q 上平均。``context_last`` 仅为接口兼容。

    ``segmented_fidelity=True`` 启用治本口径（默认 False 逐位等价）：长程
    H17–32 去掉拉平中位数的 q50 pinball，改在中位数上加 P0-A 长程剖面的
    谱/FC/差分/相关保真项（固定系数，无参数，保旧训练状态续训兼容）；
    H1–16 三分位 pinball 保持，端点 q10/q90 全 H32 保持以维持区间校准。
    """

    def __init__(self, quantiles=(0.1, 0.5, 0.9), segmented_fidelity: bool = False,
                 lambda_freq: float = 0.02, lambda_fc: float = 0.02,
                 lambda_delta: float = 0.3, lambda_corr: float = 0.2,
                 lambda_local_corr: float = 0.03, huber_delta: float = 1.0,
                 local_corr_window: int = 16, local_corr_stride: int = 8):
        super().__init__()
        qs = tuple(float(q) for q in quantiles)
        if not all(0.0 < q < 1.0 for q in qs):
            raise ValueError('quantiles 必须位于 (0,1)')
        if 0.5 not in qs:
            raise ValueError('quantiles 必须包含中位数 0.5')
        self.quantiles = qs
        self.register_buffer('levels', torch.tensor(qs), persistent=False)
        self.segmented_fidelity = bool(segmented_fidelity)
        self.fidelity_weights = dict(freq=lambda_freq, fc=lambda_fc, delta=lambda_delta,
                                     corr=lambda_corr, local_corr=lambda_local_corr)
        if any(not math.isfinite(v) or v < 0 for v in self.fidelity_weights.values()):
            raise ValueError('分段保真系数必须非负且有限（0 供消融）')
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError('huber_delta 必须为正且有限')
        if not 3 <= local_corr_window <= 32 or not 1 <= local_corr_stride <= local_corr_window:
            raise ValueError('local_corr_window/stride 必须形成有效的H32时间相关窗口')
        self.huber_delta = float(huber_delta)
        self.local_corr_window = int(local_corr_window)
        self.local_corr_stride = int(local_corr_stride)

    def get_loss_weights(self) -> dict:
        return {}

    def _segmented_fidelity(self, pred, target, mask, context_last, pinball, w,
                            per_q, stats) -> torch.Tensor:
        """长程去 q50 pinball + 中位数谱/FC 保真；边界门控复刻 ForecastFidelityLoss。"""
        i50 = self.quantiles.index(0.5)
        outer = [i for i in range(len(self.quantiles)) if i != i50]
        f = pred.shape[1]

        def seg_pb(idx, a, b):
            ww = w[..., a:b, 0]
            return (pinball[..., a:b, idx] * ww).sum() / (ww.sum().clamp_min(1e-8) * f)

        used = per_q[outer].mean() + 0.5 * seg_pb(i50, 0, 16)
        m = pred[..., i50]
        a, b = SEGMENT_BOUNDS[-1]
        raw = dict(
            freq=frequency_l1(m[..., a:b], target[..., a:b], mask[:, a:b])
            + psd_shape_l1(m[..., a:b], target[..., a:b]),
            fc=fc_mse(m[..., a:b], target[..., a:b], mask[:, a:b]))
        hub, w3 = _temporal_difference_elements(m, target, mask, context_last, self.huber_delta)
        raw['delta'] = (hub[..., a:b] * w3[..., a:b]).sum() / (
            w3[..., a:b].sum().clamp_min(1e-8) * f)
        raw['corr'], corr_valid = _temporal_pcc_loss_with_valid(m, target, mask)
        win, stride = self.local_corr_window, self.local_corr_stride
        local_losses, local_valids = [], []
        for s in range(0, 33-win, stride):
            loss, window_valid = _temporal_pcc_loss_with_valid(
                m[..., s:s+win], target[..., s:s+win], mask[:, s:s+win])
            local_losses.append(loss)
            local_valids.append(window_valid)
        raw['local_corr'] = torch.stack(local_losses).mean()

        valid = (mask > 0).any()
        complete = complete_sequence_mask(mask, 32).any()
        active = {'freq': complete, 'fc': complete, 'delta': valid,
                  'corr': corr_valid.any(),
                  'local_corr': torch.stack(local_valids).any()}
        mult = {'freq': SEGMENT_PROFILES['freq'][-1], 'fc': SEGMENT_PROFILES['fc'][-1],
                'delta': SEGMENT_PROFILES['delta'][-1], 'corr': 1.0, 'local_corr': 1.0}
        fid = pred.sum() * 0.0
        for name, value in raw.items():
            gated_value = torch.where(active[name], value, torch.zeros_like(value))
            fid = fid + self.fidelity_weights[name] * mult[name] * gated_value
        stats['loss_pinball_used'] = used.detach()
        stats.update({f'loss_fid_{k}': v.detach() for k, v in raw.items()})
        stats['loss_fid'] = fid.detach()
        return used + fid

    def forward(self, pred, target, mask, context_last) -> tuple:
        qn = len(self.quantiles)
        if pred.ndim != 4 or pred.shape[-1] != qn:
            raise ValueError(f'QuantileLoss 期望 pred [B,F,H,{qn}]，收到 {tuple(pred.shape)}')
        if tuple(target.shape) != tuple(pred.shape[:3]):
            raise ValueError('target 须与 pred 的 [B,F,H] 一致')
        pred = pred.float()
        target = target.float()
        e = target.unsqueeze(-1) - pred                       # [B,F,H,Q]
        levels = self.levels.to(pred.device).view(1, 1, 1, qn)
        pinball = torch.maximum(levels * e, (levels - 1.0) * e)
        w = (pred.new_ones(pred.shape[0], 1, pred.shape[2], 1) if mask is None
             else mask.to(pred.dtype)[:, None, :, None])
        denom = w.sum().clamp_min(1e-8) * pred.shape[1]
        per_q = (pinball * w).sum(dim=(0, 1, 2)) / denom      # [Q]
        total = per_q.mean()
        stats = {f'loss_pinball_q{int(round(q * 100))}': per_q[i].detach()
                 for i, q in enumerate(self.quantiles)}
        stats['loss_pinball'] = total.detach()
        if self.segmented_fidelity:
            if pred.shape[2] != 32:
                raise ValueError('分段保真需要 H32')
            if mask is None:
                mask = pred.new_ones(pred.shape[0], pred.shape[2])
            if context_last is not None:
                context_last = context_last.float()
            total = self._segmented_fidelity(pred, target, mask, context_last,
                                             pinball, w, per_q, stats)
        stats['loss_total'] = total.detach()
        return total, stats
