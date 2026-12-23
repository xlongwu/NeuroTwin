# coding=utf-8
"""两阶段概率预测损失：FP32 Woodbury 精确 NLL、Energy Score、Variogram Score 与七项保真目标。"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from train.losses import ForecastFidelityLoss, _get_triu_indices, _valid_horizon_mask
from train.paired_horizon import FIT_LAGS, paired_horizon_log_scores, subject_lag_scores, mean_lag_score


def low_rank_gaussian_nll_per_horizon(
    pred_mean: torch.Tensor,
    target: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    *,
    per_dim: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 Woodbury 恒等式 + r×r Cholesky 计算逐样本逐时距精确多元高斯 NLL。

    Args:
        pred_mean: [B, F, H]
        target:    [B, F, H]
        L:         [B, H, F, r]
        sigma:     [B, H, F] (> 0)
    Returns:
        (nll_bh [B, H], mahalanobis_per_dim_bh [B, H])
    """
    if pred_mean.ndim != 3 or pred_mean.shape != target.shape:
        raise ValueError(
            f'pred_mean/target 期望同形 [B, F, H]，收到 {tuple(pred_mean.shape)} vs {tuple(target.shape)}'
        )
    b, f, h = pred_mean.shape
    if L.ndim != 4 or L.shape[:3] != (b, h, f):
        raise ValueError(f'L 期望 [B={b}, H={h}, F={f}, r]，收到 {tuple(L.shape)}')
    if sigma.shape != (b, h, f):
        raise ValueError(f'sigma 期望 [B={b}, H={h}, F={f}]，收到 {tuple(sigma.shape)}')
    r = L.shape[3]

    with torch.autocast(device_type=pred_mean.device.type, enabled=False):
        e = (target.float() - pred_mean.float()).transpose(1, 2)  # [B, H, F]
        Lf = L.float()
        sig = sigma.float().clamp_min(eps)
        inv_sig = sig.reciprocal()
        ew = e * inv_sig  # [B, H, F]
        lw = Lf * inv_sig.unsqueeze(-1)  # [B, H, F, r]

        eye_r = torch.eye(r, device=Lf.device, dtype=torch.float32)
        M = eye_r + torch.matmul(lw.transpose(-1, -2), lw)  # [B, H, r, r]
        M = 0.5 * (M + M.transpose(-1, -2))
        C = torch.linalg.cholesky(M)  # [B, H, r, r]

        logdet_d = 2.0 * sig.log().sum(dim=-1)
        logdet_m = 2.0 * torch.diagonal(C, dim1=-2, dim2=-1).log().sum(dim=-1)
        logdet = logdet_d + logdet_m

        g = torch.matmul(lw.transpose(-1, -2), ew.unsqueeze(-1))  # [B, H, r, 1]
        w = torch.linalg.solve_triangular(C, g, upper=False)  # [B, H, r, 1]
        quad = (ew.square().sum(dim=-1) - w.squeeze(-1).square().sum(dim=-1)).clamp_min(0.0)

        nll = 0.5 * (float(f) * math.log(2.0 * math.pi) + logdet + quad)
        if per_dim:
            nll = nll / float(f)
        mahal_per_dim = quad / float(f)
    return nll, mahal_per_dim


def low_rank_gaussian_nll(
    pred_mean: torch.Tensor,
    target: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    per_dim: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Woodbury + r×r Cholesky 精确多元高斯 NLL，按有效 (B, H) 求均值。"""
    nll_bh, _ = low_rank_gaussian_nll_per_horizon(
        pred_mean, target, L, sigma, per_dim=per_dim, eps=eps
    )
    b, _, h = pred_mean.shape
    valid = _valid_horizon_mask(mask, b, h, pred_mean.device)
    if not valid.any():
        return nll_bh.sum() * 0.0
    w = valid.to(nll_bh.dtype)
    return (nll_bh * w).sum() / w.sum().clamp_min(1.0)


def crps_per_horizon(
    samples: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """无偏 S(S-1) 经验 CRPS [B, H]，逐 (B, F, H) 计算后跨 ROI 求均值。"""
    if samples.ndim != 4:
        raise ValueError(f'samples 期望 [B, S, F, H]，收到 {tuple(samples.shape)}')
    b, s_num, f, h = samples.shape
    if s_num < 2:
        raise ValueError(f'无偏 CRPS 至少需要 S >= 2 个样本，收到 {s_num}')
    if target.shape != (b, f, h):
        raise ValueError(f'target 期望 [B={b}, F={f}, H={h}]，收到 {tuple(target.shape)}')
    with torch.autocast(device_type=samples.device.type, enabled=False):
        samp = samples.float()
        tgt = target.float()
        term1 = (samp - tgt.unsqueeze(1)).abs().mean(dim=1)  # [B, F, H]
        # Exact identity: sum_{s != s'} |x_s - x_{s'}| / (2 S (S - 1))
        #               = sum_{k=0}^{S-1} (2k - S + 1) x_(k) / (S (S - 1))
        sorted_x, _ = torch.sort(samp, dim=1)
        coeff = (2.0 * torch.arange(s_num, device=samp.device, dtype=torch.float32) - float(s_num - 1))
        term2 = (sorted_x * coeff.view(1, s_num, 1, 1)).sum(dim=1) / float(s_num * (s_num - 1))
        return (term1 - term2).mean(dim=1)  # [B, H]


def energy_score_per_horizon(
    samples: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """逐 (B, H) 无偏 Energy Score [B, H]（范数 sqrt(||.||_2^2 + eps) / sqrt(F)）。"""
    if samples.ndim != 4:
        raise ValueError(f'samples 期望 [B, S, F, H]，收到 {tuple(samples.shape)}')
    b, s_num, f, h = samples.shape
    if s_num < 2:
        raise ValueError(f'无偏 Energy Score 至少需要 S >= 2 个样本，收到 {s_num}')
    if target.shape != (b, f, h):
        raise ValueError(f'target 期望 [B={b}, F={f}, H={h}]，收到 {tuple(target.shape)}')

    inv_sqrt_f = 1.0 / math.sqrt(float(f))
    with torch.autocast(device_type=samples.device.type, enabled=False):
        samp = samples.float()
        tgt = target.float()
        diff_y = samp - tgt.unsqueeze(1)  # [B, S, F, H]
        term1 = torch.sqrt(diff_y.square().sum(dim=2) + eps).mean(dim=1) * inv_sqrt_f  # [B, H]

        x = samp.permute(0, 3, 1, 2)  # [B, H, S, F]
        iu = _get_triu_indices(s_num, samp.device)
        diff_xx = x[:, :, iu[0], :] - x[:, :, iu[1], :]  # [B, H, S*(S-1)/2, F]
        pair_dist = torch.sqrt(diff_xx.square().sum(dim=-1) + eps).mean(dim=-1) * inv_sqrt_f
        return term1 - 0.5 * pair_dist


def energy_score_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """无偏 S(S-1) 成对距离估计的 Energy Score 损失。"""
    es_bh = energy_score_per_horizon(samples, target, eps=eps)
    b, _, _, h = samples.shape
    valid = _valid_horizon_mask(mask, b, h, samples.device)
    if not valid.any():
        return es_bh.sum() * 0.0
    w = valid.to(es_bh.dtype)
    return (es_bh * w).sum() / w.sum().clamp_min(1.0)


def _spatial_variogram_chunk(
    xs_chunk: torch.Tensor,
    xt_chunk: torch.Tensor,
    iu0: torch.Tensor,
    iu1: torch.Tensor,
    p: float,
    eps: float,
) -> torch.Tensor:
    diff_s = xs_chunk[:, :, :, iu0] - xs_chunk[:, :, :, iu1]  # [B, Hc, S, P_f]
    vs_s = (diff_s.square() + eps).pow(0.5 * p).mean(dim=2)
    diff_t = xt_chunk[:, :, iu0] - xt_chunk[:, :, iu1]  # [B, Hc, P_f]
    vs_t = (diff_t.square() + eps).pow(0.5 * p)
    return (vs_t - vs_s).square().mean(dim=-1)  # [B, Hc]


def temporal_variogram_pairs(samples: torch.Tensor, target: torch.Tensor,
                             mask: Optional[torch.Tensor] = None, *, p: float = 0.5,
                             eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """原时间 VS 的逐 anchor、逐时距对误差及有效掩码。"""
    b, _, f, h = samples.shape
    if target.shape != (b, f, h):
        raise ValueError('target 与 samples 不对齐')
    valid = _valid_horizon_mask(mask, b, h, samples.device)
    with torch.autocast(device_type=samples.device.type, enabled=False):
        samp, tgt = samples.float(), target.float()
        hu0, hu1 = _get_triu_indices(h, samp.device)
        diff_ts = samp[:, :, :, hu0] - samp[:, :, :, hu1]
        vs_ts = (diff_ts.square() + eps).pow(0.5 * p).mean(dim=1)
        diff_tt = tgt[:, :, hu0] - tgt[:, :, hu1]
        vs_tt = (diff_tt.square() + eps).pow(0.5 * p)
        pair_err = (vs_tt - vs_ts).square().mean(dim=1)
        return pair_err, valid[:, hu0] & valid[:, hu1]


def variogram_score_components(
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    p: float = 0.5,
    eps: float = 1e-8,
    spatial_chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """分别计算跨 ROI 空间 Variogram Score 与跨时距时间 Variogram Score。

    Returns:
        (vs_spatial_scalar, vs_temporal_scalar, vs_spatial_bh [B, H], vs_temporal_b [B])
    """
    if samples.ndim != 4:
        raise ValueError(f'samples 期望 [B, S, F, H]，收到 {tuple(samples.shape)}')
    b, _, f, h = samples.shape
    if target.shape != (b, f, h):
        raise ValueError(f'target 期望 [B={b}, F={f}, H={h}]，收到 {tuple(target.shape)}')
    if p <= 0.0:
        raise ValueError(f'Variogram order p 必须 > 0，收到 {p}')
    valid = _valid_horizon_mask(mask, b, h, samples.device)

    with torch.autocast(device_type=samples.device.type, enabled=False):
        samp = samples.float()
        tgt = target.float()

        # 1. 跨 ROI 空间 Variogram Score
        if f >= 2:
            iu = _get_triu_indices(f, samp.device)
            iu0, iu1 = iu[0], iu[1]
            xs = samp.permute(0, 3, 1, 2)  # [B, H, S, F]
            xt = tgt.permute(0, 2, 1)  # [B, H, F]
            chunk = max(1, int(spatial_chunk_size))
            use_ckpt = torch.is_grad_enabled() and samp.requires_grad and h > chunk and f > 16
            spatial_chunks = []
            for h0 in range(0, h, chunk):
                h1 = min(h, h0 + chunk)
                if use_ckpt:
                    part = checkpoint(
                        _spatial_variogram_chunk,
                        xs[:, h0:h1],
                        xt[:, h0:h1],
                        iu0,
                        iu1,
                        p,
                        eps,
                        use_reentrant=False,
                    )
                else:
                    part = _spatial_variogram_chunk(xs[:, h0:h1], xt[:, h0:h1], iu0, iu1, p, eps)
                spatial_chunks.append(part)
            vs_spatial_bh = torch.cat(spatial_chunks, dim=1)  # [B, H]
            if valid.any():
                w_sp = valid.to(vs_spatial_bh.dtype)
                vs_spatial = (vs_spatial_bh * w_sp).sum() / w_sp.sum().clamp_min(1.0)
            else:
                vs_spatial = vs_spatial_bh.sum() * 0.0
        else:
            vs_spatial_bh = samp.new_zeros((b, h))
            vs_spatial = samp.sum() * 0.0

        # 2. 跨时距时间 Variogram Score
        if h >= 2:
            pair_err, pair_valid = temporal_variogram_pairs(samp, tgt, mask, p=p, eps=eps)
            w_tp = pair_valid.to(pair_err.dtype)
            if pair_valid.any():
                vs_temporal = (pair_err * w_tp).sum() / w_tp.sum().clamp_min(1.0)
            else:
                vs_temporal = pair_err.sum() * 0.0
            row_cnt = w_tp.sum(dim=1)
            vs_temporal_b = torch.where(
                row_cnt > 0,
                (pair_err * w_tp).sum(dim=1) / row_cnt.clamp_min(1.0),
                pair_err.new_full((b,), float('nan')),
            )
        else:
            vs_temporal = samp.sum() * 0.0
            vs_temporal_b = samp.new_full((b,), float('nan'))

    return vs_spatial, vs_temporal, vs_spatial_bh, vs_temporal_b


def variogram_score_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    p: float = 0.5,
    eps: float = 1e-8,
    spatial_weight: float = 1.0,
    temporal_weight: float = 1.0,
    spatial_chunk_size: int = 8,
) -> torch.Tensor:
    """Variogram Score (p=0.5)：等权组合跨 ROI 空间项与跨时距时间项。"""
    w_s = float(spatial_weight)
    w_t = float(temporal_weight)
    if w_s < 0.0 or w_t < 0.0 or (w_s + w_t) <= 0.0:
        raise ValueError(f'spatial_weight/temporal_weight 非法: {(w_s, w_t)}')
    vs_sp, vs_tp, _, _ = variogram_score_components(
        samples,
        target,
        mask=mask,
        p=p,
        eps=eps,
        spatial_chunk_size=spatial_chunk_size,
    )
    return (w_s * vs_sp + w_t * vs_tp) / (w_s + w_t)


class ProbabilisticForecastLoss(nn.Module):
    """两阶段概率预测复合损失：七项保真损失 + Woodbury NLL + Energy Score + Variogram Score。"""

    def __init__(
        self,
        fidelity_loss_kwargs: dict,
        *,
        tr_seconds: float = 2.0,
        lambda_fidelity: float = 1.0,
        lambda_nll: float = 0.5,
        lambda_pls: float = 0.0,
        lambda_es: float = 1.0,
        lambda_vs: float = 1.0,
        vs_order: float = 0.5,
        vs_spatial_weight: float = 1.0,
        vs_temporal_weight: float = 1.0,
        lambda_loop_ds: float = 0.0,
        sample_fidelity_count: int = 6,
        eps: float = 1e-8,
    ):
        super().__init__()
        if float(lambda_loop_ds) < 0.0:
            raise ValueError(f'lambda_loop_ds 必须 >= 0，收到 {lambda_loop_ds}')
        if int(sample_fidelity_count) < 1:
            raise ValueError(f'sample_fidelity_count 必须 >= 1，收到 {sample_fidelity_count}')
        self.lambda_fidelity = float(lambda_fidelity)
        if not math.isfinite(lambda_pls) or lambda_pls < 0:
            raise ValueError('lambda_pls 必须为有限非负数')
        self.lambda_nll = float(lambda_nll)
        self.lambda_pls = float(lambda_pls)
        self.lambda_es = float(lambda_es)
        self.lambda_vs = float(lambda_vs)
        self.vs_order = float(vs_order)
        self.vs_spatial_weight = float(vs_spatial_weight)
        self.vs_temporal_weight = float(vs_temporal_weight)
        self.lambda_loop_ds = float(lambda_loop_ds)
        self.sample_fidelity_count = int(sample_fidelity_count)
        self.eps = float(eps)
        self.fidelity_loss = ForecastFidelityLoss(
            **fidelity_loss_kwargs,
            tr_seconds=tr_seconds,
        )

    def get_loss_weights(self) -> dict:
        weights = dict(self.fidelity_loss.get_loss_weights())
        weights['fidelity_scale'] = self.lambda_fidelity
        weights['nll'] = self.lambda_nll
        if self.lambda_pls > 0:
            weights['pls'] = self.lambda_pls
        weights['es'] = self.lambda_es
        weights['vs'] = self.lambda_vs
        weights['loop_ds'] = self.lambda_loop_ds
        return weights

    def forward(
        self,
        mu: torch.Tensor,
        L: torch.Tensor,
        sigma: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        context_last: torch.Tensor,
        history_tail: torch.Tensor,
        *,
        samples: Optional[torch.Tensor] = None,
        samples_fidelity: Optional[torch.Tensor] = None,
        loop_preds: Optional[list[torch.Tensor]] = None,
        rho_z: Optional[torch.Tensor] = None,
        rho_u: Optional[torch.Tensor] = None,
        omega_z: Optional[torch.Tensor] = None,
        omega_u: Optional[torch.Tensor] = None,
        subject_index: Optional[torch.Tensor] = None,
        paired_scores: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict]:
        if samples is None:
            raise ValueError('概率预测损失需要传入重参数采样 trajectories (samples)')
        fid_src = samples_fidelity if samples_fidelity is not None else samples
        s_sub = min(self.sample_fidelity_count, fid_src.shape[1])
        fidelity_total, fidelity_stats = self.fidelity_loss(
            mu, target, mask, context_last, history_tail=history_tail,
            samples=fid_src[:, :s_sub],
        )
        nll_raw = low_rank_gaussian_nll(mu, target, L, sigma, mask=mask, per_dim=False)
        nll_per_dim = nll_raw / float(mu.shape[1])
        es = energy_score_loss(samples, target, mask=mask, eps=self.eps)
        vs_sp, vs_tp, _, _ = variogram_score_components(
            samples, target, mask=mask, p=self.vs_order, eps=self.eps
        )
        denom = self.vs_spatial_weight + self.vs_temporal_weight
        vs = (self.vs_spatial_weight * vs_sp + self.vs_temporal_weight * vs_tp) / denom

        total = (
            self.lambda_fidelity * fidelity_total.float()
            + self.lambda_nll * nll_per_dim
            + self.lambda_es * es
            + self.lambda_vs * vs
        )
        pls = total.new_zeros(())
        if self.lambda_pls > 0:
            if paired_scores is None:
                if rho_z is None or rho_u is None or omega_z is None:
                    raise ValueError('PLS 需要 rho_z、rho_u 与 omega_z')
                pls_aux = {'L': L, 'sigma': sigma, 'rho_z': rho_z,
                           'rho_u': rho_u, 'omega_z': omega_z}
                if omega_u is not None:
                    pls_aux['omega_u'] = omega_u
                paired_scores = paired_horizon_log_scores(mu, target, pls_aux, mask)
            sums, counts = paired_scores
            if sums.shape != (mu.shape[0], len(FIT_LAGS)) or counts.shape != sums.shape:
                raise ValueError('PLS 损失需要 [B,3] 的拟合 lag 分数和有效配对数')
            if counts.any():
                if subject_index is None:
                    subject_index = torch.arange(mu.shape[0], device=mu.device)
                pls = mean_lag_score(subject_lag_scores(sums, counts, subject_index))
                total = total + self.lambda_pls * pls
        loop_ds = total.new_zeros(())
        if loop_preds and self.lambda_loop_ds > 0.0:
            n_inter = len(loop_preds)
            denom_w = float(n_inter * (n_inter + 1)) / 2.0
            for idx, pred_k in enumerate(loop_preds):
                w_k = float(idx + 1) / denom_w
                step_fid, _ = self.fidelity_loss(
                    pred_k, target, mask, context_last,
                    history_tail=history_tail,
                    mean_only=True,
                    detach_uncertainty=True,
                )
                loop_ds = loop_ds + w_k * step_fid.float()
            total = total + self.lambda_loop_ds * loop_ds
        stats = {
            **fidelity_stats,
            'loss_fidelity': fidelity_total.detach(),
            'loss_nll_raw': nll_raw.detach(),
            'loss_nll': nll_per_dim.detach(),
            'loss_es': es.detach(),
            'loss_vs': vs.detach(),
            'loss_vs_spatial': vs_sp.detach(),
            'loss_vs_temporal': vs_tp.detach(),
            'loss_loop_ds': loop_ds.detach(),
            'loss_total': total.detach(),
        }
        if self.lambda_pls > 0:
            stats['loss_pls'] = pls.detach()
        return total, stats


_NORMED_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_Z_90 = 1.6448536269514722


@torch.no_grad()
def compute_probabilistic_horizon_metrics(
    mu: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """计算验证与测试共用的逐时距与样本级联合概率校准指标。

    Returns:
        horizon_dict: {name: [B, H]}（无效步置 NaN）
        sample_dict:  {name: [B]}（如 vs_temporal、vs_total、residual_acf1_err）
    """
    if mu.ndim != 3 or mu.shape != target.shape:
        raise ValueError(f'mu/target 期望同形 [B, F, H]，收到 {tuple(mu.shape)} vs {tuple(target.shape)}')
    b, f, h = mu.shape
    if samples.ndim != 4 or samples.shape[0] != b or samples.shape[2:] != (f, h):
        raise ValueError(f'samples 期望 [B={b}, S, F={f}, H={h}]，收到 {tuple(samples.shape)}')
    valid = _valid_horizon_mask(mask, b, h, mu.device)

    with torch.autocast(device_type=mu.device.type, enabled=False):
        mu_f = mu.float()
        tgt_f = target.float()
        L_f = L.float()
        sig_f = sigma.float()
        samp_f = samples.float()

        nll_per_dim, mahal_per_dim = low_rank_gaussian_nll_per_horizon(
            mu_f, tgt_f, L_f, sig_f, per_dim=True
        )
        es_bh = energy_score_per_horizon(samp_f, tgt_f, eps=1e-8)
        crps_bh = crps_per_horizon(samp_f, tgt_f)
        _, _, vs_sp_bh, vs_tp_b = variogram_score_components(
            samp_f, tgt_f, mask=mask, p=0.5, eps=1e-8
        )

        qs = torch.tensor(_NORMED_QUANTILES, device=samp_f.device, dtype=torch.float32)
        q_vals = torch.quantile(samp_f, qs, dim=1)  # [7, B, F, H]
        err = tgt_f.unsqueeze(0) - q_vals
        q_col = qs.view(len(_NORMED_QUANTILES), 1, 1, 1)
        pinball_bh = torch.maximum(q_col * err, (q_col - 1.0) * err).mean(dim=(0, 2))

        horizon_out: dict[str, torch.Tensor] = {
            'nll': nll_per_dim,
            'mahalanobis_ratio': mahal_per_dim,
            'crps': crps_bh,
            'energy_score': es_bh,
            'vs_spatial': vs_sp_bh,
            'pinball': pinball_bh,
        }
        for level, alpha, lo_idx, hi_idx in (
            ('50', 0.50, 2, 4),
            ('80', 0.20, 1, 5),
            ('90', 0.10, 0, 6),
        ):
            lo = q_vals[lo_idx]
            hi = q_vals[hi_idx]
            width = hi - lo
            cov = ((tgt_f >= lo) & (tgt_f <= hi)).float()
            inter = width + (2.0 / alpha) * (lo - tgt_f).clamp_min(0.0) + (2.0 / alpha) * (tgt_f - hi).clamp_min(0.0)
            horizon_out[f'coverage_{level}'] = cov.mean(dim=1)
            horizon_out[f'width_{level}'] = width.mean(dim=1)
            horizon_out[f'interval_score_{level}'] = inter.mean(dim=1)

        lr_var = L_f.square().sum(dim=-1)  # [B, H, F]
        diag_var = sig_f.square()  # [B, H, F]
        tot_var = (lr_var + diag_var).transpose(1, 2)  # [B, F, H]
        std_tot = tot_var.clamp_min(1e-12).sqrt()
        g_lo = mu_f - _Z_90 * std_tot
        g_hi = mu_f + _Z_90 * std_tot
        horizon_out['gauss_coverage_90'] = ((tgt_f >= g_lo) & (tgt_f <= g_hi)).float().mean(dim=1)
        horizon_out['gauss_width_90'] = (2.0 * _Z_90 * std_tot).mean(dim=1)
        horizon_out['low_rank_var_ratio'] = (
            lr_var.sum(dim=-1) / (lr_var.sum(dim=-1) + diag_var.sum(dim=-1)).clamp_min(1e-12)
        )
        horizon_out['pred_std'] = std_tot.mean(dim=1)

        masked_horizon = {
            k: v.masked_fill(~valid, float('nan'))
            for k, v in horizon_out.items()
        }

        complete = valid.all(dim=-1)
        vs_sp_mean = torch.where(complete, vs_sp_bh.mean(dim=-1), vs_sp_bh.new_full((b,), float('nan')))
        vs_total = 0.5 * (vs_sp_mean + vs_tp_b)

        # 残差跨时距滞后1自相关对比（仅完整窗）
        res_t = tgt_f - mu_f  # [B, F, H]
        res_s = samp_f - mu_f.unsqueeze(1)  # [B, S, F, H]
        if h >= 2:
            rt_c = res_t - res_t.mean(dim=-1, keepdim=True)
            rs_c = res_s - res_s.mean(dim=-1, keepdim=True)
            acf_t = (rt_c[..., 1:] * rt_c[..., :-1]).sum(dim=-1) / rt_c.square().sum(dim=-1).clamp_min(1e-8)
            acf_s = (rs_c[..., 1:] * rs_c[..., :-1]).sum(dim=-1) / rs_c.square().sum(dim=-1).clamp_min(1e-8)
            acf_t_b = acf_t.mean(dim=-1)  # [B]
            acf_s_b = acf_s.mean(dim=(1, 2))  # [B]
            acf_err_b = (acf_s_b - acf_t_b).abs()
        else:
            acf_t_b = mu_f.new_full((b,), float('nan'))
            acf_s_b = mu_f.new_full((b,), float('nan'))
            acf_err_b = mu_f.new_full((b,), float('nan'))

        sample_out = {
            'vs_temporal': vs_tp_b.masked_fill(~complete, float('nan')),
            'vs_spatial': vs_sp_mean.masked_fill(~complete, float('nan')),
            'variogram_score': vs_total.masked_fill(~complete, float('nan')),
            'residual_acf1_true': acf_t_b.masked_fill(~complete, float('nan')),
            'residual_acf1_sample': acf_s_b.masked_fill(~complete, float('nan')),
            'residual_acf1_error': acf_err_b.masked_fill(~complete, float('nan')),
        }
    return masked_horizon, sample_out
