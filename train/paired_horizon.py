"""Exact paired-horizon Gaussian log score via block whitening and rank-2r Woodbury."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch.utils.checkpoint import checkpoint

from models.temporal_calibration import FIT_LAGS, HELD_OUT_LAGS, lag_kernel
from train.losses import _valid_horizon_mask


def _pair_nll(eh, et, Lh, Lt, sh, st, k, b):
    """One independently whitened E block per ROI, then a 2r Cholesky solve."""
    # U = [Lh,0; Lt*k,Lt*sqrt(1-k^2)]. Whiten both residual and U by chol(E).
    U_h = torch.cat((Lh, torch.zeros_like(Lh)), dim=-1) / sh.unsqueeze(-1)
    U_t = torch.cat((Lt * k.unsqueeze(-2), Lt * (1 - k.square()).sqrt().unsqueeze(-2)),
                    dim=-1) / st.unsqueeze(-1)
    scale = (1 - b.square()).sqrt()
    eh = eh / sh
    et = (et / st - b * eh) / scale
    U_t = (U_t - b.unsqueeze(-1) * U_h) / scale.unsqueeze(-1)
    U = torch.cat((U_h, U_t), dim=-2)
    e = torch.cat((eh, et), dim=-1).unsqueeze(-1)
    W = U.mT @ U + torch.eye(U.shape[-1], device=U.device, dtype=U.dtype)
    R = torch.linalg.cholesky(W)
    v = U.mT @ e
    x = torch.cholesky_solve(v, R)
    # Equivalent to e'E^-1e - v'W^-1v, avoiding cancellation for small sigma.
    quad = (e - U @ x).square().sum(dim=(-1, -2)) + x.square().sum(dim=(-1, -2))
    logdet_E = 2 * (sh.log() + st.log() + scale.log()).sum(-1)
    logdet_W = 2 * R.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    f = sh.shape[-1]
    return (2 * f * math.log(2 * math.pi) + logdet_E + logdet_W + quad) / (4 * f)


def _batch_param(param: torch.Tensor, batch: int, width: int, name: str) -> torch.Tensor:
    if param.shape == (width,):
        return param.unsqueeze(0).expand(batch, -1)
    if param.shape == (batch, width):
        return param
    raise ValueError(f'{name} 期望 [{width}] 或 [{batch}, {width}]，收到 {tuple(param.shape)}')


def paired_horizon_log_scores(mu: torch.Tensor, target: torch.Tensor, aux: dict,
                              mask: torch.Tensor | None = None, *,
                              lags: Sequence[int] = FIT_LAGS,
                              chunk_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-anchor lag sums and valid pair counts [B,D]; empty lags have zero count.

    Gather only valid pairs. Checkpoint each chunk during calibration so Cholesky
    activations need not be held for every pair in the complete horizon. The local
    scales must be positive and the finite AR parameters must satisfy |rho| < 1.
    """
    if mu.ndim != 3 or target.shape != mu.shape:
        raise ValueError('mu/target 必须同形 [B,F,H]')
    batch, f, h = mu.shape
    if not lags or min(lags) < 1 or chunk_size < 1:
        raise ValueError('lags 与 chunk_size 必须为正')
    L, sigma = aux['L'], aux['sigma']
    if L.ndim != 4 or L.shape[:3] != (batch, h, f) or sigma.shape != (batch, h, f):
        raise ValueError('载荷与尺度必须对齐 [B,H,F]')
    valid = _valid_horizon_mask(mask, batch, h, mu.device)
    with torch.autocast(device_type=mu.device.type, enabled=False):
        dtype = torch.float64 if L.dtype == torch.float64 else torch.float32
        e = (target.to(dtype) - mu.to(dtype)).transpose(1, 2)
        L, sigma = L.to(dtype), sigma.to(dtype)
        rz = _batch_param(aux['rho_z'].to(dtype), batch, L.shape[-1], 'rho_z')
        omega = _batch_param(aux['omega_z'].to(dtype), batch, L.shape[-1], 'omega_z')
        ru = _batch_param(aux['rho_u'].to(dtype), batch, f, 'rho_u')
        raw_omega_u = aux.get('omega_u')
        ou = None if raw_omega_u is None else _batch_param(raw_omega_u.to(dtype), batch, f, 'omega_u')
        # The whitening formula requires a nonsingular local AR block. Clipping
        # parameters here would instead score a different Gaussian distribution.
        valid_sigma = (sigma.isfinite() & (sigma > 0)).all()
        valid_rho = (rz.abs() < 1).all() & (ru.abs() < 1).all()
        valid_omega = omega.isfinite().all()
        valid_omega_u = True if ou is None else ou.isfinite().all()
        if not (valid_sigma & valid_rho & valid_omega & valid_omega_u):
            if not valid_sigma:
                raise ValueError('sigma 必须有限且严格大于零')
            if not valid_rho:
                raise ValueError('rho_z/rho_u 必须有限且绝对值严格小于 1')
            if not valid_omega:
                raise ValueError('omega_z 必须有限')
            raise ValueError('omega_u 必须有限')
        sums, counts = [], []
        for lag in lags:
            pairs = (valid[:, :-lag] & valid[:, lag:]).nonzero()
            k = lag_kernel(rz, omega, lag)
            b = ru.pow(lag) if ou is None else lag_kernel(ru, ou, lag)
            total = L.new_zeros(batch)
            count = torch.bincount(pairs[:, 0], minlength=batch)

            def score_chunk(e, L, sigma, k, b, subject, start, end):
                return _pair_nll(e[subject, start], e[subject, end], L[subject, start],
                                 L[subject, end], sigma[subject, start], sigma[subject, end],
                                 k[subject], b[subject])

            for block in pairs.split(chunk_size):
                if block.numel() == 0:
                    continue
                subject, start = block.unbind(dim=1)
                inputs = (e, L, sigma, k, b, subject, start, start + lag)
                if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
                    nll = checkpoint(score_chunk, *inputs, use_reentrant=False)
                else:
                    nll = score_chunk(*inputs)
                total = total.index_add(0, subject, nll)
            sums.append(total)
            counts.append(count)
    return torch.stack(sums, dim=-1), torch.stack(counts, dim=-1)


def subject_lag_scores(sums: torch.Tensor, counts: torch.Tensor,
                       subject_index: torch.Tensor) -> torch.Tensor:
    """Each subject contributes equally after averaging its valid pairs per lag."""
    _, inv = torch.unique(subject_index, return_inverse=True)
    shape = (int(inv.max()) + 1, sums.shape[-1])
    totals = sums.new_zeros(shape).index_add(0, inv, sums)
    number = counts.new_zeros(shape).index_add(0, inv, counts)
    return (totals / number.clamp_min(1)).masked_fill(number == 0, float('nan'))


def mean_lag_score(scores: torch.Tensor) -> torch.Tensor:
    """Equal weights for each nonempty lag, after equal subject weighting."""
    return scores.nanmean(dim=0).nanmean()


def paired_horizon_metrics(sums: torch.Tensor, counts: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-anchor evaluation of all fixed lags in FIT_LAGS + HELD_OUT_LAGS order."""
    lags = FIT_LAGS + HELD_OUT_LAGS
    if sums.shape != counts.shape or sums.ndim != 2 or sums.shape[-1] != len(lags):
        raise ValueError('PLS metrics 必须对齐全部拟合及留出 lag')
    scores = (sums / counts.clamp_min(1)).masked_fill(counts == 0, float('nan'))
    return {**{f'pls_lag{lag}': scores[:, i] for i, lag in enumerate(lags)},
            'pls_fit': scores[:, :len(FIT_LAGS)].nanmean(1),
            'pls_heldout': scores[:, len(FIT_LAGS):].nanmean(1)}
