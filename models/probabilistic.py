# coding=utf-8
"""两阶段 B2 概率预测组件：逐时距低秩空间协方差与平稳 AR(1) 跨时距潜变量。"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tfm_backbone import RMSNorm

DEFAULT_SAMPLE_SEED = 20261010


def _resolve_generator(device: torch.device, generator: Optional[torch.Generator],
                       seed: Optional[int]) -> Optional[torch.Generator]:
    if generator is not None:
        return generator
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def _randn_like_device(shape: tuple[int, ...], device: torch.device,
                       generator: Optional[torch.Generator]) -> torch.Tensor:
    """支持跨设备 Generator（如 CPU Generator 用于 CUDA 模型）生成 FP32 标准正态噪声。"""
    if generator is None:
        return torch.randn(shape, device=device, dtype=torch.float32)
    gen_dev = generator.device
    noise = torch.randn(shape, device=gen_dev, dtype=torch.float32, generator=generator)
    return noise if gen_dev == device else noise.to(device=device)


def reparameterized_ar1_sample(
    mu: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    rho_z: torch.Tensor,
    rho_u: torch.Tensor,
    num_samples: int = 24,
    *,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """平稳单位方差 AR(1) 跨时距重参数采样，严格保持逐时距边缘分布 N(mu_h, Sigma_h)。

    Args:
        mu:    [B, F, H] 均值轨迹
        L:     [B, H, F, r] 逐时距低秩协方差因子
        sigma: [B, H, F] 逐时距对角标准差 (> 0)
        rho_z: [r] 或 [B, r] 低秩潜变量 AR(1) 自回归系数 in [0, 0.98)
        rho_u: [F] 或 [B, F] 特异噪声 AR(1) 自回归系数 in [0, 0.98)
        num_samples: 采样轨迹条数 S（协议默认 24）
    Returns:
        samples: [B, S, F, H] (FP32)
    """
    s_num = int(num_samples)
    if s_num < 1:
        raise ValueError(f'num_samples 必须 >= 1，收到 {num_samples}')
    if mu.ndim != 3:
        raise ValueError(f'mu 期望 [B, F, H]，收到 {tuple(mu.shape)}')
    b, f, h = mu.shape
    if L.ndim != 4 or L.shape[:3] != (b, h, f):
        raise ValueError(f'L 期望 [B={b}, H={h}, F={f}, r]，收到 {tuple(L.shape)}')
    if sigma.shape != (b, h, f):
        raise ValueError(f'sigma 期望 [B={b}, H={h}, F={f}]，收到 {tuple(sigma.shape)}')
    r = L.shape[3]

    with torch.autocast(device_type=mu.device.type, enabled=False):
        mu_f = mu.float()
        L_f = L.float()
        sigma_f = sigma.float()
        rz = rho_z.float()
        ru = rho_u.float()
        if rz.ndim == 1:
            if rz.shape[0] != r:
                raise ValueError(f'rho_z 期望长度 {r}，收到 {tuple(rz.shape)}')
            rz = rz.view(1, 1, r)
        elif rz.shape == (b, r):
            rz = rz.view(b, 1, r)
        else:
            raise ValueError(f'rho_z 期望 [{r}] 或 [{b}, {r}]，收到 {tuple(rz.shape)}')

        if ru.ndim == 1:
            if ru.shape[0] != f:
                raise ValueError(f'rho_u 期望长度 {f}，收到 {tuple(ru.shape)}')
            ru = ru.view(1, 1, f)
        elif ru.shape == (b, f):
            ru = ru.view(b, 1, f)
        else:
            raise ValueError(f'rho_u 期望 [{f}] 或 [{b}, {f}]，收到 {tuple(ru.shape)}')

        gen = _resolve_generator(mu.device, generator, seed)
        eps_z = _randn_like_device((b, s_num, h, r), mu.device, gen)
        eps_u = _randn_like_device((b, s_num, h, f), mu.device, gen)

        scale_z = torch.sqrt((1.0 - rz.square()).clamp_min(1e-8))
        scale_u = torch.sqrt((1.0 - ru.square()).clamp_min(1e-8))

        z_steps = [eps_z[:, :, 0, :]]
        u_steps = [eps_u[:, :, 0, :]]
        for step in range(1, h):
            z_steps.append(rz * z_steps[-1] + scale_z * eps_z[:, :, step, :])
            u_steps.append(ru * u_steps[-1] + scale_u * eps_u[:, :, step, :])
        z = torch.stack(z_steps, dim=2)  # [B, S, H, r]
        u = torch.stack(u_steps, dim=2)  # [B, S, H, F]

        low_rank = torch.matmul(z.permute(0, 2, 1, 3), L_f.transpose(-1, -2))
        diag = sigma_f.unsqueeze(2) * u.permute(0, 2, 1, 3)
        noise = (low_rank + diag).permute(0, 2, 3, 1).contiguous()  # [B, S, F, H]
        return mu_f.unsqueeze(1) + noise


class HorizonLowRankCovHead(nn.Module):
    """逐时距低秩 + 对角空间协方差头，叠加平稳 AR(1) 跨时距潜变量相关参数。"""

    is_probabilistic_head = True

    def __init__(
        self,
        dim: int,
        num_rois: int,
        horizon: int = 32,
        cov_rank: int = 8,
        hidden_dim: Optional[int] = None,
        max_rho: float = 0.98,
        min_sigma: float = 1e-3,
    ):
        super().__init__()
        if int(dim) < 1 or int(num_rois) < 1 or int(horizon) < 1:
            raise ValueError(f'dim/num_rois/horizon 必须 >= 1，收到 {(dim, num_rois, horizon)}')
        if int(cov_rank) < 1:
            raise ValueError(f'cov_rank 必须 >= 1，收到 {cov_rank}')
        if not 0.0 < float(max_rho) < 1.0:
            raise ValueError(f'max_rho 必须位于 (0, 1)，收到 {max_rho}')
        if float(min_sigma) <= 0.0:
            raise ValueError(f'min_sigma 必须 > 0，收到 {min_sigma}')

        self.dim = int(dim)
        self.num_rois = int(num_rois)
        self.horizon = int(horizon)
        self.cov_rank = int(cov_rank)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else max(self.dim // 2, 64)
        self.max_rho = float(max_rho)
        self.min_sigma = float(min_sigma)

        self.norm = RMSNorm(self.dim)
        self.global_proj = nn.Linear(self.dim, self.dim)
        nn.init.normal_(self.global_proj.weight, std=0.02)
        nn.init.zeros_(self.global_proj.bias)

        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.factor_proj = nn.Linear(self.hidden_dim, self.cov_rank)
        self.diag_proj = nn.Linear(self.hidden_dim, 1)
        # 非零小权重打破 L_h 列对称性，避免 L=0 鞍点导致 Woodbury NLL 梯度为零。
        nn.init.normal_(self.factor_proj.weight, std=0.02)
        nn.init.zeros_(self.factor_proj.bias)
        nn.init.normal_(self.diag_proj.weight, std=0.02)
        nn.init.constant_(self.diag_proj.bias, -0.5)

        self.rho_z_logits = nn.Parameter(torch.zeros(self.cov_rank))
        self.rho_u_logits = nn.Parameter(torch.zeros(self.num_rois))

    def rho_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回平稳 AR(1) 系数 (rho_z [r], rho_u [F])。"""
        return (
            self.max_rho * torch.sigmoid(self.rho_z_logits.float()),
            self.max_rho * torch.sigmoid(self.rho_u_logits.float()),
        )

    def forward(
        self,
        future_features: torch.Tensor,
        channel_scale: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            future_features: [B, F, H, D]
            channel_scale:   可选 [B, F]（或 [B, F, 1]），反 RevIN 通道缩放因子
        Returns:
            dict: L [B, H, F, r], sigma [B, H, F], rho_z [r], rho_u [F] (FP32)
        """
        if future_features.ndim != 4:
            raise ValueError(f'future_features 期望 [B, F, H, D]，收到 {tuple(future_features.shape)}')
        b, f, h, d = future_features.shape
        if (f, h, d) != (self.num_rois, self.horizon, self.dim):
            raise ValueError(
                f'future_features 末三维期望 {(self.num_rois, self.horizon, self.dim)}，收到 {(f, h, d)}'
            )

        h_norm = self.norm(future_features)
        ctx = self.global_proj(h_norm.mean(dim=1, keepdim=True))
        feat = self.mlp(h_norm + ctx)

        with torch.autocast(device_type=future_features.device.type, enabled=False):
            feat_f = feat.float()
            L_norm = self.factor_proj(feat_f).permute(0, 2, 1, 3).contiguous()  # [B, H, F, r]
            s_raw = self.diag_proj(feat_f).squeeze(-1).permute(0, 2, 1).contiguous()  # [B, H, F]
            sigma_norm = F.softplus(s_raw) + self.min_sigma

            if channel_scale is not None:
                cs = channel_scale.float()
                if cs.ndim == 4 and cs.shape[2:] == (1, 1):
                    cs = cs.squeeze(-1).squeeze(-1)
                elif cs.ndim == 3 and cs.shape[2] == 1:
                    cs = cs.squeeze(-1)
                if cs.shape != (b, f):
                    raise ValueError(f'channel_scale 期望 [B={b}, F={f}]，收到 {tuple(channel_scale.shape)}')
                scale_bhf = cs.unsqueeze(1)  # [B, 1, F]
                L = L_norm * scale_bhf.unsqueeze(-1)
                sigma = sigma_norm * scale_bhf.abs().clamp_min(1e-6)
            else:
                L = L_norm
                sigma = sigma_norm

            rho_z, rho_u = self.rho_values()

        return {
            'L': L,
            'sigma': sigma,
            'rho_z': rho_z,
            'rho_u': rho_u,
            's_raw': s_raw,
        }
