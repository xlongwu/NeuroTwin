# coding=utf-8
"""两阶段概率预测组件：逐时距低秩空间协方差与条件平稳复 AR(1) 阻尼振子潜变量。"""
from __future__ import annotations

import math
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


def _normalize_temporal_param(param: torch.Tensor, b: int, width: int, name: str) -> torch.Tensor:
    t = param.float()
    if t.ndim == 1:
        if t.shape[0] != width:
            raise ValueError(f'{name} 期望长度 {width}，收到 {tuple(t.shape)}')
        return t.view(1, 1, width)
    if t.shape == (b, width):
        return t.view(b, 1, width)
    raise ValueError(f'{name} 期望 [{width}] 或 [{b}, {width}]，收到 {tuple(t.shape)}')


def reparameterized_complex_ar1_sample(
    mu: torch.Tensor,
    L: torch.Tensor,
    sigma: torch.Tensor,
    rho_z: torch.Tensor,
    rho_u: torch.Tensor,
    omega_z: Optional[torch.Tensor] = None,
    num_samples: int = 24,
    *,
    omega_u: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = None,
    fidelity_detached_count: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """平稳单位方差复 AR(1)（omega=None 时退化为实 AR(1)）跨时距重参数采样。

    对低秩潜因子 z（及可选局域残差 u）维护复数旋转状态
    tilde[h] = r * exp(i*omega) * tilde[h-1] + sqrt(1 - r^2) * eps[h]，
    输出实部 Re(tilde[h]) ~ N(0, 1)，严格保持逐时距边缘分布。
    传入 fidelity_detached_count > 0 时额外返回对 (mu, L, sigma) 均阻断梯度的采样保真视图。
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
        rz = _normalize_temporal_param(rho_z, b, r, 'rho_z')
        ru = _normalize_temporal_param(rho_u, b, f, 'rho_u')
        wz = None if omega_z is None else _normalize_temporal_param(omega_z, b, r, 'omega_z')
        wu = None if omega_u is None else _normalize_temporal_param(omega_u, b, f, 'omega_u')

        gen = _resolve_generator(mu.device, generator, seed)
        # 先采样 eps_z_re 与 eps_u，再按需采样虚部噪声，保证 omega=0 或 None 时实部随机数流一致。
        eps_z_re = _randn_like_device((b, s_num, h, r), mu.device, gen)
        eps_u = _randn_like_device((b, s_num, h, f), mu.device, gen)

        scale_z = torch.sqrt((1.0 - rz.square()).clamp_min(1e-8))
        scale_u = torch.sqrt((1.0 - ru.square()).clamp_min(1e-8))

        if wz is None:
            z_steps = [eps_z_re[:, :, 0, :]]
            for step in range(1, h):
                z_steps.append(rz * z_steps[-1] + scale_z * eps_z_re[:, :, step, :])
        else:
            eps_z_im = _randn_like_device((b, s_num, h, r), mu.device, gen)
            cos_w = torch.cos(wz)
            sin_w = torch.sin(wz)
            z_re = eps_z_re[:, :, 0, :]
            z_im = eps_z_im[:, :, 0, :]
            z_steps = [z_re]
            for step in range(1, h):
                next_re = rz * (cos_w * z_re - sin_w * z_im) + scale_z * eps_z_re[:, :, step, :]
                next_im = rz * (sin_w * z_re + cos_w * z_im) + scale_z * eps_z_im[:, :, step, :]
                z_re, z_im = next_re, next_im
                z_steps.append(z_re)

        if wu is None:
            u_steps = [eps_u[:, :, 0, :]]
            for step in range(1, h):
                u_steps.append(ru * u_steps[-1] + scale_u * eps_u[:, :, step, :])
        else:
            eps_u_im = _randn_like_device((b, s_num, h, f), mu.device, gen)
            cos_wu = torch.cos(wu)
            sin_wu = torch.sin(wu)
            u_re = eps_u[:, :, 0, :]
            u_im = eps_u_im[:, :, 0, :]
            u_steps = [u_re]
            for step in range(1, h):
                next_u_re = ru * (cos_wu * u_re - sin_wu * u_im) + scale_u * eps_u[:, :, step, :]
                next_u_im = ru * (sin_wu * u_re + cos_wu * u_im) + scale_u * eps_u_im[:, :, step, :]
                u_re, u_im = next_u_re, next_u_im
                u_steps.append(u_re)
        z = torch.stack(z_steps, dim=2)  # [B, S, H, r]
        u = torch.stack(u_steps, dim=2)  # [B, S, H, F]

        low_rank = torch.matmul(z.permute(0, 2, 1, 3), L_f.transpose(-1, -2))
        diag = sigma_f.unsqueeze(2) * u.permute(0, 2, 1, 3)
        noise = (low_rank + diag).permute(0, 2, 3, 1).contiguous()  # [B, S, F, H]
        samples = mu_f.unsqueeze(1) + noise
        k = int(fidelity_detached_count)
        if k <= 0:
            return samples
        k_eff = min(k, s_num)
        low_rank_d = torch.matmul(z[:, :k_eff].permute(0, 2, 1, 3), L_f.detach().transpose(-1, -2))
        diag_d = sigma_f.detach().unsqueeze(2) * u[:, :k_eff].permute(0, 2, 1, 3)
        noise_d = (low_rank_d + diag_d).permute(0, 2, 3, 1).contiguous()
        return samples, mu_f.detach().unsqueeze(1) + noise_d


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
    """平稳实 AR(1) 兼容采样接口，复用复 AR(1) 采样器 (omega_z=None)。"""
    return reparameterized_complex_ar1_sample(
        mu, L, sigma, rho_z, rho_u, omega_z=None,
        num_samples=num_samples, generator=generator, seed=seed,
    )


class HorizonLowRankCovHead(nn.Module):
    """逐时距低秩 + 对角空间协方差头，叠加条件平稳复 AR(1) 阻尼振子潜变量。"""

    is_probabilistic_head = True
    temporal_kernel = 'complex_ar1'

    def __init__(
        self,
        dim: int,
        num_rois: int,
        horizon: int = 32,
        cov_rank: int = 8,
        hidden_dim: Optional[int] = None,
        max_rho: float = 0.98,
        min_sigma: float = 1e-3,
        tr_seconds: float = 2.0,
        freq_max_hz: float = 0.15,
        cond_dim: int = 0,
        spectral_cond_dim: int = 0,
        use_local_osc: bool = False,
        local_freq_init_hz: float = 0.045,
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
        if float(tr_seconds) <= 0.0:
            raise ValueError(f'tr_seconds 必须 > 0，收到 {tr_seconds}')
        nyquist_hz = 0.5 / float(tr_seconds)
        if not 0.0 < float(freq_max_hz) <= nyquist_hz:
            raise ValueError(f'freq_max_hz 必须位于 (0, {nyquist_hz}]，收到 {freq_max_hz}')
        if int(cond_dim) < 0 or int(spectral_cond_dim) < 0:
            raise ValueError(f'cond_dim/spectral_cond_dim 必须 >= 0，收到 {(cond_dim, spectral_cond_dim)}')
        if not 0.0 < float(local_freq_init_hz) < float(freq_max_hz):
            raise ValueError(
                f'local_freq_init_hz 必须严格位于 (0, {freq_max_hz})，收到 {local_freq_init_hz}'
            )

        self.dim = int(dim)
        self.num_rois = int(num_rois)
        self.horizon = int(horizon)
        self.cov_rank = int(cov_rank)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else max(self.dim // 2, 64)
        self.max_rho = float(max_rho)
        self.min_sigma = float(min_sigma)
        self.tr_seconds = float(tr_seconds)
        self.freq_max_hz = float(freq_max_hz)
        self.cond_dim = int(cond_dim)
        self.spectral_cond_dim = int(spectral_cond_dim)
        self.use_local_osc = bool(use_local_osc)
        self.local_freq_init_hz = float(local_freq_init_hz)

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

        rz_init = min(0.84, self.max_rho - 0.02) / self.max_rho
        ru_init = min(0.78, self.max_rho - 0.02) / self.max_rho
        self.rho_z_logits = nn.Parameter(torch.full((self.cov_rank,), math.log(rz_init / (1.0 - rz_init))))
        self.rho_u_logits = nn.Parameter(torch.full((self.num_rois,), math.log(ru_init / (1.0 - ru_init))))
        f_lo = min(0.015, 0.25 * self.freq_max_hz)
        f_hi = min(0.10, 0.85 * self.freq_max_hz)
        if self.cov_rank == 1:
            f_grid = torch.tensor([0.5 * (f_lo + f_hi)], dtype=torch.float32)
        else:
            f_grid = torch.exp(torch.linspace(math.log(f_lo), math.log(f_hi), self.cov_rank))
        p_f = (f_grid / self.freq_max_hz).clamp(0.05, 0.95)
        self.freq_z_logits = nn.Parameter(torch.log(p_f / (1.0 - p_f)))
        if self.use_local_osc:
            # 避免零初始化导致余弦核 d/d(omega) cos(d*omega)|_{omega=0}=0 梯度消失。
            p_fu = min(max(self.local_freq_init_hz / self.freq_max_hz, 0.05), 0.95)
            self.freq_u_logits = nn.Parameter(
                torch.full((self.num_rois,), math.log(p_fu / (1.0 - p_fu)))
            )

        in_dim = self.dim + self.cond_dim + self.spectral_cond_dim
        lin1 = nn.Linear(in_dim, self.hidden_dim)
        lin2 = nn.Linear(self.hidden_dim, 2 * self.cov_rank)
        nn.init.normal_(lin1.weight, std=0.02)
        nn.init.zeros_(lin1.bias)
        # 末层严格零初始化，确保个体/临床条件残差从恒等起点平滑切入。
        nn.init.zeros_(lin2.weight)
        nn.init.zeros_(lin2.bias)
        self.temporal_cond_net = nn.Sequential(lin1, nn.SiLU(), lin2)

    def rho_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回复 AR(1) 阻尼基参数 (rho_z [r], rho_u [F])。"""
        return (
            self.max_rho * torch.sigmoid(self.rho_z_logits.float()),
            self.max_rho * torch.sigmoid(self.rho_u_logits.float()),
        )

    def freq_values(self) -> torch.Tensor:
        """返回复 AR(1) 潜因子基频率 (Hz, [r])。"""
        return self.freq_max_hz * torch.sigmoid(self.freq_z_logits.float())

    def local_freq_values(self) -> Optional[torch.Tensor]:
        """返回局域残差复 AR(1) 基频率 (Hz, [F])；未启用局域复振子时返回 None。"""
        if not self.use_local_osc:
            return None
        return self.freq_max_hz * torch.sigmoid(self.freq_u_logits.float())

    def forward(
        self,
        future_features: torch.Tensor,
        channel_scale: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        spectral_summary: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            future_features:  [B, F, H, D]
            channel_scale:    可选 [B, F]（或 [B, F, 1]），反 RevIN 通道缩放因子
            cond:             可选 [B, cond_dim]，临床/人口学条件嵌入
            spectral_summary: 可选 [B, spectral_cond_dim]，小波多尺度谱摘要
        Returns:
            dict: L [B, H, F, r], sigma [B, H, F], rho_z [B, r], rho_u [F], omega_z [B, r], freq_z_hz [B, r] (FP32)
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

            global_feat = h_norm.mean(dim=(1, 2)).float()  # [B, D]
            parts = [global_feat]
            if self.cond_dim > 0:
                if cond is None:
                    cond_in = global_feat.new_zeros((b, self.cond_dim))
                else:
                    if cond.ndim != 2 or cond.shape != (b, self.cond_dim):
                        raise ValueError(f'cond 期望 [B={b}, {self.cond_dim}]，收到 {tuple(cond.shape)}')
                    cond_in = cond.float()
                parts.append(cond_in)
            if self.spectral_cond_dim > 0:
                if spectral_summary is None:
                    spec_in = global_feat.new_zeros((b, self.spectral_cond_dim))
                else:
                    if spectral_summary.ndim != 2 or spectral_summary.shape != (b, self.spectral_cond_dim):
                        raise ValueError(
                            f'spectral_summary 期望 [B={b}, {self.spectral_cond_dim}]，'
                            f'收到 {tuple(spectral_summary.shape)}'
                        )
                    spec_in = spectral_summary.float()
                parts.append(spec_in)
            cond_feat = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
            delta = 1.5 * torch.tanh(self.temporal_cond_net(cond_feat))
            d_rho, d_freq = delta.chunk(2, dim=-1)

            rho_z_logits = self.rho_z_logits.float().unsqueeze(0) + d_rho
            freq_z_logits = self.freq_z_logits.float().unsqueeze(0) + d_freq
            rho_u_logits = self.rho_u_logits.float()
            rho_z = self.max_rho * torch.sigmoid(rho_z_logits)
            freq_z_hz = self.freq_max_hz * torch.sigmoid(freq_z_logits)
            omega_z = (2.0 * math.pi * self.tr_seconds) * freq_z_hz
            rho_u = self.max_rho * torch.sigmoid(rho_u_logits)

        out = {
            'L': L,
            'sigma': sigma,
            'rho_z': rho_z,
            'rho_u': rho_u,
            'omega_z': omega_z,
            'freq_z_hz': freq_z_hz,
            's_raw': s_raw,
            'rho_z_logits': rho_z_logits,
            'rho_u_logits': rho_u_logits,
            'freq_z_logits': freq_z_logits,
        }
        if self.use_local_osc:
            with torch.autocast(device_type=future_features.device.type, enabled=False):
                freq_u_logits = self.freq_u_logits.float()
                freq_u_hz = self.freq_max_hz * torch.sigmoid(freq_u_logits)
                omega_u = (2.0 * math.pi * self.tr_seconds) * freq_u_hz
            out.update({
                'omega_u': omega_u,
                'freq_u_hz': freq_u_hz,
                'freq_u_logits': freq_u_logits,
            })
        return out
