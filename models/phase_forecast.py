"""V2 基于 Δt=TR 可学习 Slow-4/Slow-5 复指数高斯小波基底的相位、幅值与可靠性预测。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _safe_hypot(r: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """与 complex.abs() 语义一致的实数幅值：零点前向为 0 且反传梯度有限为 0。"""
    sq = r.square() + i.square()
    return torch.where(sq > 0, sq.clamp_min(1e-30).sqrt(), torch.zeros_like(sq))


class LocalGlobalPhaseForecast(nn.Module):
    """以 Δt=TR 参数化的可学习 Slow-4/Slow-5 复指数高斯小波基底，仅由历史预测未来振荡。"""
    is_prediction_adapter = True

    def __init__(self, context_length: int = 64, horizon: int = 32,
                 dim: int = 256, modes: int = 13, tr_seconds: float = 2.):
        if context_length != 64:
            raise ValueError("V2使用固定K64，小波物理历史窗口为64 TR")
        super().__init__()
        if not 1 <= modes < context_length // 2:
            raise ValueError('phase_modes 必须为非DC且非Nyquist的频点数')
        if tr_seconds <= 0:
            raise ValueError('tr_seconds 必须为正')
        self.context_length, self.horizon = context_length, horizon
        self.modes, self.tr_seconds = modes, float(tr_seconds)
        # 保留整数网格 buffer，兼容现有 checkpoint 键布局并由 EMA 直接复制。
        self.register_buffer('bins', torch.arange(1, modes + 1, dtype=torch.long))
        self.register_buffer('future_steps', torch.arange(1, horizon + 1, dtype=torch.long))
        self.spectral_proj = nn.Linear(6, 64)
        self.state_proj = nn.Linear(dim, 64)
        # weight、frequency shift、amplitude slope、decay。
        self.mode_parameters = nn.Linear(64, 4)
        nn.init.normal_(self.mode_parameters.weight, std=1e-3)
        nn.init.zeros_(self.mode_parameters.bias)
        with torch.no_grad():
            self.mode_parameters.bias[3] = -2.
        self.feature_proj = nn.Sequential(nn.Linear(modes * 4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gate_state = nn.Linear(dim, 1, bias=False)
        self.gate_phase = nn.Linear(dim, 1)
        self.gate_horizon = nn.Linear(1, 1, bias=False)
        for layer in (self.gate_state, self.gate_phase, self.gate_horizon):
            nn.init.normal_(layer.weight, std=1e-3)
        nn.init.constant_(self.gate_phase.bias, -2.)

        self.windows = (16, 32, 64)
        self.window_embed = nn.Parameter(torch.zeros(3, 64))
        nn.init.normal_(self.window_embed, std=.02)
        self.scale_weight = nn.Linear(64, 1)
        self.horizon_proj = nn.Linear(3, 64)
        self.horizon_parameters = nn.Linear(64, 3)
        nn.init.normal_(self.horizon_parameters.weight, std=.01)
        nn.init.zeros_(self.horizon_parameters.bias)

        progress = self.future_steps.float() / float(self.horizon)
        self.register_buffer('_progress', progress, persistent=False)
        self.register_buffer('_coordinates', torch.stack((
            progress, torch.sin(math.pi * progress), torch.cos(math.pi * progress)), -1), persistent=False)
        self.register_buffer('_gate_h', progress.view(1, 1, -1, 1), persistent=False)

        self._f_nyq = 0.5 / self.tr_seconds
        self._f_min = 0.010
        self._f_max = min(0.150, 0.85 * self._f_nyq)
        if self._f_max <= self._f_min:
            raise ValueError(
                f'tr_seconds={self.tr_seconds} 下 Nyquist={self._f_nyq:.4f} Hz 过低，'
                f'无法覆盖生理低频区间 [{self._f_min}, {self._f_max:.4f}]')
        if self.modes == 13 and self._f_max >= 0.14:
            init_freqs = torch.tensor([
                0.012, 0.018, 0.024,
                0.030, 0.038, 0.046, 0.054, 0.062, 0.070,
                0.080, 0.098, 0.116, 0.135,
            ], dtype=torch.float32)
        else:
            span = self._f_max - self._f_min
            init_freqs = torch.linspace(
                self._f_min + 0.05 * span, self._f_max - 0.05 * span,
                self.modes, dtype=torch.float32)
        ratio = ((init_freqs - self._f_min) / (self._f_max - self._f_min)).clamp(1e-3, 1.0 - 1e-3)
        self.freq_logits = nn.Parameter(torch.logit(ratio))
        self._scale_min_sec = 4.0 * self.tr_seconds
        self._scale_max_sec = float(self.context_length) * self.tr_seconds
        init_scales = (torch.tensor([16.0, 32.0, 64.0], dtype=torch.float32) * self.tr_seconds).clamp(
            self._scale_min_sec, self._scale_max_sec)
        self.log_scale_sec = nn.Parameter(torch.log(init_scales))
        hist_t_sec = (torch.arange(self.context_length, dtype=torch.float32)
                      - float(self.context_length - 1)) * self.tr_seconds
        future_t_sec = torch.arange(1, self.horizon + 1, dtype=torch.float32) * self.tr_seconds
        self.register_buffer('_hist_t_sec', hist_t_sec, persistent=False)
        self.register_buffer('_future_t_sec', future_t_sec, persistent=False)

    def physical_frequencies_hz(self) -> torch.Tensor:
        """返回可学习生理频点（Hz），形状 ``[M]``。"""
        return self._f_min + (self._f_max - self._f_min) * torch.sigmoid(self.freq_logits.float())

    def physical_scales_sec(self) -> torch.Tensor:
        """返回可学习物理高斯包络尺度（秒），形状 ``[3]``。"""
        return torch.exp(self.log_scale_sec.float()).clamp(self._scale_min_sec, self._scale_max_sec)

    @property
    def spectral_summary_dim(self) -> int:
        """多尺度小波物理谱摘要维度：rel_power [3*M] + center_freq [3] + bandwidth [3]。"""
        return len(self.windows) * self.modes + 2 * len(self.windows)

    def correction_gate(self, state: torch.Tensor, phase_features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate_state(state).unsqueeze(-2)
                             + self.gate_phase(phase_features) + self.gate_horizon(self._gate_h)).squeeze(-1)

    def _window_coefficients_ri(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """以实数 GEMM 计算多尺度高斯小波复数系数的实部与虚部，对齐末帧零相位原点。"""
        if history.shape[-1] != self.context_length:
            raise ValueError('局部—全局相位预测需要 K64 当前历史窗口')
        reals, imags = [], []
        with torch.autocast(device_type=history.device.type, enabled=False):
            hist_c = history.float() - history.float().mean(-1, keepdim=True)
            freqs = self.physical_frequencies_hz()
            scales = self.physical_scales_sec()
            env = F.softmax(-0.5 * (self._hist_t_sec[None, :] / scales[:, None]).square(), dim=-1)
            angle = -2.0 * math.pi * self._hist_t_sec[:, None] * freqs[None, :]
            cos_a = torch.cos(angle)
            sin_a = torch.sin(angle)
            for s_idx in range(len(self.windows)):
                w = env[s_idx, :, None]
                reals.append(torch.matmul(hist_c, w * cos_a))
                imags.append(torch.matmul(hist_c, w * sin_a))
        return torch.stack(reals, -2), torch.stack(imags, -2)

    def window_coefficients(self, history: torch.Tensor) -> torch.Tensor:
        """[B,F,S,M]，均在可学习物理频率网格上投影并对齐到同一历史末帧。"""
        real, imag = self._window_coefficients_ri(history)
        return torch.complex(real, imag)

    def forward(self, history: torch.Tensor, state: torch.Tensor,
                *, return_spectral_summary: bool = False):
        coeff_r, coeff_i = self._window_coefficients_ri(history)
        magnitude = _safe_hypot(coeff_r, coeff_i)
        inv_mag = magnitude.clamp_min(1e-8).reciprocal()
        unit_r, unit_i = coeff_r * inv_mag, coeff_i * inv_mag
        freqs = self.physical_frequencies_hz()
        scales = self.physical_scales_sec()
        freq_feat = (freqs / self._f_max).to(dtype=magnitude.dtype).expand_as(magnitude)
        spectral = torch.stack((coeff_r, coeff_i, magnitude, unit_r, unit_i, freq_feat), -1)
        hidden = F.silu(self.spectral_proj(spectral)
                        + self.state_proj(state)[..., None, None, :]
                        + self.window_embed[:, None, :])
        logits = self.scale_weight(hidden).squeeze(-1)
        res_bias = F.logsigmoid(4.0 * (2.0 * scales[:, None] * freqs[None, :] - 0.8))
        weights = (logits + res_bias.to(dtype=logits.dtype)).softmax(-2)
        base_theta = 2.0 * math.pi * self._future_t_sec[:, None] * freqs[None, :]
        w_f = weights.float()
        anchor_r = (coeff_r * w_f).sum(-2)
        anchor_i = (coeff_i * w_f).sum(-2)
        hidden = (hidden * weights[..., None]).sum(-3)
        weight, shift, slope, decay = self.mode_parameters(hidden).unbind(-1)
        dynamic = F.silu(hidden.unsqueeze(-3) + self.horizon_proj(self._coordinates)[:, None, :])
        amplitude_delta, phase_delta, reliability_delta = self.horizon_parameters(dynamic).unbind(-1)
        p = self._progress[:, None]
        phase_correction = (math.pi / 2 * shift.tanh().unsqueeze(-2)
                            + math.pi * phase_delta.tanh()) * p
        theta = base_theta + phase_correction.float()
        with torch.autocast(device_type=history.device.type, enabled=False):
            cos_t, sin_t = torch.cos(theta), torch.sin(theta)
            ar = anchor_r.unsqueeze(-2)
            ai = anchor_i.unsqueeze(-2)
            osc_r = 2.0 * (ar * cos_t - ai * sin_t)
            osc_i = 2.0 * (ar * sin_t + ai * cos_t)
            amp = (1.0 + .5 * (slope.unsqueeze(-2) + amplitude_delta).tanh()).float()
            rel = torch.sigmoid(weight.unsqueeze(-2)
                                - F.softplus(decay).unsqueeze(-2) * p + reliability_delta).float()
            scale = amp * rel
            modes_r = osc_r * scale
            modes_i = osc_i * scale
            # amp > 0 且 rel > 0，|2 * a * e^{iθ} * amp * rel| = 2 * |a| * amp * rel
            modes_abs = (2.0 * _safe_hypot(ar, ai)) * scale
        features = torch.stack((modes_r, modes_i, modes_abs, rel), -1)
        phase_feat = self.feature_proj(features.flatten(-2))
        oscillation = modes_r.sum(-1).to(history.dtype)
        if not return_spectral_summary:
            return phase_feat, oscillation
        with torch.autocast(device_type=history.device.type, enabled=False):
            power_bsm = magnitude.float().square().mean(dim=1)  # [B, 3, M]
            rel_power = power_bsm / power_bsm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            freq_norm = (freqs / self._f_max).view(1, 1, -1)
            center_freq = (rel_power * freq_norm).sum(dim=-1)  # [B, 3]
            bandwidth = ((rel_power * (freq_norm - center_freq.unsqueeze(-1)).square()).sum(dim=-1) + 1e-8).sqrt()
            spectral_summary = torch.cat((rel_power.flatten(1), center_freq, bandwidth), dim=-1)
        return phase_feat, oscillation, spectral_summary
