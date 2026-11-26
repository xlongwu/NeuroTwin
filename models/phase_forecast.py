"""V2局部—全局频率状态及随时距变化的相位、幅值与可靠性。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _safe_hypot(real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
    squared = real.square() + imag.square()
    nonzero = squared > 0
    magnitude = torch.where(nonzero, squared, torch.ones_like(squared)).sqrt()
    return torch.where(nonzero, magnitude, torch.zeros_like(magnitude))


class LocalGlobalPhaseForecast(nn.Module):
    """16/32/64 TR末端复数状态融合，只由历史预测未来振荡。"""
    is_prediction_adapter = True

    def __init__(self, context_length: int = 64, horizon: int = 32,
                 dim: int = 256, modes: int = 13, tr_seconds: float = 2.):
        if context_length != 64:
            raise ValueError("V2使用固定K64，频率窗口为16/32/64 TR")
        super().__init__()
        if not 1 <= modes < context_length // 2:
            raise ValueError('phase_modes 必须为非DC且非Nyquist的历史FFT频点')
        if tr_seconds <= 0:
            raise ValueError('tr_seconds 必须为正')
        self.context_length, self.horizon = context_length, horizon
        self.modes, self.tr_seconds = modes, float(tr_seconds)
        bins = torch.arange(1, modes + 1, dtype=torch.long)
        future_steps = torch.arange(1, horizon + 1, dtype=torch.long)
        window_lengths = torch.tensor((16, 32, 64), dtype=torch.long)
        time = torch.arange(1 - context_length, 1, dtype=torch.float32)
        angle = -2 * math.pi * time[:, None] * bins / context_length
        progress = future_steps.float() / horizon
        self.register_buffer('bins', bins, persistent=False)
        self.register_buffer('future_steps', future_steps, persistent=False)
        self.register_buffer('window_lengths', window_lengths, persistent=False)
        self.register_buffer('window_cos', angle.cos().expand(3, -1, -1).clone(), persistent=False)
        self.register_buffer('window_sin', angle.sin().expand(3, -1, -1).clone(), persistent=False)
        self.register_buffer('resolvable',
                             window_lengths[:, None] * bins >= context_length,
                             persistent=False)
        self.register_buffer('frequency', bins.float() / modes, persistent=False)
        self.register_buffer('horizon_progress', progress, persistent=False)
        self.register_buffer('horizon_coordinates', torch.stack((
            progress, torch.sin(math.pi * progress), torch.cos(math.pi * progress)), -1),
            persistent=False)
        self.register_buffer('future_phase',
                             2 * math.pi * future_steps[:, None] * bins / context_length,
                             persistent=False)
        self.spectral_proj = nn.Linear(6, 64)
        self.state_proj = nn.Linear(dim, 64)
        # weight、frequency shift、amplitude slope、decay。
        self.mode_parameters = nn.Linear(64, 4)
        nn.init.normal_(self.mode_parameters.weight, std=1e-3)
        nn.init.zeros_(self.mode_parameters.bias)
        with torch.no_grad():
            self.mode_parameters.bias[3] = -2.
        self.feature_proj = nn.Sequential(nn.Linear(modes*4, dim), nn.SiLU(), nn.Linear(dim, dim))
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

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # 旧 checkpoint 将固定整数网格作为持久缓冲保存；只接受与当前配置一致的网格。
        for name in ('bins', 'future_steps'):
            key = prefix + name
            if key in state_dict:
                if not torch.equal(state_dict[key].cpu(), getattr(self, name).cpu()):
                    raise ValueError(f'相位常量 {key} 与当前 context/horizon/modes 配置不一致')
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def correction_gate(self, state: torch.Tensor, phase_features: torch.Tensor) -> torch.Tensor:
        h = self.horizon_progress.float().view(1, 1, -1, 1)
        return torch.sigmoid(self.gate_state(state).unsqueeze(-2)
                             + self.gate_phase(phase_features) + self.gate_horizon(h)).squeeze(-1)

    def window_coefficients(self, history: torch.Tensor) -> torch.Tensor:
        """[B,F,S,M]，均在K64频率网格上投影并对齐到同一历史末帧。"""
        if history.shape[-1] != self.context_length:
            raise ValueError('局部—全局相位预测需要 K64 当前历史窗口')
        coefficients = []
        with torch.autocast(device_type=history.device.type, enabled=False):
            for index, length in enumerate(self.windows):
                x = history[..., -length:].float()
                x = x - x.mean(-1, keepdim=True)
                real = (x @ self.window_cos[index, -length:].float()) / length
                imag = (x @ self.window_sin[index, -length:].float()) / length
                coefficients.append(torch.stack((real, imag), -1))
        return torch.stack(coefficients, -3)

    def forward(self, history: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.window_coefficients(history)
        magnitude = _safe_hypot(coeff[..., 0], coeff[..., 1])
        denominator = magnitude.clamp_min(1e-8)
        unit_real, unit_imag = coeff[..., 0] / denominator, coeff[..., 1] / denominator
        spectral = torch.stack((coeff[..., 0], coeff[..., 1], magnitude,
                                unit_real, unit_imag,
                                self.frequency.to(dtype=magnitude.dtype).expand_as(magnitude)), -1)
        projected = self.spectral_proj(spectral)
        hidden = F.silu(projected + self.state_proj(state)[..., None, None, :]
                        + self.window_embed.to(dtype=projected.dtype)[:, None, :])
        logits = self.scale_weight(hidden).squeeze(-1)
        weights = logits.masked_fill(~self.resolvable, -torch.inf).softmax(-2)
        anchor_coeff = (coeff * weights[..., None]).sum(-3)
        hidden = (hidden * weights[..., None]).sum(-3)
        weight, shift, slope, decay = self.mode_parameters(hidden).unbind(-1)
        dynamic = F.silu(hidden.unsqueeze(-3)
                         + self.horizon_proj(self.horizon_coordinates.float())[:, None, :])
        amplitude_delta, phase_delta, reliability_delta = self.horizon_parameters(dynamic).unbind(-1)
        p = self.horizon_progress.float()[:, None]
        phase_correction = (math.pi / 2 * shift.tanh().unsqueeze(-2)
                            + math.pi * phase_delta.tanh()) * p
        with torch.autocast(device_type=history.device.type, enabled=False):
            theta = self.future_phase.float() + phase_correction.float()
            anchor_real, anchor_imag = anchor_coeff.float().unbind(-1)
            cos_theta, sin_theta = theta.cos(), theta.sin()
            real = 2 * (anchor_real.unsqueeze(-2) * cos_theta
                        - anchor_imag.unsqueeze(-2) * sin_theta)
            imag = 2 * (anchor_real.unsqueeze(-2) * sin_theta
                        + anchor_imag.unsqueeze(-2) * cos_theta)
        amplitude = 1 + .5 * (slope.unsqueeze(-2) + amplitude_delta).tanh()
        reliability = torch.sigmoid(weight.unsqueeze(-2)
                                    - F.softplus(decay).unsqueeze(-2) * p + reliability_delta)
        real, imag = real * amplitude * reliability, imag * amplitude * reliability
        features = torch.stack((real, imag, _safe_hypot(real, imag), reliability), -1)
        return self.feature_proj(features.flatten(-2)), real.sum(-1).to(history.dtype)
