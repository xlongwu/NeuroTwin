"""共享于所有 ROI 的多尺度因果历史编码；不预先分解整条扫描。"""
import torch
from torch import nn
from torch.nn import functional as F

from models.tfm_backbone import RMSNorm


class CausalTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.left_pad = 2 * dilation
        self.norm = RMSNorm(channels)
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # channels-last [N,K,C]；三个切片直接累加，避免拼接和反向保存三倍激活。
        normed = self.norm(x)
        k, dilation = normed.shape[1], self.conv.dilation[0]
        z = F.linear(normed, self.conv.weight[..., 2], self.conv.bias)
        for tap in (0, 1):
            offset = (2 - tap) * dilation
            if offset < k:
                z[:, offset:] = z[:, offset:] + F.linear(
                    normed[:, :k - offset], self.conv.weight[..., tap])
        z = F.silu(z)
        z = F.linear(z, self.mix.weight[..., 0], self.mix.bias)
        return x + z


class MultiScaleTemporalEncoder(nn.Module):
    """[B,F,K] → [B,F,D]，联合各尺度最新状态与完整可见历史聚合。"""
    is_prediction_adapter = True

    def __init__(self, channels: int = 64, dim: int = 256):
        super().__init__()
        self.input_proj = nn.Conv1d(1, channels, 1)
        self.blocks = nn.ModuleList([CausalTemporalBlock(channels, d) for d in (1, 2, 4, 8)])
        self.out_proj = nn.Linear(6 * channels, dim)
        self.out_norm = RMSNorm(dim)

    def temporal_features(self, history: torch.Tensor) -> list[torch.Tensor]:
        """逐时刻因果特征 [B*F,K,C]，供编码和因果性检查共用。"""
        b, f, k = history.shape
        z = F.linear(history.reshape(b*f, k, 1), self.input_proj.weight[..., 0],
                     self.input_proj.bias)
        features = [z]
        for block in self.blocks:
            z = block(z)
            features.append(z)
        return features

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        b, f, _ = history.shape
        features = self.temporal_features(history)
        summary = torch.cat([z[:, -1] for z in features] + [features[-1].mean(1)], -1)
        return self.out_norm(self.out_proj(summary)).reshape(b, f, -1)
