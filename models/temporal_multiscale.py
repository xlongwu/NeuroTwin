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

    def forward_channels_last(self, x: torch.Tensor) -> torch.Tensor:
        """在 [N, K, C] 布局下执行等价的左填充扩张 3-tap Conv1d，避免 3 倍 cat 拷贝与往返转置。"""
        # 归一化只沿通道，不能使用会混合未来时间点的 GroupNorm。
        z = self.norm(x)
        k, dilation = z.shape[1], self.conv.dilation[0]
        # 保留 Conv1d 参数名/形状，使已有实验状态可严格恢复；按 3 个抽头直接线性累加，
        # 省去 [N, K, 3C] 拼接缓冲及反传保存的 3 倍显存，同时避开 CuDNN 确定性慢路径。
        w = self.conv.weight
        y = F.linear(z, w[:, :, 2], self.conv.bias)
        if k > dilation:
            y[:, dilation:].add_(F.linear(z[:, :k - dilation], w[:, :, 1]))
        if k > 2 * dilation:
            y[:, 2 * dilation:].add_(F.linear(z[:, :k - 2 * dilation], w[:, :, 0]))
        y = F.linear(F.silu(y), self.mix.weight[..., 0], self.mix.bias)
        return x + y if x.dtype == y.dtype else x.to(y.dtype) + y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_channels_last(x.transpose(1, 2)).transpose(1, 2)


class MultiScaleTemporalEncoder(nn.Module):
    """[B,F,K] → [B,F,D]，联合各尺度最新状态与完整可见历史聚合。"""
    is_prediction_adapter = True

    def __init__(self, channels: int = 64, dim: int = 256):
        super().__init__()
        self.input_proj = nn.Conv1d(1, channels, 1)
        self.blocks = nn.ModuleList([CausalTemporalBlock(channels, d) for d in (1, 2, 4, 8)])
        self.out_proj = nn.Linear(6 * channels, dim)
        self.out_norm = RMSNorm(dim)

    def _temporal_features_channels_last(self, history: torch.Tensor) -> list[torch.Tensor]:
        b, f, k = history.shape
        z = F.linear(history.reshape(b * f, k, 1), self.input_proj.weight[..., 0],
                     self.input_proj.bias)
        features = [z]
        for block in self.blocks:
            z = block.forward_channels_last(z)
            features.append(z)
        return features

    def temporal_features(self, history: torch.Tensor) -> list[torch.Tensor]:
        """逐时刻因果特征 [B*F,C,K]，供编码和因果性检查共用。"""
        return [z.transpose(1, 2) for z in self._temporal_features_channels_last(history)]

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        b, f, _ = history.shape
        features = self._temporal_features_channels_last(history)
        summary = torch.cat([z[:, -1, :] for z in features] + [features[-1].mean(1)], -1)
        return self.out_norm(self.out_proj(summary)).reshape(b, f, -1)
