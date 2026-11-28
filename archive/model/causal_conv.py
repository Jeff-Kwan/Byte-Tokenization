"""Length-preserving causal convolutions on [batch, time, channels] tensors."""
import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Conv1d):
    """Apply a grouped convolution over the current and preceding kernel_size - 1 tokens."""

    def __init__(self, channels: int, kernel_size: int, *, groups: int = 1):
        if channels < 1 or kernel_size < 1:
            raise ValueError("channels and kernel_size must be positive")
        super().__init__(channels, channels, kernel_size, padding=kernel_size - 1, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Native convolution handles zero padding. Trim the extra right-hand outputs.
        y = super().forward(x.transpose(1, 2))
        return y[:, :, :x.size(1)].transpose(1, 2)


class CausalConvBlock(nn.Module):
    """Pre-norm residual block with pointwise projections around a depthwise causal convolution."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.norm = nn.RMSNorm(channels, eps=1e-5)
        self.in_proj = nn.Linear(channels, channels)
        self.depthwise = CausalConv1d(channels, kernel_size, groups=channels)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.in_proj(self.norm(x))
        return x + self.out_proj(F.silu(self.depthwise(hidden)))
