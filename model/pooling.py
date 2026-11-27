"""Pooling of completed intervals on a scale's native token axis."""
import torch
from torch import nn
from torch.nn import functional as F


class MeanPool(nn.Module):
    """Average states in consecutive half-open intervals using one prefix sum."""

    def __init__(self, dim):
        # Pooling factories receive the state width for parameterized alternatives.
        super().__init__()

    def forward(self, hidden, ends):
        """Map [B, 1 or G, T, D] states and [B, G, N+1] offsets to [B, G, N, D].

        Offsets start at zero. Repeated final offsets denote empty padding.
        Byte states may be shared across all G routes.
        """
        prefix = F.pad(hidden.float().cumsum(2), (0, 0, 1, 0))
        batch = torch.arange(hidden.size(0), device=hidden.device)[:, None, None]
        routes = torch.arange(hidden.size(1), device=hidden.device)[None, :, None]
        sums = prefix[batch, routes, ends].diff(dim=2)
        return sums / ends.diff(dim=2).clamp_min(1).unsqueeze(-1)
