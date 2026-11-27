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


class ChannelWiseAttentionPool(nn.Module):
    """Softmax attention over each completed interval, independently per channel."""

    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden, ends=None):
        if ends is None:
            # Dense groups, e.g. the aligned scale features at each byte.
            logits = self.attention(hidden)
            weights = logits.softmax(dim=-2, dtype=torch.float32 if logits.dtype in
                                    (torch.float16, torch.bfloat16) else logits.dtype)
            return (weights * self.value(hidden)).sum(dim=-2)
        batch, routes, slots = ends.shape
        length, dim = hidden.shape[-2:]
        # Count interval ends through each position. Repeated ends skip empty
        # slots; the final bin receives the unfinished suffix and is discarded.
        boundaries = ends.new_zeros(batch, routes, length + 1)
        boundaries.scatter_add_(2, ends[..., 1:], torch.ones_like(ends[..., 1:]))
        index = boundaries[..., :-1].cumsum(2)[..., None].expand(-1, -1, -1, dim)

        def project(layer):
            projected = layer(hidden)
            if projected.dtype in (torch.float16, torch.bfloat16):
                projected = projected.float()
            return projected.expand_as(index)

        logits = project(self.attention)
        values = project(self.value)
        bins = logits.new_zeros(batch, routes, slots, dim)
        maxima = bins.scatter_reduce(2, index, logits.detach(), reduce="amax", include_self=False)
        weights = (logits - maxima.gather(2, index)).exp()
        totals = bins.scatter_add(2, index, weights)
        weighted = bins.scatter_add(2, index, weights * values)
        # Each nonempty bin contains a maximum with exp(logit - max) == 1.
        denominator = totals[:, :, :-1]
        return weighted[:, :, :-1] / denominator.masked_fill(denominator == 0, 1)


POOLING_METHODS = {"mean": MeanPool, "channel-attention": ChannelWiseAttentionPool}
