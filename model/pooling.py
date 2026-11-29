"""Pooling of completed intervals on a scale's native token axis."""
import torch
from torch import nn
from torch.nn import functional as F


class MeanPool(nn.Module):
    """Average states in consecutive half-open intervals using one prefix sum."""

    def __init__(self, dim):
        # Pooling factories receive the state width for parameterized alternatives.
        super().__init__()

    def forward(self, hidden, ends, *, rows=None):
        """Map [B, 1 or G, T, D] states and [B, G, N+1] offsets to [B, G, N, D].

        Offsets start at zero. Repeated final offsets denote empty padding.
        Byte states may be shared across all G routes.
        """
        return self.forward_prepared((self.prepare(hidden),), ends, rows=rows)

    def prepare(self, hidden):
        """Build the shared byte prefix once before selecting route rows."""
        prefix = hidden.float().transpose(2, 3).contiguous().cumsum(-1).transpose(2, 3)
        return F.pad(prefix, (0, 0, 1, 0))

    def forward_prepared(self, prepared, ends, *, rows=None):
        prefix, = prepared
        if rows is not None:
            prefix = prefix.index_select(0, rows)
        prefix = prefix.expand(ends.size(0), ends.size(1), -1, -1)
        index = ends[..., None].expand(-1, -1, -1, prefix.size(-1))
        sums = prefix.gather(2, index).diff(dim=2)
        return sums / ends.diff(dim=2).clamp_min(1).unsqueeze(-1)


class ChannelWiseAttentionPool(nn.Module):
    """Softmax attention over each completed interval, independently per channel."""

    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden, ends=None, *, rows=None):
        if ends is None:
            # Dense groups, e.g. the aligned scale features at each byte.
            logits = self.attention(hidden)
            weights = logits.softmax(dim=-2, dtype=torch.float32 if logits.dtype in
                                    (torch.float16, torch.bfloat16) else logits.dtype)
            return (weights * self.value(hidden)).sum(dim=-2)
        logits, values = self.attention(hidden), self.value(hidden)
        if rows is not None:
            logits, values = logits.index_select(0, rows), values.index_select(0, rows)
        return interval_attention(logits, values, ends)


def interval_attention(logits, values, ends):
    """Apply per-channel softmax over interval positions using precomputed values."""
    if logits.is_cuda:
        from model.interval_attention import fused_interval_attention, supports_fused_interval_attention
        if supports_fused_interval_attention(logits, values, ends):
            return fused_interval_attention(logits, values, ends)
    return _reference_interval_attention(logits, values, ends)


def _reference_interval_attention(logits, values, ends):
    """Native implementation for CPU and dtypes outside the fused CUDA path."""
    batch, routes, slots = ends.shape
    length, dim = values.shape[-2:]
    # Count interval ends through each position. Repeated ends skip empty
    # slots; the final bin receives the unfinished suffix and is discarded.
    boundaries = ends.new_zeros(batch, routes, length + 1)
    boundaries.scatter_add_(2, ends[..., 1:], torch.ones_like(ends[..., 1:]))
    index = boundaries[..., :-1].cumsum(2)[..., None].expand(-1, -1, -1, dim)

    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
        values = values.float()
    logits = logits.expand_as(index)
    values = values.expand_as(index)
    bins = logits.new_zeros(batch, routes, slots, dim)
    maxima = bins.scatter_reduce(2, index, logits.detach(), reduce="amax", include_self=False)
    weights = (logits - maxima.gather(2, index)).exp()
    totals = bins.scatter_add(2, index, weights)
    weighted = bins.scatter_add(2, index, weights * values)
    # Each nonempty bin contains a maximum with exp(logit - max) == 1.
    denominator = totals[:, :, :-1]
    return weighted[:, :, :-1] / denominator.masked_fill(denominator == 0, 1)


class ResidualAttentionPool(ChannelWiseAttentionPool):
    """Add the unprojected interval mean before the caller's pooled RMSNorm."""

    def __init__(self, dim):
        super().__init__(dim)
        self.skip = MeanPool(dim)

    def forward(self, hidden, ends, *, rows=None):
        return self.skip(hidden, ends, rows=rows) + super().forward(hidden, ends, rows=rows)


class ProjectedResidualAttentionPool(nn.Module):
    """Write a projected mean plus a learnable multiple of interval attention."""

    def __init__(self, dim, out_dim=None):
        super().__init__()
        width = dim if out_dim is None else out_dim
        self.attention = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(dim, width, bias=False)
        self.mean = MeanPool(width)
        self.eta = nn.Parameter(torch.ones(()))

    def prepare(self, hidden):
        values = self.value(hidden)
        return values, self.attention(values), self.mean.prepare(values)

    def forward(self, hidden, ends, *, rows=None):
        values = self.value(hidden)
        # Preserve the original execution order for ordinary full-group callers.
        return self.forward_prepared((values, self.attention(values), None), ends, rows=rows)

    def forward_prepared(self, prepared, ends, *, rows=None):
        values, logits, prefix = prepared
        selected_values = values if rows is None else values.index_select(0, rows)
        selected_logits = logits if rows is None else logits.index_select(0, rows)
        attended = interval_attention(selected_logits, selected_values, ends)
        mean = (self.mean(values, ends, rows=rows) if prefix is None else
                self.mean.forward_prepared((prefix,), ends, rows=rows))
        return mean + self.eta * attended


class ProjectedAttentionOnlyPool(ProjectedResidualAttentionPool):
    """Same projected channel attention, without a mean branch or mixing scalar."""

    def __init__(self, dim, out_dim=None):
        super().__init__(dim, out_dim)
        del self.mean
        del self.eta

    def prepare(self, hidden):
        values = self.value(hidden)
        return values, self.attention(values)

    def forward_prepared(self, prepared, ends, *, rows=None):
        values, logits = prepared[:2]
        if rows is not None:
            values, logits = values.index_select(0, rows), logits.index_select(0, rows)
        return interval_attention(logits, values, ends)


POOLING_METHODS = {"projected-attention-only": ProjectedAttentionOnlyPool,"mean": MeanPool, "channel-attention": ChannelWiseAttentionPool,
                   "residual-attention": ResidualAttentionPool,
                   "projected-residual-attention": ProjectedResidualAttentionPool}
