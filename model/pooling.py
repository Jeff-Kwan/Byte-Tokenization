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



def _mean_query_attention(query, keys, values, ends, heads):
    """Segmented MHA: visit each byte once, without an N-by-T attention matrix."""
    b, g, n, dim = query.shape
    length = keys.size(2)
    boundaries = ends.new_zeros(b, g, length + 1)
    boundaries.scatter_add_(2, ends[..., 1:], torch.ones_like(ends[..., 1:]))
    index = boundaries[..., :-1].cumsum(2)
    q = F.pad(query, (0, 0, 0, 1)).gather(2, index[..., None].expand(-1, -1, -1, dim))
    q = q.unflatten(-1, (heads, dim // heads)).float()
    k = keys.expand(b, g, length, dim).unflatten(-1, (heads, dim // heads)).float()
    v = values.expand(b, g, length, dim).unflatten(-1, (heads, dim // heads)).float()
    logits = (q * k).sum(-1) * (dim // heads) ** -.5
    head_index = index[..., None].expand(-1, -1, -1, heads)
    bins = logits.new_zeros(b, g, n + 1, heads)
    maxima = bins.scatter_reduce(2, head_index, logits.detach(), reduce='amax', include_self=False)
    weights = (logits - maxima.gather(2, head_index)).exp()
    totals = bins.scatter_add(2, head_index, weights)
    channel_index = index[..., None, None].expand(-1, -1, -1, heads, dim // heads)
    weighted = v.new_zeros(b, g, n + 1, heads, dim // heads).scatter_add(2, channel_index, weights[..., None] * v)
    result = weighted[:, :, :n] / totals[:, :, :n, :, None].clamp_min(1e-30)
    return result.flatten(-2).to(query.dtype)


class MeanQueryAttentionPool(ProjectedResidualAttentionPool):
    """NoPE MHA with normalized raw patch mean queries and normalized byte K/V.

    Shared K/V and raw-mean prefixes prepare once across routes. The sole output
    is the usual bias-free MHA output projection; there is no mean residual.
    """
    requires_heads = True

    def __init__(self, dim, out_dim=None, heads=2):
        nn.Module.__init__(self)
        if heads < 1 or dim % heads:
            raise ValueError("pooling heads must divide the input width")
        self.heads = heads
        self.query_norm = nn.RMSNorm(dim, eps=1e-5)
        self.kv_norm = nn.RMSNorm(dim, eps=1e-5)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, out_dim or dim, bias=False)
        self.mean = MeanPool(dim)

    def prepare(self, hidden):
        if getattr(self,'compile_preparation',False) and hidden.is_cuda and not torch.compiler.is_compiling():
            return _compiled_prepare_mean_query(hidden,self.kv_norm.weight,
                self.key.weight,self.value.weight,self.kv_norm.eps)
        normalized = self.kv_norm(hidden)
        return self.key(normalized), self.value(normalized), self.mean.prepare(hidden)

    def forward(self, hidden, ends, *, rows=None):
        return self.forward_prepared(self.prepare(hidden), ends, rows=rows)

    def forward_prepared(self, prepared, ends, *, rows=None):
        keys, values, prefix = prepared
        mean = self.mean.forward_prepared((prefix,), ends, rows=rows)
        query = self.query(self.query_norm(mean))
        if rows is not None:
            keys, values = keys.index_select(0, rows), values.index_select(0, rows)
        if keys.is_cuda:
            attended = _compiled_mean_query(query, keys, values, ends.unsqueeze(-1), self.heads)
        else:
            attended = _mean_query_attention(query, keys, values, ends, self.heads)
        return self.output(attended).float()


class FlexMeanQueryAttentionPool(MeanQueryAttentionPool):
    """Identical mean-query NoPE MHA, executed with patch-local FlexAttention."""
    def __init__(self, dim, out_dim=None, heads=2, *, tile=(64,64)):
        super().__init__(dim, out_dim, heads)
        if any(x < 16 or x & (x-1) for x in tile):
            raise ValueError("Flex tile dimensions must be powers of two >=16")
        self.tile=tuple(tile)
        from model.compiled_attention import CompiledAttention
        self.flex = CompiledAttention()

    def forward_prepared(self, prepared, ends, *, rows=None):
        if not prepared[0].is_cuda:
            return super().forward_prepared(prepared, ends, rows=rows)
        from torch.nn.attention.flex_attention import BlockMask
        keys, values, prefix = prepared
        batch_rows=torch.arange(ends.size(0),device=ends.device) if rows is None else rows
        query_fn=_patch_query if torch.compiler.is_compiling() else _compiled_patch_query
        query=query_fn(prefix,ends.unsqueeze(-1),batch_rows[:,None,None],
                                    self.query_norm.weight,self.query.weight,self.query_norm.eps)
        if rows is not None:
            keys, values = keys.index_select(0, rows), values.index_select(0, rows)
        b,g,n,d = query.shape
        if not n:
            return self.output(query).float()
        length=keys.size(2);h=self.heads
        q=query.reshape(b*g,n,h,d//h).transpose(1,2)
        k=keys.expand(b,g,length,d).reshape(b*g,length,h,d//h).transpose(1,2)
        v=values.expand(b,g,length,d).reshape(b*g,length,h,d//h).transpose(1,2)
        bounds=ends.reshape(b*g,n+1)
        qb,kb=self.tile;nk=(length+kb-1)//kb
        first=torch.arange((n+qb-1)//qb,device=q.device)*qb
        low=bounds[:,first]//kb
        high=(bounds[:,(first+qb).clamp_max(n)]+kb-1)//kb
        count=(high-low).to(torch.int32)[:,None].contiguous()
        indices=(low[...,None]+torch.arange(nk,device=q.device)).clamp_max(nk-1).to(torch.int32)[:,None].contiguous()
        def mask(batch,head,qi,ki):
            count=bounds.shape[1]-1
            at=qi.clamp_max(count-1)
            return (qi<count)&(ki>=bounds[batch,at])&(ki<bounds[batch,at+1])
        bm=BlockMask.from_kv_blocks(count,indices,BLOCK_SIZE=self.tile,mask_mod=mask,
                                  seq_lengths=(n,length),compute_q_blocks=torch.is_grad_enabled())
        options=dict(BLOCK_M=qb,BLOCK_N=kb,BLOCK_M1=min(qb,kb),BLOCK_N1=kb,
                     BLOCK_M2=qb,BLOCK_N2=min(qb,kb))
        attended=self.flex(q,k,v,block_mask=bm,kernel_options=options)
        merged=attended.transpose(1,2).reshape(b,g,n,d)
        return self.output(merged).float()


from model.fused_regions import _CompiledRegion


def _prepare_mean_query(hidden,norm_weight,key_weight,value_weight,eps):
    normalized=F.rms_norm(hidden,(hidden.shape[-1],),norm_weight,eps)
    prefix=F.pad(hidden.float().transpose(2,3).contiguous().cumsum(-1).transpose(2,3),(0,0,1,0))
    return F.linear(normalized,key_weight),F.linear(normalized,value_weight),prefix


_compiled_prepare_mean_query=_CompiledRegion(_prepare_mean_query)
def _mean_query_attention_column(query, keys, values, ends_column, heads):
    return _mean_query_attention(query, keys, values, ends_column.squeeze(-1), heads)


_compiled_mean_query = _CompiledRegion(_mean_query_attention_column)

POOLING_METHODS = {"mean-query-flex": FlexMeanQueryAttentionPool, "mean-query-attention": MeanQueryAttentionPool, "projected-attention-only": ProjectedAttentionOnlyPool,"mean": MeanPool, "channel-attention": ChannelWiseAttentionPool,
                   "residual-attention": ResidualAttentionPool,
                   "projected-residual-attention": ProjectedResidualAttentionPool}


def _patch_query(prefix, ends_column, batch_rows, norm_weight, weight, eps):
    ends=ends_column.squeeze(-1)
    route=torch.zeros(1,ends.size(1),1,dtype=torch.long,device=ends.device) if prefix.size(1)==1 else torch.arange(ends.size(1),device=ends.device)[None,:,None]
    endpoints=prefix[batch_rows,route,ends]
    mean=endpoints.diff(dim=2)/ends.diff(dim=2).clamp_min(1)[...,None]
    return F.linear(F.rms_norm(mean,(mean.shape[-1],),norm_weight,eps),weight)


_compiled_patch_query = _CompiledRegion(_patch_query)
