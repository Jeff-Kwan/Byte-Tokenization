"""Pooling of completed intervals on a scale's native token axis."""
import torch
from torch import nn
from torch.nn import functional as F


class MeanPool(nn.Module):
    """Average states in consecutive half-open intervals using one prefix sum."""

    def __init__(self, dim, out_dim=None):
        super().__init__()
        if out_dim is not None and out_dim != dim:
            raise ValueError('mean pooling preserves width; use a projected pool for unequal widths')
        self.input_width = self.output_width = dim

    def forward(self, hidden, ends, *, rows=None):
        """Map [B, 1 or G, T, D] states and [B, G, N+1] offsets to [B, G, N, D].

        Offsets start at zero. Repeated final offsets denote empty padding.
        Byte states may be shared across all G routes.
        """
        return self.forward_prepared(self.prepare(hidden), ends, rows=rows)

    def prepare(self, hidden):
        """Build the shared byte prefix once before selecting route rows."""
        prefix = hidden.float().transpose(2, 3).contiguous().cumsum(-1).transpose(2, 3)
        return (F.pad(prefix, (0, 0, 1, 0)),)

    def forward_prepared(self, prepared, ends, *, rows=None):
        prefix, = prepared
        # Select interval endpoints before materializing any route-sized states.
        # Repeated input rows accumulate gradients through this same indexing.
        batch = torch.arange(ends.size(0), device=ends.device) if rows is None else rows
        route = (torch.zeros(1, ends.size(1), 1, dtype=torch.long, device=ends.device)
                 if prefix.size(1) == 1 else
                 torch.arange(ends.size(1), device=ends.device)[None, :, None])
        endpoints = prefix[batch[:, None, None], route, ends]
        return endpoints.diff(dim=2) / ends.diff(dim=2).clamp_min(1).unsqueeze(-1)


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


class MeanQueryAttentionPool(nn.Module):
    """NoPE MHA with normalized raw patch mean queries and normalized byte K/V.

    Shared K/V and raw-mean prefixes prepare once across routes. The sole output
    is the usual bias-free MHA output projection; there is no mean residual.
    """
    requires_heads = True

    def __init__(self, dim, out_dim=None, heads=2):
        super().__init__()
        self.input_width, self.output_width = dim, out_dim or dim
        self.compile_preparation = False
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
        from cuda_runtime.compile import CompiledMethod
        self._prepare_compiler = CompiledMethod('_prepare')
        self._query_compiler = CompiledMethod('_patch_query')
        self._attention_compiler = CompiledMethod('_segmented_attention')

    def _prepare(self, hidden):
        normalized = self.kv_norm(hidden)
        return self.key(normalized), self.value(normalized), self.mean.prepare(hidden)[0]

    def prepare(self, hidden):
        if getattr(self, 'compile_preparation', False) and hidden.is_cuda:
            return self._prepare_compiler(self, hidden)
        return self._prepare(hidden)

    def _patch_query(self, prefix, ends, rows=None):
        mean = self.mean.forward_prepared((prefix,), ends, rows=rows)
        return self.query(self.query_norm(mean))

    def forward(self, hidden, ends, *, rows=None):
        return self.forward_prepared(self.prepare(hidden), ends, rows=rows)

    def forward_prepared(self, prepared, ends, *, rows=None):
        keys, values, prefix = prepared
        query = (self._query_compiler(self, prefix, ends, rows) if self.compile_preparation and prefix.is_cuda else
                 self._patch_query(prefix, ends, rows))
        if query.size(2) == 0:
            return self.output(query).float()
        if rows is not None:
            keys, values = keys.index_select(0, rows), values.index_select(0, rows)
        return self.output(self._attention(query, keys, values, ends)).float()

    def _attention(self, query, keys, values, ends):
        if self.compile_preparation and query.is_cuda:
            return self._attention_compiler(self, query, keys, values, ends)
        return self._segmented_attention(query, keys, values, ends)

    def _segmented_attention(self, query, keys, values, ends):
        return _mean_query_attention(query, keys, values, ends, self.heads)


class FlexMeanQueryAttentionPool(MeanQueryAttentionPool):
    """Identical mean-query NoPE MHA, executed with patch-local FlexAttention."""
    def __init__(self, dim, out_dim=None, heads=2, *, tile=(64,64)):
        super().__init__(dim, out_dim, heads)
        if any(x < 16 or x & (x-1) for x in tile):
            raise ValueError("Flex tile dimensions must be powers of two >=16")
        self.tile=tuple(tile)
        from model.runtime.compilation import CompiledAttention
        self.flex = CompiledAttention()

    def _attention(self, query, keys, values, ends):
        if not query.is_cuda:
            return super()._attention(query, keys, values, ends)
        from torch.nn.attention.flex_attention import BlockMask
        b,g,n,d = query.shape
        length=keys.size(2);h=self.heads
        q=query.reshape(b*g,n,h,d//h).transpose(1,2)
        k=keys.expand(b,g,length,d).reshape(b*g,length,h,d//h).transpose(1,2)
        v=values.expand(b,g,length,d).reshape(b*g,length,h,d//h).transpose(1,2)
        bounds=ends.reshape(b*g,n+1)
        qb,kb=self.tile;nk=(length+kb-1)//kb
        first=torch.arange((n+qb-1)//qb,device=q.device)*qb
        low=bounds[:,first]//kb
        high=(bounds[:,(first+qb).clamp_max(n)]+kb-1)//kb
        # Inductor may assign zero head stride to singleton sparse metadata.
        # Flex's batch/head addressing requires materialized head strides, even
        # for one actual Q/K/V head. Only these small integer tensors are copied.
        sparse_heads=max(2,h)
        count=(high-low).to(torch.int32)[:,None].expand(-1,sparse_heads,-1).contiguous()
        indices=((low[...,None]+torch.arange(nk,device=q.device)).clamp_max(nk-1)
                 .to(torch.int32)[:,None].expand(-1,sparse_heads,-1,-1).contiguous())
        def mask(batch,head,qi,ki):
            count=bounds.shape[1]-1
            at=qi.clamp_max(count-1)
            return (qi<count)&(ki>=bounds[batch,at])&(ki<bounds[batch,at+1])
        bm=BlockMask.from_kv_blocks(count,indices,BLOCK_SIZE=self.tile,mask_mod=mask,
                                  seq_lengths=(n,length),compute_q_blocks=torch.is_grad_enabled())
        options=dict(BLOCK_M=qb,BLOCK_N=kb,BLOCK_M1=min(qb,kb),BLOCK_N1=kb,
                     BLOCK_M2=qb,BLOCK_N2=min(qb,kb))
        attended=self.flex(q,k,v,block_mask=bm,kernel_options=options)
        return attended.transpose(1,2).reshape(b,g,n,d)


POOLING_METHODS = {"mean-query-flex": FlexMeanQueryAttentionPool, "mean": MeanPool}
