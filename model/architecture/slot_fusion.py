"""Causal four-slot cross-attention from bytes to their latest completed patch."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask
from model.runtime.compilation import CompiledAttention


def _fourway(q,k,v,patch):
    index=patch[:,None,:,None]*4+torch.arange(4,device=q.device)[None,None,None,:]
    batch=torch.arange(q.size(0),device=q.device)[:,None,None,None]
    head=torch.arange(q.size(1),device=q.device)[None,:,None,None]
    keys=k[batch,head,index]
    values=v[batch,head,index]
    weights=((q.unsqueeze(-2).float()*keys.float()).sum(-1)/math.sqrt(q.size(-1))).softmax(-1)
    return (weights[...,None]*values.float()).sum(-2).to(q.dtype)


from cuda_runtime.compile import CompiledMethod


class SlotCrossAttentionFusion(nn.Module):
    """Four learned memory vectors per completed patch, queried with MHA.

    Normalized-fine residual plus bias-free attention output. Dummy zero slots
    ensure no conditioning before the first emission. No unfinished-patch access.
    """
    def __init__(self,dim,coarse_dim=None,heads=2,backend='flex'):
        super().__init__()
        if dim%heads:raise ValueError('fusion heads must divide fine width')
        if backend not in ('native','flex'):raise ValueError('slot backend must be native or flex')
        self.dim,self.heads,self.backend=dim,heads,backend
        self.slots_per_patch = 4
        self.attention_block_size = 128
        self.use_compile = backend == "flex"
        self.skip_norm=nn.RMSNorm(dim,eps=1e-5)
        self.coarse_norm=nn.RMSNorm(coarse_dim or dim,eps=1e-5)
        self.slot_norm=nn.RMSNorm(dim,eps=1e-5)
        self.memory=nn.Linear(coarse_dim or dim,self.slots_per_patch*dim,bias=False)
        self.query=nn.Linear(dim,dim,bias=False)
        self.key_value=nn.Linear(dim,2*dim,bias=False)
        self.output=nn.Linear(dim,dim,bias=False)
        self.attention=CompiledAttention()
        self._compiled_prepare = CompiledMethod('prepare')
        self._compiled_finish = CompiledMethod('finish')

    def prepare(self, skip, coarse, closed):
        """Project shared fine inputs before expansion; coarse work stays per patch."""
        b, r, t = closed.shape
        dim, heads = self.dim, self.heads
        d = dim // heads
        fine = self.skip_norm(skip)
        q = self.query(fine).expand(b, r, t, dim).reshape(b*r, t, heads, d).transpose(1, 2)
        fine = fine.expand(b, r, t, dim)
        slots = self.slot_norm(self.memory(self.coarse_norm(coarse)).unflatten(-1, (self.slots_per_patch, dim)))
        kv = self.key_value(slots).unflatten(-1, (2, heads, d))
        k, v = [x.reshape(b*r, -1, heads, d).transpose(1, 2) for x in kv.unbind(-3)]
        k = F.pad(k, (0, 0, self.slots_per_patch, 0)); v = F.pad(v, (0, 0, self.slots_per_patch, 0))
        patch = closed.reshape(b*r, t, 1).long().cumsum(1)
        block = self.attention_block_size
        nq = (t + block - 1) // block
        nk = (k.shape[2] + block - 1) // block
        starts = torch.arange(nq, device=skip.device) * block
        low = patch[:, starts, 0] * self.slots_per_patch // block
        high = (patch[:, (starts + block - 1).clamp_max(t-1), 0] * self.slots_per_patch + self.slots_per_patch - 1) // block
        # Preserve nonzero sparse-head stride under whole-route compilation,
        # just as pooling does; Q/K/V keep their actual head count and views.
        sparse_heads = max(2, heads)
        counts = (high-low+1).to(torch.int32)[:, None].expand(-1, sparse_heads, -1).contiguous()
        indices = ((low[..., None] + torch.arange(self.slots_per_patch + 1, device=skip.device))
                   .clamp_max(nk-1).to(torch.int32)[:, None]
                   .expand(-1, sparse_heads, -1, -1).contiguous())
        return fine, q, k, v, patch, counts, indices

    def finish(self, attended, fine, ablate=False):
        b, r, t, dim = fine.shape
        contribution = self.output(attended.transpose(1, 2).reshape(b, r, t, dim))
        if ablate:
            contribution = torch.zeros_like(contribution)
        return fine + contribution

    def forward(self, skip, coarse, closed, ablate=False):
        compiled = self.use_compile and skip.is_cuda and not torch.compiler.is_compiling()
        values = (self._compiled_prepare(self, skip, coarse, closed) if compiled
                  else self.prepare(skip, coarse, closed))
        fine, q, k, v, patch, count, indices = values
        if self.backend == 'flex':
            # Shape/route metadata remains outside the attention compiler.
            t = closed.shape[-1]
            def mask(batch, head, query, key):
                return (query < t) & (key // self.slots_per_patch == patch[batch, query.clamp_max(t-1), 0])
            bm = BlockMask.from_kv_blocks(count, indices, BLOCK_SIZE=self.attention_block_size,
                                          mask_mod=mask, seq_lengths=(t, k.shape[2]))
            attended = self.attention(q, k, v, block_mask=bm)
        else:
            attended = _fourway(q, k, v, patch[:, :, 0])
        return (self._compiled_finish(self, attended, fine, ablate) if compiled
                else self.finish(attended, fine, ablate))
