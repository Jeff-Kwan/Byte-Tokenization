"""Causal four-slot cross-attention from bytes to their latest completed patch."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask
from model.compiled_attention import CompiledAttention


def _fourway(q,k,v,patch):
    index=patch[:,None,:,None]*4+torch.arange(4,device=q.device)[None,None,None,:]
    batch=torch.arange(q.size(0),device=q.device)[:,None,None,None]
    head=torch.arange(q.size(1),device=q.device)[None,:,None,None]
    keys=k[batch,head,index]
    values=v[batch,head,index]
    weights=((q.unsqueeze(-2).float()*keys.float()).sum(-1)/math.sqrt(q.size(-1))).softmax(-1)
    return (weights[...,None]*values.float()).sum(-2).to(q.dtype)


def _fourway_column(q,k,v,patch_column):
    return _fourway(q,k,v,patch_column.squeeze(-1))


def _slot_prepare(skip, coarse, closed_column, fine_weight, coarse_weight,
                  slot_weight, memory_weight, query_weight, kv_weight, heads, eps):
    """Project shared fine inputs before broadcasting; coarse work stays per patch."""
    b, r, t, _ = closed_column.shape
    dim = skip.shape[-1]
    d = dim // heads
    fine = F.rms_norm(skip, (dim,), fine_weight, eps)
    q = F.linear(fine, query_weight).expand(b, r, t, dim).reshape(b*r, t, heads, d).transpose(1, 2)
    fine = fine.expand(b, r, t, dim)
    coarse = F.rms_norm(coarse, (coarse.shape[-1],), coarse_weight, eps)
    slots = F.rms_norm(F.linear(coarse, memory_weight).unflatten(-1, (4, dim)), (dim,), slot_weight, eps)
    kv = F.linear(slots, kv_weight).unflatten(-1, (2, heads, d))
    k, v = [x.reshape(b*r, -1, heads, d).transpose(1, 2) for x in kv.unbind(-3)]
    k = F.pad(k, (0, 0, 4, 0)); v = F.pad(v, (0, 0, 4, 0))
    patch = closed_column.reshape(b*r, t, 1).long().cumsum(1)
    block = 128
    nq = (t + block - 1) // block
    nk = (k.shape[2] + block - 1) // block
    starts = torch.arange(nq, device=skip.device) * block
    low = patch[:, starts, 0] * 4 // block
    high = (patch[:, (starts + block - 1).clamp_max(t-1), 0] * 4 + 3) // block
    counts = (high-low+1).to(torch.int32)[:, None]
    indices = (low[..., None] + torch.arange(5, device=skip.device)).clamp_max(nk-1).to(torch.int32)[:, None]
    return fine, q, k, v, patch, counts, indices


def _slot_output(attended, fine, output_weight, ablate):
    b, r, t, dim = fine.shape
    contribution = F.linear(attended.transpose(1, 2).reshape(b, r, t, dim), output_weight)
    if ablate:
        contribution = torch.zeros_like(contribution)
    return fine + contribution


from model.fused_regions import _CompiledRegion
_compiled_slot_prepare = _CompiledRegion(_slot_prepare)
_compiled_slot_output = _CompiledRegion(_slot_output)


class SlotCrossAttentionFusion(nn.Module):
    """Four learned memory vectors per completed patch, queried with MHA.

    Normalized-fine residual plus bias-free attention output. Dummy zero slots
    ensure no conditioning before the first emission. No unfinished-patch access.
    """
    def __init__(self,dim,coarse_dim=None,heads=2,backend='flex',direct=False):
        super().__init__()
        if dim%heads:raise ValueError('fusion heads must divide fine width')
        if backend not in ('native','compiled','flex'):raise ValueError('invalid slot backend')
        if backend=='compiled' and not direct:raise ValueError('compiled attention is retained only for direct single-head fusion')
        self.dim,self.heads,self.backend=dim,heads,backend
        self.direct=direct
        self.use_compile = backend == "flex"
        self.skip_norm=nn.RMSNorm(dim,eps=1e-5)
        self.coarse_norm=nn.RMSNorm(coarse_dim or dim,eps=1e-5)
        self.slot_norm=nn.RMSNorm(dim,eps=1e-5)
        self.memory=nn.Linear(coarse_dim or dim,4*dim,bias=False)
        self.query=nn.Linear(dim,dim,bias=False)
        self.key_value=nn.Linear(dim,2*dim,bias=False)
        self.output=nn.Linear(dim,dim,bias=False)
        if direct:
            self.memory=nn.Identity()
            self.slot_norm=nn.Identity()
            self.query=nn.Identity()
            self.key_value=nn.Linear(coarse_dim or dim,8*dim,bias=False)
            self.output=nn.Identity()
        self.attention=CompiledAttention()
        from model.fused_regions import _CompiledRegion
        self.compiled=_CompiledRegion(_fourway_column) if direct else None

    def forward(self,skip,coarse,closed,ablate=False):
        if self.backend == 'flex' and not self.direct:
            compiled = self.use_compile and not torch.compiler.is_compiling()
            prepare = _compiled_slot_prepare if compiled else _slot_prepare
            fine, q, k, v, patch, count, indices = prepare(
                skip, coarse, closed.unsqueeze(-1), self.skip_norm.weight,
                self.coarse_norm.weight, self.slot_norm.weight, self.memory.weight,
                self.query.weight, self.key_value.weight, self.heads, self.skip_norm.eps)
            t = closed.shape[-1]
            def mask(batch, head, query, key):
                return (query < t) & (key // 4 == patch[batch, query.clamp_max(t-1), 0])
            bm = BlockMask.from_kv_blocks(count, indices, BLOCK_SIZE=128,
                                          mask_mod=mask, seq_lengths=(t, k.shape[2]))
            attended = self.attention(q, k, v, block_mask=bm)
            output = _compiled_slot_output if compiled else _slot_output
            return output(attended, fine, self.output.weight, ablate)
        b,r,t=closed.shape;h=self.heads;d=self.dim//h
        fine=self.skip_norm(skip).expand(b,r,t,self.dim)
        q=self.query(fine).reshape(b*r,t,h,d).transpose(1,2)
        if self.direct:
            kv=self.key_value(self.coarse_norm(coarse)).unflatten(-1,(4,2,h,d))
        else:
            slots=self.slot_norm(self.memory(self.coarse_norm(coarse)).unflatten(-1,(4,self.dim)))
            kv=self.key_value(slots).unflatten(-1,(2,h,d))
        k,v=[x.reshape(b*r,-1,h,d).transpose(1,2) for x in kv.unbind(-3)]
        k=F.pad(k,(0,0,4,0));v=F.pad(v,(0,0,4,0))
        patch=closed.reshape(b*r,t).long().cumsum(-1)
        if self.backend == 'flex':
            # Preserve the standalone direct/Flex combination; model factory's
            # direct mode still uses its compiled four-way arithmetic backend.
            block=128;nq=(t+block-1)//block;nk=(k.size(2)+block-1)//block
            starts=torch.arange(nq,device=q.device)*block
            low=patch[:,starts]*4//block
            high=(patch[:,(starts+block-1).clamp_max(t-1)]*4+3)//block
            count=(high-low+1).to(torch.int32)[:,None]
            indices=(low[...,None]+torch.arange(5,device=q.device)).clamp_max(nk-1).to(torch.int32)[:,None]
            def mask(batch,head,query,key):
                return (query<t)&(key//4==patch[batch,query.clamp_max(t-1)])
            bm=BlockMask.from_kv_blocks(count,indices,BLOCK_SIZE=block,mask_mod=mask,seq_lengths=(t,k.size(2)))
            attended=self.attention(q,k,v,block_mask=bm)
        elif self.backend=='compiled' and not torch.compiler.is_compiling():
            attended=self.compiled(q,k,v,patch.unsqueeze(-1))
        else:attended=_fourway(q,k,v,patch)
        contribution=self.output(attended.transpose(1,2).reshape(b,r,t,self.dim))
        if ablate:contribution=torch.zeros_like(contribution)
        return fine+contribution
