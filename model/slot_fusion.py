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
        if self.backend=='flex':
            block=128;nq=(t+block-1)//block;nk=(k.size(2)+block-1)//block
            starts=torch.arange(nq,device=q.device)*block
            low=patch[:,starts]*4//block
            high=(patch[:,(starts+block-1).clamp_max(t-1)]*4+3)//block
            count=(high-low+1).to(torch.int32)[:,None]
            # <=128 emissions/query tile => <=512 slots, spanning <=5 KV tiles.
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
