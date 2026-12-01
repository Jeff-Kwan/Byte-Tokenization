"""Frozen pre-optimization pool for matched performance controls."""
import torch
from model.pooling import MeanQueryAttentionPool

class CurrentFlexPool(MeanQueryAttentionPool):
    """Identical mean-query NoPE MHA, executed with patch-local FlexAttention."""
    def __init__(self, dim, out_dim=None, heads=2):
        super().__init__(dim, out_dim, heads)
        from model.compiled_attention import CompiledAttention
        self.flex = CompiledAttention()

    def forward_prepared(self, prepared, ends, *, rows=None):
        if not prepared[0].is_cuda:
            return super().forward_prepared(prepared, ends, rows=rows)
        from torch.nn.attention.flex_attention import BlockMask
        keys, values, prefix = prepared
        mean = self.mean.forward_prepared((prefix,), ends, rows=rows)
        query = self.query(self.query_norm(mean))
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
        block=128;nk=(length+block-1)//block
        first=torch.arange((n+block-1)//block,device=q.device)*block
        low=bounds[:,first]//block
        high=(bounds[:,(first+block).clamp_max(n)]+block-1)//block
        count=(high-low).to(torch.int32)[:,None].contiguous()
        indices=(low[...,None]+torch.arange(nk,device=q.device)).clamp_max(nk-1).to(torch.int32)[:,None].contiguous()
        def mask(batch,head,qi,ki):
            count=bounds.shape[1]-1
            at=qi.clamp_max(count-1)
            return (qi<count)&(ki>=bounds[batch,at])&(ki<bounds[batch,at+1])
        bm=BlockMask.from_kv_blocks(count,indices,BLOCK_SIZE=block,mask_mod=mask,seq_lengths=(n,length))
        attended=self.flex(q,k,v,block_mask=bm)
        merged=attended.transpose(1,2).reshape(b,g,n,d)
        return self.output(merged).float()
