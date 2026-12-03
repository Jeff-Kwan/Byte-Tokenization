"""Small CPU SDPA reference for SWA functional controls."""
import torch
from torch.nn import functional as F
from model.architecture.local_attention import LocalAttention
from model.architecture.global_attention import GlobalAttention


def cpu_attention(model):
    for module in model.modules():
        if isinstance(module,LocalAttention) and not isinstance(module,GlobalAttention):
            module.prepare=lambda *args:None
            slopes=module.slopes
            window=module.window
            def attention(q,k,v,*,block_mask=None,score_mod=None,slopes=slopes,window=window):
                n=q.size(-2);i=torch.arange(n);delta=i[None,:]-i[:,None]
                bias=slopes[:,None,None]*delta
                bias=bias.masked_fill((delta>0)|(delta<=-window),float('-inf'))
                return F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            module.attention=attention
    return model
