"""Experimental causal global MHA using native SDPA (no dense attention mask)."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from cuda_runtime.compile import CompiledMethod


def _rotate_pair(q, k, cosine, sine):
    """Apply interleaved-pair RoPE rotation to queries and keys (coarse MHA)."""
    def rotate(x):
        even, odd = x[..., 0::2].float(), x[..., 1::2].float()
        return torch.stack((even * cosine - odd * sine,
                            even * sine + odd * cosine), dim=-1).flatten(-2).to(x.dtype)
    return rotate(q), rotate(k)


def _rope_tables(length,head_dim,device):
    frequency=10000.**(-torch.arange(0,head_dim,2,device=device).float()/head_dim)
    angles=torch.arange(length,device=device).float()[:,None]*frequency
    return angles.cos()[None,:,None,:],angles.sin()[None,:,None,:]


class GlobalAttention(nn.Module):
    """Global causal Flash SDPA with the same qkv/out checkpoint layout as SWA."""
    def __init__(self, dim=64, heads=2, position_encoding="rope", *, backend="auto"):
        super().__init__()
        if min(dim, heads) < 1 or dim % heads:
            raise ValueError("positive dimensions and a head count dividing width are required")
        if position_encoding not in ("none", "rope"):
            raise ValueError("SDPA global attention supports none or rope")
        if backend not in ("auto", "flash"):
            raise ValueError("backend must be auto or flash")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.position_encoding = position_encoding
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self.backend = backend
        self.use_compile = True

    def prepare(self, length, device):
        """Grow reusable tables; changing token counts does not change buffers."""
        device = torch.device(device)
        if self.position_encoding != 'rope':
            return
        if self.rope_cos is None or self.rope_cos.device != device or self.rope_cos.size(1) < length:
            capacity = 1 << (max(128, length) - 1).bit_length()
            self.rope_cos, self.rope_sin = _rope_tables(capacity, self.head_dim, device)

    def prepared_resources(self):
        return (self.rope_cos, self.rope_sin)

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.prepare(x.size(1), x.device)
            if x.is_cuda and self.use_compile:
                if getattr(self,'_compiled_forward',None) is None:
                    self._compiled_forward=CompiledMethod('_forward')
                return self._compiled_forward(self,x)
        return self._forward(x)

    def _forward(self, x):
        q,k,v=self.qkv(x).unflatten(-1,(3,self.heads,self.head_dim)).unbind(2)
        if self.position_encoding=='rope':
            cosine,sine=self.rope_cos,self.rope_sin
            if cosine is None:
                cosine,sine=_rope_tables(x.size(1),self.head_dim,x.device)
            q,k=_rotate_pair(q,k,cosine[:, :x.size(1)],sine[:, :x.size(1)])
        q,k,v=q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
        if self.backend=='flash' and x.is_cuda:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        else:
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        return self.out(y.transpose(1,2).flatten(2))
