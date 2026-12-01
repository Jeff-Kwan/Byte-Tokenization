"""Experimental causal global MHA using native SDPA (no dense attention mask)."""
import torch
from torch.nn import functional as F
from model.local_attention import LocalAttention, _rotate_pair
from model.fused_regions import _CompiledRegion


class GlobalAttention(LocalAttention):
    """Same projection/checkpoint layout as LocalAttention; global causal support.

    ALiBi is deliberately unsupported: a dense additive mask would defeat the
    Flash path. Use global FlexAttention for an ALiBi-preserving control.
    Inherits LocalAttention so existing replay adapters retain positional buffers.
    """
    def __init__(self, dim=64, heads=2, position_encoding="rope", *, backend="auto"):
        if position_encoding not in ("none", "rope"):
            raise ValueError("SDPA global attention supports none or rope; use Flex for ALiBi")
        if backend not in ("auto", "flash", "cudnn"):
            raise ValueError("backend must be auto, flash, or cudnn")
        super().__init__(dim, heads, window=1, position_encoding=position_encoding)
        self.backend = backend
        self.use_compile = True

    def prepare(self, length, device):
        shape = (length, torch.device(device))
        if shape != self.mask_shape:
            if self.position_encoding == "rope":
                frequency = 10000. ** (-torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
                angles = torch.arange(length, device=device).float()[:, None] * frequency
                self.rope_cos = angles.cos()[None, :, None, :]
                self.rope_sin = angles.sin()[None, :, None, :]
            self.mask_shape = shape

    def forward(self, x):
        if torch.compiler.is_compiling():
            # Whole-block compilation retains symbolic lengths, without Python
            # cache dispatch or concrete prepared-buffer shapes in its guards.
            return _mixer(x, self.qkv.weight, self.out.weight, self.heads,
                          self.position_encoding, self.backend, None, None)
        self.prepare(x.size(1), x.device)
        cosine = self.rope_cos if self.position_encoding == "rope" else None
        sine = self.rope_sin if self.position_encoding == "rope" else None
        function = _compiled_mixer if x.is_cuda and self.use_compile else _mixer
        backend = self.backend if x.is_cuda else "auto"
        return function(x, self.qkv.weight, self.out.weight, self.heads,
                        self.position_encoding, backend, cosine, sine)


def _mixer(x, qkv_weight, out_weight, heads, position, backend, cosine, sine):
    head_dim = x.shape[-1] // heads
    q, k, v = F.linear(x, qkv_weight).unflatten(-1, (3, heads, head_dim)).unbind(2)
    if position == "rope":
        if cosine is None:
            frequency = 10000. ** (-torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
            angles = torch.arange(x.size(1), device=x.device).float()[:, None] * frequency
            cosine, sine = angles.cos()[None, :, None, :], angles.sin()[None, :, None, :]
        q, k = _rotate_pair(q, k, cosine, sine)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if backend == "cudnn":
        y = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q, k, v, None, torch.is_grad_enabled(), 0., True, False)[0]
    elif backend == "flash":
        y = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0., True, return_debug_mask=False)[0]
    else:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
    return F.linear(y.transpose(1, 2).flatten(2), out_weight)


_compiled_mixer = _CompiledRegion(_mixer)


def configure_coarse_mixers(model,choices):
    """Configure independent coarse encoder mixers and the middle decoder."""
    if len(choices)!=len(model.stages)-1 or any(x not in ('swa','global-rope') for x in choices):
        raise ValueError('one swa/global-rope choice per coarse stage required')
    for i,kind in enumerate(choices,1):
        if kind=='swa':continue
        owners=[model.stages[i]]
        if i==1 and hasattr(model,'middle_post'):owners.append(model.middle_post)
        for owner in owners:
            for block in owner:
                if not hasattr(block,'attention'):continue
                old=block.attention
                with torch.random.fork_rng(devices=[]):
                    replacement=GlobalAttention(old.qkv.in_features,old.heads,'rope',backend='flash')
                replacement=replacement.to(device=old.qkv.weight.device,dtype=old.qkv.weight.dtype)
                replacement.qkv.load_state_dict(old.qkv.state_dict());replacement.out.load_state_dict(old.out.state_dict())
                replacement.train(old.training);block.attention=replacement
    return model


def use_coarse_rope(model):
    if len(model.stages)<2:raise ValueError('global-rope coarse mixer requires a hierarchy')
    return configure_coarse_mixers(model,['global-rope']*(len(model.stages)-1))
