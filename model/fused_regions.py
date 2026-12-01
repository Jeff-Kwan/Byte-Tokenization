"""Native PyTorch compilation for arithmetic regions and complete byte blocks.

No custom normalization kernel or parameter replacement. Routing and replay
scheduling remain outside the compiled regions.
"""
import torch
import types
from torch import nn
from torch.nn import functional as F


def _norm(x, weight, shape, eps):
    return F.rms_norm(x, shape, weight, eps)


def _mlp_residual(x, norm_weight, up_weight, down_weight, eps):
    normalized = F.rms_norm(x, (x.shape[-1],), norm_weight, eps)
    hidden = F.silu(F.linear(normalized, up_weight))
    return x + F.linear(hidden, down_weight)


class _CompiledRegion:
    """Non-evicting semantic variants; batch/sequence sizes remain dynamic.

    Dynamo's limit belongs to a Python code object, not to an individual
    torch.compile wrapper. Clone the code object for each stable execution
    context so widths, dtypes and capture contexts cannot exhaust one cache.
    """
    def __init__(self, function, *, static_architecture=False):
        self.function = function
        self.static_architecture=static_architecture
        self.variants = {}

    @staticmethod
    def _argument_key(value):
        if hasattr(value,'mask_mod') and hasattr(value,'BLOCK_SIZE'):
            return ('block_mask',value.BLOCK_SIZE,getattr(value.mask_mod,'__code__',None))
        if isinstance(value, torch.Tensor):
            # Width/parameter shapes are architectural. Leading activation
            # dimensions deliberately exclude concrete batch/sequence sizes.
            shape = tuple(value.shape) if value.ndim <= 2 else (
                value.shape[-1], tuple(size <= 1 for size in value.shape[:-1]))
            return (type(value), value.device.type, value.dtype, value.requires_grad,
                    value.ndim, shape, value.is_contiguous(), value.stride(-1))
        return value

    def __call__(self, *args):
        if self.static_architecture:
            # Only batch/token axes are dynamic. Detached capture leaves must
            # not turn architecture widths/head geometry into symbolic divides.
            for value in args[1:]:
                if isinstance(value,torch.Tensor):torch._dynamo.mark_static(value)
            torch._dynamo.mark_static(args[0],args[0].ndim-1)
        key = (torch.is_grad_enabled(), torch.is_autocast_enabled('cuda'),
               torch.get_autocast_dtype('cuda'), torch.is_autocast_cache_enabled(),
               tuple(self._argument_key(value) for value in args))
        compiled = self.variants.get(key)
        if compiled is None:
            code = self.function.__code__.replace(
                co_name=f'{self.function.__name__}_variant_{len(self.variants)}')
            function = types.FunctionType(code, self.function.__globals__, code.co_name,
                                          self.function.__defaults__, self.function.__closure__)
            compiled = torch.compile(function, fullgraph=True, dynamic=True)
            self.variants[key] = compiled
        return compiled(*args)


compiled_norm = _CompiledRegion(_norm)
compiled_mlp_residual = _CompiledRegion(_mlp_residual)


def _byte_block(x,an,aw,ao,mn,up,down,eps,mlp_eps,mask,slopes):
    from torch.nn.attention.flex_attention import flex_attention
    y=F.rms_norm(x,(x.shape[-1],),an,eps)
    heads=slopes.numel()
    q,k,v=F.linear(y,aw).unflatten(-1,(3,heads,x.shape[-1]//heads)).unbind(2)
    def score_mod(score,b,h,q,k):
        return score+slopes[h]*(k-q)
    y=flex_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                     block_mask=mask,score_mod=score_mod)
    x=x+F.linear(y.transpose(1,2).flatten(2),ao)
    y=F.rms_norm(x,(x.shape[-1],),mn,mlp_eps)
    return x+F.linear(F.silu(F.linear(y,up)),down)


compiled_byte_block=_CompiledRegion(_byte_block,static_architecture=True)


def enable_fused_regions(model):
    """Compile block arithmetic, retaining native modules and checkpoint layout."""
    from model.attention_hierarchy import LocalAttentionBlock
    for module in model.modules():
        if isinstance(module, LocalAttentionBlock):
            mlp = module.mlp
            # A future activation, biased projection or norm change must use
            # its native expression rather than silently inherit this kernel.
            module.fused_regions = (
                type(module.attention_norm) is nn.RMSNorm
                and type(module.mlp_norm) is nn.RMSNorm
                and module.attention_norm.weight is not None
                and module.mlp_norm.weight is not None
                and isinstance(mlp, nn.Sequential) and len(mlp) == 3
                and type(mlp[0]) is nn.Linear and type(mlp[1]) is nn.SiLU
                and not mlp[1].inplace and type(mlp[2]) is nn.Linear
                and mlp[0].bias is None and mlp[2].bias is None
                and mlp[0].in_features == mlp[2].out_features
                and mlp[0].out_features == mlp[2].in_features
                and module.attention_norm.normalized_shape == (mlp[0].in_features,)
                and module.mlp_norm.normalized_shape == (mlp[0].in_features,))
    from model.pooling import MeanQueryAttentionPool
    for module in model.modules():
        if isinstance(module,MeanQueryAttentionPool):
            module.compile_preparation=(type(module.kv_norm) is nn.RMSNorm
                and module.kv_norm.weight is not None
                and type(module.key) is nn.Linear and module.key.bias is None
                and type(module.value) is nn.Linear and module.value.bias is None)
    owners=[model.stages[0]] if hasattr(model,'stages') else []
    if getattr(model,'post',None) is not None:owners.append(model.post)
    for owner in owners:
        for module in owner.modules():
            if isinstance(module,LocalAttentionBlock) and module.fused_regions:
                module.whole_byte_compile=True
    return model
