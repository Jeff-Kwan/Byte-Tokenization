"""Local torch.compile wrappers around native PyTorch RMSNorm/MLP arithmetic.

No custom normalization kernel or parameter replacement. Sequence mixing,
routing and replay scheduling remain outside these compiled regions.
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
    def __init__(self, function):
        self.function = function
        self.variants = {}

    @staticmethod
    def _argument_key(value):
        if isinstance(value, torch.Tensor):
            # Width/parameter shapes are architectural. Leading activation
            # dimensions deliberately exclude concrete batch/sequence sizes.
            shape = tuple(value.shape) if value.ndim <= 2 else (
                value.shape[-1], tuple(size <= 1 for size in value.shape[:-1]))
            return (type(value), value.device.type, value.dtype, value.requires_grad,
                    value.ndim, shape, value.is_contiguous(), value.stride(-1))
        return value

    def __call__(self, *args):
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
    return model
