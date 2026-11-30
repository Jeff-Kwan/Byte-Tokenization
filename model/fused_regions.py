"""Local torch.compile wrappers around native PyTorch RMSNorm/MLP arithmetic.

No custom normalization kernel or parameter replacement. Sequence mixing,
routing and replay scheduling remain outside these compiled regions.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _norm(x, weight, shape, eps):
    return F.rms_norm(x, shape, weight, eps)


def _mlp_residual(x, norm_weight, up_weight, down_weight, eps):
    normalized = F.rms_norm(x, (x.shape[-1],), norm_weight, eps)
    hidden = F.silu(F.linear(normalized, up_weight))
    return x + F.linear(hidden, down_weight)


compiled_norm = torch.compile(_norm, fullgraph=True, dynamic=True)
compiled_mlp_residual = torch.compile(_mlp_residual, fullgraph=True, dynamic=True)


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
