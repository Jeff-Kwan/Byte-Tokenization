"""Native compiled RMSNorm, vocabulary projection and per-position CE.

No parameter replacement or precision override: autocast retains native Linear
precision and cross entropy accumulates in float32. Logits are optional outputs.
"""
from torch.nn import functional as F
from model.fused_regions import _CompiledRegion


def norm_linear_ce(hidden, norm_weight, readout_weight, targets, eps=1e-5, return_logits=False):
    normalized = F.rms_norm(hidden, (hidden.shape[-1],), norm_weight, eps)
    logits = F.linear(normalized, readout_weight)
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             targets.reshape(-1), reduction='none').reshape_as(targets)
    return (logits, losses) if return_logits else losses


compiled_norm_linear_ce = _CompiledRegion(norm_linear_ce)
