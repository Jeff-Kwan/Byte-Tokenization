"""Causal integration of fine tokens with the latest completed coarse patch."""
import torch
from torch import nn
from torch.nn import functional as F


def align_completed(coarse, closed):
    """Gather completed patch features; use zeros before the first emission."""
    padded = F.pad(coarse, (0, 0, 1, 0))
    index = closed.cumsum(-1)[..., None].expand(*closed.shape, coarse.size(-1))
    return padded.gather(2, index)


class SkipFusion(nn.Module):
    """Per-scale RMSNorm followed by concatenation and linear projection."""

    def __init__(self, dim, coarse_dim=None):
        super().__init__()
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(dim if coarse_dim is None else coarse_dim, eps=1e-5)
        self.project = nn.Linear(dim + (dim if coarse_dim is None else coarse_dim), dim, bias=False)

    def forward(self, skip, coarse, closed, ablate=False):
        aligned = align_completed(self.coarse_norm(coarse), closed)
        if ablate:
            aligned = torch.zeros_like(aligned)
        return self.project(torch.cat((self.skip_norm(skip).expand(*aligned.shape[:-1], -1), aligned), dim=-1))


class FiLMFusion(nn.Module):
    """Use coarse-conditioned channel scale and shift on normalized fine tokens.

    Bias-free modulation makes missing/ablated coarse context exactly neutral.
    Projection weights use the standard Linear initialization; no zero-init delay.
    """

    def __init__(self, dim, coarse_dim=None):
        super().__init__()
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(dim if coarse_dim is None else coarse_dim, eps=1e-5)
        self.modulation = nn.Linear(dim if coarse_dim is None else coarse_dim, 2 * dim, bias=False)

    def forward(self, skip, coarse, closed, ablate=False):
        function = (_compiled_film if getattr(self, "use_compile", False) and not torch.compiler.is_compiling()
                    else _film)
        return function(skip, coarse, closed.unsqueeze(-1), self.skip_norm.weight,
                        self.coarse_norm.weight, self.modulation.weight, self.skip_norm.eps, ablate)


def _film(skip, coarse, closed_column, skip_weight, coarse_weight, modulation, eps, ablate):
    normalized_coarse = F.rms_norm(coarse, (coarse.shape[-1],), coarse_weight, eps)
    parameters = align_completed(F.linear(normalized_coarse, modulation), closed_column.squeeze(-1))
    if ablate:
        parameters = torch.zeros_like(parameters)
    scale, shift = parameters.chunk(2, dim=-1)
    normalized_skip = F.rms_norm(skip, (skip.shape[-1],), skip_weight, eps)
    return normalized_skip * (1 + scale) + shift


from model.fused_regions import _CompiledRegion
_compiled_film = _CompiledRegion(_film)


class CoModulationFusion(nn.Module):
    """Two bias-free projected streams with symmetric channel modulation."""

    def __init__(self, dim, coarse_dim=None):
        super().__init__()
        coarse_dim = dim if coarse_dim is None else coarse_dim
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(coarse_dim, eps=1e-5)
        self.coarse_project = nn.Linear(coarse_dim, 2 * dim, bias=False)
        self.fine_project = nn.Linear(dim, 2 * dim, bias=False)

    def forward(self, skip, coarse, closed, ablate=False):
        function = (_compiled_co_modulation if getattr(self, "use_compile", False)
                    and not torch.compiler.is_compiling() else _co_modulation)
        return function(skip, coarse, closed.unsqueeze(-1), self.skip_norm.weight,
                        self.coarse_norm.weight, self.fine_project.weight,
                        self.coarse_project.weight, self.skip_norm.eps, ablate)


def _co_modulation(skip, coarse, closed_column, skip_weight, coarse_weight,
                   fine_project, coarse_project, eps, ablate):
    normalized_coarse = F.rms_norm(coarse, (coarse.shape[-1],), coarse_weight, eps)
    # Project at patch resolution, before broadcasting to byte positions.
    parameters = align_completed(F.linear(normalized_coarse, coarse_project),
                                 closed_column.squeeze(-1))
    if ablate:
        parameters = torch.zeros_like(parameters)
    u1, u2 = parameters.chunk(2, dim=-1)
    normalized_skip = F.rms_norm(skip, (skip.shape[-1],), skip_weight, eps)
    v1, v2 = F.linear(normalized_skip, fine_project).chunk(2, dim=-1)
    return (1 + u1) * v1 + (1 + v2) * u2


_compiled_co_modulation = _CompiledRegion(_co_modulation)


def make_scale_integration(dim, kind="concat", coarse_dim=None, *, heads=None):
    if kind in ("slot-flex", "slot-direct"):
        if kind == "slot-flex" and heads is None:
            raise ValueError("slot-flex requires the fine decoder head count")
        from model.slot_fusion import SlotCrossAttentionFusion
        return SlotCrossAttentionFusion(dim, coarse_dim, heads=1 if kind=="slot-direct" else heads, direct=kind=="slot-direct", backend="flex" if kind=="slot-flex" else "compiled")
    if kind == "concat":
        return SkipFusion(dim, coarse_dim)
    if kind == "film":
        return FiLMFusion(dim, coarse_dim)
    if kind == "co-modulation":
        return CoModulationFusion(dim, coarse_dim)
    raise ValueError("scale integration must be concat, film, co-modulation, slot-flex or slot-direct")
