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

    def __init__(self, dim):
        super().__init__()
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(dim, eps=1e-5)
        self.project = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, skip, coarse, closed, ablate=False):
        aligned = align_completed(self.coarse_norm(coarse), closed)
        if ablate:
            aligned = torch.zeros_like(aligned)
        return self.project(torch.cat((self.skip_norm(skip).expand_as(aligned), aligned), dim=-1))


class FiLMFusion(nn.Module):
    """Use coarse-conditioned channel scale and shift on normalized fine tokens.

    Bias-free modulation makes missing/ablated coarse context exactly neutral.
    Projection weights use the standard Linear initialization; no zero-init delay.
    """

    def __init__(self, dim):
        super().__init__()
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(dim, eps=1e-5)
        self.modulation = nn.Linear(dim, 2 * dim, bias=False)

    def forward(self, skip, coarse, closed, ablate=False):
        # Project at patch resolution once, before gathering to fine positions.
        parameters = align_completed(self.modulation(self.coarse_norm(coarse)), closed)
        if ablate:
            parameters = torch.zeros_like(parameters)
        scale, shift = parameters.chunk(2, dim=-1)
        return self.skip_norm(skip) * (1 + scale) + shift


def make_scale_integration(dim, kind="concat"):
    if kind == "concat":
        return SkipFusion(dim)
    if kind == "film":
        return FiLMFusion(dim)
    raise ValueError("scale integration must be concat or film")
