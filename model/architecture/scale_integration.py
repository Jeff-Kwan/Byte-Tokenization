"""Causal integration of fine tokens with the latest completed coarse patch."""
import torch
from torch import nn
from torch.nn import functional as F


def align_completed(coarse, closed):
    """Gather completed patch features; use zeros before the first emission."""
    padded = F.pad(coarse, (0, 0, 1, 0))
    index = closed.cumsum(-1)[..., None].expand(*closed.shape, coarse.size(-1))
    return padded.gather(2, index)


from cuda_runtime.compile import CompiledMethod


class FiLMFusion(nn.Module):
    """Coarse-conditioned scale/shift, using the actual norm/projection modules."""

    def __init__(self, dim, coarse_dim=None):
        super().__init__()
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(dim if coarse_dim is None else coarse_dim, eps=1e-5)
        self.modulation = nn.Linear(dim if coarse_dim is None else coarse_dim, 2 * dim, bias=False)
        self.use_compile = False
        self._compiled_fuse = CompiledMethod('_fuse')
        self._compiled_prepare = CompiledMethod('_prepare_fine')

    def _prepare_fine(self, skip):
        return self.skip_norm(skip)

    def prepare_fine(self, skip):
        if self.use_compile and skip.is_cuda and not torch.compiler.is_compiling():
            return self._compiled_prepare(self, skip)
        return self._prepare_fine(skip)

    def _fuse(self, skip, coarse, closed, ablate=False):
        return self.forward_prepared(self._prepare_fine(skip), coarse, closed, ablate)

    def forward_prepared(self, fine, coarse, closed, ablate=False):
        # Coarse projection runs once per patch, before alignment to fine time.
        parameters = align_completed(self.modulation(self.coarse_norm(coarse)), closed)
        if ablate:
            parameters = torch.zeros_like(parameters)
        scale, shift = parameters.chunk(2, dim=-1)
        return fine * (1 + scale) + shift

    def forward(self, skip, coarse, closed, ablate=False):
        if self.use_compile and skip.is_cuda and not torch.compiler.is_compiling():
            return self._compiled_fuse(self, skip, coarse, closed, ablate)
        return self._fuse(skip, coarse, closed, ablate)


class CoModulationFusion(nn.Module):
    """Symmetric projected modulation; eager and compiled share one method."""

    def __init__(self, dim, coarse_dim=None):
        super().__init__()
        coarse_dim = dim if coarse_dim is None else coarse_dim
        self.skip_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse_norm = nn.RMSNorm(coarse_dim, eps=1e-5)
        self.coarse_project = nn.Linear(coarse_dim, 2 * dim, bias=False)
        self.fine_project = nn.Linear(dim, 2 * dim, bias=False)
        self.use_compile = False
        self._compiled_fuse = CompiledMethod('_fuse')
        self._compiled_prepare = CompiledMethod('_prepare_fine')

    def _prepare_fine(self, skip):
        return self.fine_project(self.skip_norm(skip))

    def prepare_fine(self, skip):
        if self.use_compile and skip.is_cuda and not torch.compiler.is_compiling():
            return self._compiled_prepare(self, skip)
        return self._prepare_fine(skip)

    def _fuse(self, skip, coarse, closed, ablate=False):
        return self.forward_prepared(self._prepare_fine(skip), coarse, closed, ablate)

    def forward_prepared(self, fine, coarse, closed, ablate=False):
        parameters = align_completed(self.coarse_project(self.coarse_norm(coarse)), closed)
        if ablate:
            parameters = torch.zeros_like(parameters)
        u1, u2 = parameters.chunk(2, dim=-1)
        # Fine projection precedes broadcast to routes in the elementwise merge.
        v1, v2 = fine.chunk(2, dim=-1)
        return (1 + u1) * v1 + (1 + v2) * u2

    def forward(self, skip, coarse, closed, ablate=False):
        if self.use_compile and skip.is_cuda and not torch.compiler.is_compiling():
            return self._compiled_fuse(self, skip, coarse, closed, ablate)
        return self._fuse(skip, coarse, closed, ablate)


def make_scale_integration(dim, kind="film", coarse_dim=None, *, heads=None):
    """Build one of the three retained fusion arms: film, co-modulation, slot-flex."""
    if kind == "slot-flex":
        if heads is None:
            raise ValueError("slot-flex requires the fine decoder head count")
        from model.architecture.slot_fusion import SlotCrossAttentionFusion
        return SlotCrossAttentionFusion(dim, coarse_dim, heads=heads, backend="flex")
    if kind == "film":
        return FiLMFusion(dim, coarse_dim)
    if kind == "co-modulation":
        return CoModulationFusion(dim, coarse_dim)
    raise ValueError("scale integration must be film, co-modulation or slot-flex")
