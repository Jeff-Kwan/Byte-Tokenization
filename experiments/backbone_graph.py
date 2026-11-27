"""CUDA graph replay for fixed-shape byte and packed coarse GDN training passes."""
from collections import deque
import gc
import warnings

import torch
from torch import nn


class _ByteBackbone(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, tokens):
        return self.backbone(input_ids=tokens).last_hidden_state


def capture_byte_backbone(model, batch_size, length, device):
    """Return a tensor-only training callable sharing the model's backbone parameters."""
    backbone = _ByteBackbone(model.scales[0])
    tokens = torch.zeros(batch_size, length, device=device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return torch.cuda.make_graphed_callables(backbone, (tokens,), num_warmup_iters=2)


def _capture_coarse(scale, sequence):
    names, parameters = zip(*scale.named_parameters())

    def forward(x, *weights):
        return torch.func.functional_call(
            scale, dict(zip(names, weights)), (), {"inputs_embeds": x}).last_hidden_state

    # Fresh autograd leaves keep capture independent of earlier eager outputs.
    # The views share the optimizer's weight storage and need no copies on replay.
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    sample = torch.zeros_like(sequence, requires_grad=True)
    with torch.cuda.device(sequence.device), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        graph = torch.cuda.make_graphed_callables(forward, (sample, *leaves), num_warmup_iters=2)
    return lambda x: graph(x, *parameters)


class CoarseBackboneGraphs:
    """Replay recurrent padded shapes, with a separate graph pool per scale and shape.

    Use for full training batches with one forward followed by backward per model.
    Each replay reuses its captured activation and gradient storage.
    """

    def __init__(self, model, max_shapes=2):
        if max_shapes < 0:
            raise ValueError("max_shapes must be nonnegative")
        self.scales = model.scales
        self.max_shapes = max_shapes
        self._graphs = [{} for _ in self.scales]
        self._recent = [deque(maxlen=32) for _ in self.scales]

    def clear(self):
        """Release graph pools after the current backward has finished."""
        for graphs, recent in zip(self._graphs, self._recent):
            graphs.clear()
            recent.clear()
        gc.collect()

    def __call__(self, scale_index, sequence):
        scale = self.scales[scale_index]
        if (not self.max_shapes or not sequence.is_cuda or not scale.training
                or not torch.is_grad_enabled() or not sequence.requires_grad
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return scale(inputs_embeds=sequence).last_hidden_state

        key = (sequence.device, sequence.dtype, sequence.shape)
        graphs = self._graphs[scale_index]
        recent = self._recent[scale_index]
        seen = key in recent
        recent.append(key)
        if key in graphs:
            return graphs[key](sequence)
        if seen and len(graphs) >= self.max_shapes:
            stale = next((shape for shape in graphs if shape not in recent), None)
            if stale is not None:
                del graphs[stale]
                gc.collect()
        if seen and len(graphs) < self.max_shapes:
            try:
                graphs[key] = _capture_coarse(scale, sequence)
            except torch.OutOfMemoryError:
                self.max_shapes = 0
            else:
                return graphs[key](sequence)
            # Leave the exception context first to release temporary capture tensors.
            self.clear()
            torch.cuda.empty_cache()
            warnings.warn("Coarse CUDA graph capture ran out of memory. Using eager coarse layers.", stacklevel=2)
        return scale(inputs_embeds=sequence).last_hidden_state
