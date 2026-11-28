"""CUDA graph replay for byte models and packed hierarchy stages."""
from collections import deque
import gc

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


def _capture_stage(scale, sequence, convolutional, pool=None):
    names, parameters = zip(*scale.named_parameters())

    def forward(x, *weights):
        if convolutional:
            return torch.func.functional_call(scale, dict(zip(names, weights)), (x,))
        return torch.func.functional_call(
            scale, dict(zip(names, weights)), (), {"inputs_embeds": x}).last_hidden_state

    # Fresh autograd leaves keep capture independent of earlier eager outputs.
    # The views share the optimizer's weight storage and need no copies on replay.
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    sample = torch.zeros_like(sequence, requires_grad=sequence.requires_grad)
    with torch.cuda.device(sequence.device), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        graph = torch.cuda.make_graphed_callables(forward, (sample, *leaves), num_warmup_iters=2, pool=pool)
    return lambda x: graph(x, *parameters)


class CoarseBackboneGraphs:
    """Replay recurrent padded shapes, with a separate graph pool per scale and shape.

    Use for full training batches with one forward followed by backward per model.
    Each replay reuses its captured activation and gradient storage.
    """

    def __init__(self, model, max_shapes=2, *, convolutional=False):
        if max_shapes < 0:
            raise ValueError("max_shapes must be nonnegative")
        self.convolutional = convolutional
        self.scales = model.stages if convolutional else model.scales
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
        if self.convolutional and scale_index not in (0, len(self.scales) - 1) and self.max_shapes:
            length = sequence.size(1)
            padded = torch.nn.functional.pad(sequence, (0, 0, 0, (-length) % 256))
            return self._run(scale_index, padded)[:, :length]
        return self._run(scale_index, sequence)

    def _run(self, scale_index, sequence):
        scale = self.scales[scale_index]
        if (not self.max_shapes or not sequence.is_cuda or not scale.training
                or not torch.is_grad_enabled() or not sequence.requires_grad
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return scale(sequence) if self.convolutional else scale(inputs_embeds=sequence).last_hidden_state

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
            graphs[key] = _capture_stage(scale, sequence, self.convolutional)
            return graphs[key](sequence)
        return scale(sequence) if self.convolutional else scale(inputs_embeds=sequence).last_hidden_state


class HybridBackboneGraphs:
    """Replay hybrid stages; max_shapes=0 keeps only byte-resolution replay.

    Coarse computation retains 256-token padding even when replay is disabled.
    """

    def __init__(self, model, max_shapes=2):
        self.max_shapes = max_shapes
        self.graphs = {}
        self.recent = {}
        self.pools = {}

    def clear(self):
        self.graphs.clear()
        self.recent.clear()
        self.pools.clear()
        gc.collect()

    def __call__(self, name, module, inputs, *, coarse=False, convolutional=True):
        from torch.nn import functional as F
        length = inputs.size(1)
        if coarse:
            inputs = F.pad(inputs, (0, 0, 0, (-length) % 256))
        limit = self.max_shapes if coarse else max(1, self.max_shapes)
        shape = (inputs.device, inputs.dtype, inputs.shape)
        graphs = self.graphs.setdefault(name, {})
        recent = self.recent.setdefault(name, deque(maxlen=32))
        seen = shape in recent
        recent.append(shape)
        if shape not in graphs and seen:
            stale = next((key for key in graphs if key not in recent), None)
            if stale is not None:
                del graphs[stale]
                gc.collect()
            if len(graphs) < limit:
                # Capture failures propagate to the caller with the original configuration.
                pool = self.pools.setdefault(name, torch.cuda.graph_pool_handle())
                graphs[shape] = _capture_stage(module, inputs, convolutional, pool=pool)
        if shape in graphs:
            result = graphs[shape](inputs)
        elif not convolutional:
            result = module(inputs_embeds=inputs).last_hidden_state
        else:
            result = module(inputs)
        return result[:, :length]


class AttentionBackboneGraphs(CoarseBackboneGraphs):
    """Replay complete SWA blocks; retain each captured shape's attention masks.

    The model handles coarse 128-token padding. Byte replay remains enabled
    when max_shapes=0 disables coarse replay. Each shape owns its graph pool.
    """

    def __init__(self, model, max_shapes=2):
        super().__init__(model, max_shapes=max_shapes, convolutional=True)

    def __call__(self, scale_index, sequence):
        from model.local_attention import LocalAttention
        scale = self.scales[scale_index]
        limit = max(1, self.max_shapes) if scale_index == 0 else self.max_shapes
        if (not limit or not sequence.is_cuda or not scale.training
                or not torch.is_grad_enabled() or not sequence.requires_grad
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return scale(sequence)
        key = (sequence.device, sequence.dtype, sequence.shape)
        graphs, recent = self._graphs[scale_index], self._recent[scale_index]
        seen = key in recent
        recent.append(key)
        if key in graphs:
            return graphs[key](sequence)
        if seen:
            stale = next((shape for shape in graphs if shape not in recent), None)
            if len(graphs) >= limit and stale is not None:
                del graphs[stale]
                gc.collect()
            if len(graphs) < limit:
                resources = []
                for module in scale.modules():
                    if isinstance(module, LocalAttention):
                        module.prepare(sequence.size(1), sequence.device)
                        resources.append((module.block_mask, module.rope_cos, module.rope_sin))
                replay = _capture_stage(scale, sequence, convolutional=True)
                # Later shape preparation replaces module.block_mask. Keep the
                # captured masks alive for as long as their graph can replay.
                replay.attention_resources = resources
                graphs[key] = replay
                return replay(sequence)
        return scale(sequence)
