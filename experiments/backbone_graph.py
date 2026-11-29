"""CUDA graph replay for byte models and packed hierarchy stages."""
from collections import deque
import gc

import torch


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


class AttentionBackboneGraphs(CoarseBackboneGraphs):
    """Replay complete SWA blocks; retain each captured shape's attention masks.

    The cache is bounded and non-evicting. Shapes admitted to the cache keep
    their CUDA graph for the whole run, so no captured graph is destroyed while
    training is in flight. Once the cache is full, further shapes run on the
    ordinary compiled path. Destroying a graphed callable is unsafe here:
    ``make_graphed_callables`` retains reference cycles, so unreachable graphs
    are only reclaimed by the cyclic collector, which can run during capture or
    replay and free a private graph pool out from under queued kernels.
    """

    def __init__(self, model, max_shapes=2):
        super().__init__(model, max_shapes=max_shapes, convolutional=True)

    def clear(self):
        """Release graph pools only after every queued kernel has completed."""
        torch.cuda.synchronize()
        super().clear()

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
        if seen and len(graphs) < limit:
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
        # Cache full or shape not yet recurring: ordinary compiled attention.
        return scale(sequence)
