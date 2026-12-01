"""Fixed-shape deterministic policy preparation; random draws stay outside replay."""
from collections import deque

import torch
from execution.cache import ReplayCache


class PolicyLayoutGraphs:
    """Replay probabilities, masking, exact representatives and capacities.

    The original full-group random tensor is generated once per actual sampled
    call, outside warmup/capture. Captured work consumes no RNG. Returned policy
    logits remain connected to the caller's encoder, and eligibility keeps its
    original shared stride. One forward/backward must finish before the next
    call can reuse these output buffers. The bounded cache replaces only at the completed-step boundary.
    """
    def __init__(self, model, max_shapes=2):
        self.model, self.max_shapes = model, max_shapes
        self.graphs = {}
        self.recent = deque(maxlen=32)
        self.calls = self.hits = 0
        self.cache=ReplayCache(max_shapes,admission_hits=2,entries=self.graphs)
        self.demand=self.cache.demand;self.retirement=self.cache.retirement

    def __call__(self, native_logits, available, known=None, threshold=None, deduplicate=True):
        from model.route_dedup import route_layout
        from model.routed import sample_emission_actions
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError('boundary masks must be boolean [batch, group, bytes]')
        self.calls += 1
        enabled = self.model.training and torch.is_grad_enabled() and native_logits.is_cuda
        flip_probability = getattr(self.model, 'route_flip_probability', None) if self.model.training else None
        deterministic = getattr(self.model, 'deterministic_ntp_route', False) and self.model.training
        mode = 'known' if known is not None else ('sampled' if threshold is None else 'threshold')
        # Use precisely the original rand_like shape/strides, dtype and RNG
        # consumption. Repeated capture warmups use this same tensor.
        with torch.no_grad():
            logits = native_logits.float().expand_as(available)
            source = (torch.rand_like(logits) if mode == 'sampled' else
                      known if mode == 'known' else native_logits.new_empty(0))
            inputs = (native_logits.detach(), available, source)
            key = (tuple((x.device, x.dtype, x.shape, x.stride()) for x in inputs),
                   mode, threshold, deduplicate, deterministic, getattr(self.model, 'policy_temperature', 1.), flip_probability, getattr(self.model, 'gate_policy_link', 'sigmoid'))

            def operation(native, valid, samples):
                expanded = native.float().expand_as(valid)
                beta = getattr(self.model, 'policy_temperature', 1.)
                if mode != 'known':
                    effective = (self.model.policy_logits(expanded) if hasattr(self.model, 'policy_logits') else expanded)
                    probability = (effective if beta == 1. else effective / beta).sigmoid()
                if mode == 'sampled':
                    masks = sample_emission_actions(probability, samples, flip_probability, deterministic)
                elif mode == 'known':
                    masks = samples
                else:
                    masks = probability >= threshold
                masks = masks & valid
                first, compact, metadata = route_layout(masks, deduplicate)
                return masks, first, compact, metadata

            seen=self.cache.observe(key)
            self.recent.append(key)
            self.cache.resolve(key,seen,enabled=enabled)
            if enabled and key not in self.graphs and seen and len(self.graphs) < self.max_shapes:
                self.cache.captured()
                static = tuple(x.clone() for x in inputs)
                stream = torch.cuda.Stream(device=native_logits.device)
                current = torch.cuda.current_stream(native_logits.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        operation(*static)
                current.wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = operation(*static)
                self.graphs[key] = (graph, static, outputs)
            if enabled and key in self.graphs:
                self.hits += 1;self.cache.accessed(key)
                graph, static, outputs = self.graphs[key]
                for destination, value in zip(static, inputs):
                    destination.copy_(value)
                graph.replay()
                masks, first, compact, metadata = outputs
            else:
                masks, first, compact, metadata = operation(*inputs)
        policy = (native_logits.float().expand_as(available), masks, available)
        return policy, first, compact, metadata

    def step_boundary(self):
        self.cache.finish()

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),evictions=self.retirement.evictions)

    def clear(self):
        if self.graphs:
            torch.cuda.synchronize()
        self.cache.reset()
        self.recent.clear();self.demand.reset();self.retirement.pending=None
