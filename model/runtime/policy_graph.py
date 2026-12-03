"""Fixed-shape deterministic policy preparation; random draws stay outside replay."""
from collections import deque
from typing import NamedTuple

import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.regions import ForwardEntry
from model.runtime.residency_adapter import forward_resources


class PolicyLayoutResult(NamedTuple):
    policy: tuple
    first: torch.Tensor
    compact: torch.Tensor
    metadata: torch.Tensor
    execution_masks: torch.Tensor
    rejected: object


class PolicyLayoutGraphs:
    """Replay sampling transforms, ceiling and ONE execution-route layout.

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
        self.cache=ReplayCache(max_shapes,admission_hits=2,entries=self.graphs,resources=forward_resources)
        self.demand=self.cache.demand;self.retirement=self.cache.retirement

    def __call__(self, native_logits, available, known=None, threshold=None, deduplicate=True):
        from model.runtime.route_dedup import route_layout
        from model.objective.routed import sample_emission_actions,ceiling_masks
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError('boundary masks must be boolean [batch, group, bytes]')
        self.calls += 1
        enabled = self.model.training and torch.is_grad_enabled() and native_logits.is_cuda and self.cache.replay_allowed
        ceiling=(getattr(self.model,'emission_ceiling',None)
                 if self.model.training and torch.is_grad_enabled() else None)
        mode = 'known' if known is not None else ('sampled' if threshold is None else 'threshold')
        # Use precisely the original rand_like shape/strides, dtype and RNG
        # consumption. Repeated capture warmups use this same tensor.
        with torch.no_grad():
            logits = native_logits.float().expand_as(available)
            source = (torch.rand_like(logits) if mode == 'sampled' else
                      known if mode == 'known' else native_logits.new_empty(0))
            inputs = (native_logits.detach(), available, source)
            key = (tuple((x.device, x.dtype, x.shape, x.stride()) for x in inputs),
                   mode, threshold, deduplicate,ceiling)
            self.cache.describe(key,tuple(available.shape),semantic=(mode,deduplicate,ceiling))

            def operation(native, valid, samples):
                expanded = native.float().expand_as(valid)
                if mode != 'known':
                    effective = (self.model.policy_logits(expanded) if hasattr(self.model, 'policy_logits') else expanded)
                    probability = effective.sigmoid()
                if mode == 'sampled':
                    masks = sample_emission_actions(probability, samples)
                elif mode == 'known':
                    masks = samples
                else:
                    masks = probability >= threshold
                masks = masks & valid
                execution_masks,rejected=ceiling_masks(masks,valid,ceiling)
                first, compact, metadata = route_layout(execution_masks, deduplicate)
                return masks, first, compact, metadata,execution_masks,rejected

            seen=self.cache.observe(key)
            self.recent.append(key)
            self.cache.resolve(key,seen,enabled=enabled)
            if enabled and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
                began=self.cache.captured()
                static = tuple(x.clone() for x in inputs)
                self.graphs[key] = ForwardEntry.capture(operation, inputs, static=static)
                self.cache.capture_finished(began)
            if enabled and key in self.graphs:
                self.hits += 1;self.cache.accessed(key)
                outputs = self.graphs[key].replay(inputs)
                masks, first, compact, metadata,execution_masks,rejected = outputs
            else:
                masks, first, compact, metadata,execution_masks,rejected = operation(*inputs)
        policy = (native_logits.float().expand_as(available), masks, available)
        return PolicyLayoutResult(policy,first,compact,metadata,execution_masks,rejected)

    def step_boundary(self):
        self.cache.finish()

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),evictions=self.retirement.evictions)

    def clear(self):
        if self.graphs:
            torch.cuda.synchronize()
        self.cache.reset()
        self.recent.clear();self.demand.reset();self.retirement.pending=None
