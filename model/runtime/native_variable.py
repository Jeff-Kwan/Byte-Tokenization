"""Static-region replay with compiled native predictors on a 128-token grid."""
import torch

from model.runtime.fixed_regions import UpstreamGraphs, ResultGraphs, PolicyLayoutGraphs
from model.runtime.routed_execution import record_capacity
from model.runtime.compilation import attention_resources
from cuda_runtime.compile import CompiledMethod


class NativeRouteRegion(torch.nn.Module):
    """One compiled downstream call to the model's authoritative route method."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.compiler = CompiledMethod('_forward')

    def _forward(self, tokens, fine, rows, masks, prepared, capacity,
                 ablate, identity_rows, latent, fine_prepared):
        return self.model._packed_route_objective(tokens, fine, rows, masks,
            lambda level, sequence: self.model.stages[level](sequence), ablate,
            slots=capacity.shape[0], prepared=prepared, identity_rows=identity_rows,
            latent=latent, fine_prepared=fine_prepared, aligned=True)

    def forward(self, tokens, fine, *values):
        if fine.is_cuda:
            return self.compiler(self, tokens, fine, *values)
        return self._forward(tokens, fine, *values)


class NativeVariableRegions:
    """No variable graph pools, cost artifacts or allocation scheduler.

    Encoder/gate, byte pooling preparation, policy layout and joint loss retain
    their existing owned static graphs. All pooling/decoder math uses the same
    model methods as ordinary execution, compiled together for downstream work.
    """

    def __init__(self, model):
        if len(model.gates) != 1 or not model.optimize_routes:
            raise ValueError('native-variable execution requires an optimized two-scale hierarchy')
        self.model = model
        self.coarse_bucket_size = model.coarse_bucket_size
        self.upstream = UpstreamGraphs(model)
        self.layout = PolicyLayoutGraphs(model)
        self.result = ResultGraphs(model)
        self._calls = dict(selected=0, reward=0)
        self._capacities = dict(selected=set(), reward=set())
        self._completion = None
        self.region = NativeRouteRegion(model)
        self.fine_prepared = None
        self.capacity_views = {}

    def __call__(self, scale_index, sequence):
        return self.model.stages[scale_index](sequence)

    def encode(self, tokens):
        if self._completion is not None:
            torch.cuda.current_stream(tokens.device).wait_event(self._completion)
        return self.upstream(tokens)

    def prepare_pool(self, fine):
        prepared = self.upstream.prepare(fine)
        prepare_fine = getattr(self.model.merge, 'prepare_fine', None)
        self.fine_prepared = None if prepare_fine is None else prepare_fine(fine)
        return prepared

    def _predict(self, role, tokens, fine, rows, masks, ablate, prepared, count, *, identity_rows=False):
        slots = self.model.coarse_slots(count, tokens.size(1))
        self._calls[role] += 1
        self._capacities[role].add(slots)
        record_capacity(self.model, role+'_level0', rows.numel(), slots)
        if fine.is_cuda:
            if slots:
                attention_resources([self.model.stages[1]], slots, fine.device)
            if self.model.post is not None:
                attention_resources([self.model.post], tokens.size(1), fine.device)
        key = (slots, fine.device)
        if key not in self.capacity_views:
            self.capacity_views[key] = fine.new_empty(slots)
        shared = self.fine_prepared
        if shared is not None and not torch.is_grad_enabled():
            shared = shared.detach()
        return self.region(tokens, fine, rows, masks, prepared, self.capacity_views[key],
            ablate, identity_rows, count >= 2 and role == 'selected' and torch.is_grad_enabled()
            and hasattr(self.model, 'latent_predictor'), shared)

    def selected(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, identity_rows=False):
        output = self._predict('selected', tokens, fine, rows, masks, ablate,
                                     prepared, emission_count, identity_rows=identity_rows)
        return output[0].detach(), *output[1:]

    @torch.no_grad()
    def reward(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, identity_rows=False):
        return self._predict('reward', tokens, fine, rows, masks, ablate, prepared, emission_count,
                             identity_rows=identity_rows)[1]

    def step_boundary(self):
        # Ordinary autograd has finished before the next static-buffer write.
        # The event orders optimizer/consumer work across streams without a fence.
        if next(self.model.parameters()).is_cuda:
            if self._completion is None:
                self._completion = torch.cuda.Event()
            self._completion.record(torch.cuda.current_stream(next(self.model.parameters()).device))
        self.upstream.sources.retain(self.upstream.resident_owners())
        self.fine_prepared = None

    def stats(self):
        return dict(backend='native-variable', execution_protocol='selected-then-packed-rewards',
            coarse_bucket_size=self.coarse_bucket_size,
            upstream=self.upstream.stats(), preparation=self.upstream.preparation_cache.stats(),
            layout=self.layout.stats(), result=self.result.stats(), native_calls=dict(self._calls),
            capacities={role: sorted(values) for role, values in self._capacities.items()})

    def clear(self):
        if next(self.model.parameters()).is_cuda:
            torch.cuda.synchronize()
        self.upstream.clear(); self.layout.clear(); self.result.clear()
        self._completion = None
        self.fine_prepared = None
        self.capacity_views.clear()
