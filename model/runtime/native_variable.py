"""Static-region replay with compiled native predictors on a 128-token grid."""
import torch

from model.runtime.fixed_regions import UpstreamGraphs, ResultGraphs, PolicyLayoutGraphs
from model.runtime.routed_execution import record_capacity


class NativeVariableRegions:
    """No variable graph pools, cost artifacts or allocation scheduler.

    Encoder/gate, byte pooling preparation, policy layout and joint loss retain
    their existing owned static graphs. All pooling/decoder math uses the same
    compiled model methods as ordinary execution.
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

    def __call__(self, scale_index, sequence):
        return self.model.stages[scale_index](sequence)

    def encode(self, tokens):
        if self._completion is not None:
            torch.cuda.current_stream(tokens.device).wait_event(self._completion)
        return self.upstream(tokens)

    def prepare_pool(self, fine):
        return self.upstream.prepare(fine)

    def _predict(self, role, tokens, fine, rows, masks, ablate, prepared, count, *, identity_rows=False):
        slots = self.model.coarse_slots(count, tokens.size(1))
        self._calls[role] += 1
        self._capacities[role].add(slots)
        record_capacity(self.model, role+'_level0', rows.numel(), slots)
        return self.model._packed_route_objective(tokens, fine, rows, masks, self, ablate,
            slots=slots, prepared=prepared, identity_rows=identity_rows,
            latent=(count >= 2 and role == 'selected' and torch.is_grad_enabled()))

    def selected(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, identity_rows=False):
        output = self._predict('selected', tokens, fine, rows, masks, ablate,
                                     prepared, emission_count, identity_rows=identity_rows)
        return output[0].detach(), *output[1:]

    @torch.no_grad()
    def reward(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count):
        return self._predict('reward', tokens, fine, rows, masks, ablate, prepared, emission_count)[1]

    def step_boundary(self):
        # Ordinary autograd has finished before the next static-buffer write.
        # The event orders optimizer/consumer work across streams without a fence.
        if next(self.model.parameters()).is_cuda:
            if self._completion is None:
                self._completion = torch.cuda.Event()
            self._completion.record(torch.cuda.current_stream(next(self.model.parameters()).device))
        self.upstream.sources.retain(self.upstream.resident_owners())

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
