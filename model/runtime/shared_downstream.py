"""Fixed-batch reward-first reuse of full-training downstream providers."""
from collections import deque
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.regions import TrainingEntry
from cuda_runtime.staging import binding_key
from cuda_runtime.lifetime import PoolLease
from model.runtime.region_graph import SelectedRegion, attention_resources, capture_region
from model.runtime.routed_execution import record_capacity


def memory_point():
    from cuda_runtime.accounting import private_pool_reserved
    return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
        private_pools=[dict(pool=list(pool), reserved_bytes=size)
                       for pool, size in private_pool_reserved().items()])


class SharedDownstream:
    """One fixed-B provider cache: reward-forward and training-forward/backward."""
    def __init__(self, model, limit, bucket):
        self.model, self.max_shapes, self.coarse_bucket_size = model, limit, bucket
        self.cache = ReplayCache(limit, resources=TrainingEntry.inventory)
        self.graphs, self.demand = self.cache.entries, self.cache.demand
        self.input_sources = self.allocation = None
        self.lease = PoolLease()
        self.events = deque(maxlen=256)
        self.capture_events = deque(maxlen=256)
        self.ntp_request = None
        self.step = 0
        self.reward_calls = 0
        self.reward_only_captures = self.prepared_other_capacity = 0

    @staticmethod
    def _signature(key):
        return key[0], key[2:], key[1] == 0

    def _inputs(self, tokens, fine, rows, masks, ablate, prepared, slots):
        values = (tokens, fine, rows, masks, *((prepared or ()) if slots else ()))
        borrowed = self.input_sources.borrowed(values) if self.input_sources is not None else {}
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in values),
               slots, ablate, True, binding_key(borrowed))
        return key, values, borrowed

    def _request(self, tokens, fine, rows, masks, ablate, prepared, count):
        slots = self.model.coarse_slots(count, tokens.size(1), self.coarse_bucket_size)
        key, values, borrowed = self._inputs(tokens, fine, rows, masks, ablate, prepared, slots)
        self.cache.describe(key, (rows.numel(), tokens.size(1), slots),
            semantic=(ablate, True, bool(borrowed), slots == 0, tuple(x.requires_grad for x in values)),
            staging_bytes=sum(max(x.numel(), (0 if not x.numel() else 1+sum((n-1)*stride for n,stride in zip(x.shape,x.stride()))))
                              *x.element_size() for i,x in enumerate(values) if i not in borrowed))
        return key, values, borrowed

    def _eligible(self, fine):
        return (self.model.training and fine.is_cuda and torch.is_autocast_enabled('cuda')
            and torch.get_autocast_dtype('cuda') == torch.bfloat16 and self.cache.replay_allowed)

    def _record(self, key, values, role, invocation=0, *, select=True):
        return self.allocation.record_request(self.cache, key, role=role, invocation=invocation, select=select,
            enabled=self._eligible(values[1]), signature=self._signature)

    def _native(self, values, key):
        tokens, fine, rows, masks, *prepared = values
        return self.model._packed_route_objective(tokens, fine, rows, masks,
            lambda i, sequence: self.model.stages[i](sequence), key[2], slots=key[1],
            prepared=tuple(prepared) or None, identity_rows=True)

    def _execute(self, key, values, provider, role):
        if provider is not None:
            entry = self.graphs[provider]
            self.cache.accessed(provider)
            costs = entry.owner(*values)
            scores, served = entry.module.scores, provider[1]
        else:
            scores, costs = self._native(values, key)
            scores, served = scores.detach(), key[1]
        record_capacity(self.model, 'reward_level0' if role == 'reward' else 'selected_level0',
            values[2].numel(), self.model.coarse_slots(served, values[0].size(1)))
        self.allocation.executed(self.cache, key, role, provider)
        self.events.append(dict(kind=role, step=self.step, requested=key[1], served=served,
                                replay=provider is not None))
        return scores, costs

    @torch.no_grad()
    def reward(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, **kwargs):
        key, values, _ = self._request(tokens, fine, rows, masks, ablate, prepared, emission_count)
        provider = self._record(key, values, 'reward', self.reward_calls)
        self.reward_calls += 1
        owner = None if provider is None else self.graphs[provider].owner
        with self.lease.reward(owner):
            # This copy must complete before a sibling can overwrite pool storage.
            copied = self._execute(key, values, provider, 'reward')[1].clone()
        self.cache.residency.reward_copied(self.cache, provider,
            context=('reward', self.reward_calls-1))
        return copied

    def _recipe(self, candidate, tokens, fine, rows, masks, ablate, prepared):
        """Advertise a valid full-training shape using this step's producer views."""
        key, values, borrowed = self._inputs(tokens, fine, rows, masks, ablate, prepared, candidate[1])
        return (values, borrowed) if key == candidate else None

    def _capture(self, key, tokens, fine, rows, masks, ablate, prepared, recipe):
        values, borrowed = recipe
        policy = self.allocation.policy
        demand_roles = sorted({request.role for request in policy.weighted_requests()
            if policy.request_provider(request) == (self.cache, key)})
        # Captures may prepare a reward-originated bucket. Actual training masks
        # remain unchanged; the helper initializes a zero-filled warmup surface.
        with self.lease.capture():
            memory_before = memory_point()
            began = self.cache.captured()
            region = SelectedRegion(self.model, key[1], ablate, True)
            resources = (attention_resources([self.model.stages[1]], self.model.coarse_slots(key[1], tokens.size(1)), fine.device)
                         if key[1] else [])
            if self.model.post is not None:
                resources += attention_resources([self.model.post], tokens.size(1), fine.device)
            owner = capture_region(region, values, borrowed, pool=self.lease.pool,
                prepare_capture=self.lease.prepare_capture,
                stream=self.lease.capture_stream, lease=self.lease)
            self.graphs[key] = TrainingEntry(owner, tuple(resources), region)
        # Reconciliation may quiesce and retire idle siblings after capture.
        elapsed = self.cache.capture_finished(began)
        event = dict(kind='full_capture', step=self.step, slots=key[1], capture_ms=elapsed,
            demand_roles=demand_roles, creation_context='full_training_preparation',
            ntp_requested_slots=self.ntp_request[0][1],
            pools=[list(pool) for graph in owner.graphs for pool in graph.pools()],
            memory_before=memory_before, memory_after=memory_point())
        self.capture_events.append(event)
        self.events.append(event)
        self.reward_only_captures += demand_roles == ['reward']
        self.prepared_other_capacity += key[1] != self.ntp_request[0][1]

    def prepare_training(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, **kwargs):
        self.lease.idle()
        key, values, _ = self._request(tokens, fine, rows, masks, ablate, prepared, emission_count)
        self._record(key, values, 'ntp', self.reward_calls, select=False)
        self.ntp_request = key, values
        # Reward-only and zero-slot demand may need a real full-training
        # preparation-prefix observation before a feasible plan can be formed.
        # These checks allocate no tensors, add no demand and never capture.
        for candidate in self.allocation.preparation_candidates(self.cache):
            if self._recipe(candidate, tokens, fine, rows, masks, ablate, prepared) is not None:
                self.allocation.observe_preparation(self.cache, candidate)
        pending = self.allocation.pending
        if pending is None or not self.cache.replay_allowed:
            return
        missing = [token for token in pending['order'] if token[1] not in token[0].entries]
        if not missing or missing[0][0] is not self.cache:
            return
        candidate = missing[0][1]
        recipe = self._recipe(candidate, tokens, fine, rows, masks, ablate, prepared)
        if recipe is not None and self.allocation.prepare_capture(self.cache, candidate):
            self._capture(candidate, tokens, fine, rows, masks, ablate, prepared, recipe)

    def ntp(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, **kwargs):
        if self.ntp_request is None:
            raise RuntimeError('prepare_training must record the NTP request before execution')
        key, values = self.ntp_request
        provider = self.allocation.serving(self.cache, key, role='ntp', enabled=self._eligible(fine),
            invocation=self.reward_calls)
        owner = None if provider is None else self.graphs[provider].owner
        self.lease.acquire_ntp(owner)
        scores, costs = self._execute(key, values, provider, 'ntp')
        return scores, self.lease.track_ntp(costs)

    def _release(self, key):
        self.lease.unregister(self.graphs[key].owner)
        del self.graphs[key]
        self.demand.forget(key)

    def finish(self):
        self.lease.complete_step()
        self.ntp_request = None
        self.reward_calls = 0
        self.step += 1

    def stats(self):
        return dict(**self.cache.stats(), capacities=[key[1] for key in self.graphs],
                    pool=self.lease.stats(), capture_events=list(self.capture_events),
                    reward_only_captures=self.reward_only_captures,
                    prepared_other_capacity=self.prepared_other_capacity)
