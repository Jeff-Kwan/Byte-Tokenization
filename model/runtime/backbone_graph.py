"""Per-level encoder/gate replay and post-final-gate hierarchy decoders."""
from collections import OrderedDict, deque
import gc
import time

import torch
from experiments.tools.training_telemetry import record_capacity
from cuda_runtime.cache import ReplayCache
from cuda_runtime.regions import ForwardEntry
from cuda_runtime.staging import binding_key,retire_dependents



class RewardGraphs:
    """Bounded forward-only replay of the packed no-grad reward predictor.

    Costs are copied into the caller's group table before the next call. Captured
    outputs may therefore reuse storage. Parameters stay in their original
    storage; autocast casts execute inside each replay so optimizer updates apply.
    """

    def __init__(self, model, max_shapes, coarse_bucket_size=128, bucket_rows=False, cache_gib=None,
                 admission_hits=None, cache_policy="bucket"):
        if admission_hits is not None and (type(admission_hits) is not int or not 1<=admission_hits<=32):
            raise ValueError('reward admission hits must be a positive integer between 1 and 32')
        if cache_policy != "bucket":
            raise ValueError("historical replay policies are archived; use bucket")
        self.cache_policy = cache_policy
        self.cache=ReplayCache(max_shapes,admission_hits=admission_hits or 4,training=False,entries=OrderedDict())
        self.demand=self.cache.demand
        self.compatible_hits = self.pressure_releases = self.capture_attempts = 0
        self.capture_ms = 0.
        self.retry_after = {}
        self.model = model
        self.admission_hits = admission_hits
        self.max_shapes = max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.bucket_rows = bucket_rows
        self.byte_budget = None if cache_gib is None else int(cache_gib * 2**30)
        self.pool_bytes = {}
        self.pool_shapes = {}
        self.too_large = set()  # Historical diagnostics only; never blocks later admission.
        self.graphs = self.cache.entries
        self.shared_inputs = {}
        self.shared_refs = {}
        self.entry_shared_key = {}
        self.calls = self.hits = self.replays = self.captures = self.evictions = 0
        self.logical_rows = self.physical_rows = 0
        self.logical_token_slots = self.physical_token_slots = 0
        self.admission_rejections = 0
        self.last_budget_decision=None
        self.input_sources=None

    def _evict(self, key,*,synchronize=True):
        # Only forward-only workspaces are released here. Group costs already
        # own copies; training pools retire separately at completed-step boundaries.
        if synchronize:torch.cuda.synchronize()
        del self.graphs[key]
        shared = self.entry_shared_key.pop(key)
        self.shared_refs[shared] -= 1
        if not self.shared_refs[shared]:
            del self.shared_refs[shared]
            del self.shared_inputs[shared]
        self.pool_bytes.pop(key)
        self.pool_shapes.pop(key)
        self.evictions += 1
        self.demand.forget(key)
        if self.cache.residency is not None:self.cache.residency.dirty=True

    def cache_footprint(self):
        from cuda_runtime.accounting import cache_footprint
        borrowed={(tensor.device,tensor.untyped_storage().data_ptr())
                  for key,entry in self.graphs.items() for i,tensor in enumerate(entry.inputs)
                  if len(key[0][i])>3}
        return cache_footprint(self.pool_bytes,self.graphs,borrowed)

    def _reserve_for(self, rows, slots, candidate):
        # Estimates choose cache victims; they never veto hardware cuda_runtime.
        estimate=0
        if self.pool_bytes:
            nearest=min(self.pool_shapes,key=lambda k:abs(self.pool_shapes[k][0]-rows)+abs(self.pool_shapes[k][1]-slots))
            old_rows,old_slots=self.pool_shapes[nearest]
            estimate=self.pool_bytes[nearest]*rows/old_rows*max(1.,slots/max(1,old_slots))
        before=self.cache_footprint()['total_bytes']
        while self.graphs and (len(self.graphs)>=self.max_shapes or
                              (self.byte_budget is not None and self.cache_footprint()['total_bytes']+estimate>self.byte_budget)):
            victim=self.demand.victim(self.graphs)
            self._evict(victim)
        self.last_budget_decision=dict(reason='admit_for_measurement',budget_bytes=self.byte_budget,
            resident_bytes_before=before,estimated_candidate_pool_bytes=estimate)
        return True

    @staticmethod
    def _signature(k):
        metadata, slots, ablate = k
        return (tuple(value for i,value in enumerate(metadata) if i not in (2,3)),
                metadata[2][:2], metadata[3][:2], metadata[3][2][1:], ablate, slots == 0)

    def _compatible_key(self, key, count):
        from cuda_runtime.replay_policy import smallest_compatible
        return smallest_compatible(self.graphs, self._signature(key), (count,key[1]),
                                   self._signature, lambda k:(k[0][2][2][0],k[1]),
                                   lambda k:k[0][2][2][0]*(k[1]+key[0][3][2][1]))

    @staticmethod
    def _copy_inputs(static, inputs, count, target_rows, contract):
        # Validate every borrowed alias before ANY staging write. A changed
        # source must never be copied over a producer's persistent output.
        contract.check(inputs)
        borrowed={index for index,_,_ in contract.borrowed}
        for index,(destination,source) in enumerate(zip(static,inputs)):
            if index in borrowed:
                continue
            if index in (2,3):
                destination[:count].copy_(source)
                if count<target_rows:destination[count:].zero_()
            elif destination.data_ptr()!=source.data_ptr():
                destination.copy_(source)

    @torch.no_grad()
    def __call__(self, tokens, fine, rows, masks, ablate, prepared=None, *, max_rows=None, emission_count=None):
        from model.architecture.local_attention import LocalAttention
        self.calls += 1
        count = rows.numel()
        target_rows = count
        if self.bucket_rows:
            target_rows = min(1 << (count - 1).bit_length(), max_rows or (1 << (count - 1).bit_length()))
        n = int(masks.sum(-1).max()) if emission_count is None else emission_count
        slots = self.model.coarse_slots(n, fine.size(2), self.coarse_bucket_size)
        inputs = (tokens, fine, rows, masks, *(prepared or ()))
        borrowed=self.input_sources.borrowed(inputs) if self.input_sources is not None else {}
        metadata = [(x.device, x.dtype, x.shape) for x in inputs]
        for i in borrowed:metadata[i]=(*metadata[i],borrowed[i].key)
        metadata[2] = (rows.device, rows.dtype, (target_rows,))
        metadata[3] = (masks.device, masks.dtype, (target_rows, masks.size(1)))
        key = (tuple(metadata), slots, ablate)

        request_key=key
        self.cache.describe(key,(target_rows,tokens.size(1),slots),semantic=(ablate,bool(borrowed),slots==0))
        admit = self.cache.observe(key)
        eligible=(self.max_shapes>0 and self.model.training and fine.is_cuda
                  and torch.is_autocast_enabled('cuda')
                  and torch.get_autocast_dtype('cuda')==torch.bfloat16 and self.cache.replay_allowed)
        # The scheduler owns cooldown; a measured budget refusal has its own
        # retry deadline on that SAME request clock. Neither affects serving.
        capture_ready=self.demand.clock>=self.retry_after.get(request_key,0)
        capture_admit=admit and capture_ready
        key=self.cache.resolve(key,capture_admit,enabled=eligible,signature=self._signature,
            minimum=(count,key[1]),capacity=lambda k:(k[0][2][2][0],k[1]),
            cost=lambda k:k[0][2][2][0]*(k[1]+request_key[0][3][2][1]),prefer_admitted=True)
        if key!=request_key:
            self.compatible_hits+=1
            metadata,slots,_=key
            target_rows=metadata[2][2][0]

        def forward(*values):
            return self.model._packed_route_objective(
                *values[:4], lambda i, x: self.model.stages[i](x), ablate,
                slots=slots, prepared=values[4:] or None)[1]

        def ordinary_impl():
            self.logical_rows += count
            self.physical_rows += target_rows if self.bucket_rows else count
            self.logical_token_slots += count * n
            self.physical_token_slots += (target_rows if self.bucket_rows else count) * slots
            record_capacity(self.model,'reward_level0',target_rows if self.bucket_rows else count, self.model.coarse_slots(slots if self.bucket_rows else n,tokens.size(1),128))
            if self.bucket_rows:
                padded_rows = torch.nn.functional.pad(rows, (0, target_rows - count))
                padded_masks = torch.nn.functional.pad(masks, (0, 0, 0, target_rows - count))
                return self.model._packed_route_objective(
                    tokens, fine, padded_rows, padded_masks, lambda i, x: self.model.stages[i](x), ablate,
                    slots=slots, prepared=prepared)[1][:count]
            return self.model._packed_route_objective(
                tokens, fine, rows, masks, lambda i, x: self.model.stages[i](x), ablate,
                slots=n if emission_count is not None else None, prepared=prepared)[1]

        def ordinary():
            return ordinary_impl()

        def replay(serving_key,*,hit):
            served_rows=serving_key[0][2][2][0];served_slots=serving_key[1]
            self.hits+=int(hit);self.replays+=1
            self.logical_rows+=count;self.physical_rows+=served_rows
            self.logical_token_slots+=count*n;self.physical_token_slots+=served_rows*served_slots
            record_capacity(self.model,'reward_level0',served_rows,self.model.coarse_slots(served_slots,tokens.size(1),128))
            self.graphs.move_to_end(serving_key)
            self.cache.accessed(serving_key)
            entry = self.graphs[serving_key]
            output = entry.replay(inputs, lambda static, actual, contract:
                self._copy_inputs(static, actual, count, served_rows, contract))
            return output[:count]

        if (not self.max_shapes or not self.model.training or not fine.is_cuda
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return ordinary()
        if not self.cache.replay_allowed:return ordinary()
        was_cached = key in self.graphs
        if key not in self.graphs and capture_admit and self.cache.allow_capture(key):
            fallback_serving=self._compatible_key(request_key,count)
            if not self._reserve_for(target_rows, slots, key):
                self.retry_after[key]=self.demand.clock+self.demand.cooldown
                self.cache.approved=None
                serving=self._compatible_key(request_key,count)
                if serving in self.graphs:
                    self.compatible_hits+=int(serving!=request_key)
                    return replay(serving,hit=True)
                # A late adapter refusal may have lost the serving entry that
                # made resolve skip native planning. Re-plan before staging.
                if fallback_serving is not None and self.cache.residency is not None:
                    self.cache.residency.before(self.cache,request_key,enabled=eligible,serving=None)
                return ordinary()
            self.cache.captured()
            self.capture_attempts+=1
            if len(self.graphs) >= self.max_shapes:
                if not self.bucket_rows:
                    return ordinary()
                # Forward-only outputs have already been copied to independent
                # group costs. Synchronize before releasing a victim's pool.
                self._evict(next(iter(self.graphs)))
            capture_started=time.perf_counter()
            resources = []
            resources.extend(binding.owner for binding in borrowed.values())
            if slots:
                for module in self.model.stages[1].modules():
                    if isinstance(module, LocalAttention):
                        module.prepare(self.model.coarse_slots(slots, fine.size(2), 128), fine.device)
                        resources.append((module.block_mask, module.rope_cos, module.rope_sin))
            if self.model.post is not None:
                for module in self.model.post.modules():
                    if isinstance(module, LocalAttention):
                        module.prepare(fine.size(2), fine.device)
                        resources.append((module.block_mask, module.rope_cos, module.rope_sin))
            shared_key = tuple(metadata[i] for i in range(len(inputs)) if i not in (2, 3))
            if shared_key not in self.shared_inputs:
                self.shared_inputs[shared_key] = {
                    i: x.detach() if i in borrowed else torch.empty_like(x)
                    for i, x in enumerate(inputs) if i not in (2, 3)}
            shared = self.shared_inputs[shared_key]
            static = tuple(shared[i] if i in shared else
                           torch.empty(metadata[i][2], dtype=x.dtype, device=x.device)
                           for i, x in enumerate(inputs))
            entry = ForwardEntry.capture(forward, inputs, static=static, resources=resources,
                borrowed=borrowed, dtype=torch.bfloat16, stage=lambda static, actual, contract:
                    self._copy_inputs(static, actual, count, target_rows, contract))
            graph, output = entry.graph, entry.output
            self.graphs[key] = entry
            self.entry_shared_key[key] = shared_key
            self.shared_refs[shared_key] = self.shared_refs.get(shared_key, 0) + 1
            self.captures += 1
            pool = graph.pool()
            self.pool_bytes[key] = sum(segment["total_size"] for segment in torch.cuda.memory_snapshot()
                                       if segment["segment_pool_id"] == pool)
            self.pool_shapes[key] = (target_rows, slots)
            # Finish candidate measurement before unrelated budget retirements.
            elapsed_capture_ms=self.cache.capture_finished(capture_started)
            self.capture_ms+=elapsed_capture_ms
            # Enforce measured retained cache cost, never total GPU usage.
            while self.byte_budget is not None and self.cache_footprint()['total_bytes']>self.byte_budget and len(self.graphs)>1:
                victims=[k for k in self.graphs if k!=key]
                victim=self.demand.victim(victims)
                self._evict(victim)
            footprint=self.cache_footprint()
            self.last_budget_decision=dict(reason='retained',budget_bytes=self.byte_budget,**footprint)
            if self.byte_budget is not None and footprint['total_bytes']>self.byte_budget:
                # Decline cache persistence, not execution of this shape. The
                # captured forward still computes this batch at the same B/G.
                graph.replay();value=output[:count].clone()
                self.last_budget_decision['reason']='single_entry_exceeds_cache_budget'
                self.too_large.add(key);self.admission_rejections+=1
                self.retry_after[key]=self.demand.clock+self.demand.cooldown
                self._evict(key)
                del graph,output,static,resources,shared
                torch.cuda.empty_cache()
                self.logical_rows+=count;self.physical_rows+=target_rows
                self.logical_token_slots+=count*n;self.physical_token_slots+=target_rows*slots
                record_capacity(self.model,'reward_level0',target_rows,self.model.coarse_slots(slots,tokens.size(1),128))
                return value
        if key in self.graphs and self.cache.replay_allowed:
            return replay(key,hit=was_cached)
        return ordinary()


class AttentionBackboneGraphs:
    """Hierarchy regions with owned buffers and deferred bucket replacement.

    Forward only proposes victims. Completed-step boundaries reclaim owners
    after their autograd contexts and CUDA work have finished. Bucket admission
    and replacement remain adaptive.
    """

    def __init__(self, model, max_shapes=2, *, reward_replay=False,
                 coarse_bucket_size=128, reward_cache=None, bucket_reward_rows=False, reward_cache_gib=None,
                 selected_replay=False, reward_admission_hits=None, reward_cache_policy="bucket"):
        if reward_admission_hits is not None and (type(reward_admission_hits) is not int or not 1<=reward_admission_hits<=32):
            raise ValueError('reward admission hits must be a positive integer between 1 and 32')
        if reward_cache_policy!='bucket':
            raise ValueError('historical replay policies are archived; use bucket')
        if not selected_replay or not getattr(model,'gates',None):
            raise ValueError('stage-only replay is retired; use hierarchy selected-region replay or static baseline replay')
        if not model.optimize_routes:
            raise ValueError('hierarchy region replay requires single-route NTP and optimized routes')
        if max_shapes<0:raise ValueError('max_shapes must be nonnegative')
        self.max_shapes=max_shapes
        if len(model.gates) != 1:
            raise ValueError('hierarchy replay supports exactly one emission gate')
        requested_selected=selected_replay
        requested_reward=reward_replay
        if (coarse_bucket_size < 1 or (reward_cache is not None and reward_cache < 0)
                or (reward_cache_gib is not None and reward_cache_gib <= 0)):
            raise ValueError("positive coarse bucket and nonnegative reward cache required")
        self.coarse_bucket_size = coarse_bucket_size
        self.model = model
        from model.runtime.region_graph import ResultGraphs, SelectedGraphs, UpstreamGraphs
        from model.runtime.policy_graph import PolicyLayoutGraphs
        self.selected = SelectedGraphs(model, max_shapes, coarse_bucket_size) if requested_selected else None
        self.upstream = UpstreamGraphs(model) if requested_selected and model.gates else None
        self.levels=[] if self.upstream is None else [self.upstream]
        self.result = ResultGraphs(model) if requested_selected else None
        self.layout = PolicyLayoutGraphs(model) if requested_selected else None
        self.reward = (RewardGraphs(model, max_shapes if reward_cache is None else reward_cache,
                                    coarse_bucket_size, bucket_reward_rows, reward_cache_gib,
                                    admission_hits=reward_admission_hits, cache_policy=reward_cache_policy) if requested_reward else None)
        if self.selected:self.selected.input_sources=self.upstream
        if self.reward:self.reward.input_sources=self.upstream
        from model.runtime.residency_adapter import attach_residency
        attach_residency(self)

    def stats(self):
        return dict(residency=self.residency.stats(),backend='per-level-regions',
                    upstream=None if self.upstream is None else self.upstream.stats(),
                    levels=[level.stats() for level in self.levels],
                    result=None if self.result is None else self.result.stats(),
                    layout=None if self.layout is None else self.layout.stats(),
                    selected=None if self.selected is None else dict(captures=self.selected.captures, capture_ms=self.selected.capture_ms, calls=self.selected.calls, hits=self.selected.hits, shapes=len(self.selected.graphs), compatible_hits=self.selected.compatible_hits,
                        evictions=self.selected.bucket_evictions,
                        capacities=[k[1] for k in self.selected.graphs],
                        eviction_waits=0 if self.selected.boundary_eviction is None else self.selected.boundary_eviction.blocked),
                    reward=None if self.reward is None else dict(
                        calls=self.reward.calls, hits=self.reward.hits, replays=self.reward.replays, captures=self.reward.captures, capture_ms=self.reward.capture_ms,
                        evictions=self.reward.evictions, shapes=len(self.reward.graphs),
                        pool_GiB=sum(self.reward.pool_bytes.values()) / 2**30,
                        cache_footprint=self.reward.cache_footprint(),last_budget_decision=self.reward.last_budget_decision,
                        budget_GiB=None if self.reward.byte_budget is None else self.reward.byte_budget / 2**30,
                        oversized_shapes=len(self.reward.too_large),
                        admission_rejections=self.reward.admission_rejections,
                        logical_rows=self.reward.logical_rows, physical_rows=self.reward.physical_rows,
                        compatible_hits=self.reward.compatible_hits, pressure_releases=self.reward.pressure_releases,
                        cache_policy=self.reward.cache_policy,
                        capture_attempts=self.reward.capture_attempts,
                        capacities=sorted(self.reward.pool_shapes.values()),
                        logical_token_slots=self.reward.logical_token_slots,
                        physical_token_slots=self.reward.physical_token_slots))

    def step_boundary(self):
        """Caller has completed backward/optimizer and released result tensors."""
        self.residency.end_step()
        if self.layout is not None:self.layout.step_boundary()
        if self.result is not None:self.result.step_boundary()
        if self.selected:self.selected.step_boundary()
        for level in self.levels:level.step_boundary()
        if self.upstream is not None:
            resident=set().union(*(level.resident_owners() for level in self.levels))
            retired=0
            if self.selected is not None:
                retired=retire_dependents(self.selected.graphs,resident,self.selected.demand,
                    owner=lambda entry:self.selected.cache.resources(entry).owner,collect=False)
                self.selected.bucket_evictions+=retired
            if self.reward is not None:
                from cuda_runtime.lifetime import OwnedReplay
                for key,entry in list(self.reward.graphs.items()):
                    if any(isinstance(p,OwnedReplay) and p not in resident for p in entry.resources):
                        self.reward._evict(key)
            if retired:gc.collect();torch.cuda.empty_cache()

    def encode(self, tokens):
        if tokens.is_cuda and self.model.training and torch.is_grad_enabled():self.residency.begin_chunk()
        if self.upstream is not None:
            return self.upstream(tokens)
        fine = self.model.stages[0](self.model.embedding(tokens))[:, None]
        return fine, self.model.gates[0](fine).squeeze(-1).float(), None

    def prepare_pool(self, fine):
        if self.upstream is not None:
            return self.upstream.prepare(fine)
        pool = self.model.pooling[0]
        return pool.prepare(fine) if hasattr(pool, 'prepare') else None

    def post(self, sequence):
        return self.model.post(sequence)

    def clear(self):
        """Release graph pools only after every queued kernel has completed."""
        torch.cuda.synchronize()
        if self.selected is not None and self.selected.boundary_eviction is not None:
            self.selected.boundary_eviction.pending=None
        for level in reversed(self.levels):level.clear()
        if self.result is not None:
            self.result.clear()
        if self.layout is not None:
            self.layout.clear()
        if self.selected is not None:
            self.selected.cache.reset()
            self.selected.recent.clear()
            if self.selected.demand:self.selected.demand.reset()
        if self.reward is not None:
            self.reward.cache.reset()
            self.reward.retry_after.clear()
            self.reward.shared_inputs.clear()
            self.reward.shared_refs.clear()
            self.reward.entry_shared_key.clear()
            self.reward.pool_bytes.clear()
            self.reward.pool_shapes.clear()
            self.reward.too_large.clear()
        self.residency.clear_step()
        gc.collect();torch.cuda.empty_cache()

    def __call__(self, scale_index, sequence):
        """Native evaluation/reference dispatch; training replay is region-only."""
        return self.model.stages[scale_index](sequence)
