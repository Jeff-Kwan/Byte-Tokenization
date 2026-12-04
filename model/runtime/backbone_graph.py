"""Two-scale encoder/gate replay and selected/no-grad hierarchy predictors."""
import gc

import torch
from model.runtime.routed_execution import record_capacity
from cuda_runtime.cache import ReplayCache
from cuda_runtime.regions import ForwardEntry


class RewardGraphs:
    """Bounded forward-only replay of the packed no-grad reward predictor.

    Costs are copied into the caller's group table before the next call. Captured
    outputs may therefore reuse storage. Parameters stay in their original
    storage; autocast casts execute inside each replay so optimizer updates apply.
    """

    def __init__(self, model, max_shapes=None, coarse_bucket_size=128, bucket_rows=False, cache_gib=None,
                 admission_hits=None):
        if admission_hits is not None and (type(admission_hits) is not int or not 1<=admission_hits<=32):
            raise ValueError('reward admission hits must be a positive integer between 1 and 32')
        self.cache=ReplayCache(max_shapes,admission_hits=admission_hits or 4,training=False)
        self.demand=self.cache.demand
        self.retry_after = {}
        self.model = model
        self.max_shapes = max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.bucket_rows = bucket_rows
        self.byte_budget = None if cache_gib is None else int(cache_gib * 2**30)
        self.graphs = self.cache.entries
        self.shared_inputs = {}
        self.shared_refs = {}
        self.entry_shared_key = {}
        self.logical_rows = self.physical_rows = 0
        self.logical_token_slots = self.physical_token_slots = 0
        self.admission_rejections = 0
        self.last_budget_decision=None
        self.input_sources=None

    def _release(self,key):
        """Drop references; synchronization and physical collection belong to the manager."""
        del self.graphs[key]
        shared = self.entry_shared_key.pop(key)
        self.shared_refs[shared] -= 1
        if not self.shared_refs[shared]:
            del self.shared_refs[shared]
            del self.shared_inputs[shared]
        self.demand.forget(key)
        if self.cache.residency is not None:self.cache.residency.dirty=True

    def cache_footprint(self):
        from cuda_runtime.accounting import cache_footprint
        borrowed={(tensor.device,tensor.untyped_storage().data_ptr())
                  for key,entry in self.graphs.items() for i,tensor in enumerate(entry.inputs)
                  if len(key[0][i])>3}
        return cache_footprint(self.graphs,borrowed)

    def _trim(self,*,limit=None,incoming=0,keep=()):
        manager=self.cache.residency
        footprint=lambda:self.cache_footprint()['total_bytes']
        if manager is not None:
            return manager.trim(self.cache,limit=limit,byte_budget=self.byte_budget,
                                footprint=footprint,incoming=incoming,keep=keep)
        raise RuntimeError('register reward replay with a ResidencyManager before execution')

    @staticmethod
    def _signature(k):
        metadata, slots, ablate = k
        return (tuple(value for i,value in enumerate(metadata) if i not in (2,3)),
                metadata[2][:2], metadata[3][:2], metadata[3][2][1:], ablate, slots == 0)

    def _capacity(self,key):
        rows,_,slots=self.cache.allocations[key].capacity
        return rows,slots

    def _cost(self,key):
        rows,length,slots=self.cache.allocations[key].capacity
        return rows*(length+slots)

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
        eligible=((self.max_shapes is None or self.max_shapes>0) and self.model.training and fine.is_cuda
                  and torch.is_autocast_enabled('cuda')
                  and torch.get_autocast_dtype('cuda')==torch.bfloat16 and self.cache.replay_allowed)
        # Memory refusals back off on the request clock independently of
        # economic admission. Compatible service remains available.
        capture_ready=self.demand.clock>=self.retry_after.get(request_key,0)
        capture_admit=admit and capture_ready
        key=self.cache.resolve(key,capture_admit,enabled=eligible,signature=self._signature,
            minimum=(count,slots),capacity=self._capacity,cost=self._cost)
        if key is not None and key!=request_key:
            metadata=key[0]
            target_rows,slots=self._capacity(key)

        def forward(*values):
            return self.model._packed_route_objective(
                *values[:4], lambda i, x: self.model.stages[i](x), ablate,
                slots=slots, prepared=values[4:] or None)[1]

        def ordinary():
            self.logical_rows += count
            self.physical_rows += target_rows if self.bucket_rows else count
            self.logical_token_slots += count * n
            self.physical_token_slots += (target_rows if self.bucket_rows else count) * slots
            record_capacity(self.model,'reward_level0',target_rows if self.bucket_rows else count, self.model.coarse_slots(slots if self.bucket_rows else n,tokens.size(1)))
            if self.bucket_rows:
                padded_rows = torch.nn.functional.pad(rows, (0, target_rows - count))
                padded_masks = torch.nn.functional.pad(masks, (0, 0, 0, target_rows - count))
                return self.model._packed_route_objective(
                    tokens, fine, padded_rows, padded_masks, lambda i, x: self.model.stages[i](x), ablate,
                    slots=slots, prepared=prepared)[1][:count]
            return self.model._packed_route_objective(
                tokens, fine, rows, masks, lambda i, x: self.model.stages[i](x), ablate,
                slots=n if emission_count is not None else None, prepared=prepared)[1]

        def replay(serving_key,*,hit):
            served_rows,served_slots=self._capacity(serving_key)
            self.logical_rows+=count;self.physical_rows+=served_rows
            self.logical_token_slots+=count*n;self.physical_token_slots+=served_rows*served_slots
            record_capacity(self.model,'reward_level0',served_rows,self.model.coarse_slots(served_slots,tokens.size(1)))
            self.cache.accessed(serving_key,hit=hit)
            entry = self.graphs[serving_key]
            output = entry.replay(inputs, lambda static, actual, contract:
                self._copy_inputs(static, actual, count, served_rows, contract))
            return output[:count]

        if (self.max_shapes == 0 or not self.model.training or not fine.is_cuda
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return ordinary()
        if not self.cache.replay_allowed:return ordinary()
        if key is None:
            return ordinary()
        was_cached = key in self.graphs
        if key not in self.graphs and capture_admit and self.cache.allow_capture(key):
            if self.max_shapes is not None and len(self.graphs) >= self.max_shapes:
                serving=self.cache.serving_key(request_key,signature=self._signature,
                    minimum=(count,slots),capacity=self._capacity,cost=self._cost)
                if serving is not None:return replay(serving,hit=True)
                if self.cache.residency is not None:
                    self.cache.residency.before(self.cache,request_key,enabled=eligible,serving=None)
                return ordinary()
            capture_started=self.cache.captured()
            from cuda_runtime.capture import prepare_capture
            prepare_capture()  # Approved capture only, before shared/static staging.
            resources = []
            resources.extend(binding.owner for binding in borrowed.values())
            from model.runtime.region_graph import attention_resources
            if slots:
                resources+=attention_resources([self.model.stages[1]],self.model.coarse_slots(slots,fine.size(2)),fine.device)
            if self.model.post is not None:
                resources+=attention_resources([self.model.post],fine.size(2),fine.device)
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
            # Finish candidate measurement before unrelated budget retirements.
            self.cache.capture_finished(capture_started)
            # Enforce measured retained cache cost, never total GPU usage.
            self._trim(keep=(key,))
            footprint=self.cache_footprint()
            self.last_budget_decision=dict(reason='retained',budget_bytes=self.byte_budget,**footprint)
            if self.byte_budget is not None and footprint['total_bytes']>self.byte_budget:
                # Decline cache persistence, not execution of this shape. The
                # captured forward still computes this batch at the same B/G.
                graph.replay();value=output[:count].clone()
                self.last_budget_decision['reason']='single_entry_exceeds_cache_budget'
                self.admission_rejections+=1
                self.retry_after[key]=self.demand.clock+self.cache.refusal_backoff
                self._trim(limit=len(self.graphs)-1,keep=set(self.graphs)-{key})
                del entry,graph,output,static,resources,shared
                torch.cuda.empty_cache()
                self.logical_rows+=count;self.physical_rows+=target_rows
                self.logical_token_slots+=count*n;self.physical_token_slots+=target_rows*slots
                record_capacity(self.model,'reward_level0',target_rows,self.model.coarse_slots(slots,tokens.size(1)))
                return value
        if key in self.graphs and self.cache.replay_allowed:
            return replay(key,hit=was_cached)
        return ordinary()

    def stats(self):
        footprint=self.cache_footprint()
        return dict(**self.cache.stats(),pool_GiB=footprint['private_pool_bytes']/2**30,
            cache_footprint=footprint,last_budget_decision=self.last_budget_decision,
            budget_GiB=None if self.byte_budget is None else self.byte_budget/2**30,
            admission_rejections=self.admission_rejections,capacities=sorted(self._capacity(key) for key in self.graphs),
            logical_rows=self.logical_rows,physical_rows=self.physical_rows,
            logical_token_slots=self.logical_token_slots,physical_token_slots=self.physical_token_slots)


class AttentionBackboneGraphs:
    """Hierarchy regions with owned buffers and deferred bucket replacement.

    Forward only proposes victims. Completed-step boundaries reclaim owners
    after their autograd contexts and CUDA work have finished. Bucket admission
    and replacement remain adaptive.
    """

    def __init__(self, model, max_shapes=None, *, reward_replay=False,
                 coarse_bucket_size=128, reward_cache=None, bucket_reward_rows=False, reward_cache_gib=None,
                 selected_replay=False, reward_admission_hits=None, replay_costs=None, replay_horizon=None, shared_downstream=None):
        if reward_admission_hits is not None and (type(reward_admission_hits) is not int or not 1<=reward_admission_hits<=32):
            raise ValueError('reward admission hits must be a positive integer between 1 and 32')
        if not selected_replay or not getattr(model,'gates',None):
            raise ValueError('stage-only replay is retired; use hierarchy selected-region replay or static baseline replay')
        if not model.optimize_routes:
            raise ValueError('hierarchy region replay requires single-route NTP and optimized routes')
        if max_shapes is not None and max_shapes<0:raise ValueError('max_shapes must be nonnegative or None')
        self.max_shapes=max_shapes
        if len(model.gates) != 1:
            raise ValueError('hierarchy replay supports exactly one emission gate')
        if (coarse_bucket_size < 1 or (reward_cache is not None and reward_cache < 0)
                or (reward_cache_gib is not None and reward_cache_gib <= 0)):
            raise ValueError("positive coarse bucket and nonnegative reward cache required")
        self.coarse_bucket_size = coarse_bucket_size
        self.model = model
        from model.runtime.region_graph import ResultGraphs, SelectedGraphs, UpstreamGraphs
        from model.runtime.policy_graph import PolicyLayoutGraphs
        # Dedup-on keeps its packed multi-row reward adapter. The explicit
        # override is for a diagnostic control, not a training configuration.
        self.shared_downstream = (not model.deduplicate_routes and reward_replay) if shared_downstream is None else shared_downstream
        if self.shared_downstream and (model.deduplicate_routes or not reward_replay):
            raise ValueError('shared downstream requires dedup off and reward replay enabled')
        if self.shared_downstream:
            from model.runtime.shared_downstream import SharedDownstream
            self.downstream = self.selected = SharedDownstream(model, max_shapes, coarse_bucket_size)
        else:
            self.downstream = None
            self.selected = SelectedGraphs(model, max_shapes, coarse_bucket_size)
        self.upstream = UpstreamGraphs(model)
        self.result = ResultGraphs(model)
        self.layout = PolicyLayoutGraphs(model)
        self.reward = (RewardGraphs(model, max_shapes if reward_cache is None else reward_cache,
                                    coarse_bucket_size, bucket_reward_rows, reward_cache_gib,
                                    admission_hits=reward_admission_hits) if reward_replay and not self.shared_downstream else None)
        if self.selected:self.selected.input_sources=self.upstream
        if self.reward:self.reward.input_sources=self.upstream
        from model.runtime.residency_adapter import attach_residency
        attach_residency(self)
        from cuda_runtime.allocation import ReplayAllocation
        from model.runtime.replay_costs import PredictorCosts
        regions = [self.selected.cache]
        if self.reward is not None:
            regions.append(self.reward.cache)
            self.reward.cache.byte_budget = self.reward.byte_budget
        costs = PredictorCosts(model, replay_costs, [cache.residency_name for cache in regions],
            execution_protocol='reward-first-shared-training-v1' if self.shared_downstream else None)
        self.allocation = ReplayAllocation(self.residency, regions, costs,
            producers=(self.upstream.cache, self.upstream.preparation_cache), horizon=replay_horizon,
            request_roles={self.selected.cache: ('reward','ntp')} if self.shared_downstream else None,
            capture_context=self.residency.training_context if self.shared_downstream else None)
        if self.shared_downstream:
            self.downstream.allocation = self.allocation

    def stats(self):
        return dict(residency=self.residency.stats(),allocation=self.allocation.stats(),backend='hierarchy-regions',
                    execution_protocol='reward-first-shared-training-v1' if self.shared_downstream else 'separate-predictors-v1',
                    upstream=self.upstream.stats(),result=self.result.stats(),layout=self.layout.stats(),
                    selected=self.selected.stats(),reward=self.reward.stats() if self.reward else None)

    def step_boundary(self):
        """After backward/optimizer; the shared manager retires dependency closures."""
        if self.shared_downstream:
            self.downstream.finish()
        self.residency.end_step()
        self.residency.finish_counts()
        self.upstream.sources.retain(self.upstream.resident_owners())

    def encode(self, tokens):
        if self.shared_downstream:
            # Order the previous optimizer/buffer consumption before upstream
            # producer writes when the next step arrives on another stream.
            self.downstream.lease.idle()
            self.downstream.lease.handoff()
        if tokens.is_cuda and self.model.training and torch.is_grad_enabled():self.residency.begin_chunk()
        return self.upstream(tokens)

    def prepare_pool(self, fine):
        return self.upstream.prepare(fine)

    def post(self, sequence):
        return self.model.post(sequence)

    def clear(self):
        """Release graph pools only after every queued kernel has completed."""
        torch.cuda.synchronize()
        if self.shared_downstream:
            self.downstream.lease.idle()
            for key in tuple(self.downstream.graphs):
                self.downstream._release(key)
        self.upstream.clear();self.result.clear();self.layout.clear();self.selected.cache.reset()
        if self.reward is not None:
            self.reward.cache.reset()
            self.reward.retry_after.clear()
            self.reward.shared_inputs.clear()
            self.reward.shared_refs.clear()
            self.reward.entry_shared_key.clear()
        self.residency.clear_step()
        gc.collect();torch.cuda.empty_cache()

    def __call__(self, scale_index, sequence):
        """Native evaluation/reference dispatch; training replay is region-only."""
        return self.model.stages[scale_index](sequence)
