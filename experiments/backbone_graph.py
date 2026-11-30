"""CUDA graph replay for byte models and packed hierarchy stages."""
from collections import OrderedDict, deque
import gc
import time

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


class RoutingGraphs:
    """Replay the original policy surrogate and its logit backward."""

    def __init__(self, model):
        self.model = model
        self.graphs = {}
        self.recent = deque(maxlen=32)

    def __call__(self, costs, policies):
        shared = bool(getattr(self.model, 'optimize_routes', False))
        compact, sharing = [], []
        for logits, actions, eligible in policies:
            flags = (shared and logits.stride(1) == 0, shared and eligible.stride(1) == 0)
            sharing.append(flags)
            compact.extend((logits[:, :1] if flags[0] else logits, actions,
                            eligible[:, :1] if flags[1] else eligible))
        flat = (costs.detach(), *compact)
        key = (tuple((x.device, x.dtype, x.shape, x.requires_grad) for x in flat), tuple(sharing))
        if not self.model.training or not torch.is_grad_enabled() or not costs.is_cuda:
            return self.model._routing_objective(costs, policies)

        def forward(*values):
            policy_values = [tuple(values[i:i+3]) for i in range(1, len(values), 3)]
            policy_values = [(logits.expand_as(actions) if flags[0] else logits, actions,
                              eligible.expand_as(actions) if flags[1] else eligible)
                             for (logits, actions, eligible), flags in zip(policy_values, sharing)]
            return self.model._routing_objective(values[0], policy_values)

        seen = key in self.recent
        self.recent.append(key)
        if key not in self.graphs and seen and not self.graphs:
            sample = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in flat)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                self.graphs[key] = torch.cuda.make_graphed_callables(forward, sample, num_warmup_iters=2)
        if key in self.graphs:
            return self.graphs[key](*flat)
        return forward(*flat)


class RewardGraphs:
    """Bounded forward-only replay of the packed no-grad reward predictor.

    Costs are copied into the caller's group table before the next call. Captured
    outputs may therefore reuse storage. Parameters stay in their original
    storage; autocast casts execute inside each replay so optimizer updates apply.
    """

    def __init__(self, model, max_shapes, coarse_bucket_size=128, bucket_rows=False, cache_gib=None,
                 admission_hits=None, cache_policy="retained"):
        if cache_policy not in ("retained", "legacy", "coverage", "bucket"):
            raise ValueError("invalid reward cache policy")
        self.cache_policy = cache_policy
        from execution.replay_policy import BucketDemand
        self.demand = BucketDemand() if cache_policy == "bucket" else None
        self.compatible_hits = self.pressure_releases = self.capture_attempts = 0
        self.capture_ms = 0.
        self.last_capture_call = -64
        self.retry_after = {}
        from experiments.replay_capacity import SavingsScheduler
        self.scheduler = SavingsScheduler(self._signature, lambda k:(k[0][2][2][0],k[1]),
            lambda k:k[0][2][2][0]*(k[0][3][2][1]+k[1])) if cache_policy == "coverage" else None
        if admission_hits is not None and admission_hits < 1:
            raise ValueError('reward admission hits must be positive')
        self.model = model
        self.admission_hits = admission_hits
        self.max_shapes = max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.bucket_rows = bucket_rows
        self.byte_budget = None if cache_gib is None else int(cache_gib * 2**30)
        self.pool_bytes = {}
        self.pool_shapes = {}
        self.too_large = set()  # Historical diagnostics only; never blocks later admission.
        self.graphs = OrderedDict()
        self.shared_inputs = {}
        self.shared_refs = {}
        self.entry_shared_key = {}
        self.recent = deque(maxlen=32)
        self.calls = self.hits = self.replays = self.captures = self.evictions = 0
        self.logical_rows = self.physical_rows = 0
        self.logical_token_slots = self.physical_token_slots = 0
        self.admission_rejections = 0

    def _evict(self, key):
        # Only forward-only workspaces are released here. Group costs already
        # own copies, and training forward/backward graph pools stay retained.
        torch.cuda.synchronize()
        del self.graphs[key]
        shared = self.entry_shared_key.pop(key)
        self.shared_refs[shared] -= 1
        if not self.shared_refs[shared]:
            del self.shared_refs[shared]
            del self.shared_inputs[shared]
        self.pool_bytes.pop(key)
        self.pool_shapes.pop(key)
        self.evictions += 1
        if self.demand:self.demand.forget(key)

    def _reserve_for(self, rows, slots, candidate):
        if not self.pool_bytes or (self.byte_budget is None and self.cache_policy not in ("coverage", "bucket")):
            return True
        nearest = min(self.pool_shapes, key=lambda key: (
            self.pool_shapes[key][1] != slots,
            abs(self.pool_shapes[key][0] - rows),
            abs(self.pool_shapes[key][1] - slots)))
        old_rows, old_slots = self.pool_shapes[nearest]
        estimate = self.pool_bytes[nearest] * rows / old_rows * max(1., slots / max(1, old_slots)) * 1.2
        # Reward bytes alone omit retained encoder/selected/result pools.
        # Leave half the device for active tensors and uncaptured workspaces.
        device = next(self.model.parameters()).device
        graph_limit = torch.cuda.get_device_properties(device).total_memory // 2
        all_pools = sum(s['total_size'] for s in torch.cuda.memory_snapshot()
                        if tuple(s['segment_pool_id']) != (0, 0))
        required = max(0 if self.byte_budget is None else sum(self.pool_bytes.values()) + estimate - self.byte_budget,
                       all_pools + estimate - graph_limit)
        if self.cache_policy == "coverage":
            victims=self.scheduler.plan(candidate,self.graphs,self.pool_bytes,max(0,required),len(self.graphs)>=self.max_shapes)
            if victims is None:
                self.admission_rejections+=1
                return False
            for victim in victims:self._evict(victim)
            if victims:torch.cuda.empty_cache()
            return True
        if self.demand:
            while self.graphs and (required > 0 or len(self.graphs) >= self.max_shapes):
                victim = self.demand.victim(self.graphs)
                required -= self.pool_bytes[victim]
                self._evict(victim)
            if required > 0:
                self.admission_rejections += 1
                return False
            return True
        if self.cache_policy == "retained":
            if required > 0:
                self.admission_rejections += 1
                return False
            return True
        victims = []
        frequency = self.recent.count(candidate)
        # A rare shape stays eager when capturing it would evict more useful
        # graphs. Once the workload shifts, old keys age out of this history.
        for key in sorted(self.graphs, key=self.recent.count):
            if required <= 0:
                break
            if self.recent.count(key) >= frequency:
                self.admission_rejections += 1
                return False
            victims.append(key)
            required -= self.pool_bytes[key]
        if required > 0:
            self.admission_rejections += 1
            return False
        for key in victims:
            self._evict(key)
        return True

    def _release_for_fallback(self):
        # A cache miss must fit the ordinary predictor, not just another graph.
        # Rewards have independent copies before this next call. Never evict
        # training/autograd graphs; their ownership policy remains unchanged.
        if self.graphs:
            for key in list(self.graphs):
                self._evict(key)
            torch.cuda.empty_cache()

    def _workspace_reserve(self, rows, length, dim):
        # Conservative eager reward workspace, excluding already-live selected
        # activations/pools. Covers logits/CE and several bf16 feature buffers.
        post = getattr(self.model, "post", None)
        post_depth = len(post) if post is not None else 0
        return 2 * 2**30 + rows * length * (dim * 2 * (12 + 2 * post_depth) + 256 * 4 + 16)

    def _fallback_headroom(self, rows, length, dim):
        if self.cache_policy == "legacy":
            self._release_for_fallback()
            return
        if not self.graphs:
            return
        device = next(self.model.parameters()).device
        free, _ = torch.cuda.mem_get_info(device)
        # Unused private-pool bytes cannot serve eager allocations. Count only
        # inactive space in the ordinary allocator, excluding other devices.
        ordinary_slack = sum(s['total_size'] - s['active_size'] for s in torch.cuda.memory_snapshot()
                             if tuple(s['segment_pool_id']) == (0, 0) and s['device'] == device.index)
        available = free + ordinary_slack
        needed = self._workspace_reserve(rows, length, dim)
        if available >= needed:
            return
        # Pressure-only release: keep useful forward graphs on ordinary misses.
        pressure_order = (self.demand.eviction_order(self.graphs)
                          if self.demand else sorted(self.graphs, key=self.recent.count))
        for key in pressure_order:
            reclaimed = self.pool_bytes[key]
            self._evict(key)
            self.pressure_releases += 1
            available += reclaimed
            if available >= needed:
                break
        torch.cuda.empty_cache()

    @staticmethod
    def _signature(k):
        metadata, slots, ablate = k
        return (tuple(value for i,value in enumerate(metadata) if i not in (2,3)),
                metadata[2][:2], metadata[3][:2], metadata[3][2][1:], ablate, slots == 0)

    def _compatible_key(self, key, count):
        from execution.replay_policy import smallest_compatible
        return smallest_compatible(self.graphs, self._signature(key), (count,key[1]),
                                   self._signature, lambda k:(k[0][2][2][0],k[1]),
                                   lambda k:k[0][2][2][0]*(k[1]+key[0][3][2][1]))

    @torch.no_grad()
    def __call__(self, tokens, fine, rows, masks, ablate, prepared=None, *, max_rows=None, emission_count=None):
        from model.local_attention import LocalAttention
        self.calls += 1
        count = rows.numel()
        target_rows = count
        if self.bucket_rows:
            target_rows = min(1 << (count - 1).bit_length(), max_rows or (1 << (count - 1).bit_length()))
        n = int(masks.sum(-1).max()) if emission_count is None else emission_count
        slots = self.model.coarse_slots(n, fine.size(2), self.coarse_bucket_size)
        inputs = (tokens, fine, rows, masks, *(prepared or ()))
        metadata = [(x.device, x.dtype, x.shape) for x in inputs]
        metadata[2] = (rows.device, rows.dtype, (target_rows,))
        metadata[3] = (masks.device, masks.dtype, (target_rows, masks.size(1)))
        key = (tuple(metadata), slots, ablate)

        request_key=key
        admit = self.demand.observe(key, self.admission_hits or 4) if self.demand else False
        if self.scheduler:self.scheduler.observe(request_key)
        if self.cache_policy != "legacy" and key not in self.graphs:
            compatible = self._compatible_key(key, count)
            if (compatible is not None and self.scheduler and self.scheduler.clock%32==0 and self.scheduler.requests.count(request_key)>=32
                    and self.calls>=self.retry_after.get(request_key,0)
                    and self.scheduler.plan(request_key,self.graphs,self.pool_bytes) is not None):
                compatible=None
            if compatible is not None and not admit:
                self.compatible_hits += 1
                key = compatible
                metadata, slots, _ = key
                target_rows = metadata[2][2][0]

        def forward(*values):
            return self.model._packed_route_objective(
                *values[:4], lambda i, x: self.model.stages[i](x), ablate,
                slots=slots, prepared=values[4:] or None)[1]

        def ordinary_impl():
            self._fallback_headroom(target_rows, fine.size(2), max(fine.size(-1), getattr(self.model, "coarse_dim", fine.size(-1))))
            self.logical_rows += count
            self.physical_rows += target_rows if self.bucket_rows else count
            self.logical_token_slots += count * n
            self.physical_token_slots += (target_rows if self.bucket_rows else count) * slots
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
            begin=self.scheduler.start() if self.scheduler else None
            value=ordinary_impl()
            if self.scheduler:self.scheduler.finish(begin,request_key,False)
            return value

        def copy_inputs(static):
            for index, (destination, source) in enumerate(zip(static, inputs)):
                if index in (2, 3):
                    destination[:count].copy_(source)
                    if count < target_rows:
                        destination[count:].zero_()
                else:
                    destination.copy_(source)

        if (not self.max_shapes or not self.model.training or not fine.is_cuda
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return ordinary()
        needed = 2
        if self.bucket_rows:
            needed = 8 if self.byte_budget is not None else 4
        if self.admission_hits is not None:
            needed = self.admission_hits
        seen = admit if self.demand else self.recent.count(key) >= needed - 1
        self.recent.append(key)
        was_cached = key in self.graphs
        if key not in self.graphs and seen:
            if self.calls<self.retry_after.get(key,0):return ordinary()
            if self.cache_policy != "legacy":
                if self.calls-self.last_capture_call<64:return ordinary()
                if self.cache_policy == "retained" and len(self.graphs) >= self.max_shapes:
                    stale = next((k for k in self.graphs if k not in self.recent), None)
                    if stale is None:return ordinary()
                    self._evict(stale)
            evictions_before=self.evictions
            if not self._reserve_for(target_rows, slots, key):
                if self.cache_policy != "legacy":self.retry_after[key]=self.calls+64
                return ordinary()
            if self.demand:self.demand.captured()
            self.capture_attempts+=1
            self.last_capture_call=self.calls
            if len(self.graphs) >= self.max_shapes:
                if self.cache_policy == "retained":return ordinary()
                if not self.bucket_rows:
                    return ordinary()
                # Forward-only outputs have already been copied to independent
                # group costs. Synchronize before releasing a victim's pool.
                self._evict(next(iter(self.graphs)))
            capture_started=time.perf_counter()
            resources = []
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
                    i: torch.empty_like(x) for i, x in enumerate(inputs) if i not in (2, 3)}
            shared = self.shared_inputs[shared_key]
            static = tuple(shared[i] if i in shared else
                           torch.empty(metadata[i][2], dtype=x.dtype, device=x.device)
                           for i, x in enumerate(inputs))
            copy_inputs(static)
            stream = torch.cuda.Stream(device=fine.device)
            stream.wait_stream(torch.cuda.current_stream(fine.device))
            with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for _ in range(3):
                    forward(*static)
            torch.cuda.current_stream(fine.device).wait_stream(stream)
            torch.cuda.empty_cache()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                output = forward(*static)
            self.graphs[key] = (graph, static, output, resources)
            self.entry_shared_key[key] = shared_key
            self.shared_refs[shared_key] = self.shared_refs.get(shared_key, 0) + 1
            self.captures += 1
            pool = graph.pool()
            self.pool_bytes[key] = sum(segment["total_size"] for segment in torch.cuda.memory_snapshot()
                                       if segment["segment_pool_id"] == pool)
            self.pool_shapes[key] = (target_rows, slots)
            all_pools = sum(s['total_size'] for s in torch.cuda.memory_snapshot()
                            if tuple(s['segment_pool_id']) != (0, 0))
            graph_limit = torch.cuda.get_device_properties(fine.device).total_memory // 2
            if all_pools > graph_limit:
                # Estimates can miss a shape's true footprint. Reject the
                # new forward-only graph before ordinary execution; release
                # local references as well as the cache's ownership.
                self.retry_after[key]=self.calls+64
                self.too_large.add(key)
                if self.cache_policy != "legacy":self._evict(key)
                else:self._release_for_fallback()
                del graph, output, static, resources, shared
                torch.cuda.empty_cache()
                return ordinary()
            if self.byte_budget is not None:
                if self.pool_bytes[key] > self.byte_budget:
                    self.too_large.add(key)  # Diagnostic only; not an admission blacklist.
                    self.retry_after[key]=self.calls+64
                    self._evict(key)
                    del graph, output, static, resources
                    torch.cuda.empty_cache()
                    return ordinary()
                if self.cache_policy != "legacy" and sum(self.pool_bytes.values()) > self.byte_budget:
                    self.retry_after[key]=self.calls+64
                    self._evict(key)
                    del graph, output, static, resources, shared
                    torch.cuda.empty_cache()
                    return ordinary()
                while sum(self.pool_bytes.values()) > self.byte_budget:
                    self._evict(next(iter(self.graphs)))
            elapsed_capture_ms = (time.perf_counter()-capture_started)*1000
            self.capture_ms += elapsed_capture_ms
            if self.scheduler:
                self.scheduler.captured(elapsed_capture_ms,self.evictions>evictions_before)
        if key in self.graphs:
            self.hits += int(was_cached)
            self.replays += 1
            self.logical_rows += count
            self.physical_rows += target_rows
            self.logical_token_slots += count * n
            self.physical_token_slots += target_rows * slots
            self.graphs.move_to_end(key)
            if self.demand:self.demand.accessed(key)
            graph, static, output, _ = self.graphs[key]
            begin=self.scheduler.start() if self.scheduler else None
            copy_inputs(static)
            graph.replay()
            if self.scheduler:self.scheduler.finish(begin,key,True)
            return output[:count]
        return ordinary()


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

    Training caches have bounded capacity; coverage mode permits completed-step retirement.
    Admitted shapes keep
    their CUDA graph for the whole run, so no captured graph is destroyed while
    training is in flight. Once the cache is full, further shapes run on the
    ordinary compiled path. Destroying a graphed callable is unsafe here:
    ``make_graphed_callables`` retains reference cycles, so unreachable graphs
    are only reclaimed by the cyclic collector, which can run during capture or
    replay and free a private graph pool out from under queued kernels.
    """

    def __init__(self, model, max_shapes=2, *, post_replay=False, reward_replay=False, routing_replay=False,
                 coarse_bucket_size=128, reward_cache=None, bucket_reward_rows=False, reward_cache_gib=None, coarse_admission_delay=0,
                 selected_replay=False, reward_admission_hits=None, reward_cache_policy="retained"):
        super().__init__(model, max_shapes=max_shapes, convolutional=True)
        if len(getattr(model, "gates", ())) > 1:
            selected_replay = reward_replay = routing_replay = False
        if (coarse_bucket_size < 1 or (reward_cache is not None and reward_cache < 0)
                or (reward_cache_gib is not None and reward_cache_gib <= 0)):
            raise ValueError("positive coarse bucket and nonnegative reward cache required")
        self.coarse_bucket_size = coarse_bucket_size
        self.coarse_admission_delay = coarse_admission_delay
        self.model = model
        from experiments.region_graph import ResultGraphs, SelectedGraphs, UpstreamGraphs
        from experiments.policy_graph import PolicyLayoutGraphs
        self.selected = SelectedGraphs(model, max_shapes, coarse_bucket_size, compatible=reward_cache_policy != "legacy", scheduling=reward_cache_policy == "coverage", bucket_policy=reward_cache_policy == "bucket") if selected_replay else None
        self.upstream = UpstreamGraphs(model) if selected_replay and model.gates else None
        self.result = ResultGraphs(model) if selected_replay else None
        self.layout = PolicyLayoutGraphs(model) if selected_replay else None
        self.routing = RoutingGraphs(model) if routing_replay else None
        self.reward = (RewardGraphs(model, max_shapes if reward_cache is None else reward_cache,
                                    coarse_bucket_size, bucket_reward_rows, reward_cache_gib,
                                    admission_hits=reward_admission_hits, cache_policy=reward_cache_policy) if reward_replay else None)
        self.compatible_replay = reward_cache_policy != "legacy"
        self.coverage_scheduling = reward_cache_policy == "coverage"
        self.stage_schedulers = {}
        self.stage_retirements = {}
        self.stage_compatible_hits = [0] * (len(self.scales) + int(getattr(model, "post", None) is not None))
        self.post_replay = post_replay
        self.post_index = None
        self.stage_calls = [0] * (len(self.scales) + int(getattr(model, "post", None) is not None))
        self.stage_hits = [0] * len(self.stage_calls)
        if getattr(model, "post", None) is not None:
            self.post_index = len(self.scales)
            # References to existing modules; model/checkpoint parameter names stay unchanged.
            self.scales = (*self.scales, torch.nn.Sequential(model.post, model.post_norm))
            self._graphs.append({})
            self._recent.append(deque(maxlen=32))

    def stats(self):
        return dict(stage_calls=self.stage_calls.copy(), stage_hits=self.stage_hits.copy(),
                    stage_compatible_hits=self.stage_compatible_hits.copy(),
                    stage_shapes=[len(g) for g in self._graphs],
                    upstream=None if self.upstream is None else self.upstream.stats(),
                    result=None if self.result is None else self.result.stats(),
                    layout=None if self.layout is None else self.layout.stats(),
                    selected=None if self.selected is None else dict(captures=self.selected.captures, capture_ms=self.selected.capture_ms, calls=self.selected.calls, hits=self.selected.hits, shapes=len(self.selected.graphs), compatible_hits=self.selected.compatible_hits,
                        evictions=self.selected.bucket_evictions + (0 if self.selected.retirement is None else self.selected.retirement.evictions)),
                    reward=None if self.reward is None else dict(
                        calls=self.reward.calls, hits=self.reward.hits, replays=self.reward.replays, captures=self.reward.captures, capture_ms=self.reward.capture_ms,
                        evictions=self.reward.evictions, shapes=len(self.reward.graphs),
                        pool_GiB=sum(self.reward.pool_bytes.values()) / 2**30,
                        budget_GiB=None if self.reward.byte_budget is None else self.reward.byte_budget / 2**30,
                        oversized_shapes=len(self.reward.too_large),
                        admission_rejections=self.reward.admission_rejections,
                        logical_rows=self.reward.logical_rows, physical_rows=self.reward.physical_rows,
                        compatible_hits=self.reward.compatible_hits, pressure_releases=self.reward.pressure_releases,
                        cache_policy=self.reward.cache_policy,
                        scheduling=None if self.reward.scheduler is None else dict(
                            decision=self.reward.scheduler.last_decision,
                            replay_eager_ratio=self.reward.scheduler.replay_eager_ratio,
                            ratio_updates=self.reward.scheduler.ratio_updates),
                        capture_attempts=self.reward.capture_attempts,
                        capacities=sorted(self.reward.pool_shapes.values()),
                        logical_token_slots=self.reward.logical_token_slots,
                        physical_token_slots=self.reward.physical_token_slots))

    def step_boundary(self):
        """Caller has completed backward/optimizer and released result tensors."""
        if self.selected:self.selected.step_boundary()
        for index,retirement in self.stage_retirements.items():
            retirement.step_boundary(self._graphs[index])

    def encode(self, tokens):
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
        if self.post_replay:
            return self(self.post_index, sequence)
        return self.scales[self.post_index](sequence)

    def clear(self):
        """Release graph pools only after every queued kernel has completed."""
        torch.cuda.synchronize()
        if self.upstream is not None:
            self.upstream.clear()
        if self.result is not None:
            self.result.clear()
        if self.layout is not None:
            self.layout.clear()
        if self.selected is not None:
            self.selected.graphs.clear()
            self.selected.recent.clear()
            if self.selected.demand:self.selected.demand.reset()
            self.selected.pending_victim = None
        if self.routing is not None:
            self.routing.graphs.clear()
            self.routing.recent.clear()
        if self.reward is not None:
            self.reward.graphs.clear()
            self.reward.recent.clear()
            if self.reward.demand:self.reward.demand.reset()
            self.reward.shared_inputs.clear()
            self.reward.shared_refs.clear()
            self.reward.entry_shared_key.clear()
            self.reward.pool_bytes.clear()
            self.reward.pool_shapes.clear()
            self.reward.too_large.clear()
        super().clear()

    def __call__(self, scale_index, sequence):
        self.stage_calls[scale_index] += 1
        from model.local_attention import LocalAttention
        scale = self.scales[scale_index]
        limit = max(1, self.max_shapes) if scale_index in (0, self.post_index) else self.max_shapes
        training = scale[0].training if scale_index == self.post_index else scale.training
        if (not limit or (scale_index == 1 and self.stage_calls[1] <= self.coarse_admission_delay)
                or not sequence.is_cuda or not training
                or not torch.is_grad_enabled() or not sequence.requires_grad
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return scale(sequence)
        key = (sequence.device, sequence.dtype, sequence.shape)
        graphs, recent = self._graphs[scale_index], self._recent[scale_index]
        scheduler=None
        if self.coverage_scheduling:
            from experiments.replay_capacity import SavingsScheduler, TrainingRetirement
            if scale_index not in self.stage_schedulers:
                self.stage_retirements[scale_index]=TrainingRetirement()
                self.stage_schedulers[scale_index]=SavingsScheduler(
                    lambda k:(k[0],k[1],k[2][0],k[2][2:]), lambda k:(k[2][1],),lambda k:k[2][0]*k[2][1])
            scheduler=self.stage_schedulers[scale_index]
            scheduler.observe(key)
        required = 4 if scale_index == 1 and self.coarse_bucket_size > 128 else 2
        seen = recent.count(key) >= required - 1
        recent.append(key)
        if scheduler and seen and key not in graphs and len(graphs)>=limit:
            self.stage_retirements[scale_index].propose(key,graphs,scheduler)
        if key not in graphs and self.compatible_replay:
            from execution.replay_policy import smallest_compatible
            def signature(k):return (k[0],k[1],k[2][0],k[2][2:])
            larger = smallest_compatible(graphs, signature(key), (sequence.size(1),),
                                        signature, lambda k:(k[2][1],), lambda k:k[2][1])
            if (larger is not None and scheduler and len(graphs)<limit and scheduler.clock%32==0 and scheduler.requests.count(key)>=32
                    and scheduler.plan(key,graphs,{k:1 for k in graphs}) is not None):larger=None
            if larger is not None:
                self.stage_hits[scale_index] += 1
                self.stage_compatible_hits[scale_index] += 1
                length=sequence.size(1)
                padded=torch.nn.functional.pad(sequence,(0,0,0,larger[2][1]-length))
                begin=scheduler.start() if scheduler else None
                result=graphs[larger](padded)[:,:length]
                if scheduler:scheduler.finish(begin,larger,True)
                return result
        if key in graphs:
            self.stage_hits[scale_index] += 1
            begin=scheduler.start() if scheduler else None
            result=graphs[key](sequence)
            if scheduler:scheduler.finish(begin,key,True)
            return result
        retirement=self.stage_retirements.get(scale_index)
        if seen and len(graphs) < limit:
            capture_started=time.perf_counter()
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
            if scheduler:scheduler.captured((time.perf_counter()-capture_started)*1000)
            return replay(sequence)
        # Cache full or shape not yet recurring: ordinary compiled attention.
        begin=scheduler.start() if scheduler else None
        result=scale(sequence)
        if scheduler:scheduler.finish(begin,key,False)
        return result
