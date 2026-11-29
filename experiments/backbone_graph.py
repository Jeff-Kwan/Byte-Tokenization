"""CUDA graph replay for byte models and packed hierarchy stages."""
from collections import OrderedDict, deque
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
                 admission_hits=None):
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
        self.too_large = set()
        self.graphs = OrderedDict()
        self.shared_inputs = {}
        self.shared_refs = {}
        self.entry_shared_key = {}
        self.recent = deque(maxlen=32)
        self.calls = self.hits = self.replays = self.captures = self.evictions = 0
        self.logical_rows = self.physical_rows = 0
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

    def _reserve_for(self, rows, slots, candidate):
        if self.byte_budget is None or not self.pool_bytes:
            return True
        nearest = min(self.pool_shapes, key=lambda key: (
            self.pool_shapes[key][1] != slots,
            abs(self.pool_shapes[key][0] - rows),
            abs(self.pool_shapes[key][1] - slots)))
        old_rows, old_slots = self.pool_shapes[nearest]
        estimate = self.pool_bytes[nearest] * rows / old_rows * max(1., slots / max(1, old_slots)) * 1.2
        required = sum(self.pool_bytes.values()) + estimate - self.byte_budget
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
        for key in victims:
            self._evict(key)
        return True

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

        def forward(*values):
            return self.model._packed_route_objective(
                *values[:4], lambda i, x: self.model.stages[i](x), ablate,
                slots=slots, prepared=values[4:] or None)[1]

        def ordinary():
            self.logical_rows += count
            self.physical_rows += target_rows if self.bucket_rows else count
            if self.bucket_rows:
                padded_rows = torch.nn.functional.pad(rows, (0, target_rows - count))
                padded_masks = torch.nn.functional.pad(masks, (0, 0, 0, target_rows - count))
                return self.model._packed_route_objective(
                    tokens, fine, padded_rows, padded_masks, lambda i, x: self.model.stages[i](x), ablate,
                    slots=slots, prepared=prepared)[1][:count]
            return self.model._packed_route_objective(
                tokens, fine, rows, masks, lambda i, x: self.model.stages[i](x), ablate,
                slots=n if emission_count is not None else None, prepared=prepared)[1]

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
        seen = self.recent.count(key) >= needed - 1
        self.recent.append(key)
        was_cached = key in self.graphs
        if key not in self.graphs and seen and key not in self.too_large:
            if not self._reserve_for(target_rows, slots, key):
                return ordinary()
            if len(self.graphs) >= self.max_shapes:
                if not self.bucket_rows:
                    return ordinary()
                # Forward-only outputs have already been copied to independent
                # group costs. Synchronize before releasing a victim's pool.
                self._evict(next(iter(self.graphs)))
            resources = []
            if slots:
                for module in self.model.stages[1].modules():
                    if isinstance(module, LocalAttention):
                        module.prepare(slots, fine.device)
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
            if self.byte_budget is not None:
                if self.pool_bytes[key] > self.byte_budget:
                    self.too_large.add(key)
                    self._evict(key)
                    del graph, output, static, resources
                    torch.cuda.empty_cache()
                    return ordinary()
                while sum(self.pool_bytes.values()) > self.byte_budget:
                    self._evict(next(iter(self.graphs)))
        if key in self.graphs:
            self.hits += int(was_cached)
            self.replays += 1
            self.logical_rows += count
            self.physical_rows += target_rows
            self.graphs.move_to_end(key)
            graph, static, output, _ = self.graphs[key]
            copy_inputs(static)
            graph.replay()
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

    Training forward/backward caches are bounded and non-evicting. Admitted shapes keep
    their CUDA graph for the whole run, so no captured graph is destroyed while
    training is in flight. Once the cache is full, further shapes run on the
    ordinary compiled path. Destroying a graphed callable is unsafe here:
    ``make_graphed_callables`` retains reference cycles, so unreachable graphs
    are only reclaimed by the cyclic collector, which can run during capture or
    replay and free a private graph pool out from under queued kernels.
    """

    def __init__(self, model, max_shapes=2, *, post_replay=False, reward_replay=False, routing_replay=False,
                 coarse_bucket_size=128, reward_cache=None, bucket_reward_rows=False, reward_cache_gib=None, coarse_admission_delay=0,
                 selected_replay=False, reward_admission_hits=None):
        super().__init__(model, max_shapes=max_shapes, convolutional=True)
        if (coarse_bucket_size < 1 or (reward_cache is not None and reward_cache < 0)
                or (reward_cache_gib is not None and reward_cache_gib <= 0)):
            raise ValueError("positive coarse bucket and nonnegative reward cache required")
        self.coarse_bucket_size = coarse_bucket_size
        self.coarse_admission_delay = coarse_admission_delay
        self.model = model
        from experiments.region_graph import ResultGraphs, SelectedGraphs, UpstreamGraphs
        from experiments.policy_graph import PolicyLayoutGraphs
        self.selected = SelectedGraphs(model, max_shapes, coarse_bucket_size) if selected_replay else None
        self.upstream = UpstreamGraphs(model) if selected_replay and model.gates else None
        self.result = ResultGraphs(model) if selected_replay else None
        self.layout = PolicyLayoutGraphs(model) if selected_replay else None
        self.routing = RoutingGraphs(model) if routing_replay else None
        self.reward = (RewardGraphs(model, max_shapes if reward_cache is None else reward_cache,
                                    coarse_bucket_size, bucket_reward_rows, reward_cache_gib,
                                    admission_hits=reward_admission_hits) if reward_replay else None)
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
                    stage_shapes=[len(g) for g in self._graphs],
                    upstream=None if self.upstream is None else self.upstream.stats(),
                    result=None if self.result is None else self.result.stats(),
                    layout=None if self.layout is None else self.layout.stats(),
                    selected=None if self.selected is None else dict(calls=self.selected.calls, hits=self.selected.hits, shapes=len(self.selected.graphs)),
                    reward=None if self.reward is None else dict(
                        calls=self.reward.calls, hits=self.reward.hits, replays=self.reward.replays, captures=self.reward.captures,
                        evictions=self.reward.evictions, shapes=len(self.reward.graphs),
                        pool_GiB=sum(self.reward.pool_bytes.values()) / 2**30,
                        budget_GiB=None if self.reward.byte_budget is None else self.reward.byte_budget / 2**30,
                        oversized_shapes=len(self.reward.too_large),
                        admission_rejections=self.reward.admission_rejections,
                        logical_rows=self.reward.logical_rows, physical_rows=self.reward.physical_rows))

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
        if self.routing is not None:
            self.routing.graphs.clear()
            self.routing.recent.clear()
        if self.reward is not None:
            self.reward.graphs.clear()
            self.reward.recent.clear()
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
        required = 4 if scale_index == 1 and self.coarse_bucket_size > 128 else 2
        seen = recent.count(key) >= required - 1
        recent.append(key)
        if key in graphs:
            self.stage_hits[scale_index] += 1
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
