"""Bounded replay; adaptive training retirement requires a completed-step boundary."""
from collections import deque
import gc
import time
import torch


def capture_region(module, inputs, borrowed=None):
    """Capture independent surfaces, or read-only producer-owned inputs.

    Borrowing requires cache keys tied to storage identity and producer lifetime
    references. Only the adapters supplying persistent replay outputs use it;
    eager tensors retain independent staging. Backward cotangents stay private.
    """
    borrowed=borrowed or {}
    named = tuple(module.named_parameters())
    names = tuple(name for name, _ in named)
    parameters = tuple(parameter for _, parameter in named)
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    samples = tuple((x.detach() if i in borrowed else torch.zeros_like(x)).requires_grad_(x.requires_grad)
                    for i,x in enumerate(inputs))
    def forward(*values):
        args, weights = values[:len(inputs)], values[len(inputs):]
        return torch.func.functional_call(module, dict(zip(names, weights)), args)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        replay = torch.cuda.make_graphed_callables(forward, (*samples, *leaves),
                    num_warmup_iters=2, allow_unused_input=True)
    from experiments.training_graph_lifetime import OwnedReplay,attention_owners
    owned=OwnedReplay(replay,parameters,attention_owners(module))
    owned.module=module
    owned.producers=tuple(borrowed.values())
    return owned


class EncoderGateRegion(torch.nn.Module):
    """Deterministic shared encoder and native gate logits; sampling stays outside."""
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, tokens):
        fine = self.model.stages[0](self.model.embedding(tokens))[:, None]
        logits = self.model.gates[0](fine).squeeze(-1).float()
        return fine, logits


class PreparationRegion(torch.nn.Module):
    """Separate autograd node so unused pooling projections retain grad=None."""
    def __init__(self, pool):
        super().__init__(); self.pool = pool
    def forward(self, fine):
        prepared = self.pool.prepare(fine)
        return (prepared,) if isinstance(prepared, torch.Tensor) else tuple(prepared)


class UpstreamGraphs:
    """Bounded adaptive encoder/gate and separate pooling-preparation replay.

    Pool preparation must remain a separate node: combining it with encoder
    outputs would create zero parameter gradients instead of None on all-off
    routes, changing AdamW behavior. The encoder/gate region is for the joint
    G>1 training objective, which keeps gate gradients connected even when RL
    advantages vanish. Sampling consumes the original RNG outside both graphs.
    """
    def __init__(self, model, max_shapes=1):
        self.model, self.max_shapes = model, max_shapes
        self.encoder_region = EncoderGateRegion(model)
        self.preparation_region = PreparationRegion(model.pooling[0]) if hasattr(model.pooling[0], 'prepare') else None
        self.graphs = {}; self.preparation_graphs = {}
        self.recent = deque(maxlen=32); self.preparation_recent = deque(maxlen=32)
        self.calls = self.hits = self.preparation_calls = self.preparation_hits = 0
        from execution.replay_policy import BucketDemand
        from experiments.training_graph_lifetime import BoundaryEviction
        self.demand=BucketDemand(admission_hits=2);self.preparation_demand=BucketDemand(admission_hits=2)
        self.retirement=BoundaryEviction();self.preparation_retirement=BoundaryEviction()
        self.shared_replay_inputs=True
        self.sources={}

    def borrowed(self,inputs):
        """Recognize persistent outputs from this step, never transient eager data."""
        if not self.shared_replay_inputs:return {}
        return {i:self.sources[x.data_ptr()] for i,x in enumerate(inputs)
                if x.data_ptr() in self.sources}

    def _eligible(self, value):
        return (self.model.training and torch.is_grad_enabled() and value.is_cuda
                and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16)

    def __call__(self, tokens):
        self.sources={}
        self.calls += 1
        key = (tokens.device, tokens.dtype, tokens.shape, tokens.stride())
        seen=self.demand.observe(key);self.recent.append(key)
        eligible = self._eligible(tokens)
        if eligible and seen and key not in self.graphs and self.max_shapes>0 and len(self.graphs)>=self.max_shapes:self.retirement.propose(key)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes:
            self.demand.captured()
            resources = attention_resources([self.model.stages[0]], tokens.size(1), tokens.device)
            self.graphs[key] = (capture_region(self.encoder_region, (tokens,)), resources)
        if eligible and key in self.graphs:
            self.hits += 1;self.demand.accessed(key); fine, logits = self.graphs[key][0](tokens)
            self.sources[fine.data_ptr()]=self.graphs[key][0]
        else:
            fine, logits = self.encoder_region(tokens)
        # The caller enqueues its metadata transfer before preparing pooling.
        return fine, logits, None

    def prepare(self, fine):
        if self.preparation_region is None:
            return None
        self.preparation_calls += 1
        borrowed=self.borrowed((fine,))
        key = (fine.device, fine.dtype, fine.shape, fine.stride(), fine.requires_grad,
               fine.data_ptr() if borrowed else None)
        seen=self.preparation_demand.observe(key);self.preparation_recent.append(key)
        eligible = self._eligible(fine)
        if eligible and seen and key not in self.preparation_graphs and self.max_shapes>0 and len(self.preparation_graphs)>=self.max_shapes:self.preparation_retirement.propose(key)
        if eligible and key not in self.preparation_graphs and seen and len(self.preparation_graphs) < self.max_shapes:
            self.preparation_demand.captured()
            self.preparation_graphs[key] = capture_region(self.preparation_region, (fine,),borrowed)
        if eligible and key in self.preparation_graphs:
            self.preparation_hits += 1;self.preparation_demand.accessed(key)
            result=self.preparation_graphs[key](fine)
            self.sources.update({x.data_ptr():self.preparation_graphs[key] for x in result})
            return result
        return self.preparation_region(fine)

    def step_boundary(self):
        self.retirement.finish(self.graphs,self.demand,self.max_shapes)
        self.preparation_retirement.finish(self.preparation_graphs,self.preparation_demand,self.max_shapes,owner=lambda entry:entry)
        resident={entry[0] for entry in self.graphs.values()}
        stale=[key for key,owner in self.preparation_graphs.items()
               if owner.producers and any(p not in resident for p in owner.producers) and not owner.in_use]
        if stale:
            torch.cuda.synchronize()
            for key in stale:
                del self.preparation_graphs[key]
                self.preparation_demand.forget(key)
                self.preparation_retirement.evictions+=1
            gc.collect();torch.cuda.empty_cache()

    def resident_owners(self):
        return {entry[0] for entry in self.graphs.values()}|set(self.preparation_graphs.values())

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),
                    preparation_calls=self.preparation_calls, preparation_hits=self.preparation_hits,
                    preparation_shapes=len(self.preparation_graphs),evictions=self.retirement.evictions,preparation_evictions=self.preparation_retirement.evictions)

    def clear(self):
        if self.graphs or self.preparation_graphs:torch.cuda.synchronize()
        self.graphs.clear(); self.preparation_graphs.clear()
        self.recent.clear(); self.preparation_recent.clear()
        self.demand.reset();self.preparation_demand.reset();self.retirement.pending=self.preparation_retirement.pending=None
        self.sources.clear()
        gc.collect()


class ResultRegion(torch.nn.Module):
    """Only the joint loss is an autograd output; diagnostics use side buffers."""
    def __init__(self, model, sharing, skip_routing):
        super().__init__()
        # Only configuration and parameter-free model methods are used here.
        # Avoid passing every backbone parameter as an unused capture input.
        object.__setattr__(self, 'model', model)
        self.sharing, self.skip_routing = sharing, skip_routing

    def forward(self, selected_costs, costs, *values):
        policies = [tuple(values[i:i+3]) for i in range(0, len(values), 3)]
        policies = [(logits.expand_as(actions) if flags[0] else logits, actions,
                     eligible.expand_as(actions) if flags[1] else eligible)
                    for (logits, actions, eligible), flags in zip(policies, self.sharing)]
        ntp_loss = selected_costs.mean()
        result = self.model._result([], None, policies, byte_objective=(None, costs.detach()),
                                    byte_loss=ntp_loss, skip_routing=self.skip_routing)
        self.diagnostics = tuple(value.detach() for value in
            (result['byte_loss'], result['route_loss'], ntp_loss, *result['probabilities']))
        return result['loss']


class ResultGraphs:
    """Bounded adaptive joint-loss regions, including empty-tier semantic variants.

    Selected-route byte costs keep their gradient. Only the joint ``loss`` is
    differentiable in this opt-in training backend; component losses, logits,
    full-group reward costs and probabilities are detached diagnostics. Side
    buffers exclude diagnostics from autograd's unused-output zero allocation
    and replay gradient copies. Use the ordinary model API for partial losses
    or logit-gradient probes. Finish backward before the next forward reuses
    graph buffers.
    """
    def __init__(self, model, max_shapes=2):
        self.model, self.max_shapes = model, max_shapes
        self.graphs = {}; self.recent = deque(maxlen=32)
        self.calls = self.hits = 0
        from execution.replay_policy import BucketDemand
        from experiments.training_graph_lifetime import BoundaryEviction
        self.demand=BucketDemand()
        self.retirement=BoundaryEviction()

    def __call__(self, scores, selected_costs, costs, policies, skip_routing):
        self.calls += 1
        compact, sharing = [], []
        for logits, actions, eligible in policies:
            flags = (logits.stride(1) == 0, eligible.stride(1) == 0)
            sharing.append(flags)
            compact.extend((logits[:, :1] if flags[0] else logits, actions,
                            eligible[:, :1] if flags[1] else eligible))
        inputs = (selected_costs, costs.detach(), *compact)
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in inputs),
               tuple(sharing), skip_routing)
        seen=self.demand.observe(key);self.recent.append(key)
        eligible = (self.model.training and torch.is_grad_enabled() and selected_costs.is_cuda
                    and torch.is_autocast_enabled('cuda')
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        if eligible and seen and key not in self.graphs and self.max_shapes>0 and len(self.graphs)>=self.max_shapes:
            self.retirement.propose(key)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes:
            self.demand.captured()
            region = ResultRegion(self.model, tuple(sharing), skip_routing)
            self.graphs[key] = (capture_region(region, inputs), region)
        if eligible and key in self.graphs:
            self.hits += 1;self.demand.accessed(key)
            replay, region = self.graphs[key]
            loss = replay(*inputs)
        else:
            region = ResultRegion(self.model, tuple(sharing), skip_routing)
            loss = region(*inputs)
        byte_loss, route_loss, ntp_loss, *probabilities = region.diagnostics
        return dict(loss=loss, byte_loss=byte_loss, coarse_loss=None, route_loss=route_loss,
                    ntp_loss=ntp_loss, byte_costs=costs.detach(), logits=scores.detach(),
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(probabilities), eligible=tuple(mask for _, _, mask in policies))

    def step_boundary(self):
        self.retirement.finish(self.graphs,self.demand,self.max_shapes)

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),evictions=self.retirement.evictions,eviction_waits=self.retirement.blocked)

    def clear(self):
        if self.graphs:torch.cuda.synchronize()
        self.graphs.clear(); self.recent.clear();self.demand.reset();self.retirement.pending=None
        gc.collect()


def attention_resources(modules, length, device):
    from model.local_attention import LocalAttention
    resources = []
    for owner in modules:
        for module in owner.modules():
            if isinstance(module, LocalAttention):
                module.prepare(length, device)
                resources.append((module.block_mask, module.rope_cos, module.rope_sin))
    return resources


class LossRegion(torch.nn.Module):
    """Return only the baseline loss; reported byte loss is a detached side buffer."""
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, tokens):
        result = self.model(tokens, 1)  # No nested replay or sampled gates.
        self.byte_loss = result['byte_loss'].detach()
        return result['loss']


class WholeModelGraphs:
    """Fixed-shape deterministic loss forward/backward; optimizer stays eager.

    Only ``loss`` is differentiable in the compact training result. Evaluation
    keeps the original API. Admitted graphs and their referenced attention masks
    survive until clear().
    """
    def __init__(self, model, max_shapes=1):
        if getattr(model, 'gates', ()):
            raise ValueError('whole-model replay requires a deterministic model without sampled gates')
        self.model, self.max_shapes = model, max_shapes
        self.graphs = {}; self.calls = self.hits = 0; self.recent = deque(maxlen=32)
    def __call__(self, tokens, group_size=1):
        if not self.model.training or not torch.is_grad_enabled():
            return self.model(tokens, 1)
        self.calls += 1
        key = (tokens.device, tokens.dtype, tokens.shape, tokens.stride())
        eligible = (tokens.is_cuda and torch.is_autocast_enabled('cuda')
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        seen = key in self.recent; self.recent.append(key)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes:
            resources = attention_resources([self.model], tokens.size(1), tokens.device)
            region = LossRegion(self.model)
            self.graphs[key] = (capture_region(region, (tokens,)), resources, region)
        if eligible and key in self.graphs:
            self.hits += 1
            replay, _, region = self.graphs[key]
            loss = replay(tokens); byte_loss = region.byte_loss
        else:
            result = self.model(tokens, 1); loss, byte_loss = result['loss'], result['byte_loss'].detach()
        return dict(loss=loss, byte_loss=byte_loss, coarse_loss=None, route_loss=loss.detach().new_zeros(()),
                    actions=(), probabilities=(), eligible=())
    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs))
    def clear(self):
        torch.cuda.synchronize(); self.graphs.clear(); self.recent.clear(); gc.collect()


class SelectedRegion(torch.nn.Module):
    """Keep only costs on the captured autograd surface; logits are diagnostics."""
    def __init__(self, model, slots, ablate, identity_rows):
        super().__init__(); self.model, self.slots = model, slots
        self.ablate, self.identity_rows = ablate, identity_rows
    def forward(self, tokens, fine, rows, masks, *prepared):
        scores, costs = self.model._packed_route_objective(tokens, fine, rows, masks,
            lambda i, x: self.model.stages[i](x), self.ablate, slots=self.slots,
            prepared=prepared or None, identity_rows=self.identity_rows)
        self.scores = scores.detach()
        return costs


class SelectedGraphs:
    """Bounded downstream cost forward/backward; detached training logits.

    The bucket policy replaces at completed-step boundaries; compatible
    larger capacities replay, other shapes use the compiled fallback. Coverage
    retirement remains a separate experimental opt-in.

    Only costs participate in autograd. Excluding diagnostic logits avoids a
    full logits-sized zero gradient and replay copy on every joint-loss step.
    Ordinary model/probe paths retain their complete differentiable outputs.
    """
    def __init__(self, model, max_shapes, coarse_bucket_size, *, compatible=True, scheduling=False, bucket_policy=False):
        self.input_sources=None
        self.compatible = compatible
        from execution.replay_policy import BucketDemand
        self.demand = BucketDemand() if bucket_policy else None
        self.bucket_evictions = 0
        from experiments.training_graph_lifetime import BoundaryEviction
        self.boundary_eviction=BoundaryEviction() if bucket_policy else None
        self.captures = 0
        self.capture_ms = 0.
        from experiments.replay_capacity import SavingsScheduler, TrainingRetirement
        self.retirement=TrainingRetirement() if scheduling else None
        self.scheduler = SavingsScheduler(lambda k:(k[0],k[2:],k[1]==0),lambda k:(k[1],),
            lambda k:k[0][0][2][0]*(k[0][0][2][1]+k[1])) if scheduling else None
        self.compatible_hits = 0
        self.model, self.max_shapes = model, max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.graphs = {}; self.recent = deque(maxlen=32); self.calls = self.hits = 0
    def step_boundary(self):
        if self.boundary_eviction:
            self.boundary_eviction.finish(self.graphs,self.demand,self.max_shapes)
            self.bucket_evictions=self.boundary_eviction.evictions
        if self.retirement:self.retirement.step_boundary(self.graphs)

    def __call__(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, identity_rows=False):
        self.calls += 1
        slots = self.model.coarse_slots(emission_count, tokens.size(1), self.coarse_bucket_size)
        # A zero-slot region never uses pooling. Omitting prepared inputs keeps
        # its custom autograd node disconnected, rather than scheduling the
        # preparation graph with materialized zero output gradients (which
        # would turn eager grad=None projection parameters into AdamW updates).
        inputs = (tokens, fine, rows, masks, *((prepared or ()) if slots else ()))
        borrowed=self.input_sources.borrowed(inputs) if self.input_sources is not None else {}
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in inputs), slots, ablate, identity_rows,
               tuple((i,inputs[i].data_ptr()) for i in borrowed))
        request_key=key
        if self.scheduler:self.scheduler.observe(key)
        seen = self.demand.observe(key) if self.demand else self.recent.count(key) >= 3
        self.recent.append(key)
        eligible = (self.model.training and torch.is_grad_enabled() and fine.is_cuda
                    and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        if eligible and self.compatible and key not in self.graphs:
            from execution.replay_policy import smallest_compatible
            def signature(k):return (k[0],k[2:],k[1] == 0)
            larger=smallest_compatible(self.graphs,signature(key),(slots,),
                                      signature,lambda k:(k[1],),lambda k:k[1])
            if (larger is not None and self.scheduler and len(self.graphs)<self.max_shapes
                    and self.scheduler.clock%32==0 and self.scheduler.requests.count(key)>=32
                    and self.scheduler.plan(key,self.graphs,{k:1 for k in self.graphs}) is not None):
                larger=None
            if larger is not None and not (self.demand and seen and len(self.graphs)<self.max_shapes):
                key=larger
                self.compatible_hits += 1
        # Forward records replacement demand; ownership-aware reclamation is
        # deferred until the caller explicitly completes the optimizer step.
        if eligible and seen and self.demand and self.max_shapes>0 and len(self.graphs)>=self.max_shapes and request_key not in self.graphs:
            self.boundary_eviction.propose(request_key)
        if eligible and seen and self.scheduler and len(self.graphs)>=self.max_shapes and request_key not in self.graphs:
            self.retirement.propose(request_key,self.graphs,self.scheduler)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes:
            if self.demand:self.demand.captured()
            capture_started=time.perf_counter()
            # Packed predictor rounds its internal coarse sequence to 128.
            # Retain the buffers actually read by the graph, including sub-128 fixtures.
            padded = self.model.coarse_slots(slots, tokens.size(1), 128)
            resources = attention_resources([self.model.stages[1]], padded, fine.device) if slots else []
            if self.model.post is not None:
                resources += attention_resources([self.model.post], tokens.size(1), fine.device)
            region = SelectedRegion(self.model, slots, ablate, identity_rows)
            self.graphs[key] = (capture_region(region, inputs,borrowed), resources, region)
            elapsed_capture_ms = (time.perf_counter()-capture_started)*1000
            self.capture_ms += elapsed_capture_ms
            self.captures += 1
            if self.scheduler:self.scheduler.captured(elapsed_capture_ms)
        if eligible and key in self.graphs:
            self.hits += 1
            if self.demand:self.demand.accessed(key)
            replay, _, region = self.graphs[key]
            begin=self.scheduler.start() if self.scheduler else None
            costs = replay(*inputs)
            if self.scheduler:self.scheduler.finish(begin,key,True)
            return region.scores, costs
        # Ordinary coarse calls avoid retaining overlapping stage and region pools.
        begin=self.scheduler.start() if self.scheduler else None
        scores, costs = self.model._packed_route_objective(tokens, fine, rows, masks,
            lambda i, x: self.model.stages[i](x), ablate, slots=slots,
            prepared=prepared, identity_rows=identity_rows)
        if self.scheduler:self.scheduler.finish(begin,request_key,False)
        return scores.detach(), costs
