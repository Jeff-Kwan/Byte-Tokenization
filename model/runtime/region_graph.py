"""Bounded replay; adaptive training retirement requires a completed-step boundary."""
from collections import deque
import gc
import time
import torch
from experiments.tools.training_telemetry import record_capacity
from cuda_runtime.cache import ReplayCache
from cuda_runtime.staging import OutputRegistry,binding_key,retire_dependents
from model.runtime.residency_adapter import training_resources
from cuda_runtime.spec import Allocation,TensorSpec
from cuda_runtime.regions import TrainingEntry


def attention_owners(module):
    return [(m.block_mask,m.rope_cos,m.rope_sin) for m in module.modules()
            if hasattr(m,'block_mask') and hasattr(m,'rope_cos')]


def capture_region(module, inputs, borrowed=None):
    from cuda_runtime.capture import capture_autograd
    owned=capture_autograd(module,inputs,borrowed)
    # Warmup/capture may prepare or replace masks and RoPE tables.
    owned.resources=tuple(attention_owners(module))
    return owned


class EncoderGateRegion(torch.nn.Module):
    """One deterministic encoder/gate, including incoming pooling above bytes."""
    def __init__(self, model, level=0, slots=None):
        super().__init__()
        object.__setattr__(self,'model',model)
        self.level,self.slots=level,slots
        self.encoder=model.stages[level];self.gate=model.gates[level]
        if level==0:self.embedding=model.embedding
        else:
            self.pool=model.pooling[level-1];self.pool_norm=model.pool_norms[level-1]
    def forward(self, value, *inputs):
        if self.level==0:
            return self.model.encode_policy_level(0,value)
        else:
            rows,masks,*prepared=inputs
            return self.model.encode_policy_level(self.level,value,rows,masks,self.slots,prepared)


class PreparationRegion(torch.nn.Module):
    """Separate autograd node so unused pooling projections retain grad=None."""
    def __init__(self, pool):
        super().__init__(); self.pool = pool
    def forward(self, fine):
        prepared = self.pool.prepare(fine)
        return (prepared,) if isinstance(prepared, torch.Tensor) else tuple(prepared)


class UpstreamGraphs:
    """Reusable per-level encoder/gate and separate outgoing pool preparation.

    Pool preparation must remain a separate node: combining it with encoder
    outputs would create zero parameter gradients instead of None on all-off
    routes, changing AdamW behavior. The encoder/gate region is for the joint
    G>1 training objective, which keeps gate gradients connected even when RL
    advantages vanish. Sampling consumes the original RNG outside both graphs.
    Higher levels process unique prefixes with gradients before any NTP/reward
    split. Their input source manager pins predecessor buffers through replay.
    """
    def __init__(self, model, max_shapes=1, *, level=0):
        self.model, self.max_shapes = model, max_shapes
        self.level=level;self.input_sources=None
        self.encoder_region = EncoderGateRegion(model,level)
        self.preparation_region = PreparationRegion(model.pooling[level]) if hasattr(model.pooling[level], 'prepare') else None
        self.graphs = {}; self.preparation_graphs = {}
        self.recent = deque(maxlen=32); self.preparation_recent = deque(maxlen=32)
        self.calls = self.hits = self.preparation_calls = self.preparation_hits = 0
        self.cache=ReplayCache(max_shapes,admission_hits=2 if level==0 else 4,entries=self.graphs,resources=training_resources)
        self.preparation_cache=ReplayCache(max_shapes,admission_hits=2,entries=self.preparation_graphs,resources=training_resources)
        self.demand=self.cache.demand;self.preparation_demand=self.preparation_cache.demand
        self.retirement=self.cache.retirement;self.preparation_retirement=self.preparation_cache.retirement
        self.shared_replay_inputs=True
        self.sources=OutputRegistry()

    def borrowed(self,inputs):
        """Recognize persistent outputs from this step, never transient eager data."""
        if not self.shared_replay_inputs:return {}
        return self.sources.borrow(inputs)

    def _eligible(self, value):
        return (self.model.training and torch.is_grad_enabled() and value.is_cuda
                and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16)

    def __call__(self, tokens):
        if self.level:raise ValueError('higher levels require encode_routes and explicit capacity')
        return self._encode((tokens,),None)

    def encode_routes(self,hidden,rows,masks,slots,prepared=None):
        if not self.level or slots<=0:raise ValueError('nonempty intermediate policy level required')
        return self._encode((hidden,rows,masks,*(prepared or ())),slots)

    def reserve_inputs(self,hidden,logical,physical,slots,prepared=None):
        manager=self.cache.residency
        if manager is None or not manager.active:return
        length=hidden.size(-2);projected=(TensorSpec.contiguous(hidden.device,torch.long,(physical,)),
            TensorSpec.contiguous(hidden.device,torch.bool,(physical,length)))
        inputs=(hidden,*projected,*(prepared or ()))
        borrowed={}
        if self.input_sources is not None:
            source=self.input_sources.borrowed((hidden,*(prepared or ())))
            borrowed={i if i==0 else i+2:binding for i,binding in source.items()}
        key=(tuple((x.device,x.dtype,x.shape,x.stride(),x.requires_grad) for x in inputs),slots,binding_key(borrowed))
        semantic=(bool(borrowed),tuple(x.requires_grad for x in inputs))
        allocation=Allocation((physical,length,slots),semantic)
        serving=self.cache.serving_key(key,enabled=self._eligible(hidden) and self.cache.replay_allowed,
            signature=lambda k:(k[0],k[2]),minimum=(slots,),capacity=lambda k:(k[1],),cost=lambda k:k[1])
        staged=logical*(length+8)+(physical*(length+8) if physical!=logical else 0)
        manager.reserve(self.cache,allocation,staged,stage='route_input',serving=serving)

    def _encode(self,inputs,slots):
        self.sources.clear()
        self.calls += 1
        value=inputs[0]
        borrowed=self.input_sources.borrowed(inputs) if self.input_sources is not None else {}
        key = (tuple((x.device,x.dtype,x.shape,x.stride(),x.requires_grad) for x in inputs),
               slots,binding_key(borrowed))
        request=key
        self.cache.describe(key,(value.size(0),value.size(1)) if self.level==0 else (inputs[1].numel(),value.size(-2),slots),semantic=(bool(borrowed),tuple(x.requires_grad for x in inputs)))
        seen=self.cache.observe(key);self.recent.append(key)
        eligible = self._eligible(value) and self.cache.replay_allowed
        key=self.cache.resolve(request,seen,enabled=eligible,
            signature=(lambda k:(k[0],k[2])) if self.level else None,
            minimum=(slots,),capacity=lambda k:(k[1],),cost=lambda k:k[1])
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
            began=self.cache.captured()
            resources = attention_resources([self.model.stages[self.level]],
                value.size(1) if self.level==0 else slots,value.device)
            region=EncoderGateRegion(self.model,self.level,slots)
            self.graphs[key] = TrainingEntry(capture_region(region,inputs,borrowed), tuple(resources), region)
            self.cache.capture_finished(began)
        if eligible and key in self.graphs:
            self.hits += 1;self.cache.accessed(key); fine, logits = self.graphs[key].owner(*inputs)
            self.sources.publish(fine,self.graphs[key].owner,'hidden')
        else:
            fine, logits = EncoderGateRegion(self.model,self.level,slots)(*inputs)
        # The caller enqueues its metadata transfer before preparing pooling.
        return fine, logits, None

    def prepare(self, fine):
        if self.preparation_region is None:
            return None
        self.preparation_calls += 1
        borrowed=self.borrowed((fine,))
        key = (fine.device, fine.dtype, fine.shape, fine.stride(), fine.requires_grad,
               binding_key(borrowed) if borrowed else None)
        self.preparation_cache.describe(key,(fine.size(0),fine.size(-2)),semantic=(bool(borrowed),fine.requires_grad))
        seen=self.preparation_cache.observe(key);self.preparation_recent.append(key)
        eligible = self._eligible(fine) and self.preparation_cache.replay_allowed
        self.preparation_cache.resolve(key,seen,enabled=eligible)
        if eligible and key not in self.preparation_graphs and seen and len(self.preparation_graphs) < self.max_shapes and self.preparation_cache.allow_capture(key):
            began=self.preparation_cache.captured()
            self.preparation_graphs[key] = capture_region(self.preparation_region, (fine,),borrowed)
            self.preparation_cache.capture_finished(began)
        if eligible and key in self.preparation_graphs:
            self.preparation_hits += 1;self.preparation_cache.accessed(key)
            result=self.preparation_graphs[key](fine)
            for i,x in enumerate(result):self.sources.publish(x,self.preparation_graphs[key],i)
            return result
        return self.preparation_region(fine)

    def step_boundary(self):
        self.cache.finish()
        if self.input_sources is not None:
            self.retirement.evictions+=retire_dependents(self.graphs,
                self.input_sources.resident_owners(),self.demand,owner=lambda entry:self.cache.resources(entry).owner)
        self.preparation_cache.finish(owner=lambda entry:entry)
        resident={entry.owner for entry in self.graphs.values()}
        self.preparation_retirement.evictions+=retire_dependents(
            self.preparation_graphs,resident,self.preparation_demand,owner=lambda entry:entry)
        self.sources.retain(self.resident_owners())

    def resident_owners(self):
        return {entry.owner for entry in self.graphs.values()}|set(self.preparation_graphs.values())

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),
                    level=self.level,capacities=[k[1] for k in self.graphs],
                    preparation_calls=self.preparation_calls, preparation_hits=self.preparation_hits,
                    preparation_shapes=len(self.preparation_graphs),evictions=self.retirement.evictions,preparation_evictions=self.preparation_retirement.evictions)

    def clear(self):
        if self.graphs or self.preparation_graphs:torch.cuda.synchronize()
        self.cache.reset();self.preparation_cache.reset()
        self.recent.clear(); self.preparation_recent.clear()
        self.sources.clear()
        gc.collect()


class ResultRegion(torch.nn.Module):
    """Only the joint loss is an autograd output; diagnostics use side buffers."""
    def __init__(self, model, sharing, skip_routing,has_prediction_active=False):
        super().__init__()
        # Only configuration and parameter-free model methods are used here.
        # Avoid passing every backbone parameter as an unused capture input.
        object.__setattr__(self, 'model', model)
        self.sharing, self.skip_routing = sharing, skip_routing
        self.has_prediction_active=has_prediction_active

    def forward(self, selected_costs, costs, *values):
        prediction_active=None
        if self.has_prediction_active:
            prediction_active,*values=values
        policies = [tuple(values[i:i+3]) for i in range(0, len(values), 3)]
        policies = [(logits.expand_as(actions) if flags[0] else logits, actions,
                     eligible.expand_as(actions) if flags[1] else eligible)
                    for (logits, actions, eligible), flags in zip(policies, self.sharing)]
        ntp_loss = selected_costs.mean()
        result = self.model._result([], None, policies, byte_objective=(None, costs.detach()),
                                    byte_loss=ntp_loss, skip_routing=self.skip_routing,
                                    prediction_active=prediction_active)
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
        self.cache=ReplayCache(max_shapes,entries=self.graphs,resources=training_resources)
        self.demand=self.cache.demand;self.retirement=self.cache.retirement

    def __call__(self, scores, selected_costs, costs, policies, skip_routing,*,prediction_active=None):
        self.calls += 1
        compact, sharing = [], []
        for logits, actions, eligible in policies:
            flags = (logits.stride(1) == 0, eligible.stride(1) == 0)
            sharing.append(flags)
            compact.extend((logits[:, :1] if flags[0] else logits, actions,
                            eligible[:, :1] if flags[1] else eligible))
        has_active=prediction_active is not None
        inputs = (selected_costs, costs.detach(),*((prediction_active,) if has_active else ()), *compact)
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in inputs),
               tuple(sharing), skip_routing,has_active)
        self.cache.describe(key,tuple(costs.shape),semantic=(tuple(sharing),skip_routing,has_active,tuple(x.requires_grad for x in inputs)))
        seen=self.cache.observe(key);self.recent.append(key)
        eligible = (self.model.training and torch.is_grad_enabled() and selected_costs.is_cuda
                    and torch.is_autocast_enabled('cuda')
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16 and self.cache.replay_allowed)
        self.cache.resolve(key,seen,enabled=eligible)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
            began=self.cache.captured()
            region = ResultRegion(self.model, tuple(sharing), skip_routing,has_active)
            self.graphs[key] = TrainingEntry(capture_region(region, inputs), module=region)
            self.cache.capture_finished(began)
        if eligible and key in self.graphs:
            self.hits += 1;self.cache.accessed(key)
            entry = self.graphs[key]
            replay, region = entry.owner, entry.module
            loss = replay(*inputs)
        else:
            region = ResultRegion(self.model, tuple(sharing), skip_routing,has_active)
            loss = region(*inputs)
        byte_loss, route_loss, ntp_loss, *probabilities = region.diagnostics
        return dict(loss=loss, byte_loss=byte_loss,  route_loss=route_loss,
                    ntp_loss=ntp_loss, byte_costs=costs.detach(), logits=scores.detach(),
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(probabilities), eligible=tuple(mask for _, _, mask in policies))

    def step_boundary(self):
        self.cache.finish()

    def stats(self):
        return dict(calls=self.calls, hits=self.hits, shapes=len(self.graphs),evictions=self.retirement.evictions,eviction_waits=self.retirement.blocked)

    def clear(self):
        if self.graphs:torch.cuda.synchronize()
        self.cache.reset();self.recent.clear()
        gc.collect()


def attention_resources(modules, length, device):
    from model.architecture.local_attention import LocalAttention
    resources = []
    for owner in modules:
        for module in owner.modules():
            if isinstance(module, LocalAttention):
                module.prepare(length, device)
                resources.append((module.block_mask, module.rope_cos, module.rope_sin))
    return resources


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
    larger capacities replay, other shapes use the compiled fallback.

    Only costs participate in autograd. Excluding diagnostic logits avoids a
    full logits-sized zero gradient and replay copy on every joint-loss step.
    Ordinary model/probe paths retain their complete differentiable outputs.
    """
    def __init__(self, model, max_shapes, coarse_bucket_size):
        self.input_sources=None
        self.cache=ReplayCache(max_shapes,resources=training_resources)
        self.demand=self.cache.demand
        self.bucket_evictions = 0
        self.boundary_eviction=self.cache.retirement
        self.captures = 0
        self.capture_ms = 0.
        self.compatible_hits = 0
        self.model, self.max_shapes = model, max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.graphs = self.cache.entries; self.recent = deque(maxlen=32); self.calls = self.hits = 0
    def step_boundary(self):
        if self.boundary_eviction:
            self.cache.finish()
            self.bucket_evictions=self.boundary_eviction.evictions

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
               binding_key(borrowed))
        request_key=key
        self.cache.describe(key,(rows.numel(),tokens.size(1),slots),semantic=(ablate,identity_rows,bool(borrowed),slots==0,tuple(x.requires_grad for x in inputs)))
        seen = self.cache.observe(key)
        self.recent.append(key)
        eligible = (self.model.training and torch.is_grad_enabled() and fine.is_cuda
                    and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16 and self.cache.replay_allowed)
        def signature(k):return (k[0],k[2:],k[1] == 0)
        key=self.cache.resolve(key,seen,enabled=eligible,signature=signature,
            minimum=(slots,),capacity=lambda k:(k[1],),cost=lambda k:k[1])
        self.compatible_hits+=int(key!=request_key)
        was_cached = key in self.graphs
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
            if self.demand:self.cache.captured()
            capture_started=time.perf_counter()
            # Packed predictor rounds its internal coarse sequence to 128.
            # Retain the buffers actually read by the graph, including sub-128 fixtures.
            padded = self.model.coarse_slots(slots, tokens.size(1), 128)
            resources = attention_resources([self.model.stages[1]], padded, fine.device) if slots else []
            if self.model.post is not None:
                resources += attention_resources([self.model.post], tokens.size(1), fine.device)
            region = SelectedRegion(self.model, slots, ablate, identity_rows)
            self.graphs[key] = TrainingEntry(capture_region(region, inputs,borrowed), tuple(resources), region)
            elapsed_capture_ms = self.cache.capture_finished(capture_started)
            self.capture_ms += elapsed_capture_ms
            self.captures += 1
        if eligible and key in self.graphs:
            # Match reward-cache hits: first execution after capture is not a hit.
            self.hits += int(was_cached)
            if self.demand:self.cache.accessed(key)
            entry = self.graphs[key]
            replay, region = entry.owner, entry.module
            costs = replay(*inputs)
            record_capacity(self.model,'selected_level0',rows.numel(),self.model.coarse_slots(key[1],tokens.size(1),128))
            return region.scores, costs
        # Ordinary coarse calls avoid retaining overlapping stage and region pools.
        scores, costs = self.model._packed_route_objective(tokens, fine, rows, masks,
            lambda i, x: self.model.stages[i](x), ablate, slots=slots,
            prepared=prepared, identity_rows=identity_rows)
        record_capacity(self.model,'selected_level0',rows.numel(),self.model.coarse_slots(slots,tokens.size(1),128))
        return scores.detach(), costs
