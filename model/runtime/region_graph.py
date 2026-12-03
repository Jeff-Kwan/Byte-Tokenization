"""Bounded replay; adaptive training retirement requires a completed-step boundary."""
import gc
import torch
from model.runtime.routed_execution import record_capacity
from cuda_runtime.cache import ReplayCache
from cuda_runtime.staging import OutputRegistry,binding_key
from model.runtime.residency_adapter import training_resources
from cuda_runtime.regions import TrainingEntry


def attention_owners(module):
    return [m.prepared_resources() for m in module.modules()
            if callable(getattr(m,'prepared_resources',None))]


def capture_region(module, inputs, borrowed=None):
    from cuda_runtime.capture import capture_autograd
    owned=capture_autograd(module,inputs,borrowed)
    # Warmup/capture may prepare or replace masks and RoPE tables.
    owned.resources=tuple(attention_owners(module))
    return owned


class EncoderGateRegion(torch.nn.Module):
    """The shared byte encoder and its gate; sampling stays outside capture."""
    def __init__(self, model):
        super().__init__()
        object.__setattr__(self,'model',model)
        self.encoder=model.stages[0];self.gate=model.gates[0]
        self.embedding=model.embedding
    def forward(self, tokens):
        return self.model.encode_policy_level(0,tokens)


class PreparationRegion(torch.nn.Module):
    """Separate autograd node so unused pooling projections retain grad=None."""
    def __init__(self, pool):
        super().__init__(); self.pool = pool
    def forward(self, fine):
        return self.pool.prepare(fine)


class UpstreamGraphs:
    """Shared encoder/gate and a SEPARATE pooling-preparation autograd node.

    Pooling must stay separate: on all-off routes its unused projections have
    grad=None, not zero gradients, preserving AdamW participation.
    """
    def __init__(self, model, max_shapes=1):
        self.model, self.max_shapes = model, max_shapes
        self.encoder_region=EncoderGateRegion(model)
        self.preparation_region=PreparationRegion(model.pooling[0])
        self.cache=ReplayCache(max_shapes,admission_hits=2,resources=training_resources)
        self.preparation_cache=ReplayCache(max_shapes,admission_hits=2,resources=training_resources)
        self.graphs=self.cache.entries;self.preparation_graphs=self.preparation_cache.entries
        self.demand=self.cache.demand;self.preparation_demand=self.preparation_cache.demand
        self.retirement=self.cache.retirement;self.preparation_retirement=self.preparation_cache.retirement
        self.sources=OutputRegistry()

    def borrowed(self,inputs):
        return self.sources.borrow(inputs)

    def _eligible(self,value):
        return (self.model.training and torch.is_grad_enabled() and value.is_cuda
                and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda')==torch.bfloat16)

    def __call__(self,tokens):
        self.sources.clear()
        inputs=(tokens,)
        key=tuple((x.device,x.dtype,x.shape,x.stride(),x.requires_grad) for x in inputs)
        self.cache.describe(key,tuple(tokens.shape),semantic=(False,tuple(x.requires_grad for x in inputs)))
        seen=self.cache.observe(key);eligible=self._eligible(tokens) and self.cache.replay_allowed
        self.cache.resolve(key,seen,enabled=eligible)
        if eligible and key not in self.graphs and seen and len(self.graphs)<self.max_shapes and self.cache.allow_capture(key):
            began=self.cache.captured()
            resources=attention_resources([self.model.stages[0]],tokens.size(1),tokens.device)
            self.graphs[key]=TrainingEntry(capture_region(self.encoder_region,inputs),tuple(resources),self.encoder_region)
            self.cache.capture_finished(began)
        if eligible and key in self.graphs:
            self.cache.accessed(key)
            entry=self.graphs[key];fine,logits=entry.owner(*inputs)
            self.sources.publish(fine,entry.owner,'hidden')
        else:
            fine,logits=self.encoder_region(tokens)
        return fine,logits,None

    def prepare(self,fine):
        borrowed=self.borrowed((fine,))
        key=(fine.device,fine.dtype,fine.shape,fine.stride(),fine.requires_grad,binding_key(borrowed) if borrowed else None)
        self.preparation_cache.describe(key,(fine.size(0),fine.size(-2)),semantic=(bool(borrowed),fine.requires_grad))
        seen=self.preparation_cache.observe(key);eligible=self._eligible(fine) and self.preparation_cache.replay_allowed
        self.preparation_cache.resolve(key,seen,enabled=eligible)
        if eligible and key not in self.preparation_graphs and seen and len(self.preparation_graphs)<self.max_shapes and self.preparation_cache.allow_capture(key):
            began=self.preparation_cache.captured()
            self.preparation_graphs[key]=TrainingEntry(capture_region(self.preparation_region,(fine,),borrowed),module=self.preparation_region)
            self.preparation_cache.capture_finished(began)
        if eligible and key in self.preparation_graphs:
            self.preparation_cache.accessed(key);entry=self.preparation_graphs[key]
            result=entry.owner(fine)
            for i,x in enumerate(result):self.sources.publish(x,entry.owner,i)
            return result
        return self.preparation_region(fine)

    def step_boundary(self):
        self.cache.finish();self.preparation_cache.finish()
        self.sources.retain(self.resident_owners())

    def resident_owners(self):
        return {entry.owner for entry in (*self.graphs.values(),*self.preparation_graphs.values())}

    def stats(self):
        return dict(**self.cache.stats(),capacities=[self.cache.allocations[k].capacity for k in self.graphs],
            preparation_calls=self.preparation_cache.requests,preparation_hits=self.preparation_cache.hits,
            preparation_shapes=len(self.preparation_graphs),preparation_evictions=self.preparation_cache.evictions)

    def clear(self):
        if self.graphs or self.preparation_graphs:torch.cuda.synchronize()
        self.cache.reset();self.preparation_cache.reset();self.sources.clear()
        gc.collect()


class ResultRegion(torch.nn.Module):
    """Only the joint loss is an autograd output; diagnostics use side buffers."""
    def __init__(self, model, sharing, skip_routing, use_active=True):
        super().__init__()
        # Only configuration and parameter-free model methods are used here.
        # Avoid passing every backbone parameter as an unused capture input.
        object.__setattr__(self, 'model', model)
        self.sharing, self.skip_routing = sharing, skip_routing
        self.use_active=use_active

    def forward(self, selected_costs, costs, prediction_active, *values):
        policies = [tuple(values[i:i+3]) for i in range(0, len(values), 3)]
        policies = [(logits.expand_as(actions) if flags[0] else logits, actions,
                     eligible.expand_as(actions) if flags[1] else eligible)
                    for (logits, actions, eligible), flags in zip(policies, self.sharing)]
        ntp_loss = selected_costs.mean()
        loss,route_loss,byte_loss=self.model._loss_terms(costs.detach(),policies,ntp_loss,
            skip_routing=self.skip_routing,prediction_active=prediction_active if self.use_active else None)
        probabilities=tuple(self.model.policy_probability(z.detach())*eligible for z,_,eligible in policies)
        self.diagnostics=tuple(value.detach() for value in (byte_loss,route_loss,ntp_loss,*probabilities))
        return loss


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
        self.graphs = {}
        self.cache=ReplayCache(max_shapes,entries=self.graphs,resources=training_resources)
        self.demand=self.cache.demand;self.retirement=self.cache.retirement

    def __call__(self, scores, selected_costs, costs, policies, skip_routing,*,prediction_active=None):
        compact, sharing = [], []
        for logits, actions, eligible in policies:
            flags = (logits.stride(1) == 0, eligible.stride(1) == 0)
            sharing.append(flags)
            compact.extend((logits[:, :1] if flags[0] else logits, actions,
                            eligible[:, :1] if flags[1] else eligible))
        # G1 has no policy loss: absent activity must keep gate grad=None.
        # For grouped training every ceiling state uses the same mask signature.
        use_active=costs.size(1)>1 or prediction_active is not None
        if prediction_active is None:
            prediction_active=torch.ones(costs.size(0),dtype=torch.bool,device=costs.device)
        inputs = (selected_costs, costs.detach(),prediction_active, *compact)
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in inputs),
               tuple(sharing), skip_routing,use_active)
        self.cache.describe(key,tuple(costs.shape),semantic=(tuple(sharing),skip_routing,use_active,tuple(x.requires_grad for x in inputs)))
        seen=self.cache.observe(key)
        eligible = (self.model.training and torch.is_grad_enabled() and selected_costs.is_cuda
                    and torch.is_autocast_enabled('cuda')
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16 and self.cache.replay_allowed)
        self.cache.resolve(key,seen,enabled=eligible)
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
            began=self.cache.captured()
            region = ResultRegion(self.model, tuple(sharing), skip_routing,use_active)
            self.graphs[key] = TrainingEntry(capture_region(region, inputs), module=region)
            self.cache.capture_finished(began)
        if eligible and key in self.graphs:
            self.cache.accessed(key)
            entry = self.graphs[key]
            replay, region = entry.owner, entry.module
            loss = replay(*inputs)
        else:
            region = ResultRegion(self.model, tuple(sharing), skip_routing,use_active)
            loss = region(*inputs)
        byte_loss, route_loss, ntp_loss, *probabilities = region.diagnostics
        return dict(loss=loss, byte_loss=byte_loss,  route_loss=route_loss,
                    ntp_loss=ntp_loss, byte_costs=costs.detach(), logits=scores.detach(),
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(probabilities), eligible=tuple(mask for _, _, mask in policies))

    def step_boundary(self):
        self.cache.finish()

    def stats(self):
        return self.cache.stats()

    def clear(self):
        if self.graphs:torch.cuda.synchronize()
        self.cache.reset()
        gc.collect()


def attention_resources(modules,length,device):
    resources=[]
    for owner in modules:
        for module in owner.modules():
            if callable(getattr(module,'prepared_resources',None)):
                module.prepare(length,device)
                resources.append(module.prepared_resources())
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
        self.boundary_eviction=self.cache.retirement
        self.model, self.max_shapes = model, max_shapes
        self.coarse_bucket_size = coarse_bucket_size
        self.graphs = self.cache.entries
    @property
    def captures(self):return self.cache.captures

    def stats(self):
        return dict(**self.cache.stats(),capacities=[key[1] for key in self.graphs])

    def step_boundary(self):
        if self.boundary_eviction:
            self.cache.finish()

    def __call__(self, tokens, fine, rows, masks, ablate, prepared=None, *, emission_count, identity_rows=False):
        slots = self.model.coarse_slots(emission_count, tokens.size(1), self.coarse_bucket_size)
        # A zero-slot region never uses pooling. Omitting prepared inputs keeps
        # its custom autograd node disconnected, rather than scheduling the
        # preparation graph with materialized zero output gradients (which
        # would turn eager grad=None projection parameters into AdamW updates).
        inputs = (tokens, fine, rows, masks, *((prepared or ()) if slots else ()))
        borrowed=self.input_sources.borrowed(inputs) if self.input_sources is not None else {}
        key = (tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in inputs), slots, ablate, identity_rows,
               binding_key(borrowed))
        self.cache.describe(key,(rows.numel(),tokens.size(1),slots),semantic=(ablate,identity_rows,bool(borrowed),slots==0,tuple(x.requires_grad for x in inputs)))
        seen = self.cache.observe(key)
        eligible = (self.model.training and torch.is_grad_enabled() and fine.is_cuda
                    and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16 and self.cache.replay_allowed)
        def signature(k):return (k[0],k[2:],k[1] == 0)
        key=self.cache.resolve(key,seen,enabled=eligible,signature=signature,
            minimum=(slots,),capacity=lambda k:(k[1],),cost=lambda k:k[1])
        was_cached = key in self.graphs
        if eligible and key not in self.graphs and seen and len(self.graphs) < self.max_shapes and self.cache.allow_capture(key):
            capture_started=self.cache.captured()
            # Packed predictor rounds its internal coarse sequence to 128.
            # Retain the buffers actually read by the graph, including sub-128 fixtures.
            padded = self.model.coarse_slots(slots, tokens.size(1), 128)
            resources = attention_resources([self.model.stages[1]], padded, fine.device) if slots else []
            if self.model.post is not None:
                resources += attention_resources([self.model.post], tokens.size(1), fine.device)
            region = SelectedRegion(self.model, slots, ablate, identity_rows)
            self.graphs[key] = TrainingEntry(capture_region(region, inputs,borrowed), tuple(resources), region)
            self.cache.capture_finished(capture_started)
        if eligible and key in self.graphs:
            # Match reward-cache hits: first execution after capture is not a hit.
            self.cache.accessed(key,hit=was_cached)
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
