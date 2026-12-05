"""Separate fixed encoder, pooling, policy/layout and joint-loss replay regions."""
from typing import NamedTuple
import gc
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.capture import TrainingEntry, ForwardEntry
from cuda_runtime.staging import OutputRegistry, binding_key
from model.runtime.compilation import attention_owners, attention_resources


def capture_region(module, inputs, borrowed=None, **capture_options):
    from cuda_runtime.capture import capture_autograd
    owned=capture_autograd(module,inputs,borrowed,**capture_options)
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
    def __init__(self, model):
        self.model = model
        self.encoder_region=EncoderGateRegion(model)
        self.preparation_region=PreparationRegion(model.pooling[0])
        self.cache=ReplayCache(admission_hits=2)
        self.preparation_cache=ReplayCache(admission_hits=2)
        self.graphs=self.cache.entries;self.preparation_graphs=self.preparation_cache.entries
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
        seen=self.cache.observe(key);eligible=self._eligible(tokens)
        if eligible and key not in self.graphs and seen:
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
        seen=self.preparation_cache.observe(key);eligible=self._eligible(fine)
        if eligible and key not in self.preparation_graphs and seen:
            began=self.preparation_cache.captured()
            self.preparation_graphs[key]=TrainingEntry(capture_region(self.preparation_region,(fine,),borrowed),module=self.preparation_region)
            self.preparation_cache.capture_finished(began)
        if eligible and key in self.preparation_graphs:
            self.preparation_cache.accessed(key);entry=self.preparation_graphs[key]
            result=entry.owner(fine)
            for i,x in enumerate(result):self.sources.publish(x,entry.owner,i)
            return result
        return self.preparation_region(fine)

    def resident_owners(self):
        return {entry.owner for entry in (*self.graphs.values(),*self.preparation_graphs.values())}

    def stats(self):
        return self.cache.stats()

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
    """Exact-signature joint-loss replay, including ceiling semantic variants.

    Selected-route byte costs keep their gradient. Only the joint ``loss`` is
    differentiable in this optimized training path; component losses, logits,
    full-group reward costs and probabilities are detached diagnostics. Side
    buffers exclude diagnostics from autograd's unused-output zero allocation
    and replay gradient copies. Use the ordinary model API for partial losses
    or logit-gradient probes. Finish backward before the next forward reuses
    graph buffers.
    """
    def __init__(self, model):
        self.model = model
        self.graphs = {}
        self.cache=ReplayCache(entries=self.graphs)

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
        seen=self.cache.observe(key)
        eligible = (self.model.training and torch.is_grad_enabled() and selected_costs.is_cuda
                    and torch.is_autocast_enabled('cuda')
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        if eligible and key is not None and key not in self.graphs and seen:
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

    def stats(self):
        return self.cache.stats()

    def clear(self):
        if self.graphs:torch.cuda.synchronize()
        self.cache.reset()
        gc.collect()


class PolicyLayoutResult(NamedTuple):
    policy: tuple
    first: torch.Tensor
    compact: torch.Tensor
    metadata: torch.Tensor
    execution_masks: torch.Tensor
    rejected: object


class PolicyLayoutGraphs:
    """Replay sampling transforms, ceiling and ONE execution-route layout.

    The original full-group random tensor is generated once per actual sampled
    call, outside warmup/capture. Captured work consumes no RNG. Returned policy
    logits remain connected to the caller's encoder, and eligibility keeps its
    original shared stride. One forward/backward must finish before the next
    call can reuse these output buffers. Exact variants live until explicit clear.
    """
    def __init__(self, model):
        self.model = model
        self.graphs = {}
        self.cache=ReplayCache(admission_hits=2,entries=self.graphs)

    def __call__(self, native_logits, available, known=None, threshold=None):
        from model.runtime.routing import route_layout
        from model.objective.routed import sample_emission_actions,ceiling_masks
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError('boundary masks must be boolean [batch, group, bytes]')
        enabled = self.model.training and torch.is_grad_enabled() and native_logits.is_cuda
        ceiling=(getattr(self.model,'emission_ceiling',None)
                 if self.model.training and torch.is_grad_enabled() else None)
        ceiling_mode=getattr(self.model,'emission_ceiling_mode','skip')
        mode = 'known' if known is not None else ('sampled' if threshold is None else 'threshold')
        # Use precisely the original rand_like shape/strides, dtype and RNG
        # consumption. Repeated capture warmups use this same tensor.
        with torch.no_grad():
            logits = native_logits.float().expand_as(available)
            source = (torch.rand_like(logits) if mode == 'sampled' else
                      known if mode == 'known' else native_logits.new_empty(0))
            inputs = (native_logits.detach(), available, source)
            key = (tuple((x.device, x.dtype, x.shape, x.stride()) for x in inputs),
                   mode, threshold,ceiling,ceiling_mode)

            def operation(native, valid, samples):
                expanded = native.float().expand_as(valid)
                if mode != 'known':
                    probability = (self.model.policy_probability(expanded) if hasattr(self.model,'policy_probability') else expanded.sigmoid())
                if mode == 'sampled':
                    masks = sample_emission_actions(probability, samples)
                elif mode == 'known':
                    masks = samples
                else:
                    masks = probability >= threshold
                masks = masks & valid
                execution_masks,rejected=ceiling_masks(masks,valid,ceiling,mode=ceiling_mode)
                first, compact, metadata = route_layout(execution_masks)
                return masks, first, compact, metadata,execution_masks,rejected

            seen=self.cache.observe(key)
            if enabled and key not in self.graphs and seen:
                began=self.cache.captured()
                static = tuple(x.clone() for x in inputs)
                self.graphs[key] = ForwardEntry.capture(operation, inputs, static=static)
                self.cache.capture_finished(began)
            if enabled and key in self.graphs:
                self.cache.accessed(key)
                outputs = self.graphs[key].replay(inputs)
                masks, first, compact, metadata,execution_masks,rejected = outputs
            else:
                masks, first, compact, metadata,execution_masks,rejected = operation(*inputs)
        policy = (native_logits.float().expand_as(available), masks, available)
        return PolicyLayoutResult(policy,first,compact,metadata,execution_masks,rejected)

    @property
    def hits(self):return self.cache.hits

    def stats(self):
        return self.cache.stats()

    def clear(self):
        if self.graphs:
            torch.cuda.synchronize()
        self.cache.reset()
