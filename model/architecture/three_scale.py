"""Three-scale composition: shared bytes, all-route middle policy, selected top NTP."""
import math

import torch
from torch import nn

from model.architecture.attention_hierarchy import AttentionHierarchy, LocalAttentionBlock
from model.architecture.emission import make_emission_gate
from model.architecture.scale_integration import make_scale_integration
from model.objective.routed import interval_offsets


class ThreeScaleHierarchy(AttentionHierarchy):
    """Exactly three scales; existing two-scale modules and equations are reused.

    Scale lists run byte→middle→top. Decoder lists name receiving scales
    (byte, middle). Upper decision timestamps are raw-byte indices.
    """
    def __init__(self, depths=(1,1,2), dim=64, heads=2, window=128, mlp_ratio=4, *,
                 scale_widths=None, scale_mixers=None, decoder_depths=None,
                 routing_decays=None, lambda_emit_levels=None,
                 lambda_gate_softplus_levels=None, lambda_gate_confidence_levels=None,
                 emission_ceilings=None, latent_ntp_weights=None,
                 latent_ntp_bottlenecks=None, **kwargs):
        if len(depths)!=3 or any(type(n) is not int or n<1 for n in depths):
            raise ValueError('three positive scale depths required')
        if type(heads) is not int or heads < 1:
            raise ValueError('positive attention head count required')
        widths=tuple((dim,kwargs.get('coarse_dim') or dim,kwargs.get('coarse_dim') or dim) if scale_widths is None else scale_widths)
        mixers=tuple(('swa',kwargs.get('coarse_mixer','swa'),kwargs.get('coarse_mixer','swa')) if scale_mixers is None else scale_mixers)
        decoders=tuple((kwargs.get('post_depth',0),0) if decoder_depths is None else decoder_depths)
        if len(widths)!=3 or widths[0]!=dim or any(type(w) is not int or w<1 or w%heads for w in widths):
            raise ValueError('three widths divisible by heads, starting at dim, required')
        if len(mixers)!=3 or mixers[0]!='swa' or any(m not in ('swa','global-rope') for m in mixers):
            raise ValueError('byte SWA and two SWA/global-rope mixers required')
        if len(decoders)!=2 or any(type(n) is not int or n<0 for n in decoders):
            raise ValueError('decoder depths are nonnegative [byte,middle]')
        def pair(value,default):
            result=tuple((default,default) if value is None else value)
            if len(result)!=2:raise ValueError('one value per emission level required')
            return result
        self.routing_decays=pair(routing_decays,kwargs.get('routing_decay',.95))
        self.lambda_emit_levels=pair(lambda_emit_levels,kwargs.get('lambda_emit',0.))
        self.lambda_gate_softplus_levels=pair(lambda_gate_softplus_levels,kwargs.get('lambda_gate_softplus',0.))
        self.lambda_gate_confidence_levels=pair(lambda_gate_confidence_levels,kwargs.get('lambda_gate_confidence',0.))
        self.emission_ceilings=pair(emission_ceilings,kwargs.get('emission_ceiling'))
        kind=kwargs.get('latent_ntp','none')
        if kind not in ('none','low_rank'):
            raise ValueError('latent NTP must be none or low_rank')
        enabled=kind!='none'
        self.latent_ntp_weights=tuple((0.,kwargs.get('lambda_latent_ntp',.1) if enabled else 0.)
            if latent_ntp_weights is None else latent_ntp_weights)
        ranks=pair(latent_ntp_bottlenecks,kwargs.get('latent_ntp_bottleneck'))
        if any(not math.isfinite(g) or not 0<=g<=1 for g in self.routing_decays):
            raise ValueError('per-byte routing discounts must be in [0,1]')
        for weights in (self.lambda_emit_levels,self.lambda_gate_softplus_levels,
                        self.lambda_gate_confidence_levels,self.latent_ntp_weights):
            if len(weights)!=2 or any(not math.isfinite(w) or w<0 for w in weights):
                raise ValueError('two finite nonnegative weights required per emission level')
        if any(x is not None and (not math.isfinite(x) or not 0<x<=1) for x in self.emission_ceilings):
            raise ValueError('per-level emission ceilings must be in (0,1] or None')
        if not enabled and (latent_ntp_weights is not None or latent_ntp_bottlenecks is not None):
            raise ValueError('per-level latent settings require low_rank latent NTP')
        if latent_ntp_bottlenecks is not None and kwargs.get('latent_ntp_bottleneck') is not None:
            raise ValueError('choose scalar or per-level latent bottlenecks')
        if enabled:
            for width,rank in zip(widths[1:],ranks):
                rank=width//2 if rank is None else rank
                if type(rank) is not int or not 0<rank<width:
                    raise ValueError('latent bottleneck must be a positive integer smaller than its scale width')
        # Preserve the byte encoder/gate, pooling preparation and result replay API.
        kwargs.update(coarse_dim=widths[1],coarse_mixer=mixers[1],post_depth=decoders[0],
            routing_decay=self.routing_decays[0],lambda_emit=self.lambda_emit_levels[0],
            lambda_gate_softplus=self.lambda_gate_softplus_levels[0],
            lambda_gate_confidence=self.lambda_gate_confidence_levels[0],
            emission_ceiling=self.emission_ceilings[0],latent_ntp='none')
        super().__init__(depths[:2],dim,heads,window,mlp_ratio,**kwargs)
        self.scale_widths=widths;self.decoder_depths=decoders
        self.stages.append(nn.Sequential(*(LocalAttentionBlock(widths[2],heads,window,mlp_ratio,mixer=mixers[2]) for _ in range(depths[2]))))
        self.gates.append(make_emission_gate(widths[1],kwargs.get('init_emit_prob',.5)))
        pool=kwargs.get('pooling_factory',type(self.pooling[0]));pool_heads={'heads':heads} if getattr(pool,'requires_heads',False) else {}
        self.pooling.append(pool(widths[1],out_dim=widths[2],**pool_heads))
        self.pool_norms.append(nn.RMSNorm(widths[2],eps=1e-5))
        self.middle_merge=make_scale_integration(widths[1],kwargs.get('scale_integration') or 'film',widths[2],heads=heads)
        self.middle_post=nn.Sequential(*(LocalAttentionBlock(widths[1],heads,window,mlp_ratio) for _ in range(decoders[1])))
        from model.objective.latent_ntp import LatentNTP
        self.latent_predictors=nn.ModuleDict({str(level):LatentNTP(widths[level+1],ranks[level])
            for level in range(2) if self.latent_ntp_weights[level]})

    def middle_policy(self, fine, prepared, masks, rows, capacity):
        """All G lower trajectories stay differentiable through the upper gate."""
        n=capacity.shape[0]
        if n:
            grouped=masks.reshape(fine.size(0),-1,masks.size(-1))
            ends=interval_offsets(grouped,n)
            pooled=self.pool_norms[0](self.pooling[0].forward_prepared(prepared,ends)).reshape(rows.numel(),1,n,self.scale_widths[1])
            valid=torch.arange(n,device=masks.device)[None]<masks.sum(-1)[:,None]
            middle=self.stages[1](pooled[:,0]).masked_fill(~valid[...,None],0)[:,None]
            logits=self.gates[1](middle).squeeze(-1).float()
        else:
            pooled=fine.new_empty(rows.numel(),1,0,self.scale_widths[1])
            middle=pooled;logits=fine.new_empty(rows.numel(),1,0,dtype=torch.float32)
        return middle,pooled,logits

    def downstream(self, tokens, fine, rows, lower_masks, middle, middle_pooled,
                   upper_masks, prepared, capacity, ablate, fine_prepared,
                   identity_rows, latent_middle, latent_top):
        """One authoritative top→middle→byte computation for every execution path."""
        n=capacity.shape[0];s=middle.size(2)
        stats0=stats1=None
        if n:
            ends=interval_offsets(upper_masks[:,None],n)
            pooled=self.pool_norms[1](self.pooling[1].forward_prepared(prepared,ends))
            top=self.stages[2](pooled[:,0])[:,None]
            if latent_top:
                stats1=self.latent_predictors['1'](top[:,0],pooled[:,0],upper_masks.sum(-1))
        else:
            top=middle.new_empty(middle.size(0),1,0,self.scale_widths[2])
        if s:
            decoded=self.middle_merge(middle,top,upper_masks[:,None],ablate)
            if len(self.middle_post):decoded=self.middle_post(decoded[:,0])[:,None]
            valid=torch.arange(s,device=middle.device)[None]<lower_masks.sum(-1)[:,None]
            decoded=decoded.masked_fill(~valid[:,None,:,None],0)
            if latent_middle:
                stats0=self.latent_predictors['0'](decoded[:,0],middle_pooled[:,0],lower_masks.sum(-1))
        else:decoded=middle
        selected_fine=fine if identity_rows else fine.index_select(0,rows)
        if fine_prepared is None:
            fused=self.merge(selected_fine,decoded,lower_masks[:,None],ablate)
        else:
            shared=fine_prepared if identity_rows else fine_prepared.index_select(0,rows)
            fused=self.merge.forward_prepared(shared,decoded,lower_masks[:,None],ablate)
        if self.post is not None:fused=self.post(fused[:,0])[:,None]
        scores,costs=self._byte_objective(fused,tokens if identity_rows else tokens.index_select(0,rows))
        return scores,costs,stats0,stats1

    def upper_objective(self,costs,logits,actions,eligible,byte_times):
        from model.objective.routed import Policy,mapped_routing_loss,regularization_loss
        policy=Policy(logits,actions,eligible,byte_times)
        route=mapped_routing_loss(costs,policy,routing_decay=self.routing_decays[1])
        penalty=regularization_loss(policy,lambda_emit=self.lambda_emit_levels[1],
            lambda_softplus=self.lambda_gate_softplus_levels[1],softplus_power=self.gate_softplus_power,
            lambda_confidence=self.lambda_gate_confidence_levels[1],confidence_bound=self.gate_confidence_bound)
        return route,penalty

    def forward(self,tokens,group_size=2,*,actions=None,ablate_coarse=False,
                stage_backbone=None,threshold='auto',valid_lengths=None):
        from model.runtime.routed_execution import three_scale_forward
        return three_scale_forward(self,tokens,group_size,actions,stage_backbone,
                                   ablate_coarse,self._inference_threshold(threshold),valid_lengths)
