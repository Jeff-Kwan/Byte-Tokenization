"""Three-scale attention with route-dependent middle policies and nested fusion."""
import torch
from torch import nn
from model.attention_hierarchy import AttentionHierarchy, LocalAttentionBlock
from model.emission import make_emission_gate
from model.scale_integration import make_scale_integration


class MultiscaleAttentionHierarchy(AttentionHierarchy):
    def __init__(self, depths, dim=64, heads=2, window=128, mlp_ratio=4, *, post_depths=(1, 1), **kwargs):
        if len(depths) != 3 or len(post_depths) != 2 or any(type(n) is not int or n < 1 for n in (*depths, *post_depths)):
            raise ValueError('three positive encoder depths and two positive decoder depths required')
        if kwargs.get('rl_objective', 'reinforce') == 'action-value':
            raise ValueError('action-value requires shared fine states; multiscale middle states differ across routes')
        if kwargs.get('route_flip_probability') is not None:
            raise ValueError('correlated flip sampling currently supports only a shared two-scale gate')
        kwargs.pop('post_depth', None)
        super().__init__(depths[:2], dim, heads, window, mlp_ratio, post_depth=post_depths[0], **kwargs)
        self.stages.append(nn.Sequential(*(LocalAttentionBlock(dim, heads, window, mlp_ratio) for _ in range(depths[2]))))
        self.gates.append(make_emission_gate(dim, kwargs.get('emission_gate', 'mlp'), kwargs.get('init_emit_prob', .5), weight_limit=kwargs.get('gate_weight_limit', 4.)))
        factory=kwargs.get('pooling_factory')
        self.pooling.append(factory(dim) if factory else type(self.pooling[0])(dim))
        self.pool_norms.append(nn.RMSNorm(dim, eps=1e-5))
        self.middle_merge=make_scale_integration(dim, kwargs.get('scale_integration', 'film'))
        self.middle_post=nn.Sequential(*(LocalAttentionBlock(dim, heads, window, mlp_ratio) for _ in range(post_depths[1])), nn.RMSNorm(dim, eps=1e-5))

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, stage_backbone=None, threshold="auto", deduplicate=None):
        threshold=self._inference_threshold(threshold)
        tokens=tokens.long(); b,l=tokens.shape; g=group_size
        actions=(None,None) if actions is None else actions
        if len(actions)!=2:raise ValueError('two raw-byte action masks required')
        run=(lambda i,x:self.stages[i](x)) if stage_backbone is None else stage_backbone
        fine=run(0,self.embedding(tokens))[:,None]
        available=torch.ones(b,g,l,dtype=torch.bool,device=tokens.device)
        endpoints=torch.arange(l,device=tokens.device).expand_as(available)
        p0,packed,ends,valid=self._emit_intervals(0,fine,actions[0],available,endpoints,available,threshold=threshold)
        n=0 if packed is None else packed[1].size(2)
        middle=fine.new_empty(b,g,0,fine.size(-1)) if not n else run(1,packed[0])[:,:n].unflatten(0,(b,g))
        # This graph must remain differentiable for every route: the second gate
        # trains the middle encoder as well as its own head through REINFORCE.
        p1,_,_,_=self._emit_intervals(1,middle,actions[1],p0[1],ends,valid,threshold=threshold,pool=False)
        masks1=p1[1].gather(2,ends) & valid
        flat_middle=middle.flatten(0,1)[:,None]
        flat_fine=fine.expand(b,g,l,fine.size(-1)).flatten(0,1)[:,None]
        flat_tokens=tokens[:,None].expand(b,g,l).flatten(0,1)
        def decode(indices):
            h=flat_middle.index_select(0,indices)
            m=masks1.flatten(0,1).index_select(0,indices)[:,None]
            ep=ends.flatten(0,1).index_select(0,indices)[:,None]
            raw=p0[1].flatten(0,1).index_select(0,indices)[:,None]
            pol=(p1[0].flatten(0,1).index_select(0,indices)[:,None],p1[1].flatten(0,1).index_select(0,indices)[:,None],raw)
            _,pack,_,_=self._pack_intervals(1,h,m,ep,raw,pol)
            k=0 if pack is None else pack[1].size(2)
            coarse=h.new_empty(len(indices),1,0,h.size(-1)) if not k else run(2,pack[0])[:,:k,None,:].transpose(1,2)
            fused=self.middle_merge(h,coarse,m,ablate_coarse)
            if n:fused=self.middle_post(fused[:,0])[:,None]
            fused=self.merge(flat_fine.index_select(0,indices),fused,raw,ablate_coarse)
            fused=self._decode_post(fused[:,0],run)[:,None]
            return self._byte_objective([fused],flat_tokens.index_select(0,indices))
        split=self.single_route_ntp and self.training and torch.is_grad_enabled()
        all_indices=torch.arange(b*g,device=tokens.device)
        if not split:
            scores,costs=decode(all_indices)
            return self._result([],tokens,[p0,p1],byte_objective=(scores.unflatten(0,(b,g)).squeeze(2),costs[:,0].unflatten(0,(b,g))))
        chosen=torch.arange(b,device=tokens.device)*g
        scores,selected=decode(chosen)
        with torch.no_grad():
            dedup=self.deduplicate_routes if deduplicate is None else deduplicate
            from model.route_dedup import first_occurrences
            first=first_occurrences(torch.cat((p0[1],p1[1]),-1)) if dedup else torch.arange(g,device=tokens.device).expand(b,g)
            slots=torch.arange(g,device=tokens.device).expand(b,g)
            remaining=((first==slots)&(slots>0)).flatten().nonzero().flatten()
            table=selected.new_empty(b*g,l);table[chosen]=selected[:,0]
            if remaining.numel():table[remaining]=decode(remaining)[1][:,0]
            costs=table.index_select(0,(first+chosen[:,None]).flatten()).unflatten(0,(b,g))
        result=self._result([],tokens,[p0,p1],byte_objective=(scores,costs),byte_loss=selected.mean())
        result['ntp_loss']=selected.mean();result['unique_routes']=b+remaining.numel()
        return result
