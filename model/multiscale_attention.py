"""Three-scale attention with route-dependent middle policies and nested fusion."""
import torch
from torch import nn
from model.attention_hierarchy import AttentionHierarchy, LocalAttentionBlock
from model.emission import make_emission_gate
from model.scale_integration import make_scale_integration


class MultiscaleAttentionHierarchy(AttentionHierarchy):
    emission_scale_count = 2

    def __init__(self, depths, dim=64, heads=2, window=128, mlp_ratio=4, *,
                 post_depths=(1, 1), scale_widths=None, **kwargs):
        if len(depths) != 3 or len(post_depths) != 2 or any(type(n) is not int or n < 1 for n in (*depths, *post_depths)):
            raise ValueError('three positive encoder depths and two positive decoder depths required')
        widths=tuple(scale_widths or (dim,dim,dim))
        if len(widths)!=3 or widths[0]!=dim or any(type(w) is not int or w<1 or w%heads for w in widths):
            raise ValueError('three scale widths, starting at dim and divisible by heads, required')
        if kwargs.get('rl_objective', 'reinforce') == 'action-value':
            raise ValueError('action-value requires shared fine states; multiscale middle states differ across routes')
        if kwargs.get('route_flip_probability') is not None or kwargs.get('deterministic_ntp_route',False):
            raise ValueError('multiscale supports independent on-policy sampling only')
        kwargs.pop('post_depth', None)
        kwargs.pop('coarse_dim', None)
        # post_depths are in decoding order: coarse->middle, then middle->byte.
        super().__init__(depths[:2], dim, heads, window, mlp_ratio,
                         coarse_dim=widths[1],post_depth=post_depths[1], **kwargs)
        self.scale_widths=widths
        self.stages.append(nn.Sequential(*(LocalAttentionBlock(widths[2],heads,window,mlp_ratio) for _ in range(depths[2]))))
        gate=make_emission_gate(widths[1],kwargs.get('emission_gate','mlp'),kwargs.get('init_emit_prob',.5),
                                weight_limit=kwargs.get('gate_weight_limit',4.))
        with torch.no_grad():
            output=gate if isinstance(gate,nn.Linear) else gate[-1]
            output.bias.mul_(self.policy_temperature)
            if self.gate_policy_link=='sinh-sigmoid':output.bias.copy_(output.bias.asinh())
            elif self.gate_policy_link=='asinh-sigmoid':output.bias.copy_(output.bias.sinh())
        self.gates.append(gate)
        factory=kwargs.get('pooling_factory',type(self.pooling[0]))
        pool_heads={'heads':heads} if getattr(factory,'requires_heads',False) else {}
        if widths[1]!=widths[2]:
            from model.pooling import ProjectedResidualAttentionPool
            if not issubclass(factory,ProjectedResidualAttentionPool):
                raise ValueError('unequal widths require projected attention pooling')
            self.pooling.append(factory(widths[1],out_dim=widths[2],**pool_heads))
        else:self.pooling.append(factory(widths[1],**pool_heads))
        self.pool_norms.append(nn.RMSNorm(widths[2],eps=1e-5))
        kind=kwargs.get('scale_integration') or 'film'
        self.middle_merge=make_scale_integration(widths[1],kind,widths[2],heads=heads)
        self.middle_post=nn.Sequential(*(LocalAttentionBlock(widths[1],heads,window,mlp_ratio) for _ in range(post_depths[0])),nn.RMSNorm(widths[1],eps=1e-5))
        self.coarse_bucket_size=1024
        self.prefix_work=dict(logical_rows=0,unique_rows=0,physical_rows=0,physical_slots=0)

    def _run_padded(self,index,sequence,parent_length,run):
        n=sequence.size(1)
        if sequence.is_cuda:
            capacity=self.coarse_slots(n,parent_length,self.coarse_bucket_size)
            if capacity!=n:sequence=torch.nn.functional.pad(sequence,(0,0,0,capacity-n))
        return run(index,sequence)[:,:n]

    def _metadata_to_host(self,metadata):
        return self._begin_metadata_transfer(metadata)()

    def _begin_metadata_transfer(self,metadata):
        if not metadata.is_cuda:return metadata.tolist
        from model.attention_hierarchy import _RouteMetadataTransfer
        cache=getattr(self,'_route_metadata_transfer',None)
        if cache is None or cache.device!=metadata.device or cache.host.numel()!=metadata.numel():
            cache=_RouteMetadataTransfer(metadata.device,torch.empty(metadata.numel(),dtype=metadata.dtype,pin_memory=True),torch.cuda.Event())
            self._route_metadata_transfer=cache
        cache.host.copy_(metadata,non_blocking=True);cache.event.record(torch.cuda.current_stream(metadata.device))
        def finish():
            cache.event.synchronize()
            return cache.host.tolist()
        return finish

    def decode_nested(self,tokens,fine,middle,first,second,top_slots,ablate=False):
        """Deterministic tensor-only region after the final gate."""
        from model.routed import interval_offsets
        if top_slots:
            offsets=interval_offsets(second,top_slots)
            pooled=self.pool_norms[1](self.pooling[1](middle,offsets))
            coarse=self.stages[2](pooled[:,0])[:,None]
        else:coarse=middle.new_empty(middle.size(0),1,0,self.scale_widths[2])
        fused=self.middle_merge(middle,coarse,second,ablate)
        if middle.size(2):fused=self.middle_post(fused[:,0])[:,None]
        fused=self.merge(fine,fused,first,ablate)
        fused=self._decode_post(fused[:,0],None)[:,None]
        return self._byte_objective([fused],tokens)

    def forward(self,tokens,group_size=8,*,actions=None,ablate_coarse=False,stage_backbone=None,threshold="auto",deduplicate=None):
        from model.route_dedup import route_layout,restore_route_costs
        threshold=self._inference_threshold(threshold)
        if tokens.ndim!=2 or not all(tokens.shape):raise ValueError('nonempty [batch,bytes] input required')
        if group_size<1 or (group_size<2 and self.lambda_route and self.training and threshold is None):
            raise ValueError('group REINFORCE requires at least two trajectories')
        tokens=tokens.long();b,l=tokens.shape;g=group_size
        actions=(None,None) if actions is None else actions
        if len(actions)!=2:raise ValueError('two raw-byte action masks required')
        run=(lambda i,x:self.stages[i](x)) if stage_backbone is None else stage_backbone
        nested=getattr(run,'nested',None)
        split=self.single_route_ntp and self.training and torch.is_grad_enabled()
        encoder=getattr(run,'encode',None) if split and nested is not None else None
        if encoder is not None:fine,logits,_=encoder(tokens)
        else:fine=run(0,self.embedding(tokens))[:,None];logits=None
        available=torch.ones(b,1,l,dtype=torch.bool,device=tokens.device).expand(b,g,l)
        endpoints=torch.arange(l,device=tokens.device).expand_as(available)
        dedup=self.deduplicate_routes if deduplicate is None else deduplicate
        layout=getattr(run,'layout',None) if encoder is not None else None
        prefix_metadata=None
        if layout is not None:
            p0,prefix_first,prefix_compact,prefix_metadata=layout(logits,available,actions[0],threshold,dedup)
        else:
            p0,_,_,_=self._emit_intervals(0,fine,actions[0],available,endpoints,available,threshold=threshold,pool=False,precomputed_logits=logits)
        original_p0 = p0
        p0, rejected = self._ceiling_policy(p0)
        if rejected is not None: prefix_metadata = None
        prefix_indices=prefix_inverse=None;known_n=None
        observe_prefix=dedup or getattr(self,'training_observer',None) is not None
        if observe_prefix:
            with torch.no_grad():
                if prefix_metadata is None:prefix_first,prefix_compact,prefix_metadata=route_layout(p0[1],dedup)
                if rejected is not None: prefix_metadata=torch.cat((prefix_metadata,rejected.to(prefix_metadata.dtype)))
                prefix_metadata=torch.cat((prefix_metadata,self._route_observation_payload(original_p0,prefix_first)))
                finish_prefix=self._begin_metadata_transfer(prefix_metadata)
        # Shared projections do not need routing capacities. Queue them while
        # the small prefix metadata transfer is in flight, as in two scales.
        prepare=getattr(run,'prepare_pool',None) if encoder is not None else None
        prepared=prepare(fine) if prepare is not None else None
        if observe_prefix:
            with torch.no_grad():
                info=finish_prefix();extra,left,right=info[:3]
                flags=info[3:3+b] if rejected is not None else [False]*b
                self._observe_route_metadata(original_p0,info,3+(b if rejected is not None else 0),0,flags)
                if rejected is not None and not any(flags): rejected=None
                known_n=max(left,right)
                if dedup:
                    selected=torch.arange(b,device=tokens.device)*g
                    prefix_indices=torch.cat((selected,prefix_compact[:extra]))
                    positions=torch.empty(b*g,dtype=torch.long,device=tokens.device)
                    positions.scatter_(0,prefix_indices,torch.arange(prefix_indices.numel(),device=tokens.device))
                    prefix_inverse=positions[(prefix_first+selected[:,None]).flatten()]
        middle_logits=None
        if split:
            from model.routed import interval_offsets
            n=int(p0[1].sum(-1).max()) if known_n is None else known_n
            offsets=interval_offsets(p0[1],n)
            ends=(offsets[...,1:]-1).clamp_min(0)
            valid=torch.arange(n,device=tokens.device)<p0[1].sum(-1)[...,None]
            if not n:
                middle=fine.new_empty(b,g,0,self.scale_widths[1])
                physical=0
            else:
                representatives=(torch.arange(b*g,device=tokens.device) if prefix_indices is None else prefix_indices)
                unique=representatives.numel();physical=unique
                if tokens.is_cuda:
                    physical=min(b*g,1 << (unique-1).bit_length())
                slots=self.coarse_slots(n,l,self.coarse_bucket_size) if tokens.is_cuda else n
                reserve_input=getattr(run,'reserve_level_input',None)
                if reserve_input is not None:reserve_input(1,fine,unique,physical,slots,prepared)
                rows=representatives//g
                masks=p0[1].flatten(0,1).index_select(0,representatives)
                if tokens.is_cuda:
                    if physical!=unique:
                        rows=torch.nn.functional.pad(rows,(0,physical-unique))
                        masks=torch.nn.functional.pad(masks,(0,0,0,physical-unique))
                encode_level=getattr(run,'encode_level',None)
                if encode_level is not None:
                    encoded,middle_logits,_=encode_level(1,fine,rows,masks,slots,prepared)
                else:
                    encoded,middle_logits=self.encode_policy_level(1,fine,rows,masks,slots,prepared)
                executed_slots=encoded.size(2)
                reserve_restore=getattr(run,'reserve_level_restore',None)
                if prefix_inverse is not None and reserve_restore is not None:
                    reserve_restore(1,encoded,middle_logits,b*g,n,l)
                encoded=encoded[:unique,0,:n];middle_logits=middle_logits[:unique,:,:n]
                if prefix_inverse is not None:
                    encoded=encoded.index_select(0,prefix_inverse)
                    middle_logits=middle_logits.index_select(0,prefix_inverse)
                middle=encoded.unflatten(0,(b,g))
                middle_logits=middle_logits[:,0].unflatten(0,(b,g))
        else:
            _,packed,ends,valid=self._pack_intervals(0,fine,p0[1],endpoints,available,p0,prepared=prepared,count=known_n)
            n=ends.size(2)
            if not n:middle=fine.new_empty(b,g,0,self.scale_widths[1])
        if not split and n:
            sequence=packed[0] if prefix_indices is None else packed[0].index_select(0,prefix_indices)
            if sequence.is_cuda and prefix_indices is not None:
                rows=sequence.size(0);capacity=min(b*g,1 << (rows-1).bit_length())
                if capacity!=rows:sequence=torch.nn.functional.pad(sequence,(0,0,0,0,0,capacity-rows))
            encoded=self._run_padded(1,sequence,l,run)
            if prefix_inverse is not None:encoded=encoded.index_select(0,prefix_inverse)
            middle=encoded.unflatten(0,(b,g))
        logical=b*g;unique=logical if prefix_indices is None else prefix_indices.numel()
        if not split:physical=0 if not n else sequence.size(0)
        padded=(executed_slots if split and n else
                self.coarse_slots(n,l,self.coarse_bucket_size) if tokens.is_cuda else n)
        self.prefix_work['logical_rows']+=logical;self.prefix_work['unique_rows']+=unique
        self.prefix_work['physical_rows']+=physical;self.prefix_work['physical_slots']+=physical*padded
        # All routes remain differentiable through the second policy's states.
        p1,_,_,_=self._emit_intervals(1,middle,actions[1],p0[1],ends,valid,threshold=threshold,pool=False,
                                    precomputed_logits=middle_logits)
        original_p1 = p1
        p1, rejected = self._ceiling_policy(p1, rejected)
        native_second=p1[1].gather(2,ends)&valid
        flat_middle=middle.flatten(0,1)
        def decode_active(indices,top_count):
            if nested is not None:nested.reserve_sources(tokens,fine,middle,indices.numel(),top_count,ablate_coarse)
            rows=indices//g
            values=(tokens.index_select(0,rows),fine.index_select(0,rows),
                    flat_middle.index_select(0,indices)[:,None],
                    p0[1].flatten(0,1).index_select(0,indices)[:,None],
                    native_second.flatten(0,1).index_select(0,indices)[:,None])
            if nested is not None:return nested(*values,top_count,ablate_coarse)
            n1=self.coarse_slots(n,l,self.coarse_bucket_size) if tokens.is_cuda else n
            n2=self.coarse_slots(top_count,n,self.coarse_bucket_size) if tokens.is_cuda else top_count
            from torch.nn import functional as F
            t,f,h,a,c=values
            return self.decode_nested(t,f,F.pad(h,(0,0,0,n1-n)),a,F.pad(c,(0,n1-n)),n2,ablate_coarse)
        def decode(indices,top_count):
            return self._ceiling_decode(lambda keep: decode_active(indices if keep is None else indices.index_select(0,keep),top_count),
                                        indices//g,rejected,l)
        if not split:
            first,_,_=route_layout(torch.cat((p0[1],p1[1]),-1),dedup)
            metadata=native_second.sum(-1).max().reshape(1)
            if rejected is not None:metadata=torch.cat((metadata,rejected.to(metadata.dtype)))
            metadata=torch.cat((metadata,self._route_observation_payload(original_p1,first),self._route_observation_payload(original_p0,first)))
            info=self._metadata_to_host(metadata);count=info[0]
            flags=info[1:1+b] if rejected is not None else [False]*b
            offset=1+(b if rejected is not None else 0)
            self._observe_route_metadata(original_p1,info,offset,1,flags)
            self._observe_route_metadata(original_p0,info,offset+3*b*g,0,flags,volume_only=True)
            if rejected is not None and not any(flags):rejected=None
            indices=torch.arange(b*g,device=tokens.device)
            inverse=None
            if dedup:
                from model.route_dedup import first_occurrences
                first=first_occurrences(torch.cat((p0[1],p1[1]),-1))
                reps=(first==torch.arange(g,device=tokens.device)).flatten().nonzero().flatten()
                positions=torch.empty(b*g,dtype=torch.long,device=tokens.device)
                positions.scatter_(0,reps,torch.arange(reps.numel(),device=tokens.device))
                inverse=positions[(first+torch.arange(b,device=tokens.device)[:,None]*g).flatten()]
                indices=reps
            scores,costs=decode(indices,count)
            if inverse is not None:scores=scores.index_select(0,inverse);costs=costs.index_select(0,inverse)
            result = self._result([],tokens,[original_p0,original_p1],byte_objective=(scores.unflatten(0,(b,g)).squeeze(2),costs[:,0].unflatten(0,(b,g))), prediction_active=None if rejected is None else ~rejected)
            result["prediction_active"] = None if rejected is None else ~rejected
            result["prediction_windows"]=b-sum(flags)
            return result
        with torch.no_grad():
            first,compact,layout_meta=route_layout(torch.cat((p0[1],p1[1]),-1),dedup)
            keep=(first==torch.arange(g,device=tokens.device))&(torch.arange(g,device=tokens.device)>0)
            counts=native_second.sum(-1)
            metadata=torch.stack((layout_meta[0],counts[:,0].max(),torch.where(keep,counts,0).max()))
            if rejected is not None: metadata=torch.cat((metadata,rejected.to(metadata.dtype)))
            metadata=torch.cat((metadata,self._route_observation_payload(original_p1,first),self._route_observation_payload(original_p0,first)))
            info=self._metadata_to_host(metadata);reward_count,selected_n,reward_n=info[:3]
            flags=info[3:3+b] if rejected is not None else [False]*b
            offset=3+(b if rejected is not None else 0)
            self._observe_route_metadata(original_p1,info,offset,1,flags)
            self._observe_route_metadata(original_p0,info,offset+3*b*g,0,flags,volume_only=True)
            if rejected is not None and not any(flags): rejected=None
        chosen=torch.arange(b,device=tokens.device)*g
        scores,selected=decode(chosen,selected_n)
        with torch.no_grad():
            reward=None if not reward_count else decode(compact[:reward_count],reward_n)[1]
            costs=restore_route_costs(selected,reward,first,compact)
        builder=getattr(run,'result',None) if nested is not None and rejected is None else None
        if builder is not None:result=builder(scores,selected,costs,[original_p0,original_p1],reward_count==0)
        else:
            result=self._result([],tokens,[original_p0,original_p1],byte_objective=(scores,costs),byte_loss=selected.mean(),skip_routing=reward_count==0, prediction_active=None if rejected is None else ~rejected)
            result['ntp_loss']=selected.mean()
        result['prediction_active']=None if rejected is None else ~rejected
        result['prediction_windows']=b-sum(flags)
        result['unique_routes']=b+reward_count-(0 if rejected is None else rejected.sum()+rejected.index_select(0,compact[:reward_count]//g).sum())
        return result
