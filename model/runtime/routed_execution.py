"""One selected-route NTP/reward execution flow, independent of replay dispatch."""
import torch
from model.objective.routed import ceiling_masks


class _RouteMetadataTransfer:
    """Per-model CUDA resources, rebuilt rather than copied with model weights."""

    def __init__(self, device=None, host=None, event=None):
        self.device, self.host, self.event = device, host, event

    def __deepcopy__(self, memo):
        result = type(self)()
        memo[id(self)] = result
        return result


def record_capacity(model, region, rows, slots):
    observer = getattr(model, "training_observer", None)
    if observer is not None:
        observer.capacity(region, rows, slots)


def route_observation_payload(model, policy, execution_masks):
    if getattr(model, 'training_observer', None) is None:
        return policy[1].new_empty(0, dtype=torch.int64)
    return torch.cat((policy[1].sum(-1).flatten(),policy[2].sum(-1).flatten(),
                      execution_masks.sum(-1).flatten()))


def observe_route_metadata(model, policy, info, level=0):
    observer=getattr(model,'training_observer',None)
    if observer is None:return
    b,g=policy[1].shape[:2];width=b*g
    values=info[3:3+3*width]
    if len(values)!=3*width:raise ValueError('missing routing telemetry metadata')
    arrays=[[[int(v) for v in values[k*width+i*g:k*width+(i+1)*g]] for i in range(b)] for k in range(3)]
    observer.observe(level,*arrays)


def routed_training(model, tokens, fine, routes, actions, run_stage, ablate, threshold,
                    *, prepared=None, precomputed_logits=None):
    """One route layout and cost restoration for native and replay execution.

    Slot zero trains byte NTP. The unchanged full group supplies detached RL
    rewards; original policies retain the penalty/reporting semantics.
    """
    from model.runtime.routing import route_layout, restore_route_costs
    batch, length = tokens.shape
    optimized = model.optimize_routes
    available = (torch.ones(batch, 1, length, dtype=torch.bool, device=tokens.device).expand(batch, routes, length)
                 if optimized else torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device))
    layout = getattr(run_stage, 'layout', None) if optimized and precomputed_logits is not None else None
    if layout is not None:
        planned = layout(precomputed_logits, available, actions, threshold)
        original_policy = planned.policy
        masks = planned.execution_masks
        compact, metadata = planned.compact, planned.metadata
    else:
        original_policy, _ = model._emit_intervals(fine, actions, available,
            threshold=threshold, pool=False, precomputed_logits=precomputed_logits)
        masks = ceiling_masks(original_policy[1], original_policy[2], model.emission_ceiling)
        layout_function = route_layout if optimized else getattr(route_layout, '_torchdynamo_orig_callable', route_layout)
        with torch.no_grad():
            compact, metadata = layout_function(masks)
    with torch.no_grad():
        metadata = torch.cat((metadata, route_observation_payload(model, original_policy, masks)))
        if optimized and masks.is_cuda:
            # Start the sole host metadata transfer before pool preparation.
            cached = getattr(model, '_route_metadata_transfer', None)
            if cached is None or cached.device != masks.device or cached.host.numel() != metadata.numel():
                cached = _RouteMetadataTransfer(masks.device,
                    torch.empty(metadata.numel(), dtype=metadata.dtype, pin_memory=True), torch.cuda.Event())
                model._route_metadata_transfer = cached
            cached.host.copy_(metadata, non_blocking=True)
            cached.event.record(torch.cuda.current_stream(masks.device))
    if prepared is None:
        prepare = getattr(run_stage, 'prepare_pool', None) if optimized else None
        prepared = prepare(fine) if prepare is not None else model.pooling[0].prepare(fine)
    if optimized and masks.is_cuda:
        cached.event.synchronize()
        info = cached.host.tolist()
    else:
        info = metadata.tolist()
    reward_count, selected_n, reward_n = info[:3]
    observe_route_metadata(model, original_policy, info)
    remaining = compact[:reward_count]
    rows = torch.arange(batch, device=tokens.device)

    predict = getattr(run_stage, 'selected', None) if optimized else None
    if predict is not None:
        selected = predict(tokens, fine, rows, masks[:, 0], ablate, prepared,
                           emission_count=selected_n, identity_rows=True)
    else:
        selected = model._packed_route_objective(tokens, fine, rows, masks[:, 0], run_stage, ablate,
            prepared=prepared, slots=selected_n, identity_rows=True)
    scores, selected_costs = selected[:2]
    latent_stats = selected[2] if len(selected) == 3 else None
    with torch.no_grad():
        reward_costs = None
        if reward_count:
            reward_rows = remaining // routes
            reward_masks = masks.flatten(0, 1).index_select(0, remaining)
            reward_prepared = tuple(x.detach() for x in prepared)
            reward_predict = getattr(run_stage, 'reward', None) if optimized else None
            if reward_predict is None:
                reward_costs = model._packed_route_objective(tokens, fine.detach(), reward_rows, reward_masks,
                    run_stage, ablate, prepared=reward_prepared, slots=reward_n, latent=False)[1]
            else:
                reward_costs = reward_predict(tokens, fine.detach(), reward_rows, reward_masks, ablate,
                    reward_prepared, emission_count=reward_n, identity_rows=routes == 2)
        costs = restore_route_costs(selected_costs, reward_costs)
    result_builder = getattr(run_stage, 'result', None) if optimized else None
    if result_builder is not None:
        result = result_builder(scores, selected_costs, costs, [original_policy])
    else:
        ntp_loss = selected_costs.mean()
        result = model._result(None, tokens, [original_policy], byte_objective=(scores, costs),
            byte_loss=ntp_loss)
        result['ntp_loss'] = ntp_loss
    if hasattr(model, 'latent_predictor') and latent_stats is None:
        latent_stats = selected_costs.new_zeros((batch, 2))
    if latent_stats is not None:
        from model.objective.latent_ntp import latent_loss
        auxiliary = latent_loss(latent_stats)
        result['loss'] = result['loss'] + model.lambda_latent_ntp * auxiliary
        result['latent_ntp_loss'] = auxiliary.detach()
        result['latent_ntp_pairs'] = latent_stats[:, 1].sum().detach()
    result['executed_routes'] = batch + reward_count
    return result


def _begin_metadata(model, level, policy, masks, metadata=None):
    """One compact count transfer per dependent emission level."""
    from model.runtime.routing import route_layout
    operation = (route_layout if masks.is_cuda and model.optimize_routes else
                 getattr(route_layout, '_torchdynamo_orig_callable', route_layout))
    observing=model.training and torch.is_grad_enabled()
    with torch.no_grad():
        if metadata is None:_,metadata=operation(masks)
        if observing:metadata=torch.cat((metadata,route_observation_payload(model,policy,masks)))
        if masks.is_cuda:
            name='_route_metadata_transfer' if level==0 else '_upper_route_metadata_transfer'
            transfer=getattr(model,name,None)
            if transfer is None or transfer.device!=masks.device or transfer.host.numel()!=metadata.numel():
                transfer=_RouteMetadataTransfer(masks.device,torch.empty(metadata.numel(),dtype=metadata.dtype,pin_memory=True),torch.cuda.Event())
                setattr(model,name,transfer)
            transfer.host.copy_(metadata,non_blocking=True);transfer.event.record()
            return transfer
        return metadata


def _finish_metadata(model,level,policy,transfer):
    if isinstance(transfer,_RouteMetadataTransfer):
        transfer.event.synchronize();info=transfer.host.tolist()
    else:info=transfer.tolist()
    if model.training and torch.is_grad_enabled():
        observe_route_metadata(model, policy, info, level)
    return info


def three_scale_forward(model,tokens,routes,actions,adapter,ablate,threshold,valid_lengths):
    """G paired policies; only after the upper gate split NTP from packed rewards."""
    from model.objective.routed import Policy,interval_offsets
    from model.runtime.routing import restore_route_costs
    from model.objective.latent_ntp import latent_loss
    if tokens.ndim!=2 or not all(tokens.shape):raise ValueError('nonempty [batch,bytes] tokens required')
    if routes<1:raise ValueError('positive group size required')
    training=model.training and torch.is_grad_enabled()
    if training and routes<2 and model.lambda_route and threshold is None:
        raise ValueError('group REINFORCE requires at least two trajectories')
    if valid_lengths is not None and training:raise ValueError('valid_lengths is evaluation only')
    if actions is None:actions=(None,None)
    if len(actions)!=2:raise ValueError('one action mask per gate required')
    tokens=tokens.long();b,t=tokens.shape
    fast=adapter if training and model.optimize_routes and hasattr(adapter,'middle') else None
    if fast is not None:fine,logits,_=fast.encode(tokens)
    else:fine,logits=model.encode_policy_level(0,tokens)
    valid=torch.ones(b,1,t,dtype=torch.bool,device=tokens.device)
    if valid_lengths is not None:
        if valid_lengths.shape!=(b,):raise ValueError('one valid length per window required')
        valid=torch.arange(t,device=tokens.device)[None,None]<valid_lengths.to(tokens.device)[:,None,None]
    available=valid.expand(b,routes,t)
    if fast is not None:
        layout=fast.layout(logits,available,actions[0],threshold)
        policy0=layout.policy;lower=layout.execution_masks
    else:
        policy0,_=model._emit_intervals(fine,actions[0],available,threshold=threshold,pool=False,precomputed_logits=logits)
        lower=ceiling_masks(policy0[1],available,model.emission_ceilings[0] if training else None)
    first=_begin_metadata(model,0,policy0,lower,layout.metadata if fast is not None else None)
    prepared=fast.prepare_pool(fine) if fast is not None else model.pooling[0].prepare(fine)
    prepare_fine=getattr(model.merge,'prepare_fine',None)
    fine_prepared=(fast.fine_prepared if fast is not None else None if prepare_fine is None else prepare_fine(fine))
    _,n0,r0=_finish_metadata(model,0,policy0,first)[:3]
    s1=model.coarse_slots(max(n0,r0),t)
    rows=torch.arange(b,device=tokens.device).repeat_interleave(routes)
    capacity=fine.new_empty(s1)
    middle,pooled,upper_logits=(fast.middle(fine,prepared,lower.flatten(0,1),rows,capacity) if fast is not None else
        model.middle_policy(fine,prepared,lower.flatten(0,1),rows,capacity))
    counts0=lower.sum(-1)
    upper_available=torch.arange(s1,device=tokens.device)[None,None]<counts0[...,None]
    upper_logits=upper_logits.reshape(b,routes,s1)
    with torch.no_grad():
        if actions[1] is not None:
            if actions[1].dtype!=torch.bool or actions[1].ndim!=3 or actions[1].shape[:2]!=(b,routes):
                raise ValueError('upper actions must be boolean [batch,group,middle]')
            # Native padding capacity is execution metadata, not a policy decision.
            sampled=torch.nn.functional.pad(actions[1][...,:s1],(0,max(0,s1-actions[1].size(-1))))
        else:
            p=model.policy_probability(upper_logits.detach())
            sampled=torch.rand_like(p)<p if threshold is None else p>=threshold
        sampled=sampled & upper_available
        upper=ceiling_masks(sampled,upper_available,model.emission_ceilings[1] if training else None)
        byte_times=interval_offsets(lower,s1)[...,1:]-1
    policy1=Policy(upper_logits,sampled,upper_available,byte_times)
    second=_begin_metadata(model,1,policy1,upper)
    middle=middle.reshape(b,routes,s1,model.scale_widths[1]);pooled=pooled.reshape(b,routes,s1,model.scale_widths[1])
    selected_middle=middle[:,:1]
    # Upper preparation is after the gradient split. The reward counterpart is
    # built under no_grad, reusing middle states rather than rerunning the encoder.
    upper_prepared=model.pooling[1].prepare(selected_middle) if s1 else None
    _,n1,r1=_finish_metadata(model,1,policy1,second)[:3]
    if training:record_capacity(model,'middle_level0',b*routes,s1)
    def predict(role,source_rows,low,mid,pooled_mid,up,prep,count,identity):
        slots=model.coarse_slots(count,s1)
        if training:
            record_capacity(model,role+'_level1',source_rows.numel(),slots)
            record_capacity(model,role+'_decode_level0',source_rows.numel(),s1)
        values=(tokens,fine if role=='selected' else fine.detach(),source_rows,low,mid,pooled_mid,up,prep,
            fine.new_empty(slots),ablate,fine_prepared if role=='selected' or fine_prepared is None else fine_prepared.detach(),identity,
            training and role=='selected' and n0>=2 and '0' in model.latent_predictors,
            training and role=='selected' and count>=2 and '1' in model.latent_predictors)
        return fast.downstream(role,*values) if fast is not None else model.downstream(*values)
    base_rows=torch.arange(b,device=tokens.device)
    selected=predict('selected',base_rows,lower[:,0],selected_middle,pooled[:,:1],upper[:,0],upper_prepared,n1,True)
    scores,selected_costs,stats0,stats1=selected
    with torch.no_grad():
        reward_costs=None;reward_scores=None
        if routes>1:
            reward_rows=base_rows.repeat_interleave(routes-1)
            reward_mid=middle[:,1:].reshape(b*(routes-1),1,s1,model.scale_widths[1]).detach()
            reward_pool=pooled[:,1:].reshape_as(reward_mid).detach()
            reward_prepared=model.pooling[1].prepare(reward_mid) if s1 else None
            reward=predict('reward',reward_rows,lower[:,1:].flatten(0,1),reward_mid,reward_pool,upper[:,1:].flatten(0,1),reward_prepared,r1,routes==2)
            reward_scores,reward_costs=reward[:2]
        costs=restore_route_costs(selected_costs,reward_costs)
    if fast is not None:result=fast.result(scores,selected_costs,costs,[policy0])
    else:result=model._result(None,tokens,[policy0],byte_objective=(scores,costs),byte_loss=selected_costs.mean())
    result['ntp_loss']=selected_costs.mean().detach()
    if training and routes>1:
        upper_route,upper_penalty=(fast.upper_loss(costs,policy1) if fast is not None else
            model.upper_objective(costs,*policy1))
        result['loss']=result['loss']+model.lambda_route*upper_route+upper_penalty
        result['route_loss']=result['route_loss']+upper_route.detach()
    result['latent_ntp_levels']={}
    auxiliaries=[];pairs=[]
    for level,stats in enumerate((stats0,stats1)):
        if str(level) not in model.latent_predictors:continue
        if stats is None:stats=selected_costs.new_zeros(b,2)
        loss=latent_loss(stats);num=stats[:,1].sum()
        result['loss']=result['loss']+model.latent_ntp_weights[level]*loss
        result['latent_ntp_levels'][level]=dict(loss=loss.detach(),pairs=num.detach())
        auxiliaries.append(loss.detach());pairs.append(num.detach())
    if auxiliaries:
        result['latent_ntp_pairs']=sum(pairs)
        result['latent_ntp_loss']=sum(loss*num for loss,num in zip(auxiliaries,pairs))/sum(pairs).clamp_min(1)
    result.update(actions=(policy0[1],sampled),eligible=(available,upper_available),
        probabilities=(model.policy_probability(policy0[0].detach())*available,model.policy_probability(upper_logits.detach())*upper_available),
        byte_times=(torch.arange(t,device=tokens.device).expand(b,routes,t),byte_times),
        execution_actions=(lower,upper),executed_routes=b*routes)
    if not training and reward_scores is not None:
        result['logits']=torch.cat((scores,reward_scores.reshape(b,routes-1,t,-1)),1)
    return result
