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


def observe_route_metadata(model, policy, info, offset, rejected_flags):
    observer=getattr(model,'training_observer',None)
    if observer is None:return
    b,g=policy[1].shape[:2];width=b*g
    values=info[offset:offset+3*width]
    if len(values)!=3*width:raise ValueError('missing routing telemetry metadata')
    arrays=[[[int(v) for v in values[k*width+i*g:k*width+(i+1)*g]] for i in range(b)] for k in range(3)]
    observer.observe(0,*arrays,rejected_flags,model.emission_ceiling or 1.)


def ceiling_policy(model, policy):
    """Preserve sampled actions for penalties; mask downstream execution only."""
    logits, actions, eligible = policy
    execution, rejected = ceiling_masks(actions, eligible, model.emission_ceiling,
                                       mode=model.emission_ceiling_mode)
    return (logits, execution, eligible), rejected


def ceiling_decode(model, function, rows, rejected, length, *, scores=True, pad=False):
    """Mask padded dummy rows or compact rewards; retain the loss denominator.

    Execution masks already zero rejected rows. Padding preserves replay's row
    shape; masking costs afterwards removes their prediction gradients too.
    A completely rejected group needs no predictor execution.
    """
    if rejected is None:
        return function(None)
    keep = (~rejected.index_select(0, rows)).nonzero().flatten()
    if keep.numel() == rows.numel():
        return function(None)
    if pad and keep.numel():
        output = function(None)
        value, losses = output[:2]
        inactive = rejected.index_select(0, rows)[:, None, None]
        losses = losses.masked_fill(inactive, 0)
        result = ((value.masked_fill(inactive[..., None], 0) if scores else None), losses)
        if len(output) == 3:
            result += (output[2].masked_fill(inactive[:, 0], 0),)
        return result
    cost = torch.zeros(rows.numel(), 1, length, device=rows.device)
    output = torch.zeros(rows.numel(), 1, length, model.readout.out_features, device=rows.device) if scores else None
    stats = cost.new_zeros((rows.numel(), 2)) if scores and hasattr(model, 'latent_predictor') else None
    if keep.numel():
        values = function(keep)
        value, losses = values[:2]
        if len(values) == 3:
            stats = stats.index_copy(0, keep, values[2])
        cost = cost.index_copy(0, keep, losses.to(cost.dtype))
        if scores: output = output.index_copy(0, keep, value.to(output.dtype))
    if stats is not None:
        return output, cost, stats
    return output, cost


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
        masks, rejected = planned.execution_masks, planned.rejected
        first, compact, metadata = planned.first, planned.compact, planned.metadata
    else:
        original_policy, _ = model._emit_intervals(fine, actions, available,
            threshold=threshold, pool=False, precomputed_logits=precomputed_logits)
        policy, rejected = ceiling_policy(model, original_policy)
        masks = policy[1]
        layout_function = route_layout if optimized else getattr(route_layout, '_torchdynamo_orig_callable', route_layout)
        with torch.no_grad():
            first, compact, metadata = layout_function(masks)
    with torch.no_grad():
        if rejected is not None:
            metadata = torch.cat((metadata, rejected.to(metadata.dtype)))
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
    flags = info[3:3+batch] if rejected is not None else [False]*batch
    offset = 3 + (batch if rejected is not None else 0)
    observe_route_metadata(model, original_policy, info, offset, flags)
    if not any(flags):
        rejected = None
    remaining = compact[:reward_count]
    rows = torch.arange(batch, device=tokens.device)

    def selected_call(keep):
        selected_rows = rows if keep is None else rows.index_select(0, keep)
        selected_masks = masks[:, 0] if keep is None else masks[:, 0].index_select(0, keep)
        predict = getattr(run_stage, 'selected', None) if optimized else None
        if predict is not None:
            return predict(tokens, fine, selected_rows, selected_masks, ablate, prepared,
                          emission_count=selected_n, identity_rows=keep is None)
        return model._packed_route_objective(tokens, fine, selected_rows, selected_masks, run_stage, ablate,
            prepared=prepared, slots=selected_n, identity_rows=keep is None)

    selected = ceiling_decode(model, selected_call, rows, rejected, length, pad=True)
    scores, selected_costs = selected[:2]
    latent_stats = selected[2] if len(selected) == 3 else None
    with torch.no_grad():
        reward_costs = None
        if reward_count:
            reward_rows = remaining // routes
            reward_masks = masks.flatten(0, 1).index_select(0, remaining)
            reward_prepared = tuple(x.detach() for x in prepared)
            reward_predict = getattr(run_stage, 'reward', None) if optimized else None
            def reward_call(keep):
                rr = reward_rows if keep is None else reward_rows.index_select(0, keep)
                rm = reward_masks if keep is None else reward_masks.index_select(0, keep)
                if reward_predict is None:
                    return model._packed_route_objective(tokens, fine.detach(), rr, rm, run_stage, ablate,
                        prepared=reward_prepared, slots=reward_n, latent=False)
                return None, reward_predict(tokens, fine.detach(), rr, rm, ablate, reward_prepared,
                    emission_count=reward_n, identity_rows=routes == 2 and keep is None)
            _, reward_costs = ceiling_decode(model, reward_call, reward_rows, rejected, length,
                                             scores=False, pad=True)
        costs = restore_route_costs(selected_costs, reward_costs)
    result_builder = getattr(run_stage, 'result', None) if optimized else None
    if result_builder is not None:
        result = result_builder(scores, selected_costs, costs, [original_policy], reward_count == 0,
                                prediction_active=None if rejected is None else ~rejected)
    else:
        ntp_loss = selected_costs.mean()
        result = model._result(None, tokens, [original_policy], byte_objective=(scores, costs),
            prediction_active=None if rejected is None else ~rejected, byte_loss=ntp_loss,
            skip_routing=reward_count == 0)
        result['ntp_loss'] = ntp_loss
    if hasattr(model, 'latent_predictor') and latent_stats is None:
        latent_stats = selected_costs.new_zeros((batch, 2))
    if latent_stats is not None:
        from model.objective.latent_ntp import latent_loss
        auxiliary = latent_loss(latent_stats)
        result['loss'] = result['loss'] + model.lambda_latent_ntp * auxiliary
        result['latent_ntp_loss'] = auxiliary.detach()
        result['latent_ntp_pairs'] = latent_stats[:, 1].sum().detach()
    result['prediction_active'] = None if rejected is None else ~rejected
    result['prediction_windows'] = batch - sum(flags)
    result['executed_routes'] = batch + reward_count - (0 if rejected is None else
        rejected.sum() + rejected.index_select(0, remaining // routes).sum())
    return result
