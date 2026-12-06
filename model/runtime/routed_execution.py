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


def observe_route_metadata(model, policy, info):
    observer=getattr(model,'training_observer',None)
    if observer is None:return
    b,g=policy[1].shape[:2];width=b*g
    values=info[3:3+3*width]
    if len(values)!=3*width:raise ValueError('missing routing telemetry metadata')
    arrays=[[[int(v) for v in values[k*width+i*g:k*width+(i+1)*g]] for i in range(b)] for k in range(3)]
    observer.observe(0,*arrays)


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
