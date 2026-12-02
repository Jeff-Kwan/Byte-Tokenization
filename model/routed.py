import math

import torch
from torch import nn
from torch.nn import functional as F


def count_advantage_weight(weight, lambda_emit, token_count_penalty):
    """Keep explicitly selected emission penalties independent by default."""
    if weight is None:
        return 0. if lambda_emit or token_count_penalty else 0.01
    return weight


def _discounted_suffix(future, routing_decay):
    """Inclusive discounted sums along the final (raw-byte time) axis."""
    if routing_decay == 1.0:
        future = future.flip((-1,)).cumsum(-1).flip((-1,))
    elif routing_decay:
        # Combine adjacent discounted spans in logarithmically many parallel steps.
        span = 1
        while span < future.size(-1):
            tail = future[..., :-span] + routing_decay**span * future[..., span:]
            future = torch.cat((tail, future[..., -span:]), dim=-1)
            span *= 2
    return future


def _prediction_advantage(costs, routing_decay):
    """Detached leave-one-out future byte costs, shared by all gates."""
    group_size, length = costs.shape[1:]
    if group_size < 2:
        raise ValueError("group REINFORCE requires at least two trajectories")
    costs = costs.detach()
    # Remove a shared per-window anchor before reducing. Algebraically this is
    # the same leave-one-out centering, but identical rewards now subtract to
    # exact zero instead of inheriting a rounded mean of large common costs.
    offsets = costs - costs[:, :1]
    relative = (offsets - offsets.mean(1, keepdim=True)) * (group_size / (group_size - 1))
    future = relative[..., 1:]
    future = _discounted_suffix(future, routing_decay)
    future = future / length
    return future


@torch.no_grad()
def standardized_efficiency_weights(advantage, logits, actions, eligible=None, *,
                                    routing_decay=1., temperature=8., normalization="mean",
                                    optimize_shared_variance=False):
    """Efficiency weights over reward-advantage sign subsets at each window/byte.

    ``advantage`` is the existing cost advantage (positive reward means < 0).
    All shaping statistics are detached; only the policy log-probability trains
    the gate. The final action has a count but no subsequent prediction reward.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("efficiency temperature must be finite and positive")
    if normalization not in ("mean", "mass", "sign-mass"):
        raise ValueError("efficiency normalization must be mean, mass, or sign-mass")
    group_size = actions.size(1)
    if group_size < 2:
        raise ValueError("group REINFORCE requires at least two trajectories")
    shared = (optimize_shared_variance and logits.stride(1) == 0
              and (eligible is None or eligible.stride(1) == 0))
    probability = (logits[:, :1] if shared else logits).detach().float().sigmoid()
    counts = actions.detach().float()
    variance = probability * (1 - probability)
    if eligible is not None:
        counts = counts * eligible
        variance = variance * (eligible[:, :1] if shared else eligible)
    counts = _discounted_suffix(counts, routing_decay)[..., :-1]
    variance = _discounted_suffix(variance, routing_decay**2)[..., :-1]
    if shared:
        # Keep the existing dense G reduction layout/order. Only pointwise
        # variance construction and its time suffix are shared by window.
        variance = variance.expand_as(counts).contiguous()
    peer_counts = (counts.sum(1, keepdim=True) - counts) / (group_size - 1)
    # Allow different current probabilities across trajectories. For a shared
    # fine gate this reduces to G/(G-1) times its discounted Bernoulli variance.
    difference_variance = variance + (variance.sum(1, keepdim=True) - variance) / (group_size - 1)**2
    tiny = torch.finfo(variance.dtype).tiny
    z = torch.where(difference_variance > 0,
                    (peer_counts - counts) / difference_variance.clamp_min(tiny).sqrt(), 0.)
    if normalization == "sign-mass":
        weights = torch.ones_like(advantage)
        for reward_sign in (1., -1.):
            # Our REINFORCE objective uses cost advantage = -reward advantage.
            subset = advantage * reward_sign < 0
            if eligible is not None:
                subset = subset & eligible[..., :-1]
            scaled = (reward_sign * z / temperature).masked_fill(
                ~subset, torch.finfo(z.dtype).min)
            exponential = (scaled - scaled.amax(1, keepdim=True)).exp() * subset
            mass = advantage.abs() * subset
            mass = mass / mass.amax(1, keepdim=True).clamp_min(tiny)
            reweight = exponential * mass.sum(1, keepdim=True) / (
                exponential * mass).sum(1, keepdim=True).clamp_min(tiny)
            weights = torch.where(subset, reweight, weights)
        return weights
    positive = advantage < 0
    if eligible is not None:
        positive = positive & eligible[..., :-1]
    scaled = (z / temperature).masked_fill(~positive, torch.finfo(z.dtype).min)
    exponential = (scaled - scaled.amax(1, keepdim=True)).exp() * positive
    if normalization == "mass":
        mass = (-advantage).clamp_min(0) * positive
        # A common scale cancels, keeping tiny positive advantages well scaled.
        mass = mass / mass.amax(1, keepdim=True).clamp_min(tiny)
        weights = exponential * mass.sum(1, keepdim=True) / (exponential * mass).sum(1, keepdim=True).clamp_min(tiny)
    else:
        weights = exponential * positive.sum(1, keepdim=True) / exponential.sum(1, keepdim=True).clamp_min(tiny)
    # No positives, one positive, and all-zero variance remain neutral.
    return torch.where(positive, weights, 1.)


def routing_loss(byte_costs, logits, actions, eligible=None, *, routing_decay=1.0, token_count_normalizer=None,
                 count_advantage_scale=0., prediction_advantage=None, count_modulated_advantage=False,
                 count_prior_probability=0., count_standardized_advantage=False, efficiency_temperature=8.,
                 efficiency_normalization="mean", optimize_shared_variance=False):
    """Time-aligned leave-one-out REINFORCE for [sequence, trajectory, time]."""
    if count_standardized_advantage and (count_modulated_advantage or count_prior_probability):
        raise ValueError("select either ratio or standardized count modulation")
    if (count_modulated_advantage or count_standardized_advantage) and (token_count_normalizer is not None or count_advantage_scale):
        raise ValueError("count modulation replaces additive token penalties")
    group_size, length = byte_costs.shape[1:]
    if prediction_advantage is None or token_count_normalizer is not None:
        costs = byte_costs.detach()
        if token_count_normalizer is not None:
            # The broadcast penalty is gate-specific, so its suffix stays separate.
            costs = costs + actions.sum(-1, keepdim=True) / (length * token_count_normalizer)
        prediction_advantage = _prediction_advantage(costs, routing_decay)
    future = prediction_advantage.detach()
    if count_standardized_advantage:
        future = future * standardized_efficiency_weights(
            future, logits, actions, eligible, routing_decay=routing_decay, temperature=efficiency_temperature,
            normalization=efficiency_normalization, optimize_shared_variance=optimize_shared_variance)
    if count_modulated_advantage:
        counts = actions.detach().float()
        if eligible is not None:
            counts = counts * eligible
        counts = _discounted_suffix(counts, routing_decay)[..., :-1]
        peers = (counts.sum(1, keepdim=True) - counts) / (group_size - 1)
        prior = 1.
        if count_prior_probability:
            horizon = _discounted_suffix(torch.ones_like(actions[:1, :1], dtype=torch.float32),
                                         routing_decay)[..., :-1]
            prior = prior + count_prior_probability * horizon
        ratio = (peers + prior) / (counts + prior)
        # Negative cost advantage is positive reward advantage. Keep the
        # existing 1/T policy-loss normalization; counts are raw discounted sums.
        future = future.clamp_max(0) * ratio + future.clamp_min(0)
    if count_advantage_scale:
        counts = actions.sum(-1, keepdim=True).float()
        relative_count = (counts - counts.mean(1, keepdim=True)) * (group_size / (group_size - 1))
        future = F.pad(future, (0, 1)) + relative_count * (count_advantage_scale / length)
    else:
        actions, logits = actions[..., :-1], logits[..., :-1]
        if eligible is not None:
            eligible = eligible[..., :-1]
    log_pi = F.logsigmoid(torch.where(actions, logits, -logits))
    if eligible is not None:
        log_pi = log_pi * eligible
    return (future * log_pi).sum(-1).mean()


def sample_emission_actions(probability, samples, flip_probability=None, deterministic_reference=False):
    """Consume an external full-group uniform draw; slot zero stays on-policy."""
    if deterministic_reference:
        if flip_probability is not None:raise ValueError("deterministic NTP requires independent RL sampling")
        return torch.cat((probability[:, :1] >= .5, samples[:, 1:] < probability[:, 1:]), dim=1)
    if flip_probability is None:
        return samples < probability
    base = samples[:, :1] < probability[:, :1]
    return torch.cat((base, base ^ (samples[:, 1:] < flip_probability)), dim=1)


def action_value_loss(byte_costs, utility, actions, eligible=None, *, routing_decay=1.,
                      loss_kind="mse", huber_delta=1.):
    """Regress shared [B,T] utility on detached, group-conditional returns.

    Costs are indexed by the byte scored, so action t receives costs t+1 onward.
    No length normalization or efficiency shaping is applied. The last action
    has no observed future target and is excluded. Original G multiplicities
    must already have been restored after route deduplication.
    """
    if (byte_costs.ndim != 3 or actions.shape != byte_costs.shape
            or utility.shape != (byte_costs.size(0), byte_costs.size(2))):
        raise ValueError("expected costs/actions [B,G,T] and shared utility [B,T]")
    if loss_kind not in ("mse", "huber"):
        raise ValueError("value loss must be mse or huber")
    if not 0 <= routing_decay <= 1 or not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("invalid value discount or Huber delta")
    with torch.no_grad():
        # A shared anchor cancels from Q(1)-Q(0), but prevents cancellation of
        # large common suffixes and gives exact zero for identical rewards.
        costs = byte_costs.detach().float()
        returns = -_discounted_suffix((costs - costs[:, :1])[..., 1:], routing_decay)
        valid = torch.ones_like(actions[..., :-1]) if eligible is None else eligible[..., :-1]
        emit = actions[..., :-1] & valid
        skip = ~actions[..., :-1] & valid
        n1, n0 = emit.sum(1), skip.sum(1)
        target = ((returns * emit).sum(1) / n1.clamp_min(1)
                  - (returns * skip).sum(1) / n0.clamp_min(1))
        compared = (n1 > 0) & (n0 > 0)
    prediction = utility[..., :-1].float()
    error = (0.5 * (prediction - target).square() if loss_kind == "mse" else
             F.huber_loss(prediction, target, reduction="none", delta=huber_delta))
    # Tensor-only zero-comparison handling also preserves zero gate gradients
    # for AdamW moments/decay and is safe inside CUDA graph capture.
    return torch.where(compared, error, 0.).sum() / compared.sum().clamp_min(1)


def interval_offsets(emit, count):
    """Return the start offset and each completed interval's exclusive end."""
    batch, routes, length = emit.shape
    completed = emit.cumsum(-1)
    ends = completed.new_zeros(batch, routes, count + 1)
    positions = torch.arange(1, length + 1, device=emit.device)
    ends.scatter_(2, torch.where(emit, completed, 0), torch.where(emit, positions, 0))
    return ends.cummax(dim=2).values


class RoutedByteModel(nn.Module):
    """Shared interval packing, routing credit, and byte objective."""

    def compile_byte_objective(self, *, fullgraph=False, dynamic=None):
        """Compile the dense byte projection and cross-entropy at fixed byte resolution."""
        objective = self._byte_objective
        if getattr(self, "deduplicate_routes", False) or getattr(self, "single_route_ntp", False):
            self._packed_byte_objective = torch.compile(
                objective, fullgraph=fullgraph, dynamic=True if dynamic is None else dynamic)
        self._byte_objective = torch.compile(objective, fullgraph=fullgraph, dynamic=dynamic)

    def _byte_objective(self, features, tokens):
        """Compute native next-byte logits and costs indexed by the bytes they score."""
        combined = (torch.cat(features, dim=-1) if self.scale_pool is None
                    else self.scale_pool(torch.stack(features, dim=-2)))
        # Keep final normalization in the same compile region as projection/CE.
        # Modules/parameter names remain unchanged for checkpoint compatibility.
        norm = getattr(self, 'post_norm', None)
        if norm is None:
            norm = getattr(self, 'out_norm', None)
        # Shift targets on the narrow byte axis, keeping logits contiguous.
        targets = F.pad(tokens[:, 1:], (0, 1), value=-100)[:, None].expand(combined.shape[:-1])
        if isinstance(norm, nn.RMSNorm) and isinstance(self.readout, nn.Linear) and self.readout.bias is None:
            from model.output_head import norm_linear_ce
            scores, next_costs = norm_linear_ce(combined, norm.weight, self.readout.weight,
                                                targets, norm.eps, return_logits=True)
        else:
            if norm is not None:
                combined = norm(combined)
            scores = self.readout(combined)
            next_costs = F.cross_entropy(scores.flatten(0, 2).float(), targets.reshape(-1),
                                         reduction="none").reshape_as(targets)
        # Before the first byte all features are zero and the head is bias-free.
        costs = F.pad(next_costs[..., :-1], (1, 0), value=math.log(256))
        return scores, costs

    def disable_emission_compilation(self):
        """Keep sampling, packing and the data-dependent token count in eager execution."""
        self._emit_intervals = torch.compiler.disable(self._emit_intervals)

    def policy_logits(self, raw):
        if getattr(self, "gate_policy_link", "sigmoid") == "asinh-sigmoid":
            return raw.float().asinh()
        if getattr(self, "gate_policy_link", "sigmoid") == "sinh-sigmoid":
            # Finite FP32 sinh/cosh even for saturated gates; probabilities
            # already round to 0/1 long before this overflow guard is reached.
            return raw.float().clamp(-80., 80.).sinh()
        return raw

    def policy_probability(self, utility):
        """Gate outputs are raw utilities for action-value, policy logits otherwise."""
        utility = self.policy_logits(utility)
        beta = getattr(self, "policy_temperature", 1.)
        return (utility if beta == 1. else utility / beta).sigmoid()

    def _emit_intervals(self, level, hidden, known, available, endpoints, native_valid, threshold=None, pool=True,
                        precomputed_logits=None):
        """Sample one gate, align its policy to raw bytes, and pack its completed intervals."""
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError("boundary masks must be boolean [batch, group, bytes]")
        native_logits = (self.gates[level](hidden).squeeze(-1).float() if precomputed_logits is None
                         else precomputed_logits.float())
        logits = native_logits.expand_as(native_valid)
        if known is None:
            if threshold is None:
                emit = sample_emission_actions(self.policy_probability(logits.detach()), torch.rand_like(logits),
                                               self.route_flip_probability if self.training else None,
                                               getattr(self, "deterministic_ntp_route", False) and self.training)
            else:
                emit = self.policy_probability(logits.detach()) >= threshold
        else:
            emit = known.gather(2, endpoints)
        emit = emit & native_valid
        if level == 0:
            raw_logits, raw_emit = logits, emit
        elif logits.size(2):
            index = (available.cumsum(-1) - 1).clamp_min(0)
            raw_logits = logits.gather(2, index)
            raw_emit = emit.gather(2, index) & available
        else:
            raw_logits = logits.new_zeros(available.shape)
            raw_emit = torch.zeros_like(available)
        policy = (raw_logits, raw_emit, available)

        if not pool:
            return policy, None, None, None

        return self._pack_intervals(level, hidden, emit, endpoints, available, policy)

    def _pack_intervals(self, level, hidden, emit, endpoints, available, policy, prepared=None, count=None):
        """Pool already sampled masks without reevaluating the gate or fine stage."""
        counts = emit.sum(-1)
        n = int(counts.max()) if count is None else count
        if not n:
            return policy, None, endpoints[:, :, :0], available[:, :, :0]

        offsets = interval_offsets(emit, n)
        pooled = self.pool_norms[level](self.pooling[level](hidden, offsets) if prepared is None else
                                              self.pooling[level].forward_prepared(prepared,offsets))
        sequence = pooled.flatten(0, 1)
        if sequence.is_cuda and self.pad_coarse:
            # Right padding reuses kernel shapes across sampled route lengths.
            sequence = F.pad(sequence, (0, 0, 0, (-n) % 256))
        endpoints = endpoints.gather(2, (offsets[..., 1:] - 1).clamp_min(0))
        native_valid = torch.arange(n, device=hidden.device) < counts[..., None]
        return policy, (sequence, pooled, counts), endpoints, native_valid

    def _inference_threshold(self, threshold):
        if threshold == "auto":
            return None if self.training else 0.5
        return threshold

    def _routing_objective(self, costs, policies):
        if getattr(self, "rl_objective", "reinforce") == "action-value":
            if len(policies) != 1:
                raise ValueError("action-value requires a shared fine gate in a two-scale hierarchy")
            utility, actions, eligible = policies[0]
            if self.value_exclude_reference:
                costs, actions, eligible = costs[:, 1:], actions[:, 1:], eligible[:, 1:]
            return action_value_loss(costs, utility[:, 0], actions, eligible,
                                     routing_decay=self.routing_decay,
                                     loss_kind=self.value_loss, huber_delta=self.value_huber_delta)
        if getattr(self, "route_exclude_reference", False):
            costs = costs[:, 1:]
            policies = [tuple(value[:, 1:] for value in policy) for policy in policies]
        policies = [(self.policy_logits(z), a, e) for z, a, e in policies]
        prediction_advantage = (None if self.token_count_normalizer is not None else
                                _prediction_advantage(costs, self.routing_decay))
        return sum(routing_loss(costs, *policy, routing_decay=self.routing_decay,
                                 token_count_normalizer=self.token_count_normalizer,
                                 count_advantage_scale=self.count_advantage_scale,
                                 prediction_advantage=prediction_advantage,
                                 count_modulated_advantage=getattr(self, "count_modulated_advantage", False),
                                 count_prior_probability=getattr(self, "count_prior_probability", 0.),
                                 count_standardized_advantage=getattr(self, "count_standardized_advantage", False),
                                 efficiency_temperature=getattr(self, "efficiency_temperature", 8.),
                                 efficiency_normalization=getattr(self, "efficiency_normalization", "mean"),
                                 optimize_shared_variance=getattr(self, "optimize_routes", False))
                    for policy in policies)

    def _route_observation_payload(self, policy, first):
        if getattr(self, 'training_observer', None) is None:
            return policy[1].new_empty(0, dtype=torch.int64)
        return torch.cat((policy[1].sum(-1).flatten(),policy[2].sum(-1).flatten(),first.flatten()))

    def _observe_route_metadata(self, policy, info, offset, level, rejected_flags, *, volume_only=False):
        observer=getattr(self,'training_observer',None)
        if observer is None:return
        b,g=policy[1].shape[:2];width=b*g
        values=info[offset:offset+3*width]
        if len(values)!=3*width:raise ValueError('missing routing telemetry metadata')
        arrays=[[[int(v) for v in values[k*width+i*g:k*width+(i+1)*g]] for i in range(b)] for k in range(3)]
        if volume_only:observer.volumes(level,*arrays,rejected_flags)
        else:observer.observe(level,*arrays,rejected_flags,getattr(self,'emission_ceiling',None) or 1.)

    def _ceiling_policy(self, policy, rejected=None):
        """Keep sampled policy for reporting/penalties; mask execution separately."""
        z, actions, eligible = policy
        ceiling = getattr(self, 'emission_ceiling', None)
        if ceiling is None or not self.training or not torch.is_grad_enabled():
            return policy, rejected
        over = (actions.sum(-1) > (eligible.sum(-1) * ceiling).floor()).any(1)
        rejected = over if rejected is None else rejected | over
        return (z, actions & ~rejected[:, None, None], eligible), rejected

    def _ceiling_decode(self, function, rows, rejected, length, *, scores=True):
        """Filter before adapter/capture; restore zeros for original loss denominator."""
        if rejected is None:
            return function(None)
        keep = (~rejected.index_select(0, rows)).nonzero().flatten()
        if keep.numel() == rows.numel():
            return function(None)
        cost = torch.zeros(rows.numel(), 1, length, device=rows.device)
        output = torch.zeros(rows.numel(), 1, length, 256, device=rows.device) if scores else None
        if keep.numel():
            value, losses = function(keep)
            cost = cost.index_copy(0, keep, losses.to(cost.dtype))
            if scores: output = output.index_copy(0, keep, value.to(output.dtype))
        return output, cost

    def _emission_penalty(self, policies):
        """Independent per-level rates; empty eligible windows contribute zero."""
        weights = getattr(self, 'lambda_emit_levels', None)
        if weights is None:
            weights = (self.lambda_emit,) * len(policies)
        if len(weights) != len(policies):
            raise ValueError("one emission penalty weight per policy required")
        terms = []
        for weight, (logits, _, eligible) in zip(weights, policies):
            probability = self.policy_probability(logits)
            if getattr(self, 'emit_penalty_power', 1) == 2:
                rate = (probability * eligible).sum((-2, -1)) / eligible.sum((-2, -1)).clamp_min(1)
                penalty = rate.square().mean()
            else:
                penalty = (probability * eligible).sum() / eligible.sum().clamp_min(1)
            terms.append(weight * penalty)
        return sum(terms)

    def _result(self, features, tokens, policies, coarse_loss=None, byte_objective=None, byte_loss=None, routing_objective=None,
                skip_routing=False, prediction_active=None):
        scores, costs = self._byte_objective(features, tokens) if byte_objective is None else byte_objective
        reported_byte = costs.mean()
        byte = reported_byte if byte_loss is None else byte_loss
        total = self.lambda_byte * byte
        route = byte.new_zeros(())
        # A single route (deterministic inference) has no peer baseline, so the
        # routing surrogate is skipped rather than computed over one sample.
        if policies and costs.size(1) > 1:
            objective = self._routing_objective if routing_objective is None else routing_objective
            if skip_routing:
                # The caller has proved identical deterministic route rewards
                # and routing statistics. Preserve connected zero gradients:
                # AdamW still needs to decay/update existing gate moments.
                route = sum(logits.sum() * 0 for logits, _, _ in policies)
            else:
                route = objective(costs, policies if prediction_active is None else
                                  [(z, a, e & prediction_active[:, None, None]) for z, a, e in policies])
            if coarse_loss is not None:
                total = total + self.lambda_coarse * coarse_loss
            total = total + self.lambda_route * route
            if self.lambda_emit:
                total = total + self._emission_penalty(policies)
            if getattr(self, "lambda_gate_confidence", 0.):
                excess = sum(((self.policy_logits(logits).abs() - self.gate_confidence_bound).relu().square() * eligible).sum()
                             for logits, _, eligible in (policies if prediction_active is None else
                                 [(z,a,e & prediction_active[:,None,None]) for z,a,e in policies]))
                opportunities = sum(eligible.sum() for _, _, eligible in policies)
                total = total + self.lambda_gate_confidence * excess / opportunities.clamp_min(1)
        if policies and costs.size(1) == 1 and prediction_active is not None:
            total = total + self._emission_penalty([
                (z,a,e & ~prediction_active[:,None,None]) for z,a,e in policies])
        return dict(loss=total, byte_loss=reported_byte, coarse_loss=coarse_loss,
                    route_loss=route, byte_costs=costs, logits=scores,
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(self.policy_probability(logit.detach()) * mask for logit, _, mask in policies),
                    eligible=tuple(mask for _, _, mask in policies))
