import math

import torch
from torch import nn
from torch.nn import functional as F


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


def routing_loss(byte_costs, logits, actions, eligible=None, *, routing_decay=1.0):
    """Time-aligned leave-one-out REINFORCE for [sequence, trajectory, time].

    Plain REINFORCE with the configured routing discount: the detached
    leave-one-out future byte-cost advantage multiplies the gate policy
    log-probability. Efficiency/token-count advantage shaping was pruned from
    the methodology, so no additional weighting remains.
    """
    future = _prediction_advantage(byte_costs.detach(), routing_decay).detach()
    actions, logits = actions[..., :-1], logits[..., :-1]
    if eligible is not None:
        eligible = eligible[..., :-1]
    log_pi = F.logsigmoid(torch.where(actions, logits, -logits))
    if eligible is not None:
        log_pi = log_pi * eligible
    return (future * log_pi).sum(-1).mean()


def sample_emission_actions(probability, samples):
    """Consume an external full-group uniform draw (independent on-policy REINFORCE)."""
    return samples < probability


def ceiling_masks(actions,eligible,ceiling,rejected=None):
    """Pure tensor execution ceiling; preserve original samples for the loss."""
    if ceiling is None:return actions,rejected
    over=(actions.sum(-1)>(eligible.sum(-1)*ceiling).floor()).any(1)
    rejected=over if rejected is None else rejected|over
    return actions & ~rejected[:,None,None],rejected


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
        """Compile the model's configured normalization, readout and byte CE."""
        from cuda_runtime.compile import CompiledMethod
        self._byte_objective_compiler=CompiledMethod('_byte_objective',fullgraph=fullgraph,
                                                     dynamic=True if dynamic is None else dynamic)
        self._packed_byte_objective=self._run_compiled_byte_objective

    def _run_compiled_byte_objective(self, features, tokens):
        return self._byte_objective_compiler(self,features,tokens)

    def _byte_objective(self, features, tokens):
        """One authoritative byte head; actual modules own normalization/projection."""
        combined = torch.cat(features, dim=-1)
        norm = getattr(self, 'post_norm', None)
        if norm is None:
            norm = getattr(self, 'out_norm', None)
        if norm is not None:
            combined = norm(combined)
        scores = self.readout(combined)
        targets = F.pad(tokens[:, 1:], (0, 1), value=-100)[:, None].expand(scores.shape[:-1])
        next_costs = F.cross_entropy(scores.reshape(-1,scores.shape[-1]).float(),
                                     targets.reshape(-1), reduction='none').reshape_as(targets)
        costs = F.pad(next_costs[..., :-1], (1, 0), value=math.log(256))
        return scores, costs

    def disable_emission_compilation(self):
        """Keep sampling, packing and the data-dependent token count in eager cuda_runtime."""
        self._emit_intervals = torch.compiler.disable(self._emit_intervals)

    def policy_logits(self, raw):
        """Gate logits feed the hardwired sigmoid policy link."""
        return raw

    def policy_probability(self, utility):
        return self.policy_logits(utility).sigmoid()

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
                emit = sample_emission_actions(self.policy_probability(logits.detach()), torch.rand_like(logits))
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
        return sum(routing_loss(costs, *policy, routing_decay=self.routing_decay)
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
        execution,rejected=ceiling_masks(actions,eligible,ceiling,rejected)
        return (z,execution,eligible),rejected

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
            rate = (probability * eligible).sum((-2, -1)) / eligible.sum((-2, -1)).clamp_min(1)
            penalty = rate.square().mean()
            terms.append(weight * penalty)
        return sum(terms)

    def _result(self, features, tokens, policies, byte_objective=None, byte_loss=None, routing_objective=None,
                skip_routing=False, prediction_active=None):
        scores, costs = (getattr(self,'_packed_byte_objective',self._byte_objective)(features,tokens)
                         if byte_objective is None else byte_objective)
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
        return dict(loss=total, byte_loss=reported_byte,
                    route_loss=route, byte_costs=costs, logits=scores,
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(self.policy_probability(logit.detach()) * mask for logit, _, mask in policies),
                    eligible=tuple(mask for _, _, mask in policies))
