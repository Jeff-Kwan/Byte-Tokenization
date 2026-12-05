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


@torch.no_grad()
def ceiling_masks(actions,eligible,ceiling,rejected=None, *, mode='skip'):
    """Pure tensor execution ceiling; preserve original samples for the loss."""
    if ceiling is None:return actions,rejected
    budget=(eligible.sum(-1)*ceiling).floor()
    if mode == 'truncate':
        return actions & (actions.cumsum(-1) <= budget[...,None]),None
    over=(actions.sum(-1)>budget).any(1)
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
        combined = features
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

    def policy_probability(self, utility):
        return utility.sigmoid()

    def _emit_intervals(self, hidden, known, available, threshold=None, pool=True,
                        precomputed_logits=None):
        """Sample the byte gate and optionally pool its completed intervals."""
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError("boundary masks must be boolean [batch, group, bytes]")
        native_logits = (self.gates[0](hidden).squeeze(-1).float() if precomputed_logits is None
                         else precomputed_logits.float())
        logits = native_logits.expand_as(available)
        if known is None:
            probability = self.policy_probability(logits.detach())
            emit = (sample_emission_actions(probability, torch.rand_like(logits)) if threshold is None
                    else probability >= threshold)
        else:
            emit = known
        emit = emit & available
        policy = (logits, emit, available)
        return policy, self._pack_intervals(hidden, emit) if pool else None

    def _pack_intervals(self, hidden, emit):
        """Pool sampled completed patches without reevaluating encoder/gate."""
        counts = emit.sum(-1)
        count = int(counts.max())
        if not count:
            return None
        pooled = self.pool_norms[0](self.pooling[0](hidden, interval_offsets(emit, count)))
        return pooled

    def _inference_threshold(self, threshold):
        if threshold == "auto":
            return None if self.training else 0.5
        return threshold

    def _routing_objective(self, costs, policies):
        return sum(routing_loss(costs, *policy, routing_decay=self.routing_decay)
                   for policy in policies)

    def _emission_penalty(self, policies):
        """Per-window probability/softplus penalties, including rejected windows."""
        terms = []
        for logits, _, eligible in policies:
            count = eligible.sum((-2, -1)).clamp_min(1)
            if self.lambda_emit:
                rate = (self.policy_probability(logits) * eligible).sum((-2, -1)) / count
                terms.append(self.lambda_emit * rate.square().mean())
            if self.lambda_gate_softplus:
                mean = F.softplus(logits).masked_fill(~eligible, 0).sum((-2, -1)) / count
                terms.append(self.lambda_gate_softplus * mean.pow(self.gate_softplus_power).mean())
        return sum(terms)

    def _loss_terms(self, costs, policies, byte_loss=None, *, skip_routing=False, prediction_active=None):
        """Joint objective; reporting stays outside the differentiable region."""
        reported_byte = costs.mean()
        byte = reported_byte if byte_loss is None else byte_loss
        total = self.lambda_byte * byte
        route = byte.new_zeros(())
        # A single route (deterministic inference) has no peer baseline, so the
        # routing surrogate is skipped rather than computed over one sample.
        if policies and costs.size(1) > 1:
            if skip_routing:
                # The caller has proved identical deterministic route rewards
                # and routing statistics. Preserve connected zero gradients:
                # AdamW still needs to decay/update existing gate moments.
                route = sum(logits.sum() * 0 for logits, _, _ in policies)
            else:
                route = self._routing_objective(costs, policies if prediction_active is None else
                                  [(z, a, e & prediction_active[:, None, None]) for z, a, e in policies])
            total = total + self.lambda_route * route
            if self.lambda_emit or self.lambda_gate_softplus:
                total = total + self._emission_penalty(policies)
            if getattr(self, "lambda_gate_confidence", 0.):
                excess = sum(((logits.abs() - self.gate_confidence_bound).relu().square() * eligible).sum()
                             for logits, _, eligible in (policies if prediction_active is None else
                                 [(z,a,e & prediction_active[:,None,None]) for z,a,e in policies]))
                opportunities = sum(eligible.sum() for _, _, eligible in policies)
                total = total + self.lambda_gate_confidence * excess / opportunities.clamp_min(1)
        if policies and costs.size(1) == 1 and prediction_active is not None:
            total = total + self._emission_penalty([
                (z,a,e & ~prediction_active[:,None,None]) for z,a,e in policies])
        return total, route, reported_byte

    def _result(self, features, tokens, policies, byte_objective=None, byte_loss=None,
                skip_routing=False, prediction_active=None):
        scores, costs = (getattr(self, '_packed_byte_objective', self._byte_objective)(features, tokens)
                         if byte_objective is None else byte_objective)
        total, route, reported_byte = self._loss_terms(costs, policies, byte_loss,
            skip_routing=skip_routing, prediction_active=prediction_active)
        return dict(loss=total, byte_loss=reported_byte,
                    route_loss=route, byte_costs=costs, logits=scores,
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(self.policy_probability(logit.detach()) * mask for logit, _, mask in policies),
                    eligible=tuple(mask for _, _, mask in policies))
