"""Byte prediction with any number of causal Gated DeltaNet scales."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.gdn import make_scale
from model.pooling import ChannelWiseAttentionPool, MeanPool


def routing_loss(byte_costs, logits, actions, eligible=None, *, routing_decay=1.0):
    """Time-aligned leave-one-out REINFORCE for [sequence, trajectory, time]."""
    group_size, length = byte_costs.shape[1:]
    if group_size < 2:
        raise ValueError("group REINFORCE requires at least two trajectories")
    # Center byte costs before the suffix sum to avoid subtracting large,
    # nearly equal returns. Both the baseline and the return are linear.
    costs = byte_costs.detach()
    relative = (costs - costs.mean(1, keepdim=True)) * (group_size / (group_size - 1))
    future = relative[..., 1:]
    if routing_decay == 1.0:
        future = future.flip((-1,)).cumsum(-1).flip((-1,))
    elif routing_decay:
        # Combine adjacent discounted spans in logarithmically many parallel steps.
        span = 1
        while span < future.size(-1):
            tail = future[..., :-span] + routing_decay**span * future[..., span:]
            future = torch.cat((tail, future[..., -span:]), dim=-1)
            span *= 2
    future = future / length
    log_pi = F.logsigmoid(torch.where(actions[..., :-1], logits[..., :-1], -logits[..., :-1]))
    if eligible is not None:
        log_pi = log_pi * eligible[..., :-1]
    return (future * log_pi).sum(-1).mean()


def interval_offsets(emit, count):
    """Return the start offset and each completed interval's exclusive end."""
    batch, routes, length = emit.shape
    completed = emit.cumsum(-1)
    ends = completed.new_zeros(batch, routes, count + 1)
    positions = torch.arange(1, length + 1, device=emit.device)
    ends.scatter_(2, torch.where(emit, completed, 0), torch.where(emit, positions, 0))
    return ends.cummax(dim=2).values


class HierarchicalModel(nn.Module):
    """One upstream GDN backbone per scale, with a gate between adjacent scales."""

    def __init__(self, layers_per_scale, dim=128, head_dim=32, *,
                 lambda_byte=1.0, lambda_coarse=1.0, lambda_route=1.0, routing_decay=1.0, pooling_factory=MeanPool,
                 readout_pooling="concat", coarse_objective="l1"):
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (lambda_byte, lambda_coarse, lambda_route)):
            raise ValueError("loss weights must be finite and nonnegative")
        if not 0 <= routing_decay <= 1:
            raise ValueError("routing_decay must be between zero and one")
        self.routing_decay = routing_decay
        if coarse_objective not in ("l1", "cosine"):
            raise ValueError("unknown coarse objective")
        self.coarse_objective = coarse_objective
        self.lambda_byte = lambda_byte
        self.lambda_coarse = lambda_coarse
        self.lambda_route = lambda_route
        self.layers_per_scale = tuple(layers_per_scale)
        if not self.layers_per_scale or any(type(n) is not int or n < 1 for n in self.layers_per_scale):
            raise ValueError("layers_per_scale must be a nonempty sequence of positive integers")
        self.scales = nn.ModuleList(make_scale(dim, head_dim, depth, continuous=i > 0)
                                    for i, depth in enumerate(self.layers_per_scale))
        transitions = range(len(self.scales) - 1)
        self.gates = nn.ModuleList(nn.Linear(dim, 1) for _ in transitions)
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, math.log(0.2 / 0.8))
        self.pooling = nn.ModuleList(pooling_factory(dim) for _ in transitions)
        self.pool_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in transitions)
        self.forecasts = nn.ModuleList(nn.Linear(dim, dim) for _ in transitions)
        self.forecast_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in transitions)
        # The fine readout already has the upstream backbone's final RMSNorm.
        if readout_pooling not in ("concat", "channel-attention"):
            raise ValueError("unknown readout pooling method")
        self.scale_pool = (ChannelWiseAttentionPool(dim)
                           if readout_pooling == "channel-attention" and len(self.scales) > 1 else None)
        width = dim if self.scale_pool is not None else len(self.scales) * dim
        self.readout = nn.Linear(width, 256, bias=False)
        nn.init.normal_(self.readout.weight, std=self.scales[0].config.initializer_range)

    def compile_byte_objective(self, *, fullgraph=False, dynamic=None):
        """Compile the dense byte projection and cross-entropy at fixed byte resolution."""
        self._byte_objective = torch.compile(self._byte_objective, fullgraph=fullgraph, dynamic=dynamic)

    def _byte_objective(self, features, tokens):
        """Compute native next-byte logits and costs indexed by the bytes they score."""
        combined = (torch.cat(features, dim=-1) if self.scale_pool is None
                    else self.scale_pool(torch.stack(features, dim=-2)))
        scores = self.readout(combined)
        # Shift targets on the narrow byte axis, keeping the full logits contiguous.
        targets = F.pad(tokens[:, 1:], (0, 1), value=-100)[:, None].expand(scores.shape[:-1])
        next_costs = F.cross_entropy(scores.flatten(0, 2).float(), targets.reshape(-1),
                                     reduction="none").reshape_as(targets)
        # Before the first byte all features are zero and the head is bias-free.
        costs = F.pad(next_costs[..., :-1], (1, 0), value=math.log(256))
        return scores, costs

    def disable_emission_compilation(self):
        """Keep sampling, packing and the data-dependent token count in eager execution."""
        self._emit_intervals = torch.compiler.disable(self._emit_intervals)

    def _emit_intervals(self, level, hidden, known, available, endpoints, native_valid):
        """Sample one gate, align its policy to raw bytes, and pack its completed intervals."""
        if known is not None and (known.shape != available.shape or known.dtype != torch.bool):
            raise ValueError("boundary masks must be boolean [batch, group, bytes]")
        logits = self.gates[level](hidden).squeeze(-1).float().expand_as(native_valid)
        if known is None:
            emit = torch.rand_like(logits) < logits.detach().sigmoid()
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

        counts = emit.sum(-1)
        n = int(counts.max())
        if not n:
            return policy, None, endpoints[:, :, :0], available[:, :, :0]

        offsets = interval_offsets(emit, n)
        pooled = self.pool_norms[level](self.pooling[level](hidden, offsets))
        sequence = pooled.flatten(0, 1)
        if sequence.is_cuda:
            # Right padding reuses kernel shapes across sampled route lengths.
            sequence = F.pad(sequence, (0, 0, 0, (-n) % 256))
        endpoints = endpoints.gather(2, (offsets[..., 1:] - 1).clamp_min(0))
        native_valid = torch.arange(n, device=hidden.device) < counts[..., None]
        return policy, (sequence, pooled, counts), endpoints, native_valid

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, byte_backbone=None,
                coarse_backbone=None):
        """Return next-byte logits and input-aligned costs; gate masks use raw byte positions."""
        if tokens.ndim != 2 or not all(tokens.shape):
            raise ValueError("expected nonempty [batch, bytes] tokens")
        if self.gates and group_size < 2:
            raise ValueError("group REINFORCE requires at least two trajectories")
        if actions is None:
            actions = (None,) * len(self.gates)
        if not isinstance(actions, (tuple, list)) or len(actions) != len(self.gates):
            raise ValueError("supply one replay mask per gate")

        tokens = tokens.long()
        batch, length = tokens.shape
        routes = group_size if self.gates else 1
        shape = (batch, routes, length)
        fine = (self.scales[0](input_ids=tokens).last_hidden_state if byte_backbone is None
                else byte_backbone(tokens))
        hidden = fine[:, None]
        dim = hidden.size(-1)
        features = [hidden.expand(batch, routes, length, dim)]
        coarse_loss = hidden.new_zeros((), dtype=torch.float32)
        policies = []
        available = torch.ones(shape, dtype=torch.bool, device=tokens.device)
        # Map each valid native token back to the raw byte where it arrived.
        endpoints = torch.arange(length, device=tokens.device).expand(shape)
        native_valid = available
        for level, known in enumerate(actions):
            policy, intervals, endpoints, native_valid = self._emit_intervals(
                level, hidden, known, available, endpoints, native_valid)
            policies.append(policy)
            available = policy[1]
            if intervals is not None:
                sequence, pooled, counts = intervals
                n = pooled.size(2)
                native = (self.scales[level + 1](inputs_embeds=sequence).last_hidden_state
                          if coarse_backbone is None else coarse_backbone(level + 1, sequence))
                hidden = native[:, :n].reshape(batch, routes, n, dim)
                forecasts = self.forecasts[level](hidden)
                prediction = forecasts[:, :, :-1]
                target = pooled[:, :, 1:].detach()
                if self.coarse_objective == "cosine":
                    errors = 1 - F.cosine_similarity(prediction.float(), target.float(), dim=-1, eps=1e-8)
                else:
                    errors = (prediction - target).float().abs().mean(-1)
                coarse_loss = coarse_loss + ((errors * native_valid[:, :, 1:]).sum(-1) / (counts - 1).clamp_min(1)).mean()
            else:
                hidden = hidden.new_empty(batch, routes, 0, dim)
                forecasts = hidden
            latest = available.cumsum(-1)
            normalized = F.pad(self.forecast_norms[level](forecasts), (0, 0, 1, 0))
            aligned = normalized.gather(2, latest[..., None].expand(-1, -1, -1, dim))
            features.append(torch.zeros_like(aligned) if ablate_coarse else aligned)

        scores, costs = self._byte_objective(features, tokens)
        byte = costs.mean()
        total = self.lambda_byte * byte
        route = byte.new_zeros(())
        if policies:
            route = sum(routing_loss(costs, *policy, routing_decay=self.routing_decay) for policy in policies)
            total = total + self.lambda_coarse * coarse_loss + self.lambda_route * route
        return dict(loss=total, byte_loss=byte, coarse_loss=coarse_loss,
                    route_loss=route, byte_costs=costs, logits=scores,
                    actions=tuple(action for _, action, _ in policies),
                    probabilities=tuple(logit.detach().sigmoid() * mask for logit, _, mask in policies),
                    eligible=tuple(mask for _, _, mask in policies))
