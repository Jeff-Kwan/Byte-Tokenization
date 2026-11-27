"""Two-scale byte predictor with sampled continuous-token boundaries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.gdn import make_scale


def routing_loss(byte_costs, logits, actions, eligible=None):
    """Time-aligned leave-one-out REINFORCE for [sequence, trajectory, time]."""
    group_size, length = byte_costs.shape[1:]
    if group_size < 2:
        raise ValueError("group REINFORCE requires at least two trajectories")
    # Center byte costs before the suffix sum to avoid subtracting large,
    # nearly equal returns. Both the baseline and the return are linear.
    costs = byte_costs.detach()
    relative = (costs - costs.mean(1, keepdim=True)) * (group_size / (group_size - 1))
    future = relative[..., 1:].flip((-1,)).cumsum(-1).flip((-1,)) / length
    log_pi = F.logsigmoid(torch.where(actions[..., :-1], logits[..., :-1], -logits[..., :-1]))
    if eligible is not None:
        log_pi = log_pi * eligible[..., :-1]
    return (future * log_pi).sum(-1).mean()


def pool_intervals(fine, actions, completed, max_groups):
    # Gather endpoints from a single prefix sum of fine states shared by
    # all routes. Row zero denotes the beginning of the byte sequence.
    batch, routes, length = actions.shape
    ends = completed.new_zeros(batch, routes, max_groups + 1)
    positions = torch.arange(1, length + 1, device=fine.device)
    ends.scatter_(2, torch.where(actions, completed, 0), torch.where(actions, positions, 0))
    ends = ends.cummax(dim=2).values  # padded coarse slots have zero length
    prefix = F.pad(fine.float().cumsum(dim=1), (0, 0, 1, 0))
    endpoints = prefix[torch.arange(batch, device=fine.device)[:, None, None], ends]
    means = endpoints.diff(dim=2) / ends.diff(dim=2).clamp_min(1).unsqueeze(-1)
    return means, ends[..., 1:]

class HierarchicalModel(nn.Module):
    """One shared byte GDN, sampled contiguous groups, and two causal coarse GDNs."""

    def __init__(self, dim, head_dim):
        super().__init__()
        self.fine = make_scale(dim, head_dim, 1)
        self.policy = nn.Linear(dim, 1)
        nn.init.zeros_(self.policy.weight)
        nn.init.constant_(self.policy.bias, math.log(0.2 / 0.8))
        self.pool_norm = nn.RMSNorm(dim, eps=1e-5)
        self.coarse = make_scale(dim, head_dim, 2, continuous=True)
        self.initial_prediction = nn.Parameter(torch.zeros(dim))
        self.predict = nn.Linear(dim, dim)
        self.readout = nn.Linear(2 * dim, 256)

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False):
        """Score [B,T] bytes, optionally replaying boolean [B,G,T] boundary masks."""
        if tokens.ndim != 2 or not all(tokens.shape) or group_size < 2:
            raise ValueError("expected nonempty [batch, time] bytes and group_size >= 2")
        batch, length = tokens.shape
        tokens = tokens.long()
        fine = self.fine(input_ids=tokens).last_hidden_state
        dim = fine.size(-1)
        logits = self.policy(fine).squeeze(-1).float()[:, None].expand(batch, group_size, length)
        probabilities = logits.detach().sigmoid()
        if actions is None:
            actions = torch.rand_like(probabilities) < probabilities
        elif actions.shape != logits.shape or actions.dtype != torch.bool:
            raise ValueError("actions must be a boolean [batch, group_size, time] tensor")

        completed = actions.cumsum(-1)
        counts = completed[..., -1]
        max_groups = int(counts.max())
        predictions = self.initial_prediction.expand(batch, group_size, 1, dim)
        coarse_loss = fine.new_zeros((), dtype=torch.float32)
        if max_groups:
            means, _ = pool_intervals(fine, actions, completed, max_groups)
            pooled = self.pool_norm(means)
            sequence = pooled.flatten(0, 1)
            if sequence.is_cuda:
                # Right padding shares kernel shapes across sampled route lengths.
                # Both GDNs are causal, so valid outputs cannot see the padding.
                padded_length = min(length, ((max_groups + 255) // 256) * 256)
                sequence = F.pad(sequence, (0, 0, 0, padded_length - max_groups))
            coarse = self.coarse(inputs_embeds=sequence).last_hidden_state[:, :max_groups]
            predicted = self.predict(coarse).reshape(batch, group_size, max_groups, dim)
            predictions = torch.cat((predictions, predicted), dim=2)
            valid = torch.arange(max_groups, device=tokens.device) < counts.unsqueeze(-1)
            errors = (predictions[:, :, :-1].float() - pooled.detach().float()).abs().mean(-1)
            coarse_loss = ((errors * valid).sum(-1) / counts.clamp_min(1)).mean()

        # To score x_t use h_(t-1) and the forecast after every group
        # completed through t-1. The initial readout sees h_0=0 and p_1.
        previous = F.pad(completed[..., :-1], (1, 0))
        context = predictions.gather(2, previous.unsqueeze(-1).expand(-1, -1, -1, dim))
        if ablate_coarse:
            context = torch.zeros_like(context)
        past = F.pad(fine[:, :-1], (0, 0, 1, 0))[:, None].expand_as(context)
        scores = self.readout(torch.cat((context, past), dim=-1)).float()
        targets = tokens[:, None].expand_as(actions)
        byte_costs = F.cross_entropy(scores.flatten(0, 2), targets.reshape(-1),
                                     reduction="none").reshape_as(actions)
        byte_loss = byte_costs.mean()
        route_loss = routing_loss(byte_costs, logits, actions)
        return dict(loss=byte_loss + coarse_loss + route_loss, byte_loss=byte_loss,
                    coarse_loss=coarse_loss, route_loss=route_loss, byte_costs=byte_costs,
                    actions=actions, probabilities=probabilities)


class StackedHierarchy(nn.Module):
    """Six GDN layers divided across two or three native token scales."""

    def __init__(self, dim=128, head_dim=32, layout="2-2-2"):
        super().__init__()
        if layout not in ("2-2-2", "3-3"):
            raise ValueError("expected 2-2-2 or 3-3")
        depths = tuple(map(int, layout.split("-")))
        self.scales = nn.ModuleList(make_scale(dim, head_dim, depth, continuous=i > 0)
                                    for i, depth in enumerate(depths))
        self.gates = nn.ModuleList(nn.Linear(dim, 1) for _ in depths[1:])
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, math.log(0.2 / 0.8))
        self.pool_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in depths[1:])
        self.forecasts = nn.ModuleList(nn.Linear(dim, dim) for _ in depths[1:])
        self.priors = nn.ParameterList(nn.Parameter(torch.zeros(dim)) for _ in depths[1:])
        self.read_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in depths)
        self.readout = nn.Linear(len(depths) * dim, 256)

    def forward(self, tokens, group_size=8, *, actions=None, upper_actions=None, ablate_coarse=False):
        batch, length = tokens.shape
        shape = (batch, group_size, length)
        hidden = self.scales[0](input_ids=tokens.long()).last_hidden_state
        dim = hidden.size(-1)
        fine = self.read_norms[0](hidden)
        features = [F.pad(fine[:, :-1], (0, 0, 1, 0))[:, None].expand(*shape, dim)]
        policies = []
        coarse_loss = hidden.new_zeros((), dtype=torch.float32)
        available = torch.ones(shape, dtype=torch.bool, device=tokens.device)
        # Raw positions of native token endpoints, for alignment and replay.
        endpoints = torch.arange(length, device=tokens.device).expand(shape)
        native_valid = available
        first_probs = None
        for level, gate in enumerate(self.gates):
            known = actions if level == 0 else upper_actions
            if known is not None and (known.shape != shape or known.dtype != torch.bool):
                raise ValueError("boundary masks must be boolean [batch, group, bytes]")
            logits = gate(hidden).squeeze(-1).float()
            if level == 0:
                logits = logits[:, None].expand(shape)
                first_probs = logits.detach().sigmoid()
            probs = logits.detach().sigmoid()
            emit = torch.rand_like(probs) < probs if known is None else known.gather(2, endpoints)
            emit = emit & native_valid
            native_count = emit.cumsum(-1)
            if level == 0:
                raw_logits, raw_emit = logits, emit
            else:
                indices = (available.cumsum(-1) - 1).clamp_min(0)
                if logits.size(-1):
                    raw_logits = logits.gather(2, indices)
                    raw_emit = available & emit.gather(2, indices)
                else:
                    raw_logits = features[0].new_zeros(shape)
                    raw_emit = torch.zeros_like(available)
            policies.append((raw_logits, raw_emit, available))
            available = raw_emit
            n = int(raw_emit.sum(-1).max())
            prior = self.priors[level].expand(batch, group_size, 1, dim)
            forecasts = prior
            if n:
                if level == 0:
                    means, ends = pool_intervals(hidden, emit, native_count, n)
                else:
                    means, ends = pool_intervals(hidden.flatten(0, 1), emit.reshape(-1, 1, emit.size(-1)),
                                                native_count.reshape(-1, 1, emit.size(-1)), n)
                    means = means.reshape(batch, group_size, n, dim)
                    ends = ends.reshape(batch, group_size, n)
                pooled = self.pool_norms[level](means)
                sequence = pooled.flatten(0, 1)
                if sequence.is_cuda:
                    sequence = F.pad(sequence, (0, 0, 0, (-n) % 256))
                hidden = self.scales[level+1](inputs_embeds=sequence).last_hidden_state[:, :n].reshape(batch, group_size, n, dim)
                forecasts = torch.cat((prior, self.forecasts[level](hidden)), 2)
                counts = emit.sum(-1)
                native_valid = torch.arange(n, device=tokens.device) < counts[..., None]
                errors = (forecasts[:, :, :-1] - pooled.detach()).float().abs().mean(-1)
                coarse_loss = coarse_loss + ((errors * native_valid).sum(-1) / counts.clamp_min(1)).mean()
                endpoints = endpoints.gather(2, (ends - 1).clamp_min(0))
            else:
                hidden = prior[:, :, :0]
                native_valid = available[:, :, :0]
                endpoints = endpoints[:, :, :0]
            latest = F.pad(raw_emit.cumsum(-1)[..., :-1], (1, 0))
            normalized = self.read_norms[level+1](forecasts)
            aligned = normalized.gather(2, latest[..., None].expand(*shape, dim))
            features.append(torch.zeros_like(aligned) if ablate_coarse else aligned)

        scores = self.readout(torch.cat(features, -1)).float()
        targets = tokens[:, None].expand(shape)
        costs = F.cross_entropy(scores.flatten(0, 2), targets.flatten(), reduction="none").reshape(shape)
        route = sum(routing_loss(costs, *policy) for policy in policies)
        byte = costs.mean()
        result = dict(loss=byte + coarse_loss + route, coarse_loss=coarse_loss, route_loss=route,
                      byte_loss=byte, byte_costs=costs, actions=policies[0][1], probabilities=first_probs)
        if len(policies) == 2:
            result["upper_actions"] = policies[1][1]
        return result
