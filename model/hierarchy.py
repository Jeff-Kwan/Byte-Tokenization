"""Byte prediction with any number of causal Gated DeltaNet scales."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.emission import make_emission_gate
from model.gdn import make_scale
from model.pooling import ChannelWiseAttentionPool, MeanPool
from model.routed import count_advantage_weight, RoutedByteModel, interval_offsets, routing_loss


class HierarchicalModel(RoutedByteModel):
    """One upstream GDN backbone per scale, with a gate between adjacent scales."""

    def __init__(self, layers_per_scale, dim=128, head_dim=32, *,
                 lambda_byte=1.0, lambda_coarse=0.0, lambda_route=1.0, routing_decay=1.0, pooling_factory=MeanPool,
                 readout_pooling="concat", coarse_objective="l1", emission_gate="linear", lambda_emit=0., token_count_penalty=False, init_emit_prob=0.2, lambda_count_advantage=None):
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (lambda_byte, lambda_coarse, lambda_route)):
            raise ValueError("loss weights must be finite and nonnegative")
        if not 0 <= routing_decay <= 1:
            raise ValueError("routing_decay must be between zero and one")
        if not math.isfinite(lambda_emit) or lambda_emit < 0:
            raise ValueError("lambda_emit must be finite and nonnegative")
        lambda_count_advantage = count_advantage_weight(lambda_count_advantage, lambda_emit, token_count_penalty)
        if not math.isfinite(lambda_count_advantage) or lambda_count_advantage < 0:
            raise ValueError("lambda_count_advantage must be finite and nonnegative")
        self.count_advantage_scale = lambda_count_advantage / init_emit_prob if lambda_count_advantage else 0.
        self.lambda_emit = lambda_emit
        self.token_count_normalizer = init_emit_prob if token_count_penalty else None
        self.pad_coarse = True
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
        self.gates = nn.ModuleList(make_emission_gate(dim, emission_gate, init_emit_prob) for _ in transitions)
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

        return self._result(features, tokens, policies, coarse_loss)
