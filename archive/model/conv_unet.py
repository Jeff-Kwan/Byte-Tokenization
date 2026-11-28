"""Causal byte convolutional U-Net with stochastic interval downsampling."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.causal_conv import CausalConvBlock
from model.emission import make_emission_gate
from model.pooling import ChannelWiseAttentionPool
from model.routed import count_advantage_weight, RoutedByteModel
from model.scale_integration import make_scale_integration


class ConvUNet(RoutedByteModel):
    """Depths follow execution order: encoders, bottleneck, then decoders."""

    def __init__(self, depths=(2, 2, 2), dim=64, kernel_size=5, *,
                 pooling_factory=ChannelWiseAttentionPool, emission_gate="mlp", lambda_emit=0., token_count_penalty=False, init_emit_prob=0.2, fixed_emit_stride=None,
                 lambda_byte=1., lambda_route=1., routing_decay=1., lambda_count_advantage=None,
                 count_modulated_advantage=False, count_horizon_prior=False,
                 count_standardized_advantage=False, efficiency_temperature=8., efficiency_normalization="mean", scale_integration="concat"):
        super().__init__()
        if not math.isfinite(lambda_emit) or lambda_emit < 0:
            raise ValueError("lambda_emit must be finite and nonnegative")
        if count_horizon_prior and not count_modulated_advantage:
            raise ValueError("count horizon prior requires count-modulated advantage")
        if not math.isfinite(efficiency_temperature) or efficiency_temperature <= 0:
            raise ValueError("efficiency temperature must be finite and positive")
        if count_standardized_advantage and (count_modulated_advantage or count_horizon_prior):
            raise ValueError("select either ratio or standardized count modulation")
        self.count_standardized_advantage = count_standardized_advantage
        if efficiency_normalization not in ("mean", "mass", "sign-mass"):
            raise ValueError("efficiency normalization must be mean, mass, or sign-mass")
        if efficiency_normalization in ("mass", "sign-mass") and not count_standardized_advantage:
            raise ValueError("mass normalization requires standardized count modulation")
        self.efficiency_normalization = efficiency_normalization
        self.efficiency_temperature = efficiency_temperature
        self.count_prior_probability = init_emit_prob if count_horizon_prior else 0.
        self.count_modulated_advantage = count_modulated_advantage
        if count_modulated_advantage or count_standardized_advantage:
            if lambda_emit or token_count_penalty or lambda_count_advantage not in (None, 0):
                raise ValueError("count modulation replaces additive token penalties")
            lambda_count_advantage = 0.
        lambda_count_advantage = count_advantage_weight(lambda_count_advantage, lambda_emit, token_count_penalty)
        if not math.isfinite(lambda_count_advantage) or lambda_count_advantage < 0:
            raise ValueError("lambda_count_advantage must be finite and nonnegative")
        self.count_advantage_scale = lambda_count_advantage / init_emit_prob if lambda_count_advantage else 0.
        self.lambda_emit = lambda_emit
        self.token_count_normalizer = init_emit_prob if token_count_penalty else None
        if scale_integration not in ("concat", "film"):
            raise ValueError("scale integration must be concat or film")
        self.scale_integration = scale_integration
        depths = tuple(depths)
        if len(depths) % 2 != 1 or any(type(n) is not int or n < 1 for n in depths):
            raise ValueError("supply an odd number of positive stage depths")
        if not 0 <= routing_decay <= 1 or any(not math.isfinite(w) or w < 0 for w in (lambda_byte, lambda_route)):
            raise ValueError("invalid routing decay or loss weight")
        self.lambda_byte, self.lambda_route, self.routing_decay = lambda_byte, lambda_route, routing_decay
        if fixed_emit_stride is not None and (type(fixed_emit_stride) is not int or fixed_emit_stride < 1):
            raise ValueError("fixed_emit_stride must be a positive integer")
        self.fixed_emit_stride = fixed_emit_stride
        self.pad_coarse = False
        levels = range(len(depths) // 2)
        self.embedding = nn.Embedding(256, dim)
        self.stages = nn.ModuleList(nn.Sequential(*(CausalConvBlock(dim, kernel_size) for _ in range(n)))
                                    for n in depths)
        self.gates = nn.ModuleList(make_emission_gate(dim, emission_gate, init_emit_prob) for _ in levels)
        if fixed_emit_stride is not None:
            self.gates.requires_grad_(False)
        self.pooling = nn.ModuleList(pooling_factory(dim) for _ in levels)
        self.pool_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in levels)
        self.fusions = nn.ModuleList(make_scale_integration(dim, scale_integration) for _ in levels)
        self.out_norm = nn.RMSNorm(dim, eps=1e-5)
        self.scale_pool = None
        self.readout = nn.Linear(dim, 256, bias=False)

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, stage_backbone=None):
        if tokens.ndim != 2 or not all(tokens.shape):
            raise ValueError("expected nonempty [batch, bytes] tokens")
        if self.gates and self.fixed_emit_stride is None and group_size < 2:
            raise ValueError("group REINFORCE requires at least two trajectories")
        actions = (None,) * len(self.gates) if actions is None else actions
        if len(actions) != len(self.gates):
            raise ValueError("supply one replay mask per gate")
        batch, length = tokens.shape
        routes = group_size if self.gates and self.fixed_emit_stride is None else 1
        tokens = tokens.long()
        def run_stage(index, sequence):
            if stage_backbone is None:
                return self.stages[index](sequence)
            return stage_backbone(index, sequence)

        hidden = run_stage(0, self.embedding(tokens))[:, None]
        available = torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
        valid = available
        endpoints = torch.arange(length, device=tokens.device).expand_as(valid)
        skips, policies = [], []
        for level, known in enumerate(actions):
            if self.fixed_emit_stride is None:
                policy, intervals, next_ends, next_valid = self._emit_intervals(
                    level, hidden, known, available, endpoints, valid)
                policies.append(policy)
                available = policy[1]
                closed = available.gather(2, endpoints) & valid if level else available
            else:
                if known is not None:
                    raise ValueError("fixed-emission models use their configured stride")
                positions = torch.arange(0, hidden.size(2), self.fixed_emit_stride, device=tokens.device)
                closed = torch.zeros_like(valid).index_fill_(2, positions, True)
                next_ends = endpoints.index_select(2, positions)
                emitted = torch.zeros_like(available).scatter_(2, next_ends, True)
                policies.append((None, emitted, available))
                available = emitted
                offsets = F.pad(positions + 1, (1, 0)).expand(batch, routes, -1)
                pooled = self.pool_norms[level](self.pooling[level](hidden, offsets))
                intervals = (pooled.flatten(0, 1), pooled, None)
                next_valid = torch.ones_like(next_ends, dtype=torch.bool)
            skips.append((hidden, closed))
            endpoints, valid = next_ends, next_valid
            if intervals is None:
                hidden = hidden.new_empty(batch, routes, 0, hidden.size(-1))
            else:
                sequence, _, _ = intervals
                hidden = run_stage(level + 1, sequence).unflatten(0, (batch, routes))
        for level in reversed(range(len(skips))):
            skip, closed = skips[level]
            if skip.size(2):
                merged = self.fusions[level](skip, hidden, closed, ablate_coarse)
                hidden = run_stage(len(self.stages) - level - 1, merged.flatten(0, 1)).unflatten(0, (batch, routes))
        if self.fixed_emit_stride is None:
            return self._result([self.out_norm(hidden)], tokens, policies)
        result = self._result([self.out_norm(hidden)], tokens, [])
        result["actions"] = tuple(mask for _, mask, _ in policies)
        result["eligible"] = tuple(valid for _, _, valid in policies)
        result["probabilities"] = tuple(mask.float() for mask in result["actions"])
        return result
