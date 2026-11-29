"""Pre-norm ALiBi attention/MLP scales with optional interval emission."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.emission import make_emission_gate
from model.local_attention import ALiBiLocalAttention
from model.pooling import ProjectedResidualAttentionPool
from model.routed import RoutedByteModel, count_advantage_weight
from model.scale_integration import make_scale_integration


class LocalAttentionBlock(nn.Module):
    """Two residual branches: normalized attention, then normalized SiLU MLP."""

    def __init__(self, dim=64, heads=2, window=128, mlp_ratio=4):
        super().__init__()
        if type(mlp_ratio) is not int or mlp_ratio < 1:
            raise ValueError("mlp_ratio must be a positive integer")
        self.attention_norm = nn.RMSNorm(dim, eps=1e-5)
        self.attention = ALiBiLocalAttention(dim, heads, window)
        self.mlp_norm = nn.RMSNorm(dim, eps=1e-5)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio, bias=False),
                                 nn.SiLU(), nn.Linear(dim * mlp_ratio, dim, bias=False))

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class AttentionHierarchy(RoutedByteModel):
    """[2]: two byte blocks; [1,2]: byte block, emit/pool, two coarse blocks, modular merge.

    ``post_depth`` adds byte-resolution blocks after fusion, so fine compute can
    sit on both sides of the coarse stage instead of strictly before it.
    """

    def __init__(self, depths=(2,), dim=64, heads=2, window=128, mlp_ratio=4, *,
                 pooling_factory=ProjectedResidualAttentionPool, emission_gate="mlp",
                 init_emit_prob=.5, routing_decay=.95, lambda_byte=1., lambda_route=1.,
                 lambda_count_advantage=None, lambda_emit=0., token_count_penalty=False,
                 count_modulated_advantage=False, count_horizon_prior=False,
                 count_standardized_advantage=True, efficiency_temperature=8.,
                 efficiency_normalization="sign-mass", scale_integration="film", post_depth=0):
        super().__init__()
        if not depths or len(depths) > 2 or any(type(n) is not int or n < 1 for n in depths):
            raise ValueError("supply one or two positive scale depths")
        if type(post_depth) is not int or post_depth < 0:
            raise ValueError("post_depth must be a nonnegative integer")
        if post_depth and len(depths) < 2:
            raise ValueError("post-fusion blocks require a coarse scale")
        if not 0 < init_emit_prob < 1 or not 0 <= routing_decay <= 1:
            raise ValueError("invalid initial emission probability or routing decay")
        if count_horizon_prior and not count_modulated_advantage:
            raise ValueError("horizon prior requires count modulation")
        if count_standardized_advantage and count_modulated_advantage:
            raise ValueError("select one efficiency modulation")
        if efficiency_normalization not in ("mean", "mass", "sign-mass") or (
                efficiency_normalization in ("mass", "sign-mass") and not count_standardized_advantage):
            raise ValueError("mass normalization requires standardized modulation")
        if not math.isfinite(efficiency_temperature) or efficiency_temperature <= 0:
            raise ValueError("efficiency temperature must be finite and positive")
        if count_modulated_advantage or count_standardized_advantage:
            if lambda_emit or token_count_penalty or lambda_count_advantage not in (None, 0):
                raise ValueError("efficiency modulation replaces additive penalties")
            lambda_count_advantage = 0.
        lambda_count_advantage = count_advantage_weight(lambda_count_advantage, lambda_emit, token_count_penalty)
        if any(not math.isfinite(w) or w < 0 for w in
               (lambda_byte, lambda_route, lambda_emit, lambda_count_advantage)):
            raise ValueError("loss weights must be finite and nonnegative")
        self.lambda_byte, self.lambda_route, self.lambda_emit = lambda_byte, lambda_route, lambda_emit
        self.routing_decay = routing_decay
        self.token_count_normalizer = init_emit_prob if token_count_penalty else None
        self.count_advantage_scale = lambda_count_advantage / init_emit_prob
        self.count_modulated_advantage = count_modulated_advantage
        self.count_prior_probability = init_emit_prob if count_horizon_prior else 0.
        self.count_standardized_advantage = count_standardized_advantage
        self.efficiency_temperature, self.efficiency_normalization = efficiency_temperature, efficiency_normalization
        self.embedding = nn.Embedding(256, dim)
        self.stages = nn.ModuleList(nn.Sequential(*(
            LocalAttentionBlock(dim, heads, window, mlp_ratio) for _ in range(depth))) for depth in depths)
        self.out_norm = nn.RMSNorm(dim, eps=1e-5) if len(depths) == 1 else nn.Identity()
        self.merge = make_scale_integration(dim, scale_integration) if len(depths) > 1 else None
        self.post = (nn.Sequential(*(LocalAttentionBlock(dim, heads, window, mlp_ratio)
                                     for _ in range(post_depth))) if post_depth else None)
        self.post_norm = nn.RMSNorm(dim, eps=1e-5) if post_depth else None
        self.gates = nn.ModuleList(make_emission_gate(dim, emission_gate, init_emit_prob) for _ in depths[1:])
        self.pooling = nn.ModuleList(pooling_factory(dim) for _ in self.gates)
        self.pool_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in self.gates)
        self.pad_coarse = False
        self.scale_pool = None
        self.readout = nn.Linear(dim, 256, bias=False)

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, stage_backbone=None,
                threshold=None):
        """Run one scale or a hierarchy.

        ``threshold`` emits deterministically where the gate probability reaches
        the threshold, so a single route can be evaluated without sampling.
        """
        if tokens.ndim != 2 or not all(tokens.shape):
            raise ValueError("expected nonempty [batch, bytes] tokens")
        actions = (None,) * len(self.gates) if actions is None else actions
        if self.gates and group_size < 2 and all(action is None for action in actions) and threshold is None:
            raise ValueError("group REINFORCE requires at least two trajectories")
        if len(actions) != len(self.gates):
            raise ValueError("supply one replay mask per gate")
        tokens = tokens.long()
        batch, length = tokens.shape
        routes = group_size if self.gates else 1
        run_stage = (lambda index, x: self.stages[index](x)) if stage_backbone is None else stage_backbone
        fine = run_stage(0, self.embedding(tokens))[:, None]
        features = [self.out_norm(fine)]
        policies = []
        if self.gates:
            available = torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
            endpoints = torch.arange(length, device=tokens.device).expand_as(available)
            policy, intervals, _, _ = self._emit_intervals(
                0, fine, actions[0], available, endpoints, available, threshold=threshold)
            policies.append(policy)
            if intervals is None:
                coarse = fine.new_empty(batch, routes, 0, fine.size(-1))
            else:
                sequence, pooled, _ = intervals
                n = pooled.size(2)
                # Bound compiled shapes to FlexAttention's 128-token block grid.
                # Right padding cannot affect valid prefixes under causal attention.
                sequence = F.pad(sequence, (0, 0, 0, (-n) % 128))
                coarse = run_stage(1, sequence)[:, :n].unflatten(0, (batch, routes))
            features = [self.merge(fine, coarse, policy[1], ablate_coarse)]
        if self.post is not None:
            # Byte-resolution blocks run per trajectory, after the route-wise fusion.
            fused = features[0].flatten(0, 1)
            features = [self.post_norm(self.post(fused)).unflatten(0, (batch, routes))]
        return self._result(features, tokens, policies)
