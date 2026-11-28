"""Causal convolutional byte stem and decoder around multiscale GDN blocks."""
import math

from torch import nn
import torch
from torch.nn import functional as F

from model.causal_conv import CausalConvBlock
from model.emission import make_emission_gate
from model.gdn import make_scale
from model.pooling import ProjectedResidualAttentionPool
from model.packed_gdn import packed_gdn
from model.routed import RoutedByteModel, count_advantage_weight


class HybridModel(RoutedByteModel):
    def __init__(self, depths, dim=64, head_dim=32, kernel_size=5, *,
                 pooling_factory=ProjectedResidualAttentionPool, emission_gate="mlp",
                 init_emit_prob=.25, routing_decay=.999, lambda_count_advantage=None,
                 lambda_byte=1., lambda_route=1., lambda_emit=0., token_count_penalty=False,
                 count_modulated_advantage=False, count_horizon_prior=False,
                 count_standardized_advantage=False, efficiency_temperature=8., efficiency_normalization="mean", pack_coarse=True):
        super().__init__()
        if not depths or depths[0] < 0 or any(n < 1 for n in depths[1:]) or not sum(depths):
            raise ValueError("supply GDN depths per scale; only the byte scale may have zero GDN blocks")
        if not 0 < init_emit_prob < 1:
            raise ValueError("init_emit_prob must be strictly between zero and one")
        if not 0 <= routing_decay <= 1:
            raise ValueError("routing_decay must be between zero and one")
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
        if any(not math.isfinite(weight) or weight < 0
               for weight in (lambda_byte, lambda_route, lambda_emit, lambda_count_advantage)):
            raise ValueError("loss weights must be finite and nonnegative")
        self.lambda_byte, self.lambda_route, self.routing_decay = lambda_byte, lambda_route, routing_decay
        self.lambda_emit = lambda_emit
        self.token_count_normalizer = init_emit_prob if token_count_penalty else None
        self.count_advantage_scale = lambda_count_advantage / init_emit_prob
        self.embedding = nn.Embedding(256, dim)
        self.stem = CausalConvBlock(dim, kernel_size)
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        for depth in depths:
            if depth:
                stage = make_scale(dim, head_dim, depth, continuous=True)
                self.norms.append(stage.norm)
                stage.norm = nn.Identity()
                self.stages.append(stage)
            else:
                self.norms.append(nn.RMSNorm(dim, eps=1e-5))
                self.stages.append(nn.Identity())
        self.gates = nn.ModuleList(make_emission_gate(dim, emission_gate, init_emit_prob) for _ in depths[1:])
        self.pooling = nn.ModuleList(pooling_factory(dim) for _ in self.gates)
        self.pool_norms = nn.ModuleList(nn.RMSNorm(dim, eps=1e-5) for _ in self.gates)
        self.pad_coarse = False
        self.pack_coarse = pack_coarse
        self.merge = nn.Linear(dim * len(depths), dim, bias=False)
        self.decoder = CausalConvBlock(dim, kernel_size)
        self.out_norm = nn.RMSNorm(dim, eps=1e-5)
        self.scale_pool = None
        self.readout = nn.Linear(dim, 256, bias=False)

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, hybrid_backbone=None):
        batch, length = tokens.shape
        routes = group_size if self.gates else 1
        actions = (None,) * len(self.gates) if actions is None else actions
        if len(actions) != len(self.gates):
            raise ValueError("supply one replay mask per gate")
        embedded = self.embedding(tokens.long())
        hidden = (self.stem(embedded) if hybrid_backbone is None else
                  hybrid_backbone("stem", self.stem, embedded))[:, None]
        available = torch.ones(batch, routes, length, device=tokens.device, dtype=torch.bool)
        endpoints = torch.arange(length, device=tokens.device).expand_as(available)
        valid = available
        features, policies = [], []
        for level, stage in enumerate(self.stages):
            if hidden.size(2) and not isinstance(stage, nn.Identity):
                shape = hidden.shape
                sequence = hidden.flatten(0, 1)
                if level and self.pack_coarse:
                    hidden = packed_gdn(stage, sequence, valid.sum(-1).flatten(),
                                        pad_to_multiple=sequence.size(0) * min(256, sequence.size(1))).reshape(shape)
                else:
                    hidden = (stage(inputs_embeds=sequence).last_hidden_state if hybrid_backbone is None else
                              hybrid_backbone(f"gdn_{level}", stage, sequence,
                                              coarse=level > 0, convolutional=False)).reshape(shape)
            if hidden.size(2):
                # The upstream readout norm also specializes kernels by flattened length.
                norm_input = (F.pad(hidden, (0, 0, 0, (-hidden.size(2)) % 256))
                              if level and hybrid_backbone is not None else hidden)
                feature = self.norms[level](norm_input)[:, :, :hidden.size(2)]
            else:
                feature = hidden
            if level:
                index = available.cumsum(-1)[..., None].expand(-1, -1, -1, hidden.size(-1))
                feature = F.pad(feature, (0, 0, 1, 0)).gather(2, index)
                if ablate_coarse:
                    feature = torch.zeros_like(feature)
            features.append(feature.expand(-1, routes, -1, -1))
            if level < len(actions):
                policy, intervals, endpoints, valid = self._emit_intervals(
                    level, hidden, actions[level], available, endpoints, valid)
                policies.append(policy)
                available = policy[1]
                hidden = intervals[1] if intervals else hidden.new_empty(batch, routes, 0, hidden.size(-1))
        merged = self.merge(torch.cat(features, dim=-1))
        sequence = merged.flatten(0, 1)
        decoded = (self.decoder(sequence) if hybrid_backbone is None else
                   hybrid_backbone("decoder", self.decoder, sequence)).unflatten(0, (batch, routes))
        return self._result([self.out_norm(decoded)], tokens.long(), policies)
