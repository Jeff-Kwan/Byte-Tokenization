"""Pre-norm ALiBi attention/MLP scales with optional interval emission."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.architecture.emission import make_emission_gate
from model.architecture.local_attention import ALiBiLocalAttention
from model.architecture.pooling import FlexMeanQueryAttentionPool
from model.objective.routed import RoutedByteModel, interval_offsets
from model.architecture.scale_integration import make_scale_integration


class LocalAttentionBlock(nn.Module):
    """Two residual branches: normalized attention, then normalized SiLU MLP."""

    def __init__(self, dim=64, heads=2, window=128, mlp_ratio=4, *, mixer="swa"):
        super().__init__()
        if type(mlp_ratio) is not int or mlp_ratio < 1:
            raise ValueError("mlp_ratio must be a positive integer")
        self.fused_regions = False
        self.attention_norm = nn.RMSNorm(dim, eps=1e-5)
        if mixer == "swa":
            self.attention = ALiBiLocalAttention(dim, heads, window)
        elif mixer == "global-rope":
            from model.architecture.global_attention import GlobalAttention
            self.attention = GlobalAttention(dim, heads, "rope", backend="flash")
        else:
            raise ValueError("mixer must be swa or global-rope")
        self.mlp_norm = nn.RMSNorm(dim, eps=1e-5)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio, bias=False),
                                 nn.SiLU(), nn.Linear(dim * mlp_ratio, dim, bias=False))

    def forward(self, x):
        if self.fused_regions and x.is_cuda and not torch.compiler.is_compiling():
            # Resource construction is outside the arithmetic compiler and is
            # retained by the existing replay adapters for each captured shape.
            prepare=getattr(self.attention,'prepare',None)
            if prepare is not None:prepare(x.size(1),x.device)
            if getattr(self,'_compiled_forward',None) is None:
                from cuda_runtime.compile import CompiledMethod
                self._compiled_forward=CompiledMethod('_forward')
            return self._compiled_forward(self,x)
        return self._forward(x)

    def _forward(self, x):
        """The single block equation used by eager, compilation and replay."""
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class AttentionHierarchy(RoutedByteModel):
    """[2]: two byte blocks; [1,2]: byte block, emit/pool, two coarse blocks, modular merge.

    ``post_depth`` adds byte-resolution blocks after fusion, so fine compute can
    sit on both sides of the coarse stage instead of strictly before it.
    """

    coarse_bucket_size = 128

    def __init__(self, depths=(2,), dim=64, heads=2, window=128, mlp_ratio=4, *,
                 pooling_factory=FlexMeanQueryAttentionPool,
                 init_emit_prob=.5, routing_decay=.95, lambda_byte=1., lambda_route=1.,
                 coarse_dim=None, emission_ceiling=None, emission_ceiling_mode='skip',
                 lambda_emit=0., lambda_gate_confidence=0., gate_confidence_bound=4.,
                 lambda_gate_softplus=0., gate_softplus_power=1.,
                 scale_integration=None, post_depth=0, coarse_mixer="swa",
                 latent_ntp="none", lambda_latent_ntp=.1, latent_ntp_target="next"):
        super().__init__()
        if emission_ceiling is not None and (not math.isfinite(emission_ceiling) or not 0 < emission_ceiling <= 1):
            raise ValueError("emission ceiling must be in (0,1] or None")
        self.emission_ceiling = emission_ceiling
        if emission_ceiling_mode not in ('skip', 'truncate'):
            raise ValueError('emission ceiling mode must be skip or truncate')
        self.emission_ceiling_mode = emission_ceiling_mode
        if not depths or len(depths) > 2 or any(type(n) is not int or n < 1 for n in depths):
            raise ValueError("supply one or two positive scale depths")
        if type(post_depth) is not int or post_depth < 0:
            raise ValueError("post_depth must be a nonnegative integer")
        if post_depth and len(depths) < 2:
            raise ValueError("post-fusion blocks require a coarse scale")
        if not 0 < init_emit_prob < 1 or not 0 <= routing_decay <= 1:
            raise ValueError("invalid initial emission probability or routing decay")
        if not math.isfinite(gate_confidence_bound) or gate_confidence_bound < 0:
            raise ValueError("gate confidence bound must be finite and nonnegative")
        if any(not math.isfinite(w) or w < 0 for w in
               (lambda_byte, lambda_route, lambda_emit, lambda_gate_confidence, lambda_gate_softplus)):
            raise ValueError("loss weights must be finite and nonnegative")
        if not math.isfinite(gate_softplus_power) or gate_softplus_power < 1:
            raise ValueError('softplus penalty exponent must be finite and at least 1')
        self.lambda_gate_softplus = lambda_gate_softplus
        self.gate_softplus_power = gate_softplus_power
        self.lambda_gate_confidence = lambda_gate_confidence
        self.gate_confidence_bound = gate_confidence_bound
        self.lambda_byte, self.lambda_route, self.lambda_emit = lambda_byte, lambda_route, lambda_emit
        self.routing_decay = routing_decay
        if coarse_dim is not None and (len(depths) != 2 or type(coarse_dim) is not int or coarse_dim < 1 or coarse_dim % heads):
            raise ValueError("coarse_dim requires two scales and a positive width divisible by heads")
        self.coarse_dim = dim if coarse_dim is None else coarse_dim
        scale_dims = [dim] * len(depths)
        if len(depths) == 2: scale_dims[1] = self.coarse_dim
        self.embedding = nn.Embedding(256, dim)
        self.stages = nn.ModuleList(nn.Sequential(*(
            LocalAttentionBlock(width, heads, window, mlp_ratio,
                                mixer="swa" if level == 0 else coarse_mixer)
            for _ in range(depth))) for level, (width, depth) in enumerate(zip(scale_dims, depths)))
        self.out_norm = nn.RMSNorm(dim, eps=1e-5) if len(depths) == 1 else nn.Identity()
        scale_integration = scale_integration or "film"
        self.merge = make_scale_integration(dim, scale_integration, self.coarse_dim, heads=heads) if len(depths) > 1 else None
        self.post = (nn.Sequential(*(LocalAttentionBlock(dim, heads, window, mlp_ratio)
                                     for _ in range(post_depth))) if post_depth else None)
        self.post_norm = nn.RMSNorm(dim, eps=1e-5) if post_depth else None
        self.gates = nn.ModuleList(make_emission_gate(dim, init_emit_prob) for _ in depths[1:])
        pool_heads = {"heads": heads} if getattr(pooling_factory, "requires_heads", False) else {}
        self.pooling = nn.ModuleList(pooling_factory(dim, out_dim=scale_dims[i+1], **pool_heads)
                                     for i in range(len(self.gates)))
        self.pool_norms = nn.ModuleList(nn.RMSNorm(scale_dims[i+1], eps=1e-5) for i in range(len(self.gates)))
        self.optimize_routes = False
        self.readout = nn.Linear(dim, 256, bias=False)
        if latent_ntp_target not in ('next', 'residual'):
            raise ValueError('latent NTP target must be next or residual')
        if latent_ntp not in ('none', 'dense', 'low_rank'):
            raise ValueError('unknown latent NTP predictor')
        if not math.isfinite(lambda_latent_ntp) or lambda_latent_ntp < 0:
            raise ValueError('latent NTP weight must be finite and nonnegative')
        if latent_ntp != 'none' and len(depths) != 2:
            raise ValueError('latent NTP requires a two-scale hierarchy')
        self.lambda_latent_ntp = lambda_latent_ntp
        if latent_ntp != 'none':
            from model.objective.latent_ntp import LatentNTP
            self.latent_predictor = LatentNTP(self.coarse_dim, latent_ntp, target=latent_ntp_target)

    def forward(self, tokens, group_size=2, *, actions=None, ablate_coarse=False, stage_backbone=None,
                threshold="auto", valid_lengths=None):
        """Run one scale or a hierarchy.

        By default, training samples and eval uses threshold 0.5. Explicit
        ``threshold=None`` requests stochastic sampling even in eval mode.
        ``threshold`` emits deterministically where the gate probability reaches
        the threshold, so a single route can be evaluated without sampling.
        Optimized fixed-region replay is a joint ``loss.backward()``
        training backend. Only the joint loss remains differentiable; returned
        component losses, logits and probabilities are detached diagnostics.
        Partial-loss or logit-gradient probes should use the ordinary path.
        """
        threshold = self._inference_threshold(threshold)
        if tokens.ndim != 2 or not all(tokens.shape):
            raise ValueError("expected nonempty [batch, bytes] tokens")
        actions = (None,) * len(self.gates) if actions is None else actions
        if self.gates and group_size < 2 and self.lambda_route != 0 and all(action is None for action in actions) and threshold is None:
            raise ValueError("group routing requires at least two trajectories")
        if len(actions) != len(self.gates):
            raise ValueError("supply one replay mask per gate")
        tokens = tokens.long()
        batch, length = tokens.shape
        routes = group_size if self.gates else 1
        valid_available = None
        if valid_lengths is not None:
            if self.training and torch.is_grad_enabled():
                raise ValueError('valid_lengths is an evaluation-only contract')
            if valid_lengths.shape != (batch,):
                raise ValueError('one valid length per padded window required')
            valid_available = (torch.arange(length, device=tokens.device)[None, :] <
                               valid_lengths.to(tokens.device)[:, None])[:, None].expand(batch, routes, length)
        run_stage = (lambda index, x: self.stages[index](x)) if stage_backbone is None else stage_backbone
        encode = getattr(run_stage, 'encode', None)
        use_encode = (encode is not None and getattr(run_stage, 'selected', None) is not None
                      and self.optimize_routes and self.gates and (routes > 1 or self.lambda_route == 0)
                      and self.training and torch.is_grad_enabled())
        precomputed_logits = prepared = None
        if use_encode:
            fine, precomputed_logits, prepared = encode(tokens)
        else:
            fine = run_stage(0, self.embedding(tokens))[:, None]
        if self.gates and self.training and torch.is_grad_enabled():
            from model.runtime.routed_execution import routed_training
            return routed_training(self, tokens, fine, routes, actions[0], run_stage,
                                      ablate_coarse, threshold,
                                      prepared=prepared, precomputed_logits=precomputed_logits)
        if self.gates:
            available = (torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
                         if valid_available is None else valid_available)
            policy, intervals = self._emit_intervals(fine, actions[0], available, threshold=threshold)
            return self._hierarchy_result(tokens, fine, policy, intervals, run_stage, ablate_coarse)
        return self._result(fine, tokens, [])

    @classmethod
    def coarse_slots(cls, count, byte_length):
        """Pad causal coarse work without extending past the full-byte grid."""
        grid = cls.coarse_bucket_size
        return min((count + grid - 1) // grid * grid, (byte_length + grid - 1) // grid * grid)

    def encode_policy_level(self, level, tokens):
        """Deterministic byte encoder/gate; sampling is external."""
        if level != 0:
            raise ValueError("only the byte emission stage is supported")
        hidden = self.stages[0](self.embedding(tokens))[:, None]
        return hidden, self.gates[0](hidden).squeeze(-1).float()

    def _hierarchy_result(self, tokens, fine, policy, intervals, run_stage, ablate):
        """Full-group evaluation using every requested route."""
        batch, routes, _ = policy[1].shape
        if intervals is None:
            coarse = fine.new_empty(batch, routes, 0, self.coarse_dim)
        else:
            n = intervals.size(2)
            sequence = intervals.flatten(0, 1)
            # Causal right padding bounds compiled shapes to the 128-token grid.
            slots = self.coarse_slots(n, fine.size(2))
            sequence = F.pad(sequence, (0, 0, 0, slots - n))
            coarse = run_stage(1, sequence)[:, :n].unflatten(0, (batch, routes))
        fused = self.merge(fine, coarse, policy[1], ablate)
        if self.post is not None:
            fused = self.post(fused.flatten(0, 1)).unflatten(0, (batch, routes))
        return self._result(fused, tokens, [policy])

    def _packed_route_objective(self, tokens, fine, rows, masks, run_stage, ablate, *, slots=None, prepared=None, identity_rows=False, latent=None, fine_prepared=None, aligned=False):
        """Byte objective, plus optional per-window latent sums/counts on the NTP route."""
        n = int(masks.sum(-1).max()) if slots is None else slots
        latent = (self.training and torch.is_grad_enabled()) if latent is None else latent
        latent = latent and hasattr(self, 'latent_predictor')
        latent_stats = fine.new_zeros((rows.numel(), 2), dtype=torch.float32) if latent else None
        if n:
            ends = interval_offsets(masks[:, None], n)
            pool = self.pooling[0]
            pool_rows = None if identity_rows else rows
            pooled = (pool(fine, ends, rows=pool_rows) if prepared is None else
                      pool.forward_prepared(prepared, ends, rows=pool_rows))
            pooled = self.pool_norms[0](pooled)
            # Native execution supplies an already aligned capacity. Avoid a
            # redundant full pooled-state copy from padding by zero in that path.
            sequence = pooled[:, 0]
            if not aligned:
                padded = self.coarse_slots(n, fine.size(2))
                sequence = F.pad(sequence, (0, 0, 0, padded - n))
            coarse = run_stage(1, sequence)[:, None, :n]
            if latent and n >= 2:
                latent_stats = self.latent_predictor(coarse[:, 0], pooled[:, 0], masks.sum(-1))
        else:
            coarse = fine.new_empty(rows.numel(), 1, 0, self.coarse_dim)
        if fine_prepared is None:
            fused = self.merge(fine if identity_rows else fine.index_select(0, rows), coarse, masks[:, None], ablate)
        else:
            shared = fine_prepared if identity_rows else fine_prepared.index_select(0, rows)
            fused = self.merge.forward_prepared(shared, coarse, masks[:, None], ablate)
        if self.post is not None:
            fused = self.post(fused[:, 0])[:, None]
        objective = getattr(self, "_packed_byte_objective", self._byte_objective)
        output = objective(fused, tokens if identity_rows else tokens.index_select(0, rows))
        return (*output, latent_stats) if latent else output
