"""Pre-norm ALiBi attention/MLP scales with optional interval emission."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.emission import make_emission_gate
from model.local_attention import ALiBiLocalAttention
from model.pooling import ProjectedResidualAttentionPool
from model.routed import RoutedByteModel, count_advantage_weight, interval_offsets
from model.scale_integration import make_scale_integration


class _RouteMetadataTransfer:
    """Per-model CUDA resources, rebuilt rather than copied with model weights."""

    def __init__(self, device=None, host=None, event=None):
        self.device, self.host, self.event = device, host, event

    def __deepcopy__(self, memo):
        result = type(self)()
        memo[id(self)] = result
        return result


class LocalAttentionBlock(nn.Module):
    """Two residual branches: normalized attention, then normalized SiLU MLP."""

    def __init__(self, dim=64, heads=2, window=128, mlp_ratio=4):
        super().__init__()
        if type(mlp_ratio) is not int or mlp_ratio < 1:
            raise ValueError("mlp_ratio must be a positive integer")
        self.fused_regions = False
        self.attention_norm = nn.RMSNorm(dim, eps=1e-5)
        self.attention = ALiBiLocalAttention(dim, heads, window)
        self.mlp_norm = nn.RMSNorm(dim, eps=1e-5)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio, bias=False),
                                 nn.SiLU(), nn.Linear(dim * mlp_ratio, dim, bias=False))

    def forward(self, x):
        if (getattr(self,'whole_byte_compile',False) and x.is_cuda
                and not torch.compiler.is_compiling()
                and self.attention.position_encoding=='alibi'
                and self.attention.qkv.bias is None and self.attention.out.bias is None):
            from model.fused_regions import compiled_byte_block
            self.attention.prepare(x.size(1),x.device)
            return compiled_byte_block(x,self.attention_norm.weight,
                self.attention.qkv.weight,self.attention.out.weight,self.mlp_norm.weight,
                self.mlp[0].weight,self.mlp[2].weight,
                self.attention_norm.eps,self.mlp_norm.eps,self.attention.block_mask,self.attention.slopes)
        if self.fused_regions and x.is_cuda:
            from model.fused_regions import compiled_norm, compiled_mlp_residual
            normalized = compiled_norm(x, self.attention_norm.weight,
                self.attention_norm.normalized_shape, self.attention_norm.eps)
            x = x + self.attention(normalized)
            return compiled_mlp_residual(x, self.mlp_norm.weight,
                self.mlp[0].weight, self.mlp[2].weight, self.mlp_norm.eps)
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
                 gate_weight_limit=4., coarse_dim=None, emission_ceiling=None,
                 lambda_count_advantage=None, lambda_emit=0., lambda_emit_levels=None, token_count_penalty=False, emit_penalty_power=1, lambda_gate_confidence=0., gate_confidence_bound=4.,
                 count_modulated_advantage=False, count_horizon_prior=False,
                 count_standardized_advantage=None, efficiency_temperature=8.,
                 efficiency_normalization="sign-mass", scale_integration=None, post_depth=0,
                 rl_objective="reinforce", policy_temperature=1., value_loss="mse", value_huber_delta=1.,
                 route_flip_probability=None, value_exclude_reference=False, route_exclude_reference=False, deterministic_ntp_route=False, gate_policy_link="sigmoid"):
        super().__init__()
        if emission_ceiling is not None and (not math.isfinite(emission_ceiling) or not 0 < emission_ceiling <= 1):
            raise ValueError("emission ceiling must be in (0,1] or None")
        self.emission_ceiling = emission_ceiling
        if not depths or len(depths) > 2 or any(type(n) is not int or n < 1 for n in depths):
            raise ValueError("supply one or two positive scale depths")
        if type(post_depth) is not int or post_depth < 0:
            raise ValueError("post_depth must be a nonnegative integer")
        if post_depth and len(depths) < 2:
            raise ValueError("post-fusion blocks require a coarse scale")
        if not 0 < init_emit_prob < 1 or not 0 <= routing_decay <= 1:
            raise ValueError("invalid initial emission probability or routing decay")
        emission_scales = getattr(self, 'emission_scale_count', len(depths) - 1)
        if lambda_emit_levels is not None:
            if len(lambda_emit_levels) != emission_scales:
                raise ValueError("one emission penalty weight per emission scale required")
            if any(not math.isfinite(w) or w < 0 for w in lambda_emit_levels):
                raise ValueError("emission penalty weights must be finite and nonnegative")
            lambda_emit = max(lambda_emit_levels, default=0.)
        self.lambda_emit_levels = tuple(lambda_emit_levels) if lambda_emit_levels is not None else None
        if rl_objective not in ("reinforce", "action-value"):
            raise ValueError("RL objective must be reinforce or action-value")
        if not math.isfinite(policy_temperature) or policy_temperature <= 0:
            raise ValueError("policy temperature must be finite and positive")
        if rl_objective == "reinforce" and policy_temperature != 1.:
            raise ValueError("policy temperature is currently configurable only for action-value")
        if value_loss not in ("mse", "huber") or not math.isfinite(value_huber_delta) or value_huber_delta <= 0:
            raise ValueError("invalid value regression loss or Huber delta")
        if count_standardized_advantage is None:
            count_standardized_advantage = rl_objective == "reinforce"
        if rl_objective == "action-value":
            if (lambda_emit or token_count_penalty or lambda_count_advantage not in (None, 0)
                    or count_modulated_advantage or count_standardized_advantage or count_horizon_prior):
                raise ValueError("action-value uses predictive returns only; disable efficiency terms")
            lambda_count_advantage = 0.
        if route_flip_probability is not None:
            if (not math.isfinite(route_flip_probability) or not 0 <= route_flip_probability <= 1):
                raise ValueError("route flip probability must be in [0,1]")
        if value_exclude_reference and (rl_objective != "action-value" or route_flip_probability is None):
            raise ValueError("excluding reference requires action-value correlated sampling")
        if deterministic_ntp_route and (rl_objective != "reinforce" or route_flip_probability is not None or emission_gate != "linear"):
            raise ValueError("deterministic NTP requires independent REINFORCE with a linear gate")
        self.deterministic_ntp_route = deterministic_ntp_route
        if route_exclude_reference and (rl_objective != "reinforce" or (route_flip_probability is None and not deterministic_ntp_route)):
            raise ValueError("route reference exclusion requires correlated REINFORCE")
        if gate_policy_link not in ("sigmoid", "sinh-sigmoid", "asinh-sigmoid"):
            raise ValueError("invalid gate policy link")
        if gate_policy_link != "sigmoid" and rl_objective != "reinforce":
            raise ValueError("transformed policy links currently require REINFORCE")
        self.gate_policy_link = gate_policy_link
        self.route_exclude_reference = route_exclude_reference
        self.value_exclude_reference = value_exclude_reference
        self.route_flip_probability = route_flip_probability
        self.rl_objective, self.policy_temperature = rl_objective, policy_temperature
        self.value_loss, self.value_huber_delta = value_loss, value_huber_delta
        if count_horizon_prior and not count_modulated_advantage:
            raise ValueError("horizon prior requires count modulation")
        if count_standardized_advantage and count_modulated_advantage:
            raise ValueError("select one efficiency modulation")
        if efficiency_normalization not in ("mean", "mass", "sign-mass") or (rl_objective == "reinforce" and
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
               (lambda_byte, lambda_route, lambda_emit, lambda_count_advantage, lambda_gate_confidence)):
            raise ValueError("loss weights must be finite and nonnegative")
        if emit_penalty_power not in (1, 2):
            raise ValueError("emit_penalty_power must be 1 or 2")
        if not math.isfinite(gate_confidence_bound) or gate_confidence_bound < 0:
            raise ValueError("gate confidence bound must be finite and nonnegative")
        self.lambda_gate_confidence = lambda_gate_confidence
        self.gate_confidence_bound = gate_confidence_bound
        self.emit_penalty_power = emit_penalty_power
        self.lambda_byte, self.lambda_route, self.lambda_emit = lambda_byte, lambda_route, lambda_emit
        self.routing_decay = routing_decay
        self.token_count_normalizer = init_emit_prob if token_count_penalty else None
        self.count_advantage_scale = lambda_count_advantage / init_emit_prob
        self.count_modulated_advantage = count_modulated_advantage
        self.count_prior_probability = init_emit_prob if count_horizon_prior else 0.
        self.count_standardized_advantage = count_standardized_advantage
        self.efficiency_temperature, self.efficiency_normalization = efficiency_temperature, efficiency_normalization
        if coarse_dim is not None and (len(depths) != 2 or type(coarse_dim) is not int or coarse_dim < 1 or coarse_dim % heads):
            raise ValueError("coarse_dim requires two scales and a positive width divisible by heads")
        self.coarse_dim = dim if coarse_dim is None else coarse_dim
        scale_dims = [dim] * len(depths)
        if len(depths) == 2: scale_dims[1] = self.coarse_dim
        self.embedding = nn.Embedding(256, dim)
        self.stages = nn.ModuleList(nn.Sequential(*(
            LocalAttentionBlock(width, heads, window, mlp_ratio) for _ in range(depth))) for width, depth in zip(scale_dims, depths))
        self.out_norm = nn.RMSNorm(dim, eps=1e-5) if len(depths) == 1 else nn.Identity()
        scale_integration = scale_integration or ("concat" if self.coarse_dim != dim else "film")
        self.merge = make_scale_integration(dim, scale_integration, self.coarse_dim, heads=heads) if len(depths) > 1 else None
        self.post = (nn.Sequential(*(LocalAttentionBlock(dim, heads, window, mlp_ratio)
                                     for _ in range(post_depth))) if post_depth else None)
        self.post_norm = nn.RMSNorm(dim, eps=1e-5) if post_depth else None
        self.gates = nn.ModuleList(make_emission_gate(dim, emission_gate, init_emit_prob,
                                  weight_limit=gate_weight_limit) for _ in depths[1:])
        # Keep p0 unchanged when the head predicts utility rather than logits.
        with torch.no_grad():
            for gate in self.gates:
                output = gate if isinstance(gate, nn.Linear) else gate[-1]
                output.bias.mul_(policy_temperature)
                if gate_policy_link == "sinh-sigmoid":
                    output.bias.copy_(output.bias.asinh())
                elif gate_policy_link == "asinh-sigmoid":
                    output.bias.copy_(output.bias.sinh())
        pool_heads = {"heads": heads} if getattr(pooling_factory, "requires_heads", False) else {}
        if self.coarse_dim != dim:
            if not isinstance(pooling_factory, type) or not issubclass(pooling_factory, ProjectedResidualAttentionPool):
                raise ValueError("unequal scale widths require a projected attention pooling factory")
            self.pooling = nn.ModuleList([pooling_factory(dim, out_dim=self.coarse_dim, **pool_heads)])
        else:
            self.pooling = nn.ModuleList(pooling_factory(dim, **pool_heads) for _ in self.gates)
        self.pool_norms = nn.ModuleList(nn.RMSNorm(scale_dims[i+1], eps=1e-5) for i in range(len(self.gates)))
        self.deduplicate_routes = False
        self.single_route_ntp = False
        self.optimize_routes = False
        self.pad_coarse = False
        self.scale_pool = None
        self.readout = nn.Linear(dim, 256, bias=False)

    def forward(self, tokens, group_size=8, *, actions=None, ablate_coarse=False, stage_backbone=None,
                threshold="auto", deduplicate=None):
        """Run one scale or a hierarchy.

        By default, training samples and eval uses threshold 0.5. Explicit
        ``threshold=None`` requests stochastic sampling even in eval mode.
        ``threshold`` emits deterministically where the gate probability reaches
        the threshold, so a single route can be evaluated without sampling.
        ``deduplicate`` overrides the configured exact route deduplication flag.
        Optimized selected/upstream replay is a joint ``loss.backward()``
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
        run_stage = (lambda index, x: self.stages[index](x)) if stage_backbone is None else stage_backbone
        encode = getattr(run_stage, 'encode', None)
        use_encode = (encode is not None and getattr(run_stage, 'selected', None) is not None
                      and self.optimize_routes and self.gates and (routes > 1 or self.lambda_route == 0)
                      and self.single_route_ntp and self.training and torch.is_grad_enabled())
        precomputed_logits = prepared = None
        if use_encode:
            fine, precomputed_logits, prepared = encode(tokens)
        else:
            fine = run_stage(0, self.embedding(tokens))[:, None]
        use_dedup = self.deduplicate_routes if deduplicate is None else deduplicate
        if self.gates and self.single_route_ntp and self.training and torch.is_grad_enabled():
            return self._split_result(tokens, fine, routes, actions[0], run_stage,
                                      ablate_coarse, threshold, use_dedup,
                                      prepared=prepared, precomputed_logits=precomputed_logits)
        if self.gates and self.training and torch.is_grad_enabled() and self.emission_ceiling is not None:
            available = torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
            endpoints = torch.arange(length, device=tokens.device).expand_as(available)
            policy, _, _, _ = self._emit_intervals(0, fine, actions[0], available, endpoints, available,
                                                  threshold=threshold, pool=False)
            _, rejected = self._ceiling_policy(policy)
            skip_any=False
            if rejected is not None:
                if getattr(self,'training_observer',None) is not None:
                    from model.route_dedup import route_layout
                    first,_,_=route_layout(policy[1],use_dedup)
                    metadata=torch.cat((rejected.to(torch.int64),self._route_observation_payload(policy,first)))
                    # Replaces the existing native .any() scalar host read.
                    info=metadata.tolist()
                    self._observe_route_metadata(policy,info,batch,0,info[:batch])
                    skip_any=any(info[:batch])
                else:skip_any=bool(rejected.any())
            if skip_any:
                keep = (~rejected).nonzero().flatten()
                costs = fine.new_zeros(batch, routes, length)
                if keep.numel():
                    partial = self._deduplicated_result(tokens.index_select(0,keep), fine.index_select(0,keep),
                        routes, policy[1].index_select(0,keep), run_stage, ablate_coarse, threshold)
                    costs = costs.index_copy(0,keep,partial['byte_costs'])
                result = self._result([],tokens,[policy],byte_objective=(None,costs),prediction_active=~rejected)
                result['prediction_active'] = ~rejected
                result['prediction_windows'] = keep.numel()
                return result
            actions = (policy[1],)
        if self.gates and use_dedup:
            return self._deduplicated_result(tokens, fine, routes, actions[0], run_stage, ablate_coarse, threshold)
        if self.gates:
            available = torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
            endpoints = torch.arange(length, device=tokens.device).expand_as(available)
            policy, intervals, _, _ = self._emit_intervals(
                0, fine, actions[0], available, endpoints, available, threshold=threshold)
            return self._hierarchy_result(tokens, fine, policy, intervals, run_stage, ablate_coarse)
        return self._result([fine], tokens, [])

    @staticmethod
    def coarse_slots(count, byte_length, grid=128):
        """Pad causal coarse work without extending past the full-byte grid."""
        return min((count + grid - 1) // grid * grid, (byte_length + 127) // 128 * 128)

    def encode_policy_level(self,level,value,rows=None,masks=None,slots=None,prepared=None):
        """Deterministic encoder/gate; sampling and representatives are external."""
        if level==0:
            hidden=self.stages[0](self.embedding(value))[:,None]
        else:
            from model.routed import interval_offsets
            offsets=interval_offsets(masks[:,None],slots)
            pool=self.pooling[level-1]
            pooled=(pool.forward_prepared(prepared,offsets,rows=rows) if prepared else
                    pool(value,offsets,rows=rows))
            pooled=self.pool_norms[level-1](pooled)
            hidden=self.stages[level](pooled[:,0])[:,None]
        return hidden,self.gates[level](hidden).squeeze(-1).float()

    def _hierarchy_result(self, tokens, fine, policy, intervals, run_stage, ablate):
        """Original full-group execution, also used when no duplicates are found."""
        batch, routes, _ = policy[1].shape
        if intervals is None:
            coarse = fine.new_empty(batch, routes, 0, self.coarse_dim)
        else:
            sequence, pooled, _ = intervals
            n = pooled.size(2)
            # Causal right padding bounds compiled shapes to the 128-token grid.
            slots = self.coarse_slots(n, fine.size(2), getattr(run_stage, "coarse_bucket_size", 128))
            sequence = F.pad(sequence, (0, 0, 0, slots - n))
            coarse = run_stage(1, sequence)[:, :n].unflatten(0, (batch, routes))
        fused = self.merge(fine, coarse, policy[1], ablate)
        if self.post is not None:
            fused = self._decode_post(fused.flatten(0, 1), run_stage).unflatten(0, (batch, routes))
        return self._result([fused], tokens, [policy], routing_objective=getattr(run_stage, "routing", None))

    def _decode_post(self, sequence, run_stage):
        replay = getattr(run_stage, "post", None)
        return replay(sequence) if replay is not None else self.post(sequence)

    def _deduplicated_result(self, tokens, fine, routes, actions, run_stage, ablate, threshold):
        from model.route_dedup import unique_routes
        batch, length = tokens.shape
        available = torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device)
        endpoints = torch.arange(length, device=tokens.device).expand_as(available)
        policy, _, _, _ = self._emit_intervals(
            0, fine, actions, available, endpoints, available, threshold=threshold, pool=False)
        rows, masks, inverse = unique_routes(policy[1])
        if rows is None:
            _, intervals, _, _ = self._pack_intervals(0, fine, policy[1], endpoints, available, policy)
            result = self._hierarchy_result(tokens, fine, policy, intervals, run_stage, ablate)
            result["unique_routes"] = batch * routes
            result["dedup_fallback"] = True
            return result
        scores, costs = self._packed_route_objective(tokens, fine, rows, masks, run_stage, ablate)
        # Restore the original G samples AFTER cross-entropy. Autograd sums each
        # representative's multiplicities; routing sees the unchanged LOO group.
        scores = scores[:, 0].index_select(0, inverse).unflatten(0, (batch, routes))
        costs = costs[:, 0].index_select(0, inverse).unflatten(0, (batch, routes))
        result = self._result([], tokens, [policy], byte_objective=(scores, costs),
                              routing_objective=getattr(run_stage, "routing", None))
        result["unique_routes"] = rows.numel()
        return result

    def _packed_route_objective(self, tokens, fine, rows, masks, run_stage, ablate, *, slots=None, prepared=None, identity_rows=False):
        """Score a packed set of routes, sharing byte projections by window."""
        n = int(masks.sum(-1).max()) if slots is None else slots
        if n:
            ends = interval_offsets(masks[:, None], n)
            pool = self.pooling[0]
            pool_rows = None if identity_rows else rows
            pooled = (pool(fine, ends, rows=pool_rows) if prepared is None else
                      pool.forward_prepared(prepared, ends, rows=pool_rows))
            pooled = self.pool_norms[0](pooled)
            padded = self.coarse_slots(n, fine.size(2), getattr(run_stage, "coarse_bucket_size", 128))
            sequence = F.pad(pooled[:, 0], (0, 0, 0, padded - n))
            coarse = run_stage(1, sequence)[:, None, :n]
        else:
            coarse = fine.new_empty(rows.numel(), 1, 0, self.coarse_dim)
        fused = self.merge(fine if identity_rows else fine.index_select(0, rows), coarse, masks[:, None], ablate)
        if self.post is not None:
            fused = self._decode_post(fused[:, 0], run_stage)[:, None]
        objective = getattr(self, "_packed_byte_objective", self._byte_objective)
        return objective([fused], tokens if identity_rows else tokens.index_select(0, rows))

    def _split_result(self, tokens, fine, routes, actions, run_stage, ablate, threshold, dedup,
                      *, prepared=None, precomputed_logits=None):
        """Differentiate slot zero's byte loss; retain the full group for routing.

        Training logits contain only slot zero. Byte costs and reported byte_loss
        retain the full group. Evaluation uses the ordinary full-group path.
        """
        from model.route_dedup import first_occurrences
        batch, length = tokens.shape
        available = (torch.ones(batch, 1, length, dtype=torch.bool, device=tokens.device).expand(batch, routes, length)
                     if self.optimize_routes else
                     torch.ones(batch, routes, length, dtype=torch.bool, device=tokens.device))
        layout = getattr(run_stage, 'layout', None) if self.optimize_routes and precomputed_logits is not None else None
        metadata = None
        if layout is not None:
            policy, first, compact, metadata = layout(precomputed_logits, available, actions, threshold, dedup)
        else:
            endpoints = torch.arange(length, device=tokens.device).expand_as(available)
            policy, _, _, _ = self._emit_intervals(
                0, fine, actions, available, endpoints, available, threshold=threshold, pool=False,
                precomputed_logits=precomputed_logits)
        original_policy = policy
        policy, rejected = self._ceiling_policy(policy)
        if rejected is not None:
            metadata = None  # execution layout excludes rejected groups
        masks = policy[1]
        rows = torch.arange(batch, device=tokens.device)
        pool = self.pooling[0]
        optimized = self.optimize_routes
        if optimized:
            from model.route_dedup import route_layout
            with torch.no_grad():
                if metadata is None:
                    first, compact, metadata = route_layout(masks, dedup)
                if masks.is_cuda:
                    # One reusable pinned transfer. The event precedes pooling
                    # preparation in the stream, so preparation may run while
                    # the host waits only for route metadata.
                    if rejected is not None:
                        metadata = torch.cat((metadata, rejected.to(metadata.dtype)))
                    metadata = torch.cat((metadata,self._route_observation_payload(original_policy,first)))
                    device = masks.device
                    cached = getattr(self, '_route_metadata_transfer', None)
                    if cached is None or cached.device != device or cached.host.numel() != metadata.numel():
                        cached = _RouteMetadataTransfer(
                            device, torch.empty(metadata.numel(), dtype=metadata.dtype, pin_memory=True), torch.cuda.Event())
                        self._route_metadata_transfer = cached
                    host, event = cached.host, cached.event
                    host.copy_(metadata, non_blocking=True)
                    event.record(torch.cuda.current_stream(device))
        if prepared is None:
            preparer = getattr(run_stage, 'prepare_pool', None) if self.optimize_routes else None
            prepared = preparer(fine) if preparer is not None else (pool.prepare(fine) if hasattr(pool, "prepare") else None)
        # MeanPool prepares one tensor; projected pools prepare a tuple.
        if isinstance(prepared, torch.Tensor):
            prepared = (prepared,)
        flags = [False]*batch
        if optimized:
            if masks.is_cuda:
                event.synchronize()
                info = host.tolist()
                reward_count, selected_n, reward_n = info[:3]
                flags=info[3:3+batch] if rejected is not None else [False]*batch
                offset=3+(batch if rejected is not None else 0)
                self._observe_route_metadata(original_policy,info,offset,0,flags)
                if rejected is not None and not any(flags): rejected = None
            else:
                flags=[bool(v) for v in rejected.tolist()] if rejected is not None else [False]*batch
                observation=torch.cat((metadata,self._route_observation_payload(original_policy,first))).tolist()
                reward_count, selected_n, reward_n=observation[:3]
                self._observe_route_metadata(original_policy,observation,3,0,flags)
                if rejected is not None and not any(flags): rejected = None
            remaining = compact[:reward_count]
        if not optimized and getattr(self,'training_observer',None) is not None:
            first=first_occurrences(masks) if dedup else torch.arange(routes,device=masks.device).expand(batch,-1)
            head=rejected.to(torch.int64) if rejected is not None else torch.zeros(batch,dtype=torch.int64,device=masks.device)
            info=torch.cat((head,self._route_observation_payload(original_policy,first))).tolist()
            flags=info[:batch];self._observe_route_metadata(original_policy,info,batch,0,flags)
            if rejected is not None and not any(flags):rejected=None
        elif not optimized and rejected is not None and not bool(rejected.any()): rejected = None
        def selected_call(keep):
            selected_rows = rows if keep is None else rows.index_select(0, keep)
            selected_masks = masks[:, 0] if keep is None else masks[:, 0].index_select(0, keep)
            replay = getattr(run_stage, 'selected', None) if optimized else None
            options = dict(emission_count=selected_n, identity_rows=keep is None) if optimized else {}
            if replay is not None:
                return replay(tokens, fine, selected_rows, selected_masks, ablate, prepared, **options)
            return self._packed_route_objective(tokens, fine, selected_rows, selected_masks, run_stage, ablate,
                prepared=prepared, slots=selected_n if optimized else None, identity_rows=keep is None)
        scores, selected_costs = self._ceiling_decode(selected_call, rows, rejected, length)
        # Slot zero is an original iid sample, preserving multiplicity-weighted
        # sampling even when its mask has duplicates elsewhere in the group.
        with torch.no_grad():
            if not optimized:
                indices = torch.arange(routes, device=tokens.device).expand(batch, -1)
                first = first_occurrences(masks) if dedup else indices
                remaining = ((first == indices) & (indices > 0)).flatten().nonzero().flatten()
                table = selected_costs.new_empty(batch * routes, length)
                table[rows * routes] = selected_costs[:, 0].detach()
            reward_costs = None
            if remaining.numel():
                reward_rows = remaining // routes
                reward_masks = masks.flatten(0, 1).index_select(0, remaining)
                reward_prepared = None if prepared is None else tuple(x.detach() for x in prepared)
                reward_replay = getattr(run_stage, "reward", None)
                def reward_call(keep):
                    rr = reward_rows if keep is None else reward_rows.index_select(0, keep)
                    rm = reward_masks if keep is None else reward_masks.index_select(0, keep)
                    if reward_replay is None:
                        return self._packed_route_objective(tokens, fine.detach(), rr, rm, run_stage, ablate,
                            prepared=reward_prepared, slots=reward_n if optimized else None)
                    options = dict(emission_count=reward_n) if optimized else {}
                    return None, reward_replay(tokens, fine.detach(), rr, rm, ablate, reward_prepared,
                        max_rows=batch * (routes - 1), **options)
                _, reward_costs = self._ceiling_decode(reward_call, reward_rows, rejected, length, scores=False)
                if not optimized:
                    table[remaining] = reward_costs[:, 0]
            if optimized:
                from model.route_dedup import restore_route_costs
                costs = restore_route_costs(selected_costs, reward_costs, first, compact)
            else:
                inverse = (first + rows[:, None] * routes).flatten()
                costs = table.index_select(0, inverse).unflatten(0, (batch, routes))
        result_builder = getattr(run_stage, 'result', None) if optimized and rejected is None else None
        if result_builder is not None:
            result = result_builder(scores, selected_costs, costs, [original_policy], remaining.numel() == 0)
        else:
            ntp_loss = selected_costs.mean()
            result = self._result([], tokens, [original_policy], byte_objective=(scores, costs),
                                  prediction_active=None if rejected is None else ~rejected, byte_loss=ntp_loss, routing_objective=getattr(run_stage, "routing", None),
                                  skip_routing=optimized and remaining.numel() == 0)
            result["ntp_loss"] = ntp_loss
        result["prediction_active"] = None if rejected is None else ~rejected
        result["prediction_windows"] = batch - sum(flags) if optimized or getattr(self,'training_observer',None) is not None else (batch if rejected is None else batch-int(rejected.sum()))
        result["unique_routes"] = batch + remaining.numel() - (0 if rejected is None else rejected.sum() + rejected.index_select(0, remaining // routes).sum())
        return result
