"""Construct supported architectures without changing parameter identities."""
import torch
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.architecture.pooling import POOLING_METHODS


def models(config, device):
    from experiments.tools.config import normalize_config
    config = normalize_config(config)
    if torch.device(device).type == 'cuda':
        from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
        install_backend_lifetime_guards()
    models_by_name = {}
    compile_objective = config.compile
    for layers in config.layers_per_scale:
        if not layers or min(layers) < 1:
            raise ValueError("each scale must have positive depth")
        if len(layers) > 3:
            raise ValueError("the attention hierarchy supports at most three scales")
        layer_widths = config.layer_widths
        coarse_width = config.coarse_width
        if coarse_width is not None and (len(layers) != 2 or layer_widths):
            raise ValueError("--coarse-width requires a two-scale hierarchy")
        name = "-".join(map(str, layers))
        if layer_widths:
            if tuple(layers) != (len(layer_widths),):
                raise ValueError("--layer-widths requires a matching single baseline depth")
            name += "-widths-" + "-".join(map(str, layer_widths))
        if coarse_width is not None:
            name += f"-widths-{config.width}-{coarse_width}"
        if config.width % config.head_dim:
            raise ValueError("head dimension must divide width")
        constructor = AttentionHierarchy
        if len(layers) == 3:
            from model.architecture.three_scale import ThreeScaleHierarchy
            constructor = ThreeScaleHierarchy
        if layer_widths:
            from functools import partial
            from model.architecture.variable_width_attention import VariableWidthAttentionBaseline
            constructor = partial(VariableWidthAttentionBaseline, widths=layer_widths)
        extra={}
        if len(layers) == 3:
            for field in ('scale_widths', 'scale_mixers', 'decoder_depths', 'routing_decays',
                          'lambda_emit_levels', 'lambda_gate_softplus_levels',
                          'lambda_gate_confidence_levels', 'emission_ceilings',
                          'latent_ntp_weights', 'latent_ntp_bottlenecks'):
                extra[field] = getattr(config, field)
            if config.scale_widths:
                name += '-widths-' + '-'.join(map(str, config.scale_widths))
        if config.layer_mixers:
            if not layer_widths:raise ValueError('layer-mixers requires a variable-width baseline')
            extra['layer_mixers']=config.layer_mixers
        if name in models_by_name:
            raise ValueError(f"duplicate model specification {name}")
        model = constructor(
            layers, dim=config.width, heads=config.width // config.head_dim,
            window=config.attention_window, mlp_ratio=config.mlp_ratio,
            lambda_byte=config.lambda_byte, lambda_route=config.lambda_route,
            lambda_emit=config.lambda_emit,
            lambda_gate_softplus=config.lambda_gate_softplus,
            gate_softplus_power=config.gate_softplus_power,
            emission_ceiling=config.emission_ceiling,
            lambda_gate_confidence=config.lambda_gate_confidence,
            gate_confidence_bound=config.gate_confidence_bound,
            init_emit_prob=config.init_emit_prob,
            coarse_dim=coarse_width, coarse_mixer=config.coarse_mixer,
            pooling_factory=POOLING_METHODS[config.pooling],
            routing_decay=config.routing_decay,
            scale_integration=config.scale_integration,
            post_depth=config.post_fine_layers, latent_ntp=config.latent_ntp,
            lambda_latent_ntp=config.lambda_latent_ntp, latent_ntp_bottleneck=config.latent_ntp_bottleneck, **extra).to(device)
        if config.scale_integration in ("film", "co-modulation", "slot-flex") and getattr(model, "merge", None) is not None:
            model.merge.use_compile = bool(config.compile)
        if hasattr(model, 'latent_predictor'):
            model.latent_predictor.use_compile = bool(config.compile)
        if len(layers) == 3:
            model.middle_merge.use_compile = bool(config.compile)
            for predictor in model.latent_predictors.values():
                predictor.use_compile = bool(config.compile)
        if config.group_size == 1 and config.lambda_route == 0:
            for gate in model.gates:gate.requires_grad_(False)
        # Reserve the input horizon once: compressed sequences cannot exceed it.
        # Dynamo treats module buffers as static; their CAPACITY must stay stable.
        if torch.device(device).type == 'cuda':
            from model.runtime.compilation import attention_resources
            attention_resources([model], config.length, device)
        # Execution choices remain separate from the model's learning objective.
        model.optimize_routes = config.optimize_routes
        if config.fused_regions:
            from model.runtime.compilation import enable_fused_regions
            enable_fused_regions(model)
        if compile_objective:
            model.compile_byte_objective()
        models_by_name[name] = model
    return models_by_name

