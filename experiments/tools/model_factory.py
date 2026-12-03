"""Construct supported architectures without changing parameter identities."""
import torch
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.architecture.pooling import POOLING_METHODS


def models(config, device):
    if torch.device(device).type == 'cuda':
        from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
        install_backend_lifetime_guards()
    models_by_name = {}
    compile_objective = getattr(config, "compile", False)
    for layers in config.layers_per_scale:
        if not layers or min(layers) < 1:
            raise ValueError("each scale must have positive depth")
        if len(layers) > 2:
            raise ValueError("the attention hierarchy supports one or two scales; three-scale training is retired")
        layer_widths = getattr(config, "layer_widths", None)
        coarse_width = getattr(config, "coarse_width", None)
        scale_widths=getattr(config,'scale_widths',None)
        if scale_widths is not None:
            if coarse_width is not None or len(scale_widths)!=len(layers) or scale_widths[0]!=config.width or len(layers)<2:
                raise ValueError('scale-widths must match hierarchy scales and start at width; cannot combine with coarse-width')
            if len(layers)==2:coarse_width=scale_widths[1]

        if coarse_width is not None and (len(layers) != 2 or layer_widths):
            raise ValueError("--coarse-width requires a two-scale hierarchy")
        name = "-".join(map(str, layers))
        if layer_widths:
            if tuple(layers) != (len(layer_widths),):
                raise ValueError("--layer-widths requires a matching single baseline depth")
            name += "-widths-" + "-".join(map(str, layer_widths))
        if coarse_width is not None:
            name += f"-widths-{config.width}-{coarse_width}"
        elif scale_widths is not None:
            name += '-widths-'+'-'.join(map(str,scale_widths))
        if name in models_by_name:
            raise ValueError(f"duplicate model specification {name}")
        if config.width % config.head_dim:
            raise ValueError("head dimension must divide width")
        constructor = AttentionHierarchy
        if layer_widths:
            from functools import partial
            from model.architecture.variable_width_attention import VariableWidthAttentionBaseline
            constructor = partial(VariableWidthAttentionBaseline, widths=layer_widths)
        extra={}
        if getattr(config,'layer_mixers',None):
            if not layer_widths:raise ValueError('layer-mixers requires a variable-width baseline')
            extra['layer_mixers']=config.layer_mixers
        model = constructor(
            layers, dim=config.width, heads=config.width // config.head_dim,
            window=getattr(config, "attention_window", 128), mlp_ratio=getattr(config, "mlp_ratio", 4),
            lambda_byte=config.lambda_byte, lambda_route=config.lambda_route,
            lambda_emit=getattr(config, "lambda_emit", 0.),
            lambda_emit_levels=getattr(config, "lambda_emit_levels", None),
            emission_ceiling=getattr(config, "emission_ceiling", None),
            lambda_gate_confidence=getattr(config, "lambda_gate_confidence", 0.),
            gate_confidence_bound=getattr(config, "gate_confidence_bound", 4.),
            init_emit_prob=getattr(config, "init_emit_prob", 0.2),
            coarse_dim=coarse_width,
            pooling_factory=POOLING_METHODS[getattr(config, "pooling", "mean-query-flex")],
            routing_decay=getattr(config, "routing_decay", 1.0),
            scale_integration=(getattr(config, "scale_integration", None) or "film"),
            post_depth=getattr(config, "post_fine_layers", 0),**extra).to(device)
        stage_mixers=getattr(config,'stage_mixers',None)
        if stage_mixers is not None:
            if getattr(config,'coarse_mixer','swa')!='swa':raise ValueError('choose stage-mixers or coarse-mixer, not both')
            from model.architecture.global_attention import configure_coarse_mixers
            configure_coarse_mixers(model,stage_mixers)
        elif getattr(config,'coarse_mixer','swa')=='global-rope':
            from model.architecture.global_attention import use_coarse_rope
            use_coarse_rope(model)
        if getattr(config, "scale_integration", None) in ("film", "co-modulation", "slot-flex") and getattr(model, "merge", None) is not None:
            model.merge.use_compile = bool(getattr(config, "compile", False))
        if getattr(config,"group_size",2) == 1 and config.lambda_route == 0:
            for gate in model.gates:gate.requires_grad_(False)
        # Reserve the input horizon once: compressed sequences cannot exceed it.
        # Dynamo treats module buffers as static; their CAPACITY must stay stable.
        from model.architecture.global_attention import GlobalAttention
        for attention in model.modules():
            if isinstance(attention, GlobalAttention):
                attention.prepare(getattr(config, 'length', 8192), device)
        # Execution choices remain separate from the model's learning objective.
        model.deduplicate_routes = getattr(config, "deduplicate_routes", True)
        model.optimize_routes = getattr(config, "optimize_routes", True)
        if getattr(config, "fused_regions", True):
            from model.runtime.fused_regions import enable_fused_regions
            enable_fused_regions(model)
        if compile_objective:
            model.compile_byte_objective()
        models_by_name[name] = model
    return models_by_name

