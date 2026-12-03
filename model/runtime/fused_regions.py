"""Model compilation configuration; equations stay in each model module."""

def enable_fused_regions(model):
    """Compile real block/pool methods without selecting alternate equations."""
    from model.architecture.attention_hierarchy import LocalAttentionBlock
    from model.architecture.pooling import MeanQueryAttentionPool
    for module in model.modules():
        if isinstance(module,LocalAttentionBlock):
            module.fused_regions=True
            # Retire stale flags from older in-memory model objects, too.
            module.__dict__.pop('whole_byte_compile',None)
            module.__dict__.pop('whole_global_compile',None)
        if isinstance(module,MeanQueryAttentionPool):
            module.compile_preparation=True
    return model
