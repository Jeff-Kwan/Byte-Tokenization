# Architecture

Model computations shared by eager, compiled and replayed execution.

| Module | Responsibility |
| --- | --- |
| `attention_hierarchy.py` | Hierarchy composition and transformer blocks |
| `variable_width_attention.py` | Baselines with varying layer widths |
| `local_attention.py` | Sliding-window attention |
| `global_attention.py` | Global causal attention and index RoPE |
| `emission.py` | Emission gate heads |
| `pooling.py` | Patch pooling |
| `scale_integration.py` | FiLM, co-modulation and fusion construction |
| `slot_fusion.py` | Attention-based coarse-to-fine fusion |

[Objectives](../objective/README.md) · [Runtime adapters](../runtime/README.md) ·
[Interface reference](../../docs/reports/IMPLEMENTATION_REFERENCE.md#architecture-interfaces)
