# Architecture

Authoritative model mathematics and composition. Eager, compiled and replayed
execution use these same methods and parameters.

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

Training objectives belong in `../objective/`; execution adapters and compilation
helpers in `../runtime/`. Changing an activation or projection should change its
actual model method, not introduce another optimized formula.
