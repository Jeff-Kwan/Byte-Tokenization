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

Local and global attention implement `prepare(length, device)` and
`prepared_resources()`. Replay retains these resources through that interface;
attention types do not inherit from one another for discovery. Pool preparation
returns a tuple in every implementation. Mixers are constructed directly while
preserving projection names and seeded initialization order.

Training route planning, host metadata transfer and selected/reward execution
live in `../runtime/routed_execution.py`; this directory defines the predictor
computations used by both native and replay execution.

Temporary mathematical checks and prototypes belong in [`tmp/`](../../tmp/README.md), not beside maintained architecture modules.
