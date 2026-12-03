# Model runtime

Model-specific execution adapters. They invoke architecture/objective methods and
supply shapes, resources and dependencies to generic `cuda_runtime/` machinery.

| Module | Responsibility |
| --- | --- |
| `backbone_graph.py` | Hierarchy coordinator and no-grad reward replay |
| `region_graph.py` | Encoder/gate, pooling preparation, selected NTP and joint-loss replay |
| `policy_graph.py` | Sampling transforms, ceiling masks and route layout; RNG draws remain outside capture |
| `residency_adapter.py` | Register allocations, resource ownership and dependencies |
| `compiled_baseline.py` | Compile whole-baseline forward/loss |
| `static_baseline_step.py` | Replay fixed-shape baseline forward/backward/AdamW |
| `compiled_attention.py` | Compiled Flex Attention dispatch |
| `fused_regions.py` | Enable compilation of actual model methods |
| `route_dedup.py` | Compact duplicate trajectories and restore route costs |

Do not duplicate model equations here. Preserve sampling/RNG consumption,
multiplicity, gradient participation and producer lifetimes. See
[CUDA runtime contracts](../../cuda_runtime/README.md) for admission, staging,
headroom and safe retirement. Profiling and diagnostics are separate commands.
