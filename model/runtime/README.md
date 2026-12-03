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

`routed_execution.py` owns one route layout and cost-restoration flow for native
and replay training, including the metadata transfer, deduplication and ceiling
filtering. Model modules supply the actual prediction and loss computations.
`execution.py` supplies `TrainingExecution(model, optimizer, config)` to training,
profiling and diagnostics, with `finish_step()` and `close()` lifecycle methods.
Telemetry is an optional observer; runtime code does not import experiment logging.

Temporary replay experiments and checks belong in [`tmp/`](../../tmp/README.md); maintained adapters must not import scratch code.
