# Model runtime

Model-specific execution adapters. They invoke architecture/objective methods and
supply shapes, resources and dependencies to generic `cuda_runtime/` machinery.

| Module | Responsibility |
| --- | --- |
| `execution.py` | Shared training/profiling execution selection and lifecycle |
| `routed_execution.py` | Route planning, metadata transfer and ceiling padding |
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
Ceiling rejection keeps selected NTP rows at the original batch size, with
zero-emission masks and zeroed prediction costs/gradients for rejected rows.
Reward rows stay padded when dedup is off and compact away when dedup is on.
Completely rejected batches execute only the gate penalty. Original samples,
loss denominators and sampling RNG are preserved.
Grouped joint-loss replay always receives a boolean activity mask (all true when
no window is rejected), so a ceiling hit changes values rather than the signature.
G1 retains the distinction needed to preserve unused gate gradients as `None`.
`execution.py` supplies `TrainingExecution(model, optimizer, config)` to training,
profiling and diagnostics, with `finish_step()` and `close()` lifecycle methods.
Telemetry is an optional observer; runtime code does not import experiment logging.

Temporary replay experiments and checks belong in [`tmp/`](../../tmp/README.md); maintained adapters must not import scratch code.
