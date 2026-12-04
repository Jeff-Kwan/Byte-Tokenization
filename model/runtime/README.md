# Model runtime

Model-specific adapters for [cuda_runtime/](../../cuda_runtime/README.md).

| Module | Responsibility |
| --- | --- |
| `execution.py` | Shared training/profiling execution selection and lifecycle |
| `routed_execution.py` | Route planning, metadata transfer and ceiling padding |
| `backbone_graph.py` | Hierarchy coordinator and no-grad reward replay |
| `region_graph.py` | Encoder/gate, pooling preparation, selected NTP and joint-loss replay |
| `shared_downstream.py` | Fixed-batch reward-first reuse of full-training downstream providers |
| `policy_graph.py` | Sampling transforms, ceiling masks and route layout; RNG draws remain outside capture |
| `residency_adapter.py` | Register allocations, resource ownership and dependencies |
| `replay_costs.py` | Validate frozen predictor cost anchors and supply model-derived work features |
| `compiled_baseline.py` | Compile whole-baseline forward/loss |
| `static_baseline_step.py` | Replay fixed-shape baseline forward/backward/AdamW |
| `compiled_attention.py` | Compiled Flex Attention dispatch |
| `fused_regions.py` | Enable compilation of actual model methods |
| `route_dedup.py` | Compact duplicate trajectories and restore route costs |

Use `TrainingExecution(model, optimizer, config)` with `finish_step()` after each
optimizer update and `close()` when finished. Hierarchy replay requires compatible
offline `replay_costs`; `replay_horizon` sets its training horizon.
Training cache admission uses shared residency/headroom, with no graph-count or
per-region GiB quota.

[Cost preparation](../../diagnostics/README.md) ·
[Adapter contracts and shared-provider behavior](../../docs/reports/IMPLEMENTATION_REFERENCE.md#model-execution-adapters) ·
[Verification](../../docs/reports/SHARED_DOWNSTREAM_REPLAY.md)
