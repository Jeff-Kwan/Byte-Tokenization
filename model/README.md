# Model

Model code is organized by responsibility. Experiment configuration, datasets,
and training loops remain in `experiments/`; research probes live in `analysis/`. Generic CUDA resource
management lives in [`cuda_runtime/`](../cuda_runtime/README.md).

## Architecture: model mathematics

[`architecture/`](architecture/README.md) contains the authoritative model computations:

| Module | Responsibility |
| --- | --- |
| `attention_hierarchy.py` | Hierarchy composition and transformer blocks |
| `variable_width_attention.py` | Baselines with varying widths across layers |
| `local_attention.py` | Sliding-window attention |
| `global_attention.py` | Global causal attention and index RoPE |
| `emission.py` | Emission gate heads |
| `pooling.py` | Patch pooling |
| `scale_integration.py` | FiLM, co-modulation and fusion construction |
| `slot_fusion.py` | Attention-based coarse-to-fine fusion |

## Objective: training mathematics

[`objective/routed.py`](objective/routed.py) contains NTP loss, REINFORCE returns
and credit assignment, sampling transforms, emission/confidence penalties and
ceiling semantics. Its shared `RoutedByteModel` base also assembles routed model
results and interval packing. Architecture classes inherit this common behavior.

## Runtime: model-specific execution

[`runtime/`](runtime/README.md) connects model methods to compilation, replay and efficient
trajectory execution:

| Module | Responsibility |
| --- | --- |
| `execution.py` | Shared execution selection and lifecycle for training, profiling and load checks |
| `routed_execution.py` | Shared route planning, metadata transfer, ceiling filtering and selected/reward execution |
| `backbone_graph.py` | Hierarchy runtime coordinator and no-grad reward replay |
| `region_graph.py` | Encoder/gate, pooling preparation, selected NTP and joint-loss replay regions |
| `policy_graph.py` | Replayable sampling transforms, ceiling masks and route layout; random draws stay outside capture |
| `residency_adapter.py` | Register model-specific allocations, resources and dependencies with the generic residency manager |
| `compiled_baseline.py` | Whole-baseline forward/loss compilation |
| `static_baseline_step.py` | Complete fixed-shape baseline forward/backward/AdamW replay |
| `compiled_attention.py` | Compiled Flex Attention dispatch |
| `fused_regions.py` | Enable compilation of actual model methods |
| `route_dedup.py` | Identify duplicate trajectories, compact execution and restore route costs |

Deduplication belongs here because it changes how equivalent routes are executed,
not the intended training objective. Its restoration preserves route multiplicity
and gradient participation.

## Boundaries and use

```python
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.runtime.backbone_graph import AttentionBackboneGraphs
from model.objective.routed import routing_loss
```

Architecture and objective methods define the mathematics once. Compilation and
replay call those methods rather than reconstructing formulas. Some architecture
modules use runtime dispatch helpers for optional compilation; ordinary eager
execution remains available. Runtime configuration and step boundaries are owned
by the training caller.

`cuda_runtime/` owns model-independent capture, staging, borrowing, autograd-buffer
ownership, cache scheduling and shared memory residency. It must not import model
implementations. Model adapters supply callables, capacities, resources and
dependencies. Profiling and standalone load diagnostics remain in `profiling/`
and `diagnostics/`; they are not automatic training prerequisites.

When changing an activation, attention module, pool or fusion, edit its actual
architecture method. Change training formulas in `objective/`, and execution
contracts or sharing in `runtime/`. The directory reorganization preserves model
parameter names and state-dictionary checkpoint keys; imports use the new paths.

Keep temporary architecture experiments and checks in [`tmp/`](../tmp/README.md); maintained model code must not depend on them.
