# Model runtime

Model-specific adapters for [cuda_runtime/](../../cuda_runtime/README.md).

| Module | Responsibility |
| --- | --- |
| `execution.py` | Shared training/profiling execution selection and lifecycle |
| `native_variable.py` | Combined native downstream compilation, shared fine preparation and fixed-region replay |
| `routed_execution.py` | Route metadata, selected NTP, packed rewards and skip/truncate ceiling routing |
| `fixed_regions.py` | Separate encoder/gate, pooling preparation, policy/layout and joint-loss replay regions |
| `baseline.py` | Whole-baseline compilation and fixed forward/backward/AdamW replay |
| `compilation.py` | Flex Attention dispatch, actual-method compilation setup and attention-resource preparation |
| `routing.py` | Lay out all sampled routes and assemble detached reward costs |

Use `TrainingExecution(model, optimizer, config)`, `finish_step()` after each
optimizer update and `close()` after use. Compiled hierarchies default to native
variable regions (`--no-optimize-routes` selects the explicit reference path),
with encoder/gate, pooling preparation, policy/layout and loss replay. Baselines
retain their own compilation and complete-step replay options. Ordinary eager/reference execution remains available.

[Execution and ownership contracts](../../docs/reports/IMPLEMENTATION_REFERENCE.md#model-execution-adapters)
