# Model runtime

Model-specific adapters for [cuda_runtime/](../../cuda_runtime/README.md).

| Module | Responsibility |
| --- | --- |
| `execution.py` | Shared training/profiling execution selection and lifecycle |
| `native_variable.py` | Native two-scale downstream and three-scale middle/downstream compilation; fixed byte replay |
| `routed_execution.py` | Paired-policy metadata, selected NTP, packed rewards and per-level truncation |
| `fixed_regions.py` | Separate encoder/gate, pooling preparation, policy/layout and joint-loss replay regions |
| `baseline.py` | Whole-baseline compilation and fixed forward/backward/AdamW replay |
| `compilation.py` | Flex Attention dispatch, actual-method compilation setup and attention-resource preparation |
| `routing.py` | Lay out all sampled routes and assemble detached reward costs |

Three-scale adapters compile the model's `middle_policy`, `downstream` and
`upper_objective` methods directly. They reuse the same fixed byte regions as
two-scale execution.

Use `TrainingExecution(model, optimizer, config)`, `finish_step()` after each
optimizer update and `close()` after use. Compiled hierarchies default to native
variable regions (`--no-optimize-routes` selects the explicit reference path),
with encoder/gate, pooling preparation, policy/layout and loss replay. Baselines
retain their own compilation and complete-step replay options. Ordinary eager/reference execution remains available.

[Execution and ownership contracts](../../docs/reports/IMPLEMENTATION_REFERENCE.md#model-execution-adapters)
