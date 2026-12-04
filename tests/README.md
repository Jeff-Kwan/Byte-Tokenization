# Correctness controls

```bash
.venv/bin/python -m tests.check cpu  # 60-second deadline
.venv/bin/python -m tests.check gpu  # 600-second deadline, including compilation
.venv/bin/python -m tests.check all
```

Reports are written to `runs/checks/`. Missing CUDA or skipped coverage is reported
as unavailable. Normal `pytest` selects CPU checks; tests are not training hooks.
GPU compiler caches live under [`cache/checks/`](../cache/README.md).

## CPU inventory

| Files | Contracts |
| --- | --- |
| `test_routing`, `test_emit_penalty`, `test_policy_graph`, `test_emission_ceiling` | Discounted credit, independent window penalties, RNG, single route layout, ceiling isolation and penalty-only rejected windows |
| `test_mean_query_pool`, `test_fusion_authority`, `test_global_attention`, `test_output_head` | Independent native formula/gradient references, empty intervals, unequal widths, real module configuration and causal RoPE |
| `test_execution_contracts`, `test_replay_policy`, `test_allocation`, `test_residency`, `test_backend_lifetime` | Borrowing, overwrite protection, retained backward, fixed-batch selection, admission/compatible service, headroom, safe reclamation and backend ownership |
| `test_optimizer`, `test_input_windows`, `test_book_windows`, `test_training_telemetry`, `test_pg19_queue` | Decay and None-grad behavior, byte windows, buffered telemetry, matched launch configuration and continuation after failure |
| `test_profiling`, `test_runner` | Timing/accounting and control reporting |
| `test_replay_costs` | Frozen artifact compatibility, explicit offline setup and detached predictor input contracts |
| `test_shared_pool` | Pool leases, retained backward, phase/storage accounting, fixed-batch selection and shared telemetry |

CPU controls use no CUDA or compilation. `attention_reference.py` supplies the
native attention oracle. `test_gpu_workflow.py` reuses one compiled G3 hierarchy
for output, gradient, optimizer, routing, replay, shared-provider, inference,
checkpoint, native-CUDA and scheduler-free native-variable checks.

[Workflow scope and tolerances](../docs/reports/IMPLEMENTATION_REFERENCE.md#correctness-workflow-and-limits) ·
[Recorded outcomes](../docs/reports/PYTORCH_215_RUNTIME_CONTROLS.md)
