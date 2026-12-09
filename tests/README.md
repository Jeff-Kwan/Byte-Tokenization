# Correctness controls

```bash
.venv/bin/python -m tests.check cpu  # 60-second deadline
.venv/bin/python -m tests.check gpu  # 600-second deadline, compilation included
.venv/bin/python -m tests.check all
```

Reports go to `runs/checks/`. Missing CUDA or skipped coverage is reported as
unavailable. Tests are directly invoked, never training hooks. GPU compiler
artifacts live in [cache/checks/](../cache/README.md).

| Files | Contracts |
| --- | --- |
| `test_routing`, `test_emit_penalty`, `test_policy_graph`, `test_emission_ceiling` | Credit assignment, window penalties, RNG, layout and truncation budgets |
| `test_mean_query_pool`, `test_fusion_authority`, `test_global_attention`, `test_output_head` | Independent model equations, causality and gradients |
| `test_latent_ntp` | Low-rank next-patch targets, bottleneck configuration, detachment, masking and native participation |
| `test_execution_contracts`, `test_backend_lifetime` | Exact fixed-cache admission, borrowing, overwrite/retained-backward protection and backend ownership |
| `test_optimizer`, `test_training_telemetry` | Decay, unused gradients and lightweight counters |
| `test_input_windows`, `test_book_windows`, `test_pg19_preparation`, `test_pg19_queue` | Data conversion/checksums, filtering, saved-config migration, presets, source freezing and queue continuation |
| `test_profiling`, `test_runner` | Timing, memory accounting and control reporting |
| `test_gpu_workflow` | One compiled G2 hierarchy reused for native variable shapes, fixed replay, gradients, optimizer participation, latent loss, ceiling, checkpoint and inference |
| `attention_reference.py`, `conftest.py`, `check.py` | Native oracle, CPU guardrails and bounded test runner |

CPU controls use no CUDA or compilation. The single GPU workflow covers the
maintained native hierarchy; small uncompiled CUDA checks cover borrowed-buffer
input gradients and baseline full-step replay. BF16 checks require finite losses,
broadly matching per-module gradients and exact unused-parameter participation.

[Runtime contracts and test limits](../docs/reports/IMPLEMENTATION_REFERENCE.md#correctness-workflow-and-limits)
