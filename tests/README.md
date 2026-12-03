# Correctness controls

Two bounded commands, each run once:

```bash
.venv/bin/python -m tests.check cpu  # <1 minute including startup
.venv/bin/python -m tests.check gpu  # <10 minutes including compilation on cache misses
.venv/bin/python -m tests.check all  # CPU first, then GPU
```

The runner enforces the deadline, terminates the worker group on timeout, and
records timing, individual cases and status under ignored `runs/checks/`.
Missing CUDA or skipped coverage is **unavailable**, never passed. Compiler artifacts are reused across calls, with compilation on misses inside
the deadline. There is no prewarm pass, repeated benchmark, extended tier or
per-feature compile matrix.
Normal `pytest` selects CPU checks; direct GPU selection is `pytest -o addopts=
-m gpu -s`. Use the runner for enforced time limits. Tests are never training hooks.

## CPU inventory

| Files | Contracts |
| --- | --- |
| `test_routing`, `test_emit_penalty`, `test_policy_graph`, `test_emission_ceiling` | Discounted credit, independent window penalties, RNG, single route layout, ceiling isolation and penalty-only rejected windows |
| `test_mean_query_pool`, `test_fusion_authority`, `test_global_attention`, `test_output_head` | Independent native formula/gradient references, empty intervals, unequal widths, real module configuration and causal RoPE |
| `test_execution_contracts`, `test_replay_policy`, `test_residency`, `test_backend_lifetime` | Borrowing, overwrite protection, retained backward, admission/compatible service, headroom, safe reclamation and backend ownership |
| `test_optimizer`, `test_input_windows`, `test_book_windows`, `test_training_telemetry`, `test_pg19_queue` | Decay and None-grad behavior, byte windows, buffered telemetry, matched launch configuration and continuation after failure |
| `test_profiling`, `test_runner` | Timing/accounting and control reporting |

CPU controls cannot initialize CUDA or compile. `attention_reference.py` is a
tiny dense attention oracle, not another production implementation. Historical
experiment checks and duplicate compiler/model variants have been removed.

## Shared GPU workflow

`test_gpu_workflow.py` builds **one** small `[1,2]+[1]` G3 hierarchy with production
whole-block compilation, global RoPE, Flex pooling/fusion and adaptive replay.
One module-scoped fixture executes a coherent sequence; eight reported cases
reuse its observations:

- Output/loss agreement with a native dense/segmented reference.
- Per-parameter gradients at shared detached RL returns and exact `grad=None`
  participation; full byte costs remain independently compared. This separates
  differentiation error from BF16 noise amplified by centered reward differences.
- Own-gradient AdamW updates, state participation, moments and counters.
- Partial duplicates, all-off routes, mixed and completely ceiling-rejected windows.
- Encoder/preparation, selected, reward, layout and result replay, capacity change
  and revisit, and confirmation that actual block compilation ran.
- Causal native inference and the default deterministic threshold.
- Model/optimizer serialization and CUDA RNG restoration.
- Native CUDA borrowing/overwrite protection, exact reward restoration and full
  baseline AdamW step replay, with **no additional Inductor compilation**.
  This supplemental restoration check explicitly uses the native tensor operation;
  compiled restoration is exercised in the shared hierarchy steps.

The native reference is not compiled. Fixture setup failures are reported as
setup failures, not feature passes. Tolerances allow BF16 arithmetic variation;
small gate and pooling groups are checked individually. This compact workflow
is a correctness control, not a full-size capacity or performance guarantee.
The standalone load investigation remains `diagnostics.stress_training`, run
only when directly requested.

Verified after simplification on PyTorch 2.15.0 / RTX 5090: **73 CPU checks
in 13.62s**; **8 GPU observations in 133.64s** with compiler-cache reuse. The
initial cold run completed in 493.13s but exposed sensitivity of small centered
RL returns to BF16 CE differences. The gradient control now uses identical
detached returns (0.17% gate-gradient difference), while independently checking
full byte costs; tolerances were not relaxed. All 12 PG19 presets retain exact
seeded parameters, checkpoint keys, RNG state and optimizer groups.

Disposable development checks belong in [`tmp/`](../tmp/README.md), outside test discovery. Keep only the lean maintained correctness controls here.
