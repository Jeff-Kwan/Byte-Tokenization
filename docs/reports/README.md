# Reports

Maintained investigation write-ups, experiment summaries and interpretation.
Raw measurements, logs, plots and checkpoints belong in ignored `runs/`; reports
may summarize and link to that evidence.

| Document | Purpose |
| --- | --- |
| [REPOSITORY_INTEGRATION_CLEANUP.md](REPOSITORY_INTEGRATION_CLEANUP.md) | Runtime integration simplification, test pruning and focused verification |
| [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) | Detailed interface contracts, methodology and workflow interpretation |
| [LEAN_REPLAY_PRODUCTION.md](LEAN_REPLAY_PRODUCTION.md) | Production integration, focused correctness, learned-checkpoint check and remaining limits |
| [ADAPTIVE_REPLAY_ALLOCATION.md](ADAPTIVE_REPLAY_ALLOCATION.md) | Scheduling conclusions, lean and broader-search algorithms, and final evidence |
| [SHARED_DOWNSTREAM_REPLAY.md](SHARED_DOWNSTREAM_REPLAY.md) | Shared-provider production integration, numerical/lifetime checks and physical pool reuse |
| [SHARED_POOL_VARIABLE_EMISSIONS.md](SHARED_POOL_VARIABLE_EMISSIONS.md) | Variable-routing shared-pool probe, planner regression and remaining capture-estimation limitation |
| [CAPTURE_SETUP_MEMORY.md](CAPTURE_SETUP_MEMORY.md) | Capture setup memory, cache trimming and stock-PyTorch NTP reuse measurements |
| [PYTORCH_215_RUNTIME_CONTROLS.md](PYTORCH_215_RUNTIME_CONTROLS.md) | Historical migration/simplification controls and native runtime candidate measurements |
| [PG19_256D_FUSION_COMPARISON.md](PG19_256D_FUSION_COMPARISON.md) | Completed 256D baseline and shared-provider fusion comparison |
| [PG19_128D_FUSION_COMPARISON.md](PG19_128D_FUSION_COMPARISON.md) | 128D PG19 baseline and fusion-model comparison |

Plans belong in [`plans/`](../plans/README.md). Temporary analysis scripts and
checks belong in [`tmp/`](../../tmp/README.md), not beside maintained reports.
