# Reports

Maintained investigation write-ups, experiment summaries and interpretation.
Raw measurements, logs, plots and checkpoints belong in ignored `runs/`; reports
may summarize and link to that evidence.

| Document | Purpose |
| --- | --- |
| [REPOSITORY_INTEGRATION_CLEANUP.md](REPOSITORY_INTEGRATION_CLEANUP.md) | Runtime integration simplification, test pruning and focused verification |
| [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) | Detailed interface contracts, methodology and workflow interpretation |
| [NATIVE_EXECUTION_PROFILE.md](NATIVE_EXECUTION_PROFILE.md) | Native dispatch bottlenecks, integrated compiler optimizations and verification |
| [NATIVE_EXECUTION_CLEANUP.md](NATIVE_EXECUTION_CLEANUP.md) | Native-only hierarchy execution, fixed replay cleanup and verification |
| [LATENT_NTP_IMPLEMENTATION.md](LATENT_NTP_IMPLEMENTATION.md) | Optional next-patch regression implementation and focused verification |
| [PG19_LATENT_TARGET_COMPARISON.md](PG19_LATENT_TARGET_COMPARISON.md) | 256D full-state/residual latent objectives, controls and training telemetry |
| [LATENT_NTP_ANALYSIS.md](LATENT_NTP_ANALYSIS.md) | Matched patch-age, gate confidence and boundary analyses |
| [LEAN_REPLAY_PRODUCTION.md](LEAN_REPLAY_PRODUCTION.md) | Historical scheduler integration and learned-checkpoint verification |
| [ADAPTIVE_REPLAY_ALLOCATION.md](ADAPTIVE_REPLAY_ALLOCATION.md) | Historical scheduling conclusions and CPU/GPU evidence |
| [SHARED_DOWNSTREAM_REPLAY.md](SHARED_DOWNSTREAM_REPLAY.md) | Historical shared-provider integration and pool verification |
| [SHARED_POOL_VARIABLE_EMISSIONS.md](SHARED_POOL_VARIABLE_EMISSIONS.md) | Variable-routing shared-pool probe, planner regression and remaining capture-estimation limitation |
| [CAPTURE_SETUP_MEMORY.md](CAPTURE_SETUP_MEMORY.md) | Capture setup memory, cache trimming and stock-PyTorch NTP reuse measurements |
| [PYTORCH_215_RUNTIME_CONTROLS.md](PYTORCH_215_RUNTIME_CONTROLS.md) | Historical migration/simplification controls and native runtime candidate measurements |
| [PG19_256D_FUSION_COMPARISON.md](PG19_256D_FUSION_COMPARISON.md) | Completed 256D baseline and shared-provider fusion comparison |
| [PG19_128D_FUSION_COMPARISON.md](PG19_128D_FUSION_COMPARISON.md) | 128D PG19 baseline and fusion-model comparison |

Plans belong in [`plans/`](../plans/README.md). Temporary analysis scripts and
checks belong in [`tmp/`](../../tmp/README.md), not beside maintained reports.
