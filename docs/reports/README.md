# Reports

Maintained investigation write-ups, experiment summaries and interpretation.
Raw measurements, logs, plots and checkpoints belong in ignored `runs/`; reports
may summarize and link to that evidence.

| Document | Purpose |
| --- | --- |
| [PYTORCH_215_RUNTIME_CONTROLS.md](PYTORCH_215_RUNTIME_CONTROLS.md) | Historical migration/simplification controls and native runtime candidate measurements |
| [REPLAY_CAPTURE_TURNOVER.md](REPLAY_CAPTURE_TURNOVER.md) | Exact checkpoint capture/victim trace and remaining headroom/admission feedback loop |
| [CO_MODULATION_TRAINING_RUNTIME.md](CO_MODULATION_TRAINING_RUNTIME.md) | Learned-policy cache churn, headroom/collection fixes and matched runtime measurements |
| [PG19_128D_FUSION_COMPARISON.md](PG19_128D_FUSION_COMPARISON.md) | 128D PG19 baseline and fusion-model comparison |

Plans belong in [`plans/`](../plans/README.md). Temporary analysis scripts and
checks belong in [`tmp/`](../../tmp/README.md), not beside maintained reports.
