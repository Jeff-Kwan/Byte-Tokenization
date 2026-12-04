# Profiling

Reusable training-time measurement and offline replay-cost preparation.
Commands run only when invoked directly.

| Module | Job |
| --- | --- |
| [training.py](training.py) | `TrainingProfiler`: setup once, measure, then trace/re-measure the same callable |
| [setup.py](setup.py) | Compiler timers/cache counters, native capture recording, setup memory and optional cache-release snapshots |
| [metrics.py](metrics.py) | Stream statistics, NVML utilization and callable wrappers |
| [replay_costs.py](replay_costs.py) | Explicit offline four-capture native/replay/capture/retirement anchors from actual predictor inputs |

## Usage

Use `TrainingProfiler.measure()` and `.trace()` on the same prepared step callable.
For configured models, use [diagnostics.measure_training](../diagnostics/README.md#training-timing-and-memory).

Prepare compatible replay costs separately from training:

```bash
.venv/bin/python -m profiling.replay_costs --config CONFIG.json \
  --checkpoint WEIGHTS.pt --output runs/replay-costs.json
```

For fixed-batch, dedup-off providers, add
`--execution-protocol reward-first-shared-training-v1`.
Python APIs: `prepare_costs(model, selected=..., reward=...)` and
`prepare_shared_costs(model, selected)`.

[API examples, preparation contracts and timing interpretation](../docs/reports/IMPLEMENTATION_REFERENCE.md#profiling-api-and-cost-preparation)

Save generated artifacts in `runs/` and findings in `docs/reports/`.
