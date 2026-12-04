# Diagnostics

Directly invoked profiling, replay-cost preparation and execution diagnostics.
Cost preparation is also called by training setup on a cache miss; other
diagnostics run only when invoked directly. No preflight hooks.

| Module | Job |
| --- | --- |
| [measure_training.py](measure_training.py) | One-model timing, utilization, VRAM, replay churn and optional component/backward traces |
| [training.py](training.py) | Reusable `TrainingProfiler`: setup once, measure and trace the same callable |
| [setup.py](setup.py) | Setup/compiler/capture accounting and optional setup memory snapshots |
| [metrics.py](metrics.py) | Timing statistics, NVML sampling and callable instrumentation |
| [replay_costs.py](replay_costs.py) | Explicit offline replay-cost artifact preparation |
| [capture_journal.py](capture_journal.py) | Scoped graph capture/replay/lifetime logging |
| [stress_training.py](stress_training.py) | Direct forward/backward/optimizer load check with changing routing |

## Training measurement

```bash
.venv/bin/python -m diagnostics.measure_training --config CONFIG.json \
  --warmup 200 --steps 800 --final-steps 200 --output runs/timing
```

Accepts one baseline or hierarchy, optional `--checkpoint`, and full-batch LR0
AdamW execution. Uses saved architecture, batch/context/G and replay settings.
Hierarchy replay requires compatible offline costs and a continuing scheduler
horizon; override with `--costs` and `--scheduler-horizon`.

Add `--sync-steps N`, `--trace-steps N`, or `--fenced-steps N` for separate
measurements on the same model/runtime. `--rng-state` creates/restores an initial
RNG file. `--separate-predictors` selects the separate-pool reference with matching
costs. `--setup-memory` enables detailed setup snapshots. `--final-steps 0` omits
the final window. Smaller microbatches are not supported by this command.

## Offline costs and load stress

```bash
.venv/bin/python -m diagnostics.replay_costs --config CONFIG.json \
  --checkpoint WEIGHTS.pt --output runs/replay-costs.json
.venv/bin/python -m diagnostics.stress_training --config CONFIG.json \
  --output runs/load-stress
```

For shared-provider costs, add
`--execution-protocol reward-first-shared-training-v1`.
Timing/load diagnostics use an existing compatible cost artifact; they do not
automatically calibrate. Python APIs: `prepare_costs(model, selected=..., reward=...)` and
`prepare_shared_costs(model, selected)`.

Use new output directories in `runs/`; keep findings in `docs/reports/`.
See each command's `--help` and the
[measurement scopes and limitations](../docs/reports/IMPLEMENTATION_REFERENCE.md#diagnostic-execution-and-metric-scopes).
