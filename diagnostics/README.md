# Diagnostics

Directly invoked execution diagnostics; never automatic training/preflight hooks.

| Module | Job | Interface |
| --- | --- | --- |
| [capture_journal.py](capture_journal.py) | Scoped graph capture/replay/lifetime logging | Python context manager |
| [measure_training.py](measure_training.py) | Setup/compiler time, warmed steps, utilization and VRAM for any supported configured model | Direct command |
| [stress_training.py](stress_training.py) | Exercise hierarchy forward, backward and optimizer execution under changing routing load, retaining warmed replay caches | Direct command |
| [checkpoint_churn.py](checkpoint_churn.py) | Learned-checkpoint replay churn, native-choice reasons and continuing-horizon timing through the production scheduler | Direct command |

## Training timing and memory

```bash
.venv/bin/python -m diagnostics.measure_training --config CONFIG.json \
  --warmup 20 --steps 100 --output runs/timing
```

Accepts one configured model and optional `--checkpoint`. Uses LR0 AdamW.
`--trace-steps` adds a separate component trace; `--setup-memory` records setup snapshots.

## Learned-checkpoint churn

```bash
.venv/bin/python -m diagnostics.checkpoint_churn \
  --config CONFIG.json --checkpoint WEIGHTS.pt --costs COSTS.json \
  --scheduler-horizon STEPS --output runs/checkpoint-churn
```

Defaults: 200 warmup, 800 measured and 200 final timing steps, with LR0 AdamW.
Set the horizon beyond all windows. `--rng-state` supports matched comparisons;
`--separate-predictors` selects the separate-pool control with compatible costs.

## Training load stress

```bash
.venv/bin/python -m diagnostics.stress_training --config CONFIG.json \
  --output runs/load-stress
```

Runs forward/backward/optimizer steps with changing forced emission masks.
`--stress-rate` selects dense load; `--hold` sets phase length.
Hierarchy diagnostics require compatible offline `replay_costs`.

Use new output directories under `runs/`. See each command's `--help` for arguments.
[Execution details, metric scopes and limitations](../docs/reports/IMPLEMENTATION_REFERENCE.md#diagnostic-execution-and-metric-scopes)
