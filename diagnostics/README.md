# Diagnostics

Directly invoked training profiling and load checks. Nothing here runs as a
training preflight or calibration hook.

| Module | Job |
| --- | --- |
| [measure_training.py](measure_training.py) | One-model timing, utilization, VRAM and optional component/backward traces |
| [training.py](training.py) | Reusable profiler: setup once, measure and trace the same training callable |
| [setup.py](setup.py) | Compiler, fixed-graph capture and optional setup memory accounting |
| [metrics.py](metrics.py) | Timing statistics, NVML sampling and callable instrumentation |
| [capture_journal.py](capture_journal.py) | Scoped graph capture/replay/lifetime logging |
| [stress_training.py](stress_training.py) | Forward/backward/optimizer load check with changing routing |

```bash
.venv/bin/python -m diagnostics.measure_training --config CONFIG.json \
  --checkpoint WEIGHTS.pt --warmup 200 --steps 800 --final-steps 200 \
  --output runs/timing
.venv/bin/python -m diagnostics.stress_training --config CONFIG.json \
  --output runs/load-stress
```

Measurement uses one configured baseline or hierarchy, saved B/T/G, full-batch
LR0 AdamW and the current native execution path. It preserves fixed-region replay
and reuses the same model/runtime across requested warmup and timing windows.
`--checkpoint` is optional. Smaller microbatches are not supported by this command.
Load checks pass forced samples through the model's normal truncation ceiling;
`--stress-rate` controls their sampling rate.

Add `--sync-steps`, `--trace-steps` or `--fenced-steps` for separate diagnostic
measurements. `--rng-state` creates/restores the initial RNG; `--setup-memory`
collects detailed setup snapshots. `--final-steps 0` omits the final timing window.
See each command's `--help` for arguments.

Use new output directories in `runs/`; keep findings in `docs/reports/`.
[Measurement scopes](../docs/reports/IMPLEMENTATION_REFERENCE.md#diagnostic-execution-and-metric-scopes)
