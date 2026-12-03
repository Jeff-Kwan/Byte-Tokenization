# Diagnostics

Standalone commands for explicitly investigating execution behavior. Nothing here
is launched by training, profiling or a preflight hook. Importing the module runs
no checks. Run a diagnostic directly only when its investigation is needed.

## Index

| Module | Job | Interface |
| --- | --- | --- |
| [capture_journal.py](capture_journal.py) | Scoped graph capture/replay/lifetime logging | Python context manager |
| [stress_training.py](stress_training.py) | Exercise hierarchy forward, backward and optimizer execution under changing routing load, retaining warmed replay caches | Direct command |

## Training load stress

From the repository root:

```bash
.venv/bin/python -m diagnostics.stress_training --config configs/pg19-hierarchy-128d.json --output runs/hierarchy-load-stress
```

`--output` must be a new directory. Omitting `--config` selects the current 128D
hierarchy preset. The command keeps the configured batch size, context, trajectory
count and optimizer settings. It loads a fixed batch of real training windows and
forces routing masks instead of following the learned gate policy. It updates a
fresh model; it does not resume a training run, validate or save checkpoints.

The single stress schedule is:

| Phase | Forced emission rate | Steps |
| --- | --- | --- |
| Warm caches | 25%, bounded by the configured ceiling | 320 |
| Dense load | Requested stress rate | `--hold` |
| Sparse load | 10%, bounded by the configured ceiling | `--hold` |
| Dense revisit | Requested stress rate | `--hold` |
| Empty routes | 0% | 20 |

`--hold` defaults to 80 and must be at least 72 to exercise replay admission and
cooldown. `--stress-rate` defaults to the model's emission ceiling, or 60% when
there is no ceiling. Requested rates and masks remain bounded by an enabled
ceiling so the test exercises downstream work rather than intentionally skipping
over-ceiling windows. With no ceiling and a requested rate of 100%, dense phases
include both 99.9% and 100% to cover distinct routes and deterministic deduplication.
The same uniform samples are reused across phases for controlled load changes.

Each phase reports runtime, peak allocated/reserved memory, byte NLL and replay
cache statistics to `report.json` and standard output. The report also identifies
the active phase if execution fails. Failure or OOM exits nonzero; the command
never lowers batch/G, retries training or blocks a separate training launch.

This is a load diagnostic, not a model-quality experiment or a routine launch
requirement. Its forced masks, repeated inputs and changing cache state make its
NLL and timings unsuitable as normal training results. Keep artifacts under
ignored `runs/`.

For a specifically requested lifetime investigation, wrap the operation in
`diagnostics.capture_journal.capture_lifetime_journal(path)`. Importing it installs
no hooks. The scoped context removes its native hook handles when finished; it never patches
CUDAGraph methods. Replay-end records enqueue notification, not GPU completion.

The model driver requires exactly one configured model before construction.
It uses the trainer’s window filtering policy and samples complete eligible
training windows; all-NUL filtering follows the supplied configuration.

Temporary bug reproductions and development checks belong in [`tmp/`](../tmp/README.md). Keep only reusable diagnostic commands here; save their generated evidence in `runs/`.
