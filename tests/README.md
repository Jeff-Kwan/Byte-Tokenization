# Correctness controls

Keep tests of current mathematical behavior, gradient participation, optimizer
updates and execution safety. Do not retain checks tied to a particular historical
run, launch preset, benchmark sweep or investigation transcript. Extend an existing
contract test rather than adding another implementation variant.

## Inventory

| Area | Retained coverage |
| --- | --- |
| Attention/model | Independent SWA/global attention references, causality, variable widths, inference boundaries and output-head gradients |
| Pooling/fusion | Formula/gradient oracles, sparse metadata, selected rows, empty patches and representative compile/replay controls |
| Objectives/routing | Predictive returns, penalties, per-window ceilings, sampling RNG, deduplication multiplicity and exact cost restoration |
| CUDA runtime | Ownership/borrowing, retained backward, admission/compatible serving, safe retirement, shared accounting and complete-step headroom |
| Backend compatibility | Supported workspace policy and independently reproduced kernel-owner cleanup contracts |
| Training/data | Parameter groups/decay, explicit microbatching, input staging, window selection, validation/reporting and queue continuation |
| Profiling | Timing/utilization aggregation and component memory accounting |
| hg38 | Isolated dataset preparation and corruption checks (`hg38/test_preparation.py`) |

## Run only the relevant controls

```bash
.venv/bin/python -m tests.check cpu routing
.venv/bin/python -m tests.check gpu cuda_runtime --list
.venv/bin/python -m pytest -q tests/test_optimizer.py
```

`tests.check` defaults to CPU controls and accepts `cpu`, `gpu` and `extended`
tiers. Subsystems are `cuda_runtime`, `backend`, `global`, `baseline`, `routing`,
`pooling`, `fusion`, `hierarchy`, `data` and `all`. CPU tests cannot initialize CUDA
or compile kernels. GPU smoke controls are representative native contracts;
compiler/model integration is extended and runs only when relevant. Retain the
small generic own-gradient/AdamW replay control as an execution reference.

The runner serializes GPU checks and records duration and executed/skipped
coverage under ignored `runs/checks/`. Missing GPU coverage is unavailable, not
passed. `--cold` and `--prewarm` are explicit diagnostic options, never defaults.
Tests and load checks are not training prerequisites. The sole standalone load
stress command remains `diagnostics.stress_training`, invoked directly.

Run hg38 controls in its preparation environment with
`pytest --confcutdir=tests/hg38 tests/hg38`. Do not modify the main test environment
to satisfy isolated dataset dependencies. Documentation-only edits need no tests.
