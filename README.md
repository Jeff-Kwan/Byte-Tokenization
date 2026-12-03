# Byte Tokenization

Research on learned byte compression for hierarchical language models. A fine
encoder reads bytes; emission gates close patches; pooling creates coarse tokens;
fusion conditions byte prediction on completed coarse states. Current code supports
baselines and two-scale hierarchies. Three-scale redevelopment is deferred.

## Repository structure

```text
Byte Tokenization/
├── model/
│   ├── architecture/   # Authoritative model computations
│   ├── objective/      # Training objectives and routed-model behavior
│   └── runtime/        # Model-specific execution adapters
├── cuda_runtime/       # Generic compilation, replay and memory management
├── experiments/
│   └── tools/          # Shared training, validation and configuration tools
├── configs/            # Maintained experiment presets
├── analysis/           # Reusable research probes and generation
├── profiling/          # Runtime, GPU utilization and VRAM measurements
├── diagnostics/        # Directly invoked debugging and load tools
├── tests/              # Lean correctness controls
├── docs/
│   ├── plans/          # Implementation and investigation plans
│   └── reports/        # Maintained investigation and experiment write-ups
├── tmp/                # Ignored temporary scripts and development checks
├── data/               # Ignored datasets
└── runs/               # Ignored generated results and checkpoints
```

Each maintained directory has a README describing its purpose and inventory.
`tmp/README.md` is tracked; other temporary contents are ignored. Local environment
and compiler caches (`.venv/`, `.runtime/`) are also ignored.

## Directory index

| Directory | Purpose |
| --- | --- |
| [model/](model/README.md) | Architecture mathematics, objectives and model-specific runtime adapters |
| [cuda_runtime/](cuda_runtime/README.md) | Generic compilation, capture, scheduling, ownership and residency |
| [experiments/](experiments/README.md) | Dataset workflows, launchers, queues and reusable training tools |
| [configs/](configs/README.md) | Saved architecture/training presets and dataset provenance |
| [analysis/](analysis/README.md) | Patch-age performance and emission-boundary probes |
| [profiling/](profiling/README.md) | Shared runtime/VRAM measurement and model profiling commands |
| [diagnostics/](diagnostics/README.md) | Directly invoked model load stress; no automatic preflight |
| [docs/](docs/README.md) | User-designated documents, with plans and reports in their subdirectories |
| [tests/](tests/README.md) | Focused mathematical and execution-contract controls |
| [tmp/](tmp/README.md) | Temporary scripts, one-off checks and development scratch files |
| data/ | Ignored datasets and preparation metadata |
| runs/ | Ignored generated logs, checkpoints, reports and probe caches |

## Environment and commands

Run from the repository root with `.venv/bin/python`. The current runtime is
PyTorch 2.15.0+cu132. Keep `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero; enabling
the legacy stream cache restores unsafe workspace behavior.

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/example
```

Use saved configs for exact model/training settings. Current hierarchy training
uses one byte-NTP gradient route and sampled no-grad reward routes with exact
per-window deduplication. Model, objective and execution code share one
mathematical implementation. Validation uses deterministic p>=0.5 emissions by
default, fixed B/T with masked right padding, and real-byte-weighted NLL.

Normal training is asynchronous, with logs every 200 steps plus first/final and
rolling checkpoints every 1,000. Profiling and load diagnostics run only when
called directly. Use focused correctness checks before performance comparisons;
large compiler/stress checks are not routine training requirements.

## Compute ceiling and data filtering

Current PG19 hierarchy presets use a 50% sampled emission ceiling. If any route
exceeds the ceiling, only that window's trajectory group skips downstream
prediction and REINFORCE; its per-window probability-squared penalty still trains
the gate and encoder. Selected NTP keeps the full batch using zero-emission dummy
rows with zero prediction loss. Reward rows use the same padding when dedup is
off; with dedup on they are omitted. An entirely rejected batch skips prediction.
Other windows continue. Validation evaluates every window.
This is a practical compute failsafe, recommended above the normal compression
operating point. Adjust `--emission-ceiling`, or set it to `none` at the risk of
spurious dense routes exhausting VRAM. It does not replace residency planning.

Within-book training filters entirely NUL windows; mixed corruption remains.
Filtering records exclusions without changing corpus bytes or validation.
Use training data for fitting and held-out validation for model selection. Keep
all datasets and generated results out of Git.

## Development hygiene

Use [`tmp/`](tmp/README.md) for temporary scripts, checks and reproductions;
remove them when finished. Keep maintained functionality in its owning package,
and promote a useful temporary tool there rather than importing from `tmp/`.
Generated logs, plots, checkpoints and probe caches belong in ignored `runs/`.

READMEs describe repository structure, module inventories and usage. Keep
measurements, validation outcomes and investigation findings in
[`docs/reports/`](docs/reports/README.md).
