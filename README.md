# Byte Tokenization

Learned byte compression for language models: baselines and two-scale hierarchies.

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
├── cache/              # Ignored reusable compiler/backend caches
├── data/               # Ignored datasets
└── runs/               # Ignored generated results and checkpoints
```

Each maintained directory has a README describing its purpose and inventory.
`tmp/README.md` is tracked; other temporary contents are ignored. Local environment
directories (`.venv/`, `.runtime/`) are also ignored.

## Directory index

| Directory | Purpose |
| --- | --- |
| [model/](model/README.md) | Architecture mathematics, objectives and model-specific runtime adapters |
| [cuda_runtime/](cuda_runtime/README.md) | Generic compilation, capture, scheduling, ownership and residency |
| [experiments/](experiments/README.md) | Dataset workflows, launchers, queues and reusable training tools |
| [configs/](configs/README.md) | Saved architecture/training presets and dataset provenance |
| [analysis/](analysis/README.md) | Patch-age performance and emission-boundary probes |
| [profiling/](profiling/README.md) | Shared runtime/VRAM measurement infrastructure |
| [diagnostics/](diagnostics/README.md) | Standalone timing/memory diagnostics and load stress; no automatic preflight |
| [docs/](docs/README.md) | User-designated documents, with plans and reports in their subdirectories |
| [tests/](tests/README.md) | Focused mathematical and execution-contract controls |
| [tmp/](tmp/README.md) | Temporary scripts, one-off checks and development scratch files |
| [cache/](cache/README.md) | Reusable compiler and backend caches |
| data/ | Ignored datasets and preparation metadata |
| runs/ | Ignored generated logs, checkpoints, reports and probe caches |

## Usage

Run from the repository root with `.venv/bin/python` and PyTorch 2.15.0+cu132.
Keep `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero.

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/MODEL
```

Use saved configs for model/training settings. Current PG19 hierarchy presets use
an adjustable 50% per-window emission ceiling (`--emission-ceiling`, `none` to
remove it); rejected windows retain gate-penalty training. Training filters
all-NUL windows. [Protocol, ceiling behavior and rationale](docs/reports/IMPLEMENTATION_REFERENCE.md#environment-and-training-protocol).

Temporary scripts belong in `tmp/`; datasets and generated artifacts stay out of
Git. READMEs contain navigation and usage. Keep explanations, results and
interpretation in [docs/reports/](docs/reports/README.md).
