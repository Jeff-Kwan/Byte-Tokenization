# Byte Tokenization

Learned byte compression for language models: baselines and two-/three-scale hierarchies.

## Repository structure

```text
Byte Tokenization/
├── model/
│   ├── architecture/   # Authoritative model computations
│   ├── objective/      # Training objectives and routed-model behavior
│   └── runtime/        # Model-specific execution adapters
├── cuda_runtime/       # Generic compilation, fixed replay and ownership
├── experiments/
│   └── tools/          # Shared training, validation and configuration tools
├── configs/            # Maintained experiment presets
├── analysis/           # Reusable research probes and generation
├── diagnostics/        # Training profiling, capture journaling and load tools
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
| [cuda_runtime/](cuda_runtime/README.md) | Generic compilation, fixed capture, staging and ownership |
| [experiments/](experiments/README.md) | Dataset workflows, launchers, queues and reusable training tools |
| [configs/](configs/README.md) | Saved architecture/training presets and dataset provenance |
| [analysis/](analysis/README.md) | Patch-age performance and emission-boundary probes |
| [diagnostics/](diagnostics/README.md) | Training timing/VRAM, capture logging and load stress |
| [docs/](docs/README.md) | User-designated documents, with plans and reports in their subdirectories |
| [tests/](tests/README.md) | Focused mathematical and execution-contract controls |
| [tmp/](tmp/README.md) | Temporary scripts, one-off checks and development scratch files |
| [cache/](cache/README.md) | Reusable compiler and backend caches |
| data/ | Ignored datasets and preparation metadata |
| runs/ | Ignored generated logs, checkpoints, reports and probe caches |

## Setup

Use Linux x86-64, Python 3.12, an NVIDIA GPU/driver supporting CUDA 13.2, and a
C++ toolchain (`g++`, `make`). Install `git`, Python's `venv` support and `tmux`
(the latter is only needed for queue launching). The full-size configs target a
32 GB GPU; keep their B/T/G unchanged when comparing reported results.

```bash
git clone https://github.com/Jeff-Kwan/Byte-Tokenization.git
cd Byte-Tokenization
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Create an isolated environment; do not inherit system site-packages. The pinned
PyTorch 2.15.0+cu132 wheel comes from the official CUDA 13.2 index. Keep
`TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero. CUDA toolkit wheels do not replace
the system NVIDIA driver. See [reproduction scope and checks](docs/reports/REPRODUCIBILITY.md).

## Data and reproduction

Run commands from the repository root. Preparation downloads the official PG19
books, writes byte streams/book offsets and verifies the tracked fingerprints.
Allow roughly 25 GB for raw download cache plus prepared data. It never trains.

```bash
.venv/bin/python -m experiments.prepare_pg19
# Existing prepared corpus: verify without network or rewriting it.
.venv/bin/python -m experiments.prepare_pg19 --verify

# Generate portable study settings and frozen source; these commands only prepare.
.venv/bin/python -m experiments.prepare_pg19_three_scale_queue \
  --study middle-comparison --output runs/reproduce/middle
.venv/bin/python -m experiments.prepare_pg19_three_scale_queue \
  --study baselines --output runs/reproduce/baselines
```

The middle comparison contains the seven reported runs in order. The baselines
study can retrain the matching low-LR [6]/[8] references. Also available:
`--study upper-tenth` and the [staged penalty/discount study](experiments/README.md#staged-three-scale-queue).
Configs are generated entirely from tracked presets; no saved weights or local
run directories are required. Prepared manifests contain local resolved paths;
regenerate them after moving machines.

To train only when ready:

```bash
# Serial queue in tmux, skipping to the next arm after an individual failure.
.venv/bin/python -m experiments.prepare_pg19_fusion_queue \
  --manifest runs/reproduce/middle/manifest.json --launch
# Or run one generated JSON config directly, without tmux.
.venv/bin/python -m experiments.pg19_queue train-one \
  --config runs/reproduce/middle/configs/01-baseline-6.json
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/MODEL
```

Choose one training command, not both. There is no calibration or preflight.
Short CPU controls: `.venv/bin/python -m tests.check cpu`. The separately invoked
[GPU workflow](tests/README.md) includes compilation and is not run automatically.

Use saved configs for model/training settings. Current PG19 hierarchy presets use
an adjustable per-window emission ceiling (`--emission-ceiling`, default 50%;
`none` disables it). Three-scale models accept independent lower/upper values
with `--emission-ceilings LOWER UPPER`. Each route retains its earliest budgeted
emissions; all windows continue prediction training. Training filters all-NUL
windows. [Protocol, ceiling behavior and rationale](docs/reports/IMPLEMENTATION_REFERENCE.md#environment-and-training-protocol).

Temporary scripts belong in `tmp/`; datasets and generated artifacts stay out of
Git. READMEs contain navigation and usage. Keep explanations, results and
interpretation in [docs/reports/](docs/reports/README.md).
