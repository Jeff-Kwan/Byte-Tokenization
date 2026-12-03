# Experiments

Training orchestration and dataset-specific workflows live here. Reusable training
machinery lives under `tools/`; launchers, queues and dataset code stay outside it.
Importing modules does not launch training or diagnostics.

## Shared tools

| Module under `tools/` | Responsibility |
| --- | --- |
| `experiment.py` | Training loop, schedule, checkpoints and train/evaluate CLI |
| `config.py` | CLI defaults, configuration normalization and saved JSON loading |
| `model_factory.py` | Construct models from configuration |
| `optimizer.py` | Parameter groups, weight decay, learning rates and optimizer updates |
| `provenance.py` | Runtime/backend identity and run provenance |
| `microbatch.py` | Explicit microbatch gradient accumulation |
| `input_pipeline.py` | Reusable pinned-memory byte staging and transfer lifetime handling |
| `evaluation.py` | Held-out validation, byte-weighted metrics and optional routing controls |
| `scoring.py` | Shared precision and inference-policy dispatch |
| `metrics.py` | Detached loss/emission summaries |
| `training_telemetry.py` | Runtime capacity counters and buffered ceiling events |

The shared command entrypoint is `python -m experiments.tools.experiment`;
use `--help` for training and evaluation arguments. Helpers import their specific
modules directly, for example `experiments.tools.optimizer.make_optimizer`.

## Launchers, queues and datasets

| Module or script | Responsibility |
| --- | --- |
| `data.py` | Corpus access, book/window selection, NUL filtering and training batch construction |
| `prepare_pg19_fusion_queue.py` | Prepare the ordered [2], [4], FiLM, co-modulation and Flex 128D PG19 configurations and frozen source snapshots; launch only when requested |
| `pg19_queue.py` | Sequential isolated training workers; continue after a failed run |
| `launch-pg19-128d-fusions.sh` | 128D baseline/fusion queue launcher |
| `prepare_hg38.py` | Download, prepare and verify hg38 data |
| `prepare-hg38.sh` | hg38 preparation environment and command wrapper |

Queue entrypoints remain `python -m experiments.pg19_queue` and
`python -m experiments.prepare_pg19_fusion_queue`. Training does not automatically
run load stress checks or a preflight. Load diagnostics run only by directly
calling their command in [`diagnostics/`](../diagnostics/README.md).

Model mathematics and model-specific execution adapters belong in
[`model/`](../model/README.md). Generic CUDA scheduling/ownership belongs in
[`cuda_runtime/`](../cuda_runtime/README.md). Research probes belong in
[`analysis/`](../analysis/README.md), and runtime measurements in
[`profiling/`](../profiling/README.md). Keep datasets and generated run artifacts
outside Git.

Training snapshots contain only `experiments/`, `model/` and `cuda_runtime/`
Python source, excluding hidden/generated directories. Profiling and diagnostics
remain repository tools and are not part of frozen training snapshots.
`data.training_windows` is the shared within-book/tail/NUL selection policy.

Temporary launch scripts and development checks belong in [`tmp/`](../tmp/README.md). Keep reusable orchestration here and generated run artifacts in `runs/`.

The ten-run wide comparison queue is prepared with
`python -m experiments.prepare_pg19_fusion_queue --wide --output runs/pg19-16k/NAME`.
Order: 256D then 128-256-128; each has [2], [4], FiLM, bilinear co-modulation, Flex.
Hierarchy settings: G3, dedup on, emission penalty 0.1, no confidence penalty.
The [2] ablations retain only the two outer SWA layers (256D or 128D respectively).
Preparation never launches without `--launch`; no automatic load checks run.
