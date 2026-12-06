# Experiments

Dataset workflows, launchers and sequential training queues. Reusable training
and validation machinery lives in [tools/](tools/README.md).

| Module or script | Responsibility |
| --- | --- |
| `data.py` | Corpus access, book/window selection, NUL filtering and training batch construction |
| `prepare_pg19_fusion_queue.py` | Prepare PG19 baseline/fusion comparison queues and frozen source snapshots; launch only when requested |
| `pg19_queue.py` | Sequential isolated training workers; continue after a failed run |
| `launch-pg19-128d-fusions.sh` | 128D baseline/fusion queue launcher |
| `prepare_hg38.py` | Download, prepare and verify hg38 data |
| `prepare-hg38.sh` | hg38 preparation environment and command wrapper |

## Usage

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.prepare_pg19_fusion_queue --output runs/pg19-16k/NAME
.venv/bin/python -m experiments.pg19_queue --help
```

Queue preparation writes configs and frozen source without launching; use
`--launch` explicitly. `--wide` prepares the 256D and 128-256-128 comparisons;
`--next-study` prepares the eight-run G2 confidence/expansion/depth queue.
Workers continue after a failed run. Hierarchy training uses compiled native
variable regions and fixed-region replay; baselines retain static full-step replay.
No calibration or variable-graph scheduling is required.
Queue variants reuse the canonical baseline presets rather than duplicate configs.

`data.training_windows` supplies configured book/tail/NUL filtering. Source
snapshots include `experiments/`, `model/` and `cuda_runtime/`, excluding
hidden/generated directories. Old saved execution fields are discarded by config
normalization; newly saved configs contain only supported fields.

[Model code](../model/README.md) · [Analysis](../analysis/README.md) ·
[Diagnostics and profiling](../diagnostics/README.md)

For optional next-patch regression, set `latent_ntp` to `low_rank` and
`lambda_latent_ntp` to its weight (default 0.1); `none` disables the objective.
`latent_ntp_bottleneck` sets the intermediate width, defaulting to half the coarse
width. Validation remains byte prediction only. See the [method reference](../docs/reports/IMPLEMENTATION_REFERENCE.md#optional-coarse-latent-ntp).
