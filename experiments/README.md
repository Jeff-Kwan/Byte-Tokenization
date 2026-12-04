# Experiments

Dataset workflows, launchers and sequential training queues. Reusable training
and validation machinery lives in [tools/](tools/README.md).

| Module or script | Responsibility |
| --- | --- |
| `data.py` | Corpus access, book/window selection, NUL filtering and training batch construction |
| `prepare_pg19_fusion_queue.py` | Prepare the ordered [2], [4], FiLM, co-modulation and Flex 128D PG19 configurations and frozen source snapshots; launch only when requested |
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
`--launch` explicitly. `--wide` prepares the 256D and 128-256-128 comparisons.
Queue workers continue after a failed run. Hierarchy replay requires compatible
offline [replay costs](../profiling/README.md); queues do not calibrate them.

`data.training_windows` supplies configured book/tail/NUL filtering. Source
snapshots include `experiments/`, `model/` and `cuda_runtime/` Python files,
excluding hidden/generated directories.

[Model code](../model/README.md) · [Analysis](../analysis/README.md) ·
[Profiling](../profiling/README.md) · [Diagnostics](../diagnostics/README.md)
