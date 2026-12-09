# Experiments

Dataset workflows, launchers and sequential training queues. Reusable training
and validation machinery lives in [tools/](tools/README.md).

| Module or script | Responsibility |
| --- | --- |
| `prepare_pg19.py`, `pg19-source.json` | Official PG19 download/conversion, pinned source catalog and byte/offset fingerprints |
| `data.py` | Corpus access, book/window selection, NUL filtering and training batch construction |
| `prepare_pg19_fusion_queue.py` | Prepare PG19 baseline/fusion comparison queues and frozen source snapshots; launch only when requested |
| `prepare_pg19_three_scale_queue.py` | Prepare the staged three-scale penalty/latent screen; stage2 selects a validation-qualified reference |
| `pg19_queue.py` | Sequential isolated training workers; continue after a failed run |
| `launch-pg19-128d-fusions.sh` | 128D baseline/fusion queue launcher |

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

## Staged three-scale queue

```bash
.venv/bin/python -m experiments.prepare_pg19_three_scale_queue --output runs/pg19-16k/STAGE1
.venv/bin/python -m experiments.prepare_pg19_three_scale_queue --stage1-manifest runs/pg19-16k/STAGE1/manifest.json --output runs/pg19-16k/STAGE2
```

The second command requires stage1 completion and selects the lowest deterministic
validation PPL with both native gate emission rates strictly below40%. No qualifying
run means an error, without a fallback. `--reference A` (or B/C/D) provides an
explicit override. It prepares only E/F/G and reuses stage1's frozen source; it
does not resume weights or rerun the anchor. Both commands prepare only. After an explicit launch request, use
`prepare_pg19_fusion_queue --manifest MANIFEST --launch` for either queue.


## PG19 preparation

```bash
.venv/bin/python -m experiments.prepare_pg19
.venv/bin/python -m experiments.prepare_pg19 --verify
```

`--splits validation` prepares only a requested split; the default is all three.
`--output`, `--cache` and `--workers` control paths and download concurrency.
An interrupted preparation can be rerun using the checked raw cache. Existing
outputs are never overwritten. [Conversion and provenance](../docs/reports/REPRODUCIBILITY.md#pg19-byte-contract).

## Reported follow-ups

`prepare_pg19_three_scale_queue --study NAME --output DIR` prepares one of:

| Study | Configs generated |
| --- | --- |
| `stage1` (default) | A–D probability/confidence versus softplus, with/without top latent NTP |
| `upper-tenth` | Lower/upper softplus weights 0.05/0.005, ceilings 0.5/0.5 |
| `middle-comparison` | [6] baseline followed by the six MHA/SWA, latent and depth variants |
| `baselines` | Low-LR [6] and [8], with one SWA at each edge and global MHA inside |

Every study is preparation-only. Stage2 continues to use `--stage1-manifest`
after choosing an eligible completed reference. [Result/config mapping](../docs/reports/REPRODUCIBILITY.md#reported-configurations).
