# PG19 256D baseline and fusion comparison

All five runs completed one epoch (42,792 optimizer steps), B16/T16384,
seed 5678, LR 1e-3 cosine to 1e-4 and AdamW decay 0.1. The hierarchy runs
use G3, dedup off, shared downstream providers, per-window mean-p-squared
penalty 0.1, confidence penalty 0 and a 50% emission ceiling.

| 256D model | Validation NLL | Byte PPL | Validation emission | Training time | Mean step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline [2] | 1.1747 | 3.2370 | — | 23m 59s | 33.63 ms |
| Baseline [4] | 1.0114 | 2.7496 | — | 1h 32m 54s | 130.26 ms |
| Hierarchy FiLM [1,2]+[1] | 1.0552 | 2.8727 | 19.32% | 57m 38s | 80.80 ms |
| Hierarchy bilinear [1,2]+[1] | 1.0340 | 2.8123 | 27.90% | 1h 03m 35s | 89.16 ms |
| Hierarchy Flex [1,2]+[1] | 1.1393 | 3.1247 | 2.20% | 54m 04s | 75.80 ms |

Validation is deterministic at p>=0.5 on the same 1,089 windows / 17,397,435
scored bytes. NLL is in nats per byte. Baselines have no emission gate; their
emission entries are inapplicable. The [2] baseline has two SWA layers; [4] and
the hierarchies use SWA outside and two global RoPE layers in the middle.

Training time is the training-summary elapsed timer: it includes training-loop
captures, logging and checkpoint overhead, but excludes initial model/runtime
setup and post-training validation. Mean step is that total divided by 42,792,
not the last logging interval or an isolated GPU kernel measurement.
Baselines are the earlier completed runs; hierarchies use the subsequently
integrated allocator and shared-pool runtime. This is a practical training
comparison, not a matched isolation of fusion arithmetic or scheduler speedup.

Bilinear has the lowest hierarchy validation PPL (2.8123), 2.28% above the [4]
baseline (2.7496), with 31.5% less recorded training time. FiLM and Flex are also
faster than [4] in these runs. Flex emits at only 2.20%, compared with 19.32%
FiLM and 27.90% bilinear, and has the highest hierarchy PPL. This association
does not isolate the causal effect of compression or fusion. Each result is one
seed, without replication-based uncertainty estimates.

## Evidence

- Baseline [2]: [validation](../../runs/pg19-16k/wide-queue-20261203-172321/01-256d-baseline-2/evaluation.json), [training summary](../../runs/pg19-16k/wide-queue-20261203-172321/01-256d-baseline-2/training-summary.json), [configuration](../../runs/pg19-16k/wide-queue-20261203-172321/01-256d-baseline-2/config.json).
- Baseline [4]: [validation](../../runs/pg19-16k/wide-queue-20261203-172321/02-256d-baseline-4/evaluation.json), [training summary](../../runs/pg19-16k/wide-queue-20261203-172321/02-256d-baseline-4/training-summary.json), [configuration](../../runs/pg19-16k/wide-queue-20261203-172321/02-256d-baseline-4/config.json).
- Hierarchy FiLM [1,2]+[1]: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/01-film/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/01-film/training-summary.json), [configuration](../../runs/pg19-16k/shared-256d-queue-20261204-111626/01-film/config.json).
- Hierarchy bilinear [1,2]+[1]: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/02-bilinear/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/02-bilinear/training-summary.json), [configuration](../../runs/pg19-16k/shared-256d-queue-20261204-111626/02-bilinear/config.json).
- Hierarchy Flex [1,2]+[1]: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/03-flex/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/03-flex/training-summary.json), [configuration](../../runs/pg19-16k/shared-256d-queue-20261204-111626/03-flex/config.json).
