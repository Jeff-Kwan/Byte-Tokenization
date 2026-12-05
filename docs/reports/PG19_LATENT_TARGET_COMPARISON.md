# PG19 256D latent-target comparison

All four optimized residual/next-target queue runs completed training and full
validation. All rows use one epoch, 42,792 optimizer steps, B16/T16384 and the
same 1,089 validation windows / 17,397,435 scored bytes, with threshold-0.5 emissions.
All widths are 256 throughout. New runs use G2, confidence penalty 0.1, latent
weight 0.1, no dedup and committed optimized native execution (235814d).

Training time is training-summary elapsed time, including in-loop compile/capture,
logging and checkpoints, excluding initial setup and validation. Historical runs
used different runtime implementations; times are practical whole-training costs,
not matched measurements of the new compiler optimization. Each row is one seed.

| Model | G | Confidence weight | Latent objective | Val NLL | PPL | Val emission | Training min |
|---|---:|---:|---|---:|---:|---:|---:|
| Baseline [2] | 1 | 0 | — | 1.1747 | 3.2370 | — | 23.98 |
| Baseline [4] | 1 | 0 | — | 1.0114 | 2.7496 | — | 92.90 |
| Baseline [8] | 1 | 0 | — | 0.9318 | 2.5391 | — | 185.31 |
| Bilinear [1,2]+[1] | 2 | 0 | — | 1.0312 | 2.8045 | 19.84% | 53.10 |
| FiLM [1,2]+[1] | 3 | 0 | — | 1.0552 | 2.8727 | 19.32% | 57.63 |
| Bilinear [1,2]+[1] | 3 | 0 | — | 1.0340 | 2.8123 | 27.90% | 63.59 |
| Flex [1,2]+[1] | 3 | 0 | — | 1.1393 | 3.1247 | 2.20% | 54.06 |
| Bilinear [1,2]+[1] | 2 | 0.1 | dense next | 1.0190 | 2.7705 | 33.28% | 62.08 |
| **Bilinear [1,2]+[1] (new)** | 2 | 0.1 | dense residual | 1.0265 | 2.7912 | 31.81% | 62.47 |
| Bilinear [1,2]+[1] | 2 | 0.1 | low-rank next | 1.0098 | 2.7451 | 36.83% | 63.05 |
| **Bilinear [1,2]+[1] (new)** | 2 | 0.1 | low-rank residual | 1.0199 | 2.7729 | 30.35% | 61.58 |
| Bilinear [1,2]+[1] | 2 | 0.1 | — | 1.0139 | 2.7563 | 35.23% | 60.61 |
| Bilinear [2,4]+[2] | 2 | 0 | — | 1.1249 | 3.0800 | 0.00% | 65.20 |
| **Bilinear [2,4]+[2] (new)** | 2 | 0.1 | low-rank next | 1.1912 | 3.2911 | 20.95% | 68.25 |
| **Bilinear [2,4]+[2] (new)** | 2 | 0.1 | low-rank residual | 1.2133 | 3.3645 | 13.23% | 59.93 |
| Bilinear [2,4]+[2] | 2 | 0.1 | — | 1.4280 | 4.1706 | 0.04% | 53.91 |

## New-run telemetry

| Model / latent target | Final batch train NLL | Final latent loss | Mean step ms | Whole-run GPU | Last logged interval GPU | Ceiling skipped windows |
|---|---:|---:|---:|---:|---:|---:|
| Bilinear [1,2]+[1] / dense residual | 1.0205 | 0.0495 | 87.58 | 90.24% | 99.64% | 0.07% |
| Bilinear [1,2]+[1] / low-rank residual | 1.0113 | 0.0391 | 86.34 | 91.62% | 99.55% | 0.11% |
| Bilinear [2,4]+[2] / low-rank next | 1.1828 | 0.1587 | 95.70 | 87.65% | 98.85% | 25.38% |
| Bilinear [2,4]+[2] / low-rank residual | 1.2002 | 0.3712 | 84.03 | 87.19% | 99.00% | 38.70% |

Residual prediction did not outperform full next-state prediction in the shallow
hierarchy. Low-rank full-state remains the best shallow hierarchy PPL (2.7451),
close to the [4] baseline (2.7496); that small difference is not a statistical claim.
Dense/low-rank residual PPLs are 2.7912/2.7729, both worse than the no-latent
confidence-0.1 control (2.7563).

Deep latent models retain nonzero final emission (20.95%/13.23%), unlike the
near-collapsed confidence-0.1 no-latent control (0.0402%). Nevertheless, their PPL
remains poor (3.2911/3.3645), worse than the shallow hierarchies. Ceiling rejection
removed prediction/RL training on 25.38%/38.70% of submitted window-groups across
the epoch. This is a material training disruption; lower mean runtime cannot be
interpreted as pure computational efficiency or evidence of healthy training.
Final validation scores all windows. Detailed evolution was not analyzed here.

Latent loss is final-training-batch SmoothL1, not validation loss. Residual and
full-state targets have different distributions; their raw losses are not a
common quality scale. Final train NLL is also a single logged batch, not epoch mean.

## Sources

- Baseline [2], G1, confidence 0, —: [validation](../../runs/pg19-16k/wide-queue-20261203-172321/01-256d-baseline-2/evaluation.json), [training summary](../../runs/pg19-16k/wide-queue-20261203-172321/01-256d-baseline-2/training-summary.json).
- Baseline [4], G1, confidence 0, —: [validation](../../runs/pg19-16k/wide-queue-20261203-172321/02-256d-baseline-4/evaluation.json), [training summary](../../runs/pg19-16k/wide-queue-20261203-172321/02-256d-baseline-4/training-summary.json).
- Baseline [8], G1, confidence 0, —: [validation](../../runs/pg19-16k/prepared-g2-native-20261204-173453/07-256d-baseline-8/evaluation.json), [training summary](../../runs/pg19-16k/prepared-g2-native-20261204-173453/07-256d-baseline-8/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0, —: [validation](../../runs/pg19-16k/bilinear-256d-g2-20261204-145717/01-bilinear-g2/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-256d-g2-20261204-145717/01-bilinear-g2/training-summary.json).
- FiLM [1,2]+[1], G3, confidence 0, —: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/01-film/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/01-film/training-summary.json).
- Bilinear [1,2]+[1], G3, confidence 0, —: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/02-bilinear/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/02-bilinear/training-summary.json).
- Flex [1,2]+[1], G3, confidence 0, —: [validation](../../runs/pg19-16k/shared-256d-queue-20261204-111626/03-flex/evaluation.json), [training summary](../../runs/pg19-16k/shared-256d-queue-20261204-111626/03-flex/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0.1, dense next: [validation](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/02-256d-bilinear-confidence-latent-dense/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/02-256d-bilinear-confidence-latent-dense/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0.1, dense residual: [validation](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/01-256d-bilinear-1-2-post1-dense-residual/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/01-256d-bilinear-1-2-post1-dense-residual/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0.1, low-rank next: [validation](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/03-256d-bilinear-confidence-latent-low-rank/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/03-256d-bilinear-confidence-latent-low-rank/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0.1, low-rank residual: [validation](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/02-256d-bilinear-1-2-post1-lowrank-residual/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/02-256d-bilinear-1-2-post1-lowrank-residual/training-summary.json).
- Bilinear [1,2]+[1], G2, confidence 0.1, —: [validation](../../runs/pg19-16k/prepared-g2-native-20261204-173453/01-256d-bilinear-confidence/evaluation.json), [training summary](../../runs/pg19-16k/prepared-g2-native-20261204-173453/01-256d-bilinear-confidence/training-summary.json).
- Bilinear [2,4]+[2], G2, confidence 0, —: [validation](../../runs/pg19-16k/prepared-g2-native-20261204-173453/08-256d-bilinear-2-4-post2/evaluation.json), [training summary](../../runs/pg19-16k/prepared-g2-native-20261204-173453/08-256d-bilinear-2-4-post2/training-summary.json).
- Bilinear [2,4]+[2], G2, confidence 0.1, low-rank next: [validation](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/03-256d-bilinear-2-4-post2-lowrank-next/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/03-256d-bilinear-2-4-post2-lowrank-next/training-summary.json).
- Bilinear [2,4]+[2], G2, confidence 0.1, low-rank residual: [validation](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/04-256d-bilinear-2-4-post2-lowrank-residual/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/04-256d-bilinear-2-4-post2-lowrank-residual/training-summary.json).
- Bilinear [2,4]+[2], G2, confidence 0.1, —: [validation](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/01-256d-bilinear-2-4-post2-confidence/evaluation.json), [training summary](../../runs/pg19-16k/bilinear-latent-native-20261205-041900/01-256d-bilinear-2-4-post2-confidence/training-summary.json).
