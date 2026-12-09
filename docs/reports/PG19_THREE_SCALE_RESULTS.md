# PG19 three-scale hierarchy results

Updated 2026-12-09. This report covers the staged penalty/discount study, the
one-tenth upper-penalty follow-up, and the seven-run middle-encoder/depth study.
All 15 runs completed one epoch of training; 14 completed validation. The
probability-plus-latent stage-1 arm failed in validation after finishing training.
The earlier four attempts that failed before completing training are excluded
from performance rankings and recorded under failures below.

## Findings

- Reducing the upper softplus weight from 0.05 to 0.005 increased deterministic
  upper emission from 1.22% to 46.13% and improved PPL from 2.9510 to 2.8333 in the
  matched lower-penalty/discount/no-latent configuration with ceilings [0.5,0.5].
- With ceilings [0.5,0.8], shallow MHA and SWA middle encoders without latent NTP
  performed similarly: PPL 2.8418 versus 2.8447, about 76–77 min training.
- Top latent NTP λ=1 coincided with near-zero deterministic upper routing
  and worse PPL for both middle mixers. A small latent regression loss did not
  imply better byte prediction.
- Increasing depth to [1,2,2]+[2,1] also produced sparse upper routing and worse
  PPL in this screen, despite latent NTP being off.
- The best hierarchy in the seven-run comparison used 47.0% of the [6] baseline's
  measured training time, with 4.34% higher PPL. This is a practical training
  tradeoff, not a matched-kernel speedup or a claim of equal model quality.

These are single-seed observations. The results do not isolate why latent NTP or
extra depth changes routing, and do not establish that upper routing alone causes
the prediction differences.

## Shared protocol and definitions

All models are 256D, four heads, with PG19 B16/T16384, one epoch/42,792 optimizer
steps, seed 5678, shared cosine LR 3e-4→3e-5 and global gradient clipping 1. AdamW
weight decay is 0.1 with the existing bias/norm exclusions. Each queued run starts
from fresh initialization; stage 2 does not resume the selected model's weights.
Hierarchies use G2, no dedup, compiled native variable regions, and fixed byte
encoder/gate, pooling-preparation, policy/layout and result replay. Baselines use
G1 and their whole-baseline compilation/full-step replay path. Training windows containing only NUL bytes are filtered.

Hierarchy fusion is bilinear co-modulation with mean-query Flex pooling. The top
encoder always uses global causal MHA with coarse-index RoPE. The byte encoder
and both receiving-scale decoders use SWA, window 512. A notation such as
[1,2,2]+[2,1] lists encoder depths byte→middle→top, then decoder depths
byte, middle; thus it has eight transformer blocks in total.

Latent NTP, where enabled, is selected-route, top-only, low-rank full-state
next-patch SmoothL1 regression, bottleneck 128 and λ=1. Targets are detached
post-pooling states. It is not part of the REINFORCE reward. The defaults for
both per-raw-byte routing discounts are 0.999; E/G change only the upper discount
to 0.9995. Softplus uses exponent k=2 throughout these studies.

Validation uses the same 1,089 windows/17,397,435 scored bytes, with deterministic
p≥0.5 emissions and no truncation ceiling. Lower emission is the proportion of
eligible byte positions emitted; upper emission is conditional on eligible middle
tokens. **Top/raw** is top tokens per raw byte, not the conditional upper rate.
Validation retains saved G2; identical deterministic routes do not constitute
independent replicates. Mean p and stochastic training rates are separate from
thresholded validation emission.

Ceilings apply independently to sampled trajectories on each native axis. They
retain earliest budgeted boundaries; they do not skip windows. Rewards use the
executed boundaries and REINFORCE scores the original samples. Ceiling-hit counts
below are cumulative unique window-groups across the 684,672 submitted training
windows, counted once even if multiple routes or levels exceed their budgets.

Training minutes come from `training-summary.json`: they include in-loop
compilation, capture, logging and checkpoints, and exclude initial setup and
final validation. GPU utilization and allocator peaks are whole-training
telemetry. Historical timing is not a controlled performance benchmark.

## Stage 1: penalty family and latent NTP

Architecture [1,1,2]+[1,1], MHA middle/top encoders, ceilings [0.5,0.5], discounts
[0.999,0.999]. A/B use per-level mean-p-squared weights [0.5,0.5] and confidence
weights [0.5,0.5], K4, with softplus off. C/D use softplus weights [0.05,0.05],
with probability/confidence penalties off.

| Arm | Validation PPL | Lower emission | Upper emission | Top/raw | Training min |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: probability + confidence | 3.2094 | 11.09% | 0.0000% | 0.0000% | 72.0 |
| B: A + top latent | Validation failed | — | — | — | 72.7 |
| C: softplus | 2.9510 | 30.60% | 1.2169% | 0.3724% | 74.2 |
| D: C + top latent | 3.0503 | 25.33% | 0.0000% | 0.0000% | 74.1 |

B finished all 42,792 training steps, but validation failed with an Inductor fusion
assertion (`expected rnumel1 == 1 and rnumel2 != 1, got 1 and 1`). There is no
validated PPL or deterministic emission rate for B; its training NLL must not be
substituted. Its final training batch had lower/upper sampled rates 2.79%/1.94%,
NLL 1.1820 and latent loss 0.00332. The compiler failure remains unresolved.

C was automatically selected as the lowest validation PPL among successful arms
with **both** deterministic native emission rates strictly below 40%. B was
excluded because validation failed. A/D had zero deterministic top emissions;
this does not mean they had zero stochastic top execution during training.

## Stage 2 and one-tenth upper penalty

These runs retain C's architecture, no latent NTP, lower softplus weight 0.05,
probability/confidence weights 0, exponent 2 and ceilings [0.5,0.5]. E/F/G are fresh
same-seed fits; C serves as the existing anchor, not another rerun.

| Arm | Upper softplus weight | Upper discount | Validation PPL | Lower emission | Upper emission | Top/raw | Training min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0.05 | 0.999 | 2.9510 | 30.60% | 1.2169% | 0.3724% | 74.2 |
| E | 0.05 | 0.9995 | 2.9504 | 32.23% | 0.9816% | 0.3164% | 74.2 |
| F | 0.025 | 0.999 | 2.9586 | 35.44% | 2.7218% | 0.9646% | 75.3 |
| G | 0.025 | 0.9995 | 2.9574 | 35.73% | 2.1493% | 0.7681% | 76.2 |
| Upper one-tenth | 0.005 | 0.999 | 2.8333 | 33.82% | 46.1334% | 15.6024% | 76.6 |

E's improvement over C was only 0.0007 PPL. F/G increased upper routing somewhat
but did not improve PPL. The larger upper-penalty reduction to 0.005 produced the
clearer change: 4.0% lower PPL than C, with 15.60% top tokens/raw byte. This arm
would not satisfy the original stage 2 selection screen's upper emission <40%
condition; it is a separate, explicitly requested follow-up.

The one-tenth run hit the upper training ceiling in 3,551 window-groups
(0.519%); the lower ceiling never triggered. The later MHA/no-latent comparison
has identical resolved config values except its output path and upper ceiling
0.5→0.8, and identical frozen model/runtime source. Its truncation count fell to
zero, while PPL changed 2.8333→2.8418. Raising the cap did not improve PPL in this
single comparison; this does not establish an optimal cap.

## Middle encoder, latent NTP and depth comparison

All six hierarchy arms here use ceilings [0.5,0.8], softplus [0.05,0.005], k=2,
probability/confidence penalties 0, and discounts [0.999,0.999].

The new [6] baseline is 1 SWA + 4 global MHA + 1 SWA. The reused [8] baseline is the
matching low-LR **1 SWA + 6 global MHA + 1 SWA** run. It is not the earlier high-LR
2 SWA + 4 MHA + 2 SWA baseline reported elsewhere with PPL 2.5391.

| Model / middle encoder / top latent | Validation PPL | Lower emission | Upper emission | Top/raw | Training min |
| --- | ---: | ---: | ---: | ---: | ---: |
| [8] baseline, reused | 2.6459 | — | — | — | 230.9 |
| [6] baseline | 2.7235 | — | — | — | 162.5 |
| [1,1,2]+[1,1], MHA, off | 2.8418 | 33.72% | 46.4484% | 15.6641% | 76.4 |
| Same, MHA, latent λ=1 | 3.0335 | 29.87% | 0.0632% | 0.0189% | 75.6 |
| Same, SWA, off | 2.8447 | 37.18% | 47.6593% | 17.7216% | 76.9 |
| Same, SWA, latent λ=1 | 3.0505 | 27.80% | 0.0355% | 0.0099% | 67.0 |
| [1,2,2]+[2,1], MHA, off | 2.9384 | 18.18% | 0.4022% | 0.0731% | 84.2 |
| Same, SWA, off | 2.9479 | 16.09% | 0.7069% | 0.1137% | 78.3 |

The MHA/SWA shallow no-latent gap is 0.0029 PPL. Their learned lower/top token
rates differ, so timings do not isolate the mixer's intrinsic cost at matched
compression. Added top latent NTP worsened shallow PPL by 0.1917 (MHA) and 0.2058
(SWA), accompanied by nearly absent deterministic top routing. The deeper models
performed worse than their shallow no-latent counterparts and also routed very
few top tokens. Whether the top path contributes useful conditioning is not
established by emission count alone; no coarse-state ablation was run here.

### Stochastic versus deterministic upper routing

| Latest hierarchy | Final batch sampled upper rate | Validation mean upper p | Validation thresholded upper rate | Final batch latent loss |
| --- | ---: | ---: | ---: | ---: |
| [1,1,2]+[1,1], MHA, off | 40.73% | 39.47% | 46.4484% | — |
| Same, MHA, latent λ=1 | 8.49% | 8.34% | 0.0632% | 0.01062 |
| Same, SWA, off | 43.30% | 42.10% | 47.6593% | — |
| Same, SWA, latent λ=1 | 5.98% | 6.17% | 0.0355% | 0.00599 |
| [1,2,2]+[2,1], MHA, off | 8.80% | 8.30% | 0.4022% | — |
| Same, SWA, off | 9.28% | 8.64% | 0.7069% | — |

The latent and deeper models still sample upper emissions during training. Their
low deterministic rates indicate few eligible positions cross p=0.5, not a lack
of all upper policy training. These summaries cannot distinguish a shared gate
bias from confident sparse decisions; that needs the probability distribution
and conditional emit/skip confidence probes. Final batch statistics are neither
epoch averages nor measurements on the validation text. Latent losses are on
moving learned targets and different sets of valid patch pairs, and are not a
common quality scale across models.

### Latest-run runtime and capacity telemetry

| Model / middle / latent | Whole-training GPU | Peak allocated GiB | Peak reserved GiB | Capped window-groups |
| --- | ---: | ---: | ---: | ---: |
| [6] baseline | 99.46% | 15.41 | 15.72 | — |
| [1,1,2]+[1,1], MHA, off | 83.66% | 12.51 | 18.17 | 0 |
| Same, MHA, latent λ=1 | 76.27% | 11.43 | 17.06 | 0 |
| Same, SWA, off | 83.64% | 13.33 | 18.86 | 7 |
| Same, SWA, latent λ=1 | 79.86% | 11.98 | 17.30 | 0 |
| [1,2,2]+[2,1], MHA, off | 80.97% | 16.72 | 22.78 | 0 |
| Same, SWA, off | 82.15% | 14.52 | 19.71 | 0 |

The seven SWA/no-latent truncations were **lower-level** hits (0.00102% of
submitted window-groups), not upper-level hits. Every other hierarchy in this
queue had zero ceiling hits. Earlier A/B each hit once; D hit three times; E/F
once each; C/G never hit.

Every completed three-scale training summary reports one capture in each of the
four fixed regions (encoder/gate, preparation, layout, result), four captures in
total, and 42,792 calls each for middle, selected and packed-reward execution.
Variable regions use compiled native execution; these capture counters do not
count native compiler variants or their compilation time. Fixed capture counts
alone cannot explain the GPU utilization gap. Allocator reserved peaks include
unused reservation and graph pools; they are not the live tensor working set.
No profiler was attached for this report, and no new speed measurements were run.

## Controls, failures and remaining uncertainty

- All comparisons use one seed. The A–D selection is validation-based tuning;
  subsequent comparisons on the same validation split are not independent
  test-set confirmation. No confidence interval or significance claim is made.
- Equal step counts do not imply equal FLOPs or active parameter use: routing,
  native padding and the optional latent objective alter work. Both depth and
  placement change in the [1,2,2]+[2,1] variants; they are not a pure one-layer
  ablation. Learned sparse routing can bypass intended top computation.
- Validation is uncapped and deterministic, whereas training samples and
  truncates. Their compute regimes and emission rates must not be conflated.
  Training cap events measure sampled pre-truncation demand.
- Original attempts in `three-scale-stage1-20261208-013024` failed before full
  training because static exact-length SWA mask metadata specialized compressed
  lengths and exhausted Dynamo's limit. Capacity masks with symbolic logical
  lengths plus device normalization corrected that problem. Failed artifacts
  are retained, and fresh restarted fits supply the results above. The limit
  was not increased and compilation was not bypassed.
- B's later validation-only Inductor assertion is a separate open issue. Its
  learned checkpoint remains usable evidence, but no validation result is
  inferred or silently supplied from a fallback implementation.
- Source snapshots and allocator/compiler history differ for the historical [8]
  baseline. The practical runtime comparison must not be attributed entirely
  to one architecture or one optimization. All reported models use the same
  requested B/T and the stated G; no microbatch substitution is used.
- Recent repository helper/wrapper cleanup occurred after these experiments.
  Their frozen source and saved configs are authoritative. CPU-only cleanup
  controls do not establish fresh GPU performance after that cleanup.
- Boundary placement, within-patch aging and causal top-state utility were not
  newly measured for this report. High upper emission does not by itself prove
  useful top-state learning, and a low latent loss does not prove collapse's
  mechanism. The present evidence supports a routing/PPL association.

## Evidence index

[Portable setup and reproduction commands](REPRODUCIBILITY.md#reported-configurations)
regenerate these studies without access to the ignored artifact directories.

Each linked run directory contains its resolved config, final weights, console
log and training summary; successful validation adds `evaluation.json`. Queue
roots hold manifests, completion/status records and frozen source hashes. The
report is assembled from those files; no training or inference was launched.

| Label | Run artifacts |
| --- | --- |
| A: probability + confidence | [01-A-probability](../../runs/pg19-16k/three-scale-stage1-restart-20261208-1410/01-A-probability/) |
| B: A + top latent | [02-B-probability-latent](../../runs/pg19-16k/three-scale-stage1-restart-20261208-1410/02-B-probability-latent/) |
| C: softplus | [03-C-softplus](../../runs/pg19-16k/three-scale-stage1-restart-20261208-1410/03-C-softplus/) |
| D: C + top latent | [04-D-softplus-latent](../../runs/pg19-16k/three-scale-stage1-restart-20261208-1410/04-D-softplus-latent/) |
| E | [01-E-from-C](../../runs/pg19-16k/three-scale-stage2-restart-20261208-1410/01-E-from-C/) |
| F | [02-F-from-C](../../runs/pg19-16k/three-scale-stage2-restart-20261208-1410/02-F-from-C/) |
| G | [03-G-from-C](../../runs/pg19-16k/three-scale-stage2-restart-20261208-1410/03-G-from-C/) |
| Upper one-tenth | [01-softplus-upper-tenth](../../runs/pg19-16k/three-scale-upper-tenth-20261208-215530/01-softplus-upper-tenth/) |
| [6] baseline | [01-256d-baseline-6-1swa-4mha-1swa](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/01-256d-baseline-6-1swa-4mha-1swa/) |
| [1,1,2]+[1,1], MHA, off | [02-256d-bilinear-1-1-2-post1-1-middle-mha](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/02-256d-bilinear-1-1-2-post1-1-middle-mha/) |
| Same, MHA, latent λ=1 | [03-256d-bilinear-1-1-2-post1-1-middle-mha-top-latent1](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/03-256d-bilinear-1-1-2-post1-1-middle-mha-top-latent1/) |
| Same, SWA, off | [04-256d-bilinear-1-1-2-post1-1-middle-swa](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/04-256d-bilinear-1-1-2-post1-1-middle-swa/) |
| Same, SWA, latent λ=1 | [05-256d-bilinear-1-1-2-post1-1-middle-swa-top-latent1](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/05-256d-bilinear-1-1-2-post1-1-middle-swa-top-latent1/) |
| [1,2,2]+[2,1], MHA, off | [06-256d-bilinear-1-2-2-post2-1-middle-mha](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/06-256d-bilinear-1-2-2-post2-1-middle-mha/) |
| Same, SWA, off | [07-256d-bilinear-1-2-2-post2-1-middle-swa](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/07-256d-bilinear-1-2-2-post2-1-middle-swa/) |
| Reused [8] baseline | [Run artifacts](../../runs/pg19-16k/bilinear-1-6-objectives-20261206-235827/01-256d-baseline-8-1swa-6mha-1swa/) |

[Implementation and verification history](THREE_SCALE_IMPLEMENTATION.md) ·
[Current method and runtime contracts](IMPLEMENTATION_REFERENCE.md#three-scale-composition-and-credit)
