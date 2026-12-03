# PG19 128D baseline and fusion comparison — 3 December 2026

All five runs completed training and validation successfully. **Co-modulation is the best hierarchy: PPL 3.1243, close to the [4] baseline’s 3.1047.** FiLM has higher PPL and frequent word-internal boundaries; Flex produces much longer patches but loses predictive quality.

## Matched protocol

One PG19 epoch, 42,792 optimizer steps; batch 16 × 16,384 bytes; width 128, four heads; SWA window 512 outside, causal global Flash SDPA with coarse-index RoPE in the middle. [2] has only the two SWA layers; [4] has two additional global middle layers. Hierarchies use [1,2]+[1], mean-query Flex pooling, one NTP gradient route plus G3 REINFORCE rewards (discount 0.999), λ_emit=0.1 times the per-window squared mean probability, no confidence penalty, and a 50% per-window sampled emission ceiling. AdamW LR 1e-3 cosine to 1e-4, weight decay 0.1 with bias/norm exclusions; seed 5678. All-NUL training windows filtered. PyTorch 2.15.0+cu132 on RTX 5090; frozen source commit 599e19e.

Validation uses deterministic p≥0.5 emissions, 1,089 windows / 17,397,435 real bytes with masked padding. Every validation window is scored; the training ceiling is disabled for validation.

## Validation and runtime

| Model | Validation NLL (nats/byte) | PPL | Emission | Mean predicted p | Training | End-to-end | Mean training ms/step | Final logged training NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [2] baseline | 1.297204 | 3.6591 | — | — | 10.91 min | 11.65 min | 15.29 | 1.277610 |
| [4] baseline | 1.132916 | 3.1047 | — | — | 46.77 min | 47.57 min | 65.57 | 1.116396 |
| FiLM | 1.169978 | 3.2219 | 25.12% | 25.17% | 32.28 min | 33.31 min | 45.26 | 1.152553 |
| Co-modulation | 1.139199 | 3.1243 | 19.58% | 19.47% | 42.31 min | 43.05 min | 59.33 | 1.124306 |
| Flex | 1.245806 | 3.4757 | 5.58% | 5.58% | 29.56 min | 30.45 min | 41.45 | 1.232082 |

Co-modulation is 0.63% worse in PPL than [4], with 9.5% less recorded training time. Flex saves 36.8% training time but has 12.0% worse PPL. All hierarchies beat the [2] fine-only ablation.

Training time is the trainer’s recorded loop time, including in-loop compilation/capture, logging and checkpoint work. End-to-end spans worker launch through final validation and also includes setup. Final training NLL is one logged batch, not an epoch average. These are one-seed outcomes, not statistical architecture rankings. GPU utilization, peak VRAM and gate-logit confidence were not recorded in these summaries; mean p is not a confidence metric.

## Execution and ceiling statistics

| Hierarchy | Selected replay hit rate | Reward replay hit rate | Selected/reward captures | Selected/reward evictions | Actual / padded coarse volume | Ceiling skips |
|---|---:|---:|---:|---:|---:|---:|
| FiLM | 99.43% | 99.50% | 6 / 6 | 3 / 2 | 78.31% | 0 / 684,672 (0.0000%) |
| Co-modulation | 95.00% | 92.36% | 144 / 258 | 141 / 251 | 54.90% | 450 / 684,672 (0.0657%) |
| Flex | 98.56% | 98.69% | 12 / 21 | 9 / 15 | 33.79% | 17 / 684,672 (0.0025%) |

Replay coverage is high for all three models. Actual/padded volume measures packing efficiency, not GPU utilization: lower emission does not translate proportionally into less served work. Co-modulation triggered the ceiling in 444 batches; Flex in 17; FiLM never did. Each rejected window retains its emission penalty but skips downstream NTP and REINFORCE. These small differences in training exposure are part of the observed runs.

## Emission probe: distinct tokenization regimes

Both essential probes had already completed. Their manifests reference these exact final checkpoints; all three checkpoint hashes were verified against the files. The probes share 32 full validation windows (524,288 bytes), seed 1234, threshold 0.5. Subset rates therefore differ slightly from full validation.

| Model | Subset emission | Mean / median / P90 patch bytes | Cuts after whitespace | Cuts inside words | Eligible words split |
|---|---:|---:|---:|---:|---:|
| FiLM | 25.26% | 3.96 / 3 / 7 | 0.08% | 84.56% | 89.20% |
| Co-modulation | 19.77% | 5.06 / 5 / 9 | 97.59% | 0.00% | 0.00% |
| Flex | 5.74% | 17.42 / 12 / 43 | 33.06% | 0.06% | 0.00% |

- **FiLM:** 51.46% of cuts follow a word’s first character; 92.30% follow consonants. It splits 89.20% of eligible words, often isolating initial consonants.
- **Co-modulation:** 88.01% of cuts follow spaces and 9.58% follow newlines. No eligible word is split in this subset; patches closely resemble words with trailing separators.
- **Flex:** cuts concentrate after newlines (33.06%), commas (24.25%) and periods (14.17%). It tends toward punctuation-delimited multiword spans; no eligible word is split, despite a small fraction of cuts classified inside words. Edge/single-character exclusions and different denominators explain why those statistics can coexist.

Boundary cuts occur **after** the emitted byte. ASCII categories overlap; “word” means an ASCII alphanumeric run. These are placement statistics, not evidence that the gate understands lexical or semantic units.

| Boundary pair | Exact F1 | Jaccard |
|---|---:|---:|
| FiLM vs Co-modulation | 0.0082 | 0.0041 |
| FiLM vs Flex | 0.0546 | 0.0280 |
| Co-modulation vs Flex | 0.1859 | 0.1025 |

The policies have little exact boundary overlap. Notably, 53.01% of FiLM cuts have a Co-modulation boundary one byte earlier, consistent with FiLM frequently cutting after the first character where Co-modulation cuts after the preceding separator.

Example from the same validation text:

```text
FiLM:           have s|een s|omething of| t|he s|t|r|ong d|r|iv|ing
Co-modulation:  have |seen |something |of |the |strong |driving
Flex:           h|a|ve seen something of the strong driving\n|
```

## Within-patch age and prediction quality

Age 0 is an emitted byte; +k is k bytes after it; −k is k bytes before the next emission. An emission at j first changes coarse conditioning for prediction of byte j+1. Complete interior patches exclude censored window-edge patches and the artificial first-byte prior.

### Paired change within the same patches

Equal patch weight, length≥4: last interior third NLL minus first interior third. Confidence intervals bootstrap validation windows.

| Model | Complete patches | Paired patches | Early NLL | Late NLL | Late − early | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| FiLM | 132,387 | 65,163 | 0.8087 | 0.9117 | +0.1029 | [+0.0722, +0.1317] |
| Co-modulation | 103,613 | 73,275 | 2.4258 | 0.6734 | -1.7524 | [-1.7987, -1.6943] |
| Flex | 30,021 | 21,305 | 1.3619 | 1.1842 | -0.1777 | [-0.2595, -0.0869] |

**FiLM retains a modest within-patch worsening (+0.103 nats/byte). Co-modulation and Flex improve across patch interiors on this statistic.** Co-modulation’s large decrease is consistent with difficult word beginnings followed by easier continuations. This is not a causal demonstration that coarse information improves or decays with age: each model selects different boundaries and character/difficulty mixtures.

### Integer relative age

NLL nats/byte; parentheses contain byte counts. These bins are byte-weighted and do not hold patch length constant.

| Relative age | FiLM | Co-modulation | Flex |
|---|---:|---:|---:|
| 0 | 2.2516 (132,387) | 0.4144 (103,613) | 1.8101 (30,021) |
| 1 | 0.8979 (115,682) | 2.5728 (91,747) | 1.4465 (22,970) |
| 2 | 0.8298 (87,435) | 1.2072 (88,851) | 1.7568 (21,983) |
| 3 | 0.7117 (65,163) | 1.1220 (73,275) | 1.2076 (21,305) |
| 4 | 0.8050 (45,064) | 0.8775 (53,079) | 0.9885 (20,661) |
| 8 | 0.9017 (7,136) | 0.8084 (12,317) | 1.1216 (17,418) |
| -1 | 0.9776 (115,682) | 0.7883 (91,747) | 0.8374 (22,970) |
| -2 | 0.7268 (87,435) | 0.9725 (88,851) | 1.1588 (21,983) |
| -3 | 0.6690 (65,163) | 1.2465 (73,275) | 1.3491 (21,305) |
| -4 | 0.7001 (45,064) | 1.6194 (53,079) | 1.5498 (20,661) |
| -8 | 1.0179 (7,136) | 2.2056 (12,317) | 1.2979 (17,418) |

### Fractional patch age

0=emission, 1=next emission; endpoints are separate and counted for adjacent complete patches. Interior bin centers follow below.

| Fractional age | FiLM NLL | Co-modulation NLL | Flex NLL |
|---|---:|---:|---:|
| 0.00 | 2.2516 | 0.4144 | 1.8101 |
| 0.05 | 1.3161 | 3.2483 | 1.3543 |
| 0.15 | 1.0497 | 2.9169 | 1.2223 |
| 0.25 | 0.7709 | 2.0619 | 1.1970 |
| 0.35 | 0.8088 | 1.6690 | 1.1940 |
| 0.45 | 0.7178 | 1.2019 | 1.2054 |
| 0.55 | 0.8091 | 0.9205 | 1.2232 |
| 0.65 | 0.7164 | 0.8206 | 1.2240 |
| 0.75 | 0.7725 | 0.5870 | 1.2620 |
| 0.85 | 0.9945 | 0.7854 | 1.3142 |
| 0.95 | 0.9934 | 0.9940 | 1.0567 |
| 1.00 | 2.2515 | 0.4142 | 1.8092 |

The strong boundary spike differs by policy: FiLM emits on relatively difficult consonant positions (age-0 NLL 2.252); Co-modulation emits on easy separators (0.414), followed by harder next bytes. Fractional curves and paired interiors consequently provide more context than treating an age-0 drop/rise as a fusion effect. Sparse integer tails should not be overinterpreted.

## Evidence and plots

- [Frozen queue and all five result directories](../../runs/pg19-16k/comparison128-queue-20261203-093500/manifest.json).
- [Full patch-age results and bin counts](../../runs/analysis-fusion128-20261203/patch-age/patch-age.json); [CSV](../../runs/analysis-fusion128-20261203/patch-age/bins.csv).
- [Full emission statistics and examples](../../runs/analysis-fusion128-20261203/emissions/emission-behavior.json); [rendered boundaries](../../runs/analysis-fusion128-20261203/emissions/BOUNDARIES.md).
- [Probe provenance and checkpoint hashes](../../runs/analysis-fusion128-20261203/patch-age/cache/probe-manifest.json).

![Relative patch-age NLL](../../runs/analysis-fusion128-20261203/patch-age/patch-age.png)

![Emission character categories](../../runs/analysis-fusion128-20261203/emissions/boundary-characters.png)

![Patch lengths](../../runs/analysis-fusion128-20261203/emissions/patch-lengths.png)

This report summarizes the completed frozen runs, before the ongoing source simplification. Probe outputs were reused rather than rerunning inference. Generated arrays, plots, checkpoints and logs remain under ignored runs/.
