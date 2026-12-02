> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# Width256 hierarchy execution audit

This is the pre-change audit. Whole-preparation/whole-byte-block compilation
and producer-owned replay inputs are now implemented. See the
"Width256 execution improvements" section of OPTIMIZATIONS.md for the matched
before/after measurement, numerical controls and remaining stress-memory limit.

## Scope and evidence

B16×16384, width256, four heads; [4] baseline versus [1,2]+[1] G3
Flex-pooling/FiLM hierarchy. Outer layers SWA512, middle layers causal global
Flash attention. Random init, unchanged LR0 parameters, full AdamW execution.
Existing500-step means:130.30/106.87ms, about100% GPU utilization. Ten-step
raw traces supplied the attribution below. No new training or scheduling sweep.
Selected/reward replay each hit500/500 calls without capture/eviction.

The baseline compiles the entire model before replay. The hierarchy captures
native module execution containing separately compiled norm, MLP, attention and
FiLM regions. Replay removes dispatch between captured kernels; it does not fuse
them. This is a confirmed execution difference, not evidence that replay is
missing. Name-based kernel categories do not establish pure operator costs.

## Repeated tensor movement

Correlating memcpy runtime calls to their following replay launches yields:

| Replay boundary | MiB copied per step | GPU ms |
|---|---:|---:|
| Encoder forward input | 2 | 0.003 |
| Pool preparation forward input | 256 | 0.316 |
| Selected forward inputs | 770.02 | 1.040 |
| Reward forward inputs | 770.52 | 1.037 |
| Pool preparation backward cotangents | 512.02 | 0.686 |
| Encoder backward cotangents | 257 | 0.330 |
| Layout/result/selected-backward and other small inputs | about11 | about0.012 |

Total explicit DtoD is2.52GiB/3.424ms per step. A shared fine tensor is256MiB
(FP32), each K/V is128MiB (BF16), and the padded prefix is256.016MiB (FP32).
Selected and reward each stage those four tensors, plus small metadata.
The generic capture helper creates fresh `zeros_like` sample surfaces;
PyTorch's graphed-callable forward copies each live input whose address differs
from its sample, and backward similarly copies incoming cotangents. Parameters
are detached leaves sharing their original storage; they are not large duplicated
parameter copies at each replay.

Reward replay first stages shared B16 tensors, then gathers K/V and fine rows
to B32 inside the captured computation. It does **not** gather B32 tensors and
then stage those expanded tensors as replay inputs. Gathers remain substantial:
reward K/V materialize512MiB combined, and fine-row selection materializes512MiB.
Selected `identity_rows=True` already avoids those route gathers. Prefix queries
already gather endpoints directly instead of expanding a full prefix per route.

Opportunity: bind consumers to stable producer-owned buffers, or let producers
write into shared replay inputs. This requires graph dependencies to retain the
producer, cache keys to distinguish producer/storage identity, and invalidation
when a producer graph is replaced. Forward reuse cannot overwrite tensors before
selected backward. Dynamic route consumers and upstream grad=None behavior must
remain intact. Merely deleting copies or disabling adaptation is not a solution.
The3.424ms copy cost is an upper bound on this component, not a measured saving.
Indexed-reading reward pooling/fusion could separately avoid route expansion;
the current stock attention interface does not itself supply arbitrary batch-row
indirection, so this needs an explicit implementation rather than an assumed view.

## Pool preparation: measured candidate

`MeanQueryAttentionPool.prepare` currently runs native RMSNorm, separate K/V
linears and a raw-state prefix scan. The production trace gives3.01ms forward
and5.42ms backward, excluding its boundary copies above.

Confirmed trace details:

- The normalized activation is cast to BF16 twice, costing0.253/0.244ms.
- Forward prefix handling includes0.643/0.594ms layout/padding copies plus a
  0.382ms scan. These tensors are full byte resolution.
- Backward includes reverse-scan flips/layout copies and separate K/V gradient
  contributions. Its two large FP32 additions cost0.506/0.688ms; their sums are
  mathematically necessary, while separate full-size materialization is optional.

Focused synthetic probe, B16/T16384/D256/H4, identical parameters, input and
fixed random output cotangents;20 warm replay steps and100 timed steps:

| Pool preparation + backward + gradient zeroing | Mean | Median |
|---|---:|---:|
| Native modules under replay | 9.124ms | 9.117ms |
| Entire preparation compiled, under replay | 5.005ms | 5.016ms |

This is45.1% less isolated time (~4.12ms), not an end-to-end speedup claim.
Zeroing and fixed synthetic cotangents differ from the production region trace.
Outputs and gradients were finite. Relative L2 differences: K/V outputs~2.9e-5,
prefix/input gradient~6.3e-7, norm-weight gradient2.4e-7, K/V weight gradients
1.7–1.8e-4. They are not bitwise identical; no optimizer equivalence is claimed.
Random unnormalized cotangents give large weight gradients (max absolute K/V
weight-gradient difference8), so absolute differences must be interpreted with
their relative scale. Integration requires matched production cotangents and
optimizer controls, plus empty-route unused-gradient tests.

The initial probe had a warmup/capture-stream mismatch warning in the harness;
the reported rerun uses one explicit stream for warmup/capture and emitted no
warning. Production code and earlier full-step profiles were unaffected.

Reproduce: `python -m experiments.benchmark_pool_preparation --output <json>`.
Detailed output: `runs/pg19-16k/global256-investigation/` (ignored artifacts).
Further candidates: combined K/V projection without changing checkpoint parameter
identity, or a more direct prefix scan/reverse-scan layout. Neither is measured
here. Fusing/removing the prefix changes rounding order and needs its own checks.

## Additions, normalization and block compilation

The old8.24ms addition category includes2.266ms of compiled view/add kernels.
Explicit FP32 CUDA add kernels total5.966ms, versus0.045ms in the baseline.
They occur in both forward residuals and backward gradient joins; it is incorrect
to interpret all8.20ms excess as avoidable gradient summation. The selected
backward graph contains only0.701ms of these explicit FP32 adds; shared pool
backward1.193ms and encoder backward0.972ms are other substantial contributors.

The selected backward's7.58ms normalization-containing category mixes RMSNorm
backward, casts and FiLM gather/scatter work. One2.143ms fused kernel includes
norm, conversion and scatter-add, so calling the full7.58ms pure RMSNorm would
misidentify the target.

Opportunity: compile entire fixed-byte encoder/decoder blocks, or larger stable
subgraphs, to fuse attention residuals into the next norm and combine backward
contributions. Use symbolic leading dimensions and separate grad/no-grad semantic
variants where appropriate; keep replay scheduling and dynamic routing outside.
The byte sequence length itself is fixed. Existing small-region compilation
already fuses the MLP residual internally, so merely wrapping that region again
is not the proposal. This candidate has not been benchmarked here. Shared fine
states are observable by gate/pool/fusion consumers, so whole-baseline fusion
freedom cannot be assumed across those branches.

## Necessary repeated work and priority

Pooling attention kernels total1.32ms, versus13.34ms of actual backbone SWA.
The hierarchy's backbone SWA comprises encoder SWA
forward/backward5.406ms, selected decoder SWA5.542ms, and two reward decoder
forwards2.388ms. Against baseline8.551ms, the6.107ms total Flex excess splits into
pooling1.322ms, reward decoder2.388ms, and2.397ms slower execution of the same two
gradient-bearing byte SWA layers. Their hierarchy forward/backward sum10.948ms
versus baseline8.551ms:0.631ms extra forward and1.766ms extra backward.
Baseline kernels fuse transpose/view operations and differ from hierarchy kernels;
the precise layout/specialization cause has not been isolated. This supports a
whole-block compilation/layout experiment; it is not all unavoidable reward work.
A no-grad forward still performs the attention and MLP arithmetic.
At this point all three routes are distinct. Removing those decoder forwards,
sharing their nonlinear outputs or dropping rewards changes the estimator.

Reward graphs have no row padding here (32 real rows). Coarse sequence capacity
5120 exceeds mean requested maximum4203 by21.8%; better fit could reduce coarse
compute but cannot remove the repeated full-byte decoder. That opportunity must
be balanced against extra shape variants and capture cost; no scheduling change
is justified by these100%-hit traces alone. Nearly equal dense GEMM time
(26.03/27.00ms) also does not imply equal FLOPs or perfect GEMM efficiency.

Recommended order:

1. Integrate and validate whole-preparation compilation: the only new candidate
   with a measured isolated gain. Preserve parameters and all-off grad=None.
2. Measure whole-byte-block compilation, particularly decoder grad/no-grad paths;
   distinguish intrinsic reward work from region-boundary materialization.
3. Design owned shared replay buffers to eliminate duplicated source staging,
   keeping safe eviction and asynchronous backward lifetimes.
4. Consider indexed reward consumers and prefix-layout kernels after the simpler
   compilation changes; benchmark incremental gains to avoid double counting.

No production execution path was changed during this audit. The isolated candidate's4.12ms and
copy/add/norm categories overlap in purpose; they are not additive savings.
