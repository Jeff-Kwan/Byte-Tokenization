> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# PG19 hierarchy readiness checks

The initial confidence-penalized configuration below is a historical readiness
record. Its compiler-context issue was fixed and dense-emission/shape checks
passed, as recorded at the end. Full hierarchy training subsequently completed.
The current canonical configuration (`configs/pg19-hierarchy-attnonly.json`)
disables the confidence penalty; see [PG19_PROTOCOL.md](../../../docs/PG19_PROTOCOL.md).
The reusable check commands remain applicable to new configurations. They do
not automatically authorize training or prove an untested variant ready.

## Model and objective

[1,2]+[1]: embedding32 / one fine SWA32 / attention pooling32->64 / two coarse
SWA64 / normalized concatenation96->32 / one post-fusion SWA32 / RMSNorm32 /
logits256. Every block has two heads and window512. Fusion independently
RMS-normalizes fine and coarse states, causally aligns completed coarse tokens,
concatenates and uses a bias-free projection. Pooling uses projected per-channel
softmax attention only: no mean residual, prefix-mean preparation or eta scalar.

Gate: vanilla linear + sigmoid, initial p=0.25, gate LR multiplier1.
This retains the most recent gate choice; it is not a new MLP ablation.
Independent on-policy G5; only trajectory0 has differentiable byte NTP. The
other four routes supply no-grad predictive rewards, with exact per-window
route deduplication and multiplicity restoration. Standard group-relative
REINFORCE, discount0.999, predictive route loss weight1. No efficiency/count
modulation, count penalty, correlated flips, clipping or selective gate decay.

Total loss = NTP(route0) + predictive REINFORCE
+0.5*(mean eligible p)^2 +0.5*mean eligible relu(abs(raw gate logit)-4)^2.
The probability mean is squared after averaging; this is not mean(p^2).
Targets/advantages are detached as in the existing objective. Confidence and
emission penalties backpropagate through the fine encoder and gate.

Protocol: one epoch, B16/T16384/G5 (no microbatching), LR0.001->0.0001 cosine,
AdamW decay0.1 on all parameters, seed5678. Logging200 plus first/final;
rolling checkpoint1000 plus first/final; diagnostic snapshots disabled.
Full validation uses p>=0.5 boundaries. Independent stochastic inference stays
an explicit control. No training objective parameter is inherited from a sprint
run; the complete configuration is tracked independently of run artifacts.

## Commands prepared for execution after the baseline

Run `bash experiments/check-pg19-hierarchy-readiness.sh NEW_OUTPUT_DIRECTORY`.
This runs only the checks below, fails on an OOM/error/failed performance target,
and NEVER launches full training. Each GPU diagnostic requires a fresh output
folder and preserves its JSON/logs; there is no smaller-batch retry.

1. Functional verification: CPU wiring and exact masked penalty/gradient formula;
   small B2/T256/G5 BF16 native-fast versus replay losses/gradients across partial
   duplicates, no emissions, full emissions, and revisited shapes. Confidence
   penalty is active. AdamW state/update checks use identical gradient tensors to
   separate optimizer correctness from BF16 reward/gradient rounding. Sampler
   masks must match under the same seed at p=.5. Existing unequal-width checks
   additionally cover native full-group selected-route NTP gradients, causal
   future-byte perturbations, zero-context fusion and unchanged homogeneous
   model initialization. The small fixture does not replace full-size capacity
   checks, and BF16 checks are numerical agreement rather than bitwise equality.
2. `preflight`: exact B16/T16384/G5, complete forward/backward/AdamW at nonzero LR,
   compiled native regions and actual regional replay/cache limits. Retain graph
   pools across 15% (320 steps),25/50/75/99.9/100% (20 each), then10%,all-off,
   and100% revisits (20 each). Independent near-full masks preserve unique routes
   where literal100% correctly deduplicates five identical masks. Report each
   phase's peak allocated/reserved VRAM, loss, capture/cache counters. OOM reports
   retain the actual configuration, failed phase/step and allocator summary.
3. `shape-shift`: warmed pool, gradual20->50->10->50->30% changes, uniform +/-2
   percentage-point perturbations,100-step ramps/holds and a1000-step final30%
   hold. Keep prior graphs alive. Inspect captures, compatible hits, fallback,
   admission pressure, evictions and memory for both densifying/sparsifying
   directions. Phase synchronization/reporting makes these stress timings
   unsuitable as ordinary training throughput numbers.
4. `profile`:320 real on-policy warmup steps, then1000 actual measured training
   updates with shuffled PG19 windows, requested batch/group/precision, cosine
   LR, real AdamW and penalties, pinned input, logging200/checkpoint1000. Report
   mean wall, stream median/P95, time-weighted NVML GPU utilization, memory,
   route execution/cache counters and a separate20-step CPU/CUDA trace. Profile
   overhead is excluded from timing. A99% utilization target is explicit; a lower
   measurement is recorded as `utilization_target_not_met`, not relabeled high.

The baseline's complete-step graph cannot be applied wholesale to stochastic
routing with data-dependent coarse shapes. The prepared hierarchy uses existing
encoder, selected-route, reward, routing and result replay. Passing correctness
and OOM checks does not prove high utilization: inspect direct CPU/GPU traces,
launch gaps, metadata transfers, capture overhead, optimizer and input/logging
costs before deciding which further replay/fusion is justified. Do not change
batch size, G, estimator or precision to reach a utilization number.

## Launch decision

Review all reports before launching the prepared one-epoch training command.
Confirm all-on and near-full steps succeeded with warm buffers; no lifetime
capture-cap or silent fallback defeated the stress check; replay hits actually
occurred; no live graph/attention resource was invalidated on a shape revisit;
penalties have the requested coefficients and gradients; and the full real loop
meets the stated utilization requirement or its shortfall has been resolved.
Never present unexecuted prepared checks as passed. Baseline completion does not
automatically authorize running this queue or launching the hierarchy.

## Executed readiness result, 2026-11-30

All five functional tests passed. Exact B16/T16384/G5 preflight failed at
step4 of the initial15% phase: model.fused_regions._norm hit the Dynamo
recompile_limit8 during selected-route replay capture. The last reported guard
was autocast_cache_enabled. This is a compiler-variant failure, not an OOM.
Dense-emission capacity, shape shifts and throughput/utilization remain
unverified; the fail-fast queue did not run later checks. No hierarchy training
was launched. See runs/pg19-16k/hierarchy-attnonly-readiness/preflight/report.json.
Do not bypass this by claiming readiness or silently raising global limits.

## RMSNorm fix and readiness rerun

Stable compiler contexts now use separate retained code-object variants for
norm and fused MLP, without making batch/sequence lengths cache keys or raising
global limits. Native RMSNorm arithmetic and model parameter identities remain
unchanged. The targeted native-output/gradient checks and fused MLP AdamW checks
passed. Full-size dense-emission preflight and noisy shape stress passed, with
peak reserved17.23GiB and14.93GiB respectively. No OOM occurred.

Real on-policy profile:1000 measured steps after320 warmups, mean24.10ms,
median24.05ms, P9524.23ms, GPU98.61%, reserved5.38GiB. The strict99% utilization
gate is narrowly unmet, so the profile correctly reports
`utilization_target_not_met`. This is distinct from the fixed compiler bug and
passed memory/shape checks. This profile preceded the subsequently completed full hierarchy runs.
Results: runs/pg19-16k/hierarchy-attnonly-readiness/rmsfix/.
