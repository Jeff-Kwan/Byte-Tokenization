> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# Execution optimizations

Current reference, updated 2026-12-02. This document describes execution and its
verification. Model objectives belong in [METHOD.md](../../../docs/METHOD.md); training settings
are in [PG19_PROTOCOL.md](../../../docs/PG19_PROTOCOL.md).

Latest CUDA failure investigation: [CUDA_MEMORY_AUDIT.md](CUDA_MEMORY_AUDIT.md)
records confirmed ownership/admission/measurement fixes, affected results,
targeted stress controls and the still-unconfirmed original error700 cause.

The current opt-in diagnostic retry uses
`train_with_diagnostics --synchronize-regions --trace-window-lengths`: fences
bracket selected/reward forward, backward and optimizer, while a per-batch journal
records every window/trajectory count and requested/served padding capacities.
It deliberately changes timing; do not compare this run's step time directly with
asynchronous benchmarks. Count copies reuse the existing route-metadata event.

## Start here

| Workload | Execution path | Main constraint |
|---|---|---|
| Fixed-shape byte baseline | Compile the whole loss, then replay the **complete training step** | Include backward and AdamW, not just forward |
| Sampled hierarchy | Compiled native regions plus encoder, selected-route, reward and loss replay | Coarse shapes and route counts change |
| Three-scale hierarchy | Per-policy-level pool/encoder/gate regions, then nested selected/reward decoders | Intermediate policy states retain gradients across all trajectories |
| RMSNorm/MLP regional compilation | Retained compiled variants for stable execution contexts | Different contexts need independent compiler code objects |

**Compilation alone does not ensure GPU utilization.** `fullgraph=True` prevents
Dynamo graph breaks; it does not turn all GPU kernels into one launch. Measure
warmed, end-to-end steps and utilization before making performance claims.

Current trainer/launcher logging is every **200 steps**, plus first/final.
Rolling `weights.pt` is overwritten every **1,000 steps**, plus first/final.
Retained diagnostic snapshots remain opt-in. Keep requested batch and trajectory
counts; microbatching or a different gradient estimator is not a performance fix.

Optional `co-modulation` fusion uses the existing native/regional-compile
dispatch and enclosing decoder replay, with no scheduler changes. Coarse
RMSNorm/projection runs at patch resolution before causal alignment; fine
RMSNorm/projection preserves shared-route broadcasting. CPU formula, gradient,
empty-context, factory and CPU full-graph tracing controls are in
`tests/test_co_modulation.py` (8 focused checks passed including existing fusion
defaults). GPU
compilation/replay and throughput measurements are pending; no speed claim is
made. See METHOD.md for the fusion equation.

## Shared hierarchy memory planning

All hierarchy replay caches now share a residency coordinator in
`execution/residency.py`; `experiments/residency_adapter.py` supplies the model's
capacity schemas and release callbacks. Admission still uses four requests in
32 calls and a64-call cooldown (existing byte-region two-hit exceptions remain).
Memory pressure can reclaim idle selected, reward or upstream owners **below
their local entry limits**, preserving live backward and producer dependencies.
Compatible replay hits perform no fallback-memory planning.

The manager calibrates a native complete optimizer step initially and on new
execution-mode/capacity coverage. Replay/capture is temporarily bypassed for the
calibration step only; all native optimizations and the actual update remain.
Phase envelopes include the rest of forward, backward and optimizer. Separate
measurements track capture transients and retained physical cache cost. Admission
preserves remaining-step and subsequent native-fallback headroom without counting
already-live ordinary activations twice. Cache allowance follows measured demand,
not an arbitrary fraction of device memory.

Physical accounting excludes private graph-pool slack from reusable allocator
reserve and deduplicates shared pools/static storage. Reclamation ranks eligible
dependency closures by stale demand/global LRU, synchronizes at actual pressure
points, then checks the bytes actually released. Steady hits and unchanged
boundaries add no snapshot or GPU synchronization. Peak measurements use
`execution/memory_metrics.py` so calibration does not erase profiler high waters.
Cached private live-byte counters cannot establish current ordinary reserve.
Use a conservative scalar bound first, then refresh partition accounting for a
memory decision. Calibration removes each interval's cache baseline separately
so eviction does not hide part of the native complete-step requirement.

Audit fixes: owner indexes are weak and clear before final collection; local
count retirement and global pressure share one quiescent release transaction.
Forecasts honor nearby measured requirements instead of selecting the cheapest
extrapolation. Candidate residency uses isolated pool/storage growth rather than
net free-memory change across unrelated evictions. Declared attention resources
are counted, while model-shared buffers remain separate. Unchanged unsuccessful
fallback reservations back off for64 calls, retrying sooner after relevant
allocator, residency or lifetime changes. Pre-staging reservations retain cheap
allocator checks; compatible cache lookup itself adds no snapshot/synchronization.

Unknown first shapes/captures, extrapolation and allocator fragmentation remain
uncertainties. A forecast may defer capture; it never vetoes native execution or
silently changes B/G/precision. Actual OOMs propagate without an application retry.
See [REPLAY_POLICY.md](../../../execution/README.md)
for the contract and [TO_OPTIMIZE.md](../../../docs/TO_OPTIMIZE.md) for historical failures and
remaining validation scope. Full-size stress results are recorded below.

### Shared-residency verification (2026-12-02)

Focused CPU controls: **73 passed**, one compile-marked test deselected. The
five independent audit counterexamples are regressions: reset/clear releases
cyclic owners; pressure collects one sufficient victim before choosing another;
10 unchanged advisory shortages cause one sync/collection instead of10; an
unseen21 request honors the20→300 measurement and forecasts315; a200-byte new
owner remains200 despite an unrelated150-byte release; retained attention
resources count once and shared model storage is separate.

CUDA controls: **3 passed** in288.93s, including compiler setup. A strict FP32
two-region control has bitwise-identical own gradients, parameters, AdamW steps
and both moments through shape changes and forced pressure retirement. Actual
two-/three-scale BF16 models use their own computed gradients and optimizer
updates, variable128/192 lengths, empty stages, duplicate routes and cross-cache
retirement. None patterns and optimizer step counters agree exactly.

Worst per-module relative L2 differences across those BF16 checks:

| Model | Gate gradient | Pool gradient | Gate first/second moment | Pool first/second moment |
|---|---:|---:|---:|---:|
| 256D two-scale |0.731%|0.502%|0.382% /0.321%|0.421% /0.604%|
| Three-scale global/global |0%|0.549%|0% /0%|0.549% /0.729%|

These are numerical agreement, not BF16 bitwise optimizer equality. At the first
AdamW update, near-zero gradient/sign differences yield up to6.86% relative pool
update difference (8.07% in the coarse-backbone group); maximum absolute
parameter difference is2.00e-4 at LR1e-4. The FP32 scheduling control is exact;
do not hide small-module behavior behind an aggregate tolerance or replace one
model's computed gradients with the other's. Raw controls:
`runs/shared-residency/audit-cpu.log`, `gpu-audit-fixed.log`.

Exact256D hierarchy, RTX5090 (31.36GiB), B16×16,384, G3, BF16, compiled
pooling/byte blocks, FiLM and global coarse attention. Independent forced masks
use gradual ramps with0.2-percentage-point Gaussian noise, shuffled training
bytes, and real configured AdamW updates. No batch/G substitution or application
OOM retry. The832-step20%→2%→30% diagnostic **passed** in214.48s:

| Phase | Steps | Wall ms/step, including adaptation | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|
| Initial20% hold |320|383.71|9.905|19.773|
|20%→2% ramp |128|135.24|8.053|24.025|
|2% hold |96|140.61|7.297|20.934|
|2%→30% ramp |192|152.53|13.525|29.904|
|30% hold |96|251.09|13.525|27.529|

Initial hold includes compilation; other phases include captures, calibration
and reclamation. These are diagnostic wall times, **not** a matched throughput
benchmark. PyTorch emitted one failed1GiB-allocation warning during densification
and recovered internally; no OOM exception reached the application. Unknown
workspace and allocator fragmentation remain relevant limitations.

Selected/reward captures:8/8; evictions:8/7. Shared pressure retired27 entries
across caches, and21 measurement steps covered native/mixed contexts. Reward
replayed726/832 steps. Final30% retained one reward graph and no selected/upstream
graphs after pressure reclamation. Conservative extrapolation can therefore
still cost replay coverage and repeated calibration/capture time; this repair
does not establish a speedup or eliminate that performance tradeoff. Admission
remains adaptive; no graph family is disabled or permanently capped. Raw report:
`runs/shared-residency/shift256-audit-fixed/report.json`.

A separate process passed320 warm20% steps followed by80 steps at60% with the
same noise/configuration: **14.851GiB peak allocated /24.996GiB reserved** in
the dense hold (29.14s including adaptation;159.70s total). No allocation warning
or OOM exception. Selected/reward captures3/3, evictions2/3; upstream had zero
evictions. The final state retained the upstream and10240-capacity selected
graph; reward replay had reclaimed its entries. There were14 cross-cache
pressure retirements and10 native/mixed measurement steps. After runtime.clear,
the owner index is empty;22MiB private reserve (13.5MiB allocated) remains while
the model/optimizer are live, so clearing runtime is not a claim that every CUDA
allocation disappears. Cyclic-owner destruction is covered directly by the
finalizer/weak-reference regressions. Report:
`runs/shared-residency/dense256-audit-fixed/report.json`.

Neither diagnostic restarts full training or proves arbitrary future shapes,
expanded-width/three-scale full-size workloads, or the exact historical
60%→10% retained-residency history will fit. Those remain separate follow-on
coverage, as do paired throughput measurements.

Current three-scale execution and controls are summarized in
[per-level replay](#per-level-encodergate-replay-2026-12-01). The old stage-only
backend is archived; its historical profiles below do not measure this path.
Shared ownership, staging, cache orchestration and accounting now live under
`execution/`; see [the extraction controls](#shared-execution-infrastructure-2026-12-02)
and [the reusable contracts](../../../execution/README.md).

## Static baseline: complete-step replay

The mixed-width baseline uses widths 32/64/64/32, two heads and window 512.
Its launcher enables:

```text
--cuda-graph-train-step --compile-whole-baseline --pinned-input
--no-compile --no-fused-regions --no-cuda-graph-backbone
```

Here `--no-compile` disables the older regional byte-objective compiler; it does
**not** disable `--compile-whole-baseline`. The latter compiles embedding, SWA
blocks, all RMSNorm/channel projections, readout and byte CE as one static
fullgraph. Separate regional compilers and manual backbone replay are unnecessary.

`StaticBaselineStep` captures gradient clearing, compiled forward, backward and
fused, capturable AdamW in one CUDA graph. Each call copies new tokens into a
fixed buffer and replays that graph. Important invariants:

- Keep gradient storage stable with `zero_grad(set_to_none=False)` inside capture.
- Keep the LR as a device tensor; update its contents in place. Replacing it with
  a Python scalar would leave replay reading the old captured LR storage.
- Restore weights, moments, optimizer counters and LR after warmup/capture.
  Initialization must not add training updates.
- Retain captured attention-mask/position resources even when native validation
  prepares other lengths. Prepare masks on the actual indexed device, such as
  `cuda:0`, before tracing.
- Detach reporting scalars **outside** the compiled loss. Detaching an aliased
  byte-loss output inside the compiled return previously detached the training
  loss and failed before the first update.
- This path requires a gate-free baseline, full fixed-shape training batches,
  no microbatching and no gradient clipping. Validation uses the native model.
  Do not stack it with the older backbone/forward replay wrappers.

Implementation: [compiled_baseline.py](../../../experiments/compiled_baseline.py),
[static_baseline_step.py](../../../experiments/static_baseline_step.py), and
[training integration](../../../experiments/experiment.py).

### Verified baseline measurements

RTX 5090, B16 × 16,384, BF16 autocast, FP32 parameters, CPU threads=1. These
compare execution paths of the **same mixed-width model**, not architectures.
Each used 500 measured steps after compilation and at least 20 warmup steps plus
2 seconds of workload stabilization. GPU utilization is time-weighted NVML.

| Execution | Mean step | GPU utilization |
|---|---:|---:|
| Default whole-loss compilation; eager AdamW | 32.50 ms | 26.86% |
| `reduce-overhead` forward/backward graphs; eager AdamW | 15.07 ms | 58.65% |
| Complete-step replay, fused AdamW, pinned fixed inputs | **9.07 ms** | **100.00%** |
| Complete-step replay with shuffled inputs, changing LR, logging 100/checkpoint 250 | 9.20 ms | 95.79% |

The first three freeze weights at LR=0 while executing optimizer kernels. The
last row performs real updates and includes synchronous logging/checkpointing;
its older cadence is retained here as a measured control, not the current default.
The subsequent full baseline run with logging 200/checkpoint 1,000 completed
42,793 steps in 405.19 seconds including compilation. That elapsed time is not
a measured whole-run GPU-utilization average.

Direct tracing of the default path found **192 kernels per step** and about
**8.85 ms of GPU kernel work** inside a 32.50 ms uninstrumented step. Complete-step
replay submits the model, backward and optimizer with one graph launch; input
staging, LR updates and reporting remain outside. Compiler
warmup and a separate profiling trace are excluded from steady-state timings;
profiler-instrumented CPU ranges must not be reported as normal step times.

Numerical checks against the default path: gradient relative L2 difference
6.3e-8; maximum parameter difference after two matched nonzero-LR AdamW updates
3.6e-7. Seven optimizer/capture tests passed, including LR changes, warmup-state
restoration, step counters and moments. This is numerical agreement, not bitwise
identity. Raw controls, snapshots and traces:
`runs/pg19-16k/baseline-utilization-audit/`.

## Hierarchy: current execution and results

Historical narrow reference: [1,2]+[1], fine/post width32, coarse width64, two heads,
window 512, independent G5. It uses attention-only pooling, concat fusion,
single-route NTP, predictive REINFORCE with discount 0.999, and both 0.5 penalties
specified in [PG19_HIERARCHY_READINESS.md](PG19_HIERARCHY_READINESS.md).
The exact configuration is [pg19-hierarchy-attnonly.json](../../../configs/pg19-hierarchy-attnonly.json).

The hierarchy uses these complementary controls:

- `--single-route-ntp`: differentiate byte NTP through route zero; other routes
  provide no-grad predictive rewards. This changes NTP gradient variance relative
  to averaging differentiable NTP across G routes; it is an estimator choice.
- `--deduplicate-routes`: execute each unique boundary mask once per window,
  then restore costs/multiplicities before the group-relative objective.
- `--optimize-routes`: consolidate GPU route metadata, overlap its pinned transfer
  with pool preparation, and avoid identity gathers.
- `--cuda-graph-selected --cuda-graph-reward --cuda-graph-routing` with backbone
  replay: cover encoder/gate, pool preparation, selected predictor, reward scoring,
  policy layout and joint result. Selected/reward regions include post-fusion work.
- `--fused-regions`: compile native pre-attention RMSNorm and the
  RMSNorm→Linear→SiLU→Linear→residual region. Coarse and fine widths can differ.

The static baseline's complete-step graph does not directly cover sampled
hierarchy shapes. Do not assume its utilization result transfers to routing.

### Verified hierarchy measurements after the RMSNorm fix

All checks preserve **B16 × 16,384 × G5**, without microbatching or smaller-shape
fallbacks. These were pre-launch checks; the completed full-run outcome is recorded below.

| Check | Outcome | Peak reserved VRAM |
|---|---|---:|
| Warmed 15/25/50/75/99.9/100% emission, sparse/all-off and dense revisits | Passed; no OOM | 17.23 GiB |
| Noisy gradual 20→50→10→50→30% emission, ending with a 1,000-step hold | Passed; 2,120 updates | 14.93 GiB |
| On-policy real training-step profile | 320 warmup + 1,000 measured steps | 5.38 GiB |

The profile measured **24.10 ms mean**, **24.05 ms median**, **24.23 ms P95** and
**98.61% average GPU utilization**. It includes independent G5 sampling, the
requested objective, shuffled PG19 windows, LR updates, pinned input, logging
200/checkpoint 1,000. The separate 20-step CPU/CUDA trace is excluded from timing.
At that speed, 42,793 steps project to about **17m 11s**, plus compilation and
validation. The strict **99% performance gate remains narrowly unmet**:
`utilization_target_not_met` must not be rounded into a pass.

The shape stress ends with 2,111 selected replay hits out of 2,120 calls, three
selected shapes and three reward captures. Its per-phase synchronization and
forced masks make its timings unsuitable as ordinary learning throughput.
Literal 100% emission deduplicates to one route; independently sampled 99.9%
masks also test dense work with distinct routes. Peak allocated memory in the
capacity preflight was 5.57 GiB; reserved memory is the more useful capacity
comparison when replay pools retain storage.

Artifacts: `runs/pg19-16k/hierarchy-attnonly-readiness/rmsfix/`.

### Where the hierarchy step goes

The separate 20-step trace attributes 23.63 ms/step of GPU kernel work to:

| Region | GPU kernel time/step | Share |
|---|---:|---:|
| Four no-grad reward forwards | 13.15 ms | 55.7% |
| Selected route forward + backward after the encoder | 7.50 ms | 31.7% |
| Shared fine encoder/gate forward + backward | 2.21 ms | 9.4% |
| Pool preparation, policy/layout, joint loss and other kernels | 0.77 ms | 3.3% |

The approximately 2.6× wall-time difference from the ~9.2 ms baseline primarily
reflects GPU work. No-grad still runs the complete downstream predictor four
extra times. Within the reward branch, coarse blocks take 4.98 ms; full-byte
fusion takes 2.71 ms, post-fusion decoding 2.44 ms, and final norm/logits/CE
1.79 ms. Native RMSNorm forward kernels across the step total about 2.32 ms;
pool/fusion/final norms are outside the compiled SWA regions.

Replay fit also matters: during the 1,000 measured steps, reward replay uses
64 × 8,192 physical coarse slots, versus an average 1,488 logical tokens/row.
That is 5.51× physical/logical slots, **not** a whole-step FLOP or speedup ratio.
All five routes remain distinct. There are 1,000 reward hits, zero new captures
and zero evictions. The `retained` control reuses larger compatible capacity;
changing masks or shrinking demand does not force a new capture. High GPU
utilization can therefore include substantial padded computation.

The optional `coverage` savings scheduler was **disabled** in this measurement.
The simpler bucket-demand policy below addresses oversized compatible reuse
without scoring. The remaining execution priorities include sharing/fusing
byte-resolution normalization, alignment, concat and casts.
CPU synchronization ranges include waiting for active GPU work and must not be
added to kernel time as idle overhead. Baseline and hierarchy timing intervals
are different; the ratio is contextual, not a new paired benchmark.

Reproducible trace analysis and tables:
`runs/pg19-16k/hierarchy-bottleneck-profile/{analyze.py,REPORT.md}`.

### Bucket-demand replay policy

The model-independent scheduling API now lives in
[execution/replay_policy.py](../../../execution/replay_policy.py). See
[REPLAY_POLICY.md](../../../execution/README.md) for the adapter contract, key semantics and
safe retirement responsibilities. CUDA capture and memory ownership remain in
the model-specific adapters.

`--reward-cache-policy bucket --coarse-bucket-size 1024` enables simple
shape admission for both reward and selected-route caches. `retained` and
`coverage` are archived historical controls. There is no scoring/timing estimator
in the bucket policy.

- Record the **requested** bucket before looking up a compatible larger graph.
- Reuse an exact graph, or temporarily use the smallest compatible capacity.
- Admit a missing bucket after four requests within 32 calls, with at least 64
  calls between captures. Compatible reuse does not erase this demand.
- Under count/memory pressure, first evict graphs without exact demand in that
  32-call window; break ties by oldest replay access. Otherwise use ordinary LRU.
- Reward graphs can be released after queued use finishes and output costs own
  independent storage. Selected forward/backward graphs retire only at the
  completed-step boundary. Neither cache has a lifetime capture cap or a
  permanent blacklist. Reward memory estimates remain conservative.

Smaller buckets reduce padding but introduce capture/compile stalls and retain
more pools. Report total wall time including adaptation separately from replay
median, and preserve batch/trajectory counts. Diagnostics expose capture counts,
cumulative capture wall time, evictions and logical/physical token slots.

A new small-shape revisit test exposed a pre-existing resource-lifetime bug:
`_packed_route_objective` internally pads coarse sequences to 128, whereas
selected/reward capture previously prepared attention resources for the outer
slot count. With sub-128 slots, capture could allocate replacement buffers that
were not retained with that graph. Later shape preparation could release them.
Prepare/retain resources for the actual padded coarse length. The observed
revisit mismatch was 0.184 in CE; this was not floating-point tolerance. Current
PG19 capacities are multiples of 128 and do not hit this mismatch. Gradient and
AdamW checks now include capture of a smaller shape and revisit of the older one.

### Bucket policy measurements and prepared default

RTX 5090, B16 × 16,384 × G5, same model/seed/protocol. All use 320 warmup
updates; matched 1,024-bucket comparisons use 2,500 measured updates. Wall time
includes captures, retirement, logging and checkpointing within the interval.

| Policy / coarse bucket | Measured updates | Mean wall | Median stream | P95 stream | GPU utilization | Peak reserved |
|---|---:|---:|---:|---:|---:|---:|
| Retained / 4,096 (earlier reference) | 1,000 | 24.10 ms | 24.05 ms | 24.23 ms | 98.61% | 5.38 GiB |
| Retained / 1,024 | 2,500 | **20.57 ms** | 20.24 ms | 20.51 ms | 96.13% | 12.86 GiB |
| Bucket demand / 1,024 | 2,500 | 21.67 ms | **19.22 ms** | 22.13 ms | 82.87% | 21.40 GiB |

Bucket demand is 5.3% slower in total despite its 5.0% lower median. In the
measured interval it adds four selected captures/retirements and three reward
captures/evictions; successful capture/warmup calls account for 4.82 seconds.
Reward physical/logical coarse slots are 1.19×. Persistent compiler caches were
not cleared; cold first-use compilation can cost more. Neither result meets the
strict 99% utilization gate. These measurements used **two-request** bucket
admission. The prepared config and launcher now use **bucket demand / 1,024**,
with **four requests within 32 calls and a 64-call cooldown**, as requested.
This four-request variant has functional admission checks but has not been
rebenchmarked; the figures above remain historical controls. Finer buckets provide the demonstrated
wall-time improvement; repeated-demand specialization has not yet demonstrated
a wall-time win over that control. Do not infer a long-run win from the median.

Verification: 14 CPU/configuration/admission/budget tests and nine CUDA replay,
gradient and AdamW tests passed. Exact B16/T16384/G5 dense preflight, including
99.9% distinct and 100% emission, passed without OOM (15.15 GiB peak reserved).
The noisy gradual 20→50→10→50→30% test passed 2,120 updates (22.26 GiB peak).
Selected and reward caches each captured 13 shapes and evicted nine; the final
1,000-step hold added zero captures/evictions. This checks adaptation and
stability; it is not an ordinary throughput benchmark.

Reports, controls and reproduction summary:
`runs/pg19-16k/bucket-policy/{REPORT.md,summarize.py}`. The completed full-run outcome is recorded below.

### Fixed random-init forward/backward comparison

To separate model computation from capture/adaptation, freeze random-init weights
(no checkpoint, no optimizer) and reuse identical resident PG19 windows. B16 ×
16,384, BF16, heads2/window512; baseline32/64/64/32 and hierarchy32/64/32 with
G5. After 320 warmups and two seconds of stabilization, measure 500 steps and
collect a separate 20-step CPU/CUDA trace. Baseline replays compiled whole-model
zero-grad/forward/backward; hierarchy uses bucket-demand4/32, cooldown64,
1,024-token buckets. Parameters were verified unchanged.

| Model | Mean wall F+B | Median | P95 | GPU utilization | Peak reserved |
|---|---:|---:|---:|---:|---:|
| Baseline | 9.10 ms | 9.11 ms | 9.13 ms | 100.00% | 2.14 GiB |
| Hierarchy G5 | 20.12 ms | 20.06 ms | 20.30 ms | 97.90% | 4.76 GiB |

The hierarchy is 2.21× slower with stationary demand and **zero measured captures
or evictions**, so this gap is GPU computation. Trace kernel totals are 8.94 ms
baseline versus 19.50 ms hierarchy. The four batched no-grad reward forwards
consume 10.53 ms; all remaining hierarchy kernels total 8.97 ms. This is cost
attribution, not permission to remove reward routes.

Within reward scoring: pool/layout 0.95 ms, coarse blocks 2.87 ms, fusion 2.50 ms,
post-fusion byte decoder 2.43 ms, final norm/logits/CE 1.79 ms. Full-byte work
dominates. Fusion GEMMs take only 0.17 ms; native RMSNorm, gather, concat and
casts account for most of its cost. Fine norm alone is 0.61 ms, concat 0.57 ms,
cast 0.38 ms. Final reward RMSNorm adds 0.61 ms in the readout stage.

Next execution target: compile/fuse the integration regions outside SWA blocks,
share fine skip normalization before route expansion, and reduce materialized
concat/cast/alignment intermediates. These changes still need numerical and
optimizer verification. This profile implements no model optimization. Its GPU
utilization is below the strict 99% hierarchy gate.

Reproduce with [profile_random_init_fwb.py](../../execution_legacy/experiments/profile_random_init_fwb.py).
Saved traces, kernel attribution and controls:
`runs/pg19-16k/random-init-fwb/{REPORT.md,analyze.py}`.

## RMSNorm/MLP compiler-cache fix

Retain the native fusion described above; there is no handwritten RMSNorm kernel
or parameter replacement. Unsupported norm/activation/bias patterns use their
original module expression. Raw model construction is the reference path;
the model factory enables supported regional fusion by default.

The original global `_norm` compiler function failed at preflight step 4:
widths 32/64, FP32/BF16 activations, grad/no-grad, Parameter/functional-call Tensor
inputs and autocast-cache on/off states shared **one Dynamo code-object cache**.
Replay capture legitimately disables autocast caching. The aggregate exhausted
the eight-variant limit despite `dynamic=True`. This was a compiler failure,
not an OOM. The same design defect applied to the MLP helper.

[model/fused_regions.py](../../../model/fused_regions.py) now uses `_CompiledRegion`:

1. Partition by stable execution semantics: architectural parameter shapes,
   tensor kind, dtype/layout, grad flags and autocast settings.
2. Retain a separately compiled function with a **distinct Python code object**
   for each semantic signature. Multiple wrappers around the same code object
   would still share Dynamo's limit.
3. Keep batch/sequence lengths dynamic within that signature. Concrete lengths
   are not cache keys; zero/one specialization categories are distinguished.

No global recompile limit was increased, no eager fallback was hidden, and no
cache eviction or lifetime cap was added. Native math, parameters and checkpoint
keys are unchanged. This isolates legitimate architectural/context variants;
it does not promise zero compilation for every future layout or dtype.

Regression checks passed: 16 CUDA RMSNorm contexts across three lengths with
native output/input/weight gradients; nine CPU sequence lengths without adding
semantic variants; and both FP32/BF16 fused-MLP gradient/AdamW checks. Tests:
[test_fused_region_variants.py](../../../tests/test_fused_region_variants.py) and
[test_fused_regions.py](../../../tests/test_fused_regions.py).

## Replay correctness and memory rules

- Generate Bernoulli draws outside capture. Preserve requested G and exact RNG
  consumption; changing route multiplicities changes the objective.
- Finish backward before reusing training buffers. Compact regional backends
  expose only joint `result['loss']` as differentiable; use native paths for
  partial-loss probes and clone diagnostics retained across replays.
- Omit unused preparation inputs on zero-emission paths. A zero gradient and
  `grad=None` cause different AdamW behavior; preserve that distinction.
- Keep mask/position resources alive for every retained graph. Do not free or
  evict training graphs while their forward/backward work is live.
- Compatible-capacity lookup preserves device, dtype, layout, ablation and
  zero/nonzero-slot semantics. Padding/dummy rows do not enter costs or G
  normalization. Unequal-width empty coarse states use the **coarse** width.

Current hierarchy policy defaults to `--reward-cache-policy bucket` in the
training CLI, benchmark CLI and adapters. Selected/backbone/nested caches defer
replacement to the ownership-aware completed-step boundary. Upstream, policy
layout and joint-result caches also adapt instead of keeping their first entries.

Reward-cache byte budgets account for measured graph private pools plus unique
retained static input storage; shared input buffers count once. They constrain
cache persistence, not active GPU execution. There is no half-device private-pool
ceiling and no guessed eager-workspace reserve. Existing measured footprints may
guide pre-capture cache eviction, but an estimate never vetoes the default bucket
capture. After capture, measured cache bytes determine which entries to retain.
A single oversized entry computes this batch's costs and returns an independent
copy before being discarded; it can be tried again after cooldown. Actual
allocation OOMs propagate without an automatic retry or B/G/dtype substitution.
The optional coverage scheduler still makes its independent amortization choices.

Reward admission has no explicit lifetime capture limit or permanent per-key
bans. Default selected training captures retain their bounded resident set
until run-end cleanup as a lifetime-safety guard. Admission retry cooldowns and live memory/capacity limits remain. Fixed
baseline/upstream/layout/result graphs are not adaptive caches. Experimental
`coverage` scoring and historical `legacy` behavior remain explicit options;
coverage forecasts savings and defers training retirement to `step_boundary()`.
It is **not** the selected policy or a demonstrated improvement for this protocol.

CUDA private pools can retain memory after ordinary tensor accounting falls.
Report reserved VRAM and graph-pool usage alongside allocated VRAM; a small
`max_memory_allocated` value alone does not prove a small replay footprint.

## How to verify a change

1. Confirm the effective batch, context, G, precision, optimizer and estimator.
   Separate execution changes from changes to the loss or sampling distribution.
2. Check outputs, input/parameter gradients, optimizer moments/counters and
   nonzero-LR updates. Preserve parameter identity, checkpoint keys and unused
   gradient semantics. BF16 packing/reduction can alter near-zero gradient signs;
   mathematical equivalence does not imply identical AdamW trajectories.
3. Before a large hierarchy run, stress complete optimizer steps at about60%
   emission **after warming replay pools**, including a shape revisit. This is
   an advisory memory-headroom check, not a launch guard: record and prominently
   report OOM/config/phase without reducing batch/G. Full/near-full stress is
   optional; actual profile/training OOMs and correctness errors remain failures.
4. Time warmed real steps separately from compilation and tracing. Report wall
   mean, stream median/P95, time-weighted NVML utilization and memory. Stream
   events can include host-induced idle gaps; CPU waits can include queued GPU
   work. Do not add CPU and GPU times as independent removable costs.
5. Include realistic input, LR, logging and checkpoint costs. Measure at least
   500 warmed steps for utilization, stabilizing the driver's rolling counter.
   Keep a separate trace to locate kernels, launch gaps and synchronization.
   Record below-target results honestly before deciding to launch training.

Current commands (GPU checks are explicit):

```bash
.venv/bin/python -m pytest tests/test_compiled_baseline.py tests/test_optimizer.py -q
.venv/bin/python -m pytest tests/test_fused_region_variants.py -o addopts='' -q
.venv/bin/python -m pytest tests/test_fused_regions.py -m compile -k mlp_gradients_and_adamw_across_lengths -q
bash experiments/check-pg19-hierarchy-readiness.sh runs/NEW_READINESS_DIRECTORY
```

The repository excludes compile-marked tests by default; select them explicitly.
The readiness queue never launches full training. Scripts, canonical settings and
remaining launch conditions are described in [PG19_HIERARCHY_READINESS.md](PG19_HIERARCHY_READINESS.md).

## Other supported experiments and historical evidence

Optional action-value, correlated sampling, transformed gate links, selective
gate decay and clipping reuse parts of the hierarchy execution path. Their
algorithmic meaning is documented in [METHOD.md](../../../docs/METHOD.md). They are not the
current protocol. Recreate replay wrappers after changing objective settings;
use `model.policy_probability(raw_logits)` rather than assuming raw sigmoid.
Matched-cost replay checks do not prove identical end-to-end BF16 optimizer
trajectories. Multiscale runtime optimization remains deferred; see
[TO_OPTIMIZE.md](../../../docs/TO_OPTIMIZE.md).

Older architecture comparisons and the isolated SWA sweep are not repeated here:
some were CPU-limited, used different compilation/warmup states, or omitted full
training overhead. They do not establish current architecture speed rankings.
Historical controls remain in `runs/profile-fused-regions/`,
`runs/profile-pg19-random-init-2000/`, `runs/profile-coverage-replay/`,
`runs/swa-layer-sweep-b8-l32768/` and `runs/mixed-width-baseline-profile/`.
Preserve their original scope when consulting them. Datasets and run artifacts
remain outside Git.

## Full PG19 hierarchy run outcome

The prepared bucket-demand4/32/cooldown64, 1,024-bucket hierarchy completed
42,793 updates in 891.61 seconds (14m52s), versus baseline405.19 seconds.
After step2,000 its mean training interval was19.81 ms/step. Final selected
capture/eviction counts:7/4; reward7/3. This is a full training result, separate
from the stationary random-init benchmark.

Automatic validation failed after the final checkpoint at FlexAttention's shared
fullgraph code-object recompile limit8 on the batch1/no-grad transition. Thus the
regional RMSNorm cache fix does **not** resolve FlexAttention's separate shared
compiler cache. Fresh-process `evaluate` recovered deterministic full validation
(PPL5.4264) without changing or retraining weights. The training trajectory is
complete; the context-isolation fix below addresses this failure.
Results, logs-derived emission plot and final gate-confidence probe:
`runs/pg19-16k/hierarchy-final-analysis/REPORT.md`.

### FlexAttention compiler-cache diagnosis

Confirmed a separate shared Python code-object cache in `LocalAttention`'s
`torch.compile(flex_attention)` wrappers. A direct reproduction without CUDA
replay consumes8 entries across head dimensions16/32, grad/no-grad and autocast
cache on/off; another batch specialization then fails. `dynamic=True` does not
remove singleton/static geometry guards. Original validation failed on
`2 <= query.size()[0]` at batch1 after final training checkpoint publication.
Exact original cache-entry history was not logged. The fix isolates stable execution signatures with distinct code objects, as for
RMSNorm, while retaining dynamic lengths. Replay-cache size/admission
is independent. Evidence and proposed verification:
`runs/pg19-16k/flex-cache-diagnosis/REPORT.md`.

### FlexAttention execution-context isolation

`model/compiled_attention.py` now owns retained variants per attention layer.
Each variant uses a distinct wrapper code object, keyed by head geometry,
device/dtype/layout, requires-grad/grad mode, autocast/cache state, singleton
categories and mask/score function code. Ordinary batch/sequence lengths remain
dynamic. This removes competition between the legitimate execution contexts for
one shared eight-entry FlexAttention compiler cache, without increasing limits
or changing attention mathematics. Whole-model compilation directly traces the
native attention expression instead of nesting dispatch/compilation.

The dispatcher does not promise zero recompilation for arbitrary future masks or
layouts. Model semantic changes still require fresh execution adapters. CUDA
replay scheduling and its memory limits are unchanged. Regression tests cover
more than eight contexts, dynamic lengths, batch-one validation, SDPA output and
gradient agreement, and whole-block compilation compatibility.

Verification completed: three CUDA regression/integration tests passed—ten
execution contexts over two lengths with output/gradient comparison, hierarchy
replay gradients/AdamW, and B16→B64→B1 plus whole-block compile. Global Dynamo
limits were unchanged. Logs: `runs/pg19-16k/flex-cache-fix/`.

### hg38 preparation execution

`bash experiments/prepare-hg38.sh` uses a separate, locked Python 3.11.14 CPU
environment under ignored `data/hg38/`. It preserves the official HyenaDNA
tokenizer and data code, including Transformers 4.26.1 and compatible pandas,
NumPy, PyArrow and TorchMetrics dependencies. Source files are verified against
the pinned archive before import. The existing CUDA environment is unaffected.

Controls: length 1024 (1,023 returned input/target positions), training batch
256, evaluation batch 512, 12 loader workers, seed 2222, one CPU compute thread
for the preparation smoke, and no model fitting. The official train/valid/test
loaders and loss/metrics were exercised without reducing batches. Uniform-logit
PPL was 12.000000–12.000003, with 261,888 / 523,776 / 523,776 targets in the
first batches. Six synthetic-data functional tests passed.

The input gzip download took approximately 26 seconds at 32.6 MiB/s on this
host. Disk use was 5.3 GiB including the 880,569,564-byte
gzip, 3,091,663,428-byte FASTA, source, isolated Python/environment and install
cache. These are observed preparation costs, without an optimization comparison.
Verified downloads are reused, while offline verification deliberately rehashes
the gzip, its decompressed contents, FASTA and source files. This adds CPU/I/O
time to detect corrupted or changed inputs. No additional tokenized corpus is
materialized. Provenance, sample/batch fingerprints and timings are recorded in
`data/hg38/manifest.json`; details are in `docs/HG38_DATA_PLAN.md`.

An upstream forked-worker FASTA race was found by repeat fingerprint checks.
At B256/workers12/seed2222, two original-loader batches differed from serial
reads in 12 and 23 rows. Reopening each FASTA in a worker initializer produced
zero differing rows in two checks, with identical batch fingerprints. The
adapter inherits upstream loaders and adds only that initializer; it preserves
batch size and worker count. Verification now compares every smoke batch with
serial reads of the same sampled BED indices. This adds serial-read overhead
to the preparation check; normal loader iteration needs only one reopen per
worker startup. Uniform-logit metrics alone cannot detect this sequence
corruption. The pre-fix data smoke is superseded; no hg38 training results were
produced. `--audit-workers` records a repeatable original/corrected comparison
under ignored `data/hg38/worker-read-audit.json`.
The first corrected verification, including all serial comparisons, took
75.8 seconds on this host. A subsequent worker audit observed 24 and 11 corrupt
rows with shared files, and zero in both worker-local batches; the race's
frequency depends on scheduling.

Deterministic-NTP/RL4 uses the existing five-route replay capacities. Policy-layout
capture includes deterministic-reference mode in its semantic key. Random draws
remain outside capture; only slot0 is replaced by threshold decisions. The
architecture, physical batch size and maximum reward-row capacity are unchanged.

FiLM fusion can be compiled as a native fullgraph region covering coarse
normalization/projection/alignment, fine normalization and affine modulation
`(1+scale)*fine+shift`. It uses `_CompiledRegion` context isolation. A singleton
mask channel keeps concrete token lengths out of semantic width keys. The model
factory enables this for compiled FiLM configurations. CUDA replay ownership and
bucket-demand scheduling are unchanged. No sigmoid or added post-fusion norm.

Compiled1+s FiLM verification: formula/missing-context, FP32 and BF16
output/gradient/AdamW comparisons passed (3 module tests). Hierarchy replay
integration passed (BF16 gradient relative-L2 bound2%; matched-gradient AdamW
parameters/moments checked separately). Compilation is numerically close, not
bitwise identical: sparse near-zero BF16 gradient sign changes can cause
~0.002 AdamW parameter differences, so module tests also bound aggregate
parameter error and moments; FP32 parameter comparison uses2e-5 absolute tolerance.
Exact B16/T16384/G5 warmed dense preflight passed through99.9% distinct and100%
emission plus all-off/dense revisits: peak reserved13.96 GiB, no OOM. Controls:
`runs/pg19-16k/film-readiness/`.

### Four-slot fusion prototype execution

See [SLOT_FUSION.md](../../../docs/SLOT_FUSION.md). FlexAttention avoids expanded per-byte K/V
and constructs conservative sparse128-query/128-key block metadata on-device;
exact masking allows only four slots from the latest completed patch. Fixed
shape metadata supports CUDA replay with changed boundary values. Compiled native
four-way attention is retained as an independent reference and for direct K/V.
Fusion-only synthetic timings: two-head compiled3.03 ms F+B(B16)/3.45 ms no-grad
forward(B64), two-head Flex1.80/2.94 ms, direct single-head compiled2.15/1.86 ms.
T16384, coarse capacity4096,20% emission,20 warmup/100 timed steps. Parameterization
and head count differ for direct mode. These are not full hierarchy timings.
Initial naive expanded gather backward OOM requested256.06 GiB; corrected indexed
gathers passed without reducing dimensions. Controls:
`runs/pg19-16k/slot-fusion/REPORT.md`. No training launched.

Fusion-only controls with the same slot benchmark protocol: native concat + CUDA
replay1.13 ms B16 F+B /2.22 ms B64 forward; compiled1+s FiLM + CUDA replay1.51 /
0.28 ms. Includes norms/projections/alignment. Forward-only and F+B rankings differ;
this is current execution-path performance, not an equal-optimization comparison.
Raw controls: `runs/pg19-16k/slot-fusion/{film,concat}/report.json`.

### Constant-LR2k pilot defaults

Confidence penalty defaults to0 in the canonical hierarchy config and launcher.
The non-Flex two-head slot prototype is removed from the CLI/benchmark options;
only slot-flex and the direct single-head slot-direct are exposed. Historical
measurements remain archived controls. The two-head native arithmetic is retained
only as a correctness oracle, not a trainable advertised variant.

Four pilot runs use2,000 updates at constant LR0.001, same seed/data ordering,
B16/T16384, no microbatching, logs200 and rolling checkpoints1000. An opt-in
on-device tail accumulator records actual mean NTP over the final200 updates,
without increasing log cadence. New slot-flex hierarchy dense preflight passed
(17.30 GiB peak reserved; no OOM). Queue/controls:
`runs/pg19-16k/pilot-2k-constant/`.

The2k constant-LR pilot queue completed all four models and validations. Exact
mean NTP over the final200 updates: baseline1.81707, concat2.12534, FiLM2.04995,
two-head Flex slots2.03486. Training times including compilation:22.82/94.04/
94.54/97.88 seconds; these are short-run logistics, not steady-step timings.
Per-byte aging and fixed-routing coarse interventions were measured on the same
four validation windows. Results: `runs/pg19-16k/pilot-2k-constant/REPORT.md`.

## Global SDPA versus SWA feasibility (2026-12-01)

See [GLOBAL_ATTENTION.md](GLOBAL_ATTENTION.md) for positional controls, source
commands, kernel audits and replay integration. These are isolated two-block
width-D stacks at B16×4096, two heads, MLP ratio4; BF16 autocast / FP32 weights.
Whole-stack compile plus forward/backward replay; AdamW outside capture;20
warmups and100 measured steps, LR0. No data loader, gate/pooling, fusion or
byte-logit buffers are included. Single timing samples, not end-to-end training
speedups. Global Flex, Flash and cuDNN below have **no positional bias**; SWA
retains its ALiBi/window512. RoPE is tested separately at the original widths.

| Width (head dim) | SWA ms | Global Flex ms | Flash SDPA ms | cuDNN SDPA ms |
|---|---:|---:|---:|---:|
| 64 (32) | 3.63 | 2.81 | 2.47 | 4.76 |
| 128 (64) | 3.16 | 5.49 | 5.21 | 5.29 |
| 256 (128) | 8.35 | 14.09 | 10.89 | 11.32 |
| 512 (256) | unsupported | unsupported | 29.58 | unsupported |

Peak reserved GiB, including setup/capture (not just live allocations):

| Width | SWA | Global Flex | Flash | cuDNN |
|---|---:|---:|---:|---:|
| 64 | 0.732 | 0.451 | 0.451 | 0.654 |
| 128 | 0.980 | 0.793 | 0.979 | 0.855 |
| 256 | 1.555 | 1.555 | 1.586 | 1.684 |
| 512 | — | — | 3.352 | — |

Width512 / head256: default Flex backward requests114688B shared memory against
101376B available, for both SWA and global Flex. This is a per-block resource
limit, not a VRAM OOM. cuDNN rejects head dimensions above128 on this path. Flash
ran the unchanged geometry. No head-count, batch or microbatch substitution.

At fine-byte B16×16384/width32, identical no-position global Flex measured7.77ms
versus11.04ms Flash and22.08ms actual cuDNN. Kernel traces show the difference in
attention forward/backward (Flex1.61/4.90ms; Flash2.68/7.26ms), not just dispatch.
Flash selected a head32 template for the actual head16. This is a backend/shape
result, not a universal advantage of Flex or a failed Flash fallback. Current
SWA at this fine shape measured2.02ms; global ALiBi Flex8.41ms.

At width64 B16×4096 selected-route training, Flash2.47ms / RoPE Flash2.56ms;
SWA3.63ms. Reward-only B64×4096 costs Flash2.74ms versus SWA1.80ms, so the
selected-route gain cannot be presented as a full hierarchy speedup. At dense
16384 coarse tokens, selected stacks cost24.34ms Flash versus6.42ms SWA, and
reward stacks27.24ms versus8.18ms. Global padding work is quadratic: use the
smallest compatible replay capacity and existing repeated-demand admission.

Dynamic whole-block SDPA compilation passed lengths128/256/512/1024, grad/no-grad
and singleton validation contexts, then retained replay revisits. No-position
used4 compiled variants and RoPE3, not one per length. Four distinct training
CUDA graphs remained live per variant. BF16 max gradient absolute difference
was3.05e-5, max relative parameter divergence3.49e-5, first-moment difference
3.52e-6 after native-versus-replay AdamW updates; these are numerical, not
bitwise, equivalence checks. The integrated B2×256/G5 hierarchy test passed26
steps, changing density/all-on/all-off/revisits; max relative gradient difference
was0.00781 across independently evolving BF16 optimizer trajectories. It recorded
9 selected-route hits and9 reward replays. Existing bucket scheduling/resources
work with the SDPA subclass; no scheduler rewrite was needed.

Two diagnostic mistakes were corrected: context-only cuDNN cases executed Flash
kernels (replaced by explicit native cuDNN-op measurements and kernel traces),
and copying an already-compiled byte objective retained the original bound
closure (copy first, then compile independently). The latter affected only the
new comparison fixture, not training/timing. Raw audit failures are preserved.

At the feasibility stage no training defaults or mixer serialization changed. The
subsequent coarse-index RoPE option below now serializes the mixer choice. Before actual
large hierarchy training, serialize the coarse mixer/position choice and perform
the exact full-model warmed100%-emission optimizer check. The dense coarse-stack
benchmarks and small integrated test do not replace that capacity check.
Artifacts: `runs/global-attention/REPORT.md` and per-case JSON/logs.

## Efficient coarse-index RoPE integration (2026-12-01)

`--coarse-mixer global-rope` selects/reloads global Flash/RoPE coarse stages.
The regional path caches FP32 cosine/sine tables at each layer's prepared
length/device and retains them with CUDA graphs. QKV projection, rotations,
Flash SDPA and output projection share one dynamic compiled region; semantic
context variants use the existing independent code-object cache. Whole-block
compilation still bypasses dispatch and uses symbolic positions. Fine/post
mixers retain SWA. Initial projections, RNG state and checkpoint tensor names
are preserved; old configs default to SWA.

Paired AB/BA reward replay, B64×4096, two width64/two-head blocks,20 warmups and
500 calls: no-RoPE3.011ms, RoPE3.385ms, +0.374ms (+12.4% of this isolated
reward stack). Table storage is1MiB across two layers. The overhead is measurable,
not zero; full-model percentage has not been measured. Separate training runs
had medians4.581/4.593ms but drifting means4.747/4.009ms, so do not claim a
training speedup from them. Extra QKV packing failed to improve timing and was
removed. No custom kernel or extra dense mask was introduced.

CPU formula/gradient, causality/padding, factory/checkpoint/RNG tests pass;
regional GPU replay compares native gradients, parameters and both AdamW moments.
Dynamic compile/replay tests and the config-selected26-step G5 hierarchy test
pass, including old-shape revisits, all-on/all-off and real selected/reward hits.
See `runs/coarse-rope/REPORT.md` for controls and numerical limits. No training
was launched; exact full-model warmed100%-emission optimizer capacity checks
remain required before large training.

## Single-route pure NTP with tokenizer warm start

G1 hierarchy training is allowed when the routing-loss weight is zero. It now
uses shared encoder and selected-route replay, without reward or RL replay.
Freeze the discrete gate head in this mode so unused-output zero gradients
cannot trigger AdamW decay; fine-encoder NTP gradients remain active. The
initializer copies embedding/fine encoder/gate/pooling plus pooling RMSNorm,
leaving all downstream weights and optimizer state fresh. Config and a hashed
initialization manifest record the control. CPU scope/loss/gradient checks pass.
Exact B16×16384/G1 warmed dense-emission optimizer preflight passed through
99.9%,100%,all-off and shape revisits; maximum reserved8.404GiB. The launched
one-epoch run records one executed route and no reward graph; its first saved
checkpoint retains the G5 gate weights exactly. Measurements/logs are under
`runs/pg19-16k/ntp-only-readiness/` and
`runs/pg19-16k/hier-film-ntp-only-g5-tokenizer-1epoch/`.

## Historical temporary training-graph retention guard (2026-12-01)

Superseded by ownership-aware completed-step replacement described in REPLAY_POLICY.md.
The measurements below describe the temporary workaround, not current bucket behavior.

The original G1 pure-NTP run aborted with CUDA illegal memory access after its
last step9600 log. That log reports28 selected captures/24 evictions and no
reward graph. The error surfaced at the pinned-metadata event; this does not
identify the initiating kernel. A supplied independent investigation localized
the same symptom to selected backward replay under CUDA_LAUNCH_BLOCKING.

The checkout still deleted bucket-policy selected training graphs at completed
step boundaries. The code **already synchronized CUDA** before deletion, so the
claim that our graph was definitely in flight at that exact point is not proved.
The precise underlying stale-resource mechanism remains unconfirmed. Merely
adding the same synchronization again would not fix this lifecycle assumption.

The temporary bucket workaround retained its bounded admitted training graphs
until run-end cleanup. Existing compatible larger capacities still replay;
uncovered shapes use compiled fallback. No unbounded retired-graph list.
Four-in32 demand/64 cooldown and max_shapes=4 remain unchanged. No model math,
sampling, requested B/G, LR or optimizer changes. Synchronized forward-only
reward eviction remains unchanged, with independently copied cost outputs.
Experimental coverage training retirement is unchanged and **not certified**
by this guard; it is not a workaround for the reported crash.

| Matched diagnostic | Updates | Selected captures / evictions | Mean ms, steps2000–12000 | Total incl cold setup |
|---|---:|---:|---:|---:|
| before | 12000 | 28 / 24 | 20.739 | 285.12s |
| fixed | 12000 | 4 / 0 | 19.265 | 301.47s |

Both runs completed: the old-code control **did not reproduce** the rare error.
These runs use the same initialization, training-window order, sampling seed
and original42793-step cosine horizon; BF16/nondeterministic optimizer trajectories
are not bitwise identical. The scoped retention guard is supported by code audit
and the supplied blocking trace, not a local fail-before/pass-after proof.
Cold setup differed; do not claim a total-runtime win from these samples.

Verification:9 CPU scheduler/retention tests; G5 concat/FiLM loss/gradient/AdamW
regressions; forward-only reward eviction; actual GPU full-cache pressure with
compatible replay and uncovered-shape fallback, retained graph identity and
native costs/gradients. The first pressure fixture used two requests in the
same32-token bucket; it was corrected to64→16→96→16. Functional comparisons
already passed in the original fixture; the corrected one checks the intended
cache behaviour and passed.

Exact B16×16384/G1 pretrained-tokenizer, full forward/backward/AdamW preflight
with warm graph pools passed99.9%,100%,all-off and revisits, peak reserved
8.404GiB. No VRAM OOM. No GPU-utilization percentage was measured in this audit.

Impact: all hierarchy runs using bucket selected replay were exposed to the
retirement path, including G5/G3; successful runs do not establish its safety.
There is no observed evidence that their completed validation scores were
corrupted. Static baseline complete-step replay does not use this adapter.

The failed run directory/checkpoints were removed at the user’s request after the diagnostic report was recorded. The NTP experiment restarts from
the original G5 encoder/gate/pooling initializer with fresh downstream weights
and optimizer in a new retained-retry output directory, rather than treating
a weights-only checkpoint as an exact optimizer resume.

## Three-scale preparation (2026-12-01)

[The multiscale reference](MULTISCALE.md) records architecture and credit controls.
The old slow path disabled shared encoder/selected/reward/result replay, supplied
unbucketed middle lengths and decoded the middle state outside replay. The current
path uses per-level encoder/gate replay, shared pool preparation, incoming pooling
after prefix deduplication, and tensor-only nested decoding after
the final gate. Selected NTP and forward-only rewards have separate graph caches,
keyed by both compressed capacities and empty-tier semantics. The byte fine skip
is gathered only for the executed branches, not pre-expanded B×G times.

Independent second-gate samples still see all original policy trajectories.
Prefix features restore with multiplicity-summing gradients. Complete reward
routes deduplicate only when both masks match; costs restore before both raw-byte
policy losses. Three-scale source configs independently select SWA or global
Flash/coarse-index-RoPE in middle/top stages; the middle decoder follows its scale.

Tests include exact enumeration of a tiny two-level policy's expected predictive
cost gradient, explicit raw-endpoint suffix credit and upstream gradient checks,
CPU fast/reference AdamW, GPU native/replay controls and old checkpoint layouts.
The checks/profile queue runs only after protected training and validation exit.
Full-size preflight and warmed500-step runtime/utilization/memory results remain
pending until each report actually passes; no speedup is inferred from enabling
replay. No training batch/group/dtype reduction or automatic full-training launch.

Initial three-scale measurements and pending dense-capacity controls are recorded
in [MULTISCALE.md](MULTISCALE.md#historical-checks-before-per-level-replay-2026-12-01). SWA/SWA averaged
40.24 ms at 48.9% GPU utilization; SWA/global-RoPE averages 37.23 ms at 52.1%,
over 500 real steps after 320 warmups. These trajectories differ and are not an
isolated mixer speed comparison. High utilization is not established. Remaining
capacity/profile checks were stopped and remain incomplete. These historical
timings do not measure the current per-level implementation; no full multiscale
training is queued.

Diagnostics and their queues were stopped at the user's request. Remaining checks are incomplete; resume explicitly later.

## Combined final normalization, readout and CE (2026-12-01)

Final byte RMSNorm now executes inside `_byte_objective`, together with the
bias-free readout and FP32 per-byte cross entropy. Baseline `out_norm` and
hierarchy `post_norm` retain their existing module/parameter names. Byte decoder
replay now ends before this norm; all callers apply it exactly once in the
objective. Middle-scale normalization is unchanged. Checkpoints remain loadable;
already-captured runtime graphs must be rebuilt when loading the new code.

`model/output_head.py` provides native and compiled functional operations for
arbitrary hidden/vocabulary widths, ignored targets and optional logits. The
production byte objective retains logits and its existing next-byte cost shift;
REINFORCE still receives the full per-byte cost array. This combines the compile
region, not every operation into one CUDA kernel: matrix multiplication can
remain separate. No custom backward, precision override, sampling change or
checkpoint conversion is introduced. Loss-only use can let compilation discard
logit outputs; it is available through the functional API, not selected globally.

Isolated RTX5090 measurement: B16×16384, V256, FP32 residual/norm weights,
BF16 autocast projection, FP32 CE; captured forward **and backward**, 20 warmups
then 100 calls. Separate processes per case; cold compilation/capture excluded.
The control normalizes natively before its compiled readout/CE. Both variants
return logits, matching the production API. Memory peaks include capture/warmup
and measured calls. No optimizer or backbone is timed.

| Width | Separate ms | Combined ms | Time reduction | Peak allocated GiB |
|---|---:|---:|---:|---:|
| 32 | 1.258 | 1.146 | 8.9% | 0.617 → 0.617 |
| 128 | 1.910 | 1.495 | 21.8% | 0.830 → 0.758 |

Loss-only width32: 0.811→0.750 ms, peak allocated0.304→0.274 GiB.
These are isolated head timings, not full training-step speedups. Allocator peak
and logits output conventions matter; reserved memory is recorded in raw JSON.
Reports and benchmark source: `runs/output-head/` (ignored) and
`experiments/benchmark_output_head.py`. No new full training was launched.

Controls: CPU loss/input/norm/readout gradients and actual AdamW updates across
D32/63/128/256 and V17/127/256, ignored final targets and nonuniform upstream
loss gradients; baseline/post-decoder integration checks ensure exactly one
normalization. GPU compiled/native BF16 gradient relative-error tolerance2.5%,
compiled/replay gradient comparison, and existing causal model/post-replay checks.
Native PyTorch stream diagnostics required releasing the fixture's old loss
graphs before capture; no runtime stream override was introduced.

Completed validation: 15 CPU tests, the compiled output-head GPU test, seven
causal/post-replay GPU regressions, and the complete-model dynamic-fallback
replay test passed. The latter compares actual gradients, AdamW parameters and
moments across six updates and shape revisits. Detailed logs: `runs/output-head/`.

## Mean-query attention pooling preparation (2026-12-01)

The `mean-query-attention` pool shares normalized byte K/V projections and raw
mean prefixes across G. Segment-local dot products, stable head softmax and
weighted value reductions visit bytes without a dense N×T attention matrix.
The scatter/gather region uses the existing non-evicting `_CompiledRegion`;
interval offsets pass with a trailing singleton channel so changing patch count
is a dynamic leading dimension, not a new semantic compiler variant. Selected
and forward-only reward replay own their normal separate buffers. Existing row
selection, joint deduplication and score-function credit remain unchanged.

This targets the short irregular patches of the current byte hierarchy. It
avoids packing with a data-dependent maximum patch length and repeated sparse
mask construction. No claim is made that this beats Flash for long dense
patches. Exact-config readiness measurements are under
`runs/pg19-16k/mean-query-readiness/`; training uses
`experiments/train-pg19-mean-query-1epoch.sh` and independent G5, with all original
FiLM one-epoch settings except pooling. No batch/group substitution is allowed.

Mean-query projections use normal BF16 autocast; the pool returns FP32 before
the existing pooled RMSNorm, preserving the original coarse residual precision
and avoiding mixed input/weight RMSNorm dispatch. CPU SDPA/gradient/AdamW and
full fast-objective controls passed (14 tests), as did the BF16 captured GPU
pool control. Capacity-gated launch session: `pg19-mean-query`.

Exact B16×16384/G5 warmed preflight passed at partial/99.9%/100% emission,
all-off and full revisits, peak reserved 15.318 GiB. Near-full masks held
for 72 calls to exceed the capture cooldown. Full training starts fresh from
seed5678, not from forced-mask preflight weights. A shell wrapper edit during
its pending command initially prevented the handoff; restarting the validated
wrapper resolved it before any full-run training began.

## FlexAttention mean-query pooling backend (2026-12-01)

`mean-query-flex` keeps the exact mean-query pool parameter layout and FP32 output
convention. It substitutes native compiled FlexAttention for the segmented
scatter/reduction attention calculation. Shared K/V projections and raw patch-mean
prefixes are unchanged. Metadata is built on-device with `BlockMask.from_kv_blocks`
at 128-token granularity, including the backward block metadata; no dense N×T
mask, data-dependent maximum patch length or new CPU scalar transfer is used.
All metadata construction is included in the benchmark/replay region.

Controls compare outputs and all input/parameter gradients to patch-local SDPA,
then exercise captured forward/backward across multi-block intervals, empty
query blocks, all-empty offsets and revisits. This is a pooling-only change and
benchmark; no Flex pooling training was launched. Reproduce with
`python -m experiments.benchmark_pool_pair --flex`; results live in
`runs/pg19-16k/flex-pool-comparison/report.json` (ignored by Git).

Final matched pool-only replay measurement: channel 1.372 ms, segmented
mean-query 3.420 ms, Flex mean-query 2.398 ms: Flex reduces mean-query
time by 29.9%. B16×16384/G5, fine32/coarse64, two heads, identical
predefined independent20% masks, shared preparation plus one selected backward
and four no-grad rewards; three100-call rounds. Mask construction is included.
No training was running. Channel timing varied from1.039 ms in the initial
comparison to1.372 ms in the final run; no fixed GPU clocks were imposed.
Mean-query timings were stable (~3.42 ms segmented,2.40–2.43 ms Flex).
CPU controls and GPU SDPA/gradient/capture, cross-block/empty/revisit controls passed.

## Optimized Flex pooling (2026-12-01)

The Flex pool now compiles endpoint gathering, patch mean, query RMSNorm and
query projection together. Endpoint gathers index the original shared prefix
directly, including repeated input rows; no full route-sized prefix is copied.
No-grad rewards request compute_q_blocks=False, avoiding backward-only mask
transposition. K/V route copies remain; removing them requires a different
batch/head layout and has not been claimed here. The KV index capacity remains
large enough for a single full-window patch, rather than truncating long patches.

Block-mask and forward/backward kernel tiles are tuned together. The rectangular
32×64 prototype initially violated the backward requirement M2 % N2 == 0;
using N2=min(query_tile,kv_tile) fixes it. No training was affected or launched.

| Pool | Mean replay ms |
|---|---:|
| Channel | 1.220 |
| Previous Flex (128 mask/default kernels) | 2.394 |
| Optimized 128×128 | 2.096 |
| Optimized 64×64 (default) | 1.869 |
| Optimized 32×64 | 1.916 |
| Optimized 32×32 | 1.931 |

Default64×64 reduces time by 21.9% versus the previous Flex pool; it remains 1.53× channel-pool cost.
B16×16384/G5, fine32/coarse64, two heads, identical synthetic independent20%
masks and mean-query weights. Shared preparation, one selected backward and
four reward no-grad routes; three100-call rounds after warmup under CUDA replay.
Cold compilation is recorded separately. No IO, backbone, CE or optimizer is timed.
Mask metadata construction is included. GPU clocks are not locked; the small
32-tile differences should not be overinterpreted.

Four CPU controls pass. Each of the four tile choices passed cross-block, empty
and revisit output/input/parameter-gradient replay checks against the segmented
reference (BF16 relative gradient error tolerance3%). A separate old-Flex control
verifies repeated-row gather gradients and no-grad reward outputs. CPU SDPA/AdamW
controls remain unchanged. No claim of bitwise BF16 identity or full-model
dense-emission readiness is implied by these pooling-only tests.

Reproduce: `python -m experiments.benchmark_flex_optimized --output FRESH_DIR`.
The old implementation is frozen in `experiments/reference_flex_pool.py` solely
for the correctness/performance control. Raw results: `runs/pg19-16k/flex-pool-optimized/`.

## Current full-step G5 pool profiles (2026-12-01)

These measurements preceded restored ownership-aware replacement. Cache-limit
findings below describe the temporary retention policy used for those profiles.

Exact B16×16384/G5, FiLM [1,2]+[1], fine32/coarse64; 320 warmups +500 measured steps, then10 traced steps per pool. Same real training windows, non-pooling weights and sampling seed. LR0 AdamW executes; input pipeline included, logging/checkpoint writes excluded. Old channel-pool weights are transplanted only as a timing control: NLL is not a quality comparison. No full training launched.

| Pool | Mean ms | Median ms | P95 ms | GPU util | Allocated / reserved GiB |
|---|---:|---:|---:|---:|---:|
| channel | 17.31 | 16.67 | 19.34 | 94.7% | 4.63 / 17.74 |
| flex | 18.46 | 17.54 | 20.55 | 89.8% | 4.65 / 18.38 |

Optimized Flex adds 1.15 ms (6.6%). Routing requests, route multiplicity and padding match exactly.

| GPU region, trace annotation range ms/step | Channel | Flex |
|---|---:|---:|
| region/encode | 0.91 | 0.93 |
| region/prepare_pool | 0.13 | 0.47 |
| region/selected | 2.15 | 2.60 |
| region/reward | 7.84 | 8.01 |

Annotation ranges are nested/asynchronous and must not be added as exclusive wall-time components. The reward region includes pooling, coarse backbone, fusion, byte decoder and logits/CE. It is the largest forward region (~8 ms/step); no-grad does not remove its forward work.

| Disjoint kernel bins, summed GPU ms/step | Channel | Flex |
|---|---:|---:|
| Channel interval attention | 0.41 | 0.00 |
| Copies/indexing/mask metadata | 1.31 | 1.64 |
| Logits/CE | 0.74 | 0.74 |
| MLP pointwise | 1.24 | 1.23 |
| Matrix multiplies | 3.52 | 3.56 |
| Norm and fused norm regions | 2.72 | 3.15 |
| Other pointwise/reductions | 2.04 | 2.38 |
| SWA/Flex attention | 3.95 | 4.25 |

Recurring issues:

- Coverage: both retain selected capacities5120/4096/6144/7168. Seven8192 requests and two9216 requests fall back (491/500 hits=98.2%); reward492/500=98.4%. No captures or evictions during either measured phase. The temporary retained cache could not adapt once full; the ownership-aware boundary replacement below supersedes that limitation.
- Historical run: its selected cache filled by step600 during the early emission dip, then misses rose after emission recovered. At step37000 it had20431/37000 cumulative hits (55.2%). The exact historical admitted capacities were not logged, so their identities cannot be reconstructed conclusively. This fresh late-policy profile is not a reproduction of that early cache history.
- Padding: reward physical rows32000 versus22780 logical unique rows (1.405×). Physical token slots156434432 versus99653913 unbucketed dense-request slots (1.570×). This latter baseline is already padded to the request max, not the sum of actual emissions. Extra padding remains a real GPU cost.
- Flex empty blocks: floor(start/KVblock) and ceil(end/KVblock) allocate one KV block when start=end is unaligned, even for an entirely empty padded query block. The fine mask keeps outputs correct but computation is wasted. This was diagnosed, not changed during the matched profile.
- Dispatch: both trace10 graph launches and31 ordinary kernel launches per step. Flex has31 async copies versus28 for channel; prepared prefix replay buffers contribute extra traffic. One metadata event wait per step costs ~0.009 ms in channel; it is not the main bottleneck here. Profiler aten::item counts include CPU optimizer state and must not all be labeled GPU synchronizations.
- Cold setup remains substantial:320-step warmup67.74s channel versus127.57s Flex, including compilation/capture. These costs are excluded from steady throughput. No steady-state recompilation/capture storm was observed.

The added GPU cost is primarily norm/fused-norm regions, indexing/mask/copy work and other pointwise/reductions, rather than matrix multiplication alone. Rough kernel-name categories are not a layer-level attribution. CPU trace durations are inflated by profiler overhead and are not substituted for warmed wall-clock timings.

A reporting-only bug initially overwrote CPU-region timings with same-named GPU annotation records. The reports above were corrected from raw Chrome trace categories. Model execution and primary timing/utilization were unaffected.

Reproduce: `python -m experiments.profile_pool_training --pool channel|flex --output FRESH_DIR`. Raw traces and reports are in the sibling case directories.

## Restored adaptive training-graph replacement (2026-12-01)

The generic stage-only adapter mentioned in this historical verification has
since been replaced by per-level regions; see the current verification below.

The temporary retain-until-run-end workaround is removed from default selected,
generic attention-stage and nested selected-decoder bucket adapters. Forward
records admitted replacement demand; eviction occurs only at the caller's
explicit completed optimizer boundary. The owner pins replay callables, modules
and mask/RoPE snapshots through an identity autograd edge, with weak live-context
tracking. Reachable autograd contexts block retirement. On actual pending
eviction, complete CUDA work before cyclic collection, remove an unused victim,
collect closure cycles and release free allocator blocks while quiescent.

Cache residency remains bounded. There is one pending request per bucket cache,
no unbounded retired-owner queue, no lifetime capture limit or shape blacklist.
Selected/nested four-in32 and64-call admission cooldown remain. Generic stage
bucket scheduling now also uses the shared64-call cooldown (its existing two-hit
fine/post versus four-hit large-bucket coarse admission is preserved). Forward
reward graphs retain their independently-owned cost output and synchronized
replacement path. Experimental coverage retirement also checks live owners.

Selected cache logs now include captured capacities and eviction waits; generic
stage and nested adapters report eviction counts. Uncovered requests fall back
only until demand qualifies and a resident owner can safely retire. Retained
outputs intentionally delay retirement; callers must release step results after
backward/optimizer. Rebuild runtime adapters when loading the new implementation.

Verification:11 CPU policy/lifetime tests; real selected-region loss, input and
parameter gradients, AdamW parameters/moments across replacement;528 lightweight
CUDA optimizer updates with at least8 captures/7 evictions at residency1;
retained-live-autograd/mask-replacement test; generic stage and nested-decoder
replacement/optimizer tests including grad=None on empty top tiers; existing
post-decoder, G5 FiLM and baseline whole-loss replay/optimizer regressions. All
passed. Synchronization/GC/allocator cleanup runs only when replacement is pending,
not every step. No full-size throughput claim is made from the lifecycle tests.

This repairs resource ownership and deferred retirement rather than merely
adding a second synchronization to the previous deletion path. It does not
establish a retrospective fail-before/pass-after proof of the rare historical
illegal access. No full training was launched. Logs: `runs/replay-boundary-eviction/`.

## Follow-up replay audit corrections (2026-12-01)

- Adaptive bucket scheduling is the default in training/benchmark CLIs and both
  reward/backbone constructors. Historical policies require explicit selection.
- Shared encoder/preparation/result replay survives the separation of two-scale
  and nested predictor adapters. Three-scale routing metadata/prefix dedup is
  now external to capture; deterministic policy-producing regions replay per
  level. The two-scale policy/layout adapter remains unchanged.
- Joint-result, shared-encoder/preparation and policy/layout caches now support
  bounded ownership-aware replacement; extra semantic variants cannot be locked
  out forever by the first entries. Empty middle tiers, requires-grad flags,
  logits sharing and identical-route shortcuts remain separate keys.
- Both reward adapters have lost the unexplained half-device limit. The guessed
  fixed/workspace reserves are also removed. Configured cache bytes account for
  actual private pools and unique retained input buffers, not active GPU work.
  Estimates guide cache victims only; post-capture measurement governs retention.
  An oversized cache entry computes its batch before being discarded. Genuine
  OOMs propagate without an automatic retry, precision or batch/group change.
  Stats expose cache footprint and the latest retention decision. Shared model
  mask/RoPE buffers are not counted again as input copies.

Controls: CPU default-policy, cache-footprint/storage deduplication, hardware-limit
independence and visible-no-retry OOM tests; GPU joint-result cycling through more
than two variants with matching losses/gradients; policy-layout mode replacement,
mask equality and RNG-state equality; actual three-scale native/replay gradient
and optimizer control with encoder/preparation/result/layout hits; both reward
adapters compute correctly under a deliberately tiny cache budget and regain
replay after increasing it; retained/coverage/bucket reward gradient/AdamW
regressions. No full training launched and no new full-density memory-fit claim
is made. Historical guarded capacity reports need rerunning before training.

An initially proposed OOM auto-retry was rejected by automatic approval review
because it could hide a real OOM. It was omitted; allocation failures stay visible.
Detailed logs: `runs/replay-audit-followup/`.

## Current G3/G5 pooling timing matrix (2026-12-01)

B16×16384, FiLM [1,2]+[1], widths32/64/32, two heads, SWA512. Each case:320 warmup +500 measured steps, serial fresh processes. Current adaptive bucket scheduling and optimized64×64 Flex pooling. Fixed matched non-pooling weights from the same late checkpoint. AdamW executes at LR0; no model fitting. Same real training windows and seed; pool comparisons within each G have matching routing requests and route multiplicities. G3 and G5 each sample exactly their requested G. Input loading is included; logging/checkpoint writes are excluded. This pass records timings/counters without another operator trace.

| Group | Pool | Mean ms | Median ms | P95 ms | GPU util | Reserved GiB | Selected / reward hits |
|---|---|---:|---:|---:|---:|---:|---:|
| G5 | channel | 17.15 | 16.73 | 19.38 | 94.4% | 17.86 | 98.2% / 98.4% |
| G5 | flex | 18.72 | 17.61 | 21.34 | 89.8% | 18.36 | 98.2% / 98.4% |
| G3 | channel | 13.26 | 12.25 | 16.17 | 92.5% | 13.05 | 98.2% / 98.4% |
| G3 | flex | 13.76 | 12.97 | 14.91 | 92.0% | 13.54 | 98.2% / 98.4% |

G3 reduces mean step time by 22.7% versus G5 with channel pooling.

G3 reduces mean step time by 26.5% versus G5 with flex pooling.

Flex adds 9.1% mean step time at G5.

Flex adds 3.8% mean step time at G3.

GPU clocks are not locked; these are single warmed500-step passes, not confidence intervals. Tail timings and small differences can include host/input variability. Captures/evictions in measured phases are reported in raw JSON; no full training was launched. Source fingerprints are saved alongside the reports. These results time execution, not model quality after swapping pooling weights.

## G3 Flex next bottlenecks (2026-12-01)

Same B16×16384 late-checkpoint/LR0 controls as the current G3/G5 timing matrix; 320 warmup, 500 timed steps, then 10 traced steps. No training launched.

This repeat measured 17.54 ms mean /16.02 median /20.50 P95 and 71.3% sampled GPU utilization, versus the earlier 13.76 ms/92.0% pass. The cause of the run-to-run slowdown is not established; do not treat the traced pass as a controlled speed comparison. Peak reserved memory remains13.54 GiB; selected/reward hits remain98.2%/98.4%, with no captures/evictions in the timed phase.

GPU forward region spans: reward3.33ms, selected2.38ms, encoder0.89ms, shared pool preparation0.45ms, layout0.25ms, result0.21ms. Reward includes pooling, coarse processing, fusion, byte decoder and logits/loss. These are forward-only spans, not a complete forward/backward attribution.

Disjoint kernel-name bins, per traced step: attention3.36ms, matrix multiplication2.44ms, normalization/fused regions2.35ms, other pointwise/reduction1.71ms, copies/index/metadata1.31ms, SiLU regions0.80ms, logits/CE0.54ms. Total12.51ms summed kernel durations. Fused names mix operations; normalization bin is not pure RMSNorm time. Kernels may overlap; this sum is not wall time. Attention includes backbone SWA and pool attention.

10 graph launches and31 ordinary kernel launches per step; one metadata event synchronize averages0.008ms. CPU profiler times are instrumentation-sensitive and overlap GPU work.

Next optimization candidates: reduce reward row/sequence padding while preserving exact routes; avoid redundant padded full-byte decoder/logits work; reduce normalization/pointwise/copy traffic. Cache hit rate gives little room for an admission-policy win here. Pool mask construction also advertises one KV tile for an empty query tile when its repeated endpoint is unaligned; masks preserve correctness, but skipping this tile is a small unmeasured optimization candidate. No implementation changed for this investigation.

## Width128 global-middle random-init profile (2026-12-01)

B16×16384, width128 throughout, four heads (head dimension32), MLP ratio4. Baseline [4] and hierarchy [1,2]+[1]. Outer layers retain SWA512; the middle two layers use causal native Flash SDPA with index RoPE (byte index for baseline; emitted coarse index for hierarchy). Hierarchy uses G3 independent sampling, exact deduplication, single-route NTP, optimized64×64 Flex mean-query pooling, FiLM, 0.5 mean-p-squared penalty, no confidence penalty, and the existing unmodulated REINFORCE objective. Random seed5678; no checkpoint loaded. Initial zero-initialized linear gate gives p=0.25, and all three sampled routes remain distinct.

Each fresh process runs320 warmup +500 measured steps, then10 operator-traced steps. Full forward/backward/AdamW runs in bf16 autocast on RTX5090. LR0 keeps random-init parameters fixed (verified unchanged); optimizer moments and update kernels execute. Input transfer and varying real PG19 training windows included; logging/checkpoint writes excluded. Baseline uses whole-model compilation and complete-step graph replay, hierarchy uses the current bucket adapters. No training launched.

| Model | Parameters | Mean ms | Median ms | P95 ms | GPU utilization | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 853,120 | 65.02 | 65.05 | 65.32 | 100.0% | 5.61 |
| hierarchy | 952,193 | 50.44 | 50.43 | 50.64 | 100.0% | 9.59 |

Hierarchy reduces step time22.4% (1.29× throughput). Its selected and reward graphs each hit500/500 measured calls, with zero measured captures/evictions. The coarse graph capacity is5120 (actual mean sequence length about4096); reward graph capacity is32 rows×5120. This is a fixed random-init operating point, not an estimate over the training policy trajectory. GPU clocks are not locked; one500-step pass each.

Disjoint kernel-name bins from the10-step trace, milliseconds/step:

| Kernel group | Baseline | Hierarchy |
|---|---:|---:|
| Other pointwise/copy/reduction | 5.69 | 15.96 |
| Normalization-containing fused kernels | 5.89 | 8.02 |
| Matrix multiplication | 9.12 | 10.60 |
| SWA/pooling Flex attention | 4.43 | 7.20 |
| Global Flash attention | 39.55 | 6.85 |

Bins use kernel names; fused kernels can contain multiple operation types. Summed durations can overlap and are not an exact wall-clock decomposition. Global attention saves about32.70ms of kernel time, but extra reward execution, pooling/routing/copies and other arithmetic offset some of that saving. Baseline global Flash backward main kernel alone costs28.14ms. Flex bin combines backbone SWA and pooling; it is not the pool's isolated cost. Both measured passes reached100% sampled GPU utilization, so the remaining difference is predominantly device computation.

Dense-emission preflight in a separate process:320 steps at25%,80 at99.9%,80 at100%, preserving earlier replay pools. All full forward/backward/optimizer steps passed. At99.9%, selected and reward captures both warmed at16384 slots with32 reward rows; peak allocated9.42GiB/reserved22.32GiB. At100%, routes deduplicate to one and reward forward is absent; the existing dense selected graph replayed successfully. No OOM, batch/route reduction, microbatching, or optimizer substitution was used. Reserved memory includes retained graph pools and allocator cache; allocated counters sampled outside static replay understate transient graph workspace, so use reserved memory for this comparison.

Reproduce the historical extreme-density check with `python -m experiments.profile_global_middle hierarchy --check preflight --stress-rate 1 --output <fresh-dir>`, then the same module with `baseline` and `hierarchy` (default profile). Current default stress is60% and advisory. Artifacts: `runs/pg19-16k/global128-{preflight,baseline-profile,hierarchy-profile}/`.

## Width256 global-middle profile and advisory stress policy (2026-12-01)

Same random-init B16×16384, four-head setup and controls as the width128 comparison: [4] baseline versus [1,2]+[1] G3 hierarchy with optimized Flex pooling and FiLM; SWA512 outer layers, two causal Flash global middle layers with index RoPE. Width256 gives head dimension64. Each model:320 warmup +500 timed steps +10 trace steps; bf16, LR0 AdamW, varying real PG19 training windows, input included, logging/checkpoints excluded. Weights verified unchanged. No full training launched.

| Width | Model | Mean ms | Median ms | P95 ms | GPU util | Peak reserved GiB |
|---|---|---:|---:|---:|---:|---:|
| 128 | baseline | 65.02 | 65.05 | 65.32 | 100.00% | 5.61 |
| 128 | hierarchy | 50.44 | 50.43 | 50.64 | 100.00% | 9.59 |
| 256 | baseline | 130.30 | 130.32 | 130.82 | 99.95% | 10.79 |
| 256 | hierarchy | 106.87 | 106.86 | 107.04 | 100.00% | 18.54 |

At256, hierarchy takes18.0% less step time (1.22× throughput). Scaling128→256 costs2.00× baseline and2.12× hierarchy step time. Both selected and reward replay hit500/500 timed calls, with no captures/evictions. The gate starts atp=0.25 and all three routes are distinct. These are random-init operating-point measurements, not training-trajectory estimates; clocks are not locked and each is one500-step pass.

Kernel trace (ms/step, approximate name-based bins):

| Kernel group | Baseline256 | Hierarchy256 |
|---|---:|---:|
| Other pointwise/copy/reduction | 11.20 | 32.11 |
| Norm/fused | 12.44 | 16.87 |
| Matrix | 26.03 | 27.00 |
| SWA/pool Flex | 8.55 | 14.66 |
| Global Flash | 71.98 | 12.79 |

Fused names mix operations; kernel durations can overlap and are not an exact wall-time attribution. Global attention saves59.19ms of kernel time, partly offset by the extra reward downstream execution, pooling/routing/copies and other arithmetic. Reserved VRAM includes graph pools; allocated counters outside static replay miss transient workspace.

**Current preflight policy:** on user instruction, default to about60% emission with warmed replay buffers, sparse transition and stress revisit. Preflight capacity failures produce explicit `warning_oom` reports and a successful diagnostic exit, so launch/profile queues can proceed; they are not proofs that every emission regime fits. Actual profile/training OOMs and correctness errors remain failures. No runtime gate cap, automatic batch/G reduction, optimizer change or OOM retry was introduced. Extreme checks remain opt-in with `--stress-rate 1`. Three CPU functional tests passed; the actual60% OOM exercised the advisory path. The current policy supersedes older full-density launch requirements, while historical full-density measurements remain historical evidence.

Width256 extreme preflight:320 steps at25% passed (peak allocated11.53GiB/reserved22.83GiB), then99.9% failed in the reward coarse MLP requesting1GiB, with process30.82GiB, free537.62MiB, private pools13.08GiB; exact100% was not reached. Separate default60% preflight after warming25% also failed, during reward replay preparation in the post-fusion decoder MLP, requesting1GiB with process30.99GiB/free365.69MiB/private pools19.57GiB. This is recorded as a soft memory-headroom warning, not a launch blocker. The60% phase did not complete, so its subsequent sparse/stress revisit was not reached. Ordinary random-init profiling passed independently at the exact requested configuration; no memory substitutions or further sweeps were attempted.

Artifacts: `runs/pg19-16k/global256-{preflight,baseline-profile,hierarchy-profile,stress60}/`. Reproduce profiles with `python -m experiments.profile_global_middle {baseline,hierarchy} --width 256 --output <fresh-dir>`; advisory check uses `hierarchy --width 256 --check preflight` (60% default).

## Width256 operator bottleneck audit (2026-12-01)

Analyzed the existing10-step raw CUDA traces from the completed random-init profiles; no additional GPU run or sweep. Controls remain B16×16384, width256, four heads, global causal Flash middle layers, SWA512 outer layers; hierarchy G3/Flex/FiLM, LR0 complete AdamW steps. Uninstrumented500-step means: baseline130.30ms, hierarchy106.87ms, both about100% utilization. Timed selected/reward replay each500/500 hits, zero captures/evictions. Attribution below uses actual kernel events and CUDA graph IDs; profiler aggregate parent/Graphed rows overlap and must not be added.

| Actual GPU kernel category, ms/step | Baseline | Hierarchy |
|---|---:|---:|
| Copy/gather/index/scan | 2.96 | 13.83 |
| Other pointwise/reduction | 1.15 | 2.85 |
| Normalization/fused norm | 12.44 | 16.87 |
| Matrix multiplication | 26.03 | 27.00 |
| SWA/pooling Flex attention | 8.55 | 14.66 |
| SiLU/SiLU backward | 6.81 | 6.66 |
| Global Flash attention | 71.98 | 12.79 |
| Logits/CE | 0.23 | 0.53 |
| Residual/gradient adds | 0.04 | 8.24 |

Additional explicit DtoD memcpy: baseline0.003ms, hierarchy3.424ms (2.52GiB/step,2.704GB decimal). HtoD input transfer is0.009/0.017ms and hierarchy DtoH metadata transfer0.0004ms. Summed kernels+memcpy closely account for the measured step time, so this operating point is device-work-bound. Kernel bins are name-based; fused normalization bins mix operations and copy bin includes layout/conversion work, not only memcpy. Logits/CE bin excludes readout GEMMs and normalization.

Baseline global Flash forward20.58ms, backward51.41ms; main backward kernel50.14ms. Total global attention71.98ms (~55% of the step), dense matrix multiplies26.03ms (~20%), normalization-containing fused kernels12.44ms (~10%). Thus exact full-sequence attention/backward is the leading compute target; remaining matmuls include both attention projections and MLPs.

Hierarchy graph-ID attribution (kernel time, excludes graph input memcpy):

| Region | Forward ms | Backward ms | Total ms |
|---|---:|---:|---:|
| Shared fine encoder | 6.17 | 14.26 | 20.43 |
| Shared pool K/V/prefix preparation | 3.01 | 5.42 | 8.43 |
| Selected route: pooling/coarse/FiLM/byte decoder/output | 13.89 | 32.33 | 46.22 |
| Two packed no-grad reward routes | 27.22 | 0 | 27.22 |

Mapping in this trace: encoder graphs2/5, policy layout8, shared pool preparation11/14, selected17/20, reward23, RL/result26/29; graph0 holds remaining kernels. Forward execution order and backward kernel content identify these regions. Reward is32 rows, selected16; coarse capacity5120, actual mean requested maximum4203.19. There is no reward row padding in this operating point; sequence slot overhead is21.8% versus the per-request maximum, already above each row's true length. The corresponding squared shape ratio is about1.48 for global attention; this is work geometry, not a measured wall-time speedup potential.

The Flex attention kernels for pooling itself cost only1.32ms total (selected forward0.216, backward0.643, reward0.462); the rest of the14.66ms Flex category is backbone SWA. Shared pool preparation8.43ms, route-specific query/projection/gathers and static input copies are additional costs. Do not equate pool attention kernel time with the entire pool module.

Hierarchy priorities: reduce large copies/gathers/conversions and repeated normalization/materialization while preserving replay/autograd buffer ownership; reduce reward full-byte decoder/MLP work without changing the estimator; improve coarse shape fit if its extra graph/capture cost pays off. Together normalization-containing kernels16.87ms, copy/index kernels13.83ms, explicitDtoD3.42ms and residual/gradient adds8.24ms account for about42.36ms (~40% of the step). These are different operation categories, not a claim that they can all be removed by one fusion. Reworking the tiny pool attention kernel or RL scalar reductions is not the first target.

Global-attention kernels save59.19ms versus baseline; extra non-global kernels cost32.42ms and extra memcpy about3.43ms, leaving the measured net saving23.42ms. Dense matmul time is almost equal (26.03 versus27.00ms), consistent with reward computation offsetting much of the coarse compression benefit outside attention.

CPU metadata cudaEventSynchronize averages76.64ms in the instrumented hierarchy trace, largely waiting for queued GPU work. It overlaps that work and is not76.64ms of removable host overhead. Baseline's profiler-generated/input-fence waits are similarly long despite100% GPU utilization. GPU annotation spans such as baseline `input`103.8ms therefore do not measure actual data-transfer cost. Claims here apply to the stable random-init regime; policy-driven shape changes/capture churn over real training are not measured by this trace.

Detailed numerical audit: `runs/pg19-16k/global256-bottlenecks.json`; original traces remain under `global256-{baseline,hierarchy}-profile/`. No functional code changed for this audit.

## Width256 follow-up: concrete optimization candidates

See [GPU_WORK_AUDIT_256.md](GPU_WORK_AUDIT_256.md) for tensor identities,
copy sizes, graph attribution, caveats and ranked implementation opportunities.
Selected and reward each stage about770MiB of shared B16 fine/K/V/prefix inputs;
explicit copies total2.52GiB/3.424ms. Reward expands rows after staging, not before.
Native pooling preparation casts the normalized input twice and materializes
prefix scan layouts. A focused same-size synthetic replay probe measured native
9.124ms versus whole-preparation compiled5.005ms (including backward and gradient
zeroing); this45% isolated gain is not a full-step result. Small BF16 output/gradient
differences remain and optimizer equivalence is untested, so it is not integrated.
The earlier8.24ms addition category includes2.266ms compiled view/add kernels;
explicit FP32 additions total5.966ms, with necessary gradient joins among them.
Extra Flex time splits into pooling1.322ms, reward decoding2.388ms, and2.397ms
slower same-count gradient-bearing byte SWA kernels, another compilation/layout
target. Prioritize whole-preparation compilation, whole-byte-block compilation,
then lifetime-safe shared replay buffers and indexed reward consumers. No
production execution changed; gains across these categories must not be added.

## Width256 execution improvements (2026-12-01)

Implemented the three candidates from GPU_WORK_AUDIT_256.md:

- Compile mean-query pooling preparation (RMSNorm, K/V projections, FP32 prefix
  scan/layout) as one native PyTorch region. Parameters/checkpoint keys and
  attention-only pooling semantics are unchanged. Nonmatching norm/projection
  implementations keep their native expressions.
- Compile complete ALiBi SWA byte blocks, including attention, residuals,
  normalization and MLP. Attention mask preparation stays outside. Architectural
  parameter widths and head geometry are explicitly static; batch/token axes
  remain dynamic. This avoids Flex lowering's symbolic-head FloatTrueDiv error
  with detached capture leaves. Semantic compile variants remain retained; there
  is no lifetime capture cap or permanent per-shape admission restriction.
- Borrow read-only persistent encoder/preparation outputs as consumer replay
  inputs. Eager outputs still stage independently. Captured consumers retain
  producer owners; cache identities include borrowed storage addresses. Upstream
  replacement invalidates dependent entries only at completed-step boundaries,
  respecting active autograd contexts and CUDA completion. Preparation remains
  a separate autograd node, preserving all-off grad=None. Backward cotangents
  still stage privately. Borrowed buffers are not charged as new reward-cache
  staging allocations. Scheduling/admission thresholds and cache limits remain
  unchanged; invalidating buffers tied to a retired producer is resource
  correctness, not a new demand-scoring policy.

Matched serial fresh-process profile: RTX5090, B16×16384, width256 throughout,
4 heads, [1,2]+[1], global Flash/RoPE coarse layers, SWA512 byte layers, G3,
Flex pooling/FiLM, independent sampled routes, unmodulated REINFORCE, mean-p
squared penalty0.5, no confidence penalty. Seed5678,320 warmup +500 timed real
varying PG19 windows, bf16, LR0 complete AdamW steps; parameters verified
unchanged. Input transfer included, logging/checkpoints excluded. Both versions
had3 unique routes/window and500/500 selected/reward hits, no timed captures or
evictions. `--legacy-execution` disables only these three execution changes.

| Metric | Legacy control | Optimized |
|---|---:|---:|
| Mean step | 106.57ms | 92.52ms |
| Median | 106.68ms | 92.61ms |
| P95 | 106.93ms | 92.87ms |
| GPU utilization | 100.0% | 99.72% |
| Peak reserved VRAM | 18.54GiB | 16.12GiB |
| Initial320-step warmup, including compilation | 138.60s | 205.48s |
| Explicit DtoD bytes/step | 2.52GiB | 0.77GiB |
| Explicit DtoD time/step | 3.42ms | 1.04ms |

Step time falls13.2% (1.15× throughput); reserved memory falls13.1%. This is one
500-step pass each with unlocked clocks. Optimized warmup includes first use of
new compiled kernels, whereas control kernels already had disk-cache history;
these setup times are observations, not a controlled cold-cache comparison.

Ten-step raw-kernel region attribution, excluding boundary memcpy:

| Region, forward+backward | Legacy ms | Optimized ms |
|---|---:|---:|
| Shared byte encoder | 20.41 | 17.43 |
| Shared pooling preparation | 8.43 | 4.52 |
| Selected downstream | 46.18 | 43.03 |
| Two no-grad reward routes, forward only | 27.19 | 25.48 |

Copy/index/scan kernel bin13.82→7.00ms, standalone/fused-view add bin8.24→4.80ms,
Flex SWA/pool bin14.64→12.06ms. Dense GEMM26.97→26.98ms and global Flash
12.78→12.78ms remain essentially unchanged. The normalization-containing bin
16.86→17.01ms mixes different newly fused operations; it is not evidence that
pure RMSNorm became slower. Kernel-name bins overlap in purpose and cannot be
summed as independent possible savings. Graph IDs changed capture order in the
optimized trace; encoder2/5, preparation11/14, selected23/26 and reward29 were
identified from forward/backward kernel content rather than assumed IDs.

Controls: integrated new-vs-legacy BF16 losses/parameter gradients across
128/192-token contexts, sparse60%/20%/30%, all-off and revisits, actual producer
and selected graph replacement. grad=None patterns match. Gradient norms agree
within the test's BF16 tolerance (6% relative +2e-4 absolute norm floor).
With matched gradients, AdamW parameters, exp_avg, exp_avg_sq and step counters
match bitwise through36 steps. This isolates optimizer execution; naturally
rounded BF16 gradients do not imply bitwise identical optimizer trajectories.
A separate byte-block test passed12 varying lengths from128 to1409 and a revisit
past the usual compiler variant limit, with output/gradient controls. Existing
held-autograd-context eviction regression passed. Thirteen CPU tests passed for
cache accounting, policy and failed-input cleanup. No optimizer replacement or
new custom CUDA kernel was introduced. The reference models were independently
constructed and state-loaded; deepcopy of a compiled bound objective is unsafe
because it can retain the original model binding.

**Remaining advisory memory limit:** the optimized full-size profile then ran
80 steps at60% with warmed buffers, admitting10240-slot selected/reward graphs;
peak reserved30.48GiB. The following10% phase OOMed while the earlier graph pools
were retained (384MiB allocation,235.62MiB free,31.12GiB process use,24.24GiB in
private pools). The final60% revisit was not reached. This demonstrates that
lower sparse requests can still exhaust memory when admitting another variant;
it is not a failure of the 500-step timing or proof of arbitrary-shape memory
fit. Preserve this warning and investigate aggregate replay-cache overhead and
capture workspace; do not fix by disabling adaptation, silently reducing B/G,
adding a lifetime cap or imposing an unexplained hardware fraction.

The aborted step also exposed a profiling-helper teardown error: pending staged
input was not marked consumed before close. The helper now drains CUDA work and
marks that input consumed on diagnostic abort; a CPU ordering/idempotence test
passed. Actual OOM details remain visible, with no training retry. The raw
optimized report retains its original cleanup-error status; timed metrics,
trace and completed60% stress were recorded before that error. No full-size
rerun was added solely to replace the report's status.

Artifacts: `runs/pg19-16k/global256-execution-{before,after}/`,
`global256-execution-summary.json`, source hashes and
`global256-execution-verification/`. Reproduce profiles with
`python -m experiments.profile_global_middle hierarchy --width 256 --output
<fresh-dir>`; add `--legacy-execution` for the control, or `--stress-after` for
an advisory60%→10%→60% check after timing. No full training launched.

## Active infrastructure cleanup (2026-12-01)

Archived54 former entrypoints/tests (including36 shell scripts) and6 complete
historical source snapshots under `archive/execution_legacy/`. The directory
has an explicit historical/non-runnable README; normal imports and pytest do
not reach it. Active experiments shrink from56 Python/49 shell files to44/13.

Removed active legacy/retained/coverage scheduling branches, the scoring helper,
the older WholeModelGraphs baseline wrapper and unused non-attention backbone
backend. Training uses bucket scheduling only; historical policy names fail
explicitly instead of silently adopting new semantics. Old false config fields
remain readable and old checkpoints remain evaluable. The optimized pooling,
producer-owned staging and whole-byte compiler remain enabled. Current
architectural/objective options, native correctness references and full-group
RL replay are preserved. The narrow profiler legacy-execution switch remains
useful for matched execution controls; it does not restore retired scheduling.

Shared timing/NVML helpers were extracted byte-for-byte into
`experiments/profiling.py`. Current profilers use that module rather than an old
benchmark driver. Tests that asserted permanent retention or scoring behavior
are archived; still-relevant shape, updated-weight, padding, gradient, optimizer
and eviction cases now exercise bucket scheduling. Obsolete fixture setup
(missing LR/completed-step callback) was corrected; production validation and
optimizer behavior were not weakened.

Verification: no missing local imports; test collection succeeds;61 targeted
core tests passed, with additional archived-policy rejection checks; seven CUDA
checks passed for held autograd ownership, stage replacement, updated weights,
pooling equivalence, reward recapture and selected/reward optimizer behavior.
No speed claim or full training run was added during cleanup. The earlier
regime-change memory warning remains outstanding. The separate stage-only cache
has subsequently been retired, as described below; selected/reward timing
results above are unaffected.

## Per-level encoder/gate replay (2026-12-01)

Three-scale fast training now generalizes the two-scale `UpstreamGraphs` adapter.
Byte-level capture covers embedding, encoder and gate. Each intermediate region
covers incoming pooling/norm, encoder and gate over unique prefixes. Outgoing
shared pool preparation remains separate, preserving `grad=None` for unused
projections. Sampling, route metadata and prefix dedup remain outside capture.
First prefix metadata transfer overlaps shared preparation as in two scales.

Restore hidden states and logits to all trajectories before independently
sampling the next gate, summing gradients with original multiplicity. There is
no NTP/reward split before the final gate. Nested selected decoding then receives
the single NTP gradient route; reward-only decoding runs without gradients.
The predictive objective and checkpoint parameter names are unchanged.

The regions reuse `BucketDemand`, `capture_region`, `OwnedReplay` and completed-
step retirement. Higher-level keys bind borrowed producer storage; captures pin
their producers and attention resources, and obsolete consumers retire after
producer replacement. Compatible larger-capacity replay preserves exact-bucket
demand. Byte encoder/preparation uses two-hit admission; intermediate regions
use four requests in32 calls and64-call cooldown. No lifetime capture cap or
permanent shape exclusion was introduced.

The separate generic stage-only cache, post-stage replay switch and coarse-stage
delay switch are removed. Original backend/tests are reference snapshots under
`archive/stage_replay/`; current stage-only requests fail explicitly. Historical
config metadata remains readable. Baselines continue to use whole-step replay.

Controls passed:

- CPU exact joint-policy credit enumeration, raw-byte discount/eligibility,
  gate1 gradients through pool0/middle/fine, and fast-versus-explicit objective
  gradients/AdamW. No straight-through gate0 gradient is introduced.
- Native/replay BF16 controls for all four SWA/global-RoPE middle/top choices,
  including partial prefix sharing with different later decisions, empty top
  and all-off cases, and revisits. Gradient-presence semantics match and relative
  gradient error is below4%. Matched-gradient AdamW parameters/moments match;
  this isolates optimizer behavior from BF16 rounding, not bitwise gradient
  equality.
- Variable-context growth/shrink and actual per-level replacement, sampling-mask
  and RNG-state equality with constant readouts, asynchronous metadata transfer,
  two-scale compiled pooling/byte-block replacement, and gradient accumulation.
  The focused replacement test sets cooldown to zero to exercise eviction
  quickly; default scheduling is unchanged.

An adjacent test's fixed two-entry result-cache assertion was stale: its24 calls
cannot admit a second capture during the64-call cooldown. Removed that assertion;
its numerical/optimizer controls remain, while dedicated tests cover additional
variants and adaptive replacement. No production behavior changed for this fix.

Logs: `runs/per-level-replay/`. This historical extraction did not establish
full-size throughput or resolve the aggregate regime-change memory failure.
The newer shared-residency controls at the top of this document supersede its
memory-status statement; small correctness controls alone do not prove capacity.
No training was launched. See [MULTISCALE.md](MULTISCALE.md) for remaining checks.

## Shared execution infrastructure (2026-12-02)

`execution/lifetime.py`, `capture.py`, `staging.py`, `cache.py` and `accounting.py`
contain the reusable mechanisms. They import no model or experiment modules.
Architecture-specific regions, padding/masking, sampling, policy objectives and
loss assembly remain thin adapters in `experiments/`. The old experiment-owned
lifetime/accounting modules are removed. `replay_policy.py` remains tensor-free.
No alternate backend or new execution flag was introduced.

Preserved: complete byte-block and pooling-preparation compilation, borrowed
producer buffers, private cotangents, separate pool preparation/grad=None,
per-level policy gradients, the final-gate NTP/reward split, bucket demand and
cooldown, compatible replay, safe boundary replacement and cache-only byte limits.
Resource enumeration still occurs after capture has prepared attention buffers.

Bindings include stable producer/output identities and complete tensor/storage
metadata. Current-execution publication is separate from cache keys. Explicit
whole-output detached reward inputs remain borrowable; unsupported views and
eager inputs stage privately. Demand-history keys do not strongly retain owners.
Live borrowed consumers protect producers from overwrite as well as deallocation.
Replay now rejects unfinished/retained backward before overwriting buffers;
normal completed backward permits reuse. This is an explicit safety correction
to the previous owner-only lifetime contract, not a change to model mathematics.
The marker wraps replay outputs so parameter-only gradient probes also release
their use after completion. An initial input-side marker was too conservative
when `autograd.grad` did not traverse that input; focused CPU/CUDA probes cover
this case. `ReplayCache.reset` explicitly requires the adapter's quiescent reset
strategy; existing adapter callers synchronize first, and live autograd contexts
continue owning resources after cache removal.

### Matched performance preservation

Frozen source includes the pre-existing uncommitted/untracked implementation;
revision, file hashes and exact configs are recorded under
`runs/execution-refactor/`. RTX5090, PyTorch2.14.1+cu132, BF16, CPU threads1.
Each profile uses320 warmup and500 measured full optimizer steps at LR0;
five traced steps are separate. No fitting or training launch.

| Workload / implementation | Mean ms | Median ms | P95 ms | GPU util. | Peak allocated / reserved GiB |
|---|---:|---:|---:|---:|---:|
| Width256 two-scale control | 92.56 | 92.64 | 93.01 | 100% | 3.299 /16.178 |
| Width256 two-scale extracted | 92.64 | 92.71 | 93.02 | 100% | 3.299 /16.178 |
| Three-scale fixture control | 30.20 | 32.92 | 33.98 | 5.39% | 0.391 /0.543 |
| Three-scale fixture extracted | 18.24 | 16.62 | 27.27 | 8.66% | 0.391 /0.449 |

The main config is exact B16×16384/G3, width256/four heads, `[1,2]+[1]`,
Flex mean-query pooling, FiLM and global Flash/RoPE middle layers. Mean changes
by+0.08%, with unchanged memory. The separate three-scale fixture is B2×512/G3,
widths32/64/128, `[1,1,2]+[1,1]`, channel pooling and SWA/global-RoPE mixers,
with fixed25% conditional emission masks. Its low utilization and host timing
variation do not establish a throughput gain or full-size three-scale capacity.
Cold warmup/capture times are127.03→124.86s and188.34→118.37s respectively;
compiler-cache effects make these distinct from steady replay.

Width256 kernel-name/count profiles match at587 kernels per step. The final
output-side ownership marker reduces the three-scale trace from768 to766:
one fewer zero-fill and one fewer gradient-add kernel, with unchanged numerical
and grad=None controls. Explicit DtoD copies match exactly:824,721,796
bytes/step (20 copies) and3,263,164 bytes/step (38 copies). These are explicit
copies, excluding gather/index kernels. Selected/reward replay each covers all
500 timed calls, with zero measured captures, evictions or compatible hits.
Both implementations pass warmed60% stress:30.234GiB reserved for width256.
Both then OOM on the10% transition with24.24GiB in private pools and a failing
384MiB allocation. These are historical pre-residency-manager results; the
extraction itself did not fix that failure. Current20%→2%→30% stress and its
coverage limits are recorded at the top, rather than treating the old failure
as a current rerun. The small three-scale fixture also passes its80-step60%
conditional-emission optimizer hold.

### Verification

Scheduling traces match across all7,907 normalized request/admission/replay/
capture/eviction events and final cache stats. Normalization uses logical producer
generations after eviction: raw addresses can be reused by the allocator.
Seventy-three focused CPU checks plus the additional clear-with-live-backward
and parameter-only gradient-query contracts pass. Twenty-seven integrated checks pass for all four attention mixes,
gradients/gradient-presence, matched-gradient optimizer isolation, RNG, retained
backward overwrite rejection, owned-resource lifetime, replacement, compilation,
reward budgets and gradient accumulation. The separate two-scale actual-gradient
AdamW regression passes mixed/partial/identical/all-off/all-on routes.

Matched initial-state forward logits and byte costs are bitwise equal. The
frozen implementation itself has nondeterministic BF16 backward reductions:
three identical-data/weight repeats differ by up to1.22e-4 in gradients and
about2.00e-4 in one AdamW update. Pre/post first-step gradient max/RMS differences
are6.10e-5/4.43e-6 (relative norm0.238%); actual parameter-update max/RMS
differences are2.00e-4/5.02e-6. Frozen-repeat gradient RMS is4.60e-6 in the first
comparison. These are existing BF16 limits, not bitwise gradient equivalence;
tolerances were not widened.

Long independent350-step BF16 learning rollouts amplify these small differences
through AdamW and eventually sample different boundaries despite identical RNG
states. Their logged discrepancies are diagnostic, not matched-parameter
equivalence evidence. Acceptance instead uses matched pre-update states, actual
own-gradient optimizer checks, exact CPU contracts, and separate seeded sampling
and scheduling controls. No reference gradients are substituted in the actual
optimizer controls; the older matched-gradient tests remain separately labeled.

The three-scale actual-gradient AdamW transition check passes across growth,
shrinkage, empty top/middle tiers and replacement. Every comparison starts with
matching weights and optimizer moments, then each path steps with its own
computed gradients. Gradient and moment relative errors stay below the existing
4% bound, parameter-update differences below2.1×LR, step counters and grad=None
patterns match. After moving the ownership marker to outputs,12 focused checks
pass, including CPU/CUDA parameter-only probes, retained backward, multilevel
actual optimizer transitions and gradient accumulation. Compact numerical,
timing and trace evidence is retained under `runs/execution-refactor/`.

## 128D hierarchy matched replay recheck (2026-12-02)

Current shared-residency execution versus the earlier global128 profile, same
random-init seed5678, B16×16384/G3, BF16, LR0 AdamW, varying PG19 training
windows,320 warmup and500 measured steps; no checkpoints/logging in timing.

| Metric | Earlier | Current |
|---|---:|---:|
| Mean ms/step |50.439|44.554|
| Median ms |50.431|44.544|
| P95 ms |50.645|44.750|
| NVML GPU utilization |100%|98.756%|
| Peak allocated GiB |2.748|1.873|
| Peak reserved GiB |9.588|10.301|

Current mean time is11.67% lower (1.132× throughput). Both are isolated historical
measurements, not interleaved repetitions or a causal attribution to one change.
All three routes remain unique and weights unchanged. Current cold warmup110.43s
is excluded. This fixed-policy profile does not establish long-run adaptation
performance. Reports: `runs/pg19-16k/global128-hierarchy-profile/report.json` and
`runs/shared-residency/profile128-matched/report.json`.
