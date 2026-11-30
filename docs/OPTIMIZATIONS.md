# Execution optimizations

Current reference, updated 2026-11-30. This document describes execution and its
verification. Model objectives belong in [METHOD.md](METHOD.md); training settings
are in [PG19_PROTOCOL.md](PG19_PROTOCOL.md).

## Start here

| Workload | Execution path | Main constraint |
|---|---|---|
| Fixed-shape byte baseline | Compile the whole loss, then replay the **complete training step** | Include backward and AdamW, not just forward |
| Sampled hierarchy | Compiled native regions plus encoder, selected-route, reward and loss replay | Coarse shapes and route counts change |
| RMSNorm/MLP regional compilation | Retained compiled variants for stable execution contexts | Different contexts need independent compiler code objects |

**Compilation alone does not ensure GPU utilization.** `fullgraph=True` prevents
Dynamo graph breaks; it does not turn all GPU kernels into one launch. Measure
warmed, end-to-end steps and utilization before making performance claims.

Current trainer/launcher logging is every **200 steps**, plus first/final.
Rolling `weights.pt` is overwritten every **1,000 steps**, plus first/final.
Retained diagnostic snapshots remain opt-in. Keep requested batch and trajectory
counts; microbatching or a different gradient estimator is not a performance fix.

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

Implementation: [compiled_baseline.py](../experiments/compiled_baseline.py),
[static_baseline_step.py](../experiments/static_baseline_step.py), and
[training integration](../experiments/experiment.py).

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

Current checked model: [1,2]+[1], fine/post width 32, coarse width 64, two heads,
window 512, independent G5. It uses attention-only pooling, concat fusion,
single-route NTP, predictive REINFORCE with discount 0.999, and both 0.5 penalties
specified in [PG19_HIERARCHY_READINESS.md](PG19_HIERARCHY_READINESS.md).
The exact configuration is [pg19-hierarchy-attnonly.json](../configs/pg19-hierarchy-attnonly.json).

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
[execution/replay_policy.py](../execution/replay_policy.py). See
[REPLAY_POLICY.md](REPLAY_POLICY.md) for the adapter contract, key semantics and
safe retirement responsibilities. CUDA capture and memory ownership remain in
the model-specific adapters.

`--reward-cache-policy bucket --coarse-bucket-size 1024` enables simple
shape admission for both reward and selected-route caches. `retained` and
`coverage` remain available as controls. There is no scoring/timing estimator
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

Reproduce with [profile_random_init_fwb.py](../experiments/profile_random_init_fwb.py).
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

[model/fused_regions.py](../model/fused_regions.py) now uses `_CompiledRegion`:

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
[test_fused_region_variants.py](../tests/test_fused_region_variants.py) and
[test_fused_regions.py](../tests/test_fused_regions.py).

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

Current hierarchy policy is `--reward-cache-policy retained`, with count/byte
budgets and compatible reuse. Reward admission also checks aggregate private
pools against half-device memory. Eager fallback reserves 2 GiB plus workspace
estimated from rows, length, the larger fine/coarse width, and post depth.
Inactive ordinary allocator space can serve fallback; private-pool slack cannot.
Only forward-only reward pools may be pressure-released after synchronization,
after their costs have independent ownership. These estimates are conservative,
not a universal OOM guarantee.

There are no explicit lifetime capture limits or permanent per-key admission
bans. Admission retry cooldowns and live memory/capacity limits remain. Fixed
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
3. Before a large hierarchy run, execute complete optimizer steps at full and
   near-full emission **after warming replay pools**. Retain pools across density
   reversals and shape revisits; record actual OOM configuration without silently
   reducing batch/G. A fresh all-emit-only test is insufficient.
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
algorithmic meaning is documented in [METHOD.md](METHOD.md). They are not the
current protocol. Recreate replay wrappers after changing objective settings;
use `model.policy_probability(raw_logits)` rather than assuming raw sigmoid.
Matched-cost replay checks do not prove identical end-to-end BF16 optimizer
trajectories. Multiscale runtime optimization remains deferred; see
[TO_OPTIMIZE.md](TO_OPTIMIZE.md).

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

See [SLOT_FUSION.md](SLOT_FUSION.md). FlexAttention avoids expanded per-byte K/V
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
