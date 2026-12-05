# Shared downstream replay

> Historical implementation: variable-shape replay allocation, shared providers
> and cost calibration have been retired. Measurements below retain their original
> execution context. See [the current reference](IMPLEMENTATION_REFERENCE.md).

2026-12-04. The reward-first shared-provider implementation is integrated into the
maintained CUDA runtime. Dedup-off hierarchy training executes each B-row reward,
copies its costs, then executes the B-row NTP route. Full forward/backward entries
share one downstream pool; rewards use their forwards. Dedup-on keeps its batched
reward path. Both paths use the same economic policy and residency manager.

Each real invocation records demand once. Reward and NTP costs differ, while
capture, retirement and physical residency are charged once per provider. Rewards
cannot capture. Validated training preparation can capture a bucket requested only
by rewards. Frozen artifacts identify this protocol explicitly; old batched-reward
anchors are rejected for the shared path. No model equations, trajectories, loss
denominators or optimizer groups change.

## Correctness and lifetime verification

One small compiled G3 hierarchy was reused against an independent native oracle.
The candidate completed 34 steps; the production wiring check completed 23 steps.
Cases include reward-leading larger buckets, later NTP use, zero emission, mixed
ceiling rejection, entirely rejected groups and a return to smaller demand.
Both reports passed with no recorded comparison errors.

| Check | Evidence |
| --- | --- |
| Costs/loss, input and per-parameter gradients, exact `grad=None` participation, nonzero-LR AdamW updates/moments | [Candidate](../../runs/verification/shared-pool/candidate-v4/report.json), [production wiring](../../runs/verification/shared-pool/production-wiring/report.json) |
| Reward forwards leave gradients absent; copied costs survive later pool reuse | Same reports: `reward_grad_none_and_independent_copy` |
| Live/retained backward blocks sibling use; explicit stream handoff and safe member retirement/clear | Same reports: `guards_checked`, `stream_handoff`, `after_one_retirement`, `after_last_clear` |
| Demand, role economics, deferred capture, prefix observations, scalar-path compatibility and memory contracts | Focused production CPU selection: 94 tests passed |

BF16 comparisons use output tolerances `atol=0.02, rtol=0.02`, per-parameter
gradient norm error at most `5e-5 + 0.06 × reference norm`, parameter coordinate
error at most `2.1e-4`, and moment norm error at most `1e-6 + 0.12 × reference norm`.
The production check's largest recorded gradient/moment relative norm differences
were **1.60% / 2.61%**. Each optimizer used its own computed gradients from matched
starting states. Detached RL returns were shared for the differentiation comparison;
byte costs were compared independently. This isolates execution differences from
BF16 noise amplified by reward centering; it is not bitwise equivalence or a
free-running optimizer-trajectory comparison. Direct input-gradient comparisons
use `atol=5e-5, rtol=0.08`. The historical JSON header lists 0.08 for parameter
gradients too; the executed per-parameter norm assertion used the tighter 0.06.

## Bugs corrected during development

- Preserve gapped input strides when creating static staging. Contiguous samples
  incorrectly rejected valid route-mask views.
- Keep graph objects outside autograd class-method closures, matching PyTorch
  2.15's lifetime repair. Pass graph handles explicitly and retain backward on
  its context; cyclic collection must not destroy a graph during another capture.
- Track repeated reward invocations and the later training preparation separately.
  The first reward touch cannot represent NTP capture or backward coverage.
- Observe unknown zero-signature training prefixes at real, qualified preparation
  opportunities. Positive/no-grad capacity evidence cannot supply that missing
  prefix or establish backward coverage. Observation adds no demand sample.
- Separate marginal shared-pool growth, reusable inactive storage and remaining
  step requirements. Credit only compatible physical storage and measured mixed
  contexts with surviving producers; preserve actual release verification.
- Record NTP demand before preparation, then choose/reserve its actual service once.
  Preparation no longer repeats NTP service bookkeeping.

One lease now covers the downstream pool, including native NTP fallback. Reward
copies complete in the ordered stream before sibling use. NTP retains the lease
through downstream/upstream backward and optimizer consumption. Capture trimming
runs only at an approved boundary before static staging. Private cotangents and
returned gradient copies preserve ownership across replay and accumulation.

## Actual-size capacity checks

The 256D FiLM checkpoint was exercised at saved **B16/T16384/G3**, dedup off,
BF16 and LR0 with full optimizer execution, real training bytes and explicit
synthetic masks. The scheduler horizon was 42,792 optimizer steps.

The continuous [context check](../../runs/verification/shared-pool/actual-size-context/report.json)
completed 1,364 total steps: 20 warmup plus `bucket_edges` (384), `reward_leads`
(480) and `zero_and_ceiling` (480). Finite losses/gradients and unchanged LR0
weights passed. It retained only a 1024-slot provider, so this check alone did
**not** verify physical reuse across two retained capacities.

The [sustained bucket check](../../runs/verification/shared-pool/sustained-buckets/report.json)
then completed 20 warmup plus 2,048 measured steps, including smaller return
demand. It retained 1024- and 2048-slot providers with zero evictions. Both full
forward/backward captures used the same pool. Reservation for that pool grew from
**3,997,171,712 to 4,536,139,776 bytes** when adding the second provider:
**514 MiB**, rather than another standalone-sized pool. This establishes physical
reuse in that observed two-bucket history, beyond merely matching pool IDs.
The capture events retain before/after allocator and private-pool measurements.

These runs validate finite execution and physical behavior under their tested
history. Their forced masks, compilation and adaptation are not a matched learned
training-runtime comparison; no speedup is inferred from their synthetic timings.
The older [variable-emission probe](SHARED_POOL_VARIABLE_EMISSIONS.md) is historical
and does not verify this production scheduler integration.

## Remaining limits

- BF16 numerical agreement is tolerance-based. Captured backward is first-order;
  higher-order differentiation is explicitly unsupported.
- The small native-oracle check supplies gradient/optimizer comparisons. The
  actual-size checks supply finite execution, unchanged weights and memory
  evidence; they do not repeat the full gradient oracle at 256D.
- Shared-pool growth can depend on shapes, capture order, storage retention and
  backend behavior. One successful two-bucket history is not a universal bound.
- Headroom and frozen execution-cost forecasts remain empirical. Unknown workspace,
  fragmentation and unseen contexts can still OOM; actual failures propagate.
  No workload reduction or disabled safeguard is used to turn failures into passes.
- These checks do not establish full-epoch convergence or long-run throughput.
  The matched comparison below adds one fixed-checkpoint runtime pair; it does not
  test learning-driven demand drift across an epoch.

## Matched learned-checkpoint runtime

One production comparison used the same saved 256D FiLM checkpoint, real filtered
PG19 training windows, B16/T16384/G3, dedup off, ceiling 0.5 and LR0 full
forward/backward/AdamW. Each fresh process ran 200 warmup, 800 main and 200 final
steps, with no component trace and a 42,792-step scheduler horizon. Both arms used
independent copies of the same initial compiler-cache state and separately
measured cost anchors for their respective execution protocols.

The [comparison audit](../../runs/verification/shared-pool/comparison-audit.json)
confirms matching source/checkpoint/config hashes, source-window order, initial,
main-end and final CPU/CUDA RNG states, and transferred routing metadata signatures.
The normalized configs differ only in the cost artifact path; the explicit
separate/shared dispatch override is the intended execution difference. Routing
signatures cover counts, representatives and rejection metadata, rather than every
boundary bit. Both reports pass the unchanged-weight check.

| Clean timing window | Separate predictors | Shared providers |
| --- | ---: | ---: |
| Main 800: wall mean / event median / P95, ms | 98.37 / 94.18 / 109.44 | **85.23 / 80.48 / 97.41** |
| Main GPU utilization | 83.62% | **97.51%** |
| Main peak allocated / reserved, GiB | 11.29 / 25.65 | **8.89 / 19.51** |
| Main scoped scheduler CPU, ms/step | 9.75 | **3.37** |
| Final 200: wall mean / event median / P95, ms | 93.72 / 94.47 / 105.58 | **86.29 / 82.70 / 104.40** |
| Final GPU utilization | 87.85% | **97.02%** |
| Final peak allocated / reserved, GiB | 10.41 / 24.75 | **8.89 / 19.51** |
| Final scoped scheduler CPU, ms/step | 8.64 | **3.97** |

Observed main step time falls **13.36%** and peak reserved memory falls **6.14 GiB**.
The final window falls **7.92%** in step time. It uses later data, so its difference
from the main window is not a repeated timing of identical steps. These are one
matched pair's observations, without confidence intervals or full-epoch claims.

### Replay coverage and native execution

| Scope | Separate predictors | Shared providers |
| --- | --- | --- |
| Main NTP native calls | 732 × B16 | 91 × B16 |
| Main reward native calls | 151 × B32 | 186 × B16 |
| Main predictor replay calls | 68 NTP + 649 batched reward | 2,123 across both roles |
| Final NTP native calls | 200 × B16 | 21 × B16 |
| Final reward native calls | 22 × B32 | 43 × B16 |
| Main downstream captures / evictions | 1 / 1 | 0 / 0 |
| Final downstream captures / evictions | 0 / 0 | 0 / 0 |
| Entire 1,200-step downstream captures / evictions | 4 / 2 | 2 / 0 |
| Entire downstream inclusive capture-helper time | 40.62 s | 28.57 s |

Reference reward calls contain both reward routes; shared calls contain one.
Consequently raw call counts are not equal units of work. All measured native
calls above lacked compatible coverage; neither arm recorded a deliberate
cost-based bypass in these windows. Main actual coarse-token volumes match:
40,100,077 NTP and 80,199,177 reward tokens. NTP padded volume is 60,145,664 in
both arms; reward padded volume is 120,520,704 separate versus 120,422,400 shared.
The small padding difference alone does not explain the runtime change.

Shared replay retains 4096- and 5120-slot full-training providers serving both
roles. The reference ends with no retained NTP provider and two B32 reward
providers at those capacities. The runtime change therefore includes improved
useful NTP coverage and lower dispatch/planning work, rather than only a change
in the cost of the fusion arithmetic. Detailed per-shape reasons, estimated
costs, capacity inventories and policy/review counters remain in the audit.

### Setup and timer interpretation

Total process wall time was **255.67 s separate versus 231.89 s shared**. Setup
through warmup took 155.29 / 144.07 s, including 127.10 / 115.49 s of warmup.
Main timing included 1.65 s of inclusive compiler time for the reference and zero
for shared; both final windows had zero compiler time.

The setup-only low-level native graph recording timers were 0.107 / 0.123 s,
with 11 graph recordings each. Those timers exclude compilation, warmup, staging,
trimming and physical accounting. They are distinct from the inclusive downstream
capture-helper totals above, which cover the whole 1,200-step run. The reference's
one main-window reward capture cost 140.44 ms by that helper timer; all shared
captures occurred during warmup. These overlapping scopes must not be added or
subtracted to claim exclusive component savings. Scheduler CPU covers its timed
public calls/reviews, not every piece of model-adapter bookkeeping.

Raw reports: [separate predictors](../../runs/verification/shared-pool/performance-separate/report.json),
[shared providers](../../runs/verification/shared-pool/performance-shared/report.json).

## Integration and cleanup

Temporary candidate implementations, checks, staged patches and retired prototypes
have been removed. Production imports no scratch modules. The maintained runtime
contains one allocator, one public differentiable capture backend and one thin
shared-provider adapter. Scalar/separate execution remains a supported protocol
through the same allocator. Per-role telemetry and sparse full-capture events
identify demand roles and training-side preparation without extra device reads.

The shared offline CLI initially missed its attention-resource helper import;
this affected cost preparation only and was corrected before using its artifacts
for training. Its console summary also now handles the shared artifact's capture
count schema. These were integration errors, not failures of model math or the
completed runtime comparison. Failed preparation evidence is retained.
The corrected production CLI prepared complete bilinear and Flex artifacts with
two captures each. The FiLM shared artifact also uses two captures; the separate
reference used four, all within the declared four-capture preparation limit.

[Archived final development source](../../runs/verification/shared-pool/development-source.tar.gz)
and its [manifest](../../runs/verification/shared-pool/development-source-manifest.json)
accompany the raw results. They are evidence, not maintained entrypoints. Before
training launch, post-comparison changes added capture-provenance telemetry and
corrected the offline CLI; the compact telemetry contract passed its focused CPU
check. Source identity is recorded alongside that evidence and the frozen queue.

## Subsequent independent audit corrections

The maintained adapter now validates actual mask strides and all other input/binding
metadata before authorizing a capture exchange. Previously `_recipe()` substituted
candidate mask metadata, permitting an incompatible layout to pass the preliminary
check and fail after potential incumbent retirement. The CPU regression verifies
safe deferral and preservation of compatible service.

Training-prefix observation now uses combined role-weighted savings, approved
pending exchanges and existing extended-payback evidence. Previously the gate
considered only the maximum single-call saving over 256 steps and could block an
economically approved shared provider. Economic rejection no longer permanently
memoizes a negative observation decision while demand/payback changes.
Remaining-run potential permits a one-time prefix observation when the missing
prefix itself prevents feasible planning; it does not authorize capture or change
the policy's investment horizon.

The focused CPU selection covered **34 controls**: 33 passed initially, and the
remaining case passed on an isolated rerun after correcting its overly specific
synthetic benefit assertion to require positive benefit. The controls verify
layout rejection with retained service, combined reward demand without another
search, extended-payback bootstrapping, pending-plan wakeup and one physical prefix
read. Evidence: [initial selection](../../runs/verification/shared-pool/audit-corrections-cpu.xml)
and [affected-case rerun](../../runs/verification/shared-pool/audit-corrections-cpu-affected.xml).

A further audit found that marginal-growth records identified their baseline
reservation but omitted its physical pool. A different replacement pool with an
equal reservation could therefore inherit unjustified incremental memory estimates.
Records now retain their originating pool and capture stream, require surviving
matching storage, and are pruned on actual inventory changes. Same-pool reuse and
standalone fallback remain supported.

Capture refusal lookup now uses the complete normalized target allocation as well
as first capture and active/completed planning context. A rejected `{A,B}` exchange
cannot suppress a feasible `{A}` exchange; matching refusals retain bounded backoff
and meaningful-change wakeups. These corrections preserve physical retirement and
complete-step reservations rather than relaxing feasibility.
The four focused refusal controls passed in 4.82 s. All ten shared-pool CPU
controls passed in 4.70 s, including replacement pools with equal/larger
reservations, changed capture streams, valid same-pool reuse and preservation of
evidence across vetoed hypothetical exchanges. These focused follow-ups reuse the
other completed CPU coverage rather than repeat a broad suite.

The maintained single-model GPU workflow now includes dedup-off shared dispatch,
independent reward copies surviving NTP/backward, full training captures, gradient/
optimizer comparisons and reward-leading bucket transitions. These additions reuse
its compiled hierarchy. At the time of those corrections, GPU verification was
deferred while training ran. The queue is now complete;
the revised workflow is included in the repository cleanup's full-suite
verification, recorded in [the cleanup report](REPOSITORY_INTEGRATION_CLEANUP.md).
Earlier numerical/performance results above remain evidence for their recorded
source. Frozen training workers were not changed by the corrections, and these
findings do not establish corruption of their training or measurement results.

## Requested full training queue

After integration, verification, cost preparation and cleanup, the separately
authorized one-epoch 256D runs were launched in order **FiLM → bilinear
co-modulation → Flex**. The queue uses fresh seed-5678 initialization, B16/T16384/G3,
dedup off, mean-probability-squared penalty 0.1, no confidence penalty, and the
saved LR/AdamW settings. It advances to the next model on worker failure.

Tmux session: `pg19-256d-shared-20261204-111626`.
[Manifest](../../runs/pg19-16k/shared-256d-queue-20261204-111626/manifest.json),
[frozen source/config/cost identities](../../runs/pg19-16k/shared-256d-queue-20261204-111626/source-manifest.json).
All three workers completed training and validation with return code 0, each
finishing 42,792 optimizer steps. The [completed 256D comparison](PG19_256D_FUSION_COMPARISON.md)
collects their validation NLL/PPL, emission rates and training times alongside the
earlier two- and four-layer baselines. Queue completion is recorded in
[complete.json](../../runs/pg19-16k/shared-256d-queue-20261204-111626/complete.json).
