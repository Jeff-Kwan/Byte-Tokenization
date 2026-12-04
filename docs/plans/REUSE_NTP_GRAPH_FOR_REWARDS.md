# Shared downstream graph pools and capture-time trimming

Status: **implemented and verified**, 2026-12-04. Adaptive allocation was completed
first, then the candidate was verified and integrated into the maintained runtime.
There is one economic allocator and one differentiable capture backend. Temporary
implementations and checks have been removed; raw verification evidence and a
development source archive remain under `runs/verification/shared-pool/`.
See [the production report](../reports/SHARED_DOWNSTREAM_REPLAY.md) for numerical,
optimizer, lifetime, variable-emission, physical-memory and matched runtime results.
The sections below preserve the implementation design and acceptance controls.

## Scope and evidence

The old-scheduler runs establish that this execution strategy works. Treat this
job as implementing that working strategy with the landed allocator. Poor timing
or memory results are a reason to investigate implementation and integration
bugs, not to reopen whether to use the strategy. Remaining checks establish the
new implementation's correctness and efficiency; they are not an adoption vote.

Start with two-scale training, fixed B, dedup off and padded ceiling-rejected rows.
Keep G configurable; G3 is the primary integration case. Preserve equations, objectives,
original sampled trajectories/RNG, loss denominators, unused gradients and AdamW
groups. Do not silently disable dedup or change B/T/G to select this path.
Dedup-on training retains its existing batched reward execution.

Each reward becomes a separate B-row call, followed by one B-row NTP call.
Their coarse lengths follow the same policy distribution but can occupy different
buckets in the same step. Keep independently shaped full NTP forward/backward
graphs backed by one downstream pool, and use their forwards for rewards.
Encoder/preparation and result/layout retain their separate pools.

[Fixed-shape measurements](../reports/CAPTURE_SETUP_MEMORY.md) established savings
when rewards reused the exact NTP graph. The
[variable-emission prototype](../reports/SHARED_POOL_VARIABLE_EMISSIONS.md)
completed with shared pool identities, but some captures added nearly their entire
footprint despite sharing a pool. That historical implementation is superseded.
The production report now verifies useful cross-bucket storage reuse and nonzero-LR
gradient/optimizer agreement; its limitations remain explicit.

## 1. Extend the existing scheduler for one provider family

### Separate requests from retained providers

Use one downstream `ReplayCache` and one physical `(cache, key)` per full training
entry. Retain the current device/dtype/layout, producer binding, gradient-input,
semantic and capacity contracts. Reward versus NTP is request metadata, not a
second resident graph or duplicate physical allocation. Zero/nonzero signatures
remain distinct.

Implement these changes, keeping architecture details in adapters:

| Component | Required change |
| --- | --- |
| `cuda_runtime/replay_policy.py` | Describe role-specific native costs and evaluate replay cost for a request/provider pair. Keep the existing scalar-cost default for unchanged regions. Score both roles against the same resident provider set; charge capture/retirement once per physical entry. |
| `cuda_runtime/cache.py`, `allocation.py` | Separate recording a real request, choosing service, and consuming a capture opportunity. Reward dispatch records demand and chooses replay/native, with capture permission false. Training-side preparation consumes an approved proposal without recording another request. |
| `model/runtime/replay_costs.py` | Supply forward-only and forward/backward costs for the shared training entry, using the existing work proxy and explicit execution-protocol identity. |
| `model/runtime/region_graph.py`, `backbone_graph.py` | Provide the shared downstream entries and full-training capture recipe. Remove dependence on a separate reward cache in this execution path. |

Keep the economic objective:

`sum(request frequency × min(native cost, compatible provider replay costs))`.

The provider's cost depends on whether this request needs its forward only or
forward/backward. A scalar NTP cost applied to rewards would give incorrect
serving and investment decisions. Keep both roles in one provider family rather
than creating fake resident aliases or allowing arbitrary cross-region replay.

Observe each actual B-row invocation once, with its requested capacity and role.
Use four-in-32 admission over the family's real requests and optimizer-step-
normalized demand weights. G3 contributes two reward calls and one NTP call when
those calls execute. Preparation is not another demand sample. Do not also count
the former batched reward call. Completely rejected groups keep their penalty-only
shortcut and create no fictitious predictor calls.

Keep the landed bounded economic review, compatible service, deliberate native
cost bypass, pending-proposal lifetime, memory-refusal backoff and mandatory
reclamation. Do not reintroduce a capture cooldown or larger-victim veto for this
economic region. Bypassed resident entries remain accounted for.

### Full capture is a training-side opportunity

Every entry captures full differentiable NTP forward/backward, including a bucket
first requested by rewards. Rewards never create forward-only entries in this
pool and never initiate capture, including on an eligible cache miss.

Add an explicit training preparation opportunity after reward copies and before
live NTP. The adapter may materialize a proposed bucket using current B-row inputs
and an explicit advertised coarse capacity. Its prepared input contract must
exactly match that candidate; covering replay does not establish capture
eligibility. Preserve a grad-enabled capture context even when reward demand
caused the proposal.

The current allocator consumes a pending capture only when `missing[0] ==
(cache, request)`. Extend this to accept the adapter's validated preparation
opportunity. This permits a reward-only bucket to be captured without waiting
for NTP to request it. Revalidate the whole exchange immediately before release
and capture. Keep incumbents until inputs and physical feasibility are available;
otherwise continue compatible replay/native service. Keep queued policy state
metadata-only; do not retain historical batch tensors or autograd graphs.

## 2. Implement reward-first execution and pool ownership

In `model/runtime/routed_execution.py`, preserve sampling/layout and execute:

1. Encode, sample all original trajectories, apply the existing ceiling and
   prepare shared pooling inputs. Reuse the existing host routing metadata.
2. Execute each reward under no-grad with its own B-row masks and requested
   bucket. Copy costs immediately into independent, fixed-size reward storage.
3. Offer the training-side capture opportunity, then execute the selected NTP
   route. Assemble the unchanged objective, backward, optimizer and completed-step
   lifecycle through `TrainingExecution`.

Reconstruct costs in their original trajectory slots; route zero still supplies
both byte NTP and its detached RL reward. Preserve rejected-window masking and
denominators. Do not pad every route to the maximum bucket across G.

Pass the same producer input views/gradient flags used by the training entry to
its no-grad forward. `BorrowedInputs` validates those flags: detaching inputs
before replay can break the full-training contract. Disable autograd around the
reward invocation without weakening alias validation. Native reward fallback
must also leave all producer/parameter gradients untouched.

Add one pool-wide lease in `cuda_runtime/lifetime.py`, shared by its member
owners. Individual `OwnedReplay` guards remain. Acquire the NTP lease before
its forward, including native NTP fallback, and reject sibling replay/capture
until downstream and upstream backward plus optimizer consumption are ordered
complete. Retained backward must continue to block reuse. Release through the
normal completed-step lifecycle, not immediately after selected backward or in
an exception handler that assumes GPU completion.

Use one ordered execution/copy stream for reward → copy → next forward → NTP →
backward → optimizer. Make crossings explicit where native capture or another
stream is involved. Same-stream ordering need not synchronize each hit; handing
the pool to another stream requires the corresponding completion dependency.
No-grad replay creates no autograd pin, so retain its owner and producers through
enqueue/copy and protect against retirement while work remains outstanding.

Copied rewards and shared producer/preparation inputs must remain outside storage
a sibling replay can overwrite. Do not form dependency cycles between the reward
role and its NTP provider: resources depend on actual producers; execution ordering
is a separate contract.

## 3. Adapt complete-step headroom and physical accounting

Extend `ResidencyManager` phase tracking to distinguish repeated invocation
positions and capture opportunities from cache identity. Currently `before()`
records each cache only once in `_phase_order`; its first reward touch must not
stand in for the later training capture/NTP phase. Supply small explicit execution
contexts rather than parsing model names or adding synthetic cache entries.

Maintain distinct evidence for native reward forward, training-graph forward
replay, full-training capture and NTP forward/backward. Forward-only observations
must not establish backward coverage. Reserve through the remaining optimizer
step, including copied rewards and live encoder/preparation state; fitting the
next forward alone is insufficient. Capture recipes carry their training context
explicitly rather than inheriting the caller's no-grad state.

Declare `serial_working_set=True` on the shared registration only with the lease
and output-copy contract enforced. Preserve its maximum-overlapping-suffix growth
calculation and complete-step anchor. Account independently retained reward
outputs separately. Keep the current fixed-work evidence requirements and
native/transient/retained error budgets; do not bolt on a second estimator or
duplicate underprediction allowances during integration.

Use `Resources` and actual graph pool identities for the common physical union.
Count shared reservation/storage once. Removing one entry may release ordinary
static tensors while freeing zero pool bytes; only credit what surviving owners
and actual release permit. Capture forecasts must distinguish marginal retained
pool growth from standalone graph size without assuming free sharing. Reconcile
measured pool growth and remaining-step headroom after capture.

Keep safe dependency closures, current serving protection and physical
post-release verification. Pool membership alone does not make all members a
producer dependency closure. Release any allocator-owning pool handle when its
last owner is actually retired; an adapter-held handle must not silently prevent
reclamation. Do not add a pool-generation framework or arbitrary hardware limit.

## 4. Add capture-only trimming through the maintained helper

Extend `cuda_runtime.capture.capture_autograd` and the existing model capture
wrapper to accept the shared native pool and a capture-boundary preparation hook.
Retain private parameter leaves/cotangents, native warmup, attention resources and
borrowed-input validation. Do not copy the scratch `full_capture` implementation.

Required order:

**economic approval → whole-exchange/headroom revalidation → pool-safe quiescence
→ release inactive ordinary allocator cache → allocate static staging → native
warmup/full forward-backward capture → reconcile physical residency/suffix.**

Consolidate synchronization with existing retirement/capture preparation. Trim
only an approved capture, before the helper creates samples; not on hits,
refusals or every step. Retain native stream handling and cache release. Use
public APIs and stock PyTorch, with no installed-source edits or monkeypatches.
Trimming cannot free live tensors, shrink every private pool or make an infeasible
working set fit. Include its wall time in the capture investment cost.

The installed helper creates a fresh warmup/capture stream per invocation.
Passing one pool token establishes identity but not efficient physical reuse;
retained per-entry tensors can also prevent reuse. Record two-bucket physical
growth with the final helper. If sharing is ineffective, investigate and correct
stream, retained-storage and lifetime causes as part of implementation. Do not
stop at an ineffective pool ID and turn the job into an adoption recommendation.
Keep stock PyTorch and preserve the stated execution order; avoid a second capture
backend or tuple capture that silently changes that contract. Report any specific
remaining blocker and the evidence, rather than claiming the implementation done.

## 5. Prepare costs separately and keep telemetry cheap

Extend `diagnostics.replay_costs.prepare_costs` to prepare a shared-provider artifact:
one representative full training entry, native/replay forward-only and
forward/backward anchors, and whole capture/retirement costs including trimming.
Keep the existing small capture budget; no additional capacity sweep. Record B,
work features, execution protocol, device/backend and units. Measure the reward
copy consistently for native and replay; do not charge it twice.

The old B(G-1)-row forward-only reward anchor does not describe this protocol.
Do not silently reuse/divide it, or change the accepted cost model during the
adaptive migration. Reject incompatible artifacts clearly at shared-path setup.
There is no online timing, automatic calibration or training preflight.

Expose role-specific requests, requested/served capacities, native reasons and
replays, plus one physical capture/eviction inventory. Identify reward-originated
capture demand and training-side completion. Reuse buffered host metadata; no
per-step synchronization, snapshots or component timers.

## 6. Develop and verify in tmp, then integrate

### A. Complete the candidate in the isolated temporary workspace

Keep candidate adapters, checks and development scripts together in
`tmp/shared_pool_probe/`, away from the parallel allocation investigation. Rebase
the candidate onto the landed allocator interfaces; the old scratch admission,
cooldown and compatible-only selector must not determine its behavior. Reuse
maintained math, capture/accounting helpers and measurement infrastructure. Do not
copy the repository into tmp or build a parallel scheduler/framework.

Implement in this order: (1) role-aware requests/provider costs and deferred
capture opportunities; (2) explicit phases, pool lease and resource accounting;
(3) shared capture/trimming and reward-first dispatch; (4) artifact validation
and telemetry. Complete the candidate before its verification sequence.

### B. Run the temporary verification sequence and correct failures

Use multiple focused checks covering the contracts below. Keep the temporary
checks under `tmp/shared_pool_probe/`; reuse existing coverage and fixtures where
they exercise the proposed path. Correct demonstrated defects and rerun only
affected controls. Do not repeatedly compile a model for different assertions.

Start with fast CPU controls:

| Control | Required assertion |
| --- | --- |
| Shared economic benefit | Opposite reward/NTP cost preferences select the right service; both roles benefit from one provider; capture/footprint charged once; real calls counted once and preparation adds no demand. |
| Reward-led admission | Four-in-32 reward demand can propose a bucket; reward resolve cannot capture; only a validated training opportunity can consume it. Wrong bucket/binding/grad context is refused without losing compatible service. |
| Deferred exchange | Preserve the landed pending lifetime, eligibility wakeup, native bypass visibility, refusal backoff and mandatory reclamation. No old cooldown/veto is added. |
| Phase/headroom | Reward → reward → preparation opportunity → NTP has distinct positions on one cache; no-grad evidence cannot cover backward; serial overlap is not summed, independent retained outputs are. |
| Pool lifetime/accounting | Sibling reuse is blocked during live/retained backward; storage/pools deduplicate; retiring one member credits no surviving pool; last-owner clear and producer protection use actual release. |
| Trim boundary | Instrumented helper order puts trim before static staging only after approval; hits/refusals do not trim. Capture uses the full-training context even for reward-originated demand. |

Then use one temporary GPU workflow with **one small compiled G3 hierarchy**
for the changed capture/staging contracts, not a model/fusion matrix:

- Against native execution with identical saved masks/RNG, compare costs/loss,
  input and per-module gradients, exact `grad=None` participation, and a nonzero-LR
  optimizer update/moments. Report BF16 tolerances explicitly; finite/LR0 checks
  alone are insufficient. Check rewards produce no gradients.
- In that same workflow use two buckets: reward-only larger demand, deferred full
  capture, later NTP at that bucket, compatible serving, native cost bypass and
  retirement/return to smaller demand. Verify copied rewards survive sibling
  replays and stale producer bindings never serve.
- Cover zero emission, mixed rejection and all-rejected penalty-only behavior.
  Keep the existing zero-slot omission of pooling/prepared inputs and its unused
  gradients. Do not force zero requests through positive coarse work.
- Attempt sibling replay/capture while NTP backward is live and after retained
  backward; require rejection. Exercise one explicit stream handoff and require
  the copy/completion dependency. Observe physical growth/release when adding
  two buckets, dropping one, then clearing the last owner.

After the small correctness controls pass, reuse the existing actual-size
synthetic cases (`bucket_edges`, `reward_leads`, `zero_and_ceiling`, `ramp_return`)
in one continuous temporary model/runtime setup to verify changing-capacity
execution and physical memory behavior with the landed scheduler. Keep B/T/G
unchanged. Reuse compiled state across cases and metrics; new required shape
variants may still compile. Do not repeat the earlier unmodified prototype run
as if it verified the new scheduler integration. Record findings in reports and
raw output under ignored `runs/`.

### C. Integrate the verified implementation into maintained modules

Move the verified changes into the production files named in sections 1–5.
Keep one authoritative allocator, capture implementation and shared-pool adapter;
production must not import tmp, swap classes or monkeypatch runtime methods.
Preserve the dedup-on path and unchanged-region behavior.

Run only focused production-wiring controls after integration: the CPU contracts
whose interfaces changed, plus one short reuse/shape-transition check through
`TrainingExecution`. Reuse the compiled GPU workflow where practical; do not rerun
the entire temporary case sequence or compile a matrix merely because code moved.
If integration changes behavior, fix it and recheck the affected contract. Retain
only lean production regression coverage; remove superseded temporary candidate
implementations after successful integration. Leave unrelated tmp work untouched.

### D. Measure the integrated implementation and finish

Only after correctness, use one matched learned-checkpoint comparison through
`diagnostics.measure_training` / `TrainingProfiler`:
current separate predictors + trimming versus shared providers + trimming,
with identical weights, bytes, masks/RNG, B/T/G and dedup off. Reuse a suitable
saved reference; otherwise one fresh process per arm is needed to avoid retaining
the other arm's pools. Never rebuild a model to collect another metric. Keep
the same offline-cost preparation budget and a realistic remaining-run horizon.

Collect setup/compiler time, mean/median/P95, utilization, allocated/reserved
setup and steady peaks, captures/evictions/native reasons, actual/padded work and
shared-pool growth. Retain capture/retirement outliers. If performance is poor,
debug the implementation and allocator integration before drawing conclusions:

- Check role-specific costs, demand weights and capture opportunities: no duplicate
  demand/capture charges, reward-only demand stranded without training preparation,
  or needless native fallback, invalidation and recapture.
- Check headroom accounting for repeated serial calls, shared retained storage,
  remaining backward and marginal pool growth. Do not repair overestimation by
  disabling memory safety.
- Inspect actual pool identities, capture streams, retained staging/cotangents and
  output-copy lifetimes for accidental independent storage or duplicated work.
- Find synchronization, snapshots, trimming or calibration accidentally placed on
  hits or steady steps; inspect retirement overhead and decision hot paths.

Use the saved working traces as a reference where controls match, alongside the
matched integrated comparison. Fix evidenced defects and rerun only the affected
checks/measurement. Do not stop after a slow first result or replace implementation
with a recommendation not to use it. Distinguish demonstrated bugs from remaining
measurement uncertainty. A pool ID or replay percentage alone is not completion.

Completion means the verified implementation is wired into normal fixed-B,
dedup-off execution, uses the landed allocator, preserves numerical/optimizer and
zero-capacity behavior, and has documented physical memory and timing results.
Clearly report any unresolved implementation defect or measured limitation;
finite/LR0 checks or a proposal alone do not constitute completion. Findings belong
in `docs/reports/`. The later explicit request to launch three 256D fusion runs
was carried out after these implementation and verification requirements passed;
its frozen queue is linked in the production report.
