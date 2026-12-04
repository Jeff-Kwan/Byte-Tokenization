# Production integration of lean replay allocation

**Completed.** See [production verification](../reports/LEAN_REPLAY_PRODUCTION.md).
The user authorized removal of investigation-only code after verification; it has
been removed. Raw run evidence and the scheduling conclusion remain.

## Objective and decision

Replace the experimental attachment with a clean production implementation in
`cuda_runtime/`. Adopt the **lean economic rules** for configurable regions;
keep model mathematics and model-specific preparation in `model/`.

**Decision accepted:** the scheduler is behaving as intended under its supplied
estimates. Padding, deliberate native execution and retaining a smaller graph can
all be valid choices. Integration does not require capturing every frequently
requested capacity or eliminating native execution. Improving estimate accuracy
is a separate task, not a migration prerequisite.

Port the repaired lean policy and completed common-path optimizations; do not
reopen policy selection, expand the simulator or rerun the comparison matrix.
Preserve training semantics, numerical behavior, reproducibility, borrowed-buffer
ownership, safe retirement and complete-step memory planning. No full training
launch is part of this plan.

Evidence and reference implementations:

- [Scheduling conclusions](../reports/ADAPTIVE_REPLAY_ALLOCATION.md).
- [GPU comparison](../../runs/profiling/adaptive-allocation-gpu/report.md).
- [Corrected lean profile](../../runs/profiling/adaptive-allocation-gpu/film256-lean-profile/bottlenecks.md).
- [Completed common-path check](../../runs/profiling/adaptive-allocation-gpu/film256-lean-hotpath/report.md), including native-choice diagnostics.
- Maintained implementation: `cuda_runtime/replay_policy.py`, `allocation.py`,
  `cache.py` and `residency.py`, with model metadata in thin adapters.

The broader search remains investigation evidence, not a second production engine.
Do not copy the temporary integration wholesale. Keep scratch work in `tmp/`, but
put the resulting maintained implementation directly in the appropriate production
modules. Preserve investigation artifacts until the user explicitly authorizes
removing them.

## 1. Consolidate responsibilities and remove experimental indirection

| Component | Production responsibility |
| --- | --- |
| `cuda_runtime/replay_policy.py` | Bounded demand history, eligibility, lean candidate selection and payback evidence; no CUDA operations |
| `cuda_runtime/cache.py` | Requested-capacity tracking, compatible serving, explicit native/capture decisions and cache lifecycle counters |
| `cuda_runtime/residency.py` | One shared physical-feasibility authority, reservations, dependency protection and retirement transactions |
| `cuda_runtime/estimates.py` and accounting helpers | Contextual memory forecasts, observed-error feedback and deduplicated physical resources |
| `model/runtime/` | Region registration, semantic compatibility, exact capture inputs, padding/staging and model-derived work features |
| `diagnostics/` | Separately invoked cost preparation and performance measurement |

Use the existing allocation/resource contracts. Remove process-local class
replacement, method monkeypatching, predictor proxies and hiding entries from a
cache dictionary to force native execution. Represent the chosen execution path
explicitly so a retained graph remains visible to ownership and memory accounting
when a request executes natively.

Register which regions participate in economic allocation and which established
regions are protected from optional exchanges. Initially this covers selected and
reward predictors; stable upstream/layout/result regions keep their necessary
existing lifecycle behavior. Generic runtime code must not recognize these regions
by model names, assume two scales, reconstruct model equations or interpret nested
opaque keys. Protect actual dependencies regardless of scheduling participation.

Reconcile with current runtime changes, including shared pools and declared serial
working-set contracts where present. Do not reintroduce an older independent-pool
assumption. Shared pool identity alone does not establish reusable activation lifetime.

## 2. Integrate the lean scheduling contract

Implement one bounded economic policy with these initial tunable defaults:

- Requested demand qualifies after four calls in the last 32 region calls.
- Maintain decaying demand evidence with a characteristic 256-step history.
- Review at most every 32 optimizer steps; unchanged decisions take a cheap exit.
- Consider up to four eligible incoming graphs, ranked by requested frequency and
  then gross serving benefit. Try singles and the first candidate pair.
- Propose victim closures in LRU order. Score complete resulting allocations,
  including lost incumbent service, shared resources and every capture/retirement.
- Examine at most 64 candidate allocations and retain at most three proposals.
  These are per-review computation limits, never lifetime capture limits.
- For each request, compare estimated ordinary compiled execution against the
  compatible replay options, including captured padding. Native is a valid choice.
- Accept only positive net expected savings: future serving savings must cover
  1.25 times capture/retirement costs plus waiting and transition-risk allowances.
  Keep incumbents on ties.
- Start payback with a 256-step horizon; allow stable investment evidence to extend
  it, bounded by the actual remaining training run. Do not count past savings as
  payment for a new capture.

Score serving cost for an allocation by summing recent requested-demand weights
times the cheaper of native execution and its compatible replay options. Include
all affected regions and lost incumbent savings in a replacement. A larger graph
need not serve small requests if native is estimated cheaper, but retaining that
larger graph can still lose the savings previously supplied by a smaller incumbent.
This comparison is intentional; changing the cost model is outside this migration.

Economic regions replace the blanket capture cooldown and recent-larger-victim
veto with this whole-exchange decision. Preserve memory-refusal backoff and
mandatory memory reclamation. Do not layer the retired optional rules on top of
economic admission. Non-economic regions retain their explicitly registered policy.

Preserve the repaired liveness contracts:

1. Crossing admission eligibility wakes the planner even under constant demand.
2. Inventory observation freshness is distinct from changed physical feasibility.
3. A feasibility change can wake revalidation without erasing stable economic
   evidence. Actual infeasibility invalidates that target; material cost, demand,
   incumbent or binding changes invalidate the relevant evidence.
4. Capture opportunity is distinct from replay compatibility. Default to the
   exact adapter-described input. A covering capture is legal only if the adapter
   really materializes the advertised capacity. Never store a smaller capture
   under a larger key.
5. Keep incumbents until a real capture opportunity arrives. Revalidate the whole
   transition then, use its feasible order, and bound pending-plan lifetimes.

No hardcoded checkpoint paths, model widths, region names, emission regimes, GPU
memory fractions or benchmark-specific thresholds. Algorithm constants are named
policy settings. Architecture-specific work features belong in the adapter;
resource sizes come from existing physical accounting and contextual forecasts.

## 3. Port the completed common-path optimizations

These optimizations have already been exercised in the temporary integration.
Transfer them into the production interfaces rather than repeat the investigation.

### Cache resolution

The common hit should record demand, resolve a compatible provider, update access
and ownership metadata, and replay. Cost-based native choice must remain explicit.

- Prepare stable region descriptions at registration or actual binding/configuration
  changes; do not rebuild them twice per predictor call and again at each boundary.
- Maintain the resident metadata index on capture/release/reset rather than enumerate
  all entries repeatedly. Keep strong tensor/owner references out of policy records.
- Reuse cost and compatibility results within their semantic/residency generation.
  Demand history still records requested capacity even when a larger graph serves it.
- Reserve native/staging headroom on genuine fallback paths. If retirement removes
  a proposed serving graph and capture cannot proceed, reserve for the native suffix
  actually chosen. Never continue under a stale replay reservation.

### Completed-step boundary

Always finish required ownership/measurement bookkeeping. Then use inexpensive
checks for pending retirement, memory pressure and a due policy review. Return
before reconstructing descriptions, resource closures or forecast tables otherwise.
A no-op `propose()` call must not rebuild the resident catalog before its due check.

For an actual review, build one primitive planning view and reuse it across candidate
allocations: resource unions, dependencies, phase contexts, cost vectors and
forecasts. Invalidate only on relevant changes. Retain physical revalidation at
execution; cached scoring metadata never authorizes unsafe release.

No new per-step snapshots, GPU synchronization, component timers, probability
transfers or calibration pauses. Reuse existing host route metadata and safety
observations. Consolidate completion-time reclamation through one coordinator.

## 4. Integrate shared memory correctness

Carry the repaired feasibility behavior into the existing manager rather than
maintain a parallel experimental manager:

- Separate retained graph residency, capture transient peak, staging and remaining
  forward/backward/optimizer requirements. Do not double-charge the same workspace.
- Check the complete proposed victim closure and capture sequence before optional
  destructive retirement. Preserve compatible service on a denied proposal.
- Protect current-step autograd owners, retained backward and borrowed producers.
  Optional allocation cannot evict protected fixed regions; mandatory reclamation
  may reclaim genuinely idle resources according to the existing safety contract.
- Credit shared storage/pools once. Verify actual post-release availability; logical
  deletion and estimated bytes are not proof that memory was freed.
- Propagate observed underestimation to related unseen shapes within appropriate
  semantic/execution/storage contexts. Preserve exact measurements and reassess
  remaining-step headroom after successful capture reveals its retained cost.
- Keep bounded refusal memoization, meaningful-change wakeups and explicit truncated
  order-search outcomes. Do not retry an unchanged impossible exchange every step.
- Actual CUDA OOM propagates. No silent workload reduction, skipped optimization
  steps, replay disabling, permanent shape bans or lifetime capture caps.

Unseen workspace requirements and fragmentation remain uncertainty. This is a
practical measured planner, not a proof that every future allocation fits.

## 5. Preserve frozen estimates; separate future calibration research

Keep the accepted cost model and work features unchanged during migration so
execution changes remain distinguishable from estimate changes. Lean scheduling
uses execution/capture/retirement cost estimates. Keep preparation separate from
training and retain the minimal protocol: one representative capacity
for selected and reward, native/replay timing, and at most four predictor captures
in total including initial and repeated captures. Use existing whole-capture and
retirement accounting; do not invent costly component VRAM instrumentation.

Provide a small reusable artifact with measured values, units, capacity, work
features and configuration/device/backend identity. Validate finite values and
required coverage before enabling economic scheduling. Reuse compatible artifacts;
a seed change alone does not require recalibration. Missing estimates must not
silently become zero costs or silently select a different policy. Supply a clear
setup error and the explicit preparation command when required inputs are absent.

Do not turn calibration into an automatic training preflight or run measurements
inside optimizer steps. Native/replay extrapolation is an estimate; retain its
provenance and avoid pretending every rejected replay alternative was measured.
Keep configuration small and validate it once at setup.

Additional capacity anchors, improved scaling models and comparisons of predicted
versus measured padding cost belong to a separate, explicitly requested study.
Do not add them to migration validation. Fix concrete accounting or interface bugs
if discovered; uncertainty in an extrapolated estimate is not by itself such a bug.

## 6. Preserve lightweight decision telemetry

Port the existing bounded counters/aggregates through the telemetry interface:

- No compatible resident graph.
- Compatible graph deliberately bypassed by estimated cost.
- Replay ineligibility or initial memory measurement.
- A relevant deferred/refused capture or replacement, with its concrete reason.

Keep execution and admission reasons distinct. A coverage miss is not automatically
a memory refusal, and eligibility alone does not mean a proposal is pending.
Aggregate requested/served capacities, chosen providers and applicable decisions;
detailed records remain confined to explicit profiling. Do not add synchronization,
component timers or per-step memory snapshots.

The completed native-choice investigation is sufficient for migration. Preserve
its explanatory capability without requiring another optimality study or treating
residual native counts as a failure criterion.

## 7. Finish implementation, verify, then perform one performance check

Complete consolidation and cleanup before final checks. Reuse completed numerical
and adversarial evidence; add only focused regression coverage for the production
integration. Do not retain obsolete wrapper-specific tests or rerun broad matrices.

Run only controls needed to verify changed production interfaces; reuse existing
coverage where it still exercises the same implementation. Relevant contracts are:

- Eligibility wakeup; unchanged-inventory and changed-feasibility payback behavior;
  refusal invalidation; exact capture versus covering replay.
- Explicit native choice while the unused resident graph remains accounted for;
  no-op boundary/hit paths avoid rebuilding unchanged planning state.
- Shared/dependent owner protection, complete-step reservation, actual release
  verification and post-capture suffix reconciliation through production interfaces.
- For changed capture/staging/autograd interfaces, one small compiled hierarchy
  reused for output/gradient/own-gradient optimizer,
  `grad=None`, RNG, reuse and shape/capture/retirement transition checks. Keep BF16
  tolerances explicit. No architecture/fusion sweep or repeated compilation.

After correctness, perform **at most one production integration performance check**.
The completed temporary-runtime check is the comparison reference, not proof that
new production wiring is correct. If a representative production check already
covers the final implementation, reuse it. Otherwise use the **256D FiLM learned
checkpoint**, with saved B16/T16384/G3, dedup/ceiling and other settings, LR0 with full forward/backward
and optimizer work. Do not launch full training, rerun reference arms or sweep
parameters. Compare against saved results.

Use the saved common-path protocol: 200 warmup, 800 clean measured steps, an
optional short trace, then 200 final clean timing steps. Report the two clean
windows separately; the final window sees later data. Do not extend the run with
additional alternatives or timing sweeps. The scheduler horizon must represent a
continuing training run and include the diagnostic interval: do not end its horizon at step 1000 and then
claim steps 1001 onward measured active planning. Record the chosen horizon,
actual review/decision counts and whether traced steps performed any search.

Collect existing native-reason aggregates during that same run to detect integration
regressions. Keep estimates frozen. No extra native-versus-replay timing experiments,
calibration expansion or requirement to prove each decision optimal.

Report mean/median/P95 with their wall/event definitions, GPU utilization, allocated
and reserved peaks, startup and late timing, compilation, per-region hits/captures/
evictions/refusals, scheduler CPU/review cost and native-reason breakdown. Inclusive
CPU scopes overlap GPU work; do not sum them into an asserted speedup. Different
trace windows cannot isolate profiler overhead by subtraction.

## Completion and cleanup

Integration is complete when normal training selects the maintained lean runtime
through explicit configuration without importing `tmp/`, monkeypatching classes,
hiding entries or keeping duplicate experimental execution backends. Remove
superseded production paths and obsolete implementation-specific tests after their
replacements pass focused checks. The subsequent cleanup instruction authorized deleting the broader-search prototype
and temporary checks; preserve relevant raw verification evidence.

Update `cuda_runtime/README.md` and relevant adapter/profiling usage documentation
with the actual contracts, calibration workflow and telemetry. Put performance and
validation outcomes in `docs/reports/`; READMEs remain navigation/inventory/usage.
Completion requires preserved scheduling decisions under the same metadata and
estimates, safe production lifecycle behavior, and no material integration-induced
performance regression in the focused check. It does not require zero native
execution, universal replay coverage or a newly optimized estimator. Report concrete
remaining bugs and untested integration coverage separately from estimate uncertainty.
No further simulation campaign or full training launch is part of completion.
