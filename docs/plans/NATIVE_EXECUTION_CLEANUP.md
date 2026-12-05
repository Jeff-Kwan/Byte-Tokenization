# Native-execution repository cleanup

Status: implemented and verified on 2026-12-05. See the
[completion report](../reports/NATIVE_EXECUTION_CLEANUP.md). The sections below
preserve the approved implementation specification.

## Target

Use the existing native-variable hierarchy path as the behavioral baseline:
compiled pooling, coarse backbone, fusion, byte decoder and reward execution,
with 128-token coarse-capacity alignment. Retain fixed-shape replay for the
encoder/gate, pooling preparation, policy/layout and joint loss. Preserve compiled
baselines and their eligible full-step replay.

Remove variable-shape graph providers, economic allocation, residency forecasting,
calibration and their configuration/test/diagnostic branches. Do not retain an
alternative scheduler, a dormant implementation, or a new general executor.
The exported standalone subsystem has already been downloaded and deleted from
this working tree; do not recreate it or import it back.

This changes execution support, not model mathematics. Preserve:

- G2 by default, configurable G, no deduplication, one differentiable NTP route
  and the existing packed no-grad reward routes.
- Current native ordering: selected NTP first, then packed rewards. Do not carry
  reward-first shared-provider ordering into this path.
- Per-window emission/confidence penalties, REINFORCE, optional dense/low-rank
  latent NTP, and the 50% ceiling with padded rejected rows and existing masks.
- RNG consumption, eligible positions, loss denominators, stop-grad boundaries,
  `grad=None` participation, parameter names and optimizer groups.
- Variable widths, layer counts, fusion choices, supported mixers, checkpoint
  loading, deterministic validation and the two consolidated analysis probes.
- Existing explicit microbatch behavior; no automatic reduction of B, T or G.

## 1. Make native execution the only hierarchy training route

Start with `model/runtime/execution.py`, `native_variable.py` and
`routed_execution.py`.

- Construct the native hierarchy adapter directly. Remove `shared_pool_eligible`,
  the `shared_downstream` constructor argument and scheduled-backbone dispatch.
  Keep the existing baseline and ordinary evaluation/reference paths.
- Remove `_shared_predictors`, per-route metadata appended solely for shared
  providers, and reward-first dispatch from `routed_execution.py`. Keep the sole
  asynchronous metadata transfer, shared pooling preparation, ceiling padding,
  cost assembly and latent-loss handling used by native training.
- Remove the meaningless `downstream = None` placeholder once its callers are
  gone. Keep current module names initially; a broad naming migration adds no
  functional value to this cleanup.
- Remove scheduler/cost setup from `experiments/tools/experiment.py`. Where the
  per-model execution-config copies exist only to attach different cost files,
  collapse them; preserve independently needed per-model configuration.

Delete once callers have been removed:

| File | Removed responsibility |
| --- | --- |
| `model/runtime/backbone_graph.py` | Scheduled hierarchy coordinator and reward graphs |
| `model/runtime/shared_downstream.py` | Shared variable-bucket training/reward providers |
| `model/runtime/residency_adapter.py` | Model registration with residency/economics |
| `model/runtime/replay_costs.py` | Predictor work estimates and cost-artifact validation |
| `experiments/tools/replay_costs.py` | Cost-cache lookup and calibration subprocess |
| `diagnostics/replay_costs.py` | Offline cost preparation |

Risk: the routed path carries objective and masking semantics alongside provider
dispatch. Delete only provider-specific branches; do not rewrite route math.

## 2. Reduce fixed replay to a small exact-key cache

Native training still imports `ReplayCache` from the large runtime, so deleting
the scheduler files first would break its fixed regions.

- In `model/runtime/region_graph.py`, keep `EncoderGateRegion`,
  `PreparationRegion`, `UpstreamGraphs`, `ResultRegion`, `ResultGraphs`,
  `capture_region`, and attention resource helpers. Delete `SelectedGraphs` and
  `SelectedRegion` after removing their scheduled/calibration callers.
- Replace `cuda_runtime/cache.py` with exact-signature lookup, small admission
  bookkeeping, capture/replay counters and explicit clear. No compatible-capacity
  search, economic decisions, quotas, eviction proposals, reservation callbacks
  or dependency-closure planner.
- Initially preserve fixed-region admission timing: two-in-32 for upstream and
  policy regions, four-in-32 for results, and their existing 64-call cooldown.
  These require only a small local counter/history helper, not the economic
  policy module. Do not combine deletion with an admission-performance experiment.
- Preserve full signatures: device, dtype, shape, stride, gradient participation,
  policy/loss semantics and borrowed producer identity where required. A fixed
  byte length does not imply one universal graph: semantic variants still matter.
- Retain exact variants for the runtime's lifetime as the current native path
  does. Remove unused `max_shapes`/replacement machinery rather than introducing
  a permanent capture cap. Release all variants at runtime shutdown after safe
  completion. Native execution remains available before admission and whenever
  fixed replay is ineligible.
- Keep `UpstreamGraphs` preparation separate from the encoder: merging them can
  turn unused pooling parameter gradients from `None` into zero and change AdamW.

Then delete `cuda_runtime/allocation.py`, `residency.py`, `estimates.py` and
`replay_policy.py`. Remove their telemetry and callers, not just imports.

Risk: simplifying cache bookkeeping must not simplify away buffer validity or
autograd ownership. Cache eviction policy and replay safety are different jobs.

## 3. Trim capture infrastructure without replacing its working mathematics

Keep `compile.py`, `backend_lifetime.py`, `staging.py`, fixed capture helpers and
`OwnedReplay`. Preserve the native adapter's completion event, producer binding
checks, parameter-only backward support, retained-backward protection, returned
gradient isolation and attention-resource retention.

- Remove `PoolLease`, `_PoolBackward` and shared-provider hooks from
  `lifetime.py`; retain the ordinary producer/consumer ownership chain.
- Remove shared cross-bucket cotangent banks, lease registration, and externally
  coordinated shared-capture parameters from `capture.py` after checking their
  remaining callers. Keep the forward/backward pair's own graph pool, stream
  ordering, participation detection and private cotangents.
- Simplify `TrainingEntry`/`ForwardEntry` in `regions.py` to actual capture and
  retained-resource needs. Delete residency-only `inventory()` plumbing and
  `Allocation`/`Resources` records when no remaining consumer needs them; then
  delete `spec.py`. Strong references that protect live resources must remain.
- Remove capture-closure tensor discovery only if its last consumer was residency
  accounting. Keep ordinary graph handles and diagnostic data still in use.
- In `accounting.py`, remove cache-footprint/storage-dedup code once its scheduled
  consumers are gone. Keep `private_pool_reserved` for existing diagnostics.
  Keep `memory_metrics.py` and `utilization.py` where telemetry uses them.
- Do not opportunistically replace the custom capture/autograd implementation,
  drop backend lifetime guards or rewrite compilation in this cleanup.

There will still be CUDA graph memory for fixed regions. Removing adaptive
headroom planning is appropriate because its variable providers are removed;
this is not a claim that arbitrary model/batch configurations cannot OOM.

## 4. Remove the configuration and launcher surface

Update `experiments/tools/config.py`, model construction where necessary, all
maintained config presets, queue preparation and launcher arguments together.

- Remove `native_variable_regions` as an opt-in switch: native-variable behavior
  is now the hierarchy training default, not one of two backends.
- Remove hierarchy replay flags (`cuda_graph_backbone`, `cuda_graph_selected`,
  `cuda_graph_reward`), cost paths/horizons, reward capture admission/row bucketing,
  replay-cost directory options and economic diagnostic switches.
- Remove the scheduler's configurable coarse bucket field from new configs; keep
  the existing native 128-token alignment in one place. Do not let old 1024-token
  scheduling settings silently alter new native training.
- Retain baseline-specific whole-model compilation/full-step replay settings and
  genuine compile/reference controls. Do not classify these as retired replay.
- Keep old saved models loadable through one explicit list of ignored retired
  execution fields at the existing normalization boundary. Do not allow arbitrary
  unknown fields or preserve the deleted backend through compatibility wrappers.
  Newly saved configs contain only supported fields. A resumed old run uses the
  new runtime and records that fact; its historical execution path is not restored.
- Stop freezing calibration diagnostics into new training snapshots. Preserve
  existing frozen runs, checkpoints and configs without rewriting them.

Expected benefit: training cannot request calibration or scheduling accidentally,
and baseline/hierarchy selection no longer depends on contradictory replay flags.

## 5. Keep useful diagnostics and remove scheduler-specific reporting

- Retain one timing/profiling command, one directly invoked load stress command,
  and optional capture journaling for fixed graphs.
- In `diagnostics/measure_training.py`, remove cost/horizon/separate-provider
  options, native-reason economics, inventory preparation and “all variable
  regions replaying” readiness checks. Warmup ends by requested step count, not
  scheduler convergence. Preserve checkpoint/RNG loading, LR0 full training work,
  final timing windows and separate detailed profiling.
- Trim setup/training instrumentation that references retired providers. Keep
  compiler/setup time, timing distributions, utilization and physical memory
  measurements. Do not introduce new snapshots or synchronization on normal steps.
- In training telemetry, retain losses, emissions, latent loss, step time, VRAM,
  actual/padded token volumes, ceiling events and real fixed-region capture/hit
  counters. Remove allocation/eviction/refusal/native-bypass reason tables and
  synthetic selected/reward replay counters that are always zero.
- Delete obsolete replay-cost caches only under the known generated cost-cache
  path, after ensuring no worker is using it. Keep compiler caches, datasets,
  checkpoints, run evidence and captured investigation reports.

## 6. Replace obsolete tests with coverage of the retained path

Delete `test_allocation.py`, `test_replay_policy.py`, `test_residency.py`,
`test_replay_costs.py` and `test_shared_pool.py` once their production features are
removed. Move any still-relevant ordinary ownership regression into
`test_execution_contracts.py`; do not keep dead implementations to satisfy tests.
Remove shared/scheduled cases from latent-NTP, queue, telemetry and diagnostic
tests. Keep all independent mathematical tests.

Minimal validation after implementation:

1. CPU: old-config loading/new-config serialization, native default wiring,
   exact-key cache admission and semantic separation, borrowing and overwrite
   protection, preserved objective/ceiling/latent contracts. Assert that normal
   setup has no calibration subprocess or retired module dependency.
2. Rewrite the existing single-model GPU workflow to construct `TrainingExecution`
   in native mode directly. Use one compiled hierarchy at G2 and the existing
   eager reference. Reuse it for outputs/losses, parameter/input gradients,
   optimizer participation, fixed replay reuse, checkpoint and inference checks.
3. On that same model, use a short predefined emission sequence crossing a
   128-token capacity boundary, plus zero/one-patch and ceiling-rejected windows.
   Check finiteness, masking, latent participation and static buffer lifetime.
   Do not add a fusion/width/group-size matrix or full-capacity sweep.
4. BF16 requires finite losses and broadly matching per-module gradients;
   near-zero-gradient AdamW noise is not a bitwise optimizer gate. Verify exact
   `grad=None` participation and use tiny FP32 controls for exact algebra where
   appropriate.

Reuse the current suite deadlines: CPU under one minute, the one GPU workflow
under ten minutes including compilation. Run once after edits are complete; no
reruns for documentation-only changes. Performance benchmarking is not a default
gate for deletion: if a concrete runtime change needs measurement, use one short
native before/after case after correctness. No training launch is part of this
cleanup.

## 7. Documentation and completion

- Update root, CUDA runtime, model runtime, experiments/tools, configs,
  diagnostics, tests and cache READMEs with only current navigation and usage.
- Update `IMPLEMENTATION_REFERENCE.md` to describe native variable regions plus
  fixed replay. Mark scheduler/shared-provider reports as historical; preserve
  their evidence rather than rewriting conclusions as if obtained under native
  execution. Remove retired scheduler plans from the active-plan inventory or
  clearly label them retired.
- Remove stale docstrings claiming adaptive replacement in fixed regions and
  obsolete TODOs/imports/helpers exposed by these deletions. Avoid unrelated
  mathematical or cosmetic refactors.
- Audit maintained imports, CLI help, presets, launchers and tests for retired
  names. Historical reports and saved run sources are legitimate remaining
  references, not reasons to keep code.
- Clean temporary development files, record verification and any remaining
  uncertainty in a short report, and review the final diff. Preserve unrelated
  in-progress work already present in this checkout.

Done means one native hierarchy training path, the existing baseline path,
small fixed-region replay support, no variable-graph scheduler/calibration import
chain, readable old checkpoints, and passing focused CPU/GPU coverage. It does
not mean eliminating all CUDA graphs or deleting useful analysis/telemetry.
