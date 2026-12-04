# Integration cleanup

2026-12-04. This cleanup targets migration/integration scaffolding; model math,
objectives, batch/context/G, cost estimates and scheduler decisions are unchanged.
Running jobs and their frozen source were not modified.

## Production changes

- Shared capture recipes now carry validated inputs/bindings directly. One input
  builder defines their key; unused mask shape/stride fields and reconstruction
  after exchange authorization are removed. Layout validation still precedes
  authorization, and incompatible recipes preserve compatible service.
- Shared training and offline preparation use `capture_region`, including its
  attention-resource retention. Duplicate resource assignment and lease registration
  are removed; the same full forward/backward capture implementation remains.
- Training and forward caches use their entry's `inventory` method directly,
  replacing two identical model-adapter wrappers.
- Reward-cache capacities come from existing cache allocations instead of a
  separately maintained shape dictionary. A single-use reservation wrapper and
  unused shared-request arguments are removed.
- Adapter/resource preparation and capacity telemetry use the model's existing
  coarse-padding default instead of repeating a literal alignment throughout
  runtime code. The resulting padding is unchanged.
- `PoolLease` owns its cotangent bank from construction. Capture no longer creates
  this field dynamically. Serialization, last-owner release, private gradient
  copies and retained-backward guards remain.
- Offline preparation removes an always-identical required-binding snapshot and
  reuses its attention-resource helper. An unused allocator query is removed.

Admission, refusal backoff, dependency protection, capture trimming, physical
release verification and complete-step headroom remain enabled. No alternate
scheduler, compatibility shim or performance workaround was added.

## Test cleanup

Removed the separate `test_shared_execution_selection.py` and
`test_replay_cost_preparation.py` files. Fixed-batch eligibility/producer ordering
now sit with execution contracts; sampled-input leaf/gradient requirements sit
with artifact compatibility; compact inventory is checked with telemetry.

Removed tests of parser plumbing, diagnostic override forwarding, historical
five-run preset values, mocked profiler/CUDA-hook setup, duplicate gapped staging,
the separate G5 phase-history fixture, exact trim call lists, and overlapping
fresh-pool/marginal fixtures. The remaining shared-pool check covers the combined
G3 phase order; the pool-origin check retains replacement/stream/retirement safety.

Native mathematical references, per-parameter GPU gradient/optimizer comparisons,
artifact identity, buffer lifetime, borrowing, refusal and memory-accounting
regressions remain. The existing single compiled GPU workflow was not expanded.

## Verification

One focused CPU invocation passed **59 tests in 8.02 seconds**, covering allocation,
shared-pool ownership/accounting, execution contracts, replay costs, telemetry,
policy layout and profiling arithmetic. Syntax and whitespace checks passed.

[Raw log](../../runs/verification/integration-cleanup-20261204/cpu.log),
[JUnit results](../../runs/verification/integration-cleanup-20261204/cpu.xml),
[source identity and scope](../../runs/verification/integration-cleanup-20261204/source.json).

That initial side review ran no GPU checks. Its CPU evidence alone did not
establish CUDA numerical or optimizer equivalence. The subsequent repository-wide
verification is recorded below. No new performance comparison is claimed.

## Repository-wide finishing pass

- Removed unused per-region boundary methods and retirement aliases. The hierarchy
  coordinator remains the single owner of completed-step retirement.
- Removed unread allocation request bookkeeping, an unused serving-cost local and
  the discarded admission-only scan in `ResidencyManager.trim`, including its
  adapter/offline pass-through argument. Execution decisions are unchanged.
- Reviewed runtime ownership, pool-origin accounting, refusal context, shared
  dispatch and artifact setup without finding another confirmed algorithmic bug.
- Updated current/completed training references and distinguished historical
  runtime evidence from the maintained implementation. READMEs retain navigation,
  inventory and usage; explanations and outcomes stay in reports.
- Removed generated notebook backups. Compiler/backend caches are stored under
  `cache/`; old generated compiler paths use a compatibility link rather than
  recreating cache contents in `tmp/`. Run evidence and checkpoints are preserved.

The final CPU/GPU suites use the maintained bounded runner. GPU coverage reuses
one compiled hierarchy for both separate and shared predictors, with independent
native output, gradient and optimizer comparisons plus replay/lifetime checks.


## Final full-suite verification

`.venv/bin/python -B -m tests.check all` completed successfully on the maintained
source, using PyTorch 2.15.0+cu132 and the RTX 5090, with
`TORCH_CUBLAS_WORKSPACE_CACHE=0`. No additional GPU workload or benchmark ran.

| Suite | Passed | Failed / skipped | Runner wall time | Deadline |
| --- | ---: | ---: | ---: | ---: |
| CPU | 149 | 0 / 0 | 16.13 s | 60 s |
| GPU | 9 | 0 / 0 | 490.23 s | 600 s |

GPU time includes cold compilation, collection and teardown. The single compiled
hierarchy completed all 20 separate-predictor and 17 shared-provider steps, with
per-parameter gradient/optimizer and exact None-gradient participation checks,
reward-copy survival, full forward/backward providers, bucket transitions,
retirement, causal inference, serialization and native CUDA controls.
The largest recorded module-relative gradient norm error was 1.72%; the largest
moment norm error was 1.24%, within the existing BF16 tolerances. Gate and pooling
gradient errors were 0.0125% and 1.28%, respectively. This is numerical agreement
for the tested workflow, not bitwise equivalence or a universal capacity guarantee.

The run emitted two instances of PyTorch's `create_block_mask(_compile=...)`
deprecation warning and Triton's notice about its future FP-fusion default. Neither
was suppressed. Current supported behavior remains unchanged; no correctness
failure was reported.

Evidence: [CPU summary](../../runs/checks/20261204T143142.850794Z-cpu/report.json),
[GPU summary](../../runs/checks/20261204T143158.992484Z-gpu/report.json),
[GPU log](../../runs/checks/20261204T143158.992484Z-gpu/check.log),
[per-module results](../../runs/checks/20261204T143158.992484Z-gpu/workflow-report.json).
At that checkpoint, subsequent edits only recorded these results. The follow-up
below changes admission defaults and has its own focused verification.

## Follow-up: remove implicit replay quotas

The shared provider inherited `coarse_graph_cache=4`, so a fifth graph required
replacement even with available physical memory. Separate reward replay also
inherited a graph-count quota and a fixed 16 GiB cache budget. These were local
quotas in addition to the shared residency manager, not measured hardware limits.

Training now supplies no count or per-region byte quota. Encoder, pooling
preparation, layout and result replay also default to memory-managed residency.
The three quota CLI options and maintained preset fields are removed; loading
historical JSON discards those fields. Existing explicit replay flags control
whether replay is enabled. Lower-level explicitly bounded diagnostic controls
retain their tested quota/retirement APIs; normal training does not use them.

Four-in-32 economic admission, payback estimates, bounded host search/history,
memory-refusal backoff, compatible replay, shared accounting, capture transients,
complete-step headroom and protected dependency retirement are preserved. No
lifetime training capture cap was found. The four-capture offline preparation
allowance limits that command's measurement work, not training residency.

Focused CPU verification: **100 passed in 8.74 seconds**, covering allocation,
residency, queue/config loading, policy layout, shared pools, replay costs,
execution contracts and replay policy. New controls cover a proposed seventh
graph without forced retirement, physical-headroom rejection despite no count
cap, stable-region admission beyond six graphs, and historical quota fields not
reaching the training adapter.

CUDA was explicitly hidden during these checks. No GPU check, performance test,
training restart or modification of the running job's frozen source was made.
Its existing four-graph cap therefore remains until that job ends. GPU behavior
with the new memory-managed defaults remains to be verified; no speedup is claimed.
