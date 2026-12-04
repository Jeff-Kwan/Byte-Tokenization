# Implementation and workflow reference

Detailed interface contracts, methodology and measurement interpretation, moved
from directory READMEs. READMEs retain navigation, functional inventories and
entrypoint usage. This reference records no new measurements or verification.

## Environment and training protocol

### Environment and commands

Run from the repository root with `.venv/bin/python`. The current runtime is
PyTorch 2.15.0+cu132. Keep `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero; enabling
the legacy stream cache restores unsafe workspace behavior.

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/example
```

Use saved configs for exact model/training settings. Current hierarchy training
uses one byte-NTP gradient route and sampled no-grad reward routes. Exact
per-window deduplication is configurable. With dedup off and fixed batches,
reward forwards reuse full-training providers in one shared downstream pool,
copying costs before NTP. Model, objective and execution code share one
mathematical implementation. Validation uses deterministic p>=0.5 emissions by
default, fixed B/T with masked right padding, and real-byte-weighted NLL.

Normal training is asynchronous, with logs every 200 steps plus first/final and
rolling checkpoints every 1,000. Profiling and load diagnostics run only when
called directly. Use focused correctness checks before performance comparisons;
large compiler/stress checks are not routine training requirements.

### Compute ceiling and data filtering

Current PG19 hierarchy presets use a 50% sampled emission ceiling. If any route
exceeds the ceiling, only that window's trajectory group skips downstream
prediction and REINFORCE; its per-window probability-squared penalty still trains
the gate and encoder. Selected NTP keeps the full batch using zero-emission dummy
rows with zero prediction loss. Reward rows use the same padding when dedup is
off; with dedup on they are omitted. An entirely rejected batch skips prediction.
Other windows continue. Validation evaluates every window.
This is a practical compute failsafe, recommended above the normal compression
operating point. Adjust `--emission-ceiling`, or set it to `none` at the risk of
spurious dense routes exhausting VRAM. It does not replace residency planning.

Within-book training filters entirely NUL windows; mixed corruption remains.
Filtering records exclusions without changing corpus bytes or validation.
Use training data for fitting and held-out validation for model selection. Keep
all datasets and generated results out of Git.

## CUDA runtime contracts

### Model integration

- Keep model methods authoritative. `CompiledMethod('compute')(module, x)` compiles
  the actual method; execution infrastructure must not reconstruct its equations.
- Prepare masks and position resources outside capture. Retain the actual tensors
  used by a graph, including older resources after module buffers grow.
- Capture keys describe device, dtype, layouts, gradient/autocast modes, semantic
  options and borrowed producer bindings. Keys and policy records retain no owners.
- `Allocation` gives capacity, semantic measurement context and upcoming staging
  bytes. Adapters supply memory features, including products such as rows × length.
- `Resources` declares owners, producer dependencies, retained tensors, private
  pools and shared model storage. Shared storage/pools count once.
- Register cooperating caches with one `ResidencyManager` per serialized pipeline
  on one device. Concurrent optimizer steps and nested capture measurements are
  unsupported.
- Describe/observe the requested capacity before compatible selection. Reserve
  before large gather/pad/staging allocations and include remaining backward and
  optimizer work. Denied admission must preserve available compatible service.

`ReplayAllocation` registers regions that use economics and protects the other
registered regions from optional exchanges. Initially the hierarchy adapter selects
its NTP and reward predictors. Region names and work features remain adapter data;
the generic scheduler does not interpret model equations or nested keys.

### One economic scheduling policy

`EconomicPolicy` uses four-in-32 requested-call admission, decaying demand with a
256-step characteristic history, and reviews at most every 32 optimizer steps.
It considers up to four incoming candidates, singles and their first pair, up to
64 allocations and a three-plan shortlist. These bound review work, not lifetime
captures. Victim candidates follow actual replay recency, including compatible
service by a larger graph.

Score each complete allocation using the cheaper of estimated native execution
and compatible replay, including padding. An exchange must cover lost incumbent
service, capture/retirement cost with a 1.25 margin, waiting and transition risk.
Ties keep incumbents. Stable evidence can extend the initial 256-step payback
horizon, bounded by the remaining run. No blanket capture cooldown or recent-large-
victim veto applies to economic regions. `Demand` remains the small repeated-hit,
cooldown/LRU tracker for explicitly non-economic fixed regions; encoder/preparation/layout
admission uses two hits, joint-loss admission uses four, and their capture cooldown
is 64 region calls.

Eligibility changes wake review. Identical inventory observations do not erase
payback evidence; physical feasibility changes can wake revalidation separately.
Capture opportunity requires the adapter's actual advertised inputs, which is
stricter than replay compatibility. Incumbents remain until such an opportunity
arrives and its entire transition is physically revalidated. Native execution is
an explicit result: bypassed graphs remain visible to accounting and ownership.
There are no hidden entries, runtime monkeypatches, alternative legacy scheduler,
permanent shape bans or lifetime capture caps.

Stable metadata and serving calculations are reused while their bindings and
resident identities remain unchanged. No-op boundaries exit before reconstructing
planning state. Forecast memoization is confined to a read-only review; it cannot
authorize release or replace physical execution checks. Scoring adds no component
GPU timers, device transfers, synchronization or per-step snapshots.

### Frozen cost setup

Hierarchy replay requires an offline JSON artifact through `--replay-costs PATH`.
`--replay-horizon STEPS` gives the remaining optimizer-step investment horizon;
omitting it uses configured training steps. Diagnostic windows must end before
that horizon. Saved JSON configs use `replay_costs` and `replay_horizon` fields.
There is no policy selector or automatic training calibration.

Prepare inputs separately using
[`profiling.replay_costs.prepare_costs`](../../profiling/replay_costs.py), passing real
packed selected/reward `PredictorInputs`. The callable uses one representative
capacity per region and at most four predictor captures, including repeated
captures. It measures selected forward/backward, no-grad reward forward and whole
capture/retirement transactions. It is an offline Python API, not a training hook.
Do not use a partial artifact as complete scheduling input. The adapter validates
required finite, nonnegative millisecond anchors and exact recorded model/execution/
device/backend identity. Partial artifacts or incompatible parameter shapes, work
features, attention/fusion options, Torch/CUDA versions or backend settings fail
setup rather than inventing free costs or selecting a different scheduler.

Reuse anchors only with compatible architecture, work features, device and backend.
A seed change alone does not require recalibration. Cost extrapolation is frozen
for a run; improving its model is separate from changing scheduler behavior.

For fixed-batch shared providers, use
`profiling.replay_costs --execution-protocol reward-first-shared-training-v1`
or `prepare_shared_costs(model, selected)`. One full-training entry supplies
forward-plus-copy reward costs and forward/backward NTP costs, with two captures
inside the same four-capture budget. Separate and shared artifacts are not
interchangeable.

### Lifetimes and memory safety

Call `manager.begin_step()` once per optimizer step, or `begin_chunk()` for each
explicit microbatch. The latter preserves pins and observations across chunks.
After backward, optimizer update and release of temporary results, call
`manager.end_step()` followed by `manager.finish_counts()` once. This coordinates
fixed-region count retirement and the economic review. Model adapters expose this
through `TrainingExecution.finish_step()`.

Retirement protects active autograd owners, current service and producer
dependencies. Release callbacks drop entries and adapter-held references; the
coordinator quiesces, collects and verifies actual physical availability.
Dictionary deletion or estimated bytes are not proof that a shared pool was freed.
Local count and pressure retirement use the same transaction. Mandatory pressure
reclamation remains separate from optional economic approval.

Use `OutputRegistry` to publish/borrow persistent outputs. Include binding identity
in consumer keys and validate borrowed inputs before staging writes. Pointer
equality alone is insufficient, especially for empty storage. Private backward
cotangents must survive replay-buffer reuse; preserve `grad=None` participation.
Forward-only replay also reuses outputs, so copy results that must outlive a call.
Reset requires caller-established quiescence and does not synchronize by itself.

Memory planning distinguishes retained graph residency, capture transients, staging
and remaining-step requirements. Ordinary allocator reserve can be reused;
graph-private slack is not interchangeable with it. Preview complete dependency
closures and a phase-feasible capture order before optional destruction. Revalidate
before release, measure actual availability afterward and reconcile the suffix
after capture reveals its retained cost. Refusals have meaningful-change/backoff
handling rather than unconditional retries. They are scoped to the complete
target allocation, first capture and active/completed planning context; a refused
larger exchange does not block a feasible smaller exchange.

Forecasts use current/recent contextual evidence, including observed underestimation.
No-grad and backward phases remain separate. `serial_working_set=True` is valid only
when repeated calls reuse one live workspace, earlier results are consumed/copied,
and at most one differentiable call survives to backward. Independently retained
outputs must be accounted separately. Shared pool identity alone establishes no
such lifetime contract. Exact/nearby evidence and separate native, transient and
retained-footprint error budgets remain intact.

Unknown workspace, backend thresholds and fragmentation remain uncertain. Forecasts
are empirical; ordinary execution may still OOM. Actual failures propagate without
reducing batch/G/precision, skipping optimization or disabling replay. Initial
native memory observation and genuine misses supply safety evidence; there are no
automatic component-cost calibration pauses.

### Shared training providers

One physical cache entry can serve distinct request roles. Adapters supply
role-specific native and replay costs; capture and retirement are charged once
for the provider. `record_request()` records each real invocation,
`serving()` chooses execution without another demand sample, and
`prepare_capture()` consumes a validated training-side opportunity. A no-grad
reward request cannot capture a forward-only substitute for a training provider.
Adapters validate the complete actual input/binding contract before authorizing
an exchange. An incompatible preparation recipe leaves compatible service intact.
Unknown-prefix observations reuse approved exchanges or mature investment evidence;
initial eligibility aggregates role-weighted invocation savings over the remaining
run so missing prefix evidence cannot prevent extended-payback planning. This
permits only an observation, not capture or a shorter payback. An economic
refusal alone is not cached as an unchanged memory observation.

`PoolLease` serializes member forwards and independently copied outputs, then
holds NTP storage through backward, upstream consumers and optimizer submission.
It also protects native NTP and retained backward. Hand off the lease before
producers write shared inputs on another stream. Pool membership is separate from
producer dependencies; individual ownership checks still apply.
Clear shared members through their coordinator so the lease, cotangent bank and
last pool handle are released along with the entries.

The differentiable helper uses public `CUDAGraph` capture and autograd, with one
explicit warmup/capture stream per shared pool. It preserves private parameter
leaves, exact gradient participation, borrowed contracts and private cotangents.
Returned input gradients are copied before native accumulation. The callable
contract is a tensor or flat tuple of tensors; higher-order backward is unsupported.

Trim inactive ordinary allocator cache only after capture approval, before
static staging. Shared captures provide the lease's idempotent trim hook.
Repeated replay, refused admission and ordinary steps do not trim. Capture
investment includes staging, warmup, graph instantiation and physical reconciliation.

Shared accounting uses actual storage/pool unions. Marginal growth evidence is
tagged with its originating physical pool and capture stream and is valid only
while that pool survives retirement in the matching context. Obsolete pool
evidence is pruned after actual inventory changes. Only inactive blocks on
the capture stream receive reuse credit. Standalone evidence applies to a fresh
pool or last-owner exchange. A measured mixed-path remaining-step envelope may
replace the all-native bound only with matching phase/gradient context and
surviving bound producers, including remaining backward/optimizer work.

### Native APIs and checks

Private reservation uses native per-pool counters. Lightweight snapshots and
actual `CUDAGraph.pools()` identities support allocation-event accounting;
outside-pool cotangents are still counted. Forward capture uses one explicit
warmup/capture stream and native graph-entry preparation. Capture journals use
removable lifecycle hooks; replay-end means enqueue, never GPU completion.

Use focused output/gradient/optimizer, ownership and variable-shape controls for
changed interfaces. The shared GPU workflow reuses one compiled hierarchy.
[`diagnostics/`](../../diagnostics/README.md) commands run only when invoked directly;
[`profiling/`](../../profiling/README.md) owns measurement infrastructure. Put temporary
checks in [`tmp/`](../../tmp/README.md), raw evidence in `runs/`, and findings in
[`docs/reports/`](README.md). Algorithm rationale and limitations
are in [the allocation conclusion](ADAPTIVE_REPLAY_ALLOCATION.md).

## Model execution adapters

Do not duplicate model equations here. Preserve sampling/RNG consumption,
multiplicity, gradient participation and producer lifetimes. See
[CUDA runtime contracts](../../cuda_runtime/README.md) for admission, staging,
headroom and safe retirement. Profiling and diagnostics are separate commands.

`routed_execution.py` owns one route layout and cost-restoration flow for native
and replay training, including the metadata transfer, deduplication and ceiling
filtering. Model modules supply the actual prediction and loss computations.
Ceiling rejection keeps selected NTP rows at the original batch size, with
zero-emission masks and zeroed prediction costs/gradients for rejected rows.
Reward rows stay padded when dedup is off and compact away when dedup is on.
Completely rejected batches execute only the gate penalty. Original samples,
loss denominators and sampling RNG are preserved.
Grouped joint-loss replay always receives a boolean activity mask (all true when
no window is rejected), so a ceiling hit changes values rather than the signature.
G1 retains the distinction needed to preserve unused gate gradients as `None`.
`execution.py` supplies `TrainingExecution(model, optimizer, config)` to training,
profiling and diagnostics, with `finish_step()` and `close()` lifecycle methods.
Telemetry is an optional observer; runtime code does not import experiment logging.

Temporary replay experiments and checks belong in [`tmp/`](../../tmp/README.md); maintained adapters must not import scratch code.

### Economic replay setup

`TrainingExecution` constructs the single production `ReplayAllocation` through
`AttentionBackboneGraphs`. The selected NTP and reward predictors participate in
lean economic allocation; encoder, preparation, layout and result regions retain
their fixed-region admission and safe memory-pressure lifecycle. Replay decisions, demand,
payback and physical feasibility live in `cuda_runtime`, not these adapters.

Training imposes no per-region graph-count limit or reward-cache GiB quota.
The former `coarse_graph_cache`, `reward_graph_cache`, and
`reward_graph_cache_gib` saved fields are ignored when loading historical configs;
maintained presets and CLI no longer offer them. Shared accounting, capture
transients, remaining-step headroom and economics determine admission and safe
retirement. Lower-level explicit quotas remain available to scoped diagnostic
controls, with their existing retirement and refusal behavior; training supplies
none. Scheduler search/history bounds limit host bookkeeping, not resident graphs,
and the offline calibration capture allowance does not constrain training.

Configure hierarchy replay with `--replay-costs PATH` (saved JSON `replay_costs`),
pointing to protocol-compatible offline anchors. `--replay-horizon STEPS` (JSON
`replay_horizon`) sets the remaining optimizer-step horizon; otherwise training
uses its configured step count. Missing, partial or incompatible costs fail setup. `artifact_identity(model)` is
shared with offline preparation and records parameter shapes, work features, model
execution options, device and Torch/CUDA/backend settings; validation runs once
during setup. Baseline
whole-step replay does not require predictor anchors.

[`profiling.replay_costs.prepare_costs`](../../profiling/replay_costs.py) prepares
anchors separately from real packed predictor inputs. Training never calibrates
event timings or invents bootstrap costs. `PredictorCosts` keeps the accepted
parameter-linear/global-attention work proxy in the model adapter. Reuse an
artifact only for compatible model features and device/backend settings.

Capture uses exact described inputs; a compatible larger replay is a serving
option, not permission to capture a smaller buffer under a larger key. Native
cost bypass remains explicit while the retained graph stays accounted for.
Sampling, deduplication and ceiling semantics do not depend on execution choice.
Per-region cache counters and allocation native-reason aggregates are exposed by
`stats()` for training telemetry and directly invoked diagnostics. A missing graph
is not automatically a memory refusal. Estimates cannot guarantee every unseen
workspace fits; real OOM propagates without silently changing workload.


### Shared downstream execution

For dedup-off hierarchy training with reward replay, `TrainingExecution` selects
one physical downstream provider family when the configured batching guarantees
one fixed-shape forward per optimizer update. Each reward uses the same full
training provider under no-grad, copies its costs, then training preparation can
capture an admitted bucket before NTP. The pool lease lasts through backward and
optimizer consumption. The next step checks the lease and waits its completion
event before encoder/preparation writes on a changed stream; same-stream
execution adds no synchronization. G remains configurable and sampled trajectories, loss
normalization and penalties are unchanged.

Explicit microbatching into smaller chunks, or possible short book/corpus tails,
select the separate-predictor path at setup and issue one explanation. B/T/G and
batching are preserved. Dedup-on and explicitly disabled reward replay retain
that path as well. This is an execution choice under the same lean scheduler,
not a different objective. Direct diagnostic callers can request
`AttentionBackboneGraphs(..., shared_downstream=False)` for a separate-pool control;
there is no extra training switch.

Shared execution requires a cost artifact declaring
`reward-first-shared-training-v1` with forward-only reward and full-training NTP
anchors for one B-row provider. Prepare it explicitly with
`python -m profiling.replay_costs --config CONFIG --checkpoint WEIGHTS --output COSTS --execution-protocol reward-first-shared-training-v1`.
Separate-predictor batching needs its matching separate artifact; incompatible
protocols fail setup. Calibration is never launched by training.

Telemetry reports one physical selected-provider inventory and distinct
`role_calls`, `role_native`, `role_replays` and `execution_protocol` fields.
Capture counters also distinguish reward-only demand and preparation of a
capacity different from the current NTP request; full capture events retain roles
and the training-preparation context.
Reward calls do not create a second cache inventory. Requests, native bypass and
capture preparation remain separate; preparation adds no sampled demand. The
shared pool's actual storage union, capture stream and surviving owners determine
physical accounting, rather than assuming a member's deletion frees its pool.

## Architecture interfaces

Training objectives belong in `../objective/`; execution adapters and compilation
helpers in `../runtime/`. Changing an activation or projection should change its
actual model method, not introduce another optimized formula.

Local and global attention implement `prepare(length, device)` and
`prepared_resources()`. Replay retains these resources through that interface;
attention types do not inherit from one another for discovery. Pool preparation
returns a tuple in every implementation. Mixers are constructed directly while
preserving projection names and seeded initialization order.

Training route planning, host metadata transfer and selected/reward execution
live in `../runtime/routed_execution.py`; this directory defines the predictor
computations used by both native and replay execution.

Temporary mathematical checks and prototypes belong in [`tmp/`](../../tmp/README.md), not beside maintained architecture modules.

## Objective semantics

The base computes byte losses and `_loss_terms`, then assembles diagnostic
results separately. It also pools completed byte intervals for architecture classes. Trajectory deduplication and cost restoration live in `../runtime/`;
they preserve the intended objective while reducing duplicate execution.

Objectives consume a feature tensor directly. Training uses the selected route's
NTP loss while reporting full-group byte NLL; emission penalties retain the
original window denominator. Route scheduling, metadata transfer and ceiling
execution filtering belong in `../runtime/routed_execution.py`.

Use [`tmp/`](../../tmp/README.md) for one-off objective checks; keep reusable formulas here and persistent correctness controls in `tests/`.

## Model responsibilities

### Boundaries and use

```python
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.runtime.backbone_graph import AttentionBackboneGraphs
from model.objective.routed import routing_loss
```

Architecture and objective methods define the mathematics once. Compilation and
replay call those methods rather than reconstructing formulas. Some architecture
modules use runtime dispatch helpers for optional compilation; ordinary eager
execution remains available. Runtime configuration and step boundaries are owned
by the training caller.

`cuda_runtime/` owns model-independent capture, staging, borrowing, autograd-buffer
ownership, cache scheduling and shared memory residency. It must not import model
implementations. Model adapters supply callables, capacities, resources and
dependencies. Profiling and standalone load diagnostics remain in `profiling/`
and `diagnostics/`; they are not automatic training prerequisites.

When changing an activation, attention module, pool or fusion, edit its actual
architecture method. Change training formulas in `objective/`, and execution
contracts or sharing in `runtime/`. The directory reorganization preserves model
parameter names and state-dictionary checkpoint keys; imports use the new paths.

Keep temporary architecture experiments and checks in [`tmp/`](../../tmp/README.md); maintained model code must not depend on them.

## Profiling API and cost preparation

### Use the same pipeline for another model

Supply the actual setup and complete-step callable. Regions wrap execution
boundaries, not mathematical layer hooks:

```python
from profiling.training import TrainingProfiler

with TrainingProfiler('cuda') as meter:
    with meter.region('model_setup'):
        model, optimizer, batch = build_training_case()  # caller's own setup

    def step():
        optimizer.zero_grad(set_to_none=True)
        with meter.region('forward'):
            loss = model(batch)
        with meter.region('backward'):
            loss.backward()
        with meter.region('optimizer'):
            optimizer.step()
        return loss.detach()

    report, last = meter.measure(step, warmup=20, steps=100, trace_steps=3)
    extra_trace, last = meter.trace(step, steps=2)  # same model, no warmup
    more, last = meter.measure(step, steps=20)     # defaults to zero new warmup
```

Enter the profiler before construction to include it in setup. Pass `started_at`
from the beginning of the driver if imports/launch time should also count.
Without a context manager, setup begins immediately before the first warmup.
Optional `ready()` is a CPU-only predicate evaluated after each setup step;
`state()` returns detached CPU metadata such as replay counters. Neither changes
execution decisions. Context cleanup removes setup observers even on failure.

The caller owns data, autocast, optimizer and runtime step boundaries. Traces and
additional measurements advance optimizer/RNG state; they are not free replays
of identical training updates. Nested compiler/component/stage times overlap;
do not sum them. Setup stage peaks are cumulative device peaks, not exclusive
allocations. Captured working storage can remain reserved without new allocator
events on replay. Missing NVML coverage is unavailable, not zero utilization.

Different configurations still need their own setup; fair resident-VRAM or
compiler-cache A/B comparisons may require isolated processes. Use this same
pipeline per configuration rather than another timing or memory loop.
Historical experiment source is retained only with raw evidence under ignored
`runs/`; it is not maintained execution infrastructure. Keep one-off prototypes
in `tmp/`, raw evidence in `runs/`, and findings in `docs/reports/`.

### Preparing replay cost anchors

Run the separate offline preparation command before enabling economic training:

```bash
.venv/bin/python -m profiling.replay_costs --config CONFIG.json \
  --checkpoint WEIGHTS.pt --output runs/replay-costs.json
```

For fixed-batch, dedup-off shared providers, add
`--execution-protocol reward-first-shared-training-v1`. This prepares one full
training provider and two role anchors: reward forward plus an independent cost
copy, and NTP forward/backward. It uses two captures, within the same four-capture
limit. Its artifact cannot substitute for separate-predictor anchors or vice versa.
Shared inputs retain the selected route's gradient flags during no-grad reward
measurement. `prepare_shared_costs(model, selected)` is the corresponding Python API.

Checkpoint loading is optional; omitting it uses configured seeded initialization.
The command loads one full filtered training batch, prepares the actual encoder,
gate and pooling inputs, samples the full configured G, and applies the configured
ceiling, deduplication and bucket padding. `--batch-index` selects another full
batch in the deterministic shuffled order if this batch has no selected/reward
coarse work. Nothing retries or substitutes smaller B/T/G. An unsuccessful repeated
capture writes an explicitly partial artifact and exits nonzero; training rejects
partial artifacts.

`profiling.replay_costs.prepare_costs` also accepts an isolated model/data setup. It needs no existing cost
file and constructs no scheduler. Supply real packed predictor tensors, capacity
and optional `BufferBinding` producer declarations; do not call it amid a training
step or use guessed timing values to bootstrap scheduling.

```python
import torch
from profiling.replay_costs import PredictorInputs, prepare_costs

# model and tokens come from the usual model factory and filtered training data.
# selected_masks and reward_masks/rows are real sampled packed route inputs.
with torch.autocast('cuda', dtype=torch.bfloat16):
    fine, _ = model.encode_policy_level(0, tokens)
    fine = fine.detach().requires_grad_(True)
    prepared = tuple(x.detach().requires_grad_(x.requires_grad)
                     for x in model.pooling[0].prepare(fine))
selected_rows = torch.arange(tokens.size(0), device=tokens.device)
selected = PredictorInputs(
    capacity=(selected_rows.numel(), tokens.size(1), selected_slots),
    tensors=(tokens, fine, selected_rows, selected_masks, *prepared),
    identity_rows=True)
reward = PredictorInputs(
    capacity=(reward_rows.numel(), tokens.size(1), reward_slots),
    tensors=tuple(x.detach() for x in
                  (tokens, fine, reward_rows, reward_masks, *prepared)))
costs = prepare_costs(model, selected=selected, reward=reward,
                      output='runs/replay-costs.json')
```

Slot capacities must match the actual padded predictor computation. Select one
representative capacity per predictor. Selected timing includes backward; reward
is no-grad forward. Each uses one untimed call then one CUDA-event observation.
Two initial captures plus at most one recapture per predictor enforce the global
four-predictor-capture allowance. Recapture uses shared physical-feasibility and
retirement checks; an unavailable or newly compiling recapture marks the artifact
`partial`, never a complete timing source. No optimizer step or route sampling
runs inside the helper, though it clears gradients. Capture workspace remains
empirical: unknown allocation or CUDA/OOM errors propagate without lowering B/G.

The returned/exported artifact records units in field names, capacities, native/
replay observations, capture/retirement scope and the canonical model/device/backend
identity checked by training. The command also records normalized configuration,
source windows, sampled counts and config/checkpoint provenance. Existing files are never overwritten. There is
no automatic calibration, preflight or online component timing. Preparation is
separate from training; real failures and partial measurements remain explicit.

## Diagnostic execution and metric scopes

### Training timing and memory

From the repository root, using a saved training configuration:

```bash
.venv/bin/python -m diagnostics.measure_training --config configs/pg19-comparison-256d-film.json --warmup 20 --steps 100 --output runs/timing-hierarchy
.venv/bin/python -m diagnostics.measure_training --config configs/pg19-comparison-256d-baseline-4.json --warmup 20 --steps 100 --output runs/timing-baseline
```

`--config` is required and must contain exactly one model specification.
Architecture, dimensions, layers, fusion, data path, batch/context/G and
compile/replay options come from it. There are no architecture presets in this
command. It uses the shared model factory and production `TrainingExecution`;
new supported architectures need no separate measurement script. CUDA and BF16
follow the current training measurement protocol.

`--output` must be a new directory. Optional `--checkpoint` loads named-model
weights; otherwise initialization uses the config seed. Full AdamW executes at
LR0 and a final check verifies unchanged weights. Optimizer/RNG/cache state still
advances. Filtered, complete real training windows follow the trainer's data
policy; the deterministic shuffled order repeats if necessary, without shrinking
the requested batch. Training logging, checkpoints and validation are excluded.

All metrics use **one model setup**, through the shared
[`TrainingProfiler`](../../profiling/README.md):

- Total setup, pre-warmup/warmup and first caller-defined replay-ready time.
- Inclusive compiler timers/cache counters and native capture recording time.
- Clean wall/stream mean, median and P95 step time; optional NVML availability
  is reported explicitly rather than treating missing coverage as zero use.
- Setup and measured allocated/reserved peaks, warmed reservation and private
  graph-pool reservation; replay statistics before and after measurement.

Hierarchy configurations must include `replay_costs`, pointing to a compatible
offline artifact; use `profiling.replay_costs` to prepare one explicitly.

Defaults:20 warmup steps,500 measured steps, no component trace.
`--trace-steps 3` adds a separate diagnostic pass on the same prepared model,
with named input/forward/backward/optimizer and available runtime-region costs.
`--setup-memory` adds setup allocator snapshots around cache release and capture.
These options add diagnostic overhead; they are outside clean step timing.

The full `report.json` contains config and metrics; an optional trace is written
to `trace.json`, and stdout prints a short summary. Failures/OOM write their
traceback and exit nonzero. No fallback lowers B/G or disables configured
execution features. Setup ends after the requested warmup; readiness records
only the first observed replay condition, not coverage of all future shapes.
Check replay/compiler counters for continued adaptation during timing.

Compiler/stage/component timings overlap and must not be added together.
Component memory peaks are device-wide, not exclusive ownership. A complete-step
CUDA graph can be opaque; its forward/backward/optimizer appear together unless
it supplies finer annotations. Use the Python profiler API to remeasure or trace
an already prepared custom callable without another compile. No runs or checks
are launched on import or as part of training.

### Learned-checkpoint churn

```bash
.venv/bin/python -m diagnostics.checkpoint_churn \
  --config runs/MODEL/config.json --checkpoint runs/MODEL/weights.pt \
  --costs runs/COSTS.json --rng-state runs/INITIAL_RNG.pt \
  --scheduler-horizon 42792 --output runs/checkpoint-churn
```

This is the single maintained learned-checkpoint churn command. It uses the
production scheduler and saved architecture, batch/context/G, deduplication and
ceiling settings. It accepts exactly one configured model with hierarchy replay.
Checkpoint, config, frozen cost anchors and a new output directory are explicit;
there are no model-width, fusion or checkpoint presets. It does not calibrate
costs, resume optimizer learning, run validation or launch full training.

Defaults are 200 warmup steps, 800 clean measured steps and 200 clean final steps
on later data. `--scheduler-horizon` is required and must extend beyond every
window, representing continued training rather than ending at the measured step.
`--trace-steps N` adds a separate component trace before final timing; it defaults
to zero. `--rng-state` optionally restores an existing initial CPU/CUDA state,
or writes it once after model/runtime setup for matched comparisons.

Full forward/backward/AdamW runs at LR0; a final exact check confirms parameters
are unchanged. Fresh optimizer and graph caches are used. Training windows follow
the configured filtering policy and deterministic seeded order. The command keeps
B/context/G intact and treats CUDA/OOM failures as failures, with no workload
reduction or replay disabling.

`report.json` retains source/config/checkpoint identities, setup/compiler costs,
clean-window timing, utilization, VRAM and before/after runtime counters.
`windows.main` and `windows.final` summarize per-region captures, evictions,
capture time, native calls/reasons, planner decisions and scheduler CPU overhead.
`native-reasons.json` separates missing compatible replay from estimated-cost
native execution and includes available capacities, frozen cost estimates and
admission reasons. These estimates are not per-call timing measurements.
`steps.jsonl` records existing host route metadata and source identities; sparse
ceiling events stay buffered. No additional device transfer, phase fence or
per-step allocator snapshot is introduced. Optional tracing is excluded from
clean timing; the final window includes all execution costs after that trace.

For a matched dedup-off reference, `--separate-predictors` selects the existing
separate NTP/reward execution protocol and requires its own compatible cost
artifact. The default uses normal production selection, including shared
providers for supported fixed batches. Both arms can restore the same
`--rng-state`; the override changes execution only and is not a training flag.

### Training load stress

From the repository root:

```bash
.venv/bin/python -m diagnostics.stress_training --config configs/pg19-hierarchy-128d.json --output runs/hierarchy-load-stress
```

`--output` must be a new directory. Omitting `--config` selects the current 128D
hierarchy preset. The command keeps the configured batch size, context, trajectory
count and optimizer settings. It loads a fixed batch of real training windows and
forces routing masks instead of following the learned gate policy. It updates a
fresh model; it does not resume a training run, validate or save checkpoints.

The single stress schedule is:

| Phase | Forced emission rate | Steps |
| --- | --- | --- |
| Warm caches | 25%, bounded by the configured ceiling | 320 |
| Dense load | Requested stress rate | `--hold` |
| Sparse load | 10%, bounded by the configured ceiling | `--hold` |
| Dense revisit | Requested stress rate | `--hold` |
| Empty routes | 0% | 20 |

`--hold` defaults to 80 and must be at least 72 to exercise repeated-demand
admission and both economic and fixed-region lifecycle decisions.
A hierarchy configuration must supply compatible `replay_costs`; this command
never prepares timing anchors automatically. `--stress-rate` defaults to the model's emission ceiling, or 60% when
there is no ceiling. Requested rates and masks remain bounded by an enabled
ceiling so the test exercises downstream work rather than intentionally skipping
over-ceiling windows. With no ceiling and a requested rate of 100%, dense phases
include both 99.9% and 100% to cover distinct routes and deterministic deduplication.
The same uniform samples are reused across phases for controlled load changes.

Each phase reports runtime, peak allocated/reserved memory, byte NLL and replay
cache statistics to `report.json` and standard output. The report also identifies
the active phase if execution fails. Failure or OOM exits nonzero; the command
never lowers batch/G, retries training or blocks a separate training launch.

This is a load diagnostic, not a model-quality experiment or a routine launch
requirement. Its forced masks, repeated inputs and changing cache state make its
NLL and timings unsuitable as normal training results. Keep artifacts under
ignored `runs/`.

For a specifically requested lifetime investigation, wrap the operation in
`diagnostics.capture_journal.capture_lifetime_journal(path)`. Importing it installs
no hooks. The scoped context removes its native hook handles when finished; it never patches
CUDAGraph methods. Replay-end records enqueue notification, not GPU completion.

The model driver requires exactly one configured model before construction.
It uses the trainer’s window filtering policy and samples complete eligible
training windows; all-NUL filtering follows the supplied configuration.

Temporary bug reproductions and development checks belong in [`tmp/`](../../tmp/README.md). Keep only reusable diagnostic commands here; save their generated evidence in `runs/`.

## Analysis definitions and generation

### Outputs and interpretation

Patch-age analysis writes `REPORT.md`, plots and tabular/JSON results. Emission
analysis writes `BOUNDARIES.md`, statistics, plots and boundary examples. Collection
also saves the shared arrays and `probe-manifest.json` under `cache/`. Keep these
artifacts in ignored `runs/`, outside Git.

Patch age is relative to emission boundaries, not absolute window position. Byte
NLL at position j predicts that byte from j−1; emission at j first affects the
prediction at j+1. Edge/censored patches and bin definitions are documented in the
generated report. Different models choose different patches, so age-conditioned
NLL comparisons alone do not establish a causal fusion effect. Emission statistics
describe thresholded decisions, not gate confidence; word categories are ASCII
based. Empty statistics are reported as null.

### Generation

```bash
.venv/bin/python -m analysis.generate --run runs/my-model --output runs/my-generation --new-bytes 256 --prompt-bytes 512 --seed 1234
```

This produces a continuation of a seeded random validation passage. The passage
stays within a book when the saved run uses book
boundaries. `--checkpoint` selects a diagnostic checkpoint; `--model-key` selects
a model in a multi-model checkpoint. Layer counts, widths, pooling and fusion come
from the saved config. CUDA is the default; `--device cpu` is available only when
the configured attention backend supports CPU execution.

Each step samples among the four highest next-byte logits, with softmax weights
at temperature 1. `--top-k` changes this count (`1` gives greedy decoding).
The seed controls both passage selection and a local generation RNG. Hierarchy
emissions use the usual p>=0.5 threshold. A nonempty prompt is required.

Generation recomputes context, using a fixed padded buffer to avoid changing the
fine sequence shape each step. After reaching the saved context limit, it slides
the window and recomputes routing and positions; there is no incremental KV cache.
Raw prompt/continuation `.bin` files preserve exact bytes, `.txt` files provide
UTF-8 previews with invalid sequences replaced, and `generation.json` records
checkpoint, context, seed and validation source offset. Outputs belong in ignored
`runs/`. The command does not train or modify checkpoint files.

Use [`tmp/`](../../tmp/README.md) for one-off exploratory scripts. Keep reusable probes here and generated analysis artifacts in `runs/`.

## Correctness workflow and limits

### Shared GPU workflow

`test_gpu_workflow.py` builds **one** small `[1,2]+[1]` G3 hierarchy with production
whole-block compilation, global RoPE, Flex pooling/fusion and adaptive replay.
One module-scoped fixture runs separate dedup-on and shared dedup-off phases
on that same compiled model; nine reported cases reuse its observations. Each
phase supplies matching frozen correctness-only cost metadata, including distinct
reward/NTP roles for the shared provider:

- Output/loss agreement with a native dense/segmented reference.
- Per-parameter gradients at shared detached RL returns and exact `grad=None`
  participation; full byte costs remain independently compared. This separates
  differentiation error from BF16 noise amplified by centered reward differences.
- Own-gradient AdamW updates, state participation, moments and counters.
- Partial duplicates, all-off routes, mixed and completely ceiling-rejected windows.
- Encoder/preparation, selected, reward, layout and result replay, capacity change
  and revisit, and confirmation that actual block compilation ran.
- Shared-provider dispatch with rewards before NTP, independent detached reward
  copies surviving NTP/backward/optimizer, full forward/backward capture of a
  reward-motivated bucket, shared pool identity and replay at both capacities.
  The existing per-parameter gradient and optimizer checks run in both phases.
- Causal native inference and the default deterministic threshold.
- Model/optimizer serialization and CUDA RNG restoration.
- Native CUDA borrowing/overwrite protection, exact reward restoration and full
  baseline AdamW step replay, with **no additional Inductor compilation**.
  This supplemental restoration check explicitly uses the native tensor operation;
  compiled restoration is exercised in the shared hierarchy steps.

The native reference is not compiled. Fixture setup failures are reported as
setup failures, not feature passes. Tolerances allow BF16 arithmetic variation;
small gate and pooling groups are checked individually. This compact workflow
is a correctness control, not a full-size capacity or performance guarantee.
The standalone load investigation remains `diagnostics.stress_training`, run
only when directly requested.

Recorded validation outcomes belong in
[the runtime controls report](PYTORCH_215_RUNTIME_CONTROLS.md).

Disposable development checks belong in [`tmp/`](../../tmp/README.md), outside test discovery. Keep only the lean maintained correctness controls here.

## Training telemetry

`sampled_coarse_sequence_lengths` reports cumulative count/min/mean/median/max
per level across all sampled routes, before ceiling rejection or padding.
It uses existing CPU metadata; no added GPU transfer or synchronization.

Regular replay logs and final training summaries include cumulative
`native_reasons` counts for `missing_compatible_graph` and `cost_based_bypass`.
Shared-provider execution also includes `role_native_reasons` split by NTP/reward.
Other reasons, such as disabled replay, retain their own labels. Aggregation uses
existing host counters only when reporting; no per-step device work or detailed
per-capacity records are added. Subtract successive counts for interval rates.

## Measured evidence

See [shared downstream replay](SHARED_DOWNSTREAM_REPLAY.md),
[production allocation](LEAN_REPLAY_PRODUCTION.md),
[allocation conclusions](ADAPTIVE_REPLAY_ALLOCATION.md) and
[PyTorch runtime controls](PYTORCH_215_RUNTIME_CONTROLS.md) for results and limitations.
