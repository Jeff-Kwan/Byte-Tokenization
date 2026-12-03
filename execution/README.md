# Reusable CUDA replay infrastructure

`execution/` manages replay scheduling, buffer ownership and shared memory
residency. It imports no model or experiment modules. Use it for regions of any
model whose captured computation has stable tensor layouts and semantics.

The model adapter chooses **what** to execute and which shapes are compatible;
this package manages **when** to capture, serve or retire those regions. Sampling,
route equivalence, padding masks, gradient restoration, losses and credit assignment
stay in model/training code. There is no hierarchy-specific executor to inherit.

Training differentiates one selected byte route; grouped evaluation remains native.

## Runtime policy

Use PyTorch2.15.0+cu132 with the default disabled cuBLAS workspace cache.
`TORCH_CUBLAS_WORKSPACE_CACHE=1` restores the legacy defect-prone stream cache;
if inherited, override it with0 before Python starts. Installation, version-isolated
compiler caches and environment verification are maintained in
[the runtime guide](../docs/TORCH_215_RUNTIME.md). The migration's blocking workspace
bug is resolved; its historical evidence is consolidated in
[the adoption report](../docs/ADOPTION_REPORT_215.md).

## Components

| Module | Responsibility |
|---|---|
| [spec.py](spec.py) | Explicit `Allocation`, `Resources` and metadata-only `TensorSpec` contracts |
| [replay_policy.py](replay_policy.py) | Tensor-free repeated-demand admission and demand-aware LRU |
| [cache.py](cache.py) | Request/serving/capture bookkeeping and completed-step replacement |
| [compile.py](compile.py) | Context-isolated compilation of actual module methods |
| [capture.py](capture.py) | Differentiable `capture_autograd` and no-grad `capture_forward` |
| [lifetime.py](lifetime.py) | `OwnedReplay`, overwrite protection and autograd resource lifetime |
| [staging.py](staging.py) | Published producer buffers, validated borrowing and binding identities |
| [residency.py](residency.py) | Cross-cache reclamation and empirical remaining-step headroom |
| [estimates.py](estimates.py) | Forecasting from measured allocation features |
| [memory_metrics.py](memory_metrics.py) | Peak-stat ledger shared by calibration and reporting |
| [backend_lifetime.py](backend_lifetime.py) | Explicit, version-checked Inductor benchmark/module ownership compatibility guards (audited: PyTorch 2.14, 2.15) |
| [accounting.py](accounting.py) | Forward-entry storage and shared private-pool footprint accounting |

## Design choices to preserve

| Choice | Reason / implication for new adapters |
|---|---|
| Separate scheduling from CUDA ownership and model semantics | Admission is pure Python; the adapter proves computation/padding equivalence. Changing an RL objective does not require rewriting the scheduler. |
| Compile computation, replay stable regions | Compilation fuses kernels; replay reduces dispatch. Compilation alone does not ensure high utilization. Dynamic models use several regions; a genuinely fixed complete step can use a larger graph. |
| One shared residency manager, local demand policies | Locally legal cache counts can collectively exhaust memory. Reclaim globally under pressure; a stale graph need not expire when memory is plentiful. |
| Repeated-demand admission, compatible service and adaptive replacement | Avoid capturing every fluctuation. A useful larger graph keeps serving when a closer-fit capture is deferred. Bounded residency is not a lifetime capture cap or a permanent per-shape ban. |
| Reserve through backward and optimizer | A reward forward fitting alongside live selected-route activations does not establish that the rest of the step fits. Measure mixed native/replay contexts as well as native execution. |
| Measure capture workspace separately from retained ownership | Warmup/transient peaks differ from persistent graph cost. Unrelated releases must not cancel candidate footprint; shared pools/tensors count once. |
| Retire idle dependency closures, measure actual release | Removing a dictionary entry may not release a pool. Borrowed consumers, retained backward and external references can keep it alive. Clear bookkeeping before collection; do not add redundant synchronization in release callbacks. |
| Borrow only published persistent buffers | Reduces repeated staging without allowing stale pointers or transient eager tensors into captures. Backward cotangents remain privately owned. |
| Preserve `grad=None`, not merely numerical zero | AdamW skips parameters with None gradients; zero gradients can update moments/decay. Existing pool preparation is a separate autograd region for this reason. |
| Keep random draws and routing semantics in the adapter | Warmup must not consume extra policy samples or alter multiplicity/credit assignment. The execution layer does not decide which trajectories need gradients. |
| Keep measurement overhead off steady hits | Snapshot/collection occur at calibration, admission or reclamation events. Refusal backoff avoids repeated unsuccessful work; calibration and peak reporting share a ledger. |

Future architectures can register additional regions and dependencies through
these contracts. The old three-scale model/adapter is removed; its redevelopment
is deferred. Model code decides which computation remains differentiable. Do
not revive a separate stage-only replay backend for another architecture.

## Where the surrounding scripts fit

These are consumers and diagnostics, not dependencies of the generic package.
Paths below are relative to the repository root.

| File | Job |
|---|---|
| [scripts/check.py](../scripts/check.py) | Selects CPU, targeted GPU or extended controls; records duration/budget outcomes; no training launch. |
| [experiments/experiment.py](../experiments/experiment.py) | Training/evaluation integration, optimizer/configuration and step-boundary calls; can launch real training. |
| [experiments/backbone_graph.py](../experiments/backbone_graph.py) | Hierarchy runtime composition, selected/reward execution and coordination of level/cache boundaries. |
| [experiments/region_graph.py](../experiments/region_graph.py) | Model-specific encoder/gate, separate pool preparation, selected decoder and result/loss region adapters. |
| [experiments/policy_graph.py](../experiments/policy_graph.py) | Deterministic policy/layout preparation; actual random draws remain outside replay. |
| [experiments/residency_adapter.py](../experiments/residency_adapter.py) | Registers those caches; translates model capacity/resource layouts into generic contracts. |
| [experiments/compiled_baseline.py](../experiments/compiled_baseline.py) | Compiles a gate-free model's whole loss; this is compilation, not a complete optimizer-step replay. |
| [experiments/static_baseline_step.py](../experiments/static_baseline_step.py) | Fixed-shape baseline replay including backward and fused capturable AdamW; restores warmup/capture state and keeps LR device storage stable. Separate from dynamic hierarchy region orchestration. |
| [experiments/hierarchy_readiness.py](../experiments/hierarchy_readiness.py) | `runtime(model, config)` factory plus `config`, `preflight`, `shape-shift`, `profile` commands. Pass `--config` for the intended architecture; its default is an older narrow preset. |
| [scripts/development/check_residency_shift.py](../scripts/development/check_residency_shift.py) | Two-scale noisy20%→2%→30% forced-route stress; `--dense` instead runs warmed60%. Uses real configured optimizer updates and training bytes, not a full epoch. |
| [experiments/profile_global_middle.py](../experiments/profile_global_middle.py) | Random-init baseline/hierarchy timing, utilization and trace comparison with global middle attention (`--width`); LR0 optimizer work, not fitting. Builds its own preset rather than consuming arbitrary configs. |
| [experiments/pg19_queue.py](../experiments/pg19_queue.py) | **Launches full training** from explicit manifests/configs in isolated serial workers; advisory hierarchy preflight, then advances after failures. Not a replay verification command. |
| [experiments/train_with_diagnostics.py](../experiments/train_with_diagnostics.py) | **Launches training**, optionally after exact-config advisory preflight, with bounded CPU region journals, batch offsets, kernel lifetime tracing and rolling optimizer/RNG state at the normal checkpoint cadence. Opt-in diagnostic run, not the default trainer. |
| [experiments/training_telemetry.py](../experiments/training_telemetry.py) | CPU counters, compact regular reports and buffered ceiling-only events; consumes existing host metadata, performs no CUDA work. |
| [experiments/trace_kernel_lifetime.py](../experiments/trace_kernel_lifetime.py) | Diagnostic context recording backend kernel load/close identities without retaining owners or adding GPU work. It does not by itself identify an asynchronously failing kernel. |

The convenience wrapper
[check-pg19-hierarchy-readiness.sh](../experiments/check-pg19-hierarchy-readiness.sh)
queues diagnostics, not full training. It contains historical preset assumptions;
prefer explicit Python commands/configs for new architectures. Diagnostics execute optimizer kernels and some perform real
updates on disposable models; do not overlap independent GPU jobs and treat
their timings as isolated measurements. Keep reports/datasets out of Git.

## Adapter contracts

Create one `ResidencyManager` per **serialized pipeline on one current CUDA
device**, then register every cooperating cache with it. Concurrent/overlapping
training steps and nested capture measurements are not supported.

- **Request key:** an opaque, hashable description of the captured function.
  Include device, dtype/autocast mode, tensor layouts, gradient flags and every
  semantic option that changes execution. Include producer binding identities
  when borrowing. Keys/history must not hold strong references to replay owners.
- **`Allocation(capacity, semantic, staging_bytes)`:** dimensions with a fixed
  per-region schema, semantic measurement context, and upcoming staging bytes.
  Call `cache.describe()` before resolving a request. Semantic measurement context
  is not a substitute for encoding incompatible behavior in the request key.
- **`Resources(owner, dependencies, tensors, pools, shared_tensors)`:** the
  entry's replay owner, actual producer owners it borrows from, retained tensor
  references, CUDA pool IDs and explicitly shared model tensors. Enumerate static
  inputs, private backward staging, masks, RoPE tables and other retained constants.
  Flatten adapter-specific wrappers into tensors. Shared storage is deduplicated.
  `owner` is normally an `OwnedReplay`; custom owners must be hashable,
  weak-referenceable and expose accurate `in_use` protection.
- **Allocation features:** supply nonnegative dimensions/products that explain
  memory growth, with a stable feature schema even for empty inputs. For example,
  `(rows, length, rows * length)` accounts for joint row/length growth. These
  empirical features do not guarantee workspace bounds for unseen kernels.
- **Release callback:** remove the entry and adapter-held references, forget its
  access metadata, and update adapter counters. The manager invokes it at a
  quiescent reclamation point; do not synchronize or collect again inside it.
- **Region dependencies:** `register(..., dependencies=("upstream",))` supplies
  region names for native/replay measurement contexts. This is separate from
  `Resources.dependencies`, which supplies actual owners for lifetime protection.
  Use unique simple region names; `/` and `|` are reserved context separators.

`shared_resources=` can return model parameters, buffers and other persistent
shared tensors dynamically. Shared tensors remain physically live; they are
excluded from *cache-owned* static storage, not from total memory requirements.

## Minimal differentiable integration

This example uses exact shapes and independent input staging. `region` is an
already-prepared CUDA module returning a tensor; the optimizer owns its parameters.
Compile the module separately if desired. Attention masks/position tables and
stateful warmup behavior remain the adapter's responsibility.

```python
import gc
import torch
from execution.cache import ReplayCache
from execution.capture import capture_autograd
from execution.residency import ResidencyManager
from execution.spec import Resources

manager = ResidencyManager(
    shared_resources=lambda: (*region.parameters(), *region.buffers())
)
cache = ReplayCache(limit=4, training=True)

def resources(owner):
    # This example's explicit resources are tensors, not wrapper objects.
    return Resources(
        owner=owner,
        dependencies=owner.producers,
        tensors=(*owner.static_tensors, *owner.resources),
    )

def release(key):
    del cache.entries[key]
    cache.demand.forget(key)
    cache.retirement.evictions += 1

manager.register(
    cache, "region",
    size=lambda key: cache.allocations[key].capacity,
    release=release,
    resources=resources,
    features=lambda s: (*s, s[0] * s[1]),
)

def run_region(x):
    # Example contract: x is [batch, length, channels]; channels are fixed.
    mode = (torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"))
    request = (x.device, x.dtype, tuple(x.shape), tuple(x.stride()),
               x.requires_grad, mode)
    cache.describe(request, capacity=tuple(x.shape[:2]))
    admit = cache.observe(request)  # Once, for the REQUESTED shape.
    enabled = (region.training and x.is_cuda and torch.is_grad_enabled()
               and cache.replay_allowed)
    key = cache.resolve(request, admit, enabled=enabled)
    if (enabled and admit and key not in cache.entries
            and len(cache.entries) < cache.limit and cache.allow_capture(key)):
        started = cache.captured()  # Starts capture measurement/cooldown.
        cache.entries[key] = capture_autograd(region, (x,))
        # Finish before unrelated budget eviction or other captures.
        cache.capture_finished(started)
    if enabled and key in cache.entries:
        cache.accessed(key)  # Pins this entry for the current step.
        return cache.entries[key](x)
    return region(x)  # Includes calibration and deferred capture.

for x in inputs:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        manager.begin_step()  # Same autocast context as region execution.
        prediction = run_region(x)
        loss = prediction.square().mean()  # Replace with the model's objective.
    loss.backward()
    optimizer.step()
    del prediction, loss
    manager.end_step()       # AFTER backward, optimizer and result release.
    cache.finish()           # Pending count replacement, at the same boundary.

# Once all users of the runtime have completed:
torch.cuda.synchronize()
cache.reset()                # Reset ALL registered caches in a real adapter.
manager.clear_step()         # Drop bookkeeping before final cyclic collection.
gc.collect()
torch.cuda.empty_cache()
```

`capture_autograd` defaults to BF16 autocast; pass `dtype=None` for FP32, or
explicitly match the adapter's other precision. It captures forward/backward,
not the optimizer. Warmup executes real module calls: prepare resources first
and handle mutable buffers, hooks or other side effects explicitly. Do not
replace parameter objects after capture; rebuild affected entries if parameter
identity, architecture or captured Python behavior changes. An objective change
outside a captured region does not inherently invalidate that region.

For attention or other resource-owning modules, enumerate the actual retained
mask/position tensors **after capture warmup**, which may replace them. Attach
them to `owner.resources` before `capture_finished()` and expose them through
`Resources.tensors`; retaining only the module's latest buffers is insufficient
when other captured shapes need older buffers. The tensor-only example above
does not discover such resources automatically.

For microbatch accumulation, call `manager.begin_chunk()` once before each
forward/backward chunk instead of beginning another optimizer step. It lazily
starts the step, closes the previous measured phase, and resets execution-context
bookkeeping while preserving all current owners and calibration segments. Call
`end_step()`/cache `finish()` only after the actual optimizer update and result
release. Suffix measurements include later chunks and their backward/optimizer;
same-step demand capacities retain their maxima, including when the last chunk
is shorter. Keep tail/native chunks instrumented too. The hierarchy runtime's
`encode()` owns this chunk entry; adapters should not enter it a second time.
Accumulated parameter gradients must own their storage before a later replay
can overwrite private backward buffers (`experiments/microbatch.py` handles this
for the trainer). None-gradient, retained-backward and existing objective-level
microbatch restrictions still apply; this does not change batch-mean penalty
aggregation.

## Variable shapes and staging

1. Define a semantic `signature`, minimum required capacity, resident `capacity`
   accessor and `cost` function for `cache.resolve()`. It can then serve the
   smallest compatible graph while observing demand for a closer fit. The
   adapter must prove padding, masks, slicing and backward restoration equivalent;
   the scheduler cannot infer those semantics.
2. Before large gather/pad/restore allocations, build an `Allocation` and call
   `manager.reserve(cache, allocation, staging_bytes, stage="gather")`.
   `staging_bytes` is the upcoming staging allocation; the manager adds measured
   downstream completion headroom. Do not pass total device usage or double-count
   the complete-step envelope as staging. `TensorSpec`
   describes future layouts without allocating them. If a compatible entry will
   serve this request, pass its key as `serving=` to protect it during planning.
   `cache.serving_key()` is a metadata-only lookup without demand/access effects.
3. Materialize staging once. Describe the request with its staging bytes, then
   observe/resolve as above. When additional preparation occurs after resolution,
   use `manager.resume(cache, key)` to mark the subsequent compute phase.
4. On calibration, execute native computation through the same instrumentation.
   Do not return early around `resolve()` or skip the actual optimizer step.

Default admission is four requests in32 calls with64-call capture cooldown.
Memory refusal preserves compatible service; forward-only adapters must still
enforce their local count/budget and safely release victims before insertion.
There is no lifetime capture cap. Local limits bound entry counts, not a fraction
of hardware capacity.

## Sharing buffers and forward-only replay

Use `OutputRegistry.publish(tensor, owner, slot)` for persistent producer outputs.
Use `borrow(inputs)` to validate exact tensor/storage/layout matches and pass its
bindings into `capture_autograd`. Include `binding_key(bindings)` in the consumer
key. Clear/restrict registry publications when producers retire or executions
change. Register producer owners in `Resources.dependencies`; do not recreate
this protocol with raw data pointers alone. Unsupported aliases stage privately.

Pointer-only matching excludes empty tensors (unrelated storages can both have
data pointer0); an exact published empty object is still recognizable.
`capture_autograd` installs a `BorrowedInputs` contract checked before replay can
copy into producer-owned static inputs. It snapshots actual capture inputs,
including gradient flags, layout and storage identity; detached reward inputs
therefore use their own captured flags rather than the producer publication's.
Manual forward-only staging adapters must call the same contract's `check()`
before copying. Compatible detached aliases pass; a different storage, changed
view/layout, dtype, gradient flag or input count raises without a GPU write.

`OwnedReplay` protects unfinished/retained backward and live borrowers against
buffer overwrite. Backward completion does not make `retain_graph=True` safe to
overwrite. Release retained graphs before reuse/retirement; never force-clear
owners to get around these checks.

`capture_forward(function, static_inputs, dtype=...)` captures no-grad work and
returns `(graph, output)`. The adapter owns static input allocation/copying,
borrowed-source lifetime and output retention. Replay writes the same output
storage again; clone/copy results that must survive another replay or eviction.
Expose its static tensors, explicitly retained resources and `graph.pool()`
through `Resources`. Keep sampling and routing outside capture unless their
captured RNG/semantics have been deliberately implemented and verified.

## Headroom, cleanup and verification

CUDA model construction and both capture helpers install
`install_backend_lifetime_guards()` idempotently. Independent adapters compiling
before capture should call it before compilation too. The audited Torch 2.14/2.15
guards give benchmarks private module owners, preserve native module caches during
benchmark cleanup, and protect winning/aliased static kernel owners during
autotune cleanup. Fast launchers, compilation, autotuning and replay remain
enabled; no permanent kernel root is added. Only compilation/cleanup paths change.
Unknown Torch versions/private API signatures raise an explicit review error
when this CUDA compatibility layer is requested. CPU model construction does not
require it. Re-review these guards on backend upgrades; they are not a claim that
every CUDA failure is caused by benchmark cleanup.

The manager calibrates native and selected mixed execution contexts through the
remaining forward, backward and optimizer. Capture transients and retained
pool/storage growth are separate measurements. Reclamation protects active
owners and producer dependencies, drops bookkeeping roots, collects safely and
checks physical release. A removed entry is not proof its shared pool was freed.
`reset()` requires the adapter's safe completion strategy; it does not synchronize
for you. An empty cache also does not free tensors still held by model, optimizer,
retained autograd graphs or external consumers.

Forecasts use current/recent demand and measured allocation features. Capture
deferral and ordinary-shortage backoff avoid unchanged expensive retries. Unknown
shapes, workspace discontinuities and fragmentation remain uncertain: reservations
are advisory for native execution, actual OOMs propagate, and no automatic
batch/G/precision reduction or OOM recovery is supplied. Conservative forecasts
can cost replay coverage. Steady hits avoid snapshots/synchronization; explicit
staging reservations still inspect cheap allocator counters. Use
`memory_metrics` for reporting peaks so calibration resets do not erase them.

For a new adapter, verify actual own-gradient/optimizer updates, grad=None
patterns, retained/partial backward, variable/empty shapes, copied outputs and
dependency-safe pressure/clear. Test the real requested batch and workload after
warming several graph shapes; a small correctness fixture is not a capacity
proof. Useful controls:

- [test_execution_contracts.py](../tests/test_execution_contracts.py): ownership,
  borrowing, reset and parameter-only gradient queries.
- [test_residency.py](../tests/test_residency.py): admission, accounting,
  complete-step planning, refusal backoff and physical-release reproductions.
- [test_residency_cuda.py](../tests/test_residency_cuda.py): architecture-independent
  exact FP32 own-gradient/AdamW control with shape changes and reclamation.
- [optimizer_pressure.py](../scripts/development/optimizer_pressure.py): existing
  model adapters, actual BF16 gradients/updates and empty-stage transitions.

Default controls run CPU contracts only; CUDA/compiler integration is explicitly
selected as described below. Existing model adapters illustrate integration; they
are consumers of this package, not prerequisites for using it.

## Compilation and baseline integration

A fixed-shape gate-free baseline should compile its **whole loss** and replay the
**complete optimizer step**, using `compiled_baseline.py` and
`static_baseline_step.py`. Forward-only compilation can leave CPU dispatch as the
bottleneck even without dynamic shapes. Include final norms, width projections,
readout and CE in compilation. Keep gradient buffers stable during capture,
update device-tensor learning rates in place, and restore weights, gradients,
AdamW moments/steps and RNG after warmup/capture. Evaluation uses the underlying
model for variable book-tail lengths. Stage inputs in pinned buffers; reporting,
checkpoints and LR scheduling remain outside the graph.

For dynamic hierarchy regions, retain compiled whole byte blocks and compiled
pool preparation. Prepare shared K/V and mean-prefix state once before route
expansion; borrow persistent producer outputs to avoid gather-then-static-copy
staging. Pool preparation remains a separate differentiable region to preserve
unused-parameter `grad=None`. The selected path differentiates through its actual
computation; no-grad reward routes still execute pooling, coarse processing,
fusion, byte decoding and prediction. A high replay hit rate cannot eliminate
that necessary extra GPU work.

`execution/compile.py` isolates actual module-method compilation by stable semantic
signature, with a **distinct Python code object** per context. Several wrappers
around one code object still share Dynamo's variant limit. Keep sequence lengths
dynamic within a context, distinguishing zero/one specialization categories;
include parameter shapes/kinds, dtype/layout, gradient and autocast-cache modes
in the context. Capture legitimately changes autocast caching. Do not solve
variant exhaustion by raising global limits, hiding eager fallback or retaining
only the first shapes. Unsupported native fusion patterns keep original math.
FlexAttention similarly needs isolated execution contexts and retained masks/RoPE
resources for every captured shape, not just the module's latest buffers.

## Scheduling and physical-memory details

The active scheduler is `bucket`; retired retained/coverage policies are rejected.
Byte encoder/preparation/layout use two-hit admission; selected and joint-result
regions normally use four requests in32 calls, with64-call cooldown. Reward
admission overrides are validated before model setup. Observe requested demand before compatible selection and apply any
adapter-only capture veto **before resolution**, preserving compatible service.
A late byte-budget refusal also reselects compatible service; if that entry was
lost, it replans native headroom before staging. Previously that path could drop
a usable replay and bypass fallback planning. This was an execution/coverage
defect; no invalid historical model evaluation has been demonstrated.
A local count replacement is pending until the completed optimizer boundary;
shared pressure can retire demonstrably idle owners earlier. Neither mechanism
permits destruction of current-step or retained-backward resources.

Shared pressure ranks stale exact demand before global LRU, respects dependency
closures and retires consumers before producers. Prefer a leaf on equal recency.
The weak owner index and adapter release callbacks must drop bookkeeping roots
before synchronized collection and physical remeasurement. Dictionary removal
alone does not demonstrate release. Do not duplicate coordinator synchronization
inside callbacks.

Headroom forecasts use current/recent256-step demand, not a lifetime maximum.
Reassess returning dense demand using retained measurements. Exact measurements
and relevant nearby/incomparable allocation features constrain extrapolation;
adding a cheap observation must not erase contrary row/length evidence. Positive
prediction-error margins age after256 context ticks. Capture refusal and ordinary
unsuccessful reclamation back off for64 calls under unchanged conditions, with
earlier reassessment after meaningful context, allocator, residency or lifetime
changes. Native execution still proceeds when its forecast is advisory.

Plan the maximum of serial requirements: capture transient workspace, retained
new capture plus remaining-step work, and retained caches plus a subsequent
complete native fallback. Do not sum serial peaks or subtract retained private
buffers as though they were disposable ordinary activations. Physical availability
includes reusable **ordinary** allocator reserve; private graph-pool slack is not
ordinary reserve. Use cheap conservative counters first and fresh partition
snapshots when needed; stale private-live counters cannot prove current slack.
Capture residency is isolated unique pool/storage growth, measured before any
unrelated budget retirement. Calibration peak resets use `memory_metrics`.

Local reward byte budgets count private pools and unique owned static inputs;
model-shared buffers are not charged twice. If a captured entry exceeds its
configured budget, consume its result into independently owned costs and discard
it safely. Cooldown allows future attempts; do not turn one refusal into a
permanent shape blacklist or an arbitrary hardware-fraction ceiling.

## Fast controls and acceptance

Compile actual module methods rather than maintaining separate optimized
equations. Applicable correctness checks precede any timing. Current verification
and its limits are recorded below.

Routine changes use focused CPU controls (target≤60s including startup).
Tiny native CUDA graph programs cover capture, backward ownership and AdamW
without Inductor/Flex compiler builds; the measured execution group takes about
14s. Compiler and model integration checks, full-size shape stress, expanded
widths and sanitizer are **development-only tools**, explicitly
selected when investigating or developing those paths. They are not standard
training, commit, release or small-edit acceptance gates. Existing coverage
remains available rather than silently removed.

```bash
# Ordinary CPU/default: no CUDA initialization or new compiler builds.
.venv/bin/python -m scripts.check
# Tiny native CUDA ownership/capture contracts, if affected by the change.
.venv/bin/python -m scripts.check gpu execution
# Development only: inspect a broader subsystem (may compile and take minutes).
.venv/bin/python -m scripts.check extended hierarchy
# Preview the exact selection before opting into a costly check.
.venv/bin/python -m scripts.check extended fusion --list
```

Groups are `execution`, `backend`, `baseline`, `routing`, `pooling`, `fusion`,
`hierarchy`, `global`, `data` and `all`. A subsystem may have no quick GPU tests;
the runner reports `unavailable`, with nonzero exit, rather than a pass. JUnit
artifacts record executed, passed, failed and skipped counts, including CUDA
coverage. All-skipped CUDA coverage stays unavailable even if accompanying CPU
controls pass. Missing successful-run coverage reports are errors too.

Logs/results live in ignored `runs/checks/`. CPU timing has a60s budget and a
targeted GPU invocation a180s upper budget; that budget is not a request to add
compiler work to quick checks. `all` is an explicit aggregate. Budget misses
return nonzero after selected assertions finish; checks are not interrupted or
skipped to meet the timer. `--prewarm` and `--cold` remain opt-in development
measurement aids; neither is part of the routine workflow. Shared caches are
never automatically labeled warm.

The runner serializes GPU checks using `/tmp/byte-gpu.lock`, reporting lock wait
separately from test duration. Do not externally wrap it in another flock of that
same lock. Runtime identity and cache state are recorded in its report.
`.venv/bin/python -m pytest -m compile` remains a development-only full compiler
matrix. Documentation-only edits need reference checks rather than GPU controls.

Final CPU control pass:242 passed,3 skipped,113 deselected in16.14s pytest /
22.28s total process wall, including startup/collection. GPU ownership/reclamation
controls:2 passed in7.65s pytest /14.09s process wall after explicitly recorded
prewarming. Artifacts: `runs/checks/20261203T023230.878225Z-cpu-all/` and
`runs/checks/20261203T015031.327499Z-gpu-execution/`. GPU lock waiting is separate.
The global-block smoke passed in115.20s pytest /124.71s process wall without an
explicit prewarm (shared-cache warmth was not certified), below180s. It compares
input/parameter gradients and own-gradient AdamW states across128→256→128 byte
lengths; report `runs/checks/20261203T015449.484599Z-gpu-global/`.

Policy sampled/known/threshold capture passed (3 captures, RNG and gradients
preserved). The extended pipeline/reward controls also passed:3 tests in559.71s,
including cold compilation, demonstrating multiple nonempty capacities, encoder/
preparation retirement, reward replay and numerical checks. Their detailed scope
and commands are in `runs/execution215-redevelopment/admission-controls.json`.
The pipeline test's matched-gradient optimizer isolation is supplemented by
own-gradient controls; do not describe it alone as own-gradient equivalence.

For a small edit, select the affected short controls. When developing a new
compiler or integration path, use the relevant opt-in controls for the behavior
being changed; do not make a broad suite a standing gate. A passing component
check does not establish coverage of untested pipeline paths.

Test with fixed input/action tensors so numerical differences do not change the
workload. Require actual capture, compatible serving, rejection, replacement and
revisit coverage. Production repeated-demand/cooldown settings stay intact; compact
fixtures may explicitly shorten cooldown to exercise transitions. Do not advance
obsolete adapter counters and assume the shared scheduler observed demand.

Compare losses, input/parameter gradients and each module's error, especially
gates/pooling. Own-gradient AdamW updates, moments, counters and exact grad=None
patterns are acceptance controls. Matched-gradient AdamW isolates optimizer
execution and is supplementary, not own-gradient equivalence. FP32 controls can
be exact where operations/order match; BF16 numerical tolerances must be explicit.
Independent long BF16 runs can sample different routes despite identical RNG.

When a runtime change needs performance evidence, use **one representative
comparison** of the changed operation or workload against its current reference.
Choose only enough warmup and measured steps to answer that question, and record
cold compilation/capture separately. Report end-to-end timing and relevant memory,
capacity and replay counters; disclose uncertainty and memory tradeoffs. There is
no blanket paired-run/500-step requirement, architecture sweep or automatic repeat.
Revisit an inconclusive result only when the decision requires it. GPU utilization
is diagnostic rather than a99% gate. No routine check launches a training epoch.

## Replay efficiency on 2.15

The completed 128D FiLM/co-modulation/Flex epochs retained selected replay hit rates
of 98.16/94.48/94.22% and reward replay rates of 98.29/93.93/93.11%. Capture counts
and useful/padded volume varied substantially; see the
[raw-derived historical table](../docs/ADOPTION_REPORT_215.md). High hit rate alone
does not show that padding, capture churn or host dispatch is efficient.

### Native graph trees: bounded feasibility decision

Retain explicit managed capture for the dynamic hierarchy. Native 2.15 trees have
useful shared-pool and liveness handling, but their installed interfaces do not
supply the per-region retirement contract needed by our residency manager.
A tiny correct native-tree replay does not establish that integration.

In the installed `torch/_inductor/cudagraph_trees.py`, one manager serves each
device (lines 220–239), retaining roots/functions (2437–2440) in one shared pool
(2467–2476). The dynamic-shape callable cache inserts at 533; recordings append
roots/children at 2917–2920. No per-shape/function eviction interface is present.
`remove_node_cached_tensors` (1994–2005) drops output references, not graph
registrations. `shutdown` (2864–2883) destroys all nodes, and
`reset_cudagraph_trees` (372–393) resets manager containers rather than one
eligible idle dependency closure. Live-storage inventory (3472–3479) covers only
the current path, explicitly excluding earlier paths.

Public `torch.compiler.cudagraph_mark_step_begin()` advances generation; it is
not a reclamation API. It overrides the normal pending-backward generation
restriction (tree manager 3070–3077), so do not mark a new step between selected
forward and its backward. A finite dynamic-shape capture limit runs later shapes
eagerly (488–506), rather than evicting and adapting; it is not our solution.
These are source/API findings, not new GPU measurements or proof of a native
backend defect. Native trees remain plausible for the fixed whole baseline step
or a self-contained bounded workload. Larger compiled deterministic regions can
still use our current ownership, admission and complete-step headroom contracts.

The private Inductor guards remain independently justified on the installed 2.15:
benchmark cleanup still removes global code-cache modules, and loser-launcher
cleanup can close an aliased winner owner. Nine focused CPU controls passed on the installed 2.15 in 1.26s during this cleanup;
they unwrap real installed methods and reproduce both contracts. The existing GPU
control tests an actual compiled
kernel's capture/cleanup lifecycle. The cuBLAS upgrade does not remove these
separate ownership assumptions. Re-review each patch against installed source
and its focused reproduction before deleting it.

## One authoritative implementation

`execution.compile.CompiledMethod` compiles an actual model method. Eager,
compiled and replayed execution use the same norm, projection, activation,
attention, pooling, fusion and loss modules. Dynamic mask/RoPE preparation,
staging, ownership and scheduling remain outside mathematical methods. Parameter
identities, checkpoint keys and optimizer groups are preserved.

Blocks call their real attention/norm/MLP modules. Pooling preserves shared K/V
preparation and endpoint-first indexing. Fusion preserves coarse projections once
per patch and fine projections before route expansion. The byte objective applies
the configured norm/readout and FP32 CE once, with the original target shifting.
There is no second weight-based transformer/head formula or separate routing cache.

For example, replace `block.mlp[1]` with `nn.GELU()` or replace a norm/projection:
compilation traces that actual module and may recompile. No parallel formula or
architecture eligibility list needs changing. To compile another module method:

```python
from execution.compile import CompiledMethod
compiler = CompiledMethod('compute')
eager = region.compute(x)
compiled = compiler(region, x)  # same method and original parameters
```

Final quick CPU controls:276 passed,3 skipped in22.85s including startup.
Focused CPU eager-backend compiler checks verify actual module changes and input/
parameter gradients. The earlier5.96s public-Flash replay check exercised native
capture only, not compiled execution. Its replacement enables production
whole-block Inductor compilation, asserts the compiler was invoked, and covers
reuse plus8→12→8 token shapes. This is a focused development check, not a routine
native-only smoke control. Its production-Inductor output/input-gradient/parameter-
gradient and reuse/shape assertions passed in36.76s. The45s command cap expired
after pytest printed its passing summary, during process teardown (exit124);
this is an assertion pass, not a clean completed-process pass. No retry or full
suite was run. The GPU runner counts executed/skipped coverage;
all-skipped GPU controls return `unavailable`, never pass.

Full-size Inductor/captured hierarchy combinations after this final refactor
remain **untested**, as requested. The long development optimizer test was stopped
after two three-scale comparisons; it is not a full-suite pass. Earlier performance
measurements were accepted and benchmarking stopped; their historical record is
in [ADOPTION_REPORT_215.md](../docs/ADOPTION_REPORT_215.md). Those measurements do
not certify the final authoritative-method refactor. No training was launched.

## Diagnostic tools

Normal training is asynchronous. Opt-in `train_with_diagnostics` can launch fitting;
its `--synchronize-regions`, `--sync-replay-backward`, `--trace-replay`,
`--trace-window-lengths`, `--trace-capture-lifetime` and recovery features change
execution/recording costs and are not ordinary defaults. The capture journal
records graph/stream/pool identities through weak references. Phase host returns
do not prove GPU completion unless an explicit fence completed.

`replay_training_checkpoint` restores weights, optimizer, RNG and recorded input
identity; it rebuilds CUDA graph residency, addresses and compiler state. Its
`--snapshot-from` and the selected/preparation region checkers narrow new faults,
but a passing reconstructed replay does not reproduce the original process history.
`preparation_staging_diagnostics` splits cotangent copies from backward replay;
workspace/fusion probes and sanitizer remain opt-in historical regression tools.
Preserve failure evidence and report partial/interrupted tests accurately. The
settled 2.14 investigation is not a mandate for repeated full diagnostic runs.

## Lean training metrics

Normal logging is every 200 steps plus first/final; rolling checkpoints remain
every 1000. Keep byte NLL, emission rate, predicted mean probability and host-wall
ms/step from the logging interval. Compact replay hit/capture/eviction counters,
actual-versus-served coarse-token volume and cumulative ceiling skips reuse the
existing bounded routing metadata transfer. No extra item(), per-step snapshot,
phase fence, full probability transfer or kernel/pointer journal belongs on hits.

`ceiling_events.jsonl` receives buffered skip events only: step, source offset/book,
original row, first triggering level, sampled G-route counts and eligible counts.
A window occurrence counts once across routes/levels; distinct source windows are
reported separately. Flush at regular logs/final/CPU-only exception handling.
`training-summary.json` retains final counters before validation clears runtime.
The ceiling is model policy, not cache admission: accepted rows keep their normal
loss weighting, rejected groups keep their probability penalty, and normal
residency planning still applies to remaining work. Shared preparation may have
run before rejection is known.

Read replay counters by region: selected/reward `hits` exclude the first execution
of a newly captured entry; reward `replays` includes it. Upstream/layout/result
hits include that execution. Capture counters are cumulative, not the current
resident graph count. Use before/after deltas and served-token volumes when
comparing coverage; do not infer it from the number of resident shapes alone.

## Simplified native controls and fusion authority

Reward restoration now builds a compact route-to-reward index map and uses native
compiled gathers/where. There is no separate Triton reward-restore kernel. One
B16/G3/T16384 control with32 reward rows preserved exact float bits, including
NaN payloads and signed zero. Captured replay averaged29.01 microseconds versus
30.20 for the old custom kernel; native setup took7.94s. This one short case
supports removing the custom kernel without a measured regression; it is not an
end-to-end training speed claim. Evidence: ignored
`runs/torch215-simplification-20261203/restore-micro.json`.

FiLM/co-modulation fuse through their actual module methods; slot fusion's native
and Flex paths share its actual preparation and output modules. Compilers trace
those methods instead of reconstructing equations from weight tensors. This
preserves each norm's own epsilon, activation/projection configuration, parameter
names and identities. Coarse projections still run once per patch, fine queries
project before route expansion, and sparse metadata remains outside attention
compilation. Focused CPU formulas, gradients, configuration mutations and small
`backend='eager'` tracing controls passed; no new CUDA/Inductor equivalence is
claimed for this subsequent refactor.

The opt-in backward diagnostic uses public autograd Node pre/post hooks rather
than traversing generated callable closures or replacing generated backward
methods. Snapshots still receive incoming gradients and region/owner labels;
pre/post fences preserve GPU interval localization. A host exception inside the
node can leave an unmatched begin record because post-hooks do not run after
such exceptions; the outer training diagnostic retains its traceback.

That diagnostic also requests2.15 `enable_annotations=True` when
`torch.cuda.graph_annotations.is_available()` succeeds, recording support
explicitly. Capture scopes use the module's region name. Plain CPU annotation
metadata is saved at capture completion, before retirement removes entries from
the native live view, and exported beside the node journal as
`.annotations.json`. Availability failure is recorded and fencing still works;
normal training enables neither hooks nor annotations. Capture lifetime journals
remain independent and unchanged.


Large workspace, ownership, sparse-mask/sanitizer, optimizer-pressure and variable-
shape reproducers now live in [scripts/development](../scripts/development/README.md).
They are excluded from routine collection and subsystem selections. Duplicate GPU
compiler variants and historical experiment-report checks were removed; current
mathematical and execution-contract controls remain.


## Clean module boundaries

Model modules own every equation. `execution/compile.py` traces their actual
methods. `Allocation` describes capacity/semantic requests; `Resources` declares
ownership and dependencies. `TrainingEntry` and `ForwardEntry` in
`execution/regions.py` name captured owners, staging buffers, outputs and retained
resources. Forward-only adapters use the same capture/staging implementation;
borrowed-input validation precedes all writes, including custom padding writers.
Cache footprint accounting deduplicates static storage and private pool IDs.
Sampling, prefix deduplication and credit assignment remain in the model.

Training entrypoints use `experiments/config.py` for CLI/JSON defaults and reject
unknown fields. `experiment.py` orchestrates training; `data.py`, `model_factory.py`,
`optimizer.py`, `metrics.py`, `scoring.py` and `evaluation.py` own their respective
jobs. Its old helper imports remain available to analysis clients. Resource scopes
close input staging and replay runtimes after failures as well as successful runs.
Profilers construct architectures through the same factory and configuration.

Focused tests use explicit CPU/GPU/extended markers. Historical crash reproducers
are opt-in in `scripts/development`; they never run during ordinary training.
The disposable cleanup verification suite is created outside the repository,
executed once, then deleted; only its non-executable coverage report is retained.

Cleanup and completed one-time verification: [report](../docs/CLEANUP_VERIFICATION.md). Fusion choices are components, not separate model adoption gates.
