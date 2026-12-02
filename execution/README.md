# Reusable CUDA replay infrastructure

`execution/` manages replay scheduling, buffer ownership and shared memory
residency. It imports no model or experiment modules. Use it for regions of any
model whose captured computation has stable tensor layouts and semantics.

The model adapter chooses **what** to execute and which shapes are compatible;
this package manages **when** to capture, serve or retire those regions. Sampling,
route equivalence, padding masks, gradient restoration, losses and credit assignment
stay in model/training code. There is no hierarchy-specific executor to inherit.

## Components

| Module | Responsibility |
|---|---|
| [spec.py](spec.py) | Explicit `Allocation`, `Resources` and metadata-only `TensorSpec` contracts |
| [replay_policy.py](replay_policy.py) | Tensor-free repeated-demand admission and demand-aware LRU |
| [cache.py](cache.py) | Request/serving/capture bookkeeping and completed-step replacement |
| [capture.py](capture.py) | Differentiable `capture_autograd` and no-grad `capture_forward` |
| [lifetime.py](lifetime.py) | `OwnedReplay`, overwrite protection and autograd resource lifetime |
| [staging.py](staging.py) | Published producer buffers, validated borrowing and binding identities |
| [residency.py](residency.py) | Cross-cache reclamation and empirical remaining-step headroom |
| [estimates.py](estimates.py) | Forecasting from measured allocation features |
| [memory_metrics.py](memory_metrics.py) | Peak-stat ledger shared by calibration and reporting |
| [backend_lifetime.py](backend_lifetime.py) | Explicit, version-checked Inductor benchmark/module ownership compatibility guards |
| [accounting.py](accounting.py) | Legacy-shaped reward-entry footprint helper; optional, not the generic resource interface |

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

For three scales, register more encoder/preparation/decoder regions and their
dependencies through these same contracts. In the current fast hierarchy method,
intermediate policy-producing regions stay differentiable across unique prefixes;
the one-NTP/no-grad-reward split occurs only after the final gate. That split is
a model-method choice, not a rule enforced by this package. Do not revive a
separate stage-only replay backend for another architecture.

## Where the surrounding scripts fit

These are consumers and diagnostics, not dependencies of the generic package.
Paths below are relative to the repository root.

| File | Job |
|---|---|
| [experiments/experiment.py](../experiments/experiment.py) | Training/evaluation integration, optimizer/configuration and step-boundary calls; can launch real training. |
| [experiments/backbone_graph.py](../experiments/backbone_graph.py) | Hierarchy runtime composition, selected/reward execution and coordination of level/cache boundaries. |
| [experiments/region_graph.py](../experiments/region_graph.py) | Model-specific encoder/gate, separate pool preparation, selected decoder and result/loss region adapters. |
| [experiments/policy_graph.py](../experiments/policy_graph.py) | Deterministic policy/layout preparation; actual random draws remain outside replay. |
| [experiments/multiscale_graph.py](../experiments/multiscale_graph.py) | Nested selected/reward decoder adapter, multilevel capacities and pre-materialization reservations; uses the same residency/cache machinery. |
| [experiments/residency_adapter.py](../experiments/residency_adapter.py) | Registers those caches; translates model capacity/resource layouts into generic contracts. |
| [experiments/compiled_baseline.py](../experiments/compiled_baseline.py) | Compiles a gate-free model's whole loss; this is compilation, not a complete optimizer-step replay. |
| [experiments/static_baseline_step.py](../experiments/static_baseline_step.py) | Fixed-shape baseline replay including backward and fused capturable AdamW; restores warmup/capture state and keeps LR device storage stable. Separate from dynamic hierarchy region orchestration. |
| [experiments/hierarchy_readiness.py](../experiments/hierarchy_readiness.py) | `runtime(model, config)` factory plus `config`, `preflight`, `shape-shift`, `profile` commands. Pass `--config` for the intended architecture; its default is an older narrow preset. |
| [experiments/multiscale_readiness.py](../experiments/multiscale_readiness.py) | Three-scale `preflight`/`profile` using an explicit config; includes empty-upper-tier coverage. |
| [experiments/check_residency_shift.py](../experiments/check_residency_shift.py) | Two-scale noisy20%→2%→30% forced-route stress; `--dense` instead runs warmed60%. Uses real configured optimizer updates and training bytes, not a full epoch. |
| [experiments/profile_global_middle.py](../experiments/profile_global_middle.py) | Random-init baseline/hierarchy timing, utilization and trace comparison with global middle attention (`--width`); LR0 optimizer work, not fitting. Builds its own preset rather than consuming arbitrary configs. |
| [experiments/profile_pool_training.py](../experiments/profile_pool_training.py) | G3/G5 channel/Flex comparison on fixed checkpoint-derived presets, LR0. Depends on historical run paths; not the generic architecture profiler. |
| [experiments/report_multiscale_readiness.py](../experiments/report_multiscale_readiness.py) | Reads diagnostic reports into a summary; no GPU work. Its report labels assume the prepared narrow three-scale preset. |
| [experiments/pg19_queue.py](../experiments/pg19_queue.py) | **Launches full training** from explicit manifests/configs in isolated serial workers; advisory hierarchy preflight, then advances after failures. Not a replay verification command. |
| [experiments/train_with_diagnostics.py](../experiments/train_with_diagnostics.py) | **Launches training**, optionally after exact-config advisory preflight, with bounded CPU region journals, batch offsets, kernel lifetime tracing and rolling optimizer/RNG state at the normal checkpoint cadence. Opt-in diagnostic run, not the default trainer. |
| [experiments/training_telemetry.py](../experiments/training_telemetry.py) | CPU counters, compact regular reports and buffered ceiling-only events; consumes existing host metadata, performs no CUDA work. |
| [experiments/trace_kernel_lifetime.py](../experiments/trace_kernel_lifetime.py) | Diagnostic context recording backend kernel load/close identities without retaining owners or adding GPU work. It does not by itself identify an asynchronously failing kernel. |

The convenience wrappers
[check-pg19-hierarchy-readiness.sh](../experiments/check-pg19-hierarchy-readiness.sh)
and [check-pg19-multiscale.sh](../experiments/check-pg19-multiscale.sh) queue
diagnostics, not full training. They contain historical preset/run assumptions;
the multiscale wrapper also waits for a named protected run's successful
training/validation. Prefer the explicit Python commands/configs above for new
architectures. Diagnostics execute optimizer kernels and some perform real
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
before capture should call it before compilation too. The audited Torch2.14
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
- [test_execution_equivalence.py](../tests/test_execution_equivalence.py): existing
  model adapters, actual BF16 gradients/updates and empty-stage transitions.

CUDA/compile-marked checks require `pytest -o addopts= ...`; the default test
selection excludes them. Existing model adapters illustrate integration; they
are consumers of this package, not prerequisites for using it. Historical
measurements are preserved in [the documentation archive](../archive/docs/2026-12-02-cleanup/README.md).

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

`model/fused_regions.py` isolates native RMSNorm/MLP compilation by stable semantic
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
Byte encoder/preparation/layout use two-hit admission; intermediate policy,
selected/nested and joint-result regions normally use four requests in32 calls,
with64-call cooldown. Overrides must be validated and propagated to nested
adapters. Observe requested demand before compatible selection and apply any
adapter-only capture veto **before resolution**, preserving compatible service.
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

## Measurement evidence and limits

RTX5090, Torch2.14.1+cu132, BF16, CPU threads1. These are historical isolated
measurements, not guarantees for a changing policy or the latest diagnostic run:

| Control | Result | Interpretation |
|---|---|---|
| Width256 two-scale extraction; B16×16k/G3,320 warmup +500 LR0 optimizer steps |92.56→92.64ms;16.178GiB reserved unchanged | Extraction preserved measured speed/memory; no demonstrated speedup. |
| Width128 current versus earlier random-init profile, same B/context/G |50.439→44.554ms; current98.756% GPU utilization,10.301GiB reserved | Separate passes, not interleaved repetitions or attribution to one change. |
| Width256 noisy20%→2%→30%,832 real optimizer steps | Passed;29.904GiB maximum reserved;8/8 selected/reward captures,27 shared-pressure retirements | Includes compilation/calibration/adaptation, not a steady throughput benchmark. Final replay coverage was reduced by reclamation. |
| Width256 warm20% then80 steps near60% | Passed;24.996GiB reserved in dense hold | Advisory capacity check for that history only. |

FP32 two-region scheduling control has bitwise-equal own gradients and AdamW
updates/moments through shape changes and pressure retirement. Actual two-/three-
scale BF16 checks preserve `grad=None` and step counters, but are numerical,
not bitwise equality. Worst gate/pool gradient relative L2 differences in the
shared-residency controls were0.731%/0.549%; first-step near-zero gradient/sign
changes produced pool update differences up to6.86% and absolute parameter
changes up to2e-4 at LR1e-4. Matched-gradient AdamW tests isolate optimizer
execution and must not be presented as own-gradient equivalence. Long independent
BF16 rollouts can diverge and sample different routes despite identical RNG.

Measure warmed end-to-end wall time, median/P95, utilization, peak reserved memory,
actual requested/served capacities, captures/evictions and total adaptation time.
Profiler traces perturb execution; kernel-name bins mix fused work and are not
independent removable costs. CUDA event waits include queued GPU work. Explicit
copies exclude gather/index traffic; pool-attention kernels exclude shared K/V
preparation. Keep cold compilation separate and never infer total speed from
replay medians alone. No new GPU measurements were made during documentation cleanup.

## CUDA failure diagnostics

The128D lambda0.1 error700 cause remains unresolved. Confirmed ownership,
borrowing, microbatch-lifetime, forecast and adapter-veto bugs were fixed, but no
failure-before/fix-after reproduction tied them to that training fault. The
step9,777 retry followed an all-NUL16k window with nearly full emission; this
is a trigger candidate, not proof of data corruption or a kernel defect.
Replaying9,001–9,777 from model/optimizer/RNG and recorded inputs passed; graph
residency/timing were rebuilt. The saved dense reward forward passed memcheck
with0 errors, without the historical live selected-autograd/cache overlap.
See the [archived audit](../archive/docs/2026-12-02-cleanup/CUDA_MEMORY_AUDIT.md)
for controls, affected results and uncertainty. Keep actual progress in run
status/logs rather than a documentation snapshot.

`train_with_diagnostics --synchronize-regions --trace-window-lengths` launches an
opt-in training run with an upstream fence before selected, then fences after
selected, reward, backward and optimizer. A backward-post fence also includes
intervening result work; sanitizer is needed for kernel attribution. These flags
change timing. Per-batch counts cover every window/trajectory and requested/served
padding, not merely batch mean emission. Count copies reuse the existing metadata
event. Rolling optimizer/RNG state follows normal first/1,000/final checkpoints;
CPU-only failure reporting makes no CUDA queries after an error.

`replay_training_checkpoint.py` restores model/AdamW/RNG and recorded batches;
`check_replay_region.py` runs a saved region with stage fences under Compute
Sanitizer. These are diagnostics, not full-state CUDA cache restoration. Preserve
failed-run evidence. A failed full-model graph-liveness experiment that requested
64GiB through a dense fallback is invalid evidence about production memory use.
The corrected per-window emission penalty is a separate methodology change,
not a demonstrated repair for the CUDA fault.


Optimizer integration note: `make_optimizer` now splits LR groups to exclude
bias/norm decay while preserving gate-output overrides. Static baseline replay
already consumes every optimizer group; keep each group's LR storage stable.
Independent per-scale emission penalties are model/loss code, not scheduler
behavior. Existing frozen processes retain their original objective and groups;
old optimizer state cannot be loaded directly into the new group layout.


## Fusion compilation and replay controls (2026-12-02)

FiLM and co-modulation compile their complete arithmetic through `_CompiledRegion`.
Slot-Flex now compiles preparation (norms/projections, padded K/V, patch prefix and
sparse metadata) and output projection/residual in the same context-isolated
infrastructure. Fine queries project before route broadcast, coarse slots before
byte alignment. Flex attention retains its own context-isolated compiler;
BlockMask assembly remains outside arithmetic compilation. Enclosing selected
and reward graphs replay all these operations through the same scheduler and
ownership rules. The model compile setting controls fusion arithmetic. No new
replay backend, lifetime cap, batch/G reduction or optimizer substitution is used.

Slot-Flex inherits the fine decoder head count at each fusion level; no independent
model-level fusion-head default exists. Current four-head128D/256D backbones use
four fusion heads. Direct single-head fusion remains single-head. Checkpoint
parameter shapes are unchanged by head count, but attention partitioning changes;
comparisons to older two-head fusions must identify this architectural difference.

`tests/test_fusion_execution.py` covers128D and256D FiLM/co-modulation/four-head
Flex with native references, BF16 forward, input/parameter gradients, own-gradient
AdamW updates/moments, matching grad=None, changed masks under replay, capacity
and byte-length growth/shrink/revisit, empty coarse states and no-grad BF16 reward
replay. Each optimizer comparison starts from matched weights/moments. All six
target configurations passed across focused runs. Worst per-tensor gradient /
moment relative L2 errors: FiLM2.213%/1.850%, co-modulation2.255%/2.113%,
four-head Flex1.491%/1.358%. Parameter absolute differences are checked within
2.1e-4 at LR1e-4; these are BF16 numerical controls, not bitwise equivalence.
The15 CPU checks also cover causal formulas, unequal widths, sparse metadata
coverage and inherited heads at both levels; three CUDA cases were skipped in
that CPU-only pass. No full-model training/capacity or scheduling benchmark is
implied by these fusion-only controls.

Short isolated GPU-event comparison: RTX5090, BF16, width128, fine length16k,
coarse capacity5120, synthetic25% boundaries, selected B16 forward/backward and
reward B32 no-grad forward;10 warmed replays followed by30 measured. No optimizer
work or training. All rows use CUDA replay; the Flex control leaves only its
surrounding arithmetic uncompiled (attention remains compiled).

| Fusion | Selected F+B ms | Reward forward ms |
|---|---:|---:|
| FiLM compiled |2.748|0.614|
| Co-modulation compiled |3.469|1.134|
| Four-head Flex, uncompiled arithmetic |7.643|5.400|
| Four-head Flex, compiled arithmetic |6.989|4.087|

Flex improves8.6%/24.3% respectively, while selected live reserved memory grows
2.043→2.354GiB; reward live reserve falls2.080→1.900GiB. These are allocator
reserves after warmup, not full-model peaks. Setup/compile is excluded, clocks
unlocked, one short pass per mode, and allocator/compiler history is shared by
serial cases. They establish a local measured tradeoff, not training throughput,
GPU utilization or matched model quality. Raw controls, hashes and benchmark
source: ignored `runs/fusion-readiness-20261202/`. No training was launched.


Fusion scaling extension: the same warmed GPU-event protocol also completed
fine/coarse128/128,256/256,128/256,512/512 and512/256 (all four heads). Selected
B16 F+B at512/512 costs12.88/18.00/36.30ms for FiLM/co-modulation/Flex; reward B32
forward costs2.80/5.97/19.29ms. Warmed reserved memory is4.62/4.94/8.98GiB selected
and2.93/3.46/6.90GiB reward, including inputs and graph buffers. At512/256 selected
times become11.54/16.64/35.69ms: projected fine-width work dominates much of Flex.
The full runtime/VRAM matrices and caveats are in ignored
`runs/fusion-readiness-20261202/SCALING.md` and `scaling.json`. These are module
scaling measurements, not512D own-gradient optimizer equivalence or full-model
capacity claims. No training was launched.


The training compute ceiling is model policy, not cache admission. Current PG19
presets choose50%; it is adjustable/disableable. Per-window rejected route groups
are filtered **before** decoder adapters/capture, leaving other batch windows
active. The percentage is computed alongside routing layout; rejection flags
share its existing metadata transfer. Rejected masks are zeroed only for execution
layout, with original samples retained for reporting/direct penalties. All-accepted
steps retain loss replay. Mixed rejection assembles the masked loss natively;
selected/reward replay still serves accepted rows. Unknown shapes, padding and
retained pools remain subject to normal shared headroom planning. Shared pool
preparation may already have run before rejection is known. Current tests cover
mixed and all-rejected groups, original batch loss weighting and gradient flow.

Ceiling verification:32 focused CPU checks passed (including two-/three-scale
mixed rejection and all-rejected cases);7 trainer/diagnostic/protocol checks also
passed. The7 dedicated CPU ceiling/filter cases additionally compare actual
own-gradient AdamW updates/moments. One CUDA control passed with the128D
architecture at B2/T256/G3 across accepted, mixed, all-rejected and revisit
phases, exercising selected replay and comparing native/replay losses and
parameter gradients. Its286s elapsed included cold compilation, not a throughput
measurement. Three-scale ceiling behavior has CPU controls; no new full-size
capacity/profile or training run was launched for this change.


## Lean training metrics

Normal training uses asynchronous execution, logs every200 steps plus first/final,
and keeps the existing1,000-step rolling checkpoint cadence. It does not enable
phase fences, per-batch full token journals, tensor-pointer/kernel lifetime traces,
or optimizer/RNG diagnostic checkpoints. Use `experiments.train_with_diagnostics`
explicitly for those investigations; its synchronization and detailed window
journals remain separate opt-in flags. `--detailed-replay-logging` restores full
residency/scheduler log detail when needed.

Regular logs retain byte NLL, emission rate, predicted mean probability, host-wall
ms/step over the logging interval, and compact replay hit/capture/eviction counters.
The fast hierarchy's existing routing metadata transfer also carries bounded B×G
integer counts; CPU aggregation records true per-row coarse-token volume versus
actual served/padded capacity. Compatible larger graphs are charged their served
capacity. Historical `logical_token_slots` counters use batch maxima; use the new
actual-volume fields for actual per-sequence tokens. No new probability-array
transfer, .item(), phase synchronization or telemetry memory snapshot is added.
Functional residency calibration/accounting remains enabled.

Cumulative ceiling fields include windows examined/skipped, skip percentage,
batches with a skip and trigger counts by emission level. Each window occurrence
is counted once overall across its trajectories/levels. Distinct source-window
count is reported separately. Metadata coverage and per-level observed-window
counts make unsupported/non-fast diagnostic paths visible rather than presenting
an unobserved zero as a measured result.

`ceiling_events.jsonl` receives **only skips**: step, original batch row, source
byte offset, book index, first triggering level and sampled G-route counts with
eligible counts. Events remain buffered until a regular logging boundary/final
flush, with CPU-only flush on exceptions. Normal batches produce no event rows.
`training-summary.json` retains final cumulative counters and compact replay
statistics before validation/runtime clearing. Existing full diagnostics remain
available without changing the50% per-window ceiling semantics.

Lightweight-telemetry checks passed:31 focused CPU checks, plus8 expanded
telemetry cases covering native/fast two-/three-scale paths and dedup on/off.
One CUDA replay check passed in82.83s including compilation, with exact expected
cumulative skip counts and buffered events across accepted/mixed/all-rejected
windows. CPU controls verify unchanged RNG, losses and gradients, exception flush,
source/book identity, first-trigger attribution and compact reports. No throughput
benchmark or full training was launched for the telemetry change.
