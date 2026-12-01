# Reusable replay scheduling

## Shared execution modules

`execution/` owns the reusable mechanisms; none of these modules imports model
classes or experiment launchers:

- `replay_policy.py`: tensor-free demand, cooldown and victim ordering.
- `cache.py`: request observation, exact/compatible selection, capture/replay
  accounting, deferred replacement and reset. Adapters supply signatures,
  capacities, padding and execution callables.
- `lifetime.py`: autograd owners and completed-step retirement.
- `capture.py`: functional differentiable capture, borrowed input surfaces and
  independent backward cotangents. Resource enumeration belongs to adapters.
- `staging.py`: current-execution output publication, complete storage bindings
  and safe dependent-consumer retirement.
- `accounting.py`: measured private-pool and unique static-storage accounting.

The two-scale, per-level, nested decoder, layout and result adapters retain their
computation boundaries, eligibility, admission thresholds and budget decisions.
Sampling, credit assignment, penalties and byte/RL loss assembly remain outside
generic infrastructure. Static baseline whole-step replay is unchanged.

### Buffer contract

A publication binds a producer owner/output slot to device, dtype, shape,
stride, storage offset and storage identity. Keys contain stable producer
identities and tensor metadata; they contain neither a per-call marker nor a
strong producer reference that would keep retired graph pools in demand history.
The registry is valid only for the current execution. Whole-output detached
aliases used by no-grad rewards remain borrowable; arbitrary views, changed
layouts and transient eager tensors use independent staging.

Autograd consumers retain producer owners. A producer checks both its own uses
and borrowed consumers before replay: unfinished or retained backward raises
before static buffers are overwritten. Completing a normal backward, including
parameter-only or input-only `autograd.grad`, permits reuse even if a diagnostic
result remains reachable. Retained graphs continue
to block retirement until released. This closes an old gap where owner lifetime
protected allocation but did not protect contents from a later replay.

Producer replacement removes future bindings and retires obsolete consumers at
the existing completed-step boundary. Clear/reset removes cache residency, while
live autograd contexts still own their resources. It does not authorize replay
over data needed by retained backward. Forward-only reward costs still require
independent copies before reuse/eviction. Synchronization and collection timing
remain adapter-controlled; this extraction adds no device-memory limit.

`execution/replay_policy.py` is a pure-Python module with no PyTorch, model,
RL-objective, dataset or CUDA dependencies. It supplies `BucketDemand` and
`smallest_compatible`. Reward and selected-route replay use this shared policy.
The older savings scheduler and historical retained/legacy policies are archived
under `archive/execution_legacy/`; bucket scheduling is the active implementation.

## Adapter contract

1. Construct a fresh policy/cache per execution configuration. Supply opaque,
   hashable request keys including execution semantics (dtype, layout, grad mode,
   architecture/objective configuration or a configuration-generation identifier).
   Incompatible computations must never share a cache key.
2. Bucket dimensions in the adapter. The policy does not assume tokens, rows,
   batch sizes, a hierarchy, or any particular bucket width.
3. Call `observe(request_key)` once per request, **before** selecting a larger
   compatible graph. Its Boolean result indicates repeated-demand/cooldown
   admission, not permission to exceed memory or violate graph lifetime.
4. Prefer an exact entry; `smallest_compatible` can select a larger entry using
   adapter-provided signature, capacity and cost functions. It compares every
   capacity dimension. A compatible hit must not erase exact-bucket demand.
5. Before beginning an admitted capture attempt, call `captured()`. Memory
   budgets, estimated capture footprint, retry backoff and capture execution
   belong to the adapter.
6. Call `accessed(actual_graph_key)` when replaying. When capacity is needed,
   `eviction_order(keys)` prefers graphs without recent exact demand, then oldest
   replay access. The forward-only adapter decides how many victims release enough memory.
   Selected, per-level and nested training adapters defer these decisions to their
   completed-step boundary. A full cache temporarily uses compatible replay
   or compiled execution while replacement waits for a safe boundary.
7. Release victims only when safe, then call `forget(key)`. Demand history is
   deliberately preserved so an evicted graph can be admitted again. Training
   graphs use deferred completed-step eviction. Each autograd call pins its
   replay owner and attention buffers. The adapter waits for live autograd
   contexts to disappear, completes CUDA work, and collects retired graph cycles
   at that boundary. Forward-only outputs must have independent ownership
   before their captured storage is released.
8. Clear resources safely and call `reset()` when clearing a cache. Rebuild the
   adapter and captures when changing model/objective semantics in place.

Defaults: four requests within 32 calls, 64-call capture cooldown. These are
constructor settings; `observe(..., hits=...)` supports the reward adapter's
existing admission override. No lifetime capture cap or permanent shape blacklist.

The policy returns scheduling decisions only. It does not inspect tensors,
allocate memory, synchronize devices, or validate a model's padding semantics.
Architecture-specific capture/resource adapters therefore still require their
own gradient, optimizer and memory checks after structural changes.

## Verification

`tests/test_replay_policy.py` checks generic multidimensional compatibility,
configurable admission/cooldown, eviction metadata cleanup, recapture and reset.
`tests/test_bucket_demand.py` checks requested demand through fallback accesses,
LRU ordering, reward memory-pressure selection, deferred selected eviction
and live-autograd ownership.
This extraction preserves the prepared four-request/32-call, 64-cooldown policy;
existing profiling results remain applicable. No model math or capture boundary
was changed.

## Completed-step training graph replacement (2026-12-01)

The temporary retain-until-run-end workaround is superseded. Default bucket
selected graphs, per-level encoder/gate regions and nested selected decoders
record replacement demand during forward, then retire at the explicit boundary
AFTER backward, optimizer and release of result tensors. Forward never evicts.
The residency cap and admission/cooldown remain; they no longer act as a lifetime
capture cap. Byte encoder/shared preparation preserve their two-hit admission;
intermediate policy/selected/nested defaults use four-in32 and64 cooldown.

`OwnedReplay` wraps replay outputs with an identity autograd edge. An output edge
observes completed parameter-only gradient queries that an input edge may miss. Its
context strongly owns the callable, module and mask/RoPE snapshot; the owner
tracks contexts weakly. Even a retained completed autograd graph delays eviction.
At a pending eviction, synchronize CUDA before cyclic collection, choose a
policy victim with no live contexts, remove it, collect graph/function cycles
and release free allocator blocks at that safe point. A maximum of one pending
replacement per bucket cache is kept; no unbounded retired-graph list. Busy
owners keep their resident slot, and new requests temporarily fall back.

Fresh owners are required: rebuild runtime adapters/captures when loading the
new code. Forward-only reward ownership/eviction is unchanged. Long-run absence
of the previously rare illegal access cannot be
proved by the focused tests; the earlier crash mechanism was not conclusively
localized in a local fail-before/pass-after experiment.

## Defaults, auxiliary variants and cache-byte accounting

The training and benchmark CLIs, RewardGraphs and AttentionBackboneGraphs default
to `bucket`, the only supported scheduler. Historical retained/legacy/coverage
configurations are not silently migrated: training with those policy names is
rejected. Their source and tests are preserved in the archive.

Encoder/preparation, two-scale policy/layout, and joint-result adapters have
bounded demand-driven replacement. Byte encoder/preparation/layout retain their
two-hit admission; intermediate policy and joint results use four-in32 and64
cooldown. No first-one or first-two lifetime lock remains. Their boundaries are
called by the parent adapter. Three-scale models use one pool/encoder/gate region
per policy level and dedicated nested decoders. Sampling, metadata and prefix
dedup stay outside capture; the joint result region covers both policy losses
and gradients. The separate stage-only cache is retired.

Per-level keys include input layout, capacity and borrowed producer storage
identity. An autograd consumer pins its producer owners; dependent captures are
pruned safely after producer replacement. Pool preparation stays separate to
preserve unused-parameter `grad=None` semantics. A larger compatible graph can
serve a request without erasing repeated demand for a closer-capacity capture.
Unused historical `cuda_graph_post`/`coarse_replay_delay` config metadata remains
readable; the old CLI controls are removed. A caller requesting stage-only
execution gets an explicit error; static baselines use full-step replay.

Reward-cache limits apply to measured private graph pools plus unique static
input storage (shared inputs count once). Model-shared mask/RoPE tables and
parameters are not recharged as input copies. There is no aggregate-half-device
limit, fixed512-MiB estimate, or guessed2-GiB eager workspace reservation.
Measured footprints can guide which reward cache entries to release before a
capture; estimates do not deny default bucket capture. Actual measured residency
after capture determines retention. If a single entry exceeds the configured
cache budget, execute that graph for this batch, copy costs, then discard it.
Cooldown permits future attempts or recovery after a budget change. Byte budgets
and decisions are visible in cache stats. Actual OOM/capture failures propagate;
there is no automatic OOM retry or silent execution substitution. Full-size
memory tests remain required before large training, since cache budgets cannot
promise every model/workspace fits hardware.
