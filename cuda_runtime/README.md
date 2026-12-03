# CUDA runtime

Model-independent compilation, CUDA graph capture, buffer ownership, scheduling
and shared memory residency. This package imports no model or experiment modules.
Model-specific adapters live in `model/runtime/` and supply the actual computation,
shape compatibility, resources and dependencies.

## Inventory

| Module | Responsibility |
| --- | --- |
| `spec.py` | Allocation and retained-resource contracts |
| `compile.py` | Compile actual module methods with isolated execution contexts |
| `capture.py` | Differentiable and forward-only capture |
| `regions.py` | Explicit training/forward entries and retained tensor inventory |
| `lifetime.py` | Replay ownership, backward completion and overwrite protection |
| `staging.py` | Producer-buffer publication, validated borrowing and binding identity |
| `cache.py` | Compatible serving, capture admission and safe replacement bookkeeping |
| `replay_policy.py` | Repeated-demand admission and demand-aware LRU scheduling |
| `residency.py` | Shared accounting, reclamation and remaining-step headroom planning |
| `estimates.py` | Forecast memory requirements from measured allocation features |
| `accounting.py` | Deduplicate retained storage and private-pool footprints |
| `memory_metrics.py` | Preserve reporting peaks across residency measurement resets |
| `backend_lifetime.py` | Version-checked Inductor benchmark/module ownership guards |

## Environment

Use PyTorch 2.15.0+cu132 with `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero.
Backend ownership guards require review when upgrading PyTorch.

## Integration contracts

- Model methods remain the sole mathematical implementation. Compile them with
  `CompiledMethod`; replay must not reconstruct norms, projections or losses.
- Prepare masks and position resources before capture. Retain the actual tensors
  used by each graph, including older masks/RoPE tables after module buffers grow.
- Capture keys include device, dtype, layouts, gradient/autocast modes, semantic
  options and borrowed producer bindings. Keys must not retain replay owners.
- `Allocation` describes capacity, semantic measurement context and upcoming
  staging bytes. Feature vectors include relevant products such as rows × length.
- `Resources` declares owners, actual producer dependencies, retained tensors,
  private pools and shared model storage. Shared storage counts once.
- Register cooperating caches with one `ResidencyManager` per serialized pipeline
  on one CUDA device. Concurrent steps and nested capture measurements are unsupported.
- Describe/observe requested demand before compatible selection. Capture denial
  must preserve usable replay service. Native fallback remains available.
- Reserve before large gather/pad/staging allocations; include remaining backward
  and optimizer work, not only the next forward. A compatible serving owner must
  remain protected during planning.

## Lifetimes and step boundaries

Use `manager.begin_step()` for an optimizer step, or `begin_chunk()` for each
explicit microbatch. The latter preserves pins and observations across chunks.
After backward, optimizer update and release of temporary results, call
`manager.end_step()` and each cache's `finish()`.

Retirement protects active autograd owners and producer dependencies. Release
callbacks drop entries and adapter-held references; the coordinator handles safe
collection and physical remeasurement. Dictionary removal alone does not prove a
shared CUDA pool was freed. Reset requires quiescence and does not synchronize
for the caller. Never bypass retained-backward or overwrite protection.

Published persistent outputs can be borrowed through `OutputRegistry`. Include
binding identities in consumer keys and validate borrowed inputs before any
staging write. Pointer equality alone is insufficient, especially for empty
storages. Backward cotangents require private owned storage; accumulated gradients
must survive subsequent replay-buffer reuse. Preserve exact `grad=None` patterns.
Forward-only replay also reuses output storage: copy results that must outlive it.

## Scheduling and memory choices

The active policy is adaptive `bucket`, with compatible larger-capacity replay.
Default demand admission is four requests in 32 calls and a 64-call capture
cooldown; encoder/preparation/layout regions use two-hit admission. Local counts
bound residency, not lifetime captures. There are no permanent per-shape bans.
Eviction ranks actual replay recency first, including service through a larger
compatible graph. Recent exact requests only break recency ties; they cannot
displace a graph actively serving other requested shapes. Shared pressure uses
the most recent access within each dependency closure and still protects live owners.

Optional eviction has one additional veto: if a graph in the proposed victim
closure has strictly greater componentwise capacity than the challenger and had
an exact request in its region's last 64 calls, veto that decision
without changing admission counts or the capture clock. Requested keys,
not compatible serving accesses, drive the veto, so a large graph can age out
while serving smaller requests. The check is constant-time per closure member,
using a bounded deque/dictionary; it adds no coverage scans or cost model and runs
before eviction synchronization/collection. Existing 4-in-32 admission, 64-call
capture cooldown, memory-refusal backoff and mandatory headroom reclamation remain.

Repeated recent-request vetoes are remembered at `ReplayCache.observe`, alongside
the capture cooldown. This early gate checks only the known victim's presence,
capacity and request clock; it clears when that victim is removed or no longer
recently required. It does not reset admission counts or capture timing. Full-cache
victims are also checked before memory approval. This avoids repeating forecasts,
allocator inventory and victim planning for an already vetoed admission.

Shared pressure reclaims eligible dependency closures across caches. Native
complete-step headroom, capture transient workspace and retained graph residency
are distinct requirements. Ordinary allocator reserve can be reused; graph-private
slack is not interchangeable with it. Measure capture growth before unrelated
retirement, and account for shared storage/pools once.

Forecasts use recent demand and measured evidence, not a permanent lifetime peak.
Complete-step extrapolation anchors the measured native peak and charges growth
to the measured suffix of each changed region. More reward rows therefore do
not multiply the fixed encoder/selected work. Suffixes include backward; their
growth can overlap, so charging several changes remains conservative. Exact
measurements, neighboring evidence and per-region error margins still apply.
Initial native calibration remains; new capacities can be observed on ordinary
misses without disabling upstream replay. Unchanged refusal backoff avoids repeated
expensive reclamation. Unknown shapes and fragmentation remain uncertain: native
forecasts are advisory, actual OOMs propagate, and batch/G/precision are never
silently reduced. Use `memory_metrics` for reported peaks.

## Using and checking changes

```python
from cuda_runtime.compile import CompiledMethod
compiled = CompiledMethod('compute')
y = compiled(region, x)  # calls the region's actual compute method
```

See `model/runtime/` for complete training adapters. Fixed baselines replay the
whole optimizer step; dynamic hierarchies replay stable regions. RoPE capacity
is reserved before compilation and sliced dynamically instead of replacing
exact-length buffers on each coarse shape.

Use focused output/gradient/optimizer and ownership controls for changed behavior.
The CPU suite is bounded to one minute and the shared GPU workflow to ten minutes,
including compilation. Variable-shape pressure and load tests are run only when relevant,
never automatically before training. Profiling lives in `profiling/`; the single
standalone load command is `diagnostics.stress_training`. Performance evidence
should distinguish compilation/capture from warmed timing, and replay hit rate
from actual/padded token volume. No historical run result is a current correctness
or capacity guarantee.

Local cache limits and shared memory pressure use the same residency retirement
transaction. A standalone cache lazily creates the same coordinator when a
replacement is needed; without an optimizer-step lifecycle it performs no
calibration. First-step calibration is tracked by observed autocast modes, with
no separate pending-calibration flag. `ReplayCache` owns scheduling counters; model adapters own only
computation, padding and retained buffers. Optional capture journals live in
`diagnostics.capture_journal`; run provenance lives in `experiments.tools.provenance`.

## PyTorch 2.15 native runtime APIs

Private reservation uses `memory_stats_as_nested_dict()` per-pool counters.
Snapshots omit traces and remain confined to allocation/accounting events; live
allocated bytes and outside-pool cotangents are still accounted separately.
Captured resources declare the actual `CUDAGraph.pools()` identities, discovered
through a scoped native capture-end hook rather than inferred from new pools.

Pending count replacements across registered caches retire in one completed-step
transaction: one quiescence and one post-release collection/remeasurement. Physical
pressure still reclaims incrementally and verifies bytes actually released.
Full training caches preview memory feasibility without reclaiming other regions.
The preview credits deduplicated private pools without live autograd consumers;
actual reservation/reclamation happens only when a local slot is available for
capture. Compatible replay remains available while replacement is deferred.
Forward capture uses one explicit stream for warmup and capture and relies on
native `torch.cuda.graph` entry for synchronization/cache preparation.

After releasing an entry, collection first handles young cycles and allocator
cache release. It escalates to a full Python collection if a retired owner or an
exclusive private pool remains. The initial quiescent collection and post-release
physical accounting remain; a full compiler/model heap scan is no longer repeated
unconditionally after every victim.

The journal uses removable native lifecycle hooks. Replay-end is an enqueue
notification, **not GPU completion**, and never authorizes retirement.

Put one-off runtime checks and debugging reproductions in [`tmp/`](../tmp/README.md). Keep reusable diagnostics in `diagnostics/` and remove scratch files when finished.

Capture uses independent per-entry reward pools and storage-sharing detached
parameter leaves. For experimental evidence and migration findings, see
[PyTorch 2.15 runtime controls](../docs/reports/PYTORCH_215_RUNTIME_CONTROLS.md).
Replay-turnover investigations and timing comparisons are in
[the turnover report](../docs/reports/REPLAY_CAPTURE_TURNOVER.md).
