# Reusable replay scheduling

`execution/replay_policy.py` is a pure-Python module with no PyTorch, model,
RL-objective, dataset or CUDA dependencies. It supplies `BucketDemand` and
`smallest_compatible`. Reward and selected-route replay use this shared policy.
The older experimental savings scheduler remains in `experiments/replay_capacity.py`;
it is not used by bucket-demand replay.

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
   replay access. The adapter decides how many victims release enough memory.
7. Release victims only when safe, then call `forget(key)`. Demand history is
   deliberately preserved so an evicted graph can be admitted again. Training
   graphs must survive their backward/optimizer step; forward-only outputs must
   have independent ownership before their captured storage is released.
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
LRU ordering, memory-pressure selection and completed-step retirement integration.
This extraction preserves the prepared four-request/32-call, 64-cooldown policy;
existing profiling results remain applicable. No model math or capture boundary
was changed.
