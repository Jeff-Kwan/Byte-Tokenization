# PyTorch 2.15 runtime and simplification controls

Historical measurements and correctness outcomes moved from the runtime and
test READMEs. This cleanup ran no new tests or benchmarks. These observations
apply to the implementations and workloads described below, not every future
configuration. Current usage is in the directory READMEs; detailed contracts are
in [the implementation reference](IMPLEMENTATION_REFERENCE.md).

## Simplification comparison

Simplification check (PyTorch 2.15 / RTX 5090): matched 128D `[1,2]+[1]`,
FiLM, Flex pooling, G3, B16/T16384, real PG19 windows, LR0 AdamW, 320 warmup
and 100 measured steps, without tracing/logging/checkpoints. Before/after:
40.39/40.52 ms per step (+0.3%), 1.56 GiB peak allocated and 7.78 GiB peak
reserved in both. Short-window NVML utilization was 98.6%/92.8%; step time is
unchanged within this single comparison, but this is not a utilization guarantee.

## Native runtime candidates and controls

Quick controls: 27 CPU checks passed in 5.55s. Tiny native GPU controls matched
outputs, input/parameter gradients and own-gradient AdamW states exactly, including
unused/frozen parameters, retained backward, pool accounting and lifecycle hooks.
No full hierarchy compiler matrix, long stress or training was run for this change.

Two candidates were evaluated rather than made into permanent alternatives:

These are decisions from that development stage. The later fixed-batch,
dedup-off [shared downstream implementation](SHARED_DOWNSTREAM_REPLAY.md)
supersedes the independent-pool choice for that protocol.

- Shared serial reward-style pools passed arbitrary-order replay with copied
  outputs. A single three-shape synthetic case reduced private reservation from
  42 to 22 MiB, but after keeping only the small graph, independent pools shrank
  to 2 MiB while the shared pool retained 22 MiB. That implementation retained
  independent reward pools so sparse demand could release dense-regime residency
  without flushing all graphs.
- Native module capture passed tiny gradient/optimizer checks but reproduced
  an AccumulateGrad stream-mismatch warning. Native replay retains original
  forward outputs and thus capture-stream parameter gradient nodes. Detaching
  the captured non-view output removed the warning with identical updates,
  confirming the cause; in-place detachment cannot handle encoder output views.
  Keep storage-sharing detached parameter leaves, avoiding private closure edits
  or additional output copies. Native module capture needs an upstream fix that
  detaches retained outputs after backward capture before replacing this path.

The pool comparison measured 100 serialized replay/output-copy calls at the end:
0.0376/0.0284 ms host time for independent/shared pools. This is a tiny allocation
experiment, not a hierarchy speedup claim. Native source and
[pool-sharing semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html#sharing-memory-across-captures)
were checked against the installed 2.15 runtime.

## Shared correctness workflow

Verified after simplification on PyTorch 2.15.0 / RTX 5090: **73 CPU checks
in 13.62s**; **8 GPU observations in 133.64s** with compiler-cache reuse. The
initial cold run completed in 493.13s but exposed sensitivity of small centered
RL returns to BF16 CE differences. The gradient control now uses identical
detached returns (0.17% gate-gradient difference), while independently checking
full byte costs; tolerances were not relaxed. All 12 PG19 presets retain exact
seeded parameters, checkpoint keys, RNG state and optimizer groups.

Later learned-policy headroom, turnover and co-modulation runtime measurements
are collected in [the allocation investigation](ADAPTIVE_REPLAY_ALLOCATION.md).
