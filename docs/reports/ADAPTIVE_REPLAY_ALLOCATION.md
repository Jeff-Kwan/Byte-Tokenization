# Adaptive replay allocation: conclusions and algorithms

> Historical implementation: variable-shape replay allocation, shared providers
> and cost calibration have been retired. Measurements below retain their original
> execution context. See [the current reference](IMPLEMENTATION_REFERENCE.md).

## Decision

Production now uses the **lean economic scheduler**. The broader
bounded search remains an experimental alternative: it found no better serving
allocation on the two measured GPU traces and added planning work. Scheduler
behavior is accepted; improving extrapolated cost estimates is a separate task.
The [production verification report](LEAN_REPLAY_PRODUCTION.md) records integration, cleanup and the final check.

This report replaces the intermediate CPU allocation, capture-turnover and
co-modulation runtime investigations. Raw evidence remains in `runs/`; investigation-only implementations have been removed.

## What caused the slowdown

The small number of useful coarse capacities did not prevent turnover: admission
and shared memory reclamation could repeatedly undo each other. Complete-step
forecasts also scaled fixed work with variable reward demand, and retirement
repeated synchronization, collection and accounting work. Thus fusion arithmetic
alone did not explain practical co-modulation slowdown.

Repairs separated fixed work from variable suffix requirements, consolidated
physical feasibility and retirement, and preserved compatible replay when admission
was denied. Scheduling repairs distinguish eligibility changes, observation refresh,
physical feasibility changes and genuine capture opportunities. Stable investment
evidence survives unrelated inventory refreshes. These correctness repairs are
shared prerequisites, not advantages attributed exclusively to either policy.

## Common economic model

For recent requested demand d with weight w(d), score a resident allocation S as

    C(S) = sum_d w(d) min(native_cost(d), compatible_replay_costs(d, S)).

Replay estimates include padding. Native remains available even when a compatible
graph exists. An exchange must improve expected future serving cost enough to pay
for capture, retirement, waiting for capture opportunities and transition risk.
A 1.25 cost margin discourages marginal exchanges; ties retain incumbents.

Both candidates use four-in-32 admission, a decaying 256-step demand history and
reviews at most every 32 optimizer steps. The initial 256-step payback horizon can
extend with stable evidence, bounded by remaining training. Both bound candidate
work to four incoming graphs, 64 target allocations and a three-plan shortlist.
These are computation bounds, not permanent capture limits.

Frozen native/replay/capture/retirement anchors are prepared separately before
training, with one representative capacity per predictor region and at most four
predictor captures. Work features extrapolate from those anchors. No online
component timers or new per-component VRAM instrumentation are required.

## Lean versus longer search

| Decision | Lean rules | Broader bounded search |
| --- | --- | --- |
| Incoming ranking | Requested frequency, then gross benefit | Incremental serving improvement, then gross benefit |
| Incoming bundles | Singles and the first pair | Singles and all pairs among shortlisted candidates |
| Victim ordering | Least recent access | Lowest estimated lost service per released byte, then recency |
| Target evaluation | Complete allocation and transition | Same evaluation and safety authority |

Both add dependency closures, preserve protected regions, and evaluate successive
victim closures. The longer search explores more alternatives within the same
bounded budget; it is not exhaustive optimization. Lost-service/byte ranking is a
heuristic, while final feasibility uses shared physical accounting.

The shared manager checks retained residency, capture transients and complete-step
headroom, including live backward owners. Optional exchanges cannot destroy live
dependencies. Mandatory pressure reclamation remains distinct from economic
admission. Shared storage is counted once, actual release is verified, refusals
have backoff, and actual OOM is a terminal failure. Estimates cannot guarantee
unknown future workspace requirements.

## Findings

CPU adversarial experiments exercised scarce budgets, changing demand, delayed
capture opportunities and biased memory estimates. They exposed feasibility and
liveness bugs as well as policy tradeoffs. Broader search could improve synthetic
allocation choices, but that did not establish a GPU advantage. The original
cooldown/LRU rules can churn when reclamation repeatedly reverses admissions;
economic exchange scoring accounts for that transition cost and lost service.

The matched GPU comparison used B16/T16384/G3, BF16, full forward/backward/AdamW
at LR0, with 200 warmup and 800 measured steps per arm. The reference already
included shared safety repairs and cost-based native bypass; it was not untouched
historical production. All arms used matched data and RNG per checkpoint.

| Checkpoint | Reference mean ms | Lean mean ms | Search mean ms | Reference measured captures / evictions | Lean and search |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128D co-mod | 59.03 | 47.26 | 45.90 | 8 / 7 | 0 / 0 |
| 256D FiLM | 103.49 | 91.28 | 97.39 | 5 / 4 | 0 / 0 |

Lean and search selected the same measured serving allocations on these traces.
The small 128D timing difference does not demonstrate superior search decisions.
These frozen-revision comparisons preceded a final payback-liveness correction;
the later lean check exercised the corrected implementation.

After common-path consolidation, the 256D lean check measured **87.45 ms/step**
and **76.82% GPU utilization** over its main 800 steps. A separate final 200-step
window measured **78.77 ms** and **84.61%**, with no compilation in that window.
Peak main allocated/reserved memory was **11.29 / 25.11 GiB**. The later window
used later data; its improvement is not a paired policy comparison. No measured
captures or evictions occurred. Scoped cache-resolution CPU time fell from 9.46
to 4.52 ms/step and boundary time from 3.55 to 1.64 ms; inclusive scopes are not
additive savings estimates.

## Native execution is not necessarily a failure

The final main window contained 347 selected native executions and 383 reward
native executions. Selected calls lacked compatible coverage; reward calls
included both coverage misses and deliberate estimated-cost bypass.

Selected capacity 5120 was captured during warmup, then reclaimed for mandatory
headroom. With one retained graph, the accepted estimates favored 4096: losing
its savings on 453 smaller requests outweighed gaining replay on 256 requests at
5120. Keeping 5120 and using native for smaller requests is already represented
by the cost comparison. This is expected scheduling behavior. Whether the timing
anchors predict padding accurately is a separate calibration question.

## Evidence and limits

- [GPU comparison and controls](../../runs/profiling/adaptive-allocation-gpu/report.md).
- [Final lean common-path check](../../runs/profiling/adaptive-allocation-gpu/film256-lean-hotpath/report.md).
- [Production integration and validation](LEAN_REPLAY_PRODUCTION.md).

Results demonstrate improvement on the measured learned-checkpoint workloads,
not universal optimality. Production migration and its limits are documented separately. Preserve the existing
numerical, ownership and memory controls during integration. Do not reopen broad
simulation or timing sweeps merely because some execution remains native.
