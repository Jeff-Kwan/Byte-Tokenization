# Shared-pool variable-emission probe

> Historical implementation: variable-shape replay allocation, shared providers
> and cost calibration have been retired. Measurements below retain their original
> execution context. See [the current reference](IMPLEMENTATION_REFERENCE.md).

> Historical, superseded implementation evidence. The old measurements below
> are preserved for reference. Current production integration, fixes, numerical
> checks and physical pool reuse are documented in
> [Shared downstream replay](SHARED_DOWNSTREAM_REPLAY.md). Historical scratch
> source paths are not maintained production entrypoints.


2026-12-04. D256/B16/T16384/G3, actual FiLM hierarchy, LR0, synthetic
emission masks, dedup off, stock PyTorch, pre-staging trim. One model/runtime
was retained across the ordered cases below. All four completed; final finite
loss/gradients and unchanged-weight checks passed. This is not a full numerical
or optimizer-equivalence validation. No training was launched.

| Case | Mean / median ms | Peak / final reserved GiB | Downstream replay coverage | Captures / evictions |
| --- | ---: | ---: | ---: | ---: |
| bucket_edges | 128.5 / 63.5 | 14.1 / 13.47 | 99.5% | 2 / 1 |
| reward_leads | 486.9 / 122.3 | 14.91 / 7.88 | 20.1% | 0 / 2 |
| zero_and_ceiling | 232.0 / 63.9 | 14.1 / 13.75 | 55.4% | 4 / 2 |
| ramp_return | 158.2 / 92.4 | 18.17 / 13.59 | 47.3% | 2 / 2 |

The shared pool identity was confirmed across independently captured buckets.
Native helper capture streams differed. Headroom forecasts reached roughly
40GiB during reward-leading demand, evicted downstream entries and refused
further captures, causing substantial native fallback. These are execution
history measurements, not isolated warmed model timings. The headroom estimator
has not been validated for the new repeated-reward phase order; no guard was
disabled, and no claim is made that the forecast reflects true required VRAM.

The run finished just before the requested wrap-up interrupt. No separate-pool
comparison or additional sweep was launched. The next work is to audit phase
accounting/headroom estimates before interpreting throughput or shared-pool
memory savings; ordinary finite checks do not prove cross-bucket equivalence.

[Raw evidence](../../runs/shared-pool-probe-20261204/shared/report.json).
The probe source was subsequently removed from `tmp/shared_pool_probe/` after
production integration; retained development evidence is linked from the
[production report](SHARED_DOWNSTREAM_REPLAY.md#integration-and-cleanup).


## Serial-forecast correction

The planner now separates no-grad and gradient-enabled phase evidence. An
explicit `serial_working_set` registration contract charges one maximum suffix
growth allowance across repeated invocations of the same reusable working set,
using a common maximum baseline for identical repeated contexts. Other regions
retain additive growth and the measured complete-step anchor remains intact.
The scratch pool guard and fixed-size byte-cost copies satisfy that contract;
shared pool identity alone does not. No memory/lifetime guard was removed.

Focused residency CPU controls:25 passed in5.05seconds. New regressions cover
repeated suffix overcounting, independent-region reservations, unchanged-shape
baselines and no-grad/training evidence separation.

One bounded full-size GPU check used `reward_leads`, hold24, warmup8 (120 measured
steps), with the original D256/B16/T16384/G3 dimensions. It completed within its
three-minute limit; final finite loss/gradients and unchanged LR0 weights passed.
Setup took110.7seconds; median step83.9ms, mean291.3ms including adaptation;
peak reservation18.25GiB. Measured selected replay coverage was48.9%, with four
measured captures/evictions. The full-step forecast ended at16.78GiB. The earlier
longer, mixed-history workflow ended that case at37.26GiB; these are not matched
performance runs, so do not attribute every numerical difference to the change.

Remaining limitation: all five downstream captures in the short run were for
1024 slots. Larger candidates were still refused: e.g.4096-slot retained growth
was projected at14.90GiB, contributing to a31.66GiB reservation request. The
capture estimate still scales a largely fixed byte-resolution footprint with
coarse length. This is distinct from the corrected repeated-suffix charge.
Larger-bucket residency and shared-pool savings are therefore not validated.
Use measured capacity growth/fixed-work separation before another comparison;
do not relax guards or call this integration production-ready.

[Short regression evidence](../../runs/shared-pool-probe-20261204/planner-fixed-short/report.json).


## CPU-only continuation

No additional GPU runs were performed after the instruction to continue on CPU.
The planner now also:

- Treats no-grad capacity coverage separately, so a reward forward cannot hide
  the first observation of a training backward at that capacity.
- Uses fixed-plus-variable capture extrapolation only for an explicitly serial
  working set with at least two comparable measured capacities. The largest
  observed adjacent slope and measured floors remain; exact evidence wins.
  One point, multi-axis changes and decreasing data keep the prior conservative
  estimator. Steep/superlinear data retain the larger estimate. Native suffix
  forecasts are unchanged by this capture-only extension.
- Gives retained-footprint prediction error its own budget. Previously the
  retained estimate could accidentally inherit native suffix error evidence,
  even though those are different measured quantities.

Six directly affected CPU controls passed in4.99seconds after the latest changes.
These include fixed-work evidence requirements, exact/steep/conflicting evidence,
no-grad coverage and separate native/transient/retained error budgets. Earlier
serial-forecast/ownership controls were not repeated as another full suite.

A CPU replay of the saved empty-pool captures measured3.723GiB at1024 slots
and4.113GiB at2048 slots. At5120 slots, ordinary origin-scaled extrapolation
from those points predicts10.283GiB pool growth; fixed-work extrapolation
predicts5.285GiB. These are predictions, excluding static outside-pool storage
and remaining-step/capture costs, not a new GPU measurement or admission proof.
With only one capacity measured, the conservative bootstrap is unchanged.

The trace also confirms additive reservation despite a shared pool ID: after
a2048-slot capture held4.113GiB, another1024-slot capture grew it to7.836GiB,
adding3.723GiB. Useful cross-bucket storage reuse therefore remains unproven;
stream differences and retained buffers have not been independently isolated.
Do not interpret the estimator correction as fixing that separate sharing issue.

[CPU capture-cost replay](../../runs/shared-pool-probe-20261204/cpu-capture-estimates.json).
The historical replay command was `tmp.shared_pool_probe.planner_replay`; it read
saved JSON and performed no model or CUDA work. At that stage GPU validation was
deferred. The next section records the subsequent rerun; the temporary command is
no longer maintained.


## Single full rerun after CPU corrections

The subsequent explicitly authorized rerun used the same ordered schedules,
D256/B16/T16384/G3, seed, fixed real input batch, synthetic masks, stock PyTorch,
LR0 and pre-staging trim. One model/runtime served all four cases, with no
preflight or extra test suite. All3036 steps completed; final finite loss/gradients
and unchanged LR0 weights passed. Setup took111.5seconds. No separate-pool or
trim-off comparison was run.

| Case | Earlier → corrected mean ms | Corrected median ms | Corrected replay coverage | Peak reserved GiB | Measured captures / evictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| bucket_edges | 128.5 → 103.7 | 63.5 | 99.6% | 14.10 | 1 / 0 |
| reward_leads | 486.9 → 95.3 | 79.8 | 99.2% | 14.91 | 2 / 3 |
| zero_and_ceiling | 232.0 → 88.4 | 60.4 | 83.6% | 17.41 | 4 / 2 |
| ramp_return | 158.2 → 113.4 | 64.9 | 96.3% | 21.48 | 13 / 15 |

Larger downstream buckets were admitted, including3072,4096 and5120 slots.
The reward-leading full-step forecast ended at16.78GiB; its earlier value was
37.26GiB. Physical reservation is not that incremental forecast. Mean timings
include capture/compilation and adaptation; compiler disk caches were not restored
to matched seeds, so this is not a controlled isolated speedup benchmark.

All21 downstream captures used pool(0,1). The final1000 sparse-hold steps had
3000 downstream route calls, all replayed at1024 capacity, with no new capture.
Final reservation was9.36GiB versus21.48GiB peak during the ramp: large-demand
history did not leave the final execution padded to the largest coarse shape.
This does not prove which eviction released each byte or that sharing beats
separate pools; those require a matched control.

GPU utilization over the measured windows was56.5%,72.6%,55.0% and56.1% for the
four cases. Capture/compilation/retirement gaps remain included. The run verifies
observed functional guards and final finite values, not full cross-bucket
numerical/optimizer equivalence or production readiness.

[Corrected full-run evidence](../../runs/shared-pool-probe-20261204/planner-fixed-full/report.json).
No further GPU run is authorized by this completed one-run request.
