# Three-scale integration and GPU load/profile

Initial implementation, GPU correctness and the requested 256D load/profile
were completed on2026-12-08, reusing compiler caches. Their evidence and limits
are recorded below.

## Current status (2026-12-09)

Training metrics and comparisons are collected in [the results report](PG19_THREE_SCALE_RESULTS.md).

The subsequent seven-run middle-encoder comparison completed all42792 training
steps and validation for every run. Its [completion record](../../runs/pg19-16k/three-scale-middle-comparison-20261209-003808/complete.json)
and frozen source preserve those results. The original per-length SWA
recompilation-limit failure did not recur in those runs.

The earlier staged screen's B arm completed training but failed during validation
with Inductor's `expected rnumel1 == 1 and rnumel2 != 1, got 1 and 1` assertion.
That separate compiler failure has not been diagnosed or claimed fixed here.

The later repository cleanup replaces redundant three-scale compiler wrappers
with direct actual-method compilation, shares penalty/telemetry helpers and
avoids unintended SWA compilation during CPU model setup. It changes no training
objective or checkpoint keys. CPU verification covered96 controls:93 passed on
the initial run; three failed because a hand-built test fixture omitted the
softplus exponent now read by the shared helper. Only that fixture was corrected;
all three affected controls then passed. The new three-scale control compares
native/reference losses, parameter gradients, None participation and RNG, and
checks compiler dispatch with a CPU mock. Fresh GPU compilation/performance was
not rerun for this cleanup. The successful training comparison above predates
these cleanup edits.

## Subsequent training failure and correction

All four stage-1 jobs in `three-scale-stage1-20261208-013024` failed before
validation. Dynamo exhausted its default eight recompilations in selected
three-scale downstream execution. Stage 2 correctly found no eligible completed
reference. The short prescribed-shape checks below did not establish robustness
to the evolving lengths of actual training.

The cause was exact-length SWA masks stored on the middle decoder. FlexAttention
checks that the activation length equals that static mask length, specializing
the downstream input (`args[4]`, middle states; one guard expected3328 versus
actual3200). This path does not exist in the two-scale global-coarse models,
whose SWA decoder runs at fixed byte length. It is not a three-scale policy or
REINFORCE error; variable-length SWA elsewhere had the same latent limitation.

The correction reserves SWA metadata capacity, as already done for global RoPE,
and derives exact logical mask lengths symbolically within the compiled method.
No shape-specific dispatch, compile-limit increase or eager fallback is added.
A related device-alias issue could discard the reservation when setup used
`cuda` and execution supplied `cuda:0`; preparation now canonicalizes the device.
Focused verification is recorded under `runs/checks/dynamic-swa-20261208/`.
The failed processes remain preserved evidence. Fresh runs subsequently completed
training; see the current status above.

Focused checks: four CPU controls passed in5.83s, including partial-block mask
cropping, transpose metadata and retained-resource identity. The maintained GPU
regression passed in37.67s after the device-alias correction: ten distinct
128-aligned lengths (256–1408) used the same warmed compiler graphs and finite
backward. A separate GPU oracle checked eleven cases including a revisit;
outputs/input gradients matched, with maximum relative parameter-gradient error
0.165%. Its initial diagnostic incorrectly asserted exactly one startup backend
call (two occurred at startup); the corrected regression checks the relevant
contract: no additional compilations as length changes.

A broader three-scale end-to-end attempt was stopped during compilation after
approximately8min, before its first completed comparison. It loaded the mask
correction before the device-alias fix; its log exposed that additional issue.
It is recorded as incomplete, not passed. The focused checks establish the
mask/compilation correction. Full training was subsequently completed as described
above; the stopped development attempt itself remains incomplete.

## Correctness

One small compiled three-scale model (width32, depths[1,1,1], decoder depths[1,1],
B2/T768/G2) passed ten comparisons against the native oracle: ordinary/replayed
execution, larger capacities and revisits, zero top, zero middle, mixed rows,
causal prefixes, masked validation and checkpoint loading. Both native variable
regions actually compiled. All four fixed regions captured once and replayed.
Parameter grad=None participation matched exactly. Supplied actions consumed no
RNG. Both selected-route latent objectives were exercised.

A focused follow-up completed two joint comparisons with distinct lower/upper
routes and nonidentical predictive costs. It also checked AdamW moments and
parameter updates. Maximum recorded relative parameter-gradient error was2.26%;
maximum recorded moment error was2.73%. Normal BF16 differences passed the
functional tolerances. Detached MC returns were held common when comparing
policy gradients, separating execution differences from changes to noisy rewards.
The prior exact CPU joint-policy oracle also verifies the live upper-score path
through reward-route middle states and lower pooling.

An extra isolated-score diagnostic attempted `autograd.grad(retain_graph=True)`.
Native AOT donated buffers reject that contract. This was a diagnostic error,
not a failure of the single-backward training pipeline. The failed probe is
preserved separately; donation was not disabled and passed comparisons were not
repeated to satisfy it. The unsupported development probe was removed.

The main GPU workflow took601.82s after imports; the follow-up established its two
joint passes at211.24s before that extra probe. These are verification/compiler
costs, not measured training speed. The previous CPU results remain93 focused
controls passed; they were not rerun here.

## Full-size workload and controls

- 256D `[1,1,2]+[1,1]`, four heads throughout; SWA outside, global causal MHA with
  index RoPE at middle/top, bilinear co-modulation fusion, mean-query Flex pooling.
- **B16/T16384/G2**, no dedup or microbatching; real PG19 training bytes.
- All-G differentiable middle encoder/upper gate; selected byte NTP followed by
  packed no-grad rewards; one full backward and AdamW step, global clipping1.
- LR0, with final exact parameter equality to initial values. Softplus0.05/k2
  broadcasts to both gates; low-rank full-state latent NTP at the top, lambda1,
  bottleneck128. Independent per-byte discounts both0.999; per-level cap0.5.
- Prescribed independent lower/upper samples change demand without learning.
  Every phase uses five warmup steps and eight measured complete steps. One final
  50-step timing window and a separate one-step intrusive trace reuse that model.

All143 complete optimizer steps finished with finite losses/parameters and no
CUDA error or OOM. The cap-product case sampled all-on at both gates, then used
production truncation. Uncapped validation was separately checked at prescribed
35%/45% sampling, G1. This is not a full-emission uncapped-validation guarantee.
Validation left the attached training telemetry unchanged.

| Prescribed lower / upper sampling | Served middle / top slots | Mean ms | Median ms | P95 ms | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| 20% / 25% |3456 /896|74.81|74.61|75.70|9.05|13.40|
| 35% /25% |5888 /1536|92.75|92.50|93.75|10.98|16.24|
| 35% /45% |5888 /2688|97.03|96.77|98.02|11.44|16.74|
| Return to20% /25% |3456 /896|74.76|74.53|75.67|9.05|16.74|
| 20% /0% |3456 /0|69.40|69.14|70.30|8.69|16.74|
| 0% /0% |0 /0|44.80|44.65|45.74|5.91|16.74|
| All-on samples → both50% caps |8192 /4096|122.98|122.78|124.02|14.59|20.28|
| **Final50 steps,20% /25%** |3456 /896|**105.27**|**96.63**|**134.62**|**10.05**|**20.28**|

These eight-step phase timings are short samples, not long-run estimates. Initial
NVML readings after compilation lag demand: the initial20%/25% phase reported
64.42% versus94.88% for its matched revisit at the same74.8ms and9.05GiB. Other
short phases reported89.16%,98%,99%,22.44% and80.11% respectively; these are not
settled utilization claims. The final50-step window reported **66.18%** and a real
latency regression, discussed below.

Initial warmup took390.24s, with10.36GiB allocated/13.46GiB reserved peak. Other
warmups took156.21s,0.48s,0.38s,76.47s,50.91s and170.81s. Every measured window,
including the final window and trace, recorded **zero compiler activity**.
The driver wall clock was932.88s (15.55min), measured after imports/configuration;
it includes model/data setup, all compilation/warmup, timing, trace, validation
and cleanup. Initial compiler frame timers reported370.62s and are inclusive.

There was one capture each for encoder/gate, separate preparation, lower layout
and lower result, with **no further captures on shape changes or revisits**.
Aggregate adapter capture timers were6.75s, including capture preparation/warmup;
seven native forward/backward graph recordings totaled0.027s. These overlap
compiler/setup timing and must not be added as exclusive costs. Private graph
reservation stayed4.53GiB. Allocated and reserved peaks are reported separately;
private reservation is already included, not an extra amount to add to VRAM.

Uncapped validation peaked at4.60GiB allocated while the training graph owners
remained resident. Reserved memory stayed20.28GiB after the larger training load.
Across both warmup and measured phases, the largest allocated peak was14.59GiB.
This tests the declared shapes/history, not arbitrary future or indefinitely long
workloads.

## GPU work and remaining performance issue

The separate intrusive trace in the20%/25% regime measured71.20ms summed GPU
kernel time:

| Kernel category | GPU ms |
|---|---:|
| Matrix multiplication |24.61|
| Attention |15.43|
| Normalization-containing |11.10|
| Copy/index/layout |6.54|
| Other/fused and additions |13.31|
| Optimizer |0.20|

Exclusive launch attribution put42.69ms in backward,7.47ms in selected downstream
forward,6.56ms in reward downstream,5.73ms in middle-policy forward and5.14ms in
encoder/gate forward. Byte preparation includes shared fine-fusion preparation;
middle policy includes lower pooling/middle backbone/upper logits; downstream
includes top pooling/backbone, both fusions/decoders/head and selected latent work.
These compiled regions do not provide an independent cost for every internal
fusion or projection. Backward, GEMMs and attention dominate GPU work.

The trace itself spanned212ms and is intrusive. Its GPU kernel sums and CPU spans
cannot directly explain the clean final timing. Trace-only host metadata waits
were2.55ms/2.41ms; these also include instrumentation overhead and are not normal
hot-path timings.

**Unresolved:** after the zero/cap stress, the final sparse window slowed from
74.8ms to105.3ms despite zero captures and zero compilation. Ordinary active/
resident allocation also increased by about1GiB, beyond the ordinary reserved
high-water increase. Declared SWA masks, stable RoPE, small driver scalars and
fixed owner counts do not account for that amount. Native autograd/donated-buffer
or GC retention is a hypothesis, not a demonstrated cause. The evidence does not
establish a leak or correctness defect. No steady-state utilization target or
long-run performance claim is made from this check. Further optimization should
investigate this history-dependent allocation/timing drift rather than graph
capture churn.

## Repairs and artifacts

The compiler command guard now quotes original source/output paths in one pass,
including source/target prefix cases such as`.h` and`.h.gch`; no backend fallback
was introduced. A separate three-scale telemetry fix prevents evaluation from
updating training counters; the full-size validation assertion passed.

Raw evidence and archived development drivers:

- `runs/checks/three-scale-20261208/report.json`: ten-case GPU workflow.
- `runs/checks/three-scale-20261208/distinct-policy/joint-controls.json`: completed
  route-distinct joint/moment controls; unsupported extra probe stored separately.
- `runs/checks/three-scale-20261208/verification-summary.json`: combined status.
- `runs/checks/three-scale-load-256d-20261208/`: exact config/source hashes, phase
  memory/timing/counters, final timing, trace, telemetry and LR0/finite controls.

Temporary scripts were removed from`tmp/` after preserving verification sources
with their raw evidence. Current method/execution contracts are documented in
`IMPLEMENTATION_REFERENCE.md`. Full training still requires an explicit launch.
