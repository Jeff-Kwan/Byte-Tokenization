# Native execution: focused profiling and CompiledMethod evidence

These results motivate [the native optimization plan](../plans/NATIVE_OPTIMIZATIONS.md).
The accepted CPU and GPU optimizations are now integrated in production.
Historical baseline/candidate measurements below retain their original meaning;
the final section records the combined downstream integration and its checks.

## Focused steady-state profile

This investigates the ORIGINAL production runtime, not the temporary CompiledMethod
candidate. Checkpoint: completed bilinear 128–256–128. Saved B16/T16384/G2, objectives,
precision, native variable execution and full forward/backward/AdamW were preserved.
Only LR was zero. Weights stayed unchanged and losses were finite. No production
source was edited and no full training was launched.

## Historical 76.9% versus steady state

76.9% was the whole-epoch training average. The first step took 114.2 seconds with
1.53% utilization. The first 5k steps took 419.9 of 2815.2 seconds, with approximately
44.3% utilization reconstructed from logged intervals. After 5k, logged intervals
average about 82.6% (time-weighted). Thus the historical figure includes substantial
startup/early-regime effects; it is not the final checkpoint's steady-state duty.

The original checkpoint's clean LR0 windows in this pass measured 60.28 ms/step,
85.0% utilization before tracing, and 62.28 ms/step, 83.6% in the late clean window.
Other untraced controls measured roughly 59–61 ms and 86–88%. This is broadly
consistent with mature training rather than recreating the whole-run average.

## Where GPU idle gaps occur

A CUDA-only trace used no CPU-op/memory/stack profiling and no diagnostic per-region
CUDA events. Host range timestamps came from lightweight wall-clock spans. Both
runtime AND driver API correlations were used. CUPTI's thread-ID namespace was
mapped from explicit timestamped event-synchronize spans; raw Linux TIDs cannot
be used directly. The raw and normalized traces are preserved.

The trace span measured 69.35 ms/step: 52.59 ms GPU-active interval union across
all streams and 16.76 ms uncovered. It is still ~15% slower than the initial clean
window, so 16.76 ms is NOT an exact estimate of idle time in untraced training.
Use this for localization; clean timing/NVML describe throughput and duty.

| Traced idle gap before next work | ms/step |
| --- | ---: |
| Selected native route outside nested compiled-call ranges | 5.295 |
| Compiled patch-query call | 2.089 |
| Compiled transformer-block calls, both roles | 2.004 |
| Native reward route outside nested compiled-call ranges | 2.520 |
| Autograd/native worker with no main-thread range | 2.148 |
| Compiled byte-head call | 0.850 |
| Other late host submissions | 1.422 |
| Work already submitted: dependency/runtime delay | 0.432 |

16.33/16.76 ms (97.4%) of traced gaps ended at a kernel/copy whose correlated host
launch had not begun when preceding GPU activity ended. This supports HOST
SUBMISSION STARVATION, not long already-enqueued GPU dependencies. These percentages
and durations apply to the traced execution; tracing can alter gap sizes/order.
They are not a causal additive savings prediction for clean training.

The selected-route gaps surround interval/pooling/layout/native staging and many
small operations between compiled regions. The actual code builds interval offsets
with cumsum/scatter/cummax, prepares/gathers pooled features and constructs sparse
pool-attention metadata before invoking compiled attention and coarse blocks.
A parent label localizes a boundary; it is not proof every microsecond belongs to
one named operation. Exact sub-operation savings remain to be tested separately.

There were 376 native GPU kernel events per step, plus 226 kernels inside seven
graph launches. Counting runtime launch calls alone previously missed driver API
launches (199 cuLaunchKernel + one cuLaunchKernelEx per step). Native compilation
fuses portions of the math but still leaves many ordinary launches and Python/
PyTorch boundaries. This is the broader source of idle gaps; repeated parameter
bookkeeping is one contributor, not the entire explanation.

## CPU time is not GPU idle time

Direct clean measurements separately found 10–16 ms/step in routing metadata
Event.synchronize, with almost equal wall and current-thread CPU time: busy-spin
waiting for GPU completion. The GPU is working during that wait. It must not be
reported as CPU work that leaves the GPU idle. Tracing slows host submission and
can hide this wait, which explains the earlier misleading ~0.01 ms traced value.

In the direct-wait control, main-thread CPU excluding that spin was ~32–34 ms/step,
and the autograd worker used ~19 ms/step. The main thread waits for that worker
while it dispatches backward operations. CPU/GPU work overlaps; those values cannot
be added to GPU kernel time or interpreted as that much wasted wall time.

Input/staging and optimizer host-submit gaps were small in the CUDA-only trace
(~0.094 and ~0.084 ms/step respectively). There was no compile/capture/eviction
activity in clean timing windows, no CPU quota throttling, and no meaningful GPU
clock drop explaining the duty deficit. Those are not the leading bottlenecks here.

## Conclusion and limits

The mature native pipeline is partially host-submission limited, especially around
selected-route pooling/layout and the boundaries between native/compiled work,
with backward submission another contributor. The narrower byte stages do less
GPU work per unit of roughly fixed host dispatch overhead. This is consistent with
lower duty than a full static-baseline graph; this pass did not benchmark a baseline
architecture and does not establish a cross-architecture numerical speedup.

The 76.9% whole-run value is partly startup/early-regime averaging. At the final
checkpoint the reproducible target is approximately 83–88% untraced utilization.
There is no claim that the CUDA-only trace precisely quantifies each untraced idle
component. Further optimizations should target these native boundaries and launch
fragmentation, with clean matched timing as the acceptance measure.

Evidence: `native-steady-idle/report.json`, `cuda-only.json`,
`cuda-only-normalized.json`, `idle-attribution.json`; historical training.jsonl;
and earlier untraced/direct-wait controls. The historical scratch probes are retired after integration. Their raw results
are preserved in `runs/profiling/native-route-optimization/`; maintained profiling
uses the tools in `profiling/` and `diagnostics/`.


## CompiledMethod candidate and production adoption

## Implementation

At measurement time production was unchanged. The accepted candidate, now
landed as the sole production `CompiledMethod`, removes the Python
parameter traversal, static marking and parameter-signature construction from
every call. Instead, the traced entrypoint marks parameter dimensions static.
Dynamo caches and checks module/parameter metadata through its native guards.
Architecture changes invalidate those guards and retrace the actual model method.
Existing grad/autocast/input-layout variant separation remains. No manual mutation
hooks, model freezing, parameter identity assumptions or second metadata-cache
framework were introduced. No model equations or replay scheduling changed.

## Correctness before timing

- Ten focused CPU contracts passed using the eager compiler backend: activation,
  replacement parameter, dtype, requires-grad, norm epsilon, projection geometry,
  method and child-registration changes; functional Tensor parameters; and
  observation of zero Python named_parameters/mark_static calls on warmed hits.
- One tiny CUDA model passed FP32 outputs, input/parameter gradients, AdamW updates
  and production capture-helper reuse across 32 → 64 → 32 rows. This exercises
  functional Tensor parameters during capture. BF16 outputs were finite and
  outputs/gradients broadly matched; exact BF16 optimizer agreement was not a gate.
- CPU control took 10.0 seconds; CUDA control took 25.5 seconds including compile.
  No broad compile matrix or stress campaign was run.

## Matched learned-checkpoint benchmark

Trained 128–256–128 bilinear, saved B16/T16384/G2, LR0 with full forward/backward/
AdamW. Fresh processes, 200 warmup, 800 main + 200 final + 200 late timing steps.
GPU/CUPTI and CPU function profiling were both disabled. Both arms used the same
lightweight phase/event-wait/host/GPU-counter instrumentation. Compiler caches
were enabled; the baseline had prior cached artifacts, so setup is not a matched
cold-cache comparison. Model/compiler state persists between windows within an arm.

| Window | Baseline ms | Candidate ms | Step-time reduction | GPU util baseline → candidate |
| --- | ---: | ---: | ---: | ---: |
| asynchronous | 62.913 | 58.749 | 6.62% | 83.24% → 89.28% |
| final_asynchronous | 59.853 | 58.004 | 3.09% | 87.75% → 90.49% |
| late_asynchronous | 59.188 | 58.348 | 1.42% | 88.42% → 90.12% |

Full-model losses differed by at most 0.00006914; routing counts/eligibility/
rejections matched exactly across all recorded steps. Both arms retained unchanged
weights and finite losses. Production source hashes matched. No compilation,
capture or eviction occurred in any timed window. Peak allocated VRAM was 6.362
GiB in both main windows; reserved was 9.330 versus 9.229 GiB (allocator history,
not evidence of an intrinsic model-memory reduction).

In the final window, main-thread CPU excluding routing-event busy-spin fell
from 32.48 to 28.88 ms/step; compiled-call CPU fell from 14.62 to 11.70 ms.
Routing spin increased from 13.22 to 15.58 ms because the faster CPU reached
GPU completion waits sooner. Thus CPU savings are partly hidden by GPU work.
CPU/GPU/wait times are overlapping quantities and must not be added together.

## Tradeoffs and limits

Observed first-use warmup was 89.9 s baseline versus 163.3 s candidate.
Total diagnostic invocation was 186.8 versus 256.1 s.
The candidate was faster warmed but slower for this short invocation including
setup. This cost is preserved, not hidden; differing existing cache reuse prevents
assigning the whole setup difference to intrinsic trace-time overhead.

The later speedup was 1.4–3.1%, smaller than the main-window 6.6%. This is one
matched pair, not a significance claim. Results do not establish another model’s
gain or eliminate all native dispatch overhead. Setup/compile behavior for large
future architectures and a broad changing-emission workload was not stress-tested.
The accepted CPU algorithm is now production. Its temporary implementation and
install/check branches were removed; relevant evidence remains. No new performance comparison was run for the CPU
production-wiring check.

## Files

- `cuda_runtime/compile.py`: the sole current implementation; no tmp dependency.
- CPU-only candidate implementation/installers are retired.
- `compiled-metadata-cpu.json`, `compiled-metadata-cuda.json`: correctness outcomes.
- `metadata-baseline-clean/`, `metadata-candidate-clean/`: raw timing, loss,
  routing, CPU, GPU and memory evidence plus preserved source files.
- `compiled-metadata-comparison.json`: comparison and candidate source hashes.


## Evidence locations

Historical bare artifact names above now live in
`runs/profiling/native-route-optimization/`. Its `native-steady-idle/` directory
contains the focused trace; `metadata-baseline-clean/` and
`metadata-candidate-clean/` contain the matched benchmark pair.
`compiled-metadata-*.json` retains the initial numerical/performance controls;
`cpu-candidate-review-20261205.json` records the fresh ten-contract CPU review
(9.93 s). These ignored evidence files were not rewritten or deleted during
CPU integration. Later GPU integration is recorded below; raw evidence remains
unchanged.


## Production integration verification

The accepted CPU candidate's traced entrypoint and dispatch body were ported
verbatim in AST terms into cuda_runtime/compile.py. The existing public class,
initializer, argument-key contract, dynamic/fullgraph/backend options and isolated
callable variants remain. There is no production wrapper/subclass, installer or
import from tmp. Parameter static marking runs at trace time; native Dynamo
mutation guards replace repeated Python parameter metadata construction.

Reused the fresh ten-contract CPU review (9.93 s) and the existing candidate CUDA
and performance evidence above. One narrow production-wiring control passed in
5.64 s using a single tiny CPU model with the eager compiler backend:

- Outputs/input/parameter gradients matched at rows 4→6→8→4. The first activation
  shape deliberately coincided with the 4D parameter geometry. Native guards
  produced two traced graphs behind one dispatch context, then reused them.
- An optimizer-style in-place parameter update reused the warmed graph.
- Warmed calls performed no Python parameters/named_parameters/mark_static work.
- At that CPU-only stage, shared GPU scratch commands imported successfully and
  retained the GPU installer; the GPU candidate source hash was unchanged.

CPU-only candidate code, CPU installers and the scratch CPU command were removed
at that stage. The later GPU candidate corrected its sparse-metadata layout bug,
passed verification and is integrated as recorded below. Raw intermediate
failures remain preserved as superseded evidence, not outstanding failures.

[Production-wiring evidence](../../runs/checks/compiled-method-production-20261205T093841Z/report.json)
records accepted/production/GPU source hashes and the checks above. No broad test
suite, new performance benchmark or training was launched. Existing cold-start
tradeoffs and architecture-coverage limitations remain; integration alone is not
a new numerical/performance measurement across all models.


## Combined GPU optimization: production integration

The accepted implementation now compiles the authoritative downstream route
method as one region: interval/pool layout, pooling attention, coarse blocks,
fusion, fine decoder and byte head/loss. Resource preparation stays outside that
region. FiLM and co-modulation expose their own fine-side preparation method;
selected and detached reward routes reuse its result. The explicit G2 identity
row path avoids redundant gathers; larger G still uses the required row mapping.
Already aligned pooled tensors avoid padding-by-zero copies. No dimensions,
checkpoint paths or particular fusion equations are reconstructed in the runtime.
Fixed-region replay, ownership, zero-capacity paths, configurable G, ceiling
padding, RNG consumption, latent targets and grad=None participation remain.

### Sparse attention layout correction

An intermediate prototype incorrectly produced singleton-head sparse metadata
with zero head stride under Inductor. FlexAttention then addressed other windows'
block lists as window zero's list. Pool-output RMS error was 0.30556; correcting
the small integer metadata layout reduced it to 1.45e-5. The production pooling
and slot-fusion methods materialize sparse metadata across heads (minimum two
physical metadata heads); the actual attention heads and large Q/K/V views remain
unchanged. This is a backend-layout correctness fix, not a change to attention
math. The defective version was temporary and was not used for learned production
results. Intermediate failing artifacts remain as historical evidence.

### Correctness and measured performance

The completed candidate campaign used the trained 128–256–128 bilinear checkpoint,
B16/T16384/G2, no dedup, native 128-token alignment and full forward/backward/AdamW
at LR0. Learned, sparse/ceiling-padded and all-off cases passed forward-loss,
parameter-gradient, unused-gradient, optimizer-participation and supplied-action
RNG checks. Detached Monte Carlo returns were held common only for gradient
comparisons; timed execution used the unchanged objective. Later captured-fine
output gradients and eager pre-gate gradients are different autograd cuts, so
those particular raw fine-gradient comparisons are not used as equivalence
claims; full encoder/gate parameter gradients cover those cases.

| Clean timing window | Mean step | GPU utilization | Peak allocated / reserved |
| --- | ---: | ---: | ---: |
| Saved production reference, primary | 61.058 ms | 86.15% | 6.362 / 9.330 GiB |
| CPU optimization only, primary | 58.749 ms | 89.28% | 6.362 / 9.229 GiB |
| Combined optimization, 800 primary steps | 52.508 ms | 96.68% | 6.152 / 8.785 GiB |
| Combined, 200 final steps | 54.471 ms | 91.11% | 6.015 / 8.787 GiB |
| Combined, 200 late steps | 52.825 ms | 92.63% | 6.015 / 8.787 GiB |

After 200 warmup steps, primary step time fell about 14% against saved original
production, and 10.6% against the already-integrated CPU optimization. All timed
windows had zero new captures. Checkpoint/data identities and recorded routing
counts/rejections matched; maximum per-step NLL difference was 7.43e-5. Weights
remained unchanged and losses finite. Warmup took 21.20 seconds; the complete
successful diagnostic invocation took 428.93 seconds including correctness,
compilation, trace and host profiling. These are candidate measurements reused
for integration, not a newly repeated benchmark or a universal utilization claim.

Native kernel events fell from 376 to 302 per step; seven graph launches remained.
Main-thread CPU excluding metadata busy-wait fell from about 33.40 to 18.88 ms.
The intrusive trace itself stretched to 133.6 ms/step: its apparent idle time
must not be treated as clean steady-state CPU latency. Corrected postprocessing
includes driver/Triton launches and backward-worker attribution. Kernel sums were
attention 18.93 ms, GEMM 13.88, normalization 6.47 and copy/index 3.31 (49.29 ms total).

Full-size learned-checkpoint evidence covers bilinear G2, not a fresh fusion or
architecture matrix. FiLM, slot-flex and configurable-G behavior retain focused
CPU and independent source-audit coverage. Production integration reuses this
campaign and adds one narrow compiled hierarchy workflow; no benchmark sweep.

Raw evidence: [accepted candidate](../../runs/profiling/native-route-optimization/gpu-fixed-verified-v3/report.json),
[correctness](../../runs/profiling/native-route-optimization/gpu-fixed-verified-v3/correctness.json)
and [pool localization/fix](../../runs/profiling/native-route-optimization/pool-fixed.json).
The temporary candidate, installers, check drivers and duplicate profiler are
retired; raw numerical, trace and performance evidence stays in ignored runs/.


### Final production-wiring verification

Focused CPU controls: 38 passed in 10.40 seconds. The existing single-model GPU
workflow passed all nine reporting angles in 365.80 seconds including compilation
(353.38 seconds inside pytest), with no failures or skips. It reused one compiled
G2 bilinear hierarchy with dense residual latent NTP across 13 warm/replay,
128→256→128 capacity, one-patch, all-off, mixed-ceiling and all-rejected cases.
The downstream compiler was explicitly exercised. Outputs/losses, parameter
participation, optimizer states, fixed-region replay, checkpoint/RNG, inference
and native borrowed-buffer/baseline controls passed. Worst parameter-gradient
relative error by module was 2.28% (pooling), 1.48% (stages), 1.01% (fusion),
0.315% (latent predictor) and 0.00534% (gate). Optimizer participation/finite-state
checks passed; BF16 bitwise optimizer equality was not required.

An independent read-only subagent audited shared preparation/detachment, arbitrary
G row mapping, zero/one-patch paths, ceiling padding, sparse metadata, resource
ownership and parameter registration; it found no actionable issue. No additional
benchmark, fusion matrix or full-capacity stress campaign was run. Existing
full-size candidate evidence is reused above. One current unblocked warning is
PyTorch's deprecated create_block_mask(_compile=True) interface; it remains
functional and is not part of this optimization change.

[Production GPU report](../../runs/checks/20261205T100035.104710Z-gpu/report.json),
[per-module results](../../runs/checks/20261205T100035.104710Z-gpu/workflow.json) and
[focused CPU log](../../runs/checks/20261205T100035.104710Z-gpu/focused-cpu.log)
are retained. Superseded candidate source/installers and temporary checks were
removed; unrelated ongoing research scratch was left intact.
