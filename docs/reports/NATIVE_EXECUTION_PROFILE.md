# Native execution: focused profiling and CompiledMethod evidence

These results motivate [the native optimization plan](../plans/NATIVE_OPTIMIZATIONS.md).
Production was not changed by this investigation.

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
and earlier untraced/direct-wait controls. `profile_native_idle.py` is the directly
invoked scratch probe. All results and development files remain in tmp.


## Temporary CompiledMethod candidate

## Implementation

Production code is unchanged. `compiled_method_candidate.py` removes the Python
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
Candidate remains in tmp; production adoption is a separate action.

## Files

- `compiled_method_candidate.py`: candidate implementation.
- `run_compiled_metadata_profile.py`: temporary child-process installer.
- `compiled-metadata-cpu.json`, `compiled-metadata-cuda.json`: correctness outcomes.
- `metadata-baseline-clean/`, `metadata-candidate-clean/`: raw timing, loss,
  routing, CPU, GPU and memory evidence plus preserved source files.
- `compiled-metadata-comparison.json`: comparison and candidate source hashes.


## Evidence locations

All temporary paths above are relative to the repository `tmp/` directory.
The full focused trace is in `tmp/native-steady-idle/`, including raw and
thread-normalized CUDA-only traces, attribution JSON and the completed LR0 report.
The benchmark pair is in `tmp/metadata-baseline-clean/` and
`tmp/metadata-candidate-clean/`. The correctness outcomes and candidate hashes
are in `tmp/compiled-metadata-*.json`. These artifacts are ignored by Git and
remain available for this ongoing investigation.
