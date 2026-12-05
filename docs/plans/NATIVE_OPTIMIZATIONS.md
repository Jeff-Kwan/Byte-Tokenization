# Native execution optimizations

Status: the reviewed CPU-side `CompiledMethod` bookkeeping reduction is now
implemented in production. The verified combined native downstream compilation
and shared fine-fusion preparation are now integrated too, including the sparse
metadata layout correction. Evidence is retained in runs/profiling; temporary
prototype implementations are retired after integration. The specification below
records the CPU change; current GPU contracts are in the implementation reference.

## Motivation

The trained 128–256–128 bilinear checkpoint leaves GPU idle gaps between native
operations, principally because the host has not submitted the next work yet.
Compilation of individual regions does not eliminate Python dispatch around them.
The focused trace found 376 native kernel launches per step, in addition to
226 kernels served through seven graph launches. Selected-route pooling/layout,
compiled-region boundaries, reward execution and backward submission were the
main locations of idle gaps.

Repeated `CompiledMethod` parameter walks, parameter-signature construction and
`mark_static` calls are one measurable contributor. This plan addresses that
specific work first; it does not claim that removing it solves the entire native
execution bottleneck.

The [focused profiling and candidate report](../reports/NATIVE_EXECUTION_PROFILE.md)
contains the comprehensive measurements, controls, trace limitations, startup
tradeoff and raw-evidence locations. In particular:

- Distinguish the historical whole-run utilization average from the final
  checkpoint's mature operating point.
- Routing metadata busy-spin consumes CPU while the GPU works; do not treat it
  as GPU idle or predict a one-for-one speedup from removing it.
- Use clean, matched LR0 timing for performance decisions. Intrusive traces locate
  gaps but change their durations. Do not optimize against post-profiler timing.

## First change: eliminate repeated CompiledMethod bookkeeping

Production location: `cuda_runtime/compile.py`. The reviewed temporary CPU
candidate has been removed after integration; its verification and performance
evidence remain under `runs/profiling/native-route-optimization/`.

1. Move parameter static-dimension marking into the traced method entrypoint,
   immediately before calling the actual model method. Dynamo executes this
   traversal when tracing, rather than Python executing it on each cache hit.
2. Remove the per-call `named_parameters()` traversal, repeated `mark_static`
   calls and Python-built parameter metadata signature from `CompiledMethod`.
   Let native Dynamo guards cache/check module and parameter metadata and
   invalidate compiled entries when the architecture or tensor contract changes.
3. Retain the existing grad/autocast and input dtype/layout/shape-category context
   separation, isolated callable code objects, dynamic activation axes and backend
   options. Parameter geometry remains static; sequence/batch capacity must not
   become permanently specialized by this optimization.
4. Continue calling the authoritative model method. Preserve parameter identities,
   checkpoint keys, optimizer groups, gradients and functional Tensor parameter
   substitution used by capture. No model-specific assumptions or new flags.
5. Do not introduce a parallel production implementation, metadata invalidation
   framework, module-freezing assumption or mutation hooks. If adopted, production
   should contain one `CompiledMethod`; imports from tmp are never allowed.

## Validation and adoption steps

Reuse completed candidate verification and the matched checkpoint comparison;
there is no need to repeat the investigation before integration.

- Existing CPU controls cover activation/method/child changes, parameter
  replacement, projection geometry, dtype, gradient flags and normalization
  attributes; functional Tensor parameters; output/gradient agreement; and no
  Python parameter walk/static marking on warmed hits.
- Existing CUDA controls cover FP32 outputs, input/parameter gradients, AdamW
  updates and capture reuse across changing input sizes. BF16 requires finite
  losses and broadly matching gradients, not exact eager/compiled AdamW agreement.
- On integration, reconcile against current runtime code and run only narrow
  production-wiring controls. If the implementation changes, include a focused
  dynamic-shape case where activation sizes coincide with parameter dimensions,
  to check that trace-time static marking does not accidentally fix variable axes.
- Preserve zero/unused gradient participation and existing capture/resource
  ownership behavior. Do not replace correctness failures with relaxed semantics.
- Confirm warmed hits use native guards without re-entering the Python parameter
  walk; verify ordinary optimizer updates do not cause repeated compilation.
- Reuse the saved clean performance evidence if the integrated algorithm is
  unchanged. Any necessary follow-up measurement must use the original saved
  checkpoint, B16/T16384/G2, LR0 with full forward/backward/AdamW and no intrusive
  profiler in timed windows. No training launch or broad benchmark matrix.

Acceptance: correct invalidation and numerical behavior, no repeated Python
bookkeeping on warmed hits, preserved variable-shape/replay operation, and no
unreported startup or steady-state regression.

## Tradeoffs and limits

The candidate reduced warmed step time, with smaller gains in later windows than
in the primary window. Its observed first-use warmup was longer. Preserve both
facts; existing compiler-cache reuse differed, so the setup comparison does not
isolate intrinsic cold-start cost. If setup is unacceptable, investigate trace/
guard construction without weakening mutation guards or making parameter geometry
dynamic. Do not silently restore per-step traversal as a supposed optimization.

The current evidence does not establish a universal gain across architectures or
explain every historical utilization fluctuation. Retain the raw verification/performance evidence. Candidate implementations and
monkeypatch install hooks are removed after production integration.

The combined GPU region and sparse-layout correction are implemented as described
in the current reference. Remaining launch-fragmentation/backward investigations
are separate from this integration; no new performance sweep is required.
