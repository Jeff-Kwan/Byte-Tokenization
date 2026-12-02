> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# Global-attention feasibility investigation

The experimental `model.global_attention.GlobalAttention` replaces the mixer,
keeping QKV/output projections, head count, channel width and checkpoint keys.
It uses native `scaled_dot_product_attention(..., is_causal=True, dropout_p=0)`.
There is no dense causal or padding mask, attention-weight output, or change to
pooling, routing, objectives, norms or MLPs. This is causal multi-head attention;
`nn.MultiheadAttention` is an unnecessary extra wrapper for the existing block.

## Positional controls

Current SWA uses ALiBi. Flash SDPA experiments use either no positional encoding
(a speed control) or RoPE (a positional-encoding change, not identical training
semantics). ALiBi is rejected by this prototype rather than silently allocating
an additive sequence-squared mask or dropping the bias. A separate global
FlexAttention control keeps ALiBi and removes only the local-window restriction.
Performance alone does not establish which positional encoding trains best.

## Compilation and replay contract

`--coarse-mixer global-rope` selects causal global Flash attention with RoPE
positions0,1,2,... in every coarse stage. Fine and post-fusion mixers retain SWA.
The saved config records this choice; loading reconstructs the correct mixer.
Old configs and the default `swa` retain their existing semantics. Projection
weights and checkpoint tensor names are preserved. Replacement does not advance
the experiment RNG. No training is launched by this implementation.

The production regional path caches FP32 cosine/sine tables per layer and
length/device. QKV projection, FP32 Q/K rotations, BF16 cast, native Flash SDPA
and output projection use a context-isolated dynamic compiled region. Repeated
steps perform no trigonometric table setup. Separate semantic contexts retain
independent compiler variants; concrete non-singleton batch/sequence lengths
are excluded from dispatch keys. Replay adapters retain positional buffers.
An enclosing whole-block compile bypasses regional dispatch and constructs
positions from symbolic length, preserving the prior whole-block benchmark path.
There are no learned positional parameters and no sequence-squared bias mask.

CUDA graphs still have fixed tensor shapes, independently of dynamic compilation.
Retain separate replay graphs per admitted capacity and use the existing bounded
bucket-demand scheduling, compatible larger capacities and safe retirement.
The mixer inherits `LocalAttention` so existing adapters prepare/retain its
positional resources; no scheduler rewrite is required. Causal right padding of
coarse tokens cannot affect earlier valid outputs. Global attention has quadratic
attention work, so oversized compatible graphs waste more compute than SWA;
prefer the smallest compatible capacity and retain demand-based admission rather
than replaying every request at the maximum length. Future packed concatenations
of *different windows* would require isolation masks and a new kernel audit.

## Reproduction and limits

- `python -m experiments.benchmark_global_attention --output NEW_DIRECTORY`:
  isolated processes, B16×16384 width32 single fine block; B16 coarse lengths
  1024/4096/16384 width64 two-block stack; B64 no-grad reward stack at
  4096/16384. Two heads, MLP ratio4; SWA window512. Exact batches, no microbatching.
- Each case compiles the whole block/stack, captures forward/backward for training
  or forward for rewards, warms20 optimizer/replay steps and measures100 steps.
  AdamW is outside replay (wall times include its CPU dispatch), LR0/decay0.1: weights frozen, update kernels and moments
  executed. BF16 autocast, FP32 parameters/residuals; training includes input
  gradients. Reward cases have no gradients or optimizer. Flash is explicitly
  forced for the primary SDPA cases; the wider sweep also uses the explicit native
  cuDNN attention operator. Context-only cuDNN selection reused Flash lowering
  in the initial audit; corrected measurements retain their actual kernel traces.
  Unsupported kernels fail rather than fall back to math.
- `--extended` adds width128/256/512 at B16×4096, two blocks/two heads,
  comparing SWA, no-bias global Flex, forced Flash and forced cuDNN SDPA.
  Head dimensions are64/128/256. No-bias Flex/cuDNN controls also cover the
  original fine width32 and coarse width64. RoPE is tested separately at the
  original widths, rather than multiplying the entire backend sweep.
- Setup, mask creation, compilation and graph capture are excluded from warm
  timing and reported separately. VRAM includes resident inputs, gradients,
  optimizer and graph pools; allocated and reserved peaks are both reported.
- `python -m experiments.check_global_attention --output NEW_DIRECTORY` checks
  dynamic compile contexts, retained replay shape revisits, native-vs-compiled
  outputs/gradients/AdamW and a small G5 hierarchy using production replay adapters.
  BF16 comparisons allow numerical differences, not bitwise equivalence.

These are synthetic mixer/block costs, not end-to-end NTP training or validation.
B64 rewards represent four distinct reward routes per B16 window; real dedup and
row bucketing change execution batch/capacity. Dense16384 cases test the coarse
stack at100% emission, not full-model warmed-buffer capacity. Before a new large
hierarchy training configuration, run the exact full forward/backward/optimizer
100%-emission check with its real replay caches. No training is launched here.

Measured results and raw logs: `runs/global-attention/` (excluded from Git).

Global ALiBi keeps the existing per-head distance penalty, so long-range keys
can remain strongly downweighted even though their support is now unbounded.
RoPE does not impose that same fixed distance penalty. These choices need actual
model-quality experiments before adopting global attention for training.

## Diagnostic controls

Do not deepcopy a hierarchy after `compile_byte_objective()` and assume that
compiled bound-method closures rebind to the copy. The initial comparison did
this and incorrectly sent the control readout gradients to the candidate model;
the SWA control reproduced the error. The corrected fixture copies first and
then independently compiles each model's byte objective. This affected the new
compatibility fixture, not training or isolated timing results. Original failed
audit logs are retained under the run directory.

## Efficient coarse-index RoPE verification

CPU tests cover the explicit causal attention formula and gradients, right
padding, factory selection, unchanged initial projection weights/RNG state and
checkpoint reload. The GPU check independently compiles control byte objectives
after copying, verifies native versus compiled/replayed gradients/AdamW across
length changes, then exercises the serialized coarse mixer in G5 hierarchy
selected/reward replay. No batch/group substitutions.

The overhead comparison uses `benchmark_global_attention --case --regional
--steps 500` at B16×4096 for two width64/two-head coarse blocks, and B64×4096
for the no-grad reward stack, with `sdpa-none` versus `sdpa-rope`.
It uses the actual regional RMSNorm/MLP/mixer compilers, not only an enclosing
whole-block compile. Outputs: `runs/coarse-rope/`. Only positional encoding
changes between each pair; graph capture/compilation is excluded from warmed
measurement. These checks do not replace full-model dense-emission capacity
checks before a new large training run.

Latest measured regional reward cost:3.011ms without RoPE versus3.385ms with
RoPE (+0.374ms,12.4% of the isolated two-layer B64×4096 stack), using paired
AB/BA replay over500 calls. See `runs/coarse-rope/REPORT.md` for controls and
limitations. This is measurable overhead; the implementation avoids repeated
trigonometry and unfused eager rotations but does not make rotation free.
