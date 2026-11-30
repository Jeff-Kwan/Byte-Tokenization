# Four-slot cross-attention fusion prototype

Selectable modes: `--scale-integration slot-flex` (two-head FlexAttention) and
`slot-direct` (direct single-head formulation below, compiled native operations).
The non-Flex two-head prototype was removed; native four-way arithmetic remains
only as a test oracle and as the direct single-head implementation.

## Causality and combination

Fine positions query only the four slots of the latest **completed** coarse
patch, including a patch closed at the current input byte. That output predicts
the next byte. No unfinished/future patch is accessible. Before the first
emission, four zero keys/values yield exactly zero contribution. The output is
`RMSNorm(fine) + attention_contribution`; all linear maps are bias-free.
`ablate=True` removes the contribution while preserving normalized fine features.

## Two-head FlexAttention module

Normalize coarse64, project64→4×32, normalize each32-channel slot, and project
slots to keys/values. Normalize fine32 then project queries. Split channels into
two16-channel heads, attend over four keys per head with dot-product scaling
1/sqrt(16), concatenate heads, and apply a32→32 output projection before addition.
Intermediate slot normalization makes this different from direct linear K/V.

## Direct single-head formulation

Normalize coarse64 and linearly project64→8×32: four keys and four values.
Normalized fine32 is the query, with no query or output projection. Compute
softmax(fine·key/sqrt(32)) over the four slots and form their weighted value sum.
This is standard single-head scaled dot-product attention. With purely linear
single-head Q/K/V/output projections, query and output maps can be absorbed into
the coarse-to-key/value maps; extra slot normalization in the two-head prototype
prevents that simple equivalence. The direct mode is not parameter-matched: it
uses a larger independent K/V projection despite fewer stages.

Weights are scalar per slot **per head**, shared across value channels in that
head. This differs from channel-wise pooling, which may assign a different
weight to each channel. For fixed coarse state, a single-head contribution lies
in the convex hull of four value vectors; fine residual information is retained.

## Execution

The retained direct single-head implementation and test oracle use indexed
coarse-bank gathers followed by four dot
products, stable FP32 softmax and weighted sum, compiled through context-isolated
native regions. No tensor expanded across both byte and entire memory axes is
used: that naive gather layout caused a256.06 GiB backward allocation request at
B16/T16384/coarse capacity4096 on the31.36 GiB RTX5090. No training was affected.
Direct indexing fixes that gradient allocation without reducing batch/context.

FlexAttention stores K/V once per coarse slot. GPU cumsums determine patch IDs.
For each128-query tile, all potentially used KV tiles form a contiguous range
of at most five128-key tiles (at most128 emissions×four slots plus alignment).
BlockMask metadata is built on-device with fixed-size tensors; mask_mod enforces
exact membership in the current patch's four slots. No full T×4N dense mask,
data-dependent host .item(), or create_block_mask scan is used. Backward metadata
is constructed by native BlockMask.from_kv_blocks. The existing context-isolated
FlexAttention wrapper handles grad/no-grad and capture variants.

## Controls and limits

Tests compare four-way attention with SDPA, direct single-head algebra, future
coarse-state perturbations, no-context/empty and ablated outputs, BF16 output and
input/parameter gradients, and replay with changed masks at fixed capacity.
This is a prototype. Fusion-only capacity/performance does not establish full
hierarchy training OOM safety or training quality. Full-model preflight is still
required before launching any large training configuration with these modes.
Benchmark: experiments/benchmark_slot_fusion.py; logs under
runs/pg19-16k/slot-fusion/. Width32/coarse64, heads2 (direct heads1), window16384,
coarse capacity4096 and synthetic20% emission. B16 F+B and B64 no-grad forward;
20 warmups then100 measured steps, CUDA replay. Compilation is outside timing.
These short synthetic checks are not a full-run throughput claim.
