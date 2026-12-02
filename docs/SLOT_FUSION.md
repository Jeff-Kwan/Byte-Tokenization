# Four-slot cross-attention fusion prototype

Selectable modes: `--scale-integration slot-flex` (FlexAttention using the fine decoder head count) and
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

## FlexAttention module

Normalize coarse states, project each into four fine-width slots, normalize each
slot, and project slots to keys/values. Normalize fine states and project queries.
Split channels across the fine decoder's head count, use scaled dot products,
concatenate heads and apply a fine-width output projection before residual addition.
The model factory passes the decoder head count at each fusion level; it has no
independent fusion-head setting. Current128D/256D four-head backbones therefore
use four fusion heads. Earlier narrow two-head experiments keep two heads.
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

Preparation and output arithmetic now compile in separate context-isolated
native regions: RMSNorm/projections, padded K/V, patch prefix and sparse metadata,
then output projection/residual. Fine queries project before route broadcasting;
coarse projections remain at patch resolution. BlockMask construction stays
outside these arithmetic regions; attention uses its existing isolated compiler.
`use_compile` controls arithmetic fusion and follows the model compile setting.
All operations remain inside enclosing selected/reward CUDA graphs. No per-fusion
scheduler, resource-lifetime exception or new capture limit is introduced.


## Controls and limits

Tests compare four-way attention with SDPA, direct single-head algebra, future
coarse-state perturbations, no-context/empty and ablated outputs, BF16 output and
input/parameter gradients, and replay with changed masks at fixed capacity.
This is a prototype. Fusion-only capacity/performance does not establish full
hierarchy training OOM safety or training quality. Full-model preflight is still
required before launching any large training configuration with these modes.
The legacy `experiments/benchmark_slot_fusion.py` uses a fixed narrow two-head
preset. Current128D four-head replay controls and compiler tradeoffs are documented
in the execution README; do not treat the old preset as current-model geometry. Historical narrow-model measurements
are in the [optimization archive](../archive/docs/2026-12-02-cleanup/OPTIMIZATIONS.md).
They do not establish current full-model training speed or quality. Shared
compilation, ownership and replay rules are in [execution/README.md](../execution/README.md).
