# Three-scale hierarchy training

Status (2026-12-09): implementation, GPU verification, 256D load/profile and
subsequently authorized full PG19 comparisons are complete. Compiler corrections,
remaining issues and verification scope are recorded in
[the report](../reports/THREE_SCALE_IMPLEMENTATION.md).

## Goal and scope

Extend the maintained two-scale hierarchy to three scales: bytes → middle tokens
→ top tokens → middle fusion/decoder → byte fusion/decoder → byte logits.
Keep the current algorithms and fast execution where they apply; do not restore
retired multiscale backends, variable CUDA graph scheduling, deduplication,
calibration or special optimizer groups. This is a design/implementation plan,
not a training launch or a measured performance result.

The first implementation supports three scales, configurable widths/depths,
SWA or global causal MHA at middle/top, and the existing fusion/pooling choices.
It must also retain the existing baseline and two-scale behavior. Develop the
candidate and one-off controls in `tmp/`; integrate only the necessary modules.

## Findings from the current implementation

- `model/architecture/attention_hierarchy.py` explicitly limits depth to two
  scales. Its gate/pooling accessors, encoder method, training branch and packed
  predictor use level zero or `stages[1]`. Removing the constructor check alone
  would not implement another scale.
- `model/objective/routed.py` computes detached leave-one-out discounted byte
  costs, scores original Bernoulli samples, and applies probability/softplus/
  confidence regularization. `routing_loss` assumes policy time equals byte time.
  It cannot receive a shorter upper-gate tensor without an explicit time map.
- `model/runtime/native_variable.py` compiles the actual downstream method and
  uses a 128-token alignment. It requires one gate; its no-grad reward path
  currently contains the entire coarse stage. That boundary must move for three
  scales because the middle stage produces a second policy.
- `fixed_regions.py` owns byte encoder/gate, separate pooling preparation,
  deterministic layout and joint-loss replay. `cuda_runtime` supplies generic
  capture, compiler dispatch, borrowing and overwrite protection. Keep these
  mechanisms; a variable middle sequence is not a fixed replay region.
- Pooling already separates reusable K/V/prefix preparation from interval queries.
  Fusion projects coarse states before gathering them to finer positions. Preserve
  these optimizations on both edges and retain the sparse-metadata head-stride
  accommodation in Flex pooling/fusion.
- Configuration/factory, telemetry and analysis need explicit extension. In
  particular, the telemetry has a dormant multi-level branch that omits level-zero
  actual token volume; it is not correct for the proposed all-G middle execution.
  The analysis collector deliberately accepts exactly one gate today.
- The current implementation reference still contains a paragraph about rejected
  windows and skip mode. This is stale documentation, not current execution:
  truncation is the only ceiling strategy. Remove that paragraph when updating
  the method reference, rather than using it as a multiscale specification.

## 1. Architecture, timestamps and causality

Use scale indices 0=bytes, 1=middle, 2=top. An illustrative architecture is
`[1,1,2]+[1,1]`: one byte encoder block, one middle encoder block, two top blocks,
then one middle decoder block and one byte decoder block. This illustrates the
composition only; no width, depth, B/T/G or benchmark configuration is selected
by this plan. Both decoder depths may be zero.

For each trajectory:

1. Encode bytes, predict gate 0 and sample its actions.
2. Apply gate-0 truncation and pool each completed byte patch; normalize and run
   the middle encoder. Predict gate 1 from this **pre-fusion** middle state.
3. Sample gate 1 over real middle tokens, truncate, pool completed middle patches,
   normalize and run the top encoder.
4. Fuse top states into their latest completed middle positions; run the middle
   decoder. Fuse these decoded middle states into completed byte positions; run
   the byte decoder and the existing normalized readout/CE.

No forced final boundary and no pooling of an unfinished suffix. At either edge,
use the existing inclusive `align_completed` convention: a patch closed at input
position j can condition the representation at j, which predicts position j+1.
A top token that closes on middle token j includes no future middle token.
Consequently top→middle→byte fusion remains causal even when both gates emit at
one byte endpoint. Do not shift this convention by an extra patch.

Carry small integer maps, independently of hidden states:

- `byte_end_1[b,i,j]`: exclusive raw-byte end of real middle token j.
- `byte_end_2[b,i,k]`: gather `byte_end_1` at the last middle token of top patch k.
- Native-axis real counts and eligibility at each level; padded entries have no
  action, penalty, reward or latent pair.

Gate 1 at middle token j acts at raw-byte index `byte_end_1[j]-1`. Keep these maps
as tensors for return gathering, validation and probes. Local offsets are still
used by pooling/fusion; they are not interchangeable with byte timestamps.

Right padding is valid for causal attention on real prefixes, but **zero hidden
input does not guarantee zero output**. Explicitly exclude padded middle states
from the upper gate and all reductions. Padded evaluation windows use the same
recursive count masks. Zero-length top is allowed while middle decoding still
runs; zero-length middle bypasses all middle/top modules and uses byte-only fusion
with no coarse context. Mixed zero/nonzero rows stay padded in their batch.

## 2. Joint policy and byte-time credit assignment

### One paired group, not a branching tree

For each byte window b, draw G independent complete trajectories:

`pi(a0,a1 | x) = pi0(a0 | H0) * pi1(a1 | H1(x, executed_a0))`.

There are G lower routes and one upper sample for each lower route, not G upper
samples per lower sample. Preserve trajectory identities through packing; a
window's peer baseline always compares its own G complete routes. Never compare
unrelated windows or treat a padded token as a real skip decision.

### Returns

Use the existing predictive-cost sign and normalization. For byte costs
`e[b,i,s]`, let the leave-one-out centered costs be

`delta[b,i,s] = e[b,i,s] - mean_{q != i}(e[b,q,s])`.

For a gate decision at raw-byte time t, use

`A_l[b,i,t] = (1/T) * sum_{s=t+1}^{T-1} gamma_l^(s-t-1) * delta[b,i,s]`.

Both gates use the same raw-byte NTP cost tensor: there is no coarse prediction
reward or accumulated coarse-token loss. Give the two gates independently
configurable discounts `gamma_0` and `gamma_1`, both measured per raw byte. A
longer-horizon upper gate normally suggests gamma_1 closer to one, but do not
hardcode an untested value or infer it from the changing compression rate.

The policy surrogate is the mean over B and G of the **sum over eligible
decisions** of `stopgrad(A_l) * log pi(original_action)`, summed across both gates.
Minimize this cost surrogate; a worse future byte cost suppresses that action.
Do not divide the upper contribution by its token count: that would change the
relative weight of decisions as compression changes. Gate 0 must reproduce the
current `routing_loss` exactly at its configured gamma_0. Gate 1 gathers the
raw-byte suffix computed with gamma_1 at `byte_end_1[j]-1`; do not discount once
per middle token or interpolate returns.
The final raw-byte decision has zero predictive future credit.

Reuse the detached raw-byte costs. Compute one suffix for each distinct discount
needed; equal discounts can share one suffix, different discounts cannot. Retain
anchor-first centering so identical cost tensors yield exactly zero. Do not build
a full byte-by-coarse matrix. Keep the existing two-scale loss/capture interface
unchanged rather than refactoring it just to share a cheap centering operation. Index
maps, eligibility, rewards and advantages are detached. Gate logits remain live.
Another independently sampled trajectory is an action-independent baseline even
when its middle sequence differs. With both discounts equal to one this is the
usual future-cost score estimator. Different or sub-unit discounts intentionally
choose scale-specific credit horizons; they are not an exact gradient of one
shared undiscounted sequence-NLL objective. Discount exponents always count bytes.

A crucial consequence of the joint factorization: gradients from gate 1's
log-probability flow through its middle encoder **and its pooled inputs into the
byte encoder/pool**. Do not detach these simply because that trajectory is not
selected for byte NTP. Gate 0 also receives its own score term, accounting for
how its discrete boundaries change later organization and later policy states.

### Byte NTP and regularizers

Train byte NTP on trajectory zero only. The other G−1 routes provide detached
predictive costs. This remains an unbiased single-route sample of the direct
prediction gradient under independent on-policy sampling; it increases variance
relative to averaging differentiable CE over G routes.

Retain current per-window probability-squared and softplus penalties at each gate:
average eligible sequence/group entries within the original byte window, then
square/raise to k, then average B. Upper windows with no eligible middle tokens
contribute connected zero. A scalar configuration may broadcast to both gates;
allow explicit per-level weights so a second gate need not inherit a tuned
first-gate penalty accidentally. Apply confidence regularization per level before
combining weights, avoiding silent domination by the much longer byte axis.
Two-scale reduction must exactly match today's formulas.

These are **local differentiable gate regularizers**, as in the current code.
An upper regularizer also has stochastic occupancy through gate 0. Do not claim
its direct/pathwise gradient is an unbiased gradient of a fully integrated
expected joint regularizer: that would additionally require lower-policy score
credit for the upper regularizer. Keep that methodology change outside this
implementation. Likewise do not add latent loss to RL rewards implicitly.

### Truncation

Apply `K_l = floor(X_l * eligible_count_l)` independently per window/trajectory
on each native axis, retaining the earliest K sampled emissions. Gate-1
eligibility comes from **executed** gate-0 patches. Its upper samples do not exist
for discarded lower patches. Compute rewards using executed boundaries while
scoring the original samples at both existing gates. Post-cap original samples
remain scored, consistent with the current transformed-policy objective.

The real top count is bounded by the product of the two caps, subject to integer
rounding. Alignment padding need not obey that exact product; account for padded
capacities separately. No batch/window skipping and no automatic B/T/G reduction.
A cap bounds token counts, not guaranteed VRAM. Validation uses uncapped p>=0.5
at both gates, so its possible lengths and memory must also be checked explicitly.

## 3. Fast execution and autograd boundaries

### Required execution order

| Region | Rows | Gradients | Sharing |
| --- | --- | --- | --- |
| Byte encoder + gate 0 | B | Yes | Once across G |
| Byte pool K/V/prefix and byte fusion preparation | B | Yes where consumed | Once across G |
| Lower layout, lower pooling, middle encoder + gate 1 | B×G | **Yes for all routes** | No cross-route dedup |
| Upper layout | B×G | No | Metadata from existing middle states |
| Selected middle preparation/top pool/backbone/fusion, middle decoder, byte fusion/decoder/head | B | Yes | Trajectory zero |
| Packed reward middle preparation/top pool/backbone/fusion, middle decoder, byte fusion/decoder/head | B×(G−1) | No | Detached views of existing prefix |
| Both score terms, penalties, optional latent loss | Matching routes | As specified above | One final backward/update |

Only **after gate 1** does downstream work split into a selected differentiable
route and no-grad reward routes. Middle→top pooling preparation belongs on this
side of the split too: it does not produce a policy and need not retain a backward
graph for reward rows. Reuse middle encoder outputs, not differentiable reward
K/V preparations. No second middle encoder pass for rewards.
Keep the selected-then-packed-rewards order, independent cost tensors and global
clip-to-1 before the shared-LR optimizer. Full-group middle policy activations stay
live across reward execution and backward; this is a real memory cost, not a
replay bookkeeping problem.

Compile two natural native variable regions, calling authoritative model methods:

1. Lower pooling → middle encoder → upper logits, with B×G rows and padded middle
   length S1. Keep sampling, host metadata and upper layout outside this region.
2. Upper pooling → top encoder → middle fusion/decoder → byte fusion/decoder/head,
   separately invoked for selected and no-grad packed reward rows, with S1/S2.

Reuse pool/fusion preparation; do not materialize byte hidden/K/V copies for all
routes ahead of their consumers. Preserve explicit identity-row shortcuts where
valid (not by inferring tensor values on the host). Native 128-token alignment is
applied independently to S1/S2; preserve an actual zero capacity and explicit real
counts. Both dimensions should be dynamic for non-singletons. Preallocate stable
RoPE table capacities before compile, as current model construction does, rather
than replacing exact-length module buffers on every shape.

### Fixed replay

Retain byte encoder/gate, byte pooling preparation and lower policy/layout replay.
Sampling remains outside deterministic graph capture. The variable middle gate,
upper layout and upper penalties execute compiled native initially; do not put
variable signatures into an unbounded 'fixed' graph cache.

Keep the fixed-shape byte/first-gate result region and its current one-gate
interface. The upper native loss reads the same detached group byte costs, forms
its gamma_1 suffix and gathers the mapped decision entries. Reuse objective
helpers; do not make a new dense-return capture output or overhaul ResultGraphs
solely to avoid a second small cost-centering operation. Equal-discount reuse is
optional if straightforward; neither hidden ownership coupling nor a new cache
is justified for it. Upper loss and selected latent terms are added to the fixed
scalar before one backward. Keep pooling preparation separate from encoder replay
so unused pool parameters retain grad=None on all-off execution.

Use the existing output registry, borrowed-input validation, returned-gradient
ownership and step-completion event. Do not capture the variable middle/top
regions, invent an eviction policy, or detach a differentiable prefix to make
capture easier. Completion means the whole loss backward and optimizer finished,
not a forward/replay launch notification.

### Metadata and RNG

A second gate introduces a second dependent shape decision. Budget one compact
count transfer per emission level; reuse each transfer for capacity selection,
real counts, cap telemetry and later branch decisions. Overlap the first transfer
with byte preparation and the second with selected middle preparation (and
no-grad reward preparation) where independent.
No per-row `.item()`, tensor snapshots, full-action host transfers, or new phase
fences in normal training. Do not claim a single transfer can know upper lengths
before the middle encoder has run.

Draw independent uniforms once per level, outside compilation/capture, in a fixed
level order. Gate 1 uses the padded [B,G,S1] shape; padded draws are ignored. Record
this RNG convention: changing alignment can change future RNG consumption. All
backends use the same padding and draws; supplied actions consume no draws.
Capture warmup never samples. Snapshot/resume retains the existing training RNG
contract, without promising cross-shape bitwise stochastic replay.

## 4. Optional latent NTP

Keep off or low-rank full-representation next-patch regression; no residual/dense
alternatives. For each enabled edge, the predictor reads that scale's final
coarse representation and targets its next normalized pooled input, detached.
Use selected-route statistics only, FP32 SmoothL1, real consecutive pairs and the
existing zero/one-patch grad=None behavior. Never form pairs across rows or across
an unfinished/truncated suffix.

Make placement explicit per level rather than silently attaching one predictor to
both edges. A natural default when enabled is the highest compressed scale;
per-level weights can enable both. For the middle predictor, specify its input as
the final middle state after top fusion/middle decoder; for the top predictor use
the final top backbone state. Emit separate losses/pair counts per scale. The
low-rank width defaults to half that scale's D. Targets are the pre-backbone,
normalized pooling outputs, never post-fusion states. Selected middle inputs must
not be detached, even though other routes skip downstream auxiliary prediction.

## 5. Lean implementation sequence

Integration constraint: do not convert the repository to an arbitrary-depth
execution framework. Keep existing two-scale composition, state-dict names,
initialization and replay interfaces intact. Add a small three-scale composition
and corresponding native orchestration using existing modules. Extract a helper
only where it removes real duplicated computations. Architecture modules still
own equations; adapters own execution, counts and staging. No separate trainer,
optimizer, pooling/fusion formulas, CUDA scheduler or compatibility backend.

1. **Explicit configuration.** Extend the factory to three depths with canonical
   per-scale widths/mixers and one decoder depth per fusion edge. Define list
   order clearly: scale lists are byte→top; decoder lists identify the receiving
   scale, not an ambiguous reverse traversal order. Keep current two-scale scalar
   fields and defaults working unchanged. Add one explicit two-value routing
   discount setting for three scales; omission broadcasts the current
   `routing_decay`, while an explicit pair selects different byte-time horizons.
   Avoid new execution-mode knobs and aliases.
2. **Authoritative composition.** Reuse `stages`, pools, norms, gates and the
   existing fusion modules with per-edge composition. One encode/pool/decode
   implementation should serve eager and compiled execution. Do not introduce a
   parallel stage-only backend or a generic graph-executor framework. Preserve
   existing two-scale checkpoint keys/initialization order; do not rename the
   current module tree just to obtain uniform multi-level containers.
3. **Objective helpers.** Add mapped byte-time credit and per-level regularizers,
   preserving current one-gate reduction and accepting an optional byte-time map
   and per-level discount for upper credit. Use a small explicit policy record for
   logits/actions/eligibility/byte times when needed, not tuple-position inference.
4. **Native orchestration.** Extend `routed_execution.py` and `native_variable.py`
   with the two variable regions and all-G differentiable middle prefix. Share
   preparation/buffers and reuse `cuda_runtime` without multiscale-specific CUDA
   scheduling. Keep actual model computations outside runtime infrastructure.
5. **Reporting/evaluation.** Wire both policies and per-level latent sums/counts
   through existing packed metrics. Report each edge's native token rate and its
   byte-equivalent compression; count capped byte windows once overall and report
   level triggers separately. Include actual/padded token volume for all G middle
   routes and selected/reward top/decoder work; remove the dormant omission noted
   above. Mask padding recursively in validation and label upper token lengths in
   middle-token units unless explicitly mapped to bytes.
6. **Analysis and docs.** Extend the shared collector to store level identities,
   eligibility and byte endpoint maps. Keep the two existing analysis entrypoints;
   select a level rather than adding scripts. At level 1, missing decisions are
   unavailable, not p=0; report confidence only on eligible middle tokens. Patch
   age can then be computed on byte-projected boundaries. Update directory
   inventories, method definitions and execution documentation; delete stale skip
   text. Do not alter old result artifacts.

## 6. Focused correctness checks before profiling

Use tiny CPU oracles first; no training launch and no broad architecture matrix.

- Hand-constructed lower/upper boundaries: native offsets, composed byte endpoints,
  exact causal fusion indices, unfinished tails and zero/one tokens, including
  mixed empty rows and nonuniform per-route middle counts.
- Tiny enumerated joint-policy expectation with gamma=1: compare analytical
  predictive-objective gradients with complete-trajectory REINFORCE plus direct
  prediction gradients. Include a middle logit that depends on differentiable
  lower pooling parameters; detaching the reward prefix must fail this control.
  Test unequal per-level discounted timestamp gathering against scalar byte
  recurrences, including gaps of different raw-byte lengths and the last byte.
- Constant per-step or identical rewards: exactly zero centered score credit;
  future-only dependence, no padding credit and no normalization by token count.
  Check a non-shared upper representation receives gradients on a reward route.
- Heterogeneous eligible counts: per-window/per-level penalty formulas, masks and
  derivatives. Verify original samples are scored after truncation, upper samples
  use executed lower tokens, and K=0 still trains byte NTP.
- Supplied-action RNG, independent on-policy trajectory sampling, no G² expansion,
  no dedup, native row order and exact detached cost restoration.
- Latent targets/detachment, per-level sums/pairs and unused-parameter participation;
  two-scale outputs/gradients and saved weights/config migration stay unchanged.

Then use **one small compiled three-scale model**, reused across checks, against
its eager reference. Cover full loss, per-module gradients, optimizer-state/grad=None
participation, fixed replay reuse, shorter/longer middle/top capacities and revisits,
zero top with nonzero middle, zero middle, both caps, and deterministic padded
validation. Hold sampled actions and detached MC costs common where isolating BF16
kernel differences. Raw BF16 losses/gradients need be finite and broadly agree;
near-zero AdamW updates are not a bitwise gate. Check causal prefixes under future
byte perturbations with fixed actions, plus autonomous thresholded routing.

CPU controls should remain under one minute. Keep the reused GPU workflow within
the existing ten-minute compile-inclusive budget, avoiding repeated compilation.
Report any uncovered contract rather than silently extending a matrix. These
checks do not establish full-size VRAM safety.

## 7. Runtime/VRAM checks and acceptance

After correctness, run a narrow directly invoked load/profile on the **requested**
B/T/G and chosen architecture. Do not assume a two-scale result predicts the
three-scale peak, silently microbatch, or lower widths/G to make it fit.

At fixed width and approximate lengths N1≈r0*T, N2≈r1*N1:

- Middle encoder/upper-policy activations are O(B*G*N1*D1*depth1), not selected-only.
  Top and middle-decoder saved activations are selected-only, but reward workspace
  overlaps the live selected and all-G prefix.
- Global attention work scales roughly with sequence length squared; saved
  activations/Flash workspace are not equivalent to materializing a dense matrix.
  SWA bounds attention work by its window, while projections/MLPs remain linear
  in tokens and quadratic in width. Widening a scale can outweigh compression.
- Middle fusion/decoder runs at N1 on every trajectory even if N2 is zero; byte
  decoder/head still runs at T on every route. A tiny top count alone does not
  imply a cheap step. Expect no unconditional speedup over two scales.
- Track logical native lengths and padded capacities independently at both edges.
  A 128-token floor can dominate a very sparse top sequence, and two padded axes
  create more compiler contexts than the present single axis.

Exercise a short variable-emission load using prescribed lower/upper masks on real
training windows: changing middle with stable top ratio, changing top with stable
middle, and return to earlier capacities, including all-off/ceiling-limited cases.
The actual cap-product maximum should be measured with both caps applied, and
uncapped validation peak measured separately if that mode will be used. No
full-emission training preflight and no automatic test hook before future runs.

Measure, using existing diagnostic infrastructure and separate intrusive traces:

- clean mean/median/P95 step time, actual wall time, NVML GPU utilization;
- allocated/reserved peak memory over complete forward, packed rewards, backward
  and optimizer, with startup/capture overhead reported separately;
- encoder, each pooling preparation/pooling/backbone, both fusions/decoders,
  output head, metadata wait and backward contributions, noting overlapping ranges;
- fixed capture/replay counts, native calls/served capacities, actual versus padded
  volume and host waits. Repeated shape visits should reuse compiler variants,
  not recreate RoPE buffers or fixed replay owners per token length.

Acceptance requires correct byte-time credit/causality, preserved B/T/G/objectives,
all-G middle gradient paths, selected-only prediction/latent gradients downstream,
no revived variable-replay infrastructure, successful representative full-step
memory load, and an honest bottleneck report. If memory is inadequate, identify
which retained tensors dominate; selective native activation checkpointing can be
a later measured optimization, not an undisclosed change to the initial comparison.
Do not adopt a custom kernel, allocator forecast or replay scheduler as part of
this feature. Full PG19 training follows only after explicit user approval.
