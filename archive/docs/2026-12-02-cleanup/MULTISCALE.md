> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# Three-scale PG19 preparation

The prepared architecture is `[1,1,2]+[1,1]`, with widths32/64/128 and two heads
at each scale. Decoder depths are in coarse-to-fine order. Fine/post-byte SWA
keeps window512/ALiBi; each compressed scale independently selects `swa` or
`global-rope` (causal native Flash attention, coarse-index RoPE/base10000).
The middle decoder follows the middle encoder's mixer choice.

| Stage | Width | Blocks | Mixer |
|---|---:|---:|---|
| Byte encoder | 32 | 1 | SWA |
| Middle encoder | 64 | 1 | selected middle mixer |
| Top encoder | 128 | 2 | selected top mixer |
| Middle decoder | 64 | 1 | selected middle mixer |
| Byte decoder | 32 | 1 | SWA |

Both pooling stages use projected channel attention without mean residual,
32→64 and64→128, followed by RMSNorm. Fusion separately RMS-normalizes scales
and uses1+scale FiLM: top128→middle64, then middle64→byte32. Final byte RMSNorm
and a bias-free256-way readout follow the byte decoder. Linear gates initially
emit with probability0.25 at each conditional decision; expected top emission
per raw byte is0.25² initially. Layer widths and mixer choices are serialized.

## Objective and credit

One original on-policy trajectory supplies byte-NTP gradients. G5 independent
trajectories supply predictive group-relative REINFORCE, discount0.999 in **raw
byte units**, not coarse-token units. A decision after byte t receives costs
from target byte t+1 onward. The final window decision has no predictive return.
The middle gate is eligible only at the first gate's emitted endpoints.

Gate0 log probabilities train the fine encoder/head. Gate1 log probabilities
train its head, the middle encoder, first pooling/norm and shared fine encoder.
The sampled first-stage boundary mask is discrete: it receives its own score
credit, not a straight-through gradient from gate1. All middle policy states
remain differentiable across all requested trajectories. Only computation
**after the final gate** is no-grad for reward-only routes. The top encoder and
both decoder/fusion stages receive NTP gradients from route0 only, not from
stopped reward targets. Independent peer trajectories provide the leave-one-out
baseline even though their middle states differ.

Prepared configs retain the current0.5*mean(eligible p)^2 direct regularizer and
zero confidence penalty, no efficiency modulation/count advantage. The mean is
across eligible decisions of both levels. This is the existing conditional,
pathwise probability penalty, kept separate from predictive returns; it does
not supply upstream score-function credit for how first-stage actions alter
downstream regularization. Do not describe the combined update as an unbiased
gradient of an expected global compression penalty. Predictive credit tests
isolate this term; another control checks the actual regularized fast objective.

## Efficient execution

- Every policy level uses the same encoder/gate replay adapter. At byte level
  it covers embedding, encoder and gate; at middle level it covers incoming
  pooling/norm, encoder and gate. Outgoing shared preparation is a separate node;
  unused pooling projections retain grad=None.
- Identical first-stage masks share incoming pooling, middle encoder and gate.
  States and logits are
  restored to all G routes with differentiable gathers: gradients sum with
  original multiplicity and gate1 still draws independently for every route.
  This is exact prefix deduplication, not removing policy samples. Partial
  unique-row batches are bucketed up to B×G, and native token lengths are padded
  to1024-token capacities, capped by the parent's128-aligned extent.
- Sampling, routing metadata and prefix dedup stay outside capture. First-stage
  representative/count metadata shares one host transfer, overlapped with shared
  pool preparation; final joint representatives and top capacities share a
  second. Avoid a separate nonzero synchronization per downstream branch.
  Initial fine features are not materialized B×G times. Higher regions borrow
  persistent fine/preparation buffers and retain their producer owners.
- Once both gates exist, complete routes deduplicate by **both raw masks**.
  Their costs are restored to the original group before either policy loss.
  Deterministic inference/full-group execution uses the same joint dedup.
- One tensor-only nested decoder region contains second pooling, top backbone,
  both fusions, middle/byte decoding and byte CE. Selected autograd graphs retain
  a bounded four-entry set with ownership-aware completed-step replacement.
  Compatible larger capacities replay;
  uncovered shapes use ordinary compiled execution. Both compressed capacities
  and zero/nonzero-tier semantics belong in the key: empty top context must not
  reuse a nonempty graph and change AdamW's grad=None behavior.
- Forward-only reward graphs have bounded count/byte budgets, cloned cost
  outputs, independent ownership and synchronized eviction. Rejection under
  memory pressure falls back without changing B, G, precision or the objective.
  Reward rows use power-of-two padding when enabled. No lifetime capture cap or
  permanent per-shape prohibition is added to the adaptive reward cache.
- Per-level regions use the same bounded, completed-step replacement and
  SWA-mask/RoPE ownership as two-scale replay. Byte encoder/preparation uses
  two-hit admission; intermediate policy regions use four requests in32 calls,
  with64-call cooldown. Larger compatible graphs can serve requests while
  repeated demand admits a closer fit. Sampling consumes no capture RNG.
  Highest-stage/middle-decoder work remains in nested replay. The separate
  generic stage-only backend is retired; `stats()['levels']` reports each policy
  region rather than obsolete stage counters.

The original slow implementation disabled all specialized replay for multiscale,
did not bucket the route-dependent middle lengths, invoked its middle decoder
outside replay and materialized expanded fine/token inputs. It also recomputed
identical middle prefixes. These are execution problems; route-dependent RL
states still intrinsically require more differentiable work than two scales.
Prefix logical/unique/physical rows and slots are logged separately so that
padding and sharing are measurable.

## Checks, not full training

Four configs: `configs/pg19-multiscale-{swa,global-rope}-{swa,global-rope}.json`.
Their batch16/context16384/G5 and one-epoch LR/decay settings match the current
PG19 protocol. For example, CLI architecture controls are:

```text
--layers-per-scale 1 1 2 --width 32 --head-dim 16
--scale-widths 32 64 128 --post-scale-layers 1 1
--stage-mixers swa global-rope --scale-integration film
```

`bash experiments/check-pg19-multiscale.sh NEW_OUTPUT_DIRECTORY` is a serial
**diagnostic-only queue**. It first waits for the protected NTP training tmux
session to exit and requires successful validation/status. It then runs:

1. CPU exact joint-policy enumeration against the expected-cost gradient,
   raw-endpoint/discount/mask credit checks, upstream-gradient checks, causal
   future perturbations, empty tiers, widths/mixers/depths/reload, and fast
   selected-route versus explicit native objective/AdamW controls.
2. Small GPU native versus replay output/gradient tests and matched-gradient
   optimizer moments, all four mixer combinations. Include partial duplicates,
   identical first masks/different second masks, empty tiers and revisits.
3. For each config, exact requested B/context/G complete optimizer steps with
   320 warmups and80-call holds at60% conditional emission per stage, a sparse
   transition and stress revisit, plus empty-top/all-off checks. Both policy
   masks are controlled. Report actual OOM/config/phase/step and allocator
   summary. Check and report actual stress replay admission; a fallback-only
   pass does not establish captured capacity. These are advisory warnings,
   not launch blockers. Never silently retry with a smaller batch/G. Optional
   `--stress-rate 1` retains99.9% distinct and100% extreme checks; the latter
   alone deduplicates routes. Actual profile/training OOMs remain errors.
4. Independently of advisory preflight status:320 real on-policy warmups and500
   timed training steps, plus a separate five-step CPU/CUDA trace. Report wall
   mean, stream median/P95, sampled GPU utilization, allocated/reserved memory,
   captures/hits/evictions, prefix sharing and reward padding. Cold setup is
   separated from the measured phase; measured captures remain in wall time.

Preflight OOM warnings are retained and profiles proceed in fresh processes;
correctness errors still fail preflight. There is no full-training launch. Detailed logs live under
`runs/multiscale-preparation/`, excluded from Git. Until these queued checks
finish, full-size capacity and speed are **pending**, not implied by unit tests.

## Historical checks before per-level replay (2026-12-01)

Preparation is implemented; no full multiscale training is launched. The protected
two-scale NTP run and its validation completed before GPU diagnostics began.
CPU controls: 9 passed, plus 18 adjacent regression tests. GPU native/replay
controls: all four mixer combinations passed, with matching gradient-presence
semantics and BF16 gradient tolerances. CPU checks compare actual AdamW updates
and moments; the GPU optimizer control uses matched gradients to isolate update
correctness from BF16 rounding. These are distinct controls, not bitwise BF16
gradient equivalence.

Initial real-step results (320 warmups, then 500 steps, random initialization):

| Middle / top | Mean step | GPU utilization | Peak reserved |
|---|---:|---:|---:|
| SWA / SWA | 40.24 ms | 48.9% | 16.70 GiB |
| SWA / Flash MHA + RoPE | 37.23 ms | 52.1% | 16.88 GiB |

These are evolving on-policy trajectories, not a matched-shape attention backend
benchmark. Cold compilation/capture is excluded; packing/host dispatch remains a
limitation, so high GPU utilization is not established. The SWA/MHA dense selected
replay capacity check passed at B16×16384/G5, peak reserved 30.35 GiB. Dense reward
capture was rejected by the memory guard and used compiled fallback with the same
batch/group. SWA/SWA still needs its stronger dense-capture confirmation; the
original shorter hold passed execution but did not admit the largest selected
graph. Remaining combinations and that confirmation were not completed before
the diagnostic queue was stopped. No reduced-size retry is permitted.

Historical results: `runs/multiscale-preparation/SUMMARY.md`; regenerate using
`python -m experiments.report_multiscale_readiness`.

Diagnostics and their queues were stopped at the user's request. Remaining checks are incomplete; resume explicitly later.

## Per-level replay verification (2026-12-01)

The current implementation replaces generic stage replay with the reusable
per-policy-level regions above. Three-scale routing/layout stays outside
capture; the two-scale layout adapter is unchanged. Shared preparation, joint
two-policy loss and nested selected/reward decoders remain enabled. Reward byte
limits govern cache retention, not half of GPU capacity; historical guard
rejections above are not current memory-fit evidence.

Native/replay GPU controls pass for all four middle/top mixer combinations,
including partial prefix duplicates with different second decisions, empty top
tiers, all-off routes and revisits. Gradient-presence semantics match; BF16
relative gradient error must be below4%. The GPU AdamW control injects matched
native gradients before comparing parameters and moments: it isolates optimizer
behavior rather than claiming bitwise equality of BF16 gradients. CPU controls
compare actual fast and explicit-objective gradients and optimizer updates.

Variable-context/replacement tests shrink and grow capacities, exercise actual
per-level evictions, and confirm sampling masks and RNG state match native
execution with constant readouts. That focused test sets cooldown to zero to
exercise replacement quickly; production admission/cooldown is unchanged.
Two-scale compiled pooling/byte-block replacement and replay gradient-accumulation
controls also pass. No full-size three-scale speed, GPU-utilization or capacity
claim follows from these small controls, and no training is launched.
