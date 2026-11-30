# Execution optimizations

## Defaults and controls

Training model construction enables local RMSNorm/MLP compilation by default.
`--no-fused-regions` restores the original execution path. Replay uses
`--reward-cache-policy retained`; experimental `coverage` scoring and historical
`legacy` eviction remain explicit controls. Datasets and run artifacts stay out
of Git. Changes preserve requested batch/group sizes unless the selected method
explicitly changes the byte-gradient estimator.

- `--pinned-input` stages identical byte windows through two reusable pinned
  host/device buffers, with events protecting producer and consumer lifetimes.
- `--log-every 100 --log-details-every 0` reduces scalar transfers. Logged metrics
  describe individual batches, not interval averages. Full validation is separate.
- `--deduplicate-routes` compares complete masks exactly within each window,
  evaluates representatives and restores original G costs/multiplicities.
- `--single-route-ntp` differentiates byte NTP through original route zero and
  scores other distinct routes without gradients. It changes gradient variance
  relative to full-group NTP; see METHOD.md. Both benchmark arms use the same
  estimator. Three-scale training retains gradients through the middle encoder
  for all routes because its second gate depends on those states.
- `--optimize-routes` overlaps pooling preparation with one pinned route-metadata
  transfer/wait, avoids identity gathers and restores full-group costs on GPU.
  Connected zero gradients and `grad=None` distinctions are retained for AdamW.
- Microbatching remains opt-in and was not used in the measurements below.

## Local compilation of native PyTorch operations

`model/fused_regions.py` uses `torch.compile(fullgraph=True, dynamic=True)` for
pre-attention RMSNorm and RMSNorm→Linear→SiLU→Linear→residual arithmetic. There
is no handwritten norm kernel. Native modules, parameter objects and checkpoint
keys remain unchanged. The supported pattern requires affine RMSNorm and unbiased
Linear/SiLU/Linear projections; different norms, activations or biases retain
original module execution. Raw model construction retains the reference path;
the experiment/training factory enables compilation.

FlexAttention, RoPE and byte readout/loss have separate compilation scopes.
Attention-mask preparation, pooling, routing and shape selection stay outside
these new local regions. CUDA graph replay relaunches kernels; it does not itself
fuse tensor operations. Dynamic compilation and replay-cache management solve
different problems. Use one backward per forward; compiled backward may donate
saved buffers.

### Measured benefit

RTX5090, B8/L32768, width64/head2/window128, bf16, G5/T4, retained scheduler,
pinned inputs, original MLP gate/mean-attention/FiLM. Each paired run loads the
same completed checkpoint, executes320 warm and500 measured full optimizer
steps atLR0, then collects a separate10-step trace.

| Model | Native wall ms | Compiled wall ms | Reduction | Reserved GiB native→compiled |
|---|---:|---:|---:|---:|
| [6] | 21.97 | 19.60 | 10.8% | 4.17→4.17 |
| [2,4] | 30.88 | 27.83 | 9.9% | 22.34→22.53 |
| [1,3]+[2] | 30.39 | 28.68 | 5.6% | 21.71→22.66 |

Startup plus320 warm steps costs16.1→30.2s,35.1→54.5s and36.3→39.4s respectively.
These include execution and compiler-cache state, not isolated cold compilation.
Data/checkpoint/RNG seeds match, but BF16 rounding can change sampled actions and
dedup counts. These are practical learned-policy timings, not identical-mask
speed proofs. No full training or checkpoint modification accompanied this work.

Verification covers FP32/BF16 forward/input/parameter gradients, three AdamW
updates, parameter identity and checkpoint compatibility, unsupported-pattern
fallback and the default/control factory paths. Five whole-model updates through
replayed128/256 shapes have maximum per-parameter gradient relativeL2 error
0.003209, moment relativeL2 error0.001991 and parameter absolute difference
1.369e-5. Agreement is not bitwise equivalence. Dynamic batch sizes2/3/5 and
lengths64/128/257/509/1024 leave Dynamo graphs unchanged at4→4 after warming
grad/no-grad variants. This does not promise zero compilation for new widths,
dtypes or arbitrary architecture changes.

Warmed [1,3]+[2], B8/L32768/G5, AdamWLR.001, cache4/reward16/16GiB, emissions
15/25/50/75/99.9/100% passes full optimizer steps at peak27.63GiB reserved.
Results, source hashes, traces and verification: `runs/profile-fused-regions/`.

## Replay ownership and memory

- `--cuda-graph-forward` captures a deterministic baseline's loss and backward.
- `--cuda-graph-selected` captures shared encoder/gate, separate pooling
  preparation, selected predictor, policy layout and joint result. These regions
  replace inner stage replay rather than nesting graphed autograd calls.
- Bernoulli randomness is generated outside capture for the original full group.
  Preparation omits unused inputs on zero-emission branches to preserve
  `grad=None`. Only joint `result['loss']` is differentiable in the compact
  backend; other outputs are detached diagnostics. Finish backward before reuse
  and clone diagnostics retained across steps. Ordinary probe/evaluation paths
  retain their normal API.
- Reward/selected/stage caches share smallest-compatible-capacity lookup,
  preserving dtype/device/layout, ablation and zero/nonzero-slot semantics.
  Padding and dummy rows do not enter original costs or G normalization.
- Default training caches are bounded and non-evicting. Reward pools are
  forward-only and may be released after synchronization. Their costs have
  already been copied into independently owned group storage.

The reward cache has count and byte budgets. Admission also checks aggregate
private pools against half-device memory. Eager fallback reserves2GiB plus
row/length/width/post-depth-dependent workspace. Available eager memory includes
free device memory and inactive ordinary-allocator space, excluding private-pool
slack. Retained misses keep graphs when this workspace fits; pressure releases
only reward pools. These are conservative estimates, not a universal OOM proof.

There are no explicit lifetime capture limits or permanent per-key admission
bans. Captures/rejected admissions use64-call cooldowns; even measured overruns
can retry. Live capacity/memory limits remain. Fixed-shape baseline/upstream/
layout/result caches do not become adaptive merely because lifetime caps were
removed.

Historical failure motivating these guards: the B8/L32768/G8 [2,2] linear-gate
run OOMed after step600 on a448MiB FiLM allocation, with19.64GiB private pools,
27.30GiB live allocation and133.69MiB free on the31.36GiB device. Its last saved
checkpoint is step500. This was aggregate-memory exhaustion, not observed
illegal access; the reward-only16GiB budget was insufficient. Later warmed dense
checks passed. Artifacts: `runs/pg19-t8/hier-2-2-linear-fast-1000/` and
`runs/profile-retained-reward/final/`. Earlier throughput measurements that
predate memory-guard changes are historical controls, not current guarantees.

## Experimental coverage scoring

`coverage` forecasts256 calls from equally weighted32/256-call request histories.
It records demand before compatible substitution and scores marginal time saved
against existing coverage. Sampled CUDA events are queried only after completion.
Direct timings and same-mode shape extrapolation take priority; a single
replay/eager ratio per scheduler starts at0.65 and updates from matched-key
samples with EMA weight0.2. Capture must repay1.25× measured capture wall cost;
replacement uses a64-call cooldown. Greedy reward victims minimize lost savings
per byte. The forecast and shape extrapolation are heuristics.

Training retirement is queued until `step_boundary()` after backward, result
release and optimizer update. Only a pending retirement synchronizes and frees
training entries. Standalone callers must explicitly declare that boundary;
otherwise their training caches remain retained. Training scoring currently uses
forward timings and graph counts, not a fitted backward/memory cost model.

This scheduler remains optional. In the noisy20→50→10→50→30% test,100-step
intermediate holds/ramps followed by a1000-step final hold, the current256-call
scorer measures36.49ms versus retained33.30ms over1800 steps. Final-hold means
32.30/31.91ms and last500 stream intervals31.99/31.97ms show similar late speed.
Scoring reserves19.07 versus23.13GiB, captures2/evicts1 versus2/0, and ends with
measured ratio0.7039 after128 updates. Both arms use identical seeded ±2-point
rate noise, mask fixtures and data; LR0 full optimizer steps do not test learning.
This predates local arithmetic compilation. Controls and superseded1024-call/
no-discount experiments: `runs/profile-coverage-replay/`.

Do not attribute the historical smooth38.54ms→noisy34.26ms change to noise:
83% comes from one first-ramp timing difference, with differing revisions and
compilation warm states. There was no controlled noise-only ablation.

## Real-learning profile before local arithmetic compilation

Seed5678 random initialization, actual PG19 train windows, B8/L32768/G5/T4,
LR.001 on the original83818-step cosine schedule.320 warm plus1680 timed steps
make2000 learning updates;20 extra updates collect separate traces. No validation.

| Model | Mean wall ms | Median stream ms | P95 stream ms | GPU utilization | Reserved GiB |
|---|---:|---:|---:|---:|---:|
| [6] | 22.04 | 22.00 | 22.11 | 99.9% | 4.17 |
| [2,4] | 33.18 | 31.66 | 37.32 | 97.6% | 21.88 |
| [1,3]+[2] | 44.21 | 44.16 | 48.50 | 99.4% | 22.71 |

Hierarchy reward replay covers1676/1680 and1666/1680 calls, with one new capture
each and no evictions. GPU kernel normalization costs5.34/6.96/9.12ms; other
pointwise/reduction/copy4.59/9.99/11.00ms; matmul5.64/6.36/7.93ms; local attention
3.59/3.01/3.95ms. Full-byte post-fusion work repeats for reward routes too.
Rectangular reward token-padding ratios1.61x/1.78x are not whole-step FLOP ratios.
CPU event waits include queued GPU work and cannot be added to GPU durations as
removable overhead. Kernel names group fused operations approximately; hardware
bandwidth/stall counters were not collected. Late traces do not represent every
earlier policy regime. `runs/profile-pg19-random-init-2000/` preserves full details.

## Earlier numerical controls

Replay-only deterministic [4]/[2,2] controls verify unchanged gradients, AdamW
state, gradient absence and counters. Ordinary BF16 repeats themselves varied;
those failures were retained rather than relabeled passes. Routing advantages
now subtract route zero before centering to eliminate artificial advantages for
identical costs; earlier training trajectories may contain that residual signal.
Saved weights and PPL remain historical results. See METHOD.md and
`runs/profile-optimized-pg19/` for exact controls and tolerances.

Multiscale split/dedup checks verify algebra with shared detached rewards.
Independent shape-dependent reward rounding can change optimizer updates, so
strict end-to-end bitwise equivalence is not claimed. Three-scale performance
remains deferred; see TO_OPTIMIZE.md. Historical gate/learning-rate diagnostics
are described in PROBES.md, not part of the current execution defaults.
