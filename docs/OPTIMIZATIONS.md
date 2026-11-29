# SWA execution optimizations

## Current execution options

All options preserve the requested batch, trajectory count, model architecture and AdamW algorithm. Existing training presets remain unchanged unless their documented experiment explicitly enables an option.

- `--pinned-input`: two reusable pinned uint8 host buffers and device conversion buffers, with events protecting host reads and device consumers. Window contents and order match ordinary loading.
- `--log-every 100 --log-details-every 0`: sparse training scalar summaries packed into one transfer. Optional interval histograms run on GPU and count all original trajectories, including duplicates. Sparse logs describe the logged batch, not interval averages. Validation retains full diagnostics and checkpoint scheduling is unchanged.
- `--deduplicate-routes`: sample all G masks, compare complete masks exactly within each window, run each representative once, then restore original G costs and multiplicities. The full-group NTP path falls back to ordinary execution when all routes are unique. Floating-point accumulation can differ. Generic default is off; WikiText presets enable it, while standard PG19 presets retain their prior policy. The requested PG19 fast diagnostic run explicitly enabled it.
- `--single-route-ntp`: backpropagate byte NTP through original slot zero, score remaining unique routes without gradients, and use the original G samples for RL. This deliberately changes the stochastic byte-gradient estimator from full-group NTP; it is not an execution-equivalence claim against full-group training. Execution comparisons below use this same estimator in both hierarchy arms.
- `--optimize-routes`: consolidate exact representatives and three execution capacities into one small pinned transfer/host wait, overlap pooling preparation, remove selected identity gathers, and restore G8 costs with a fused Triton copy. Reward row count does not specialize that kernel. Shared Bernoulli-variance work is computed once per window, then expanded before the original G8 reductions; action-dependent counts remain per route.

## Compilation and replay safety

Local FlexAttention and RoPE compile with `dynamic=True`, avoiding the earlier per-length specialization exhaustion. This compiler strategy is distinct from CUDA graph replay. Compiled backward donates saved buffers: use one backward per forward rather than `retain_graph=True`.

Training forward/backward CUDA graph caches are **bounded and non-evicting**. Each admitted shape retains its callable, private pool and referenced attention masks until an explicit synchronized clear. Unadmitted shapes use ordinary compiled execution. Thus changing coarse shapes does not destroy or recycle live training graphs. The prior illegal-memory-access history concerned evicting training graphs and delayed cyclic destruction; it is not evidence that fixed-shape replay or retained graphs require a 32k-step qualification run. Normal garbage collection remains enabled.

The optimized regions are:

- `--cuda-graph-forward`: complete deterministic single-scale loss forward/backward.
- `--cuda-graph-selected`, with backbone replay, optimized routes and single-route NTP: shared encoder/gate, separate pooling preparation, selected downstream predictor, policy layout, and joint-result calculation. Regions replace their inner stage replay rather than nesting graphed autograd calls.
- Policy layout draws the original full-group random tensor **outside** capture; capture warmup consumes no training randomness. Probabilities, masking and exact route layout run inside replay. Dynamic bucket selection and the one metadata wait remain outside.
- Selected downstream shapes are bucketed by `--coarse-bucket-size`. Causal right padding and dummy reward rows never enter retained predictions or G8 normalization.

Pooling preparation stays a separate autograd node. Zero-emission selected graphs omit unused prepared inputs, preserving `grad=None` for unused pooling/coarse parameters. Identical-route RL keeps connected zero gate gradients so AdamW momentum and decay behave correctly.

Forward-only reward replay has a separate, budgeted cache. It may evict after synchronizing outstanding work; returned rewards have already been restored into independently owned group costs. Shared input buffers are reference-counted. `--reward-graph-cache`, `--reward-graph-cache-gib`, and `--reward-graph-admission-hits` control count, private-pool bytes and recent-frequency admission. Omitted admission retains the earlier policy. The reward budget is not a bound on total retained model/graph memory or transient capture peaks.

Only joint `result['loss']` is differentiable through the compact optimized training backend. Component losses, logits, reward costs and probabilities are detached diagnostic side buffers. Loss-only/cost-only captured outputs avoid allocating and copying unused gradients, including 128 MiB of byte logits per PG19 step. Ordinary model, evaluation and probe APIs retain their normal outputs. Complete backward before the next forward reuses buffers; clone diagnostics retained across steps.

No long soak was run. Existing non-evicting lifetime safeguards, fallback/return-to-cache tests and exact-configuration preflights are the current basis for adoption. Revisit lifetime stress when changing eviction, ownership or overlapping-forward behavior, rather than treating every replay addition as a new 32k-step gate.

## Measured PG19 results

RTX 5090, width64/head2/window128, bf16, B8/L32768; hierarchy G8 with single-route NTP and exact deduplication in both arms. Real training windows, forward/backward/AdamW, actual sampling, logging and rolling checkpoints every250 steps are included. Performance uses frozen checkpoints and LR0 while optimizer moments/counters update. Two500-step windows follow warmup: baseline320 steps, final hierarchy1200. Profiling is separate. NVML is sampled every50ms over each measured window; GPU activity is not SM/tensor-core occupancy. CUDA-event intervals include idle gaps.

| Model | Control mean ms | Optimized mean ms | Speedup | Optimized GPU activity, two windows | Optimized peak allocated / reserved GiB |
|---|---:|---:|---:|---:|---:|
| SWA `[4]` | 15.94 | 15.24 | 1.05× | 99.73% / 98.96% | 0.14 / 3.04 |
| Hierarchy `[2,2]` | 50.92 | 18.55 | 2.74× | 95.57% / 95.21% | 5.96 / 22.76 |

Controls use ordinary window loading and legacy logs every10 steps. With pinned input and scalar logs every100, stage-replay baseline measures15.40ms; most baseline benefit comes from input/logging. Hierarchy with those same input/logging controls measures49.77ms, so broader replay/routing account for most hierarchy savings. Hierarchy control reserves at most10.37GiB; broader cache coverage costs memory. The optimized hierarchy uses selected-cache capacity4, coarse buckets4096, reward-cache capacity16, reward-pool budget16GiB and admission after2 recent occurrences.

Baseline timing predates the final compact diagnostic-output cleanup; final baseline code was subsequently gradient/optimizer verified. Startup can exceed timed retained memory: baseline nonzero-LR preflight peaked5.70GiB reserved. Final hierarchy nonzero-LR preflight, with warmed replay at emission probabilities .25, .999 and1.0, passed without OOM and peaked17.89GiB reserved. Its retained cache mix differs from the settled-policy benchmark; this does not assert that every possible cache combination was simultaneously warmed.

The final hierarchy profile has about39.85 ordinary kernel launches and9.7 graph launches per step, versus160.65 ordinary launches in the earlier partial implementation. Remaining gaps include rare uncached-shape fallback, graph input/gradient copies, dynamic sizing and unchanged eager AdamW (16 ordinary launches/step). Two of20 profiled steps accounted for roughly half the ordinary forward launches; profiler durations are not production timings.

Artifacts/configurations/source hashes: `runs/profile-optimized-pg19/`, especially `baseline-optimized.json`, `hierarchy-final-compact.json`, warmed controls, and `source-compact-final/`. Extra route-count sweeps were stopped; no long soak or subsequent full training run was launched.

## Gradient and optimizer verification

Functional tests cover original G8 multiplicities, unequal duplicates, all unique/identical, all-off/all-emit, unfinished suffixes, optional post-fusion blocks, buffer reuse, RNG consumption, fallback/return-to-cache, and detached diagnostics. Float32 comparisons check losses, gradients and successive AdamW parameters/moments. CUDA bf16 tests exercise complete replay and optimizer steps, including prior nonzero momentum and renewed diversity.

Full-size verification uses separate processes and identical pre-update states, five mask cases ×four updates, actual LR1e-3 and controlled nonzero AdamW momentum. Existing tolerances were not relaxed.

| Model / backend | Result | Maximum gradient relative L2 | Maximum parameter absolute difference | Maximum moment relative L2, first / second |
|---|---|---:|---:|---:|
| SWA `[4]`, ordinary backend policy | Pass | 1.69e-7 | 1.19e-7 | 7.70e-8 / 2.71e-8 |
| Hierarchy `[2,2]`, strict deterministic verification | Pass | 2.21e-4 | 2.71e-6 | 9.71e-6 / 8.35e-7 |

Gradient absence, optimizer counters and parameter groups match. The independent deterministic hierarchy reference repeat is bitwise exact. Strict verification sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True, warn_only=False)`; performance measurements use the ordinary backend policy.

Ordinary bf16 hierarchy verification exceeded some inherited elementwise gradient tolerances even for an independent repeat of the reference. Maximum global gradient differences were0.273% for reference repetition and0.268% for optimized execution; costs and scalar losses were bitwise identical. Those failed reports remain recorded as numerical controls, not relabeled passes. Deterministic verification separates that variability from implementation differences; neither matched-state test establishes bitwise long-run training trajectories.

Routing centering now subtracts original route zero before the group mean, making identical rewards exactly zero. The previous formula could create artificial residual advantages that AdamW amplified. Both current control and optimized paths use the corrected reference. Earlier trained weights and measured PPL remain historical results; the bug's training-trajectory effect is unknown. See `METHOD.md`.

## Other retained controls

`--microbatch-size` is opt-in: chunks retain full trajectory groups and take one batch-level optimizer step; clone accumulated gradients before replay buffer reuse. No microbatching was used in the results above.

`--gate-lr-multiplier` defaults to0.1; `--tokenizer-lr-multiplier` instead scales the fine encoder/gate/pooling/fusion group and requires gate multiplier1. PG19 diagnostic comparisons here use uniform learning rates. Learning-rate groups are saved in configuration and logs. Standard presets, diagnostic checkpoint retention and model architecture are independent of execution options.
