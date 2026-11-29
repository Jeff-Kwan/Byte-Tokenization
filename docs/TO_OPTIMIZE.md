# Hierarchy training optimization plan

## Objective and constraints

Reduce end-to-end training step time by minimizing CPU–GPU synchronization, simplifying logging, avoiding redundant G8 routing computation, and extending replay where shapes and memory lifetimes permit it.

The PG19 run and validation have finished. Implementation and isolated performance experiments are now authorized; this does not authorize restarting full training. The follow-up scope prioritizes changes that apply across architectures, with a target of **at least 95% average GPU utilization over 500 warmed complete steps for both SWA `[4]` and hierarchy `[2,2]`**. End-to-end speed and memory remain necessary controls; busy work cannot satisfy the goal.

Keep the comparison at PG19 `[2,2]`, B8/L32768/G8, bf16, one-route byte NTP, exact within-window deduplication, and the existing learning settings. Preserve all eight original samples and their multiplicities. Do not reduce batch size, microbatch, change precision, alter pooling/fusion architecture, or change the optimizer to obtain a speedup. Architecture experiments belong in `TO_TRY.md`.

## Evidence and baseline

The passive November 29 observation found approximately 31% average GPU activity, one busy CPU core, normal GPU clocks, and no observed CPU quota, thermal, or power throttling. Recent steps took about 64–68 ms. These observations suggest dispatch/synchronization gaps but do not attribute their duration; CPU utilization can include waiting for CUDA.

Replay was already effective in the checked 1,000-step interval: fine-stage hits 100%, coarse-stage hits 91%, reward hits 85%, with no captures or evictions. Increasing cache size alone is therefore not the first intervention. Channel-attention pooling already has a fused Triton implementation; its surrounding projections, mean prefix, gathers, and fusion still matter.

After the run finishes:

- Preserve its source hashes, configuration, logs, and checkpoints as the control. Use training data for all performance experiments.
- Profile a short warmed sequence of complete steps, including input assembly/transfer, sampling, forward, backward, AdamW, logging, and checkpoint overhead. Record CPU launch gaps, scalar readbacks, synchronization calls, kernel time, and allocation/capture events. Keep profiled timings separate from normal benchmark timings.
- Use both predefined masks at 1/2/4/8 unique routes and changing masks from early and settled policies. Fixed masks alone previously overstated replay benefits.
- Compare isolated changes and their combination against the same control, using repeated interleaved measurement blocks. Keep the allocator warm; report arithmetic mean, median, p95, allocated/reserved memory, cache reuse, padding overhead, and startup/capture costs separately. Retain raw samples.

## Implementation sequence

### 1. Simplify logging first

The current logger runs every ten steps. It reads several GPU scalars separately, copies all G8 masks to CPU, and counts every emitted interval in Python, including duplicate routes. At about 20% emission this processes roughly 400,000 lengths per logged batch.

- Use the existing `--log-every` control with 100 as the future optimization preset's interval. Keep step 1 and the final step. Do not silently change existing presets.
- Retain lightweight full-group NLL, selected-route NTP NLL, emission rate/probability, executed routes per window, LR, elapsed time, and replay counters. Pack detached GPU scalar summaries into one transfer per logging event instead of repeated `.item()` calls.
- Add `--log-details-every`, default 0, to make training token-length histograms optional. When enabled, calculate the histogram on GPU and transfer only counts. Preserve trajectory multiplicities; do not substitute the unique-route histogram for the original G8 statistic. Keep full validation/probe diagnostics available.
- State explicitly that sparse scalar logs describe the logged batch, matching current semantics; do not label them interval averages. Omit disabled histogram fields rather than writing misleading zero counts.
- Avoid computing diagnostic-only tensors on unlogged training steps where callers do not need them. Preserve the existing default model output contract for evaluation and probes.
- Keep requested checkpoint retention and rolling saves intact. Measure their overhead separately; do not optimize them away in the training comparison.

### 2. Consolidate synchronization and route preparation

Current synchronization points include the selected route's `int(masks.sum(-1).max())`, dynamic `nonzero()` for unique reward rows, and a second maximum readback for reward lengths. Deduplication currently happens after the selected downstream forward, placing a host dependency between the two branches.

- Compute exact equality, first representatives, multiplicities, emission counts, and selected/reward capacities together immediately after sampling. Use fixed-capacity device buffers and validity masks so compaction does not require a host-visible dynamic `nonzero()` result.
- Target **one small metadata transfer and one host wait per batch** to choose existing coarse/row buckets. Reuse that metadata in both branches; no second count readback. Enqueue independent fine-feature/pooling preparation before waiting where stream dependencies allow useful overlap.
- Keep route indices, inverse maps, masks, and counts on GPU. Dummy rows must be excluded from rewards, advantages, and loss normalization. Check capacity before using a buffer; never truncate emissions or routes on overflow. Use the ordinary path for unsupported shapes.
- Audit identity gathers on the selected route: its rows are already `arange(B)`, so copying all fine states, tokens, pooling values/logits, and prefixes may be avoidable. Remove only copies with verified ownership and gradient behavior.
- Evaluate reusable pinned input buffers with asynchronous transfer and explicit buffer-reuse events. Preserve exact window order and token values. Start with two buffers and one producer; add this only if the measured input cost justifies it.
- Treat zero host waits as a later experiment. Fixed capacity for every possible route/length can waste more compute and memory than one deliberate metadata wait. Compare end-to-end cost rather than optimizing synchronization count alone.

### 3. Re-audit the full G8 routing objective

Deduplicated prediction costs are expanded back to G8 before discounted advantages, count statistics, sign-mass modulation, and policy-gradient reduction. This preserves the objective but leaves potentially redundant work.

- Use the corrected full-group implementation as the numerical reference. Subtract route zero before centering costs across G: this is algebraically the same leave-one-out baseline and makes identical rewards exactly zero. The previous direct group mean introduced spurious floating-point advantages; reproducing that residual is not a correctness requirement. Document which tensors are shared across routes and which depend on sampled actions. In particular, shared fine-gate probabilities permit shared Bernoulli-variance calculations, while discounted emission counts remain route-dependent.
- First evaluate an all-identical-group shortcut using the dedup metadata already obtained. Continue sampling G8 every batch so exploration can resume as parameters change. Skip only routing work proven redundant; keep one-route NTP and independently enabled penalties.
- Preserve connected zero gradients through gate parameters and the fine encoder. `grad=None` is not interchangeable with zero under AdamW momentum and weight decay. Test nonzero optimizer state followed by identical groups and then renewed diversity.
- Check numerical residuals explicitly: mathematically zero advantages can become nonzero after floating-point means, and sign-based efficiency weights can amplify their consequences. Fix the centering in both reference and optimized execution, without an approximate-zero threshold. Verify the shortcut against that corrected reference, including nonzero optimizer moments followed by renewed diversity.
- Then derive multiplicity-weighted routing over representatives: leave-one-out statistics still use denominator G−1 and exclude one original sample, sign-mass sums include multiplicities, and the final policy loss retains the original B×G normalization. Never replace G with the number of unique masks.
- Compare dense G8 replay with representative routing, including compaction and restoration costs. Only adopt the latter if it wins across realistic duplication patterns. Optimizing shared statistics without changing reduction order is preferable when representative reductions introduce significant numerical differences.

### 4. Extend replay cautiously

There are two distinct historical hazards. Varying coarse shapes exhausted compile specialization limits. Separately, evicting `make_graphed_callables` graphs was associated with illegal memory accesses after 500–32,000 updates: reference cycles delayed graph destruction until garbage collection, potentially freeing pools still referenced by queued work. Disabling GC prolonged execution but leaked pools until OOM. Preserve the safeguards recorded in `OPTIMIZATIONS.md`.

- Start with deterministic fixed-shape work outside current replay: shared pooling preparation and the selected route's packing/pooling/fusion/readout at an admitted coarse bucket. Leave random sampling outside capture initially so capture warmup cannot alter the training random stream.
- Expand capture boundaries incrementally. When capturing a combined downstream region, replace its inner stage replay with ordinary module calls during capture; do not nest existing graphed autograd callables. Verify shared prepared features still carry selected-route gradients and are detached only for rewards.
- Use bounded bucket keys and stable input/output storage. Warm compilation, attention block masks, and kernels before capture. Retain all referenced masks and resources. Buffers used by backward must remain valid until backward finishes; one graph replay must not overwrite another live forward's saved state.
- **Keep training forward/backward graph caches non-evicting.** Once full, use the ordinary compiled fallback. Do not clear compiler caches, destroy captured callables, or rely on disabling GC to make training safe. Test transitions between admitted shapes, uncached shapes, and previously admitted shapes.
- Forward-only reward eviction remains a separate policy: outputs must have independent copies before eviction, and outstanding work must complete before releasing pools. Do not remove its synchronization merely to improve the synchronization count. Evaluate a frozen admission cache as a control if maintenance becomes costly.
- Budget the combined retained memory of every graph region, shared buffers, optimizer state, and fallback workspaces. A reward-pool limit alone is insufficient. Report measured total reserved memory and explicit OOMs; reject unsafe capture expansion instead of reducing the requested batch.
- Leave whole-step/optimizer capture outside the first implementation. It introduces additional LR, optimizer-state, RNG, and dynamic-control requirements and should follow only if residual dispatch cost warrants a separate proposal.

## Verification and adoption gates

1. **Correctness:** compare losses, original G8 costs, gate/fine/downstream gradients, AdamW parameters, moments, and step counters over multiple nonzero-LR updates. Cover unequal multiplicities, all unique, all identical, mixed windows, all-off/all-emit, incomplete suffixes, short final windows, and optional post-fusion blocks. Verify evaluation and diagnostics still use their expected paths.
2. **Precision:** retain existing fp32 gradient/optimizer checks and matched-state bf16 comparisons, with an identical-implementation numerical control. Record any changed operation order. Do not claim bitwise or long-run training equivalence, and do not relax tolerances merely to make an optimization pass.
3. **Logging/input:** verify exact token equality and order, scalar values, histogram totals and multiplicities, disabled-detail behavior, and retained checkpoint scheduling. Logging changes must not change RNG consumption or optimizer updates.
4. **Memory and lifetime:** run full forward/backward/AdamW steps at the exact PG19 configuration, warming all admitted graph resources before near-full and 100% emission. Exercise fallback and return-to-cache paths. Retain bounded non-evicting training graphs and their resources with normal GC enabled. A long changing-shape soak is appropriate when modifying eviction, ownership or concurrent-forward behavior; it is not a blanket adoption gate for fixed-shape or already non-evicting replay. Check memory and stale-output/gradient behavior at the changed boundaries.
5. **Performance:** measure each stage of this plan independently, then the accepted combination. Require a repeatable end-to-end improvement larger than observed timing variability; report regressions and memory costs. The follow-up request also sets the 95% utilization target above; measure it continuously over each actual 500-step window, without profiler overhead or GPU work from another experiment. Include a short isolated real-data training pilot after synthetic validation, without automatically launching another full corpus run.
6. **Rollout:** keep synchronization/routing/replay alternatives opt-in until validated. Record controls, measured gains, failures, numerical differences, and retained defaults in `OPTIMIZATIONS.md`; update `METHOD.md` if objective semantics change. Keep datasets, traces, benchmarks, and run artifacts outside Git.

## Implementation status

Implemented opt-in input/logging, consolidated routing metadata, shared variance, exact zero-advantage centering, fused reward restoration and broader non-evicting replay. Correctness, full-size gradient/AdamW checks, requested500-step measurements and full-emission preflights are complete; results and precision controls are in `OPTIMIZATIONS.md`. Extra sweeps were stopped and no long soak was run. Training replay follows the retained-graph lifetime solution; further ownership/eviction changes warrant new lifetime validation. Existing presets remain unchanged.
