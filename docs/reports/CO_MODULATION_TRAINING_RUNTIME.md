# Co-modulation training runtime

The extra runtime came primarily from replay-cache turnover and reclamation,
not the co-modulation equation. The current-runtime learned-checkpoint check
reproduced the problem and reduced mean step time by **31.8% (1.47× faster)**.
No full training was launched.

## Findings and fixes

1. **Complete-step extrapolation multiplied fixed work.** The first native
   calibration needed 4.75 GiB incrementally. Moving reward demand from 16 rows
   and 5,120 coarse slots to 32 rows and 8,192 slots scaled the *entire* step by
   3.2, reserving 15.19 GiB. Encoder and selected-route work do not double when
   reward rows double. This forced shared-pressure eviction below local cache
   limits, followed by recapture. All 15 measured baseline evictions were shared
   pressure, not count or reward-byte-budget replacements.

   The forecast now anchors the complete native peak and adds growth estimated
   for each changed region's measured suffix, including backward. The same demand
   now reserves 7.94 GiB. Exact measurements, conservative neighboring evidence,
   error margins, staging reservations and physical reclamation remain. Growth
   of several suffixes can overlap, so the estimate remains conservative.

2. **Every retired victim caused another full Python-heap collection.** Baseline
   `CudaMemory.collect` spans consumed 15.90 seconds over 600 steps, versus only
   1.68 seconds inside selected/reward capture timers. These collection spans
   include both Python GC and allocator cache release; they were not separately
   timed. Post-release cleanup now tries young-generation collection and allocator
   release first. It escalates to full GC if a retired owner or an exclusive
   private pool remains. Initial quiescence, owner/dependency protection and
   post-release physical accounting are preserved.

3. **Exact demand incorrectly outranked actual replay use.** A larger graph can
   serve every request without its exact capacity appearing in demand history.
   Both local retirement and shared-pressure ranking now put actual service
   recency first; exact demand breaks ties. CPU controls reproduce the bug.
   An LRU-only diagnostic retained the same capture/eviction sequence here, so
   this fix alone does **not** explain the measured reduction.

These are shared runtime issues that can affect every hierarchy fusion. The
co-modulation policy exposed changing deduplicated reward-row demand more often.
Fusion mathematics, objectives, sampling, B/T/G, precision and the ceiling are
unchanged. Historical runtime comparisons include this infrastructure overhead.

## Matched learned-policy measurement

PyTorch 2.15.0+cu132, RTX 5090; completed co-modulation checkpoint from
`comparison128-queue-20261203-093500/04-co-modulation`. Configuration: 128D
`[1,2]+[1]`, B16/T16,384/G3, global coarse attention, Flex pooling, emission penalty
0.1 and ceiling 0.5. Each process used fresh execution caches/AdamW state, 320
warmup steps, then the same 600 real PG19 training batches at LR zero. Full
forward/backward/AdamW ran; input loading is included, logging/checkpoints and
validation excluded. Scoped host timers introduced no synchronization or snapshots.

| Metric, measured steps | Before | Fixed |
| --- | ---: | ---: |
| Mean step | 85.34 ms | **58.17 ms** |
| Median step | 34.22 ms | 34.15 ms |
| P95 step | 66.82 ms | 56.49 ms |
| Sampled GPU utilization | 42.1% | 61.0% |
| Peak allocated | 6.95 GiB | 6.96 GiB |
| Peak reserved | 20.77 GiB | 27.71 GiB |
| Selected / reward captures | 6 / 9 | 3 / 6 |
| Selected / reward evictions | 7 / 8 | 3 / 5 |
| Selected / reward replay coverage, including first capture | 92.3% / 80.8% | 94.8% / 93.7% |
| Full collection calls | 28 | 9 |
| Full + young collection time | 15.90 s | 5.08 s |
| Capture admission time, inclusive | 18.15 s | 7.47 s |
| Capture execution timers | 1.68 s | 1.02 s |
| Reward actual / padded token volume | 59.15% | 60.44% |

Admission, collection and capture spans overlap; do not sum inclusive spans.
More retained useful graphs intentionally consume more reserved VRAM. Allocated
and reserved are different views, not additive. No hardware-fraction limit or
lifetime capture cap was introduced. Repeated-demand admission, cooldown and
adaptive retirement remain available.

## Correctness and limits

- **37 focused CPU checks passed in 5.90 seconds**: demand/compatible service,
  live-owner and dependency protection, complete-step backward headroom,
  regional growth, old cyclic-owner collection escalation, physical release,
  borrowing, and profiling contracts.
- Both GPU runs completed full steps without OOM; fixed parameters stayed
  unchanged at LR zero. Sampling RNG state and every requested capacity matched
  across all 920 steps. Mean unique routes matched at 1.9153/window.
- Largest byte-NLL difference was 0.000104 nats; mean absolute difference was
  0.000023 nats. Different served padding/native paths can change BF16 rounding.
  This is not a bitwise gradient or optimizer-trajectory equivalence claim.
- The mean includes actual capture, fallback and newly encountered shape costs
  after warmup. There are still long transition tails: this did not achieve
  continuously high GPU utilization. No full-epoch speedup is claimed from a
  frozen final-checkpoint diagnostic, and the historical learning trajectory was
  not reconstructed. Forecasts remain empirical rather than guaranteed OOM bounds.

## Evidence and reuse

Raw reports, transition records and scoped timing summaries are under ignored
[`runs/profiling/comod-learned-20261203`](../../runs/profiling/comod-learned-20261203/).
`before` is the original policy/headroom/collection; `after` is the negative
LRU-only diagnostic; `final` includes all fixes. The 8.6 ms difference between
`before` and LRU-only, despite identical cache decisions, is not credited to LRU;
startup/compiler-context and timing variation were not independently isolated.

The maintained profiler now accepts `--checkpoint RUN/weights.pt` with the
matching `--config`, so future timing can use a learned policy instead of random
initialization. One-off instrumentation was removed from `tmp/`; no alternative
runtime backend or permanent diagnostic hooks were added.
