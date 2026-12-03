# Investigate co-modulation training slowdown

Status: implemented and checked on 3 December 2026. See the
[findings, fixes and matched measurement](../reports/CO_MODULATION_TRAINING_RUNTIME.md).
The preliminary evidence below describes the historical run; the report
separates it from the current-runtime learned-checkpoint diagnostic.

## Question

Why did the 128D co-modulation hierarchy train slower than FiLM despite lower
emission and essentially equal random-init step time? Identify the execution
costs before changing the scheduler. Preserve the objective, batch size, G,
precision, sampling, deduplication and memory/lifetime safeguards.

## Preliminary findings

The completed runs used PG19, B16 × 16,384 bytes, 128D, four heads,
`[1,2]+[1]`, global coarse attention, Flex pooling, G3, emission penalty 0.1,
no confidence penalty and a 50% per-window ceiling.

| Training-log metric | FiLM | Co-modulation | Flex |
| --- | ---: | ---: | ---: |
| Training time | 32.28 min | 42.31 min | 29.56 min |
| Overall mean step | 45.26 ms | 59.33 ms | 41.45 ms |
| Mean in intervals without capture/eviction, after step 2,000 | 41.33 ms | 40.92 ms | 36.67 ms |
| Selected + reward captures | 12 | 402 | 33 |
| Selected + reward evictions | 5 | 392 | 24 |
| Selected / reward replay hit rate | 99.43% / 99.50% | 95.00% / 92.36% | 98.56% / 98.69% |
| Actual / padded coarse volume | 78.31% | 54.90% | 33.79% |

These are 200-step logging intervals, not timings of individually classified
steps. The quiet intervals differ in workload and position in training.

- **Turnover is strongly associated with slowdown.** After step 2,000,
  co-modulation intervals containing captures or evictions averaged 62.45 ms,
  versus 40.92 ms without them. Eviction count and interval mean step time had
  Pearson correlation 0.89. This supports a lifecycle-overhead hypothesis;
  it does not causally attribute every slow second.
- **Mean emission understates served capacity.** Co-modulation averaged 4,738
  padded coarse positions per selected row, versus FiLM’s 4,915. Logical reward
  rows averaged 16.86 versus 32; padding raised co-modulation to 23.57 physical
  rows. Deduplication saved work but introduced changing reward-row capacities.
- **Capture timers miss surrounding work.** Co-modulation logged 97.47 s of
  selected/reward capture time versus 58.65 s for FiLM: only 38.82 s extra, against
  a 602.02 s training-time gap. The timer starts after pre-capture residency
  accounting and stops before post-capture accounting. Retirement is outside it.
- **The frozen runtime had expensive replacement paths.** Completed-step count
  retirement ran separately per cache, with synchronization, GC/cache clearing
  and full memory snapshots. Reward-budget eviction could synchronize per victim.
  This is a demonstrated code path, not a measured breakdown of the 602 s gap.
- **Victim ranking can discard useful compatible graphs.** `BucketDemand` ranks
  absence from recent exact requests ahead of actual replay recency. A tiny CPU
  reproduction showed a larger graph replayed on every request being ranked
  for eviction before an unused smaller graph with recent exact demand. This
  behavior exists in both the frozen and audited current scheduler. Its actual
  contribution to this run remains unmeasured.
- **Shape diversity can fragment coverage.** Selected keys distinguish row
  shapes, identity-row mode, coarse capacity and borrowed bindings. Reward keys
  distinguish row and coarse capacities. Deduplication and ceiling filtering can
  vary those requests. Co-modulation skipped 450 windows in 444 batches, versus
  none for FiLM. Compact logs do not identify which key dimensions caused each
  replacement or whether pressure, local count or local byte budget initiated it.
- **Repeated late compilation is not the leading evidence.** Surviving Inductor
  Python-cache artifacts show no new wrappers from about 11:15 UTC until final
  validation near 11:50 UTC during co-modulation’s continued slowdown. File times
  are incomplete compiler telemetry and cannot exclude all compilation activity.

The random-init profile held weights fixed at LR 0, with p≈0.25, three unique
routes per window and zero measured captures/evictions. Its means were 40.50 ms
FiLM, 40.43 ms co-modulation and 46.66 ms Flex. It therefore measured stable replay,
not the learned routing/caching regime responsible for the training comparison.

**Version caveat:** training used frozen source commit `599e19e`; the profile used
`1b54dbb` plus working-tree simplifications. Current code already consolidates
completed-step retirement and uses native pool accounting. Do not treat historical
costs as measurements of today’s implementation or restore old code as a fix.

## Investigation priorities

### 1. Measure the complete lifecycle cost

Use the existing shared profiler and runtime boundaries. Add temporary, scoped
instrumentation rather than a new profiling framework or benchmark script.

- Time existing admission/planning, snapshot/accounting, synchronization,
  GC/cache clearing, release, warmup/capture and native-fallback paths separately.
  Use host clocks around existing calls; introduce no synchronization or snapshots
  solely to collect these timings. Distinguish inclusive spans to avoid double
  counting. A synchronization wait is not purely CPU computation.
- Record compact metadata on transitions only: requested/served row and token
  capacities, semantic variant, compatible hit, replacement reason, selected
  victim’s last access and producer/dependency closure. Avoid full tensor/key dumps.
- Separate local count, local byte budget and shared-pressure retirement. Count
  requested captures, denied admissions and native fallbacks by reason.
- Preserve the lightweight normal trainer. Instrumentation belongs to the
  profiling invocation and must leave ordinary training untouched.

Deliverable: where elapsed time goes, including costs outside `capture_ms`, and
which requests/victims produce avoidable turnover.

### 2. Exercise learned demand, not another random-init sweep

Start with the existing co-modulation final checkpoint and real training windows.
Keep B16/T16K/G3 and all algorithm settings. Use LR 0 with AdamW work enabled,
freeze weights, and match input order and sampling RNG between comparisons.
Use one short representative warmed measurement plus a small trace; extend only
if it fails to exercise the relevant transitions.

- Report requested versus served capacities, reward-row variation, padding,
  compatible hits, captures/evictions, fallback work and lifecycle time.
- Include dense/sparse demand transitions actually observed in that segment.
  Do not substitute constant p, fixed route counts or synthetic exact ramps.
- Rebuild execution state identically for each comparison. Final weights with a
  fresh optimizer/cache do not reconstruct historical training state; label this
  as a current-runtime learned-policy diagnostic, not exact replay of the old run.
- If final-checkpoint demand does not reproduce turnover, use available logged
  shape evidence to narrow the missing regime before requesting additional runs.
  Do not claim a negative result explains the historical slowdown.

### 3. Change only the demonstrated source of waste

Use measurements to choose the smallest change:

1. If compatible graphs are frequent victims, make actual service recency protect
   them appropriately; retain repeated-demand admission and safe retirement.
2. If exact shape proposals repeatedly replace coverage without useful padding
   savings, reassess that admission/replacement decision. Do not add a scoring
   framework unless a simpler policy is demonstrably insufficient.
3. If row/semantic variants fragment coverage, inspect which distinctions are
   necessary. Broaden compatible service only where staging and loss semantics
   remain correct; do not remove ownership or gradient-participation keys blindly.
4. If lifecycle accounting dominates despite current consolidation, remove
   duplicated work at existing safe boundaries. Keep physical release verification
   and complete-step headroom; do not disable safeguards or permanently cap capture.

Do not assume all historical fixes remain necessary or that the recent cleanup
has already eliminated the slowdown.

## Focused validation and completion

Correctness precedes timing. Use small CPU controls for the changed policy and,
only if replay/staging changes, the existing focused compiled/replay workflow.
Check compatible serving, live-owner/dependency protection, repeated admission,
returning shapes and gradient/optimizer participation where affected. No new
compile matrix, full-epoch rerun or redundant fusion sweep is needed.

At the end, compare unchanged versus modified current runtime on the same short
learned-policy segment. Report mean/median/P95 step time, allocated/reserved VRAM,
replay/fallback coverage, useful/padded work and lifecycle time. Preserve numerical
behavior and quantify any padding-versus-capture tradeoff. Report remaining
uncertainty explicitly; correlation or the absence of a reproduced stall is not
proof of a complete fix.

## Evidence

- [Completed run comparison](../reports/PG19_128D_FUSION_COMPARISON.md).
- [Frozen queue, configs and source](../../runs/pg19-16k/comparison128-queue-20261203-093500/manifest.json).
- [FiLM training log](../../runs/pg19-16k/comparison128-queue-20261203-093500/03-film/training.jsonl).
- [Co-modulation training log](../../runs/pg19-16k/comparison128-queue-20261203-093500/04-co-modulation/training.jsonl).
- [Flex training log](../../runs/pg19-16k/comparison128-queue-20261203-093500/05-flex/training.jsonl).
- [Random-init profile and limitations](../../runs/profiling/fusion128-20261203/report.md).
- [Current scheduler](../../cuda_runtime/replay_policy.py),
  [residency manager](../../cuda_runtime/residency.py) and
  [runtime contracts](../../cuda_runtime/README.md).

Generated profiling artifacts stay under ignored `runs/`; only the plan belongs
in Git. Writing this plan does not launch its investigation or training.
