# Remaining co-modulation replay turnover

The small coarse-shape set is real. Remaining turnover is a memory-reservation
and admission feedback loop, reproduced with the stopped run's checkpoint.
There was no full training restart or production-code change in this diagnosis.

## Evidence from the stopped run

Run `comod-confidence-p01-no-dedup-20261203-154713`, source commit `e5e7010`:
128D co-modulation, confidence penalty0.1, G3, B16/T16384, dedup off, padded ceiling
rejection. Last logged step15,400:

| Region | Captures | Evictions |
| --- | ---: | ---: |
| Selected predictor | 103 | 100 |
| Reward predictor | 75 | 71 |
| Joint loss | 1 | 0 |
| Shared encoder / layout | 1 each | 0 |

Reward logical/physical rows both equal32 per step. The previous activity-mask
signature fix worked. Compact historical logs omit individual capacities and
retirement causes, so exact victim attribution below comes from a new diagnostic,
not reconstruction of every historical eviction.

## Instrumented checkpoint diagnostic

Loaded the stopped checkpoint (last overwrite near step15,000), same configuration
and real training windows, fresh caches/AdamW state, LR0. Ran200 warmup plus400
measured full steps. Weights stayed unchanged. Scoped wrappers recorded capture
capacities, prior compatible service, pool reservation, victims and their last
access. They added no GPU synchronization or allocator snapshots.

Only four predictor capacities were captured:4096,5120,6144,7168. Selected rows
were16, reward rows32. Selected semantic signatures stayed identical. All six
recorded evictions were `ensure(path='capture')` shared-headroom reclamation;
none were local count replacements or reward-byte-budget trims. Joint loss had
one capture, no replacement.

| Diagnostic step | Capture being admitted | Graph evicted | Victim last used | Existing compatible service for capture |
| --- | --- | --- | ---: | --- |
| 249 | Reward7168 | Selected6144 | 244 | None |
| 328 | Selected6144 | Selected4096 | 321 | Selected7168 |
| 392 | Selected4096 | Selected7168 | 363 | Selected5120 |
| 457 | Selected7168 | Selected6144 | 425 | None |
| 524 | Selected6144 | Reward6144 | 504 | Selected7168 |
| 524 | Reward6144 | Selected7168 | 518 | Reward7168 |

These are actual captures with local slots available. The previously fixed
premature reclamation for a deferred, full-local-cache proposal is not the path
causing these events.

## Why four shapes can still churn

Each variant retains the complete downstream predictor, including full byte-length
fusion/decoder workspaces. Four shapes require four selected training graphs and
four reward graphs, each with independent private pools.

Measured selected pools:4096=2.74GiB,5120=3.02GiB,6144=3.21GiB,7168=3.39GiB.
The four reward pools total8.56GiB. Together these eight graphs reserve about
**20.92GiB**; fixed encoder/preparation/layout/result pools add about2.36GiB.
The manager's projected complete-native fallback requirement is **8.23GiB**,
up from the initial measured5.30GiB anchor. Those terms alone exceed31.36GiB,
before ordinary static buffers and CUDA context overhead.

At step249, reward7168 admission requested **11.65GiB** available headroom:
projected candidate residency3.43GiB plus the8.23GiB native envelope (less a small
ordinary-live adjustment). Available memory was9.18GiB. Evicting selected6144
freed its3.21GiB pool, raising availability to12.40GiB. Subsequent admissions
requested roughly10.46–11.61GiB and evicted other recently useful graphs.

This explains the policy's pressure decision; it does **not** prove the hardware
cannot hold a better planned working set. The native envelope and unmeasured
candidate extrapolation remain empirical conservative forecasts. Cached replay
workspaces and future native execution need better lifetime/context consideration
before treating their sum as unavoidable simultaneous demand.

## Admission sustains the loop

Four requests in32 calls, with64-call capture cooldown, qualify an absent smaller
bucket even when a larger graph already serves it. Admission protects that serving
graph during memory reclamation, so other coverage becomes the victim. LRU then
correctly chooses an older graph among the eligible entries, but the decision to
create another graph has already committed the system to losing coverage.

Consequently, sensible coarse-length variability is feeding **padding-optimization
captures that displace useful coverage**, followed by genuine coverage misses and
recapture. LRU and a small key space cannot prevent this cycle by themselves.

Next work should distinguish coverage-expanding capture from padding refinement,
avoid trading useful coverage for small padding savings under pressure, and audit
the simultaneous native-headroom requirement. Sharing or separating fixed
byte-resolution workspaces could also reduce per-variant residency, but was not
implemented or validated here. Do not remove memory safety or claim all eight
graphs fit without checking their real execution lifetimes.

## Controls and artifacts

Corrected diagnostic:65.80ms mean,40.40ms median; these are instrumented diagnostic
figures, not a before/after speedup comparison. Raw report/events are under
`runs/profiling/stopped-comod-churn-20261203-corrected/` (ignored by Git).

An earlier temporary wrapper retained its local victim-entry variable while the
real release ran, delaying physical reclamation and distorting victim counts.
That trace under `runs/profiling/stopped-comod-churn-20261203/` is invalid for
reclamation analysis. It was corrected by dropping the reference before invoking
release; all attribution in this report uses only the corrected trace. The
instrumentation error did not affect production training.


## Cheap-veto placement correction

After discarding the128-call work/coverage policy, the retained simple rule is:
keep the64-call capture cooldown; veto optional eviction of a strictly larger
victim requested within its region's last64 calls, without resetting admission.
The first implementation rejected too late: repeated attempts still performed
memory forecasting and allocator inventory before reaching the veto.

Scoped profiling on the same co-mod checkpoint/data (200 warmup/400 measured
steps) confirmed this. The fix remembers the veto at the early admission gate,
rechecking only the victim's presence/capacity/request clock. It also checks
full-local-cache victims before memory approval. No objective or model changes.

| Metric | Late veto | Early veto |
| --- | ---: | ---: |
| Mean step | 73.45ms | 51.29ms |
| Median | 42.56ms | 40.45ms |
| P95 | 159.43ms | 59.22ms |
| Sampled GPU utilization | 62.7% | 82.3% |
| Captures / evictions | 3 /2 | 3 /2 |
| Memory approval calls | 78 | 4 |
| Allocator inventory refreshes | 168 | 20 |
| Inventory time, inclusive | 8.03s | 0.85s |
| Admission time, inclusive | 11.74s | 2.83s |

Selected/reward replay counts stayed382/383 out of400. Peak allocated/reserved
memory stayed7.02/27.21GiB. Parameters stayed fixed at LR0. Thirty focused CPU
checks passed before the after measurement, including that known vetoes cause
no memory approval, that request expiry/removal unblocks them, and that admission
counts stay intact. Timing spans overlap. This short serial comparison establishes
a large reduction in admission overhead, not a full-epoch runtime guarantee.

Artifacts: `runs/profiling/veto-overhead-20261204-before/` and `...-after/`,
including host spans and transition records. No full training was restarted.
