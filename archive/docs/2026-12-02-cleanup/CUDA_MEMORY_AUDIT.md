> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# CUDA memory and ownership audit — 2026-12-02

The 128D PG19 hierarchy with `lambda_emit=0.1` failed after the last logged
step22,200. CUDA error700 surfaced in native compiled pooling preparation, at
its RMSNorm/cast launch. **The original failure's precise cause is still
unconfirmed.** The short reproductions below found real bugs and validated their
repairs; they do not prove which bug triggered that run.

## Confirmed bugs and repairs

| Finding | Repair and affected scope |
|---|---|
| Inductor benchmark cleanup can unload a kernel also used by native execution. Keeping its Python module/fast launcher alive does not prevent explicit close. | `execution/backend_lifetime.py` gives benchmark requests private generated-module/kernel ownership, including cached inner tuner sources. Cleanup releases the request's owners, leaving native owners intact. Applies to this installed PyTorch backend; connection to the original crash remains uncertain. |
| Autotuner loser cleanup compares launcher identity, although different launchers can share one kernel owner. | Protect the winning owner and shared candidate owners; close distinct losers once. Existing static/fast launchers and autotuning remain enabled. |
| Unrelated empty tensors both have zero data/storage pointers and could falsely match a published borrowed output. | Preserve exact published-object matches; reject pointer-only empty aliases. Actual capture contracts additionally compare storage identity. |
| Differentiable replay and manual reward staging could copy a changed input over a borrowed producer's persistent output. | `BorrowedInputs` records actual capture-time storage/layout/dtype/gradient flags, including valid detached aliases and empty-storage identity. Validate before any staging write; borrowed slots are read-only. Reward contracts are removed on eviction/clear. Nested forward-only reward inputs are independently cloned and do not borrow. |
| Reward adapter retry/cooldown could reject capture after resolution abandoned compatible replay, while planning had assumed a replay hit. | Apply adapter capture vetoes before resolution. Preserve requested demand and compatible service; actual misses receive native planning. |
| Cheap dominated memory observations could erase incompatible row/length evidence and collapse a forecast from2000 to20. | Preserve incomparable evidence alongside the nearest dominated frontier. Exact/covering measurements can still replace extrapolation; this is not a permanent historical maximum. Both capture/native tables and complete-step envelopes are covered. |
| Three-scale reward admission ignored a nondefault requested hit count. | Pass the override into nested caches; validate integer counts1–32 before setup. Requested7 now takes7 requests. Default4 and the original two-scale run were unaffected. |
| Runtime residency began a new optimizer step per microbatch; short chunks could also lose runtime instrumentation. | Begin chunks within one optimizer-step lifetime, retain pins and complete-step measurements across chunks, and keep partial batches/tails instrumented. No microbatching is introduced by this repair; the failed run used none. |
| Pool-profile wrapper writes shadowed the real selected-cache eviction counter. | `CallProxy` forwards state reads and writes. Prior pooling profile eviction counts can be stale/undercounted; actual eviction decisions were not disabled by that wrapper. Timings are not themselves a count of captures/evictions. |

The backend guard is project-local, installed idempotently before compilation/
capture. It checks the audited PyTorch2.14 private APIs and requires review on a
backend upgrade. No installed-package edits, disabled fast launchers, permanent
kernel roots, reduced B/G, lifetime capture caps or hardware-fraction ceilings
are used. It changes compilation/benchmark cleanup, not warmed kernel dispatch.
See [execution/README.md](../../../execution/README.md) for generic ownership contracts.

## Evidence and limits

All full-size diagnostics used the requested **B16×16,384, D128, G3**, with the
saved model weights from step22,000. Optimizer moments were freshly initialized
and training RNG state was not restored, so these are targeted stress tests,
not an exact continuation of the failed trajectory. Region synchronization and
sanitizer runs are diagnostic execution modes, not throughput measurements.

| Control | Result |
|---|---|
| Tiny native kernel after unpatched benchmark cleanup | Reproduced CUDA error400 (`INVALID_HANDLE`); cleanup cleared the shared native module/function despite live Python references. |
| Same ownership control with the guard | Native handles stay unchanged; native launch and manual graph replay pass. Unpatched graph replay also passed, so this is not proof of graph-node failure or of the original error700. |
| Encoder/preparation, alternating native/replay,160 steps with synchronization, allocator churn and Compute Sanitizer | Passed; memcheck reported0 errors. |
| Full checkpoint-window model,128 synchronized and1024 without added region synchronization | Passed. The fixed-capacity history alone did not exercise cache replacement. |
|96 forced-capacity optimizer steps with accelerated admission/cooldown and GC | Passed; selected8 captures/5 evictions, reward9/5. Capacities6144/7168/8192/9216/1024 and revisits exercised retained multi-shape history. |
|96 mixed-route optimizer steps under memcheck | Passed,0 errors; selected9 captures/5 evictions, reward7/3. Logical reward rows crossed32→16→0→32; per-row empty and global all-off masks were included. This preceded the final manual reward alias guard. |
| CPU forecast/admission/metadata/budget controls |72 passed,3 CUDA/compile tests deselected. |
| CPU manual reward/ownership controls |30 passed,1 CUDA test deselected; includes new-storage1→7 rejection before producer or earlier staging mutation. Suites overlap; do not sum them as distinct test counts. |
| Focused GPU backend ownership, borrowed replay, actual-gradient/optimizer and microbatch regressions |16 passed in12.57s. The strict FP32 own-gradient/AdamW control is bitwise equal. The final missing-manual-contract failure branch was additionally CPU-tested before freezing the retry. |
| Diagnostic launcher hooks, checkpoint cadence and failure-handler controls |2 passed; simulated CUDA failure reporting issues no CUDA queries. |

Static checks also verified94 CPU sparse-layout cases across emission rates and
tile-boundary lengths. The active Flex mean-query pool does not use the older
handwritten channel-attention kernel. The reported generated RMSNorm indexes and
split-scan workspace bounds/reset appeared valid. No definite data-indexing or
numerical-to-pointer defect was established.

A graph-liveness diagnostic passed its small positive control, but applying it
to the full compiled Flex model forced a dense attention fallback requesting
64GiB. That full-model diagnostic is **invalid evidence about the production
model's memory capacity or original crash**, not a failed normal preflight.

Raw logs, compact reports and source audit notes are under
`runs/illegal-access-audit/` (ignored by Git). The metadata-only kernel lifetime
tracer is `experiments/trace_kernel_lifetime.py`. Temporary stress fixtures are
diagnostics, not alternate training backends.

## Operational status

**Retry outcome:** the diagnostic run failed at step9,777 after9,776 completed
updates; validation did not run. The step9,000 weights and optimizer/RNG state
survived. The preceding batch contained a16k all-NUL window and per-window
maximum emission counts16,382/16,383, forcing full-length coarse capacity.
Its host reward call took1.51s before the next step surfaced error700 at the
metadata event synchronization. This is a concrete dense-fallback trigger
candidate, not proof of the failing kernel. The stored book contains a360,448-byte
NUL run; original-source comparison is needed before attributing corruption.
No loaded static-kernel closes were observed in the trace. Details and plots:
`runs/pg19-16k/hierarchy-128d-p01-diagnostic-20261202-050357/POSTMORTEM.md`.

Following the user's instruction to defer further root-cause search, a fresh
one-epoch128D/0.1-penalty retry was launched in tmux
`pg19-hierarchy-128d-p01-diagnostics`. Its exact-config advisory60% preflight
precedes training and full validation. Run directory:
`runs/pg19-16k/hierarchy-128d-p01-diagnostic-20261202-050357/`.
`source-manifest.json` records the frozen Python source hashes and configuration;
`status.json` is the authority for current progress. This starts fresh, without
resuming the failed run's optimizer state.
The advisory preflight passed (peak reserved22.549GiB), and training completed
its first update. Initial byte NLL5.73067236 versus5.73067284 in the failed run;
sampled emission frequency is identical at0.24943415. The first rolling
optimizer/RNG diagnostic checkpoint was verified present. Step progress is in
`training.jsonl` and `diagnostic_events.json`; status records phase transitions.

`experiments/train_with_diagnostics.py` is opt-in for this retry. It preserves
normal asynchronous execution and records a bounded CPU submission-event ring,
tensor metadata, batch offsets and backend kernel load/close events. At the
normal rolling model-checkpoint cadence it additionally overwrites optimizer and
CPU/CUDA/Python/NumPy RNG state. Exception reporting writes CPU context and the
traceback without further CUDA queries. CPU event order is not GPU completion
timing. The incompatible full-model liveness mode is not attached; no extra
global synchronization, attention substitution or memory reduction is enabled.

Remaining uncertainty: the native kernel-ownership bug is reproducible and fixed,
but its exact cleanup path was not observed at the original training failure.
Passing targeted stress cannot rule out every compiler/kernel/lifetime defect or
establish that earlier activations were corrupted. Keep any future failure's
logs, active capacities and source identity rather than labeling this audit a
proven resolution of the original error700.


## Checkpoint replay and per-window penalty retry (latest)

The preceding operational-status paragraphs describe the original diagnostic
retry and its defaults; that run has ended in failure as reported above. The
following is the newer evidence and current run, superseding those launch-status
statements while preserving the original record.

`experiments/replay_training_checkpoint.py` restored the step9,000 model, AdamW
state and CPU/CUDA/Python/NumPy RNG, and replayed the recorded input offsets for
777 optimizer steps (9,001–9,777). Region fences from9,768 onward all passed,
including the dense9,776 batch, whose outlier row again emitted nearly every
position. Historical CUDA graph residency and timing are not restored, and
BF16 trajectories can drift. No first-failing region was established. Artifacts:
`runs/illegal-access-audit/replay9000-localize/`.

The saved9,776 reward-forward region passed Compute Sanitizer memcheck with
**zero errors**, through pooling, coarse attention, fusion, byte decoder and
readout. This isolated forward omits the historical cache working set and live
selected-route autograd overlap; it does not establish correctness of the original
training execution. Harness: `experiments/check_replay_region.py`; log:
`runs/illegal-access-audit/reward9776-sanitizer.log`.

At the user's request, the emission penalty now squares each window's eligible
mean probability before averaging over windows. The retired batch-global square
diluted dense-window pressure. See METHOD.md; this is a methodology correction,
**not a demonstrated fix for error700**. All8 focused penalty checks passed,
including heterogeneous-window analytical gradients and GPU result replay.
No legacy global-square alternative remains in functional code. Frozen failed-run
sources and all failure evidence remain intact.

Fresh random-initialization, one-epoch128D training with lambda0.1 is launched in
`pg19-128d-window-penalty-p01`, under
`runs/pg19-16k/hierarchy-128d-p01-window-penalty-20261202-061443/`.
All other model/data/B16/context16k/G3/optimizer settings are unchanged. Frozen
source and its manifest identify the implementation. The exact-config advisory
60% preflight precedes training and full validation; status.json is authoritative.

This launch explicitly enables `--synchronize-regions --trace-window-lengths`.
Fences run before selected forward and after selected, reward, backward and
optimizer. The backward-post interval also includes intervening result work;
sanitizer remains necessary for kernel attribution. These requested fences change
runtime. `coarse_tokens.jsonl` records every B×G count, per-window predicted mean
probability, batch maximum and requested/served capacities. Count copies precede
the existing route-metadata event, so reading them adds no early fence. The source
corpus, including NUL windows, is unchanged. Normal trainer defaults remain
asynchronous. No attention substitution, global launch blocking, batch/G reduction
or replay disabling is enabled. The original CUDA cause remains unconfirmed.

The new retry passed preflight (peak reserved22.549GiB), completed its first
200 updates, and entered selected/reward replay with the requested fences. Its
first rolling model plus optimizer/RNG checkpoint is present. First-update NLL
5.73066854 and sampled emission0.24943415 match the prior initialization within
BF16 drift; later results now optimize a different penalty reduction.
