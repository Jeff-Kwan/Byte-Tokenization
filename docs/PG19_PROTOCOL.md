# PG19 training protocol

Exact architecture/objective settings belong in each saved configuration and frozen
source manifest. Configurations under `configs/` are named presets, not universal
defaults. Earlier32/64/32 and two-epoch results are historical.

| Setting | Current one-epoch protocol |
|---|---|
| Context / batch |16,384 bytes /16 windows; no microbatching |
| Duration |1 epoch,42,792 complete optimizer batches after all-NUL filtering |
| Optimizer |AdamW; decay0.1 on weights, zero on biases/norm parameters |
| LR |Cosine1e-3 to1e-4; no warmup |
| Data |Training split, shuffled full within-book windows; exclude all-NUL windows; drop incomplete windows/batches |
| Evaluation |Full validation, retaining short book-tail windows; gate threshold p>=0.5 |
| Seed |5678 |
| Logging |Every200 steps plus first/final |
| Checkpoints |Overwrite weights.pt every1,000 steps plus first/final; retained snapshots only when requested |

Current width experiments use four layers: SWA512 first/last and two causal global
Flash/RoPE middle layers, with four heads. Widths128,256 and128→256→128 are supported.
The hierarchy is `[1,2]+[1]`, mean-query Flex pooling and FiLM in these experiments.
Independent G3 supplies one stochastic byte-NTP gradient route plus no-grad reward
routes, exact per-window deduplication and predictive REINFORCE discount0.999.
Efficiency modulation and confidence penalty are off. Other modes remain selectable.

The current lambda0.1 squared penalty is
`lambda * mean_window(mean_eligible_probability_within_window ** 2)`.
The batch-global square used in earlier runs is removed; those results optimize a
different objective. New three-scale runs use independent per-scale rates and weights; see
[METHOD.md](METHOD.md). The already-running frozen128D diagnostic retains its
original all-parameter decay and optimizer groups; this code correction does not
migrate or restart it. Source bytes, including observed NUL windows,
are unchanged. The penalty correction is not a demonstrated CUDA error700 fix.

The latest diagnostic launcher starts from random initialization, retaining the
same training settings but adding requested phase synchronization and per-window
count/capacity journals. It saves optimizer/RNG with rolling checkpoints. Its
runtime is not directly comparable to asynchronous runs. Read the run's status
and evaluation artifacts for completion; a documentation snapshot is not live status.

Static baselines compile/replay complete optimizer steps; hierarchy regions use
the shared adaptive runtime. Integration, profiling and diagnostic commands are
in [execution/README.md](../execution/README.md). Warm exact-config hierarchy
optimizer steps near60% emission before requested large launches; memory failures
are advisory warnings, not permission to reduce batch/G. Datasets and results stay
out of Git. Use training for fitting and validation for model selection.

Current hierarchy presets choose a50% sampled emission compute ceiling. The
ceiling applies per window across its G trajectories; accepted batch windows
continue. Rejected windows receive only probability-squared regularization.
Choose a ceiling above the intended compression operating point; adjust with
`--emission-ceiling X` or disable with `none` at the risk of dense-outlier VRAM
exhaustion. Validation has no compute rejection. See METHOD.md for exact loss
normalization and multiscale behavior. All-NUL training exclusion counts/offsets
are stored in training_filter.json; mixed NUL/text remains in training.

The current16k tiling excludes21 all-NUL windows (344,064 bytes), leaving
684,677 candidate windows. Mixed NUL/text windows remain. Older unfiltered runs
used42,793 optimizer batches; filtered epochs use42,792 at B16.


## Lean training metrics

Normal training stays asynchronous: logs every200 steps plus first/final,
checkpoints every1,000. Logs include NLL/gate summaries, interval wall time,
compact replay counters, actual/padded coarse-token volume and cumulative ceiling
statistics. Buffered `ceiling_events.jsonl` records skipped windows only, with
step/row/source offset/book and triggering counts. Final totals go into
`training-summary.json`. Heavy tracing, full token journals and phase fences
remain opt-in debugging tools; detailed contracts are in the
[execution README](../execution/README.md).
