# PG19 short protocol

Requested on 2026-11-30 for the new mixed-width baseline and subsequent objective
experiments. Historical two-epoch launchers keep their original settings.

| Setting | Value |
|---|---|
| Training duration | 1 epoch |
| Byte context | 16,384 |
| Batch | 16, no microbatching |
| Bytes per optimizer step | 262,144 |
| Optimizer | AdamW, weight decay 0.1 on all parameters |
| Learning rate | Cosine from 0.001 at step 1 to 0.0001 at the final step |
| LR warm-up | None |
| Data | PG19 training split; shuffled full within-book windows |
| Incomplete training windows/batches | Dropped, as in the prior PG19 protocol |
| Evaluation | Full validation; deterministic p>=0.5 emission when gates exist |
| Checkpoints | Replace weights.pt every 1,000 steps; no diagnostic snapshots |
| Seed | 5678 |

The current baseline has widths 32/64/64/32, two heads and window 512 in all four
SWA blocks, with normalized bias-free channel projections and final RMSNorm32.
It has 143,872 parameters. The current corpus tiling yields 684,698 full windows;
42,793 complete batches use 684,688 windows. This is slightly more corpus
coverage than the older 32k-context tiling because fewer bytes are lost at book
tails. Validation keeps the short final windows of every book.

Launch: `bash experiments/train-pg19-mixed-width-1epoch.sh`.
Output: `runs/pg19-16k/baseline-32-64-64-32-w512-1epoch/`.

Training compiles the complete fixed-shape baseline and byte CE using
`--compile-whole-baseline` (fullgraph=True, dynamic=False). This includes all
RMSNorm and channel projections. Native per-region compilation and manual
backbone replay are disabled; complete-step CUDA replay includes backward and AdamW. Validation uses the underlying model without the
static whole-model wrapper; it can score different book-tail lengths. Input
staging uses pinned buffers. Compilation setup is included in initial elapsed
time; estimate steady training speed from later logged intervals.

`--min-lr` defaults to 0 and `--weight-decay` defaults to 0.01, preserving historical
callers; this launcher sets both explicitly.

The hierarchy uses `[1,2]+[1]`, widths32/64/32, attention-only channel pooling,
a vanilla linear gate initialized to p=0.25, stochastic single-route byte NTP,
independent G5 predictive REINFORCE with discount0.999, and0.5*mean(p)^2.
Confidence penalty and efficiency modulation are disabled by default. Concat,
FiLM and two-head four-slot FlexAttention fusion variants are implemented.
Full one-epoch concat and FiLM runs and shorter pilots have completed;
measurements remain under ignored `runs/pg19-16k/`.

`experiments/run-pg19-pilots-2k.sh` uses2,000 updates at constant LR1e-3,
otherwise retaining the same batch, context, optimizer and seed. Its optional
last200-update metric reports actual selected-route NTP, separately from
full-group reward NLL. See [METHOD.md](METHOD.md) for details.


Logging is every 200 steps plus first/final; rolling checkpoints are every 1,000
steps plus first/final. Full-step CUDA replay is enabled in the launcher.
