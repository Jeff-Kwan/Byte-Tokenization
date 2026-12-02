> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# PG19 linear-gate mean-probability runs

Launched on 2026-11-30 in tmux session `pg19-linear-meanp001`.

Run order:

1. `[2,4]`: `bash experiments/train-pg19-linear-meanp001-2-4.sh`
2. `[1,4]+[1]`: `bash experiments/train-pg19-linear-meanp001-1-4-post1.sh`

The second layout has one fine encoder block, four coarse blocks, FiLM fusion,
and one fine decoder block. Both use mean+channel-attention pooling and a
vanilla linear gate with ordinary sigmoid probabilities.

The objective is byte NTP + predictive REINFORCE + `0.01 * mean(p)`.
Efficiency modulation and count penalties are disabled. Independent G5 sampling
uses one differentiable NTP route and four no-grad reward routes, with exact
route deduplication. No correlated sampling, asinh transform, special projection
decay, or gradient clipping is enabled.

Both retain the original full-run controls: two PG19 epochs (83,818 updates),
batch 8, length 32,768, width 64, head dimension 32, SWA window 128, MLP ratio 4,
seed 5678, initial emission probability 0.25, reward discount 0.999,
AdamW decay 0.01, gate LR multiplier 1, and cosine LR starting at 0.001.
Full validation follows training. The rolling checkpoint is replaced every 250
steps; diagnostic checkpoint retention is disabled.

Execution uses native compiled regions, selected-route/reward/routing replay,
retained reward-cache policy, pinned input, and the existing replay memory limits.
Use `DRY_RUN=1` on either launcher to inspect the command.
`bash experiments/train-pg19-linear-meanp001-queue.sh` runs both in the order
above, records failures, and continues to the next run. The queue is running in tmux session `pg19-linear-meanp001`.

## Preparation checks

Both launchers pass shell syntax and actual CLI parsing checks, including
assertions for objective, gate, sampling, duration, and checkpoint settings.
The existing `[2,4]` architecture has prior full-emission checks and a completed
1,000-step pilot of this objective; those checks were not repeated.

The new `[1,4]+[1]` configuration passed 400 full forward/backward/AdamW steps:
320 steps at 15% forced emission followed by 16 each at 25%, 50%, 75%, 99.9%,
and 100%, with replay buffers retained across phases. Exact batch 8 / length
32,768 / G5 was preserved. This is a capacity check using forced masks,
not a learning experiment or a training-speed benchmark.

Across phases, peak allocated memory was 8.94 GiB and peak reserved memory was 26.09 GiB on the 31.36 GiB RTX 5090. No OOM occurred. At 100% emission, deduplication correctly reduces five identical routes to one.

Raw preflight results and configuration snapshots are kept outside Git under
`runs/pg19-linear-meanp001-preparation/`. These preflight weights are not used to
initialize training; both launchers start from the specified random seed.

## Squared-penalty follow-up

The same two layouts are queued in the same order using `0.1 * mean(p)**2`, with all other training controls preserved. Launchers are `experiments/train-pg19-linear-meanp2-lambda01-{2-4,1-4-post1}.sh`; the queue is `experiments/train-pg19-linear-meanp2-lambda01-queue.sh`. Outputs use `meanp2-lambda01` in place of `meanp001`. The masked objective and gate gradient passed a direct analytical comparison. Existing full-emission capacity checks apply: architecture, batch, group, and replay settings are unchanged.

## Confidence-penalty follow-up

The two full runs are repeated with `0.1 * mean(p)**2 + mean(relu(abs(v)-4)**2)`, confidence coefficient 1, retaining all previous controls. Both models start from the original random seed, rather than continuing prior weights. Queue/session: `pg19-linear-meanp2-lambda01-conf4`; launcher queue: `experiments/train-pg19-linear-meanp2-lambda01-conf4-queue.sh`. The confidence term is averaged over eligible positions, not summed, and is not a hard confidence cap. Tests cover the masked analytical loss/gradient and eager versus CUDA result-replay gradients. Existing full-emission memory checks apply to these unchanged architectures and execution shapes.
