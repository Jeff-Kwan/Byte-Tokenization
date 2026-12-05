# Historical PG19 G2 queue

This queue completed training and validation on 2026-12-05. Its frozen source
and configs preserve the execution settings used then; do not relaunch the
existing manifest/output directories.
Use existing PG19 one-epoch settings: B16/T16384, seed 5678, LR 1e-3 cosine
to 1e-4, AdamW decay 0.1, checkpoint every 1,000 steps, logs every 200 plus
first/final. Hierarchies use G2, all sampled routes execute, native-variable execution,
per-window mean-p-squared penalty 0.1, a 50% emission ceiling and mean-query
Flex pooling. Confidence penalty is zero except the first run (0.1, K=4).
Fresh initialization for each run; full deterministic threshold-0.5 validation.

| Order | Widths | Model | Attention blocks |
| --- | --- | --- | --- |
| 1 | 256 | Bilinear [1,2]+[1], confidence penalty 0.1 | SWA / 2 global RoPE / SWA |
| 2 | 128-256-128 | FiLM [1,2]+[1] | SWA / 2 global RoPE / SWA |
| 3 | 128-256-128 | Bilinear [1,2]+[1] | SWA / 2 global RoPE / SWA |
| 4 | 128-256-128 | Flex [1,2]+[1] | SWA / 2 global RoPE / SWA |
| 5 | 128-256-128 | Baseline [4] | SWA / 2 global RoPE / SWA |
| 6 | 128 | Baseline [2], fine-only ablation | 2 SWA |
| 7 | 256 | Baseline [8] | 2 SWA / 4 global RoPE / 2 SWA |
| 8 | 256 | Bilinear [2,4]+[2] | 2 SWA / 4 global RoPE / 2 SWA |

All attention uses four heads; SWA window 512. Channel changes occur inside
pooling/fusion for hierarchy models, and normalized projections for baseline [4].
Baselines use G1 and no routing penalties.

## Historical artifacts

Prepared manifest: [`manifest.json`](../../runs/pg19-16k/prepared-g2-native-20261204-173453/manifest.json).
Source and configs are frozen there from the code used for that run. All five
hierarchy entries use `native_variable_regions: true`, 128-token alignment and
`replay_costs: null`. Encoder/gate, shared pooling preparation, policy layout and
joint loss retain static replay. Pooling/coarse/fusion/decoder/head and rewards
use compiled native execution: selected NTP first, then packed no-grad rewards.
No allocation scheduler or replay-cost calibration is used.

The three baseline entries retain whole-model compilation and static whole-step
replay, with no scheduler or cost calibration. No architecture, objective, B/T/G,
seed, learning-rate schedule or duration is changed.

For a newly prepared equivalent queue, use `--next-study --output DIRECTORY`.
Native variable execution is now the default; the retired native-mode and replay
cost fields in the saved configs are migration inputs, not new setup options.
The baseline [8] mixer pattern follows the matching hierarchy's two fine encoder
and two fine decoder blocks. This document records the experiment specification;
configuration does not itself guarantee capacity or performance.
