# Prepared PG19 G2 queue

Prepared only: no training, calibration, preflight or GPU checks were run.
Use existing PG19 one-epoch settings: B16/T16384, seed 5678, LR 1e-3 cosine
to 1e-4, AdamW decay 0.1, checkpoint every 1,000 steps, logs every 200 plus
first/final. Hierarchies use G2, all sampled routes execute, shared reward-first providers,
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

## Artifacts and launch

Prepared manifest: [`manifest.json`](../../runs/pg19-16k/prepared-g2-auto-costs-20261204-163844/manifest.json).
Source and configs are frozen there. The first run reuses the measured D256
bilinear shared-provider cost artifact: confidence penalty does not change
predictor architecture or per-provider batch work. G changes invocation count,
not the fixed-B provider contract. Setup still validates artifact identity.
The three expansion hierarchies and eight-layer hierarchy need their own
matching offline artifacts. Paths are assigned in their prepared configs, but
files are intentionally absent; no measurements were authorized or performed.
With automatic cost setup, a future authorized launch will check the shared cache
and calibrate missing/incompatible artifacts before each training run. Runtime rejects incompatible
artifacts; failed workers do not prevent subsequent queue entries from running.

After separate authorization and artifact preparation, launch this frozen queue:

```bash
.venv/bin/python -m experiments.prepare_pg19_fusion_queue \
  --manifest runs/pg19-16k/prepared-g2-auto-costs-20261204-163844/manifest.json --launch
```

To regenerate without launching, use `--next-study --output DIRECTORY
--replay-costs-dir DIRECTORY/replay-costs`. The baseline [8] mixer pattern follows
the matching hierarchy's two fine encoder and two fine decoder blocks; no
capacity or performance guarantee is inferred from configuration checks.
