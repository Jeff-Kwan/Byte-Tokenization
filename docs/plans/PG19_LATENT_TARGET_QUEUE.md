# PG19 256D bilinear latent-target queue

Launch follows completed optimization integration, focused correctness checks
and commit. No preflight or calibration is part of this queue.

| Order | Hierarchy | Predictor | Target |
|---|---|---|---|
| 1 | [1,2]+[1] | Dense | Normalized pooled residual x[t+1] - x[t] |
| 2 | [1,2]+[1] | Low rank, bottleneck 128 | Normalized pooled residual x[t+1] - x[t] |
| 3 | [2,4]+[2] | Low rank, bottleneck 128 | Full next normalized pooled state x[t+1] |
| 4 | [2,4]+[2] | Low rank, bottleneck 128 | Normalized pooled residual x[t+1] - x[t] |

All models: width 256 throughout, bilinear co-modulation fusion, confidence
penalty 0.1 (K=4), latent-loss weight 0.1, per-window mean-p-squared penalty 0.1,
G2, no dedup, native variable execution with fixed-region replay. SWA uses four
heads/window 512; coarse stages use four-head global attention with index RoPE.
One PG19 epoch, B16/T16384, fresh initialization, seed 5678, LR 1e-3 cosine to
1e-4, AdamW decay 0.1. Filter all-NUL training windows; emission ceiling 50%.
Logs every 200 steps plus first/final; overwrite checkpoint every 1,000. Full
threshold-0.5 validation follows each run. A failed worker advances to the next.

[Prepared manifest](../../runs/pg19-16k/bilinear-latent-targets-optimized-20261205/manifest.json).
Configs and current source are frozen alongside it. preparation.json records
config hashes; source-manifest.json records the frozen Python source hashes.
The fresh snapshot is taken from the committed source, including the residual
selector, CompiledMethod optimization, combined native downstream compilation
and shared fine-fusion preparation. The earlier unlaunched snapshot is superseded.

Queue invocation:

```bash
TORCH_CUBLAS_WORKSPACE_CACHE=0 .venv/bin/python -m experiments.prepare_pg19_fusion_queue \
  --manifest runs/pg19-16k/bilinear-latent-targets-optimized-20261205/manifest.json --launch
```
