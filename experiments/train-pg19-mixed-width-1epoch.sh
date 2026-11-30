#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/baseline-32-64-64-32-w512-1epoch}"
command=(.venv/bin/python -u -m experiments.experiment train
  --architecture attention --layers-per-scale 4 --layer-widths 32 64 64 32
  --width 64 --head-dim 32 --attention-window 512 --mlp-ratio 4
  --data data/pg19/bytes --within-book --drop-book-tails --full-validation
  --epochs 1 --length 16384 --batch-size 16 --group-size 1
  --lr 0.001 --cosine --min-lr 0.0001 --weight-decay 0.1
  --seed 5678 --cpu-threads 1 --pinned-input
  --cuda-graph-train-step --compile-whole-baseline --no-compile --no-fused-regions --no-cuda-graph-backbone
  --checkpoint-every 1000 --log-every 200 --log-details-every 0 --output "$output")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  mkdir -p "$output"
  "${command[@]}" > "$output/console.log" 2>&1
fi
