#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/wikitext-swa-attention-only-sign-mass-t4-decay099-gatelr01-1epoch}"
command=(.venv/bin/python -u -m experiments.experiment train
  --architecture attention --layers-per-scale 1 1 --scale-integration film
  --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4
  --pooling projected-attention-only --emission-gate mlp --init-emit-prob 0.5
  --routing-decay 0.99 --gate-lr-multiplier 0.1
  --count-standardized-advantage --efficiency-normalization sign-mass --efficiency-temperature 4
  --lambda-count-advantage 0 --lambda-emit 0
  --length 2048 --batch-size 32 --group-size 8 --epochs 1 --lr 1e-3
  --seed 1234 --compile --no-cuda-graph-backbone --coarse-graph-cache 0
  --deduplicate-routes --full-validation --checkpoint-every 250 --output "$output")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  mkdir -p "$output"
  "${command[@]}" > "$output/console.log" 2>&1
fi
