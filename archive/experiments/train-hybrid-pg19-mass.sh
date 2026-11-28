#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-hybrid-0-2-32k-1epoch-constant-mass-t4}"
mkdir -p "$output"
exec .venv/bin/python -u -m experiments.experiment train \
  --architecture hybrid --layers-per-scale 0 2 --width 64 --head-dim 32 --kernel-size 5 \
  --pooling projected-residual-attention --emission-gate mlp \
  --init-emit-prob 0.25 --routing-decay 0.999 --gate-lr-multiplier 0.1 \
  --count-standardized-advantage --efficiency-normalization mass --efficiency-temperature 4 \
  --lambda-byte 1 --lambda-route 1 --lambda-coarse 0 --lambda-count-advantage 0 --lambda-emit 0 \
  --data data/pg19/bytes --within-book --drop-book-tails \
  --length 32768 --batch-size 8 --microbatch-size 4 --group-size 8 \
  --compile --cuda-graph-backbone --coarse-graph-cache 0 --pack-coarse \
  --epochs 1 --lr 3e-4 --seed 1234 --full-validation --checkpoint-every 250 \
  --output "$output" > "$output/console.log" 2>&1
