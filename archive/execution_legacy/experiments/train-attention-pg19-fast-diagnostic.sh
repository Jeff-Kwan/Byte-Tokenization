#!/usr/bin/env bash
# Requested PG19 diagnostic rerun. Retained snapshots are specific to this run.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic}"
command=(.venv/bin/python -u -m experiments.experiment train \
  --architecture attention --scale-integration film --layers-per-scale 2 2 \
  --gate-lr-multiplier 1 --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4 \
  --pooling projected-residual-attention --emission-gate mlp --init-emit-prob 0.25 \
  --routing-decay 0.999 --count-standardized-advantage \
  --efficiency-normalization sign-mass --efficiency-temperature 8 \
  --lambda-count-advantage 0 --lambda-emit 0 \
  --data data/pg19/bytes --within-book --drop-book-tails \
  --length 32768 --batch-size 8 --group-size 8 --epochs 2 --cosine --lr 1e-3 \
  --seed 1234 --compile --cuda-graph-backbone --coarse-graph-cache 2 \
  --single-route-ntp --deduplicate-routes --cuda-graph-reward --cuda-graph-routing \
  --cpu-threads 1 --coarse-bucket-size 4096 --coarse-replay-delay 256 \
  --reward-graph-cache 16 --reward-graph-cache-gib 16 --bucket-reward-rows --full-validation --checkpoint-every 250 \
  --retain-checkpoint-steps 500 1000 2000 3000 4000 --retain-checkpoint-every 5000 \
  --output "$output")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  mkdir -p "$output"
  "${command[@]}" > "$output/console.log" 2>&1
fi
