#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output_root="${1:-runs/pg19-hybrid-2layer-32k-20k}"
run_seed=1234
for layout in "2" "0 2"; do
  read -r -a depths <<< "$layout"
  name="${layout// /-}"
  .venv/bin/python -u -m experiments.experiment train \
    --architecture hybrid --layers-per-scale "${depths[@]}" \
    --width 64 --head-dim 32 --kernel-size 5 --pooling projected-residual-attention \
    --emission-gate mlp --init-emit-prob 0.25 --routing-decay 0.999 --lambda-count-advantage 0.01 \
    --data data/pg19/bytes --within-book --drop-book-tails --length 32768 --batch-size 8 --group-size 8 \
    --compile --cuda-graph-backbone --coarse-graph-cache 0 --steps 20000 --cosine --lr 3e-4 --seed "$run_seed" \
    --full-validation --eval-split validation --output "$output_root/$name"
done
