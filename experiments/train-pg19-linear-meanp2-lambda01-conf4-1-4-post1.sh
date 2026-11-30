#!/usr/bin/env bash
# Full PG19: linear sigmoid gate, predictive REINFORCE + 0.1 squared mean-p penalty, independent G5.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-t8/hier-1-4-post1-g5-linear-meanp2-lambda01-conf4-2epoch}"
command=(.venv/bin/python -u -m experiments.experiment train \
  --architecture attention --scale-integration film --layers-per-scale 1 4 --post-fine-layers 1 \
  --gate-lr-multiplier 1 --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4 \
  --pooling projected-residual-attention --emission-gate linear --gate-policy-link sigmoid --rl-objective reinforce --init-emit-prob 0.25 \
  --routing-decay 0.999 \
  --lambda-route 1 --lambda-byte 1 \
  --lambda-count-advantage 0 --lambda-emit 0.1 --emit-penalty-power 2 --lambda-gate-confidence 1 --gate-confidence-bound 4 \
  --data data/pg19/bytes --within-book --drop-book-tails \
  --length 32768 --batch-size 8 --group-size 5 --epochs 2 --cosine --lr 1e-3 \
  --seed 5678 --compile --cuda-graph-backbone --coarse-graph-cache 4 \
  --single-route-ntp --deduplicate-routes --optimize-routes --cuda-graph-selected --pinned-input --cuda-graph-reward --cuda-graph-routing \
  --fused-regions --reward-cache-policy retained --cpu-threads 1 --coarse-bucket-size 4096 --coarse-replay-delay 256 \
  --log-every 100 --log-details-every 0 --reward-graph-admission-hits 2 --reward-graph-cache 16 --reward-graph-cache-gib 16 --bucket-reward-rows --full-validation --checkpoint-every 250 \
  --output "$output")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  mkdir -p "$output"
  "${command[@]}" > "$output/console.log" 2>&1
fi
