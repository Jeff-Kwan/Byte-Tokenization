#!/usr/bin/env bash
# Deterministic NTP route, independent stochastic RL4: unequal-width [1,2]+[1], attention-only pooling, independent G5.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/hier-det-ntp-stochastic-rl4-1epoch}"
command=(.venv/bin/python -u -m experiments.experiment train \
  --architecture attention --scale-integration concat --layers-per-scale 1 2 --post-fine-layers 1 \
  --gate-lr-multiplier 1 --width 32 --coarse-width 64 --head-dim 16 --attention-window 512 --mlp-ratio 4 \
  --pooling projected-attention-only --emission-gate linear --gate-policy-link sigmoid --rl-objective reinforce --deterministic-ntp-route --route-exclude-reference --init-emit-prob 0.25 \
  --routing-decay 0.999 \
  --lambda-route 1 --lambda-byte 1 \
  --lambda-count-advantage 0 --lambda-emit 0.5 --emit-penalty-power 2 --lambda-gate-confidence 0.5 --gate-confidence-bound 4 \
  --data data/pg19/bytes --within-book --drop-book-tails \
  --length 16384 --batch-size 16 --group-size 5 --epochs 1 --cosine --lr 1e-3 --min-lr 1e-4 --weight-decay 0.1 \
  --seed 5678 --compile --cuda-graph-backbone --coarse-graph-cache 4 \
  --single-route-ntp --deduplicate-routes --optimize-routes --cuda-graph-selected --pinned-input --cuda-graph-reward --cuda-graph-routing \
  --fused-regions --reward-cache-policy bucket --cpu-threads 1 --coarse-bucket-size 1024 --coarse-replay-delay 256 \
  --log-every 200 --log-details-every 0 --reward-graph-admission-hits 4 --reward-graph-cache 16 --reward-graph-cache-gib 16 --bucket-reward-rows --full-validation --checkpoint-every 1000 \
  --output "$output")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  mkdir -p "$output"
  "${command[@]}" > "$output/console.log" 2>&1
fi
