#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
integration="${SCALE_INTEGRATION:-film}"
normalization="${EFFICIENCY_NORMALIZATION:-sign-mass}"
lr="${LR:-1e-3}"
output="${1:-runs/wikitext-attention-64-w128-$normalization-t8-$integration-constant}"
layout_selection="${MODEL_LAYOUT:-both}"
case "$layout_selection" in
  baseline) layouts=(baseline) ;;
  hierarchy) layouts=(hierarchy) ;;
  both) layouts=(baseline hierarchy) ;;
  *) echo "MODEL_LAYOUT must be baseline, hierarchy, or both" >&2; exit 1 ;;
esac
# Sequential runs; identical data seed gives identical shuffled training batches.
for layout in "${layouts[@]}"; do
  layers=(2)
  if [[ "$layout" == hierarchy ]]; then layers=(1 1); fi
  run="$output/$layout"
  command=(.venv/bin/python -u -m experiments.experiment train \
    --architecture attention --scale-integration "$integration" --layers-per-scale "${layers[@]}" \
    --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4 \
    --pooling projected-residual-attention --emission-gate mlp --init-emit-prob 0.5 \
    --routing-decay 0.95 --gate-lr-multiplier 0.1 \
    --count-standardized-advantage --efficiency-normalization "$normalization" --efficiency-temperature 8 \
    --lambda-count-advantage 0 --lambda-emit 0 \
    --length 2048 --batch-size 32 --group-size 8 --epochs 1 --lr "$lr" \
    --seed 1234 --compile --cuda-graph-backbone --coarse-graph-cache 2 \
    --full-validation --checkpoint-every 250 --output "$run")
  if [[ "$layout" == hierarchy ]]; then command+=(--deduplicate-routes); fi
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    mkdir -p "$run"
    "${command[@]}" > "$run/console.log" 2>&1
  fi
done
