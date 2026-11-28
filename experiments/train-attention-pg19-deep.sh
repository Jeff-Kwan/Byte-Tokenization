#!/usr/bin/env bash
# PG19 attention training with doubled depths: baseline [4], hierarchy [2,2].
# PG19 data and optimization settings follow the existing PG19 preset.
set -euo pipefail
cd "$(dirname "$0")/.."
integration="${SCALE_INTEGRATION:-film}"
normalization="${EFFICIENCY_NORMALIZATION:-sign-mass}"
lr="${LR:-1e-3}"
epochs="${EPOCHS:-2}"
microbatch="${MICROBATCH:-8}"
init_prob="${INIT_EMIT_PROB:-0.25}"
decay="${ROUTING_DECAY:-0.999}"
replay="${REPLAY:-1}"
layout_selection="${MODEL_LAYOUT:-both}"
output="${1:-runs/pg19-attention-deep-$normalization-t4-$integration}"
case "$layout_selection" in
  baseline) layouts=(baseline) ;;
  hierarchy) layouts=(hierarchy) ;;
  both) layouts=(baseline hierarchy) ;;
  *) echo "MODEL_LAYOUT must be baseline, hierarchy, or both" >&2; exit 1 ;;
esac
for layout in "${layouts[@]}"; do
  layers=(4)
  if [[ "$layout" == hierarchy ]]; then layers=(2 2); fi
  execution=()
  if [[ "$layout" == hierarchy ]]; then execution=(--microbatch-size "$microbatch"); fi
  replay_flags=(--no-cuda-graph-backbone)
  if [[ "$replay" == 1 ]]; then replay_flags=(--cuda-graph-backbone --coarse-graph-cache 2); fi
  run="$output/$layout"
  command=(.venv/bin/python -u -m experiments.experiment train \
    --architecture attention --scale-integration "$integration" --layers-per-scale "${layers[@]}" \
    --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4 \
    --pooling projected-residual-attention --emission-gate mlp --init-emit-prob "$init_prob" \
    --routing-decay "$decay" --gate-lr-multiplier 0.1 \
    --count-standardized-advantage --efficiency-normalization "$normalization" --efficiency-temperature 4 \
    --lambda-count-advantage 0 --lambda-emit 0 --lambda-coarse 0 \
    --data data/pg19/bytes --within-book --drop-book-tails \
    --length 32768 --batch-size 8 "${execution[@]}" --group-size 8 --epochs "$epochs" --cosine --lr "$lr" \
    --seed 1234 --compile "${replay_flags[@]}" \
    --full-validation --checkpoint-every 250 --output "$run")
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    mkdir -p "$run"
    "${command[@]}" > "$run/console.log" 2>&1
  fi
done
