#!/usr/bin/env bash
# Five-model PG19 queue: 2 epochs, cosine decay from LR 1e-3, full batch 8.
#   1 baseline [4]
#   2 hierarchy [2,2], uniform LR
#   3 hierarchy [2,2], fine/tokenizer group at 0.5x
#   4 hierarchy [2,2], gate at 0.1x
#   5 hierarchy [1,2] with one byte block after fusion, uniform LR
set -uo pipefail
cd "$(dirname "$0")/.."
lr="${LR:-1e-3}"
epochs="${EPOCHS:-2}"
normalization="${EFFICIENCY_NORMALIZATION:-sign-mass}"
microbatch="${MICROBATCH:-8}"
output="${1:-runs/pg19-2ep}"
selection="${MODELS:-all}"
failed=()
queue=(
  "baseline-4|4|0|1|"
  "hier-2-2-uniform|2 2|0|1|"
  "hier-2-2-tokenizer050|2 2|0|1|0.5"
  "hier-2-2-gate010|2 2|0|0.1|"
  "hier-1-2-post1-uniform|1 2|1|1|"
)
for entry in "${queue[@]}"; do
  IFS='|' read -r label depths post gate tokenizer <<< "$entry"
  if [[ "$selection" != "all" && " $selection " != *" $label "* ]]; then continue; fi
  layers=($depths)
  run="$output/$label"
  command=(.venv/bin/python -u -m experiments.experiment train \
    --architecture attention --scale-integration film --layers-per-scale "${layers[@]}" \
    --post-fine-layers "$post" --gate-lr-multiplier "$gate" \
    --width 64 --head-dim 32 --attention-window 128 --mlp-ratio 4 \
    --pooling projected-residual-attention --emission-gate mlp --init-emit-prob 0.25 \
    --routing-decay 0.999 \
    --count-standardized-advantage --efficiency-normalization "$normalization" --efficiency-temperature 4 \
    --lambda-count-advantage 0 --lambda-emit 0 \
    --data data/pg19/bytes --within-book --drop-book-tails \
    --length 32768 --batch-size 8 --microbatch-size "$microbatch" --group-size 8 \
    --epochs "$epochs" --cosine --lr "$lr" \
    --seed 1234 --compile --cuda-graph-backbone --coarse-graph-cache 2 \
    --full-validation --checkpoint-every 250 --output "$run")
  if [[ -n "$tokenizer" ]]; then
    command+=(--tokenizer-lr-multiplier "$tokenizer")
  fi
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%s: ' "$label"
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    mkdir -p "$run"
    echo "== $label -> $run"
    started=$SECONDS
    if "${command[@]}" > "$run/console.log" 2>&1; then
      echo "== $label finished in $((SECONDS - started))s"
    else
      failed+=("$label")
      echo "!! $label failed after $((SECONDS - started))s; continuing (see $run/console.log)" >&2
    fi
  fi
done
if (( ${#failed[@]} )); then
  echo "Queue finished with failures: ${failed[*]}" >&2
  exit 1
fi
echo "Queue finished: all runs completed"
