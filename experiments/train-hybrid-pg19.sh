#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output_root="${1:-runs/pg19-hybrid-2layer-32k-2epoch}"
run_seed=1234
common=(
  --architecture hybrid --width 64 --head-dim 32 --kernel-size 5
  --pooling projected-residual-attention --emission-gate mlp
  --init-emit-prob 0.25 --routing-decay 0.999 --gate-lr-multiplier 0.1
  --lambda-byte 1 --lambda-route 1 --lambda-coarse 0 --lambda-count-advantage 0
  --data data/pg19/bytes --within-book --drop-book-tails
  --length 32768 --batch-size 8 --group-size 8
  --compile --cuda-graph-backbone --coarse-graph-cache 0
  --epochs 2 --cosine --lr 3e-4 --seed "$run_seed"
  --full-validation --eval-split validation --checkpoint-every 250
)
# Separate processes release graph caches between runs. The baseline runs once.
for name in 2 0-2-routing 0-2-horizon 0-2-modulation 0-2-emit001; do
  depths=(0 2)
  objective=(--lambda-emit 0)
  case "$name" in
    2) depths=(2) ;;
    0-2-routing) ;;
    0-2-horizon) objective+=(--count-modulated-advantage --count-horizon-prior) ;;
    0-2-modulation) objective+=(--count-modulated-advantage) ;;
    0-2-emit001) objective=(--lambda-emit 0.001) ;;
  esac
  command=(.venv/bin/python -u -m experiments.experiment train "${common[@]}"
           --layers-per-scale "${depths[@]}" "${objective[@]}" --output "$output_root/$name")
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    mkdir -p "$output_root"
    mkdir "$output_root/$name"
    "${command[@]}" 2>&1 | tee "$output_root/$name/console.log"
  fi
done
