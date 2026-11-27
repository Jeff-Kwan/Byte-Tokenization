#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for taps in '2 4 6' '3 6'; do
  read -ra layers <<< "$taps"
  out="runs/wikitext-gdn-block-taps-${taps// /-}"
  mkdir -p "$out"
  .venv/bin/python -u -m experiments.experiment train --model baseline --device cuda \
    --width 128 --head-dim 32 --baseline-layers 6 --residual-taps "${layers[@]}" \
    --epochs 2 --batch-size 8 --length 8192 --lr 3e-4 --cosine --full-validation \
    --seed 1234 --output "$out" 2>&1 | tee -a "$out/console.log"
done
