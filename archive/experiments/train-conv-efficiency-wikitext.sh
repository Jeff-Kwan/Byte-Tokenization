#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
normalization="${EFFICIENCY_NORMALIZATION:-mass}"
temperature="${EFFICIENCY_TEMPERATURE:-4}"
integration="${SCALE_INTEGRATION:-concat}"
suffix=""
if [[ "$normalization" == mass ]]; then suffix="-mass"; fi
if [[ "$integration" != concat ]]; then suffix="$suffix-$integration"; fi
output="${1:-runs/wikitext-conv-64-k5-projresattn-decay095-init050-zsoftmax-t${temperature}-gatelr01${suffix}}"
mkdir -p "$output"
exec .venv/bin/python -u -m experiments.experiment train \
  --architecture conv --scale-integration "$integration" --layers-per-scale 2 2 2 --width 64 --kernel-size 5 \
  --pooling projected-residual-attention --emission-gate mlp --init-emit-prob 0.5 \
  --routing-decay 0.95 --gate-lr-multiplier 0.1 \
  --count-standardized-advantage --efficiency-temperature "$temperature" --efficiency-normalization "$normalization" \
  --lambda-count-advantage 0 --lambda-emit 0 --lambda-coarse 0 \
  --length 2048 --batch-size 32 --group-size 8 --epochs 1 \
  --cosine --lr 3e-4 --seed 1234 --compile --cuda-graph-backbone \
  --coarse-graph-cache 2 --full-validation --checkpoint-every 250 \
  --output "$output" > "$output/console.log" 2>&1
