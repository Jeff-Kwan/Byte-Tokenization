#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m experiments.experiment train --architecture conv \
  --layers-per-scale 6 --layers-per-scale 2 2 2 --width 64 --kernel-size 5 \
  --epochs 1 --length 2048 --batch-size 32 --group-size 8 \
  --emission-gate mlp --pooling channel-attention --lambda-coarse 0 \
  --cosine --lr 3e-4 --full-validation --seed 1234 \
  --output "${1:-runs/wikitext-conv-64-2k-b32}"
