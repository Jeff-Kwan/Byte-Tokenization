#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m experiments.experiment train --layers-per-scale 6 --layers-per-scale 3 3 --layers-per-scale 2 2 2 --width 128 --head-dim 32 --device cuda \
  --epochs 2 --batch-size 8 --length 8192 --group-size 8 --lr 3e-4 --cosine \
  --full-validation --output "${1:-runs/wikitext-gdn-block-full}"
