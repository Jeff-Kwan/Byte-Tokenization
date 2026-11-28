#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m experiments.experiment evaluate --device cuda --output "${1:-runs/wikitext-gdn-block-full}"
