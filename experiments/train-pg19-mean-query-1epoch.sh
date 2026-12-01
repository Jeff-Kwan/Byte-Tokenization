#!/usr/bin/env bash
# Original one-epoch FiLM G5 protocol with mean-query NoPE MHA pooling.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/hier-film-g5-mean-query-attention-1epoch}"
command=$(DRY_RUN=1 bash experiments/train-pg19-hierarchy-film-1epoch.sh "$output")
command=${command/--pooling projected-attention-only/--pooling mean-query-attention}
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%s\n' "$command"
else
  mkdir -p "$output"
  bash -c "$command" > "$output/console.log" 2>&1
fi
