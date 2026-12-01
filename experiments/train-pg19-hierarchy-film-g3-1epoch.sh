#!/usr/bin/env bash
# Matched G5 FiLM one-epoch control; only trajectory count changes to G3.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/hier-film-g3-p05-conf0-1epoch}"
command=$(DRY_RUN=1 bash experiments/train-pg19-hierarchy-film-1epoch.sh "$output")
command=${command/--group-size 5/--group-size 3}
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%s\n' "$command"
else
  mkdir -p "$output"
  bash -c "$command" > "$output/console.log" 2>&1
fi
