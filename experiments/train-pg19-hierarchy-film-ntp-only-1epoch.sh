#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/hier-film-ntp-only-g5-tokenizer-1epoch}"
command=$(DRY_RUN=1 bash experiments/train-pg19-hierarchy-film-1epoch.sh "$output")
command=${command/--group-size 5/--group-size 1}
command=${command/--lambda-route 1/--lambda-route 0}
command=${command/--lambda-emit 0.5/--lambda-emit 0}
command=${command/--cuda-graph-reward /}
command=${command/--cuda-graph-routing /}
command+=" --init-tokenizer-from runs/pg19-16k/hier-film-g5-p05-conf0-1epoch/weights.pt"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%s\n' "$command"; else
  mkdir -p "$output"
  bash -c "$command" > "$output/console.log" 2>&1
fi
