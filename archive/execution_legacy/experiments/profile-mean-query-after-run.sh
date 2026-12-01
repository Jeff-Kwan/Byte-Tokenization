#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t pg19-mean-query 2>/dev/null; do sleep 5; done
run=runs/pg19-16k/hier-film-g5-mean-query-attention-1epoch
[[ "$(cat "$run/status.txt")" == exit_code=0 ]] || exit 1
root=runs/pg19-16k/mean-query-step-profile
mkdir -p "$root"
for case in new-hot new-fallback original-hot; do
  pool=${case%-*};selected=${case#*-}
  .venv/bin/python -u -m experiments.profile_mean_query_step --pool "$pool" --selected "$selected" --output "$root/$case" > "$root/$case.log" 2>&1
done
printf 'complete\n' > "$root/status.txt"
