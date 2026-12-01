#!/usr/bin/env bash
# Capacity-gated launch; failures stop before full training.
set -euo pipefail
cd "$(dirname "$0")/.."
ready=runs/pg19-16k/mean-query-readiness
output=runs/pg19-16k/hier-film-g5-mean-query-attention-1epoch
if [[ -e "$output" ]]; then
  echo "Output already exists; choose a fresh run directory." >&2
  exit 1
fi
mkdir -p "$ready"
if [[ "${1:-}" == --use-passed-preflight ]]; then
  .venv/bin/python - <<'CHECK'
import json
from pathlib import Path
r=json.loads(Path('runs/pg19-16k/mean-query-readiness/preflight-final/report.json').read_text())
c=json.loads(Path('configs/pg19-mean-query-attention.json').read_text())
assert r['status']=='passed' and r['config']==c
assert any(x['probability']==1.0 for x in r['phases'])
CHECK
else
  printf 'preflight\n' > "$ready/launch-status.txt"
  if ! .venv/bin/python -u -m experiments.hierarchy_readiness preflight \
    --config configs/pg19-mean-query-attention.json --dense-capture-hold 72 \
    --output "$ready/preflight-final" > "$ready/preflight-final.log" 2>&1; then
    printf 'preflight_failed; training_not_launched\n' > "$ready/launch-status.txt"
    exit 1
  fi
fi
printf 'training_and_validation\n' > "$ready/launch-status.txt"
if bash experiments/train-pg19-mean-query-1epoch.sh "$output"; then
  printf 'exit_code=0\n' > "$output/status.txt"
  printf 'complete\n' > "$ready/launch-status.txt"
else
  result=$?
  printf 'exit_code=%s\n' "$result" > "$output/status.txt"
  printf 'training_failed\n' > "$ready/launch-status.txt"
  exit "$result"
fi
