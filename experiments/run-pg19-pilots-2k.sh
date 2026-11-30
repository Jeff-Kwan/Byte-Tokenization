#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
root=runs/pg19-16k/pilot-2k-constant
mkdir -p "$root"
for name in baseline concat film slot-flex; do
  case "$name" in
    baseline) source=experiments/train-pg19-mixed-width-1epoch.sh;;
    concat) source=experiments/train-pg19-hierarchy-no-confidence-1epoch.sh;;
    film) source=experiments/train-pg19-hierarchy-film-1epoch.sh;;
    slot-flex) source=experiments/train-pg19-hierarchy-no-confidence-1epoch.sh;;
  esac
  command=$(DRY_RUN=1 bash "$source" "$root/$name")
  command=${command/--epochs 1/--steps 2000}
  command=${command/--cosine /}
  if [[ "$name" == slot-flex ]]; then command=${command/--scale-integration concat/--scale-integration slot-flex}; fi
  printf '%s start %s\n' "$(date -u +%FT%TZ)" "$name" >> "$root/queue.log"
  mkdir -p "$root/$name"
  bash -c "$command --loss-tail-steps 200" > "$root/$name/console.log" 2>&1
  result=$?
  printf '%s exit %s %s\n' "$(date -u +%FT%TZ)" "$name" "$result" >> "$root/queue.log"
done
