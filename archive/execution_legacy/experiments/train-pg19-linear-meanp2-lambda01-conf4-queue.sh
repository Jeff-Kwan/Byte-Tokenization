#!/usr/bin/env bash
# Sequential PG19 queue; record failures and continue to the next model.
set -uo pipefail
cd "$(dirname "$0")/.."
queue_dir="${1:-runs/pg19-linear-meanp2-lambda01-conf4-queue}"
mkdir -p "$queue_dir"
launchers=(
  experiments/train-pg19-linear-meanp2-lambda01-conf4-2-4.sh
  experiments/train-pg19-linear-meanp2-lambda01-conf4-1-4-post1.sh
)
for launcher in "${launchers[@]}"; do
  printf '%s START %s\n' "$(date -u +%FT%TZ)" "$launcher" | tee -a "$queue_dir/status.log"
  if bash "$launcher"; then
    printf '%s DONE %s exit=0\n' "$(date -u +%FT%TZ)" "$launcher" | tee -a "$queue_dir/status.log"
  else
    result=$?
    printf '%s FAILED %s exit=%s; continuing\n' "$(date -u +%FT%TZ)" "$launcher" "$result" | tee -a "$queue_dir/status.log"
  fi
done
printf '%s QUEUE_FINISHED\n' "$(date -u +%FT%TZ)" | tee -a "$queue_dir/status.log"
