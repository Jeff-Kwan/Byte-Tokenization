#!/usr/bin/env bash
# Diagnostic queue only. Never launches full training or changes batch/group.
set -uo pipefail
cd "$(dirname "$0")/.."
root="${1:?provide a fresh output directory}"
protected=runs/pg19-16k/hier-film-ntp-only-g5-tokenizer-1epoch-retained-retry
while tmux has-session -t pg19-film-ntp-retained-retry 2>/dev/null; do sleep 5; done
if [[ ! -f "$protected/evaluation.json" ]] || [[ "$(cat "$protected/status.txt" 2>/dev/null)" != exit_code=0 ]]; then
  echo 'Protected training/validation has not completed successfully; diagnostic queue stays stopped.' >&2
  exit 1
fi
mkdir "$root" || exit 1
.venv/bin/python -m pytest -q tests/test_multiscale_preparation.py > "$root/cpu-tests.log" 2>&1 || exit 1
.venv/bin/python -m pytest -q -m compile tests/test_multiscale_replay.py tests/test_multiscale_attention.py > "$root/gpu-tests.log" 2>&1 || exit 1
failed=0
for middle in swa global-rope; do
  for top in swa global-rope; do
    name="$middle-$top"
    config="configs/pg19-multiscale-$name.json"
    if .venv/bin/python -u -m experiments.multiscale_readiness preflight --config "$config" --output "$root/$name-preflight" > "$root/$name-preflight.log" 2>&1; then
      .venv/bin/python -u -m experiments.multiscale_readiness profile --config "$config" --output "$root/$name-profile" > "$root/$name-profile.log" 2>&1 || failed=1
    else
      printf '%s failed preflight; preserving exact failure and moving to the next mixer configuration.\n' "$name" >> "$root/queue.log"
      failed=1
    fi
  done
done
.venv/bin/python -m experiments.report_multiscale_readiness --root "$root" >> "$root/queue.log" 2>&1 || failed=1
printf 'exit_code=%s\n' "$failed" > "$root/status.txt"
exit "$failed"
