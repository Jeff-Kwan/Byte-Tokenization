#!/usr/bin/env bash
# PG19 attention step profiles: full batch versus microbatch, sampled versus full emission.
set -uo pipefail
cd "$(dirname "$0")/.."
out="${OUTPUT:-runs/profile-attention-pg19}"
steps="${STEPS:-8}"
warmup="${WARMUP:-3}"
mkdir -p "$out"

call() {  # layout microbatch emission replay
  local layout="$1" microbatch="$2" emission="$3" replay="$4"
  local layers=(4)
  [[ "$layout" == hierarchy ]] && layers=(2 2)
  local extra=()
  [[ "$replay" == 1 ]] && extra=(--replay)
  echo "== $layout layers ${layers[*]} microbatch $microbatch $emission replay $replay"
  .venv/bin/python -u -m experiments.profile_attention_pg19 \
    --layout "$layout" --layers "${layers[@]}" --microbatch "$microbatch" \
    --emission "$emission" --steps "$steps" --warmup "$warmup" \
    --output "$out" "${extra[@]}" || echo "run failed: $layout $microbatch $emission replay$replay"
}

# Baseline: full batch, with and without stage replay.
call baseline 8 sampled 1
call baseline 8 sampled 0

# Hierarchy: full batch first; if it OOMs the remaining rows still measure the
# smaller microbatches in their own processes.
call hierarchy 8 sampled 1
call hierarchy 4 sampled 1
call hierarchy 2 sampled 1
call hierarchy 1 sampled 1
# Training-config microbatch without replay, for the replay cost at this size.
call hierarchy 4 sampled 0

# Worst case for memory: every opportunity emits, so coarse sequences are full length.
call hierarchy 8 full 1
call hierarchy 4 full 1
call hierarchy 2 full 1

.venv/bin/python - "$out" <<'PY'
import json
import sys
from pathlib import Path

rows = []
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    row = json.loads(path.read_text())
    status = row.get("error", "ok")
    rows.append((row["layout"], row["microbatch"], row["emission"], int(row["replay"]),
                 row.get("ms"), row.get("peak_reserved_GiB"), row.get("peak_allocated_GiB"), status))
print(f"\n{'layout':<10}{'micro':>6}{'emission':>10}{'replay':>7}{'ms/step':>10}{'reserved':>10}{'allocated':>11}  status")
for layout, micro, emission, replay, ms, reserved, allocated, status in rows:
    ms_text = f"{ms:.0f}" if ms is not None else "-"
    reserved_text = f"{reserved:.2f}" if reserved is not None else "-"
    allocated_text = f"{allocated:.2f}" if allocated is not None else "-"
    print(f"{layout:<10}{micro:>6}{emission:>10}{replay:>7}{ms_text:>10}{reserved_text:>10}{allocated_text:>11}  {status}")
PY
