#!/usr/bin/env bash
# Explicit diagnostic commands only. Never launches full training.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/pg19-16k/hierarchy-attnonly-readiness}"
mkdir -p "$output"
.venv/bin/python -m pytest tests/test_hierarchy_protocol.py tests/test_unequal_width_hierarchy.py -q > "$output/verification.log" 2>&1
.venv/bin/python -u -m experiments.hierarchy_readiness preflight --output "$output/preflight" > "$output/preflight.log" 2>&1
.venv/bin/python -u -m experiments.hierarchy_readiness shape-shift --output "$output/shape-shift" > "$output/shape-shift.log" 2>&1
.venv/bin/python -u -m experiments.hierarchy_readiness profile --output "$output/profile" --utilization-target 99 > "$output/profile.log" 2>&1
