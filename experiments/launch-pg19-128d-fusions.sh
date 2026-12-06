#!/usr/bin/env bash
# PG19 fusion queue; TORCH_CUBLAS_WORKSPACE_CACHE must be unset or 0 before Python starts.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec "${PG19_PYTHON:-$project_root/.venv/bin/python}" -m experiments.prepare_pg19_fusion_queue "$@"
