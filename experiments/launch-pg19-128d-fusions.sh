#!/usr/bin/env bash
# PG19 fusion-queue launcher.
#
# cuBLAS workspace policy note (nothing is set here): PyTorch 2.15 defaults
# TORCH_CUBLAS_WORKSPACE_CACHE to off/0, so GEMMs use explicit per-call/graph-owned
# workspaces and no per-launch export is needed. An inherited `=1`/`true` restores the
# legacy stream-keyed cache (the reproduced CUDA-graph backward illegal-access defect
# class) and is unsupported; if one is inherited, override it with =0 in the caller's
# environment before Python starts (the variable is read once per process).
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec "${PG19_PYTHON:-$project_root/.venv/bin/python}" -m experiments.prepare_pg19_fusion_queue "$@"
