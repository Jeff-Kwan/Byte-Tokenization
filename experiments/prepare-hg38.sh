#!/usr/bin/env bash
# Downloads, installs the isolated CPU environment, and verifies the official data.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA="${1:-$ROOT/data/hg38}"
mkdir -p "$DATA"
DATA="$(cd -- "$DATA" && pwd)"
python3 -m experiments.prepare_hg38 --data-dir "$DATA" --download-only
export UV_PYTHON_INSTALL_DIR="$DATA/.python"
export UV_CACHE_DIR="$DATA/.uv-cache"
if [[ ! -x "$DATA/.venv/bin/python" ]]; then
  uv venv --python 3.11.14 "$DATA/.venv"
fi
uv pip sync --python "$DATA/.venv/bin/python" --require-hashes \
  --index-strategy unsafe-best-match "$ROOT/requirements-hg38.lock"
"$DATA/.venv/bin/python" -m experiments.prepare_hg38 --data-dir "$DATA" --verify-only
