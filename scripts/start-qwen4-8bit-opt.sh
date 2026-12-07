#!/bin/zsh
# Launch M5 Max 8-bit optimized oMLX headless server using bundled oMLX.app Python runtime.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OMLX_DIR="${OMLX_DIR:-$HOME/.omlx}"
OMLX_APP="${OMLX_APP:-/Applications/oMLX.app}"
export PYTHONPATH="${REPO_DIR}:${OMLX_APP}/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
export OMLX_DECODE_BURST_MAX_STEPS="${OMLX_DECODE_BURST_MAX_STEPS:-64}"
export OMLX_DECODE_BURST_BUDGET_SINGLE_S="${OMLX_DECODE_BURST_BUDGET_SINGLE_S:-0.2}"
exec "${OMLX_APP}/Contents/Resources/Python/cpython-3.11/bin/python3" -m omlx.cli serve \
  --model-dir "${OMLX_DIR}/models" \
  --port "${OMLX_PORT:-8000}" \
  --no-hf-cache \
  --paged-ssd-cache-dir "${OMLX_DIR}/cache" \
  --hot-cache-max-size "${OMLX_HOT_CACHE_SIZE:-16GB}" \
  --headless "$@"
