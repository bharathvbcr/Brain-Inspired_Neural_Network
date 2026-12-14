#!/usr/bin/env bash
# Unified Rust + Python cross-simulator benchmark suite entrypoint.
#
# Examples:
#   ./scripts/run_benchmarks.sh --quick
#   ./scripts/run_benchmarks.sh --scales 100k,1m,10m --seeds 5
#   ./scripts/run_benchmarks.sh --manifest results/benchmarks/run_.../manifest.json
#
# Opt-in engineering performance benchmark isolated from frozen scientific
# protocols (C1/G2/v143-v148).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENV_DIR="${BINN_BENCH_VENV:-$ROOT/.venv-benchmarks}"
PYTHON_BIN="${BINN_BENCH_PYTHON:-}"

if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

# Verify Python 3.12 compatibility (matching requirements-shd-calibration.txt).
py_ver="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$py_ver" != "3.12" ]]; then
  echo "WARNING: Python $py_ver detected; Python 3.12 is pinned in requirements-benchmarks.txt." >&2
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Creating benchmark virtual environment at $VENV_DIR using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$ROOT/requirements-benchmarks.txt"
fi

echo "Building release Rust bench-suite binary..."
cargo build --locked --release -p binn-lab --bin bench-suite

exec "$VENV_DIR/bin/python" -m scripts.benchmarks.runner "$@"
