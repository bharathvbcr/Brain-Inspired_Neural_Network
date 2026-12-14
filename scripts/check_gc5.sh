#!/usr/bin/env bash
# GC5: all declared hot paths have real Criterion benches that compile,
# and a connected-graph smoke parity check passes.
# Hardened: every workspace Criterion bench file must exist, be non-empty,
# contain criterion_main!, compile with --locked, and pass connected smoke parity.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

smoke_flag="--quick"
for arg in "$@"; do
  case "$arg" in
    --quick) smoke_flag="--quick" ;;
    --full) smoke_flag="" ;;
    *)
      echo "GC5 FAIL: unknown argument '$arg' (expected --quick or --full)"
      exit 2
      ;;
  esac
done

required=(
  "binn-core/benches/simd_leak_integrate.rs"
  "binn-engine/benches/timing_wheel.rs"
  "binn-engine/benches/engine_step.rs"
  "binn-engine/benches/f1_parallelism.rs"
  "binn-areas/benches/kwta.rs"
  "binn-areas/benches/wiring_and_multi_area.rs"
  "binn-learn/benches/plasticity_update.rs"
)
for path in "${required[@]}"; do
  if [[ ! -s "$path" ]]; then
    echo "GC5 FAIL: missing non-empty benchmark $path"
    exit 1
  fi
  if ! grep -q 'criterion_main!' "$path"; then
    echo "GC5 FAIL: $path is not a real criterion bench (no criterion_main!)"
    exit 1
  fi
done

# Ensure no workspace bench file is omitted from the required list.
for discovered in */benches/*.rs; do
  [[ -f "$discovered" ]] || continue
  found=0
  for req in "${required[@]}"; do
    if [[ "$discovered" == "$req" ]]; then
      found=1
      break
    fi
  done
  if [[ "$found" -eq 0 ]]; then
    echo "GC5 FAIL: discovered workspace bench $discovered is not listed in scripts/check_gc5.sh"
    exit 1
  fi
done

cargo bench --locked --workspace --no-run --quiet
if [[ -n "$smoke_flag" ]]; then
  cargo run --locked -p binn-lab --bin bench-suite --quiet -- smoke "$smoke_flag"
else
  cargo run --locked -p binn-lab --bin bench-suite --quiet -- smoke
fi
echo "GC5 PASS: all ${#required[@]} workspace Criterion benches compile and connected smoke parity passed"
