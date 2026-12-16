#!/usr/bin/env bash
# Structural SHD campaign gate check:
# 1. No direct `binn_data::load_shd_split` / `load_shd_split_capped` calls in
#    `binn-lab/experiments/` (all callers must go through `binn_lab`'s
#    `AuthorizedCampaign`-gated wrapper).
# 2. Every `[[bin]]` target in `binn-lab/Cargo.toml` appears in the gate
#    classification tables (`BLOCKED` / `NON_BLOCKED`) in
#    `binn-lab/tests/campaign_gate_refuse.rs`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EXPERIMENTS_DIR="binn-lab/experiments"
CARGO_TOML="binn-lab/Cargo.toml"
GATE_TEST="binn-lab/tests/campaign_gate_refuse.rs"

for p in "$EXPERIMENTS_DIR" "$CARGO_TOML" "$GATE_TEST"; do
  if [[ ! -e "$p" ]]; then
    echo "SHD_GATE CANNOT RUN: $p does not exist."
    exit 1
  fi
done

set +e
hits="$(rg -n -e '\bload_shd_split(_capped)?\b' "$EXPERIMENTS_DIR" </dev/null)"
rc=$?
set -e
if [[ $rc -gt 1 ]]; then
  echo "SHD_GATE CANNOT RUN: rg failed with exit $rc."
  exit 1
fi
if [[ -n "$hits" ]]; then
  echo "SHD_GATE FAIL: direct load_shd_split* usage in $EXPERIMENTS_DIR (must use binn_lab::load_authorized_shd_split*):"
  echo "$hits"
  exit 1
fi

python3 - "$CARGO_TOML" "$GATE_TEST" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

cargo_toml = Path(sys.argv[1])
gate_test = Path(sys.argv[2])

manifest = tomllib.loads(cargo_toml.read_text())
bins = {b["name"] for b in manifest.get("bin", [])}
if not bins:
    print(f"SHD_GATE CANNOT RUN: no [[bin]] targets found in {cargo_toml}")
    sys.exit(1)

text = gate_test.read_text()

def extract_table(name: str) -> set[str]:
    m = re.search(rf"const\s+{name}\s*:[^=]+=\s*&\[(.*?)\];", text, re.S)
    if not m:
        print(f"SHD_GATE FAIL: missing const {name} table in {gate_test}")
        sys.exit(1)
    return set(re.findall(r'\(\s*"([a-z0-9-]+)"\s*,', m.group(1)))

blocked = extract_table("BLOCKED")
non_blocked = extract_table("NON_BLOCKED")
overlap = sorted(blocked & non_blocked)
if overlap:
    print(f"SHD_GATE FAIL: binaries listed in both BLOCKED and NON_BLOCKED: {overlap}")
    sys.exit(1)

classified = blocked | non_blocked
missing = sorted(bins - classified)
stale = sorted(classified - bins)
if missing:
    print(f"SHD_GATE FAIL: [[bin]] targets missing from {gate_test}: {missing}")
    sys.exit(1)
if stale:
    print(f"SHD_GATE FAIL: stale entries in {gate_test} not in {cargo_toml}: {stale}")
    sys.exit(1)

print(
    f"SHD_GATE PASS: no direct load_shd_split* in experiments; "
    f"all {len(bins)} [[bin]] targets classified ({len(blocked)} blocked, {len(non_blocked)} non-blocked)"
)
PY
