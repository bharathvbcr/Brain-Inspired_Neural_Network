"""Subprocess entrypoint for running a single Python simulator adapter with isolated peak RSS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from scripts.benchmarks.adapter_base import load_adapter
from scripts.benchmarks.fixture_io import load_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Python simulator benchmark adapter.")
    parser.add_argument("--simulator", required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dump-spikes", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    fixture = load_fixture(args.fixture)
    adapter = load_adapter(args.simulator)
    result = adapter.run(fixture, warmup=args.warmup, dump_spikes_path=args.dump_spikes)
    payload = json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
