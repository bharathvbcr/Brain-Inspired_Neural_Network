#!/usr/bin/env python3
"""Offline N-MNIST raw 5-byte event files -> BINNNMNIST1 binary cache converter.

Converts raw Garrick Orchard N-MNIST `.bin` event files arranged as:
    <raw_dir>/Train/<0..9>/*.bin
    <raw_dir>/Test/<0..9>/*.bin

into:
    <out_dir>/train.bin      (BINNNMNIST1 dense [T x N_IN] float32 frames)
    <out_dir>/test.bin       (BINNNMNIST1 dense [T x N_IN] float32 frames)
    <out_dir>/binning.json   (shared-horizon metadata preventing split-axis drift)

Pure Python standard library only (zero external ML/data dependencies).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

MAGIC = b"BINNNMNIST1"
RAW_WIDTH = 34
RAW_HEIGHT = 34
POLARITIES = 2
T_MAX_FLOOR_S = 0.05
T_MAX_CEILING_S = 2.0


def parse_nmnist_events(path: Path) -> list[tuple[int, int, int, int]]:
    """Parse 5-byte Garrick Orchard N-MNIST event packets into (x, y, p, t_us)."""
    raw = path.read_bytes()
    n_events = len(raw) // 5
    events: list[tuple[int, int, int, int]] = []
    for i in range(n_events):
        off = i * 5
        x = raw[off]
        y = raw[off + 1]
        b2 = raw[off + 2]
        b3 = raw[off + 3]
        b4 = raw[off + 4]
        p = (b2 >> 7) & 1
        t_us = ((b2 & 0x7F) << 16) | (b3 << 8) | b4
        if x < RAW_WIDTH and y < RAW_HEIGHT:
            events.append((x, y, p, t_us))
    return events


def collect_split_files(split_dir: Path, max_samples: int | None) -> list[tuple[int, Path]]:
    """Collect sorted (label, path) pairs from <split_dir>/<0..9>/*.bin."""
    items: list[tuple[int, Path]] = []
    for label in range(10):
        class_dir = split_dir / str(label)
        if not class_dir.is_dir():
            continue
        for bin_file in sorted(class_dir.glob("*.bin")):
            items.append((label, bin_file))
    if max_samples is not None and max_samples > 0:
        items = items[:max_samples]
    return items


def scan_horizon_s(items: list[tuple[int, Path]]) -> float:
    """Scan all event files in a split to find maximum timestamp in seconds."""
    max_us = 0
    for _, path in items:
        for _, _, _, t_us in parse_nmnist_events(path):
            if t_us > max_us:
                max_us = t_us
    return max_us / 1_000_000.0


def bin_sample(
    events: list[tuple[int, int, int, int]],
    t_bins: int,
    t_max_s: float,
    spatial_pool: int,
) -> list[float]:
    """Bin events into row-major [t_bins * n_in] binary/clipped spike occupancy."""
    w = (RAW_WIDTH + spatial_pool - 1) // spatial_pool
    h = (RAW_HEIGHT + spatial_pool - 1) // spatial_pool
    n_in = POLARITIES * h * w
    frames = [0.0] * (t_bins * n_in)
    t_max_us = max(t_max_s * 1_000_000.0, 1.0)
    for x, y, p, t_us in events:
        tb = int((t_us / t_max_us) * t_bins)
        if tb >= t_bins:
            tb = t_bins - 1
        elif tb < 0:
            tb = 0
        px = x // spatial_pool
        py = y // spatial_pool
        ch = (p * h + py) * w + px
        frames[tb * n_in + ch] = 1.0
    return frames


def write_bin_split(
    out_path: Path,
    items: list[tuple[int, Path]],
    t_bins: int,
    t_max_s: float,
    spatial_pool: int,
) -> tuple[int, int]:
    """Write a BINNNMNIST1 file and return (n_samples, n_in)."""
    w = (RAW_WIDTH + spatial_pool - 1) // spatial_pool
    h = (RAW_HEIGHT + spatial_pool - 1) // spatial_pool
    n_in = POLARITIES * h * w
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", len(items), t_bins, n_in))
        fmt = f"<{t_bins * n_in}f"
        for label, path in items:
            events = parse_nmnist_events(path)
            frames = bin_sample(events, t_bins, t_max_s, spatial_pool)
            f.write(struct.pack("<I", label))
            f.write(struct.pack(fmt, *frames))
    return len(items), n_in


def convert_nmnist(
    raw_dir: Path,
    out_dir: Path,
    t_bins: int = 20,
    spatial_pool: int = 1,
    max_train: int | None = None,
    max_test: int | None = None,
) -> dict:
    """Convert raw N-MNIST Train/Test splits with one shared time horizon."""
    train_items = collect_split_files(raw_dir / "Train", max_train)
    test_items = collect_split_files(raw_dir / "Test", max_test)
    if not train_items or not test_items:
        raise RuntimeError(
            f"Expected Train/<0..9>/*.bin and Test/<0..9>/*.bin under {raw_dir}"
        )

    # Scan BOTH splits before writing either to guarantee one shared time axis.
    train_horizon_s = scan_horizon_s(train_items)
    test_horizon_s = scan_horizon_s(test_items)
    raw_horizon_s = max(train_horizon_s, test_horizon_s)
    t_max_s = min(max(raw_horizon_s, T_MAX_FLOOR_S), T_MAX_CEILING_S)

    out_dir.mkdir(parents=True, exist_ok=True)
    n_train, n_in = write_bin_split(
        out_dir / "train.bin", train_items, t_bins, t_max_s, spatial_pool
    )
    n_test, _ = write_bin_split(
        out_dir / "test.bin", test_items, t_bins, t_max_s, spatial_pool
    )

    w = (RAW_WIDTH + spatial_pool - 1) // spatial_pool
    h = (RAW_HEIGHT + spatial_pool - 1) // spatial_pool
    meta = {
        "schema": "binnnmnist-binning-v1",
        "t_bins": t_bins,
        "n_in": n_in,
        "width": w,
        "height": h,
        "polarities": POLARITIES,
        "spatial_pool": spatial_pool,
        "t_max_s": round(t_max_s, 9),
        "train_horizon_s": round(train_horizon_s, 9),
        "test_horizon_s": round(test_horizon_s, 9),
        "bins_per_s": round(t_bins / t_max_s, 9),
        "n_train": n_train,
        "n_test": n_test,
    }
    (out_dir / "binning.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _write_synthetic_event_file(path: Path, events: list[tuple[int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    for x, y, p, t_us in events:
        b2 = ((p & 1) << 7) | ((t_us >> 16) & 0x7F)
        b3 = (t_us >> 8) & 0xFF
        b4 = t_us & 0xFF
        buf.extend((x & 0xFF, y & 0xFF, b2, b3, b4))
    path.write_bytes(bytes(buf))


def run_self_test() -> int:
    """Verify 5-byte event parsing, shared-horizon binning.json, and BINNNMNIST1 header."""
    with tempfile.TemporaryDirectory(prefix="binn_nmnist_selftest_") as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "cache"
        for digit in range(10):
            _write_synthetic_event_file(
                raw_dir / "Train" / str(digit) / "00001.bin",
                [(digit, digit, 1, 100_000), (digit + 1, digit, 0, 300_000)],
            )
            _write_synthetic_event_file(
                raw_dir / "Test" / str(digit) / "00001.bin",
                [(digit, digit, 1, 120_000), (digit + 1, digit, 0, 320_000)],
            )
        meta = convert_nmnist(raw_dir, out_dir, t_bins=12, spatial_pool=2)
        assert meta["schema"] == "binnnmnist-binning-v1"
        assert meta["n_train"] == 10 and meta["n_test"] == 10
        assert meta["train_horizon_s"] == 0.3
        assert meta["test_horizon_s"] == 0.32
        assert meta["t_max_s"] == 0.32
        assert (out_dir / "binning.json").is_file()
        for split_name in ("train.bin", "test.bin"):
            data = (out_dir / split_name).read_bytes()
            assert data[:11] == MAGIC
            n, t_bins, n_in = struct.unpack("<III", data[11:23])
            assert (n, t_bins, n_in) == (10, 12, meta["n_in"])
    print("convert_nmnist.py self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, help="Directory with Train/ and Test/")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/nmnist"),
        help="Output BINNNMNIST1 cache directory",
    )
    parser.add_argument("--t-bins", type=int, default=20, help="Number of time bins")
    parser.add_argument(
        "--spatial-pool",
        type=int,
        default=1,
        help="Spatial pooling factor (1=34x34, 2=17x17, 4=9x9)",
    )
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline converter self-test in a temporary directory",
    )
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.raw_dir is None:
        parser.error("--raw-dir is required unless --self-test is passed")
    meta = convert_nmnist(
        args.raw_dir,
        args.out_dir,
        t_bins=args.t_bins,
        spatial_pool=args.spatial_pool,
        max_train=args.max_train,
        max_test=args.max_test,
    )
    print(f"OK: wrote {args.out_dir}/train.bin, test.bin, and binning.json: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
