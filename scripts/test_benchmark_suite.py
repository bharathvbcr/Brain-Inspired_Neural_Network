#!/usr/bin/env python3
"""Unit tests for the cross-simulator benchmark suite modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np

from scripts.benchmarks.adapter_base import discover_optional_plugins
from scripts.benchmarks.fixture_io import (
    FIXTURE_MAGIC,
    FIXTURE_VERSION,
    HEADER_FMT,
    count_synaptic_deliveries,
    hash_spike_raster,
    load_fixture,
    read_spike_raster,
    write_spike_raster,
)
from scripts.benchmarks.manifest import (
    validate_manifest_for_repro,
    write_immutable_manifest,
)
from scripts.benchmarks.parity import (
    verify_binn_exact_parity,
    verify_cross_simulator_parity,
)
from scripts.benchmarks.stats import compute_spread


class TestBenchmarkSuite(unittest.TestCase):
    def test_spread_stats_median_iqr_mad(self) -> None:
        s = compute_spread([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(s.median, 3.0)
        self.assertAlmostEqual(s.iqr, 2.0)
        self.assertAlmostEqual(s.mad, 1.0)
        self.assertEqual(s.count, 5)

    def test_spike_raster_roundtrip_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spikes.spk"
            ticks = np.array([1, 1, 3, 5], dtype=np.uint64)
            cells = np.array([0, 4, 2, 7], dtype=np.uint32)
            write_spike_raster(path, ticks, cells)
            t2, c2 = read_spike_raster(path)
            np.testing.assert_array_equal(ticks, t2)
            np.testing.assert_array_equal(cells, c2)
            self.assertEqual(hash_spike_raster(ticks, cells), hash_spike_raster(t2, c2))

    def test_fixture_io_rejects_tampered_sha_and_zero_delay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "fix.bin"
            meta_path = Path(td) / "fix.meta.json"
            header = struct.pack(
                HEADER_FMT,
                FIXTURE_MAGIC,
                FIXTURE_VERSION,
                1,
                0,
                2,
                1,
                1,
                10,
                1,
                42,
                50.0,
                1e-5,
                1.0,
                1.0,
                20.0,
                0.2,
            )
            payload = (
                header
                + np.array([0, 1, 1], dtype="<u4").tobytes()
                + np.array([1], dtype="<u4").tobytes()
                + np.array([0.5], dtype="<f4").tobytes()
                + np.array([1], dtype="<u4").tobytes()
                + np.array([1], dtype="<u4").tobytes()
                + np.array([0], dtype="<u4").tobytes()
                + np.array([0], dtype="<u4").tobytes()
                + np.array([1.15], dtype="<f4").tobytes()
            )
            bin_path.write_bytes(payload)
            fix = load_fixture(bin_path)
            self.assertEqual(fix.n_cells, 2)
            self.assertEqual(fix.nnz, 1)
            self.assertEqual(
                count_synaptic_deliveries(
                    fix, np.array([1], dtype=np.uint64), np.array([0], dtype=np.uint32)
                ),
                2,
            )

            # Tampered meta SHA must fail
            meta_path.write_text(json.dumps({"fixture_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_fixture(bin_path, meta_path)

            # Zero delay must fail
            bad_payload = (
                header
                + np.array([0, 1, 1], dtype="<u4").tobytes()
                + np.array([1], dtype="<u4").tobytes()
                + np.array([0.5], dtype="<f4").tobytes()
                + np.array([0], dtype="<u4").tobytes()
                + np.array([1], dtype="<u4").tobytes()
                + np.array([0], dtype="<u4").tobytes()
                + np.array([0], dtype="<u4").tobytes()
                + np.array([1.15], dtype="<f4").tobytes()
            )
            bin_path.write_bytes(bad_payload)
            meta_path.unlink()
            with self.assertRaises(ValueError):
                load_fixture(bin_path)

    def test_parity_exact_and_cross_simulator(self) -> None:
        good_binn = {
            "track": "single_lif",
            "binn_seq": {
                "spike_raster_sha256": "abc",
                "spike_count": 10,
                "source_spikes": 10,
                "synaptic_deliveries": 100,
                "cell_updates": 100,
            },
            "binn_part": {
                "spike_raster_sha256": "abc",
                "spike_count": 10,
                "source_spikes": 10,
                "synaptic_deliveries": 100,
                "cell_updates": 100,
            },
        }
        self.assertTrue(verify_binn_exact_parity(good_binn).passed)

        bad_binn = json.loads(json.dumps(good_binn))
        bad_binn["binn_part"]["spike_raster_sha256"] = "def"
        self.assertFalse(verify_binn_exact_parity(bad_binn).passed)

        ref_t = np.array([1, 2, 3, 4, 5], dtype=np.uint64)
        ref_c = np.array([0, 1, 2, 3, 4], dtype=np.uint32)
        rep_ok = verify_cross_simulator_parity(ref_t, ref_c, ref_t, ref_c, "brian2", "single_lif")
        self.assertTrue(rep_ok.passed)
        self.assertTrue(rep_ok.exact_match)

        rep_bad = verify_cross_simulator_parity(
            ref_t, ref_c, np.array([1], dtype=np.uint64), np.array([0], dtype=np.uint32), "norse", "single_lif"
        )
        self.assertFalse(rep_bad.passed)

    def test_immutable_manifest_and_repro_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "manifest.json"
            payload = {
                "environment": {
                    "cargo_lock_sha256": "deadbeef",
                    "pip_freeze": [],
                },
                "seeds": [1, 2, 3, 4, 5],
            }
            write_immutable_manifest(mpath, payload)
            # Identical rewrite succeeds
            write_immutable_manifest(mpath, payload)
            # Differing rewrite must raise
            with self.assertRaises(RuntimeError):
                write_immutable_manifest(mpath, {"seeds": [99]})
            # Repro validation against real repo Cargo.lock must reject mismatched hash
            root = Path(__file__).resolve().parents[1]
            with self.assertRaises(RuntimeError):
                validate_manifest_for_repro(mpath, root)

    def test_optional_plugin_discovery(self) -> None:
        old = os.environ.get("BINN_BENCH_PLUGINS")
        try:
            os.environ["BINN_BENCH_PLUGINS"] = "nest=custom.nest_adapter,genn=custom.genn_adapter"
            plugins = discover_optional_plugins()
            self.assertEqual(plugins["nest"], "custom.nest_adapter")
            self.assertEqual(plugins["genn"], "custom.genn_adapter")
        finally:
            if old is None:
                os.environ.pop("BINN_BENCH_PLUGINS", None)
            else:
                os.environ["BINN_BENCH_PLUGINS"] = old


if __name__ == "__main__":
    unittest.main()
