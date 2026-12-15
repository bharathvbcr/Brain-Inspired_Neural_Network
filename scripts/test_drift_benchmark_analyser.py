#!/usr/bin/env python3
"""Unit tests for frozen `scripts/analyse_drift_benchmark.py`."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_analyser():
    spec = importlib.util.spec_from_file_location(
        "analyse_drift_benchmark", ROOT / "scripts/analyse_drift_benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def make_summary(
    suite: str,
    regime: str,
    seed: int,
    arm: str,
    mean_acc: float = 0.80,
    final_roll: float = 0.80,
    pre_acc: float = 0.85,
    post_min: float = 0.55,
    recovery_steps: float | None = 10.0,
    recovery_rate: float = 1.0,
    sparsity: float | None = 0.125,
    parity_ok: bool = True,
    degenerate: bool = False,
) -> dict:
    return {
        "kind": "summary",
        "schema": "drift-stream-v1",
        "config_hash": "drift-0000000000000001",
        "suite": suite,
        "regime": regime,
        "test_only": regime == "burst" and suite == "shd",
        "seed": seed,
        "arm": arm,
        "n_params": 256,
        "param_parity_ok": parity_ok,
        "event_work": 1000.0,
        "mean_accuracy": mean_acc,
        "final_rolling_accuracy": final_roll,
        "pre_drift_accuracy": pre_acc,
        "post_drift_min_accuracy": post_min,
        "mean_recovery_steps": recovery_steps,
        "recovery_rate": recovery_rate,
        "activity_sparsity": sparsity,
        "degenerate": degenerate,
        "verdict": "PASS",
    }


class DriftAnalyserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.mod = load_analyser()

    def tearDown(self):
        self.tmp.cleanup()

    def write_jsonl(self, name: str, records: list[dict]) -> Path:
        p = self.dir / name
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return p

    def run_cli(self, path: Path) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = self.mod.main(["--results", str(path)])
        return code, buf.getvalue()

    def test_empty_dir_returns_nothing_to_analyse(self):
        code, out = self.run_cli(self.dir)
        self.assertEqual(code, 2)
        self.assertIn("NOTHING TO ANALYSE", out)
        self.assertIn("This is not a verdict", out)

    def test_pilot_seeds_are_refused(self):
        recs = [
            make_summary("synth", "abrupt", 9001, arm)
            for arm in ("three-factor-local", "sliding-window-sgd", "continual-bptt")
        ]
        p = self.write_jsonl("pilot.jsonl", recs)
        code, out = self.run_cli(p)
        self.assertEqual(code, 1)
        self.assertIn("VOIDED / REFUSED RECORDS: 3", out)

    def test_h_drift_1_binn_win_and_loss_bars(self):
        # BINN WIN: local recovers in 6 steps vs baselines in 15 steps.
        win_recs = []
        for s in range(6010001, 6010013):
            win_recs.append(make_summary("synth", "abrupt", s, "three-factor-local", recovery_steps=6.0))
            win_recs.append(make_summary("synth", "abrupt", s, "sliding-window-sgd", recovery_steps=15.0))
            win_recs.append(make_summary("synth", "abrupt", s, "continual-bptt", recovery_steps=18.0))
        code, out = self.run_cli(self.write_jsonl("win.jsonl", win_recs))
        self.assertEqual(code, 0)
        self.assertIn("H-DRIFT-1 (synth/abrupt): BINN WIN (12/12 seeds)", out)

        # BINN LOSS: local unrecovered while baselines recover in 10 steps.
        loss_recs = []
        for s in range(6010001, 6010013):
            loss_recs.append(make_summary("synth", "abrupt", s, "three-factor-local", recovery_steps=None, recovery_rate=0.0))
            loss_recs.append(make_summary("synth", "abrupt", s, "sliding-window-sgd", recovery_steps=10.0))
            loss_recs.append(make_summary("synth", "abrupt", s, "continual-bptt", recovery_steps=12.0))
        code, out = self.run_cli(self.write_jsonl("loss.jsonl", loss_recs))
        self.assertEqual(code, 0)
        self.assertIn("H-DRIFT-1 (synth/abrupt): BINN LOSS (12/12 seeds)", out)

    def test_instrument_insensitive_reads_not_evaluable(self):
        recs = []
        for s in range(6020001, 6020013):
            for arm in ("three-factor-local", "sliding-window-sgd", "continual-bptt"):
                recs.append(make_summary("shd", "burst", s, arm, pre_acc=0.80, post_min=0.79))
        code, out = self.run_cli(self.write_jsonl("insensitive.jsonl", recs))
        self.assertEqual(code, 0)
        self.assertIn("NOT EVALUABLE", out)

    def test_param_parity_failure_voids_records(self):
        recs = []
        for s in range(6010001, 6010013):
            recs.append(make_summary("synth", "gradual", s, "three-factor-local", parity_ok=False))
            recs.append(make_summary("synth", "gradual", s, "sliding-window-sgd", parity_ok=False))
            recs.append(make_summary("synth", "gradual", s, "continual-bptt", parity_ok=False))
        code, out = self.run_cli(self.write_jsonl("parity_fail.jsonl", recs))
        self.assertEqual(code, 1)
        self.assertIn("parameter parity failed", out)


if __name__ == "__main__":
    unittest.main()
