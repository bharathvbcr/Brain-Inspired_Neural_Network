#!/usr/bin/env python3
"""Tests for the unified campaign-plan loader, required-spec validity gate,
intact temporal_audit enforcement, and AST check in find_weak_checks.py.

Run: python3 scripts/test_campaign_plan_loader.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import campaign_plan_loader as cpl  # noqa: E402
import cell_validity as cv  # noqa: E402
import find_weak_checks as fwc  # noqa: E402


def healthy_cell(**overrides) -> dict:
    payload = {
        "schema": "shd-cal-cell-v1",
        "mechanical_status": "COMPLETE",
        "non_finite_events": 0,
        "classes_predicted": 20,
        "majority_prediction": 0.11,
        "silent_fraction": 0.02,
        "saturated_fraction": 0.0,
        "accuracy": 0.78,
        "temporal_condition": "intact",
        "epoch_max_gradient_norm": [0.5, 1.1, 0.8],
    }
    payload.update(overrides)
    return payload


class RequiredSpecContractTest(unittest.TestCase):
    """`validity_problems` refuses to silently skip plan-agreement checks."""

    def test_omitting_spec_raises_value_error(self):
        with self.assertRaises(ValueError):
            cv.validity_problems(healthy_cell())

    def test_explicit_none_without_legacy_flag_raises_value_error(self):
        with self.assertRaises(ValueError):
            cv.validity_problems(healthy_cell(), None)

    def test_legacy_no_plan_opt_in_is_permitted(self):
        self.assertEqual(cv.validity_problems(healthy_cell(), legacy_no_plan=True), [])

    def test_empty_spec_passes_without_raising(self):
        self.assertEqual(cv.validity_problems(healthy_cell(), {}), [])

    def test_spec_mismatch_is_caught(self):
        problems = cv.validity_problems(
            healthy_cell(temporal_condition="intact"),
            {"temporal": "bin-shuffled"},
        )
        self.assertTrue(any("plan asked for" in p for p in problems), problems)

    def test_val_speakers_list_and_comma_string_agree(self):
        cell = healthy_cell(val_speakers="3,6")
        self.assertEqual(cv.validity_problems(cell, {"val_speakers": [3, 6]}), [])
        mismatch = cv.validity_problems(cell, {"val_speakers": [3, 7]})
        self.assertTrue(any("val_speakers" in p for p in mismatch), mismatch)


class IntactTemporalAuditTest(unittest.TestCase):
    """Intact cells carrying temporal_audit must satisfy intact invariants."""

    def test_clean_intact_audit_passes(self):
        cell = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": True,
                "relocated_fraction": 0.0,
            },
        )
        self.assertEqual(cv.validity_problems(cell, {"temporal": "intact"}), [])

    def test_corrupted_intact_audit_relocated_fraction_is_rejected(self):
        cell = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": True,
                "relocated_fraction": 0.15,
            },
        )
        problems = cv.validity_problems(cell, {"temporal": "intact"})
        self.assertTrue(any("relocated_fraction" in p for p in problems), problems)

    def test_corrupted_intact_audit_counts_not_preserved_is_rejected(self):
        cell = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": False,
                "relocated_fraction": 0.0,
            },
        )
        problems = cv.validity_problems(cell, {"temporal": "intact"})
        self.assertTrue(any("counts not preserved" in p for p in problems), problems)

    def test_corrupted_intact_hidden_permutation_is_rejected(self):
        cell = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": True,
                "relocated_fraction": 0.0,
                "hidden_permutation_relocated": 0.25,
            },
        )
        problems = cv.validity_problems(cell, {"temporal": "intact"})
        self.assertTrue(any("hidden_permutation_relocated" in p for p in problems), problems)

    def test_legacy_pre_audit_intact_cells_are_allowed_and_counted(self):
        pre_audit_absent = healthy_cell(temporal_condition="intact")
        pre_audit_zero = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 0,
                "counts_preserved": True,
                "relocated_fraction": 0.0,
            },
        )
        audited = healthy_cell(
            temporal_condition="intact",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": True,
                "relocated_fraction": 0.0,
            },
        )
        shuffled = healthy_cell(
            temporal_condition="bin-shuffled",
            temporal_audit={
                "samples": 8156,
                "counts_preserved": True,
                "relocated_fraction": 0.87,
            },
        )
        for c in (pre_audit_absent, pre_audit_zero, audited):
            self.assertEqual(cv.validity_problems(c, {"temporal": "intact"}), [])
        cells = [pre_audit_absent, pre_audit_zero, audited, shuffled]
        self.assertEqual(cv.legacy_pre_audit_intact_cells(cells), 2)
        summary = cpl.intact_audit_summary(cells)
        self.assertEqual(summary["intact_total"], 3)
        self.assertEqual(summary["intact_audited"], 1)
        self.assertEqual(summary["legacy_pre_audit_intact"], 2)


class UnifiedCampaignPlanLoaderTest(unittest.TestCase):
    """`campaign_plan_loader` binds cells to their plan entries automatically."""

    def test_load_corpus_cells_binds_plan_and_catches_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            plan = [
                {"id": "w99__ok__s1", "temporal": "intact", "numerics": "exact"},
                {"id": "w99__bad__s2", "temporal": "bin-shuffled", "numerics": "exact"},
            ]
            (corpus / "plan.json").write_text(json.dumps(plan))
            (corpus / "w99__ok__s1.json").write_text(
                json.dumps(healthy_cell(temporal_condition="intact"))
            )
            # Claimed to be shuffled in plan, actually ran intact.
            (corpus / "w99__bad__s2.json").write_text(
                json.dumps(healthy_cell(temporal_condition="intact"))
            )
            loaded = list(cpl.load_corpus_cells([corpus]))
            by_id = {path.stem: (spec, problems) for path, _, spec, problems in loaded}
            self.assertEqual(by_id["w99__ok__s1"][1], [])
            self.assertEqual(by_id["w99__ok__s1"][0]["temporal"], "intact")
            self.assertTrue(
                any("plan asked for" in p for p in by_id["w99__bad__s2"][1]),
                by_id["w99__bad__s2"][1],
            )

    def test_missing_plan_raises_unless_legacy_no_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            cell_path = corpus / "orphan__s1.json"
            cell_path.write_text(json.dumps(healthy_cell()))
            with self.assertRaises(ValueError):
                cpl.load_validated_cell(cell_path, {}, legacy_no_plan=False)
            cell, problems, spec = cpl.load_validated_cell(
                cell_path, {}, legacy_no_plan=True
            )
            self.assertIsNone(spec)
            self.assertEqual(problems, [])
            self.assertEqual(cell["accuracy"], 0.78)


class FindWeakChecksAstTest(unittest.TestCase):
    """`find_weak_checks.py` catches unbacked `validity_problems` calls via AST."""

    def test_ast_detector_flags_unbacked_and_accepts_backed_calls(self):
        src = (
            "def bad_plain(c):\n"
            "    return validity_problems(c)\n"
            "def bad_none(c):\n"
            "    return cell_validity.validity_problems(c, None)\n"
            "def bad_kw_none(c):\n"
            "    return validity_problems(c, spec=None)\n"
            "def good_pos(c, s):\n"
            "    return validity_problems(c, s)\n"
            "def good_kw(c, s):\n"
            "    return validity_problems(c, spec=s)\n"
            "def good_legacy(c):\n"
            "    return validity_problems(c, legacy_no_plan=True)\n"
        )
        findings = fwc.unbacked_validity_calls_in_source(src, "scripts/sample.py")
        names = [name for _, name, _ in findings]
        self.assertEqual(names, ["bad_plain", "bad_none", "bad_kw_none"])

    def test_strict_cli_fails_on_synthetic_unbacked_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts" / "rogue_analyser.py").write_text(
                "from cell_validity import validity_problems\n"
                "def check(c):\n"
                "    return validity_problems(c)\n"
            )
            baseline = root / "baseline.txt"
            baseline.write_text("# empty baseline\n")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "find_weak_checks.py"),
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--strict",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("unbacked-validity", proc.stdout)
            self.assertIn("scripts/rogue_analyser.py::check", proc.stdout)

    def test_strict_cli_passes_on_repository(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "find_weak_checks.py"),
                "--root",
                str(ROOT),
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
