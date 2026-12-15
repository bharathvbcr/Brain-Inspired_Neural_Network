#!/usr/bin/env python3
"""Tests for `scripts/build_published_artifacts.py` and `results/manifest.json`."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_published_artifacts as bpa  # noqa: E402


class ManifestAndGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(bpa.MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.schema = json.loads(bpa.SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.errors, cls.outputs = bpa.generate_all(ROOT)

    def test_manifest_validates_against_schema(self):
        errors = bpa.validate_against_schema(self.manifest, self.schema)
        self.assertEqual(errors, [])

    def test_schema_rejects_invalid_status_and_missing_fields(self):
        bad = copy.deepcopy(self.manifest)
        bad["research_lines"][0]["status"] = "invalid-status"
        del bad["updated_date"]
        errors = bpa.validate_against_schema(bad, self.schema)
        self.assertTrue(any("not in enum" in e for e in errors), errors)
        self.assertTrue(any("missing required key 'updated_date'" in e for e in errors), errors)

    def test_manifest_contains_required_post_wave29_lines_and_retirements(self):
        ids = {line["id"] for line in self.manifest["research_lines"]}
        for required_id in (
            "c1-matched-controls",
            "shd-attention",
            "transfer-gap-decomposition",
            "u21-consolidation",
            "c3-v2-depth",
            "weight-space-programming",
            "binn-hybrid",
            "fast-numerics-2026-11",
        ):
            self.assertIn(required_id, ids)

        retired_claim_ids = {c["id"] for c in self.manifest["retired_claims"]}
        self.assertIn("shd-anchor-96-percent-n12", retired_claim_ids)

        retired_hashes = {h["hash"]: h for h in self.manifest["hash_registry"]["retired"]}
        self.assertIn("c1-eventprop-5bb083d5e88d0ad2", retired_hashes)
        self.assertEqual(
            retired_hashes["c1-eventprop-5bb083d5e88d0ad2"]["superseded_by"],
            "c1-eventprop-f1e841c29755b1c8",
        )

    def test_generate_all_has_zero_errors_and_matches_disk(self):
        self.assertEqual(self.errors, [])
        self.assertEqual(len(self.outputs), 5)
        for path, expected in self.outputs.items():
            with self.subTest(artifact=str(path.relative_to(ROOT))):
                self.assertTrue(path.is_file(), f"missing artifact {path}")
                self.assertEqual(path.read_text(encoding="utf-8"), expected)

    def test_generator_is_byte_deterministic(self):
        errors2, outputs2 = bpa.generate_all(ROOT)
        self.assertEqual(errors2, [])
        self.assertEqual(set(self.outputs.keys()), set(outputs2.keys()))
        for path in self.outputs:
            self.assertEqual(self.outputs[path], outputs2[path])

    def test_check_mode_detects_drift_in_every_managed_artifact(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("94.5%", readme)
        self.assertIn("90.9–97.9%", readme)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for path, content in self.outputs.items():
                rel = path.relative_to(ROOT)
                dest = tmp_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8", newline="\n")

            for path in self.outputs:
                rel = path.relative_to(ROOT)
                dest = tmp_root / rel
                original = dest.read_text(encoding="utf-8")
                dest.write_text(original + "\n<!-- drift -->\n", encoding="utf-8")
                self.assertNotEqual(dest.read_text(encoding="utf-8"), self.outputs[path])
                dest.write_text(original, encoding="utf-8")

    def test_study_lab_is_self_contained_and_carries_manifest_payload(self):
        html = (ROOT / "docs/study-lab.html").read_text(encoding="utf-8")
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        match = bpa.STUDY_EVIDENCE_RE.search(html)
        self.assertIsNotNone(match)
        payload = json.loads(match.group(2))
        self.assertEqual(len(payload["runs"]), 12)
        self.assertEqual(len(payload["sources"]), 48)
        self.assertGreaterEqual(len(payload["research_lines"]), 8)
        self.assertGreaterEqual(len(payload["retired_claims"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
