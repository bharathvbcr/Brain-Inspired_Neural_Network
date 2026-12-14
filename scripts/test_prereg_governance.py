"""Tests for scripts/check_prereg_governance.py.

Run: python3 scripts/test_prereg_governance.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_prereg_governance as gov  # noqa: E402


class PreregGovernanceFixtureTest(unittest.TestCase):
    def test_passes_when_result_cites_attested_prereg(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "PREREG_2026-12-01_WAVE.md").write_text(
                "# Preregistration — Next Wave\n\n"
                "**Registered:** 2026-12-01, before any cells existed.\n\n"
                "- [x] Frozen seeds committed\n"
                "- [x] Frozen analyser committed\n"
            )
            (res / "RESULT_2026-12-02_WAVE.md").write_text(
                "# Result — Next Wave\n\n"
                "**Prereg:** `PREREG_2026-12-01_WAVE.md`\n"
            )
            summary, errors = gov.check_governance(res)
            self.assertEqual(errors, [])
            self.assertEqual(summary["attested_preregs"], 1)
            self.assertEqual(summary["unattested_preregs"], [])

    def test_fails_when_result_cites_draft_prereg(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "PREREG_2026-12-01_DRAFT.md").write_text(
                "# DRAFT preregistration\n\n"
                "**Status: DRAFT. Not yet attested.**\n"
            )
            (res / "RESULT_2026-12-02_DRAFT_RUN.md").write_text(
                "# Result — Draft Run\n\n"
                "**Prereg:** `PREREG_2026-12-01_DRAFT.md`\n"
            )
            _, errors = gov.check_governance(res)
            self.assertEqual(len(errors), 1)
            self.assertIn("unattested preregistration", errors[0])
            self.assertIn("DRAFT status header", errors[0])

    def test_fails_when_result_cites_prereg_with_unchecked_checklist(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "PREREG_2026-12-01_OPEN.md").write_text(
                "# Preregistration — Open Checklist\n\n"
                "**Registered:** 2026-12-01.\n\n"
                "- [x] Frozen seeds\n"
                "- [ ] Frozen analyser committed\n"
            )
            (res / "RESULT_2026-12-02_OPEN_RUN.md").write_text(
                "# Result — Open Run\n\n"
                "**Prereg:** `PREREG_2026-12-01_OPEN.md`\n"
            )
            _, errors = gov.check_governance(res)
            self.assertEqual(len(errors), 1)
            self.assertIn("unchecked checklist", errors[0])

    def test_fails_when_result_omits_prereg_and_exploratory_waiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "RESULT_2026-12-02_UNREGISTERED.md").write_text(
                "# Result — Confirmatory Claim Without Prereg\n\n"
                "**Date:** 2026-12-02\n\n"
                "We ran 20 seeds and got 0.99.\n"
            )
            _, errors = gov.check_governance(res)
            self.assertEqual(len(errors), 1)
            self.assertIn("cites no attested PREREG_*.md", errors[0])

    def test_passes_when_result_carries_explicit_exploratory_waiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "RESULT_2026-12-02_EXPLORATORY.md").write_text(
                "# Result — Sensitivity Probe\n\n"
                "**Status:** exploratory sensitivity sweep — not preregistered.\n"
            )
            _, errors = gov.check_governance(res)
            self.assertEqual(errors, [])


class PreregGovernanceCorpusTest(unittest.TestCase):
    def test_real_corpus_passes_and_identifies_november_unattested_drafts(self):
        summary, errors = gov.check_governance(ROOT / "results")
        self.assertEqual(errors, [], f"unexpected governance violations: {errors}")
        self.assertGreaterEqual(summary["results"], 45)
        self.assertGreaterEqual(summary["preregs"], 50)
        self.assertIn(
            "PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md",
            summary["unattested_preregs"],
        )
        self.assertIn(
            "PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md",
            summary["unattested_preregs"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
