#!/usr/bin/env python3
"""Tests for `scripts/sync_claim_ledger.py` and `claims/ledger.toml`.

Verifies both the live repository corpus and negative governance failure modes
using isolated temporary git repositories so every CI gate failure path is
tested directly.

Run: python3 scripts/test_sync_claim_ledger.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import sync_claim_ledger as scl  # noqa: E402

EIGHT_RETIRED_REPORTS = [
    "results/deep_snn_results.md",
    "results/track_b_results.md",
    "results/c1_match.md",
    "results/c1_dfa.md",
    "results/c1_rl.md",
    "results/c1_eventprop.md",
    "results/live_transfer_results.md",
    "results/live_transfer_rescue_v132.md",
]


def _init_temp_repo(tmp: Path) -> tuple[Path, str]:
    """Create a minimal git repo with one attested commit and required files."""
    repo = tmp / "repo"
    (repo / "claims").mkdir(parents=True)
    (repo / "results").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)

    (repo / "results" / "PREREG_ATTESTED.md").write_text(
        "# Preregistration: Attested Study\n\n"
        "### Before the commit\n"
        "- [x] Analyser committed.\n",
        encoding="utf-8",
    )
    (repo / "results" / "PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md").write_text(
        "# Preregistration: Delays\n\n**Status: DRAFT. Not yet attested.**\n\n"
        "### Before the commit\n- [ ] Analyser committed.\n",
        encoding="utf-8",
    )
    (repo / "results" / "PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md").write_text(
        "# DRAFT preregistration: Bridge\n\n**Status: DRAFT, 2026-11-11.**\n\n"
        "Before the commit:\n- [ ] Launcher logs OS build.\n",
        encoding="utf-8",
    )
    (repo / "results" / "RESULT_NEW.md").write_text("# New Result\n\nVerified.\n", encoding="utf-8")
    (repo / "results" / "old_report.md").write_text(
        "# Old Report\n\nHistorical body line that must never be deleted.\n",
        encoding="utf-8",
    )
    (repo / "scripts" / "analyser.py").write_text("# stub analyser\n", encoding="utf-8")
    (repo / "README.md").write_text(
        "# Repo\n\n<!-- BEGIN LEDGER -->\nplaceholder\n<!-- END LEDGER -->\n\nFooter.\n",
        encoding="utf-8",
    )

    subprocess.run(
        ["git", "-C", str(repo), "init", "-q"],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test User"],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "add", "."],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        text=True,
    ).strip()
    return repo, sha


def _base_ledger_toml(
    sha: str,
    *,
    claim_ci: str = "95% CI [0.91, 0.98]",
    claim_prereg: str = "p_attested",
    claim_produced_by: str = "scripts/analyser.py",
    prereg_status: str = "attested",
    prereg_attested_by: str | None = None,
    nov_status: str = "draft",
    nov_attested_by: str = "",
    old_claim_status: str = "retired",
) -> str:
    att = sha if prereg_attested_by is None else prereg_attested_by
    return f"""[meta]
schema_version = 1
generated_readme = "README.md"
generated_index = "results/INDEX.md"

[[preregistrations]]
id = "p_attested"
track = "main"
title = "Attested study"
path = "results/PREREG_ATTESTED.md"
status = "{prereg_status}"
attested_by = "{att}"
verified_by = ["scripts/analyser.py"]

[[preregistrations]]
id = "p_g2"
track = "g2_controls"
title = "G2 controls"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_g3"
track = "g3_controls"
title = "G3 controls"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_g4"
track = "g4_controls"
title = "G4 controls"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_g5"
track = "g5_controls"
title = "G5 controls"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_u21"
track = "u21_spiking_controls"
title = "U21 spiking controls"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_wsp"
track = "wsp_next_wave"
title = "WSP next wave"
path = ""
status = "draft"
attested_by = ""

[[preregistrations]]
id = "p_nov8"
track = "shd_delays"
title = "Nov 8 delays"
path = "results/PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md"
status = "{nov_status}"
attested_by = "{nov_attested_by}"

[[preregistrations]]
id = "p_nov11"
track = "shd_fast_numerics"
title = "Nov 11 bridge"
path = "results/PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md"
status = "draft"
attested_by = ""

[[reports]]
id = "rep_old"
path = "results/old_report.md"
status = "retired"
produced_by = "scripts/analyser.py"
retirement_kind = "SUPERSEDED"
retirement_date = "2026-08-25"
superseded_by = "RESULT_NEW.md"
retirement_reason = "replaced by newer rerun."

[[reports]]
id = "rep_new"
path = "results/RESULT_NEW.md"
status = "live"
produced_by = "scripts/analyser.py"
supersedes = ["rep_old"]

[[claims]]
id = "c_old"
track = "main"
title = "Old Claim"
status = "{old_claim_status}"
readme_section = "none"
metric = "0.96"
ci = "none"
sample_size = "n=12"
summary = "Old claim."
report = "rep_old"
preregistration = ""
produced_by = "scripts/analyser.py"
verified_by = ["scripts/analyser.py"]

[[claims]]
id = "c_new"
track = "main"
title = "New Claim"
status = "confirmatory"
readme_section = "confirmatory"
metric = "94.5%"
ci = "{claim_ci}"
sample_size = "n=32"
summary = "New verified claim."
report = "rep_new"
preregistration = "{claim_prereg}"
produced_by = "{claim_produced_by}"
verified_by = ["scripts/analyser.py"]
verify_command = "python3 scripts/analyser.py"
supersedes = ["c_old"]
"""


class LiveCorpusLedgerTest(unittest.TestCase):
    """Verify the real repository ledger, banners, INDEX.md, and README.md."""

    def test_live_repository_check_passes(self):
        rc = scl.sync_or_check(ROOT, check=True)
        self.assertEqual(rc, 0, "sync_claim_ledger.py --check failed on the live repository")

    def test_all_eight_retired_reports_preserved_with_banners_and_indexed_retired(self):
        index_text = (ROOT / "results" / "INDEX.md").read_text(encoding="utf-8")
        for rel in EIGHT_RETIRED_REPORTS:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"retired report was deleted or missing: {rel}")
            text = path.read_text(encoding="utf-8")
            self.assertIn(scl.BEGIN_BANNER, text, f"missing retirement banner marker in {rel}")
            self.assertIn(scl.END_BANNER, text, f"missing end retirement banner marker in {rel}")
            name = path.name
            self.assertIn(
                f"[{name}]({name}) **[retired]**",
                index_text,
                f"retired report {rel} is not marked **[retired]** in results/INDEX.md",
            )

    def test_readme_replaces_retired_96pct_and_quarantines_exploratory_claims(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        start = readme.index(scl.BEGIN_LEDGER)
        end = readme.index(scl.END_LEDGER) + len(scl.END_LEDGER)
        block = readme[start:end]

        self.assertNotIn("about 96%", block)
        self.assertIn("94.5%", block)
        self.assertIn("90.9%–97.9%", block)
        self.assertIn("Exploratory & Unpreregistered Findings (Quarantined)", block)
        self.assertIn("results/WEIGHT_SPACE_PROGRAMMING.md", block)
        self.assertIn("results/u21_consolidation.md", block)
        self.assertIn("`EXPLORATORY`", block)


class GovernanceGateFailureModesTest(unittest.TestCase):
    """Verify that every required CI gate failure mode causes a non-zero exit."""

    def test_sync_then_check_succeeds_and_preserves_old_report_body(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(_base_ledger_toml(sha), encoding="utf-8")

            self.assertEqual(scl.sync_or_check(repo, check=False), 0)
            self.assertEqual(scl.sync_or_check(repo, check=True), 0)
            # Idempotent second sync
            self.assertEqual(scl.sync_or_check(repo, check=False), 0)
            old_text = (repo / "results" / "old_report.md").read_text(encoding="utf-8")
            self.assertIn("Historical body line that must never be deleted.", old_text)
            self.assertIn("SUPERSEDED 2026-08-25", old_text)

    def test_fails_when_confirmatory_claim_lacks_ci(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, claim_ci=""), encoding="utf-8"
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(any("confidence interval" in e for e in errors), f"unexpected errors: {errors}")

    def test_fails_when_confirmatory_claim_cites_draft_preregistration(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, claim_prereg="p_nov8"), encoding="utf-8"
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(any("non-attested (draft)" in e for e in errors), f"unexpected errors: {errors}")

    def test_fails_when_attested_preregistration_has_invalid_commit_sha(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, prereg_attested_by="deadbeef1234567890"), encoding="utf-8"
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(any("unknown git commit SHA" in e for e in errors), f"unexpected errors: {errors}")

    def test_fails_when_draft_with_unchecked_items_is_promoted_to_attested(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, nov_status="attested", nov_attested_by=sha),
                encoding="utf-8",
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(any("DRAFT header" in e for e in errors), f"unexpected errors: {errors}")
            self.assertTrue(
                any("unchecked pre-commit checklist items" in e for e in errors),
                f"unexpected errors: {errors}",
            )

    def test_fails_when_produced_by_manifest_path_is_missing(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, claim_produced_by="scratch/binn_wsp_probe/Cargo.toml"),
                encoding="utf-8",
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(
                any("produced_by manifest path does not exist" in e for e in errors),
                f"unexpected errors: {errors}",
            )

    def test_fails_when_readme_or_index_drifts_from_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(_base_ledger_toml(sha), encoding="utf-8")
            self.assertEqual(scl.sync_or_check(repo, check=False), 0)

            # Mutate README inside ledger block
            readme = (repo / "README.md").read_text(encoding="utf-8")
            (repo / "README.md").write_text(readme.replace("94.5%", "96.0%"), encoding="utf-8")
            self.assertEqual(scl.sync_or_check(repo, check=True), 1)

            # Re-sync and mutate INDEX.md
            self.assertEqual(scl.sync_or_check(repo, check=False), 0)
            (repo / "results" / "INDEX.md").write_text("# stale\n", encoding="utf-8")
            self.assertEqual(scl.sync_or_check(repo, check=True), 1)

    def test_fails_when_superseded_claim_is_not_retired(self):
        with tempfile.TemporaryDirectory() as td:
            repo, sha = _init_temp_repo(Path(td))
            (repo / "claims" / "ledger.toml").write_text(
                _base_ledger_toml(sha, old_claim_status="exploratory"), encoding="utf-8"
            )
            errors = scl.validate_ledger(repo, scl.load_ledger(repo / "claims" / "ledger.toml"))
            self.assertTrue(
                any("is superseded by a newer claim but its status is not 'retired'" in e for e in errors),
                f"unexpected errors: {errors}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
