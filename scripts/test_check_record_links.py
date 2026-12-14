"""Tests for scripts/check_record_links.py.

Covers broken internal markdown links and missing local `--manifest-path`
targets across `results/` and `README.md`, as well as external/archived
annotations.

Run: python3 scripts/test_check_record_links.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_record_links as links  # noqa: E402


class CheckRecordLinksTest(unittest.TestCase):
    def test_detects_broken_internal_link_in_results_and_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            (root / "results" / "ok.md").write_text("# OK\n")
            (root / "results" / "a.md").write_text(
                "See [good](ok.md) and [bad](missing.md).\n"
            )
            (root / "README.md").write_text(
                "See [doc](results/ok.md) and [broken](results/nope.md).\n"
            )
            checked_links, _, broken_links, missing_manifests = links.check_corpus(root)
            self.assertEqual(checked_links, 4)
            self.assertEqual(len(broken_links), 2)
            self.assertEqual(missing_manifests, [])
            targets = {t for _, _, t in broken_links}
            self.assertEqual(targets, {"missing.md", "results/nope.md"})

    def test_detects_missing_local_manifest_path_and_allows_existing_or_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            (root / "crate_ok").mkdir()
            (root / "crate_ok" / "Cargo.toml").write_text("[package]\nname = 'ok'\n")
            (root / "results" / "probe.md").write_text(
                "```bash\n"
                "cargo test --manifest-path crate_ok/Cargo.toml\n"
                "cargo run --manifest-path scratch/missing/Cargo.toml\n"
                "cargo run --manifest-path scratch/archived/Cargo.toml  # external/archived\n"
                "```\n"
            )
            (root / "README.md").write_text(
                "cargo clippy --manifest-path nope/Cargo.toml\n"
            )
            _, checked_manifests, broken_links, missing_manifests = links.check_corpus(root)
            self.assertEqual(broken_links, [])
            self.assertEqual(checked_manifests, 4)
            self.assertEqual(len(missing_manifests), 2)
            missing_targets = {t for _, _, t in missing_manifests}
            self.assertEqual(
                missing_targets,
                {"scratch/missing/Cargo.toml", "nope/Cargo.toml"},
            )

    def test_real_corpus_passes(self):
        checked_links, checked_manifests, broken_links, missing_manifests = links.check_corpus(ROOT)
        self.assertGreaterEqual(checked_links, 500)
        self.assertGreaterEqual(checked_manifests, 2)
        self.assertEqual(broken_links, [])
        self.assertEqual(missing_manifests, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
