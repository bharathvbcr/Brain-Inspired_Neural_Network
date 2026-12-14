#!/usr/bin/env python3
"""Every internal link in `results/*.md` must resolve.

# Why

The record is a citation graph. A result cites the preregistration that governs
it, a finding cites the document it withdraws, the paper cites both — and the
whole discipline of "read this only through the document that retired it"
depends on the link actually going there.

A broken link is not cosmetic here. It is a citation to a claim the reader
cannot check, in a repository whose central argument is that every claim should
be checkable.

An audit on 2026-08-23 found **one** broken link in 707: `c1-micro-1e4.md`
pointed at `../c1_mac_probe.md` when the file sits beside it. One in seven
hundred is a good ratio and this exists to keep it.

    python3 scripts/check_record_links.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

#: `[text](target)`. Anchors, mail and web links are somebody else's problem.
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
FENCED_CODE = re.compile(r"```.*?```", re.S)
INLINE_MATH = re.compile(r"(?<!\\)\$[^$\n]+\$")
EXTERNAL = ("http://", "https://", "mailto:", "#")

#: `--manifest-path <path>` or `--manifest-path=<path>` in markdown commands.
MANIFEST_PATH = re.compile(r"--manifest-path(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s`\"']+))")
EXTERNAL_MARKER = re.compile(r"\b(?:external|archived|out-of-tree)\b", re.I)


def _strip_non_prose_for_links(text: str) -> str:
    text = FENCED_CODE.sub("", text)
    return INLINE_MATH.sub("", text)


def check_corpus(root: Path) -> tuple[int, int, list[tuple[str, str, str]], list[tuple[str, int, str]]]:
    """Return (checked_links, checked_manifests, broken_links, missing_manifests)."""
    results_dir = root / "results"
    documents = sorted(results_dir.rglob("*.md"))
    readme = root / "README.md"
    if readme.is_file():
        documents.append(readme)

    broken_links: list[tuple[str, str, str]] = []
    missing_manifests: list[tuple[str, int, str]] = []
    checked_links = 0
    checked_manifests = 0

    for doc in documents:
        rel_doc = str(doc.relative_to(root))
        text = doc.read_text(errors="replace")
        for match in LINK.finditer(_strip_non_prose_for_links(text)):
            label, target = match.group(1), match.group(2)
            if target.startswith(EXTERNAL):
                continue
            checked_links += 1
            # Strip an anchor: `FILE.md#section` resolves to `FILE.md`.
            path = (doc.parent / target.split("#", 1)[0]).resolve()
            if not path.exists():
                broken_links.append((rel_doc, label, target))

        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            for match in MANIFEST_PATH.finditer(line):
                raw_target = match.group(1) or match.group(2) or match.group(3)
                # Skip absolute paths, shell variables, or placeholder templates.
                if raw_target.startswith(("/", "~", "$", "<")) or "${" in raw_target:
                    continue
                checked_manifests += 1
                prev_line = lines[idx - 2] if idx >= 2 else ""
                if EXTERNAL_MARKER.search(line) or EXTERNAL_MARKER.search(prev_line):
                    continue
                if not (root / raw_target).exists():
                    missing_manifests.append((rel_doc, idx, raw_target))

    return checked_links, checked_manifests, broken_links, missing_manifests


def main() -> int:
    documents = sorted(RESULTS.rglob("*.md"))
    if len(documents) < 100:
        print(f"only {len(documents)} documents found in results/; the scan is "
              "not looking where it thinks it is", file=sys.stderr)
        return 1

    checked_links, checked_manifests, broken_links, missing_manifests = check_corpus(ROOT)

    if checked_links < 500:
        print(f"only {checked_links} internal links found; the pattern has stopped "
              "matching and this check is not evidence", file=sys.stderr)
        return 1

    doc_count = len(documents) + (1 if (ROOT / "README.md").is_file() else 0)
    print(f"{checked_links} internal links and {checked_manifests} --manifest-path "
          f"references checked across {doc_count} documents")
    failed = False
    if broken_links:
        failed = True
        print(f"\n{len(broken_links)} broken internal links:\n")
        for name, label, target in broken_links:
            print(f"  {name}")
            print(f"      [{label}] -> {target}")
    if missing_manifests:
        failed = True
        print(f"\n{len(missing_manifests)} missing local --manifest-path targets:\n")
        for name, lineno, target in missing_manifests:
            print(f"  {name}:{lineno}")
            print(f"      --manifest-path {target}")
    if failed:
        return 1
    print("all resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
