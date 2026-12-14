#!/usr/bin/env python3
"""Verify preregistration governance across `results/PREREG_*.md` and `results/RESULT_*.md`.

# Rules enforced

1. Every `PREREG_*.md` is classified as **attested** or **unattested**:
   - A `PREREG_*.md` with a `DRAFT` status header in its first 15 lines is
     unattested.
   - A `PREREG_*.md` with any unchecked Markdown checklist box (`- [ ]`) is
     unattested (pre-commit checklist incomplete).
2. Every `RESULT_*.md` must either:
   - Cite one or more attested, existing `PREREG_*.md` files (and NEVER cite
     an unattested `PREREG_*.md` as its governing preregistration), OR
   - Cite a governing `AMENDMENT_*.md` that exists in `results/`, OR
   - Carry an explicit exploratory waiver in its header block (first 15 lines), OR
   - Be a defect/audit withdrawal discharge (explicitly discharging `TODO_*` /
     `AUDIT_*` and withdrawing a prior PASS or reporting `INVALID_HARNESS`).

Usage:
    python3 scripts/check_prereg_governance.py
    python3 scripts/check_prereg_governance.py --results-dir path/to/results
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

DRAFT_STATUS = re.compile(
    r"^>?\s*(?:#{1,3}\s+DRAFT\b|\*\*Status:?\s*\*?\*?\s*DRAFT\b|Status:\s*DRAFT\b)",
    re.M | re.I,
)
UNCHECKED_BOX = re.compile(r"^\s*-\s*\[\s\]", re.M)
PREREG_REF = re.compile(r"\b(PREREG_[A-Za-z0-9_.-]+\.md)\b")
AMENDMENT_REF = re.compile(r"\b(AMENDMENT_[A-Za-z0-9_.-]+\.md)\b")
EXPLORATORY_WAIVER = re.compile(
    r"\b(?:exploratory|not\s+preregistered|unpreregistered|no\s+preregistered\s+threshold|"
    r"exploratory\s+waiver|post-hoc)\b",
    re.I,
)
DISCHARGE_HEADER = re.compile(
    r"\*\*(?:Discharges|Closes):\*\*.*(?:TODO_|AUDIT_)",
    re.I,
)


def inspect_prereg(path: Path) -> dict:
    """Inspect a single PREREG_*.md file for draft status and unchecked boxes."""
    text = path.read_text(errors="replace")
    head = "\n".join(text.splitlines()[:15])
    is_draft = bool(DRAFT_STATUS.search(head))
    unchecked_count = len(UNCHECKED_BOX.findall(text))
    reasons: list[str] = []
    if is_draft:
        reasons.append("DRAFT status header")
    if unchecked_count > 0:
        reasons.append(f"{unchecked_count} unchecked checklist item(s)")
    return {
        "name": path.name,
        "draft": is_draft,
        "unchecked": unchecked_count,
        "attested": not (is_draft or unchecked_count > 0),
        "reasons": reasons,
    }


def check_governance(results_dir: Path) -> tuple[dict, list[str]]:
    """Run preregistration governance checks on `results_dir`.

    Returns (summary_dict, list_of_error_messages).
    """
    prereg_paths = sorted(results_dir.glob("PREREG_*.md"))
    result_paths = sorted(results_dir.glob("RESULT_*.md"))

    preregs = {p.name: inspect_prereg(p) for p in prereg_paths}
    errors: list[str] = []

    for res_path in result_paths:
        text = res_path.read_text(errors="replace")
        head = "\n".join(text.splitlines()[:15])
        cited_preregs = sorted(set(PREREG_REF.findall(text)))

        if cited_preregs:
            for prereg_name in cited_preregs:
                if prereg_name not in preregs:
                    errors.append(
                        f"{res_path.name}: cites missing preregistration {prereg_name}"
                    )
                    continue
                info = preregs[prereg_name]
                if not info["attested"]:
                    why = ", ".join(info["reasons"])
                    errors.append(
                        f"{res_path.name}: cites unattested preregistration "
                        f"{prereg_name} ({why})"
                    )
            continue

        # No PREREG_*.md cited: check for governing AMENDMENT, exploratory waiver,
        # or defect/audit withdrawal discharge.
        cited_amendments = sorted(set(AMENDMENT_REF.findall(head)))
        if any((results_dir / name).is_file() for name in cited_amendments):
            continue
        if EXPLORATORY_WAIVER.search(head):
            continue
        if DISCHARGE_HEADER.search(head):
            continue

        errors.append(
            f"{res_path.name}: cites no attested PREREG_*.md (or governing AMENDMENT_*.md) "
            "and carries no explicit exploratory waiver in its header"
        )

    unattested = sorted(name for name, info in preregs.items() if not info["attested"])
    summary = {
        "preregs": len(preregs),
        "attested_preregs": len(preregs) - len(unattested),
        "unattested_preregs": unattested,
        "results": len(result_paths),
    }
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS,
        help="Directory containing PREREG_*.md and RESULT_*.md records",
    )
    args = parser.parse_args()

    summary, errors = check_governance(args.results_dir)
    print(
        f"prereg governance: checked {summary['results']} RESULT_*.md against "
        f"{summary['preregs']} PREREG_*.md "
        f"({summary['attested_preregs']} attested, "
        f"{len(summary['unattested_preregs'])} unattested)"
    )
    if summary["unattested_preregs"]:
        for name in summary["unattested_preregs"]:
            print(f"  [unattested] {name}")

    if errors:
        print(f"\n{len(errors)} governance violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("prereg governance ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
