#!/usr/bin/env python3
"""Validate and synchronize the BINN claim provenance ledger (`claims/ledger.toml`).

This script is the single authority for:
  1. Validating the immutable provenance graph (`preregistrations`, `reports`,
     `claims` and directed edges `attested_by`, `produced_by`, `supersedes`,
     `verified_by`).
  2. Enforcing next-wave preregistration governance (G2-G5 controls, spiking
     U21 controls, Weight-Space Programming, and November 2026 SHD drafts must
     remain `draft` until pre-commit checklists are complete and git-attested).
  3. Preserving all historical reports on disk while synchronizing top-of-file
     retirement banners (`<!-- BEGIN RETIREMENT BANNER -->` /
     `<!-- END RETIREMENT BANNER -->`) on every `status = "retired"` report.
  4. Regenerating `results/INDEX.md` (via `scripts/build_results_index.py`) and
     the `<!-- BEGIN LEDGER -->` / `<!-- END LEDGER -->` headline block in
     `README.md`.

Usage:
    python3 scripts/sync_claim_ledger.py            # validate and write synced outputs
    python3 scripts/sync_claim_ledger.py --check    # validate and fail if anything is out of sync
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SCRIPTS_DIR.parent

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_results_index  # noqa: E402

BEGIN_LEDGER = "<!-- BEGIN LEDGER -->"
END_LEDGER = "<!-- END LEDGER -->"
BEGIN_BANNER = "<!-- BEGIN RETIREMENT BANNER -->"
END_BANNER = "<!-- END RETIREMENT BANNER -->"

VALID_PREREG_STATUSES = {"attested", "draft"}
VALID_REPORT_STATUSES = {"live", "retired", "exploratory"}
VALID_CLAIM_STATUSES = {"confirmatory", "exploratory", "retired"}
VALID_README_SECTIONS = {"confirmatory", "exploratory", "none"}

# Next-wave governance tracks that must be registered in claims/ledger.toml.
REQUIRED_NEXT_WAVE_TRACKS = {
    "g2_controls",
    "g3_controls",
    "g4_controls",
    "g5_controls",
    "u21_spiking_controls",
    "wsp_next_wave",
}
REQUIRED_NEXT_WAVE_PREREG_PATHS = {
    "results/PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md",
    "results/PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md",
}

DRAFT_HEADER_RE = re.compile(r"^\s*\*\*Status:\s*DRAFT\b|^#\s*DRAFT\b", re.I | re.M)
UNCHECKED_ITEM_RE = re.compile(r"^\s*-\s*\[\s\]\s+", re.M)
PRECOMMIT_HEADING_RE = re.compile(r"^#{2,3}\s+.*before\s+the\s+commit|^before\s+the\s+commit\s*:", re.I)
SECTION_HEADING_RE = re.compile(r"^#{1,3}\s+")


def git_commit_exists(root: Path, sha: str) -> bool:
    """Return True if `sha` is a valid commit object in the repository at `root`."""
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        return False
    res = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{sha}^{{commit}}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def has_unchecked_precommit_items(text: str) -> bool:
    """Detect unchecked `- [ ]` items in a preregistration's pre-commit checklist."""
    lines = text.splitlines()
    in_precommit = False
    found_precommit_section = False
    for line in lines:
        if PRECOMMIT_HEADING_RE.search(line.strip()):
            in_precommit = True
            found_precommit_section = True
            continue
        if in_precommit:
            if SECTION_HEADING_RE.match(line) and not PRECOMMIT_HEADING_RE.search(line.strip()):
                in_precommit = False
                continue
            if line.strip().lower().startswith("after the series:"):
                in_precommit = False
                continue
            if UNCHECKED_ITEM_RE.match(line):
                return True
    if not found_precommit_section:
        return False
    return False


def has_draft_header(text: str) -> bool:
    """Return True if the first 15 lines of a preregistration mark it as DRAFT."""
    header = "\n".join(text.splitlines()[:15])
    return bool(DRAFT_HEADER_RE.search(header))


def detect_cycles(edges: dict[str, list[str]], label: str) -> list[str]:
    """Detect directed cycles using 3-color DFS."""
    errors: list[str] = []
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in edges.get(node, []):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                cycle = " -> ".join(trail[trail.index(nxt) :] + [nxt])
                errors.append(f"{label} cycle detected: {cycle}")
            elif nxt_state == 0 and nxt in edges:
                dfs(nxt, trail + [nxt])
        state[node] = 2

    for node in sorted(edges):
        if state.get(node, 0) == 0:
            dfs(node, [node])
    return errors


def load_ledger(ledger_path: Path) -> dict[str, Any]:
    """Load and parse `claims/ledger.toml` using stdlib `tomllib`."""
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Ledger file not found: {ledger_path}")
    return tomllib.loads(ledger_path.read_text(encoding="utf-8"))


def ledger_digest(ledger_path: Path) -> str:
    """Compute a short deterministic SHA-256 digest of `claims/ledger.toml`."""
    return hashlib.sha256(ledger_path.read_bytes()).hexdigest()[:12]


def validate_ledger(root: Path, ledger: dict[str, Any]) -> list[str]:
    """Validate the entire provenance graph and governance invariants."""
    errors: list[str] = []

    preregs_list = ledger.get("preregistrations", [])
    reports_list = ledger.get("reports", [])
    claims_list = ledger.get("claims", [])

    if not isinstance(preregs_list, list) or not isinstance(reports_list, list) or not isinstance(claims_list, list):
        return ["claims/ledger.toml must define list tables for preregistrations, reports, and claims"]

    preregs: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}
    claims: dict[str, dict[str, Any]] = {}

    for kind, items, target in (
        ("preregistration", preregs_list, preregs),
        ("report", reports_list, reports),
        ("claim", claims_list, claims),
    ):
        for item in items:
            node_id = item.get("id", "")
            if not node_id or not isinstance(node_id, str):
                errors.append(f"{kind} entry missing string 'id'")
                continue
            if node_id in target:
                errors.append(f"duplicate {kind} id: {node_id}")
                continue
            target[node_id] = item

    # 1. Validate preregistrations & next-wave governance
    seen_tracks: set[str] = set()
    seen_prereg_paths: set[str] = set()
    for pid, p in preregs.items():
        status = p.get("status", "")
        if status not in VALID_PREREG_STATUSES:
            errors.append(f"preregistration '{pid}' has invalid status '{status}'")
        track = p.get("track", "")
        if track:
            seen_tracks.add(track)
        rel_path = p.get("path", "")
        if rel_path:
            seen_prereg_paths.add(rel_path)
            full_path = root / rel_path
            if not full_path.is_file():
                errors.append(f"preregistration '{pid}' path does not exist: {rel_path}")
        for vpath in p.get("verified_by", []):
            if vpath and not (root / vpath).exists():
                errors.append(f"preregistration '{pid}' verified_by path missing: {vpath}")

        attested_by = p.get("attested_by", "")
        if status == "attested":
            if not rel_path:
                errors.append(f"attested preregistration '{pid}' must specify a non-empty 'path'")
            if not attested_by:
                errors.append(f"attested preregistration '{pid}' is missing 'attested_by' commit SHA")
            elif not git_commit_exists(root, attested_by):
                errors.append(f"attested preregistration '{pid}' has unknown git commit SHA: {attested_by}")
            if rel_path and (root / rel_path).is_file():
                doc_text = (root / rel_path).read_text(encoding="utf-8", errors="replace")
                if has_draft_header(doc_text):
                    errors.append(
                        f"preregistration '{pid}' is marked 'attested' but {rel_path} still carries a DRAFT header"
                    )
                if has_unchecked_precommit_items(doc_text):
                    errors.append(
                        f"preregistration '{pid}' is marked 'attested' but {rel_path} has unchecked pre-commit checklist items"
                    )

    for req_track in sorted(REQUIRED_NEXT_WAVE_TRACKS):
        if req_track not in seen_tracks:
            errors.append(f"missing required next-wave preregistration entry for track '{req_track}'")
    for req_path in sorted(REQUIRED_NEXT_WAVE_PREREG_PATHS):
        if req_path not in seen_prereg_paths:
            errors.append(f"missing required November SHD preregistration entry for '{req_path}'")

    # 2. Validate reports & supersedes DAG
    report_edges: dict[str, list[str]] = {}
    superseded_report_ids: set[str] = set()
    for rid, r in reports.items():
        status = r.get("status", "")
        if status not in VALID_REPORT_STATUSES:
            errors.append(f"report '{rid}' has invalid status '{status}'")
        rel_path = r.get("path", "")
        if not rel_path or not (root / rel_path).is_file():
            errors.append(f"report '{rid}' path does not exist on disk: {rel_path}")
        produced_by = r.get("produced_by", "")
        if produced_by and not (root / produced_by).exists():
            errors.append(f"report '{rid}' produced_by manifest path does not exist: {produced_by}")
        supersedes = r.get("supersedes", [])
        report_edges[rid] = list(supersedes)
        for old_rid in supersedes:
            if old_rid not in reports:
                errors.append(f"report '{rid}' supersedes unknown report id '{old_rid}'")
            else:
                superseded_report_ids.add(old_rid)
        if status == "retired":
            kind = r.get("retirement_kind", "")
            if kind not in {"WITHDRAWN", "SUPERSEDED"}:
                errors.append(f"retired report '{rid}' must set retirement_kind to WITHDRAWN or SUPERSEDED")
            if not r.get("retirement_date"):
                errors.append(f"retired report '{rid}' must set retirement_date")
            sup_target = r.get("superseded_by", "")
            if not sup_target:
                errors.append(f"retired report '{rid}' must set superseded_by")
            elif not (root / "results" / sup_target).is_file():
                errors.append(f"retired report '{rid}' superseded_by target does not exist: results/{sup_target}")
            if not r.get("retirement_reason"):
                errors.append(f"retired report '{rid}' must set retirement_reason")

    errors.extend(detect_cycles(report_edges, "report supersedes"))
    for old_rid in sorted(superseded_report_ids):
        if reports[old_rid].get("status") != "retired":
            errors.append(f"report '{old_rid}' is superseded by another report but its status is not 'retired'")

    # 3. Validate claims & supersedes DAG
    claim_edges: dict[str, list[str]] = {}
    superseded_claim_ids: set[str] = set()
    for cid, c in claims.items():
        status = c.get("status", "")
        if status not in VALID_CLAIM_STATUSES:
            errors.append(f"claim '{cid}' has invalid status '{status}'")
        readme_section = c.get("readme_section", "none")
        if readme_section not in VALID_README_SECTIONS:
            errors.append(f"claim '{cid}' has invalid readme_section '{readme_section}'")

        rep_id = c.get("report", "")
        if not rep_id or rep_id not in reports:
            errors.append(f"claim '{cid}' references unknown report '{rep_id}'")

        produced_by = c.get("produced_by", "")
        if produced_by and not (root / produced_by).exists():
            errors.append(f"claim '{cid}' produced_by manifest path does not exist: {produced_by}")

        for vpath in c.get("verified_by", []):
            if vpath and not (root / vpath).exists():
                errors.append(f"claim '{cid}' verified_by path does not exist: {vpath}")

        prereg_id = c.get("preregistration", "")
        if prereg_id and prereg_id not in preregs:
            errors.append(f"claim '{cid}' references unknown preregistration '{prereg_id}'")

        supersedes = c.get("supersedes", [])
        claim_edges[cid] = list(supersedes)
        for old_cid in supersedes:
            if old_cid not in claims:
                errors.append(f"claim '{cid}' supersedes unknown claim id '{old_cid}'")
            else:
                superseded_claim_ids.add(old_cid)

        if status == "confirmatory":
            if not c.get("ci", "").strip():
                errors.append(f"confirmatory claim '{cid}' is missing a confidence interval ('ci')")
            if not produced_by:
                errors.append(f"confirmatory claim '{cid}' is missing 'produced_by' manifest path")
            if not prereg_id or prereg_id not in preregs:
                errors.append(f"confirmatory claim '{cid}' must reference an attested preregistration")
            else:
                pnode = preregs[prereg_id]
                if pnode.get("status") != "attested":
                    errors.append(
                        f"confirmatory claim '{cid}' cites non-attested ({pnode.get('status')}) preregistration '{prereg_id}'"
                    )
                if not pnode.get("attested_by") or not git_commit_exists(root, pnode.get("attested_by", "")):
                    errors.append(
                        f"confirmatory claim '{cid}' cites preregistration '{prereg_id}' without a valid attested_by commit SHA"
                    )
            if rep_id in reports and reports[rep_id].get("status") == "retired":
                errors.append(f"confirmatory claim '{cid}' cannot point to retired report '{rep_id}'")
            if readme_section == "exploratory":
                errors.append(f"confirmatory claim '{cid}' cannot render in readme_section='exploratory'")

        if status == "exploratory" and readme_section == "confirmatory":
            errors.append(f"exploratory claim '{cid}' cannot render in readme_section='confirmatory'")

        if status == "retired" and readme_section != "none":
            errors.append(f"retired claim '{cid}' must not render in README.md (set readme_section='none')")

    errors.extend(detect_cycles(claim_edges, "claim supersedes"))
    for old_cid in sorted(superseded_claim_ids):
        if claims[old_cid].get("status") != "retired":
            errors.append(f"claim '{old_cid}' is superseded by a newer claim but its status is not 'retired'")

    return errors


def render_retirement_banner(report: dict[str, Any]) -> str:
    """Render the canonical top-of-file retirement banner block for a retired report."""
    kind = report["retirement_kind"]
    date = report["retirement_date"]
    sup = report["superseded_by"]
    reason = report["retirement_reason"]
    if kind == "SUPERSEDED":
        lead = f"> **SUPERSEDED {date} by [`{sup}`]({sup})** — {reason}"
    else:
        lead = f"> **WITHDRAWN {date} — see [`{sup}`]({sup}).** {reason}"
    return "\n".join([BEGIN_BANNER, lead, END_BANNER])


def apply_retirement_banner(text: str, banner_block: str) -> str:
    """Insert or replace the marker-delimited banner block right after the H1 heading."""
    if BEGIN_BANNER in text and END_BANNER in text:
        start = text.index(BEGIN_BANNER)
        end = text.index(END_BANNER) + len(END_BANNER)
        if start < end:
            return text[:start] + banner_block + text[end:]

    lines = text.splitlines(keepends=True)
    if not lines:
        return banner_block + "\n"

    # Insert immediately after the first `# ` title line (or at line 0 if none)
    insert_idx = 0
    for idx, line in enumerate(lines[:5]):
        if line.startswith("# "):
            insert_idx = idx + 1
            break

    prefix = "".join(lines[:insert_idx])
    suffix = "".join(lines[insert_idx:]).lstrip("\n")
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    if prefix:
        return f"{prefix}\n{banner_block}\n\n{suffix}"
    return f"{banner_block}\n\n{suffix}"


def render_readme_ledger_block(ledger: dict[str, Any], digest: str) -> str:
    """Render the generated markdown section placed inside README.md markers."""
    preregs = {p["id"]: p for p in ledger.get("preregistrations", [])}
    reports = {r["id"]: r for r in ledger.get("reports", [])}
    claims = ledger.get("claims", [])

    confirmatory = [c for c in claims if c.get("status") == "confirmatory" and c.get("readme_section") == "confirmatory"]
    exploratory = [c for c in claims if c.get("status") == "exploratory" and c.get("readme_section") == "exploratory"]
    drafts = [p for p in ledger.get("preregistrations", []) if p.get("status") == "draft"]

    out: list[str] = [
        BEGIN_LEDGER,
        f"<!-- Generated from claims/ledger.toml (sha256:{digest}) by scripts/sync_claim_ledger.py. Do not edit by hand. -->",
        "",
        "### What the Experiments Found (Ledger-Verified Confirmatory Claims)",
        "",
        "Every number below is generated from [`claims/ledger.toml`](claims/ledger.toml) and verified in CI against an attested preregistration commit, an in-repo manifest/analyser, and an explicit confidence interval or bound.",
        "",
        "| Claim | Verified Result | Confidence Interval / Bound | Provenance & Verification |",
        "|---|---|---|---|",
    ]

    for c in confirmatory:
        rep = reports[c["report"]]
        rep_path = rep["path"]
        rep_name = Path(rep_path).name
        p = preregs[c["preregistration"]]
        p_path = p["path"]
        p_name = Path(p_path).name
        sha_short = p["attested_by"][:7]
        cmd = c.get("verify_command", "")
        prov_parts = [
            f"Prereg: [`{p_name}`]({p_path}) (`{sha_short}`)",
            f"Report: [`{rep_name}`]({rep_path})",
        ]
        if cmd:
            prov_parts.append(f"Verify: `{cmd}`")
        prov = "<br>".join(prov_parts)
        title = f"**{c['title']}**<br>{c['summary']}"
        out.append(f"| {title} | {c['metric']} | {c['ci']} | {prov} |")

    out.extend([
        "",
        "### Exploratory & Unpreregistered Findings (Quarantined)",
        "",
        "The entries below are **not** confirmatory claims: they lack preregistered attestation and/or confidence intervals and are explicitly quarantined until next-wave preregistered runs complete.",
        "",
        "| Exploratory Track | Status Badge | Observed Figures (Unpreregistered) | Source & Quarantine Notice |",
        "|---|---|---|---|",
    ])

    for c in exploratory:
        rep = reports[c["report"]]
        rep_path = rep["path"]
        rep_name = Path(rep_path).name
        cmd = c.get("verify_command", "")
        notice = f"Report: [`{rep_name}`]({rep_path})"
        if rep.get("quarantine_reason"):
            notice += f"<br>{rep['quarantine_reason']}"
        elif cmd:
            notice += f"<br>Run: `{cmd}`"
        title = f"**{c['title']}**<br>{c['summary']}"
        out.append(f"| {title} | `EXPLORATORY` | {c['metric']} | {notice} |")

    out.extend([
        "",
        "### Next-Wave Preregistration Governance (`draft`)",
        "",
        f"{len(drafts)} next-wave tracks are registered in `draft` state in [`claims/ledger.toml`](claims/ledger.toml) and blocked from confirmatory promotion until all pre-commit checklist items are checked and attested by a git commit:",
        "",
    ])
    for p in drafts:
        if p.get("path"):
            p_name = Path(p["path"]).name
            out.append(f"- `{p['track']}` (`draft`): [{p_name}]({p['path']}) — {p['title']}")
        else:
            out.append(f"- `{p['track']}` (`draft`): {p['title']}")

    out.append(END_LEDGER)
    return "\n".join(out)


def replace_readme_ledger_block(readme_text: str, new_block: str) -> str:
    """Replace the `<!-- BEGIN LEDGER -->` ... `<!-- END LEDGER -->` block in README.md."""
    if readme_text.count(BEGIN_LEDGER) != 1 or readme_text.count(END_LEDGER) != 1:
        raise ValueError(
            f"README.md must contain exactly one {BEGIN_LEDGER} and one {END_LEDGER} marker"
        )
    start = readme_text.index(BEGIN_LEDGER)
    end = readme_text.index(END_LEDGER) + len(END_LEDGER)
    if start >= end:
        raise ValueError(f"README.md ledger markers are out of order ({BEGIN_LEDGER} after {END_LEDGER})")
    return readme_text[:start] + new_block + readme_text[end:]


def build_index_for_root(root: Path) -> str:
    """Generate `results/INDEX.md` using `build_results_index.build()` against `root`."""
    orig_root = build_results_index.ROOT
    orig_results = build_results_index.RESULTS
    orig_index = build_results_index.INDEX
    try:
        build_results_index.ROOT = root
        build_results_index.RESULTS = root / "results"
        build_results_index.INDEX = root / "results" / "INDEX.md"
        return build_results_index.build()
    finally:
        build_results_index.ROOT = orig_root
        build_results_index.RESULTS = orig_results
        build_results_index.INDEX = orig_index


def sync_or_check(root: Path, check: bool) -> int:
    ledger_path = root / "claims" / "ledger.toml"
    try:
        ledger = load_ledger(ledger_path)
    except Exception as exc:
        print(f"ERROR: failed to load {ledger_path}: {exc}", file=sys.stderr)
        return 1

    errors = validate_ledger(root, ledger)
    if errors:
        print("Claim provenance ledger validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    drift: list[str] = []

    # 1. Synchronize / verify top-of-file retirement banners on all retired reports
    retired_reports = [r for r in ledger.get("reports", []) if r.get("status") == "retired"]
    for rep in retired_reports:
        rep_path = root / rep["path"]
        current = rep_path.read_text(encoding="utf-8", errors="replace")
        banner = render_retirement_banner(rep)
        expected = apply_retirement_banner(current, banner)
        if current != expected:
            if check:
                drift.append(f"retired report banner out of sync: {rep['path']}")
            else:
                rep_path.write_text(expected, encoding="utf-8")
                print(f"updated retirement banner: {rep['path']}")
        # Verify the banner is recognised by build_results_index within the top 15 lines
        check_text = current if check else expected
        top_lines = "\n".join(check_text.splitlines()[:15])
        if not build_results_index.RETIRED.search(top_lines):
            drift.append(f"retired report banner not detected in top 15 lines: {rep['path']}")

    # 2. Synchronize / verify results/INDEX.md
    index_path = root / ledger.get("meta", {}).get("generated_index", "results/INDEX.md")
    expected_index = build_index_for_root(root)
    if not index_path.is_file() or index_path.read_text(encoding="utf-8") != expected_index:
        if check:
            drift.append(f"{index_path.relative_to(root)} is out of sync with claims/ledger.toml")
        else:
            index_path.write_text(expected_index, encoding="utf-8")
            print(f"wrote {index_path.relative_to(root)}")

    # Verify every retired report in the ledger appears as **[retired]** in results/INDEX.md
    index_text = index_path.read_text(encoding="utf-8") if index_path.is_file() else expected_index
    for rep in retired_reports:
        rep_name = Path(rep["path"]).name
        expected_mark = f"[{rep_name}]({rep_name}) **[retired]**"
        if expected_mark not in index_text:
            drift.append(f"retired report '{rep['path']}' is not marked **[retired]** in results/INDEX.md")

    # 3. Synchronize / verify README.md marked ledger block
    readme_path = root / ledger.get("meta", {}).get("generated_readme", "README.md")
    if not readme_path.is_file():
        print(f"ERROR: README not found at {readme_path}", file=sys.stderr)
        return 1
    current_readme = readme_path.read_text(encoding="utf-8")
    digest = ledger_digest(ledger_path)
    expected_block = render_readme_ledger_block(ledger, digest)
    try:
        expected_readme = replace_readme_ledger_block(current_readme, expected_block)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if current_readme != expected_readme:
        if check:
            drift.append(f"{readme_path.relative_to(root)} ledger block is out of sync with claims/ledger.toml")
        else:
            readme_path.write_text(expected_readme, encoding="utf-8")
            print(f"updated {readme_path.relative_to(root)} ledger block")

    if drift:
        print("Claim provenance ledger check FAILED (out of sync):", file=sys.stderr)
        for item in drift:
            print(f"  - {item}", file=sys.stderr)
        print("Run: python3 scripts/sync_claim_ledger.py", file=sys.stderr)
        return 1

    n_prereg = len(ledger.get("preregistrations", []))
    n_rep = len(ledger.get("reports", []))
    n_claims = len(ledger.get("claims", []))
    mode = "verified" if check else "synchronized"
    print(
        f"claim provenance ledger {mode} "
        f"({n_prereg} preregistrations, {n_rep} reports, {n_claims} claims, "
        f"{len(retired_reports)} retired banners, sha256:{digest})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate ledger and fail if banners, results/INDEX.md, or README.md are out of sync",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Repository root directory (defaults to this repository)",
    )
    args = parser.parse_args()
    return sync_or_check(args.root.resolve(), check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
