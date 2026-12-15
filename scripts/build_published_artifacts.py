#!/usr/bin/env python3
"""Generate and verify all published study companions from `results/manifest.json`.

Single source of truth for:
  1. `results/INDEX.md` (via `scripts/build_results_index.py`)
  2. Delimited generated blocks in `README.md`
  3. Delimited generated blocks in `docs/STUDY_NOTES.md`
  4. Embedded JSON payload (`#study-evidence`) in `docs/study-lab.html`
  5. Versioned `binn.vbcr.dev` data export at `docs/binn-site-export.json`

Before writing or checking any output, this script validates `results/manifest.json`
against `results/manifest.schema.json`, recomputes verifiable metrics from archived
cell corpora (`scripts/did_confidence_intervals.py`, `scripts/verify_published_numbers.py`,
and `results/shd_attention_wave29_local/`), and verifies active/retired config hashes
against the Rust freeze comments (`scripts/test_published_hashes_resolve.py`).

Usage:
    python3 scripts/build_published_artifacts.py --write
    python3 scripts/build_published_artifacts.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

MANIFEST_PATH = ROOT / "results/manifest.json"
SCHEMA_PATH = ROOT / "results/manifest.schema.json"
INDEX_PATH = ROOT / "results/INDEX.md"
README_PATH = ROOT / "README.md"
STUDY_NOTES_PATH = ROOT / "docs/STUDY_NOTES.md"
STUDY_LAB_PATH = ROOT / "docs/study-lab.html"
SITE_EXPORT_PATH = ROOT / "docs/binn-site-export.json"

STUDY_EVIDENCE_RE = re.compile(
    r'(<script id="study-evidence" type="application/json">)(.*?)(</script>)',
    re.S,
)


# ---------------------------------------------------------------------------
# Pure-stdlib JSON Schema validator (Draft 2020-12 subset used by manifest)
# ---------------------------------------------------------------------------

def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _check_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    raise ValueError(f"Unsupported schema type: {expected}")


def validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    *,
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
) -> list[str]:
    """Validate `instance` against `schema` without third-party dependencies."""
    if root_schema is None:
        root_schema = schema
    errors: list[str] = []

    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root_schema)
        return validate_against_schema(instance, target, root_schema=root_schema, path=path)

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_check_type(instance, t) for t in allowed):
            errors.append(f"{path}: expected type {expected_type}, got {type(instance).__name__}")
            return errors

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: list length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: list length {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                errors.extend(
                    validate_against_schema(
                        item, item_schema, root_schema=root_schema, path=f"{path}[{idx}]"
                    )
                )

    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key {req!r}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(instance.keys()) - set(props.keys()))
            for key in extra:
                errors.append(f"{path}: unexpected additional property {key!r}")
        for key, subschema in props.items():
            if key in instance:
                errors.extend(
                    validate_against_schema(
                        instance[key], subschema, root_schema=root_schema, path=f"{path}.{key}"
                    )
                )

    return errors


# ---------------------------------------------------------------------------
# Corpus & Rust-freeze cross-verification
# ---------------------------------------------------------------------------

def _assert_close(errors: list[str], label: str, actual: float, expected: float, tol: float = 5e-5) -> None:
    if abs(actual - expected) > tol:
        errors.append(f"{label}: manifest={actual:.6f} vs corpus={expected:.6f} (tol={tol})")


def load_wave29_corpus(root: Path, source_rel: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Read and validate all 48 Wave 29 cells directly from archived JSON files."""
    from cell_validity import validity_problems

    wave_dir = root / source_rel
    if not wave_dir.is_dir():
        raise ValueError(f"Wave 29 directory missing: {source_rel}")

    files = sorted(wave_dir.glob("w29asy__*.json"))
    by_seed: dict[int, dict[str, Any]] = {}
    sources: list[dict[str, str]] = []

    for path in files:
        raw = path.read_bytes()
        cell = json.loads(raw.decode("utf-8"))
        problems = validity_problems(cell)
        if problems:
            raise ValueError(f"Wave 29 cell {path.name} failed validity gate: {problems}")
        seed = int(cell["seed"])
        row = by_seed.setdefault(seed, {"seed": seed})
        is_attn = "ff-fixed-attn" in path.name
        is_drop = "spike-dropout-p90" in path.name
        key = ("attention" if is_attn else "rate") + ("Deleted" if is_drop else "Intact")
        row[key] = cell["accuracy"]
        sources.append({
            "file": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })

    runs = [by_seed[s] for s in sorted(by_seed)]
    return runs, sources


def verify_manifest_against_corpus(
    manifest: dict[str, Any],
    root: Path = ROOT,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, str]]]:
    """Cross-check manifest numbers, paths, and hashes against cells and Rust freezes."""
    import scripts.did_confidence_intervals as dci
    import scripts.test_published_hashes_resolve as tphr
    import scripts.verify_published_numbers as vpn

    errors: list[str] = []

    # 1. Verify referenced source documents exist
    def check_path(rel: str, ctx: str) -> None:
        if not (root / rel).exists():
            errors.append(f"{ctx}: referenced path does not exist: {rel}")

    anchor = manifest["shd_anchor"]
    check_path(anchor["claim_scope_amendment"], "shd_anchor.claim_scope_amendment")

    w29 = manifest["wave29"]
    check_path(w29["source_directory"], "wave29.source_directory")
    check_path(w29["report_doc"], "wave29.report_doc")
    check_path(w29["prereg_doc"], "wave29.prereg_doc")

    for line in manifest["research_lines"]:
        for doc in line["source_docs"]:
            check_path(doc, f"research_lines[{line['id']}].source_docs")
    for claim in manifest["retired_claims"]:
        check_path(claim["source_doc"], f"retired_claims[{claim['id']}].source_doc")

    # 2. Verify SHD n=12 headline & Wave 9 numbers via verify_published_numbers helpers
    v1 = root / "results/shd_attention_campaign_v1/cells"
    v2 = root / "results/shd_attention_campaign_v2"
    intact = vpn.acc(v1, f"r1cal__ff-fixed-attn__h128__e400__{vpn.ANCHOR}__d32l4")
    shuf = vpn.acc(v2, f"w9shf__ff-fixed-attn__h128__e400__{vpn.ANCHOR}__d32l4__bin-shuffled")
    ctl = vpn.acc(v1, f"w1__ff-fixed__h128__e400__{vpn.ANCHOR}")
    ctl_shuf = vpn.acc(v1, f"w1__ff-fixed__h128__e400__{vpn.ANCHOR}__bin-shuffled")

    _assert_close(errors, "shd_anchor.n12_rate_intact", anchor["n12_rate_intact"], vpn.avg(ctl))
    _assert_close(errors, "shd_anchor.n12_attn_intact", anchor["n12_attn_intact"], vpn.avg(intact))
    _assert_close(errors, "shd_anchor.n12_gain_intact", anchor["n12_gain_intact"], vpn.avg(intact) - vpn.avg(ctl))
    _assert_close(errors, "shd_anchor.n12_rate_shuffled", anchor["n12_rate_shuffled"], vpn.avg(ctl_shuf))
    _assert_close(errors, "shd_anchor.n12_attn_shuffled", anchor["n12_attn_shuffled"], vpn.avg(shuf))
    _assert_close(errors, "shd_anchor.n12_gain_shuffled", anchor["n12_gain_shuffled"], vpn.avg(shuf) - vpn.avg(ctl_shuf))
    _assert_close(errors, "shd_anchor.n12_shuffle_drop", anchor["n12_shuffle_drop"], vpn.avg(intact) - vpn.avg(shuf))
    seeds_080 = sum(1 for a in intact if a >= 0.80)
    if anchor["n12_seeds_above_080"] != seeds_080:
        errors.append(f"shd_anchor.n12_seeds_above_080: manifest={anchor['n12_seeds_above_080']} vs corpus={seeds_080}")

    # 3. Verify SHD n=32 DiD, share-of-gain, hidden-shuffled, and operating-point counts
    rows = dci.compute(dci.build_rows())
    a_row = dci.anchor_row(rows)
    share_pt, (share_lo, share_hi) = dci.share_of_gain(a_row.quads, random.Random(dci.RNG_SEED))
    s = a_row.stats
    _assert_close(errors, "shd_anchor.n32_gain_intact", anchor["n32_gain_intact"], s["gain_intact"])
    _assert_close(errors, "shd_anchor.n32_gain_intact_ci95[0]", anchor["n32_gain_intact_ci95"][0], s["gain_intact_ci"][0])
    _assert_close(errors, "shd_anchor.n32_gain_intact_ci95[1]", anchor["n32_gain_intact_ci95"][1], s["gain_intact_ci"][1])
    _assert_close(errors, "shd_anchor.n32_gain_shuffled", anchor["n32_gain_shuffled"], s["gain_shuffled"])
    _assert_close(errors, "shd_anchor.n32_gain_shuffled_ci95[0]", anchor["n32_gain_shuffled_ci95"][0], s["gain_shuffled_ci"][0])
    _assert_close(errors, "shd_anchor.n32_gain_shuffled_ci95[1]", anchor["n32_gain_shuffled_ci95"][1], s["gain_shuffled_ci"][1])
    _assert_close(errors, "shd_anchor.n32_did", anchor["n32_did"], s["did"])
    _assert_close(errors, "shd_anchor.n32_did_ci95[0]", anchor["n32_did_ci95"][0], s["did_ci"][0])
    _assert_close(errors, "shd_anchor.n32_did_ci95[1]", anchor["n32_did_ci95"][1], s["did_ci"][1])
    if anchor["n32_did_positive_seeds"] != s["positive"]:
        errors.append(f"shd_anchor.n32_did_positive_seeds: manifest={anchor['n32_did_positive_seeds']} vs corpus={s['positive']}")
    _assert_close(errors, "shd_anchor.n32_order_share", anchor["n32_order_share"], share_pt)
    _assert_close(errors, "shd_anchor.n32_order_share_ci95[0]", anchor["n32_order_share_ci95"][0], share_lo)
    _assert_close(errors, "shd_anchor.n32_order_share_ci95[1]", anchor["n32_order_share_ci95"][1], share_hi)

    hs_rows = [r for r in rows if r.condition == "hidden-shuffled"]
    if len(hs_rows) != 1 or not hs_rows[0].stats:
        errors.append("did_confidence_intervals did not produce a single hidden-shuffled row")
    else:
        hs = hs_rows[0].stats
        if anchor["hidden_shuffled_n"] != hs["n"]:
            errors.append(f"shd_anchor.hidden_shuffled_n: manifest={anchor['hidden_shuffled_n']} vs corpus={hs['n']}")
        _assert_close(errors, "shd_anchor.hidden_shuffled_did", anchor["hidden_shuffled_did"], hs["did"])
        _assert_close(errors, "shd_anchor.hidden_shuffled_did_ci95[0]", anchor["hidden_shuffled_did_ci95"][0], hs["did_ci"][0])
        _assert_close(errors, "shd_anchor.hidden_shuffled_did_ci95[1]", anchor["hidden_shuffled_did_ci95"][1], hs["did_ci"][1])
        if anchor["hidden_shuffled_positive_seeds"] != hs["positive"]:
            errors.append(f"shd_anchor.hidden_shuffled_positive_seeds: manifest={anchor['hidden_shuffled_positive_seeds']} vs corpus={hs['positive']}")

    e400_shuf = [r for r in rows if r.budget == 400 and r.condition == dci.SHUF and r.stats]
    e100_shuf = [r for r in rows if r.budget == 100 and r.condition == dci.SHUF and r.stats]
    if anchor["e400_total_points"] != len(e400_shuf):
        errors.append(f"shd_anchor.e400_total_points: manifest={anchor['e400_total_points']} vs corpus={len(e400_shuf)}")
    e400_gtl = sum(1 for r in e400_shuf if r.stats["gain_intact"] >= dci.NO_GAIN_BAR)
    if anchor["e400_gain_to_lose_points"] != e400_gtl:
        errors.append(f"shd_anchor.e400_gain_to_lose_points: manifest={anchor['e400_gain_to_lose_points']} vs corpus={e400_gtl}")
    if anchor["e100_total_points"] != len(e100_shuf):
        errors.append(f"shd_anchor.e100_total_points: manifest={anchor['e100_total_points']} vs corpus={len(e100_shuf)}")
    e100_gtl = sum(1 for r in e100_shuf if r.stats["gain_intact"] >= dci.NO_GAIN_BAR)
    if anchor["e100_gain_to_lose_points"] != e100_gtl:
        errors.append(f"shd_anchor.e100_gain_to_lose_points: manifest={anchor['e100_gain_to_lose_points']} vs corpus={e100_gtl}")

    # 4. Verify Wave 29 48 cells
    w29_runs, w29_sources = load_wave29_corpus(root, w29["source_directory"])
    if len(w29_sources) != w29["cell_count"]:
        errors.append(f"wave29.cell_count: manifest={w29['cell_count']} vs corpus={len(w29_sources)}")
    if len(w29_runs) != w29["seed_count"]:
        errors.append(f"wave29.seed_count: manifest={w29['seed_count']} vs corpus={len(w29_runs)}")
    if w29_runs:
        mean = lambda k: sum(r[k] for r in w29_runs) / len(w29_runs)  # noqa: E731
        r_int = mean("rateIntact")
        r_del = mean("rateDeleted")
        a_int = mean("attentionIntact")
        a_del = mean("attentionDeleted")
        did_w29 = (a_int - a_del) - (r_int - r_del)
        _assert_close(errors, "wave29.rate_intact_mean", w29["rate_intact_mean"], r_int)
        _assert_close(errors, "wave29.rate_deleted_mean", w29["rate_deleted_mean"], r_del)
        _assert_close(errors, "wave29.attention_intact_mean", w29["attention_intact_mean"], a_int)
        _assert_close(errors, "wave29.attention_deleted_mean", w29["attention_deleted_mean"], a_del)
        _assert_close(errors, "wave29.did_mean", w29["did_mean"], did_w29)
        per_seed_did = [
            (r["attentionIntact"] - r["attentionDeleted"]) - (r["rateIntact"] - r["rateDeleted"])
            for r in w29_runs
        ]
        h29_1 = sum(1 for d in per_seed_did if d <= 0.03)
        h29_2 = sum(1 for d in per_seed_did if d < -0.03)
        if w29["h29_1_passed_seeds"] != h29_1:
            errors.append(f"wave29.h29_1_passed_seeds: manifest={w29['h29_1_passed_seeds']} vs corpus={h29_1}")
        if w29["h29_2_passed_seeds"] != h29_2:
            errors.append(f"wave29.h29_2_passed_seeds: manifest={w29['h29_2_passed_seeds']} vs corpus={h29_2}")

    # 5. Verify active & retired hashes against Rust freeze blocks
    freezes = tphr.freeze_blocks()
    rust_active = {current for _, current, frozen in freezes.values() if current == frozen}
    rust_retired = {h for retired, _, _ in freezes.values() for h in retired}
    manifest_active = {entry["hash"] for entry in manifest["hash_registry"]["active"]}
    manifest_retired = {entry["hash"] for entry in manifest["hash_registry"]["retired"]}

    if rust_active != manifest_active:
        errors.append(
            f"hash_registry.active mismatch with Rust freezes: "
            f"missing={sorted(rust_active - manifest_active)} extra={sorted(manifest_active - rust_active)}"
        )
    if rust_retired != manifest_retired:
        errors.append(
            f"hash_registry.retired mismatch with Rust freezes: "
            f"missing={sorted(rust_retired - manifest_retired)} extra={sorted(manifest_retired - rust_retired)}"
        )
    if manifest_active & manifest_retired:
        errors.append(f"hash_registry overlap between active and retired: {sorted(manifest_active & manifest_retired)}")

    return errors, w29_runs, w29_sources


# ---------------------------------------------------------------------------
# Deterministic rendering helpers
# ---------------------------------------------------------------------------

def replace_delimited_block(text: str, marker: str, body: str) -> str:
    """Replace content between `<!-- BEGIN GENERATED: <marker> -->` and `<!-- END GENERATED: <marker> -->`."""
    begin = f"<!-- BEGIN GENERATED: {marker} -->"
    end = f"<!-- END GENERATED: {marker} -->"
    pattern = re.compile(
        rf"({re.escape(begin)}\n)(.*?)([ \t]*{re.escape(end)})",
        re.S,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Missing generated block markers for {marker!r}")
    normalized_body = body.rstrip("\n") + "\n"
    return text[: match.start(2)] + normalized_body + text[match.end(2) :]


def render_readme_shd_block(manifest: dict[str, Any]) -> str:
    a = manifest["shd_anchor"]
    share_pct = a["n32_order_share"] * 100.0
    ci_lo = a["n32_order_share_ci95"][0] * 100.0
    ci_hi = a["n32_order_share_ci95"][1] * 100.0
    return (
        f"   - Adding a full-sequence self-attention branch alongside the rate readout over feedforward LIF spiking features achieves **{a['n12_attn_intact']:.4f}** accuracy on Spiking Heidelberg Digits (**{a['n12_seeds_above_080']}/12 seeds $\\ge 0.80$**, gain **+{a['n12_gain_intact']:.4f}** over rate readout, on the glibc fleet). This instrument uses backpropagation through time.\n"
        f"   - **Order dependence (`n = {a['n32_seeds']}` anchor, 2026-09-29 amendment):** bin-shuffling removes **{share_pct:.1f}%** of the intact gain (**{ci_lo:.1f}–{ci_hi:.1f}%** paired bootstrap 95% CI; DiD **+{a['n32_did']:.4f}**, **{a['n32_did_positive_seeds']}/{a['n32_seeds']}** seeds; intact gain **+{a['n32_gain_intact']:.4f}**). The earlier `n = 12` 96% point ratio is retired in favor of this interval-backed estimate ([`AMENDMENT_2026-09-29_THE_CLAIM_IS_WHERE_THERE_IS_A_GAIN_TO_LOSE.md`]({a['claim_scope_amendment']})). Order-dependence holds wherever attention has a gain to lose (**{a['e100_gain_to_lose_points']}/{a['e100_total_points']}** points at e100; **{a['e400_gain_to_lose_points']}/{a['e400_total_points']}** at e400)."
    )


def render_readme_research_lines_block(manifest: dict[str, Any]) -> str:
    lines = [
        "### Synced Research Lines & Retirement Ledger (`results/manifest.json`)",
        "",
        "| Research Line | Status | Date | Summary Verdict | Primary Record |",
        "|---|---|---|---|---|",
    ]
    for item in manifest["research_lines"]:
        primary = item["source_docs"][0]
        doc_label = Path(primary).name
        verdict = item["verdict"].replace("|", "\\|")
        lines.append(
            f"| **{item['title']}** | `{item['status']}` | {item['date']} | {verdict} | [`{doc_label}`]({primary}) |"
        )
    lines.append("")
    lines.append(
        "Retired claims and superseded hashes are tracked in [`results/manifest.json`](results/manifest.json) "
        "and exported for `binn.vbcr.dev` at [`docs/binn-site-export.json`](docs/binn-site-export.json)."
    )
    return "\n".join(lines)


def render_study_notes_header(manifest: dict[str, Any]) -> str:
    return (
        f"Study notes for Bharath · updated {manifest['updated_date']} · "
        f"Waves 1–29 + post-Wave-29 research lines (synced from [`results/manifest.json`](../results/manifest.json))"
    )


def render_study_notes_manifest_section(manifest: dict[str, Any]) -> str:
    a = manifest["shd_anchor"]
    share_pct = a["n32_order_share"] * 100.0
    ci_lo = a["n32_order_share_ci95"][0] * 100.0
    ci_hi = a["n32_order_share_ci95"][1] * 100.0
    lines = [
        "### Post-Wave-29 research lines and retired claims (synced from `results/manifest.json`)",
        "",
        f"The tutorial above walks through the spiking substrate and Wave 29 in detail. Since Wave 29, the canonical manifest ([`results/manifest.json`](../results/manifest.json), updated **{manifest['updated_date']}**) tracks **{len(manifest['research_lines'])}** research lines and **{len(manifest['retired_claims'])}** retired claims so these notes, `README.md`, `study-lab.html`, and `binn.vbcr.dev` stay in lockstep:",
        "",
        f"- **SHD anchor update (`n = {a['n32_seeds']}`):** destroying temporal order removes **{share_pct:.1f}%** of the intact gain (**{ci_lo:.1f}–{ci_hi:.1f}%** 95% CI, DiD **+{a['n32_did']:.4f}**, **{a['n32_did_positive_seeds']}/{a['n32_seeds']}** seeds). Order-dependence holds wherever attention has a gain to lose: **{a['e100_gain_to_lose_points']}/{a['e100_total_points']}** operating points at e100 and **{a['e400_gain_to_lose_points']}/{a['e400_total_points']}** at e400.",
        "",
        "| Research line | Status | Date | Verdict | Source |",
        "|---|---|---|---|---|",
    ]
    for item in manifest["research_lines"]:
        primary = item["source_docs"][0]
        doc_label = Path(primary).name
        verdict = item["verdict"].replace("|", "\\|")
        lines.append(
            f"| **{item['title']}** | `{item['status']}` | {item['date']} | {verdict} | [`{doc_label}`](../{primary}) |"
        )
    lines.extend(["", "**Retired claims and superseded hashes:**", ""])
    for claim in manifest["retired_claims"]:
        doc_label = Path(claim["source_doc"]).name
        lines.append(
            f"- **[{claim['status'].upper()}]** {claim['retired_claim']} "
            f"**Replacement:** {claim['replacement_claim']} ([`{doc_label}`](../{claim['source_doc']}))"
        )
    return "\n".join(lines)


def build_study_lab_payload(
    manifest: dict[str, Any],
    w29_runs: list[dict[str, Any]],
    w29_sources: list[dict[str, str]],
) -> dict[str, Any]:
    w29 = manifest["wave29"]
    return {
        "schema_version": manifest["schema_version"],
        "export_contract": manifest["export_contract"],
        "updated_date": manifest["updated_date"],
        "date": w29["date"],
        "wave": w29["wave"],
        "platform": w29["platform"],
        "sourceDirectory": f"../{w29['source_directory']}/",
        "wave29": w29,
        "shd_anchor": manifest["shd_anchor"],
        "runs": w29_runs,
        "sources": w29_sources,
        "research_lines": manifest["research_lines"],
        "retired_claims": manifest["retired_claims"],
        "hash_registry": manifest["hash_registry"],
    }


def inject_study_lab_payload(html: str, payload: dict[str, Any]) -> str:
    match = STUDY_EVIDENCE_RE.search(html)
    if not match:
        raise ValueError("Could not find <script id=\"study-evidence\" type=\"application/json\"> in docs/study-lab.html")
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return html[: match.start(2)] + serialized + html[match.end(2) :]


def build_site_export(
    manifest: dict[str, Any],
    w29_runs: list[dict[str, Any]],
    w29_sources: list[dict[str, str]],
    index_markdown: str,
) -> dict[str, Any]:
    return {
        "schema_version": manifest["schema_version"],
        "export_contract": manifest["export_contract"],
        "updated_date": manifest["updated_date"],
        "source_manifest": "results/manifest.json",
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "results_index_sha256": hashlib.sha256(index_markdown.encode("utf-8")).hexdigest(),
        "shd_anchor": manifest["shd_anchor"],
        "wave29": {
            **manifest["wave29"],
            "runs": w29_runs,
            "sources": w29_sources,
        },
        "research_lines": manifest["research_lines"],
        "retired_claims": manifest["retired_claims"],
        "hash_registry": manifest["hash_registry"],
    }


def generate_all(root: Path = ROOT) -> tuple[list[str], dict[Path, str]]:
    """Validate manifest and compute exact desired content for every managed artifact."""
    import scripts.build_results_index as bri

    manifest_path = root / "results/manifest.json"
    schema_path = root / "results/manifest.schema.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    schema_errors = validate_against_schema(manifest, schema)
    if schema_errors:
        return [f"schema error: {e}" for e in schema_errors], {}

    corpus_errors, w29_runs, w29_sources = verify_manifest_against_corpus(manifest, root=root)
    if corpus_errors:
        return [f"verification error: {e}" for e in corpus_errors], {}

    # 1. results/INDEX.md
    old_results = bri.RESULTS
    old_index = bri.INDEX
    try:
        bri.RESULTS = root / "results"
        bri.INDEX = bri.RESULTS / "INDEX.md"
        index_md = bri.build()
    finally:
        bri.RESULTS = old_results
        bri.INDEX = old_index

    # 2. README.md
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    readme_out = replace_delimited_block(readme_text, "manifest-shd-attention", render_readme_shd_block(manifest))
    readme_out = replace_delimited_block(readme_out, "manifest-research-lines", render_readme_research_lines_block(manifest))

    # 3. docs/STUDY_NOTES.md
    notes_text = (root / "docs/STUDY_NOTES.md").read_text(encoding="utf-8")
    notes_out = replace_delimited_block(notes_text, "study-notes-header", render_study_notes_header(manifest))
    notes_out = replace_delimited_block(notes_out, "study-notes-manifest", render_study_notes_manifest_section(manifest))

    # 4. docs/study-lab.html
    lab_text = (root / "docs/study-lab.html").read_text(encoding="utf-8")
    lab_payload = build_study_lab_payload(manifest, w29_runs, w29_sources)
    lab_out = inject_study_lab_payload(lab_text, lab_payload)

    # 5. docs/binn-site-export.json
    site_export = build_site_export(manifest, w29_runs, w29_sources, index_md)
    site_export_out = json.dumps(site_export, indent=2, ensure_ascii=False) + "\n"

    outputs = {
        root / "results/INDEX.md": index_md,
        root / "README.md": readme_out,
        root / "docs/STUDY_NOTES.md": notes_out,
        root / "docs/study-lab.html": lab_out,
        root / "docs/binn-site-export.json": site_export_out,
    }
    return [], outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate all manifest-derived artifacts")
    mode.add_argument("--check", action="store_true", help="verify manifest and check that all derived artifacts are current")
    args = parser.parse_args(argv)

    write_mode = bool(args.write)
    errors, outputs = generate_all(ROOT)
    if errors:
        print("Manifest validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if write_mode:
        for path, content in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(ROOT)}")
        return 0

    stale: list[str] = []
    for path, expected in outputs.items():
        rel = str(path.relative_to(ROOT))
        if not path.is_file():
            stale.append(f"{rel} (missing)")
        elif path.read_text(encoding="utf-8") != expected:
            stale.append(f"{rel} (out of sync with results/manifest.json)")

    if stale:
        print("Published artifacts are out of sync; run `python3 scripts/build_published_artifacts.py --write`:", file=sys.stderr)
        for item in stale:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"All {len(outputs)} published artifacts match results/manifest.json and verified corpora.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
