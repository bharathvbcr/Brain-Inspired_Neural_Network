"""Unified campaign-plan loader binding SHD cells to their preregistered plan specs.

Every wave analyser and verification script should load cells through this
module rather than calling ``validity_problems(cell)`` without a plan spec.
For archived pre-plan corpora (or waves whose plan JSON was never committed),
pass ``legacy_no_plan=True`` explicitly so cells that *do* have a plan entry
are still plan-checked while unbacked legacy cells are explicitly permitted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from cell_validity import legacy_pre_audit_intact_cells, validity_problems


def load_plan_file(path: Path) -> dict[str, dict]:
    """Load one plan JSON list into ``{cell_id: spec}``."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        return {}
    out: dict[str, dict] = {}
    for entry in data:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            out[entry["id"]] = entry
    return out


def discover_corpus_plans(*roots: Path) -> dict[str, dict]:
    """Discover and merge all plan JSON files associated with ``roots``.

    Checks each root directory for ``*plan*.json`` and ``input/cells.json``,
    and when a root is a ``cells`` or ``results`` subdirectory (such as
    ``results/shd_attention_campaign_v1/cells`` or
    ``results/azure-d32l4-scope-v1/results``), checks its parent directory too.
    """
    plan_index: dict[str, dict] = {}
    seen_dirs: set[Path] = set()
    candidates: list[Path] = []
    for raw_root in roots:
        root = Path(raw_root)
        search_dirs = [root]
        if root.name in ("cells", "results"):
            search_dirs.append(root.parent)
        for directory in search_dirs:
            resolved = directory.resolve()
            if resolved in seen_dirs or not directory.is_dir():
                continue
            seen_dirs.add(resolved)
            candidates.extend(sorted(directory.glob("*plan*.json")))
            azure_plan = directory / "input" / "cells.json"
            if azure_plan.is_file():
                candidates.append(azure_plan)
    for plan_path in candidates:
        try:
            plan_index.update(load_plan_file(plan_path))
        except (OSError, json.JSONDecodeError):
            continue
    return plan_index


def validate_cell(
    cell: dict,
    cell_id: str,
    plan_index: dict[str, dict],
    *,
    legacy_no_plan: bool = False,
) -> tuple[list[str], dict | None]:
    """Validate one cell against its bound plan spec (if present in ``plan_index``).

    When ``cell_id`` is in ``plan_index``, ``spec`` is always passed to
    :func:`validity_problems`. When ``cell_id`` is absent, ``validity_problems``
    is called with ``legacy_no_plan=legacy_no_plan``, raising ``ValueError``
    unless the caller explicitly opted into legacy pre-plan mode.
    """
    spec = plan_index.get(cell_id)
    if spec is not None:
        return validity_problems(cell, spec), spec
    return validity_problems(cell, None, legacy_no_plan=legacy_no_plan), None


def load_validated_cell(
    path: Path,
    plan_index: dict[str, dict],
    *,
    legacy_no_plan: bool = False,
) -> tuple[dict | None, list[str], dict | None]:
    """Load one cell JSON file and validate it against ``plan_index``."""
    path = Path(path)
    if not path.is_file():
        return None, [], plan_index.get(path.stem)
    cell = json.loads(path.read_text())
    problems, spec = validate_cell(
        cell,
        path.stem,
        plan_index,
        legacy_no_plan=legacy_no_plan,
    )
    return cell, problems, spec


def load_corpus_cells(
    roots: Iterable[Path],
    *,
    plan_index: dict[str, dict] | None = None,
    legacy_no_plan: bool = False,
) -> Iterator[tuple[Path, dict, dict | None, list[str]]]:
    """Yield ``(path, cell, spec, problems)`` for every SHD cell JSON under ``roots``."""
    root_list = [Path(r) for r in roots]
    merged_plans = discover_corpus_plans(*root_list)
    if plan_index:
        merged_plans.update(plan_index)
    for root in root_list:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.json")):
            if path.name == "manifest.json" or "plan" in path.name:
                continue
            try:
                cell = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(cell, dict) or "accuracy" not in cell:
                continue
            problems, spec = validate_cell(
                cell,
                path.stem,
                merged_plans,
                legacy_no_plan=legacy_no_plan,
            )
            yield path, cell, spec, problems


def intact_audit_summary(cells: Iterable[dict]) -> dict[str, int]:
    """Summarize intact cells vs legacy pre-audit intact cells."""
    cell_list = list(cells)
    intact_total = sum(1 for c in cell_list if c.get("temporal_condition") == "intact")
    legacy = legacy_pre_audit_intact_cells(cell_list)
    return {
        "intact_total": intact_total,
        "intact_audited": intact_total - legacy,
        "legacy_pre_audit_intact": legacy,
    }
