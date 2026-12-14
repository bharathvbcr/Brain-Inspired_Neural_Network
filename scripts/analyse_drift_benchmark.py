#!/usr/bin/env python3
"""Frozen analyser for PREREG_2026-12-14_NONSTATIONARY_DRIFT_BENCHMARK.md.

Reads JSONL files emitted by `drift-stream` (`kind == "summary"` records),
enforces seed-block registration, parameter parity, GC7 `activity_sparsity`,
anti-degeneracy audits, and instrument sensitivity before evaluating the
preregistered win bars and explicit BINN loss bars.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REGISTERED_SEEDS = {
    "synth": set(range(6010001, 6010013)),
    "shd": set(range(6020001, 6020013)),
}
REQUIRED_ARMS = ("three-factor-local", "sliding-window-sgd", "continual-bptt")
PAIRING_FLOOR = 12
MAJORITY_BAR = 9
SENSITIVITY_DROP_MIN = 0.05
RECOVERY_WIN_DELTA = 3.0
ACCURACY_BAR = 0.03
ABRUPT_ACC_LOSS_BAR = 0.05


def load_summary_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        if p.is_dir():
            for child in sorted(p.glob("*.jsonl")):
                records.extend(load_summary_records([child]))
            continue
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("kind") == "summary":
                records.append(obj)
    return records


def validate_record(rec: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if rec.get("schema") != "drift-stream-v1":
        problems.append("unexpected schema")
    suite = rec.get("suite")
    seed = rec.get("seed")
    if suite not in REGISTERED_SEEDS:
        problems.append(f"unknown suite {suite!r}")
    elif seed not in REGISTERED_SEEDS[suite]:
        problems.append(f"unregistered/pilot seed {seed} for suite {suite}")
    if rec.get("arm") not in REQUIRED_ARMS:
        problems.append(f"unknown arm {rec.get('arm')!r}")
    if rec.get("param_parity_ok") is not True:
        problems.append("parameter parity failed")
    if rec.get("degenerate") is not False:
        problems.append("degenerate readout audit")
    sp = rec.get("activity_sparsity")
    if sp is None or not isinstance(sp, (int, float)) or not math.isfinite(sp) or not (0.0 <= sp <= 1.0):
        problems.append("missing or invalid GC7 activity_sparsity")
    return problems


def evaluate_group(
    suite: str,
    regime: str,
    triples: dict[int, dict[str, dict[str, Any]]],
    void_count: int,
) -> tuple[str, str]:
    complete_seeds = sorted(
        s for s, arms in triples.items() if all(a in arms for a in REQUIRED_ARMS)
    )
    if len(complete_seeds) < PAIRING_FLOOR:
        return (
            "INCOMPLETE",
            f"{suite}/{regime}: INCOMPLETE ({len(complete_seeds)}/{PAIRING_FLOOR} paired seeds, voided={void_count})",
        )

    # Sensitivity check: strongest baseline must drop >= 0.05 after drift in >= 9/12 seeds.
    sensitive_seeds = 0
    for s in complete_seeds:
        sgd = triples[s]["sliding-window-sgd"]
        bptt = triples[s]["continual-bptt"]
        drop_sgd = float(sgd["pre_drift_accuracy"]) - float(sgd["post_drift_min_accuracy"])
        drop_bptt = float(bptt["pre_drift_accuracy"]) - float(bptt["post_drift_min_accuracy"])
        if max(drop_sgd, drop_bptt) >= SENSITIVITY_DROP_MIN:
            sensitive_seeds += 1

    if sensitive_seeds < MAJORITY_BAR:
        return (
            "NOT EVALUABLE",
            f"{suite}/{regime}: NOT EVALUABLE (instrument insensitive: {sensitive_seeds}/{len(complete_seeds)} seeds dropped >= {SENSITIVITY_DROP_MIN:.2f})",
        )

    if regime == "abrupt":
        wins = 0
        losses = 0
        for s in complete_seeds:
            loc = triples[s]["three-factor-local"]
            sgd = triples[s]["sliding-window-sgd"]
            bptt = triples[s]["continual-bptt"]

            loc_r = loc.get("mean_recovery_steps")
            sgd_r = sgd.get("mean_recovery_steps")
            bptt_r = bptt.get("mean_recovery_steps")
            base_candidates = [v for v in (sgd_r, bptt_r) if v is not None]
            best_base_r = min(base_candidates) if base_candidates else None

            best_base_acc = max(float(sgd["mean_accuracy"]), float(bptt["mean_accuracy"]))
            loc_acc = float(loc["mean_accuracy"])

            if loc_r is not None and float(loc.get("recovery_rate", 0.0)) >= 0.75:
                if best_base_r is None or (float(best_base_r) - float(loc_r)) >= RECOVERY_WIN_DELTA:
                    wins += 1

            slower_or_unrecovered = (
                loc_r is None
                or (best_base_r is not None and (float(best_base_r) - float(loc_r)) <= -RECOVERY_WIN_DELTA)
            )
            acc_loss = (best_base_acc - loc_acc) > ABRUPT_ACC_LOSS_BAR
            if slower_or_unrecovered or acc_loss:
                losses += 1

        if wins >= MAJORITY_BAR:
            return ("BINN WIN", f"H-DRIFT-1 ({suite}/{regime}): BINN WIN ({wins}/{len(complete_seeds)} seeds)")
        if losses >= MAJORITY_BAR:
            return ("BINN LOSS", f"H-DRIFT-1 ({suite}/{regime}): BINN LOSS ({losses}/{len(complete_seeds)} seeds)")
        return (
            "INCONCLUSIVE",
            f"H-DRIFT-1 ({suite}/{regime}): INCONCLUSIVE (wins={wins}, losses={losses}, n={len(complete_seeds)})",
        )

    # Gradual (H-DRIFT-2) or Burst (H-DRIFT-3)
    clause = "H-DRIFT-2" if regime == "gradual" else "H-DRIFT-3"
    acc_key = "final_rolling_accuracy" if regime == "gradual" else "mean_accuracy"
    wins = 0
    losses = 0
    for s in complete_seeds:
        loc_a = float(triples[s]["three-factor-local"][acc_key])
        best_base_a = max(
            float(triples[s]["sliding-window-sgd"][acc_key]),
            float(triples[s]["continual-bptt"][acc_key]),
        )
        delta = loc_a - best_base_a
        if delta >= ACCURACY_BAR:
            wins += 1
        elif delta <= -ACCURACY_BAR:
            losses += 1

    if wins >= MAJORITY_BAR:
        return ("BINN WIN", f"{clause} ({suite}/{regime}): BINN WIN ({wins}/{len(complete_seeds)} seeds)")
    if losses >= MAJORITY_BAR:
        return ("BINN LOSS", f"{clause} ({suite}/{regime}): BINN LOSS ({losses}/{len(complete_seeds)} seeds)")
    return (
        "INCONCLUSIVE",
        f"{clause} ({suite}/{regime}): INCONCLUSIVE (wins={wins}, losses={losses}, n={len(complete_seeds)})",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen non-stationary drift benchmark analyser.")
    parser.add_argument("--results", nargs="+", required=True, help="JSONL file(s) or directory")
    args = parser.parse_args(argv)

    records = load_summary_records([Path(p) for p in args.results])
    if not records:
        print("NOTHING TO ANALYSE — no drift-stream-v1 summary records found. This is not a verdict.")
        return 2

    grouped: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = {}
    seen_keys: set[tuple[str, str, int, str]] = set()
    void_count = 0
    refusal_reasons: list[str] = []

    for rec in records:
        problems = validate_record(rec)
        if problems:
            void_count += 1
            refusal_reasons.append(f"seed={rec.get('seed')} arm={rec.get('arm')}: {', '.join(problems)}")
            continue
        key = (str(rec["suite"]), str(rec["regime"]), int(rec["seed"]), str(rec["arm"]))
        if key in seen_keys:
            print(f"FATAL COLLISION: duplicate record for {key}")
            return 3
        seen_keys.add(key)
        grouped.setdefault((key[0], key[1]), {}).setdefault(key[2], {})[key[3]] = rec

    if refusal_reasons:
        print(f"VOIDED / REFUSED RECORDS: {void_count}")
        for r in refusal_reasons[:10]:
            print(f"  - {r}")

    if not grouped:
        print("INCOMPLETE: zero valid records after refusal checks.")
        return 1

    for (suite, regime), triples in sorted(grouped.items()):
        _status, line = evaluate_group(suite, regime, triples, void_count)
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
