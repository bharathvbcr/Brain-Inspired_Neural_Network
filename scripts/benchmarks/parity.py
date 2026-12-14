"""Automated spike-raster and work-counter parity verifier."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class ParityReport:
    simulator: str
    reference: str
    track: str
    passed: bool
    exact_match: bool
    ref_spike_count: int
    cand_spike_count: int
    count_rel_err: float
    exact_tick_f1: float
    tol_tick_f1: float
    tick_tolerance: int
    max_count_rel_err: float
    min_f1: float
    work_matched: bool | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_binn_exact_parity(binn_payload: dict[str, Any]) -> ParityReport:
    """Assert exact bit-for-bit equality between BINN sequential and partitioned modes."""
    seq = binn_payload["binn_seq"]
    par = binn_payload["binn_part"]
    raster_eq = (
        seq["spike_raster_sha256"] == par["spike_raster_sha256"]
        and seq["spike_count"] == par["spike_count"]
    )
    work_eq = (
        seq["source_spikes"] == par["source_spikes"]
        and seq["synaptic_deliveries"] == par["synaptic_deliveries"]
        and seq["cell_updates"] == par["cell_updates"]
    )
    passed = raster_eq and work_eq
    reason = ""
    if not raster_eq:
        reason = (
            f"raster mismatch: seq={seq['spike_count']}({seq['spike_raster_sha256'][:12]}) "
            f"!= part={par['spike_count']}({par['spike_raster_sha256'][:12]})"
        )
    elif not work_eq:
        reason = "work counter mismatch between binn_seq and binn_part"
    return ParityReport(
        simulator="binn_part",
        reference="binn_seq",
        track=str(binn_payload.get("track", "unknown")),
        passed=passed,
        exact_match=passed,
        ref_spike_count=int(seq["spike_count"]),
        cand_spike_count=int(par["spike_count"]),
        count_rel_err=0.0 if passed else 1.0,
        exact_tick_f1=1.0 if raster_eq else 0.0,
        tol_tick_f1=1.0 if raster_eq else 0.0,
        tick_tolerance=0,
        max_count_rel_err=0.0,
        min_f1=1.0,
        work_matched=work_eq,
        reason=reason,
    )


def _match_f1(
    ref_ticks: np.ndarray,
    ref_cells: np.ndarray,
    cand_ticks: np.ndarray,
    cand_cells: np.ndarray,
    tol: int,
) -> float:
    n_ref = len(ref_ticks)
    n_cand = len(cand_ticks)
    if n_ref == 0 and n_cand == 0:
        return 1.0
    if n_ref == 0 or n_cand == 0:
        return 0.0

    ref_by_cell: dict[int, list[int]] = defaultdict(list)
    for t, c in zip(ref_ticks.tolist(), ref_cells.tolist()):
        ref_by_cell[c].append(t)
    cand_by_cell: dict[int, list[int]] = defaultdict(list)
    for t, c in zip(cand_ticks.tolist(), cand_cells.tolist()):
        cand_by_cell[c].append(t)

    matched = 0
    for cell, r_list in ref_by_cell.items():
        c_list = cand_by_cell.get(cell)
        if not c_list:
            continue
        r_list.sort()
        c_list.sort()
        i = 0
        j = 0
        nr = len(r_list)
        nc = len(c_list)
        while i < nr and j < nc:
            diff = r_list[i] - c_list[j]
            if abs(diff) <= tol:
                matched += 1
                i += 1
                j += 1
            elif diff < 0:
                i += 1
            else:
                j += 1
    return (2.0 * matched) / (n_ref + n_cand)


def verify_cross_simulator_parity(
    ref_ticks: np.ndarray,
    ref_cells: np.ndarray,
    cand_ticks: np.ndarray,
    cand_cells: np.ndarray,
    simulator: str,
    track: str,
    reference: str = "binn_seq",
    max_count_rel_err: float = 0.05,
    min_f1: float = 0.95,
    tick_tol: int = 1,
) -> ParityReport:
    """Compare candidate simulator spike raster against BINN sequential reference."""
    n_ref = int(len(ref_ticks))
    n_cand = int(len(cand_ticks))
    if n_ref == 0:
        count_rel_err = 0.0 if n_cand == 0 else 1.0
    else:
        count_rel_err = abs(n_cand - n_ref) / float(n_ref)

    exact_f1 = _match_f1(ref_ticks, ref_cells, cand_ticks, cand_cells, tol=0)
    tol_f1 = _match_f1(ref_ticks, ref_cells, cand_ticks, cand_cells, tol=tick_tol)
    exact_match = (n_ref == n_cand) and (exact_f1 == 1.0)
    passed = (count_rel_err <= max_count_rel_err) and (tol_f1 >= min_f1)
    reason = ""
    if not passed:
        reason = (
            f"{simulator}({track}) failed parity vs {reference}: "
            f"count_rel_err={count_rel_err:.4f} (max {max_count_rel_err}), "
            f"tol_tick_f1={tol_f1:.4f} (min {min_f1}), exact_tick_f1={exact_f1:.4f}"
        )
    return ParityReport(
        simulator=simulator,
        reference=reference,
        track=track,
        passed=passed,
        exact_match=exact_match,
        ref_spike_count=n_ref,
        cand_spike_count=n_cand,
        count_rel_err=count_rel_err,
        exact_tick_f1=exact_f1,
        tol_tick_f1=tol_f1,
        tick_tolerance=tick_tol,
        max_count_rel_err=max_count_rel_err,
        min_f1=min_f1,
        work_matched=None,
        reason=reason,
    )
