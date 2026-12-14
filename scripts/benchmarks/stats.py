"""Robust spread statistics (median, IQR, MAD) and peak RSS helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import platform
import resource
from typing import Sequence


@dataclass(frozen=True)
class SpreadStats:
    count: int
    median: float
    q25: float
    q75: float
    iqr: float
    mad: float
    min: float
    max: float
    mean: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _quantile_sorted(vals: list[float], p: float) -> float:
    n = len(vals)
    if n == 1:
        return vals[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def compute_spread(samples: Sequence[float]) -> SpreadStats:
    if not samples:
        raise ValueError("compute_spread requires at least one sample")
    vals = sorted(float(x) for x in samples)
    median = _quantile_sorted(vals, 0.50)
    q25 = _quantile_sorted(vals, 0.25)
    q75 = _quantile_sorted(vals, 0.75)
    iqr = q75 - q25
    abs_devs = sorted(abs(x - median) for x in vals)
    mad = _quantile_sorted(abs_devs, 0.50)
    mean = sum(vals) / len(vals)
    return SpreadStats(
        count=len(vals),
        median=median,
        q25=q25,
        q75=q75,
        iqr=iqr,
        mad=mad,
        min=vals[0],
        max=vals[-1],
        mean=mean,
    )


def peak_rss_bytes() -> int:
    """Return peak resident set size of the current process in bytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return int(usage)
    return int(usage) * 1024
