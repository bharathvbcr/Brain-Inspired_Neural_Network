"""Binary CSR + stimulus fixture loader (`BINNFIX1`) and spike raster IO (`BINNSPK1`)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

FIXTURE_MAGIC = b"BINNFIX1"
FIXTURE_VERSION = 1
HEADER_FMT = "<8s8IQ6f"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
assert HEADER_BYTES == 72

SPIKE_RASTER_MAGIC = b"BINNSPK1"

TOPOLOGY_NAMES = {0: "er", 1: "modular"}
TRACK_NAMES = {0: "single_lif", 1: "dendritic_lif"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Fixture:
    topology: str
    track: str
    n_cells: int
    nnz: int
    n_events: int
    ticks: int
    max_delay: int
    seed: int
    tau_m: float
    tau_d: float
    g_c: float
    theta_rest: float
    tau_theta: float
    delta_theta: float
    effective_tau_m: float
    row_ptr: np.ndarray
    col: np.ndarray
    weights: np.ndarray
    delays: np.ndarray
    event_ticks: np.ndarray
    event_cells: np.ndarray
    event_branches: np.ndarray
    event_amounts: np.ndarray
    fixture_sha256: str


def load_fixture(bin_path: Path, meta_path: Path | None = None) -> Fixture:
    bin_path = Path(bin_path)
    raw = bin_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()

    if meta_path is None:
        candidate = bin_path.with_suffix(".meta.json")
        if candidate.is_file():
            meta_path = candidate
    if meta_path is not None and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("fixture_sha256")
        if expected_sha and expected_sha != actual_sha:
            raise ValueError(
                f"fixture SHA-256 mismatch for {bin_path}: expected {expected_sha}, got {actual_sha}"
            )

    if len(raw) < HEADER_BYTES:
        raise ValueError(f"fixture {bin_path} truncated ({len(raw)} < {HEADER_BYTES} bytes)")

    fields = struct.unpack_from(HEADER_FMT, raw, 0)
    magic = fields[0]
    if magic != FIXTURE_MAGIC:
        raise ValueError(f"invalid fixture magic {magic!r} (expected {FIXTURE_MAGIC!r})")
    version = fields[1]
    if version != FIXTURE_VERSION:
        raise ValueError(f"unsupported fixture version {version}")

    topology = TOPOLOGY_NAMES[fields[2]]
    track = TRACK_NAMES[fields[3]]
    n_cells = int(fields[4])
    nnz = int(fields[5])
    n_events = int(fields[6])
    ticks = int(fields[7])
    max_delay = int(fields[8])
    seed = int(fields[9])
    tau_m, tau_d, g_c, theta_rest, tau_theta, delta_theta = (float(x) for x in fields[10:16])

    offset = HEADER_BYTES

    def take(dtype: np.dtype, count: int) -> np.ndarray:
        nonlocal offset
        nbytes = count * dtype.itemsize
        if offset + nbytes > len(raw):
            raise ValueError(f"fixture {bin_path} truncated at byte {offset} (need {nbytes})")
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=offset).copy()
        offset += nbytes
        return arr

    u32 = np.dtype("<u4")
    f32 = np.dtype("<f4")
    row_ptr = take(u32, n_cells + 1)
    col = take(u32, nnz)
    weights = take(f32, nnz)
    delays = take(u32, nnz)
    event_ticks = take(u32, n_events)
    event_cells = take(u32, n_events)
    event_branches = take(u32, n_events)
    event_amounts = take(f32, n_events)

    if nnz > 0 and int(delays.min()) < 1:
        raise ValueError("fixture violates positive integer delay invariant (delay >= 1)")

    effective_tau_m = 10.0 if track == "single_lif" else tau_m
    return Fixture(
        topology=topology,
        track=track,
        n_cells=n_cells,
        nnz=nnz,
        n_events=n_events,
        ticks=ticks,
        max_delay=max_delay,
        seed=seed,
        tau_m=tau_m,
        tau_d=tau_d,
        g_c=g_c,
        theta_rest=theta_rest,
        tau_theta=tau_theta,
        delta_theta=delta_theta,
        effective_tau_m=effective_tau_m,
        row_ptr=row_ptr,
        col=col,
        weights=weights,
        delays=delays,
        event_ticks=event_ticks,
        event_cells=event_cells,
        event_branches=event_branches,
        event_amounts=event_amounts,
        fixture_sha256=actual_sha,
    )


def csr_to_edges(
    fixture: Fixture,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand CSR `row_ptr` into `(pre, post, weights, delays, branches)`."""
    counts = np.diff(fixture.row_ptr).astype(np.int64)
    pre = np.repeat(np.arange(fixture.n_cells, dtype=np.int32), counts)
    post = fixture.col.astype(np.int32, copy=False)
    branches = (np.arange(fixture.nnz, dtype=np.uint32) % 4).astype(np.uint8)
    return pre, post, fixture.weights, fixture.delays, branches


def hash_spike_raster(ticks: np.ndarray, cells: np.ndarray) -> str:
    """Compute SHA-256 over `(tick: u64, cell: u32)` pairs matching Rust `hash_spike_log`."""
    ticks_u64 = np.ascontiguousarray(ticks, dtype="<u8")
    cells_u32 = np.ascontiguousarray(cells, dtype="<u4")
    if ticks_u64.shape != cells_u32.shape:
        raise ValueError("ticks and cells shapes must match")
    h = hashlib.sha256()
    h.update(struct.pack("<Q", len(ticks_u64)))
    if len(ticks_u64) > 0:
        dt = np.dtype([("t", "<u8"), ("c", "<u4")], align=False)
        pairs = np.empty(len(ticks_u64), dtype=dt)
        pairs["t"] = ticks_u64
        pairs["c"] = cells_u32
        h.update(pairs.tobytes())
    return h.hexdigest()


def write_spike_raster(path: Path, ticks: np.ndarray, cells: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ticks_u64 = np.ascontiguousarray(ticks, dtype="<u8")
    cells_u32 = np.ascontiguousarray(cells, dtype="<u4")
    with path.open("wb") as fh:
        fh.write(SPIKE_RASTER_MAGIC)
        fh.write(struct.pack("<Q", len(ticks_u64)))
        fh.write(ticks_u64.tobytes())
        fh.write(cells_u32.tobytes())


def read_spike_raster(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != SPIKE_RASTER_MAGIC:
        raise ValueError(f"invalid spike raster file: {path}")
    (count,) = struct.unpack_from("<Q", raw, 8)
    offset = 16
    ticks = np.frombuffer(raw, dtype="<u8", count=count, offset=offset).copy()
    offset += count * 8
    cells = np.frombuffer(raw, dtype="<u4", count=count, offset=offset).copy()
    return ticks, cells


def count_synaptic_deliveries(
    fixture: Fixture, spike_ticks: np.ndarray, spike_cells: np.ndarray
) -> int:
    """Count total delivered events (external + recurrent arriving within `1..=ticks`)."""
    total = int(fixture.n_events)
    if len(spike_ticks) == 0 or fixture.nnz == 0:
        return total
    row_ptr = fixture.row_ptr
    delays = fixture.delays
    ticks_limit = int(fixture.ticks)
    # Fast vectorized path when max_delay == 1 or for ticks <= ticks_limit - max_delay.
    degrees = np.diff(row_ptr).astype(np.int64)
    safe_mask = spike_ticks <= (ticks_limit - fixture.max_delay)
    total += int(degrees[spike_cells[safe_mask]].sum())
    tail_idx = np.nonzero(~safe_mask)[0]
    for idx in tail_idx:
        t_sp = int(spike_ticks[idx])
        c_sp = int(spike_cells[idx])
        s = int(row_ptr[c_sp])
        e = int(row_ptr[c_sp + 1])
        if e > s:
            total += int(np.count_nonzero(t_sp + delays[s:e] <= ticks_limit))
    return total

