"""Native Norse + PyTorch sparse CSR adapter for the canonical single-compartment LIF track."""

from __future__ import annotations

import math
from pathlib import Path
import time
import numpy as np

from scripts.benchmarks.adapter_base import AdapterResult
from scripts.benchmarks.fixture_io import (
    Fixture,
    count_synaptic_deliveries,
    csr_to_edges,
    hash_spike_raster,
    write_spike_raster,
)
from scripts.benchmarks.stats import peak_rss_bytes


def _build_delay_csr_matrices(fixture: Fixture):
    """Build per-delay transposed PyTorch sparse CSR matrices W_d (shape N x N, post x pre)."""
    import scipy.sparse as sp
    import torch

    pre, post, weights, delays, _ = csr_to_edges(fixture)
    n = fixture.n_cells
    mats: dict[int, torch.Tensor] = {}
    for d in range(1, fixture.max_delay + 1):
        mask = delays == d
        if not np.any(mask):
            continue
        coo = sp.coo_matrix(
            (weights[mask].astype(np.float32), (post[mask], pre[mask])),
            shape=(n, n),
            dtype=np.float32,
        )
        csr = coo.tocsr()
        crow = torch.from_numpy(csr.indptr.astype(np.int64))
        col = torch.from_numpy(csr.indices.astype(np.int64))
        val = torch.from_numpy(csr.data.astype(np.float32))
        mats[d] = torch.sparse_csr_tensor(crow, col, val, size=(n, n), dtype=torch.float32)
    return mats


def _build_external_by_tick(fixture: Fixture) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by_tick: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if fixture.n_events == 0:
        return by_tick
    ticks = fixture.event_ticks
    cells = fixture.event_cells.astype(np.int64)
    amounts = fixture.event_amounts.astype(np.float32)
    for t in np.unique(ticks):
        m = ticks == t
        by_tick[int(t)] = (cells[m], amounts[m])
    return by_tick


class NorseAdapter:
    name = "norse"
    supported_tracks = ("single_lif",)

    def run(
        self,
        fixture: Fixture,
        warmup: int = 1,
        dump_spikes_path: Path | None = None,
    ) -> AdapterResult:
        if fixture.track != "single_lif":
            raise ValueError(f"NorseAdapter only supports 'single_lif' track (got {fixture.track})")

        import torch
        import norse
        from norse.torch.functional.lif_box import (
            LIFBoxFeedForwardState,
            LIFBoxParameters,
            lif_box_feed_forward_step,
        )

        torch.manual_seed(fixture.seed)
        mats = _build_delay_csr_matrices(fixture)
        ext_by_tick = _build_external_by_tick(fixture)

        n = fixture.n_cells
        ring_len = fixture.max_delay + 1
        beta = math.exp(-1.0 / fixture.effective_tau_m)
        # lif_box_feed_forward_step computes: v_new = v + dt * tau_mem_inv * (-v + inp)
        # Setting tau_mem_inv = 1 - beta and scaling inp by 1 / (1 - beta) yields
        # v_new = beta * v + impulse identically.
        tau_mem_inv = 1.0 - beta
        inv_scale = 1.0 / tau_mem_inv
        decay_theta = math.exp(-1.0 / fixture.tau_theta)
        theta_rest = float(fixture.theta_rest)
        delta_theta = float(fixture.delta_theta)

        tau_mem_inv_t = torch.tensor(tau_mem_inv, dtype=torch.float32)
        v_leak_t = torch.tensor(0.0, dtype=torch.float32)
        v_reset_t = torch.tensor(0.0, dtype=torch.float32)

        def execute(record: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
            state = LIFBoxFeedForwardState(v=torch.zeros(n, dtype=torch.float32))
            theta = torch.full((n,), theta_rest, dtype=torch.float32)
            ring = [torch.zeros(n, dtype=torch.float32) for _ in range(ring_len)]
            sp_ticks_list: list[np.ndarray] = []
            sp_cells_list: list[np.ndarray] = []

            with torch.no_grad():
                for t in range(1, fixture.ticks + 1):
                    # Relax adaptive threshold
                    theta.sub_(theta_rest).mul_(decay_theta).add_(theta_rest)

                    slot = t % ring_len
                    inp = ring[slot]
                    ring[slot] = torch.zeros(n, dtype=torch.float32)
                    ext = ext_by_tick.get(t)
                    if ext is not None:
                        idx_arr, amt_arr = ext
                        inp.index_add_(0, torch.from_numpy(idx_arr), torch.from_numpy(amt_arr))

                    p = LIFBoxParameters(
                        tau_mem_inv=tau_mem_inv_t,
                        v_leak=v_leak_t,
                        v_th=theta,
                        v_reset=v_reset_t,
                    )
                    z, state = lif_box_feed_forward_step(inp * inv_scale, state, p=p, dt=1.0)
                    if torch.any(z > 0):
                        theta.add_(z, alpha=delta_theta)
                        if record:
                            fired_idx = torch.nonzero(z > 0, as_tuple=False).view(-1).numpy()
                            sp_cells_list.append(fired_idx.astype(np.uint32))
                            sp_ticks_list.append(
                                np.full(len(fired_idx), t, dtype=np.uint64)
                            )
                        for d, mat in mats.items():
                            if t + d <= fixture.ticks:
                                ring[(t + d) % ring_len].add_(torch.mv(mat, z))
            return sp_ticks_list, sp_cells_list

        for _ in range(max(0, warmup)):
            execute(record=False)

        t0 = time.perf_counter()
        sp_ticks_list, sp_cells_list = execute(record=True)
        wall_secs = time.perf_counter() - t0

        if sp_ticks_list:
            sp_ticks = np.concatenate(sp_ticks_list)
            sp_cells = np.concatenate(sp_cells_list)
        else:
            sp_ticks = np.empty(0, dtype=np.uint64)
            sp_cells = np.empty(0, dtype=np.uint32)

        if dump_spikes_path is not None:
            write_spike_raster(dump_spikes_path, sp_ticks, sp_cells)

        deliveries = count_synaptic_deliveries(fixture, sp_ticks, sp_cells)
        dps = deliveries / wall_secs if wall_secs > 0.0 else 0.0
        return AdapterResult(
            simulator=self.name,
            track=fixture.track,
            wall_secs=wall_secs,
            synaptic_deliveries=deliveries,
            synaptic_deliveries_per_sec=dps,
            source_spikes=int(len(sp_ticks)),
            peak_rss_bytes=peak_rss_bytes(),
            spike_count=int(len(sp_ticks)),
            spike_raster_sha256=hash_spike_raster(sp_ticks, sp_cells),
            extra={"norse_version": norse.__version__, "torch_version": torch.__version__},
        )


def get_adapter() -> NorseAdapter:
    return NorseAdapter()
