"""Native snnTorch + PyTorch sparse CSR adapter for the canonical single-compartment LIF track."""

from __future__ import annotations

import math
from pathlib import Path
import time
import numpy as np

from scripts.benchmarks.adapter_base import AdapterResult
from scripts.benchmarks.adapter_norse import _build_delay_csr_matrices, _build_external_by_tick
from scripts.benchmarks.fixture_io import (
    Fixture,
    count_synaptic_deliveries,
    hash_spike_raster,
    write_spike_raster,
)
from scripts.benchmarks.stats import peak_rss_bytes


class SnnTorchAdapter:
    name = "snntorch"
    supported_tracks = ("single_lif",)

    def run(
        self,
        fixture: Fixture,
        warmup: int = 1,
        dump_spikes_path: Path | None = None,
    ) -> AdapterResult:
        if fixture.track != "single_lif":
            raise ValueError(
                f"SnnTorchAdapter only supports 'single_lif' track (got {fixture.track})"
            )

        import torch
        import snntorch as snn

        torch.manual_seed(fixture.seed)
        mats = _build_delay_csr_matrices(fixture)
        ext_by_tick = _build_external_by_tick(fixture)

        n = fixture.n_cells
        ring_len = fixture.max_delay + 1
        beta = math.exp(-1.0 / fixture.effective_tau_m)
        decay_theta = math.exp(-1.0 / fixture.tau_theta)
        theta_rest = float(fixture.theta_rest)
        delta_theta = float(fixture.delta_theta)

        def execute(record: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
            mem = torch.zeros(n, dtype=torch.float32)
            theta = torch.full((n,), theta_rest, dtype=torch.float32)
            lif = snn.Leaky(
                beta=beta,
                threshold=theta,
                reset_mechanism="zero",
                reset_delay=False,
                init_hidden=False,
            )
            ring = [torch.zeros(n, dtype=torch.float32) for _ in range(ring_len)]
            sp_ticks_list: list[np.ndarray] = []
            sp_cells_list: list[np.ndarray] = []

            with torch.no_grad():
                for t in range(1, fixture.ticks + 1):
                    theta.sub_(theta_rest).mul_(decay_theta).add_(theta_rest)
                    lif.threshold = theta

                    slot = t % ring_len
                    inp = ring[slot]
                    ring[slot] = torch.zeros(n, dtype=torch.float32)
                    ext = ext_by_tick.get(t)
                    if ext is not None:
                        idx_arr, amt_arr = ext
                        inp.index_add_(0, torch.from_numpy(idx_arr), torch.from_numpy(amt_arr))

                    spk, mem = lif(inp, mem)
                    if torch.any(spk > 0):
                        theta.add_(spk, alpha=delta_theta)
                        if record:
                            fired_idx = torch.nonzero(spk > 0, as_tuple=False).view(-1).numpy()
                            sp_cells_list.append(fired_idx.astype(np.uint32))
                            sp_ticks_list.append(
                                np.full(len(fired_idx), t, dtype=np.uint64)
                            )
                        for d, mat in mats.items():
                            if t + d <= fixture.ticks:
                                ring[(t + d) % ring_len].add_(torch.mv(mat, spk))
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
            extra={"snntorch_version": snn.__version__, "torch_version": torch.__version__},
        )


def get_adapter() -> SnnTorchAdapter:
    return SnnTorchAdapter()
