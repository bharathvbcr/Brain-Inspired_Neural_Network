"""Native Brian2 adapter supporting both single-compartment LIF and K=4 dendritic LIF tracks."""

from __future__ import annotations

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


class Brian2Adapter:
    name = "brian2"
    supported_tracks = ("single_lif", "dendritic_lif")

    def run(
        self,
        fixture: Fixture,
        warmup: int = 1,
        dump_spikes_path: Path | None = None,
    ) -> AdapterResult:
        import brian2 as b2

        # Use numpy target for reliable cross-platform compilation without
        # runtime C++ compilation overhead dominating short/medium runs.
        b2.prefs.codegen.target = "numpy"
        b2.BrianLogger.log_level_error()

        pre, post, weights, delays, branches = csr_to_edges(fixture)
        ms = b2.ms
        dt = 1.0 * ms
        # Run 0..=ticks (inclusive) so events at tick `fixture.ticks` are processed.
        duration = (fixture.ticks + 1) * ms

        def build_network() -> tuple[b2.Network, b2.SpikeMonitor]:
            b2.start_scope()
            b2.defaultclock.dt = dt

            ns = {
                "tau_m": fixture.effective_tau_m * ms,
                "tau_m_dend": fixture.tau_m * ms,
                "tau_d": fixture.tau_d * ms,
                "g_c": float(fixture.g_c),
                "theta_rest": float(fixture.theta_rest),
                "tau_theta": fixture.tau_theta * ms,
                "delta_theta": float(fixture.delta_theta),
            }

            if fixture.track == "single_lif":
                eqs = """
                dv/dt = -v / tau_m : 1
                dtheta/dt = (theta_rest - theta) / tau_theta : 1
                """
                neurons = b2.NeuronGroup(
                    fixture.n_cells,
                    eqs,
                    threshold="v >= theta",
                    reset="v = 0.0; theta += delta_theta",
                    method="exact",
                    namespace=ns,
                    dt=dt,
                )
                neurons.v = 0.0
                neurons.theta = fixture.theta_rest
            else:
                eqs = """
                dv_d0/dt = -v_d0 / tau_d : 1
                dv_d1/dt = -v_d1 / tau_d : 1
                dv_d2/dt = -v_d2 / tau_d : 1
                dv_d3/dt = -v_d3 / tau_d : 1
                dv/dt = (-v + g_c * ((v_d0 - v) + (v_d1 - v) + (v_d2 - v) + (v_d3 - v))) / tau_m_dend : 1
                dtheta/dt = (theta_rest - theta) / tau_theta : 1
                """
                neurons = b2.NeuronGroup(
                    fixture.n_cells,
                    eqs,
                    threshold="v >= theta",
                    reset="v = 0.0; theta += delta_theta",
                    method="exact",
                    namespace=ns,
                    dt=dt,
                )
                neurons.v = 0.0
                neurons.v_d0 = 0.0
                neurons.v_d1 = 0.0
                neurons.v_d2 = 0.0
                neurons.v_d3 = 0.0
                neurons.theta = fixture.theta_rest

            objs: list[object] = [neurons]

            # External stimulus via SpikeGeneratorGroup running at `start` so
            # 0-delay external synapses deliver at the exact same tick before `thresholds`.
            ev_ticks = fixture.event_ticks
            ev_cells = fixture.event_cells
            ev_branches = fixture.event_branches
            ev_amounts = fixture.event_amounts

            if fixture.track == "single_lif":
                ext_idx = np.arange(fixture.n_events, dtype=np.int32)
                ext_gen = b2.SpikeGeneratorGroup(
                    fixture.n_events,
                    ext_idx,
                    ev_ticks.astype(np.float64) * ms,
                    dt=dt,
                    when="start",
                )
                ext_syn = b2.Synapses(
                    ext_gen,
                    neurons,
                    model="w_ext : 1",
                    on_pre="v_post += w_ext",
                    dt=dt,
                )
                ext_syn.connect(i=ext_idx, j=ev_cells.astype(np.int32))
                ext_syn.w_ext = ev_amounts.astype(np.float64)
                ext_syn.delay = 0.0 * ms
                objs.extend([ext_gen, ext_syn])

                rec_syn = b2.Synapses(
                    neurons,
                    neurons,
                    model="w : 1",
                    on_pre="v_post += w",
                    dt=dt,
                )
                rec_syn.connect(i=pre, j=post)
                rec_syn.w = weights.astype(np.float64)
                rec_syn.delay = delays.astype(np.float64) * ms
                objs.append(rec_syn)
            else:
                for b in range(4):
                    mask_ext = ev_branches == b
                    if np.any(mask_ext):
                        n_b = int(np.count_nonzero(mask_ext))
                        b_idx = np.arange(n_b, dtype=np.int32)
                        ext_gen = b2.SpikeGeneratorGroup(
                            n_b,
                            b_idx,
                            ev_ticks[mask_ext].astype(np.float64) * ms,
                            dt=dt,
                            when="start",
                        )
                        ext_syn = b2.Synapses(
                            ext_gen,
                            neurons,
                            model="w_ext : 1",
                            on_pre=f"v_d{b}_post += w_ext; v_post += {fixture.g_c} * w_ext",
                            dt=dt,
                        )
                        ext_syn.connect(i=b_idx, j=ev_cells[mask_ext].astype(np.int32))
                        ext_syn.w_ext = ev_amounts[mask_ext].astype(np.float64)
                        ext_syn.delay = 0.0 * ms
                        objs.extend([ext_gen, ext_syn])

                    mask_rec = branches == b
                    if np.any(mask_rec):
                        rec_syn = b2.Synapses(
                            neurons,
                            neurons,
                            model="w : 1",
                            on_pre=f"v_d{b}_post += w; v_post += {fixture.g_c} * w",
                            dt=dt,
                        )
                        rec_syn.connect(i=pre[mask_rec], j=post[mask_rec])
                        rec_syn.w = weights[mask_rec].astype(np.float64)
                        rec_syn.delay = delays[mask_rec].astype(np.float64) * ms
                        objs.append(rec_syn)

            mon = b2.SpikeMonitor(neurons, when="thresholds")
            objs.append(mon)

            net = b2.Network(*objs)
            net.schedule = ["start", "groups", "synapses", "thresholds", "resets", "end"]
            net.store("init")
            return net, mon

        net, mon = build_network()

        for _ in range(max(0, warmup)):
            net.restore("init")
            net.run(duration)

        net.restore("init")
        t0 = time.perf_counter()
        net.run(duration)
        wall_secs = time.perf_counter() - t0

        sp_ticks = np.rint(np.asarray(mon.t / ms, dtype=np.float64)).astype(np.uint64)
        sp_cells = np.asarray(mon.i, dtype=np.uint32)
        # Canonical chronological order (tick, cell)
        if len(sp_ticks) > 0:
            order = np.lexsort((sp_cells, sp_ticks))
            sp_ticks = sp_ticks[order]
            sp_cells = sp_cells[order]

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
            extra={"brian2_version": b2.__version__, "codegen_target": "numpy"},
        )


def get_adapter() -> Brian2Adapter:
    return Brian2Adapter()
