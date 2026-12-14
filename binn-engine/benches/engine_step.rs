use std::hint::black_box;

use binn_core::{Csr, Rng};
use binn_engine::{
    matched_null, Cell, Engine, RestingNull, RestingRaster, DEFAULT_TAU_M, PLATEAU_THRESHOLD,
};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};

fn engine_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_step");
    group.throughput(Throughput::Elements(1_024));
    group.bench_function("1024_external_events", |b| {
        b.iter(|| {
            let mut engine = Engine::with_cells(1_024);
            for cell in 0..1_024u32 {
                engine.inject(cell, 0, 1);
            }
            black_box(engine.step_until(1));
        });
    });

    // Build a 4,096-cell, ~524k-edge graph to measure repeated `max_synaptic_delay`
    // queries across multi-window stepping.
    let n = 4_096usize;
    let mut rng = Rng::new(0xE16E_BE1C);
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let mut r: Vec<u32> = (0..128).map(|_| rng.gen_index(n) as u32).collect();
        r.sort_unstable();
        r.dedup();
        rows.push(r);
    }
    let csr = Csr::from_adjacency(&rows);
    let weights = vec![0.05f32; csr.nnz()];
    let mut connected = Engine::with_cells(n);
    connected.set_connectivity(csr, weights);
    group.throughput(Throughput::Elements(connected.conn.nnz() as u64));
    group.bench_function("max_synaptic_delay_500k", |b| {
        b.iter(|| {
            black_box(connected.max_synaptic_delay());
        });
    });
    group.finish();
}

fn resting_nulls(c: &mut Criterion) {
    let mut group = c.benchmark_group("resting_nulls");
    let n_cells = 1_024usize;
    let ticks = 128usize;
    let k = 128usize;
    let mut rng = Rng::new(0xAE57_BE1C);
    let spikes_by_tick: Vec<Vec<u32>> = (0..ticks)
        .map(|_| {
            let mut row: Vec<u32> = (0..k).map(|_| rng.gen_index(n_cells) as u32).collect();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();
    let raster = RestingRaster {
        n_cells,
        spikes_by_tick,
    };
    group.throughput(Throughput::Elements((ticks * k) as u64));
    group.bench_function("rate_matched_1024x128", |b| {
        b.iter(|| {
            black_box(matched_null(
                black_box(&raster),
                RestingNull::RateMatched,
                7,
            ));
        });
    });
    group.bench_function("activity_matched_1024x128", |b| {
        b.iter(|| {
            black_box(matched_null(
                black_box(&raster),
                RestingNull::ActivityMatched,
                7,
            ));
        });
    });
    group.finish();
}

fn dendritic_plateau_gating(c: &mut Criterion) {
    let mut group = c.benchmark_group("dendritic_plateau_gating");
    let taus = [8.0f32, 5.0, 2.5, 1.5];
    group.throughput(Throughput::Elements(37 * 32));
    group.bench_function("37_cells_32_ticks_heterogeneous", |b| {
        b.iter(|| {
            let mut cells = vec![Cell::new(DEFAULT_TAU_M); 37];
            let mut spikes = 0u32;
            for t in 0..32u64 {
                for (h, cell) in cells.iter_mut().enumerate() {
                    cell.advance_to_heterogeneous(t, &taus);
                    if t == 7 || t == 8 {
                        cell.deposit_compartment(0, 0.35 + (h as f32) * 1e-3);
                    }
                    if t == 14 || t == 15 {
                        cell.deposit_compartment(2, 0.45);
                    }
                    let v_c = cell.coupled_compartment_voltage(2, 3.0);
                    if cell.plateau_gated_fire(v_c >= PLATEAU_THRESHOLD, 1.15) {
                        spikes += 1;
                    }
                }
            }
            black_box(spikes);
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    engine_step,
    resting_nulls,
    dendritic_plateau_gating
);
criterion_main!(benches);
