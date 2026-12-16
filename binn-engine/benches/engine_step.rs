use std::hint::black_box;

use binn_core::{Csr, Rng};
use binn_engine::{matched_null, Engine, RestingNull, RestingRaster};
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

    // Heterogeneous per-synapse delays (1..=16 ticks) on a 1,024-cell sparse graph.
    let het_n = 1_024usize;
    let mut het_rng = Rng::new(0xDE1A_7001);
    let mut het_rows = Vec::with_capacity(het_n);
    for _ in 0..het_n {
        let mut r: Vec<u32> = (0..32).map(|_| het_rng.gen_index(het_n) as u32).collect();
        r.sort_unstable();
        r.dedup();
        het_rows.push(r);
    }
    let het_csr = Csr::from_adjacency(&het_rows);
    let het_nnz = het_csr.nnz();
    let het_weights = vec![0.15f32; het_nnz];
    let het_delays: Vec<u64> = (0..het_nnz)
        .map(|_| (het_rng.gen_index(16) as u64) + 1)
        .collect();
    let mut het_engine = Engine::with_cells(het_n);
    het_engine.set_connectivity_with_delays(het_csr, het_weights, het_delays);
    group.throughput(Throughput::Elements(64));
    group.bench_function("heterogeneous_delay_step_1024", |b| {
        b.iter(|| {
            het_engine.reset_state();
            for cell in 0..64u32 {
                het_engine.force_spike(cell, 1);
            }
            black_box(het_engine.step_until(32));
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

criterion_group!(benches, engine_step, resting_nulls);
criterion_main!(benches);
