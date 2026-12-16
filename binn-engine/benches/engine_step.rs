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

    // Heterogeneous per-synapse delays (1..=16) to benchmark the non-uniform
    // `Engine::schedule_fan_out` hot path (GC5).
    let n_het = 1_024usize;
    let mut het_rng = Rng::new(0xDE1A_7001);
    let mut het_rows = Vec::with_capacity(n_het);
    for _ in 0..n_het {
        let mut r: Vec<u32> = (0..64).map(|_| het_rng.gen_index(n_het) as u32).collect();
        r.sort_unstable();
        r.dedup();
        het_rows.push(r);
    }
    let het_csr = Csr::from_adjacency(&het_rows);
    let het_nnz = het_csr.nnz();
    let het_weights = vec![0.02f32; het_nnz];
    let het_delays: Vec<u64> = (0..het_nnz)
        .map(|_| 1 + het_rng.gen_index(16) as u64)
        .collect();
    let mut het_engine = Engine::with_cells(n_het);
    het_engine.set_connectivity_with_delays(het_csr, het_weights, &het_delays);
    assert_eq!(het_engine.syn.uniform_delay(), None);
    let mut het_tick = 1u64;
    group.throughput(Throughput::Elements(32 * 64));
    group.bench_function("heterogeneous_fan_out_n1024_d16", |b| {
        b.iter(|| {
            for k in 0..32u32 {
                let cell = ((het_tick as u32).wrapping_mul(37).wrapping_add(k * 29)) & 1023;
                het_engine.force_spike(cell, het_tick);
            }
            let spikes = het_engine.step_until(het_tick + 16);
            het_tick += 20;
            black_box(spikes.len());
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
