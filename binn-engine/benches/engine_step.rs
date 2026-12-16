use std::hint::black_box;

use binn_core::{Csr, Rng, Tick};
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
    group.finish();
}

fn heterogeneous_fan_out(c: &mut Criterion) {
    let mut group = c.benchmark_group("heterogeneous_fan_out");
    let n = 4_096usize;
    let fanout_pairs = 64usize;
    let taps = 4usize;
    let mut rng = Rng::new(0xD31A_FA10);
    let mut rows = Vec::with_capacity(n);
    let mut weights = Vec::new();
    let mut delays: Vec<Tick> = Vec::new();
    let tap_delays: [Tick; 4] = [2, 6, 10, 14];
    for _ in 0..n {
        let mut targets: Vec<u32> = (0..fanout_pairs).map(|_| rng.gen_index(n) as u32).collect();
        targets.sort_unstable();
        targets.dedup();
        let mut row = Vec::with_capacity(targets.len() * taps);
        for (idx, &post) in targets.iter().enumerate() {
            // Group runs of consecutive targets by delay band so SoA batching
            // and dense cache streaming are both exercised.
            let d = tap_delays[(idx / 8) % taps];
            for _ in 0..taps {
                row.push(post);
                weights.push(0.01f32);
                delays.push(d);
            }
        }
        rows.push(row);
    }
    let csr = Csr::from_adjacency(&rows);
    let active_sources = 128usize;
    let scheduled_per_iter = (0..active_sources)
        .map(|s| csr.row_cols(s).len() as u64)
        .sum::<u64>();
    group.throughput(Throughput::Elements(scheduled_per_iter));

    // SoA heterogeneous fan-out (streams dense cols, edge_w, and syn.delays()).
    // `step_until(1)` fires all active sources at tick 1 and measures pure
    // `schedule_fan_out` throughput without delivering future ticks `3..=15`.
    let mut soa_engine = Engine::with_cells(n);
    soa_engine.set_connectivity_with_delays(csr.clone(), weights.clone(), delays.clone());
    group.bench_function("soa_4tap_heterogeneous_fan_out", |b| {
        b.iter(|| {
            soa_engine.reset_state();
            for cell in 0..active_sources as u32 {
                soa_engine.force_spike(cell, 1);
            }
            black_box(soa_engine.step_until(1));
        });
    });

    // Legacy AoS-striding heterogeneous fan-out (unsynced Synapse slice fallback).
    let mut aos_engine = Engine::with_cells(n);
    aos_engine.set_connectivity(csr, weights);
    for (i, &d) in delays.iter().enumerate() {
        aos_engine.syn.get_mut(i).expect("syn").delay = d;
    }
    group.bench_function("aos_4tap_heterogeneous_fan_out", |b| {
        b.iter(|| {
            aos_engine.reset_state();
            for cell in 0..active_sources as u32 {
                aos_engine.force_spike(cell, 1);
            }
            black_box(aos_engine.step_until(1));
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

criterion_group!(benches, engine_step, heterogeneous_fan_out, resting_nulls);
criterion_main!(benches);
