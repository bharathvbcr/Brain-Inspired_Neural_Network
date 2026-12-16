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
    group.finish();

    // Heterogeneous fan-out benchmark: compare dense SoA `edge_w` + `edge_delay`
    // with batched `TimingWheel::insert_batch_at` against AoS per-synapse `insert`
    // and uniform delay-1 fan-out on the same 4,096-cell / ~524k-edge graph.
    let mut fanout_group = c.benchmark_group("heterogeneous_fan_out");
    let mut d_rng = Rng::new(0xD31A_BE1C);
    let delays: Vec<u64> = (0..connected.conn.nnz())
        .map(|_| 1 + d_rng.gen_index(16) as u64)
        .collect();
    let conn_het = connected.conn.clone();
    let w_het = vec![0.02f32; conn_het.nnz()];

    let mut eng_soa = Engine::with_cells(n);
    eng_soa.set_connectivity_with_delays(conn_het.clone(), w_het.clone(), delays.clone());

    let mut eng_aos = Engine::with_cells(n);
    eng_aos.set_connectivity_with_delays(conn_het.clone(), w_het.clone(), delays);
    // Force AoS fallback path (simulating pre-SoA 32-byte Synapse stride + per-edge insert).
    let _ = eng_aos.syn.as_mut_slice();

    let mut eng_uniform = Engine::with_cells(n);
    eng_uniform.set_connectivity(conn_het, w_het);

    let fired_cells: Vec<u32> = (0..256u32).map(|k| k * 15).collect();
    let total_edges: u64 = fired_cells
        .iter()
        .map(|&c| eng_soa.conn.row_cols(c as usize).len() as u64)
        .sum();
    fanout_group.throughput(Throughput::Elements(total_edges));

    // Isolate fan-out scheduling (`step_until(1)` fires the 256 sources and
    // schedules all ~32k heterogeneous outgoing events without cell delivery noise).
    fanout_group.bench_function("soa_batched_schedule_256x128", |b| {
        b.iter(|| {
            eng_soa.reset_state();
            for &cell in &fired_cells {
                eng_soa.force_spike(cell, 1);
            }
            black_box(eng_soa.step_until(1));
        });
    });
    fanout_group.bench_function("aos_per_synapse_schedule_256x128", |b| {
        b.iter(|| {
            eng_aos.reset_state();
            for &cell in &fired_cells {
                eng_aos.force_spike(cell, 1);
            }
            black_box(eng_aos.step_until(1));
        });
    });
    fanout_group.bench_function("soa_uniform_schedule_256x128", |b| {
        b.iter(|| {
            eng_uniform.reset_state();
            for &cell in &fired_cells {
                eng_uniform.force_spike(cell, 1);
            }
            black_box(eng_uniform.step_until(1));
        });
    });
    fanout_group.finish();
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
