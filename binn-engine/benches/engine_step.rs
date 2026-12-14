use std::hint::black_box;

use binn_core::{Csr, Rng};
use binn_engine::{matched_null, Engine, RestingNull, RestingRaster};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};

fn build_connected_fixture(
    n_cells: usize,
    fan_out: usize,
    ticks: u64,
    seed: u64,
) -> (Engine, Vec<(u32, u8, u64, f32)>) {
    let mut rng = Rng::new(seed);
    let mut row_ptr = Vec::with_capacity(n_cells + 1);
    let mut col = Vec::with_capacity(n_cells * fan_out);
    let mut weights = Vec::with_capacity(n_cells * fan_out);
    let mut seen_stamp = vec![0u32; n_cells];
    let mut targets = Vec::with_capacity(fan_out);
    let w_scale = 0.28f32 / (fan_out as f32).sqrt();

    row_ptr.push(0u32);
    for pre in 0..n_cells {
        let stamp = (pre as u32) + 1;
        seen_stamp[pre] = stamp;
        targets.clear();
        while targets.len() < fan_out {
            let post = rng.gen_index(n_cells);
            if seen_stamp[post] != stamp {
                seen_stamp[post] = stamp;
                targets.push(post as u32);
            }
        }
        targets.sort_unstable();
        let is_inhib = pre % 5 == 4;
        for &post in &targets {
            col.push(post);
            let jitter = 0.8 + 0.4 * rng.next_f32();
            let w = if is_inhib {
                -1.4 * w_scale * jitter
            } else {
                w_scale * jitter
            };
            weights.push(w);
        }
        row_ptr.push(col.len() as u32);
    }

    let csr = Csr::from_parts_with_ncols(row_ptr, col, n_cells).expect("valid CSR");
    assert_eq!(csr.nnz(), n_cells * fan_out);
    let mut engine = Engine::with_cells(n_cells);
    engine.set_connectivity(csr, weights);

    let driven_per_tick = ((n_cells * 3) / 200).clamp(4, 128);
    let mut events = Vec::with_capacity((ticks as usize) * driven_per_tick);
    for tick in 1..=ticks {
        for i in 0..driven_per_tick {
            let cell = rng.gen_index(n_cells) as u32;
            events.push((cell, (i % 4) as u8, tick, 1.15f32));
        }
    }
    (engine, events)
}

fn engine_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_step");
    let ticks = 20u64;

    for &(label, n_cells, fan_out, seed) in &[
        (
            "connected_step_100k_synapses",
            2_000usize,
            50usize,
            0xE16E_0100u64,
        ),
        (
            "connected_step_1m_synapses",
            10_000usize,
            100usize,
            0xE16E_1000u64,
        ),
    ] {
        let (mut engine, events) = build_connected_fixture(n_cells, fan_out, ticks, seed);

        // Verify the connected graph actually propagates spikes and synaptic deliveries.
        for &(cell, branch, tick, amount) in &events {
            engine.inject_weighted(cell, branch, tick, amount);
        }
        let probe_spikes = engine.step_until(ticks);
        let probe_work = engine.work();
        assert!(
            !probe_spikes.is_empty() && probe_work.synaptic_deliveries > 0,
            "{label}: connected graph must emit spikes and synaptic deliveries"
        );

        group.throughput(Throughput::Elements(probe_work.synaptic_deliveries));
        group.sample_size(10);
        group.bench_function(label, |b| {
            b.iter(|| {
                engine.reset_state();
                engine.reset_work();
                for &(cell, branch, tick, amount) in &events {
                    engine.inject_weighted(cell, branch, tick, amount);
                }
                black_box(engine.step_until(ticks));
            });
        });
    }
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
