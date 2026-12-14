use std::hint::black_box;

use binn_core::{Csr, Rng};
use binn_engine::{matched_null, CellId, Engine, PartitionPlan, RestingNull, RestingRaster, K};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};

const ACTIVE_N_CELLS: usize = 1_024;
const ACTIVE_SEEDS: [u64; 5] = [
    0xA11C_E001,
    0xA11C_E002,
    0xA11C_E003,
    0xA11C_E004,
    0xA11C_E005,
];

type ScheduledEvent = (u64, CellId, u8, f32);

fn build_active_schedule(
    seed: u64,
    n_cells: usize,
    n_ticks: u64,
    events_per_tick: usize,
) -> (Vec<ScheduledEvent>, Vec<ScheduledEvent>) {
    let mut rng = Rng::new(seed);
    // Warmup at tick 1: mix of sub-threshold (0.35..0.75) and supra-threshold
    // (1.15..1.45 -> spike, theta=1.2, active v_dend) so every cell is active.
    let mut warmup = Vec::with_capacity(n_cells);
    for cell in 0..n_cells as CellId {
        let branch = rng.gen_index(K) as u8;
        let amount = if rng.gen_index(2) == 0 {
            0.35 + 0.40 * rng.next_f32()
        } else {
            1.15 + 0.30 * rng.next_f32()
        };
        warmup.push((1u64, cell, branch, amount));
    }

    // Measured schedule over ticks 2..=n_ticks+1: mixed sub-threshold and
    // post-spike transitions across varied dt (1..=8 ticks).
    let mut measured = Vec::with_capacity(n_ticks as usize * events_per_tick);
    for step in 0..n_ticks {
        let tick = 2 + step;
        for _ in 0..events_per_tick {
            let cell = rng.gen_index(n_cells) as CellId;
            let branch = rng.gen_index(K) as u8;
            let amount = if rng.gen_index(3) == 0 {
                1.10 + 0.35 * rng.next_f32()
            } else {
                0.25 + 0.45 * rng.next_f32()
            };
            measured.push((tick, cell, branch, amount));
        }
    }
    (warmup, measured)
}

fn active_cell_stepping(c: &mut Criterion) {
    let mut group = c.benchmark_group("active_cell_stepping_1024");
    let seq_ticks = 32u64;
    let seq_events_per_tick = 256usize;
    let seq_updates = (seq_ticks as usize * seq_events_per_tick) as u64;
    group.throughput(Throughput::Elements(seq_updates));

    for (seed_idx, &seed) in ACTIVE_SEEDS.iter().enumerate() {
        let (warmup, measured) =
            build_active_schedule(seed, ACTIVE_N_CELLS, seq_ticks, seq_events_per_tick);
        let horizon = 2 + seq_ticks;
        group.bench_with_input(
            BenchmarkId::new("seq_subth_postspike", format!("seed{seed_idx}_{seed:#x}")),
            &seed,
            |b, _| {
                b.iter_batched(
                    || {
                        let mut eng = Engine::with_cells(ACTIVE_N_CELLS);
                        for &(t, cell, branch, amount) in &warmup {
                            eng.inject_weighted(cell, branch, t, amount);
                        }
                        let _ = eng.step_until(1);
                        for &(t, cell, branch, amount) in &measured {
                            eng.inject_weighted(cell, branch, t, amount);
                        }
                        eng
                    },
                    |mut eng| {
                        black_box(eng.step_until(horizon));
                        black_box(eng.work())
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }

    let wide_ticks = 16u64;
    let wide_events_per_tick = ACTIVE_N_CELLS;
    let wide_updates = (wide_ticks as usize * wide_events_per_tick) as u64;
    let empty_conn = Csr::empty(ACTIVE_N_CELLS);
    let plan = PartitionPlan::degree_balanced(&empty_conn, 4);
    group.throughput(Throughput::Elements(wide_updates));

    for (seed_idx, &seed) in ACTIVE_SEEDS.iter().enumerate() {
        let (warmup, measured) =
            build_active_schedule(seed, ACTIVE_N_CELLS, wide_ticks, wide_events_per_tick);
        let horizon = 2 + wide_ticks;
        group.bench_with_input(
            BenchmarkId::new("wide_partitioned", format!("seed{seed_idx}_{seed:#x}")),
            &seed,
            |b, _| {
                b.iter_batched(
                    || {
                        let mut eng = Engine::with_cells(ACTIVE_N_CELLS);
                        for &(t, cell, branch, amount) in &warmup {
                            eng.inject_weighted(cell, branch, t, amount);
                        }
                        let _ = eng.step_until(1);
                        for &(t, cell, branch, amount) in &measured {
                            eng.inject_weighted(cell, branch, t, amount);
                        }
                        eng
                    },
                    |mut eng| {
                        black_box(eng.step_until_partitioned(horizon, &plan));
                        black_box(eng.work())
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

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

criterion_group!(benches, engine_step, active_cell_stepping, resting_nulls);
criterion_main!(benches);
