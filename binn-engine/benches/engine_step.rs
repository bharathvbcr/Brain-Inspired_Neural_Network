use std::hint::black_box;

use binn_core::{Csr, Rng, Tick};
use binn_engine::{
    matched_null, Cell, Engine, RestingNull, RestingRaster, DELTA_THETA, K, TAU_THETA, THETA_REST,
    V_RESET,
};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};

const ACTIVE_CELL_COUNT: usize = 1_024;
const ACTIVE_CELL_SEEDS: [u64; 5] = [
    0xC311_0001,
    0xC311_0002,
    0xC311_0003,
    0xC311_0004,
    0xC311_0005,
];

/// Pre-LUT uncached `Cell::advance_to` baseline for direct A/B Criterion comparison.
fn advance_to_uncached_baseline(cell: &mut Cell, t: Tick) {
    assert!(
        t >= cell.last,
        "Cell::advance_to requires t >= last (t={t}, last={})",
        cell.last
    );
    let dt = t - cell.last;
    if dt == 0 {
        return;
    }
    let dtf = dt as f32;

    let dend_all_pos_zero = (cell.v_dend[0].to_bits()
        | cell.v_dend[1].to_bits()
        | cell.v_dend[2].to_bits()
        | cell.v_dend[3].to_bits()
        | cell.branches[0].to_bits()
        | cell.branches[1].to_bits()
        | cell.branches[2].to_bits()
        | cell.branches[3].to_bits())
        == 0
        && cell.tau_d.is_finite()
        && cell.tau_d > 0.0;

    let (decay_d, sum_i, sum_dev0) = if dend_all_pos_zero {
        (0.0f32, 0.0f32, 0.0f32)
    } else {
        let decay_d = (-dtf / cell.tau_d).exp();
        let mut sum_i = 0.0f32;
        let mut sum_dev0 = 0.0f32;
        for i in 0..K {
            let i_branch = cell.branches[i];
            let vd0 = cell.v_dend[i];
            sum_i += i_branch;
            sum_dev0 += vd0 - i_branch;
            cell.v_dend[i] = i_branch + (vd0 - i_branch) * decay_d;
        }
        (decay_d, sum_i, sum_dev0)
    };

    let g = cell.g_c;
    if g == 0.0 {
        if !(cell.v.to_bits() == 0 && cell.tau_m.is_finite() && cell.tau_m > 0.0) {
            let decay_s = (-dtf / cell.tau_m).exp();
            cell.v *= decay_s;
        }
    } else {
        let k_g = (K as f32) * g;
        let alpha = (1.0 + k_g) / cell.tau_m;
        let scale = g / cell.tau_m;
        if !(dend_all_pos_zero
            && cell.v.to_bits() == 0
            && cell.tau_m.is_finite()
            && cell.tau_m > 0.0
            && g.is_finite()
            && g >= 0.0
            && alpha.is_finite()
            && scale.is_finite())
        {
            let v0 = cell.v;
            let e_a = (-alpha * dtf).exp();
            let particular_const = if alpha.abs() < 1e-12 {
                scale * sum_i * dtf
            } else {
                scale * sum_i * (1.0 - e_a) / alpha
            };
            let particular_exp = if sum_dev0.abs() < 1e-20 {
                0.0
            } else {
                let inv_td = 1.0 / cell.tau_d;
                let diff = alpha - inv_td;
                let integral = if diff.abs() < 1e-7 {
                    dtf * e_a
                } else {
                    (decay_d - e_a) / diff
                };
                scale * sum_dev0 * integral
            };
            cell.v = e_a * v0 + particular_const + particular_exp;
        }
    }

    if cell.theta != THETA_REST {
        if cell.theta.to_bits() == f32::INFINITY.to_bits() && dtf <= 2000.0 {
            // Muted cell stays at +INF.
        } else {
            let decay_th = (-dtf / TAU_THETA).exp();
            cell.theta = THETA_REST + (cell.theta - THETA_REST) * decay_th;
        }
    }

    cell.last = t;
}

fn build_active_workload(seed: u64, post_spike: bool) -> (Vec<Cell>, Vec<Tick>) {
    let mut rng = Rng::new(seed);
    let mut cells = Vec::with_capacity(ACTIVE_CELL_COUNT);
    let mut dts = Vec::with_capacity(ACTIVE_CELL_COUNT);
    for _ in 0..ACTIVE_CELL_COUNT {
        let mut cell = Cell::default_params();
        for vd in &mut cell.v_dend {
            let r = (rng.gen_index(1_000) as f32) / 1_000.0;
            *vd = 0.05 + 0.75 * r;
        }
        if post_spike {
            cell.v = V_RESET;
            let steps = 1 + rng.gen_index(4);
            cell.theta = THETA_REST + (steps as f32) * DELTA_THETA;
        } else {
            let r = (rng.gen_index(1_000) as f32) / 1_000.0;
            cell.v = 0.05 + 0.80 * r;
            cell.theta = THETA_REST;
        }
        let dt = 1 + (rng.gen_index(64) as Tick);
        cells.push(cell);
        dts.push(dt);
    }
    (cells, dts)
}

fn cell_advance_to(c: &mut Criterion) {
    let mut group = c.benchmark_group("cell_advance_to");
    group.throughput(Throughput::Elements(ACTIVE_CELL_COUNT as u64));

    for (regime, post_spike) in [("sub_threshold", false), ("post_spike", true)] {
        for &seed in &ACTIVE_CELL_SEEDS {
            let (cells, dts) = build_active_workload(seed, post_spike);
            let label = format!("{regime}/seed_{seed:08x}");

            group.bench_with_input(
                BenchmarkId::new("cached", &label),
                &(&cells, &dts),
                |b, &(cells, dts)| {
                    b.iter_batched(
                        || cells.clone(),
                        |mut batch| {
                            for (cell, &dt) in batch.iter_mut().zip(dts.iter()) {
                                cell.advance_to(dt);
                            }
                            black_box(batch)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );

            group.bench_with_input(
                BenchmarkId::new("uncached_baseline", &label),
                &(&cells, &dts),
                |b, &(cells, dts)| {
                    b.iter_batched(
                        || cells.clone(),
                        |mut batch| {
                            for (cell, &dt) in batch.iter_mut().zip(dts.iter()) {
                                advance_to_uncached_baseline(cell, dt);
                            }
                            black_box(batch)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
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

criterion_group!(benches, engine_step, cell_advance_to, resting_nulls);
criterion_main!(benches);
