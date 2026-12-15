//! F1 parallelism characterization: sparse delta buckets + connected-graph
//! partition-owned timing wheels benchmark.
//!
//! Engineering bench only — not a biology claim and not a G2 reopen.

use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use binn_core::{Csr, Rng};
use binn_engine::{Engine, PartitionPlan};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};

const CONNECTED_SEEDS: [u64; 3] = [0xF1_C0AA_0001, 0xF1_C0AA_0002, 0xF1_C0AA_0003];
const CONNECTED_CELL_COUNTS: [usize; 3] = [1024, 4096, 16384];
const CONNECTED_OUT_DEGREES: [usize; 3] = [32, 64, 128];
const CONNECTED_HORIZON: u64 = 16;

fn sparse_schedule(n_cells: usize) -> (Csr, Vec<(u32, u64)>) {
    let conn = Csr::from_adjacency(&(0..n_cells).map(|_| Vec::<u32>::new()).collect::<Vec<_>>());
    let mut events = Vec::new();
    let n_events = n_cells * 4;
    for i in 0..n_events {
        let in_burst = i % 64 < 8;
        let (cell, tick) = if in_burst {
            let burst_id = i / 64;
            let slot = i % 8;
            ((slot % n_cells) as u32, 1 + burst_id as u64)
        } else {
            ((i * 17 % n_cells) as u32, 1_000 + i as u64)
        };
        events.push((cell, tick));
    }
    (conn, events)
}

fn inject_forced(eng: &mut Engine, events: &[(u32, u64)]) {
    for &(cell, tick) in events {
        eng.force_spike(cell, tick);
    }
}

fn primed_sparse(n_cells: usize, conn: &Csr, events: &[(u32, u64)]) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    eng.set_connectivity(conn.clone(), vec![0.0; conn.nnz()]);
    inject_forced(&mut eng, events);
    eng
}

/// Deterministic connected random graph with calibrated balanced E/I weights
/// and multi-wave stimulus so every `(N, d_out)` scale sustains recurrent
/// multi-tick propagation across partitions without saturating.
fn build_connected_graph(
    n_cells: usize,
    d_out: usize,
    seed: u64,
) -> (Csr, Vec<f32>, Vec<(u32, u64)>) {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n_cells);
    for r in 0..n_cells {
        let mut targets = Vec::with_capacity(d_out);
        for _ in 0..d_out {
            let mut dst = rng.gen_index(n_cells);
            if dst == r {
                dst = (dst + 1) % n_cells;
            }
            targets.push(dst as u32);
        }
        targets.sort_unstable();
        targets.dedup();
        rows.push(targets);
    }
    let conn = Csr::from_adjacency(&rows);
    let base_w = 2.8 / (d_out as f32);
    let weights: Vec<f32> = (0..conn.nnz())
        .map(|i| {
            if i % 5 == 0 {
                -0.5 * base_w
            } else {
                base_w * (0.8 + 0.4 * (((i * 2654435761) % 16) as f32 / 15.0))
            }
        })
        .collect();

    let wave_size = (n_cells / 8).max(32);
    let mut stimuli = Vec::with_capacity(wave_size * 6);
    for wave in 0..6u64 {
        let tick = 1 + wave * 2;
        for _ in 0..wave_size {
            let cell = rng.gen_index(n_cells) as u32;
            stimuli.push((cell, tick));
        }
    }
    (conn, weights, stimuli)
}

fn build_connected_engine(n_cells: usize, conn: &Csr, weights: &[f32]) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    eng.set_connectivity(conn.clone(), weights.to_vec());
    eng
}

fn f1_parallelism(c: &mut Criterion) {
    let mut group = c.benchmark_group("f1_parallelism");
    group.warm_up_time(Duration::from_millis(400));
    group.measurement_time(Duration::from_secs(1));
    group.sample_size(15);

    for &n in &[128usize, 512] {
        let (conn, events) = sparse_schedule(n);
        let plan = PartitionPlan::degree_balanced(&conn, 4);
        let until = 1_000 + (n * 4) as u64;
        group.throughput(Throughput::Elements(events.len() as u64));

        group.bench_with_input(BenchmarkId::new("sequential", n), &n, |b, &_n| {
            b.iter_batched(
                || primed_sparse(n, &conn, &events),
                |mut eng| black_box(eng.step_until(until)),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("adaptive_partitioned", n), &n, |b, &_n| {
            b.iter_batched(
                || {
                    let mut eng = primed_sparse(n, &conn, &events);
                    eng.prepare_partitioned(&plan);
                    eng
                },
                |mut eng| black_box(eng.step_until_partitioned(until, &plan)),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("always_rayon", n), &n, |b, &_n| {
            b.iter_batched(
                || {
                    let mut eng = primed_sparse(n, &conn, &events);
                    eng.prepare_partitioned(&plan);
                    eng
                },
                |mut eng| black_box(eng.step_until_partitioned_threshold(until, &plan, 1)),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn f1_connected_parallelism(c: &mut Criterion) {
    let n_parts = rayon::current_num_threads().max(1);
    eprintln!(
        "\n=== F1 Connected-Graph Partitioned Wheels Summary (P={n_parts} partitions, threads={}, seeds={:?}) ===",
        rayon::current_num_threads(),
        CONNECTED_SEEDS
    );
    eprintln!(
        "{:<8} {:<6} {:<12} {:<15} {:<15} {:<10} {:<12}",
        "N", "d_out", "deliveries", "seq_ms (sprd)", "par_ms (sprd)", "speedup", "par_Mdeliv/s"
    );

    let mut group = c.benchmark_group("f1_connected_parallelism");
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(10);

    for &n in &CONNECTED_CELL_COUNTS {
        for &d_out in &CONNECTED_OUT_DEGREES {
            let mut seq_ms_seeds = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut par_ms_seeds = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut deliveries_seeds = Vec::with_capacity(CONNECTED_SEEDS.len());

            for &seed in &CONNECTED_SEEDS {
                let (conn, weights, stimuli) = build_connected_graph(n, d_out, seed);
                let plan = PartitionPlan::degree_balanced(&conn, n_parts);

                // Warm up once + verify bit-exact parity, then measure clean per-seed wall time.
                let mut seq_eng = build_connected_engine(n, &conn, &weights);
                inject_forced(&mut seq_eng, &stimuli);
                let seq_spikes = seq_eng.step_until(CONNECTED_HORIZON);
                let seq_work = seq_eng.work();

                let mut par_eng = build_connected_engine(n, &conn, &weights);
                inject_forced(&mut par_eng, &stimuli);
                par_eng.prepare_partitioned(&plan);
                let par_spikes = par_eng.step_until_partitioned(CONNECTED_HORIZON, &plan);
                assert_eq!(
                    par_spikes, seq_spikes,
                    "parity mismatch for N={n} d_out={d_out} seed={seed:#x}"
                );
                assert_eq!(
                    par_eng.work(),
                    seq_work,
                    "work counter mismatch for N={n} d_out={d_out} seed={seed:#x}"
                );

                // Measure 3 warmed trials per seed for tight multi-seed spread reporting.
                let mut seq_best = f64::INFINITY;
                let mut par_best = f64::INFINITY;
                for _ in 0..3 {
                    seq_eng.reset_state();
                    inject_forced(&mut seq_eng, &stimuli);
                    let t0 = Instant::now();
                    black_box(seq_eng.step_until(CONNECTED_HORIZON));
                    seq_best = seq_best.min(t0.elapsed().as_secs_f64() * 1e3);

                    par_eng.reset_state();
                    inject_forced(&mut par_eng, &stimuli);
                    par_eng.prepare_partitioned(&plan);
                    let t1 = Instant::now();
                    black_box(par_eng.step_until_partitioned(CONNECTED_HORIZON, &plan));
                    par_best = par_best.min(t1.elapsed().as_secs_f64() * 1e3);
                }

                let deliveries = seq_work.synaptic_deliveries.max(1);
                seq_ms_seeds.push(seq_best);
                par_ms_seeds.push(par_best);
                deliveries_seeds.push(deliveries);

                // Run Criterion iter_batched (setup completely excluded from timing)
                // on the first pinned seed for every (N, d_out) cell, plus all seeds for N=4096, d_out=64.
                let run_criterion = seed == CONNECTED_SEEDS[0] || (n == 4096 && d_out == 64);
                if run_criterion {
                    let label = format!("N{n}_d{d_out}_s{:x}", seed & 0xffff);
                    group.throughput(Throughput::Elements(deliveries));

                    let seq_slot = RefCell::new(Some(seq_eng));
                    group.bench_with_input(
                        BenchmarkId::new("sequential", &label),
                        &label,
                        |b, _| {
                            b.iter_batched(
                                || {
                                    let mut eng = seq_slot.borrow_mut().take().expect("engine");
                                    eng.reset_state();
                                    inject_forced(&mut eng, &stimuli);
                                    eng
                                },
                                |mut eng| {
                                    let out = black_box(eng.step_until(CONNECTED_HORIZON));
                                    *seq_slot.borrow_mut() = Some(eng);
                                    out
                                },
                                BatchSize::PerIteration,
                            );
                        },
                    );

                    let par_slot = RefCell::new(Some(par_eng));
                    group.bench_with_input(
                        BenchmarkId::new("partitioned_wheels", &label),
                        &label,
                        |b, _| {
                            b.iter_batched(
                                || {
                                    let mut eng = par_slot.borrow_mut().take().expect("engine");
                                    eng.reset_state();
                                    inject_forced(&mut eng, &stimuli);
                                    eng.prepare_partitioned(&plan);
                                    eng
                                },
                                |mut eng| {
                                    let out = black_box(
                                        eng.step_until_partitioned(CONNECTED_HORIZON, &plan),
                                    );
                                    *par_slot.borrow_mut() = Some(eng);
                                    out
                                },
                                BatchSize::PerIteration,
                            );
                        },
                    );
                }
            }

            let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
            let spread = |xs: &[f64]| {
                let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
                let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max - min
            };
            let seq_mean = mean(&seq_ms_seeds);
            let par_mean = mean(&par_ms_seeds);
            let seq_spread = spread(&seq_ms_seeds);
            let par_spread = spread(&par_ms_seeds);
            let mean_deliv = deliveries_seeds.iter().sum::<u64>() / deliveries_seeds.len() as u64;
            let speedup = seq_mean / par_mean.max(1e-9);
            let par_mdeliv_s = (mean_deliv as f64) / (par_mean * 1e3);
            eprintln!(
                "{:<8} {:<6} {:<12} {:>6.2} (±{:<5.2}) {:>6.2} (±{:<5.2}) {:>8.2}x {:>10.2}",
                n,
                d_out,
                mean_deliv,
                seq_mean,
                seq_spread * 0.5,
                par_mean,
                par_spread * 0.5,
                speedup,
                par_mdeliv_s
            );
        }
    }

    group.finish();
}

criterion_group!(benches, f1_parallelism, f1_connected_parallelism);
criterion_main!(benches);
