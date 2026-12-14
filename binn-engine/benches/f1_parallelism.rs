//! F1 parallelism characterization: `Engine::step_until` baseline vs adaptive
//! partitioned stepping on both legacy sparse thin-tick schedules and wide
//! connected recurrent graphs (`N = 1024, 4096, 16384` × `d_out = 32, 64, 128`).
//!
//! Engineering bench only — not a biology claim and not a G2 reopen.

use std::hint::black_box;
use std::time::Instant;

use binn_core::{Csr, Rng};
use binn_engine::{Engine, PartitionPlan};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};

const CONNECTED_SEEDS: &[u64] = &[0xF1_0001, 0xF1_0002, 0xF1_0003];
const CONNECTED_SIZES: &[usize] = &[1_024, 4_096, 16_384];
const CONNECTED_DEGREES: &[usize] = &[32, 64, 128];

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

fn primed_sparse(n_cells: usize, conn: &Csr, events: &[(u32, u64)]) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    eng.set_connectivity(conn.clone(), vec![0.0; conn.nnz()]);
    for &(cell, tick) in events {
        eng.force_spike(cell, tick);
    }
    eng
}

struct ConnectedCase {
    n_cells: usize,
    conn: Csr,
    weights: Vec<f32>,
    initial_spikes: Vec<u32>,
    until: u64,
}

impl ConnectedCase {
    fn build(n_cells: usize, out_degree: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut rows = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            let mut row: Vec<u32> = (0..out_degree)
                .map(|_| rng.gen_index(n_cells) as u32)
                .collect();
            row.sort_unstable();
            row.dedup();
            rows.push(row);
        }
        let conn = Csr::from_adjacency(&rows);
        // E/I-balanced recurrent network (~75% excitatory, ~25% inhibitory,
        // plus ~6% zero-weight edges) so recurrent activity stays self-regulating
        // at ~10-20% firing per tick without runaway saturation or die-out.
        let exc_w = 1.6 / (out_degree as f32);
        let inh_w = -3.6 / (out_degree as f32);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|i| {
                if i % 16 == 0 {
                    0.0
                } else if i % 4 == 3 {
                    inh_w
                } else {
                    exc_w * (0.8 + 0.4 * ((i % 5) as f32 / 4.0))
                }
            })
            .collect();
        // Prime ~15% of cells at tick 1 and ~10% per tick thereafter to sustain
        // wide connected recurrent waves across all (N, d_out) scales.
        let n_init = (n_cells / 6).max(1);
        let initial_spikes: Vec<u32> = (0..n_init)
            .map(|i| ((i * 5 + 3) % n_cells) as u32)
            .collect();
        let until = match n_cells {
            0..=1_024 => 24,
            1_025..=4_096 => 16,
            _ => 12,
        };
        Self {
            n_cells,
            conn,
            weights,
            initial_spikes,
            until,
        }
    }

    fn primed(&self) -> Engine {
        let mut eng = Engine::with_cells(self.n_cells);
        for c in 0..self.n_cells as u32 {
            eng.cell_mut(c).set_branch_current(0, 0.15);
        }
        eng.set_connectivity(self.conn.clone(), self.weights.clone());
        for &cell in &self.initial_spikes {
            eng.force_spike(cell, 1);
        }
        // Sparse per-tick external drive (~10% of cells) to keep recurrent
        // dynamics active across the full horizon.
        let step = 10usize;
        for tick in 2..=self.until {
            let offset = (tick as usize * 7) % step;
            let mut c = offset;
            while c < self.n_cells {
                eng.inject_weighted(c as u32, (c % 4) as u8, tick, 0.95);
                c += step;
            }
        }
        eng
    }
}

fn mean_and_std(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

fn print_connected_multiseed_report() {
    eprintln!(
        "\n=== F1 Connected-Graph Multi-Seed Summary (seeds={:?}) ===",
        CONNECTED_SEEDS
    );
    eprintln!(
        "{:<16} {:>10} {:>14} {:>14} {:>12} {:>12} {:>10}",
        "config", "events", "step_until(ms)", "adaptive(ms)", "seq(Mev/s)", "par(Mev/s)", "speedup"
    );
    for &n in CONNECTED_SIZES {
        for &d_out in CONNECTED_DEGREES {
            let mut seq_ms = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut par_ms = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut seq_meps = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut par_meps = Vec::with_capacity(CONNECTED_SEEDS.len());
            let mut mean_events = 0.0f64;

            for &seed in CONNECTED_SEEDS {
                let case = ConnectedCase::build(n, d_out, seed);
                let plan = PartitionPlan::degree_balanced(&case.conn, 4);

                let mut seq_eng = case.primed();
                let t0 = Instant::now();
                let seq_spikes = black_box(seq_eng.step_until(case.until));
                let seq_secs = t0.elapsed().as_secs_f64();

                let mut par_eng = case.primed();
                let t1 = Instant::now();
                let par_spikes = black_box(par_eng.step_until_partitioned(case.until, &plan));
                let par_secs = t1.elapsed().as_secs_f64();

                assert_eq!(
                    par_spikes, seq_spikes,
                    "connected bench parity failed for N={n} d_out={d_out} seed={seed:#x}"
                );
                let ev = seq_eng.work().cell_updates as f64;
                mean_events += ev / CONNECTED_SEEDS.len() as f64;
                seq_ms.push(seq_secs * 1e3);
                par_ms.push(par_secs * 1e3);
                seq_meps.push(ev / seq_secs / 1e6);
                par_meps.push(ev / par_secs / 1e6);
            }

            let (s_mean, s_std) = mean_and_std(&seq_ms);
            let (p_mean, p_std) = mean_and_std(&par_ms);
            let (s_tp, _) = mean_and_std(&seq_meps);
            let (p_tp, _) = mean_and_std(&par_meps);
            let speedup = if p_mean > 0.0 { s_mean / p_mean } else { 0.0 };
            eprintln!(
                "{:<16} {:>10.0} {:>6.2}±{:<6.2} {:>6.2}±{:<6.2} {:>12.2} {:>12.2} {:>9.2}x",
                format!("N{n}_d{d_out}"),
                mean_events,
                s_mean,
                s_std,
                p_mean,
                p_std,
                s_tp,
                p_tp,
                speedup
            );
        }
    }
    eprintln!();
}

fn f1_parallelism(c: &mut Criterion) {
    // 1. Legacy sparse thin-tick schedule (setup excluded via iter_batched).
    let mut sparse_group = c.benchmark_group("f1_parallelism_sparse");
    for &n in &[128usize, 512] {
        let (conn, events) = sparse_schedule(n);
        let plan = PartitionPlan::degree_balanced(&conn, 4);
        let until = 1_000 + (n * 4) as u64;
        sparse_group.throughput(Throughput::Elements(events.len() as u64));

        sparse_group.bench_with_input(BenchmarkId::new("step_until", n), &n, |b, &_n| {
            b.iter_batched(
                || primed_sparse(n, &conn, &events),
                |mut eng| black_box(eng.step_until(until)),
                BatchSize::SmallInput,
            );
        });
        sparse_group.bench_with_input(BenchmarkId::new("adaptive_partitioned", n), &n, |b, &_n| {
            b.iter_batched(
                || primed_sparse(n, &conn, &events),
                |mut eng| black_box(eng.step_until_partitioned(until, &plan)),
                BatchSize::SmallInput,
            );
        });
        sparse_group.bench_with_input(BenchmarkId::new("always_rayon", n), &n, |b, &_n| {
            b.iter_batched(
                || primed_sparse(n, &conn, &events),
                |mut eng| black_box(eng.step_until_partitioned_threshold(until, &plan, 1)),
                BatchSize::SmallInput,
            );
        });
    }
    sparse_group.finish();

    // 2. Multi-seed summary table for connected recurrent graphs.
    print_connected_multiseed_report();

    // 3. Connected-graph Criterion benchmarks (setup excluded via iter_batched).
    let mut conn_group = c.benchmark_group("f1_parallelism_connected");
    conn_group.sample_size(10);
    for &n in CONNECTED_SIZES {
        for &d_out in CONNECTED_DEGREES {
            let case = ConnectedCase::build(n, d_out, CONNECTED_SEEDS[0]);
            let plan = PartitionPlan::degree_balanced(&case.conn, 4);
            let mut probe = case.primed();
            let _ = probe.step_until(case.until);
            let total_events = probe.work().cell_updates;
            conn_group.throughput(Throughput::Elements(total_events));

            let param = format!("N{n}_d{d_out}");
            conn_group.bench_with_input(
                BenchmarkId::new("Engine::step_until", &param),
                &param,
                |b, _| {
                    b.iter_batched(
                        || case.primed(),
                        |mut eng| black_box(eng.step_until(case.until)),
                        BatchSize::LargeInput,
                    );
                },
            );
            conn_group.bench_with_input(
                BenchmarkId::new("adaptive_partitioned", &param),
                &param,
                |b, _| {
                    b.iter_batched(
                        || case.primed(),
                        |mut eng| black_box(eng.step_until_partitioned(case.until, &plan)),
                        BatchSize::LargeInput,
                    );
                },
            );
        }
    }
    conn_group.finish();
}

criterion_group!(benches, f1_parallelism);
criterion_main!(benches);
