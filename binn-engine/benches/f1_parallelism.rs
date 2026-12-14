//! F1 parallelism characterization: sequential vs adaptive vs always-rayon
//! on connected modular graphs with non-zero cut edges.
//!
//! Engineering bench only — not a biology claim and not a G2 reopen.

use std::hint::black_box;

use binn_core::{Csr, Rng};
use binn_engine::{Engine, PartitionPlan};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

type ExternalEvent = (u32, u8, u64, f32);

fn connected_modular_schedule(
    n_cells: usize,
    fan_out: usize,
    ticks: u64,
    seed: u64,
) -> (Csr, Vec<f32>, Vec<ExternalEvent>) {
    let mut rng = Rng::new(seed);
    let n_mods = 4usize;
    let mod_size = (n_cells / n_mods).max(1);
    let w_scale = 0.28f32 / (fan_out as f32).sqrt();

    let mut row_ptr = Vec::with_capacity(n_cells + 1);
    let mut col = Vec::with_capacity(n_cells * fan_out);
    let mut weights = Vec::with_capacity(n_cells * fan_out);
    let mut seen_stamp = vec![0u32; n_cells];
    let mut targets = Vec::with_capacity(fan_out);

    row_ptr.push(0u32);
    for pre in 0..n_cells {
        let stamp = (pre as u32) + 1;
        seen_stamp[pre] = stamp;
        targets.clear();
        let pre_mod = (pre / mod_size).min(n_mods - 1);
        let mod_start = pre_mod * mod_size;
        let mod_end = if pre_mod + 1 == n_mods {
            n_cells
        } else {
            (mod_start + mod_size).min(n_cells)
        };
        let mod_len = mod_end - mod_start;

        while targets.len() < fan_out {
            let post = if mod_len > fan_out && rng.next_f64() < 0.75 {
                mod_start + rng.gen_index(mod_len)
            } else {
                rng.gen_index(n_cells)
            };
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

    let conn = Csr::from_parts_with_ncols(row_ptr, col, n_cells).expect("valid CSR");
    let driven_per_tick = ((n_cells * 3) / 100).clamp(4, 64);
    let mut events = Vec::with_capacity((ticks as usize) * driven_per_tick);
    for tick in 1..=ticks {
        for i in 0..driven_per_tick {
            let cell = rng.gen_index(n_cells) as u32;
            events.push((cell, (i % 4) as u8, tick, 1.15f32));
        }
    }
    (conn, weights, events)
}

fn primed(n_cells: usize, conn: &Csr, weights: &[f32], events: &[(u32, u8, u64, f32)]) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    eng.set_connectivity(conn.clone(), weights.to_vec());
    for &(cell, branch, tick, amount) in events {
        eng.inject_weighted(cell, branch, tick, amount);
    }
    eng
}

fn f1_parallelism(c: &mut Criterion) {
    let mut group = c.benchmark_group("f1_parallelism");
    let ticks = 30u64;
    for &(n, fan_out, seed) in &[
        (256usize, 32usize, 0xF1_0256u64),
        (1_024usize, 64usize, 0xF1_1024u64),
    ] {
        let (conn, weights, events) = connected_modular_schedule(n, fan_out, ticks, seed);
        let plan = PartitionPlan::degree_balanced(&conn, 4);
        assert!(
            conn.nnz() > 0 && plan.cut_edges() > 0,
            "f1_parallelism bench must use a connected graph with non-zero cut edges"
        );

        let mut probe = primed(n, &conn, &weights, &events);
        let probe_spikes = probe.step_until(ticks);
        assert!(
            !probe_spikes.is_empty() && probe.work().synaptic_deliveries > 0,
            "f1_parallelism bench must exercise synaptic deliveries"
        );
        group.throughput(Throughput::Elements(probe.work().synaptic_deliveries));

        group.bench_with_input(BenchmarkId::new("sequential", n), &n, |b, &_n| {
            b.iter(|| {
                let mut eng = primed(n, &conn, &weights, &events);
                black_box(eng.step_until(ticks));
            });
        });
        group.bench_with_input(BenchmarkId::new("adaptive_partitioned", n), &n, |b, &_n| {
            b.iter(|| {
                let mut eng = primed(n, &conn, &weights, &events);
                black_box(eng.step_until_partitioned(ticks, &plan));
            });
        });
        group.bench_with_input(BenchmarkId::new("always_rayon", n), &n, |b, &_n| {
            b.iter(|| {
                let mut eng = primed(n, &conn, &weights, &events);
                black_box(eng.step_until_partitioned_threshold(ticks, &plan, 1));
            });
        });
    }
    group.finish();
}

criterion_group!(benches, f1_parallelism);
criterion_main!(benches);
