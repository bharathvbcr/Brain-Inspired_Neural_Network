//! Criterion benchmark comparing SoA `Synapses` + `TimingWheel::insert_batch_at_with_hint`
//! against the pre-migration AoS baseline (`Vec<Synapse>` + duplicate `edge_w` +
//! filtered `TimingWheel::insert_batch_at`) across `10^5`, `10^6`, and `10^7` synapses
//! and 5 pinned seeds.
//!
//! Run with:
//! `cargo bench --package binn-engine --bench synapse_fanout`

use std::hint::black_box;
use std::time::Duration;

use binn_core::{Csr, Rng, Tick};
use binn_engine::{DelayStorage, Event, Synapse, Synapses, TimingWheel};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const SEEDS: [u64; 5] = [
    0x50A0_0001,
    0x50A0_0002,
    0x50A0_0003,
    0x50A0_0004,
    0x50A0_0005,
];

#[inline]
fn encode_delivery(target: u32, weight: f32) -> Event {
    Event::with_amount((target as u64) << 8, weight)
}

struct FanoutCase {
    csr: Csr,
    soa_uniform: Synapses,
    soa_hetero: Synapses,
    aos_uniform_syn: Vec<Synapse>,
    aos_uniform_edge_w: Vec<f32>,
    aos_hetero_syn: Vec<Synapse>,
    firing_sources: Vec<u32>,
    nonzero_deliveries: u64,
}

impl FanoutCase {
    fn build(n_cells: usize, degree: usize, n_firing: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut row_ptr = Vec::with_capacity(n_cells + 1);
        let mut col = Vec::with_capacity(n_cells * degree);
        row_ptr.push(0u32);
        for src in 0..n_cells {
            let base = (rng.gen_index(n_cells) as u32) % (n_cells as u32);
            let stride = ((src * 17 + 1) % (n_cells - 1).max(1)).max(1) as u32;
            for k in 0..degree {
                let target =
                    (base.wrapping_add((k as u32).wrapping_mul(stride))) % (n_cells as u32);
                col.push(target);
            }
            row_ptr.push(col.len() as u32);
        }
        let csr = Csr::from_parts_unchecked(row_ptr, col);
        let nnz = csr.nnz();

        let mut weights = Vec::with_capacity(nnz);
        let mut delays = Vec::with_capacity(nnz);
        for i in 0..nnz {
            // ~15% zero-weight edges to exercise non-zero filtering & bucket pre-allocation.
            let w = if i % 7 == 0 {
                0.0f32
            } else {
                0.15 + 0.05 * ((i % 13) as f32)
            };
            weights.push(w);
            delays.push(1 + (i % 4) as Tick);
        }

        let mut soa_uniform = Synapses::new();
        soa_uniform.rebuild_from_weights(&weights, 1);

        let mut soa_hetero = Synapses::new();
        soa_hetero.rebuild_from_weights(&weights, 1);
        for (i, &d) in delays.iter().enumerate() {
            soa_hetero.set_delay(i, d);
        }

        let aos_uniform_syn: Vec<Synapse> = weights.iter().map(|&w| Synapse::new(w, 1)).collect();
        let aos_uniform_edge_w = weights.clone();
        let aos_hetero_syn: Vec<Synapse> = weights
            .iter()
            .zip(delays.iter())
            .map(|(&w, &d)| Synapse::new(w, d))
            .collect();

        let step = (n_cells / n_firing).max(1);
        let firing_sources: Vec<u32> = (0..n_firing)
            .map(|i| ((i * step) % n_cells) as u32)
            .collect();

        let mut nonzero_deliveries = 0u64;
        for &src in &firing_sources {
            let start = csr.row_ptr[src as usize] as usize;
            let end = csr.row_ptr[src as usize + 1] as usize;
            nonzero_deliveries += weights[start..end].iter().filter(|&&w| w != 0.0).count() as u64;
        }

        Self {
            csr,
            soa_uniform,
            soa_hetero,
            aos_uniform_syn,
            aos_uniform_edge_w,
            aos_hetero_syn,
            firing_sources,
            nonzero_deliveries,
        }
    }

    fn run_soa_uniform(&self, wheel: &mut TimingWheel) -> usize {
        let d = self.soa_uniform.uniform_delay().expect("uniform delay");
        let all_weights = self.soa_uniform.weights();
        for (idx, &src) in self.firing_sources.iter().enumerate() {
            let target_at = (idx % 64) as Tick + d;
            let start = self.csr.row_ptr[src as usize] as usize;
            let end = self.csr.row_ptr[src as usize + 1] as usize;
            let cols = &self.csr.col[start..end];
            let weights = &all_weights[start..end];
            wheel.insert_batch_at_with_hint(
                target_at,
                weights.len(),
                cols.iter()
                    .zip(weights.iter())
                    .filter(|(_, &w)| w != 0.0)
                    .map(|(&target, &weight)| encode_delivery(target, weight)),
            );
        }
        wheel.len()
    }

    fn run_aos_uniform(&self, wheel: &mut TimingWheel) -> usize {
        let _keep_aos_live = black_box(self.aos_uniform_syn.len());
        for (idx, &src) in self.firing_sources.iter().enumerate() {
            let target_at = (idx % 64) as Tick + 1;
            let start = self.csr.row_ptr[src as usize] as usize;
            let end = self.csr.row_ptr[src as usize + 1] as usize;
            let cols = &self.csr.col[start..end];
            let weights = &self.aos_uniform_edge_w[start..end];
            wheel.insert_batch_at(
                target_at,
                cols.iter()
                    .zip(weights.iter())
                    .filter(|(_, &w)| w != 0.0)
                    .map(|(&target, &weight)| encode_delivery(target, weight)),
            );
        }
        wheel.len()
    }

    fn run_soa_hetero(&self, wheel: &mut TimingWheel) -> usize {
        let all_weights = self.soa_hetero.weights();
        let DelayStorage::PerEdge(all_delays) = self.soa_hetero.delays() else {
            panic!("expected per-edge delays");
        };
        for (idx, &src) in self.firing_sources.iter().enumerate() {
            let now = (idx % 64) as Tick;
            let start = self.csr.row_ptr[src as usize] as usize;
            let end = self.csr.row_ptr[src as usize + 1] as usize;
            let cols = &self.csr.col[start..end];
            let weights = &all_weights[start..end];
            let delays = &all_delays[start..end];
            for ((&target, &weight), &delay) in cols.iter().zip(weights.iter()).zip(delays.iter()) {
                if weight == 0.0 {
                    continue;
                }
                wheel.insert(now + delay, encode_delivery(target, weight));
            }
        }
        wheel.len()
    }

    fn run_aos_hetero(&self, wheel: &mut TimingWheel) -> usize {
        for (idx, &src) in self.firing_sources.iter().enumerate() {
            let now = (idx % 64) as Tick;
            let start = self.csr.row_ptr[src as usize] as usize;
            let end = self.csr.row_ptr[src as usize + 1] as usize;
            let cols = &self.csr.col[start..end];
            let syns = &self.aos_hetero_syn[start..end];
            for (&target, s) in cols.iter().zip(syns.iter()) {
                if s.weight == 0.0 {
                    continue;
                }
                wheel.insert(now + s.delay, encode_delivery(target, s.weight));
            }
        }
        wheel.len()
    }
}

fn bench_scale(
    c: &mut Criterion,
    group_name: &str,
    n_cells: usize,
    degree: usize,
    n_firing: usize,
) {
    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(300));
    group.measurement_time(Duration::from_secs(2));

    for (seed_idx, &seed) in SEEDS.iter().enumerate() {
        let case = FanoutCase::build(n_cells, degree, n_firing, seed);
        group.throughput(Throughput::Elements(case.nonzero_deliveries));

        group.bench_with_input(
            BenchmarkId::new("soa_uniform", format!("seed{seed_idx}")),
            &case,
            |b, case| {
                b.iter(|| {
                    let mut wheel = TimingWheel::new();
                    black_box(case.run_soa_uniform(&mut wheel))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("aos_uniform", format!("seed{seed_idx}")),
            &case,
            |b, case| {
                b.iter(|| {
                    let mut wheel = TimingWheel::new();
                    black_box(case.run_aos_uniform(&mut wheel))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("soa_hetero", format!("seed{seed_idx}")),
            &case,
            |b, case| {
                b.iter(|| {
                    let mut wheel = TimingWheel::new();
                    black_box(case.run_soa_hetero(&mut wheel))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("aos_hetero", format!("seed{seed_idx}")),
            &case,
            |b, case| {
                b.iter(|| {
                    let mut wheel = TimingWheel::new();
                    black_box(case.run_aos_hetero(&mut wheel))
                });
            },
        );
    }

    group.finish();
}

fn synapse_fanout_benches(c: &mut Criterion) {
    // 10^5 synapses: 1,000 cells x degree 100, 64 firing cells (~5.5k deliveries/step)
    bench_scale(c, "fanout_1e5_synapses", 1_000, 100, 64);
    // 10^6 synapses: 4,000 cells x degree 250, 64 firing cells (~13.7k deliveries/step)
    bench_scale(c, "fanout_1e6_synapses", 4_000, 250, 64);
    // 10^7 synapses: 10,000 cells x degree 1,000, 64 firing cells (~55k deliveries/step)
    bench_scale(c, "fanout_1e7_synapses", 10_000, 1_000, 64);
}

criterion_group!(benches, synapse_fanout_benches);
criterion_main!(benches);
