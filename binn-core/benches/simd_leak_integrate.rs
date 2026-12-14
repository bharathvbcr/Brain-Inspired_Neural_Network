//! Criterion benches for `binn-core` hot paths (U02 / U03 / GC5).
//!
//! Covers `simd_leak_integrate`, `simd_leak_integrate_prepared`, and
//! `assoc_scan`, plus a 5-pinned-seed multi-seed benchmark group at `N = 262_144`.

use binn_core::{
    assoc_scan, simd_leak_integrate, simd_leak_integrate_prepared, PreparedTau, Rng, State,
};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const PINNED_SEEDS: [u64; 5] = [
    0x51_4D_44_01,
    0x51_4D_44_02,
    0x51_4D_44_03,
    0x51_4D_44_04,
    0x51_4D_44_05,
];

fn fill_leak_inputs(n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let v: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let input: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let tau: Vec<f32> = (0..n).map(|_| 0.5 + rng.next_f32() * 4.0).collect();
    (v, input, tau)
}

fn fill_states(n: usize, seed: u64) -> Vec<State> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let tau = 0.5 + rng.next_f32() * 4.0;
            let input = rng.next_f32() * 2.0 - 1.0;
            State::leak_step(input, tau, 1.0)
        })
        .collect()
}

fn bench_simd_leak_integrate(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_leak_integrate");
    for &n in &[1_024usize, 16_384, 262_144] {
        group.throughput(Throughput::Elements(n as u64));
        let (v0, input, tau) = fill_leak_inputs(n, 0x51_4D_44_BE);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut v = v0.clone();
            b.iter(|| {
                simd_leak_integrate(
                    black_box(&mut v),
                    black_box(&input),
                    black_box(&tau),
                    black_box(1),
                );
            });
        });
    }
    group.finish();

    let mut prep_group = c.benchmark_group("simd_leak_integrate_prepared");
    for &n in &[1_024usize, 16_384, 262_144] {
        prep_group.throughput(Throughput::Elements(n as u64));
        let (v0, input, tau) = fill_leak_inputs(n, 0x51_4D_44_BE);
        let prepared = PreparedTau::new(&tau);
        prep_group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut v = v0.clone();
            b.iter(|| {
                simd_leak_integrate_prepared(
                    black_box(&mut v),
                    black_box(&input),
                    black_box(&prepared),
                    black_box(1),
                );
            });
        });
    }
    prep_group.finish();

    // Multi-seed reproducibility harness at N = 262_144 across 5 pinned seeds.
    let n = 262_144usize;
    let mut ms_group = c.benchmark_group("simd_leak_integrate_multiseed_262144");
    ms_group.throughput(Throughput::Elements(n as u64));
    for (idx, &seed) in PINNED_SEEDS.iter().enumerate() {
        let (v0, input, tau) = fill_leak_inputs(n, seed);
        let prepared = PreparedTau::new(&tau);
        ms_group.bench_with_input(BenchmarkId::new("raw", idx), &seed, |b, _| {
            let mut v = v0.clone();
            b.iter(|| {
                simd_leak_integrate(
                    black_box(&mut v),
                    black_box(&input),
                    black_box(&tau),
                    black_box(1),
                );
            });
        });
        ms_group.bench_with_input(BenchmarkId::new("prepared", idx), &seed, |b, _| {
            let mut v = v0.clone();
            b.iter(|| {
                simd_leak_integrate_prepared(
                    black_box(&mut v),
                    black_box(&input),
                    black_box(&prepared),
                    black_box(1),
                );
            });
        });
    }
    ms_group.finish();
}

fn bench_assoc_scan(c: &mut Criterion) {
    let mut group = c.benchmark_group("assoc_scan");
    for &n in &[1_024usize, 16_384, 65_536] {
        group.throughput(Throughput::Elements(n as u64));
        let xs = fill_states(n, 0x5CA1_BE11);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let out = assoc_scan(black_box(&xs), State::combine);
                black_box(out);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_simd_leak_integrate, bench_assoc_scan);
criterion_main!(benches);
