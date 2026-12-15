//! U04 timing-wheel criterion bench host (GC5).
//!
//! Wired as `[[bench]] timing_wheel` with `harness = false`. Package
//! `autotests = false` so this file is not also an integration test.
//!
//! Sizes include 1e3 and 1e5 so append-only slot insert stays the same order of
//! magnitude per event (no quadratic bucket-insert cliff).

use std::hint::black_box;

use binn_core::rng::Rng;
use binn_engine::{Event, TimingWheel};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const BENCH_SIZES: &[usize] = &[1_000, 10_000, 50_000, 100_000];
const MULTILEVEL_SEED: u64 = 0x5EED_0001_2026_0001;
const CASCADE_SEED: u64 = 0x5EED_0002_2026_0002;
const DRAIN_SEED: u64 = 0x5EED_0003_2026_0003;
const SPREAD_SEEDS: &[u64] = &[
    0x5EED_0001_2026_0001,
    0x5EED_0002_2026_0002,
    0x5EED_0003_2026_0003,
];

/// Insert `n` near-horizon events, then pop them all (O(n) append per insert).
fn fill_and_drain(n: usize) {
    let mut q = TimingWheel::new();
    // Bounded delays keep work in the hot level-0 window (realistic engine load).
    for i in 0..n {
        let at = (i % 128) as u64;
        q.insert(at, Event::new(i as u64));
    }
    while q.pop_earliest().is_some() {}
}

/// Build a deterministic multi-level tick schedule spanning levels 0–3.
fn build_multilevel_schedule(n: usize, seed: u64) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    let mut ticks = Vec::with_capacity(n);
    for _ in 0..n {
        let tier = rng.gen_index(4);
        let at = match tier {
            0 => rng.gen_index(256) as u64,
            1 => 256 + rng.gen_index(65_280) as u64,
            2 => 65_536 + rng.gen_index(1_048_576) as u64,
            _ => (1u64 << 24) + rng.gen_index(1_048_576) as u64,
        };
        ticks.push(at);
    }
    ticks
}

/// Build a deterministic schedule that forces repeated level-1 and level-2 cascades.
fn build_cascade_schedule(n: usize, seed: u64) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    let mut ticks = Vec::with_capacity(n);
    // Spread across 16 level-2 windows, hitting 16 level-1 slots per window so
    // coarse buckets repeatedly fill, cascade, and reuse retained capacity.
    for _ in 0..n {
        let l2 = rng.gen_index(16) as u64;
        let l1 = rng.gen_index(16) as u64;
        let l0 = rng.gen_index(64) as u64;
        let at = (l2 << 16) | (l1 << 8) | l0;
        ticks.push(at);
    }
    ticks
}

fn fill_and_pop_schedule(q: &mut TimingWheel, ticks: &[u64]) {
    q.clear();
    for (i, &at) in ticks.iter().enumerate() {
        q.insert(at, Event::new(i as u64));
    }
    while q.pop_earliest().is_some() {}
}

fn fill_and_drain_into_schedule(q: &mut TimingWheel, ticks: &[u64], buf: &mut Vec<Event>) {
    q.clear();
    for (i, &at) in ticks.iter().enumerate() {
        q.insert(at, Event::new(i as u64));
    }
    while q.drain_earliest_into(buf).is_some() {
        black_box(buf.len());
    }
}

fn timing_wheel_per_op(c: &mut Criterion) {
    let mut group = c.benchmark_group("timing_wheel_insert_pop");
    for &n in BENCH_SIZES {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| fill_and_drain(black_box(n)));
        });
    }
    group.finish();
}

fn timing_wheel_multilevel(c: &mut Criterion) {
    let mut group = c.benchmark_group("timing_wheel_multilevel_insert_pop");
    for &n in BENCH_SIZES {
        let ticks = build_multilevel_schedule(n, MULTILEVEL_SEED);
        let mut wheel = TimingWheel::new();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| fill_and_pop_schedule(&mut wheel, black_box(&ticks)));
        });
    }
    group.finish();
}

fn timing_wheel_repeated_cascades(c: &mut Criterion) {
    let mut group = c.benchmark_group("timing_wheel_repeated_cascades");
    for &n in BENCH_SIZES {
        let ticks = build_cascade_schedule(n, CASCADE_SEED);
        let mut wheel = TimingWheel::new();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| fill_and_pop_schedule(&mut wheel, black_box(&ticks)));
        });
    }
    group.finish();
}

fn timing_wheel_drain_earliest(c: &mut Criterion) {
    let mut group = c.benchmark_group("timing_wheel_drain_earliest_into");
    for &n in BENCH_SIZES {
        let level0_ticks: Vec<u64> = (0..n).map(|i| (i % 128) as u64).collect();
        let multilevel_ticks = build_multilevel_schedule(n, DRAIN_SEED);
        let mut wheel = TimingWheel::new();
        let mut buf = Vec::new();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("level0", n), &n, |b, _| {
            b.iter(|| fill_and_drain_into_schedule(&mut wheel, black_box(&level0_ticks), &mut buf));
        });
        group.bench_with_input(BenchmarkId::new("multilevel", n), &n, |b, _| {
            b.iter(|| {
                fill_and_drain_into_schedule(&mut wheel, black_box(&multilevel_ticks), &mut buf)
            });
        });
    }
    group.finish();
}

fn timing_wheel_multiseed_100k(c: &mut Criterion) {
    const N: usize = 100_000;
    let mut group = c.benchmark_group("timing_wheel_multiseed_100k");
    group.throughput(Throughput::Elements(N as u64));
    for (idx, &seed) in SPREAD_SEEDS.iter().enumerate() {
        let multilevel_ticks = build_multilevel_schedule(N, seed);
        let cascade_ticks = build_cascade_schedule(N, seed);
        let mut wheel = TimingWheel::new();
        group.bench_with_input(BenchmarkId::new("multilevel_seed", idx), &idx, |b, _| {
            b.iter(|| fill_and_pop_schedule(&mut wheel, black_box(&multilevel_ticks)));
        });
        group.bench_with_input(BenchmarkId::new("cascade_seed", idx), &idx, |b, _| {
            b.iter(|| fill_and_pop_schedule(&mut wheel, black_box(&cascade_ticks)));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    timing_wheel_per_op,
    timing_wheel_multilevel,
    timing_wheel_repeated_cascades,
    timing_wheel_drain_earliest,
    timing_wheel_multiseed_100k
);
criterion_main!(benches);
