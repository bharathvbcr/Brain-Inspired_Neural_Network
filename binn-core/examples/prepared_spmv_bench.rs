//! Multi-seed benchmark comparing `PreparedSpmvOp` (with coalesced dirty-range
//! weight sync and batched multi-tick LIF) against:
//!
//! * `SpmvBackend CPU (legacy)` — `SpmvBackend::cpu().spmv` / `fused_spmv_lif_steps`
//! * `sparsl 0.3.0 SparseOp (CPU)` — full `set_weights` on mutation + `spmv`
//! * `SpmvBackend Metal (legacy)` — `SpmvBackend` Metal cache (full scan + full upload on mutation)
//! * `sparsl 0.3.0 SparseOp (Metal)` — full `set_weights` on mutation + `spmv`
//! * `PreparedSpmvOp` (CPU and, when available, Metal) — dirty-range sync + single-command-buffer multi-tick LIF
//!
//! Covers static weights (0%) and 0.01%, 0.1%, and 1% per-tick weight mutation
//! rates at 10^5, 10^6, and 10^7 synapses across 5 pinned seeds, reporting
//! median latency, transfer bytes per tick, and multi-seed spread (max/min).
//!
//! Run (CPU):
//!   `cargo run --release -p binn-core --example prepared_spmv_bench`
//! Run (with Metal on Apple Silicon):
//!   `cargo run --release -p binn-core --features gpu --example prepared_spmv_bench`

use std::time::{Duration, Instant};

use binn_core::{Backend, Csr, Rng, SpmvBackend, SpmvBackendConfig};

const SEEDS: [u64; 5] = [
    0x5EED_0001,
    0x5EED_0002,
    0x5EED_0003,
    0x5EED_0004,
    0x5EED_0005,
];

/// (label, nrows, degree_per_row) -> exact synapse counts 10^5, 10^6, 10^7.
const SCALES: &[(&str, usize, usize)] = &[
    ("1e5", 2_000, 50),
    ("1e6", 10_000, 100),
    ("1e7", 20_000, 500),
];

const MUTATION_RATES: &[(&str, f64)] = &[
    ("0.00% (static)", 0.0),
    ("0.01%", 0.0001),
    ("0.10%", 0.001),
    ("1.00%", 0.01),
];

const MULTI_TICK_STEPS: usize = 64;

fn build_problem(seed: u64, n: usize, degree: usize) -> (Csr, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(degree); n];
    let stride = (n / degree).max(1);
    for (r, row) in adj.iter_mut().enumerate() {
        let base = (r * 7 + (rng.next_u64() as usize)) % n;
        for k in 0..degree {
            let col = (base + k * stride) % n;
            row.push(col as u32);
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let weights = (0..csr.nnz())
        .map(|_| (rng.next_f32() - 0.5) * 0.2)
        .collect();
    let x = (0..n).map(|_| rng.next_f32() - 0.5).collect();
    (csr, weights, x)
}

fn build_mutation_indices(seed: u64, nnz: usize, rate: f64, ticks: usize) -> Vec<Vec<usize>> {
    let count = if rate <= 0.0 {
        0
    } else {
        ((nnz as f64) * rate).round().max(1.0) as usize
    };
    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
    (0..ticks)
        .map(|_| {
            (0..count)
                .map(|_| (rng.next_u64() as usize) % nnz)
                .collect()
        })
        .collect()
}

fn median_and_spread(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = samples[samples.len() / 2];
    let min = samples[0].max(1e-9);
    let max = samples[samples.len() - 1];
    (median, max / min)
}

fn ms_per_iter(d: Duration, iters: usize) -> f64 {
    d.as_secs_f64() * 1000.0 / iters as f64
}

fn bench_spmv_arm_cpu_legacy(
    cpu: &SpmvBackend,
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let mut weights = base_weights.to_vec();
    let mut y = vec![0.0f32; csr.nrows()];
    // Warmup
    cpu.spmv(csr, &weights, x, &mut y);

    let start = Instant::now();
    for edited in mutations {
        for &idx in edited {
            weights[idx] += 1e-4;
        }
        y.fill(0.0);
        cpu.spmv(csr, &weights, x, &mut y);
    }
    (ms_per_iter(start.elapsed(), mutations.len()), 0)
}

fn bench_spmv_arm_sparsl_cpu(
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let dev = sparsl::Device::cpu_parallel();
    let mut weights = base_weights.to_vec();
    let mut op = dev
        .prepare_borrowed(&csr.row_ptr, &csr.col, csr.ncols(), &weights)
        .expect("sparsl cpu prepare");
    let mut y = vec![0.0f32; csr.nrows()];
    op.spmv(x, &mut y).expect("warmup");

    let mut total_bytes = 0usize;
    let start = Instant::now();
    for edited in mutations {
        if !edited.is_empty() {
            for &idx in edited {
                weights[idx] += 1e-4;
            }
            op.set_weights(&weights).expect("full set_weights");
            total_bytes += weights.len() * std::mem::size_of::<f32>();
        }
        y.fill(0.0);
        op.spmv(x, &mut y).expect("spmv");
    }
    (
        ms_per_iter(start.elapsed(), mutations.len()),
        total_bytes / mutations.len(),
    )
}

fn bench_spmv_arm_prepared_cpu(
    cpu: &SpmvBackend,
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let mut weights = base_weights.to_vec();
    let mut op = cpu.prepare_op(csr, &weights).expect("prepare_op cpu");
    let mut y = vec![0.0f32; csr.nrows()];
    op.spmv(x, &mut y);

    let mut total_bytes = 0usize;
    let start = Instant::now();
    for edited in mutations {
        for &idx in edited {
            weights[idx] += 1e-4;
            op.mark_weight_dirty(idx);
        }
        let dirty_elems = op.flush_dirty_weights(&weights).expect("flush");
        total_bytes += dirty_elems * std::mem::size_of::<f32>();
        y.fill(0.0);
        op.spmv(x, &mut y);
    }
    (
        ms_per_iter(start.elapsed(), mutations.len()),
        total_bytes / mutations.len(),
    )
}

#[cfg(feature = "gpu")]
fn bench_spmv_arm_metal_legacy(
    gpu: &SpmvBackend,
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let mut weights = base_weights.to_vec();
    let mut y = vec![0.0f32; csr.nrows()];
    gpu.spmv(csr, &weights, x, &mut y);

    let mut total_bytes = 0usize;
    let start = Instant::now();
    for edited in mutations {
        if !edited.is_empty() {
            for &idx in edited {
                weights[idx] += 1e-4;
            }
            total_bytes += weights.len() * std::mem::size_of::<f32>();
        }
        y.fill(0.0);
        gpu.spmv(csr, &weights, x, &mut y);
    }
    (
        ms_per_iter(start.elapsed(), mutations.len()),
        total_bytes / mutations.len(),
    )
}

#[cfg(feature = "gpu")]
fn bench_spmv_arm_sparsl_metal(
    gpu: &SpmvBackend,
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let mut weights = base_weights.to_vec();
    let mut op = gpu
        .prepare_sparse(csr, &weights)
        .expect("prepare_sparse metal");
    let mut y = vec![0.0f32; csr.nrows()];
    op.spmv(x, &mut y).expect("warmup");

    let mut total_bytes = 0usize;
    let start = Instant::now();
    for edited in mutations {
        if !edited.is_empty() {
            for &idx in edited {
                weights[idx] += 1e-4;
            }
            op.set_weights(&weights).expect("full set_weights");
            total_bytes += weights.len() * std::mem::size_of::<f32>();
        }
        y.fill(0.0);
        op.spmv(x, &mut y).expect("spmv");
    }
    (
        ms_per_iter(start.elapsed(), mutations.len()),
        total_bytes / mutations.len(),
    )
}

#[cfg(feature = "gpu")]
fn bench_spmv_arm_prepared_metal(
    gpu: &SpmvBackend,
    csr: &Csr,
    base_weights: &[f32],
    x: &[f32],
    mutations: &[Vec<usize>],
) -> (f64, usize) {
    let mut weights = base_weights.to_vec();
    let mut op = gpu.prepare_op(csr, &weights).expect("prepare_op metal");
    let mut y = vec![0.0f32; csr.nrows()];
    op.spmv(x, &mut y);

    let mut total_bytes = 0usize;
    let start = Instant::now();
    for edited in mutations {
        for &idx in edited {
            weights[idx] += 1e-4;
            op.mark_weight_dirty(idx);
        }
        let dirty_elems = op.flush_dirty_weights(&weights).expect("flush");
        total_bytes += dirty_elems * std::mem::size_of::<f32>();
        y.fill(0.0);
        op.spmv(x, &mut y);
    }
    (
        ms_per_iter(start.elapsed(), mutations.len()),
        total_bytes / mutations.len(),
    )
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let cpu = SpmvBackend::cpu();
    let gpu = if Backend::MetalGpu.is_available() {
        Some(
            SpmvBackend::try_new(SpmvBackendConfig {
                backend: Backend::MetalGpu,
                batch_size: 1024,
            })
            .expect("MetalGpu constructible when available"),
        )
    } else {
        None
    };

    println!("# PreparedSpmvOp Multi-Seed Benchmark");
    println!("Seeds: {} pinned seeds", SEEDS.len());
    println!(
        "Metal GPU: {}",
        if let Some(ref g) = gpu {
            g.label()
        } else {
            "unavailable on this host/build (CPU baselines + PreparedSpmvOp CPU only)"
        }
    );
    println!();

    println!("## 1. Per-tick SpMV under static & plasticity-active weight mutations\n");
    println!(
        "| Scale | nnz | Mutation rate | Baseline / Arm | Median (ms/tick) | Weight bytes/tick | Multi-seed spread (max/min) |"
    );
    println!("|---|---:|---|---|---:|---:|---:|");

    for &(scale_label, n, deg) in SCALES {
        let ticks = if quick {
            if n * deg >= 10_000_000 {
                4
            } else {
                10
            }
        } else if n * deg >= 10_000_000 {
            10
        } else {
            30
        };

        // Pre-build problems per seed so all arms see identical graphs & mutations.
        let problems: Vec<(Csr, Vec<f32>, Vec<f32>)> = SEEDS
            .iter()
            .map(|&seed| build_problem(seed, n, deg))
            .collect();
        let nnz = problems[0].0.nnz();

        for &(rate_label, rate) in MUTATION_RATES {
            let muts_per_seed: Vec<Vec<Vec<usize>>> = SEEDS
                .iter()
                .zip(problems.iter())
                .map(|(&seed, (csr, _, _))| build_mutation_indices(seed, csr.nnz(), rate, ticks))
                .collect();

            let mut cpu_legacy = Vec::with_capacity(SEEDS.len());
            let mut sparsl_cpu = Vec::with_capacity(SEEDS.len());
            let mut sparsl_cpu_bytes = 0usize;
            let mut prep_cpu = Vec::with_capacity(SEEDS.len());
            let mut prep_cpu_bytes = 0usize;

            for ((csr, weights, x), muts) in problems.iter().zip(muts_per_seed.iter()) {
                let (ms, _) = bench_spmv_arm_cpu_legacy(&cpu, csr, weights, x, muts);
                cpu_legacy.push(ms);
                let (ms, b) = bench_spmv_arm_sparsl_cpu(csr, weights, x, muts);
                sparsl_cpu.push(ms);
                sparsl_cpu_bytes = b;
                let (ms, b) = bench_spmv_arm_prepared_cpu(&cpu, csr, weights, x, muts);
                prep_cpu.push(ms);
                prep_cpu_bytes = b;
            }

            let (med, spr) = median_and_spread(&mut cpu_legacy);
            println!(
                "| {scale_label} | {nnz} | {rate_label} | SpmvBackend CPU (legacy) | {med:.3} | 0 | {spr:.2}x |"
            );
            let (med, spr) = median_and_spread(&mut sparsl_cpu);
            println!(
                "| {scale_label} | {nnz} | {rate_label} | sparsl 0.3.0 SparseOp (CPU) | {med:.3} | {sparsl_cpu_bytes} | {spr:.2}x |"
            );
            let (med, spr) = median_and_spread(&mut prep_cpu);
            println!(
                "| {scale_label} | {nnz} | {rate_label} | PreparedSpmvOp CPU | {med:.3} | {prep_cpu_bytes} | {spr:.2}x |"
            );

            #[cfg(feature = "gpu")]
            if let Some(ref g) = gpu {
                let mut metal_legacy = Vec::with_capacity(SEEDS.len());
                let mut metal_legacy_bytes = 0usize;
                let mut sparsl_metal = Vec::with_capacity(SEEDS.len());
                let mut sparsl_metal_bytes = 0usize;
                let mut prep_metal = Vec::with_capacity(SEEDS.len());
                let mut prep_metal_bytes = 0usize;

                for ((csr, weights, x), muts) in problems.iter().zip(muts_per_seed.iter()) {
                    let (ms, b) = bench_spmv_arm_metal_legacy(g, csr, weights, x, muts);
                    metal_legacy.push(ms);
                    metal_legacy_bytes = b;
                    let (ms, b) = bench_spmv_arm_sparsl_metal(g, csr, weights, x, muts);
                    sparsl_metal.push(ms);
                    sparsl_metal_bytes = b;
                    let (ms, b) = bench_spmv_arm_prepared_metal(g, csr, weights, x, muts);
                    prep_metal.push(ms);
                    prep_metal_bytes = b;
                }

                let (med, spr) = median_and_spread(&mut metal_legacy);
                println!(
                    "| {scale_label} | {nnz} | {rate_label} | SpmvBackend Metal (legacy) | {med:.3} | {metal_legacy_bytes} | {spr:.2}x |"
                );
                let (med, spr) = median_and_spread(&mut sparsl_metal);
                println!(
                    "| {scale_label} | {nnz} | {rate_label} | sparsl 0.3.0 SparseOp (Metal) | {med:.3} | {sparsl_metal_bytes} | {spr:.2}x |"
                );
                let (med, spr) = median_and_spread(&mut prep_metal);
                println!(
                    "| {scale_label} | {nnz} | {rate_label} | PreparedSpmvOp Metal | {med:.3} | {prep_metal_bytes} | {spr:.2}x |"
                );
            }
        }
    }

    println!("\n## 2. Multi-tick fused SpMV + LIF ({MULTI_TICK_STEPS} ticks)\n");
    println!(
        "| Scale | nnz | Arm | Median (ms / {MULTI_TICK_STEPS} ticks) | Multi-seed spread (max/min) |"
    );
    println!("|---|---:|---|---:|---:|");

    for &(scale_label, n, deg) in &SCALES[..2] {
        let mut cpu_legacy = Vec::with_capacity(SEEDS.len());
        let mut prep_cpu = Vec::with_capacity(SEEDS.len());
        #[cfg(feature = "gpu")]
        let mut prep_metal = Vec::with_capacity(SEEDS.len());
        let mut nnz_out = 0usize;

        for &seed in &SEEDS {
            let (csr, weights, x) = build_problem(seed, n, deg);
            nnz_out = csr.nnz();
            let xs: Vec<&[f32]> = vec![x.as_slice(); MULTI_TICK_STEPS];

            // Legacy SpmvBackend CPU (single-step loop)
            let mut v = vec![0.1f32; n];
            let mut th = vec![0.8f32; n];
            let mut spk = vec![false; n];
            let start = Instant::now();
            for frame in &xs {
                cpu.fused_spmv_lif_integrate(
                    &csr, &weights, frame, &mut v, &mut th, &mut spk, 0.92, 0.0, 0.1,
                );
            }
            cpu_legacy.push(start.elapsed().as_secs_f64() * 1000.0);

            // PreparedSpmvOp CPU (single-barrier batched multi-tick)
            let op = cpu.prepare_op(&csr, &weights).expect("prepare_op cpu");
            v.fill(0.1);
            th.fill(0.8);
            spk.fill(false);
            let start = Instant::now();
            op.fused_spmv_lif_steps(&xs, &mut v, &mut th, &mut spk, 0.92, 0.0, 0.1);
            prep_cpu.push(start.elapsed().as_secs_f64() * 1000.0);

            #[cfg(feature = "gpu")]
            if let Some(ref g) = gpu {
                let gop = g.prepare_op(&csr, &weights).expect("prepare_op metal");
                v.fill(0.1);
                th.fill(0.8);
                spk.fill(false);
                // Warmup
                gop.fused_spmv_lif_steps(&xs[..1], &mut v, &mut th, &mut spk, 0.92, 0.0, 0.1);
                v.fill(0.1);
                th.fill(0.8);
                spk.fill(false);
                let start = Instant::now();
                gop.fused_spmv_lif_steps(&xs, &mut v, &mut th, &mut spk, 0.92, 0.0, 0.1);
                prep_metal.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }

        let (med, spr) = median_and_spread(&mut cpu_legacy);
        println!(
            "| {scale_label} | {nnz_out} | SpmvBackend CPU (64x single-step) | {med:.3} | {spr:.2}x |"
        );
        let (med, spr) = median_and_spread(&mut prep_cpu);
        println!(
            "| {scale_label} | {nnz_out} | PreparedSpmvOp CPU (batched) | {med:.3} | {spr:.2}x |"
        );
        #[cfg(feature = "gpu")]
        if gpu.is_some() {
            let (med, spr) = median_and_spread(&mut prep_metal);
            println!(
                "| {scale_label} | {nnz_out} | PreparedSpmvOp Metal (1 cmdbuf) | {med:.3} | {spr:.2}x |"
            );
        }
    }
}
