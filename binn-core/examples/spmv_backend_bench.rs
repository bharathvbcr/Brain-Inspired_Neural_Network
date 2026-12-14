//! Reproducible multi-seed benchmark comparing baseline vs. optimized
//! `SpmvBackend` CPU and Metal GPU paths alongside direct `sparsl::SparseOp`
//! at 10^5, 10^6, and 10^7 synapses on both uniform and hub-skewed graphs.
//!
//! Run on CPU (all platforms):
//! `cargo run --release -p binn-core --example spmv_backend_bench`
//!
//! Run with Metal GPU arms included (macOS):
//! `cargo run --release -p binn-core --features gpu --example spmv_backend_bench`

use std::time::{Duration, Instant};

use binn_core::{Backend, Csr, Rng, SpmvBackend, SpmvBackendConfig, TrackedSparseMatrix};
use rayon::prelude::*;

const SEEDS: &[u64] = &[
    0x51EE_D001,
    0x51EE_D002,
    0x51EE_D003,
    0x51EE_D004,
    0x51EE_D005,
];

#[derive(Clone, Copy)]
struct ScaleSpec {
    label: &'static str,
    nrows: usize,
    target_nnz: usize,
    spmv_iters: usize,
    lif_ticks: usize,
}

const SCALES: &[ScaleSpec] = &[
    ScaleSpec {
        label: "1e5",
        nrows: 2_000,
        target_nnz: 100_000,
        spmv_iters: 40,
        lif_ticks: 16,
    },
    ScaleSpec {
        label: "1e6",
        nrows: 5_000,
        target_nnz: 1_000_000,
        spmv_iters: 20,
        lif_ticks: 16,
    },
    ScaleSpec {
        label: "1e7",
        nrows: 20_000,
        target_nnz: 10_000_000,
        spmv_iters: 8,
        lif_ticks: 8,
    },
];

#[derive(Clone, Copy)]
enum GraphKind {
    Uniform,
    Skewed,
}

impl GraphKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Skewed => "skewed",
        }
    }
}

fn build_graph(spec: ScaleSpec, kind: GraphKind, seed: u64) -> (Csr, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let n = spec.nrows;
    let avg_deg = (spec.target_nnz / n).max(1);
    let mut adj: Vec<Vec<u32>> = Vec::with_capacity(n);

    match kind {
        GraphKind::Uniform => {
            for r in 0..n {
                let mut row = Vec::with_capacity(avg_deg);
                for k in 0..avg_deg {
                    row.push(((r * 17 + k * 31 + (seed as usize)) % n) as u32);
                }
                adj.push(row);
            }
        }
        GraphKind::Skewed => {
            // Hub-skewed biological graph: top 5% of rows carry ~75% of all synapses.
            let hub_rows = (n / 20).max(1);
            let normal_rows = n.saturating_sub(hub_rows).max(1);
            let hub_nnz = (spec.target_nnz * 3) / 4;
            let normal_nnz = spec.target_nnz.saturating_sub(hub_nnz);
            let hub_deg = (hub_nnz / hub_rows).max(1);
            let normal_deg = (normal_nnz / normal_rows).max(1);

            for r in 0..n {
                let deg = if r < hub_rows { hub_deg } else { normal_deg };
                let mut row = Vec::with_capacity(deg);
                for k in 0..deg {
                    row.push(((r * 19 + k * 29 + (seed as usize)) % n) as u32);
                }
                adj.push(row);
            }
        }
    }

    let csr = Csr::from_adjacency(&adj);
    let weights: Vec<f32> = (0..csr.nnz()).map(|_| rng.next_f32() - 0.5).collect();
    let x: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
    (csr, weights, x)
}

/// Previous baseline: fixed 64-row scalar CPU SpMV.
fn baseline_spmv_cpu_scalar(csr: &Csr, weights: &[f32], x: &[f32], y: &mut [f32]) {
    y.par_iter_mut()
        .enumerate()
        .with_min_len(64)
        .for_each(|(r, y_val)| {
            let row_start = csr.row_ptr[r] as usize;
            let row_end = csr.row_ptr[r + 1] as usize;
            let mut sum = 0.0f32;
            for i in row_start..row_end {
                let col = csr.col[i] as usize;
                sum += weights[i] * x[col];
            }
            *y_val += sum;
        });
}

/// Previous baseline: per-tick Rayon barrier scalar fused SpMV+LIF.
#[allow(clippy::too_many_arguments)]
fn baseline_fused_steps_cpu_scalar(
    csr: &Csr,
    weights: &[f32],
    xs: &[&[f32]],
    v: &mut [f32],
    theta: &mut [f32],
    spikes: &mut [bool],
    decay: f32,
    v_reset: f32,
    delta_theta: f32,
) {
    for x in xs {
        v.par_iter_mut()
            .zip(theta.par_iter_mut())
            .zip(spikes.par_iter_mut())
            .enumerate()
            .with_min_len(64)
            .for_each(|(r, ((v_i, th_i), spk_i))| {
                let row_start = csr.row_ptr[r] as usize;
                let row_end = csr.row_ptr[r + 1] as usize;
                let mut synaptic_sum = 0.0f32;
                for i in row_start..row_end {
                    let col = csr.col[i] as usize;
                    synaptic_sum += weights[i] * x[col];
                }
                let voltage = *v_i * decay + synaptic_sum;
                if voltage >= *th_i {
                    *spk_i = true;
                    *v_i = v_reset;
                    *th_i += delta_theta;
                } else {
                    *spk_i = false;
                    *v_i = voltage;
                }
            });
    }
}

fn spmv_bytes(csr: &Csr) -> f64 {
    // CSR SpMV effective traffic: col (4B) + weight (4B) + x[col] (4B) per nnz
    // plus row_ptr (4B) + y read/write (8B) per row.
    (12 * csr.nnz() + 12 * csr.nrows()) as f64
}

fn ms_per_iter(d: Duration, iters: usize) -> f64 {
    d.as_secs_f64() * 1000.0 / iters as f64
}

fn stats(samples: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    let min = *sorted.first().unwrap();
    let max = *sorted.last().unwrap();
    let spread = if min > 0.0 { max / min } else { 1.0 };
    (median, min, max, spread)
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let cpu = SpmvBackend::new(SpmvBackendConfig {
        backend: Backend::CpuParallel,
        batch_size: 64,
    });

    println!(
        "SpMV/LIF backend benchmark (threads={}, seeds={}{})",
        rayon::current_num_threads(),
        SEEDS.len(),
        if quick { ", --quick" } else { "" }
    );
    println!("Effective GB/s uses standard CSR SpMV traffic = 12 * nnz + 12 * nrows bytes.\n");

    println!(
        "## SpMV (single-tick, median across {} pinned seeds)",
        SEEDS.len()
    );
    println!(
        "| scale | graph | nnz | baseline CPU (ms) | optimized CPU (ms) | sparsl CPU (ms) | \
         CPU speedup | opt GB/s | opt spread (max/min) |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");

    for &spec in SCALES {
        let iters = if quick {
            (spec.spmv_iters / 4).max(2)
        } else {
            spec.spmv_iters
        };

        for kind in [GraphKind::Uniform, GraphKind::Skewed] {
            let mut base_ms = Vec::with_capacity(SEEDS.len());
            let mut opt_ms = Vec::with_capacity(SEEDS.len());
            let mut sparsl_ms = Vec::with_capacity(SEEDS.len());
            let mut nnz_last = 0usize;
            let mut bytes_last = 0.0f64;

            for &seed in SEEDS {
                let (csr, weights, x) = build_graph(spec, kind, seed);
                nnz_last = csr.nnz();
                bytes_last = spmv_bytes(&csr);
                let tracked = TrackedSparseMatrix::new(csr.clone(), weights.clone())
                    .expect("valid tracked matrix");
                let sparsl_op = cpu
                    .prepare_sparse(&csr, &weights)
                    .expect("valid sparsl CPU plan");

                // Parity check on every seed
                let mut y_base = vec![0.0f32; csr.nrows()];
                baseline_spmv_cpu_scalar(&csr, &weights, &x, &mut y_base);
                let mut y_opt = vec![0.0f32; csr.nrows()];
                cpu.spmv_tracked(&tracked, &x, &mut y_opt);

                let max_abs_term = weights
                    .iter()
                    .zip(csr.col.iter())
                    .map(|(&w, &c)| (w * x[c as usize]).abs())
                    .fold(0.0f32, f32::max);
                let max_row_nnz = (0..csr.nrows())
                    .map(|r| csr.row_cols(r).len())
                    .max()
                    .unwrap_or(0);
                let max_abs_res = y_base.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
                let tol = sparsl::tolerance_for_spmv(max_row_nnz, max_abs_term, max_abs_res);
                for (i, (&a, &b)) in y_base.iter().zip(y_opt.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= tol,
                        "parity failure at {} {} seed={seed:#x} row={i}: {a} vs {b} (tol={tol})",
                        spec.label,
                        kind.label()
                    );
                }

                // Warmup + timed baseline CPU
                let mut y = vec![0.0f32; csr.nrows()];
                baseline_spmv_cpu_scalar(&csr, &weights, &x, &mut y);
                let t0 = Instant::now();
                for _ in 0..iters {
                    y.fill(0.0);
                    baseline_spmv_cpu_scalar(&csr, &weights, &x, &mut y);
                }
                base_ms.push(ms_per_iter(t0.elapsed(), iters));

                // Warmup + timed optimized CPU (tracked)
                y.fill(0.0);
                cpu.spmv_tracked(&tracked, &x, &mut y);
                let t1 = Instant::now();
                for _ in 0..iters {
                    y.fill(0.0);
                    cpu.spmv_tracked(&tracked, &x, &mut y);
                }
                opt_ms.push(ms_per_iter(t1.elapsed(), iters));

                // Warmup + timed direct sparsl CPU
                y.fill(0.0);
                sparsl_op.spmv(&x, &mut y).expect("sparsl spmv");
                let t2 = Instant::now();
                for _ in 0..iters {
                    y.fill(0.0);
                    sparsl_op.spmv(&x, &mut y).expect("sparsl spmv");
                }
                sparsl_ms.push(ms_per_iter(t2.elapsed(), iters));
            }

            let (b_med, _, _, _) = stats(&base_ms);
            let (o_med, _, _, o_spread) = stats(&opt_ms);
            let (s_med, _, _, _) = stats(&sparsl_ms);
            let gbs = (bytes_last / 1e9) / (o_med / 1e3);

            println!(
                "| {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.2}x | {:.2} | {:.2}x |",
                spec.label,
                kind.label(),
                nnz_last,
                b_med,
                o_med,
                s_med,
                b_med / o_med,
                gbs,
                o_spread,
            );
        }
    }

    println!(
        "\n## Multi-tick Fused SpMV+LIF (single-barrier CPU vs. T-barrier baseline, {} seeds)",
        SEEDS.len()
    );
    println!(
        "| scale | graph | T | baseline (ms/tick) | optimized (ms/tick) | speedup | \
         opt spread (max/min) |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|");

    for &spec in SCALES {
        let ticks = if quick {
            (spec.lif_ticks / 2).max(2)
        } else {
            spec.lif_ticks
        };
        for kind in [GraphKind::Uniform, GraphKind::Skewed] {
            let mut base_ms = Vec::with_capacity(SEEDS.len());
            let mut opt_ms = Vec::with_capacity(SEEDS.len());

            for &seed in SEEDS {
                let (csr, weights, x0) = build_graph(spec, kind, seed);
                let tracked = TrackedSparseMatrix::new(csr.clone(), weights.clone())
                    .expect("valid tracked matrix");
                let frames: Vec<Vec<f32>> = (0..ticks)
                    .map(|t| x0.iter().map(|&v| v * (1.0 + t as f32 * 0.01)).collect())
                    .collect();
                let xs: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
                let n = csr.nrows();

                let mut v_b = vec![0.1f32; n];
                let mut th_b = vec![0.8f32; n];
                let mut spk_b = vec![false; n];
                let t0 = Instant::now();
                baseline_fused_steps_cpu_scalar(
                    &csr, &weights, &xs, &mut v_b, &mut th_b, &mut spk_b, 0.92, 0.0, 0.1,
                );
                base_ms.push(ms_per_iter(t0.elapsed(), ticks));

                let mut v_o = vec![0.1f32; n];
                let mut th_o = vec![0.8f32; n];
                let mut spk_o = vec![false; n];
                let t1 = Instant::now();
                cpu.fused_spmv_lif_steps_tracked(
                    &tracked, &xs, &mut v_o, &mut th_o, &mut spk_o, 0.92, 0.0, 0.1,
                );
                opt_ms.push(ms_per_iter(t1.elapsed(), ticks));
            }

            let (b_med, _, _, _) = stats(&base_ms);
            let (o_med, _, _, o_spread) = stats(&opt_ms);
            println!(
                "| {} | {} | {} | {:.3} | {:.3} | {:.2}x | {:.2}x |",
                spec.label,
                kind.label(),
                ticks,
                b_med,
                o_med,
                b_med / o_med,
                o_spread,
            );
        }
    }

    #[cfg(feature = "gpu")]
    if Backend::MetalGpu.is_available() {
        println!("\n## Metal GPU: Legacy raw-slice vs. Tracked handle vs. Direct sparsl::SparseOp");
        println!(
            "| scale | graph | legacy Metal (ms) | tracked Metal (ms) | sparsl Metal (ms) | \
             tracked speedup | tracked GB/s | tracked spread | cache_stats |"
        );
        println!("|---|---|---:|---:|---:|---:|---:|---:|---|");

        for &spec in SCALES {
            let iters = if quick {
                (spec.spmv_iters / 4).max(2)
            } else {
                spec.spmv_iters
            };
            for kind in [GraphKind::Uniform, GraphKind::Skewed] {
                let mut leg_ms = Vec::with_capacity(SEEDS.len());
                let mut trk_ms = Vec::with_capacity(SEEDS.len());
                let mut dir_ms = Vec::with_capacity(SEEDS.len());
                let mut bytes_last = 0.0f64;

                for &seed in SEEDS {
                    let (csr, weights, x) = build_graph(spec, kind, seed);
                    bytes_last = spmv_bytes(&csr);
                    let tracked = TrackedSparseMatrix::new(csr.clone(), weights.clone())
                        .expect("valid tracked matrix");
                    let gpu_legacy = SpmvBackend::try_new(SpmvBackendConfig {
                        backend: Backend::MetalGpu,
                        batch_size: 1024,
                    })
                    .expect("MetalGpu available");
                    let gpu_tracked = SpmvBackend::try_new(SpmvBackendConfig {
                        backend: Backend::MetalGpu,
                        batch_size: 1024,
                    })
                    .expect("MetalGpu available");
                    let direct_op = gpu_tracked
                        .prepare_sparse(&csr, &weights)
                        .expect("prepare_sparse");

                    let mut y = vec![0.0f32; csr.nrows()];
                    // Warmup + legacy Metal
                    gpu_legacy.spmv(&csr, &weights, &x, &mut y);
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        y.fill(0.0);
                        gpu_legacy.spmv(&csr, &weights, &x, &mut y);
                    }
                    leg_ms.push(ms_per_iter(t0.elapsed(), iters));

                    // Warmup + tracked Metal (must stay at (1, 1) prepares/uploads)
                    y.fill(0.0);
                    gpu_tracked.spmv_tracked(&tracked, &x, &mut y);
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        y.fill(0.0);
                        gpu_tracked.spmv_tracked(&tracked, &x, &mut y);
                    }
                    trk_ms.push(ms_per_iter(t1.elapsed(), iters));
                    assert_eq!(
                        gpu_tracked.metal_cache_stats(),
                        Some((1, 1)),
                        "tracked Metal path regressed to per-dispatch prepare/upload!"
                    );

                    // Warmup + direct sparsl::SparseOp
                    y.fill(0.0);
                    direct_op.spmv(&x, &mut y).expect("direct spmv");
                    let t2 = Instant::now();
                    for _ in 0..iters {
                        y.fill(0.0);
                        direct_op.spmv(&x, &mut y).expect("direct spmv");
                    }
                    dir_ms.push(ms_per_iter(t2.elapsed(), iters));
                }

                let (l_med, _, _, _) = stats(&leg_ms);
                let (t_med, _, _, t_spread) = stats(&trk_ms);
                let (d_med, _, _, _) = stats(&dir_ms);
                let gbs = (bytes_last / 1e9) / (t_med / 1e3);
                println!(
                    "| {} | {} | {:.3} | {:.3} | {:.3} | {:.2}x | {:.2} | {:.2}x | (1, 1) |",
                    spec.label,
                    kind.label(),
                    l_med,
                    t_med,
                    d_med,
                    l_med / t_med,
                    gbs,
                    t_spread,
                );
            }
        }
    } else {
        println!(
            "\n(Metal GPU arms skipped: Backend::MetalGpu unavailable: {:?})",
            Backend::MetalGpu.unavailable_reason()
        );
    }

    #[cfg(not(feature = "gpu"))]
    println!("\n(Built without `--features gpu`; Metal GPU arms not compiled.)");
}
