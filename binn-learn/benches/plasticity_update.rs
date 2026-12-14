use std::hint::black_box;
use std::time::Instant;

use binn_core::Csr;
use binn_engine::Engine;
use binn_learn::three_factor::{coincidence_engine, run_coincidence_trial};
use binn_learn::{
    shd_matched_forward_arm_tau, shd_matched_loss_only_and_gradient_arm_tau_with_workspace,
    AttentionConfig, AttentionParams, Learner, MatchedArm, MatchedShdSample, Modulators,
    ShdAlifArm, ShdAlifConfig, ShdAlifRule, ShdArmWeightLayout, ShdArmWeights, ShdArmWorkspace,
    ShdDfa, ShdExample, ShdMatchedWeights, ShdTrainConfig, ThreeFactor, MATCHED_PHYSICAL_TAU_MS,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const MULTISEED_PINNED_SEEDS: [u64; 5] = [101, 202, 303, 404, 505];

fn build_seeded_sparse_engine(n_cells: usize, fanout: usize, seed: u64) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    let mut row_ptr = Vec::with_capacity(n_cells + 1);
    let mut col = Vec::with_capacity(n_cells * fanout);
    row_ptr.push(0);
    // Odd stride guarantees full period over power-of-two `n_cells = 1024`,
    // yielding exactly `n_cells * fanout = 65_536` synapses for every seed.
    let stride = (((seed as usize) * 2) + 17) | 1;
    let offset = (seed as usize).wrapping_mul(29) + 1;
    for pre in 0..n_cells {
        let base = pre.wrapping_mul(131).wrapping_add(offset);
        let mut row_cols: Vec<u32> = (0..fanout)
            .map(|k| ((base + k * stride) % n_cells) as u32)
            .collect();
        row_cols.sort_unstable();
        row_cols.dedup();
        col.extend_from_slice(&row_cols);
        row_ptr.push(col.len() as u32);
    }
    let nnz = col.len();
    let conn = Csr::from_parts(row_ptr, col).expect("seeded sparse bench CSR");
    eng.set_connectivity(conn, vec![0.05; nnz]);
    eng
}

fn run_sparse_step(
    engine: &mut Engine,
    learner: &mut ThreeFactor,
    tick: &mut u64,
    seed: u64,
    active_cells: u32,
    dt: u64,
) {
    let mask = (engine.num_cells() - 1) as u32;
    let seed_mix = (seed as u32).wrapping_mul(193);
    for k in 0..active_cells {
        let cell = seed_mix
            .wrapping_add((*tick as u32).wrapping_mul(37))
            .wrapping_add(k.wrapping_mul(97))
            & mask;
        engine.inject_weighted(cell, 0, *tick, 2.0);
    }
    engine.step_until(*tick + 2);
    let reward = if (*tick / dt.max(1)).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    learner.update(engine, Modulators::reward(reward));
    *tick += dt;
}

fn prepare_steady_state(seed: u64) -> (Engine, ThreeFactor, u64) {
    let mut engine = build_seeded_sparse_engine(1024, 64, seed);
    let mut learner = ThreeFactor::new(0.05, 1e-4, 30.0);
    let mut tick = 10u64;
    // Warm up past the historical 613-step subnormal stall horizon.
    for _ in 0..650 {
        run_sparse_step(&mut engine, &mut learner, &mut tick, seed, 10, 5);
    }
    (engine, learner, tick)
}

fn prepare_post_burst_recovery(seed: u64) -> (Engine, ThreeFactor, u64) {
    let mut engine = build_seeded_sparse_engine(1024, 64, seed);
    let mut learner = ThreeFactor::new(0.05, 1e-4, 30.0);
    let mut tick = 10u64;
    // Force a dense burst above `nnz / 2` (64 cells/step x 12 steps touches >50% of
    // all 65,536 edges while staying below the recurrent supercritical threshold).
    let mask = (engine.num_cells() - 1) as u32;
    let seed_mix = (seed as u32).wrapping_mul(193);
    for _ in 0..12 {
        for k in 0..64u32 {
            let cell = seed_mix
                .wrapping_add((tick as u32).wrapping_mul(37))
                .wrapping_add(k.wrapping_mul(97))
                & mask;
            engine.inject_weighted(cell, 0, tick, 2.0);
        }
        engine.step_until(tick + 2);
        learner.update(&mut engine, Modulators::zero());
        tick += 5;
    }
    // Advance quiescent decay steps until burst traces flush to +0.0 and
    // sparse tracking recovers (`can_sparse_apply_weights() == true`).
    for _ in 0..220 {
        engine.step_until(tick + 2);
        learner.update(&mut engine, Modulators::zero());
        tick += 20;
        if engine.syn.can_sparse_apply_weights() {
            break;
        }
    }
    (engine, learner, tick)
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn report_multiseed_spread(label: &str, prepare: fn(u64) -> (Engine, ThreeFactor, u64)) {
    const MEASURED_STEPS: usize = 40;
    let mut seed_medians_us = Vec::with_capacity(MULTISEED_PINNED_SEEDS.len());
    let mut nnz = 0usize;
    let mut sparse_recovered = 0usize;

    for &seed in &MULTISEED_PINNED_SEEDS {
        let (mut engine, mut learner, mut tick) = prepare(seed);
        nnz = engine.edge_w.len();
        if engine.syn.can_sparse_apply_weights() {
            sparse_recovered += 1;
        }
        let mut step_us = Vec::with_capacity(MEASURED_STEPS);
        for _ in 0..MEASURED_STEPS {
            let start = Instant::now();
            run_sparse_step(&mut engine, &mut learner, &mut tick, seed, 10, 5);
            black_box(engine.edge_w[0]);
            step_us.push(start.elapsed().as_secs_f64() * 1e6);
        }
        seed_medians_us.push(median_f64(&mut step_us));
    }

    let mut sorted = seed_medians_us.clone();
    let med = median_f64(&mut sorted);
    let mut abs_devs: Vec<f64> = seed_medians_us.iter().map(|&v| (v - med).abs()).collect();
    let mad = median_f64(&mut abs_devs);
    let n = seed_medians_us.len() as f64;
    let mean = seed_medians_us.iter().sum::<f64>() / n;
    let var = seed_medians_us
        .iter()
        .map(|&v| (v - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    // 95% Student-t CI for df = n - 1 = 4 (t_{0.975, 4} = 2.776445).
    let half_ci = 2.776_445 * (var / n).sqrt();
    let ns_per_syn = (med * 1e3) / (nnz as f64);

    eprintln!(
        "[sparse_three_factor_multiseed/{label}] seeds={} nnz={} sparse_active={}/{} \
         median={:.2} us ({:.3} ns/synapse) MAD={:.2} us 95%_CI=[{:.2}, {:.2}] us",
        MULTISEED_PINNED_SEEDS.len(),
        nnz,
        sparse_recovered,
        MULTISEED_PINNED_SEEDS.len(),
        med,
        ns_per_syn,
        mad,
        (mean - half_ci).max(0.0),
        mean + half_ci,
    );
}

fn build_sparse_engine(n_cells: usize, fanout: usize) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    let mut row_ptr = Vec::with_capacity(n_cells + 1);
    let mut col = Vec::with_capacity(n_cells * fanout);
    row_ptr.push(0);
    for pre in 0..n_cells {
        let base = pre.wrapping_mul(131);
        let mut row_cols: Vec<u32> = (0..fanout)
            .map(|k| ((base + k * 17 + 1) % n_cells) as u32)
            .collect();
        row_cols.sort_unstable();
        row_cols.dedup();
        col.extend_from_slice(&row_cols);
        row_ptr.push(col.len() as u32);
    }
    let nnz = col.len();
    let conn = Csr::from_parts(row_ptr, col).expect("sparse bench CSR");
    eng.set_connectivity(conn, vec![0.05; nnz]);
    eng
}

fn plasticity_update(c: &mut Criterion) {
    c.bench_function("three_factor_coincidence_trial", |b| {
        b.iter(|| {
            let mut engine = coincidence_engine(0.1);
            let mut learner = ThreeFactor::new(0.2, 0.0, 30.0);
            run_coincidence_trial(&mut engine, &mut learner, Modulators::reward(1.0), 10);
            black_box(engine.edge_w);
        });
    });

    // Sparse network plasticity step (1% active cells across ~64k synapses).
    let mut sparse_engine = build_sparse_engine(1024, 64);
    let nnz = sparse_engine.edge_w.len() as u64;
    let mut sparse_learner = ThreeFactor::new(0.05, 1e-4, 30.0);
    let mut tick = 10u64;
    let mut group = c.benchmark_group("sparse_three_factor");
    group.throughput(Throughput::Elements(nnz));
    group.bench_function("n1024_nnz64k_1pct_active", |b| {
        b.iter(|| {
            for k in 0..10u32 {
                let cell = ((tick as u32).wrapping_mul(37).wrapping_add(k * 97)) & 1023;
                sparse_engine.inject_weighted(cell, 0, tick, 2.0);
            }
            sparse_engine.step_until(tick + 2);
            sparse_learner.update(&mut sparse_engine, Modulators::reward(1.0));
            tick += 5;
            black_box(sparse_engine.edge_w[0]);
        });
    });
    group.finish();

    // Multi-seed reproducible benchmark over 5 pinned seeds (1,024 cells, 65,536 synapses)
    // covering steady-state and post-burst sparse recovery.
    let mut ms_group = c.benchmark_group("sparse_three_factor_multiseed");
    ms_group.throughput(Throughput::Elements(65_536));
    if !std::env::args().any(|arg| arg == "--test") {
        report_multiseed_spread("steady_state", prepare_steady_state);
        report_multiseed_spread("post_burst_recovery", prepare_post_burst_recovery);
    }
    for &seed in &MULTISEED_PINNED_SEEDS {
        let (mut steady_eng, mut steady_learner, mut steady_tick) = prepare_steady_state(seed);
        ms_group.bench_with_input(BenchmarkId::new("steady_state", seed), &seed, |b, &s| {
            b.iter(|| {
                run_sparse_step(
                    &mut steady_eng,
                    &mut steady_learner,
                    &mut steady_tick,
                    s,
                    10,
                    5,
                );
                black_box(steady_eng.edge_w[0]);
            });
        });

        let (mut burst_eng, mut burst_learner, mut burst_tick) = prepare_post_burst_recovery(seed);
        ms_group.bench_with_input(
            BenchmarkId::new("post_burst_recovery", seed),
            &seed,
            |b, &s| {
                b.iter(|| {
                    run_sparse_step(
                        &mut burst_eng,
                        &mut burst_learner,
                        &mut burst_tick,
                        s,
                        10,
                        5,
                    );
                    black_box(burst_eng.edge_w[0]);
                });
            },
        );
    }
    ms_group.finish();

    // Wave 4 SHD training & eval mega-kernels (sparse 700-channel & 140-channel rasters).
    let (t_steps, n_in_700, hidden, n_classes) = (100usize, 700usize, 128usize, 20usize);
    let mut frames_700 = vec![0.0f32; t_steps * n_in_700];
    for t in 0..t_steps {
        for rep in 0..8usize {
            let ch = (t * 37 + rep * 83) % n_in_700;
            frames_700[t * n_in_700 + ch] = 1.0;
        }
    }
    let shd_ex = ShdExample {
        frames: frames_700,
        t: t_steps,
        n_in: n_in_700,
        label: 3,
    };
    let shd_test = [shd_ex.clone()];

    let mut alif_group = c.benchmark_group("wave4_shd_training");
    let alif_ff_cfg = ShdAlifConfig::feedforward_fixed(hidden, n_classes, 0.02, 1);
    let mut alif_ff = ShdAlifArm::new(&shd_ex, &alif_ff_cfg, ShdAlifRule::Dfa, 42);
    alif_group.bench_function("alif_ff_fixed_step_700x128_t100", |b| {
        b.iter(|| {
            black_box(alif_ff.train_and_evaluate(1, std::slice::from_ref(&shd_ex), &shd_test));
        });
    });

    let alif_rec_cfg = alif_ff_cfg.with_recurrent(true).with_adaptive(true);
    let mut alif_rec = ShdAlifArm::new(&shd_ex, &alif_rec_cfg, ShdAlifRule::Dfa, 42);
    alif_group.bench_function("alif_rec_adaptive_step_700x128_t100", |b| {
        b.iter(|| {
            black_box(alif_rec.train_and_evaluate(1, std::slice::from_ref(&shd_ex), &shd_test));
        });
    });

    let eprop_cfg = ShdTrainConfig {
        hidden,
        n_classes,
        lr: 0.02,
        beta: 5.0,
        epochs: 1,
    };
    let mut dfa_arm = ShdDfa::new(&shd_ex, eprop_cfg, 42);
    alif_group.bench_function("eprop_dfa_step_700x128_t100", |b| {
        b.iter(|| {
            black_box(dfa_arm.train_and_evaluate(1, std::slice::from_ref(&shd_ex), &shd_test));
        });
    });

    let n_in_140 = 140usize;
    let sparse_frames: Vec<Vec<(usize, f32)>> = (0..t_steps)
        .map(|t| {
            (0..6)
                .map(|k| ((t * 17 + k * 23) % n_in_140, 1.0))
                .collect()
        })
        .collect();
    let matched_sample = MatchedShdSample::new(3, sparse_frames, n_in_140, 2.0);
    let base_w = ShdMatchedWeights::deterministic(n_in_140, hidden, n_classes, 42);
    let w_rec: Vec<f32> = (0..hidden * hidden)
        .map(|i| (((i % 19) as f32) - 9.0) * 5e-3)
        .collect();
    let attn = AttentionParams::deterministic(
        hidden,
        n_classes,
        AttentionConfig::new(32, 1).expect("attn cfg"),
        99,
    )
    .expect("attn params");
    let arm_weights =
        ShdArmWeights::new_attentive(base_w, MatchedArm::ALL_ATTENTION[3], w_rec, attn)
            .expect("arm weights");
    let arm_layout = ShdArmWeightLayout::prepare(&arm_weights);
    let mut arm_ws = ShdArmWorkspace::default();

    alif_group.bench_function("matched_rec_alif_attn_forward_only_140x128_t100", |b| {
        b.iter(|| {
            black_box(
                shd_matched_forward_arm_tau(
                    &arm_weights,
                    &arm_layout,
                    &matched_sample,
                    MATCHED_PHYSICAL_TAU_MS,
                )
                .expect("forward_arm_tau"),
            );
        });
    });

    alif_group.bench_function("matched_rec_alif_attn_loss_grad_ws_140x128_t100", |b| {
        b.iter(|| {
            black_box(
                shd_matched_loss_only_and_gradient_arm_tau_with_workspace(
                    &arm_weights,
                    &arm_layout,
                    &matched_sample,
                    1.0,
                    MATCHED_PHYSICAL_TAU_MS,
                    &mut arm_ws,
                )
                .expect("loss_only_and_gradient_arm_tau_with_workspace"),
            );
        });
    });
    alif_group.finish();
}

criterion_group!(benches, plasticity_update);
criterion_main!(benches);
