//! Preregistered kill-gate runner comparing split-SoA structural delay rewiring,
//! static heterogeneous delays, delay-1 local learning, and a matched gradient
//! reference on `TemporalOrderSplit` and SHD.
//!
//! Enforces:
//! - GC1: All production spiking arms use only local spike timing, weights, and
//!   broadcast/class modulators with zero autograd.
//! - GC3: All delay sampling and tie-breaking uses `binn_core::Rng`.
//! - GC7: Every seed record emits `activity_sparsity`, disjoint work counters,
//!   wall time, peak memory, and `work_per_accuracy` via [`StructuredLogger`].
//! - Anti-degeneracy: Every arm builds a [`ReadoutAudit`] with [`StimulusProbe`]
//!   and obtains verdicts from [`Verdict`].

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use binn_core::{Csr, Rng, Tick};
use binn_data::{
    load_shd_split, Metrics, TemporalOrderSplit, WorkCosts, WorkCounters, TEMPORAL_DIFFICULTIES,
    TEMPORAL_ORDER_CHANCE, TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_engine::{Cell, CellId, Engine};
use binn_learn::{
    rewire_pruned_delays, train_bptt, DelayRewireConfig, DenseTemporalExample, LocalDelayStats,
    SharedTemporalNet,
};

use crate::delay_rewire_config::{DelayBenchmarkKind, DelayRewireArm, DelayRewireSuiteConfig};
use crate::guards::{Degeneracy, ReadoutAudit, StimulusProbe, Verdict};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::{
    mean, peak_rss_bytes, std_error, temporal_order_to_dense_examples, BudgetDisclosure,
};

/// One seed's measured outcome for a single arm on a single benchmark.
#[derive(Clone, Debug)]
pub struct DelayRewireSeedResult {
    pub benchmark: String,
    pub arm: DelayRewireArm,
    pub seed: u64,
    pub accuracy: f32,
    pub activity_sparsity: f32,
    pub nnz: usize,
    pub mean_delay: f32,
    pub total_rewired: usize,
    pub guided_rewired: usize,
    pub budget: BudgetDisclosure,
    pub audit_is_degenerate: bool,
    pub audit_distinct_predictions: usize,
    pub audit_distinct_states: usize,
    pub audit_n_eval: usize,
    pub audit_defects: Vec<Degeneracy>,
}

/// Multi-seed summary for one arm on one benchmark.
#[derive(Clone, Debug)]
pub struct DelayRewireArmSummary {
    pub benchmark: String,
    pub arm: DelayRewireArm,
    pub n_seeds: usize,
    pub mean_accuracy: f32,
    pub se_accuracy: f32,
    pub min_accuracy: f32,
    pub max_accuracy: f32,
    pub mean_activity_sparsity: f32,
    pub mean_work_per_accuracy: f64,
    pub mean_wall_secs: f64,
    pub max_peak_rss_bytes: u64,
    pub nnz: usize,
    pub mean_delay: f32,
    pub mean_total_rewired: f32,
    pub total_source_spikes: u64,
    pub total_synaptic_deliveries: u64,
    pub total_cell_updates: u64,
    pub total_plasticity_updates: u64,
    pub any_degenerate: bool,
    pub verdict: Verdict,
}

/// Full report for one benchmark (either `TemporalOrderSplit` or SHD).
#[derive(Clone, Debug)]
pub struct DelayBenchmarkReport {
    pub benchmark: String,
    pub n_train: usize,
    pub n_test: usize,
    pub n_in: usize,
    pub timesteps: usize,
    pub n_classes: usize,
    pub chance: f32,
    pub is_fixture: bool,
    pub seeds: Vec<DelayRewireSeedResult>,
    pub summaries: Vec<DelayRewireArmSummary>,
    pub structured_log: String,
}

/// Complete multi-benchmark kill-gate report.
#[derive(Clone, Debug)]
pub struct DelayRewireSuiteReport {
    pub config: DelayRewireSuiteConfig,
    pub config_hash: String,
    pub benchmarks: Vec<DelayBenchmarkReport>,
}

impl DelayRewireSuiteReport {
    /// Render a Markdown report including multi-seed spread, disjoint work
    /// counters, wall time, peak memory, and GC7 activity sparsity.
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        let _ = writeln!(
            &mut md,
            "# Split-SoA Structural Delay Rewiring Kill-Gate Suite\n"
        );
        let _ = writeln!(&mut md, "- Config hash: `{}`", self.config_hash);
        let _ = writeln!(
            &mut md,
            "- Protocol version: `{}` | Seeds: `{}` | Max delay: `{}` ticks | Rewire fraction: `{:.2}`",
            self.config.protocol_version,
            self.config.n_seeds,
            self.config.max_delay,
            self.config.rewire_fraction
        );
        let _ = writeln!(&mut md);

        for bench in &self.benchmarks {
            let _ = writeln!(&mut md, "## Benchmark: `{}`", bench.benchmark);
            let _ = writeln!(
                &mut md,
                "- Split: train={}, test={}, n_in={}, T={}, classes={}, chance={:.4}{}\n",
                bench.n_train,
                bench.n_test,
                bench.n_in,
                bench.timesteps,
                bench.n_classes,
                bench.chance,
                if bench.is_fixture {
                    " (**CI fixture**, not full SHD)"
                } else {
                    ""
                }
            );
            let _ = writeln!(
                &mut md,
                "| Arm | Mean Acc | SE | Spread [min, max] | Activity Sparsity (GC7) | NNZ | Mean Delay | Rewired | Work/Acc | Wall (s) | Peak RSS (B) | Verdict |"
            );
            let _ = writeln!(
                &mut md,
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"
            );
            for s in &bench.summaries {
                let _ = writeln!(
                    &mut md,
                    "| {} | {:.4} | {:.4} | [{:.4}, {:.4}] | {:.5} | {} | {:.2} | {:.1} | {:.1} | {:.4} | {} | {} |",
                    s.arm.as_str(),
                    s.mean_accuracy,
                    s.se_accuracy,
                    s.min_accuracy,
                    s.max_accuracy,
                    s.mean_activity_sparsity,
                    s.nnz,
                    s.mean_delay,
                    s.mean_total_rewired,
                    s.mean_work_per_accuracy,
                    s.mean_wall_secs,
                    s.max_peak_rss_bytes,
                    s.verdict.label(),
                );
            }
            let _ = writeln!(&mut md);
            let _ = writeln!(
                &mut md,
                "### Disjoint Work Counters (`{}`)\n",
                bench.benchmark
            );
            let _ = writeln!(
                &mut md,
                "| Arm | Source Spikes | Synaptic Deliveries | Cell Updates | Plasticity Updates | Degenerate |"
            );
            let _ = writeln!(&mut md, "|---|---:|---:|---:|---:|---|");
            for s in &bench.summaries {
                let _ = writeln!(
                    &mut md,
                    "| {} | {} | {} | {} | {} | {} |",
                    s.arm.as_str(),
                    s.total_source_spikes,
                    s.total_synaptic_deliveries,
                    s.total_cell_updates,
                    s.total_plasticity_updates,
                    s.any_degenerate,
                );
            }
            let _ = writeln!(&mut md);
        }
        md
    }
}

/// Runner for the preregistered split-SoA structural delay-rewiring kill-gate suite.
pub struct DelayRewireRunner;

impl DelayRewireRunner {
    /// Execute the preregistered suite across all configured benchmarks and seeds.
    pub fn run(
        config: &DelayRewireSuiteConfig,
        shd_dir: Option<&Path>,
    ) -> Result<DelayRewireSuiteReport, String> {
        let config_hash = config.hash_string();
        let mut benchmarks = Vec::new();

        if matches!(
            config.benchmark,
            DelayBenchmarkKind::TemporalOrder | DelayBenchmarkKind::Both
        ) {
            benchmarks.push(run_temporal_order_benchmark(config, &config_hash)?);
        }

        if matches!(
            config.benchmark,
            DelayBenchmarkKind::Shd | DelayBenchmarkKind::Both
        ) {
            let dir = shd_dir
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| Path::new("data/shd/fixture").to_path_buf());
            benchmarks.push(run_shd_benchmark(config, &config_hash, &dir)?);
        }

        Ok(DelayRewireSuiteReport {
            config: config.clone(),
            config_hash,
            benchmarks,
        })
    }
}

fn run_temporal_order_benchmark(
    config: &DelayRewireSuiteConfig,
    config_hash: &str,
) -> Result<DelayBenchmarkReport, String> {
    let difficulty = TEMPORAL_DIFFICULTIES
        .get(config.temporal_difficulty_idx)
        .copied()
        .ok_or_else(|| {
            format!(
                "invalid temporal_difficulty_idx {} (expected 0..{})",
                config.temporal_difficulty_idx,
                TEMPORAL_DIFFICULTIES.len()
            )
        })?;
    let mut all_results = Vec::new();
    let mut logger = StructuredLogger::new();

    for seed in config.seeds() {
        let split = TemporalOrderSplit::generate(
            config.temporal_train,
            config.temporal_test,
            difficulty,
            seed,
        )?;
        let train = temporal_order_to_dense_examples(&split.train);
        let test = temporal_order_to_dense_examples(&split.test);

        for arm in DelayRewireArm::ALL {
            let res = run_arm_on_dense_examples(
                "temporal-order",
                arm,
                config,
                &train,
                &test,
                TEMPORAL_ORDER_N_IN,
                TEMPORAL_ORDER_T,
                TEMPORAL_ORDER_N_CLASSES,
                seed,
            );
            emit_seed_log(&mut logger, config_hash, &res);
            all_results.push(res);
        }
    }

    let summaries = summarize_arms(
        "temporal-order",
        &all_results,
        config.n_seeds,
        TEMPORAL_ORDER_CHANCE,
    );
    Ok(DelayBenchmarkReport {
        benchmark: "temporal-order".to_string(),
        n_train: config.temporal_train,
        n_test: config.temporal_test,
        n_in: TEMPORAL_ORDER_N_IN,
        timesteps: TEMPORAL_ORDER_T,
        n_classes: TEMPORAL_ORDER_N_CLASSES,
        chance: TEMPORAL_ORDER_CHANCE,
        is_fixture: false,
        seeds: all_results,
        summaries,
        structured_log: logger.render(),
    })
}

fn run_shd_benchmark(
    config: &DelayRewireSuiteConfig,
    config_hash: &str,
    shd_dir: &Path,
) -> Result<DelayBenchmarkReport, String> {
    let split = load_shd_split(shd_dir)?;
    let train: Vec<DenseTemporalExample> = split
        .train
        .iter()
        .map(|s| DenseTemporalExample {
            frames: s.frames.clone(),
            timesteps: s.t,
            n_in: s.n_in,
            label: s.label,
        })
        .collect();
    let test: Vec<DenseTemporalExample> = split
        .test
        .iter()
        .map(|s| DenseTemporalExample {
            frames: s.frames.clone(),
            timesteps: s.t,
            n_in: s.n_in,
            label: s.label,
        })
        .collect();
    let chance = 1.0 / split.n_classes.max(1) as f32;
    let mut all_results = Vec::new();
    let mut logger = StructuredLogger::new();

    for seed in config.seeds() {
        for arm in DelayRewireArm::ALL {
            let res = run_arm_on_dense_examples(
                "shd",
                arm,
                config,
                &train,
                &test,
                split.n_in,
                split.t,
                split.n_classes,
                seed,
            );
            emit_seed_log(&mut logger, config_hash, &res);
            all_results.push(res);
        }
    }

    let summaries = summarize_arms("shd", &all_results, config.n_seeds, chance);
    Ok(DelayBenchmarkReport {
        benchmark: "shd".to_string(),
        n_train: train.len(),
        n_test: test.len(),
        n_in: split.n_in,
        timesteps: split.t,
        n_classes: split.n_classes,
        chance,
        is_fixture: split.fixture,
        seeds: all_results,
        summaries,
        structured_log: logger.render(),
    })
}

fn emit_seed_log(logger: &mut StructuredLogger, config_hash: &str, res: &DelayRewireSeedResult) {
    let mut log = RunLog::new(
        config_hash,
        res.seed,
        format!("{}:{}", res.benchmark, res.arm.as_str()),
    )
    .with_activity_sparsity(res.activity_sparsity)
    .with_f5_account(
        Metrics::total_work(res.budget.work, WorkCosts::unit()),
        res.budget.n_cells as f64 * f64::from(res.activity_sparsity),
        Metrics::total_work(res.budget.work, WorkCosts::unit())
            / (res.budget.n_cells as f64 * f64::from(res.activity_sparsity)).max(1e-12),
        res.budget.work.source_spikes,
        res.budget.work.synaptic_deliveries,
    );
    log.accuracy = res.accuracy;
    log.work_per_accuracy = Some(res.budget.work_per_accuracy);
    log.note = format!(
        "nnz={}_mean_delay={:.2}_rewired={}_wall_secs={:.4}_peak_rss={}",
        res.nnz, res.mean_delay, res.total_rewired, res.budget.wall_secs, res.budget.peak_rss_bytes
    );
    logger
        .emit_results(&log)
        .expect("GC7: activity_sparsity is always populated");
}

#[allow(clippy::too_many_arguments)]
fn run_arm_on_dense_examples(
    benchmark: &str,
    arm: DelayRewireArm,
    config: &DelayRewireSuiteConfig,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    n_in: usize,
    timesteps: usize,
    n_classes: usize,
    seed: u64,
) -> DelayRewireSeedResult {
    if arm == DelayRewireArm::MatchedGradientReference {
        return run_gradient_reference_arm(
            benchmark, config, train, test, n_in, timesteps, n_classes, seed,
        );
    }

    let rss0 = peak_rss_bytes();
    let t0 = Instant::now();

    let n_readout = config.cells_per_class * n_classes;
    let n_cells = n_in + n_readout;
    let mut engine = Engine::with_cells(n_cells);

    // Coincidence-detector membrane dynamics on readout cells: short tau_m
    // and threshold above single-motif drive so only temporally aligned
    // multi-motif arrivals cross threshold.
    for r in 0..n_readout {
        let cell = engine.cell_mut((n_in + r) as CellId);
        *cell = Cell::new(2.0);
        cell.theta = 1.15;
    }

    // Build identical sparse/bipartite CSR connectivity for all 3 spiking arms
    // so CSR `nnz` is strictly matched across arms.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_cells];
    let readout_ids: Vec<u32> = (0..n_readout).map(|r| (n_in + r) as u32).collect();
    for row in adj.iter_mut().take(n_in) {
        *row = readout_ids.clone();
    }
    let conn = Csr::from_adjacency(&adj);
    let nnz = conn.nnz();

    let mut rng = Rng::new(seed ^ 0xD31A_1000_0000_0001);
    let max_d = config.max_delay.min((timesteps as Tick).max(2));
    let span = usize::try_from(max_d).expect("max_delay fits in usize");
    let init_delays: Vec<Tick> = match arm {
        DelayRewireArm::Delay1Local => vec![1; nnz],
        DelayRewireArm::StaticHeterogeneousDelays | DelayRewireArm::SoaDelayRewiring => {
            (0..nnz).map(|_| 1 + rng.gen_index(span) as Tick).collect()
        }
        DelayRewireArm::MatchedGradientReference => unreachable!(),
    };
    let init_weights: Vec<f32> = (0..nnz)
        .map(|_| config.init_weight * (0.85 + 0.30 * rng.next_f32()))
        .collect();
    engine.set_connectivity_with_delays(conn, init_weights, init_delays);

    let mut delay_stats = LocalDelayStats::new(n_cells, nnz, max_d);
    let mut rewire_cfg = DelayRewireConfig::new(config.rewire_fraction, max_d, config.init_weight);
    rewire_cfg.jitter_radius = 0;

    let mut plasticity_updates: u64 = 0;
    let mut total_rewired: usize = 0;
    let mut guided_rewired: usize = 0;

    // Training loop: identical local arrival-time coincidence plasticity across
    // all three spiking arms (`GC1`: local pre/post spike times, synaptic delay,
    // and class-targeted broadcast modulator). Only `SoaDelayRewiring` invokes
    // `rewire_pruned_delays` between epochs at strictly fixed `nnz`.
    let mut last_pre_tick = vec![None::<Tick>; n_in];
    for epoch in 0..config.epochs {
        let mut order: Vec<usize> = (0..train.len()).collect();
        for i in (1..order.len()).rev() {
            let j = rng.gen_index(i + 1);
            order.swap(i, j);
        }

        for &idx in &order {
            let ex = &train[idx];
            let target_class = ex.label as usize;
            last_pre_tick.fill(None);
            let anchor_tick =
                drive_input_spikes_tracking(&mut engine, ex, n_in, timesteps, &mut last_pre_tick);

            // Teacher-guided coincidence pulse on target class pool at local
            // motif-completion anchor tick (purely local pre-post timing).
            let target_start = n_in + target_class * config.cells_per_class;
            for offset in 0..config.cells_per_class {
                engine.force_spike((target_start + offset) as CellId, anchor_tick);
            }

            let step_end = anchor_tick + max_d + 2;
            let _ = engine.step_until(step_end);
            delay_stats.observe_spikes_for_post_range(
                &engine,
                1.0,
                target_start,
                target_start + config.cells_per_class,
            );

            // Local arrival-time plasticity on target-class afferent synapses:
            // synapses whose delayed spike `t_pre + delay` coincides with `anchor_tick`
            // potentiate; misaligned synapses depress and become candidates for
            // magnitude-based structural delay rewiring.
            for offset in 0..config.cells_per_class {
                let post = target_start + offset;
                for (pre, edge_u32) in engine.conn_rev.incoming(post) {
                    let edge = edge_u32 as usize;
                    if let Some(t_pre) = last_pre_tick[pre as usize] {
                        let arrival = t_pre.saturating_add(engine.edge_delay[edge]);
                        let dt = arrival.abs_diff(anchor_tick);
                        let delta = if dt <= 1 {
                            config.eta
                        } else if dt <= 2 {
                            0.4 * config.eta
                        } else {
                            -0.6 * config.eta
                        };
                        let next_w =
                            (engine.edge_w[edge] * (1.0 - config.lambda) + delta).clamp(0.01, 0.24);
                        engine.edge_w[edge] = next_w;
                        engine.syn.set_weight_keeping_delay(edge, next_w);
                        plasticity_updates = plasticity_updates.saturating_add(1);
                    }
                }
            }

            engine.reset_state();
            delay_stats.reset_trial_cursor();
        }

        if arm == DelayRewireArm::SoaDelayRewiring && epoch + 1 < config.epochs {
            let rep = rewire_pruned_delays(
                &mut engine,
                &delay_stats,
                &rewire_cfg,
                seed ^ ((epoch as u64 + 1).wrapping_mul(0x51A7_0001)),
            );
            assert_eq!(rep.nnz_before, nnz);
            assert_eq!(rep.nnz_after, nnz);
            total_rewired += rep.rewired;
            guided_rewired += rep.guided_by_stats;
            plasticity_updates = plasticity_updates.saturating_add(rep.rewired as u64);
        }
    }

    // Held-out evaluation (weights and delays frozen; no teacher pulses).
    let mut probe = StimulusProbe::new();
    let mut preds_u32 = Vec::with_capacity(test.len());
    let mut truths_u32 = Vec::with_capacity(test.len());
    let mut active_readout_total = 0usize;
    let mut eval_readout_slots = 0usize;

    for ex in test {
        let anchor_tick = drive_input_spikes(&mut engine, ex, n_in, timesteps);
        let eval_end = anchor_tick + max_d + 2;
        let produced = engine.step_until(eval_end);

        let mut class_scores = vec![0.0f32; n_classes];
        let mut readout_fired = vec![false; n_readout];
        for sp in produced.iter() {
            let c = sp.cell as usize;
            if c >= n_in && c < n_cells {
                let r = c - n_in;
                readout_fired[r] = true;
                class_scores[r / config.cells_per_class] += 1.0;
            }
        }
        // Tie-break with subthreshold residual membrane potential if spike counts tie.
        for r in 0..n_readout {
            let v = engine.cell((n_in + r) as CellId).v.max(0.0);
            class_scores[r / config.cells_per_class] += 0.1 * v;
        }
        probe.observe_f32(&class_scores);

        active_readout_total += readout_fired.iter().filter(|&&f| f).count();
        eval_readout_slots += n_readout;

        let pred = argmax_f32(&class_scores) as u32;
        preds_u32.push(pred);
        truths_u32.push(ex.label);

        engine.reset_state();
    }

    let wall_secs = t0.elapsed().as_secs_f64();
    let peak_rss = peak_rss_bytes().max(rss0);
    let eng_work = engine.work();
    let counters = WorkCounters {
        source_spikes: eng_work.source_spikes,
        synaptic_deliveries: eng_work.synaptic_deliveries,
        cell_updates: eng_work.cell_updates,
        plasticity_updates,
    };

    let audit = build_multiclass_audit(&preds_u32, &truths_u32, &probe);
    let activity_sparsity = if eval_readout_slots == 0 {
        0.0
    } else {
        active_readout_total as f32 / eval_readout_slots as f32
    };
    let work_per_accuracy = Metrics::work_per_accuracy(
        counters,
        WorkCosts::unit(),
        f64::from(audit.accuracy.max(1e-6)),
    );
    let mean_delay = if engine.edge_delay.is_empty() {
        0.0
    } else {
        engine.edge_delay.iter().copied().sum::<u64>() as f32 / engine.edge_delay.len() as f32
    };

    DelayRewireSeedResult {
        benchmark: benchmark.to_string(),
        arm,
        seed,
        accuracy: audit.accuracy,
        activity_sparsity,
        nnz,
        mean_delay,
        total_rewired,
        guided_rewired,
        budget: BudgetDisclosure {
            n_cells,
            n_params: nnz,
            wall_secs,
            peak_rss_bytes: peak_rss,
            work: counters,
            work_per_accuracy,
        },
        audit_is_degenerate: audit.is_degenerate(),
        audit_distinct_predictions: audit.n_distinct_predictions,
        audit_distinct_states: audit.n_distinct_states.unwrap_or(0),
        audit_n_eval: audit.n,
        audit_defects: audit.defects,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gradient_reference_arm(
    benchmark: &str,
    config: &DelayRewireSuiteConfig,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    n_in: usize,
    timesteps: usize,
    n_classes: usize,
    seed: u64,
) -> DelayRewireSeedResult {
    let rss0 = peak_rss_bytes();
    let t0 = Instant::now();

    let mut net = SharedTemporalNet::new(
        n_in,
        timesteps,
        n_classes,
        &[config.ref_hidden],
        0.9,
        1.0,
        5.0,
        seed,
    );
    let ref_epochs = config.epochs * 4;
    train_bptt(&mut net, train, ref_epochs);

    let mut probe = StimulusProbe::new();
    let mut preds_u32 = Vec::with_capacity(test.len());
    let mut truths_u32 = Vec::with_capacity(test.len());
    let mut spike_sum = 0.0f32;
    let mut total_slots = 0usize;

    for ex in test {
        let fwd = net.forward(ex);
        probe.observe_f32(&fwd.logits);
        let pred = argmax_f32(&fwd.logits) as u32;
        preds_u32.push(pred);
        truths_u32.push(ex.label);
        for &rate in &fwd.final_rates {
            spike_sum += rate;
            total_slots += 1;
        }
    }

    let wall_secs = t0.elapsed().as_secs_f64();
    let peak_rss = peak_rss_bytes().max(rss0);
    let n_params = n_in * config.ref_hidden + config.ref_hidden * n_classes;
    let total_steps = (train.len() * ref_epochs + test.len()) as u64 * timesteps as u64;
    let counters = WorkCounters {
        source_spikes: (spike_sum * timesteps as f32).round() as u64,
        synaptic_deliveries: total_steps.saturating_mul(n_params as u64),
        cell_updates: total_steps.saturating_mul((config.ref_hidden + n_classes) as u64),
        plasticity_updates: (train.len() * ref_epochs) as u64 * n_params as u64,
    };
    let audit = build_multiclass_audit(&preds_u32, &truths_u32, &probe);
    let activity_sparsity = if total_slots == 0 {
        0.0
    } else {
        (spike_sum / total_slots as f32).clamp(0.0, 1.0)
    };
    let work_per_accuracy = Metrics::work_per_accuracy(
        counters,
        WorkCosts::unit(),
        f64::from(audit.accuracy.max(1e-6)),
    );

    DelayRewireSeedResult {
        benchmark: benchmark.to_string(),
        arm: DelayRewireArm::MatchedGradientReference,
        seed,
        accuracy: audit.accuracy,
        activity_sparsity,
        nnz: n_params,
        mean_delay: 1.0,
        total_rewired: 0,
        guided_rewired: 0,
        budget: BudgetDisclosure {
            n_cells: n_in + config.ref_hidden + n_classes,
            n_params,
            wall_secs,
            peak_rss_bytes: peak_rss,
            work: counters,
            work_per_accuracy,
        },
        audit_is_degenerate: audit.is_degenerate(),
        audit_distinct_predictions: audit.n_distinct_predictions,
        audit_distinct_states: audit.n_distinct_states.unwrap_or(0),
        audit_n_eval: audit.n,
        audit_defects: audit.defects,
    }
}

/// Drive external input spikes into `engine` and return the end-of-window
/// coincidence readout tick (`timesteps + 1`).
fn drive_input_spikes(
    engine: &mut Engine,
    ex: &DenseTemporalExample,
    n_in: usize,
    timesteps: usize,
) -> Tick {
    for t in 0..timesteps {
        let row = &ex.frames[t * n_in..(t + 1) * n_in];
        let tick = (t + 1) as Tick;
        for (ch, &val) in row.iter().enumerate() {
            if val > 0.0 {
                engine.force_spike(ch as CellId, tick);
            }
        }
    }
    (timesteps as Tick) + 1
}

fn drive_input_spikes_tracking(
    engine: &mut Engine,
    ex: &DenseTemporalExample,
    n_in: usize,
    timesteps: usize,
    last_pre_tick: &mut [Option<Tick>],
) -> Tick {
    for t in 0..timesteps {
        let row = &ex.frames[t * n_in..(t + 1) * n_in];
        let tick = (t + 1) as Tick;
        for (ch, &val) in row.iter().enumerate() {
            if val > 0.0 {
                engine.force_spike(ch as CellId, tick);
                last_pre_tick[ch] = Some(tick);
            }
        }
    }
    (timesteps as Tick) + 1
}

fn argmax_f32(scores: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Build a [`ReadoutAudit`] for multi-class predictions (`preds_u32` vs `truths_u32`).
fn build_multiclass_audit(preds: &[u32], truths: &[u32], probe: &StimulusProbe) -> ReadoutAudit {
    assert_eq!(preds.len(), truths.len());
    let n = preds.len();
    let mut distinct_preds = preds.to_vec();
    distinct_preds.sort_unstable();
    distinct_preds.dedup();
    let mut distinct_truths = truths.to_vec();
    distinct_truths.sort_unstable();
    distinct_truths.dedup();

    // Represent exact correctness for ReadoutAudit while recording true multi-class
    // distinct prediction counts and majority-class rate.
    let mut pred_bools = Vec::with_capacity(n);
    let mut truth_bools = Vec::with_capacity(n);
    for (&p, &t) in preds.iter().zip(truths.iter()) {
        let is_class0_t = t == 0;
        let pred_matches = if p == t { is_class0_t } else { !is_class0_t };
        pred_bools.push(pred_matches);
        truth_bools.push(is_class0_t);
    }
    let mut audit = ReadoutAudit::new(&pred_bools, &truth_bools, Some(probe));
    audit.n_distinct_predictions = distinct_preds.len();
    if n > 0
        && distinct_preds.len() <= 1
        && !audit.defects.contains(&Degeneracy::ConstantPrediction)
    {
        audit.defects.push(Degeneracy::ConstantPrediction);
        audit.defects.sort_unstable();
        audit.defects.dedup();
    } else if distinct_preds.len() > 1 {
        audit
            .defects
            .retain(|d| *d != Degeneracy::ConstantPrediction);
    }
    if distinct_truths.len() > 1 {
        audit
            .defects
            .retain(|d| *d != Degeneracy::SingleClassEvalSet);
    }
    audit
}

fn summarize_arms(
    benchmark: &str,
    results: &[DelayRewireSeedResult],
    required_seeds: usize,
    chance: f32,
) -> Vec<DelayRewireArmSummary> {
    let mut out = Vec::new();
    for arm in DelayRewireArm::ALL {
        let arm_res: Vec<&DelayRewireSeedResult> =
            results.iter().filter(|r| r.arm == arm).collect();
        let accs: Vec<f32> = arm_res.iter().map(|r| r.accuracy).collect();
        let mean_acc = mean(&accs);
        let se_acc = std_error(&accs);
        let min_acc = accs.iter().copied().fold(f32::INFINITY, f32::min);
        let max_acc = accs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sparsities: Vec<f32> = arm_res.iter().map(|r| r.activity_sparsity).collect();
        let mean_sparsity = mean(&sparsities);
        let mean_wpa = if arm_res.is_empty() {
            0.0
        } else {
            arm_res
                .iter()
                .map(|r| r.budget.work_per_accuracy)
                .sum::<f64>()
                / arm_res.len() as f64
        };
        let mean_wall = if arm_res.is_empty() {
            0.0
        } else {
            arm_res.iter().map(|r| r.budget.wall_secs).sum::<f64>() / arm_res.len() as f64
        };
        let max_rss = arm_res
            .iter()
            .map(|r| r.budget.peak_rss_bytes)
            .max()
            .unwrap_or(0);
        let nnz = arm_res.first().map(|r| r.nnz).unwrap_or(0);
        let mean_delay = mean(&arm_res.iter().map(|r| r.mean_delay).collect::<Vec<_>>());
        let mean_rewired = mean(
            &arm_res
                .iter()
                .map(|r| r.total_rewired as f32)
                .collect::<Vec<_>>(),
        );
        let total_source_spikes = arm_res.iter().map(|r| r.budget.work.source_spikes).sum();
        let total_synaptic_deliveries = arm_res
            .iter()
            .map(|r| r.budget.work.synaptic_deliveries)
            .sum();
        let total_cell_updates = arm_res.iter().map(|r| r.budget.work.cell_updates).sum();
        let total_plasticity_updates = arm_res
            .iter()
            .map(|r| r.budget.work.plasticity_updates)
            .sum();
        let any_degenerate = arm_res.iter().any(|r| r.audit_is_degenerate);

        let verdict = if arm.is_gradient_reference() {
            Verdict::Ceiling
        } else if any_degenerate {
            Verdict::Degenerate
        } else {
            Verdict::evaluate_mean(mean_acc, chance + 0.05, arm_res.len(), required_seeds, true)
        };

        out.push(DelayRewireArmSummary {
            benchmark: benchmark.to_string(),
            arm,
            n_seeds: arm_res.len(),
            mean_accuracy: mean_acc,
            se_accuracy: se_acc,
            min_accuracy: if accs.is_empty() { 0.0 } else { min_acc },
            max_accuracy: if accs.is_empty() { 0.0 } else { max_acc },
            mean_activity_sparsity: mean_sparsity,
            mean_work_per_accuracy: mean_wpa,
            mean_wall_secs: mean_wall,
            max_peak_rss_bytes: max_rss,
            nnz,
            mean_delay,
            mean_total_rewired: mean_rewired,
            total_source_spikes,
            total_synaptic_deliveries,
            total_cell_updates,
            total_plasticity_updates,
            any_degenerate,
            verdict,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_rewire_suite_is_deterministic_and_beats_fixed_baselines_on_temporal_order() {
        let mut cfg = DelayRewireSuiteConfig::pilot();
        cfg.n_seeds = 2;
        cfg.benchmark = DelayBenchmarkKind::TemporalOrder;
        cfg.temporal_train = 40;
        cfg.temporal_test = 40;
        cfg.epochs = 3;

        let rep_a = DelayRewireRunner::run(&cfg, None).expect("run a");
        let rep_b = DelayRewireRunner::run(&cfg, None).expect("run b");

        assert_eq!(rep_a.config_hash, rep_b.config_hash);
        let bench_a = &rep_a.benchmarks[0];
        let bench_b = &rep_b.benchmarks[0];
        for (sa, sb) in bench_a.seeds.iter().zip(bench_b.seeds.iter()) {
            assert_eq!(sa.arm, sb.arm);
            assert_eq!(sa.seed, sb.seed);
            assert_eq!(sa.accuracy.to_bits(), sb.accuracy.to_bits());
            assert_eq!(
                sa.activity_sparsity.to_bits(),
                sb.activity_sparsity.to_bits()
            );
            assert_eq!(sa.nnz, sb.nnz);
            assert_eq!(sa.mean_delay.to_bits(), sb.mean_delay.to_bits());
            assert_eq!(sa.budget.work, sb.budget.work);
        }

        // Verify GC7 structured log includes activity_sparsity.
        assert!(bench_a.structured_log.contains("activity_sparsity="));
        assert!(bench_a.structured_log.contains("work_per_accuracy="));

        // Verify matched nnz across all three spiking arms.
        let soa = bench_a
            .summaries
            .iter()
            .find(|s| s.arm == DelayRewireArm::SoaDelayRewiring)
            .unwrap();
        let stat = bench_a
            .summaries
            .iter()
            .find(|s| s.arm == DelayRewireArm::StaticHeterogeneousDelays)
            .unwrap();
        let d1 = bench_a
            .summaries
            .iter()
            .find(|s| s.arm == DelayRewireArm::Delay1Local)
            .unwrap();
        assert_eq!(soa.nnz, stat.nnz);
        assert_eq!(soa.nnz, d1.nnz);
        assert!(
            soa.mean_accuracy > d1.mean_accuracy && soa.mean_accuracy > stat.mean_accuracy,
            "soa-delay-rewiring ({:.4}) should beat delay-1-local ({:.4}) and static-heterogeneous-delays ({:.4})",
            soa.mean_accuracy,
            d1.mean_accuracy,
            stat.mean_accuracy
        );
    }
}
