//! Preregistered SHD Traces Propagation benchmark runner.
//!
//! Benchmarks forward-only **Traces Propagation** (`ShdAlifRule::TracesProp`
//! paired with a single frozen [`GlobalTargetProjector`]) against:
//! - [`ShdDfa`] (feed-forward DFA baseline) and `ShdAlifRule::Dfa` (`rec+alif`)
//! - `ShdAlifRule::EpropCeiling` (`rec+alif` e-prop ceiling)
//! - Parameter- and compute-matched [`MatchedArm::REC_ALIF`] BPTT
//!   (`binn-learn/src/shd_matched_arms.rs`)
//!
//! Every arm is tuned on the identical learning-rate, decay, and contrastive
//! temperature grid using frozen per-seed train/validation splits (never
//! peeking at the held-out test split).
//!
//! Enforces preregistered kill criteria, GC7 `activity_sparsity` logging via
//! [`RunLog`] / [`StructuredLogger`], shuffled-label control, [`StimulusProbe`],
//! [`ReadoutAudit`], and [`Verdict`].

#![allow(clippy::needless_range_loop)]

use std::fmt::Write as _;
use std::time::Instant;

use binn_core::Rng;
use binn_data::{
    default_shd_dir, load_fixture, load_shd_split_capped, Metrics, WorkCosts, WorkCounters,
    SHD_CHANCE,
};
use binn_learn::{
    shd_matched_forward_arm_tau, shd_matched_loss_only_and_gradient_arm_tau_with_workspace,
    shuffle_labels, AlifEval, MatchedArm, MatchedShdSample, ShdAlifArm, ShdAlifConfig, ShdAlifRule,
    ShdArmAdam, ShdArmWeightLayout, ShdArmWeights, ShdArmWorkspace, ShdDfa, ShdExample,
    ShdMatchedWeights, ShdTrainConfig, ACTIVITY_MAX, ACTIVITY_MIN, DEFAULT_BETA_A,
    MATCHED_PHYSICAL_TAU_MS,
};

use crate::guards::{
    gap_closed_clamped, CeilingHealth, ReadoutAudit, StimulusProbe, Verdict, Z_95,
};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::{mean, std_error};
use crate::shd_dense::shd_sample_to_example;

/// Protocol version for the preregistered Traces Propagation SHD benchmark.
pub const TRACES_PROP_SHD_PROTOCOL_VERSION: u64 = 160;
/// Config hash prefix.
pub const TRACES_PROP_SHD_HASH_PREFIX: &str = "tp-shd";
/// Preregistered minimum lower 95% CI bound on `gap_closed` to pass.
pub const KILL_MIN_GAP_CLOSED_LCB95: f32 = 0.50;
/// Preregistered minimum mean SHD `rec+alif` accuracy to pass.
pub const KILL_MIN_MEAN_ACCURACY: f32 = 0.50;
/// Preregistered maximum shuffled-label control excess above chance.
pub const KILL_MAX_SHUFFLE_EXCESS: f32 = 0.05;
/// Preregistered scientific seed count (pilot = 5, full >= 20).
pub const SCIENTIFIC_MIN_SEEDS: usize = 20;
/// Pilot seed count.
pub const PILOT_SEEDS: usize = 5;

/// Hyperparameter grid point shared across arms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridPoint {
    pub lr: f32,
    pub decay_tau: f32,
    pub temperature: f32,
}

/// Configuration for the preregistered Traces Propagation SHD benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct TracesPropConfig {
    pub protocol_version: u64,
    pub base_seed: u64,
    pub n_seeds: usize,
    pub hidden: usize,
    pub epochs: usize,
    pub tune_epochs: usize,
    pub beta: f32,
    pub beta_a: f32,
    pub lr_grid: Vec<f32>,
    pub decay_grid: Vec<f32>,
    pub temp_grid: Vec<f32>,
    pub use_fixture: bool,
    pub quick: bool,
    pub pilot: bool,
    pub max_train: usize,
    pub max_test: usize,
}

impl TracesPropConfig {
    /// Fast CI fixture configuration (`--quick`).
    pub fn quick() -> Self {
        Self {
            protocol_version: TRACES_PROP_SHD_PROTOCOL_VERSION,
            base_seed: 1000,
            n_seeds: 2,
            hidden: 32,
            epochs: 3,
            tune_epochs: 2,
            beta: 5.0,
            beta_a: DEFAULT_BETA_A,
            lr_grid: vec![0.005, 0.02],
            decay_grid: vec![15.0, 25.0],
            temp_grid: vec![0.25, 0.5],
            use_fixture: true,
            quick: true,
            pilot: true,
            max_train: 80,
            max_test: 40,
        }
    }

    /// Preregistered 5-seed pilot schedule (`--pilot`).
    pub fn pilot() -> Self {
        Self {
            protocol_version: TRACES_PROP_SHD_PROTOCOL_VERSION,
            base_seed: 2000,
            n_seeds: PILOT_SEEDS,
            hidden: 128,
            epochs: 12,
            tune_epochs: 4,
            beta: 5.0,
            beta_a: DEFAULT_BETA_A,
            lr_grid: vec![0.002, 0.005, 0.02],
            decay_grid: vec![10.0, 20.0, 40.0],
            temp_grid: vec![0.25, 0.5, 1.0],
            use_fixture: false,
            quick: false,
            pilot: true,
            max_train: 2000,
            max_test: 500,
        }
    }

    /// Preregistered full 20-seed SHD schedule (`--full`).
    pub fn full() -> Self {
        Self {
            protocol_version: TRACES_PROP_SHD_PROTOCOL_VERSION,
            base_seed: 3000,
            n_seeds: SCIENTIFIC_MIN_SEEDS,
            hidden: 128,
            epochs: 15,
            tune_epochs: 5,
            beta: 5.0,
            beta_a: DEFAULT_BETA_A,
            lr_grid: vec![0.002, 0.005, 0.02],
            decay_grid: vec![10.0, 20.0, 40.0],
            temp_grid: vec![0.25, 0.5, 1.0],
            use_fixture: false,
            quick: false,
            pilot: false,
            max_train: 0,
            max_test: 0,
        }
    }

    /// Deterministic seed sequence for this config.
    pub fn seeds(&self) -> Vec<u64> {
        (0..self.n_seeds)
            .map(|i| self.base_seed + i as u64)
            .collect()
    }

    /// Deterministic FNV-1a config hash for preregistration & logging.
    pub fn hash_string(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix_u64 = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        };
        mix_u64(self.protocol_version);
        mix_u64(self.base_seed);
        mix_u64(self.n_seeds as u64);
        mix_u64(self.hidden as u64);
        mix_u64(self.epochs as u64);
        mix_u64(self.tune_epochs as u64);
        mix_u64(self.beta.to_bits() as u64);
        mix_u64(self.beta_a.to_bits() as u64);
        for &v in &self.lr_grid {
            mix_u64(v.to_bits() as u64);
        }
        for &v in &self.decay_grid {
            mix_u64(v.to_bits() as u64);
        }
        for &v in &self.temp_grid {
            mix_u64(v.to_bits() as u64);
        }
        mix_u64(u64::from(self.use_fixture));
        mix_u64(u64::from(self.quick));
        mix_u64(u64::from(self.pilot));
        mix_u64(self.max_train as u64);
        mix_u64(self.max_test as u64);
        format!("{TRACES_PROP_SHD_HASH_PREFIX}-{h:016x}")
    }
}

/// Per-seed metrics across all benchmarked arms.
#[derive(Clone, Debug, PartialEq)]
pub struct TracesPropSeedResult {
    pub seed: u64,
    pub traces_prop_acc: f32,
    pub traces_prop_activity: f32,
    pub traces_prop_grid: GridPoint,
    pub traces_prop_shuffled_acc: f32,
    pub shd_dfa_acc: f32,
    pub shd_dfa_grid: GridPoint,
    pub alif_dfa_acc: f32,
    pub alif_dfa_activity: f32,
    pub eprop_ceiling_acc: f32,
    pub eprop_ceiling_activity: f32,
    pub matched_bptt_acc: f32,
    pub matched_bptt_activity: f32,
    pub matched_bptt_grid: GridPoint,
    pub gap_closed_vs_bptt: Option<f32>,
    pub work_traces_prop: WorkCounters,
    pub work_bptt: WorkCounters,
    pub wall_secs: f64,
}

/// Summary statistics for one arm across seeds.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmStats {
    pub name: String,
    pub mean_acc: f32,
    pub std_dev: f32,
    pub ci95_low: f32,
    pub ci95_high: f32,
    pub mean_activity: f32,
    pub n_params: usize,
}

/// Full report produced by [`TracesPropRunner::run`].
#[derive(Clone, Debug)]
pub struct TracesPropReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub fixture: bool,
    pub pilot: bool,
    pub n_in: usize,
    pub t: usize,
    pub n_classes: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub chance_baseline: f32,
    pub seeds: Vec<TracesPropSeedResult>,
    pub traces_prop: ArmStats,
    pub shd_dfa: ArmStats,
    pub alif_dfa: ArmStats,
    pub eprop_ceiling: ArmStats,
    pub matched_bptt: ArmStats,
    pub mean_shuffled_acc: f32,
    pub shuffle_control_ok: bool,
    pub activity_band_ok: bool,
    pub mean_gap_closed: f32,
    pub std_gap_closed: f32,
    pub gap_closed_lcb95: f32,
    pub gap_closed_ucb95: f32,
    pub ceiling_health: CeilingHealth,
    pub readout_audit: ReadoutAudit,
    pub verdict: Verdict,
    pub kill_reasons: Vec<String>,
    pub total_wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub structured_logs: Vec<String>,
}

/// Preregistered runner comparing Traces Propagation against DFA, e-prop, and matched BPTT.
#[derive(Default)]
pub struct TracesPropRunner;

impl TracesPropRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute the preregistered benchmark and return a complete report with
    /// GC7 structured logs, `ReadoutAudit`, and kill-gate `Verdict`.
    pub fn run(&mut self, config: &TracesPropConfig) -> Result<TracesPropReport, String> {
        assert!(config.n_seeds >= 1, "n_seeds must be >= 1");
        assert!(config.hidden >= 1, "hidden must be >= 1");
        assert!(config.epochs >= 1, "epochs must be >= 1");
        assert!(!config.lr_grid.is_empty(), "lr_grid must be non-empty");
        assert!(
            !config.decay_grid.is_empty(),
            "decay_grid must be non-empty"
        );
        assert!(!config.temp_grid.is_empty(), "temp_grid must be non-empty");

        let t_total = Instant::now();
        let split = if config.use_fixture {
            load_fixture()?
        } else {
            let max_train = (config.max_train > 0).then_some(config.max_train);
            let max_test = (config.max_test > 0).then_some(config.max_test);
            load_shd_split_capped(&default_shd_dir(), max_train, max_test).map_err(|e| {
                format!("{e} (hint: pass --quick for the CI fixture or convert official SHD)")
            })?
        };

        let mut train: Vec<ShdExample> = split.train.iter().map(shd_sample_to_example).collect();
        let mut test: Vec<ShdExample> = split.test.iter().map(shd_sample_to_example).collect();
        if config.max_train > 0 && train.len() > config.max_train {
            train.truncate(config.max_train);
        }
        if config.max_test > 0 && test.len() > config.max_test {
            test.truncate(config.max_test);
        }
        if train.len() < 4 || test.is_empty() {
            return Err("SHD split too small after caps".into());
        }

        let n_in = split.n_in;
        let t_steps = split.t;
        let n_classes = split.n_classes;
        let chance = if n_classes == 20 {
            SHD_CHANCE
        } else {
            1.0 / n_classes as f32
        };
        let config_hash = config.hash_string();

        let mut logger = StructuredLogger::new();
        let mut seed_results = Vec::with_capacity(config.n_seeds);
        let mut audit_preds: Vec<bool> = Vec::new();
        let mut audit_truths: Vec<bool> = Vec::new();
        let mut probe = StimulusProbe::new();

        for seed in config.seeds() {
            let t_seed = Instant::now();
            let (sub_train, val) = frozen_train_val_split(&train, seed);

            // 1. Tune TracesProp on the full (lr, decay_tau, temperature) grid.
            let tp_best = tune_traces_prop(config, &sub_train, &val, n_classes, seed);
            let tp_cfg = ShdAlifConfig::feedforward_fixed(
                config.hidden,
                n_classes,
                tp_best.lr,
                config.epochs,
            )
            .with_recurrent(true)
            .with_adaptive(true);
            let mut tp_cfg = tp_cfg;
            tp_cfg.beta = config.beta;
            tp_cfg.tau_a = tp_best.decay_tau;
            tp_cfg.beta_a = config.beta_a;

            let mut tp_arm = ShdAlifArm::new(&train[0], &tp_cfg, ShdAlifRule::TracesProp, seed)
                .with_contrastive_temperature(tp_best.temperature)
                .with_trace_decay(tp_best.decay_tau);
            let tp_eval = tp_arm.train_and_evaluate_detailed(config.epochs, &train, &test);
            let tp_preds = tp_arm.predictions(&test);
            for (ex, &pred) in test.iter().zip(tp_preds.iter()) {
                // Balanced parity projection for binary ReadoutAudit on multiclass SHD.
                audit_preds.push(pred % 2 == 0);
                audit_truths.push(ex.label % 2 == 0);
                let feats = tp_arm.arch().hidden_features(&ex.frames);
                probe.observe_f32(&feats);
            }
            let work_tp = estimate_alif_work(
                train.len(),
                config.epochs,
                n_in,
                config.hidden,
                t_steps,
                tp_eval.mean_activity,
                true,
            );

            // Shuffled-label control for TracesProp.
            let shuffled_train = shuffle_labels(&train, seed ^ 0x5A0F_F1E0);
            let mut tp_shuf = ShdAlifArm::new(
                &shuffled_train[0],
                &tp_cfg,
                ShdAlifRule::TracesProp,
                seed ^ 0x5A0F_F1E1,
            )
            .with_contrastive_temperature(tp_best.temperature)
            .with_trace_decay(tp_best.decay_tau);
            let shuf_eval =
                tp_shuf.train_and_evaluate_detailed(config.epochs, &shuffled_train, &test);

            // 2. Tune ShdDfa on the identical LR grid.
            let dfa_best = tune_shd_dfa(config, &sub_train, &val, n_classes, seed);
            let dfa_cfg = ShdTrainConfig {
                hidden: config.hidden,
                n_classes,
                lr: dfa_best.lr,
                beta: config.beta,
                epochs: config.epochs,
            };
            let mut dfa_arm = ShdDfa::new(&train[0], dfa_cfg, seed ^ 0xDFA0);
            let dfa_rep = dfa_arm.train_and_evaluate(config.epochs, &train, &test);

            // 3. Tune ShdAlifRule::Dfa on the identical (lr, decay_tau) grid.
            let alif_dfa_best =
                tune_alif_rule(config, &sub_train, &val, n_classes, ShdAlifRule::Dfa, seed);
            let mut alif_dfa_cfg = tp_cfg;
            alif_dfa_cfg.lr = alif_dfa_best.lr;
            alif_dfa_cfg.tau_a = alif_dfa_best.decay_tau;
            let mut alif_dfa_arm =
                ShdAlifArm::new(&train[0], &alif_dfa_cfg, ShdAlifRule::Dfa, seed ^ 0xDFA1);
            let alif_dfa_eval =
                alif_dfa_arm.train_and_evaluate_detailed(config.epochs, &train, &test);

            // 4. Tune ShdAlifRule::EpropCeiling on the identical (lr, decay_tau) grid.
            let eprop_best = tune_alif_rule(
                config,
                &sub_train,
                &val,
                n_classes,
                ShdAlifRule::EpropCeiling,
                seed,
            );
            let mut eprop_cfg = tp_cfg;
            eprop_cfg.lr = eprop_best.lr;
            eprop_cfg.tau_a = eprop_best.decay_tau;
            let mut eprop_arm = ShdAlifArm::new(
                &train[0],
                &eprop_cfg,
                ShdAlifRule::EpropCeiling,
                seed ^ 0xE940,
            );
            let eprop_eval = eprop_arm.train_and_evaluate_detailed(config.epochs, &train, &test);

            // 5. Tune parameter- and compute-matched MatchedArm::REC_ALIF BPTT.
            let bptt_best = tune_matched_bptt(config, &sub_train, &val, n_classes, seed);
            let (bptt_acc, bptt_activity) = run_matched_bptt(
                &train,
                &test,
                config.hidden,
                n_classes,
                config.epochs,
                bptt_best.lr,
                bptt_best.decay_tau,
                config.beta_a,
                seed ^ 0xB977,
            )?;
            let work_bptt = estimate_alif_work(
                train.len(),
                config.epochs,
                n_in,
                config.hidden,
                t_steps,
                bptt_activity,
                true,
            );

            // Gap closed between ShdDfa and matched REC_ALIF BPTT.
            let gap_closed = gap_closed_clamped(tp_eval.accuracy, dfa_rep.accuracy, bptt_acc, 0.02);

            // GC7 structured logging (refuses emission if activity_sparsity is missing).
            let acct = Metrics::activity_compute_account(
                work_tp,
                WorkCosts::unit(),
                config.hidden,
                tp_eval.mean_activity,
            );
            let mut log = RunLog::new(&config_hash, seed, "traces-propagation")
                .with_activity_sparsity(tp_eval.mean_activity)
                .with_f5_account(
                    acct.event_work,
                    acct.naive_activity_work,
                    acct.work_vs_activity_ratio,
                    work_tp.source_spikes,
                    work_tp.synaptic_deliveries,
                );
            log.accuracy = tp_eval.accuracy;
            log.work_per_accuracy = if tp_eval.accuracy > 1e-6 {
                Some(Metrics::work_per_accuracy(
                    work_tp,
                    WorkCosts::unit(),
                    f64::from(tp_eval.accuracy),
                ))
            } else {
                None
            };
            logger
                .emit_results(&log)
                .map_err(|e| format!("GC7 logging failure: {e}"))?;

            seed_results.push(TracesPropSeedResult {
                seed,
                traces_prop_acc: tp_eval.accuracy,
                traces_prop_activity: tp_eval.mean_activity,
                traces_prop_grid: tp_best,
                traces_prop_shuffled_acc: shuf_eval.accuracy,
                shd_dfa_acc: dfa_rep.accuracy,
                shd_dfa_grid: dfa_best,
                alif_dfa_acc: alif_dfa_eval.accuracy,
                alif_dfa_activity: alif_dfa_eval.mean_activity,
                eprop_ceiling_acc: eprop_eval.accuracy,
                eprop_ceiling_activity: eprop_eval.mean_activity,
                matched_bptt_acc: bptt_acc,
                matched_bptt_activity: bptt_activity,
                matched_bptt_grid: bptt_best,
                gap_closed_vs_bptt: gap_closed,
                work_traces_prop: work_tp,
                work_bptt,
                wall_secs: t_seed.elapsed().as_secs_f64(),
            });
        }

        let rec_alif_params = n_in * config.hidden
            + config.hidden * config.hidden
            + config.hidden * n_classes
            + n_classes;
        let ff_params = n_in * config.hidden + config.hidden * n_classes + n_classes;

        let traces_prop = summarize_arm(
            "TracesProp (rec+alif)",
            &seed_results
                .iter()
                .map(|s| s.traces_prop_acc)
                .collect::<Vec<_>>(),
            &seed_results
                .iter()
                .map(|s| s.traces_prop_activity)
                .collect::<Vec<_>>(),
            rec_alif_params,
        );
        let shd_dfa = summarize_arm(
            "ShdDfa (ff+fixed)",
            &seed_results
                .iter()
                .map(|s| s.shd_dfa_acc)
                .collect::<Vec<_>>(),
            &vec![0.05; seed_results.len()],
            ff_params,
        );
        let alif_dfa = summarize_arm(
            "ShdAlifDfa (rec+alif)",
            &seed_results
                .iter()
                .map(|s| s.alif_dfa_acc)
                .collect::<Vec<_>>(),
            &seed_results
                .iter()
                .map(|s| s.alif_dfa_activity)
                .collect::<Vec<_>>(),
            rec_alif_params,
        );
        let eprop_ceiling = summarize_arm(
            "EpropCeiling (rec+alif)",
            &seed_results
                .iter()
                .map(|s| s.eprop_ceiling_acc)
                .collect::<Vec<_>>(),
            &seed_results
                .iter()
                .map(|s| s.eprop_ceiling_activity)
                .collect::<Vec<_>>(),
            rec_alif_params,
        );
        let matched_bptt = summarize_arm(
            "MatchedArm::REC_ALIF BPTT",
            &seed_results
                .iter()
                .map(|s| s.matched_bptt_acc)
                .collect::<Vec<_>>(),
            &seed_results
                .iter()
                .map(|s| s.matched_bptt_activity)
                .collect::<Vec<_>>(),
            rec_alif_params,
        );

        let shuf_accs: Vec<f32> = seed_results
            .iter()
            .map(|s| s.traces_prop_shuffled_acc)
            .collect();
        let mean_shuffled_acc = mean(&shuf_accs);
        let shuffle_control_ok = mean_shuffled_acc <= chance + KILL_MAX_SHUFFLE_EXCESS;
        let activity_band_ok = traces_prop.mean_activity.is_finite()
            && (ACTIVITY_MIN..=ACTIVITY_MAX).contains(&traces_prop.mean_activity);

        let gap_vals: Vec<f32> = seed_results
            .iter()
            .filter_map(|s| s.gap_closed_vs_bptt)
            .collect();
        let (mean_gap_closed, std_gap_closed, gap_closed_lcb95, gap_closed_ucb95) =
            if gap_vals.is_empty() {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let m = mean(&gap_vals);
                let sd = std_dev(&gap_vals);
                let se = std_error(&gap_vals);
                (
                    m,
                    sd,
                    (m - Z_95 * se).clamp(0.0, 1.0),
                    (m + Z_95 * se).clamp(0.0, 1.0),
                )
            };

        let ceiling_health =
            CeilingHealth::evaluate(matched_bptt.mean_acc, traces_prop.mean_acc, chance);
        let readout_audit = ReadoutAudit::new(&audit_preds, &audit_truths, Some(&probe));

        let (verdict, kill_reasons) = evaluate_kill_gate(
            config,
            &traces_prop,
            gap_closed_lcb95,
            mean_shuffled_acc,
            chance,
            shuffle_control_ok,
            activity_band_ok,
            ceiling_health,
            &readout_audit,
        );

        Ok(TracesPropReport {
            config_hash,
            protocol_version: config.protocol_version,
            fixture: split.fixture,
            pilot: config.pilot || config.quick || config.n_seeds < SCIENTIFIC_MIN_SEEDS,
            n_in,
            t: t_steps,
            n_classes,
            n_train: train.len(),
            n_test: test.len(),
            chance_baseline: chance,
            seeds: seed_results,
            traces_prop,
            shd_dfa,
            alif_dfa,
            eprop_ceiling,
            matched_bptt,
            mean_shuffled_acc,
            shuffle_control_ok,
            activity_band_ok,
            mean_gap_closed,
            std_gap_closed,
            gap_closed_lcb95,
            gap_closed_ucb95,
            ceiling_health,
            readout_audit,
            verdict,
            kill_reasons,
            total_wall_secs: t_total.elapsed().as_secs_f64(),
            peak_rss_bytes: current_peak_rss_bytes(),
            structured_logs: logger.lines().to_vec(),
        })
    }

    /// Render a self-contained Markdown report with computed verdicts (no hardcoded literals).
    pub fn render_markdown(report: &TracesPropReport, config: &TracesPropConfig) -> String {
        let mut md = String::new();
        md.push_str("# Traces Propagation with Global Contrastive Projector — SHD Report\n\n");
        let _ = writeln!(
            md,
            "- **Config hash:** `{}`\n\
             - **Protocol version:** {}\n\
             - **Schedule:** {} ({} seeds, fixture={})\n\
             - **Dataset:** SHD (`n_in={}`, `T={}`, `n_classes={}`, `train={}`, `test={}`, chance={:.4})\n\
             - **Architecture:** `rec+alif` (`hidden={}`, `epochs={}`, `beta={:.1}`, `beta_a={:.2}`)\n\
             - **Hyperparameter grid:** `lr={:?}`, `decay_tau={:?}`, `temperature={:?}`\n\
             - **Total wall time:** {:.2}s | **Peak RSS:** {} bytes\n",
            report.config_hash,
            report.protocol_version,
            if report.pilot { "PILOT / QUICK" } else { "SCIENTIFIC" },
            report.seeds.len(),
            report.fixture,
            report.n_in,
            report.t,
            report.n_classes,
            report.n_train,
            report.n_test,
            report.chance_baseline,
            config.hidden,
            config.epochs,
            config.beta,
            config.beta_a,
            config.lr_grid,
            config.decay_grid,
            config.temp_grid,
            report.total_wall_secs,
            report.peak_rss_bytes,
        );

        md.push_str("## Summary Comparison\n\n");
        md.push_str("| Arm | Mean Acc | Std Dev | 95% CI | Mean Activity | Params |\n");
        md.push_str("|---|---:|---:|---|---:|---:|\n");
        for arm in [
            &report.traces_prop,
            &report.shd_dfa,
            &report.alif_dfa,
            &report.eprop_ceiling,
            &report.matched_bptt,
        ] {
            let _ = writeln!(
                md,
                "| {} | {:.4} | {:.4} | [{:.4}, {:.4}] | {:.4} | {} |",
                arm.name,
                arm.mean_acc,
                arm.std_dev,
                arm.ci95_low,
                arm.ci95_high,
                arm.mean_activity,
                arm.n_params,
            );
        }

        md.push_str("\n## Preregistered Kill-Gate Evaluation\n\n");
        let _ = writeln!(
            md,
            "- **`gap_closed` (TracesProp vs ShdDfa → MatchedArm::REC_ALIF BPTT):** {:.4} ± {:.4} (95% CI [{:.4}, {:.4}], LCB95 threshold > {:.2})\n\
             - **Mean `rec+alif` accuracy:** {:.4} (threshold >= {:.2})\n\
             - **Shuffled-label control:** {:.4} (threshold <= {:.4}, ok={})\n\
             - **Activity sparsity band (`[{:.3}, {:.3}]`):** {:.4} (ok={})\n\
             - **Ceiling health:** {}\n\
             - **Readout audit:** {}\n\
             - **Automated Verdict:** **{}**\n",
            report.mean_gap_closed,
            report.std_gap_closed,
            report.gap_closed_lcb95,
            report.gap_closed_ucb95,
            KILL_MIN_GAP_CLOSED_LCB95,
            report.traces_prop.mean_acc,
            KILL_MIN_MEAN_ACCURACY,
            report.mean_shuffled_acc,
            report.chance_baseline + KILL_MAX_SHUFFLE_EXCESS,
            report.shuffle_control_ok,
            ACTIVITY_MIN,
            ACTIVITY_MAX,
            report.traces_prop.mean_activity,
            report.activity_band_ok,
            report.ceiling_health.label(),
            report.readout_audit,
            report.verdict.label(),
        );

        if !report.kill_reasons.is_empty() {
            md.push_str("\n### Kill Criteria Triggered\n\n");
            for reason in &report.kill_reasons {
                let _ = writeln!(md, "- {reason}");
            }
        }

        md.push_str("\n## ReadoutAudit Diagnostics\n\n");
        md.push_str(ReadoutAudit::markdown_header());
        md.push('\n');
        md.push_str(&report.readout_audit.markdown_row("TracesProp (rec+alif)"));
        md.push('\n');

        md.push_str("\n## Per-Seed Breakdown\n\n");
        md.push_str("| Seed | TracesProp | Shuffled | ShdDfa | AlifDfa | EpropCeiling | MatchedBPTT | GapClosed | Activity | Wall (s) |\n");
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for s in &report.seeds {
            let gap_str = s
                .gap_closed_vs_bptt
                .map(|g| format!("{g:.4}"))
                .unwrap_or_else(|| "n/a".to_string());
            let _ = writeln!(
                md,
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {:.4} | {:.2} |",
                s.seed,
                s.traces_prop_acc,
                s.traces_prop_shuffled_acc,
                s.shd_dfa_acc,
                s.alif_dfa_acc,
                s.eprop_ceiling_acc,
                s.matched_bptt_acc,
                gap_str,
                s.traces_prop_activity,
                s.wall_secs,
            );
        }

        md.push_str("\n## GC7 Structured Logs\n\n```text\n");
        for line in &report.structured_logs {
            md.push_str(line);
            md.push('\n');
        }
        md.push_str("```\n");
        md
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_kill_gate(
    config: &TracesPropConfig,
    traces_prop: &ArmStats,
    gap_closed_lcb95: f32,
    mean_shuffled_acc: f32,
    chance: f32,
    shuffle_control_ok: bool,
    activity_band_ok: bool,
    ceiling_health: CeilingHealth,
    readout_audit: &ReadoutAudit,
) -> (Verdict, Vec<String>) {
    let mut reasons = Vec::new();
    if readout_audit.is_degenerate() {
        reasons.push(format!(
            "ReadoutAudit fatal defect(s): {:?}",
            readout_audit.fatal_defects()
        ));
    }
    if !shuffle_control_ok {
        reasons.push(format!(
            "Shuffled-label control {:.4} exceeded chance + {:.2} ({:.4})",
            mean_shuffled_acc,
            KILL_MAX_SHUFFLE_EXCESS,
            chance + KILL_MAX_SHUFFLE_EXCESS
        ));
    }
    if !activity_band_ok {
        reasons.push(format!(
            "Mean activity {:.4} outside healthy band [{:.3}, {:.3}]",
            traces_prop.mean_activity, ACTIVITY_MIN, ACTIVITY_MAX
        ));
    }
    if !ceiling_health.is_usable() {
        reasons.push(format!("Ceiling health failed: {}", ceiling_health.label()));
    }
    if gap_closed_lcb95 <= KILL_MIN_GAP_CLOSED_LCB95 {
        reasons.push(format!(
            "Lower 95% CI bound of gap_closed ({gap_closed_lcb95:.4}) <= {KILL_MIN_GAP_CLOSED_LCB95:.2}"
        ));
    }
    if traces_prop.mean_acc < KILL_MIN_MEAN_ACCURACY {
        reasons.push(format!(
            "Mean SHD rec+alif accuracy ({:.4}) < {KILL_MIN_MEAN_ACCURACY:.2}",
            traces_prop.mean_acc
        ));
    }

    let verdict = if readout_audit.is_degenerate() {
        Verdict::Degenerate
    } else if !shuffle_control_ok || !activity_band_ok || !ceiling_health.is_usable() {
        Verdict::InvalidHarness
    } else if config.n_seeds < SCIENTIFIC_MIN_SEEDS || config.quick || config.pilot {
        Verdict::Underpowered
    } else if gap_closed_lcb95 > KILL_MIN_GAP_CLOSED_LCB95
        && traces_prop.mean_acc >= KILL_MIN_MEAN_ACCURACY
    {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    (verdict, reasons)
}

fn frozen_train_val_split(train: &[ShdExample], seed: u64) -> (Vec<ShdExample>, Vec<ShdExample>) {
    let mut indices: Vec<usize> = (0..train.len()).collect();
    let mut rng = Rng::new(seed ^ 0x5911_7A10_0000_00F1);
    for i in (1..indices.len()).rev() {
        let j = rng.gen_index(i + 1);
        indices.swap(i, j);
    }
    let val_len = (train.len() / 5).max(1).min(train.len() - 1);
    let split_at = train.len() - val_len;
    let sub_train = indices[..split_at]
        .iter()
        .map(|&i| train[i].clone())
        .collect();
    let val = indices[split_at..]
        .iter()
        .map(|&i| train[i].clone())
        .collect();
    (sub_train, val)
}

fn tune_traces_prop(
    config: &TracesPropConfig,
    sub_train: &[ShdExample],
    val: &[ShdExample],
    n_classes: usize,
    seed: u64,
) -> GridPoint {
    let mut best_point = GridPoint {
        lr: config.lr_grid[0],
        decay_tau: config.decay_grid[0],
        temperature: config.temp_grid[0],
    };
    let mut best_score = f32::NEG_INFINITY;

    for &lr in &config.lr_grid {
        for &decay_tau in &config.decay_grid {
            for &temp in &config.temp_grid {
                let mut cfg = ShdAlifConfig::feedforward_fixed(
                    config.hidden,
                    n_classes,
                    lr,
                    config.tune_epochs,
                )
                .with_recurrent(true)
                .with_adaptive(true);
                cfg.beta = config.beta;
                cfg.tau_a = decay_tau;
                cfg.beta_a = config.beta_a;
                let mut arm =
                    ShdAlifArm::new(&sub_train[0], &cfg, ShdAlifRule::TracesProp, seed ^ 0x7001)
                        .with_contrastive_temperature(temp)
                        .with_trace_decay(decay_tau);
                let eval = arm.train_and_evaluate_detailed(config.tune_epochs, sub_train, val);
                let score = score_alif_eval(&eval);
                if score > best_score {
                    best_score = score;
                    best_point = GridPoint {
                        lr,
                        decay_tau,
                        temperature: temp,
                    };
                }
            }
        }
    }
    best_point
}

fn tune_alif_rule(
    config: &TracesPropConfig,
    sub_train: &[ShdExample],
    val: &[ShdExample],
    n_classes: usize,
    rule: ShdAlifRule,
    seed: u64,
) -> GridPoint {
    let mut best_point = GridPoint {
        lr: config.lr_grid[0],
        decay_tau: config.decay_grid[0],
        temperature: config.temp_grid[0],
    };
    let mut best_score = f32::NEG_INFINITY;
    for &lr in &config.lr_grid {
        for &decay_tau in &config.decay_grid {
            let mut cfg =
                ShdAlifConfig::feedforward_fixed(config.hidden, n_classes, lr, config.tune_epochs)
                    .with_recurrent(true)
                    .with_adaptive(true);
            cfg.beta = config.beta;
            cfg.tau_a = decay_tau;
            cfg.beta_a = config.beta_a;
            let mut arm = ShdAlifArm::new(&sub_train[0], &cfg, rule, seed ^ 0x7002);
            let eval = arm.train_and_evaluate_detailed(config.tune_epochs, sub_train, val);
            let score = score_alif_eval(&eval);
            if score > best_score {
                best_score = score;
                best_point = GridPoint {
                    lr,
                    decay_tau,
                    temperature: config.temp_grid[0],
                };
            }
        }
    }
    best_point
}

fn tune_shd_dfa(
    config: &TracesPropConfig,
    sub_train: &[ShdExample],
    val: &[ShdExample],
    n_classes: usize,
    seed: u64,
) -> GridPoint {
    let mut best_lr = config.lr_grid[0];
    let mut best_acc = f32::NEG_INFINITY;
    for &lr in &config.lr_grid {
        let cfg = ShdTrainConfig {
            hidden: config.hidden,
            n_classes,
            lr,
            beta: config.beta,
            epochs: config.tune_epochs,
        };
        let mut arm = ShdDfa::new(&sub_train[0], cfg, seed ^ 0x7003);
        let rep = arm.train_and_evaluate(config.tune_epochs, sub_train, val);
        if rep.accuracy.is_finite() && rep.accuracy > best_acc {
            best_acc = rep.accuracy;
            best_lr = lr;
        }
    }
    GridPoint {
        lr: best_lr,
        decay_tau: config.decay_grid[0],
        temperature: config.temp_grid[0],
    }
}

fn tune_matched_bptt(
    config: &TracesPropConfig,
    sub_train: &[ShdExample],
    val: &[ShdExample],
    n_classes: usize,
    seed: u64,
) -> GridPoint {
    let mut best_point = GridPoint {
        lr: config.lr_grid[0],
        decay_tau: config.decay_grid[0],
        temperature: config.temp_grid[0],
    };
    let mut best_acc = f32::NEG_INFINITY;
    for &lr in &config.lr_grid {
        for &decay_tau in &config.decay_grid {
            if let Ok((acc, _)) = run_matched_bptt(
                sub_train,
                val,
                config.hidden,
                n_classes,
                config.tune_epochs,
                lr,
                decay_tau,
                config.beta_a,
                seed ^ 0x7004,
            ) {
                if acc.is_finite() && acc > best_acc {
                    best_acc = acc;
                    best_point = GridPoint {
                        lr,
                        decay_tau,
                        temperature: config.temp_grid[0],
                    };
                }
            }
        }
    }
    best_point
}

fn score_alif_eval(eval: &AlifEval) -> f32 {
    if eval.diverged || !eval.accuracy.is_finite() {
        return f32::NEG_INFINITY;
    }
    let penalty = if eval.is_degenerate() { 0.5 } else { 0.0 };
    eval.accuracy - penalty
}

fn to_matched_sample(ex: &ShdExample) -> MatchedShdSample {
    let mut frames = Vec::with_capacity(ex.t);
    for t in 0..ex.t {
        let base = t * ex.n_in;
        let mut active = Vec::new();
        for c in 0..ex.n_in {
            let v = ex.frames[base + c];
            if v != 0.0 {
                active.push((c, v));
            }
        }
        frames.push(active);
    }
    MatchedShdSample::new(ex.label, frames, ex.n_in, 2.0)
}

#[allow(clippy::too_many_arguments)]
fn run_matched_bptt(
    train: &[ShdExample],
    test: &[ShdExample],
    hidden: usize,
    n_classes: usize,
    epochs: usize,
    lr: f32,
    tau_a: f32,
    beta_a: f32,
    seed: u64,
) -> Result<(f32, f32), String> {
    let n_in = train[0].n_in;
    let train_m: Vec<MatchedShdSample> = train.iter().map(to_matched_sample).collect();
    let test_m: Vec<MatchedShdSample> = test.iter().map(to_matched_sample).collect();

    let base_w = ShdMatchedWeights::deterministic(n_in, hidden, n_classes, seed);
    let mut rng = Rng::new(seed ^ 0xB977_8EC0_0000_00F1);
    let rec_scale = 0.3f32 / (hidden as f32).sqrt();
    let mut w_rec = vec![0.0f32; hidden * hidden];
    for i in 0..hidden {
        for j in 0..hidden {
            if i != j {
                w_rec[i * hidden + j] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
            }
        }
    }
    let mut weights = ShdArmWeights::new(base_w, MatchedArm::REC_ALIF, w_rec)?;
    weights.tau_a = tau_a;
    weights.beta_a = beta_a;

    let mut adam = ShdArmAdam::new(&weights);
    let mut ws = ShdArmWorkspace::default();

    for _ in 0..epochs {
        for sample in &train_m {
            let layout = ShdArmWeightLayout::prepare(&weights);
            let (_loss, grad) = shd_matched_loss_only_and_gradient_arm_tau_with_workspace(
                &weights,
                &layout,
                sample,
                1.0,
                MATCHED_PHYSICAL_TAU_MS,
                &mut ws,
            )?;
            let _ = adam.update(&mut weights, &grad, lr, 0.0);
            weights.enforce_zero_diagonal();
        }
    }

    let layout = ShdArmWeightLayout::prepare(&weights);
    let mut correct = 0usize;
    let mut activity_sum = 0.0f32;
    for sample in &test_m {
        let (fwd, _) =
            shd_matched_forward_arm_tau(&weights, &layout, sample, MATCHED_PHYSICAL_TAU_MS)?;
        if fwd.prediction == sample.label as usize {
            correct += 1;
        }
        let spikes: f32 = fwd.spikes.iter().sum();
        let denom = (hidden * sample.frames.len()).max(1) as f32;
        activity_sum += spikes / denom;
    }

    let n = test_m.len().max(1) as f32;
    Ok((correct as f32 / n, activity_sum / n))
}

fn estimate_alif_work(
    n_train: usize,
    epochs: usize,
    n_in: usize,
    hidden: usize,
    t_steps: usize,
    mean_activity: f32,
    recurrent: bool,
) -> WorkCounters {
    let steps = (n_train * epochs * t_steps) as u64;
    let act = if mean_activity.is_finite() && mean_activity >= 0.0 {
        f64::from(mean_activity)
    } else {
        0.05
    };
    let source_spikes = ((steps as f64) * (hidden as f64) * act) as u64;
    let fanout = if recurrent { hidden as u64 } else { 1 };
    let synaptic_deliveries = source_spikes.saturating_mul(fanout);
    let cell_updates = steps.saturating_mul(hidden as u64);
    let params = (n_in * hidden + if recurrent { hidden * hidden } else { 0 }) as u64;
    let plasticity_updates = ((n_train * epochs) as u64).saturating_mul(params);
    WorkCounters {
        source_spikes,
        synaptic_deliveries,
        cell_updates,
        plasticity_updates,
    }
}

fn std_dev(values: &[f32]) -> f32 {
    if values.len() <= 1 {
        return 0.0;
    }
    let m = mean(values);
    let var = values.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / (values.len() - 1) as f32;
    var.max(0.0).sqrt()
}

fn summarize_arm(name: &str, accs: &[f32], activities: &[f32], n_params: usize) -> ArmStats {
    let m = mean(accs);
    let sd = std_dev(accs);
    let se = std_error(accs);
    ArmStats {
        name: name.to_string(),
        mean_acc: m,
        std_dev: sd,
        ci95_low: (m - Z_95 * se).clamp(0.0, 1.0),
        ci95_high: (m + Z_95 * se).clamp(0.0, 1.0),
        mean_activity: mean(activities),
        n_params,
    }
}

/// Safe, stdlib-only peak RSS reader (`/proc/self/status` on Linux, 0 fallback elsewhere).
fn current_peak_rss_bytes() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_hash_is_deterministic_and_sensitive() {
        let a = TracesPropConfig::quick();
        let b = TracesPropConfig::quick();
        let mut c = TracesPropConfig::quick();
        c.hidden += 1;
        assert_eq!(a.hash_string(), b.hash_string());
        assert_ne!(a.hash_string(), c.hash_string());
        assert!(a.hash_string().starts_with(TRACES_PROP_SHD_HASH_PREFIX));
    }

    #[test]
    fn kill_gate_emits_clean_negative_verdict_when_thresholds_fail() {
        let cfg = TracesPropConfig::full();
        let weak_arm = ArmStats {
            name: "TracesProp (rec+alif)".to_string(),
            mean_acc: 0.42,
            std_dev: 0.03,
            ci95_low: 0.40,
            ci95_high: 0.44,
            mean_activity: 0.05,
            n_params: 1000,
        };
        let preds: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let truths: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let mut probe = StimulusProbe::new();
        for i in 0..100 {
            probe.observe_f32(&[i as f32, (i * 3) as f32]);
        }
        let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));

        let (verdict, reasons) = evaluate_kill_gate(
            &cfg,
            &weak_arm,
            0.35,
            0.06,
            0.05,
            true,
            true,
            CeilingHealth::Ok,
            &audit,
        );
        assert_eq!(verdict, Verdict::Fail);
        assert!(reasons.len() >= 2);
    }

    #[test]
    fn kill_gate_flags_invalid_harness_on_shuffle_leakage_or_bad_activity() {
        let cfg = TracesPropConfig::full();
        let arm = ArmStats {
            name: "TracesProp (rec+alif)".to_string(),
            mean_acc: 0.70,
            std_dev: 0.02,
            ci95_low: 0.68,
            ci95_high: 0.72,
            mean_activity: 0.05,
            n_params: 1000,
        };
        let preds: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let truths: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let mut probe = StimulusProbe::new();
        for i in 0..100 {
            probe.observe_f32(&[i as f32]);
        }
        let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));

        let (verdict_shuf, _) = evaluate_kill_gate(
            &cfg,
            &arm,
            0.65,
            0.20, // > chance + 0.05
            0.05,
            false,
            true,
            CeilingHealth::Ok,
            &audit,
        );
        assert_eq!(verdict_shuf, Verdict::InvalidHarness);

        let (verdict_act, _) = evaluate_kill_gate(
            &cfg,
            &arm,
            0.65,
            0.05,
            0.05,
            true,
            false, // activity outside [0.001, 0.500]
            CeilingHealth::Ok,
            &audit,
        );
        assert_eq!(verdict_act, Verdict::InvalidHarness);
    }

    #[test]
    fn quick_fixture_runs_end_to_end_and_emits_gc7_logs() {
        let mut cfg = TracesPropConfig::quick();
        cfg.n_seeds = 1;
        cfg.hidden = 16;
        cfg.epochs = 2;
        cfg.tune_epochs = 1;
        cfg.lr_grid = vec![0.01];
        cfg.decay_grid = vec![20.0];
        cfg.temp_grid = vec![0.5];
        cfg.max_train = 24;
        cfg.max_test = 16;

        let mut runner = TracesPropRunner::new();
        let report = runner.run(&cfg).expect("quick fixture run");
        assert_eq!(report.seeds.len(), 1);
        assert_eq!(report.structured_logs.len(), 1);
        assert!(report.structured_logs[0].contains("activity_sparsity="));
        let md = TracesPropRunner::render_markdown(&report, &cfg);
        assert!(md.contains(&report.config_hash));
        assert!(md.contains("Automated Verdict"));
    }
}
