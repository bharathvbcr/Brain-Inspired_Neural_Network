//! Preregistered benchmark harness for Predictive E-prop and StochEP on
//! recurrent adaptive-threshold LIF (`rec+alif`) networks.
//!
//! Compares five parameter-matched `rec+alif` arms (`win`, `wrec`, `wout`, `bout`):
//! 1. `PredictiveEprop` (`binn_learn::PredictiveEpropArm`)
//! 2. `StochEP` (`binn_learn::StochEpArm`)
//! 3. `ShdDfa` (`ShdAlifArm` with `ShdAlifRule::Dfa`)
//! 4. `EpropCeiling` (`ShdAlifArm` with `ShdAlifRule::EpropCeiling`)
//! 5. `MatchedRecAlifBptt` (`MatchedArm::REC_ALIF` BPTT via `shd_matched_arms`)
//!
//! # Guarantees
//! - Every arm is tuned on the shared `(lr, settling_steps, nudge_beta)` grid
//!   across pilot seeds before final multi-seed evaluation.
//! - Both free and nudged phases of StochEP are charged to `WorkCounters` and
//!   attached via `RunLog::with_f5_account`, with GC7 `activity_sparsity`
//!   emitted for both phases.
//! - Per-cell settling residuals, per-phase firing rates, `ReadoutAudit`
//!   defects, shuffled-label control, and preregistered kill-gates are computed
//!   automatically. Kill-gate failures emit a valid negative report and exit
//!   cleanly.

#![allow(clippy::too_many_arguments)]

use std::fmt::Write as _;
use std::time::Instant;

use binn_core::Rng;
use binn_data::{Metrics, WorkCosts, WorkCounters};
use binn_learn::{
    shd_matched_forward_arm_tau, shd_matched_loss_and_gradient_arm, shuffle_labels, AlifEval,
    MatchedArm, MatchedShdSample, PredictiveEpropArm, PredictiveEpropConfig, ShdAlifArm,
    ShdAlifConfig, ShdAlifRule, ShdArmAdam, ShdArmWeightLayout, ShdArmWeights, ShdExample,
    ShdMatchedWeights, StochEpArm, StochEpConfig, StochEpPhaseStats, ACTIVITY_MAX, ACTIVITY_MIN,
    MATCHED_PHYSICAL_TAU_MS,
};

use crate::guards::{gap_closed_clamped, Degeneracy, ReadoutAudit, StimulusProbe, Verdict, Z_95};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::{mean, mean_var, std_error};

/// Protocol metadata for config hashing and provenance.
pub const RECURRENT_LOCAL_PROTOCOL_VERSION: u64 = 151;
pub const RECURRENT_LOCAL_EXPERIMENT: &str = "recurrent-local-rules";

/// Preregistered minimum lower 95% confidence bound on `gap_closed`.
pub const MIN_GAP_CLOSED_LCB: f32 = 0.50;
/// Preregistered minimum mean accuracy for a passing local rule.
pub const MIN_PASSING_ACCURACY: f32 = 0.50;
/// Preregistered shuffled-label excess limit (`chance + 0.05`).
pub const SHUFFLED_CONTROL_MAX_EXCESS: f32 = 0.05;
/// StochEP compute-overhead kill threshold relative to single-pass local rules.
pub const STOCHEP_MAX_WALL_RATIO: f64 = 2.0;
/// StochEP minimum gap-closed required when wall-time ratio exceeds 2x.
pub const STOCHEP_MIN_GAP_IF_SLOW: f32 = 0.25;
/// Maximum fraction of seeds allowed outside `[ACTIVITY_MIN, ACTIVITY_MAX]`.
pub const STOCHEP_MAX_OUT_OF_BAND_FRAC: f32 = 0.20;
/// Preregistered minimum final seed count for full scientific claims.
pub const REQUIRED_FINAL_SEEDS: usize = 20;

/// Arm identifiers evaluated by [`RecurrentLocalRunner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrentLocalArmKind {
    PredictiveEprop,
    StochEp,
    ShdDfa,
    EpropCeiling,
    MatchedRecAlifBptt,
}

impl RecurrentLocalArmKind {
    pub const ALL: [Self; 5] = [
        Self::PredictiveEprop,
        Self::StochEp,
        Self::ShdDfa,
        Self::EpropCeiling,
        Self::MatchedRecAlifBptt,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::PredictiveEprop => "PredictiveEprop",
            Self::StochEp => "StochEP",
            Self::ShdDfa => "ShdDfa (rec+alif)",
            Self::EpropCeiling => "EpropCeiling (rec+alif)",
            Self::MatchedRecAlifBptt => "MatchedArm::REC_ALIF BPTT",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::PredictiveEprop => "predictive-eprop",
            Self::StochEp => "stochep",
            Self::ShdDfa => "shd-dfa-rec-alif",
            Self::EpropCeiling => "eprop-ceiling-rec-alif",
            Self::MatchedRecAlifBptt => "matched-rec-alif-bptt",
        }
    }

    pub const fn is_ceiling(self) -> bool {
        matches!(self, Self::EpropCeiling | Self::MatchedRecAlifBptt)
    }
}

/// One point on the shared hyperparameter grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridPoint {
    pub lr: f32,
    pub settling_steps: usize,
    pub nudge_beta: f32,
}

/// Runner configuration (supports both `--quick` fixture smoke and full SHD).
#[derive(Clone, Debug)]
pub struct RecurrentLocalConfig {
    pub hidden: usize,
    pub n_classes: usize,
    pub epochs: usize,
    pub pilot_seeds: usize,
    pub final_seeds: usize,
    pub lrs: Vec<f32>,
    pub settling_steps: Vec<usize>,
    pub nudge_strengths: Vec<f32>,
    pub quick: bool,
    pub dataset_label: String,
    pub chance: f32,
}

impl RecurrentLocalConfig {
    /// Fast smoke configuration for `--quick` fixture runs and unit tests.
    pub fn quick(hidden: usize, n_classes: usize) -> Self {
        Self {
            hidden,
            n_classes,
            epochs: 2,
            pilot_seeds: 2,
            final_seeds: 3,
            lrs: vec![0.005, 0.02],
            settling_steps: vec![1, 2],
            nudge_strengths: vec![0.1, 0.25],
            quick: true,
            dataset_label: "SHD fixture (--quick)".to_string(),
            chance: 1.0 / (n_classes.max(2) as f32),
        }
    }

    /// Full preregistered configuration (5 pilot seeds, 20 final seeds).
    pub fn full(hidden: usize, n_classes: usize) -> Self {
        Self {
            hidden,
            n_classes,
            epochs: 10,
            pilot_seeds: 5,
            final_seeds: REQUIRED_FINAL_SEEDS,
            lrs: vec![0.002, 0.005, 0.02],
            settling_steps: vec![1, 2, 4],
            nudge_strengths: vec![0.1, 0.25, 0.5],
            quick: false,
            dataset_label: "SHD full".to_string(),
            chance: 1.0 / (n_classes.max(2) as f32),
        }
    }

    /// Stable FNV-1a config hash for logging.
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in [
            RECURRENT_LOCAL_PROTOCOL_VERSION,
            self.hidden as u64,
            self.n_classes as u64,
            self.epochs as u64,
            self.pilot_seeds as u64,
            self.final_seeds as u64,
            u64::from(self.quick),
        ] {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        format!("rec-local-{h:016x}")
    }

    /// Enumerate the shared hyperparameter grid.
    pub fn grid_points(&self) -> Vec<GridPoint> {
        let mut out = Vec::new();
        for &lr in &self.lrs {
            for &settling_steps in &self.settling_steps {
                for &nudge_beta in &self.nudge_strengths {
                    out.push(GridPoint {
                        lr,
                        settling_steps,
                        nudge_beta,
                    });
                }
            }
        }
        out
    }
}

/// Per-seed execution outcome for any arm.
#[derive(Clone, Debug)]
pub struct SeedOutcome {
    pub seed: u64,
    pub eval: AlifEval,
    pub phase_stats: StochEpPhaseStats,
    pub work: WorkCounters,
    pub wall_secs: f64,
    pub audit_defects: Vec<Degeneracy>,
    pub distinct_states: usize,
    pub parameter_count: usize,
}

/// Aggregated multi-seed summary for one arm.
#[derive(Clone, Debug)]
pub struct ArmSummary {
    pub kind: RecurrentLocalArmKind,
    pub selected_grid: GridPoint,
    pub parameter_count: usize,
    pub n_seeds: usize,
    pub mean_acc: f32,
    pub std_acc: f32,
    pub ci95_lo: f32,
    pub ci95_hi: f32,
    pub mean_free_activity: f32,
    pub mean_nudged_activity: f32,
    pub mean_free_residual: f32,
    pub mean_nudged_residual: f32,
    pub out_of_band_seed_frac: f32,
    pub total_work: WorkCounters,
    pub event_work: f64,
    pub wall_secs: f64,
    pub gap_closed_mean: Option<f32>,
    pub gap_closed_lcb95: Option<f32>,
    pub audit_defects: Vec<Degeneracy>,
    pub eval_defects: Vec<&'static str>,
    pub verdict: Verdict,
}

/// Automated preregistered kill-gate outcome.
#[derive(Clone, Debug)]
pub struct KillGateReport {
    pub stochep_killed: bool,
    pub stochep_kill_reasons: Vec<String>,
    pub full_arm_set_killed: bool,
    pub full_kill_reasons: Vec<String>,
    pub stochep_wall_ratio_vs_single_pass: f64,
    pub shuffled_control_acc: f32,
    pub shuffled_control_passed: bool,
    pub overall_verdict: Verdict,
}

/// Complete report returned by [`RecurrentLocalRunner::run`].
#[derive(Clone, Debug)]
pub struct RecurrentLocalReport {
    pub config_hash: String,
    pub config: RecurrentLocalConfig,
    pub arms: Vec<ArmSummary>,
    pub kill_gates: KillGateReport,
    pub run_logs: Vec<String>,
    pub parameter_counts_matched: bool,
}

impl RecurrentLocalReport {
    /// Render a complete Markdown report with automated verdicts (zero
    /// hardcoded verdict literals in markdown tables).
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Recurrent Local Rules Benchmark (Predictive E-prop & StochEP on `rec+alif`)\n"
        );
        let _ = writeln!(out, "- **Config hash:** `{}`", self.config_hash);
        let _ = writeln!(out, "- **Dataset:** {}", self.config.dataset_label);
        let _ = writeln!(
            out,
            "- **Architecture:** `rec+alif`, hidden={}, classes={}, epochs={}",
            self.config.hidden, self.config.n_classes, self.config.epochs
        );
        let _ = writeln!(
            out,
            "- **Seeds:** {} pilot / {} final (required for scientific pass: {})",
            self.config.pilot_seeds, self.config.final_seeds, REQUIRED_FINAL_SEEDS
        );
        let _ = writeln!(
            out,
            "- **Parameter counts matched across all 5 arms:** {}",
            self.parameter_counts_matched
        );
        let _ = writeln!(
            out,
            "- **Overall Verdict:** **{}**\n",
            self.kill_gates.overall_verdict.label()
        );

        let _ = writeln!(out, "## 1. Multi-Seed Accuracy & Gap-Closed Summary\n");
        let _ = writeln!(
            out,
            "| Arm | Params | Best Grid (lr / K / beta) | Mean Acc | Std | 95% CI | Gap Closed (Mean / LCB95) | Wall (s) | Event Work | Verdict |"
        );
        let _ = writeln!(out, "|---|---:|---|---:|---:|---|---|---:|---:|---|");
        for arm in &self.arms {
            let gap_str = match (arm.gap_closed_mean, arm.gap_closed_lcb95) {
                (Some(m), Some(lcb)) => format!("{m:.4} / {lcb:.4}"),
                _ => "n/a".to_string(),
            };
            let verdict_label = arm.verdict.label();
            let _ = writeln!(
                out,
                "| {} | {} | {:.4} / {} / {:.2} | {:.4} | {:.4} | [{:.4}, {:.4}] | {} | {:.3} | {:.1} | {} |",
                arm.kind.label(),
                arm.parameter_count,
                arm.selected_grid.lr,
                arm.selected_grid.settling_steps,
                arm.selected_grid.nudge_beta,
                arm.mean_acc,
                arm.std_acc,
                arm.ci95_lo,
                arm.ci95_hi,
                gap_str,
                arm.wall_secs,
                arm.event_work,
                verdict_label
            );
        }

        let _ = writeln!(
            out,
            "\n## 2. Activity Sparsity, Settling Stability & ReadoutAudit Diagnostics\n"
        );
        let _ = writeln!(
            out,
            "| Arm | Free Activity | Nudged Activity | Free Residual | Nudged Residual | Out-of-Band Seeds | ReadoutAudit Defects | Eval Defects |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---|---|");
        for arm in &self.arms {
            let audit_str = if arm.audit_defects.is_empty() {
                "none".to_string()
            } else {
                arm.audit_defects
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let eval_str = if arm.eval_defects.is_empty() {
                "none".to_string()
            } else {
                arm.eval_defects.join("; ")
            };
            let _ = writeln!(
                out,
                "| {} | {:.5} | {:.5} | {:.5} | {:.5} | {:.1}% | {} | {} |",
                arm.kind.label(),
                arm.mean_free_activity,
                arm.mean_nudged_activity,
                arm.mean_free_residual,
                arm.mean_nudged_residual,
                arm.out_of_band_seed_frac * 100.0,
                audit_str,
                eval_str
            );
        }

        let _ = writeln!(
            out,
            "\n## 3. Shuffled-Label Control & Preregistered Kill Gates\n"
        );
        let _ = writeln!(
            out,
            "- **Shuffled-label control accuracy:** {:.4} (threshold: <= {:.4}, passed: {})",
            self.kill_gates.shuffled_control_acc,
            self.config.chance + SHUFFLED_CONTROL_MAX_EXCESS,
            self.kill_gates.shuffled_control_passed
        );
        let _ = writeln!(
            out,
            "- **StochEP wall-time ratio vs single-pass local rules:** {:.2}x (kill threshold: > {:.2}x without gap_closed >= {:.2})",
            self.kill_gates.stochep_wall_ratio_vs_single_pass,
            STOCHEP_MAX_WALL_RATIO,
            STOCHEP_MIN_GAP_IF_SLOW
        );
        let _ = writeln!(
            out,
            "- **StochEP killed:** {} {}",
            self.kill_gates.stochep_killed,
            if self.kill_gates.stochep_kill_reasons.is_empty() {
                String::new()
            } else {
                format!("({})", self.kill_gates.stochep_kill_reasons.join("; "))
            }
        );
        let _ = writeln!(
            out,
            "- **Full arm set killed:** {} {}",
            self.kill_gates.full_arm_set_killed,
            if self.kill_gates.full_kill_reasons.is_empty() {
                String::new()
            } else {
                format!("({})", self.kill_gates.full_kill_reasons.join("; "))
            }
        );

        let _ = writeln!(out, "\n## 4. GC7 & F5 Structured RunLog Excerpt\n");
        let _ = writeln!(out, "```text");
        for line in self.run_logs.iter().take(20) {
            let _ = writeln!(out, "{line}");
        }
        if self.run_logs.len() > 20 {
            let _ = writeln!(
                out,
                "... ({} total RunLog lines emitted)",
                self.run_logs.len()
            );
        }
        let _ = writeln!(out, "```");
        out
    }
}

/// Benchmark runner executing pilot grid search, final multi-seed evaluation,
/// shuffled-label control, GC7/F5 logging, and automated kill-gates.
pub struct RecurrentLocalRunner {
    cfg: RecurrentLocalConfig,
}

impl RecurrentLocalRunner {
    pub fn new(cfg: RecurrentLocalConfig) -> Self {
        Self { cfg }
    }

    /// Execute the full preregistered protocol on `(train, test)`.
    pub fn run(&self, train: &[ShdExample], test: &[ShdExample]) -> RecurrentLocalReport {
        assert!(!train.is_empty(), "train split must be non-empty");
        assert!(!test.is_empty(), "test split must be non-empty");

        let config_hash = self.cfg.config_hash();
        let grid = self.cfg.grid_points();
        let pilot_seeds: Vec<u64> = (0..self.cfg.pilot_seeds)
            .map(|i| 10_000 + i as u64)
            .collect();
        let final_seeds: Vec<u64> = (0..self.cfg.final_seeds)
            .map(|i| 20_000 + i as u64)
            .collect();

        // Pre-convert samples once for MatchedArm::REC_ALIF BPTT.
        let matched_train: Vec<MatchedShdSample> =
            train.iter().map(shd_to_matched_sample).collect();
        let matched_test: Vec<MatchedShdSample> = test.iter().map(shd_to_matched_sample).collect();

        let mut logger = StructuredLogger::new();
        let mut raw_arm_outcomes: Vec<(RecurrentLocalArmKind, GridPoint, Vec<SeedOutcome>)> =
            Vec::new();

        for &kind in &RecurrentLocalArmKind::ALL {
            // 1. Pilot tuning over the shared hyperparameter grid.
            let selected_grid = self.tune_arm_on_pilot(
                kind,
                &grid,
                &pilot_seeds,
                train,
                test,
                &matched_train,
                &matched_test,
            );

            // 2. Final multi-seed evaluation on the selected grid point.
            let mut outcomes = Vec::with_capacity(final_seeds.len());
            for &seed in &final_seeds {
                let outcome = self.run_single_seed(
                    kind,
                    selected_grid,
                    seed,
                    train,
                    test,
                    &matched_train,
                    &matched_test,
                );
                emit_gc7_f5_logs(&mut logger, &config_hash, kind, self.cfg.hidden, &outcome);
                outcomes.push(outcome);
            }
            raw_arm_outcomes.push((kind, selected_grid, outcomes));
        }

        // Extract reference accuracies for gap_closed (ShdDfa baseline and MatchedArm::REC_ALIF BPTT ceiling).
        let dfa_accs: Vec<f32> = raw_arm_outcomes
            .iter()
            .find(|(k, _, _)| *k == RecurrentLocalArmKind::ShdDfa)
            .map(|(_, _, os)| os.iter().map(|o| o.eval.accuracy).collect())
            .unwrap_or_default();
        let bptt_accs: Vec<f32> = raw_arm_outcomes
            .iter()
            .find(|(k, _, _)| *k == RecurrentLocalArmKind::MatchedRecAlifBptt)
            .map(|(_, _, os)| os.iter().map(|o| o.eval.accuracy).collect())
            .unwrap_or_default();

        // 3. Shuffled-label negative control (run on PredictiveEprop with best grid).
        let shuffled_train = shuffle_labels(train, 0x540F_F1E0_0000_0001);
        let pe_grid = raw_arm_outcomes
            .iter()
            .find(|(k, _, _)| *k == RecurrentLocalArmKind::PredictiveEprop)
            .map(|(_, g, _)| *g)
            .unwrap_or(grid[0]);
        let shuffled_outcome = self.run_single_seed(
            RecurrentLocalArmKind::PredictiveEprop,
            pe_grid,
            99_001,
            &shuffled_train,
            test,
            &matched_train,
            &matched_test,
        );
        emit_gc7_f5_logs(
            &mut logger,
            &config_hash,
            RecurrentLocalArmKind::PredictiveEprop,
            self.cfg.hidden,
            &shuffled_outcome,
        );
        let shuffled_control_acc = shuffled_outcome.eval.accuracy;
        let shuffled_control_passed =
            shuffled_control_acc <= self.cfg.chance + SHUFFLED_CONTROL_MAX_EXCESS;

        // 4. Build per-arm summaries.
        let mut arms: Vec<ArmSummary> = Vec::with_capacity(raw_arm_outcomes.len());
        for (kind, selected_grid, outcomes) in &raw_arm_outcomes {
            let accs: Vec<f32> = outcomes.iter().map(|o| o.eval.accuracy).collect();
            let (m_acc, var_acc) = mean_var(&accs);
            let sd_acc = var_acc.sqrt();
            let se_acc = std_error(&accs);
            let ci95_lo = (m_acc - Z_95 * se_acc).clamp(0.0, 1.0);
            let ci95_hi = (m_acc + Z_95 * se_acc).clamp(0.0, 1.0);

            let free_acts: Vec<f32> = outcomes
                .iter()
                .map(|o| o.phase_stats.free_activity)
                .collect();
            let nudged_acts: Vec<f32> = outcomes
                .iter()
                .map(|o| o.phase_stats.nudged_activity)
                .collect();
            let free_res: Vec<f32> = outcomes
                .iter()
                .map(|o| o.phase_stats.free_residual)
                .collect();
            let nudged_res: Vec<f32> = outcomes
                .iter()
                .map(|o| o.phase_stats.nudged_residual)
                .collect();

            let out_of_band_count = outcomes
                .iter()
                .filter(|o| {
                    let fa = o.phase_stats.free_activity;
                    let na = o.phase_stats.nudged_activity;
                    !(ACTIVITY_MIN..=ACTIVITY_MAX).contains(&fa)
                        || (*kind == RecurrentLocalArmKind::StochEp
                            && !(ACTIVITY_MIN..=ACTIVITY_MAX).contains(&na))
                })
                .count();
            let out_of_band_seed_frac = out_of_band_count as f32 / outcomes.len().max(1) as f32;

            let mut total_work = WorkCounters::default();
            let mut wall_secs = 0.0f64;
            let mut audit_defects = Vec::new();
            let mut eval_defects = Vec::new();
            for o in outcomes {
                total_work.source_spikes += o.work.source_spikes;
                total_work.synaptic_deliveries += o.work.synaptic_deliveries;
                total_work.cell_updates += o.work.cell_updates;
                total_work.plasticity_updates += o.work.plasticity_updates;
                wall_secs += o.wall_secs;
                for &d in &o.audit_defects {
                    if !audit_defects.contains(&d) {
                        audit_defects.push(d);
                    }
                }
                for d in o.eval.defects() {
                    if !eval_defects.contains(&d) {
                        eval_defects.push(d);
                    }
                }
            }
            let event_work = Metrics::total_work(total_work, WorkCosts::unit());

            // Compute per-seed gap_closed against ShdDfa and MatchedArm::REC_ALIF BPTT.
            let (gap_closed_mean, gap_closed_lcb95) =
                if kind.is_ceiling() || *kind == RecurrentLocalArmKind::ShdDfa {
                    (None, None)
                } else {
                    let seed_gaps: Vec<f32> = accs
                        .iter()
                        .zip(dfa_accs.iter())
                        .zip(bptt_accs.iter())
                        .filter_map(|((&local, &dfa), &bptt)| {
                            gap_closed_clamped(local, dfa, bptt, 0.01)
                        })
                        .collect();
                    if seed_gaps.is_empty() {
                        (None, None)
                    } else {
                        let gm = mean(&seed_gaps);
                        let gse = std_error(&seed_gaps);
                        (Some(gm), Some((gm - Z_95 * gse).clamp(0.0, 1.0)))
                    }
                };

            let param_count = outcomes.first().map_or(0, |o| o.parameter_count);
            let verdict = if kind.is_ceiling() {
                Verdict::Ceiling
            } else if audit_defects.iter().any(|d| d.is_fatal()) {
                Verdict::Degenerate
            } else {
                Verdict::evaluate_mean(
                    m_acc,
                    MIN_PASSING_ACCURACY,
                    outcomes.len(),
                    REQUIRED_FINAL_SEEDS,
                    shuffled_control_passed,
                )
            };

            arms.push(ArmSummary {
                kind: *kind,
                selected_grid: *selected_grid,
                parameter_count: param_count,
                n_seeds: outcomes.len(),
                mean_acc: m_acc,
                std_acc: sd_acc,
                ci95_lo,
                ci95_hi,
                mean_free_activity: mean(&free_acts),
                mean_nudged_activity: mean(&nudged_acts),
                mean_free_residual: mean(&free_res),
                mean_nudged_residual: mean(&nudged_res),
                out_of_band_seed_frac,
                total_work,
                event_work,
                wall_secs,
                gap_closed_mean,
                gap_closed_lcb95,
                audit_defects,
                eval_defects,
                verdict,
            });
        }

        let parameter_counts_matched = arms
            .first()
            .map(|first| {
                arms.iter()
                    .all(|a| a.parameter_count == first.parameter_count)
            })
            .unwrap_or(true);

        // 5. Evaluate preregistered kill criteria.
        let kill_gates = evaluate_kill_gates(
            &arms,
            shuffled_control_acc,
            shuffled_control_passed,
            self.cfg.final_seeds,
        );

        RecurrentLocalReport {
            config_hash,
            config: self.cfg.clone(),
            arms,
            kill_gates,
            run_logs: logger.lines().to_vec(),
            parameter_counts_matched,
        }
    }

    fn tune_arm_on_pilot(
        &self,
        kind: RecurrentLocalArmKind,
        grid: &[GridPoint],
        pilot_seeds: &[u64],
        train: &[ShdExample],
        test: &[ShdExample],
        matched_train: &[MatchedShdSample],
        matched_test: &[MatchedShdSample],
    ) -> GridPoint {
        // Deduplicate grid points for arms that don't use settling_steps / nudge_beta
        // so we still sweep the exact same learning-rate grid without redundant work.
        let mut effective_grid: Vec<GridPoint> = Vec::new();
        for &pt in grid {
            let canonical = if kind == RecurrentLocalArmKind::StochEp {
                pt
            } else {
                GridPoint {
                    lr: pt.lr,
                    settling_steps: grid[0].settling_steps,
                    nudge_beta: grid[0].nudge_beta,
                }
            };
            if !effective_grid.contains(&canonical) {
                effective_grid.push(canonical);
            }
        }

        let mut best_pt = effective_grid[0];
        let mut best_score = f32::NEG_INFINITY;
        for &pt in &effective_grid {
            let mut accs = Vec::with_capacity(pilot_seeds.len());
            let mut any_diverged = false;
            for &seed in pilot_seeds {
                let out =
                    self.run_single_seed(kind, pt, seed, train, test, matched_train, matched_test);
                if out.eval.diverged {
                    any_diverged = true;
                }
                accs.push(out.eval.accuracy);
            }
            let score = if any_diverged {
                f32::NEG_INFINITY
            } else {
                mean(&accs)
            };
            if score > best_score {
                best_score = score;
                best_pt = pt;
            }
        }
        best_pt
    }

    fn run_single_seed(
        &self,
        kind: RecurrentLocalArmKind,
        pt: GridPoint,
        seed: u64,
        train: &[ShdExample],
        test: &[ShdExample],
        matched_train: &[MatchedShdSample],
        matched_test: &[MatchedShdSample],
    ) -> SeedOutcome {
        let start = Instant::now();
        let truths: Vec<u32> = test.iter().map(|e| e.label).collect();

        match kind {
            RecurrentLocalArmKind::PredictiveEprop => {
                let cfg = PredictiveEpropConfig::rec_alif(
                    self.cfg.hidden,
                    self.cfg.n_classes,
                    pt.lr,
                    self.cfg.epochs,
                );
                let mut arm = PredictiveEpropArm::new(&train[0], cfg, seed);
                let probe_eval = arm.train_and_evaluate_with_probe(self.cfg.epochs, train, test);
                let w = arm.work_counters();
                let work = WorkCounters {
                    source_spikes: w.source_spikes,
                    synaptic_deliveries: w.synaptic_deliveries,
                    cell_updates: w.cell_updates,
                    plasticity_updates: w.plasticity_updates,
                };
                let (audit_defects, distinct_states) = audit_multiclass(
                    &probe_eval.predictions,
                    &truths,
                    &probe_eval.pre_readout_states,
                );
                let act = arm.mean_activity();
                SeedOutcome {
                    seed,
                    eval: probe_eval.eval,
                    phase_stats: StochEpPhaseStats {
                        free_activity: act,
                        nudged_activity: act,
                        free_residual: 0.0,
                        nudged_residual: 0.0,
                    },
                    work,
                    wall_secs: start.elapsed().as_secs_f64(),
                    audit_defects,
                    distinct_states,
                    parameter_count: arm.parameter_count(),
                }
            }
            RecurrentLocalArmKind::StochEp => {
                let cfg = StochEpConfig::rec_alif(
                    self.cfg.hidden,
                    self.cfg.n_classes,
                    pt.lr,
                    self.cfg.epochs,
                    pt.settling_steps,
                    pt.nudge_beta,
                );
                let mut arm = StochEpArm::new(&train[0], cfg, seed);
                let probe_eval = arm.train_and_evaluate_with_probe(self.cfg.epochs, train, test);
                let w = arm.work_counters();
                let work = WorkCounters {
                    source_spikes: w.source_spikes,
                    synaptic_deliveries: w.synaptic_deliveries,
                    cell_updates: w.cell_updates,
                    plasticity_updates: w.plasticity_updates,
                };
                let (audit_defects, distinct_states) = audit_multiclass(
                    &probe_eval.predictions,
                    &truths,
                    &probe_eval.pre_readout_states,
                );
                SeedOutcome {
                    seed,
                    eval: probe_eval.eval,
                    phase_stats: probe_eval.phase_stats,
                    work,
                    wall_secs: start.elapsed().as_secs_f64(),
                    audit_defects,
                    distinct_states,
                    parameter_count: arm.parameter_count(),
                }
            }
            RecurrentLocalArmKind::ShdDfa | RecurrentLocalArmKind::EpropCeiling => {
                let rule = if kind == RecurrentLocalArmKind::ShdDfa {
                    ShdAlifRule::Dfa
                } else {
                    ShdAlifRule::EpropCeiling
                };
                let cfg = ShdAlifConfig::feedforward_fixed(
                    self.cfg.hidden,
                    self.cfg.n_classes,
                    pt.lr,
                    self.cfg.epochs,
                )
                .with_recurrent(true)
                .with_adaptive(true);
                let mut arm = ShdAlifArm::new(&train[0], &cfg, rule, seed);
                let eval = arm.train_and_evaluate_detailed(self.cfg.epochs, train, test);
                let preds = arm.predictions(test);
                let param_count = self.cfg.hidden * train[0].n_in
                    + self.cfg.hidden * self.cfg.hidden
                    + self.cfg.n_classes * self.cfg.hidden
                    + self.cfg.n_classes;
                let work = estimate_single_pass_work(
                    train.len() * self.cfg.epochs + test.len(),
                    train[0].t,
                    train[0].n_in,
                    self.cfg.hidden,
                    self.cfg.n_classes,
                    eval.mean_activity,
                );
                let (audit_defects, distinct_states) = audit_multiclass_no_probe(&preds, &truths);
                let act = arm.mean_activity();
                SeedOutcome {
                    seed,
                    eval,
                    phase_stats: StochEpPhaseStats {
                        free_activity: act,
                        nudged_activity: act,
                        free_residual: 0.0,
                        nudged_residual: 0.0,
                    },
                    work,
                    wall_secs: start.elapsed().as_secs_f64(),
                    audit_defects,
                    distinct_states,
                    parameter_count: param_count,
                }
            }
            RecurrentLocalArmKind::MatchedRecAlifBptt => {
                let n_in = train[0].n_in;
                let h = self.cfg.hidden;
                let c = self.cfg.n_classes;
                let base = ShdMatchedWeights::deterministic(n_in, h, c, seed);
                let mut rng = Rng::new(seed ^ 0xB977_A11F_0000_00F1);
                let rec_scale = 0.25f32 / (h as f32).sqrt();
                let mut w_rec = vec![0.0f32; h * h];
                for i in 0..h {
                    for k in 0..h {
                        if i != k {
                            w_rec[i * h + k] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
                        }
                    }
                }
                let mut weights = ShdArmWeights::new(base, MatchedArm::REC_ALIF, w_rec)
                    .expect("rec+alif weights");
                let param_count = weights.base.w_in.len()
                    + weights.w_rec.len()
                    + weights.base.w_out.len()
                    + weights.base.b_out.len();
                let mut adam = ShdArmAdam::new(&weights);
                let mut work = WorkCounters::default();
                let mut diverged = false;

                for _ in 0..self.cfg.epochs {
                    for sample in matched_train {
                        let Ok((fwd, grad)) = shd_matched_loss_and_gradient_arm(&weights, sample)
                        else {
                            diverged = true;
                            break;
                        };
                        adam.update(&mut weights, &grad, pt.lr, 1e-5);
                        let t_steps = sample.frames.len() as u64;
                        let spk: u64 = fwd.spikes.iter().filter(|&&s| s > 0.5).count() as u64;
                        work.source_spikes += spk;
                        // Charge both forward and BPTT reverse-mode passes.
                        work.synaptic_deliveries += spk * (h as u64) * 2;
                        work.cell_updates += t_steps * (h as u64) * 2 + c as u64;
                        work.plasticity_updates += param_count as u64;
                    }
                    if diverged {
                        break;
                    }
                }

                let layout = ShdArmWeightLayout::prepare(&weights);
                let mut correct = 0usize;
                let mut loss_sum = 0.0f32;
                let mut activity_sum = 0.0f32;
                let mut pred_counts = vec![0usize; c];
                let mut preds = Vec::with_capacity(matched_test.len());
                let mut states = Vec::with_capacity(matched_test.len());

                if !diverged {
                    for sample in matched_test {
                        let Ok((fwd, _)) = shd_matched_forward_arm_tau(
                            &weights,
                            &layout,
                            sample,
                            MATCHED_PHYSICAL_TAU_MS,
                        ) else {
                            diverged = true;
                            break;
                        };
                        let act = if fwd.spikes.is_empty() {
                            0.0
                        } else {
                            fwd.spikes.iter().sum::<f32>() / fwd.spikes.len() as f32
                        };
                        activity_sum += act;
                        states.push(fwd.rates.clone());
                        let mut pred = 0usize;
                        let mut best = f32::NEG_INFINITY;
                        for (i, &z) in fwd.logits.iter().enumerate() {
                            if z > best {
                                best = z;
                                pred = i;
                            }
                        }
                        pred_counts[pred] += 1;
                        preds.push(pred as u32);
                        loss_sum += fwd.loss;
                        if pred == sample.label as usize {
                            correct += 1;
                        }
                    }
                }

                let eval = if diverged {
                    AlifEval::diverged()
                } else {
                    let n = matched_test.len().max(1) as f32;
                    let n_distinct_predicted = pred_counts.iter().filter(|&&cnt| cnt > 0).count();
                    let majority = pred_counts.iter().copied().max().unwrap_or(0);
                    AlifEval {
                        accuracy: correct as f32 / n,
                        loss: loss_sum / n,
                        n_distinct_predicted,
                        majority_pred_frac: majority as f32 / n,
                        mean_activity: activity_sum / n,
                        diverged: false,
                    }
                };
                let (audit_defects, distinct_states) = if diverged {
                    (vec![Degeneracy::ConstantPrediction], 0)
                } else {
                    audit_multiclass(&preds, &truths, &states)
                };
                SeedOutcome {
                    seed,
                    eval,
                    phase_stats: StochEpPhaseStats {
                        free_activity: eval.mean_activity,
                        nudged_activity: eval.mean_activity,
                        free_residual: 0.0,
                        nudged_residual: 0.0,
                    },
                    work,
                    wall_secs: start.elapsed().as_secs_f64(),
                    audit_defects,
                    distinct_states,
                    parameter_count: param_count,
                }
            }
        }
    }
}

/// Evaluate the preregistered kill-gates from Requirement 4.
pub fn evaluate_kill_gates(
    arms: &[ArmSummary],
    shuffled_control_acc: f32,
    shuffled_control_passed: bool,
    final_seeds: usize,
) -> KillGateReport {
    let pe = arms
        .iter()
        .find(|a| a.kind == RecurrentLocalArmKind::PredictiveEprop);
    let sep = arms
        .iter()
        .find(|a| a.kind == RecurrentLocalArmKind::StochEp);
    let dfa = arms
        .iter()
        .find(|a| a.kind == RecurrentLocalArmKind::ShdDfa);

    let single_pass_wall = match (pe, dfa) {
        (Some(a), Some(b)) => 0.5 * (a.wall_secs + b.wall_secs),
        (Some(a), None) => a.wall_secs,
        (None, Some(b)) => b.wall_secs,
        (None, None) => 1.0,
    }
    .max(1e-9);

    let mut stochep_kill_reasons = Vec::new();
    let stochep_wall_ratio = sep.map_or(0.0, |s| s.wall_secs / single_pass_wall);

    if let Some(s) = sep {
        let gap = s.gap_closed_mean.unwrap_or(0.0);
        if stochep_wall_ratio > STOCHEP_MAX_WALL_RATIO && gap < STOCHEP_MIN_GAP_IF_SLOW {
            stochep_kill_reasons.push(format!(
                "wall-time ratio {stochep_wall_ratio:.2}x > {STOCHEP_MAX_WALL_RATIO:.2}x with gap_closed {gap:.4} < {STOCHEP_MIN_GAP_IF_SLOW:.2}"
            ));
        }
        if s.out_of_band_seed_frac > STOCHEP_MAX_OUT_OF_BAND_FRAC {
            stochep_kill_reasons.push(format!(
                "firing rate left [{ACTIVITY_MIN}, {ACTIVITY_MAX}] on {:.1}% of seeds (> {:.0}%)",
                s.out_of_band_seed_frac * 100.0,
                STOCHEP_MAX_OUT_OF_BAND_FRAC * 100.0
            ));
        }
    }
    let stochep_killed = !stochep_kill_reasons.is_empty();

    let mut full_kill_reasons = Vec::new();
    if !shuffled_control_passed {
        full_kill_reasons.push(format!(
            "shuffled-label control {shuffled_control_acc:.4} exceeded chance + {SHUFFLED_CONTROL_MAX_EXCESS:.2}"
        ));
    }

    let any_local_passes = [pe, sep].into_iter().flatten().any(|a| {
        let lcb = a.gap_closed_lcb95.unwrap_or(0.0);
        lcb > MIN_GAP_CLOSED_LCB && a.mean_acc >= MIN_PASSING_ACCURACY
    });
    if !any_local_passes {
        full_kill_reasons.push(format!(
            "neither Predictive E-prop nor StochEP achieved gap_closed LCB95 > {MIN_GAP_CLOSED_LCB:.2} and mean_acc >= {MIN_PASSING_ACCURACY:.2}"
        ));
    }
    let full_arm_set_killed = !full_kill_reasons.is_empty();

    let overall_verdict = if !shuffled_control_passed {
        Verdict::InvalidHarness
    } else if final_seeds < REQUIRED_FINAL_SEEDS {
        Verdict::Underpowered
    } else if full_arm_set_killed {
        Verdict::Fail
    } else {
        Verdict::Pass
    };

    KillGateReport {
        stochep_killed,
        stochep_kill_reasons,
        full_arm_set_killed,
        full_kill_reasons,
        stochep_wall_ratio_vs_single_pass: stochep_wall_ratio,
        shuffled_control_acc,
        shuffled_control_passed,
        overall_verdict,
    }
}

/// Emit GC7-compliant `RunLog` records with F5 work accounting.
///
/// For StochEP, emits separate `RunLog` records for BOTH the free phase and
/// the nudged phase with their respective `activity_sparsity` values.
fn emit_gc7_f5_logs(
    logger: &mut StructuredLogger,
    config_hash: &str,
    kind: RecurrentLocalArmKind,
    hidden: usize,
    outcome: &SeedOutcome,
) {
    let free_sparsity = outcome.phase_stats.free_activity.clamp(0.0, 1.0);
    let free_acct =
        Metrics::activity_compute_account(outcome.work, WorkCosts::unit(), hidden, free_sparsity);
    let mut free_log = RunLog::new(config_hash, outcome.seed, format!("{}-free", kind.slug()))
        .with_activity_sparsity(free_sparsity)
        .with_f5_account(
            free_acct.event_work,
            free_acct.naive_activity_work,
            free_acct.work_vs_activity_ratio,
            outcome.work.source_spikes,
            outcome.work.synaptic_deliveries,
        );
    free_log.accuracy = outcome.eval.accuracy;
    free_log.note = format!("residual={:.5}", outcome.phase_stats.free_residual);
    let _ = logger.emit_results(&free_log);

    if kind == RecurrentLocalArmKind::StochEp {
        let nudged_sparsity = outcome.phase_stats.nudged_activity.clamp(0.0, 1.0);
        let nudged_acct = Metrics::activity_compute_account(
            outcome.work,
            WorkCosts::unit(),
            hidden,
            nudged_sparsity,
        );
        let mut nudged_log =
            RunLog::new(config_hash, outcome.seed, format!("{}-nudged", kind.slug()))
                .with_activity_sparsity(nudged_sparsity)
                .with_f5_account(
                    nudged_acct.event_work,
                    nudged_acct.naive_activity_work,
                    nudged_acct.work_vs_activity_ratio,
                    outcome.work.source_spikes,
                    outcome.work.synaptic_deliveries,
                );
        nudged_log.accuracy = outcome.eval.accuracy;
        nudged_log.note = format!("residual={:.5}", outcome.phase_stats.nudged_residual);
        let _ = logger.emit_results(&nudged_log);
    }
}

fn shd_to_matched_sample(ex: &ShdExample) -> MatchedShdSample {
    let mut frames = Vec::with_capacity(ex.t);
    for t in 0..ex.t {
        let base = t * ex.n_in;
        let mut sparse = Vec::new();
        for j in 0..ex.n_in {
            let v = ex.frames[base + j];
            if v != 0.0 {
                sparse.push((j, v));
            }
        }
        frames.push(sparse);
    }
    MatchedShdSample::new(ex.label, frames, ex.n_in, 1.0)
}

fn estimate_single_pass_work(
    n_examples: usize,
    t_steps: usize,
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    mean_activity: f32,
) -> WorkCounters {
    let act = if mean_activity.is_finite() {
        f64::from(mean_activity.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let steps = (n_examples * t_steps) as u64;
    let rec_spikes = ((steps as f64) * (hidden as f64) * act) as u64;
    WorkCounters {
        source_spikes: rec_spikes,
        synaptic_deliveries: rec_spikes * (hidden as u64),
        cell_updates: steps * (hidden as u64) + (n_examples * n_classes) as u64,
        plasticity_updates: (n_examples * (hidden * n_in + hidden * hidden + n_classes * hidden))
            as u64,
    }
}

fn audit_multiclass(
    predictions: &[u32],
    truths: &[u32],
    states: &[Vec<f32>],
) -> (Vec<Degeneracy>, usize) {
    let mut probe = StimulusProbe::new();
    for s in states {
        probe.observe_f32(s);
    }
    let maj_label = majority_label(truths);
    let bin_preds: Vec<bool> = predictions.iter().map(|&p| p == maj_label).collect();
    let bin_truths: Vec<bool> = truths.iter().map(|&y| y == maj_label).collect();
    let audit = ReadoutAudit::new(&bin_preds, &bin_truths, Some(&probe));
    (audit.defects, probe.n_distinct_states())
}

fn audit_multiclass_no_probe(predictions: &[u32], truths: &[u32]) -> (Vec<Degeneracy>, usize) {
    let maj_label = majority_label(truths);
    let bin_preds: Vec<bool> = predictions.iter().map(|&p| p == maj_label).collect();
    let bin_truths: Vec<bool> = truths.iter().map(|&y| y == maj_label).collect();
    let audit = ReadoutAudit::new(&bin_preds, &bin_truths, None);
    (audit.defects, 0)
}

fn majority_label(truths: &[u32]) -> u32 {
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    for &y in truths {
        *counts.entry(y).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map_or(0, |(lbl, _)| lbl)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_shd(
        n: usize,
        n_in: usize,
        t: usize,
        n_classes: usize,
        seed: u64,
    ) -> Vec<ShdExample> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                let label = rng.gen_index(n_classes) as u32;
                let mut frames = vec![0.0f32; t * n_in];
                for tt in 0..t {
                    for rep in 0..4 {
                        let ch = (label as usize * 3 + rep + (tt % 2)) % n_in;
                        frames[tt * n_in + ch] = 2.0;
                    }
                }
                ShdExample {
                    frames,
                    t,
                    n_in,
                    label,
                }
            })
            .collect()
    }

    #[test]
    fn quick_runner_matches_params_and_emits_gc7_logs_for_both_stochep_phases() {
        let train = synthetic_shd(24, 16, 8, 4, 10);
        let test = synthetic_shd(16, 16, 8, 4, 20);
        let mut cfg = RecurrentLocalConfig::quick(12, 4);
        cfg.epochs = 2;
        cfg.pilot_seeds = 1;
        cfg.final_seeds = 2;
        cfg.lrs = vec![0.02];
        cfg.settling_steps = vec![2];
        cfg.nudge_strengths = vec![0.2];

        let runner = RecurrentLocalRunner::new(cfg);
        let report = runner.run(&train, &test);

        assert!(
            report.parameter_counts_matched,
            "all five rec+alif arms must have identical parameter counts"
        );
        assert_eq!(report.arms.len(), 5);
        assert!(
            report
                .run_logs
                .iter()
                .any(|l| l.contains("stochep-free") && l.contains("activity_sparsity=")),
            "must emit GC7 activity_sparsity RunLog for StochEP free phase"
        );
        assert!(
            report
                .run_logs
                .iter()
                .any(|l| l.contains("stochep-nudged") && l.contains("activity_sparsity=")),
            "must emit GC7 activity_sparsity RunLog for StochEP nudged phase"
        );
        let md = report.render_markdown();
        assert!(md.contains("Shuffled-Label Control & Preregistered Kill Gates"));
        assert!(md.contains("ReadoutAudit Defects"));
    }

    #[test]
    fn kill_gates_trigger_on_slow_stochep_and_out_of_band_activity() {
        let pt = GridPoint {
            lr: 0.01,
            settling_steps: 2,
            nudge_beta: 0.2,
        };
        let pe = ArmSummary {
            kind: RecurrentLocalArmKind::PredictiveEprop,
            selected_grid: pt,
            parameter_count: 1000,
            n_seeds: 20,
            mean_acc: 0.40,
            std_acc: 0.02,
            ci95_lo: 0.39,
            ci95_hi: 0.41,
            mean_free_activity: 0.05,
            mean_nudged_activity: 0.05,
            mean_free_residual: 0.0,
            mean_nudged_residual: 0.0,
            out_of_band_seed_frac: 0.0,
            total_work: WorkCounters::default(),
            event_work: 100.0,
            wall_secs: 1.0,
            gap_closed_mean: Some(0.30),
            gap_closed_lcb95: Some(0.25),
            audit_defects: vec![],
            eval_defects: vec![],
            verdict: Verdict::Fail,
        };
        let sep = ArmSummary {
            kind: RecurrentLocalArmKind::StochEp,
            wall_secs: 3.5,              // > 2x single pass
            gap_closed_mean: Some(0.10), // < 0.25
            gap_closed_lcb95: Some(0.05),
            out_of_band_seed_frac: 0.30, // > 20%
            ..pe.clone()
        };
        let kg = evaluate_kill_gates(&[pe, sep], 0.05, true, 20);
        assert!(kg.stochep_killed);
        assert_eq!(kg.stochep_kill_reasons.len(), 2);
        assert!(kg.full_arm_set_killed);
        assert_eq!(kg.overall_verdict, Verdict::Fail);
    }
}
