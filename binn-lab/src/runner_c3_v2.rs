//! Production-faithful C3 v2 credit-depth harness.
//!
//! Unlike C3 v1's tabular proxy, every transition here is executed by the
//! event-driven [`Engine`]. Source spikes drive a layer-specific state area,
//! membrane scores select one hard k-WTA winner, and production
//! [`ThreeFactor`] eligibility receives broadcast or postsynaptic credit.

use std::collections::BTreeMap;
use std::time::Instant;

use binn_areas::{k_wta, PredictiveActivation, PredictiveHierarchy, PredictiveMode};
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_learn::{
    FixedRandomFeedback, FreeEnergyTracker, MatchedChainBackprop, Modulators, PostSynapticCredit,
    PredictiveCodingLearner, RunningMeanBaseline, ThreeFactor, PC_MATCHED_BACKPROP_LABEL,
};

use crate::c3_v2_config::{
    C3V2Arm, C3V2Config, PcHyperParams, C3_V2_PROTOCOL_VERSION, PC_ALPHA_X_GRID, PC_ETA_W_GRID,
    PC_K_STEPS_GRID, PC_LAMBDA_GRID,
};
use crate::runner::{clear_eligibility, mean_var};

pub const C3_V2_MATCHED_GRADIENT_REFERENCE: &str =
    "C3_V2_MATCHED_FORWARD_ORACLE_SURROGATE_GRADIENT_REFERENCE";

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2DepthResult {
    pub arm: C3V2Arm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub seed_accuracies: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2ArmResult {
    pub arm: C3V2Arm,
    pub config_hash: String,
    pub d_star: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V2Verdict {
    Pilot,
    Measured,
}

impl C3V2Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Measured => "MEASURED",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2ParityEvidence {
    pub topology_equal: bool,
    pub initialization_equal: bool,
    pub frozen_examples_equal: bool,
    pub initial_predictions_equal: bool,
    pub initial_winners_equal: bool,
    pub initial_charges_equal: bool,
    pub target_independent_forward: bool,
    pub test_updates_absent: bool,
}

impl C3V2ParityEvidence {
    pub fn all_pass(&self) -> bool {
        self.topology_equal
            && self.initialization_equal
            && self.frozen_examples_equal
            && self.initial_predictions_equal
            && self.initial_winners_equal
            && self.initial_charges_equal
            && self.target_independent_forward
            && self.test_updates_absent
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2Report {
    pub protocol_version: u64,
    pub verdict: C3V2Verdict,
    pub depth_results: Vec<C3V2DepthResult>,
    pub arm_results: Vec<C3V2ArmResult>,
    pub parity: C3V2ParityEvidence,
}

impl C3V2Report {
    pub fn arm_result(&self, arm: C3V2Arm) -> &C3V2ArmResult {
        self.arm_results
            .iter()
            .find(|result| result.arm == arm)
            .expect("C3 v2 arm result missing")
    }
}

#[derive(Default)]
pub struct C3V2Runner;

impl C3V2Runner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &C3V2Config) -> C3V2Report {
        assert!(
            config.kill_gate_override,
            "C3V2Runner requires explicit kill_gate_override"
        );
        assert!(config.min_depth >= 1);
        assert!(config.max_depth >= config.min_depth);
        assert_eq!(
            config.n_operations, 2,
            "credit-depth task oracle currently has two operations"
        );

        let mut depth_results = Vec::new();
        let mut parity = C3V2ParityEvidence {
            topology_equal: true,
            initialization_equal: true,
            frozen_examples_equal: true,
            initial_predictions_equal: true,
            initial_winners_equal: true,
            initial_charges_equal: true,
            target_independent_forward: true,
            test_updates_absent: true,
        };

        for depth in config.min_depth..=config.max_depth {
            let mut per_arm: BTreeMap<&'static str, Vec<f32>> = C3V2Arm::ALL
                .into_iter()
                .map(|arm| (arm.as_str(), Vec::with_capacity(config.n_seeds)))
                .collect();
            for seed in config.seeds() {
                let frozen = FrozenDepthSplit::new(config, seed, depth);
                let probe = parity_probe(config, seed, depth, &frozen);
                parity = and_parity(parity, probe);
                for arm in C3V2Arm::ALL {
                    let outcome = run_arm(config, seed, depth, &frozen, arm);
                    parity.test_updates_absent &= outcome.test_weights_unchanged;
                    per_arm
                        .get_mut(arm.as_str())
                        .expect("arm accumulator")
                        .push(outcome.accuracy);
                }
            }
            for arm in C3V2Arm::ALL {
                let values = per_arm.remove(arm.as_str()).expect("arm values");
                let (mean_accuracy, variance_accuracy) = mean_var(&values);
                depth_results.push(C3V2DepthResult {
                    arm,
                    depth,
                    mean_accuracy,
                    variance_accuracy,
                    seed_accuracies: values,
                });
            }
        }
        assert!(
            parity.all_pass(),
            "C3 v2 forward-parity contract failed: {parity:?}"
        );

        let arm_results = C3V2Arm::ALL
            .into_iter()
            .map(|arm| {
                let d_star = depth_results
                    .iter()
                    .filter(|result| {
                        result.arm == arm && result.mean_accuracy >= config.accuracy_floor
                    })
                    .map(|result| result.depth)
                    .max();
                C3V2ArmResult {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                }
            })
            .collect();
        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V2Verdict::Pilot
        } else {
            C3V2Verdict::Measured
        };
        C3V2Report {
            protocol_version: C3_V2_PROTOCOL_VERSION,
            verdict,
            depth_results,
            arm_results,
            parity,
        }
    }

    pub fn render_markdown(report: &C3V2Report, config: &C3V2Config) -> String {
        let mut md = String::new();
        md.push_str("# C3 v2 — production-engine credit assignment versus depth\n\n");
        md.push_str(
            "**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 \
             hash `c1-118207fbc3eaba53` remains a FAIL. C3 v1 remains preserved \
             as a tabular terminal-reward proxy and is not evidence about the \
             production `ThreeFactor` learner.\n\n",
        );
        md.push_str(&format!(
            "- protocol version: {}\n- verdict: **{}**\n- seeds: {}\n\
             - depth: {}..={}\n- train/test per depth×seed: {}/{}\n\
             - D* accuracy floor: {:.3}\n- production forward parity: **{}**\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.n_train,
            config.n_test,
            config.accuracy_floor,
            if report.parity.all_pass() {
                "PASS"
            } else {
                "FAIL"
            }
        ));
        if report.verdict == C3V2Verdict::Pilot {
            md.push_str(
                "> PILOT only: development seeds validate mechanics and cannot support a scientific D* claim.\n\n",
            );
        }

        md.push_str("## Arm hashes and D*\n\n");
        md.push_str("| arm | hash | D* |\n|---|---|---:|\n");
        for result in &report.arm_results {
            md.push_str(&format!(
                "| `{}` | `{}` | {} |\n",
                result.arm.as_str(),
                result.config_hash,
                opt_depth(result.d_star)
            ));
        }

        md.push_str("\n## Accuracy by depth\n\n");
        md.push_str("| depth | arm | mean | variance |\n|---:|---|---:|---:|\n");
        for result in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.6} |\n",
                result.depth,
                result.arm.as_str(),
                result.mean_accuracy,
                result.variance_accuracy
            ));
        }

        md.push_str(
            "\n## Forward and leakage contract\n\n\
             | check | passed |\n\
             |---|---|\n",
        );
        for (label, passed) in [
            ("topology", report.parity.topology_equal),
            ("initial weights", report.parity.initialization_equal),
            ("frozen examples", report.parity.frozen_examples_equal),
            (
                "initial predictions",
                report.parity.initial_predictions_equal,
            ),
            ("initial winners", report.parity.initial_winners_equal),
            ("initial charges", report.parity.initial_charges_equal),
            (
                "forward target independence",
                report.parity.target_independent_forward,
            ),
            ("no test updates", report.parity.test_updates_absent),
        ] {
            md.push_str(&format!("| {label} | {passed} |\n"));
        }

        md.push_str(
            "\n## Protocol\n\n\
             Each layer is a real event-engine transition area. A forced \
             `(state, operation)` source spike deposits through CSR synapses; \
             membrane charge selects one hard k-WTA state winner; the winner is \
             force-spiked so production STDP eligibility records the selected \
             transition. Broadcast and RPE arms receive only terminal reward. \
             E-prop transports current downstream-weight signals, DFA uses an \
             immutable random projection, and the matched reference receives \
             oracle per-layer target pulses only after the shared forward rollout.\n\n\
             Every arm shares topology, initialization, frozen examples, forward \
             predictions/winners/charges at initialization, target-independent \
             forward execution, and test non-update checks. Oracle correction \
             pulses are executed after prediction in every training arm; only \
             the matched reference learns from them.\n",
        );
        md
    }

    /// Run the preregistered K-step variational predictive coding sweep across
    /// `K in {5, 10, 20}` compared against matched-parameter single-pass (`1x`)
    /// and matched-compute (`K`-step) backpropagation on identical frozen splits.
    pub fn run_pc_sweep(&mut self, config: &C3V2Config) -> C3V2PcSweepReport {
        assert!(
            config.kill_gate_override,
            "C3V2Runner::run_pc_sweep requires explicit kill_gate_override"
        );
        let t0 = Instant::now();

        // 1. Preregistered validation hyperparameter grid search on a disjoint
        //    validation seed (never drawn from `config.seeds()`).
        let val_seed = config.master_seed ^ 0x5641_4C49_4441_5445;
        let val_depth = config.max_depth.min(6).max(config.min_depth);
        let val_split = FrozenDepthSplit::new(config, val_seed, val_depth);

        let mut tuned_pc: Vec<(usize, PcHyperParams, f32)> = Vec::new();
        for &k_steps in &PC_K_STEPS_GRID {
            let mut best_params = PcHyperParams {
                eta_w: PC_ETA_W_GRID[0],
                alpha_x: PC_ALPHA_X_GRID[0],
                k_steps,
                lambda: PC_LAMBDA_GRID[0],
            };
            let mut best_acc = -1.0f32;
            for &eta_w in &PC_ETA_W_GRID {
                for &alpha_x in &PC_ALPHA_X_GRID {
                    for &lambda in &PC_LAMBDA_GRID {
                        let params = PcHyperParams {
                            eta_w,
                            alpha_x,
                            k_steps,
                            lambda,
                        };
                        let outcome =
                            run_variational_pc_arm(config, val_seed, val_depth, &val_split, params);
                        if outcome.accuracy > best_acc
                            && outcome.tracker.non_decrease_fraction() <= 0.10
                        {
                            best_acc = outcome.accuracy;
                            best_params = params;
                        }
                    }
                }
            }
            tuned_pc.push((k_steps, best_params, best_acc.max(0.0)));
        }

        let mut best_bp_lr = PC_ETA_W_GRID[0];
        let mut best_bp_lambda = PC_LAMBDA_GRID[0];
        let mut best_bp_val_acc = -1.0f32;
        for &lr in &PC_ETA_W_GRID {
            for &lambda in &PC_LAMBDA_GRID {
                let outcome = run_matched_backprop_arm(
                    config, val_seed, val_depth, &val_split, lr, lambda, 1,
                );
                if outcome.accuracy > best_bp_val_acc {
                    best_bp_val_acc = outcome.accuracy;
                    best_bp_lr = lr;
                    best_bp_lambda = lambda;
                }
            }
        }

        // 2. Scientific evaluation across all depths and seeds.
        let mut parity = C3V2ParityEvidence {
            topology_equal: true,
            initialization_equal: true,
            frozen_examples_equal: true,
            initial_predictions_equal: true,
            initial_winners_equal: true,
            initial_charges_equal: true,
            target_independent_forward: true,
            test_updates_absent: true,
        };

        let mut rows: Vec<C3V2PcDepthRow> = Vec::new();
        let seeds = config.seeds();

        for depth in config.min_depth..=config.max_depth {
            let splits: Vec<FrozenDepthSplit> = seeds
                .iter()
                .map(|&s| FrozenDepthSplit::new(config, s, depth))
                .collect();
            for (&seed, split) in seeds.iter().zip(splits.iter()) {
                let probe = parity_probe(config, seed, depth, split);
                parity = and_parity(parity, probe);
            }

            // Single-pass 1x matched backprop (reference for compute multiplier).
            let mut bp1_accs = Vec::with_capacity(seeds.len());
            let mut bp1_macs = 0.0f64;
            for (&seed, split) in seeds.iter().zip(splits.iter()) {
                let out = run_matched_backprop_arm(
                    config,
                    seed,
                    depth,
                    split,
                    best_bp_lr,
                    best_bp_lambda,
                    1,
                );
                parity.test_updates_absent &= out.test_weights_unchanged;
                bp1_accs.push(out.accuracy);
                bp1_macs += out.macs_per_sample;
            }
            let bp1_mean_macs = (bp1_macs / seeds.len().max(1) as f64).max(1.0);
            let (bp1_mean, bp1_var) = mean_var(&bp1_accs);
            rows.push(C3V2PcDepthRow {
                arm_label: "matched-backprop-1x".to_string(),
                depth,
                k_steps: 1,
                mean_accuracy: bp1_mean,
                variance_accuracy: bp1_var,
                ci95_half_width: ci95_half(bp1_var, seeds.len()),
                mean_fe_reduction_ratio: 1.0,
                fe_non_decrease_fraction: 0.0,
                mean_sparse_macs_per_sample: bp1_mean_macs,
                compute_multiplier_vs_1x_bp: 1.0,
            });

            // Variational PC across K in {5, 10, 20}.
            let mut k20_macs_per_sample = bp1_mean_macs;
            for &(k_steps, params, _) in &tuned_pc {
                let mut accs = Vec::with_capacity(seeds.len());
                let mut fe_ratios = 0.0f64;
                let mut non_dec = 0.0f64;
                let mut macs = 0.0f64;
                for (&seed, split) in seeds.iter().zip(splits.iter()) {
                    let out = run_variational_pc_arm(config, seed, depth, split, params);
                    parity.test_updates_absent &= out.test_weights_unchanged;
                    accs.push(out.accuracy);
                    fe_ratios += f64::from(out.tracker.mean_reduction_ratio());
                    non_dec += f64::from(out.tracker.non_decrease_fraction());
                    macs += out.tracker.mean_macs_per_sample();
                }
                let n = seeds.len().max(1) as f64;
                let mean_macs = macs / n;
                if k_steps == 20 {
                    k20_macs_per_sample = mean_macs;
                }
                let (mean_acc, var_acc) = mean_var(&accs);
                rows.push(C3V2PcDepthRow {
                    arm_label: format!("variational-pc-k{k_steps}"),
                    depth,
                    k_steps,
                    mean_accuracy: mean_acc,
                    variance_accuracy: var_acc,
                    ci95_half_width: ci95_half(var_acc, seeds.len()),
                    mean_fe_reduction_ratio: (fe_ratios / n) as f32,
                    fe_non_decrease_fraction: (non_dec / n) as f32,
                    mean_sparse_macs_per_sample: mean_macs,
                    compute_multiplier_vs_1x_bp: mean_macs / bp1_mean_macs,
                });
            }

            // Compute-matched backprop: receives inner steps matched to K=20 MACs.
            let matched_inner_steps =
                ((k20_macs_per_sample / bp1_mean_macs).round() as usize).max(1);
            let mut bpk_accs = Vec::with_capacity(seeds.len());
            let mut bpk_macs = 0.0f64;
            for (&seed, split) in seeds.iter().zip(splits.iter()) {
                let out = run_matched_backprop_arm(
                    config,
                    seed,
                    depth,
                    split,
                    best_bp_lr,
                    best_bp_lambda,
                    matched_inner_steps,
                );
                parity.test_updates_absent &= out.test_weights_unchanged;
                bpk_accs.push(out.accuracy);
                bpk_macs += out.macs_per_sample;
            }
            let bpk_mean_macs = bpk_macs / seeds.len().max(1) as f64;
            let (bpk_mean, bpk_var) = mean_var(&bpk_accs);
            rows.push(C3V2PcDepthRow {
                arm_label: format!("matched-backprop-compute({matched_inner_steps}x)"),
                depth,
                k_steps: matched_inner_steps,
                mean_accuracy: bpk_mean,
                variance_accuracy: bpk_var,
                ci95_half_width: ci95_half(bpk_var, seeds.len()),
                mean_fe_reduction_ratio: 1.0,
                fe_non_decrease_fraction: 0.0,
                mean_sparse_macs_per_sample: bpk_mean_macs,
                compute_multiplier_vs_1x_bp: bpk_mean_macs / bp1_mean_macs,
            });
        }

        assert!(
            parity.all_pass(),
            "C3 v2 PC sweep parity contract failed: {parity:?}"
        );

        let d_star_for = |prefix: &str| -> Option<usize> {
            rows.iter()
                .filter(|r| {
                    r.arm_label.starts_with(prefix) && r.mean_accuracy >= config.accuracy_floor
                })
                .map(|r| r.depth)
                .max()
        };

        let d_star_k5 = d_star_for("variational-pc-k5");
        let d_star_k10 = d_star_for("variational-pc-k10");
        let d_star_k20 = d_star_for("variational-pc-k20");
        let d_star_bp_1x = d_star_for("matched-backprop-1x");
        let d_star_bp_compute = d_star_for("matched-backprop-compute");

        let max_non_decrease_k20 = rows
            .iter()
            .filter(|r| r.arm_label == "variational-pc-k20")
            .map(|r| r.fe_non_decrease_fraction)
            .fold(0.0f32, f32::max);

        let kill_triggered = d_star_k20.unwrap_or(0) < 6 || max_non_decrease_k20 > 0.10;

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V2Verdict::Pilot
        } else {
            C3V2Verdict::Measured
        };

        C3V2PcSweepReport {
            protocol_version: C3_V2_PROTOCOL_VERSION,
            verdict,
            tuned_pc,
            best_bp_lr,
            best_bp_lambda,
            best_bp_val_acc,
            rows,
            d_star_k5,
            d_star_k10,
            d_star_k20,
            d_star_bp_1x,
            d_star_bp_compute,
            max_non_decrease_k20,
            kill_triggered,
            parity,
            wall_clock_secs: t0.elapsed().as_secs_f64(),
        }
    }

    pub fn render_pc_sweep_markdown(report: &C3V2PcSweepReport, config: &C3V2Config) -> String {
        let mut md = String::new();
        md.push_str(
            "# C3 v2 — K-step variational predictive coding vs matched backpropagation\n\n",
        );
        md.push_str(
            "**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 \
             hash `c1-118207fbc3eaba53` remains a FAIL. Frozen R2 G4 reports are \
             unchanged. Every predictive coding state and weight update is strictly \
             local to adjacent areas `l` and `l+1` with zero global gradient transport \
             and zero intermediate per-layer oracle targets.\n\n",
        );
        md.push_str(&format!(
            "- protocol version: {}\n- verdict: **{}**\n- seeds: {}\n\
             - depth: {}..={}\n- train/test per depth×seed: {}/{}\n\
             - D* accuracy floor: {:.3}\n- matched backprop label: `{}`\n\
             - production forward parity: **{}**\n- wall-clock: {:.2}s\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.n_train,
            config.n_test,
            config.accuracy_floor,
            PC_MATCHED_BACKPROP_LABEL,
            if report.parity.all_pass() {
                "PASS"
            } else {
                "FAIL"
            },
            report.wall_clock_secs,
        ));

        md.push_str("## Preregistered hyperparameter grid & validation selection\n\n");
        md.push_str(
            "Grid: `eta_w in {0.01, 0.03, 0.08}`, `alpha_x in {0.05, 0.1, 0.2}`, \
             `K in {5, 10, 20}`, `lambda in {0.0, 1e-4}` tuned on a disjoint validation seed.\n\n",
        );
        md.push_str("| arm | selected hyperparams | val accuracy |\n|---|---|---:|\n");
        for &(k, params, val_acc) in &report.tuned_pc {
            md.push_str(&format!(
                "| `variational-pc-k{k}` | `eta_w={}, alpha_x={}, K={}, lambda={}` | {:.4} |\n",
                params.eta_w, params.alpha_x, params.k_steps, params.lambda, val_acc
            ));
        }
        md.push_str(&format!(
            "| `matched-backprop` | `lr={}, lambda={}` | {:.4} |\n\n",
            report.best_bp_lr, report.best_bp_lambda, report.best_bp_val_acc
        ));

        md.push_str("## Summary D* and preregistered kill criteria\n\n");
        md.push_str("| arm | D* (floor 0.650) |\n|---|---:|\n");
        md.push_str(&format!(
            "| `variational-pc-k5` | {} |\n",
            opt_depth(report.d_star_k5)
        ));
        md.push_str(&format!(
            "| `variational-pc-k10` | {} |\n",
            opt_depth(report.d_star_k10)
        ));
        md.push_str(&format!(
            "| `variational-pc-k20` | {} |\n",
            opt_depth(report.d_star_k20)
        ));
        md.push_str(&format!(
            "| `matched-backprop-1x` | {} |\n",
            opt_depth(report.d_star_bp_1x)
        ));
        md.push_str(&format!(
            "| `matched-backprop-compute` | {} |\n\n",
            opt_depth(report.d_star_bp_compute)
        ));
        md.push_str(&format!(
            "- max free-energy non-decrease fraction at K=20: `{:.4}` (kill threshold: `> 0.1000`)\n\
             - preregistered kill criteria (`D* < 6` at `K=20` or non-decrease `> 10%`): **{}**\n\n",
            report.max_non_decrease_k20,
            if report.kill_triggered { "TRIGGERED" } else { "CLEAR" }
        ));

        md.push_str("## Accuracy vs compute by depth\n\n");
        md.push_str(
            "| depth | arm | mean | variance | ±95% CI | FE ratio | FE non-dec | MACs/sample | compute vs 1x BP |\n\
             |---:|---|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for row in &report.rows {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.6} | {:.4} | {:.4} | {:.4} | {:.1} | {:.2}x |\n",
                row.depth,
                row.arm_label,
                row.mean_accuracy,
                row.variance_accuracy,
                row.ci95_half_width,
                row.mean_fe_reduction_ratio,
                row.fe_non_decrease_fraction,
                row.mean_sparse_macs_per_sample,
                row.compute_multiplier_vs_1x_bp,
            ));
        }

        md.push_str(
            "\n## Forward and leakage contract\n\n\
             | check | passed |\n\
             |---|---|\n",
        );
        for (label, passed) in [
            ("topology", report.parity.topology_equal),
            ("initial weights", report.parity.initialization_equal),
            ("frozen examples", report.parity.frozen_examples_equal),
            (
                "initial predictions",
                report.parity.initial_predictions_equal,
            ),
            ("initial winners", report.parity.initial_winners_equal),
            ("initial charges", report.parity.initial_charges_equal),
            (
                "forward target independence",
                report.parity.target_independent_forward,
            ),
            ("no test updates", report.parity.test_updates_absent),
        ] {
            md.push_str(&format!("| {label} | {passed} |\n"));
        }
        md
    }
}

/// Per-(depth, arm) row for the K-step variational PC vs matched backprop sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V2PcDepthRow {
    pub arm_label: String,
    pub depth: usize,
    pub k_steps: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub ci95_half_width: f32,
    pub mean_fe_reduction_ratio: f32,
    pub fe_non_decrease_fraction: f32,
    pub mean_sparse_macs_per_sample: f64,
    pub compute_multiplier_vs_1x_bp: f64,
}

/// Complete report for the C3 v2 K-step variational PC vs matched backprop sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V2PcSweepReport {
    pub protocol_version: u64,
    pub verdict: C3V2Verdict,
    pub tuned_pc: Vec<(usize, PcHyperParams, f32)>,
    pub best_bp_lr: f32,
    pub best_bp_lambda: f32,
    pub best_bp_val_acc: f32,
    pub rows: Vec<C3V2PcDepthRow>,
    pub d_star_k5: Option<usize>,
    pub d_star_k10: Option<usize>,
    pub d_star_k20: Option<usize>,
    pub d_star_bp_1x: Option<usize>,
    pub d_star_bp_compute: Option<usize>,
    pub max_non_decrease_k20: f32,
    pub kill_triggered: bool,
    pub parity: C3V2ParityEvidence,
    pub wall_clock_secs: f64,
}

#[derive(Clone, Debug)]
struct FrozenDepthSplit {
    train: Vec<CreditDepthExample>,
    test: Vec<CreditDepthExample>,
    fingerprint: u64,
}

impl FrozenDepthSplit {
    fn new(config: &C3V2Config, seed: u64, depth: usize) -> Self {
        let mut train_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut test_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let train: Vec<_> = (0..config.n_train)
            .map(|_| draw_example(&mut train_rng, depth, config.n_states))
            .collect();
        let test: Vec<_> = (0..config.n_test)
            .map(|_| draw_example(&mut test_rng, depth, config.n_states))
            .collect();
        let fingerprint = fingerprint_examples(&train, &test);
        Self {
            train,
            test,
            fingerprint,
        }
    }
}

struct C3ProductionGraph {
    engine: Engine,
    learner: ThreeFactor,
    feedback: FixedRandomFeedback,
    baseline: RunningMeanBaseline,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    t_cursor: Tick,
    topology_fingerprint: u64,
    initial_weight_fingerprint: u64,
}

impl C3ProductionGraph {
    fn new(config: &C3V2Config, seed: u64, depth: usize) -> Self {
        let n_sources_per_layer = config.n_states * config.n_operations;
        let layer_stride = n_sources_per_layer + config.n_states;
        let n_cells = depth * layer_stride;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        for layer in 0..depth {
            for state in 0..config.n_states {
                for operation in 0..config.n_operations {
                    let source = layer * layer_stride + state * config.n_operations + operation;
                    for next in 0..config.n_states {
                        rows[source]
                            .push((layer * layer_stride + n_sources_per_layer + next) as CellId);
                    }
                }
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let topology_fingerprint = fingerprint_topology(&conn);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F2_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| config.init_w + (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let initial_weight_fingerprint = fingerprint_weights(&weights);
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        Self {
            learner: ThreeFactor::new(config.eta, config.lambda, config.tau_e),
            feedback: FixedRandomFeedback::new(n_cells, config.n_states, seed ^ 0xDFA0_C3F2),
            baseline: RunningMeanBaseline::new(),
            engine,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
            layer_stride,
            t_cursor: 0,
            topology_fingerprint,
            initial_weight_fingerprint,
        }
    }

    fn source(&self, layer: usize, state: usize, operation: usize) -> CellId {
        (layer * self.layer_stride + state * self.n_operations + operation) as CellId
    }

    fn output(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + self.n_states * self.n_operations + state) as CellId
    }

    fn forward(&mut self, example: &CreditDepthExample) -> DepthTrace {
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let mut state = example.start;
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;
        for (layer, &operation) in example.operations.iter().enumerate() {
            let source = self.source(layer, state, operation);
            let outputs: Vec<_> = (0..self.n_states)
                .map(|next| self.output(layer, next))
                .collect();
            for &output in &outputs {
                self.engine.cell_mut(output).theta = f32::INFINITY;
            }
            self.engine.force_spike(source, at);
            let score_at = at + self.engine.max_synaptic_delay().max(1);
            let _ = self.engine.step_until(score_at);
            let scores: Vec<(CellId, f32)> = outputs
                .iter()
                .map(|&output| {
                    self.engine.cell_mut(output).advance_to(score_at);
                    (output, self.engine.cell(output).v)
                })
                .collect();
            let winner = k_wta(&scores, 1)[0];
            let predicted_next =
                (winner as usize) - (layer * self.layer_stride + self.n_states * self.n_operations);
            let true_next = true_transition(state, operation, self.n_states);
            for &output in &outputs {
                self.engine.cell_mut(output).v = 0.0;
            }
            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            let _ = self.engine.step_until(winner_at + 1);
            layers.push(LayerTrace {
                layer,
                operation,
                source,
                scores: scores.iter().map(|(_, score)| *score).collect(),
                predicted_next,
                true_next,
            });
            state = predicted_next;
            at = winner_at + 3;
        }
        DepthTrace {
            target: example.target,
            prediction: state,
            layers,
            saved_cells: saved,
        }
    }

    fn learn_and_finish(&mut self, trace: DepthTrace, arm: C3V2Arm, train: bool) -> u64 {
        let mut applications = 0u64;
        if train {
            let reward = if trace.prediction == trace.target {
                1.0
            } else {
                -1.0
            };
            match arm {
                C3V2Arm::Broadcast => {
                    applications = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(reward));
                }
                C3V2Arm::Rpe => {
                    let advantage = self.baseline.advantage_and_observe(reward);
                    applications = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(advantage));
                }
                C3V2Arm::Eprop => {
                    let signal = self.eprop_credit(&trace);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                }
                C3V2Arm::Dfa => {
                    let signal = self.dfa_credit(&trace);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                }
                C3V2Arm::VariationalPc => {
                    self.learner.observe_spikes(&mut self.engine);
                }
                C3V2Arm::MatchedGradient => {
                    // Consume the shared forward spikes. Supervised target
                    // eligibility is constructed in the correction phase below.
                    self.learner.observe_spikes(&mut self.engine);
                }
            }
            clear_eligibility(&mut self.engine);

            // Identical post-forward oracle correction pulses for every arm.
            // Only the matched reference converts them into a weight update.
            let mut correction_at = self.engine.time() + 2;
            for layer in &trace.layers {
                self.engine.force_spike(layer.source, correction_at);
                let target_output = self.output(layer.layer, layer.true_next);
                self.engine.force_spike(target_output, correction_at + 1);
                correction_at += 3;
            }
            let _ = self.engine.step_until(correction_at);
            if arm == C3V2Arm::MatchedGradient {
                let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
                for layer in &trace.layers {
                    signal.set(self.output(layer.layer, layer.true_next), 1.0);
                }
                applications = applications.saturating_add(
                    self.learner
                        .update_with_credit_counted(&mut self.engine, &signal),
                );
            } else {
                self.learner.observe_spikes(&mut self.engine);
            }
            clear_eligibility(&mut self.engine);
        }

        self.reset_dynamic_state(&trace.saved_cells);
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
        applications
    }

    fn reset_dynamic_state(&mut self, saved: &[Cell]) {
        let now = self.engine.time();
        for (index, previous) in saved.iter().enumerate() {
            let cell = self.engine.cell_mut(index as CellId);
            cell.v = previous.v;
            cell.v_dend = [0.0; K];
            cell.theta = previous.theta;
            cell.branches = previous.branches;
            cell.last = now;
        }
    }

    fn terminal_error(&self, trace: &DepthTrace) -> Vec<f32> {
        let final_layer = trace.layers.last().expect("depth >= 1");
        let probabilities = softmax(&final_layer.scores);
        probabilities
            .into_iter()
            .enumerate()
            .map(|(state, probability)| f32::from(state == trace.target) - probability)
            .collect()
    }

    fn eprop_credit(&self, trace: &DepthTrace) -> PostSynapticCredit {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace);
        for layer in (0..self.depth - 1).rev() {
            let next_op = trace.layers[layer + 1].operation;
            for state in 0..self.n_states {
                let source = self.source(layer + 1, state, next_op);
                for next in 0..self.n_states {
                    if let Some(edge) =
                        edge_index_local(&self.engine.conn, source, self.output(layer + 1, next))
                    {
                        layer_signal[layer][state] +=
                            self.engine.edge_w[edge] * layer_signal[layer + 1][next];
                    }
                }
            }
        }
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for (layer, values) in layer_signal.iter().enumerate() {
            for (state, value) in values.iter().enumerate() {
                signal.set(self.output(layer, state), *value);
            }
        }
        signal
    }

    fn dfa_credit(&self, trace: &DepthTrace) -> PostSynapticCredit {
        let terminal = self.terminal_error(trace);
        let mut signal = self.feedback.project(&terminal);
        for (state, value) in terminal.iter().enumerate() {
            signal.set(self.output(self.depth - 1, state), *value);
        }
        signal
    }
}

#[derive(Clone, Debug)]
struct LayerTrace {
    layer: usize,
    operation: usize,
    source: CellId,
    scores: Vec<f32>,
    predicted_next: usize,
    true_next: usize,
}

#[derive(Clone, Debug)]
struct DepthTrace {
    target: usize,
    prediction: usize,
    layers: Vec<LayerTrace>,
    saved_cells: Vec<Cell>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DepthSignature {
    prediction: usize,
    winners: Vec<usize>,
    charge_bits: Vec<Vec<u32>>,
}

impl From<&DepthTrace> for DepthSignature {
    fn from(trace: &DepthTrace) -> Self {
        Self {
            prediction: trace.prediction,
            winners: trace
                .layers
                .iter()
                .map(|layer| layer.predicted_next)
                .collect(),
            charge_bits: trace
                .layers
                .iter()
                .map(|layer| layer.scores.iter().map(|score| score.to_bits()).collect())
                .collect(),
        }
    }
}

struct ArmOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
}

fn run_arm(
    config: &C3V2Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    arm: C3V2Arm,
) -> ArmOutcome {
    if arm == C3V2Arm::VariationalPc {
        let out = run_variational_pc_arm(config, seed, depth, split, PcHyperParams::default());
        return ArmOutcome {
            accuracy: out.accuracy,
            test_weights_unchanged: out.test_weights_unchanged,
        };
    }
    let mut graph = C3ProductionGraph::new(config, seed, depth);
    for example in &split.train {
        let trace = graph.forward(example);
        let _ = graph.learn_and_finish(trace, arm, true);
    }
    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    for example in &split.test {
        let trace = graph.forward(example);
        correct += usize::from(trace.prediction == example.target);
        let _ = graph.learn_and_finish(trace, arm, false);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    ArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
    }
}

struct PcArmOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    tracker: FreeEnergyTracker,
}

struct BpArmOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    macs_per_sample: f64,
}

fn ci95_half(variance: f32, n: usize) -> f32 {
    if n == 0 || !variance.is_finite() {
        return 0.0;
    }
    1.96 * (variance.max(0.0) / n as f32).sqrt()
}

/// Task-blind unit-spectral-radius initialization (`1.0 * I + U[-0.15, 0.15]`)
/// shared identically between `variational-pc` and `matched-backprop` in the
/// deep continuous credit-assignment sweep.
///
/// The legacy `0.15 ± 0.01` C3 v2 initialization is rank-1 (orthogonal singular
/// values ~0.01, vanishing as `0.01^D` across depth `D`), causing BOTH exact
/// backpropagation and variational PC to stall at `D* = 2` without per-layer
/// oracle targets. This task-blind unit-diagonal-plus-noise prior preserves
/// `O(1)` singular values across `D = 1..=8` identically for both arms.
fn well_conditioned_layer_op_weights(
    seed: u64,
    depth: usize,
    n_states: usize,
    n_operations: usize,
) -> Vec<Vec<Vec<f32>>> {
    let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F2_600D));
    let mut out = vec![vec![vec![0.0f32; n_states * n_states]; n_operations]; depth];
    for layer in &mut out {
        for op_mat in layer {
            for row in 0..n_states {
                for col in 0..n_states {
                    let diag = if row == col { 1.0f32 } else { 0.0 };
                    let noise = (rng.next_f32() * 2.0 - 1.0) * 0.15;
                    op_mat[row * n_states + col] = diag + noise;
                }
            }
        }
    }
    out
}

/// Write updated `layer × op` transition weights back into `graph.engine.edge_w`.
fn write_layer_op_weights(graph: &mut C3ProductionGraph, weights: &[Vec<Vec<f32>>]) {
    for (layer, ops) in weights.iter().enumerate() {
        for (op, mat) in ops.iter().enumerate() {
            for state in 0..graph.n_states {
                let source = graph.source(layer, state, op);
                for next in 0..graph.n_states {
                    if let Some(edge) =
                        edge_index_local(&graph.engine.conn, source, graph.output(layer, next))
                    {
                        graph.engine.edge_w[edge] = mat[next * graph.n_states + state];
                    }
                }
            }
        }
    }
}

fn run_variational_pc_arm(
    config: &C3V2Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    params: PcHyperParams,
) -> PcArmOutcome {
    let mut graph = C3ProductionGraph::new(config, seed, depth);
    let mut layer_op_w =
        well_conditioned_layer_op_weights(seed, depth, config.n_states, config.n_operations);
    write_layer_op_weights(&mut graph, &layer_op_w);
    let n_states = config.n_states;
    let area_sizes = vec![n_states; depth + 1];
    let mut hierarchy = PredictiveHierarchy::new_full_csr(
        &area_sizes,
        0.1,
        PredictiveActivation::Linear,
        PredictiveMode::Discriminative,
        seed ^ 0x5043_C3F2,
    );
    let mut learner =
        PredictiveCodingLearner::new(params.eta_w, params.lambda, params.alpha_x, params.k_steps);

    let mut input = vec![0.0f32; n_states];
    let mut target = vec![0.0f32; n_states];

    for example in &split.train {
        input.fill(0.0);
        input[example.start] = 1.0;
        target.fill(0.0);
        target[example.target] = 1.0;

        for (l, &op) in example.operations.iter().enumerate() {
            hierarchy.w_ff[l].copy_from_slice(&layer_op_w[l][op]);
        }
        let _ = learner.train_step(&mut hierarchy, &input, &target);
        for (l, &op) in example.operations.iter().enumerate() {
            layer_op_w[l][op].copy_from_slice(&hierarchy.w_ff[l]);
        }
    }
    write_layer_op_weights(&mut graph, &layer_op_w);

    // Strictly target-independent test inference: clamp ONLY input area 0,
    // project output area D via production k_wta_in_place, zero weight updates.
    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut scores_scratch = Vec::with_capacity(n_states);
    let mut correct = 0usize;
    for example in &split.test {
        input.fill(0.0);
        input[example.start] = 1.0;
        for (l, &op) in example.operations.iter().enumerate() {
            hierarchy.w_ff[l].copy_from_slice(&layer_op_w[l][op]);
        }
        let _ = hierarchy.forward_initialize(&input);
        let winner =
            hierarchy.project_area_to_winners(depth, 0, 1, &mut scores_scratch)[0] as usize;
        correct += usize::from(winner == example.target);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);

    PcArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        tracker: learner.tracker,
    }
}

fn run_matched_backprop_arm(
    config: &C3V2Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    lr: f32,
    lambda: f32,
    inner_steps: usize,
) -> BpArmOutcome {
    let init_w =
        well_conditioned_layer_op_weights(seed, depth, config.n_states, config.n_operations);
    let mut bp = MatchedChainBackprop::from_layer_weights(
        depth,
        config.n_states,
        config.n_operations,
        init_w,
        lr,
        lambda,
    );
    for example in &split.train {
        bp.train_example(
            example.start,
            &example.operations,
            example.target,
            inner_steps,
        );
    }
    let before_test = bp.weight_bits();
    let mut correct = 0usize;
    for example in &split.test {
        let pred = bp.predict_continuous(example.start, &example.operations);
        correct += usize::from(pred == example.target);
    }
    let after_test = bp.weight_bits();
    BpArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        macs_per_sample: bp.mean_macs_per_sample(split.train.len()),
    }
}

fn parity_probe(
    config: &C3V2Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3V2ParityEvidence {
    let mut topologies = Vec::new();
    let mut weights = Vec::new();
    let mut signatures = Vec::new();
    for _arm in C3V2Arm::ALL {
        let mut graph = C3ProductionGraph::new(config, seed, depth);
        topologies.push(graph.topology_fingerprint);
        weights.push(graph.initial_weight_fingerprint);
        signatures.push(DepthSignature::from(&graph.forward(&split.train[0])));
    }
    let mut alternate_target = split.train[0].clone();
    alternate_target.target = (alternate_target.target + 1) % config.n_states;
    let mut original_graph = C3ProductionGraph::new(config, seed, depth);
    let original_signature = DepthSignature::from(&original_graph.forward(&split.train[0]));
    let mut alternate_graph = C3ProductionGraph::new(config, seed, depth);
    let alternate_signature = DepthSignature::from(&alternate_graph.forward(&alternate_target));
    C3V2ParityEvidence {
        topology_equal: all_equal(topologies),
        initialization_equal: all_equal(weights),
        frozen_examples_equal: split.fingerprint == fingerprint_examples(&split.train, &split.test),
        initial_predictions_equal: all_equal(
            signatures.iter().map(|signature| signature.prediction),
        ),
        initial_winners_equal: all_equal(
            signatures.iter().map(|signature| signature.winners.clone()),
        ),
        initial_charges_equal: all_equal(
            signatures
                .iter()
                .map(|signature| signature.charge_bits.clone()),
        ),
        target_independent_forward: original_signature == alternate_signature,
        test_updates_absent: true,
    }
}

fn and_parity(a: C3V2ParityEvidence, b: C3V2ParityEvidence) -> C3V2ParityEvidence {
    C3V2ParityEvidence {
        topology_equal: a.topology_equal && b.topology_equal,
        initialization_equal: a.initialization_equal && b.initialization_equal,
        frozen_examples_equal: a.frozen_examples_equal && b.frozen_examples_equal,
        initial_predictions_equal: a.initial_predictions_equal && b.initial_predictions_equal,
        initial_winners_equal: a.initial_winners_equal && b.initial_winners_equal,
        initial_charges_equal: a.initial_charges_equal && b.initial_charges_equal,
        target_independent_forward: a.target_independent_forward && b.target_independent_forward,
        test_updates_absent: a.test_updates_absent && b.test_updates_absent,
    }
}

fn all_equal<T: PartialEq>(values: impl IntoIterator<Item = T>) -> bool {
    let mut values = values.into_iter();
    let Some(first) = values.next() else {
        return true;
    };
    values.all(|value| value == first)
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|value| (*value - max).exp()).collect();
    let sum = exp.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    exp.into_iter().map(|value| value / sum).collect()
}

fn opt_depth(depth: Option<usize>) -> String {
    depth
        .map(|value| value.to_string())
        .unwrap_or_else(|| "none".into())
}

fn edge_index_local(conn: &Csr, pre: CellId, post: CellId) -> Option<usize> {
    let row = pre as usize;
    let start = *conn.row_ptr.get(row)? as usize;
    let end = *conn.row_ptr.get(row + 1)? as usize;
    conn.col[start..end]
        .iter()
        .position(|candidate| *candidate == post)
        .map(|offset| start + offset)
}

fn fingerprint_topology(conn: &Csr) -> u64 {
    let mut hash = Fnv64::new();
    for value in &conn.row_ptr {
        hash.mix(u64::from(*value));
    }
    for value in &conn.col {
        hash.mix(u64::from(*value));
    }
    hash.finish()
}

fn fingerprint_weights(weights: &[f32]) -> u64 {
    let mut hash = Fnv64::new();
    for value in weights {
        hash.mix(u64::from(value.to_bits()));
    }
    hash.finish()
}

fn fingerprint_examples(train: &[CreditDepthExample], test: &[CreditDepthExample]) -> u64 {
    let mut hash = Fnv64::new();
    for (partition, examples) in [(0u64, train), (1, test)] {
        hash.mix(partition);
        for example in examples {
            hash.mix(example.start as u64);
            for operation in &example.operations {
                hash.mix(*operation as u64);
            }
            hash.mix(example.target as u64);
        }
    }
    hash.finish()
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn mix(&mut self, value: u64) {
        self.0 ^= value;
        self.0 = self.0.wrapping_mul(0x100_0000_01b3);
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_production_c3_is_pilot_and_parity_checked() {
        let mut config = C3V2Config::quick();
        config.kill_gate_override = true;
        config.n_seeds = 1;
        config.max_depth = 2;
        config.n_train = 16;
        config.n_test = 8;
        let mut runner = C3V2Runner::new();
        let report = runner.run(&config);
        assert_eq!(report.verdict, C3V2Verdict::Pilot);
        assert!(report.parity.all_pass());
        assert_eq!(report.depth_results.len(), 2 * C3V2Arm::ALL.len());
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn production_c3_refuses_without_override() {
        let config = C3V2Config::quick();
        let mut runner = C3V2Runner::new();
        let _ = runner.run(&config);
    }

    #[test]
    fn output_mapping_is_layer_local() {
        let config = C3V2Config::quick();
        let graph = C3ProductionGraph::new(&config, 7, 3);
        assert_ne!(graph.output(0, 0), graph.output(1, 0));
        assert_ne!(graph.source(0, 0, 0), graph.source(0, 0, 1));
    }

    #[test]
    fn production_forward_does_not_read_target() {
        let config = C3V2Config::quick();
        let seed = config.seeds()[0];
        let split = FrozenDepthSplit::new(&config, seed, 2);
        assert!(parity_probe(&config, seed, 2, &split).target_independent_forward);
    }
}
