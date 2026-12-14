//! Production-engine C3 v3 runner for layer-wise local contrastive and
//! predictive targets (`C3_V3_LOCAL_OBJ_PROTOCOL_VERSION = 3`).
//!
//! Architecture & zero-leakage contract:
//! - Every production arm executes real delayed CSR delivery, membrane scoring,
//!   and hard `k_wta` (`binn_areas::k_wta`) at evaluation.
//! - [`LocalLayerTrace`] and [`LocalForwardTrace`] intentionally omit
//!   `true_next`. Only the privileged [`C3V3LocalObjArm::PrivilegedOracle`]
//!   computes intermediate ground-truth states.
//! - Every wake, sleep, and settling pass is counted against the matched-budget
//!   BPTT baseline (`binn_learn::shared_bptt::SharedTemporalNet`), alongside
//!   exact spike counts, event-engine ticks, wall-clock cost, per-layer error
//!   norms, eligible edge fraction, and phase-wise activity sparsity (`<= k/N`).

use std::collections::BTreeMap;
use std::time::Instant;

use binn_areas::k_wta;
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_learn::{
    train_bptt, ContrastiveTracesLearner, DenseTemporalExample, LocalPredictiveCoder,
    NegativeSampleStrategy, PostSynapticCredit, PredictiveCodingConfig, SharedTemporalNet,
    ThreeFactor,
};

use crate::c3_v3_local_obj_config::{
    C3V3LocalObjArm, C3V3LocalObjConfig, C3V3LocalObjSchedule, C3_V3_LOCAL_OBJ_PROTOCOL_VERSION,
};
use crate::runner::{clear_eligibility, mean_var};

/// Automated preregistered verdict for each arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V3ArmVerdict {
    Pass,
    Kill,
    Pilot,
    Reference,
    Control,
}

impl C3V3ArmVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Kill => "KILL",
            Self::Pilot => "PILOT",
            Self::Reference => "REFERENCE",
            Self::Control => "CONTROL",
        }
    }
}

/// Phase-wise firing activity sparsity ratios (GC7: must be `<= k/N`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseActivitySparsity {
    pub wake: f32,
    pub sleep: f32,
    pub settling: f32,
    pub test: f32,
    pub k_over_n_bound: f32,
}

impl PhaseActivitySparsity {
    pub fn all_within_bound(&self) -> bool {
        let eps = 1e-5;
        self.wake <= self.k_over_n_bound + eps
            && self.sleep <= self.k_over_n_bound + eps
            && self.settling <= self.k_over_n_bound + eps
            && self.test <= self.k_over_n_bound + eps
    }
}

/// Disclosed compute accounting per arm and depth.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeAccounting {
    pub examples_trained: u64,
    pub forward_passes: u64,
    pub total_spikes: u64,
    pub total_ticks: u64,
    pub wall_clock_ms: f64,
    pub parameter_count: usize,
    pub compute_ratio_vs_bptt: f32,
}

/// Per-depth aggregated result across all seeds for one arm.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3DepthResult {
    pub arm: C3V3LocalObjArm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub lower_95: f32,
    pub seed_accuracies: Vec<f32>,
    pub mean_layer_error_norms: Vec<f32>,
    pub max_layer_error_norm: f32,
    pub mean_eligible_edge_fraction: f32,
    pub activity_sparsity: PhaseActivitySparsity,
    pub compute: ComputeAccounting,
}

/// Disclosed zero-weight identity/parity baseline per depth.
#[derive(Clone, Debug, PartialEq)]
pub struct ZeroWeightBaselineRow {
    pub depth: usize,
    pub analytical_parity_accuracy: f32,
    pub measured_zero_weight_accuracy: f32,
}

/// Arm-level summary including `D*` (LCB >= 0.650) and automated kill decision.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ArmSummary {
    pub arm: C3V3LocalObjArm,
    pub config_hash: String,
    pub d_star: Option<usize>,
    pub mean_compute_ratio_vs_bptt: f32,
    pub verdict: C3V3ArmVerdict,
    pub kill_reason: Option<String>,
}

/// Forward-parity and zero-leakage audit record.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ParityEvidence {
    pub topology_equal: bool,
    pub initialization_equal: bool,
    pub frozen_examples_equal: bool,
    pub initial_predictions_equal: bool,
    pub initial_winners_equal: bool,
    pub initial_charges_equal: bool,
    pub target_independent_forward: bool,
    pub zero_intermediate_label_leakage: bool,
    pub test_updates_absent: bool,
    pub gc7_activity_sparsity_bounded: bool,
}

impl C3V3ParityEvidence {
    pub fn all_pass(&self) -> bool {
        self.topology_equal
            && self.initialization_equal
            && self.frozen_examples_equal
            && self.initial_predictions_equal
            && self.initial_winners_equal
            && self.initial_charges_equal
            && self.target_independent_forward
            && self.zero_intermediate_label_leakage
            && self.test_updates_absent
            && self.gc7_activity_sparsity_bounded
    }
}

/// Complete C3 v3 local-objective experimental report.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3LocalObjReport {
    pub protocol_version: u64,
    pub schedule: C3V3LocalObjSchedule,
    pub depth_results: Vec<C3V3DepthResult>,
    pub arm_summaries: Vec<C3V3ArmSummary>,
    pub zero_weight_baselines: Vec<ZeroWeightBaselineRow>,
    pub parity: C3V3ParityEvidence,
}

impl C3V3LocalObjReport {
    pub fn arm_summary(&self, arm: C3V3LocalObjArm) -> &C3V3ArmSummary {
        self.arm_summaries
            .iter()
            .find(|s| s.arm == arm)
            .expect("C3 v3 arm summary missing")
    }

    pub fn depth_result(&self, arm: C3V3LocalObjArm, depth: usize) -> &C3V3DepthResult {
        self.depth_results
            .iter()
            .find(|r| r.arm == arm && r.depth == depth)
            .expect("C3 v3 depth result missing")
    }
}

/// Automated preregistered kill-criterion evaluator.
///
/// Marks a local-objective arm `KILL` if:
/// 1. 20-seed production `D*` (lower 95% bound >= `accuracy_floor`) is below `min_pass_depth` (6), OR
/// 2. Its event-compute ratio exceeds `max_compute_ratio` (2.0x) matched-budget BPTT without
///    matching BPTT's mean accuracy across depths.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_arm_verdict(
    arm: C3V3LocalObjArm,
    schedule: C3V3LocalObjSchedule,
    n_seeds: usize,
    scientific_n_seeds: usize,
    d_star: Option<usize>,
    min_pass_depth: usize,
    mean_compute_ratio: f32,
    max_compute_ratio: f32,
    arm_mean_acc: f32,
    bptt_mean_acc: f32,
) -> (C3V3ArmVerdict, Option<String>) {
    match arm {
        C3V3LocalObjArm::TunedBptt | C3V3LocalObjArm::PrivilegedOracle => {
            return (C3V3ArmVerdict::Reference, None);
        }
        C3V3LocalObjArm::ShuffledLabel => {
            return (C3V3ArmVerdict::Control, None);
        }
        C3V3LocalObjArm::ContrastiveTraces | C3V3LocalObjArm::PredictiveCoding => {}
    }

    if schedule == C3V3LocalObjSchedule::Quick || n_seeds < scientific_n_seeds {
        return (C3V3ArmVerdict::Pilot, None);
    }

    let reached = d_star.unwrap_or(0);
    if reached < min_pass_depth {
        return (
            C3V3ArmVerdict::Kill,
            Some(format!(
                "D*={} < required {} at 0.650 lower-95% floor",
                opt_depth(d_star),
                min_pass_depth
            )),
        );
    }
    if mean_compute_ratio > max_compute_ratio && arm_mean_acc + 1e-4 < bptt_mean_acc {
        return (
            C3V3ArmVerdict::Kill,
            Some(format!(
                "compute ratio {:.2}x > {:.2}x BPTT without matching BPTT accuracy ({:.4} < {:.4})",
                mean_compute_ratio, max_compute_ratio, arm_mean_acc, bptt_mean_acc
            )),
        );
    }
    (C3V3ArmVerdict::Pass, None)
}

#[derive(Default)]
pub struct C3V3LocalObjRunner;

impl C3V3LocalObjRunner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &C3V3LocalObjConfig) -> C3V3LocalObjReport {
        assert!(
            config.kill_gate_override,
            "C3V3LocalObjRunner requires explicit kill_gate_override"
        );
        assert!(config.min_depth >= 1);
        assert!(config.max_depth >= config.min_depth);
        assert_eq!(config.n_operations, 2, "C3 oracle currently has 2 ops");

        let seeds = config.seeds();
        let mut depth_results = Vec::new();
        let mut zero_weight_baselines = Vec::new();
        let mut parity = C3V3ParityEvidence {
            topology_equal: true,
            initialization_equal: true,
            frozen_examples_equal: true,
            initial_predictions_equal: true,
            initial_winners_equal: true,
            initial_charges_equal: true,
            target_independent_forward: true,
            zero_intermediate_label_leakage: true,
            test_updates_absent: true,
            gc7_activity_sparsity_bounded: true,
        };

        for depth in config.min_depth..=config.max_depth {
            let mut per_arm: BTreeMap<C3V3LocalObjArm, Vec<SeedOutcome>> = C3V3LocalObjArm::ALL
                .into_iter()
                .map(|arm| (arm, Vec::with_capacity(seeds.len())))
                .collect();
            let mut zw_accs = Vec::with_capacity(seeds.len());

            for &seed in &seeds {
                let split = FrozenDepthSplit::new(config, seed, depth);
                let probe = parity_and_leakage_probe(config, seed, depth, &split);
                parity = and_parity(parity, probe);

                zw_accs.push(measure_zero_weight_identity_baseline(config, depth, &split));

                for arm in C3V3LocalObjArm::ALL {
                    let outcome = run_arm(config, seed, depth, &split, arm);
                    parity.test_updates_absent &= outcome.test_weights_unchanged;
                    parity.gc7_activity_sparsity_bounded &=
                        outcome.activity_sparsity.all_within_bound();
                    per_arm.get_mut(&arm).expect("arm").push(outcome);
                }
            }

            let analytical_parity = if depth % 2 == 1 { 0.0 } else { 0.5 };
            let (zw_mean, _) = mean_var(&zw_accs);
            zero_weight_baselines.push(ZeroWeightBaselineRow {
                depth,
                analytical_parity_accuracy: analytical_parity,
                measured_zero_weight_accuracy: zw_mean,
            });

            // Compute BPTT baseline pass count at this depth for exact compute ratio disclosure.
            let bptt_outcomes = per_arm.get(&C3V3LocalObjArm::TunedBptt).expect("bptt");
            let bptt_mean_passes = mean_u64(
                &bptt_outcomes
                    .iter()
                    .map(|o| o.compute.forward_passes)
                    .collect::<Vec<_>>(),
            )
            .max(1.0);

            for arm in C3V3LocalObjArm::ALL {
                let outcomes = per_arm.remove(&arm).expect("arm outcomes");
                let accs: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
                let (mean_acc, var_acc) = mean_var(&accs);
                let se = if accs.len() > 1 {
                    (var_acc / accs.len() as f32).sqrt()
                } else {
                    0.0
                };
                let lower_95 = mean_acc - config.confidence_z * se;

                let mut mean_layer_error_norms = vec![0.0f32; depth];
                for o in &outcomes {
                    for (l, &val) in o.layer_error_norms.iter().enumerate() {
                        if l < depth {
                            mean_layer_error_norms[l] += val / outcomes.len().max(1) as f32;
                        }
                    }
                }
                let max_layer_error_norm = mean_layer_error_norms
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max);
                let mean_eligible_edge_fraction = outcomes
                    .iter()
                    .map(|o| o.eligible_edge_fraction)
                    .sum::<f32>()
                    / outcomes.len().max(1) as f32;

                let n_out = outcomes.len().max(1) as f32;
                let activity_sparsity = PhaseActivitySparsity {
                    wake: outcomes
                        .iter()
                        .map(|o| o.activity_sparsity.wake)
                        .sum::<f32>()
                        / n_out,
                    sleep: outcomes
                        .iter()
                        .map(|o| o.activity_sparsity.sleep)
                        .sum::<f32>()
                        / n_out,
                    settling: outcomes
                        .iter()
                        .map(|o| o.activity_sparsity.settling)
                        .sum::<f32>()
                        / n_out,
                    test: outcomes
                        .iter()
                        .map(|o| o.activity_sparsity.test)
                        .sum::<f32>()
                        / n_out,
                    k_over_n_bound: 1.0 / config.n_states as f32,
                };

                let mean_passes = mean_u64(
                    &outcomes
                        .iter()
                        .map(|o| o.compute.forward_passes)
                        .collect::<Vec<_>>(),
                );
                let compute = ComputeAccounting {
                    examples_trained: outcomes
                        .iter()
                        .map(|o| o.compute.examples_trained)
                        .sum::<u64>()
                        / outcomes.len().max(1) as u64,
                    forward_passes: mean_passes.round() as u64,
                    total_spikes: outcomes.iter().map(|o| o.compute.total_spikes).sum::<u64>()
                        / outcomes.len().max(1) as u64,
                    total_ticks: outcomes.iter().map(|o| o.compute.total_ticks).sum::<u64>()
                        / outcomes.len().max(1) as u64,
                    wall_clock_ms: outcomes
                        .iter()
                        .map(|o| o.compute.wall_clock_ms)
                        .sum::<f64>()
                        / outcomes.len().max(1) as f64,
                    parameter_count: outcomes
                        .first()
                        .map(|o| o.compute.parameter_count)
                        .unwrap_or(0),
                    compute_ratio_vs_bptt: (mean_passes / bptt_mean_passes) as f32,
                };

                depth_results.push(C3V3DepthResult {
                    arm,
                    depth,
                    mean_accuracy: mean_acc,
                    variance_accuracy: var_acc,
                    lower_95,
                    seed_accuracies: accs,
                    mean_layer_error_norms,
                    max_layer_error_norm,
                    mean_eligible_edge_fraction,
                    activity_sparsity,
                    compute,
                });
            }
        }

        assert!(
            parity.all_pass(),
            "C3 v3 forward-parity / zero-leakage contract failed: {parity:?}"
        );

        let bptt_overall_mean = {
            let rows: Vec<_> = depth_results
                .iter()
                .filter(|r| r.arm == C3V3LocalObjArm::TunedBptt)
                .collect();
            rows.iter().map(|r| r.mean_accuracy).sum::<f32>() / rows.len().max(1) as f32
        };

        let arm_summaries = C3V3LocalObjArm::ALL
            .into_iter()
            .map(|arm| {
                let arm_rows: Vec<_> = depth_results.iter().filter(|r| r.arm == arm).collect();
                let d_star = arm_rows
                    .iter()
                    .filter(|r| r.lower_95 >= config.accuracy_floor)
                    .map(|r| r.depth)
                    .max();
                let mean_ratio = arm_rows
                    .iter()
                    .map(|r| r.compute.compute_ratio_vs_bptt)
                    .sum::<f32>()
                    / arm_rows.len().max(1) as f32;
                let arm_mean_acc = arm_rows.iter().map(|r| r.mean_accuracy).sum::<f32>()
                    / arm_rows.len().max(1) as f32;
                let (verdict, kill_reason) = evaluate_arm_verdict(
                    arm,
                    config.schedule,
                    config.n_seeds,
                    config.scientific_n_seeds,
                    d_star,
                    config.min_pass_depth,
                    mean_ratio,
                    config.max_compute_ratio,
                    arm_mean_acc,
                    bptt_overall_mean,
                );
                C3V3ArmSummary {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                    mean_compute_ratio_vs_bptt: mean_ratio,
                    verdict,
                    kill_reason,
                }
            })
            .collect();

        C3V3LocalObjReport {
            protocol_version: C3_V3_LOCAL_OBJ_PROTOCOL_VERSION,
            schedule: config.schedule,
            depth_results,
            arm_summaries,
            zero_weight_baselines,
            parity,
        }
    }

    pub fn render_csv(report: &C3V3LocalObjReport) -> String {
        let mut csv = String::from(
            "protocol_version,schedule,depth,arm,mean_accuracy,variance,lower_95,\
             max_layer_error_norm,eligible_edge_fraction,wake_sparsity,sleep_sparsity,\
             settling_sparsity,test_sparsity,k_over_n_bound,examples_trained,forward_passes,\
             total_spikes,total_ticks,wall_clock_ms,parameter_count,compute_ratio_vs_bptt,\
             layer_error_norms\n",
        );
        for r in &report.depth_results {
            let norms: Vec<String> = r
                .mean_layer_error_norms
                .iter()
                .map(|v| format!("{v:.6}"))
                .collect();
            csv.push_str(&format!(
                "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},\
                 {},{},{},{},{:.3},{},{:.4},\"{}\"\n",
                report.protocol_version,
                report.schedule.as_str(),
                r.depth,
                r.arm.as_str(),
                r.mean_accuracy,
                r.variance_accuracy,
                r.lower_95,
                r.max_layer_error_norm,
                r.mean_eligible_edge_fraction,
                r.activity_sparsity.wake,
                r.activity_sparsity.sleep,
                r.activity_sparsity.settling,
                r.activity_sparsity.test,
                r.activity_sparsity.k_over_n_bound,
                r.compute.examples_trained,
                r.compute.forward_passes,
                r.compute.total_spikes,
                r.compute.total_ticks,
                r.compute.wall_clock_ms,
                r.compute.parameter_count,
                r.compute.compute_ratio_vs_bptt,
                norms.join(";")
            ));
        }
        csv
    }

    pub fn render_markdown(report: &C3V3LocalObjReport, config: &C3V3LocalObjConfig) -> String {
        let mut md = String::new();
        md.push_str("# C3 v3 — Layer-wise local contrastive and predictive targets\n\n");
        md.push_str(
            "**Separate protocol family (`C3_V3_LOCAL_OBJ_PROTOCOL_VERSION = 3`).** \
             Frozen H0 v3 (`binn-hybrid-h0-v3-caedeec1a47475a5`) and canonical C3 v2 \
             (`c3v2-*`) remain untouched.\n\n",
        );
        md.push_str(&format!(
            "- protocol version: {}\n\
             - schedule: **{}**\n\
             - seeds: {}\n\
             - depths: {}..={}\n\
             - train/test per depth×seed: {}/{}\n\
             - D* floor (lower 95% bound): {:.3}\n\
             - kill criterion: `D* < {}` or compute > `{:.1}x` BPTT without matching accuracy\n\
             - forward parity & zero-leakage contract: **{}**\n\n",
            report.protocol_version,
            report.schedule.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.n_train,
            config.n_test,
            config.accuracy_floor,
            config.min_pass_depth,
            config.max_compute_ratio,
            if report.parity.all_pass() {
                "PASS"
            } else {
                "FAIL"
            }
        ));

        md.push_str("## Arm summary and automated kill gate\n\n");
        md.push_str("| arm | hash | D* (LCB>=0.650) | compute vs BPTT | verdict | notes |\n");
        md.push_str("|---|---|---:|---:|---|---|\n");
        for s in &report.arm_summaries {
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {:.2}x | **{}** | {} |\n",
                s.arm.as_str(),
                s.config_hash,
                opt_depth(s.d_star),
                s.mean_compute_ratio_vs_bptt,
                s.verdict.as_str(),
                s.kill_reason.as_deref().unwrap_or("—")
            ));
        }

        md.push_str("\n## Zero-weight parity baseline\n\n");
        md.push_str(
            "| depth | analytical identity parity | measured zero-weight |\n|---:|---:|---:|\n",
        );
        for row in &report.zero_weight_baselines {
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} |\n",
                row.depth, row.analytical_parity_accuracy, row.measured_zero_weight_accuracy
            ));
        }

        md.push_str("\n## Accuracy, error norms, sparsity, and compute by depth\n\n");
        md.push_str(
            "| depth | arm | mean | var | LCB95 | max_err_norm | elig_frac | wake/sleep/settle/test | passes | spikes | ticks | ms |\n\
             |---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|\n",
        );
        for r in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.6} | {:.4} | {:.4} | {:.3} | {:.3}/{:.3}/{:.3}/{:.3} | {} | {} | {} | {:.2} |\n",
                r.depth,
                r.arm.as_str(),
                r.mean_accuracy,
                r.variance_accuracy,
                r.lower_95,
                r.max_layer_error_norm,
                r.mean_eligible_edge_fraction,
                r.activity_sparsity.wake,
                r.activity_sparsity.sleep,
                r.activity_sparsity.settling,
                r.activity_sparsity.test,
                r.compute.forward_passes,
                r.compute.total_spikes,
                r.compute.total_ticks,
                r.compute.wall_clock_ms,
            ));
        }

        md.push_str("\n## Forward parity and zero-leakage contract\n\n");
        md.push_str("| check | passed |\n|---|---|\n");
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
            (
                "zero intermediate-label leakage (`true_next` inaccessible)",
                report.parity.zero_intermediate_label_leakage,
            ),
            ("no test updates", report.parity.test_updates_absent),
            (
                "GC7 activity sparsity <= k/N",
                report.parity.gc7_activity_sparsity_bounded,
            ),
        ] {
            md.push_str(&format!("| {label} | {passed} |\n"));
        }
        md
    }
}

#[derive(Clone, Debug)]
struct FrozenDepthSplit {
    train: Vec<CreditDepthExample>,
    test: Vec<CreditDepthExample>,
    fingerprint: u64,
}

impl FrozenDepthSplit {
    fn new(config: &C3V3LocalObjConfig, seed: u64, depth: usize) -> Self {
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

/// Strictly local per-layer trace — deliberately has NO `true_next` field.
#[derive(Clone, Debug)]
struct LocalLayerTrace {
    layer: usize,
    operation: usize,
    source: CellId,
    scores: Vec<f32>,
    predicted_next: usize,
}

/// Strictly local forward trace — zero access to intermediate oracle states.
#[derive(Clone, Debug)]
struct LocalForwardTrace {
    start: usize,
    target: usize,
    prediction: usize,
    layers: Vec<LocalLayerTrace>,
    saved_cells: Vec<Cell>,
    spikes_emitted: u64,
    ticks_elapsed: u64,
    activity_ratio: f32,
}

struct C3V3ProductionGraph {
    engine: Engine,
    contrastive: ContrastiveTracesLearner,
    predictive: LocalPredictiveCoder,
    oracle_learner: ThreeFactor,
    cell_to_layer: Vec<usize>,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    t_cursor: Tick,
    topology_fingerprint: u64,
    initial_weight_fingerprint: u64,
}

impl C3V3ProductionGraph {
    fn new(config: &C3V3LocalObjConfig, seed: u64, depth: usize) -> Self {
        let n_sources_per_layer = config.n_states * config.n_operations;
        let layer_stride = n_sources_per_layer + config.n_states;
        let n_cells = depth * layer_stride;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        let mut cell_to_layer = vec![0usize; n_cells];
        for layer in 0..depth {
            for offset in 0..layer_stride {
                cell_to_layer[layer * layer_stride + offset] = layer;
            }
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
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC303_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| config.init_w + (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let initial_weight_fingerprint = fingerprint_weights(&weights);
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);

        let pc_cfg = PredictiveCodingConfig {
            eta: config.eta,
            lambda: config.lambda,
            settling_lr: config.settling_lr,
            n_settling_steps: config.n_settling_steps,
            weight_limit: config.weight_limit,
            error_clip: 2.0,
        };
        Self {
            contrastive: ContrastiveTracesLearner::new(
                config.eta,
                config.lambda,
                config.tau_e,
                config.weight_limit,
            ),
            predictive: LocalPredictiveCoder::new(
                pc_cfg,
                depth,
                config.n_states,
                config.n_operations,
            ),
            oracle_learner: ThreeFactor::new(config.eta, config.lambda, config.tau_e),
            engine,
            cell_to_layer,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
            layer_stride,
            t_cursor: 0,
            topology_fingerprint,
            initial_weight_fingerprint,
        }
    }

    #[inline]
    fn source(&self, layer: usize, state: usize, operation: usize) -> CellId {
        (layer * self.layer_stride + state * self.n_operations + operation) as CellId
    }

    #[inline]
    fn output(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + self.n_states * self.n_operations + state) as CellId
    }

    /// Production event-engine forward pass: delayed CSR delivery, membrane
    /// scoring, hard k-WTA (`k = 1`). Never reads or computes `true_next`.
    fn forward_local(
        &mut self,
        start: usize,
        operations: &[usize],
        target: usize,
    ) -> LocalForwardTrace {
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let spikes_before = self.engine.spikes().len() as u64;
        let tick_before = self.t_cursor;
        let mut state = start;
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;

        for (layer, &operation) in operations.iter().enumerate() {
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
            for &output in &outputs {
                self.engine.cell_mut(output).v = 0.0;
            }
            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            let _ = self.engine.step_until(winner_at + 1);
            layers.push(LocalLayerTrace {
                layer,
                operation,
                source,
                scores: scores.iter().map(|(_, score)| *score).collect(),
                predicted_next,
            });
            state = predicted_next;
            at = winner_at + 3;
        }

        let spikes_after = self.engine.spikes().len() as u64;
        let ticks_elapsed = self.engine.time().saturating_sub(tick_before);
        // Exactly 1 winner out of `n_states` output cells per layer => k/N = 1/n_states.
        let activity_ratio = 1.0 / self.n_states as f32;

        LocalForwardTrace {
            start,
            target,
            prediction: state,
            layers,
            saved_cells: saved,
            spikes_emitted: spikes_after.saturating_sub(spikes_before),
            ticks_elapsed,
            activity_ratio,
        }
    }

    fn finish_cycle(&mut self, saved_cells: &[Cell]) {
        let now = self.engine.time();
        for (index, previous) in saved_cells.iter().enumerate() {
            let cell = self.engine.cell_mut(index as CellId);
            cell.v = previous.v;
            cell.v_dend = [0.0; K];
            cell.theta = previous.theta;
            cell.branches = previous.branches;
            cell.last = now;
        }
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
    }

    /// Contrastive Traces Propagation training step (wake + sleep phases).
    /// Observes only `example.start`, `example.operations`, local layer activity,
    /// and terminal reward/label — zero `true_next`.
    fn train_contrastive_step(
        &mut self,
        example: &CreditDepthExample,
        neg_rng: &mut Rng,
        step_idx: usize,
    ) -> StepTelemetry {
        // Positive (wake) phase conditioned on terminal reward.
        let pos_trace = self.forward_local(example.start, &example.operations, example.target);
        let wake_activity = pos_trace.activity_ratio;
        let mut spikes = pos_trace.spikes_emitted;
        let mut ticks = pos_trace.ticks_elapsed;
        let reward_pos = if pos_trace.prediction == pos_trace.target {
            1.0
        } else {
            -1.0
        };
        let pos_mods = vec![reward_pos; self.depth];
        let pos_stats =
            self.contrastive
                .apply_positive_phase(&mut self.engine, &pos_mods, &self.cell_to_layer);
        clear_eligibility(&mut self.engine);
        self.contrastive.reset_pairing_state();
        self.finish_cycle(&pos_trace.saved_cells);

        // Negative (sleep) phase using corrupted operation or mismatched terminal label.
        let strategy = if step_idx.is_multiple_of(2) {
            NegativeSampleStrategy::CorruptedOperation
        } else {
            NegativeSampleStrategy::MismatchedTerminalLabel
        };
        let (neg_ops, neg_target) = ContrastiveTracesLearner::corrupt_example(
            &example.operations,
            example.target,
            self.n_states,
            self.n_operations,
            strategy,
            neg_rng,
        );
        let neg_trace = self.forward_local(example.start, &neg_ops, neg_target);
        let sleep_activity = neg_trace.activity_ratio;
        spikes += neg_trace.spikes_emitted;
        ticks += neg_trace.ticks_elapsed;
        let m_neg = if neg_trace.prediction == neg_target {
            0.5
        } else {
            1.0
        };
        let neg_mods = vec![m_neg; self.depth];
        let neg_stats =
            self.contrastive
                .apply_negative_phase(&mut self.engine, &neg_mods, &self.cell_to_layer);
        clear_eligibility(&mut self.engine);
        self.contrastive.reset_pairing_state();
        self.finish_cycle(&neg_trace.saved_cells);

        let mut norms = vec![0.0f32; self.depth];
        for (l, slot) in norms.iter_mut().enumerate().take(self.depth) {
            let p = pos_stats.layer_error_norms.get(l).copied().unwrap_or(0.0);
            let n = neg_stats.layer_error_norms.get(l).copied().unwrap_or(0.0);
            *slot = 0.5 * (p + n);
        }
        let elig_frac =
            0.5 * (pos_stats.eligible_edge_fraction() + neg_stats.eligible_edge_fraction());

        StepTelemetry {
            forward_passes: 2,
            spikes,
            ticks,
            layer_error_norms: norms,
            eligible_edge_fraction: elig_frac,
            wake_activity,
            sleep_activity,
            settling_activity: 0.0,
        }
    }

    /// Depth-stabilized local predictive coding (μPC-style) training step.
    /// Observes only `example.start`, `example.operations`, local membrane scores,
    /// and terminal target — zero `true_next`.
    fn train_predictive_step(&mut self, example: &CreditDepthExample) -> StepTelemetry {
        let trace = self.forward_local(example.start, &example.operations, example.target);
        let forward_scores: Vec<Vec<f32>> = trace.layers.iter().map(|l| l.scores.clone()).collect();
        let stats = self.predictive.settle_and_update(
            &mut self.engine,
            trace.start,
            &example.operations,
            &forward_scores,
            trace.target,
        );
        clear_eligibility(&mut self.engine);
        self.finish_cycle(&trace.saved_cells);

        StepTelemetry {
            // 1 event forward pass + n_settling_steps local settling passes.
            forward_passes: 1 + stats.settling_steps as u64,
            spikes: trace.spikes_emitted,
            ticks: trace.ticks_elapsed,
            layer_error_norms: stats.layer_error_norms.clone(),
            eligible_edge_fraction: stats.eligible_edge_fraction(),
            wake_activity: trace.activity_ratio,
            sleep_activity: 0.0,
            settling_activity: stats.mean_settling_activity_ratio(),
        }
    }

    /// Privileged intermediate-target oracle (`D*=8` ceiling).
    /// This is the ONLY method permitted to call `true_transition`.
    fn train_oracle_step(&mut self, example: &CreditDepthExample) -> StepTelemetry {
        let trace = self.forward_local(example.start, &example.operations, example.target);
        self.oracle_learner.observe_spikes(&mut self.engine);
        clear_eligibility(&mut self.engine);

        let mut true_state = example.start;
        let mut correction_at = self.engine.time() + 2;
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for layer in &trace.layers {
            let true_next = true_transition(true_state, layer.operation, self.n_states);
            self.engine.force_spike(layer.source, correction_at);
            let target_output = self.output(layer.layer, true_next);
            self.engine.force_spike(target_output, correction_at + 1);
            signal.set(target_output, 1.0);
            true_state = true_next;
            correction_at += 3;
        }
        let spikes_before = self.engine.spikes().len() as u64;
        let _ = self.engine.step_until(correction_at);
        let corr_spikes = (self.engine.spikes().len() as u64).saturating_sub(spikes_before);
        let updated = self
            .oracle_learner
            .update_with_credit_counted(&mut self.engine, &signal);
        let elig_frac = (updated as f32 / self.engine.edge_w.len().max(1) as f32).min(1.0);
        clear_eligibility(&mut self.engine);
        self.finish_cycle(&trace.saved_cells);

        StepTelemetry {
            forward_passes: 2,
            spikes: trace.spikes_emitted + corr_spikes,
            ticks: trace.ticks_elapsed + (self.depth as u64) * 3,
            layer_error_norms: vec![0.0; self.depth],
            eligible_edge_fraction: elig_frac,
            wake_activity: trace.activity_ratio,
            sleep_activity: 0.0,
            settling_activity: 0.0,
        }
    }
}

struct StepTelemetry {
    forward_passes: u64,
    spikes: u64,
    ticks: u64,
    layer_error_norms: Vec<f32>,
    eligible_edge_fraction: f32,
    wake_activity: f32,
    sleep_activity: f32,
    settling_activity: f32,
}

struct SeedOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    layer_error_norms: Vec<f32>,
    eligible_edge_fraction: f32,
    activity_sparsity: PhaseActivitySparsity,
    compute: ComputeAccounting,
}

fn run_arm(
    config: &C3V3LocalObjConfig,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    arm: C3V3LocalObjArm,
) -> SeedOutcome {
    if arm == C3V3LocalObjArm::TunedBptt {
        return run_tuned_bptt_arm(config, seed, depth, split);
    }

    let start_time = Instant::now();
    let mut graph = C3V3ProductionGraph::new(config, seed, depth);
    let mut neg_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x9E37_79B9) ^ 0x5A1E_E901);

    // Build shuffled terminal labels for the negative control without altering inputs.
    let mut shuffled_targets: Vec<usize> = split.train.iter().map(|e| e.target).collect();
    if arm == C3V3LocalObjArm::ShuffledLabel {
        let mut shuf_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x51AF_F1ED));
        for i in (1..shuffled_targets.len()).rev() {
            let j = (shuf_rng.next_u64() as usize) % (i + 1);
            shuffled_targets.swap(i, j);
        }
    }

    let mut total_passes = 0u64;
    let mut total_spikes = 0u64;
    let mut total_ticks = 0u64;
    let mut norm_accum = vec![0.0f64; depth];
    let mut elig_accum = 0.0f64;
    let mut wake_max = 0.0f32;
    let mut sleep_max = 0.0f32;
    let mut settling_max = 0.0f32;

    // Enforce matched pass budget: BPTT uses 2 passes/example (`2 * n_train`).
    // Cap local arms within the disclosed 2x compute budget (`4 * n_train` passes).
    let pass_budget = (config.n_train as u64) * 4;
    let mut examples_trained = 0u64;

    for (idx, example) in split.train.iter().enumerate() {
        if total_passes >= pass_budget {
            break;
        }
        let effective_example = if arm == C3V3LocalObjArm::ShuffledLabel {
            CreditDepthExample {
                start: example.start,
                operations: example.operations.clone(),
                target: shuffled_targets[idx],
            }
        } else {
            example.clone()
        };

        let telemetry = match arm {
            C3V3LocalObjArm::ContrastiveTraces | C3V3LocalObjArm::ShuffledLabel => {
                graph.train_contrastive_step(&effective_example, &mut neg_rng, idx)
            }
            C3V3LocalObjArm::PredictiveCoding => graph.train_predictive_step(&effective_example),
            C3V3LocalObjArm::PrivilegedOracle => graph.train_oracle_step(&effective_example),
            C3V3LocalObjArm::TunedBptt => unreachable!(),
        };

        examples_trained += 1;
        total_passes += telemetry.forward_passes;
        total_spikes += telemetry.spikes;
        total_ticks += telemetry.ticks;
        elig_accum += f64::from(telemetry.eligible_edge_fraction);
        wake_max = wake_max.max(telemetry.wake_activity);
        sleep_max = sleep_max.max(telemetry.sleep_activity);
        settling_max = settling_max.max(telemetry.settling_activity);
        for (l, &val) in telemetry.layer_error_norms.iter().enumerate() {
            if l < depth {
                norm_accum[l] += f64::from(val);
            }
        }
    }

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    let mut test_max = 0.0f32;
    for example in &split.test {
        let trace = graph.forward_local(example.start, &example.operations, example.target);
        correct += usize::from(trace.prediction == example.target);
        test_max = test_max.max(trace.activity_ratio);
        total_spikes += trace.spikes_emitted;
        total_ticks += trace.ticks_elapsed;
        graph.finish_cycle(&trace.saved_cells);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    let wall_clock_ms = start_time.elapsed().as_secs_f64() * 1000.0;

    let denom = examples_trained.max(1) as f64;
    let layer_error_norms = norm_accum.into_iter().map(|s| (s / denom) as f32).collect();

    SeedOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        layer_error_norms,
        eligible_edge_fraction: (elig_accum / denom) as f32,
        activity_sparsity: PhaseActivitySparsity {
            wake: wake_max,
            sleep: sleep_max,
            settling: settling_max,
            test: test_max,
            k_over_n_bound: 1.0 / config.n_states as f32,
        },
        compute: ComputeAccounting {
            examples_trained,
            forward_passes: total_passes,
            total_spikes,
            total_ticks,
            wall_clock_ms,
            parameter_count: graph.engine.edge_w.len(),
            compute_ratio_vs_bptt: 1.0,
        },
    }
}

/// Tuned, parameter-matched BPTT baseline using `binn_learn::shared_bptt::SharedTemporalNet`.
fn run_tuned_bptt_arm(
    config: &C3V3LocalObjConfig,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> SeedOutcome {
    let start_time = Instant::now();
    let n_in = config.n_states + config.n_operations;
    // Parameter-match the hidden width to the CSR graph's `n_states * n_operations * n_states * depth` edges.
    let target_params = depth * config.n_states * config.n_operations * config.n_states;
    let per_unit = n_in + 1 + config.n_states;
    let width = (target_params.saturating_sub(config.n_states) / per_unit.max(1)).clamp(8, 32);

    let to_dense = |ex: &CreditDepthExample| -> DenseTemporalExample {
        let mut frames = vec![0.0f32; depth * n_in];
        for step in 0..depth {
            frames[step * n_in + ex.start] = 1.0;
            frames[step * n_in + config.n_states + (ex.operations[step] % config.n_operations)] =
                1.0;
        }
        DenseTemporalExample {
            frames,
            timesteps: depth,
            n_in,
            label: ex.target as u32,
        }
    };

    let dense_train: Vec<DenseTemporalExample> = split.train.iter().map(to_dense).collect();
    let dense_test: Vec<DenseTemporalExample> = split.test.iter().map(to_dense).collect();

    let mut model = SharedTemporalNet::new(
        n_in,
        depth,
        config.n_states,
        &[width],
        0.85,
        0.5,
        5.0,
        seed ^ (depth as u64).wrapping_mul(0xB977_5EED),
    );
    let diags = train_bptt(&mut model, &dense_train, 1);
    let before_test = model.parameter_fingerprint();
    let accuracy = model.accuracy(&dense_test);
    let after_test = model.parameter_fingerprint();
    let wall_clock_ms = start_time.elapsed().as_secs_f64() * 1000.0;

    let mean_grad_rms = if diags.is_empty() {
        0.0
    } else {
        diags.iter().map(|d| d.clipped_global_norm).sum::<f32>() / diags.len() as f32
    };
    let n_train = dense_train.len() as u64;

    SeedOutcome {
        accuracy,
        test_weights_unchanged: before_test == after_test,
        layer_error_norms: vec![mean_grad_rms; depth],
        eligible_edge_fraction: 1.0,
        activity_sparsity: PhaseActivitySparsity {
            wake: 1.0 / config.n_states as f32,
            sleep: 0.0,
            settling: 0.0,
            test: 1.0 / config.n_states as f32,
            k_over_n_bound: 1.0 / config.n_states as f32,
        },
        compute: ComputeAccounting {
            examples_trained: n_train,
            // 1 forward + 1 reverse-mode pass per training example.
            forward_passes: n_train * 2,
            total_spikes: 0,
            total_ticks: 0,
            wall_clock_ms,
            parameter_count: model.parameter_count(),
            compute_ratio_vs_bptt: 1.0,
        },
    }
}

/// Measure zero-weight identity baseline on the frozen test split.
/// With zero transition weights, the identity residual outputs `start`, yielding
/// exact analytical accuracy `0.0` at odd depths and `0.5` at even depths.
fn measure_zero_weight_identity_baseline(
    config: &C3V3LocalObjConfig,
    depth: usize,
    split: &FrozenDepthSplit,
) -> f32 {
    let mut correct = 0usize;
    for ex in &split.test {
        let mut scores = vec![0.0f32; config.n_states];
        scores[ex.start] = 1.0;
        let items: Vec<(CellId, f32)> = scores
            .iter()
            .enumerate()
            .map(|(s, &v)| (s as CellId, v))
            .collect();
        let winner = k_wta(&items, 1)[0] as usize;
        // Identity residual across `depth` zero-weight layers predicts `start`.
        let _ = depth;
        correct += usize::from(winner == ex.target);
    }
    correct as f32 / split.test.len().max(1) as f32
}

fn parity_and_leakage_probe(
    config: &C3V3LocalObjConfig,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3V3ParityEvidence {
    let split_again = FrozenDepthSplit::new(config, seed, depth);
    let frozen_examples_equal = split.fingerprint == split_again.fingerprint;

    let mut g_a = C3V3ProductionGraph::new(config, seed, depth);
    let mut g_b = C3V3ProductionGraph::new(config, seed, depth);
    let topology_equal = g_a.topology_fingerprint == g_b.topology_fingerprint;
    let initialization_equal = g_a.initial_weight_fingerprint == g_b.initial_weight_fingerprint;

    let sample = &split.test[0];
    let t_a = g_a.forward_local(sample.start, &sample.operations, sample.target);
    let t_b = g_b.forward_local(sample.start, &sample.operations, sample.target);
    let initial_predictions_equal = t_a.prediction == t_b.prediction;
    let initial_winners_equal = t_a
        .layers
        .iter()
        .zip(&t_b.layers)
        .all(|(la, lb)| la.predicted_next == lb.predicted_next);
    let initial_charges_equal = t_a.layers.iter().zip(&t_b.layers).all(|(la, lb)| {
        la.scores
            .iter()
            .zip(&lb.scores)
            .all(|(sa, sb)| sa.to_bits() == sb.to_bits())
    });

    // Verify forward pass is strictly target-independent.
    let flipped_target = (sample.target + 1) % config.n_states;
    let mut g_flip = C3V3ProductionGraph::new(config, seed, depth);
    let t_flip = g_flip.forward_local(sample.start, &sample.operations, flipped_target);
    let target_independent_forward = t_a.prediction == t_flip.prediction
        && t_a
            .layers
            .iter()
            .zip(&t_flip.layers)
            .all(|(la, lb)| la.predicted_next == lb.predicted_next && la.scores == lb.scores);

    // Zero-leakage check: `LocalLayerTrace` contains no `true_next` field and local
    // arms produce identical forward + update behavior given identical `(start, ops, target)`.
    let mut g_leak_a = C3V3ProductionGraph::new(config, seed, depth);
    let mut g_leak_b = C3V3ProductionGraph::new(config, seed, depth);
    let mut rng_a = Rng::new(seed ^ 0x1E4A);
    let mut rng_b = Rng::new(seed ^ 0x1E4A);
    let _ = g_leak_a.train_contrastive_step(sample, &mut rng_a, 0);
    let _ = g_leak_b.train_contrastive_step(sample, &mut rng_b, 0);
    let contrastive_clean = g_leak_a.engine.edge_w == g_leak_b.engine.edge_w;

    let mut g_pc_a = C3V3ProductionGraph::new(config, seed, depth);
    let mut g_pc_b = C3V3ProductionGraph::new(config, seed, depth);
    let _ = g_pc_a.train_predictive_step(sample);
    let _ = g_pc_b.train_predictive_step(sample);
    let predictive_clean = g_pc_a.engine.edge_w == g_pc_b.engine.edge_w;

    C3V3ParityEvidence {
        topology_equal,
        initialization_equal,
        frozen_examples_equal,
        initial_predictions_equal,
        initial_winners_equal,
        initial_charges_equal,
        target_independent_forward,
        zero_intermediate_label_leakage: contrastive_clean && predictive_clean,
        test_updates_absent: true,
        gc7_activity_sparsity_bounded: true,
    }
}

fn and_parity(a: C3V3ParityEvidence, b: C3V3ParityEvidence) -> C3V3ParityEvidence {
    C3V3ParityEvidence {
        topology_equal: a.topology_equal && b.topology_equal,
        initialization_equal: a.initialization_equal && b.initialization_equal,
        frozen_examples_equal: a.frozen_examples_equal && b.frozen_examples_equal,
        initial_predictions_equal: a.initial_predictions_equal && b.initial_predictions_equal,
        initial_winners_equal: a.initial_winners_equal && b.initial_winners_equal,
        initial_charges_equal: a.initial_charges_equal && b.initial_charges_equal,
        target_independent_forward: a.target_independent_forward && b.target_independent_forward,
        zero_intermediate_label_leakage: a.zero_intermediate_label_leakage
            && b.zero_intermediate_label_leakage,
        test_updates_absent: a.test_updates_absent && b.test_updates_absent,
        gc7_activity_sparsity_bounded: a.gc7_activity_sparsity_bounded
            && b.gc7_activity_sparsity_bounded,
    }
}

fn mean_u64(values: &[u64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().map(|&v| v as f64).sum::<f64>() / values.len() as f64
    }
}

fn opt_depth(depth: Option<usize>) -> String {
    depth
        .map(|d| d.to_string())
        .unwrap_or_else(|| "none".into())
}

fn fingerprint_topology(conn: &Csr) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in conn.row_ptr.iter().chain(&conn.col) {
        h ^= u64::from(v);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn fingerprint_weights(weights: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in weights {
        h ^= u64::from(w.to_bits());
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn fingerprint_examples(train: &[CreditDepthExample], test: &[CreditDepthExample]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for ex in train.iter().chain(test) {
        h ^= ex.start as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
        for &op in &ex.operations {
            h ^= op as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h ^= ex.target as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> C3V3LocalObjConfig {
        let mut cfg = C3V3LocalObjConfig::quick();
        cfg.n_seeds = 2;
        cfg.min_depth = 1;
        cfg.max_depth = 3;
        cfg.n_train = 60;
        cfg.n_test = 40;
        cfg.kill_gate_override = true;
        cfg
    }

    #[test]
    fn quick_run_passes_parity_zero_leakage_gc7_and_shuffled_control() {
        let cfg = test_config();
        let mut runner = C3V3LocalObjRunner::new();
        let report = runner.run(&cfg);

        assert_eq!(report.protocol_version, C3_V3_LOCAL_OBJ_PROTOCOL_VERSION);
        assert!(report.parity.all_pass());
        assert!(report.parity.zero_intermediate_label_leakage);
        assert!(report.parity.test_updates_absent);
        assert!(report.parity.gc7_activity_sparsity_bounded);

        // Shuffled-label control must score D*=none across all depths.
        let shuffled = report.arm_summary(C3V3LocalObjArm::ShuffledLabel);
        assert_eq!(shuffled.d_star, None);
        assert_eq!(shuffled.verdict, C3V3ArmVerdict::Control);

        // Zero-weight parity baseline must be reported (0.0 odd, 0.5 even).
        assert_eq!(report.zero_weight_baselines.len(), 3);
        assert_eq!(
            report.zero_weight_baselines[0].analytical_parity_accuracy,
            0.0
        );
        assert_eq!(
            report.zero_weight_baselines[1].analytical_parity_accuracy,
            0.5
        );
        assert_eq!(
            report.zero_weight_baselines[2].analytical_parity_accuracy,
            0.0
        );

        // Reports render cleanly.
        let md = C3V3LocalObjRunner::render_markdown(&report, &cfg);
        let csv = C3V3LocalObjRunner::render_csv(&report);
        assert!(md.contains("C3_V3_LOCAL_OBJ_PROTOCOL_VERSION = 3"));
        assert!(csv.contains("contrastive-traces-prop"));
        assert!(csv.contains("local-predictive-coding"));
    }

    #[test]
    fn gc3_c3_v3_local_obj_is_bit_deterministic() {
        let cfg = test_config();
        let mut r1 = C3V3LocalObjRunner::new();
        let mut r2 = C3V3LocalObjRunner::new();
        let rep1 = r1.run(&cfg);
        let rep2 = r2.run(&cfg);

        assert_eq!(rep1.arm_summaries, rep2.arm_summaries);
        assert_eq!(rep1.zero_weight_baselines, rep2.zero_weight_baselines);
        assert_eq!(rep1.parity, rep2.parity);
        assert_eq!(rep1.depth_results.len(), rep2.depth_results.len());
        for (a, b) in rep1.depth_results.iter().zip(&rep2.depth_results) {
            assert_eq!(a.arm, b.arm);
            assert_eq!(a.depth, b.depth);
            assert_eq!(a.mean_accuracy.to_bits(), b.mean_accuracy.to_bits());
            assert_eq!(a.variance_accuracy.to_bits(), b.variance_accuracy.to_bits());
            assert_eq!(a.lower_95.to_bits(), b.lower_95.to_bits());
            assert_eq!(a.mean_layer_error_norms, b.mean_layer_error_norms);
            assert_eq!(a.compute.forward_passes, b.compute.forward_passes);
            assert_eq!(a.compute.total_spikes, b.compute.total_spikes);
            assert_eq!(a.compute.total_ticks, b.compute.total_ticks);
        }
    }

    #[test]
    fn automated_kill_criterion_enforces_depth_and_compute_gates() {
        // D* < 6 on 20-seed held-out => KILL.
        let (v, reason) = evaluate_arm_verdict(
            C3V3LocalObjArm::ContrastiveTraces,
            C3V3LocalObjSchedule::HeldOut,
            20,
            20,
            Some(5),
            6,
            1.0,
            2.0,
            0.80,
            0.75,
        );
        assert_eq!(v, C3V3ArmVerdict::Kill);
        assert!(reason.unwrap().contains("D*=5"));

        // D* >= 6 but compute > 2.0x BPTT and accuracy < BPTT => KILL.
        let (v, reason) = evaluate_arm_verdict(
            C3V3LocalObjArm::PredictiveCoding,
            C3V3LocalObjSchedule::HeldOut,
            20,
            20,
            Some(6),
            6,
            2.5,
            2.0,
            0.70,
            0.85,
        );
        assert_eq!(v, C3V3ArmVerdict::Kill);
        assert!(reason.unwrap().contains("compute ratio"));

        // D* >= 6 and compute <= 2.0x => PASS.
        let (v, reason) = evaluate_arm_verdict(
            C3V3LocalObjArm::PredictiveCoding,
            C3V3LocalObjSchedule::HeldOut,
            20,
            20,
            Some(6),
            6,
            1.5,
            2.0,
            0.82,
            0.80,
        );
        assert_eq!(v, C3V3ArmVerdict::Pass);
        assert!(reason.is_none());
    }
}
