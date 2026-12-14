//! Production-faithful C3 v3 credit-depth harness: annealed soft-to-hard k-WTA
//! curriculum with subthreshold `CandidateSpike` eligibility.
//!
//! Separate successor protocol (`c3v3-`, version 3). Canonical C3 v2 (`c3v2-`)
//! and frozen H0 v3 (`binn-hybrid-h0-v3-caedeec1a47475a5`) remain immutable.

use std::collections::BTreeMap;

use binn_areas::{boundary_below, k_wta, soft_k_wta, WtaAnnealer};
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, DEFAULT_TAU_M, K, THETA_REST};
use binn_learn::{
    margin_weight, stdp_surrogate, train_bptt_sgd, CandidateSpike, CreditSignal,
    DenseTemporalExample, Eligibility, Modulators, PostSynapticCredit, RunningMeanBaseline,
    SharedTemporalNet, ThreeFactor, DEFAULT_MATCHED_BETA,
};

use crate::c3_v3_config::{C3V3Arm, C3V3Config, C3_V3_PROTOCOL_VERSION};
use crate::runner::{clear_eligibility, mean_var};
use crate::runner_c3_v2::{C3V2ParityEvidence, C3_V2_MATCHED_GRADIENT_REFERENCE};

const CONFIDENCE_Z: f32 = 1.96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V3Verdict {
    Pilot,
    Pass,
    Kill,
}

impl C3V3Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Pass => "PASS",
            Self::Kill => "KILL",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3DepthResult {
    pub arm: C3V3Arm,
    pub depth: usize,
    pub best_learning_rate: f32,
    pub train_examples: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub lower_95: f32,
    pub activity_sparsity_ratio: f32,
    pub seed_accuracies: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ArmResult {
    pub arm: C3V3Arm,
    pub config_hash: String,
    pub d_star: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3MechanismSummary {
    pub depth: usize,
    pub hard_eligibility_nonzero_fraction: f32,
    pub annealed_eligibility_nonzero_fraction: f32,
    pub hard_target_energy_on_eligible_edges: f32,
    pub annealed_target_energy_on_eligible_edges: f32,
    pub activity_sparsity_ratio: f32,
    pub candidate_spikes_zero_engine_spikes: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3Report {
    pub protocol_version: u64,
    pub verdict: C3V3Verdict,
    pub kill_reason: Option<String>,
    pub depth_results: Vec<C3V3DepthResult>,
    pub arm_results: Vec<C3V3ArmResult>,
    pub mechanisms: Vec<C3V3MechanismSummary>,
    pub parity: C3V2ParityEvidence,
    pub candidate_spikes_zero_engine_spikes: bool,
    pub max_activity_sparsity_ratio: f32,
}

impl C3V3Report {
    pub fn arm_result(&self, arm: C3V3Arm) -> &C3V3ArmResult {
        self.arm_results
            .iter()
            .find(|result| result.arm == arm)
            .expect("C3 v3 arm result missing")
    }
}

#[derive(Default)]
pub struct C3V3Runner;

impl C3V3Runner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &C3V3Config) -> C3V3Report {
        assert!(
            config.kill_gate_override,
            "C3V3Runner requires explicit kill_gate_override"
        );
        assert!(config.min_depth >= 1);
        assert!(config.max_depth >= config.min_depth);
        assert!(!config.learning_rates.is_empty());
        assert_eq!(
            config.n_operations, 2,
            "credit-depth task oracle currently has two operations"
        );

        let mut depth_results = Vec::new();
        let mut mechanisms = Vec::new();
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
        let mut all_candidate_zero_spikes = true;
        let mut max_activity_ratio = 0.0f32;
        let seeds = config.seeds();

        for depth in config.min_depth..=config.max_depth {
            let mut per_arm_lr: BTreeMap<(C3V3Arm, u32), (Vec<f32>, Vec<f32>)> = BTreeMap::new();
            let mut hard_elig_vals = Vec::with_capacity(seeds.len());
            let mut annealed_elig_vals = Vec::with_capacity(seeds.len());
            let mut hard_energy_vals = Vec::with_capacity(seeds.len());
            let mut annealed_energy_vals = Vec::with_capacity(seeds.len());
            let mut mech_activity_vals = Vec::with_capacity(seeds.len());
            let mut depth_zero_spikes = true;

            for &seed in &seeds {
                let frozen = FrozenDepthSplit::new(config, seed, depth);
                let probe = parity_probe(config, seed, depth, &frozen);
                parity = and_parity(parity, probe);

                let mech = measure_depth_mechanism(config, seed, depth, &frozen);
                hard_elig_vals.push(mech.hard_eligibility_nonzero_fraction);
                annealed_elig_vals.push(mech.annealed_eligibility_nonzero_fraction);
                hard_energy_vals.push(mech.hard_target_energy_on_eligible_edges);
                annealed_energy_vals.push(mech.annealed_target_energy_on_eligible_edges);
                mech_activity_vals.push(mech.activity_sparsity_ratio);
                depth_zero_spikes &= mech.candidate_spikes_zero_engine_spikes;
                all_candidate_zero_spikes &= mech.candidate_spikes_zero_engine_spikes;
                max_activity_ratio = max_activity_ratio.max(mech.activity_sparsity_ratio);

                for &lr in &config.learning_rates {
                    for arm in C3V3Arm::ALL {
                        let outcome = run_arm(config, seed, depth, lr, &frozen, arm);
                        parity.test_updates_absent &= outcome.test_weights_unchanged;
                        all_candidate_zero_spikes &= outcome.candidate_spikes_zero_engine_spikes;
                        max_activity_ratio =
                            max_activity_ratio.max(outcome.activity_sparsity_ratio);
                        let entry = per_arm_lr.entry((arm, lr.to_bits())).or_default();
                        entry.0.push(outcome.accuracy);
                        entry.1.push(outcome.activity_sparsity_ratio);
                    }
                }
            }

            mechanisms.push(C3V3MechanismSummary {
                depth,
                hard_eligibility_nonzero_fraction: mean_slice(&hard_elig_vals),
                annealed_eligibility_nonzero_fraction: mean_slice(&annealed_elig_vals),
                hard_target_energy_on_eligible_edges: mean_slice(&hard_energy_vals),
                annealed_target_energy_on_eligible_edges: mean_slice(&annealed_energy_vals),
                activity_sparsity_ratio: mean_slice(&mech_activity_vals),
                candidate_spikes_zero_engine_spikes: depth_zero_spikes,
            });

            for arm in C3V3Arm::ALL {
                let best = config
                    .learning_rates
                    .iter()
                    .map(|&lr| {
                        let (values, ratios) = per_arm_lr
                            .get(&(arm, lr.to_bits()))
                            .expect("arm/lr accumulator");
                        let (mean_acc, var_acc) = mean_var(values);
                        let lower_95 = lower_95_bound(mean_acc, var_acc, values.len());
                        (
                            lr,
                            mean_acc,
                            var_acc,
                            lower_95,
                            mean_slice(ratios),
                            values.clone(),
                        )
                    })
                    .max_by(|left, right| {
                        left.3
                            .total_cmp(&right.3)
                            .then_with(|| left.1.total_cmp(&right.1))
                    })
                    .expect("at least one learning rate");

                depth_results.push(C3V3DepthResult {
                    arm,
                    depth,
                    best_learning_rate: best.0,
                    train_examples: config.n_train,
                    mean_accuracy: best.1,
                    variance_accuracy: best.2,
                    lower_95: best.3,
                    activity_sparsity_ratio: best.4,
                    seed_accuracies: best.5,
                });
            }
        }

        assert!(
            parity.all_pass(),
            "C3 v3 forward-parity contract failed: {parity:?}"
        );
        assert!(
            all_candidate_zero_spikes,
            "GC7 violation: CandidateSpike emitted extra spikes into engine spike log"
        );
        let k_over_n = 1.0 / config.n_states as f32;
        assert!(
            max_activity_ratio <= k_over_n + 1e-6,
            "GC7 violation: activity ratio {max_activity_ratio} exceeded k/N = {k_over_n}"
        );

        let arm_results: Vec<C3V3ArmResult> = C3V3Arm::ALL
            .into_iter()
            .map(|arm| {
                let d_star = depth_results
                    .iter()
                    .filter(|result| result.arm == arm && result.lower_95 >= config.accuracy_floor)
                    .map(|result| result.depth)
                    .max();
                C3V3ArmResult {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                }
            })
            .collect();

        let (verdict, kill_reason) = evaluate_verdict(config, &arm_results, &mechanisms);

        C3V3Report {
            protocol_version: C3_V3_PROTOCOL_VERSION,
            verdict,
            kill_reason,
            depth_results,
            arm_results,
            mechanisms,
            parity,
            candidate_spikes_zero_engine_spikes: all_candidate_zero_spikes,
            max_activity_sparsity_ratio: max_activity_ratio,
        }
    }

    pub fn render_markdown(report: &C3V3Report, config: &C3V3Config) -> String {
        let mut md = String::new();
        md.push_str(
            "# C3 v3 — annealed soft-to-hard k-WTA curriculum with subthreshold eligibility\n\n",
        );
        md.push_str(
            "**Exploratory successor preregistration.** Canonical C1 protocol-v2 \
             hash `c1-118207fbc3eaba53` remains a FAIL, frozen H0 v3 \
             (`binn-hybrid-h0-v3-caedeec1a47475a5`) remains `HYBRID_NO_GO`, and \
             canonical C3 v2 (`c3v2-`) remains immutable and untouched.\n\n",
        );
        md.push_str(&format!(
            "- protocol version: {}\n\
             - verdict: **{}**\n\
             - seeds: {}\n\
             - depth: {}..={}\n\
             - train/test per depth×seed: {}/{}\n\
             - learning-rate grid: {:?}\n\
             - annealing schedule: `t_start={:.2} -> t_end={:.2}` (hard k-WTA on final {:.0}% of training and all test)\n\
             - subthreshold eligibility: `margin_sigma={:.2}`, `candidate_scale={:.2}`\n\
             - D* accuracy floor (lower 95% CI): {:.3}\n\
             - production forward parity: **{}**\n\
             - GC7 max firing activity ratio: {:.4} (bound `k/N = {:.4}`)\n\
             - GC7 zero extra engine spikes from `CandidateSpike`: **{}**\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.n_train,
            config.n_test,
            config.learning_rates,
            config.t_start,
            config.t_end,
            config.hard_final_stage_fraction * 100.0,
            config.margin_sigma,
            config.candidate_scale,
            config.accuracy_floor,
            if report.parity.all_pass() {
                "PASS"
            } else {
                "FAIL"
            },
            report.max_activity_sparsity_ratio,
            1.0 / config.n_states as f32,
            report.candidate_spikes_zero_engine_spikes,
        ));
        if let Some(reason) = &report.kill_reason {
            md.push_str(&format!(
                "> Automated kill criterion triggered: {reason}\n\n"
            ));
        }
        if report.verdict == C3V3Verdict::Pilot {
            md.push_str(
                "> PILOT only: development seeds validate mechanics and cannot support a scientific D* claim.\n\n",
            );
        }

        md.push_str("## Zero-weight parity baseline disclosure\n\n");
        md.push_str(
            "For the 4-state modular credit-depth task with zero-initialized transition weights, \
             the deterministic zero-weight parity baseline scores **0.0000** on odd depths and \
             **0.5000** on even depths (uniform chance is `0.2500`).\n\n",
        );

        md.push_str("## Arm hashes and D* (lower 95% bound >= 0.650)\n\n");
        md.push_str("| arm | hash | D* |\n|---|---|---:|\n");
        for result in &report.arm_results {
            md.push_str(&format!(
                "| `{}` | `{}` | {} |\n",
                result.arm.as_str(),
                result.config_hash,
                opt_depth(result.d_star)
            ));
        }

        md.push_str("\n## Accuracy, spread, and budget by depth\n\n");
        md.push_str(
            "| depth | arm | best lr | budget | mean | variance | lower 95% | activity ratio |\n\
             |---:|---|---:|---:|---:|---:|---:|---:|\n",
        );
        for result in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {} | {:.4} | {:.6} | {:.4} | {:.4} |\n",
                result.depth,
                result.arm.as_str(),
                result.best_learning_rate,
                result.train_examples,
                result.mean_accuracy,
                result.variance_accuracy,
                result.lower_95,
                result.activity_sparsity_ratio,
            ));
        }

        md.push_str("\n## Mechanistic eligibility diagnostics\n\n");
        md.push_str(
            "| depth | hard elig support | annealed+candidate elig support | hard target energy | annealed+candidate target energy | activity ratio | zero extra spikes |\n\
             |---:|---:|---:|---:|---:|---:|---|\n",
        );
        for mech in &report.mechanisms {
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} |\n",
                mech.depth,
                mech.hard_eligibility_nonzero_fraction,
                mech.annealed_eligibility_nonzero_fraction,
                mech.hard_target_energy_on_eligible_edges,
                mech.annealed_target_energy_on_eligible_edges,
                mech.activity_sparsity_ratio,
                mech.candidate_spikes_zero_engine_spikes,
            ));
        }

        md.push_str(
            "\n## Forward and leakage contract (`C3V2ParityEvidence`)\n\n\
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

        md.push_str(&format!(
            "\n## Reference labels\n\n\
             - Matched-forward oracle reference: `{C3_V2_MATCHED_GRADIENT_REFERENCE}`\n\
             - Matched-budget BPTT reference: `binn_learn::shared_bptt::SharedTemporalNet` (`train_bptt_sgd`)\n\
             - Shuffled-label negative control: shifted terminal target `(target + 1) % n_states` tuned on identical LR/budget grid.\n"
        ));
        md
    }
}

fn evaluate_verdict(
    config: &C3V3Config,
    arm_results: &[C3V3ArmResult],
    mechanisms: &[C3V3MechanismSummary],
) -> (C3V3Verdict, Option<String>) {
    if config.quick || config.n_seeds < config.scientific_n_seeds {
        return (C3V3Verdict::Pilot, None);
    }
    let local_d_star = arm_results
        .iter()
        .find(|r| r.arm == C3V3Arm::AnnealedSubthresholdLocal)
        .and_then(|r| r.d_star)
        .unwrap_or(0);
    if local_d_star < config.kill_min_d_star {
        return (
            C3V3Verdict::Kill,
            Some(format!(
                "20-seed annealed-subthreshold-local D* = {} < {} (at lower-95 >= {:.3})",
                if local_d_star == 0 {
                    "none".to_string()
                } else {
                    local_d_star.to_string()
                },
                config.kill_min_d_star,
                config.accuracy_floor
            )),
        );
    }
    if let Some(depth6) = mechanisms.iter().find(|m| m.depth == 6) {
        if depth6.annealed_eligibility_nonzero_fraction < config.kill_min_elig_support_depth6 {
            return (
                C3V3Verdict::Kill,
                Some(format!(
                    "depth-6 eligibility_nonzero_fraction = {:.4} < {:.2}",
                    depth6.annealed_eligibility_nonzero_fraction,
                    config.kill_min_elig_support_depth6
                )),
            );
        }
    }
    (C3V3Verdict::Pass, None)
}

#[derive(Clone, Debug)]
struct FrozenDepthSplit {
    train: Vec<CreditDepthExample>,
    test: Vec<CreditDepthExample>,
    fingerprint: u64,
}

impl FrozenDepthSplit {
    fn new(config: &C3V3Config, seed: u64, depth: usize) -> Self {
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

struct C3V3ProductionGraph {
    engine: Engine,
    learner: ThreeFactor,
    baseline: RunningMeanBaseline,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    t_cursor: Tick,
    margin_sigma: f32,
    candidate_scale: f32,
    topology_fingerprint: u64,
    initial_weight_fingerprint: u64,
}

impl C3V3ProductionGraph {
    fn new(config: &C3V3Config, seed: u64, depth: usize, lr: f32) -> Self {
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
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F3_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| config.init_w + (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let initial_weight_fingerprint = fingerprint_weights(&weights);
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        Self {
            learner: ThreeFactor::new(lr, config.lambda, config.tau_e),
            baseline: RunningMeanBaseline::new(),
            engine,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
            layer_stride,
            t_cursor: 0,
            margin_sigma: config.margin_sigma,
            candidate_scale: config.candidate_scale,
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

    fn forward(
        &mut self,
        example: &CreditDepthExample,
        temperature: f32,
        trial_seed: u64,
        queue_candidates: bool,
    ) -> DepthTrace {
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let mut state = example.start;
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;
        let mut zero_extra_spikes = true;
        let mut total_winners = 0usize;
        let mut total_competitors = 0usize;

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

            // Deterministic GC3-compliant selection: annealed soft_k_wta when T > 0,
            // hard deterministic k_wta when T <= 0 (final training stage & all tests).
            let winners = if temperature > 0.0 {
                let layer_seed = trial_seed ^ ((layer as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                soft_k_wta(&scores, 1, temperature, layer_seed)
            } else {
                k_wta(&scores, 1)
            };
            let winner = winners[0];
            total_winners += winners.len();
            total_competitors += scores.len();

            let predicted_next =
                (winner as usize) - (layer * self.layer_stride + self.n_states * self.n_operations);
            let true_next = true_transition(state, operation, self.n_states);

            for &output in &outputs {
                self.engine.cell_mut(output).v = 0.0;
            }
            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            let _ = self.engine.step_until(winner_at + 1);

            if queue_candidates {
                let v_boundary = boundary_below(&scores, &winners);
                let spikes_before = self.engine.spikes().len();
                let dt = (winner_at - at) as f32;
                let candidates: Vec<CandidateSpike> = scores
                    .iter()
                    .filter(|&&(cell, _)| cell != winner)
                    .map(|&(cell, score)| {
                        let m_weight = margin_weight(score, v_boundary, self.margin_sigma);
                        let surr = stdp_surrogate(dt, score, v_boundary, 1.0);
                        let combined = if m_weight > 0.0 {
                            self.candidate_scale * m_weight
                        } else {
                            self.candidate_scale * surr.abs()
                        };
                        CandidateSpike {
                            cell,
                            t: winner_at,
                            scale: combined,
                        }
                    })
                    .collect();
                let _ = self.learner.queue_candidate_spikes(candidates);
                let spikes_after = self.engine.spikes().len();
                zero_extra_spikes &= spikes_before == spikes_after;
            }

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
        let activity_sparsity_ratio = total_winners as f32 / total_competitors.max(1) as f32;
        DepthTrace {
            target: example.target,
            prediction: state,
            layers,
            saved_cells: saved,
            activity_sparsity_ratio,
            candidate_spikes_zero_engine_spikes: zero_extra_spikes,
        }
    }

    fn learn_and_finish(&mut self, trace: DepthTrace, arm: C3V3Arm, train: bool) -> u64 {
        let mut applications = 0u64;
        if train {
            let effective_target = if arm == C3V3Arm::ShuffledLabelControl {
                (trace.target + 1) % self.n_states
            } else {
                trace.target
            };
            let reward = if trace.prediction == effective_target {
                1.0
            } else {
                -1.0
            };
            match arm {
                C3V3Arm::AnnealedSubthresholdLocal
                | C3V3Arm::HardWtaLocalBaseline
                | C3V3Arm::ShuffledLabelControl => {
                    let signal = self.eprop_credit(&trace, effective_target);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                }
                C3V3Arm::AnnealedSubthresholdRpe => {
                    let advantage = self.baseline.advantage_and_observe(reward);
                    applications = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(advantage));
                }
                C3V3Arm::MatchedForwardOracle => {
                    self.learner.observe_spikes(&mut self.engine);
                }
                C3V3Arm::MatchedBudgetBptt => unreachable!("BPTT uses SharedTemporalNet"),
            }
            clear_eligibility(&mut self.engine);

            // Identical post-forward oracle correction pulses for every production arm.
            // Only the matched-forward oracle reference learns from them.
            let mut correction_at = self.engine.time() + 2;
            for layer in &trace.layers {
                self.engine.force_spike(layer.source, correction_at);
                let target_output = self.output(layer.layer, layer.true_next);
                self.engine.force_spike(target_output, correction_at + 1);
                correction_at += 3;
            }
            let _ = self.engine.step_until(correction_at);
            if arm == C3V3Arm::MatchedForwardOracle {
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
        } else {
            self.learner.observe_spikes(&mut self.engine);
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

    fn terminal_error(&self, trace: &DepthTrace, target: usize) -> Vec<f32> {
        let final_layer = trace.layers.last().expect("depth >= 1");
        let probabilities = softmax(&final_layer.scores);
        probabilities
            .into_iter()
            .enumerate()
            .map(|(state, probability)| f32::from(state == target) - probability)
            .collect()
    }

    fn eprop_credit(&self, trace: &DepthTrace, target: usize) -> PostSynapticCredit {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace, target);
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

    fn capture_eligibility(&mut self) -> Vec<f32> {
        self.learner.observe_spikes(&mut self.engine);
        let now = self.engine.time();
        Eligibility::new(self.learner.tau_e)
            .decay_all_to(self.engine.syn.as_mut_slice_keeping_delays(), now);
        self.engine
            .syn
            .as_slice()
            .iter()
            .map(|synapse| synapse.eligibility)
            .collect()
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
    activity_sparsity_ratio: f32,
    candidate_spikes_zero_engine_spikes: bool,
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
    activity_sparsity_ratio: f32,
    candidate_spikes_zero_engine_spikes: bool,
}

fn training_temperature(
    config: &C3V3Config,
    annealer: &WtaAnnealer,
    step: usize,
    total_steps: usize,
) -> f32 {
    if total_steps <= 1 {
        return 0.0;
    }
    let hard_start = ((1.0 - config.hard_final_stage_fraction.clamp(0.0, 1.0)) * total_steps as f32)
        .round() as usize;
    if step >= hard_start {
        0.0
    } else {
        annealer.temperature_at(step)
    }
}

fn run_arm(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    lr: f32,
    split: &FrozenDepthSplit,
    arm: C3V3Arm,
) -> ArmOutcome {
    if arm == C3V3Arm::MatchedBudgetBptt {
        return run_matched_bptt_arm(config, seed, depth, lr, split);
    }

    let mut graph = C3V3ProductionGraph::new(config, seed, depth, lr);
    let total_steps = split.train.len();
    let hard_start = ((1.0 - config.hard_final_stage_fraction.clamp(0.0, 1.0)) * total_steps as f32)
        .round()
        .max(1.0) as usize;
    let annealer = WtaAnnealer::new(config.t_start, config.t_end, hard_start);

    let uses_annealing = matches!(
        arm,
        C3V3Arm::AnnealedSubthresholdLocal
            | C3V3Arm::AnnealedSubthresholdRpe
            | C3V3Arm::ShuffledLabelControl
    );
    let mut zero_extra_spikes = true;
    let mut activity_sum = 0.0f32;
    let mut activity_count = 0usize;

    for (step, example) in split.train.iter().enumerate() {
        let temperature = if uses_annealing {
            training_temperature(config, &annealer, step, total_steps)
        } else {
            0.0
        };
        let trial_seed = seed ^ (step as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        let trace = graph.forward(example, temperature, trial_seed, uses_annealing);
        zero_extra_spikes &= trace.candidate_spikes_zero_engine_spikes;
        activity_sum += trace.activity_sparsity_ratio;
        activity_count += 1;
        let _ = graph.learn_and_finish(trace, arm, true);
    }

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    for (step, example) in split.test.iter().enumerate() {
        // Test evaluation ALWAYS enforces hard deterministic k_wta (T = 0.0) and no candidates.
        let test_seed = seed ^ (step as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let trace = graph.forward(example, 0.0, test_seed, false);
        activity_sum += trace.activity_sparsity_ratio;
        activity_count += 1;
        correct += usize::from(trace.prediction == example.target);
        let _ = graph.learn_and_finish(trace, arm, false);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    ArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        activity_sparsity_ratio: activity_sum / activity_count.max(1) as f32,
        candidate_spikes_zero_engine_spikes: zero_extra_spikes,
    }
}

fn to_dense_example(
    example: &CreditDepthExample,
    n_states: usize,
    n_operations: usize,
) -> DenseTemporalExample {
    let n_in = n_states + n_operations;
    let timesteps = example.operations.len().max(1);
    let mut frames = vec![0.0f32; timesteps * n_in];
    for (step, &op) in example.operations.iter().enumerate() {
        frames[step * n_in + example.start] = 1.0;
        frames[step * n_in + n_states + (op % n_operations)] = 1.0;
    }
    DenseTemporalExample {
        frames,
        timesteps,
        n_in,
        label: example.target as u32,
    }
}

fn run_matched_bptt_arm(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    lr: f32,
    split: &FrozenDepthSplit,
) -> ArmOutcome {
    let n_in = config.n_states + config.n_operations;
    let widths = vec![config.bptt_hidden_width; depth.min(2)];
    let mut model = SharedTemporalNet::new(
        n_in,
        depth.max(1),
        config.n_states,
        &widths,
        (-1.0f32 / DEFAULT_TAU_M).exp(),
        THETA_REST,
        DEFAULT_MATCHED_BETA,
        seed ^ (depth as u64).wrapping_mul(0xB977_5EED),
    );
    let train_dense: Vec<DenseTemporalExample> = split
        .train
        .iter()
        .map(|ex| to_dense_example(ex, config.n_states, config.n_operations))
        .collect();
    let test_dense: Vec<DenseTemporalExample> = split
        .test
        .iter()
        .map(|ex| to_dense_example(ex, config.n_states, config.n_operations))
        .collect();

    let _ = train_bptt_sgd(&mut model, &train_dense, 1, lr);

    let before_test = model.clone();
    let mut correct = 0usize;
    for ex in &test_dense {
        let forward = model.forward(ex);
        correct += usize::from(forward.prediction == ex.label);
    }
    let test_weights_unchanged = model == before_test;
    ArmOutcome {
        accuracy: correct as f32 / test_dense.len().max(1) as f32,
        test_weights_unchanged,
        activity_sparsity_ratio: 1.0 / config.n_states as f32,
        candidate_spikes_zero_engine_spikes: true,
    }
}

fn measure_depth_mechanism(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3V3MechanismSummary {
    let probe_count = split.train.len().min(8);
    let mut hard_graph = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let mut annealed_graph = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let mut zero_spikes = true;
    let mut activity_sum = 0.0f32;
    let mut hard_energy_sum = 0.0f32;
    let mut annealed_energy_sum = 0.0f32;

    for (idx, example) in split.train.iter().take(probe_count).enumerate() {
        let trial_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

        hard_graph.learner.reset_pairing_state();
        let hard_trace = hard_graph.forward(example, 0.0, trial_seed, false);
        let hard_credit = hard_graph.eprop_credit(&hard_trace, example.target);
        let hard_elig = hard_graph.capture_eligibility();
        hard_energy_sum +=
            target_energy_capture(&hard_graph, &hard_trace, &hard_credit, &hard_elig);
        hard_graph.reset_dynamic_state(&hard_trace.saved_cells);
        hard_graph.engine.close_inhibited_cycle();
        hard_graph.t_cursor = hard_graph.engine.time() + 2;

        annealed_graph.learner.reset_pairing_state();
        let annealed_trace = annealed_graph.forward(example, config.t_start, trial_seed, true);
        zero_spikes &= annealed_trace.candidate_spikes_zero_engine_spikes;
        activity_sum += annealed_trace.activity_sparsity_ratio;
        let annealed_credit = annealed_graph.eprop_credit(&annealed_trace, example.target);
        let annealed_elig = annealed_graph.capture_eligibility();
        annealed_energy_sum += target_energy_capture(
            &annealed_graph,
            &annealed_trace,
            &annealed_credit,
            &annealed_elig,
        );
        annealed_graph.reset_dynamic_state(&annealed_trace.saved_cells);
        annealed_graph.engine.close_inhibited_cycle();
        annealed_graph.t_cursor = annealed_graph.engine.time() + 2;
    }

    let hard_final_elig = hard_graph.capture_eligibility();
    let annealed_final_elig = annealed_graph.capture_eligibility();
    let hard_support = nonzero_fraction(&hard_final_elig);
    let annealed_support = nonzero_fraction(&annealed_final_elig);

    C3V3MechanismSummary {
        depth,
        hard_eligibility_nonzero_fraction: hard_support,
        annealed_eligibility_nonzero_fraction: annealed_support,
        hard_target_energy_on_eligible_edges: hard_energy_sum / probe_count.max(1) as f32,
        annealed_target_energy_on_eligible_edges: annealed_energy_sum / probe_count.max(1) as f32,
        activity_sparsity_ratio: activity_sum / probe_count.max(1) as f32,
        candidate_spikes_zero_engine_spikes: zero_spikes,
    }
}

fn target_energy_capture(
    graph: &C3V3ProductionGraph,
    trace: &DepthTrace,
    credit: &PostSynapticCredit,
    eligibility: &[f32],
) -> f32 {
    let mut total_energy = 0.0f32;
    let mut eligible_energy = 0.0f32;
    for layer in &trace.layers {
        for next in 0..graph.n_states {
            let post = graph.output(layer.layer, next);
            if let Some(edge) = edge_index_local(&graph.engine.conn, layer.source, post) {
                let g = credit.for_post(post);
                let energy = g * g;
                total_energy += energy;
                if eligibility[edge].abs() > 1e-8 {
                    eligible_energy += energy;
                }
            }
        }
    }
    if total_energy > 1e-20 {
        eligible_energy / total_energy
    } else {
        0.0
    }
}

fn nonzero_fraction(values: &[f32]) -> f32 {
    values.iter().filter(|v| v.abs() > 1e-8).count() as f32 / values.len().max(1) as f32
}

fn parity_probe(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3V2ParityEvidence {
    let mut topologies = Vec::new();
    let mut weights = Vec::new();
    let mut signatures = Vec::new();
    for arm in C3V3Arm::ALL {
        if arm == C3V3Arm::MatchedBudgetBptt {
            continue;
        }
        let mut graph = C3V3ProductionGraph::new(config, seed, depth, config.eta);
        topologies.push(graph.topology_fingerprint);
        weights.push(graph.initial_weight_fingerprint);
        signatures.push(DepthSignature::from(&graph.forward(
            &split.train[0],
            0.0,
            seed,
            false,
        )));
    }
    let mut alternate_target = split.train[0].clone();
    alternate_target.target = (alternate_target.target + 1) % config.n_states;
    let mut original_hard = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let original_hard_sig =
        DepthSignature::from(&original_hard.forward(&split.train[0], 0.0, seed, false));
    let mut alternate_hard = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let alternate_hard_sig =
        DepthSignature::from(&alternate_hard.forward(&alternate_target, 0.0, seed, false));

    let mut original_soft = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let original_soft_sig =
        DepthSignature::from(&original_soft.forward(&split.train[0], config.t_start, seed, true));
    let mut alternate_soft = C3V3ProductionGraph::new(config, seed, depth, config.eta);
    let alternate_soft_sig = DepthSignature::from(&alternate_soft.forward(
        &alternate_target,
        config.t_start,
        seed,
        true,
    ));

    C3V2ParityEvidence {
        topology_equal: all_equal(topologies),
        initialization_equal: all_equal(weights),
        frozen_examples_equal: split.fingerprint == fingerprint_examples(&split.train, &split.test),
        initial_predictions_equal: all_equal(signatures.iter().map(|s| s.prediction)),
        initial_winners_equal: all_equal(signatures.iter().map(|s| s.winners.clone())),
        initial_charges_equal: all_equal(signatures.iter().map(|s| s.charge_bits.clone())),
        target_independent_forward: original_hard_sig == alternate_hard_sig
            && original_soft_sig == alternate_soft_sig,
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

fn lower_95_bound(mean_acc: f32, var_acc: f32, n: usize) -> f32 {
    if n <= 1 {
        mean_acc
    } else {
        mean_acc - CONFIDENCE_Z * (var_acc.max(0.0) / n as f32).sqrt()
    }
}

fn mean_slice(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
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

    fn tiny_config() -> C3V3Config {
        let mut config = C3V3Config::quick();
        config.kill_gate_override = true;
        config.n_seeds = 2;
        config.max_depth = 2;
        config.n_train = 24;
        config.n_test = 16;
        config.learning_rates = vec![0.08];
        config
    }

    #[test]
    fn quick_c3_v3_is_pilot_parity_checked_and_deterministic() {
        let config = tiny_config();
        let mut runner_a = C3V3Runner::new();
        let mut runner_b = C3V3Runner::new();
        let report_a = runner_a.run(&config);
        let report_b = runner_b.run(&config);
        assert_eq!(report_a, report_b);
        assert_eq!(report_a.verdict, C3V3Verdict::Pilot);
        assert!(report_a.parity.all_pass());
        assert!(report_a.candidate_spikes_zero_engine_spikes);
        assert!(report_a.max_activity_sparsity_ratio <= 1.0 / config.n_states as f32 + 1e-6);
        assert_eq!(
            report_a.arm_result(C3V3Arm::ShuffledLabelControl).d_star,
            None
        );
    }

    #[test]
    fn subthreshold_eligibility_raises_support_and_target_energy_without_extra_spikes() {
        let config = tiny_config();
        let mut runner = C3V3Runner::new();
        let report = runner.run(&config);
        for mech in &report.mechanisms {
            assert!(mech.candidate_spikes_zero_engine_spikes);
            assert!(
                mech.annealed_eligibility_nonzero_fraction > mech.hard_eligibility_nonzero_fraction,
                "depth={} annealed={} hard={}",
                mech.depth,
                mech.annealed_eligibility_nonzero_fraction,
                mech.hard_eligibility_nonzero_fraction
            );
            assert!(
                mech.annealed_eligibility_nonzero_fraction >= 0.25,
                "depth={} annealed support={}",
                mech.depth,
                mech.annealed_eligibility_nonzero_fraction
            );
            assert!(
                mech.annealed_target_energy_on_eligible_edges >= 0.70,
                "depth={} annealed energy={}",
                mech.depth,
                mech.annealed_target_energy_on_eligible_edges
            );
        }
    }

    #[test]
    fn automated_kill_criterion_marks_kill_on_low_d_star_or_low_eligibility() {
        let mut cfg = C3V3Config::scientific();
        cfg.kill_gate_override = true;
        let arm_low = vec![C3V3ArmResult {
            arm: C3V3Arm::AnnealedSubthresholdLocal,
            config_hash: cfg.hash_string_for_arm(C3V3Arm::AnnealedSubthresholdLocal),
            d_star: Some(5),
        }];
        let mech_good = vec![C3V3MechanismSummary {
            depth: 6,
            hard_eligibility_nonzero_fraction: 0.05,
            annealed_eligibility_nonzero_fraction: 0.40,
            hard_target_energy_on_eligible_edges: 0.30,
            annealed_target_energy_on_eligible_edges: 0.90,
            activity_sparsity_ratio: 0.25,
            candidate_spikes_zero_engine_spikes: true,
        }];
        let (verdict, reason) = evaluate_verdict(&cfg, &arm_low, &mech_good);
        assert_eq!(verdict, C3V3Verdict::Kill);
        assert!(reason.is_some());

        let arm_good = vec![C3V3ArmResult {
            arm: C3V3Arm::AnnealedSubthresholdLocal,
            config_hash: cfg.hash_string_for_arm(C3V3Arm::AnnealedSubthresholdLocal),
            d_star: Some(6),
        }];
        let mech_low = vec![C3V3MechanismSummary {
            depth: 6,
            hard_eligibility_nonzero_fraction: 0.05,
            annealed_eligibility_nonzero_fraction: 0.10,
            hard_target_energy_on_eligible_edges: 0.30,
            annealed_target_energy_on_eligible_edges: 0.90,
            activity_sparsity_ratio: 0.25,
            candidate_spikes_zero_engine_spikes: true,
        }];
        let (verdict2, reason2) = evaluate_verdict(&cfg, &arm_good, &mech_low);
        assert_eq!(verdict2, C3V3Verdict::Kill);
        assert!(reason2.is_some());

        let (verdict3, reason3) = evaluate_verdict(&cfg, &arm_good, &mech_good);
        assert_eq!(verdict3, C3V3Verdict::Pass);
        assert!(reason3.is_none());
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn c3_v3_refuses_without_override() {
        let config = C3V3Config::quick();
        let mut runner = C3V3Runner::new();
        let _ = runner.run(&config);
    }
}
