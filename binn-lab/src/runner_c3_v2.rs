//! Production-faithful C3 v2 credit-depth harness.
//!
//! Unlike C3 v1's tabular proxy, every transition here is executed by the
//! event-driven [`Engine`]. Source spikes drive a layer-specific state area,
//! membrane scores select one hard k-WTA winner, and production
//! [`ThreeFactor`] eligibility receives broadcast or postsynaptic credit.

use std::collections::BTreeMap;

use binn_areas::{k_wta, PredictiveAreaProjection};
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_learn::{
    FixedRandomFeedback, IpcHyperparams, Modulators, MultiAreaLearner, PostSynapticCredit,
    RunningMeanBaseline, ThreeFactor, IPC_DEFAULT_WEIGHT_BOUND,
};

use crate::c3_v2_config::{
    C3V2Arm, C3V2Config, C3_V2_PROTOCOL_VERSION, IPC_ETA_GRID, IPC_GAMMA_GRID, IPC_LAMBDA_GRID,
};
use crate::guards::Z_95;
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
pub struct C3V2TunedHyperparams {
    pub ipc: IpcHyperparams,
    pub backprop_eta: f32,
    pub backprop_lambda: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2Report {
    pub protocol_version: u64,
    pub verdict: C3V2Verdict,
    pub depth_results: Vec<C3V2DepthResult>,
    pub arm_results: Vec<C3V2ArmResult>,
    pub parity: C3V2ParityEvidence,
    pub tuned: C3V2TunedHyperparams,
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

        let tuned = tune_c3_v2_hyperparams(config);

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
                    let outcome = run_arm(config, seed, depth, &frozen, arm, &tuned);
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
            tuned,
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

        md.push_str(&format!(
            "- validation-tuned iPC: `eta_ff={:.2}, eta_td={:.2}, gamma={:.2}, lambda={:.4}`\n\
             - validation-tuned matched-backprop: `eta={:.2}, lambda={:.4}`\n\n",
            report.tuned.ipc.eta_ff,
            report.tuned.ipc.eta_td,
            report.tuned.ipc.gamma,
            report.tuned.ipc.lambda,
            report.tuned.backprop_eta,
            report.tuned.backprop_lambda,
        ));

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
        md.push_str(
            "| depth | arm | mean | variance | 95% CI | seed min..max |\n\
             |---:|---|---:|---:|---|---|\n",
        );
        for result in &report.depth_results {
            let (lo, hi) = ci95_bounds(
                result.mean_accuracy,
                result.variance_accuracy,
                result.seed_accuracies.len(),
            );
            let smin = result
                .seed_accuracies
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let smax = result
                .seed_accuracies
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.6} | [{:.4}, {:.4}] | {:.4}..{:.4} |\n",
                result.depth,
                result.arm.as_str(),
                result.mean_accuracy,
                result.variance_accuracy,
                lo,
                hi,
                smin,
                smax,
            ));
        }

        md.push_str(
            "\n## Matched-backprop gap (`incremental-pc` minus `matched-backprop-baseline`)\n\n",
        );
        md.push_str(
            "| depth | iPC mean | backprop mean | gap mean | gap variance | gap 95% CI |\n\
             |---:|---:|---:|---:|---:|---|\n",
        );
        for depth in config.min_depth..=config.max_depth {
            let ipc = report
                .depth_results
                .iter()
                .find(|r| r.depth == depth && r.arm == C3V2Arm::IncrementalPc);
            let bp = report
                .depth_results
                .iter()
                .find(|r| r.depth == depth && r.arm == C3V2Arm::MatchedBackprop);
            if let (Some(ipc), Some(bp)) = (ipc, bp) {
                let diffs: Vec<f32> = ipc
                    .seed_accuracies
                    .iter()
                    .zip(bp.seed_accuracies.iter())
                    .map(|(a, b)| a - b)
                    .collect();
                let (gap_mean, gap_var) = mean_var(&diffs);
                let (glo, ghi) = ci95_bounds(gap_mean, gap_var, diffs.len());
                md.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {:+.4} | {:.6} | [{:+.4}, {:+.4}] |\n",
                    depth, ipc.mean_accuracy, bp.mean_accuracy, gap_mean, gap_var, glo, ghi
                ));
            }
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
    ipc_learner: MultiAreaLearner,
    td_projs: Vec<Vec<PredictiveAreaProjection>>,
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

        // Top-down predictive projections between adjacent layers (l + 1 -> l),
        // one sparse CSR per operation. Not used in the forward pass so forward
        // parity at initialization is exact.
        let mut td_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x1BC0_5EED));
        let full_adj: Vec<Vec<u32>> = (0..config.n_states)
            .map(|_| (0..config.n_states as u32).collect())
            .collect();
        let mut td_projs = Vec::with_capacity(depth.saturating_sub(1));
        for layer in 0..depth.saturating_sub(1) {
            let mut per_op = Vec::with_capacity(config.n_operations);
            for _op in 0..config.n_operations {
                let td_conn = Csr::from_adjacency(&full_adj);
                let td_w: Vec<f32> = (0..td_conn.nnz())
                    .map(|idx| {
                        let r = idx / config.n_states;
                        let c = idx % config.n_states;
                        let base = if r == c { 0.5 } else { 0.0 };
                        base + (td_rng.next_f32() - 0.5) * 0.1
                    })
                    .collect();
                per_op.push(
                    PredictiveAreaProjection::from_weights(
                        config.n_states,
                        config.n_states,
                        td_conn,
                        td_w,
                    )
                    .with_area_indices(layer + 1, layer),
                );
            }
            td_projs.push(per_op);
        }

        Self {
            learner: ThreeFactor::new(config.eta, config.lambda, config.tau_e),
            ipc_learner: MultiAreaLearner::new(
                config.eta,
                config.eta,
                config.lambda,
                config.tau_e,
                seed,
            ),
            td_projs,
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

    fn learn_and_finish(
        &mut self,
        trace: DepthTrace,
        arm: C3V2Arm,
        train: bool,
        tuned: &C3V2TunedHyperparams,
    ) -> u64 {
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
                C3V2Arm::IncrementalPc => {
                    self.learner.observe_spikes(&mut self.engine);
                    applications = self.apply_incremental_pc(&trace, tuned.ipc);
                }
                C3V2Arm::MatchedBackprop => {
                    self.learner.observe_spikes(&mut self.engine);
                    applications = self.apply_matched_backprop_update(
                        &trace,
                        tuned.backprop_eta,
                        tuned.backprop_lambda,
                    );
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

    /// Single-step incremental predictive coding (iPC) update.
    ///
    /// Strictly local:
    /// - Uses ONLY `trace.target` at the terminal layer (`depth - 1`), never
    ///   oracle per-layer `true_next` targets.
    /// - Executes a single top-down pass over adjacent `PredictiveAreaProjection`s
    ///   (`mu_l = W_td[l] * x_{l+1}`, `e_l = x_l - mu_l`, `delta_bu = W_td[l]^T * e_l`,
    ///   `x_l <- x_l + gamma * (-e_l + delta_bu[l])`).
    /// - Updates `W_td[l]` and `W_ff[l]` using only presynaptic activity and the
    ///   immediate area prediction error, keeping silent rows bit-identical.
    fn apply_incremental_pc(&mut self, trace: &DepthTrace, hp: IpcHyperparams) -> u64 {
        let depth = self.depth;
        let n_states = self.n_states;

        // Per-layer forward sparse k-WTA winner activities and softmax probabilities
        let x_win: Vec<Vec<f32>> = trace
            .layers
            .iter()
            .map(|lt| {
                let mut v = vec![0.0f32; n_states];
                v[lt.predicted_next] = 1.0;
                v
            })
            .collect();
        let x_prob: Vec<Vec<f32>> = trace.layers.iter().map(|lt| softmax(&lt.scores)).collect();

        // 1. Compute pre-correction local errors & bottom-up error projections
        //    across all adjacent pairs (l + 1 -> l) using current winner states.
        let mut e_pre = vec![vec![0.0f32; n_states]; depth];
        let mut delta_bu = vec![vec![0.0f32; n_states]; depth];
        let top = depth - 1;
        for l in 0..top {
            let op_next = trace.layers[l + 1].operation;
            let proj = &self.td_projs[l][op_next];
            proj.prediction_error_into(&x_win[l], &x_win[l + 1], &mut e_pre[l]);
            proj.accumulate_error_bottom_up(&e_pre[l], &mut delta_bu[l + 1]);
        }

        // 2. Clamp terminal layer to target y_target and run a single top-down
        //    state-correction pass from depth - 2 down to 0.
        let mut x_corr = x_win.clone();
        let mut local_ff_err = vec![vec![0.0f32; n_states]; depth];
        for s in 0..n_states {
            let y_s = f32::from(s == trace.target);
            x_corr[top][s] = y_s;
            local_ff_err[top][s] = y_s - x_prob[top][s];
        }

        for l in (0..top).rev() {
            let op_next = trace.layers[l + 1].operation;
            let proj = &self.td_projs[l][op_next];
            // Top-down prediction of layer l from upper corrected state x_corr[l+1]
            let mu_l = proj.predict(&x_corr[l + 1]);
            // Local prediction error e_l = x_l - mu_l
            let mut e_l = vec![0.0f32; n_states];
            for s in 0..n_states {
                e_l[s] = x_prob[l][s] - mu_l[s];
            }
            // One-step state correction: x_l <- x_l + gamma * (-e_l + delta_bu[l])
            let mut mean_d = 0.0f32;
            let mut d_vec = vec![0.0f32; n_states];
            for s in 0..n_states {
                let d = -e_l[s] + delta_bu[l][s];
                d_vec[s] = d;
                mean_d += d;
                x_corr[l][s] = (x_prob[l][s] + hp.gamma * d).clamp(0.0, 1.0);
            }
            mean_d /= n_states as f32;
            for s in 0..n_states {
                local_ff_err[l][s] = d_vec[s] - mean_d;
            }
        }

        // 3. Strictly local top-down weight update on each adjacent pair using
        //    local pre-correction error e_pre[l] and upper sparse activity x_win[l+1].
        for l in 0..top {
            let op_next = trace.layers[l + 1].operation;
            let proj = &mut self.td_projs[l][op_next];
            self.ipc_learner.update_ipc_top_down_weights(
                &proj.feedback_conn,
                &mut proj.weights,
                &e_pre[l],
                &x_win[l + 1],
                hp.eta_td,
                hp.lambda,
                hp.w_bound,
            );
        }

        // 4. Strictly local feedforward weight update: only the active source row
        //    per layer has presynaptic activity 1.0; silent rows stay bit-identical.
        let mut changed = 0u64;
        for (layer_idx, layer_trace) in trace.layers.iter().enumerate() {
            let source = layer_trace.source;
            for (s, &err_s) in local_ff_err[layer_idx].iter().enumerate().take(n_states) {
                if let Some(edge) =
                    edge_index_local(&self.engine.conn, source, self.output(layer_idx, s))
                {
                    let w = self.engine.edge_w[edge];
                    let updated =
                        (w + hp.eta_ff * err_s - hp.lambda * w).clamp(-hp.w_bound, hp.w_bound);
                    if updated.to_bits() != w.to_bits() {
                        self.engine.edge_w[edge] = updated;
                        self.engine.syn.set_weight_keeping_delay(edge, updated);
                        changed = changed.saturating_add(1);
                    }
                }
            }
        }
        changed
    }

    /// Matched-parameter, matched-compute backprop baseline from terminal target only.
    ///
    /// Uses the exact same forward pass and `engine.edge_w` parameters as iPC,
    /// transporting terminal cross-entropy error through `engine.edge_w` with
    /// per-layer RMS normalization (`matched_deep_gradient` scale-parity pattern).
    fn apply_matched_backprop_update(&mut self, trace: &DepthTrace, eta: f32, lambda: f32) -> u64 {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        let term = self.terminal_error(trace);
        let term_rms = (term.iter().map(|v| v * v).sum::<f32>() / self.n_states as f32).sqrt();
        layer_signal[self.depth - 1] = term;
        for layer_idx in (0..self.depth - 1).rev() {
            let next_op = trace.layers[layer_idx + 1].operation;
            for state in 0..self.n_states {
                let source = self.source(layer_idx + 1, state, next_op);
                for next in 0..self.n_states {
                    if let Some(edge) = edge_index_local(
                        &self.engine.conn,
                        source,
                        self.output(layer_idx + 1, next),
                    ) {
                        layer_signal[layer_idx][state] +=
                            self.engine.edge_w[edge] * layer_signal[layer_idx + 1][next];
                    }
                }
            }
            // Scale-parity RMS normalization (matching matched_deep_gradient.rs)
            let ss: f32 = layer_signal[layer_idx].iter().map(|v| v * v).sum();
            let rms = (ss / self.n_states as f32).sqrt();
            if rms > 1e-12 {
                let scale = term_rms / rms;
                for v in &mut layer_signal[layer_idx] {
                    *v *= scale;
                }
            }
        }

        let mut changed = 0u64;
        for (layer_idx, layer_trace) in trace.layers.iter().enumerate() {
            let source = layer_trace.source;
            for (state, &signal) in layer_signal[layer_idx]
                .iter()
                .enumerate()
                .take(self.n_states)
            {
                if let Some(edge) =
                    edge_index_local(&self.engine.conn, source, self.output(layer_idx, state))
                {
                    let w = self.engine.edge_w[edge];
                    let updated = (w + eta * signal - lambda * w)
                        .clamp(-IPC_DEFAULT_WEIGHT_BOUND, IPC_DEFAULT_WEIGHT_BOUND);
                    if updated.to_bits() != w.to_bits() {
                        self.engine.edge_w[edge] = updated;
                        self.engine.syn.set_weight_keeping_delay(edge, updated);
                        changed = changed.saturating_add(1);
                    }
                }
            }
        }
        changed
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
    tuned: &C3V2TunedHyperparams,
) -> ArmOutcome {
    let mut graph = C3ProductionGraph::new(config, seed, depth);
    for example in &split.train {
        let trace = graph.forward(example);
        let _ = graph.learn_and_finish(trace, arm, true, tuned);
    }
    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    for example in &split.test {
        let trace = graph.forward(example);
        correct += usize::from(trace.prediction == example.target);
        let _ = graph.learn_and_finish(trace, arm, false, tuned);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    ArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
    }
}

/// Tune iPC (`eta_ff`, `eta_td`, `gamma`, `lambda`) and matched backprop (`eta`, `lambda`)
/// on the shared preregistered grid using validation splits completely disjoint from
/// the locked scientific seeds.
fn tune_c3_v2_hyperparams(config: &C3V2Config) -> C3V2TunedHyperparams {
    let mut val_cfg = config.clone();
    val_cfg.master_seed = 0xC3F2_7A1D_0001;
    val_cfg.n_seeds = if config.quick { 1 } else { 2 };
    val_cfg.n_train = config.n_train.min(400);
    val_cfg.n_test = config.n_test.min(120);
    let val_depth = config.max_depth.min(6).max(config.min_depth);
    let val_splits: Vec<(u64, FrozenDepthSplit)> = val_cfg
        .seeds()
        .into_iter()
        .map(|s| (s, FrozenDepthSplit::new(&val_cfg, s, val_depth)))
        .collect();

    let mut best_ipc = IpcHyperparams::default();
    let mut best_ipc_acc = -1.0f32;
    for &eta in &IPC_ETA_GRID {
        for &gamma in &IPC_GAMMA_GRID {
            for &lambda in &IPC_LAMBDA_GRID {
                let candidate = C3V2TunedHyperparams {
                    ipc: IpcHyperparams {
                        eta_ff: eta,
                        eta_td: eta,
                        gamma,
                        lambda,
                        w_bound: IPC_DEFAULT_WEIGHT_BOUND,
                    },
                    backprop_eta: eta,
                    backprop_lambda: lambda,
                };
                let mut acc_sum = 0.0f32;
                for (seed, split) in &val_splits {
                    acc_sum += run_arm(
                        &val_cfg,
                        *seed,
                        val_depth,
                        split,
                        C3V2Arm::IncrementalPc,
                        &candidate,
                    )
                    .accuracy;
                }
                let mean_acc = acc_sum / val_splits.len().max(1) as f32;
                if mean_acc > best_ipc_acc {
                    best_ipc_acc = mean_acc;
                    best_ipc = candidate.ipc;
                }
            }
        }
    }

    let mut best_bp_eta = config.eta;
    let mut best_bp_lambda = config.lambda;
    let mut best_bp_acc = -1.0f32;
    for &eta in &IPC_ETA_GRID {
        for &lambda in &IPC_LAMBDA_GRID {
            let candidate = C3V2TunedHyperparams {
                ipc: best_ipc,
                backprop_eta: eta,
                backprop_lambda: lambda,
            };
            let mut acc_sum = 0.0f32;
            for (seed, split) in &val_splits {
                acc_sum += run_arm(
                    &val_cfg,
                    *seed,
                    val_depth,
                    split,
                    C3V2Arm::MatchedBackprop,
                    &candidate,
                )
                .accuracy;
            }
            let mean_acc = acc_sum / val_splits.len().max(1) as f32;
            if mean_acc > best_bp_acc {
                best_bp_acc = mean_acc;
                best_bp_eta = eta;
                best_bp_lambda = lambda;
            }
        }
    }

    C3V2TunedHyperparams {
        ipc: best_ipc,
        backprop_eta: best_bp_eta,
        backprop_lambda: best_bp_lambda,
    }
}

fn ci95_bounds(mean: f32, variance: f32, n: usize) -> (f32, f32) {
    if n <= 1 {
        return (mean, mean);
    }
    let se = (variance.max(0.0) / n as f32).sqrt();
    let half = Z_95 * se;
    (mean - half, mean + half)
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
