//! Multi-layer spiking C3 v3 credit-depth harness (`c3v3-*`).
//!
//! Key architectural and methodological properties:
//! 1. **Genuine inter-layer CSR synapses**: Every adjacent layer pair `(l, l + 1)`
//!    is connected directly in `binn_engine::Engine` via CSR edges
//!    `output(l, s) -> trans(l + 1, s, op)` with fixed coincidence weight `gate_w`.
//! 2. **Spiking context gating (zero Rust winner routing)**: `forward()` fires
//!    `state_in(start)` and `op_ctx(0, op_0)` at layer 0, and at each deeper
//!    layer `l > 0` fires ONLY `op_ctx(l, op_l)` at the exact tick `output(l-1, winner)`
//!    fires. Coincidence of `output(l-1, winner)` and `op_ctx(l, op_l)` causes
//!    `trans(l, winner, op_l)` to naturally cross `THETA_REST` inside `Engine`
//!    and drive `output(l, 0..n_states)` through plastic CSR synapses.
//! 3. **Zero oracle correction pulses & trial-isolated STDP**: No non-oracle
//!    arm executes oracle correction pulses, and `ThreeFactor::reset_pairing_state()`
//!    is called at every trial boundary.
//! 4. **Disjoint splits**: Deterministic 0.00% exact `(start, operations)` overlap
//!    with `>= MIN_EVAL_SAMPLES` held-out test examples at every depth.
//! 5. **CI-gated contiguous `D*`, negative controls, `ReadoutAudit`, `StimulusProbe`,
//!    and GC7 activity sparsity logging**.

use std::collections::BTreeMap;

use binn_areas::k_wta;
use binn_core::{Csr, Rng, Tick};
use binn_data::{partition_disjoint_split, CreditDepthExample, DisjointCreditDepthSplit};
use binn_engine::{Cell, CellId, Engine, K, THETA_REST};
use binn_learn::{
    FixedRandomFeedback, Modulators, PostSynapticCredit, RunningMeanBaseline, ThreeFactor,
};

use crate::c3_stats::{compute_ci_gated_d_star, summarize_seed_accuracies, DepthCiSummary};
use crate::c3_v3_config::{C3V3Arm, C3V3Config, C3_V3_PROTOCOL_VERSION};
use crate::guards::{Degeneracy, ReadoutAudit, StimulusProbe, MIN_EVAL_SAMPLES};
use crate::runner::clear_eligibility;

/// Labeled SuperSpike surrogate BPTT baseline identifier (GC1).
pub const C3_V3_SUPERSPIKE_BPTT_BASELINE: &str = "C3_V3_MULTILAYER_SUPERSPIKE_BPTT_BASELINE";

/// Per-(arm, depth) aggregated outcome with 95% t-CI, readout audit, and sparsity.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3DepthResult {
    pub arm: C3V3Arm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub ci_lower: f32,
    pub ci_upper: f32,
    pub seed_accuracies: Vec<f32>,
    pub min_test_samples: usize,
    pub mean_activity_sparsity: f32,
    pub fatal_audit_defects: usize,
    pub min_distinct_states: usize,
    pub min_distinct_predictions: usize,
}

/// Per-arm summary with config hash and CI-gated contiguous `D*`.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ArmResult {
    pub arm: C3V3Arm,
    pub config_hash: String,
    pub d_star: Option<usize>,
    pub fatal_audit_defects: usize,
}

/// C3 v3 report verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V3Verdict {
    /// Quick / development seed count; mechanics validated, no scientific D* claim.
    Pilot,
    /// Scientific schedule passed all controls, readout audits, and overlap gates.
    Measured,
    /// Fatal `ReadoutAudit` / `StimulusProbe` defect or negative-control breach;
    /// scientific verdict refused.
    InvalidHarness,
}

impl C3V3Verdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Measured => "MEASURED",
            Self::InvalidHarness => "INVALID_HARNESS",
        }
    }
}

/// Aggregated C3 v3 report.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3Report {
    pub protocol_version: u64,
    pub verdict: C3V3Verdict,
    pub depth_results: Vec<C3V3DepthResult>,
    pub arm_results: Vec<C3V3ArmResult>,
    pub mean_activity_sparsity: f32,
    pub controls_within_chance: bool,
    pub all_audits_non_degenerate: bool,
    pub zero_oracle_pulses_verified: bool,
}

impl C3V3Report {
    pub fn arm_result(&self, arm: C3V3Arm) -> &C3V3ArmResult {
        self.arm_results
            .iter()
            .find(|r| r.arm == arm)
            .expect("C3 v3 arm result missing")
    }
}

/// Multi-layer spiking CSR graph for C3 v3.
///
/// Exposed publicly for topology unit tests and GC5 Criterion benchmarks.
pub struct C3V3SpikingGraph {
    engine: Engine,
    learner: ThreeFactor,
    feedback: FixedRandomFeedback,
    baseline: RunningMeanBaseline,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    eta: f32,
    t_cursor: Tick,
    /// Fixed structural coincidence-gating edges (`(edge_idx, weight)`), preserved
    /// across plasticity updates so inter-layer routing never degenerates.
    fixed_gating_edges: Vec<(usize, f32)>,
    /// Counter verifying zero oracle correction pulses were ever applied.
    oracle_pulses_applied: u64,
}

impl C3V3SpikingGraph {
    /// Build a multi-layer spiking CSR graph with explicit inter-layer CSR
    /// synapses between every adjacent layer pair `(l, l + 1)`.
    pub fn new(config: &C3V3Config, seed: u64, depth: usize) -> Self {
        let depth = depth.max(1);
        let n_states = config.n_states;
        let n_operations = config.n_operations;
        let n_trans = n_states * n_operations;
        // Per layer layout: [op_ctx(0..n_ops), trans(0..n_states*n_ops), output(0..n_states)]
        let layer_stride = n_operations + n_trans + n_states;
        let n_cells = n_states + depth * layer_stride;

        let mut rows = vec![Vec::<CellId>::new(); n_cells];
        let mut edge_is_gate = Vec::<bool>::new();

        let state_in_id = |s: usize| s as CellId;
        let op_ctx_id = |layer: usize, op: usize| (n_states + layer * layer_stride + op) as CellId;
        let trans_id = |layer: usize, s: usize, op: usize| {
            (n_states + layer * layer_stride + n_operations + s * n_operations + op) as CellId
        };
        let output_id = |layer: usize, s: usize| {
            (n_states + layer * layer_stride + n_operations + n_trans + s) as CellId
        };

        // 1. Layer-0 state_in(s) -> trans(0, s, op) (coincidence gating).
        for s in 0..n_states {
            let pre = state_in_id(s) as usize;
            for op in 0..n_operations {
                rows[pre].push(trans_id(0, s, op));
            }
        }

        // 2. Per-layer op_ctx -> trans, plastic trans -> output, and inter-layer output(l) -> trans(l+1).
        for layer in 0..depth {
            for op in 0..n_operations {
                let pre = op_ctx_id(layer, op) as usize;
                for s in 0..n_states {
                    rows[pre].push(trans_id(layer, s, op));
                }
            }
            for s in 0..n_states {
                for op in 0..n_operations {
                    let pre = trans_id(layer, s, op) as usize;
                    for next in 0..n_states {
                        rows[pre].push(output_id(layer, next));
                    }
                }
            }
            if layer + 1 < depth {
                for s in 0..n_states {
                    let pre = output_id(layer, s) as usize;
                    for op in 0..n_operations {
                        rows[pre].push(trans_id(layer + 1, s, op));
                    }
                }
            }
        }

        let conn = Csr::from_adjacency(&rows);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F3_600D));
        let mut weights = Vec::with_capacity(conn.nnz());
        let mut fixed_gating_edges = Vec::new();

        // Classify every CSR edge by its presynaptic population:
        // edges from `trans` cells are plastic transition weights;
        // edges from `state_in`, `op_ctx`, and inter-layer `output(l) -> trans(l+1)`
        // are structural coincidence-gating synapses.
        for pre in 0..n_cells {
            let start = conn.row_ptr[pre] as usize;
            let end = conn.row_ptr[pre + 1] as usize;
            let is_plastic_pre = if pre < n_states {
                false
            } else {
                let offset = (pre - n_states) % layer_stride;
                offset >= n_operations && offset < n_operations + n_trans
            };
            for edge_idx in start..end {
                if is_plastic_pre {
                    edge_is_gate.push(false);
                    weights.push(config.init_w + (rng.next_f32() - 0.5) * 0.02);
                } else {
                    edge_is_gate.push(true);
                    weights.push(config.gate_w);
                    fixed_gating_edges.push((edge_idx, config.gate_w));
                }
            }
        }
        debug_assert_eq!(edge_is_gate.len(), conn.nnz());

        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);

        Self {
            learner: ThreeFactor::new(config.eta, config.lambda, config.tau_e),
            feedback: FixedRandomFeedback::new(n_cells, n_states, seed ^ 0xDFA0_C3F3),
            baseline: RunningMeanBaseline::new(),
            engine,
            depth,
            n_states,
            n_operations,
            layer_stride,
            eta: config.eta,
            t_cursor: 0,
            fixed_gating_edges,
            oracle_pulses_applied: 0,
        }
    }

    #[inline]
    pub fn state_in(&self, state: usize) -> CellId {
        state as CellId
    }

    #[inline]
    pub fn op_ctx(&self, layer: usize, op: usize) -> CellId {
        (self.n_states + layer * self.layer_stride + op) as CellId
    }

    #[inline]
    pub fn trans(&self, layer: usize, state: usize, op: usize) -> CellId {
        (self.n_states
            + layer * self.layer_stride
            + self.n_operations
            + state * self.n_operations
            + op) as CellId
    }

    #[inline]
    pub fn output(&self, layer: usize, state: usize) -> CellId {
        (self.n_states
            + layer * self.layer_stride
            + self.n_operations
            + self.n_states * self.n_operations
            + state) as CellId
    }

    /// Borrow the underlying CSR connectivity (for topology verification).
    #[inline]
    pub fn connectivity(&self) -> &Csr {
        &self.engine.conn
    }

    /// Count CSR synapses connecting layer `layer` outputs directly to layer
    /// `layer + 1` transition populations.
    pub fn interlayer_synapse_count(&self, layer: usize) -> usize {
        if layer + 1 >= self.depth {
            return 0;
        }
        let next_trans_start = self.trans(layer + 1, 0, 0);
        let next_trans_end = self.output(layer + 1, 0);
        let mut count = 0usize;
        for s in 0..self.n_states {
            let pre = self.output(layer, s) as usize;
            let start = self.engine.conn.row_ptr[pre] as usize;
            let end = self.engine.conn.row_ptr[pre + 1] as usize;
            for &post in &self.engine.conn.col[start..end] {
                if post >= next_trans_start && post < next_trans_end {
                    count += 1;
                }
            }
        }
        count
    }

    /// Number of oracle correction pulses applied (always 0 for non-oracle arms).
    #[inline]
    pub fn oracle_pulses_applied(&self) -> u64 {
        self.oracle_pulses_applied
    }

    /// Execute one multi-layer spiking forward rollout through `Engine`.
    ///
    /// Layer 0 receives `state_in(start)` and `op_ctx(0, op_0)`.
    /// Every deeper layer `l > 0` receives state **exclusively** via inter-layer
    /// CSR spikes from `output(l - 1, winner)` coinciding with `op_ctx(l, op_l)`.
    /// There is zero Rust-side `state = predicted_next` winner re-injection.
    pub fn forward(&mut self, example: &CreditDepthExample) -> C3V3Trace {
        debug_assert_eq!(example.operations.len(), self.depth);
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let spikes_before = self.engine.spikes().len();
        let delay = self.engine.max_synaptic_delay().max(1);

        // Mute all layer outputs during integration; transition cells stay at THETA_REST
        // so they spike naturally upon state + context coincidence.
        for layer in 0..self.depth {
            for s in 0..self.n_states {
                self.engine.cell_mut(self.output(layer, s)).theta = f32::INFINITY;
                for op in 0..self.n_operations {
                    self.engine.cell_mut(self.trans(layer, s, op)).theta = THETA_REST;
                }
            }
        }

        let mut layers = Vec::with_capacity(self.depth);
        let mut drive_at = self.t_cursor;

        // Layer 0 input spikes: initial state + layer-0 operation context.
        self.engine
            .force_spike(self.state_in(example.start), drive_at);
        self.engine
            .force_spike(self.op_ctx(0, example.operations[0]), drive_at);

        let mut final_prediction = 0usize;
        for (layer, &operation) in example.operations.iter().enumerate() {
            let trans_at = drive_at + delay;
            let score_at = trans_at + delay;
            let spike_cursor = self.engine.spikes().len();
            let _ = self.engine.step_until(score_at);

            // Identify which transition cell naturally fired at `trans_at` (read-only trace).
            let trans_start = self.trans(layer, 0, 0);
            let trans_end = self.output(layer, 0);
            let fired_trans = self.engine.spikes().as_slice()[spike_cursor..]
                .iter()
                .find(|sp| sp.t == trans_at && sp.cell >= trans_start && sp.cell < trans_end)
                .map(|sp| sp.cell);

            let outputs: Vec<CellId> = (0..self.n_states)
                .map(|next| self.output(layer, next))
                .collect();
            let scores: Vec<(CellId, f32)> = outputs
                .iter()
                .map(|&out_cell| {
                    self.engine.cell_mut(out_cell).advance_to(score_at);
                    (out_cell, self.engine.cell(out_cell).v)
                })
                .collect();
            let winner = k_wta(&scores, 1)[0];
            let predicted_next = (winner - self.output(layer, 0)) as usize;
            final_prediction = predicted_next;

            for &out_cell in &outputs {
                let cell = self.engine.cell_mut(out_cell);
                cell.v = 0.0;
                cell.v_dend = [0.0; K];
            }

            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            if layer + 1 < self.depth {
                // Gate layer l + 1 ONLY with the spiking operation context input.
                // State arrives exclusively from `winner`'s outgoing inter-layer CSR edges.
                self.engine.force_spike(
                    self.op_ctx(layer + 1, example.operations[layer + 1]),
                    winner_at,
                );
                drive_at = winner_at;
            } else {
                let _ = self.engine.step_until(winner_at + 1);
            }

            layers.push(C3V3LayerTrace {
                layer,
                operation,
                fired_trans,
                scores: scores.iter().map(|(_, s)| *s).collect(),
                predicted_next,
            });
        }

        let spikes_emitted = self.engine.spikes().len().saturating_sub(spikes_before);
        let ticks_elapsed = self.engine.time().saturating_sub(self.t_cursor).max(1);
        let activity_sparsity =
            spikes_emitted as f32 / (self.engine.num_cells().max(1) as f32 * ticks_elapsed as f32);

        C3V3Trace {
            target: example.target,
            prediction: final_prediction,
            layers,
            saved_cells: saved,
            activity_sparsity,
        }
    }

    /// Apply arm-specific learning (zero oracle pulses) and isolate trial state.
    pub fn learn_and_finish(
        &mut self,
        trace: C3V3Trace,
        arm: C3V3Arm,
        train: bool,
        surrogate_beta: f32,
        target_override: Option<usize>,
    ) -> u64 {
        let mut applications = 0u64;
        if train {
            let effective_target = target_override.unwrap_or(trace.target);
            let reward = if trace.prediction == effective_target {
                1.0
            } else {
                -1.0
            };
            match arm {
                C3V3Arm::Broadcast | C3V3Arm::ShuffledTargetControl => {
                    applications = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(reward));
                    self.restore_fixed_gating_weights();
                }
                C3V3Arm::Rpe => {
                    let advantage = self.baseline.advantage_and_observe(reward);
                    applications = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(advantage));
                    self.restore_fixed_gating_weights();
                }
                C3V3Arm::Eprop => {
                    let signal = self.eprop_credit(&trace, effective_target);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                    self.restore_fixed_gating_weights();
                }
                C3V3Arm::Dfa => {
                    let signal = self.dfa_credit(&trace, effective_target);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                    self.restore_fixed_gating_weights();
                }
                C3V3Arm::SuperSpikeBptt => {
                    // Consume spikes so cursor stays synced; apply SuperSpike surrogate BPTT.
                    self.learner.observe_spikes(&mut self.engine);
                    applications =
                        self.apply_superspike_bptt(&trace, effective_target, surrogate_beta);
                }
                C3V3Arm::ZeroPlasticityControl => {
                    // Frozen weights: observe spikes without modifying any weight.
                    self.learner.observe_spikes(&mut self.engine);
                }
            }
            clear_eligibility(&mut self.engine);
        } else {
            self.learner.observe_spikes(&mut self.engine);
            clear_eligibility(&mut self.engine);
        }

        // Strict trial-boundary STDP pairing isolation.
        self.learner.reset_pairing_state();
        self.reset_dynamic_state(&trace.saved_cells);
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
        applications
    }

    fn restore_fixed_gating_weights(&mut self) {
        for &(edge_idx, w) in &self.fixed_gating_edges {
            self.engine.edge_w[edge_idx] = w;
            self.engine.syn.set_weight_keeping_delay(edge_idx, w);
        }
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

    fn terminal_error(&self, trace: &C3V3Trace, target: usize) -> Vec<f32> {
        let final_layer = trace.layers.last().expect("depth >= 1");
        let probabilities = softmax(&final_layer.scores);
        probabilities
            .into_iter()
            .enumerate()
            .map(|(state, probability)| f32::from(state == target) - probability)
            .collect()
    }

    fn eprop_credit(&self, trace: &C3V3Trace, target: usize) -> PostSynapticCredit {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace, target);
        for layer in (0..self.depth - 1).rev() {
            let next_op = trace.layers[layer + 1].operation;
            for state in 0..self.n_states {
                let source = self.trans(layer + 1, state, next_op);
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

    fn dfa_credit(&self, trace: &C3V3Trace, target: usize) -> PostSynapticCredit {
        let terminal = self.terminal_error(trace, target);
        let mut signal = self.feedback.project(&terminal);
        // Zero credit on structural coincidence-gating cells; keep output cells modulated.
        for c in 0..self.n_states {
            signal.set(self.state_in(c), 0.0);
        }
        for layer in 0..self.depth {
            for op in 0..self.n_operations {
                signal.set(self.op_ctx(layer, op), 0.0);
                for s in 0..self.n_states {
                    signal.set(self.trans(layer, s, op), 0.0);
                }
            }
        }
        for (state, value) in terminal.iter().enumerate() {
            signal.set(self.output(self.depth - 1, state), *value);
        }
        signal
    }

    /// Labeled SuperSpike surrogate BPTT baseline (GC1-labeled reference).
    fn apply_superspike_bptt(&mut self, trace: &C3V3Trace, target: usize, beta: f32) -> u64 {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace, target);
        for layer_idx in (0..self.depth - 1).rev() {
            let next_op = trace.layers[layer_idx + 1].operation;
            for state in 0..self.n_states {
                let source = self.trans(layer_idx + 1, state, next_op);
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
        }

        let mut updates = vec![0.0f32; self.engine.edge_w.len()];
        let lr = self.eta;
        for (layer_idx, layer_trace) in trace.layers.iter().enumerate() {
            let Some(source) = layer_trace.fired_trans else {
                continue;
            };
            let cutoff = layer_trace.scores.iter().copied().fold(0.0f32, f32::max);
            #[allow(clippy::needless_range_loop)]
            for state in 0..self.n_states {
                let score = layer_trace.scores[state];
                let surrogate = 1.0 / (1.0 + beta * (score - cutoff).abs()).powi(2);
                let delta = layer_signal[layer_idx][state];
                if let Some(edge) =
                    edge_index_local(&self.engine.conn, source, self.output(layer_idx, state))
                {
                    updates[edge] += lr * delta * surrogate;
                }
            }
        }

        let mut changed = 0u64;
        for (edge, delta) in updates.into_iter().enumerate() {
            if delta.abs() <= f32::EPSILON {
                continue;
            }
            let weight = (self.engine.edge_w[edge] + delta).clamp(-8.0, 8.0);
            self.engine.edge_w[edge] = weight;
            self.engine.syn.set_weight_keeping_delay(edge, weight);
            changed = changed.saturating_add(1);
        }
        changed
    }
}

/// Trace of a single layer during a `C3V3SpikingGraph::forward` rollout.
#[derive(Clone, Debug)]
pub struct C3V3LayerTrace {
    pub layer: usize,
    pub operation: usize,
    pub fired_trans: Option<CellId>,
    pub scores: Vec<f32>,
    pub predicted_next: usize,
}

/// Trace of a full multi-layer spiking rollout.
#[derive(Clone, Debug)]
pub struct C3V3Trace {
    pub target: usize,
    pub prediction: usize,
    pub layers: Vec<C3V3LayerTrace>,
    saved_cells: Vec<Cell>,
    pub activity_sparsity: f32,
}

struct SeedArmOutcome {
    accuracy: f32,
    audit: ReadoutAudit,
    mean_activity_sparsity: f32,
    oracle_pulses_applied: u64,
    test_weights_unchanged: bool,
}

fn run_seed_arm(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    split: &DisjointCreditDepthSplit,
    arm: C3V3Arm,
) -> SeedArmOutcome {
    let mut graph = C3V3SpikingGraph::new(config, seed, depth);
    let mut shuffle_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x5A0F_F1E5));

    let mut sparsity_sum = 0.0f64;
    let mut sparsity_count = 0u64;

    for example in &split.train {
        let trace = graph.forward(example);
        sparsity_sum += f64::from(trace.activity_sparsity);
        sparsity_count += 1;
        let target_override = if arm == C3V3Arm::ShuffledTargetControl {
            Some(shuffle_rng.gen_index(config.n_states))
        } else {
            None
        };
        let _ = graph.learn_and_finish(trace, arm, true, config.surrogate_beta, target_override);
    }

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut predictions = Vec::with_capacity(split.test.len());
    let mut truths = Vec::with_capacity(split.test.len());
    let mut probe = StimulusProbe::new();

    for example in &split.test {
        let trace = graph.forward(example);
        sparsity_sum += f64::from(trace.activity_sparsity);
        sparsity_count += 1;
        if let Some(final_layer) = trace.layers.last() {
            probe.observe_f32(&final_layer.scores);
        }
        predictions.push(trace.prediction);
        truths.push(example.target);
        let _ = graph.learn_and_finish(trace, arm, false, config.surrogate_beta, None);
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    let audit = ReadoutAudit::new_multiclass(&predictions, &truths, config.n_states, Some(&probe));

    SeedArmOutcome {
        accuracy: audit.accuracy,
        audit,
        mean_activity_sparsity: if sparsity_count == 0 {
            0.0
        } else {
            (sparsity_sum / sparsity_count as f64) as f32
        },
        oracle_pulses_applied: graph.oracle_pulses_applied(),
        test_weights_unchanged: before_test == after_test,
    }
}

/// Multi-layer spiking C3 v3 runner.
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
        assert!(config.n_states >= 2);
        assert!(config.n_operations >= 2);

        let mut depth_results = Vec::new();
        let mut total_sparsity = 0.0f64;
        let mut total_sparsity_n = 0usize;
        let mut zero_oracle_pulses_verified = true;
        let mut all_audits_non_degenerate = true;

        for depth in config.min_depth..=config.max_depth {
            let mut per_arm_acc: BTreeMap<C3V3Arm, Vec<f32>> = C3V3Arm::ALL
                .into_iter()
                .map(|a| (a, Vec::with_capacity(config.n_seeds)))
                .collect();
            let mut per_arm_sparsity: BTreeMap<C3V3Arm, Vec<f32>> = C3V3Arm::ALL
                .into_iter()
                .map(|a| (a, Vec::with_capacity(config.n_seeds)))
                .collect();
            let mut per_arm_fatal: BTreeMap<C3V3Arm, usize> =
                C3V3Arm::ALL.into_iter().map(|a| (a, 0)).collect();
            let mut per_arm_min_states: BTreeMap<C3V3Arm, usize> =
                C3V3Arm::ALL.into_iter().map(|a| (a, usize::MAX)).collect();
            let mut per_arm_min_preds: BTreeMap<C3V3Arm, usize> =
                C3V3Arm::ALL.into_iter().map(|a| (a, usize::MAX)).collect();
            let mut min_test_samples = usize::MAX;

            for seed in config.seeds() {
                let split = partition_disjoint_split(
                    seed,
                    depth,
                    config.n_states,
                    config.n_operations,
                    config.n_train,
                    config.n_test,
                );
                split.assert_zero_overlap();
                min_test_samples = min_test_samples.min(split.test.len());

                for arm in C3V3Arm::ALL {
                    let outcome = run_seed_arm(config, seed, depth, &split, arm);
                    assert!(
                        outcome.test_weights_unchanged,
                        "test-time weight mutation detected for {}",
                        arm.as_str()
                    );
                    if outcome.oracle_pulses_applied > 0 {
                        zero_oracle_pulses_verified = false;
                    }
                    let fatal = outcome.audit.fatal_defects();
                    if !fatal.is_empty() {
                        *per_arm_fatal.get_mut(&arm).expect("arm fatal") += fatal.len();
                        if !arm.is_negative_control()
                            || fatal.contains(&Degeneracy::StimulusNotDelivered)
                            || fatal.contains(&Degeneracy::SingleClassEvalSet)
                        {
                            all_audits_non_degenerate = false;
                        }
                    }
                    let states = outcome.audit.n_distinct_states.unwrap_or(0);
                    let entry_states = per_arm_min_states.get_mut(&arm).expect("arm states");
                    *entry_states = (*entry_states).min(states);
                    let entry_preds = per_arm_min_preds.get_mut(&arm).expect("arm preds");
                    *entry_preds = (*entry_preds).min(outcome.audit.n_distinct_predictions);

                    per_arm_acc
                        .get_mut(&arm)
                        .expect("arm acc")
                        .push(outcome.accuracy);
                    per_arm_sparsity
                        .get_mut(&arm)
                        .expect("arm sparsity")
                        .push(outcome.mean_activity_sparsity);
                    total_sparsity += f64::from(outcome.mean_activity_sparsity);
                    total_sparsity_n += 1;
                }
            }

            for arm in C3V3Arm::ALL {
                let values = per_arm_acc.remove(&arm).expect("arm values");
                let sp = per_arm_sparsity.remove(&arm).expect("arm sparsity");
                let ci = summarize_seed_accuracies(depth, &values);
                let mean_sp = if sp.is_empty() {
                    0.0
                } else {
                    sp.iter().sum::<f32>() / sp.len() as f32
                };
                depth_results.push(C3V3DepthResult {
                    arm,
                    depth,
                    mean_accuracy: ci.mean,
                    variance_accuracy: ci.variance,
                    ci_lower: ci.ci_lower,
                    ci_upper: ci.ci_upper,
                    seed_accuracies: values,
                    min_test_samples: if min_test_samples == usize::MAX {
                        0
                    } else {
                        min_test_samples
                    },
                    mean_activity_sparsity: mean_sp,
                    fatal_audit_defects: per_arm_fatal[&arm],
                    min_distinct_states: if per_arm_min_states[&arm] == usize::MAX {
                        0
                    } else {
                        per_arm_min_states[&arm]
                    },
                    min_distinct_predictions: if per_arm_min_preds[&arm] == usize::MAX {
                        0
                    } else {
                        per_arm_min_preds[&arm]
                    },
                });
            }
        }

        let chance = 1.0 / config.n_states.max(1) as f32;
        let control_chance_ceiling = (chance + 0.20).min(config.accuracy_floor);
        let mut controls_within_chance = true;
        let mut underpowered = false;

        for dr in &depth_results {
            if dr.min_test_samples < MIN_EVAL_SAMPLES {
                underpowered = true;
            }
            if dr.arm.is_negative_control() && dr.ci_lower >= control_chance_ceiling {
                controls_within_chance = false;
            }
        }

        let arm_results: Vec<C3V3ArmResult> = C3V3Arm::ALL
            .into_iter()
            .map(|arm| {
                let summaries: Vec<DepthCiSummary> = depth_results
                    .iter()
                    .filter(|r| r.arm == arm)
                    .map(|r| summarize_seed_accuracies(r.depth, &r.seed_accuracies))
                    .collect();
                let d_star = compute_ci_gated_d_star(&summaries, config.accuracy_floor);
                if arm.is_negative_control() && d_star.is_some() {
                    controls_within_chance = false;
                }
                let fatal_audit_defects = depth_results
                    .iter()
                    .filter(|r| r.arm == arm)
                    .map(|r| r.fatal_audit_defects)
                    .sum();
                C3V3ArmResult {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                    fatal_audit_defects,
                }
            })
            .collect();

        let verdict = if !all_audits_non_degenerate
            || !controls_within_chance
            || !zero_oracle_pulses_verified
            || underpowered
        {
            C3V3Verdict::InvalidHarness
        } else if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V3Verdict::Pilot
        } else {
            C3V3Verdict::Measured
        };

        C3V3Report {
            protocol_version: C3_V3_PROTOCOL_VERSION,
            verdict,
            depth_results,
            arm_results,
            mean_activity_sparsity: if total_sparsity_n == 0 {
                0.0
            } else {
                (total_sparsity / total_sparsity_n as f64) as f32
            },
            controls_within_chance,
            all_audits_non_degenerate,
            zero_oracle_pulses_verified,
        }
    }

    pub fn render_markdown(report: &C3V3Report, config: &C3V3Config) -> String {
        let mut md = String::new();
        md.push_str("# C3 v3 — multi-layer spiking CSR credit-assignment benchmark\n\n");
        if report.verdict == C3V3Verdict::InvalidHarness {
            md.push_str(
                "> **HARNESS DEFECT — scientific verdict refused.** At least one arm \
                 failed `ReadoutAudit` / `StimulusProbe`, a negative control breached \
                 chance bounds, or held-out evaluation fell below `MIN_EVAL_SAMPLES`.\n\n",
            );
        }
        md.push_str(
            "**Exploratory post-G2 protocol (`c3v3-*`).** Canonical C1 protocol-v2 \
             hash `c1-118207fbc3eaba53` remains a FAIL. Frozen `c3-*`, `c3v2-*`, and \
             `c3-bptt-*` presets remain unchanged for historical provenance.\n\n",
        );
        let chance = 1.0 / config.n_states.max(1) as f32;
        md.push_str(&format!(
            "- protocol version: {}\n\
             - verdict: **{}**\n\
             - seeds: {}\n\
             - depth sweep: {}..={}\n\
             - states / operations: {} / {} (chance = {:.4})\n\
             - train / test budget per depth×seed: {} / {}\n\
             - D* accuracy floor (contiguous 95% t-CI lower bound): {:.3}\n\
             - mean activity sparsity (GC7): {:.6}\n\
             - zero oracle pulses in non-oracle arms: {}\n\
             - negative controls within chance: {}\n\
             - readout audits non-degenerate: {}\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.n_states,
            config.n_operations,
            chance,
            config.n_train,
            config.n_test,
            config.accuracy_floor,
            report.mean_activity_sparsity,
            report.zero_oracle_pulses_verified,
            report.controls_within_chance,
            report.all_audits_non_degenerate,
        ));
        if report.verdict == C3V3Verdict::Pilot {
            md.push_str(
                "> PILOT only: quick schedule validates multi-layer spiking mechanics and \
                 controls; run without `--quick` for a scientific D* measurement.\n\n",
            );
        }

        md.push_str("## Arm hashes and CI-gated contiguous D*\n\n");
        md.push_str("| arm | role | hash | D* (95% t-CI) | fatal audit defects |\n");
        md.push_str("|---|---|---|---:|---:|\n");
        for r in &report.arm_results {
            let role = if r.arm.is_negative_control() {
                "negative-control"
            } else if r.arm.is_gradient_baseline() {
                C3_V3_SUPERSPIKE_BPTT_BASELINE
            } else {
                "local-spiking"
            };
            md.push_str(&format!(
                "| `{}` | `{}` | `{}` | {} | {} |\n",
                r.arm.as_str(),
                role,
                r.config_hash,
                opt_depth(r.d_star),
                r.fatal_audit_defects
            ));
        }

        md.push_str("\n## Accuracy, 95% t-CI, readout audit, and sparsity by depth\n\n");
        md.push_str(
            "| depth | arm | mean | 95% t-CI | variance | min n_test | min states | min preds | sparsity | fatal defects |\n",
        );
        md.push_str("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|\n");
        for r in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | [{:.4}, {:.4}] | {:.6} | {} | {} | {} | {:.6} | {} |\n",
                r.depth,
                r.arm.as_str(),
                r.mean_accuracy,
                r.ci_lower,
                r.ci_upper,
                r.variance_accuracy,
                r.min_test_samples,
                r.min_distinct_states,
                r.min_distinct_predictions,
                r.mean_activity_sparsity,
                r.fatal_audit_defects
            ));
        }

        md.push_str(
            "\n## Substrate and control disclosure\n\n\
             - Every adjacent layer pair `(l, l + 1)` is wired by inter-layer CSR synapses \
               `output(l, s) -> trans(l + 1, s, op)` inside `binn_engine::Engine`.\n\
             - Operations are gated by spiking `op_ctx(l, op) -> trans(l, s, op)` coincidence \
               inputs rather than Rust `state = predicted_next` winner re-injection.\n\
             - Train and test splits are deterministically partitioned with 0.00% exact \
               `(start, operations)` overlap.\n\
             - Zero oracle correction pulses are executed, and `ThreeFactor::reset_pairing_state()` \
               isolates every trial boundary.\n",
        );
        md
    }
}

fn opt_depth(depth: Option<usize>) -> String {
    depth
        .map(|value| value.to_string())
        .unwrap_or_else(|| "none".into())
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|value| (*value - max).exp()).collect();
    let sum = exp.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    exp.into_iter().map(|value| value / sum).collect()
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

fn fingerprint_weights(weights: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in weights {
        hash ^= u64::from(value.to_bits());
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_data::exact_overlap_count;

    #[test]
    fn topology_has_nonzero_interlayer_csr_synapses_and_zero_rust_winner_reinjection() {
        let config = C3V3Config::quick();
        let depth = 4;
        let mut graph = C3V3SpikingGraph::new(&config, 17, depth);

        // 1. Every adjacent layer pair (l, l + 1) has n_states * n_operations CSR synapses.
        for layer in 0..(depth - 1) {
            let count = graph.interlayer_synapse_count(layer);
            assert_eq!(
                count,
                config.n_states * config.n_operations,
                "layer {layer} -> {} missing inter-layer CSR synapses",
                layer + 1
            );
        }

        // 2. Normal forward propagates through all layers via spiking coincidence.
        let split = partition_disjoint_split(
            17,
            depth,
            config.n_states,
            config.n_operations,
            config.n_train,
            config.n_test,
        );
        let example = &split.test[0];
        let intact_trace = graph.forward(example);
        for layer_trace in &intact_trace.layers {
            assert!(
                layer_trace.fired_trans.is_some(),
                "layer {} transition cell did not fire naturally",
                layer_trace.layer
            );
            assert!(
                layer_trace.scores.iter().any(|&v| v.abs() > 1e-6),
                "layer {} output received zero synaptic charge",
                layer_trace.layer
            );
        }
        let _ = graph.learn_and_finish(
            intact_trace,
            C3V3Arm::ZeroPlasticityControl,
            false,
            5.0,
            None,
        );

        // 3. Severing inter-layer CSR synapses between layer 0 and layer 1 must stop
        //    layer 1+ from receiving any state signal — proving zero Rust-side winner
        //    re-injection in `forward()`.
        let mut severed = C3V3SpikingGraph::new(&config, 17, depth);
        for s in 0..config.n_states {
            let pre = severed.output(0, s) as usize;
            let start = severed.engine.conn.row_ptr[pre] as usize;
            let end = severed.engine.conn.row_ptr[pre + 1] as usize;
            for edge_idx in start..end {
                severed.engine.edge_w[edge_idx] = 0.0;
                severed.engine.syn.set_weight_keeping_delay(edge_idx, 0.0);
            }
        }
        let severed_trace = severed.forward(example);
        assert!(
            severed_trace.layers[0].fired_trans.is_some(),
            "layer 0 should still fire from state_in + op_ctx"
        );
        assert!(
            severed_trace.layers[1].fired_trans.is_none(),
            "layer 1 fired despite severed inter-layer CSR synapses (Rust routing leak!)"
        );
        assert!(
            severed_trace.layers[1]
                .scores
                .iter()
                .all(|&v| v.abs() <= 1e-6),
            "layer 1 outputs received charge despite severed inter-layer CSR synapses"
        );
    }

    #[test]
    fn disjoint_splits_zero_overlap_and_min_eval_samples_across_all_c3_depths() {
        let cfg = C3V3Config::scientific();
        for depth in cfg.min_depth..=cfg.max_depth {
            let split = partition_disjoint_split(
                cfg.seeds()[0],
                depth,
                cfg.n_states,
                cfg.n_operations,
                cfg.n_train,
                cfg.n_test,
            );
            assert_eq!(
                exact_overlap_count(&split.train, &split.test),
                0,
                "depth {depth} leaked train/test overlap"
            );
            assert!(
                split.test.len() >= MIN_EVAL_SAMPLES,
                "depth {depth} test set {} < MIN_EVAL_SAMPLES ({MIN_EVAL_SAMPLES})",
                split.test.len()
            );
        }
    }

    #[test]
    fn quick_v3_controls_within_chance_and_no_fatal_audit_defects_and_deterministic() {
        let mut cfg = C3V3Config::quick();
        cfg.kill_gate_override = true;
        cfg.n_seeds = 2;
        cfg.max_depth = 2;
        cfg.n_train = 60;
        cfg.n_test = MIN_EVAL_SAMPLES;

        let mut runner_a = C3V3Runner::new();
        let report_a = runner_a.run(&cfg);
        let mut runner_b = C3V3Runner::new();
        let report_b = runner_b.run(&cfg);

        // GC3 same-seed bit determinism.
        assert_eq!(report_a, report_b);
        assert_eq!(report_a.verdict, C3V3Verdict::Pilot);
        assert!(report_a.zero_oracle_pulses_verified);
        assert!(report_a.controls_within_chance);
        assert!(report_a.all_audits_non_degenerate);
        assert!(report_a.mean_activity_sparsity > 0.0);
        assert!(report_a.mean_activity_sparsity < 1.0);

        let chance = 1.0 / cfg.n_states as f32;
        for dr in &report_a.depth_results {
            if dr.arm.is_negative_control() {
                assert!(
                    dr.mean_accuracy < chance + 0.20,
                    "negative control {} depth {} exceeded chance band: {:.4}",
                    dr.arm.as_str(),
                    dr.depth,
                    dr.mean_accuracy
                );
            } else {
                assert_eq!(
                    dr.fatal_audit_defects,
                    0,
                    "healthy arm {} depth {} had fatal ReadoutAudit defects",
                    dr.arm.as_str(),
                    dr.depth
                );
            }
        }
        assert_eq!(
            report_a.arm_result(C3V3Arm::ShuffledTargetControl).d_star,
            None
        );
        assert_eq!(
            report_a.arm_result(C3V3Arm::ZeroPlasticityControl).d_star,
            None
        );

        let md = C3V3Runner::render_markdown(&report_a, &cfg);
        assert!(md.contains("c3v3-"));
        assert!(md.contains("activity sparsity"));
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn v3_refuses_without_override() {
        let cfg = C3V3Config::quick();
        let mut runner = C3V3Runner::new();
        let _ = runner.run(&cfg);
    }
}
