//! Protocol v4 C3 top-k margin routing with `CandidateSpike` counterfactual eligibility.
//!
//! Replaces hard 1-winner `k_wta(&scores, 1)` with configurable top-k routing
//! (`k >= 2`) via [`binn_areas::k_wta_with_margin`], queues near-miss losers via
//! [`ThreeFactor::queue_candidate_spikes`], and isolates trials via
//! [`ThreeFactor::reset_pairing_state`]. Canonical `runner_c3_v2.rs`, `results/`,
//! and `hybrid-results/` remain untouched.

use std::collections::BTreeSet;

use rayon::prelude::*;

use binn_areas::k_wta_with_margin;
use binn_core::{Csr, Rng, Tick};
use binn_data::{compose_target, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_learn::{
    margin_weight, CandidateSpike, FixedRandomFeedback, PostSynapticCredit, ThreeFactor,
};

use crate::c3_v4_config::{C3V4Arm, C3V4Config, C3V4RoutingMode, C3_V4_PROTOCOL_VERSION};
use crate::guards::{ReadoutAudit, StimulusProbe, Z_95};
use crate::runner::{clear_eligibility, mean, std_error};

/// Preregistered Protocol v4 kill gate verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V4KillVerdict {
    Pass,
    Kill,
}

impl C3V4KillVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Kill => "KILL",
        }
    }
}

/// Schedule classification (pilot vs full scientific run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V4ScheduleKind {
    Pilot,
    Scientific,
}

impl C3V4ScheduleKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Scientific => "SCIENTIFIC",
        }
    }
}

/// Disjoint train/test split for one `(seed, depth)` cell.
#[derive(Clone, Debug)]
pub struct DisjointDepthSplit {
    pub train_pool: Vec<CreditDepthExample>,
    pub train_schedule: Vec<CreditDepthExample>,
    pub test: Vec<CreditDepthExample>,
    pub zero_overlap_enforced: bool,
}

impl DisjointDepthSplit {
    /// Build a deterministic split for `(seed, depth)`.
    ///
    /// For `depth >= 4`, enumerates all `n_states * 2^depth` unique examples,
    /// partitions strictly 75% train / 25% test with verified zero overlap,
    /// and cycles shuffled epochs of `train_pool` to fill `config.n_train`.
    pub fn new(config: &C3V4Config, seed: u64, depth: usize) -> Self {
        let mut universe = enumerate_examples(depth, config.n_states);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        shuffle_slice(&mut universe, &mut rng);

        let (train_pool, test, zero_overlap_enforced) = if depth >= 4 {
            let n_total = universe.len();
            let n_train_pool = (n_total * 3) / 4;
            let train_pool = universe[..n_train_pool].to_vec();
            let test = universe[n_train_pool..].to_vec();
            assert!(
                verify_zero_overlap(&train_pool, &test),
                "disjoint 75/25 split violated zero-overlap contract at depth {depth}"
            );
            (train_pool, test, true)
        } else {
            let train_pool = universe.clone();
            let test = universe;
            (train_pool, test, false)
        };

        let mut train_schedule = Vec::with_capacity(config.n_train);
        let mut epoch_buf = train_pool.clone();
        while train_schedule.len() < config.n_train {
            shuffle_slice(&mut epoch_buf, &mut rng);
            for ex in &epoch_buf {
                if train_schedule.len() >= config.n_train {
                    break;
                }
                train_schedule.push(ex.clone());
            }
        }

        Self {
            train_pool,
            train_schedule,
            test,
            zero_overlap_enforced,
        }
    }
}

fn enumerate_examples(depth: usize, n_states: usize) -> Vec<CreditDepthExample> {
    let n_op_seqs = 1usize << depth;
    let mut out = Vec::with_capacity(n_states * n_op_seqs);
    for start in 0..n_states {
        for mask in 0..n_op_seqs {
            let operations: Vec<usize> = (0..depth).map(|bit| (mask >> bit) & 1).collect();
            let target = compose_target(start, &operations, n_states);
            out.push(CreditDepthExample {
                start,
                operations,
                target,
            });
        }
    }
    out
}

fn shuffle_slice<T>(items: &mut [T], rng: &mut Rng) {
    if items.len() <= 1 {
        return;
    }
    for i in (1..items.len()).rev() {
        let j = rng.gen_index(i + 1);
        items.swap(i, j);
    }
}

pub fn verify_zero_overlap(train: &[CreditDepthExample], test: &[CreditDepthExample]) -> bool {
    let train_keys: BTreeSet<(usize, Vec<usize>)> = train
        .iter()
        .map(|ex| (ex.start, ex.operations.clone()))
        .collect();
    test.iter()
        .all(|ex| !train_keys.contains(&(ex.start, ex.operations.clone())))
}

/// Per-trial diagnostic metrics collected from the spiking engine.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrialDiagnostics {
    pub eligibility_nonzero_fraction: f32,
    pub candidate_spikes_offered: usize,
    pub candidate_spikes_queued: usize,
    pub negative_eligibility_edges: usize,
    pub total_edges: usize,
}

/// Outcome of training and evaluating one seed on one `(routing, arm, depth, lr)` cell.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedCellOutcome {
    pub seed: u64,
    pub accuracy: f32,
    pub mean_eligibility_nonzero_fraction: f32,
    pub mean_candidate_spikes_offered: f32,
    pub mean_candidate_spikes_queued: f32,
    pub negative_eligibility_fraction: f32,
    pub param_count: usize,
    pub test_weights_unchanged: bool,
    pub zero_overlap_enforced: bool,
    pub readout_distinct_states: usize,
}

/// Aggregated result for one `(routing, arm, depth)` cell across fresh test seeds.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V4CellResult {
    pub routing: C3V4RoutingMode,
    pub arm: C3V4Arm,
    pub depth: usize,
    pub selected_lr: f32,
    pub val_mean_accuracy: f32,
    pub mean_accuracy: f32,
    pub std_error_accuracy: f32,
    pub lcb_95: f32,
    pub seed_accuracies: Vec<f32>,
    pub mean_eligibility_nonzero_fraction: f32,
    pub mean_candidate_spikes_queued: f32,
    pub negative_eligibility_fraction: f32,
    pub param_count: usize,
    pub all_test_weights_unchanged: bool,
    pub zero_overlap_enforced: bool,
}

/// Summary per `(routing, arm)` pair including `D*` and depth-6 gap closure.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V4ArmSummary {
    pub routing: C3V4RoutingMode,
    pub arm: C3V4Arm,
    pub config_hash: String,
    pub d_star: Option<usize>,
    pub depth6_mean: Option<f32>,
    pub depth6_lcb_95: Option<f32>,
    pub depth6_gap_closed_mean: Option<f32>,
    pub depth6_gap_closed_lcb_95: Option<f32>,
    pub mean_eligibility_nonzero_fraction: f32,
    pub mean_candidate_spikes_queued: f32,
}

/// Full Protocol v4 C3 top-k margin routing report.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V4Report {
    pub protocol_version: u64,
    pub schedule: C3V4ScheduleKind,
    pub kill_verdict: C3V4KillVerdict,
    pub kill_reason: String,
    pub cells: Vec<C3V4CellResult>,
    pub summaries: Vec<C3V4ArmSummary>,
    pub all_param_counts_matched: bool,
    pub all_test_weights_unchanged: bool,
    pub all_depth_ge_4_zero_overlap: bool,
}

impl C3V4Report {
    pub fn cell(
        &self,
        routing: C3V4RoutingMode,
        arm: C3V4Arm,
        depth: usize,
    ) -> Option<&C3V4CellResult> {
        self.cells
            .iter()
            .find(|c| c.routing == routing && c.arm == arm && c.depth == depth)
    }

    pub fn summary(&self, routing: C3V4RoutingMode, arm: C3V4Arm) -> Option<&C3V4ArmSummary> {
        self.summaries
            .iter()
            .find(|s| s.routing == routing && s.arm == arm)
    }
}

/// Spiking event-engine C3 graph with configurable top-k margin routing and `CandidateSpike`.
pub struct C3V4SpikingGraph {
    pub engine: Engine,
    pub learner: ThreeFactor,
    dfa_feedback: FixedRandomFeedback,
    dfp_feedback: Vec<Vec<Vec<f32>>>,
    kp_feedback: Vec<Vec<Vec<f32>>>,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    t_cursor: Tick,
    reset_pairing_between_trials: bool,
}

impl C3V4SpikingGraph {
    pub fn new(config: &C3V4Config, seed: u64, depth: usize, lr: f32) -> Self {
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
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F4_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| config.init_w + (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);

        let mut fb_rng = Rng::new(seed ^ 0xDF00_C3F4);
        let dfp_feedback = (0..depth)
            .map(|_| {
                (0..config.n_states)
                    .map(|_| {
                        (0..config.n_states)
                            .map(|_| (fb_rng.next_f32() - 0.5) * 0.5)
                            .collect()
                    })
                    .collect()
            })
            .collect();

        let mut kp_rng = Rng::new(seed ^ 0x4B50_C3F4);
        let kp_feedback = (0..depth.saturating_sub(1))
            .map(|_| {
                (0..config.n_states)
                    .map(|_| {
                        (0..config.n_states)
                            .map(|_| (kp_rng.next_f32() - 0.5) * 0.5)
                            .collect()
                    })
                    .collect()
            })
            .collect();

        Self {
            learner: ThreeFactor::new(lr, config.lambda, config.tau_e),
            dfa_feedback: FixedRandomFeedback::new(n_cells, config.n_states, seed ^ 0xDFA0_C3F4),
            dfp_feedback,
            kp_feedback,
            engine,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
            layer_stride,
            t_cursor: 0,
            reset_pairing_between_trials: true,
        }
    }

    pub fn param_count(&self) -> usize {
        self.engine.edge_w.len()
    }

    pub fn set_reset_pairing_between_trials(&mut self, enabled: bool) {
        self.reset_pairing_between_trials = enabled;
    }

    fn source(&self, layer: usize, state: usize, operation: usize) -> CellId {
        (layer * self.layer_stride + state * self.n_operations + operation) as CellId
    }

    fn output(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + self.n_states * self.n_operations + state) as CellId
    }

    fn state_from_output(&self, layer: usize, cell: CellId) -> usize {
        (cell as usize) - (layer * self.layer_stride + self.n_states * self.n_operations)
    }

    /// Execute one forward pass through the spiking event engine using `k_wta_with_margin`
    /// and queuing near-miss losers as `CandidateSpike` events when `candidate_scale > 0`.
    pub fn forward(
        &mut self,
        example: &CreditDepthExample,
        routing_k: usize,
        candidate_scale: f32,
        margin_sigma_frac: f32,
        queue_candidates: bool,
    ) -> V4DepthTrace {
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let mut active_states = vec![example.start];
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;
        let mut total_offered = 0usize;
        let mut total_queued = 0usize;

        let mut last_prediction = example.start;
        for (layer, &operation) in example.operations.iter().enumerate() {
            let outputs: Vec<CellId> = (0..self.n_states)
                .map(|next| self.output(layer, next))
                .collect();
            for &output in &outputs {
                self.engine.cell_mut(output).theta = f32::INFINITY;
            }
            for &state in &active_states {
                let source = self.source(layer, state, operation);
                self.engine.force_spike(source, at);
            }
            let score_at = at + self.engine.max_synaptic_delay().max(1);
            let _ = self.engine.step_until(score_at);

            let scores: Vec<(CellId, f32)> = outputs
                .iter()
                .map(|&output| {
                    self.engine.cell_mut(output).advance_to(score_at);
                    (output, self.engine.cell(output).v)
                })
                .collect();

            let k_clamped = routing_k.clamp(1, self.n_states);
            let (winners, v_boundary) = k_wta_with_margin(&scores, k_clamped);
            let top_cell = top_winner_cell(&scores);
            last_prediction = self.state_from_output(layer, top_cell);

            for &output in &outputs {
                self.engine.cell_mut(output).v = 0.0;
            }

            let winner_at = score_at + 1;
            for &winner in &winners {
                self.engine.force_spike(winner, winner_at);
            }
            let _ = self.engine.step_until(winner_at + 1);

            if queue_candidates && candidate_scale.is_finite() && candidate_scale > 0.0 {
                let candidates = build_candidate_spikes(
                    &scores,
                    &winners,
                    v_boundary,
                    winner_at,
                    candidate_scale,
                    margin_sigma_frac,
                );
                total_offered += candidates.len();
                total_queued += self.learner.queue_candidate_spikes(candidates);
            }

            let winner_states: Vec<usize> = winners
                .iter()
                .map(|&cell| self.state_from_output(layer, cell))
                .collect();
            layers.push(V4LayerTrace {
                operation,
                scores: scores.iter().map(|(_, s)| *s).collect(),
                winner_states: winner_states.clone(),
            });

            active_states = winner_states;
            at = winner_at + 3;
        }

        V4DepthTrace {
            target: example.target,
            prediction: last_prediction,
            layers,
            saved_cells: saved,
            candidate_spikes_offered: total_offered,
            candidate_spikes_queued: total_queued,
        }
    }

    /// Apply forward-only three-factor plasticity (no oracle per-layer targets) and
    /// reset dynamic and pairing state at the trial boundary.
    pub fn learn_and_finish(
        &mut self,
        trace: V4DepthTrace,
        arm: C3V4Arm,
        train: bool,
    ) -> TrialDiagnostics {
        let total_edges = self.engine.syn.len();
        let mut diag = TrialDiagnostics {
            candidate_spikes_offered: trace.candidate_spikes_offered,
            candidate_spikes_queued: trace.candidate_spikes_queued,
            total_edges,
            ..TrialDiagnostics::default()
        };

        if train {
            // Absorb real spikes + queued CandidateSpike events into synapse eligibility
            // before inspecting eligibility coverage, then apply weights with ThreeFactor.
            self.learner.observe_spikes(&mut self.engine);
            let (nonzero_edges, negative_edges) = inspect_eligibility(&self.engine);
            diag.eligibility_nonzero_fraction = if total_edges > 0 {
                nonzero_edges as f32 / total_edges as f32
            } else {
                0.0
            };
            diag.negative_eligibility_edges = negative_edges;

            let signal = match arm {
                C3V4Arm::Ftp2026 => self.ftp_credit(&trace),
                C3V4Arm::Dfp2026 => self.dfp_credit_and_adapt(&trace),
                C3V4Arm::DkpPc2026 => self.dkp_pc_credit_and_adapt(&trace),
                C3V4Arm::DfaFixed => self.dfa_credit(&trace),
                C3V4Arm::BpttTerminal => {
                    unreachable!("bptt-terminal runs on SmoothBpttModel, not C3V4SpikingGraph")
                }
            };
            let _ = self
                .learner
                .update_with_credit_counted(&mut self.engine, &signal);
            clear_eligibility(&mut self.engine);
        } else {
            // Eval mode: consume spikes without modifying weights.
            self.learner.observe_spikes(&mut self.engine);
            clear_eligibility(&mut self.engine);
        }

        self.reset_dynamic_state(&trace.saved_cells);
        self.engine.close_inhibited_cycle();
        if self.reset_pairing_between_trials {
            self.learner.reset_pairing_state();
        }
        self.t_cursor = self.engine.time() + 5;
        diag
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

    fn terminal_error(&self, trace: &V4DepthTrace) -> Vec<f32> {
        let final_layer = trace.layers.last().expect("depth >= 1");
        let probs = softmax(&final_layer.scores);
        probs
            .into_iter()
            .enumerate()
            .map(|(state, p)| f32::from(state == trace.target) - p)
            .collect()
    }

    /// `dfa-fixed`: immutable random direct feedback from terminal error.
    fn dfa_credit(&self, trace: &V4DepthTrace) -> PostSynapticCredit {
        let terminal = self.terminal_error(trace);
        let mut signal = self.dfa_feedback.project(&terminal);
        for (state, &val) in terminal.iter().enumerate() {
            signal.set(self.output(self.depth - 1, state), val);
        }
        signal
    }

    /// `dfp-2026`: locally adapted direct feedback plasticity (Kolen-Pollack local feedback update).
    fn dfp_credit_and_adapt(&mut self, trace: &V4DepthTrace) -> PostSynapticCredit {
        let terminal = self.terminal_error(trace);
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for (state, &val) in terminal.iter().enumerate() {
            signal.set(self.output(self.depth - 1, state), val);
        }
        let fb_lr = (self.learner.eta * 0.25).min(0.05);
        for layer in 0..self.depth.saturating_sub(1) {
            let probs = softmax(&trace.layers[layer].scores);
            for state in 0..self.n_states {
                let mut proj = 0.0f32;
                for (cls, &err) in terminal.iter().enumerate() {
                    proj += self.dfp_feedback[layer][state][cls] * err;
                }
                signal.set(self.output(layer, state), proj);
                // Local correlation update with decay to prevent unbounded feedback growth.
                for (cls, &err) in terminal.iter().enumerate() {
                    let b = &mut self.dfp_feedback[layer][state][cls];
                    *b += fb_lr * (probs[state] * err - 0.01 * *b);
                    *b = b.clamp(-2.0, 2.0);
                }
            }
        }
        signal
    }

    /// `ftp-2026`: forward-time local postsynaptic credit through current outgoing CSR weights.
    fn ftp_credit(&self, trace: &V4DepthTrace) -> PostSynapticCredit {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace);
        for layer in (0..self.depth - 1).rev() {
            let next_op = trace.layers[layer + 1].operation;
            let probs = softmax(&trace.layers[layer].scores);
            for state in 0..self.n_states {
                let source = self.source(layer + 1, state, next_op);
                let mut acc = 0.0f32;
                for (next, &next_signal) in layer_signal[layer + 1].iter().enumerate() {
                    if let Some(edge) =
                        edge_index_local(&self.engine.conn, source, self.output(layer + 1, next))
                    {
                        acc += self.engine.edge_w[edge] * next_signal;
                    }
                }
                layer_signal[layer][state] = acc * (0.25 + probs[state]);
            }
        }
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for (layer, values) in layer_signal.iter().enumerate() {
            for (state, &value) in values.iter().enumerate() {
                signal.set(self.output(layer, state), value);
            }
        }
        signal
    }

    /// `dkp-pc-2026`: direct Kolen-Pollack predictive coding with local layer-wise feedback weights.
    fn dkp_pc_credit_and_adapt(&mut self, trace: &V4DepthTrace) -> PostSynapticCredit {
        let mut layer_signal = vec![vec![0.0f32; self.n_states]; self.depth];
        layer_signal[self.depth - 1] = self.terminal_error(trace);
        let kp_lr = (self.learner.eta * 0.25).min(0.05);
        for layer in (0..self.depth - 1).rev() {
            let probs = softmax(&trace.layers[layer].scores);
            for state in 0..self.n_states {
                let mut acc = 0.0f32;
                for next in 0..self.n_states {
                    acc += self.kp_feedback[layer][next][state] * layer_signal[layer + 1][next];
                }
                layer_signal[layer][state] = acc;
            }
            for next in 0..self.n_states {
                let next_err = layer_signal[layer + 1][next];
                for state in 0..self.n_states {
                    let q = &mut self.kp_feedback[layer][next][state];
                    *q += kp_lr * (next_err * probs[state] - 0.02 * *q);
                    *q = q.clamp(-2.0, 2.0);
                }
            }
        }
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for (layer, values) in layer_signal.iter().enumerate() {
            for (state, &value) in values.iter().enumerate() {
                signal.set(self.output(layer, state), value);
            }
        }
        signal
    }
}

#[derive(Clone, Debug)]
pub struct V4LayerTrace {
    pub operation: usize,
    pub scores: Vec<f32>,
    pub winner_states: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct V4DepthTrace {
    pub target: usize,
    pub prediction: usize,
    pub layers: Vec<V4LayerTrace>,
    pub saved_cells: Vec<Cell>,
    pub candidate_spikes_offered: usize,
    pub candidate_spikes_queued: usize,
}

/// Build strictly non-negative, finite near-miss `CandidateSpike` events scaled by
/// distance to the k-WTA decision boundary `v_boundary`.
pub fn build_candidate_spikes(
    scores: &[(CellId, f32)],
    winners: &[CellId],
    v_boundary: f32,
    winner_at: Tick,
    candidate_scale: f32,
    margin_sigma_frac: f32,
) -> Vec<CandidateSpike> {
    if !candidate_scale.is_finite()
        || candidate_scale <= 0.0
        || !v_boundary.is_finite()
        || !margin_sigma_frac.is_finite()
        || margin_sigma_frac <= 0.0
    {
        return Vec::new();
    }
    let v_top = scores
        .iter()
        .filter(|(_, v)| v.is_finite())
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    if !v_top.is_finite() {
        return Vec::new();
    }
    let sigma = (margin_sigma_frac * (v_top - v_boundary).abs()).max(1e-4);
    let mut candidates = Vec::new();
    for &(cell, v) in scores {
        if v.is_finite() && !winners.contains(&cell) {
            let scale = candidate_scale * margin_weight(v, v_boundary, sigma);
            if scale.is_finite() && scale > 0.0 {
                candidates.push(CandidateSpike {
                    cell,
                    t: winner_at,
                    scale,
                });
            }
        }
    }
    candidates
}

fn inspect_eligibility(engine: &Engine) -> (usize, usize) {
    let mut nonzero = 0usize;
    let mut negative = 0usize;
    for syn in engine.syn.as_slice() {
        if syn.eligibility.abs() > 1e-12 {
            nonzero += 1;
        }
        if syn.eligibility < -1e-12 {
            negative += 1;
        }
    }
    (nonzero, negative)
}

/// Disclosed smooth terminal-loss BPTT reference with exact matched forward parameter count.
///
/// Uses the exact same `depth * n_states * n_operations * n_states` transition weights
/// as [`C3V4SpikingGraph`] under BINN's smooth identity-residual composition
/// (`next = prev + prev · W_l[op]`, matching `binn-hybrid-lab/src/benchmark.rs`),
/// trained solely from terminal cross-entropy loss (no per-layer oracle targets).
pub struct SmoothBpttModel {
    weights: Vec<f32>,
    depth: usize,
    n_states: usize,
    n_operations: usize,
}

impl SmoothBpttModel {
    pub fn new(config: &C3V4Config, seed: u64, depth: usize) -> Self {
        let n_params = config.matched_param_count(depth);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F4_600D));
        let weights: Vec<f32> = (0..n_params)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.04)
            .collect();
        Self {
            weights,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
        }
    }

    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    fn idx(&self, layer: usize, state: usize, op: usize, next: usize) -> usize {
        (((layer * self.n_states + state) * self.n_operations + op) * self.n_states) + next
    }

    fn forward_states(&self, example: &CreditDepthExample) -> Vec<Vec<f32>> {
        let mut states = Vec::with_capacity(self.depth + 1);
        let mut state = vec![0.0f32; self.n_states];
        state[example.start] = 1.0;
        states.push(state.clone());

        for (layer, &op) in example.operations.iter().enumerate() {
            let mut next = state.clone();
            for (pre, &pre_val) in state.iter().enumerate() {
                for (post, next_val) in next.iter_mut().enumerate() {
                    *next_val += self.weights[self.idx(layer, pre, op, post)] * pre_val;
                }
            }
            state = next;
            states.push(state.clone());
        }
        states
    }

    pub fn predict(&self, example: &CreditDepthExample) -> usize {
        let states = self.forward_states(example);
        argmax_slice(states.last().expect("depth >= 1"))
    }

    /// Analytical terminal cross-entropy gradient step across all layers.
    pub fn train_step(&mut self, example: &CreditDepthExample, lr: f32) {
        let states = self.forward_states(example);
        let final_state = states.last().expect("depth >= 1");
        let probs = softmax(final_state);
        // Ascent direction for -L = log(p_T[target]): one_hot(target) - p_T.
        let mut downstream: Vec<f32> = probs
            .into_iter()
            .enumerate()
            .map(|(s, p)| f32::from(s == example.target) - p)
            .collect();

        for layer in (0..self.depth).rev() {
            let op = example.operations[layer];
            let prev = &states[layer];
            let mut prev_credit = downstream.clone();

            for (pre, &pre_val) in prev.iter().enumerate() {
                let mut acc = 0.0f32;
                for (post, &d_val) in downstream.iter().enumerate() {
                    let w_idx = self.idx(layer, pre, op, post);
                    acc += self.weights[w_idx] * d_val;
                    let delta = (lr * pre_val * d_val).clamp(-0.5, 0.5);
                    self.weights[w_idx] = (self.weights[w_idx] + delta).clamp(-4.0, 4.0);
                }
                prev_credit[pre] += acc;
            }
            downstream = prev_credit;
        }
    }
}

/// Evaluate a single seed on one `(routing, arm, depth, lr)` configuration.
pub fn run_seed_cell(
    config: &C3V4Config,
    seed: u64,
    depth: usize,
    routing: C3V4RoutingMode,
    arm: C3V4Arm,
    lr: f32,
) -> SeedCellOutcome {
    let split = DisjointDepthSplit::new(config, seed, depth);
    if arm == C3V4Arm::BpttTerminal {
        let mut model = SmoothBpttModel::new(config, seed, depth);
        for ex in &split.train_schedule {
            model.train_step(ex, lr);
        }
        let before = fingerprint_weights(&model.weights);
        let mut probe = StimulusProbe::new();
        let mut preds_bin = Vec::with_capacity(split.test.len());
        let mut truths_bin = Vec::with_capacity(split.test.len());
        let mut correct = 0usize;
        for ex in &split.test {
            let states = model.forward_states(ex);
            let final_state = states.last().expect("depth >= 1");
            probe.observe_f32(final_state);
            let pred = argmax_slice(final_state);
            preds_bin.push(pred == 0);
            truths_bin.push(ex.target == 0);
            if pred == ex.target {
                correct += 1;
            }
        }
        let audit = ReadoutAudit::new(&preds_bin, &truths_bin, Some(&probe));
        let after = fingerprint_weights(&model.weights);
        return SeedCellOutcome {
            seed,
            accuracy: correct as f32 / split.test.len().max(1) as f32,
            mean_eligibility_nonzero_fraction: 0.0,
            mean_candidate_spikes_offered: 0.0,
            mean_candidate_spikes_queued: 0.0,
            negative_eligibility_fraction: 0.0,
            param_count: model.param_count(),
            test_weights_unchanged: before == after,
            zero_overlap_enforced: split.zero_overlap_enforced,
            readout_distinct_states: audit.n_distinct_states.unwrap_or(0),
        };
    }

    let (routing_k, candidate_scale) = match routing {
        C3V4RoutingMode::HardK1 => (1, 0.0),
        C3V4RoutingMode::TopKMargin => (config.routing_k, config.candidate_scale),
    };

    let mut graph = C3V4SpikingGraph::new(config, seed, depth, lr);
    let mut elig_frac_sum = 0.0f64;
    let mut offered_sum = 0.0f64;
    let mut queued_sum = 0.0f64;
    let mut neg_edges_sum = 0u64;
    let mut total_edges_sum = 0u64;

    for ex in &split.train_schedule {
        let trace = graph.forward(
            ex,
            routing_k,
            candidate_scale,
            config.margin_sigma_frac,
            true,
        );
        let diag = graph.learn_and_finish(trace, arm, true);
        elig_frac_sum += f64::from(diag.eligibility_nonzero_fraction);
        offered_sum += diag.candidate_spikes_offered as f64;
        queued_sum += diag.candidate_spikes_queued as f64;
        neg_edges_sum += diag.negative_eligibility_edges as u64;
        total_edges_sum += diag.total_edges as u64;
    }

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut probe = StimulusProbe::new();
    let mut preds_bin = Vec::with_capacity(split.test.len());
    let mut truths_bin = Vec::with_capacity(split.test.len());
    let mut correct = 0usize;
    for ex in &split.test {
        let trace = graph.forward(
            ex,
            routing_k,
            candidate_scale,
            config.margin_sigma_frac,
            false,
        );
        if let Some(last_layer) = trace.layers.last() {
            probe.observe_f32(&last_layer.scores);
        }
        preds_bin.push(trace.prediction == 0);
        truths_bin.push(ex.target == 0);
        if trace.prediction == ex.target {
            correct += 1;
        }
        let _ = graph.learn_and_finish(trace, arm, false);
    }
    let audit = ReadoutAudit::new(&preds_bin, &truths_bin, Some(&probe));
    let after_test = fingerprint_weights(&graph.engine.edge_w);
    let n_train = split.train_schedule.len().max(1) as f64;

    SeedCellOutcome {
        seed,
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        mean_eligibility_nonzero_fraction: (elig_frac_sum / n_train) as f32,
        mean_candidate_spikes_offered: (offered_sum / n_train) as f32,
        mean_candidate_spikes_queued: (queued_sum / n_train) as f32,
        negative_eligibility_fraction: if total_edges_sum > 0 {
            neg_edges_sum as f32 / total_edges_sum as f32
        } else {
            0.0
        },
        param_count: graph.param_count(),
        test_weights_unchanged: before_test == after_test,
        zero_overlap_enforced: split.zero_overlap_enforced,
        readout_distinct_states: audit.n_distinct_states.unwrap_or(0),
    }
}

/// Protocol v4 C3 top-k margin routing runner.
#[derive(Default)]
pub struct C3V4Runner;

impl C3V4Runner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &C3V4Config) -> C3V4Report {
        assert!(config.min_depth >= 1, "min_depth must be >= 1");
        assert!(
            config.max_depth >= config.min_depth,
            "max_depth must be >= min_depth"
        );
        assert_eq!(config.n_operations, 2, "C3 oracle defines 2 operations");
        assert!(
            config.routing_k >= 2,
            "TopKMargin routing requires routing_k >= 2"
        );
        assert!(
            config.candidate_scale.is_finite() && config.candidate_scale >= 0.0,
            "candidate_scale must be finite and non-negative"
        );
        assert!(
            !config.lr_grid.is_empty(),
            "lr_grid must contain at least one learning rate"
        );

        let val_seeds = config.val_seeds();
        let test_seeds = config.test_seeds();
        assert!(
            test_seeds.iter().all(|s| !val_seeds.contains(s)),
            "validation and test seeds must be strictly disjoint"
        );

        let mut cells = Vec::new();
        let mut all_param_counts_matched = true;
        let mut all_test_weights_unchanged = true;
        let mut all_depth_ge_4_zero_overlap = true;

        // Run smooth bptt-terminal once per depth (stored under TopKMargin for reference),
        // and all 4 local arms under both HardK1 and TopKMargin.
        let mut schedule_pairs: Vec<(C3V4RoutingMode, C3V4Arm)> = Vec::new();
        schedule_pairs.push((C3V4RoutingMode::TopKMargin, C3V4Arm::BpttTerminal));
        for routing in C3V4RoutingMode::ALL {
            for arm in C3V4Arm::LOCAL_ARMS {
                schedule_pairs.push((routing, arm));
            }
        }

        for depth in config.min_depth..=config.max_depth {
            let expected_params = config.matched_param_count(depth);
            for &(routing, arm) in &schedule_pairs {
                // Step 1: Select learning rate on disjoint validation seeds.
                let mut best_lr = config.lr_grid[0];
                let mut best_val_mean = f32::NEG_INFINITY;
                for &lr in &config.lr_grid {
                    let val_accs: Vec<f32> = val_seeds
                        .par_iter()
                        .map(|&seed| run_seed_cell(config, seed, depth, routing, arm, lr).accuracy)
                        .collect();
                    let val_mean = mean(&val_accs);
                    if val_mean > best_val_mean {
                        best_val_mean = val_mean;
                        best_lr = lr;
                    }
                }

                // Step 2: Evaluate locked best_lr on fresh held-out test seeds.
                let outcomes: Vec<SeedCellOutcome> = test_seeds
                    .par_iter()
                    .map(|&seed| run_seed_cell(config, seed, depth, routing, arm, best_lr))
                    .collect();

                let seed_accuracies: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
                let mean_acc = mean(&seed_accuracies);
                let se_acc = std_error(&seed_accuracies);
                let lcb_95 = mean_acc - Z_95 * se_acc;
                let mean_elig = mean(
                    &outcomes
                        .iter()
                        .map(|o| o.mean_eligibility_nonzero_fraction)
                        .collect::<Vec<_>>(),
                );
                let mean_queued = mean(
                    &outcomes
                        .iter()
                        .map(|o| o.mean_candidate_spikes_queued)
                        .collect::<Vec<_>>(),
                );
                let mean_neg_elig = mean(
                    &outcomes
                        .iter()
                        .map(|o| o.negative_eligibility_fraction)
                        .collect::<Vec<_>>(),
                );
                let param_count = outcomes[0].param_count;
                let unchanged = outcomes.iter().all(|o| o.test_weights_unchanged);
                let zero_overlap = outcomes.iter().all(|o| o.zero_overlap_enforced);

                all_param_counts_matched &=
                    outcomes.iter().all(|o| o.param_count == expected_params);
                all_test_weights_unchanged &= unchanged;
                if depth >= 4 {
                    all_depth_ge_4_zero_overlap &= zero_overlap;
                }

                cells.push(C3V4CellResult {
                    routing,
                    arm,
                    depth,
                    selected_lr: best_lr,
                    val_mean_accuracy: best_val_mean,
                    mean_accuracy: mean_acc,
                    std_error_accuracy: se_acc,
                    lcb_95,
                    seed_accuracies,
                    mean_eligibility_nonzero_fraction: mean_elig,
                    mean_candidate_spikes_queued: mean_queued,
                    negative_eligibility_fraction: mean_neg_elig,
                    param_count,
                    all_test_weights_unchanged: unchanged,
                    zero_overlap_enforced: zero_overlap,
                });
            }
        }

        let bptt_d6_accs = cells
            .iter()
            .find(|c| c.arm == C3V4Arm::BpttTerminal && c.depth == 6)
            .map(|c| c.seed_accuracies.clone());
        let chance = 1.0 / config.n_states as f32;

        let mut summaries = Vec::new();
        for &(routing, arm) in &schedule_pairs {
            let arm_cells: Vec<&C3V4CellResult> = cells
                .iter()
                .filter(|c| c.routing == routing && c.arm == arm)
                .collect();
            let d_star = arm_cells
                .iter()
                .filter(|c| {
                    c.mean_accuracy >= config.accuracy_floor && c.lcb_95 >= config.accuracy_floor
                })
                .map(|c| c.depth)
                .max();
            let d6 = arm_cells.iter().find(|c| c.depth == 6);
            let (depth6_gap_closed_mean, depth6_gap_closed_lcb_95) =
                match (d6, bptt_d6_accs.as_ref()) {
                    (Some(cell), Some(bptt_accs)) if arm.is_local() => {
                        let paired_gaps: Vec<f32> = cell
                            .seed_accuracies
                            .iter()
                            .zip(bptt_accs.iter())
                            .map(|(&loc, &bptt)| {
                                let denom = bptt - chance;
                                if denom > 1e-6 {
                                    (loc - chance) / denom
                                } else {
                                    0.0
                                }
                            })
                            .collect();
                        let g_mean = mean(&paired_gaps);
                        let g_se = std_error(&paired_gaps);
                        (Some(g_mean), Some(g_mean - Z_95 * g_se))
                    }
                    _ => (None, None),
                };

            let mean_elig = mean(
                &arm_cells
                    .iter()
                    .map(|c| c.mean_eligibility_nonzero_fraction)
                    .collect::<Vec<_>>(),
            );
            let mean_queued = mean(
                &arm_cells
                    .iter()
                    .map(|c| c.mean_candidate_spikes_queued)
                    .collect::<Vec<_>>(),
            );

            summaries.push(C3V4ArmSummary {
                routing,
                arm,
                config_hash: config.hash_string_for(routing, arm),
                d_star,
                depth6_mean: d6.map(|c| c.mean_accuracy),
                depth6_lcb_95: d6.map(|c| c.lcb_95),
                depth6_gap_closed_mean,
                depth6_gap_closed_lcb_95,
                mean_eligibility_nonzero_fraction: mean_elig,
                mean_candidate_spikes_queued: mean_queued,
            });
        }

        let (kill_verdict, kill_reason) = evaluate_kill_gate(&summaries, config);
        let schedule = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V4ScheduleKind::Pilot
        } else {
            C3V4ScheduleKind::Scientific
        };

        C3V4Report {
            protocol_version: C3_V4_PROTOCOL_VERSION,
            schedule,
            kill_verdict,
            kill_reason,
            cells,
            summaries,
            all_param_counts_matched,
            all_test_weights_unchanged,
            all_depth_ge_4_zero_overlap,
        }
    }

    pub fn render_markdown(report: &C3V4Report, config: &C3V4Config) -> String {
        let mut md = String::new();
        md.push_str("# Protocol v4 C3 — Top-k Margin Routing with CandidateSpike\n\n");
        md.push_str(&format!(
            "- protocol version: `v{}`\n\
             - schedule: **{}**\n\
             - preregistered kill verdict: **{}** ({})\n\
             - fresh test seeds: {}\n\
             - disjoint validation seeds: {}\n\
             - depths: {}..={}\n\
             - top-k routing: `k = {}`, `candidate_scale = {:.3}`, `margin_sigma_frac = {:.3}`\n\
             - LR grid (disjoint validation): {:?}\n\
             - D* threshold: mean >= {:.3} and 95% LCB >= {:.3}\n\
             - kill gate: local `D* >= {}` OR depth-6 gap closed >= {:.0}% (95% LCB >= {:.0}%)\n\
             - matched parameter counts: `{}`\n\
             - zero test weight updates: `{}`\n\
             - strict zero-overlap 75/25 split for D >= 4: `{}`\n\n",
            report.protocol_version,
            report.schedule.as_str(),
            report.kill_verdict.as_str(),
            report.kill_reason,
            config.n_seeds,
            config.n_val_seeds,
            config.min_depth,
            config.max_depth,
            config.routing_k,
            config.candidate_scale,
            config.margin_sigma_frac,
            config.lr_grid,
            config.accuracy_floor,
            config.accuracy_floor,
            config.d_star_gate,
            config.depth6_gap_gate * 100.0,
            config.depth6_gap_gate * 100.0,
            report.all_param_counts_matched,
            report.all_test_weights_unchanged,
            report.all_depth_ge_4_zero_overlap,
        ));

        md.push_str("## Arm Summary & Kill-Gate Metrics\n\n");
        md.push_str(
            "| routing | arm | D* | D6 mean | D6 95% LCB | D6 gap closed | D6 gap 95% LCB | mean elig_nonzero | mean cand_queued | hash |\n\
             |---|---|---:|---:|---:|---:|---:|---:|---:|---|\n",
        );
        for s in &report.summaries {
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {} | {} | {} | {} | {:.4} | {:.2} | `{}` |\n",
                s.routing.as_str(),
                s.arm.as_str(),
                opt_usize(s.d_star),
                opt_f32(s.depth6_mean),
                opt_f32(s.depth6_lcb_95),
                opt_pct(s.depth6_gap_closed_mean),
                opt_pct(s.depth6_gap_closed_lcb_95),
                s.mean_eligibility_nonzero_fraction,
                s.mean_candidate_spikes_queued,
                s.config_hash,
            ));
        }

        md.push_str("\n## Per-Depth Accuracy, Eligibility Coverage, and Trial Isolation\n\n");
        md.push_str(
            "| depth | routing | arm | selected_lr | mean | SE | 95% LCB | elig_nonzero | cand_queued | neg_elig_frac | params | zero_overlap |\n\
             |---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n",
        );
        for c in &report.cells {
            md.push_str(&format!(
                "| {} | `{}` | `{}` | {:.3} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2} | {:.6} | {} | {} |\n",
                c.depth,
                c.routing.as_str(),
                c.arm.as_str(),
                c.selected_lr,
                c.mean_accuracy,
                c.std_error_accuracy,
                c.lcb_95,
                c.mean_eligibility_nonzero_fraction,
                c.mean_candidate_spikes_queued,
                c.negative_eligibility_fraction,
                c.param_count,
                c.zero_overlap_enforced,
            ));
        }

        md
    }

    pub fn render_csv(report: &C3V4Report) -> String {
        let mut csv = String::from(
            "depth,routing,arm,selected_lr,val_mean,mean_accuracy,std_error,lcb_95,\
             eligibility_nonzero_fraction,candidate_spikes_queued,negative_eligibility_fraction,\
             param_count,test_weights_unchanged,zero_overlap_enforced\n",
        );
        for c in &report.cells {
            csv.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6},{},{},{}\n",
                c.depth,
                c.routing.as_str(),
                c.arm.as_str(),
                c.selected_lr,
                c.val_mean_accuracy,
                c.mean_accuracy,
                c.std_error_accuracy,
                c.lcb_95,
                c.mean_eligibility_nonzero_fraction,
                c.mean_candidate_spikes_queued,
                c.negative_eligibility_fraction,
                c.param_count,
                c.all_test_weights_unchanged,
                c.zero_overlap_enforced,
            ));
        }
        csv
    }
}

/// Evaluate the preregistered Protocol v4 kill gate against arm summaries.
pub fn evaluate_kill_gate(
    summaries: &[C3V4ArmSummary],
    config: &C3V4Config,
) -> (C3V4KillVerdict, String) {
    let mut best_d_star: Option<(&'static str, usize)> = None;
    let mut best_gap: Option<(&'static str, f32, f32)> = None;

    for s in summaries {
        if s.routing != C3V4RoutingMode::TopKMargin || !s.arm.is_local() {
            continue;
        }
        if let Some(d) = s.d_star {
            if best_d_star.is_none_or(|(_, prev)| d > prev) {
                best_d_star = Some((s.arm.as_str(), d));
            }
            if d >= config.d_star_gate {
                return (
                    C3V4KillVerdict::Pass,
                    format!(
                        "local arm `{}` cleared D* = {} >= {} under top-k margin routing",
                        s.arm.as_str(),
                        d,
                        config.d_star_gate
                    ),
                );
            }
        }
        if let (Some(g_mean), Some(g_lcb)) = (s.depth6_gap_closed_mean, s.depth6_gap_closed_lcb_95)
        {
            if best_gap.is_none_or(|(_, _, prev_lcb)| g_lcb > prev_lcb) {
                best_gap = Some((s.arm.as_str(), g_mean, g_lcb));
            }
            if g_mean >= config.depth6_gap_gate && g_lcb >= config.depth6_gap_gate {
                return (
                    C3V4KillVerdict::Pass,
                    format!(
                        "local arm `{}` closed {:.1}% of depth-6 chance-to-BPTT gap (95% LCB {:.1}% >= {:.0}%)",
                        s.arm.as_str(),
                        g_mean * 100.0,
                        g_lcb * 100.0,
                        config.depth6_gap_gate * 100.0,
                    ),
                );
            }
        }
    }

    let d_str = best_d_star
        .map(|(a, d)| format!("best local D* = {d} ({a})"))
        .unwrap_or_else(|| "no local arm cleared D* >= 1".to_string());
    let g_str = best_gap
        .map(|(a, m, l)| {
            format!(
                "best depth-6 gap = {:.1}% / 95% LCB {:.1}% ({a})",
                m * 100.0,
                l * 100.0
            )
        })
        .unwrap_or_else(|| "no depth-6 gap measured".to_string());
    (C3V4KillVerdict::Kill, format!("{d_str}; {g_str}"))
}

fn top_winner_cell(scores: &[(CellId, f32)]) -> CellId {
    let mut best_cell = scores[0].0;
    let mut best_score = f32::NEG_INFINITY;
    for &(cell, score) in scores {
        if score.is_finite() && (score > best_score || (score == best_score && cell < best_cell)) {
            best_score = score;
            best_cell = cell;
        }
    }
    best_cell
}

fn argmax_slice(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|v| (*v - max).exp()).collect();
    let sum = exp.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    exp.into_iter().map(|v| v / sum).collect()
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
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in weights {
        h ^= u64::from(w.to_bits());
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn opt_usize(v: Option<usize>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "none".into())
}

fn opt_f32(v: Option<f32>) -> String {
    v.map(|x| format!("{x:.4}")).unwrap_or_else(|| "n/a".into())
}

fn opt_pct(v: Option<f32>) -> String {
    v.map(|x| format!("{:.1}%", x * 100.0))
        .unwrap_or_else(|| "n/a".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pre-change regression test: proves hard `k = 1` routing without `CandidateSpike`
    /// and without `reset_pairing_state` (matching canonical `runner_c3_v2.rs`) fails to
    /// clear `D* >= 2` (mean >= 0.650 and 95% LCB >= 0.650) for local arms on C3.
    #[test]
    fn hard_k1_baseline_fails_depth_2_for_local_arms() {
        let mut config = C3V4Config::quick();
        config.n_seeds = 6;
        config.n_train = 240;
        let seeds = config.test_seeds();

        for arm in C3V4Arm::LOCAL_ARMS {
            let accs: Vec<f32> = seeds
                .iter()
                .map(|&seed| {
                    let split = DisjointDepthSplit::new(&config, seed, 2);
                    let mut graph = C3V4SpikingGraph::new(&config, seed, 2, 0.050);
                    graph.set_reset_pairing_between_trials(false);
                    for ex in &split.train_schedule {
                        let trace = graph.forward(ex, 1, 0.0, config.margin_sigma_frac, false);
                        let _ = graph.learn_and_finish(trace, arm, true);
                    }
                    let mut correct = 0usize;
                    for ex in &split.test {
                        let trace = graph.forward(ex, 1, 0.0, config.margin_sigma_frac, false);
                        if trace.prediction == ex.target {
                            correct += 1;
                        }
                        let _ = graph.learn_and_finish(trace, arm, false);
                    }
                    correct as f32 / split.test.len().max(1) as f32
                })
                .collect();
            let m = mean(&accs);
            let lcb = m - Z_95 * std_error(&accs);
            assert!(
                lcb < config.accuracy_floor,
                "expected pre-change hard k=1 baseline to fail depth 2 for {}: mean={m:.4}, lcb={lcb:.4}",
                arm.as_str()
            );
        }
    }

    /// Verifies `queue_candidate_spikes` increases `eligibility_nonzero_fraction` strictly
    /// above the 3.1% to 6.2% hard `k = 1` baseline.
    #[test]
    fn candidate_spikes_increase_eligibility_nonzero_fraction_above_baseline() {
        let mut config = C3V4Config::quick();
        config.n_train = 64;
        let seed = config.test_seeds()[0];

        let baseline = run_seed_cell(
            &config,
            seed,
            3,
            C3V4RoutingMode::HardK1,
            C3V4Arm::DfaFixed,
            0.050,
        );
        let treatment = run_seed_cell(
            &config,
            seed,
            3,
            C3V4RoutingMode::TopKMargin,
            C3V4Arm::DfaFixed,
            0.050,
        );

        assert!(
            baseline.mean_eligibility_nonzero_fraction <= 0.065,
            "hard k=1 baseline eligibility fraction should be in ~3.1%-6.2%, got {:.4}",
            baseline.mean_eligibility_nonzero_fraction
        );
        assert_eq!(baseline.mean_candidate_spikes_queued, 0.0);
        assert!(
            treatment.mean_candidate_spikes_queued > 0.0,
            "top-k margin routing must queue CandidateSpike events"
        );
        assert!(
            treatment.mean_eligibility_nonzero_fraction > 0.062,
            "CandidateSpike routing must lift eligibility_nonzero_fraction above 6.2%, got {:.4}",
            treatment.mean_eligibility_nonzero_fraction
        );
        assert!(
            treatment.mean_eligibility_nonzero_fraction
                > baseline.mean_eligibility_nonzero_fraction,
            "treatment eligibility ({:.4}) must exceed baseline ({:.4})",
            treatment.mean_eligibility_nonzero_fraction,
            baseline.mean_eligibility_nonzero_fraction
        );
    }

    /// Verifies `candidate_scale = 0.0` reproduces baseline weights and accuracy bit-for-bit.
    #[test]
    fn zero_candidate_scale_reproduces_baseline_bit_for_bit() {
        let mut config = C3V4Config::quick();
        config.n_train = 64;
        let seed = config.test_seeds()[0];
        let split = DisjointDepthSplit::new(&config, seed, 2);

        let mut g_off = C3V4SpikingGraph::new(&config, seed, 2, 0.050);
        let mut g_zero = C3V4SpikingGraph::new(&config, seed, 2, 0.050);
        for ex in &split.train_schedule {
            let t_off = g_off.forward(ex, 1, 0.0, config.margin_sigma_frac, false);
            let t_zero = g_zero.forward(ex, 1, 0.0, config.margin_sigma_frac, true);
            assert_eq!(t_zero.candidate_spikes_queued, 0);
            let _ = g_off.learn_and_finish(t_off, C3V4Arm::DfaFixed, true);
            let _ = g_zero.learn_and_finish(t_zero, C3V4Arm::DfaFixed, true);
        }
        assert_eq!(
            fingerprint_weights(&g_off.engine.edge_w),
            fingerprint_weights(&g_zero.engine.edge_w),
            "zero candidate_scale must reproduce baseline bit-for-bit"
        );
    }

    /// Verifies `ThreeFactor::reset_pairing_state` eliminates cross-trial negative STDP eligibility.
    #[test]
    fn reset_pairing_state_eliminates_cross_trial_negative_eligibility() {
        let config = C3V4Config::quick();
        let seed = config.test_seeds()[0];
        let split = DisjointDepthSplit::new(&config, seed, 2);

        let mut without_reset = C3V4SpikingGraph::new(&config, seed, 2, 0.050);
        without_reset.set_reset_pairing_between_trials(false);
        let mut with_reset = C3V4SpikingGraph::new(&config, seed, 2, 0.050);
        with_reset.set_reset_pairing_between_trials(true);

        let mut neg_without = 0usize;
        let mut neg_with = 0usize;
        for ex in split.train_schedule.iter().take(12) {
            let t1 = without_reset.forward(ex, 2, 0.5, 0.5, true);
            let d1 = without_reset.learn_and_finish(t1, C3V4Arm::DfaFixed, true);
            neg_without += d1.negative_eligibility_edges;

            let t2 = with_reset.forward(ex, 2, 0.5, 0.5, true);
            let d2 = with_reset.learn_and_finish(t2, C3V4Arm::DfaFixed, true);
            neg_with += d2.negative_eligibility_edges;
        }

        assert!(
            neg_without > 0,
            "expected cross-trial negative STDP eligibility when reset_pairing_state is omitted"
        );
        assert_eq!(
            neg_with, 0,
            "reset_pairing_state must eliminate all cross-trial negative STDP eligibility"
        );
    }

    /// Verifies strict zero-overlap 75%/25% train/test split for depths `D >= 4`.
    #[test]
    fn disjoint_split_enforces_zero_overlap_75_25_for_depth_ge_4() {
        let config = C3V4Config::quick();
        let seed = config.test_seeds()[0];
        for depth in [4usize, 5, 6] {
            let split = DisjointDepthSplit::new(&config, seed, depth);
            let total = config.n_states * (1usize << depth);
            assert!(split.zero_overlap_enforced);
            assert_eq!(split.train_pool.len(), (total * 3) / 4);
            assert_eq!(split.test.len(), total / 4);
            assert!(verify_zero_overlap(&split.train_pool, &split.test));
            assert!(verify_zero_overlap(&split.train_schedule, &split.test));
        }
    }

    /// Verifies exact matched forward parameter counts between spiking and smooth BPTT models.
    #[test]
    fn matched_parameter_counts_across_all_depths() {
        let config = C3V4Config::quick();
        let seed = config.test_seeds()[0];
        for depth in 1..=6 {
            let spiking = C3V4SpikingGraph::new(&config, seed, depth, 0.050);
            let bptt = SmoothBpttModel::new(&config, seed, depth);
            assert_eq!(spiking.param_count(), config.matched_param_count(depth));
            assert_eq!(bptt.param_count(), config.matched_param_count(depth));
        }
    }

    /// Verifies preregistered kill gate evaluates PASS and KILL honestly.
    #[test]
    fn kill_gate_verdict_logic_is_honest() {
        let config = C3V4Config::scientific();
        let make_summary = |arm, routing, d_star, gap_mean, gap_lcb| C3V4ArmSummary {
            routing,
            arm,
            config_hash: "test".into(),
            d_star,
            depth6_mean: Some(0.5),
            depth6_lcb_95: Some(0.45),
            depth6_gap_closed_mean: gap_mean,
            depth6_gap_closed_lcb_95: gap_lcb,
            mean_eligibility_nonzero_fraction: 0.2,
            mean_candidate_spikes_queued: 4.0,
        };

        // Case 1: local arm fails both D* >= 4 and depth-6 gap >= 80% -> KILL.
        let (v_kill, _) = evaluate_kill_gate(
            &[
                make_summary(
                    C3V4Arm::BpttTerminal,
                    C3V4RoutingMode::TopKMargin,
                    Some(6),
                    None,
                    None,
                ),
                make_summary(
                    C3V4Arm::Ftp2026,
                    C3V4RoutingMode::TopKMargin,
                    Some(2),
                    Some(0.40),
                    Some(0.30),
                ),
            ],
            &config,
        );
        assert_eq!(v_kill, C3V4KillVerdict::Kill);

        // Case 2: local arm hits D* = 4 -> PASS.
        let (v_pass_d, _) = evaluate_kill_gate(
            &[make_summary(
                C3V4Arm::Ftp2026,
                C3V4RoutingMode::TopKMargin,
                Some(4),
                Some(0.30),
                Some(0.20),
            )],
            &config,
        );
        assert_eq!(v_pass_d, C3V4KillVerdict::Pass);

        // Case 3: local arm closes >= 80% depth-6 gap with 95% LCB >= 80% -> PASS.
        let (v_pass_gap, _) = evaluate_kill_gate(
            &[make_summary(
                C3V4Arm::Dfp2026,
                C3V4RoutingMode::TopKMargin,
                Some(3),
                Some(0.85),
                Some(0.81),
            )],
            &config,
        );
        assert_eq!(v_pass_gap, C3V4KillVerdict::Pass);
    }
}
