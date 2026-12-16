//! Dendritic & Composable Eligibility Credit Matrix Harness.
//!
//! Dedicated preregistered experiment binary evaluating BINN's standalone and
//! composed event-driven plasticity primitives across C3-v2 credit-depth
//! sequences and the 4-class `temporal_order` benchmark:
//!
//! - `baseline-eligibility`: `ThreeFactor<Eligibility>`
//! - `dual-eligibility`: `ThreeFactor<DualEligibility>`
//! - `surrogate-eligibility`: `ThreeFactor<SurrogateEligibility>` (live spiking E4.2)
//! - `plateau-gated-eligibility`: `ThreeFactor<PlateauGatedEligibility>`
//! - `plateau-gated-dual`: `ThreeFactor<PlateauGated<DualEligibility>>`
//! - `margin-scaled-counterfactual`: `MarginScaledCredit` paired with `CandidateSpike`
//! - `straight-through-kwta`: `k_wta_straight_through` paired with soft-weighted loser credit
//! - `reference-ceiling`: matched-forward oracle target-pulse reference
//!
//! Isolated from canonical C1 (`runner.rs`) and C3-v2 (`runner_c3_v2.rs`)
//! kill-gates. Enforces forward parity, `ReadoutAudit`, `CeilingHealth`,
//! `Verdict`, and GC7 `activity_sparsity` logging.

use std::collections::BTreeSet;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_areas::{boundary_below, k_wta, k_wta_straight_through};
use binn_core::{Csr, Rng, Tick};
use binn_data::temporal_order::{
    TemporalOrderExample, TemporalOrderSplit, TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_CHANCE,
    TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_lab::guards::{CeilingHealth, ReadoutAudit, StimulusProbe, Verdict};
use binn_lab::logging::{write_report, RunLog, StructuredLogger};
use binn_lab::{mean, mean_var, std_error};
use binn_learn::{
    margin_weight, CandidateSpike, CreditSignal, DualEligibility, Eligibility, FixedRandomFeedback,
    MarginScaledCredit, PlateauGated, PlateauGatedEligibility, PostSynapticCredit,
    SurrogateEligibility, ThreeFactor,
};

const PROTOCOL_VERSION: u64 = 1;
const HASH_PREFIX: &str = "dcm-";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MatrixArm {
    BaselineEligibility,
    DualEligibility,
    SurrogateEligibility,
    PlateauGatedEligibility,
    PlateauGatedDual,
    MarginScaledCounterfactual,
    StraightThroughKwta,
    ReferenceCeiling,
}

impl MatrixArm {
    const ALL: [Self; 8] = [
        Self::BaselineEligibility,
        Self::DualEligibility,
        Self::SurrogateEligibility,
        Self::PlateauGatedEligibility,
        Self::PlateauGatedDual,
        Self::MarginScaledCounterfactual,
        Self::StraightThroughKwta,
        Self::ReferenceCeiling,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::BaselineEligibility => "baseline-eligibility",
            Self::DualEligibility => "dual-eligibility",
            Self::SurrogateEligibility => "surrogate-eligibility",
            Self::PlateauGatedEligibility => "plateau-gated-eligibility",
            Self::PlateauGatedDual => "plateau-gated-dual",
            Self::MarginScaledCounterfactual => "margin-scaled-counterfactual",
            Self::StraightThroughKwta => "straight-through-kwta",
            Self::ReferenceCeiling => "reference-ceiling",
        }
    }

    const fn is_reference(self) -> bool {
        matches!(self, Self::ReferenceCeiling)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DendriticMatrixConfig {
    protocol_version: u64,
    master_seed: u64,
    n_seeds: usize,
    scientific_n_seeds: usize,
    c3_depths: Vec<usize>,
    c3_n_states: usize,
    c3_n_operations: usize,
    c3_n_train: usize,
    c3_n_test: usize,
    temporal_n_train: usize,
    temporal_n_test: usize,
    temporal_hidden: usize,
    temporal_k_wta: usize,
    init_w: f32,
    eta: f32,
    lambda: f32,
    tau_e: f32,
    tau_fast: f32,
    tau_slow: f32,
    dual_alpha: f32,
    surrogate_beta: f32,
    plateau_threshold: f32,
    margin_sigma: f32,
    candidate_scale: f32,
    st_temperature: f32,
    accuracy_floor: f32,
    quick: bool,
}

impl DendriticMatrixConfig {
    fn scientific() -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            master_seed: 0xDC01_5C1E_2026,
            n_seeds: 20,
            scientific_n_seeds: 20,
            c3_depths: vec![1, 2, 3, 4],
            c3_n_states: 4,
            c3_n_operations: 2,
            c3_n_train: 240,
            c3_n_test: 80,
            temporal_n_train: 160,
            temporal_n_test: 80,
            temporal_hidden: 32,
            temporal_k_wta: 8,
            init_w: 0.85,
            eta: 0.08,
            lambda: 1e-3,
            tau_e: 40.0,
            tau_fast: 12.0,
            tau_slow: 120.0,
            dual_alpha: 0.5,
            surrogate_beta: 2.0,
            plateau_threshold: 0.8,
            margin_sigma: 0.35,
            candidate_scale: 0.5,
            st_temperature: 0.5,
            accuracy_floor: 0.45,
            quick: false,
        }
    }

    fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xDC01_9107_2026;
        c.n_seeds = 3;
        c.c3_depths = vec![1, 2];
        c.c3_n_train = 64;
        c.c3_n_test = 60;
        c.temporal_n_train = 64;
        c.temporal_n_test = 60;
        c.quick = true;
        c
    }

    fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|idx| self.master_seed ^ GOLDEN.wrapping_mul(idx as u64 + 1))
            .collect()
    }

    fn config_hash_u64(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, self.protocol_version);
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.scientific_n_seeds as u64);
        mix(&mut h, self.c3_depths.len() as u64);
        for &d in &self.c3_depths {
            mix(&mut h, d as u64);
        }
        for word in [
            self.c3_n_states as u64,
            self.c3_n_operations as u64,
            self.c3_n_train as u64,
            self.c3_n_test as u64,
            self.temporal_n_train as u64,
            self.temporal_n_test as u64,
            self.temporal_hidden as u64,
            self.temporal_k_wta as u64,
            u64::from(self.init_w.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.tau_fast.to_bits()),
            u64::from(self.tau_slow.to_bits()),
            u64::from(self.dual_alpha.to_bits()),
            u64::from(self.surrogate_beta.to_bits()),
            u64::from(self.plateau_threshold.to_bits()),
            u64::from(self.margin_sigma.to_bits()),
            u64::from(self.candidate_scale.to_bits()),
            u64::from(self.st_temperature.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        h
    }

    fn config_hash(&self) -> String {
        format!("{HASH_PREFIX}{:016x}", self.config_hash_u64())
    }
}

/// Static dispatch wrapper over the five monomorphized `ThreeFactor<E>` learners.
enum MatrixLearner {
    Base(ThreeFactor<Eligibility>),
    Dual(ThreeFactor<DualEligibility>),
    Surrogate(ThreeFactor<SurrogateEligibility>),
    Plateau(ThreeFactor<PlateauGatedEligibility>),
    PlateauDual(ThreeFactor<PlateauGated<DualEligibility>>),
}

impl MatrixLearner {
    fn for_arm(arm: MatrixArm, cfg: &DendriticMatrixConfig, eta_scale: f32) -> Self {
        let eta = cfg.eta * eta_scale;
        match arm {
            MatrixArm::BaselineEligibility
            | MatrixArm::MarginScaledCounterfactual
            | MatrixArm::StraightThroughKwta
            | MatrixArm::ReferenceCeiling => {
                Self::Base(ThreeFactor::new(eta, cfg.lambda, cfg.tau_e))
            }
            MatrixArm::DualEligibility => Self::Dual(ThreeFactor::with_rule(
                eta,
                cfg.lambda,
                DualEligibility::new(cfg.tau_fast, cfg.tau_slow, cfg.dual_alpha),
            )),
            MatrixArm::SurrogateEligibility => Self::Surrogate(ThreeFactor::with_rule(
                eta,
                cfg.lambda,
                SurrogateEligibility::new(cfg.tau_e, cfg.surrogate_beta),
            )),
            MatrixArm::PlateauGatedEligibility => Self::Plateau(ThreeFactor::with_rule(
                eta,
                cfg.lambda,
                PlateauGatedEligibility::new(cfg.tau_e, cfg.plateau_threshold),
            )),
            MatrixArm::PlateauGatedDual => Self::PlateauDual(ThreeFactor::with_rule(
                eta,
                cfg.lambda,
                PlateauGated::new(DualEligibility::new(
                    cfg.tau_fast,
                    cfg.tau_slow,
                    cfg.dual_alpha,
                )),
            )),
        }
    }

    fn queue_candidate_spikes(
        &mut self,
        candidates: impl IntoIterator<Item = CandidateSpike>,
    ) -> usize {
        match self {
            Self::Base(l) => l.queue_candidate_spikes(candidates),
            Self::Dual(l) => l.queue_candidate_spikes(candidates),
            Self::Surrogate(l) => l.queue_candidate_spikes(candidates),
            Self::Plateau(l) => l.queue_candidate_spikes(candidates),
            Self::PlateauDual(l) => l.queue_candidate_spikes(candidates),
        }
    }

    fn observe_spikes(&mut self, engine: &mut Engine) {
        match self {
            Self::Base(l) => l.observe_spikes(engine),
            Self::Dual(l) => l.observe_spikes(engine),
            Self::Surrogate(l) => l.observe_spikes(engine),
            Self::Plateau(l) => l.observe_spikes(engine),
            Self::PlateauDual(l) => l.observe_spikes(engine),
        }
    }

    fn update_with_credit_counted<S: CreditSignal>(
        &mut self,
        engine: &mut Engine,
        signal: &S,
    ) -> u64 {
        match self {
            Self::Base(l) => l.update_with_credit_counted(engine, signal),
            Self::Dual(l) => l.update_with_credit_counted(engine, signal),
            Self::Surrogate(l) => l.update_with_credit_counted(engine, signal),
            Self::Plateau(l) => l.update_with_credit_counted(engine, signal),
            Self::PlateauDual(l) => l.update_with_credit_counted(engine, signal),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ParityChecks {
    topology_equal: bool,
    init_weights_equal: bool,
    initial_predictions_equal: bool,
    initial_winners_equal: bool,
    test_weights_unchanged: bool,
}

impl ParityChecks {
    fn all_pass(&self) -> bool {
        self.topology_equal
            && self.init_weights_equal
            && self.initial_predictions_equal
            && self.initial_winners_equal
            && self.test_weights_unchanged
    }
}

#[derive(Clone, Debug)]
struct SeedArmOutcome {
    accuracy: f32,
    activity_sparsity: f32,
    audit: ReadoutAudit,
    distinct_multiclass_preds: usize,
    test_weights_unchanged: bool,
    loser_weight_delta_l1: f32,
}

#[derive(Clone, Debug)]
struct ArmTaskSummary {
    task: String,
    arm: MatrixArm,
    mean_accuracy: f32,
    std_error_accuracy: f32,
    variance_accuracy: f32,
    mean_sparsity: f32,
    ceiling_health: CeilingHealth,
    verdict: Verdict,
    audit: ReadoutAudit,
    distinct_multiclass_preds: usize,
    seed_accuracies: Vec<f32>,
}

#[derive(Clone, Debug)]
struct MatrixReport {
    config_hash: String,
    parity: ParityChecks,
    summaries: Vec<ArmTaskSummary>,
    run_logs: Vec<RunLog>,
}

fn fnv_weights(weights: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in weights {
        h ^= u64::from(w.to_bits());
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn fnv_topology(conn: &Csr) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &r in &conn.row_ptr {
        h ^= u64::from(r);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    for &c in &conn.col {
        h ^= u64::from(c);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn clear_all_eligibility(engine: &mut Engine) {
    engine.syn.zero_eligibilities();
}

// ---------------------------------------------------------------------------
// Task A: C3-v2 depth sequences (event-driven transition areas)
// ---------------------------------------------------------------------------

struct C3LayerTrace {
    layer: usize,
    source: CellId,
    scores: Vec<(CellId, f32)>,
    winner: CellId,
    winner_at: Tick,
    true_next: usize,
    soft_weights: Vec<(CellId, f32)>,
}

struct C3SequenceTrace {
    target: usize,
    prediction: usize,
    layers: Vec<C3LayerTrace>,
    saved_cells: Vec<Cell>,
    readout_scores: Vec<f32>,
}

struct C3Graph {
    engine: Engine,
    learner: MatrixLearner,
    feedback: FixedRandomFeedback,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    t_cursor: Tick,
    topology_fp: u64,
    init_weight_fp: u64,
}

impl C3Graph {
    fn new(cfg: &DendriticMatrixConfig, seed: u64, depth: usize, arm: MatrixArm) -> Self {
        let n_sources = cfg.c3_n_states * cfg.c3_n_operations;
        let layer_stride = n_sources + cfg.c3_n_states;
        let n_cells = depth * layer_stride;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        for layer in 0..depth {
            for state in 0..cfg.c3_n_states {
                for op in 0..cfg.c3_n_operations {
                    let src = layer * layer_stride + state * cfg.c3_n_operations + op;
                    for next in 0..cfg.c3_n_states {
                        rows[src].push((layer * layer_stride + n_sources + next) as CellId);
                    }
                }
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let topology_fp = fnv_topology(&conn);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F2_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| cfg.init_w + (rng.next_f32() - 0.5) * 0.24)
            .collect();
        let init_weight_fp = fnv_weights(&weights);
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        Self {
            learner: MatrixLearner::for_arm(arm, cfg, 1.0),
            feedback: FixedRandomFeedback::new(n_cells, cfg.c3_n_states, seed ^ 0xDFA0_C3F2),
            engine,
            depth,
            n_states: cfg.c3_n_states,
            n_operations: cfg.c3_n_operations,
            layer_stride,
            t_cursor: 0,
            topology_fp,
            init_weight_fp,
        }
    }

    fn source(&self, layer: usize, state: usize, op: usize) -> CellId {
        (layer * self.layer_stride + state * self.n_operations + op) as CellId
    }

    fn output(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + self.n_states * self.n_operations + state) as CellId
    }

    fn forward(
        &mut self,
        example: &CreditDepthExample,
        arm: MatrixArm,
        cfg: &DendriticMatrixConfig,
    ) -> C3SequenceTrace {
        let saved = self.engine.cells().to_vec();
        let mut state = example.start;
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;
        let mut readout_scores = Vec::new();
        for (layer, &op) in example.operations.iter().enumerate() {
            let source = self.source(layer, state, op);
            let outputs: Vec<CellId> = (0..self.n_states)
                .map(|next| self.output(layer, next))
                .collect();
            for &out in &outputs {
                self.engine.cell_mut(out).theta = f32::INFINITY;
            }
            self.engine.force_spike(source, at);
            let score_at = at + self.engine.max_synaptic_delay().max(1);
            let _ = self.engine.step_until(score_at);
            let scores: Vec<(CellId, f32)> = outputs
                .iter()
                .map(|&out| {
                    self.engine.cell_mut(out).advance_to(score_at);
                    (out, self.engine.cell(out).v)
                })
                .collect();
            let (winner, soft_weights) = if arm == MatrixArm::StraightThroughKwta {
                let (w, sw) = k_wta_straight_through(&scores, 1, cfg.st_temperature);
                (w[0], sw)
            } else {
                (k_wta(&scores, 1)[0], Vec::new())
            };
            let predicted_next =
                (winner as usize) - (layer * self.layer_stride + self.n_states * self.n_operations);
            let true_next = true_transition(state, op, self.n_states);
            for &out in &outputs {
                self.engine.cell_mut(out).v = 0.0;
            }
            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            let _ = self.engine.step_until(winner_at + 1);
            if layer + 1 == self.depth {
                readout_scores = scores.iter().map(|&(_, s)| s).collect();
            }
            layers.push(C3LayerTrace {
                layer,
                source,
                scores,
                winner,
                winner_at,
                true_next,
                soft_weights,
            });
            state = predicted_next;
            at = winner_at + 3;
        }
        C3SequenceTrace {
            target: example.target,
            prediction: state,
            layers,
            saved_cells: saved,
            readout_scores,
        }
    }

    fn learn_and_finish(
        &mut self,
        trace: C3SequenceTrace,
        arm: MatrixArm,
        cfg: &DendriticMatrixConfig,
        train: bool,
    ) -> f32 {
        let mut loser_delta_l1 = 0.0f32;
        if train {
            let mut err = vec![0.0f32; self.n_states];
            if trace.prediction != trace.target {
                err[trace.target] = 1.0;
                err[trace.prediction] = -1.0;
            } else {
                err[trace.target] = 0.5;
            }
            let mut base_signal = self.feedback.project(&err);
            let last_layer = self.depth - 1;
            for (s, &e_val) in err.iter().enumerate().take(self.n_states) {
                base_signal.set(self.output(last_layer, s), e_val);
            }

            match arm {
                MatrixArm::ReferenceCeiling => {
                    self.learner.observe_spikes(&mut self.engine);
                }
                MatrixArm::MarginScaledCounterfactual => {
                    let mut margin_sig =
                        MarginScaledCredit::new(base_signal, self.engine.num_cells());
                    let mut all_scores = Vec::new();
                    let mut candidates = Vec::new();
                    let mut loser_cells = Vec::new();
                    for layer in &trace.layers {
                        let winners = [layer.winner];
                        let v_b = boundary_below(&layer.scores, &winners);
                        all_scores.extend_from_slice(&layer.scores);
                        for &(cell, v) in &layer.scores {
                            if cell != layer.winner {
                                let phi = if v_b.is_finite() {
                                    margin_weight(v, v_b, cfg.margin_sigma)
                                } else {
                                    1.0
                                };
                                let scale = (cfg.candidate_scale * phi).max(1e-3);
                                candidates.push(CandidateSpike {
                                    cell,
                                    t: layer.winner_at,
                                    scale,
                                });
                                loser_cells.push(cell);
                            }
                        }
                        if v_b.is_finite() {
                            margin_sig.update_margins_for(&layer.scores, v_b, cfg.margin_sigma);
                        }
                    }
                    let _ = self.learner.queue_candidate_spikes(candidates);
                    let w_before = self.engine.edge_w.clone();
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &margin_sig);
                    for (idx, (&w0, &w1)) in
                        w_before.iter().zip(self.engine.edge_w.iter()).enumerate()
                    {
                        let post = self.engine.conn.col[idx];
                        if loser_cells.contains(&post) {
                            loser_delta_l1 += (w1 - w0).abs();
                        }
                    }
                }
                MatrixArm::StraightThroughKwta => {
                    let mut soft_signal = PostSynapticCredit::zeros(self.engine.num_cells());
                    let mut candidates = Vec::new();
                    let mut loser_cells = Vec::new();
                    for layer in &trace.layers {
                        for &(cell, sw) in &layer.soft_weights {
                            let c_val = base_signal.for_post(cell) * sw;
                            soft_signal.set(cell, c_val);
                            if cell != layer.winner && sw > 0.0 {
                                candidates.push(CandidateSpike {
                                    cell,
                                    t: layer.winner_at,
                                    scale: (cfg.candidate_scale * sw).max(1e-3),
                                });
                                loser_cells.push(cell);
                            }
                        }
                    }
                    let _ = self.learner.queue_candidate_spikes(candidates);
                    let w_before = self.engine.edge_w.clone();
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &soft_signal);
                    for (idx, (&w0, &w1)) in
                        w_before.iter().zip(self.engine.edge_w.iter()).enumerate()
                    {
                        let post = self.engine.conn.col[idx];
                        if loser_cells.contains(&post) {
                            loser_delta_l1 += (w1 - w0).abs();
                        }
                    }
                }
                _ => {
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &base_signal);
                }
            }
            clear_all_eligibility(&mut self.engine);

            // Matched post-forward oracle correction pulses (only ReferenceCeiling learns).
            let mut corr_at = self.engine.time() + 2;
            for layer in &trace.layers {
                self.engine.force_spike(layer.source, corr_at);
                let target_out = self.output(layer.layer, layer.true_next);
                self.engine.force_spike(target_out, corr_at + 1);
                corr_at += 3;
            }
            let _ = self.engine.step_until(corr_at);
            if arm == MatrixArm::ReferenceCeiling {
                let mut sig = PostSynapticCredit::zeros(self.engine.num_cells());
                for layer in &trace.layers {
                    sig.set(self.output(layer.layer, layer.true_next), 1.0);
                }
                let _ = self
                    .learner
                    .update_with_credit_counted(&mut self.engine, &sig);
            } else {
                self.learner.observe_spikes(&mut self.engine);
            }
            clear_all_eligibility(&mut self.engine);
        }

        let now = self.engine.time();
        for (idx, prev) in trace.saved_cells.iter().enumerate() {
            let cell = self.engine.cell_mut(idx as CellId);
            cell.v = prev.v;
            cell.v_dend = [0.0; K];
            cell.theta = prev.theta;
            cell.branches = prev.branches;
            cell.last = now;
            cell.pre_reset_v = prev.pre_reset_v;
            cell.pre_reset_theta = prev.pre_reset_theta;
        }
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
        loser_delta_l1
    }
}

fn run_c3_seed(
    cfg: &DendriticMatrixConfig,
    seed: u64,
    depth: usize,
    arm: MatrixArm,
    train_split: &[CreditDepthExample],
    test_split: &[CreditDepthExample],
) -> SeedArmOutcome {
    let mut graph = C3Graph::new(cfg, seed, depth, arm);
    let mut loser_weight_delta_l1 = 0.0f32;
    for ex in train_split {
        let trace = graph.forward(ex, arm, cfg);
        loser_weight_delta_l1 += graph.learn_and_finish(trace, arm, cfg, true);
    }

    let w_before_test = fnv_weights(&graph.engine.edge_w);
    let spikes_before = graph.engine.work().source_spikes;
    let mut probe = StimulusProbe::new();
    let mut preds_bin = Vec::with_capacity(test_split.len());
    let mut truths_bin = Vec::with_capacity(test_split.len());
    let mut distinct_classes = BTreeSet::new();
    let mut n_correct = 0usize;

    for ex in test_split {
        let trace = graph.forward(ex, arm, cfg);
        probe.observe_f32(&trace.readout_scores);
        if trace.prediction == trace.target {
            n_correct += 1;
        }
        distinct_classes.insert(trace.prediction);
        preds_bin.push(trace.prediction.is_multiple_of(2));
        truths_bin.push(trace.target.is_multiple_of(2));
        let _ = graph.learn_and_finish(trace, arm, cfg, false);
    }

    let w_after_test = fnv_weights(&graph.engine.edge_w);
    let spikes_test = graph
        .engine
        .work()
        .source_spikes
        .saturating_sub(spikes_before);
    let denom = (graph.engine.num_cells() * test_split.len() * depth).max(1) as f32;
    let activity_sparsity = (spikes_test as f32 / denom).clamp(0.0, 1.0);
    let audit = ReadoutAudit::new(&preds_bin, &truths_bin, Some(&probe));
    let accuracy = n_correct as f32 / test_split.len().max(1) as f32;

    SeedArmOutcome {
        accuracy,
        activity_sparsity,
        audit,
        distinct_multiclass_preds: distinct_classes.len(),
        test_weights_unchanged: w_before_test == w_after_test,
        loser_weight_delta_l1,
    }
}

fn check_c3_parity(
    cfg: &DendriticMatrixConfig,
    seed: u64,
    depth: usize,
    sample: &CreditDepthExample,
) -> ParityChecks {
    let mut base = C3Graph::new(cfg, seed, depth, MatrixArm::BaselineEligibility);
    let base_trace = base.forward(sample, MatrixArm::BaselineEligibility, cfg);
    let base_winners: Vec<CellId> = base_trace.layers.iter().map(|l| l.winner).collect();
    let mut checks = ParityChecks {
        topology_equal: true,
        init_weights_equal: true,
        initial_predictions_equal: true,
        initial_winners_equal: true,
        test_weights_unchanged: true,
    };
    for arm in MatrixArm::ALL {
        let mut g = C3Graph::new(cfg, seed, depth, arm);
        checks.topology_equal &= g.topology_fp == base.topology_fp;
        checks.init_weights_equal &= g.init_weight_fp == base.init_weight_fp;
        let tr = g.forward(sample, arm, cfg);
        let winners: Vec<CellId> = tr.layers.iter().map(|l| l.winner).collect();
        checks.initial_predictions_equal &= tr.prediction == base_trace.prediction;
        checks.initial_winners_equal &= winners == base_winners;
    }
    checks
}

// ---------------------------------------------------------------------------
// Task B: temporal_order (event-driven recurrent k-WTA spiking network)
// ---------------------------------------------------------------------------

struct TemporalGraph {
    engine: Engine,
    learner: MatrixLearner,
    feedback: FixedRandomFeedback,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    k_wta: usize,
    t_cursor: Tick,
    topology_fp: u64,
    init_weight_fp: u64,
}

struct TemporalForwardTrace {
    prediction: usize,
    target: usize,
    readout_scores: [f32; TEMPORAL_ORDER_N_CLASSES],
    last_hidden_scores: Vec<(CellId, f32)>,
    last_hidden_winners: Vec<CellId>,
    last_hidden_soft: Vec<(CellId, f32)>,
    last_winner_at: Tick,
    saved_cells: Vec<Cell>,
}

impl TemporalGraph {
    fn new(cfg: &DendriticMatrixConfig, seed: u64, arm: MatrixArm) -> Self {
        let n_in = TEMPORAL_ORDER_N_IN;
        let n_hidden = cfg.temporal_hidden;
        let n_classes = TEMPORAL_ORDER_N_CLASSES;
        let n_cells = n_in + n_hidden + n_classes;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        let mut rng = Rng::new(seed ^ 0x7E00_904D);

        // Input -> Hidden (sparse fan-out 8 per input)
        for (inp, row) in rows.iter_mut().enumerate().take(n_in) {
            let mut targets = Vec::with_capacity(8);
            for k in 0..8usize {
                let h = (inp * 5 + k * 7 + (rng.next_u64() as usize % n_hidden)) % n_hidden;
                targets.push((n_in + h) as CellId);
            }
            targets.sort_unstable();
            targets.dedup();
            *row = targets;
        }
        // Hidden -> Hidden (sparse recurrent fan-out 4) + Hidden -> Readout (all 4 classes)
        for h in 0..n_hidden {
            let mut targets = Vec::with_capacity(4 + n_classes);
            for k in 0..4usize {
                let dst = (h + k * 5 + 1) % n_hidden;
                targets.push((n_in + dst) as CellId);
            }
            for cls in 0..n_classes {
                targets.push((n_in + n_hidden + cls) as CellId);
            }
            targets.sort_unstable();
            targets.dedup();
            rows[n_in + h] = targets;
        }

        let conn = Csr::from_adjacency(&rows);
        let topology_fp = fnv_topology(&conn);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| 0.45 + (rng.next_f32() - 0.5) * 0.20)
            .collect();
        let init_weight_fp = fnv_weights(&weights);
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);

        Self {
            learner: MatrixLearner::for_arm(arm, cfg, 0.05),
            feedback: FixedRandomFeedback::new(n_cells, n_classes, seed ^ 0xDFA0_7E00),
            engine,
            n_in,
            n_hidden,
            n_classes,
            k_wta: cfg.temporal_k_wta,
            t_cursor: 0,
            topology_fp,
            init_weight_fp,
        }
    }

    fn hidden_id(&self, h: usize) -> CellId {
        (self.n_in + h) as CellId
    }

    fn readout_id(&self, cls: usize) -> CellId {
        (self.n_in + self.n_hidden + cls) as CellId
    }

    fn forward(
        &mut self,
        ex: &TemporalOrderExample,
        arm: MatrixArm,
        cfg: &DendriticMatrixConfig,
    ) -> TemporalForwardTrace {
        let saved = self.engine.cells().to_vec();
        let mut at = self.t_cursor;
        let mut readout_accum = [0.0f32; TEMPORAL_ORDER_N_CLASSES];
        let mut last_hidden_scores = Vec::new();
        let mut last_hidden_winners = Vec::new();
        let mut last_hidden_soft = Vec::new();
        let mut last_winner_at = at;

        // Mute hidden & readout thresholds so k-WTA governs hidden firing cleanly.
        for h in 0..self.n_hidden {
            self.engine.cell_mut(self.hidden_id(h)).theta = f32::INFINITY;
        }
        for c in 0..self.n_classes {
            self.engine.cell_mut(self.readout_id(c)).theta = f32::INFINITY;
        }

        let delay = self.engine.max_synaptic_delay().max(1);
        for step in 0..TEMPORAL_ORDER_T {
            let frame = &ex.frames[step * TEMPORAL_ORDER_N_IN..(step + 1) * TEMPORAL_ORDER_N_IN];
            let mut any_in = false;
            for (ch, &val) in frame.iter().enumerate() {
                if val > 0.0 {
                    self.engine.force_spike(ch as CellId, at);
                    any_in = true;
                }
            }
            let score_at = at + delay;
            if any_in || step > 0 {
                let _ = self.engine.step_until(score_at);
            }
            let scores: Vec<(CellId, f32)> = (0..self.n_hidden)
                .map(|h| {
                    let id = self.hidden_id(h);
                    self.engine.cell_mut(id).advance_to(score_at);
                    (id, self.engine.cell(id).v)
                })
                .collect();
            let (winners, soft) = if arm == MatrixArm::StraightThroughKwta {
                k_wta_straight_through(&scores, self.k_wta, cfg.st_temperature)
            } else {
                (k_wta(&scores, self.k_wta), Vec::new())
            };
            for h in 0..self.n_hidden {
                self.engine.cell_mut(self.hidden_id(h)).v = 0.0;
            }
            let winner_at = score_at + 1;
            for &w in &winners {
                self.engine.force_spike(w, winner_at);
            }
            let _ = self.engine.step_until(winner_at + delay);
            for (c, slot) in readout_accum.iter_mut().enumerate() {
                let rid = self.readout_id(c);
                self.engine.cell_mut(rid).advance_to(winner_at + delay);
                *slot += self.engine.cell(rid).v;
                self.engine.cell_mut(rid).v = 0.0;
            }
            if step + 1 == TEMPORAL_ORDER_T {
                last_hidden_scores = scores;
                last_hidden_winners = winners;
                last_hidden_soft = soft;
                last_winner_at = winner_at;
            }
            at = winner_at + delay + 1;
        }

        let mut best_cls = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (c, &s) in readout_accum.iter().enumerate() {
            if s > best_score {
                best_score = s;
                best_cls = c;
            }
        }
        // Emit predicted readout spike so readout STDP traces exist.
        self.engine.force_spike(self.readout_id(best_cls), at);
        let _ = self.engine.step_until(at + 1);

        TemporalForwardTrace {
            prediction: best_cls,
            target: ex.label as usize,
            readout_scores: readout_accum,
            last_hidden_scores,
            last_hidden_winners,
            last_hidden_soft,
            last_winner_at,
            saved_cells: saved,
        }
    }

    fn learn_and_finish(
        &mut self,
        trace: TemporalForwardTrace,
        arm: MatrixArm,
        cfg: &DendriticMatrixConfig,
        train: bool,
    ) -> f32 {
        let mut loser_delta_l1 = 0.0f32;
        if train {
            let mut err = vec![0.0f32; self.n_classes];
            if trace.prediction != trace.target {
                err[trace.target] = 1.0;
                err[trace.prediction] = -1.0;
            } else {
                err[trace.target] = 0.5;
            }
            let mut base_signal = self.feedback.project(&err);
            for (c, &e) in err.iter().enumerate() {
                base_signal.set(self.readout_id(c), e);
            }

            match arm {
                MatrixArm::ReferenceCeiling => {
                    self.learner.observe_spikes(&mut self.engine);
                }
                MatrixArm::MarginScaledCounterfactual => {
                    let mut margin_sig =
                        MarginScaledCredit::new(base_signal, self.engine.num_cells());
                    let v_b = boundary_below(&trace.last_hidden_scores, &trace.last_hidden_winners);
                    if v_b.is_finite() {
                        margin_sig.update_margins_for(
                            &trace.last_hidden_scores,
                            v_b,
                            cfg.margin_sigma,
                        );
                    }
                    let mut candidates = Vec::new();
                    let mut losers = Vec::new();
                    for &(cell, v) in &trace.last_hidden_scores {
                        if !trace.last_hidden_winners.contains(&cell) {
                            let phi = if v_b.is_finite() {
                                margin_weight(v, v_b, cfg.margin_sigma)
                            } else {
                                1.0
                            };
                            candidates.push(CandidateSpike {
                                cell,
                                t: trace.last_winner_at,
                                scale: (cfg.candidate_scale * phi).max(1e-3),
                            });
                            losers.push(cell);
                        }
                    }
                    let _ = self.learner.queue_candidate_spikes(candidates);
                    let w_before = self.engine.edge_w.clone();
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &margin_sig);
                    for (idx, (&w0, &w1)) in
                        w_before.iter().zip(self.engine.edge_w.iter()).enumerate()
                    {
                        if losers.contains(&self.engine.conn.col[idx]) {
                            loser_delta_l1 += (w1 - w0).abs();
                        }
                    }
                }
                MatrixArm::StraightThroughKwta => {
                    let mut soft_sig = PostSynapticCredit::zeros(self.engine.num_cells());
                    for c in 0..self.n_classes {
                        let rid = self.readout_id(c);
                        soft_sig.set(rid, base_signal.for_post(rid));
                    }
                    let mut candidates = Vec::new();
                    let mut losers = Vec::new();
                    for &(cell, sw) in &trace.last_hidden_soft {
                        soft_sig.set(cell, base_signal.for_post(cell) * sw);
                        if !trace.last_hidden_winners.contains(&cell) && sw > 0.0 {
                            candidates.push(CandidateSpike {
                                cell,
                                t: trace.last_winner_at,
                                scale: (cfg.candidate_scale * sw).max(1e-3),
                            });
                            losers.push(cell);
                        }
                    }
                    let _ = self.learner.queue_candidate_spikes(candidates);
                    let w_before = self.engine.edge_w.clone();
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &soft_sig);
                    for (idx, (&w0, &w1)) in
                        w_before.iter().zip(self.engine.edge_w.iter()).enumerate()
                    {
                        if losers.contains(&self.engine.conn.col[idx]) {
                            loser_delta_l1 += (w1 - w0).abs();
                        }
                    }
                }
                _ => {
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &base_signal);
                }
            }
            clear_all_eligibility(&mut self.engine);

            // Matched post-forward oracle target pulse for ReferenceCeiling.
            let corr_at = self.engine.time() + 2;
            for &w in &trace.last_hidden_winners {
                self.engine.force_spike(w, corr_at);
            }
            self.engine
                .force_spike(self.readout_id(trace.target), corr_at + 1);
            let _ = self.engine.step_until(corr_at + 2);
            if arm == MatrixArm::ReferenceCeiling {
                let mut sig = PostSynapticCredit::zeros(self.engine.num_cells());
                sig.set(self.readout_id(trace.target), 1.0);
                let _ = self
                    .learner
                    .update_with_credit_counted(&mut self.engine, &sig);
            } else {
                self.learner.observe_spikes(&mut self.engine);
            }
            clear_all_eligibility(&mut self.engine);
        }

        let now = self.engine.time();
        for (idx, prev) in trace.saved_cells.iter().enumerate() {
            let cell = self.engine.cell_mut(idx as CellId);
            cell.v = prev.v;
            cell.v_dend = [0.0; K];
            cell.theta = prev.theta;
            cell.branches = prev.branches;
            cell.last = now;
            cell.pre_reset_v = prev.pre_reset_v;
            cell.pre_reset_theta = prev.pre_reset_theta;
        }
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
        loser_delta_l1
    }
}

fn run_temporal_seed(
    cfg: &DendriticMatrixConfig,
    seed: u64,
    arm: MatrixArm,
    split: &TemporalOrderSplit,
) -> SeedArmOutcome {
    let mut graph = TemporalGraph::new(cfg, seed, arm);
    let mut loser_weight_delta_l1 = 0.0f32;
    for ex in &split.train {
        let tr = graph.forward(ex, arm, cfg);
        loser_weight_delta_l1 += graph.learn_and_finish(tr, arm, cfg, true);
    }

    let w_before_test = fnv_weights(&graph.engine.edge_w);
    let spikes_before = graph.engine.work().source_spikes;
    let mut probe = StimulusProbe::new();
    let mut preds_bin = Vec::with_capacity(split.test.len());
    let mut truths_bin = Vec::with_capacity(split.test.len());
    let mut distinct_classes = BTreeSet::new();
    let mut n_correct = 0usize;

    for ex in &split.test {
        let tr = graph.forward(ex, arm, cfg);
        probe.observe_f32(&tr.readout_scores);
        if tr.prediction == tr.target {
            n_correct += 1;
        }
        distinct_classes.insert(tr.prediction);
        preds_bin.push(tr.prediction.is_multiple_of(2));
        truths_bin.push(tr.target.is_multiple_of(2));
        let _ = graph.learn_and_finish(tr, arm, cfg, false);
    }

    let w_after_test = fnv_weights(&graph.engine.edge_w);
    let spikes_test = graph
        .engine
        .work()
        .source_spikes
        .saturating_sub(spikes_before);
    let denom = (graph.engine.num_cells() * split.test.len() * TEMPORAL_ORDER_T).max(1) as f32;
    let activity_sparsity = (spikes_test as f32 / denom).clamp(0.0, 1.0);
    let audit = ReadoutAudit::new(&preds_bin, &truths_bin, Some(&probe));
    let accuracy = n_correct as f32 / split.test.len().max(1) as f32;

    SeedArmOutcome {
        accuracy,
        activity_sparsity,
        audit,
        distinct_multiclass_preds: distinct_classes.len(),
        test_weights_unchanged: w_before_test == w_after_test,
        loser_weight_delta_l1,
    }
}

fn check_temporal_parity(
    cfg: &DendriticMatrixConfig,
    seed: u64,
    sample: &TemporalOrderExample,
) -> ParityChecks {
    let mut base = TemporalGraph::new(cfg, seed, MatrixArm::BaselineEligibility);
    let base_tr = base.forward(sample, MatrixArm::BaselineEligibility, cfg);
    let mut checks = ParityChecks {
        topology_equal: true,
        init_weights_equal: true,
        initial_predictions_equal: true,
        initial_winners_equal: true,
        test_weights_unchanged: true,
    };
    for arm in MatrixArm::ALL {
        let mut g = TemporalGraph::new(cfg, seed, arm);
        checks.topology_equal &= g.topology_fp == base.topology_fp;
        checks.init_weights_equal &= g.init_weight_fp == base.init_weight_fp;
        let tr = g.forward(sample, arm, cfg);
        checks.initial_predictions_equal &= tr.prediction == base_tr.prediction;
        checks.initial_winners_equal &= tr.last_hidden_winners == base_tr.last_hidden_winners;
    }
    checks
}

fn and_parity(a: ParityChecks, b: ParityChecks) -> ParityChecks {
    ParityChecks {
        topology_equal: a.topology_equal && b.topology_equal,
        init_weights_equal: a.init_weights_equal && b.init_weights_equal,
        initial_predictions_equal: a.initial_predictions_equal && b.initial_predictions_equal,
        initial_winners_equal: a.initial_winners_equal && b.initial_winners_equal,
        test_weights_unchanged: a.test_weights_unchanged && b.test_weights_unchanged,
    }
}

fn run_matrix(cfg: &DendriticMatrixConfig) -> MatrixReport {
    let config_hash = cfg.config_hash();
    let seeds = cfg.seeds();
    let mut parity = ParityChecks {
        topology_equal: true,
        init_weights_equal: true,
        initial_predictions_equal: true,
        initial_winners_equal: true,
        test_weights_unchanged: true,
    };
    let mut summaries = Vec::new();
    let mut run_logs = Vec::new();

    // Task A: C3-v2 depth sweep
    let c3_chance = 1.0 / cfg.c3_n_states as f32;
    for &depth in &cfg.c3_depths {
        let task_name = format!("c3-v2-d{depth}");
        let mut arm_outcomes: Vec<(MatrixArm, Vec<SeedArmOutcome>)> = Vec::new();

        // Pre-generate frozen splits per seed so all arms see identical examples.
        let frozen_splits: Vec<(u64, Vec<CreditDepthExample>, Vec<CreditDepthExample>)> = seeds
            .iter()
            .map(|&seed| {
                let mut tr_rng =
                    Rng::new(seed ^ (depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
                let mut te_rng =
                    Rng::new(seed ^ (depth as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let train: Vec<_> = (0..cfg.c3_n_train)
                    .map(|_| draw_example(&mut tr_rng, depth, cfg.c3_n_states))
                    .collect();
                let test: Vec<_> = (0..cfg.c3_n_test)
                    .map(|_| draw_example(&mut te_rng, depth, cfg.c3_n_states))
                    .collect();
                (seed, train, test)
            })
            .collect();

        if let Some((seed0, _, test0)) = frozen_splits.first() {
            if let Some(ex0) = test0.first() {
                parity = and_parity(parity, check_c3_parity(cfg, *seed0, depth, ex0));
            }
        }

        for arm in MatrixArm::ALL {
            let mut outcomes = Vec::with_capacity(seeds.len());
            for (seed, train, test) in &frozen_splits {
                let outcome = run_c3_seed(cfg, *seed, depth, arm, train, test);
                parity.test_weights_unchanged &= outcome.test_weights_unchanged;
                let mut log = RunLog::new(
                    config_hash.clone(),
                    *seed,
                    format!("{task_name}/{}", arm.as_str()),
                )
                .with_activity_sparsity(outcome.activity_sparsity);
                log.accuracy = outcome.accuracy;
                log.note = format!("loser_dw_l1={:.5}", outcome.loser_weight_delta_l1);
                run_logs.push(log);
                outcomes.push(outcome);
            }
            arm_outcomes.push((arm, outcomes));
        }

        let ref_mean = arm_outcomes
            .iter()
            .find(|(a, _)| *a == MatrixArm::ReferenceCeiling)
            .map(|(_, os)| mean(&os.iter().map(|o| o.accuracy).collect::<Vec<_>>()))
            .unwrap_or(0.0);

        for (arm, outcomes) in arm_outcomes {
            let accs: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
            let sparsities: Vec<f32> = outcomes.iter().map(|o| o.activity_sparsity).collect();
            let (m_acc, v_acc) = mean_var(&accs);
            let se_acc = std_error(&accs);
            let m_sp = mean(&sparsities);
            let health = if arm.is_reference() {
                CeilingHealth::evaluate(ref_mean, ref_mean, c3_chance)
            } else {
                CeilingHealth::evaluate(ref_mean, m_acc, c3_chance)
            };
            let first_audit = outcomes[0].audit.clone();
            let verdict = if arm.is_reference() {
                Verdict::Ceiling
            } else if first_audit.is_degenerate() {
                Verdict::Degenerate
            } else {
                Verdict::evaluate_mean(
                    m_acc,
                    cfg.accuracy_floor,
                    cfg.n_seeds,
                    cfg.scientific_n_seeds,
                    parity.all_pass() && health.is_usable(),
                )
            };
            summaries.push(ArmTaskSummary {
                task: task_name.clone(),
                arm,
                mean_accuracy: m_acc,
                std_error_accuracy: se_acc,
                variance_accuracy: v_acc,
                mean_sparsity: m_sp,
                ceiling_health: health,
                verdict,
                audit: first_audit,
                distinct_multiclass_preds: outcomes[0].distinct_multiclass_preds,
                seed_accuracies: accs,
            });
        }
    }

    // Task B: temporal_order (4-class shortcut-resistant sequence task)
    let task_name = "temporal-order".to_string();
    let frozen_temporal: Vec<(u64, TemporalOrderSplit)> = seeds
        .iter()
        .map(|&seed| {
            let split = TemporalOrderSplit::generate(
                cfg.temporal_n_train,
                cfg.temporal_n_test,
                TEMPORAL_DIFFICULTIES[0],
                seed,
            )
            .expect("valid temporal_order split");
            (seed, split)
        })
        .collect();

    if let Some((seed0, split0)) = frozen_temporal.first() {
        if let Some(ex0) = split0.test.first() {
            parity = and_parity(parity, check_temporal_parity(cfg, *seed0, ex0));
        }
    }

    let mut temp_outcomes: Vec<(MatrixArm, Vec<SeedArmOutcome>)> = Vec::new();
    for arm in MatrixArm::ALL {
        let mut outcomes = Vec::with_capacity(seeds.len());
        for (seed, split) in &frozen_temporal {
            let outcome = run_temporal_seed(cfg, *seed, arm, split);
            parity.test_weights_unchanged &= outcome.test_weights_unchanged;
            let mut log = RunLog::new(
                config_hash.clone(),
                *seed,
                format!("{task_name}/{}", arm.as_str()),
            )
            .with_activity_sparsity(outcome.activity_sparsity);
            log.accuracy = outcome.accuracy;
            log.note = format!("loser_dw_l1={:.5}", outcome.loser_weight_delta_l1);
            run_logs.push(log);
            outcomes.push(outcome);
        }
        temp_outcomes.push((arm, outcomes));
    }

    let temp_ref_mean = temp_outcomes
        .iter()
        .find(|(a, _)| *a == MatrixArm::ReferenceCeiling)
        .map(|(_, os)| mean(&os.iter().map(|o| o.accuracy).collect::<Vec<_>>()))
        .unwrap_or(0.0);

    for (arm, outcomes) in temp_outcomes {
        let accs: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
        let sparsities: Vec<f32> = outcomes.iter().map(|o| o.activity_sparsity).collect();
        let (m_acc, v_acc) = mean_var(&accs);
        let se_acc = std_error(&accs);
        let m_sp = mean(&sparsities);
        let health = if arm.is_reference() {
            CeilingHealth::evaluate(temp_ref_mean, temp_ref_mean, TEMPORAL_ORDER_CHANCE)
        } else {
            CeilingHealth::evaluate(temp_ref_mean, m_acc, TEMPORAL_ORDER_CHANCE)
        };
        let first_audit = outcomes[0].audit.clone();
        let verdict = if arm.is_reference() {
            Verdict::Ceiling
        } else if first_audit.is_degenerate() {
            Verdict::Degenerate
        } else {
            Verdict::evaluate_mean(
                m_acc,
                cfg.accuracy_floor,
                cfg.n_seeds,
                cfg.scientific_n_seeds,
                parity.all_pass() && health.is_usable(),
            )
        };
        summaries.push(ArmTaskSummary {
            task: task_name.clone(),
            arm,
            mean_accuracy: m_acc,
            std_error_accuracy: se_acc,
            variance_accuracy: v_acc,
            mean_sparsity: m_sp,
            ceiling_health: health,
            verdict,
            audit: first_audit,
            distinct_multiclass_preds: outcomes[0].distinct_multiclass_preds,
            seed_accuracies: accs,
        });
    }

    MatrixReport {
        config_hash,
        parity,
        summaries,
        run_logs,
    }
}

fn render_markdown(report: &MatrixReport, cfg: &DendriticMatrixConfig) -> String {
    let mut md = String::new();
    md.push_str("# Dendritic & Composable Eligibility Credit Matrix\n\n");
    md.push_str(&format!(
        "- **Config hash**: `{}` (protocol v{})\n\
         - **Mode**: {} (`n_seeds = {}`, scientific schedule = `{}`)\n\
         - **Forward parity**: `{}` (topology={}, init_weights={}, init_preds={}, init_winners={}, no_test_updates={})\n\n",
        report.config_hash,
        cfg.protocol_version,
        if cfg.quick { "quick pilot" } else { "scientific" },
        cfg.n_seeds,
        cfg.scientific_n_seeds,
        report.parity.all_pass(),
        report.parity.topology_equal,
        report.parity.init_weights_equal,
        report.parity.initial_predictions_equal,
        report.parity.initial_winners_equal,
        report.parity.test_weights_unchanged,
    ));

    md.push_str("## Results Summary\n\n");
    md.push_str(
        "| Task | Arm | Mean Acc | SE | Var | Activity Sparsity | Distinct Classes | Seeds | Ceiling Health | Verdict |\n\
         |---|---|---:|---:|---:|---:|---:|---:|---|---|\n",
    );
    for row in &report.summaries {
        let verdict_label = row.verdict.label();
        let health_label = row.ceiling_health.label();
        let n_seeds_row = row.seed_accuracies.len();
        md.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {:.6} | {:.5} | {} | {} | {} | {} |\n",
            row.task,
            row.arm.as_str(),
            row.mean_accuracy,
            row.std_error_accuracy,
            row.variance_accuracy,
            row.mean_sparsity,
            row.distinct_multiclass_preds,
            n_seeds_row,
            health_label,
            verdict_label,
        ));
    }

    md.push_str("\n## Readout Audit Diagnostics (Seed 0 per Task/Arm)\n\n");
    md.push_str(ReadoutAudit::markdown_header());
    md.push('\n');
    for row in &report.summaries {
        let label = format!("{}/{}", row.task, row.arm.as_str());
        md.push_str(&row.audit.markdown_row(&label));
        md.push('\n');
    }

    md
}

fn emit_gc7_logs(report: &MatrixReport) -> Result<Vec<String>, String> {
    let mut logger = StructuredLogger::new();
    let mut lines = Vec::with_capacity(report.run_logs.len());
    for log in &report.run_logs {
        let line = logger
            .emit_results(log)
            .map_err(|e| format!("GC7 emit failed: {e}"))?;
        lines.push(line);
    }
    Ok(lines)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut quick = false;
    let mut out_path: Option<PathBuf> = None;
    let mut log_out_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--log-out" => {
                i += 1;
                if i < args.len() {
                    log_out_path = Some(PathBuf::from(&args[i]));
                }
            }
            _ => {}
        }
        i += 1;
    }

    let cfg = if quick {
        DendriticMatrixConfig::quick()
    } else {
        DendriticMatrixConfig::scientific()
    };

    let report = run_matrix(&cfg);
    let log_lines = match emit_gc7_logs(&report) {
        Ok(lines) => lines,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let md = render_markdown(&report, &cfg);
    if let Some(path) = out_path {
        if let Err(err) = write_report(&path, &md) {
            eprintln!("failed to write report: {err}");
            return ExitCode::FAILURE;
        }
    } else {
        print!("{md}");
    }

    if let Some(path) = log_out_path {
        let payload = log_lines.join("\n") + "\n";
        if let Err(err) = write_report(&path, &payload) {
            eprintln!("failed to write GC7 logs: {err}");
            return ExitCode::FAILURE;
        }
    }

    if !report.parity.all_pass() {
        eprintln!("forward parity check failed: {:?}", report.parity);
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_mode_passes_forward_parity_readout_audit_and_gc7_sparsity() {
        let cfg = DendriticMatrixConfig::quick();
        let report = run_matrix(&cfg);
        assert!(
            report.parity.all_pass(),
            "forward parity failed: {:?}",
            report.parity
        );
        // All 8 arms across 2 C3 depths + 1 temporal-order task = 24 summaries.
        assert_eq!(report.summaries.len(), MatrixArm::ALL.len() * 3);
        // Every run log emits valid GC7 activity_sparsity.
        let lines = emit_gc7_logs(&report).expect("GC7 activity_sparsity emission must succeed");
        assert_eq!(lines.len(), report.run_logs.len());
        assert!(
            lines.iter().all(|l| l.contains("activity_sparsity=")),
            "every GC7 log record must include activity_sparsity"
        );
        // Every arm on every task has stimulus delivery observed by ReadoutAudit.
        for s in &report.summaries {
            assert!(
                s.audit.n_distinct_states.unwrap_or(0) > 1,
                "arm {}/{} failed stimulus delivery audit",
                s.task,
                s.arm.as_str()
            );
            assert!(
                s.mean_sparsity > 0.0 && s.mean_sparsity <= 1.0,
                "arm {}/{} sparsity out of bounds: {}",
                s.task,
                s.arm.as_str(),
                s.mean_sparsity
            );
        }
    }

    #[test]
    fn quick_mode_is_deterministic_gc3() {
        let cfg = DendriticMatrixConfig::quick();
        let r1 = run_matrix(&cfg);
        let r2 = run_matrix(&cfg);
        assert_eq!(r1.config_hash, r2.config_hash);
        assert_eq!(r1.summaries.len(), r2.summaries.len());
        for (a, b) in r1.summaries.iter().zip(r2.summaries.iter()) {
            assert_eq!(a.task, b.task);
            assert_eq!(a.arm, b.arm);
            assert_eq!(a.mean_accuracy.to_bits(), b.mean_accuracy.to_bits());
            assert_eq!(a.mean_sparsity.to_bits(), b.mean_sparsity.to_bits());
            assert_eq!(a.seed_accuracies, b.seed_accuracies);
        }
    }

    #[test]
    fn margin_scaled_credit_with_candidate_spike_updates_loser_weights() {
        // Counterfactual pairing guardrail (DESIGN_2026-09-05_THE_COUNTERFACTUAL_ARM.md):
        // MarginScaledCredit paired with CandidateSpike must produce non-zero loser weight updates.
        let cfg = DendriticMatrixConfig::quick();
        let seed = cfg.seeds()[0];
        let mut tr_rng = Rng::new(seed ^ 0x1234);
        let mut te_rng = Rng::new(seed ^ 0x5678);
        let train: Vec<_> = (0..16)
            .map(|_| draw_example(&mut tr_rng, 1, cfg.c3_n_states))
            .collect();
        let test: Vec<_> = (0..60)
            .map(|_| draw_example(&mut te_rng, 1, cfg.c3_n_states))
            .collect();
        let outcome = run_c3_seed(
            &cfg,
            seed,
            1,
            MatrixArm::MarginScaledCounterfactual,
            &train,
            &test,
        );
        assert!(
            outcome.loser_weight_delta_l1 > 0.0,
            "MarginScaledCredit + CandidateSpike must produce strictly non-zero loser weight updates, got {}",
            outcome.loser_weight_delta_l1
        );

        let st_outcome = run_c3_seed(&cfg, seed, 1, MatrixArm::StraightThroughKwta, &train, &test);
        assert!(
            st_outcome.loser_weight_delta_l1 > 0.0,
            "k_wta_straight_through + soft loser credit must produce strictly non-zero loser weight updates, got {}",
            st_outcome.loser_weight_delta_l1
        );
    }
}
