//! Event-driven binary-spike compositional credit-depth runner (`c3bs-*`).
//!
//! Replaces C3 v2's `theta = f32::INFINITY` override and forced 1-of-N `k_wta`
//! selection with native event-driven [`Cell`] threshold crossings (`v >= theta`),
//! local adaptive threshold homeostasis (`THETA_REST`, `TAU_THETA`, `DELTA_THETA`),
//! strictly cell-local surrogate derivatives, operation-conditioned Kolen-Pollack
//! credit wired through [`binn_learn::CreditSignal`], and per-layer GC7
//! [`ActivityLog`] sparsity telemetry.

use std::collections::BTreeMap;

use binn_areas::ActivityLog;
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, CreditDepthExample};
use binn_engine::{CellId, Engine, K, THETA_REST, V_RESET};
use binn_learn::{
    apply_local_credit_to_edges, OpConditionedKolenPollack, PostSynapticCredit, SurrogateKind,
    LOCAL_CREDIT_CLAMP, LOCAL_WEIGHT_BOUND,
};

use crate::c3_binary_spike_config::{
    C3BinarySpikeArm, C3BinarySpikeConfig, C3_BINARY_SPIKE_PROTOCOL_VERSION,
};
use crate::guards::{gap_closed_clamped, ReadoutAudit, StimulusProbe, Z_95};
use crate::runner::{mean_var, std_error};

/// Per-depth summary for one arm across all seeds.
#[derive(Clone, Debug, PartialEq)]
pub struct C3BinarySpikeDepthResult {
    pub arm: C3BinarySpikeArm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub lcb95_accuracy: f32,
    pub seed_accuracies: Vec<f32>,
    /// Mean GC7 firing sparsity across all hidden layers during training.
    pub mean_train_sparsity: f32,
    /// Minimum per-layer mean firing sparsity across all layers and seeds during training.
    pub min_layer_train_sparsity: f32,
    /// Maximum per-layer mean firing sparsity across all layers and seeds during training.
    pub max_layer_train_sparsity: f32,
    /// Per-layer mean firing sparsity averaged across seeds during training.
    pub per_layer_train_sparsity: Vec<f32>,
    /// Whether every seed's readout audit was non-degenerate.
    pub readout_audit_clean: bool,
}

/// Summary of one arm across all tested depths.
#[derive(Clone, Debug, PartialEq)]
pub struct C3BinarySpikeArmResult {
    pub arm: C3BinarySpikeArm,
    pub config_hash: String,
    /// Deepest depth where `mean_accuracy >= accuracy_floor` and `lcb95 >= lcb95_floor`.
    pub d_star: Option<usize>,
    /// Deepest depth where `mean_accuracy >= accuracy_floor`.
    pub d_star_mean: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3BinarySpikeVerdict {
    Pilot,
    Measured,
}

impl C3BinarySpikeVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Measured => "MEASURED",
        }
    }
}

/// Shared-forward and non-leakage parity checks across arms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct C3BinarySpikeParityEvidence {
    pub topology_equal: bool,
    pub initialization_equal: bool,
    pub frozen_examples_equal: bool,
    pub initial_predictions_equal: bool,
    pub initial_spikes_equal: bool,
    pub target_independent_forward: bool,
    pub test_updates_absent: bool,
    pub finite_thresholds_only: bool,
}

impl C3BinarySpikeParityEvidence {
    pub fn all_pass(&self) -> bool {
        self.topology_equal
            && self.initialization_equal
            && self.frozen_examples_equal
            && self.initial_predictions_equal
            && self.initial_spikes_equal
            && self.target_independent_forward
            && self.test_updates_absent
            && self.finite_thresholds_only
    }
}

/// Full report returned by [`C3BinarySpikeRunner::run`].
#[derive(Clone, Debug, PartialEq)]
pub struct C3BinarySpikeReport {
    pub protocol_version: u64,
    pub verdict: C3BinarySpikeVerdict,
    pub depth_results: Vec<C3BinarySpikeDepthResult>,
    pub arm_results: Vec<C3BinarySpikeArmResult>,
    pub parity: C3BinarySpikeParityEvidence,
}

impl C3BinarySpikeReport {
    pub fn arm_result(&self, arm: C3BinarySpikeArm) -> &C3BinarySpikeArmResult {
        self.arm_results
            .iter()
            .find(|r| r.arm == arm)
            .expect("C3 binary-spike arm result missing")
    }

    pub fn depth_result(
        &self,
        arm: C3BinarySpikeArm,
        depth: usize,
    ) -> Option<&C3BinarySpikeDepthResult> {
        self.depth_results
            .iter()
            .find(|r| r.arm == arm && r.depth == depth)
    }

    /// Fraction of the matched binary-spike BPTT gap above chance closed by
    /// the strict-local Kolen-Pollack arm at `depth`.
    pub fn gap_closed_at(&self, depth: usize, n_states: usize) -> f32 {
        let chance = 1.0 / n_states.max(1) as f32;
        let local = self
            .depth_result(C3BinarySpikeArm::OpCondKolenPollack, depth)
            .map(|r| r.mean_accuracy)
            .unwrap_or(0.0);
        let bptt = self
            .depth_result(C3BinarySpikeArm::MatchedBptt, depth)
            .map(|r| r.mean_accuracy)
            .unwrap_or(0.0);
        gap_closed_clamped(local, chance, bptt, 0.05).unwrap_or(0.0)
    }
}

#[derive(Default)]
pub struct C3BinarySpikeRunner;

impl C3BinarySpikeRunner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &C3BinarySpikeConfig) -> C3BinarySpikeReport {
        assert!(
            config.kill_gate_override,
            "C3BinarySpikeRunner requires explicit kill_gate_override"
        );
        assert!(config.min_depth >= 1);
        assert!(config.max_depth >= config.min_depth);
        assert_eq!(
            config.n_operations, 2,
            "credit-depth task oracle currently has two operations"
        );

        let mut depth_results = Vec::new();
        let mut parity = C3BinarySpikeParityEvidence {
            topology_equal: true,
            initialization_equal: true,
            frozen_examples_equal: true,
            initial_predictions_equal: true,
            initial_spikes_equal: true,
            target_independent_forward: true,
            test_updates_absent: true,
            finite_thresholds_only: true,
        };

        for depth in config.min_depth..=config.max_depth {
            let mut per_arm: BTreeMap<&'static str, Vec<ArmOutcome>> = C3BinarySpikeArm::ALL
                .into_iter()
                .map(|arm| (arm.as_str(), Vec::with_capacity(config.n_seeds)))
                .collect();

            for seed in config.seeds() {
                let frozen = FrozenDepthSplit::new(config, seed, depth);
                let probe = parity_probe(config, seed, depth, &frozen);
                parity = and_parity(parity, probe);
                for arm in C3BinarySpikeArm::ALL {
                    let outcome = run_arm(config, seed, depth, &frozen, arm);
                    parity.test_updates_absent &= outcome.test_weights_unchanged;
                    parity.finite_thresholds_only &= outcome.finite_thresholds_only;
                    per_arm
                        .get_mut(arm.as_str())
                        .expect("arm accumulator")
                        .push(outcome);
                }
            }

            for arm in C3BinarySpikeArm::ALL {
                let outcomes = per_arm.remove(arm.as_str()).expect("arm outcomes");
                let seed_accuracies: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
                let (mean_accuracy, variance_accuracy) = mean_var(&seed_accuracies);
                let se = std_error(&seed_accuracies);
                let lcb95_accuracy = if seed_accuracies.len() > 1 {
                    (mean_accuracy - Z_95 * se).clamp(0.0, 1.0)
                } else {
                    mean_accuracy
                };

                let mut per_layer_sums = vec![0.0f32; depth];
                let mut min_layer = f32::INFINITY;
                let mut max_layer = f32::NEG_INFINITY;
                let mut readout_audit_clean = true;
                for o in &outcomes {
                    readout_audit_clean &= o.readout_audit_clean;
                    for (l, &sp) in o.layer_train_sparsity.iter().enumerate() {
                        per_layer_sums[l] += sp;
                        if sp < min_layer {
                            min_layer = sp;
                        }
                        if sp > max_layer {
                            max_layer = sp;
                        }
                    }
                }
                let denom = outcomes.len().max(1) as f32;
                let per_layer_train_sparsity: Vec<f32> =
                    per_layer_sums.into_iter().map(|s| s / denom).collect();
                let mean_train_sparsity =
                    per_layer_train_sparsity.iter().sum::<f32>() / depth as f32;

                depth_results.push(C3BinarySpikeDepthResult {
                    arm,
                    depth,
                    mean_accuracy,
                    variance_accuracy,
                    lcb95_accuracy,
                    seed_accuracies,
                    mean_train_sparsity,
                    min_layer_train_sparsity: min_layer,
                    max_layer_train_sparsity: max_layer,
                    per_layer_train_sparsity,
                    readout_audit_clean,
                });
            }
        }

        assert!(
            parity.all_pass(),
            "C3 binary-spike forward-parity contract failed: {parity:?}"
        );

        let arm_results = C3BinarySpikeArm::ALL
            .into_iter()
            .map(|arm| {
                let d_star = depth_results
                    .iter()
                    .filter(|r| {
                        r.arm == arm
                            && r.mean_accuracy >= config.accuracy_floor
                            && r.lcb95_accuracy >= config.lcb95_floor
                    })
                    .map(|r| r.depth)
                    .max();
                let d_star_mean = depth_results
                    .iter()
                    .filter(|r| r.arm == arm && r.mean_accuracy >= config.accuracy_floor)
                    .map(|r| r.depth)
                    .max();
                C3BinarySpikeArmResult {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                    d_star_mean,
                }
            })
            .collect();

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3BinarySpikeVerdict::Pilot
        } else {
            C3BinarySpikeVerdict::Measured
        };

        C3BinarySpikeReport {
            protocol_version: C3_BINARY_SPIKE_PROTOCOL_VERSION,
            verdict,
            depth_results,
            arm_results,
            parity,
        }
    }

    pub fn render_markdown(report: &C3BinarySpikeReport, config: &C3BinarySpikeConfig) -> String {
        let mut md = String::new();
        md.push_str("# C3 Binary-Spike — event-driven compositional credit assignment\n\n");
        md.push_str(
            "**Exploratory post-G2 protocol.** Native event-driven LIF spiking \
             (`v >= theta`, adaptive `theta`) replaces forced 1-of-N hard `k_wta` \
             and `theta = f32::INFINITY`. Canonical `results/`, `hybrid-results/`, \
             and `C3V2Config` remain unchanged.\n\n",
        );
        md.push_str(&format!(
            "- protocol version: {}\n- verdict: **{}**\n- seeds: {}\n\
             - depth: {}..={}\n- hidden width: {}\n- train/test per depth×seed: {}/{}\n\
             - D* floor (mean & 95% LCB): {:.2}\n- forward parity & finite thresholds: **{}**\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.hidden_width,
            config.n_train,
            config.n_test,
            config.lcb95_floor,
            if report.parity.all_pass() {
                "OK"
            } else {
                "FAILED"
            }
        ));

        md.push_str("## Arm hashes and D*\n\n");
        md.push_str("| arm | hash | D* (LCB95) | D* (mean) |\n|---|---|---:|---:|\n");
        for r in &report.arm_results {
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {} |\n",
                r.arm.as_str(),
                r.config_hash,
                opt_depth(r.d_star),
                opt_depth(r.d_star_mean)
            ));
        }

        md.push_str("\n## Accuracy and GC7 sparsity by depth\n\n");
        md.push_str(
            "| depth | arm | mean acc | 95% LCB | mean sparsity | layer min..max | audit clean |\n\
             |---:|---|---:|---:|---:|---|---|\n",
        );
        for r in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.4} | {:.4} | {:.4}..{:.4} | {} |\n",
                r.depth,
                r.arm.as_str(),
                r.mean_accuracy,
                r.lcb95_accuracy,
                r.mean_train_sparsity,
                r.min_layer_train_sparsity,
                r.max_layer_train_sparsity,
                r.readout_audit_clean
            ));
        }

        md.push_str("\n## Gap closed vs matched binary-spike BPTT\n\n");
        md.push_str("| depth | gap closed |\n|---:|---:|\n");
        for depth in config.min_depth..=config.max_depth {
            let gc = report.gap_closed_at(depth, config.n_states);
            md.push_str(&format!("| {} | {:.4} |\n", depth, gc));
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
    fn new(config: &C3BinarySpikeConfig, seed: u64, depth: usize) -> Self {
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

/// Event-driven binary-spike compositional network on [`Engine`].
///
/// Layout of cells per layer `l in 0..depth`:
/// - `in_dim(l) = if l == 0 { n_states + 1 } else { hidden_width + 1 }`
///   (the final slot is a per-operation bias source cell).
/// - `src(l, op, i)` for `op in 0..n_operations`, `i in 0..in_dim(l)`.
/// - `hidden(l, j)` for `j in 0..hidden_width` (native LIF cells with finite
///   adaptive `theta`).
///
/// Readout cells after all layers:
/// - `readout_bias_cell` (1 cell)
/// - `readout(s)` for `s in 0..n_states`
struct BinarySpikeCompositionalGraph {
    engine: Engine,
    kp: OpConditionedKolenPollack,
    surrogate: SurrogateKind,
    layer_activity: Vec<ActivityLog>,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    hidden_width: usize,
    layer_offsets: Vec<usize>,
    readout_bias_id: CellId,
    readout_offset: usize,
    t_cursor: Tick,
    eta: f32,
    lambda: f32,
    topology_fingerprint: u64,
    initial_weight_fingerprint: u64,
}

impl BinarySpikeCompositionalGraph {
    fn new(config: &C3BinarySpikeConfig, seed: u64, depth: usize) -> Self {
        let mut layer_offsets = Vec::with_capacity(depth);
        let mut cursor = 0usize;
        for l in 0..depth {
            layer_offsets.push(cursor);
            let in_dim = if l == 0 {
                config.n_states + 1
            } else {
                config.hidden_width + 1
            };
            cursor += config.n_operations * in_dim + config.hidden_width;
        }
        let readout_bias_id = cursor as CellId;
        cursor += 1;
        let readout_offset = cursor;
        cursor += config.n_states;
        let n_cells = cursor;

        let mut rows = vec![Vec::<u32>::new(); n_cells];
        let mut edge_init_kinds = Vec::<EdgeInitKind>::new();

        for (l, &layer_offset) in layer_offsets.iter().enumerate().take(depth) {
            let in_dim = if l == 0 {
                config.n_states + 1
            } else {
                config.hidden_width + 1
            };
            let hidden_base = layer_offset + config.n_operations * in_dim;
            for op in 0..config.n_operations {
                for i in 0..in_dim {
                    let src = layer_offset + op * in_dim + i;
                    let is_bias = i == in_dim - 1;
                    for j in 0..config.hidden_width {
                        rows[src].push((hidden_base + j) as CellId);
                        let kind = if is_bias {
                            if l == 0 {
                                EdgeInitKind::Layer0Bias
                            } else {
                                EdgeInitKind::HiddenBias
                            }
                        } else if l == 0 {
                            EdgeInitKind::Layer0Weight
                        } else {
                            EdgeInitKind::HiddenWeight
                        };
                        edge_init_kinds.push(kind);
                    }
                }
            }
        }

        // Last hidden layer -> readout cells.
        let last_in_dim = if depth == 1 {
            config.n_states + 1
        } else {
            config.hidden_width + 1
        };
        let last_hidden_base = layer_offsets[depth - 1] + config.n_operations * last_in_dim;
        for j in 0..config.hidden_width {
            let src = last_hidden_base + j;
            for s in 0..config.n_states {
                rows[src].push((readout_offset + s) as CellId);
                edge_init_kinds.push(EdgeInitKind::ReadoutWeight);
            }
        }
        // Readout bias -> readout cells.
        for s in 0..config.n_states {
            rows[readout_bias_id as usize].push((readout_offset + s) as CellId);
            edge_init_kinds.push(EdgeInitKind::ReadoutBias);
        }

        let conn = Csr::from_adjacency(&rows);
        assert_eq!(conn.nnz(), edge_init_kinds.len());
        let topology_fingerprint = fingerprint_topology(&conn);

        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3B5_600D));
        // Scale hidden weights for ~25-30% initial firing sparsity at THETA_REST = 1.0.
        let expected_active = (0.25 * config.hidden_width as f32).max(1.0);
        let hid_scale = 0.85 / expected_active.sqrt();
        let weights: Vec<f32> = edge_init_kinds
            .into_iter()
            .map(|kind| match kind {
                EdgeInitKind::Layer0Weight => (rng.next_f32() * 2.0 - 1.0) * 0.55,
                EdgeInitKind::Layer0Bias => 0.82 + (rng.next_f32() * 2.0 - 1.0) * 0.05,
                EdgeInitKind::HiddenWeight => (rng.next_f32() * 2.0 - 1.0) * hid_scale,
                EdgeInitKind::HiddenBias => 0.85 + (rng.next_f32() * 2.0 - 1.0) * 0.05,
                EdgeInitKind::ReadoutWeight => (rng.next_f32() * 2.0 - 1.0) * 0.15,
                EdgeInitKind::ReadoutBias => 0.0,
            })
            .collect();
        let initial_weight_fingerprint = fingerprint_weights(&weights);

        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);

        let surrogate = SurrogateKind::Triangular {
            width: config.surrogate_width,
        };
        let kp = OpConditionedKolenPollack::new(
            depth,
            config.n_operations,
            config.hidden_width,
            config.n_states,
            surrogate,
            seed ^ (depth as u64).wrapping_mul(0x4B50_9E37),
        );

        let layer_activity = (0..depth).map(|_| ActivityLog::new()).collect();

        Self {
            engine,
            kp,
            surrogate,
            layer_activity,
            depth,
            n_states: config.n_states,
            n_operations: config.n_operations,
            hidden_width: config.hidden_width,
            layer_offsets,
            readout_bias_id,
            readout_offset,
            t_cursor: 0,
            eta: config.eta,
            lambda: config.lambda,
            topology_fingerprint,
            initial_weight_fingerprint,
        }
    }

    #[inline]
    fn in_dim(&self, layer: usize) -> usize {
        if layer == 0 {
            self.n_states + 1
        } else {
            self.hidden_width + 1
        }
    }

    #[inline]
    fn src(&self, layer: usize, op: usize, idx: usize) -> CellId {
        (self.layer_offsets[layer] + op * self.in_dim(layer) + idx) as CellId
    }

    #[inline]
    fn src_bias(&self, layer: usize, op: usize) -> CellId {
        self.src(layer, op, self.in_dim(layer) - 1)
    }

    #[inline]
    fn hidden(&self, layer: usize, j: usize) -> CellId {
        (self.layer_offsets[layer] + self.n_operations * self.in_dim(layer) + j) as CellId
    }

    #[inline]
    fn readout(&self, state: usize) -> CellId {
        (self.readout_offset + state) as CellId
    }

    fn all_thresholds_finite(&self) -> bool {
        self.engine
            .cells()
            .iter()
            .all(|cell| cell.theta.is_finite() && cell.theta >= THETA_REST - 1e-6)
    }

    /// Execute one event-driven binary-spike forward pass on [`Engine`].
    ///
    /// Zero `k_wta` calls and zero `theta = f32::INFINITY` overrides: every
    /// hidden [`Cell`] integrates incoming synaptic deposits and emits a native
    /// binary spike iff `v >= theta`.
    fn forward(&mut self, example: &CreditDepthExample, record_activity: bool) -> ForwardTrace {
        let mut spikes: Vec<Vec<bool>> = Vec::with_capacity(self.depth);
        let mut v_pre = Vec::with_capacity(self.depth);
        let mut theta_before = Vec::with_capacity(self.depth);

        let mut at = self.t_cursor;
        for (layer, &op) in example.operations.iter().enumerate() {
            // Advance hidden cells to `at` so adaptive thresholds relax via TAU_THETA,
            // and snapshot each cell's own finite local threshold.
            let mut layer_theta = Vec::with_capacity(self.hidden_width);
            for j in 0..self.hidden_width {
                let id = self.hidden(layer, j);
                self.engine.cell_mut(id).advance_to(at);
                layer_theta.push(self.engine.cell(id).theta);
            }

            if layer == 0 {
                self.engine.force_spike(self.src(0, op, example.start), at);
                self.engine.force_spike(self.src_bias(0, op), at);
            } else {
                let prev = &spikes[layer - 1];
                for (i, &fired) in prev.iter().enumerate() {
                    if fired {
                        self.engine.force_spike(self.src(layer, op, i), at);
                    }
                }
                self.engine.force_spike(self.src_bias(layer, op), at);
            }

            let deliver_at = at + 1;
            let produced = self.engine.step_until(deliver_at);

            let hidden_start = self.hidden(layer, 0);
            let hidden_end = hidden_start + self.hidden_width as CellId;
            let mut layer_spikes = vec![false; self.hidden_width];
            for sp in produced.as_slice() {
                if sp.cell >= hidden_start && sp.cell < hidden_end {
                    layer_spikes[(sp.cell - hidden_start) as usize] = true;
                }
            }

            let mut layer_v_pre = Vec::with_capacity(self.hidden_width);
            for j in 0..self.hidden_width {
                layer_v_pre.push(self.engine.last_step_charge(self.hidden(layer, j)));
            }

            if record_activity {
                let n_spiked = layer_spikes.iter().filter(|&&s| s).count();
                self.layer_activity[layer].record(self.hidden_width, n_spiked);
            }

            spikes.push(layer_spikes);
            v_pre.push(layer_v_pre);
            theta_before.push(layer_theta);
            at = deliver_at + 1;
        }

        // Last hidden layer spikes at `at - 1` already scheduled fan-out to
        // readout cells at `at`. Add the readout bias spike at `at - 1` (current
        // engine time) so it lands at `at` alongside hidden spikes.
        let readout_src_at = self.engine.time();
        self.engine
            .force_spike(self.readout_bias_id, readout_src_at);
        let readout_at = readout_src_at + 1;
        let _ = self.engine.step_until(readout_at);

        let mut logits = Vec::with_capacity(self.n_states);
        for s in 0..self.n_states {
            logits.push(self.engine.last_step_charge(self.readout(s)));
        }

        let mut prediction = 0usize;
        let mut best = f32::NEG_INFINITY;
        for (s, &val) in logits.iter().enumerate() {
            if val > best {
                best = val;
                prediction = s;
            }
        }

        ForwardTrace {
            start: example.start,
            operations: example.operations.clone(),
            target: example.target,
            prediction,
            logits,
            spikes,
            v_pre,
            theta_before,
        }
    }

    fn learn_and_finish(
        &mut self,
        trace: &ForwardTrace,
        arm: C3BinarySpikeArm,
        train: bool,
        eta_step: f32,
    ) {
        if train {
            let probs = softmax(&trace.logits);
            let terminal_error: Vec<f32> = probs
                .into_iter()
                .enumerate()
                .map(|(s, p)| f32::from(s == trace.target) - p)
                .collect();

            let (active_pres, bias_pres) = self.collect_active_pres(trace);
            match arm {
                C3BinarySpikeArm::OpCondKolenPollack => {
                    let signal = self.kp.compute_credit(
                        self.engine.num_cells(),
                        |l, j| self.hidden(l, j),
                        |s| self.readout(s),
                        &trace.operations,
                        &trace.v_pre,
                        &trace.theta_before,
                        &terminal_error,
                    );
                    let _ = apply_local_credit_to_edges(
                        &mut self.engine,
                        &signal,
                        &active_pres,
                        eta_step,
                        self.lambda,
                    );
                    let _ = apply_local_credit_to_edges(
                        &mut self.engine,
                        &signal,
                        &bias_pres,
                        eta_step,
                        0.0,
                    );
                    let layer_offsets = &self.layer_offsets;
                    let n_states = self.n_states;
                    let n_operations = self.n_operations;
                    let hidden_width = self.hidden_width;
                    let readout_offset = self.readout_offset;
                    let hidden_id = |l: usize, j: usize| -> CellId {
                        let in_dim = if l == 0 {
                            n_states + 1
                        } else {
                            hidden_width + 1
                        };
                        (layer_offsets[l] + n_operations * in_dim + j) as CellId
                    };
                    let readout_id = |s: usize| -> CellId { (readout_offset + s) as CellId };
                    self.kp.update_feedback_local(
                        &signal,
                        hidden_id,
                        readout_id,
                        &trace.operations,
                        &trace.spikes,
                        eta_step,
                        self.lambda,
                        0.015,
                    );
                }
                C3BinarySpikeArm::MatchedBptt => {
                    let signal = self.compute_bptt_credit(trace, &terminal_error);
                    let _ = apply_local_credit_to_edges(
                        &mut self.engine,
                        &signal,
                        &active_pres,
                        eta_step,
                        self.lambda,
                    );
                    let _ = apply_local_credit_to_edges(
                        &mut self.engine,
                        &signal,
                        &bias_pres,
                        eta_step,
                        0.0,
                    );
                }
            }
        }

        // Reset sub-threshold membrane voltages between independent examples
        // while preserving each cell's adaptive `theta` for homeostatic control.
        let now = self.engine.time();
        let n_cells = self.engine.num_cells();
        for id in 0..n_cells {
            let cell = self.engine.cell_mut(id as CellId);
            cell.advance_to(now);
            cell.v = V_RESET;
            cell.v_dend = [0.0; K];
        }
        self.engine.close_inhibited_cycle();
        self.t_cursor = now + 6;
    }

    fn collect_active_pres(&self, trace: &ForwardTrace) -> ActivePres {
        let mut active = Vec::new();
        let mut biases = Vec::new();
        for (layer, &op) in trace.operations.iter().enumerate() {
            if layer == 0 {
                for s in 0..self.n_states {
                    active.push((self.src(0, op, s), s == trace.start));
                }
                biases.push((self.src_bias(0, op), true));
            } else {
                let prev = &trace.spikes[layer - 1];
                for (i, &fired) in prev.iter().enumerate() {
                    active.push((self.src(layer, op, i), fired));
                }
                biases.push((self.src_bias(layer, op), true));
            }
        }
        let last = self.depth - 1;
        for (j, &fired) in trace.spikes[last]
            .iter()
            .enumerate()
            .take(self.hidden_width)
        {
            active.push((self.hidden(last, j), fired));
        }
        biases.push((self.readout_bias_id, true));
        (active, biases)
    }

    /// Matched binary-spike BPTT reference credit on the exact same forward
    /// pass (uses forward weight transposes + same local surrogate derivative).
    fn compute_bptt_credit(
        &self,
        trace: &ForwardTrace,
        terminal_error: &[f32],
    ) -> PostSynapticCredit {
        let mut signal = PostSynapticCredit::zeros(self.engine.num_cells());
        for (s, &err) in terminal_error.iter().enumerate() {
            signal.set(
                self.readout(s),
                err.clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP),
            );
        }

        let mut layer_delta = vec![vec![0.0f32; self.hidden_width]; self.depth];
        let last = self.depth - 1;

        // Readout -> last hidden layer via forward CSR weights W_out.
        for j in 0..self.hidden_width {
            let pre = self.hidden(last, j) as usize;
            let start = self.engine.conn.row_ptr[pre] as usize;
            let end = self.engine.conn.row_ptr[pre + 1] as usize;
            let mut fb = 0.0f32;
            for edge in start..end {
                let post = self.engine.conn.col[edge] as usize;
                let s = post - self.readout_offset;
                fb += self.engine.edge_w[edge] * terminal_error[s];
            }
            let deriv = self
                .surrogate
                .derivative(trace.v_pre[last][j], trace.theta_before[last][j]);
            let delta = (fb * deriv).clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP);
            layer_delta[last][j] = delta;
            signal.set(self.hidden(last, j), delta);
        }

        // Layer l + 1 -> layer l via forward CSR weights W[l + 1][op_{l + 1}].
        for l in (0..last).rev() {
            let next_op = trace.operations[l + 1];
            let next_hidden_base = self.hidden(l + 1, 0) as usize;
            for i in 0..self.hidden_width {
                let pre = self.src(l + 1, next_op, i) as usize;
                let start = self.engine.conn.row_ptr[pre] as usize;
                let end = self.engine.conn.row_ptr[pre + 1] as usize;
                let mut fb = 0.0f32;
                for edge in start..end {
                    let post = self.engine.conn.col[edge] as usize;
                    let j = post - next_hidden_base;
                    fb += self.engine.edge_w[edge] * layer_delta[l + 1][j];
                }
                let deriv = self
                    .surrogate
                    .derivative(trace.v_pre[l][i], trace.theta_before[l][i]);
                let delta = (fb * deriv).clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP);
                layer_delta[l][i] = delta;
                signal.set(self.hidden(l, i), delta);
            }
        }

        let _ = LOCAL_WEIGHT_BOUND;
        signal
    }
}

type ActivePres = (Vec<(CellId, bool)>, Vec<(CellId, bool)>);

#[derive(Clone, Copy)]
enum EdgeInitKind {
    Layer0Weight,
    Layer0Bias,
    HiddenWeight,
    HiddenBias,
    ReadoutWeight,
    ReadoutBias,
}

#[derive(Clone, Debug)]
struct ForwardTrace {
    start: usize,
    operations: Vec<usize>,
    target: usize,
    prediction: usize,
    logits: Vec<f32>,
    spikes: Vec<Vec<bool>>,
    v_pre: Vec<Vec<f32>>,
    theta_before: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ForwardSignature {
    prediction: usize,
    spikes: Vec<Vec<bool>>,
    logit_bits: Vec<u32>,
}

impl From<&ForwardTrace> for ForwardSignature {
    fn from(trace: &ForwardTrace) -> Self {
        Self {
            prediction: trace.prediction,
            spikes: trace.spikes.clone(),
            logit_bits: trace.logits.iter().map(|v| v.to_bits()).collect(),
        }
    }
}

struct ArmOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    finite_thresholds_only: bool,
    layer_train_sparsity: Vec<f32>,
    readout_audit_clean: bool,
}

fn run_arm(
    config: &C3BinarySpikeConfig,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    arm: C3BinarySpikeArm,
) -> ArmOutcome {
    let mut graph = BinarySpikeCompositionalGraph::new(config, seed, depth);
    let mut finite_thresholds_only = graph.all_thresholds_finite();

    let total_train = split.train.len().max(1) as f32;
    for (step, example) in split.train.iter().enumerate() {
        let progress = step as f32 / total_train;
        let eta_step = graph.eta * (1.0 - 0.5 * progress);
        let trace = graph.forward(example, true);
        graph.learn_and_finish(&trace, arm, true, eta_step);
        finite_thresholds_only &= graph.all_thresholds_finite();
    }

    let layer_train_sparsity: Vec<f32> = graph
        .layer_activity
        .iter()
        .map(ActivityLog::mean_activity_sparsity)
        .collect();

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    let mut pred_class0 = Vec::with_capacity(split.test.len());
    let mut truth_class0 = Vec::with_capacity(split.test.len());
    let mut probe = StimulusProbe::new();

    for example in &split.test {
        let trace = graph.forward(example, false);
        probe.observe_f32(&trace.logits);
        correct += usize::from(trace.prediction == example.target);
        pred_class0.push(trace.prediction == 0);
        truth_class0.push(example.target == 0);
        graph.learn_and_finish(&trace, arm, false, 0.0);
        finite_thresholds_only &= graph.all_thresholds_finite();
    }
    let after_test = fingerprint_weights(&graph.engine.edge_w);

    let audit = ReadoutAudit::new(&pred_class0, &truth_class0, Some(&probe));
    let readout_audit_clean = !audit.is_degenerate();

    ArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        finite_thresholds_only,
        layer_train_sparsity,
        readout_audit_clean,
    }
}

fn parity_probe(
    config: &C3BinarySpikeConfig,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3BinarySpikeParityEvidence {
    let mut topologies = Vec::new();
    let mut weights = Vec::new();
    let mut signatures = Vec::new();
    let mut finite_thresholds_only = true;

    for _arm in C3BinarySpikeArm::ALL {
        let mut graph = BinarySpikeCompositionalGraph::new(config, seed, depth);
        topologies.push(graph.topology_fingerprint);
        weights.push(graph.initial_weight_fingerprint);
        let trace = graph.forward(&split.train[0], false);
        finite_thresholds_only &= graph.all_thresholds_finite();
        signatures.push(ForwardSignature::from(&trace));
    }

    let mut alternate_target = split.train[0].clone();
    alternate_target.target = (alternate_target.target + 1) % config.n_states;
    let mut orig = BinarySpikeCompositionalGraph::new(config, seed, depth);
    let orig_sig = ForwardSignature::from(&orig.forward(&split.train[0], false));
    let mut alt = BinarySpikeCompositionalGraph::new(config, seed, depth);
    let alt_sig = ForwardSignature::from(&alt.forward(&alternate_target, false));

    C3BinarySpikeParityEvidence {
        topology_equal: all_equal(topologies),
        initialization_equal: all_equal(weights),
        frozen_examples_equal: split.fingerprint == fingerprint_examples(&split.train, &split.test),
        initial_predictions_equal: all_equal(signatures.iter().map(|s| s.prediction)),
        initial_spikes_equal: all_equal(signatures.iter().map(|s| s.spikes.clone())),
        target_independent_forward: orig_sig == alt_sig,
        test_updates_absent: true,
        finite_thresholds_only,
    }
}

fn and_parity(
    a: C3BinarySpikeParityEvidence,
    b: C3BinarySpikeParityEvidence,
) -> C3BinarySpikeParityEvidence {
    C3BinarySpikeParityEvidence {
        topology_equal: a.topology_equal && b.topology_equal,
        initialization_equal: a.initialization_equal && b.initialization_equal,
        frozen_examples_equal: a.frozen_examples_equal && b.frozen_examples_equal,
        initial_predictions_equal: a.initial_predictions_equal && b.initial_predictions_equal,
        initial_spikes_equal: a.initial_spikes_equal && b.initial_spikes_equal,
        target_independent_forward: a.target_independent_forward && b.target_independent_forward,
        test_updates_absent: a.test_updates_absent && b.test_updates_absent,
        finite_thresholds_only: a.finite_thresholds_only && b.finite_thresholds_only,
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
    fn binary_spike_runner_uses_finite_adaptive_thresholds_and_activity_log() {
        let mut config = C3BinarySpikeConfig::quick();
        config.kill_gate_override = true;
        config.n_seeds = 1;
        config.min_depth = 2;
        config.max_depth = 2;
        config.n_train = 64;
        config.n_test = 64;

        let mut runner = C3BinarySpikeRunner::new();
        let report = runner.run(&config);
        assert_eq!(report.verdict, C3BinarySpikeVerdict::Pilot);
        assert!(report.parity.all_pass());
        assert!(report.parity.finite_thresholds_only);

        let local = report
            .depth_result(C3BinarySpikeArm::OpCondKolenPollack, 2)
            .expect("depth 2 result");
        assert_eq!(local.per_layer_train_sparsity.len(), 2);
        assert!(
            local.min_layer_train_sparsity >= 0.05 && local.max_layer_train_sparsity <= 0.60,
            "layer sparsity out of healthy bounds: min={} max={}",
            local.min_layer_train_sparsity,
            local.max_layer_train_sparsity
        );
    }

    #[test]
    fn adaptive_threshold_rises_after_native_spike_and_relaxes_toward_rest() {
        let config = C3BinarySpikeConfig::quick();
        let mut graph = BinarySpikeCompositionalGraph::new(&config, 42, 2);
        let split = FrozenDepthSplit::new(&config, 42, 2);

        let trace = graph.forward(&split.train[0], true);
        let spiked_j = trace.spikes[0]
            .iter()
            .position(|&s| s)
            .expect("layer 0 should emit at least one native spike");
        let cell_id = graph.hidden(0, spiked_j);
        let theta_after_spike = graph.engine.cell(cell_id).theta;
        assert!(
            theta_after_spike > THETA_REST && theta_after_spike.is_finite(),
            "adaptive threshold should rise above THETA_REST after firing: {theta_after_spike}"
        );

        let later = graph.engine.time() + 40;
        graph.engine.cell_mut(cell_id).advance_to(later);
        let theta_relaxed = graph.engine.cell(cell_id).theta;
        assert!(
            theta_relaxed < theta_after_spike && theta_relaxed >= THETA_REST,
            "adaptive threshold should relax toward THETA_REST: {theta_relaxed} vs {theta_after_spike}"
        );
    }

    #[test]
    fn binary_spike_runner_is_bit_deterministic() {
        let mut config = C3BinarySpikeConfig::quick();
        config.kill_gate_override = true;
        config.n_seeds = 1;
        config.min_depth = 3;
        config.max_depth = 3;
        config.n_train = 64;
        config.n_test = 64;

        let mut r1 = C3BinarySpikeRunner::new();
        let mut r2 = C3BinarySpikeRunner::new();
        assert_eq!(r1.run(&config), r2.run(&config));
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn binary_spike_runner_refuses_without_override() {
        let config = C3BinarySpikeConfig::quick();
        let mut runner = C3BinarySpikeRunner::new();
        let _ = runner.run(&config);
    }
}
