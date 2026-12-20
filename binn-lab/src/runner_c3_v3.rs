//! Production-faithful C3 v3 credit-depth harness with 25% k-WTA sparsity
//! floor, Straight-Through Estimator (STE), counterfactual `CandidateSpike`
//! eligibility, and operation-conditioned Kolen-Pollack local feedback.
//!
//! Every transition layer is an event-driven [`Area`] constructed via
//! [`Area::new_compositional`] enforcing `effective_k() * 4 >= len()` (e.g.
//! `k=8` of `N=32` cells). Forward spikes use deterministic hard k-WTA
//! (`k_wta_straight_through`), near-miss losers receive counterfactual
//! eligibility via [`CandidateSpike`], and `ThreeFactor` applies strictly
//! local updates driven by [`OperationConditionedKolenPollackFeedback`].

use std::collections::BTreeMap;

use rayon::prelude::*;

use binn_areas::{k_wta_straight_through, Area};
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_learn::{
    CandidateSpike, OperationConditionedKolenPollackFeedback, PostSynapticCredit, ThreeFactor,
    KP_SYNAPSE_CLAMP,
};

use crate::c3_v3_config::{C3V3Arm, C3V3Config, C3_V3_PROTOCOL_VERSION};
use crate::guards::{gap_closed_clamped, ReadoutAudit, StimulusProbe, Z_95};
use crate::runner::{clear_eligibility, mean_var};

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3DepthResult {
    pub arm: C3V3Arm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    /// 95% lower confidence bound across seeds (`mean - Z_95 * se`).
    pub lcb95_accuracy: f32,
    pub seed_accuracies: Vec<f32>,
    /// Mean GC7 `activity_sparsity` across compositional areas and seeds.
    pub mean_activity_sparsity: f32,
    /// Minimum GC7 `activity_sparsity` observed on any compositional area cycle.
    pub min_activity_sparsity: f32,
    /// True iff all forward and feedback weights remained finite.
    pub all_weights_finite: bool,
    /// True iff every seed passed the anti-degeneracy [`ReadoutAudit`].
    pub readout_audit_clean: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ArmResult {
    pub arm: C3V3Arm,
    pub config_hash: String,
    pub d_star: Option<usize>,
    /// Gap closed at `max_depth` relative to `MatchedGradient` (and chance
    /// `1 / n_states`). `None` for the reference arm itself.
    pub gap_closed_at_max_depth: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V3Verdict {
    Pilot,
    Measured,
}

impl C3V3Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Measured => "MEASURED",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3ParityEvidence {
    pub topology_equal: bool,
    pub initialization_equal: bool,
    pub frozen_examples_equal: bool,
    pub initial_predictions_equal: bool,
    pub initial_winners_equal: bool,
    pub initial_charges_equal: bool,
    pub target_independent_forward: bool,
    pub test_updates_absent: bool,
    pub sparsity_floor_met: bool,
    pub all_weights_finite: bool,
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
            && self.test_updates_absent
            && self.sparsity_floor_met
            && self.all_weights_finite
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3Report {
    pub protocol_version: u64,
    pub verdict: C3V3Verdict,
    pub depth_results: Vec<C3V3DepthResult>,
    pub arm_results: Vec<C3V3ArmResult>,
    pub parity: C3V3ParityEvidence,
}

impl C3V3Report {
    pub fn arm_result(&self, arm: C3V3Arm) -> &C3V3ArmResult {
        self.arm_results
            .iter()
            .find(|result| result.arm == arm)
            .expect("C3 v3 arm result missing")
    }

    pub fn depth_result(&self, arm: C3V3Arm, depth: usize) -> &C3V3DepthResult {
        self.depth_results
            .iter()
            .find(|result| result.arm == arm && result.depth == depth)
            .expect("C3 v3 depth result missing")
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
        assert_eq!(
            config.n_operations, 2,
            "credit-depth task oracle currently has two operations"
        );
        config
            .validate_sparsity_floor()
            .expect("C3V3Config violates compositional 25% k-WTA sparsity floor");

        let mut depth_results = Vec::new();
        let mut parity = C3V3ParityEvidence {
            topology_equal: true,
            initialization_equal: true,
            frozen_examples_equal: true,
            initial_predictions_equal: true,
            initial_winners_equal: true,
            initial_charges_equal: true,
            target_independent_forward: true,
            test_updates_absent: true,
            sparsity_floor_met: true,
            all_weights_finite: true,
        };

        let seeds = config.seeds();
        for depth in config.min_depth..=config.max_depth {
            let mut per_arm: BTreeMap<&'static str, Vec<ArmOutcome>> = C3V3Arm::ALL
                .into_iter()
                .map(|arm| (arm.as_str(), Vec::with_capacity(config.n_seeds)))
                .collect();

            let seed_results: Vec<(C3V3ParityEvidence, Vec<(C3V3Arm, ArmOutcome)>)> = seeds
                .par_iter()
                .map(|&seed| {
                    let frozen = FrozenDepthSplit::new(config, seed, depth);
                    let probe = parity_probe(config, seed, depth, &frozen);
                    let outcomes: Vec<(C3V3Arm, ArmOutcome)> = C3V3Arm::ALL
                        .into_iter()
                        .map(|arm| (arm, run_arm(config, seed, depth, &frozen, arm)))
                        .collect();
                    (probe, outcomes)
                })
                .collect();

            for (probe, outcomes) in seed_results {
                parity = and_parity(parity, probe);
                for (arm, outcome) in outcomes {
                    parity.test_updates_absent &= outcome.test_weights_unchanged;
                    parity.sparsity_floor_met &= outcome.min_activity_sparsity >= 0.25;
                    parity.all_weights_finite &= outcome.all_weights_finite;
                    per_arm
                        .get_mut(arm.as_str())
                        .expect("arm accumulator")
                        .push(outcome);
                }
            }

            for arm in C3V3Arm::ALL {
                let outcomes = per_arm.remove(arm.as_str()).expect("arm outcomes");
                let accuracies: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
                let (mean_accuracy, variance_accuracy) = mean_var(&accuracies);
                let se = if accuracies.len() > 1 {
                    (variance_accuracy / accuracies.len() as f32).sqrt()
                } else {
                    0.0
                };
                let lcb95_accuracy = (mean_accuracy - Z_95 * se).clamp(0.0, 1.0);
                let mean_activity_sparsity = outcomes
                    .iter()
                    .map(|o| o.mean_activity_sparsity)
                    .sum::<f32>()
                    / outcomes.len().max(1) as f32;
                let min_activity_sparsity = outcomes
                    .iter()
                    .map(|o| o.min_activity_sparsity)
                    .fold(f32::INFINITY, f32::min);
                let all_weights_finite = outcomes.iter().all(|o| o.all_weights_finite);
                let readout_audit_clean = outcomes.iter().all(|o| o.readout_audit_clean);

                depth_results.push(C3V3DepthResult {
                    arm,
                    depth,
                    mean_accuracy,
                    variance_accuracy,
                    lcb95_accuracy,
                    seed_accuracies: accuracies,
                    mean_activity_sparsity,
                    min_activity_sparsity,
                    all_weights_finite,
                    readout_audit_clean,
                });
            }
        }

        assert!(
            parity.all_pass(),
            "C3 v3 forward-parity and sparsity contract failed: {parity:?}"
        );

        let chance = 1.0 / config.n_states.max(1) as f32;
        let ref_max_acc = depth_results
            .iter()
            .find(|r| r.arm == C3V3Arm::MatchedGradient && r.depth == config.max_depth)
            .map(|r| r.mean_accuracy)
            .unwrap_or(chance);

        let arm_results = C3V3Arm::ALL
            .into_iter()
            .map(|arm| {
                let d_star = depth_results
                    .iter()
                    .filter(|result| {
                        result.arm == arm && result.mean_accuracy >= config.accuracy_floor
                    })
                    .map(|result| result.depth)
                    .max();
                let gap_closed_at_max_depth = if arm == C3V3Arm::MatchedGradient {
                    None
                } else {
                    let arm_max_acc = depth_results
                        .iter()
                        .find(|r| r.arm == arm && r.depth == config.max_depth)
                        .map(|r| r.mean_accuracy)
                        .unwrap_or(chance);
                    gap_closed_clamped(arm_max_acc, chance, ref_max_acc, 0.05)
                };
                C3V3ArmResult {
                    arm,
                    config_hash: config.hash_string_for_arm(arm),
                    d_star,
                    gap_closed_at_max_depth,
                }
            })
            .collect();

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V3Verdict::Pilot
        } else {
            C3V3Verdict::Measured
        };

        C3V3Report {
            protocol_version: C3_V3_PROTOCOL_VERSION,
            verdict,
            depth_results,
            arm_results,
            parity,
        }
    }

    pub fn render_markdown(report: &C3V3Report, config: &C3V3Config) -> String {
        let mut md = String::new();
        md.push_str("# C3 v3 — 25% k-WTA sparsity floor + STE + Kolen-Pollack local credit\n\n");
        md.push_str(&format!(
            "- protocol version: {}\n- verdict: **{}**\n- seeds: {}\n\
             - depth: {}..={}\n- compositional area: N={}, k={} (active fraction {:.2}%)\n\
             - train/test per depth×seed: {}/{}\n\
             - D* accuracy floor: {:.3}\n- parity & sparsity contract: **{}**\n\n",
            report.protocol_version,
            report.verdict.as_str(),
            config.n_seeds,
            config.min_depth,
            config.max_depth,
            config.cells_per_layer,
            config.k_wta,
            (config.k_wta as f32 / config.cells_per_layer as f32) * 100.0,
            config.n_train,
            config.n_test,
            config.accuracy_floor,
            if report.parity.all_pass() {
                "PASS"
            } else {
                "FAIL"
            }
        ));

        md.push_str("## Arm hashes, D*, and gap closed\n\n");
        md.push_str("| arm | hash | D* | gap closed @ max depth |\n|---|---|---:|---:|\n");
        for result in &report.arm_results {
            let gap_str = result
                .gap_closed_at_max_depth
                .map(|g| format!("{:.1}%", g * 100.0))
                .unwrap_or_else(|| "ref".into());
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {} |\n",
                result.arm.as_str(),
                result.config_hash,
                opt_depth(result.d_star),
                gap_str
            ));
        }

        md.push_str("\n## Accuracy and GC7 activity sparsity by depth\n\n");
        md.push_str(
            "| depth | arm | mean | std | 95% LCB | mean sparsity | min sparsity | finite |\n\
             |---:|---|---:|---:|---:|---:|---:|---|\n",
        );
        for result in &report.depth_results {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} |\n",
                result.depth,
                result.arm.as_str(),
                result.mean_accuracy,
                result.variance_accuracy.sqrt(),
                result.lcb95_accuracy,
                result.mean_activity_sparsity,
                result.min_activity_sparsity,
                result.all_weights_finite,
            ));
        }

        md.push_str(
            "\n## Forward, sparsity, and leakage contract\n\n\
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
            (
                "GC7 activity_sparsity >= 0.25",
                report.parity.sparsity_floor_met,
            ),
            ("all weights finite", report.parity.all_weights_finite),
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

struct C3V3Graph {
    engine: Engine,
    learner: ThreeFactor,
    kp_feedback: OperationConditionedKolenPollackFeedback,
    areas: Vec<Area>,
    depth: usize,
    n_cells: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    readout_offset: CellId,
    ste_temperature: f32,
    candidate_scale: f32,
    t_cursor: Tick,
    topology_fingerprint: u64,
    initial_weight_fingerprint: u64,
}

impl C3V3Graph {
    fn new(config: &C3V3Config, seed: u64, depth: usize) -> Self {
        let n_cells = config.cells_per_layer;
        let n_sources_per_layer = n_cells * config.n_operations;
        let layer_stride = n_sources_per_layer + n_cells;
        let readout_offset = (depth * layer_stride) as CellId;
        let total_cells = depth * layer_stride + config.n_states;

        let mut areas = Vec::with_capacity(depth);
        let mut layer_cell_offsets = Vec::with_capacity(depth);
        for layer in 0..depth {
            let area_start = (layer * layer_stride + n_sources_per_layer) as CellId;
            let area_end = area_start + n_cells as CellId;
            let area = Area::new_compositional(area_start..area_end, config.k_wta);
            areas.push(area);
            layer_cell_offsets.push(area_start);
        }

        let mut rows = vec![Vec::<u32>::new(); total_cells];
        for layer in 0..depth {
            let area_start = layer * layer_stride + n_sources_per_layer;
            for pre in 0..n_cells {
                for op in 0..config.n_operations {
                    let source = layer * layer_stride + pre * config.n_operations + op;
                    for post in 0..n_cells {
                        rows[source].push((area_start + post) as CellId);
                    }
                }
            }
        }
        // Final compositional layer -> readout layer (n_states cells).
        let final_area_start = (depth - 1) * layer_stride + n_sources_per_layer;
        for pre in 0..n_cells {
            for out_c in 0..config.n_states {
                rows[final_area_start + pre].push(readout_offset + out_c as CellId);
            }
        }

        let conn = Csr::from_adjacency(&rows);
        let topology_fingerprint = fingerprint_topology(&conn);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0xC3F3_600D));
        let mut weights = Vec::with_capacity(conn.nnz());
        for row in 0..total_cells {
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            let is_hidden_src =
                row < depth * layer_stride && (row % layer_stride) < n_sources_per_layer;
            let pre_local = if is_hidden_src {
                (row % layer_stride) / config.n_operations
            } else {
                0
            };
            let layer_area_start = if is_hidden_src {
                (row / layer_stride) * layer_stride + n_sources_per_layer
            } else {
                0
            };
            for &col in &conn.col[start..end] {
                let mut w = (rng.next_f32() * 2.0 - 1.0) * config.init_w_scale;
                if is_hidden_src && (col as usize) == layer_area_start + pre_local {
                    w += 0.35;
                }
                weights.push(w);
            }
        }
        let initial_weight_fingerprint = fingerprint_weights(&weights);

        let mut engine = Engine::with_cells(total_cells);
        engine.set_connectivity(conn, weights);

        let kp_feedback = OperationConditionedKolenPollackFeedback::new(
            depth,
            n_cells,
            config.n_operations,
            config.n_states,
            config.kp_lr,
            config.kp_decay,
            layer_cell_offsets,
            readout_offset,
            total_cells,
            seed ^ (depth as u64).wrapping_mul(0x9E37_79B9),
        );

        Self {
            engine,
            learner: ThreeFactor::new(config.eta, config.lambda, config.tau_e),
            kp_feedback,
            areas,
            depth,
            n_cells,
            n_states: config.n_states,
            n_operations: config.n_operations,
            layer_stride,
            readout_offset,
            ste_temperature: config.ste_temperature,
            candidate_scale: config.candidate_scale,
            t_cursor: 0,
            topology_fingerprint,
            initial_weight_fingerprint,
        }
    }

    #[inline]
    fn source(&self, layer: usize, pre: usize, op: usize) -> CellId {
        (layer * self.layer_stride + pre * self.n_operations + op) as CellId
    }

    #[inline]
    fn area_cell(&self, layer: usize, local_idx: usize) -> CellId {
        self.areas[layer].cells.start + local_idx as CellId
    }

    #[inline]
    fn readout_cell(&self, state: usize) -> CellId {
        self.readout_offset + state as CellId
    }

    /// Encode discrete start state into `k` deterministic active cell indices.
    fn encode_start_indices(&self, start: usize) -> Vec<usize> {
        let k = self.areas[0].effective_k();
        let block = (self.n_cells / self.n_states).max(1);
        let base = (start * block) % self.n_cells;
        (0..k)
            .map(|offset| (base + offset) % self.n_cells)
            .collect()
    }

    fn forward(&mut self, example: &CreditDepthExample) -> DepthTrace {
        let saved: Vec<Cell> = self.engine.cells().to_vec();
        let mut active_indices = self.encode_start_indices(example.start);
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;

        // Mute readout thresholds throughout the forward rollout.
        for out_c in 0..self.n_states {
            self.engine.cell_mut(self.readout_cell(out_c)).theta = f32::INFINITY;
        }

        let mut last_winner_at = at;
        for (layer, &operation) in example.operations.iter().enumerate() {
            let area_start = self.areas[layer].cells.start;
            let eff_k = self.areas[layer].effective_k();

            for local in 0..self.n_cells {
                let cell = self.area_cell(layer, local);
                self.engine.cell_mut(cell).theta = f32::INFINITY;
            }

            for &pre_idx in &active_indices {
                let src = self.source(layer, pre_idx, operation);
                self.engine.force_spike(src, at);
            }

            let score_at = at + self.engine.max_synaptic_delay().max(1);
            let _ = self.engine.step_until(score_at);

            let scores: Vec<(CellId, f32)> = (0..self.n_cells)
                .map(|local| {
                    let cell = self.area_cell(layer, local);
                    self.engine.cell_mut(cell).advance_to(score_at);
                    (cell, self.engine.cell(cell).v)
                })
                .collect();

            let (winners, soft_weights) =
                k_wta_straight_through(&scores, eff_k, self.ste_temperature);

            // GC7 activity-sparsity logging on the compositional Area.
            self.areas[layer].log_activity(winners.len());

            for local in 0..self.n_cells {
                let cell = self.area_cell(layer, local);
                self.engine.cell_mut(cell).v = 0.0;
            }

            let winner_at = score_at + 1;
            for &winner in &winners {
                self.engine.force_spike(winner, winner_at);
            }
            let _ = self.engine.step_until(winner_at + 1);
            last_winner_at = winner_at;

            let mut activity = vec![0.0f32; self.n_cells];
            let mut next_active = Vec::with_capacity(winners.len());
            for &w in &winners {
                let local = (w - area_start) as usize;
                activity[local] = 1.0;
                next_active.push(local);
            }
            // Straight-Through Estimator gate: identity (1.0) on hard k-WTA
            // winners and soft STE weight * candidate_scale on near-miss losers,
            // matching the exact eligibility scale deposited in ThreeFactor.
            let ste_dense: Vec<f32> = soft_weights
                .iter()
                .map(|&(cell, w)| {
                    if winners.binary_search(&cell).is_ok() {
                        1.0
                    } else {
                        w * self.candidate_scale
                    }
                })
                .collect();

            layers.push(LayerTrace {
                operation,
                winner_at,
                scores: scores.iter().map(|&(_, s)| s).collect(),
                winners,
                soft_weights,
                ste_dense,
                activity,
            });
            active_indices = next_active;
            at = winner_at + 3;
        }

        // Readout membrane potentials integrated from final compositional layer winners.
        let readout_at = last_winner_at + self.engine.max_synaptic_delay().max(1);
        let _ = self.engine.step_until(readout_at);
        let readout_scores: Vec<f32> = (0..self.n_states)
            .map(|c| {
                let cell = self.readout_cell(c);
                self.engine.cell_mut(cell).advance_to(readout_at);
                self.engine.cell(cell).v
            })
            .collect();

        let prediction = readout_scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        DepthTrace {
            target: example.target,
            prediction,
            readout_at,
            readout_scores,
            layers,
            saved_cells: saved,
        }
    }

    fn learn_and_finish(&mut self, trace: DepthTrace, arm: C3V3Arm, train: bool) -> u64 {
        let mut applications = 0u64;
        if train {
            let probs = softmax(&trace.readout_scores);
            let terminal_error: Vec<f32> = probs
                .into_iter()
                .enumerate()
                .map(|(c, p)| f32::from(c == trace.target) - p)
                .collect();

            // Queue near-miss losers via CandidateSpike weighted by soft STE weights.
            let mut candidates = Vec::new();
            for layer in &trace.layers {
                for &(cell, soft_w) in &layer.soft_weights {
                    if layer.winners.binary_search(&cell).is_err() {
                        let scale = soft_w * self.candidate_scale;
                        if scale.is_finite() && scale > 0.0 {
                            candidates.push(CandidateSpike {
                                cell,
                                t: layer.winner_at,
                                scale,
                            });
                        }
                    }
                }
            }
            // Deposit counterfactual eligibility onto readout synapses without
            // emitting extra forward spikes.
            for out_c in 0..self.n_states {
                candidates.push(CandidateSpike {
                    cell: self.readout_cell(out_c),
                    t: trace.readout_at + 1,
                    scale: 1.0,
                });
            }
            let _ = self.learner.queue_candidate_spikes(candidates);

            let operations: Vec<usize> = trace.layers.iter().map(|l| l.operation).collect();
            let ste_slices: Vec<&[f32]> = trace
                .layers
                .iter()
                .map(|l| l.ste_dense.as_slice())
                .collect();
            let act_slices: Vec<&[f32]> =
                trace.layers.iter().map(|l| l.activity.as_slice()).collect();

            match arm {
                C3V3Arm::LocalKpSte => {
                    self.kp_feedback
                        .compute_credit(&operations, &ste_slices, &terminal_error);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &self.kp_feedback);
                    self.kp_feedback.update_feedback(
                        &operations,
                        &act_slices,
                        &ste_slices,
                        &terminal_error,
                    );
                }
                C3V3Arm::MatchedGradient => {
                    let credit = self.matched_gradient_credit(&trace, &terminal_error);
                    applications = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &credit);
                }
            }

            clear_eligibility(&mut self.engine);
            self.learner.reset_pairing_state();
        } else {
            self.learner.observe_spikes(&mut self.engine);
            clear_eligibility(&mut self.engine);
            self.learner.reset_pairing_state();
        }

        self.reset_dynamic_state(&trace.saved_cells);
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
        applications
    }

    /// Matched-forward reference credit using the exact transpose of current
    /// CSR forward weights on the identical forward rollout.
    fn matched_gradient_credit(
        &self,
        trace: &DepthTrace,
        terminal_error: &[f32],
    ) -> PostSynapticCredit {
        let mut layer_deltas = vec![vec![0.0f32; self.n_cells]; self.depth];
        let mut credit = PostSynapticCredit::zeros(self.engine.num_cells());

        for (c, &err) in terminal_error.iter().enumerate() {
            credit.set(
                self.readout_cell(c),
                err.clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP),
            );
        }

        let top = self.depth - 1;
        for (i, slot) in layer_deltas[top].iter_mut().enumerate() {
            let pre_cell = self.area_cell(top, i);
            let mut acc = 0.0f32;
            for (c, &err) in terminal_error.iter().enumerate() {
                if let Some(edge) =
                    edge_index_local(&self.engine.conn, pre_cell, self.readout_cell(c))
                {
                    acc += self.engine.edge_w[edge] * err;
                }
            }
            let delta = acc.clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
            *slot = delta;
            credit.set(pre_cell, delta);
        }

        for layer in (0..top).rev() {
            let next_op = trace.layers[layer + 1].operation;
            let next_ste = &trace.layers[layer + 1].ste_dense;
            for i in 0..self.n_cells {
                let src = self.source(layer + 1, i, next_op);
                let mut acc = 0.0f32;
                for (j, &ste_j) in next_ste.iter().enumerate() {
                    if let Some(edge) =
                        edge_index_local(&self.engine.conn, src, self.area_cell(layer + 1, j))
                    {
                        let post_mod = (layer_deltas[layer + 1][j] * ste_j)
                            .clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                        acc += self.engine.edge_w[edge] * post_mod;
                    }
                }
                let delta = acc.clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                layer_deltas[layer][i] = delta;
                credit.set(self.area_cell(layer, i), delta);
            }
        }

        credit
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

    fn activity_sparsity_stats(&self) -> (f32, f32) {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        let mut min_sp = f32::INFINITY;
        for area in &self.areas {
            for sample in area.activity.samples() {
                sum += sample.activity_sparsity;
                count += 1;
                min_sp = min_sp.min(sample.activity_sparsity);
            }
        }
        let mean_sp = if count == 0 { 0.0 } else { sum / count as f32 };
        (mean_sp, min_sp)
    }

    fn all_weights_finite(&self) -> bool {
        self.engine.edge_w.iter().all(|w| w.is_finite()) && self.kp_feedback.all_finite()
    }
}

#[derive(Clone, Debug)]
struct LayerTrace {
    operation: usize,
    winner_at: Tick,
    scores: Vec<f32>,
    winners: Vec<CellId>,
    soft_weights: Vec<(CellId, f32)>,
    ste_dense: Vec<f32>,
    activity: Vec<f32>,
}

#[derive(Clone, Debug)]
struct DepthTrace {
    target: usize,
    prediction: usize,
    readout_at: Tick,
    readout_scores: Vec<f32>,
    layers: Vec<LayerTrace>,
    saved_cells: Vec<Cell>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DepthSignature {
    prediction: usize,
    winners: Vec<Vec<CellId>>,
    charge_bits: Vec<Vec<u32>>,
}

impl From<&DepthTrace> for DepthSignature {
    fn from(trace: &DepthTrace) -> Self {
        Self {
            prediction: trace.prediction,
            winners: trace.layers.iter().map(|l| l.winners.clone()).collect(),
            charge_bits: trace
                .layers
                .iter()
                .map(|l| l.scores.iter().map(|s| s.to_bits()).collect())
                .collect(),
        }
    }
}

struct ArmOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    mean_activity_sparsity: f32,
    min_activity_sparsity: f32,
    all_weights_finite: bool,
    readout_audit_clean: bool,
}

fn run_arm(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
    arm: C3V3Arm,
) -> ArmOutcome {
    let mut graph = C3V3Graph::new(config, seed, depth);
    let n_train_f = split.train.len().max(1) as f32;
    for (step, example) in split.train.iter().enumerate() {
        let progress = step as f32 / n_train_f;
        let lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        graph.learner.eta = config.eta * lr_mult;
        graph.kp_feedback.lr_b = config.kp_lr * lr_mult;
        let trace = graph.forward(example);
        let _ = graph.learn_and_finish(trace, arm, true);
    }

    let before_test = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    let mut pred_parity = Vec::with_capacity(split.test.len());
    let mut truth_parity = Vec::with_capacity(split.test.len());
    let mut probe = StimulusProbe::new();

    for example in &split.test {
        let trace = graph.forward(example);
        probe.observe_f32(&trace.readout_scores);
        correct += usize::from(trace.prediction == example.target);
        pred_parity.push(trace.prediction.is_multiple_of(2));
        truth_parity.push(example.target.is_multiple_of(2));
        let _ = graph.learn_and_finish(trace, arm, false);
    }

    let after_test = fingerprint_weights(&graph.engine.edge_w);
    let audit = ReadoutAudit::new(&pred_parity, &truth_parity, Some(&probe));
    let (mean_activity_sparsity, min_activity_sparsity) = graph.activity_sparsity_stats();

    ArmOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before_test == after_test,
        mean_activity_sparsity,
        min_activity_sparsity,
        all_weights_finite: graph.all_weights_finite(),
        readout_audit_clean: !audit.is_degenerate(),
    }
}

fn parity_probe(
    config: &C3V3Config,
    seed: u64,
    depth: usize,
    split: &FrozenDepthSplit,
) -> C3V3ParityEvidence {
    let mut topologies = Vec::new();
    let mut weights = Vec::new();
    let mut signatures = Vec::new();
    let mut sparsity_ok = true;
    let mut finite_ok = true;

    for _arm in C3V3Arm::ALL {
        let mut graph = C3V3Graph::new(config, seed, depth);
        topologies.push(graph.topology_fingerprint);
        weights.push(graph.initial_weight_fingerprint);
        let trace = graph.forward(&split.train[0]);
        let (_, min_sp) = graph.activity_sparsity_stats();
        sparsity_ok &= min_sp >= 0.25;
        finite_ok &= graph.all_weights_finite();
        signatures.push(DepthSignature::from(&trace));
    }

    let mut alternate_target = split.train[0].clone();
    alternate_target.target = (alternate_target.target + 1) % config.n_states;
    let mut original_graph = C3V3Graph::new(config, seed, depth);
    let original_signature = DepthSignature::from(&original_graph.forward(&split.train[0]));
    let mut alternate_graph = C3V3Graph::new(config, seed, depth);
    let alternate_signature = DepthSignature::from(&alternate_graph.forward(&alternate_target));

    C3V3ParityEvidence {
        topology_equal: all_equal(topologies),
        initialization_equal: all_equal(weights),
        frozen_examples_equal: split.fingerprint == fingerprint_examples(&split.train, &split.test),
        initial_predictions_equal: all_equal(signatures.iter().map(|s| s.prediction)),
        initial_winners_equal: all_equal(signatures.iter().map(|s| s.winners.clone())),
        initial_charges_equal: all_equal(signatures.iter().map(|s| s.charge_bits.clone())),
        target_independent_forward: original_signature == alternate_signature,
        test_updates_absent: true,
        sparsity_floor_met: sparsity_ok,
        all_weights_finite: finite_ok,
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
        test_updates_absent: a.test_updates_absent && b.test_updates_absent,
        sparsity_floor_met: a.sparsity_floor_met && b.sparsity_floor_met,
        all_weights_finite: a.all_weights_finite && b.all_weights_finite,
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
    fn quick_c3_v3_passes_parity_sparsity_and_determinism() {
        let mut config = C3V3Config::quick();
        config.kill_gate_override = true;
        config.n_seeds = 1;
        config.max_depth = 2;
        config.n_train = 64;
        config.n_test = 60;

        let mut runner_a = C3V3Runner::new();
        let report_a = runner_a.run(&config);
        let mut runner_b = C3V3Runner::new();
        let report_b = runner_b.run(&config);

        assert_eq!(report_a, report_b, "C3 v3 must be deterministic");
        assert_eq!(report_a.verdict, C3V3Verdict::Pilot);
        assert!(report_a.parity.all_pass());
        for row in &report_a.depth_results {
            assert!(row.min_activity_sparsity >= 0.25);
            assert!(row.mean_activity_sparsity >= 0.25);
            assert!(row.all_weights_finite);
        }
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn c3_v3_refuses_without_override() {
        let config = C3V3Config::quick();
        let mut runner = C3V3Runner::new();
        let _ = runner.run(&config);
    }

    #[test]
    #[should_panic(expected = "compositional 25% k-WTA sparsity floor")]
    fn c3_v3_refuses_sub_25_percent_sparsity() {
        let mut config = C3V3Config::quick();
        config.kill_gate_override = true;
        config.k_wta = 1;
        let mut runner = C3V3Runner::new();
        let _ = runner.run(&config);
    }
}
