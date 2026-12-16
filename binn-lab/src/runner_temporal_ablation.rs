//! Preregistered temporal-order evaluation matrix for opt-in `ThreeFactor`
//! eligibility modes and credit-assignment ablations.
//!
//! Uses [`binn_data::TemporalOrderSplit`] (4-class shortcut-resistant temporal
//! order task) on the live spiking [`Engine`] + [`ThreeFactor`] substrate so
//! all six primitives (`DualEligibility`, `SurrogateEligibility`,
//! `PlateauGatedEligibility` + `Cell::branch_plateau`, `MarginScaledCredit` +
//! `CandidateSpike`, and `k_wta_straight_through` + `CandidateSpike`) are
//! evaluated against a matched single-timescale STDP baseline under identical
//! frozen splits, GC7 `activity_sparsity` logging, and [`ReadoutAudit`] checks.

use binn_areas::{boundary_below, k_wta, k_wta_straight_through, Area};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    TemporalDifficulty, TemporalOrderExample, TemporalOrderSplit, TEMPORAL_DIFFICULTIES,
    TEMPORAL_ORDER_CHANCE, TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_engine::{CellId, Engine, PLATEAU_THRESHOLD, THETA_REST};
use binn_learn::{
    margin_weight, CandidateSpike, CreditSignal, EligibilityMode, FixedRandomFeedback,
    MarginScaledCredit, PostSynapticCredit, ThreeFactor,
};

use crate::guards::{gap_closed_clamped, ReadoutAudit, Verdict};
use crate::runner::{clear_eligibility, mean_var, std_error};

pub const TEMPORAL_ABLATION_HASH_PREFIX: &str = "temp-abl-";
pub const TEMPORAL_ABLATION_PROTOCOL_VERSION: u64 = 1;

/// Preregistered arms in the temporal-order eligibility & credit ablation matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemporalAblationArm {
    /// Matched baseline: single-timescale STDP (`EligibilityMode::Standard`) + DFA.
    StandardStdp,
    /// `DualEligibility` (`tau_fast = 10`, `tau_slow = 80`, `alpha = 0.5`).
    DualEligibility,
    /// `SurrogateEligibility` (`beta = 2.0`, pre-reset somatic `(v, theta)` — live E4.2 arm).
    SurrogateEligibility,
    /// `PlateauGatedEligibility` gated by `Cell::branch_plateau` (`PLATEAU_THRESHOLD = 0.8`).
    PlateauGatedEligibility,
    /// `MarginScaledCredit` paired with `CandidateSpike` counterfactual loser eligibility.
    MarginScaledCredit,
    /// `k_wta_straight_through` hard winners + softmax-relaxed loser eligibility & credit.
    StraightThroughKwta,
}

impl TemporalAblationArm {
    pub const ALL: [Self; 6] = [
        Self::StandardStdp,
        Self::DualEligibility,
        Self::SurrogateEligibility,
        Self::PlateauGatedEligibility,
        Self::MarginScaledCredit,
        Self::StraightThroughKwta,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StandardStdp => "standard-stdp",
            Self::DualEligibility => "dual-eligibility",
            Self::SurrogateEligibility => "surrogate-eligibility-e4-2",
            Self::PlateauGatedEligibility => "plateau-gated-eligibility",
            Self::MarginScaledCredit => "margin-scaled-credit",
            Self::StraightThroughKwta => "straight-through-kwta",
        }
    }

    pub fn requires_loser_credit(self) -> bool {
        matches!(self, Self::MarginScaledCredit | Self::StraightThroughKwta)
    }
}

/// Configuration for the temporal-order eligibility & credit ablation matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalAblationConfig {
    pub master_seed: u64,
    pub n_seeds: usize,
    pub scientific_n_seeds: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub n_hidden: usize,
    pub k_wta: usize,
    pub difficulty_index: usize,
    pub init_w: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub accuracy_floor: f32,
    pub min_gap_closed: f32,
    pub quick: bool,
}

impl TemporalAblationConfig {
    /// 20-seed scientific schedule with preregistered kill-gates.
    pub fn scientific() -> Self {
        Self {
            master_seed: 0x7E0B_5C1E_0001,
            n_seeds: 20,
            scientific_n_seeds: 20,
            n_train: 64,
            n_test: 32,
            n_hidden: 64,
            k_wta: 4,
            difficulty_index: 0,
            init_w: 0.25,
            eta: 0.08,
            lambda: 0.001,
            tau_e: 40.0,
            accuracy_floor: 0.40,
            min_gap_closed: 0.25,
            quick: false,
        }
    }

    /// Fast deterministic pilot schedule for smoke tests and CI.
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0x7E0B_D107_0001;
        c.n_seeds = 3;
        c.n_train = 16;
        c.n_test = 16;
        c.n_hidden = 32;
        c.k_wta = 4;
        c.quick = true;
        c
    }

    pub fn difficulty(&self) -> TemporalDifficulty {
        TEMPORAL_DIFFICULTIES[self.difficulty_index.min(TEMPORAL_DIFFICULTIES.len() - 1)]
    }

    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|i| self.master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1))
            .collect()
    }

    pub fn hash_for_arm(&self, arm: TemporalAblationArm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, TEMPORAL_ABLATION_PROTOCOL_VERSION);
        for &b in arm.as_str().as_bytes() {
            mix(&mut h, u64::from(b));
        }
        for word in [
            self.master_seed,
            self.n_seeds as u64,
            self.scientific_n_seeds as u64,
            self.n_train as u64,
            self.n_test as u64,
            self.n_hidden as u64,
            self.k_wta as u64,
            self.difficulty_index as u64,
            u64::from(self.init_w.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            u64::from(self.min_gap_closed.to_bits()),
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        h
    }

    pub fn hash_string_for_arm(&self, arm: TemporalAblationArm) -> String {
        format!(
            "{TEMPORAL_ABLATION_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }
}

/// Summary metrics for one arm in the temporal-order ablation matrix.
#[derive(Clone, Debug)]
pub struct TemporalAblationArmReport {
    pub arm: TemporalAblationArm,
    pub config_hash: String,
    pub mean_accuracy: f32,
    pub variance_accuracy: f32,
    pub se_accuracy: f32,
    pub gap_closed_lcb: f32,
    pub mean_activity_sparsity: f32,
    pub total_credited_losers: u64,
    pub readout_audit: ReadoutAudit,
    pub verdict: Verdict,
}

/// Full report returned by [`run_temporal_ablation_matrix`].
#[derive(Clone, Debug)]
pub struct TemporalAblationReport {
    pub protocol_version: u64,
    pub quick: bool,
    pub n_seeds: usize,
    pub arms: Vec<TemporalAblationArmReport>,
}

impl TemporalAblationReport {
    pub fn render_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("# Temporal-Order Eligibility & Credit Ablation Matrix\n\n");
        md.push_str(&format!(
            "- Protocol version: `{}`\n- Schedule: `{}` (`n_seeds = {}`)\n- Task: `binn_data::TemporalOrderSplit` (4-class, chance = `{:.2}`)\n\n",
            self.protocol_version,
            if self.quick { "PILOT" } else { "SCIENTIFIC" },
            self.n_seeds,
            TEMPORAL_ORDER_CHANCE
        ));
        md.push_str("| Arm | Config Hash | Accuracy | SE | Gap LCB | Activity Sparsity (GC7) | Credited Losers | Verdict |\n");
        md.push_str("|---|---|---:|---:|---:|---:|---:|---|\n");
        for arm in &self.arms {
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} |\n",
                arm.arm.as_str(),
                arm.config_hash,
                arm.mean_accuracy,
                arm.se_accuracy,
                arm.gap_closed_lcb,
                arm.mean_activity_sparsity,
                arm.total_credited_losers,
                arm.verdict.label()
            ));
        }
        md.push_str("\n## ReadoutAudit Diagnostics\n\n");
        md.push_str(ReadoutAudit::markdown_header());
        md.push('\n');
        for arm in &self.arms {
            md.push_str(&arm.readout_audit.markdown_row(arm.arm.as_str()));
            md.push('\n');
        }
        md
    }
}

/// Execute the full temporal-order eligibility & credit ablation matrix.
pub fn run_temporal_ablation_matrix(config: &TemporalAblationConfig) -> TemporalAblationReport {
    let seeds = config.seeds();
    let splits: Vec<TemporalOrderSplit> = seeds
        .iter()
        .map(|&seed| {
            TemporalOrderSplit::generate(config.n_train, config.n_test, config.difficulty(), seed)
                .expect("valid temporal-order split")
        })
        .collect();

    let mut arms = Vec::with_capacity(TemporalAblationArm::ALL.len());
    for arm in TemporalAblationArm::ALL {
        let mut seed_accs = Vec::with_capacity(seeds.len());
        let mut seed_sparsities = Vec::with_capacity(seeds.len());
        let mut all_pred_bits = Vec::new();
        let mut all_label_bits = Vec::new();
        let mut total_credited_losers = 0u64;

        for (seed, split) in seeds.iter().copied().zip(splits.iter()) {
            let outcome = run_single_seed(config, seed, split, arm);
            seed_accs.push(outcome.accuracy);
            seed_sparsities.push(outcome.activity_sparsity);
            total_credited_losers = total_credited_losers.saturating_add(outcome.credited_losers);
            all_pred_bits.extend_from_slice(&outcome.pred_bits);
            all_label_bits.extend_from_slice(&outcome.label_bits);
        }

        if arm.requires_loser_credit() && config.n_train > 0 {
            assert!(
                total_credited_losers > 0,
                "temporal-order arm {} refused silent zero-update run (total_credited_losers == 0)",
                arm.as_str()
            );
        }

        let (mean_accuracy, variance_accuracy) = mean_var(&seed_accs);
        let se_accuracy = std_error(&seed_accs);
        let (mean_activity_sparsity, _) = mean_var(&seed_sparsities);
        let gaps: Vec<f32> = seed_accs
            .iter()
            .filter_map(|&acc| gap_closed_clamped(acc, TEMPORAL_ORDER_CHANCE, 1.0, 0.15))
            .collect();
        let (gap_mean, _) = mean_var(&gaps);
        let gap_closed_lcb = gap_mean - 1.96 * std_error(&gaps);
        let readout_audit = ReadoutAudit::new(&all_pred_bits, &all_label_bits, None);

        let verdict = if readout_audit.is_degenerate() {
            Verdict::Degenerate
        } else if config.quick || config.n_seeds < config.scientific_n_seeds {
            Verdict::Underpowered
        } else if mean_accuracy >= config.accuracy_floor && gap_closed_lcb >= config.min_gap_closed
        {
            Verdict::Pass
        } else {
            Verdict::Fail
        };

        arms.push(TemporalAblationArmReport {
            arm,
            config_hash: config.hash_string_for_arm(arm),
            mean_accuracy,
            variance_accuracy,
            se_accuracy,
            gap_closed_lcb,
            mean_activity_sparsity,
            total_credited_losers,
            readout_audit,
            verdict,
        });
    }

    TemporalAblationReport {
        protocol_version: TEMPORAL_ABLATION_PROTOCOL_VERSION,
        quick: config.quick,
        n_seeds: config.n_seeds,
        arms,
    }
}

struct SeedOutcome {
    accuracy: f32,
    activity_sparsity: f32,
    credited_losers: u64,
    pred_bits: Vec<bool>,
    label_bits: Vec<bool>,
}

fn build_spiking_network(
    config: &TemporalAblationConfig,
    seed: u64,
) -> (Engine, Area, FixedRandomFeedback) {
    let n_in = TEMPORAL_ORDER_N_IN;
    let n_hidden = config.n_hidden;
    let n_out = TEMPORAL_ORDER_N_CLASSES;
    let n_cells = n_in + n_hidden + n_out;
    let mut rng = Rng::new(seed ^ 0x7E0B_A110_0001);
    let mut rows = vec![Vec::<u32>::new(); n_cells];

    // Sparse input -> hidden connectivity.
    for row in rows.iter_mut().take(n_in) {
        for h in 0..n_hidden {
            if rng.next_f32() < 0.35 {
                row.push((n_in + h) as CellId);
            }
        }
        if row.is_empty() {
            row.push((n_in + (rng.next_u64() as usize % n_hidden)) as CellId);
        }
    }
    // Hidden -> readout connectivity.
    for h in 0..n_hidden {
        let cell = n_in + h;
        for o in 0..n_out {
            rows[cell].push((n_in + n_hidden + o) as CellId);
        }
    }

    let conn = Csr::from_adjacency(&rows);
    let weights: Vec<f32> = (0..conn.nnz())
        .map(|_| config.init_w + (rng.next_f32() - 0.5) * 0.04)
        .collect();
    let mut engine = Engine::with_cells(n_cells);
    engine.set_connectivity(conn, weights);
    let area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let feedback = FixedRandomFeedback::new(n_cells, n_out, seed ^ 0xDFA0_7E0B);
    (engine, area, feedback)
}

fn run_single_seed(
    config: &TemporalAblationConfig,
    seed: u64,
    split: &TemporalOrderSplit,
    arm: TemporalAblationArm,
) -> SeedOutcome {
    let (mut engine, mut area, feedback) = build_spiking_network(config, seed);
    let elig_mode = match arm {
        TemporalAblationArm::StandardStdp
        | TemporalAblationArm::MarginScaledCredit
        | TemporalAblationArm::StraightThroughKwta => EligibilityMode::Standard,
        TemporalAblationArm::DualEligibility => EligibilityMode::Dual {
            tau_fast: 10.0,
            tau_slow: 80.0,
            alpha: 0.5,
        },
        TemporalAblationArm::SurrogateEligibility => EligibilityMode::Surrogate { beta: 2.0 },
        TemporalAblationArm::PlateauGatedEligibility => EligibilityMode::PlateauGated {
            plateau_threshold: PLATEAU_THRESHOLD,
        },
    };
    let mut learner =
        ThreeFactor::new(config.eta, config.lambda, config.tau_e).with_eligibility_mode(elig_mode);
    let mut t_cursor: Tick = 1;
    let mut credited_losers = 0u64;

    for ex in &split.train {
        let (_, losers) = run_example(
            &mut engine,
            &mut area,
            &mut learner,
            &feedback,
            ex,
            arm,
            t_cursor,
            true,
        );
        credited_losers = credited_losers.saturating_add(losers);
        t_cursor = engine.time() + 10;
    }

    let mut correct = 0usize;
    let mut pred_bits = Vec::with_capacity(split.test.len());
    let mut label_bits = Vec::with_capacity(split.test.len());
    let mut active_sum = 0usize;
    let mut pop_sum = 0usize;

    for ex in &split.test {
        let (pred, _) = run_example(
            &mut engine,
            &mut area,
            &mut learner,
            &feedback,
            ex,
            arm,
            t_cursor,
            false,
        );
        correct += usize::from(pred == ex.label);
        pred_bits.push(pred >= (TEMPORAL_ORDER_N_CLASSES as u32 / 2));
        label_bits.push(ex.label >= (TEMPORAL_ORDER_N_CLASSES as u32 / 2));
        active_sum += area.effective_k();
        pop_sum += area.len();
        t_cursor = engine.time() + 10;
    }

    let activity_sparsity = if pop_sum > 0 {
        active_sum as f32 / pop_sum as f32
    } else {
        0.0
    };

    SeedOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        activity_sparsity,
        credited_losers,
        pred_bits,
        label_bits,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_example(
    engine: &mut Engine,
    area: &mut Area,
    learner: &mut ThreeFactor,
    feedback: &FixedRandomFeedback,
    ex: &TemporalOrderExample,
    arm: TemporalAblationArm,
    t0: Tick,
    train: bool,
) -> (u32, u64) {
    let n_in = TEMPORAL_ORDER_N_IN;
    let hidden_range = area.cells.clone();
    let readout_start = hidden_range.end;

    for cell in hidden_range.clone() {
        engine.cell_mut(cell).theta = f32::INFINITY;
    }

    for t in 0..TEMPORAL_ORDER_T {
        let row = &ex.frames[t * n_in..(t + 1) * n_in];
        for (ch, &val) in row.iter().enumerate() {
            if val > 0.0 {
                engine.force_spike(ch as CellId, t0 + t as Tick);
            }
        }
    }

    let select_at = t0 + TEMPORAL_ORDER_T as Tick + engine.max_synaptic_delay().max(1);
    let _ = engine.step_until(select_at);

    let scores: Vec<(CellId, f32)> = hidden_range
        .clone()
        .map(|cell| {
            engine.cell_mut(cell).advance_to(select_at);
            (cell, engine.cell(cell).v)
        })
        .collect();

    let (winners, st_soft_weights) = if arm == TemporalAblationArm::StraightThroughKwta {
        let (hard, soft_w) = k_wta_straight_through(&scores, area.effective_k(), 1.0);
        (hard, Some(soft_w))
    } else {
        (k_wta(&scores, area.effective_k()), None)
    };
    area.log_activity(winners.len());

    if matches!(
        learner.eligibility_mode(),
        EligibilityMode::Surrogate { .. }
    ) {
        for cell in hidden_range.clone() {
            learner.record_pre_reset_soma(cell, engine.cell(cell).v, THETA_REST);
        }
    }

    for cell in hidden_range.clone() {
        engine.cell_mut(cell).v = 0.0;
    }

    let winner_at = select_at + 1;
    for &w in &winners {
        engine.force_spike(w, winner_at);
    }

    let mut credited_losers = 0u64;
    if train {
        if arm == TemporalAblationArm::MarginScaledCredit {
            let v_boundary = boundary_below(&scores, &winners);
            let v_top = scores
                .iter()
                .map(|&(_, v)| v)
                .fold(f32::NEG_INFINITY, f32::max);
            let sigma = 0.5 * (v_top - v_boundary);
            let mut losers: Vec<(CellId, f32)> = scores
                .iter()
                .copied()
                .filter(|&(cell, _)| !winners.contains(&cell))
                .collect();
            losers.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            losers.truncate(2 * area.effective_k());
            let candidates = losers.into_iter().filter_map(|(cell, v)| {
                let scale = if sigma.is_finite() && sigma > 0.0 {
                    margin_weight(v, v_boundary, sigma)
                } else {
                    1.0
                };
                (scale.is_finite() && scale > 0.0).then_some(CandidateSpike {
                    cell,
                    t: winner_at,
                    scale,
                })
            });
            credited_losers = learner.queue_candidate_spikes(candidates) as u64;
        } else if let Some(ref soft_w) = st_soft_weights {
            let mut losers: Vec<(CellId, f32)> = soft_w
                .iter()
                .copied()
                .filter(|&(cell, w)| !winners.contains(&cell) && w.is_finite() && w > 0.0)
                .collect();
            losers.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            losers.truncate(2 * area.effective_k());
            let candidates = losers.into_iter().map(|(cell, scale)| CandidateSpike {
                cell,
                t: winner_at,
                scale,
            });
            credited_losers = learner.queue_candidate_spikes(candidates) as u64;
        }
    }

    let readout_at = winner_at + engine.max_synaptic_delay().max(1) + 2;
    let _ = engine.step_until(readout_at);

    let mut logits = [0.0f32; TEMPORAL_ORDER_N_CLASSES];
    for (o, slot) in logits.iter_mut().enumerate() {
        let cell = readout_start + o as CellId;
        engine.cell_mut(cell).advance_to(readout_at);
        *slot = engine.cell(cell).v;
    }

    let mut pred = 0u32;
    let mut best_v = logits[0];
    for (o, &v) in logits.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            pred = o as u32;
        }
    }

    if train {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-8);
        let errors: Vec<f32> = exps
            .iter()
            .enumerate()
            .map(|(o, &e)| f32::from(o as u32 == ex.label) - (e / sum_e))
            .collect();
        let mut base_credit = feedback.project(&errors);
        for (o, &err) in errors.iter().enumerate() {
            base_credit.set(readout_start + o as CellId, err);
        }

        match arm {
            TemporalAblationArm::MarginScaledCredit => {
                let mut margin = MarginScaledCredit::new(base_credit, engine.num_cells());
                let v_boundary = boundary_below(&scores, &winners);
                let v_top = scores
                    .iter()
                    .map(|&(_, v)| v)
                    .fold(f32::NEG_INFINITY, f32::max);
                let sigma = 0.5 * (v_top - v_boundary);
                margin.update_margins_for(&scores, v_boundary, sigma);
                let _ = learner.update_with_credit_counted(engine, &margin);
            }
            TemporalAblationArm::StraightThroughKwta => {
                let n_cells = engine.num_cells();
                let mut scaled = PostSynapticCredit::zeros(n_cells);
                for cell in 0..n_cells as CellId {
                    scaled.set(cell, base_credit.for_post(cell));
                }
                if let Some(ref soft_w) = st_soft_weights {
                    for &(cell, w) in soft_w {
                        scaled.set(cell, base_credit.for_post(cell) * w);
                    }
                }
                let _ = learner.update_with_credit_counted(engine, &scaled);
            }
            _ => {
                let _ = learner.update_with_credit_counted(engine, &base_credit);
            }
        }
        clear_eligibility(engine);
    } else {
        learner.observe_spikes(engine);
    }

    // Reset dynamic state AFTER plasticity so dendritic voltages are preserved during absorb.
    for cell in 0..engine.num_cells() as CellId {
        let c = engine.cell_mut(cell);
        c.v = 0.0;
        c.v_dend = [0.0; binn_engine::K];
        c.theta = THETA_REST;
    }
    learner.reset_pairing_state();
    engine.close_inhibited_cycle();

    (pred, credited_losers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_ablation_matrix_runs_all_six_arms_with_distinct_hashes() {
        let mut cfg = TemporalAblationConfig::quick();
        cfg.n_seeds = 1;
        let report = run_temporal_ablation_matrix(&cfg);
        assert_eq!(report.arms.len(), TemporalAblationArm::ALL.len());

        let mut seen_hashes = std::collections::HashSet::new();
        for arm_rep in &report.arms {
            assert!(
                seen_hashes.insert(arm_rep.config_hash.clone()),
                "duplicate temporal ablation hash: {}",
                arm_rep.config_hash
            );
            assert!(arm_rep.mean_activity_sparsity > 0.0 && arm_rep.mean_activity_sparsity <= 0.5);
            if arm_rep.arm.requires_loser_credit() {
                assert!(arm_rep.total_credited_losers > 0);
            }
        }
        let md = report.render_markdown();
        assert!(md.contains("ReadoutAudit"));
        assert!(md.contains("surrogate-eligibility-e4-2"));
    }

    #[test]
    fn track_b_rescue_header_matches_executed_arms_without_missing_e4_2_claim() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("experiments/track_b_rescue.rs");
        let src = std::fs::read_to_string(&path).expect("read track_b_rescue.rs");
        assert!(
            !src.contains("- E4.2: Surrogate-weighted eligibility trace evaluation (`SurrogateEligibility`)"),
            "track_b_rescue.rs must not claim to execute E4.2 SurrogateEligibility when it runs on the dense matched substrate"
        );
        assert!(
            src.contains("eligibility-ablation-matrix"),
            "track_b_rescue.rs header should link the live spiking E4.2 arm in eligibility-ablation-matrix"
        );
    }
}
