//! 16-rung transfer-gap decomposition & Shapley attribution harness on
//! rate-immune 4-class `TemporalOrderSplit` (protocol 30).
//!
//! Wires `TemporalOrderSplit::generate_with_rate_accessibility` with
//! `RateAccessibility::Immune` onto the live `binn-engine` CSR substrate with
//! independently decoupled `{F1, F2, F3, F4}` switches:
//! - **F1**: `reset_pairing_state` (`ThreeFactor::reset_pairing_state` at trial boundary)
//! - **F2**: `full_membrane_reset` (C3-style full dynamic membrane reset vs soma `v`/`theta` only)
//! - **F3**: `natural_spiking` (finite `theta` during integrate vs `theta = ∞` mute)
//! - **F4**: `SelectionMode::AllUnits` vs `SelectionMode::HardKwta` on `Area`
//!
//! Enforces preregistered clause **T-4** (`[0.70, 0.90]` dense-pole band) before
//! running the 16-rung lattice, logs GC7 activity sparsity plus mechanistic
//! diagnostics (`credit_coverage`, `eligibility_survival`), runs `time_shuffle`
//! as an automated temporal-shortcut negative control, and compares against the
//! matched 4-class BPTT baseline (`TemporalOrderBpttBaseline`, GC1-exempt).

use binn_areas::Area;
use binn_core::{Rng, Tick};
use binn_data::{
    time_shuffle, RateAccessibility, TemporalDifficulty, TemporalOrderExample, TemporalOrderSplit,
    TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_CHANCE, TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN,
    TEMPORAL_ORDER_T,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    tune_bptt_grid, BpttGridResult, FixedRandomFeedback, MultiSeedStats, ThreeFactor,
};

use crate::config::Config;
use crate::runner::{
    boost_readout_incoming_range, build_sparse_assembly_multiclass, clear_eligibility,
    reset_c1_dynamic_state_range, softmax_readout, temporal_order_to_dense_examples,
};

/// Lower bound of preregistered clause T-4 dense-pole headroom band.
pub const T4_BAND_MIN: f32 = 0.70;
/// Upper bound of preregistered clause T-4 dense-pole headroom band.
pub const T4_BAND_MAX: f32 = 0.90;
/// Minimum single-factor knockout shift required by clause T-1.
pub const T1_EFFECT_MIN: f32 = 0.05;
/// Maximum additivity residual allowed by clause T-2.
pub const T2_ADDITIVITY_TOL: f32 = 0.10;
/// Default frame stride (ticks per temporal-order frame) for the fixed encoder.
pub const TEMPORAL_FRAME_STRIDE: Tick = 2;

/// One configuration in the 16-rung `{F1, F2, F3, F4} × {live, dense}` lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RungFactors {
    /// F1: clear STDP pairing residency (`last_spike`) at trial boundaries.
    pub f1_reset_pairing: bool,
    /// F2: C3-style full dynamic membrane reset at trial boundaries.
    pub f2_full_membrane_reset: bool,
    /// F3: finite hidden thresholds during integrate (no `theta = ∞` mute).
    pub f3_natural_spiking: bool,
    /// F4: `SelectionMode::AllUnits` (true) vs `SelectionMode::HardKwta` (false).
    pub f4_all_units: bool,
}

impl RungFactors {
    /// Live pole: all four factors at canonical live settings (`mask = 0`).
    pub const fn live_pole() -> Self {
        Self {
            f1_reset_pairing: false,
            f2_full_membrane_reset: false,
            f3_natural_spiking: false,
            f4_all_units: false,
        }
    }

    /// Dense pole: all four factors at dense settings (`mask = 15`).
    pub const fn dense_pole() -> Self {
        Self {
            f1_reset_pairing: true,
            f2_full_membrane_reset: true,
            f3_natural_spiking: true,
            f4_all_units: true,
        }
    }

    /// Construct from a 4-bit mask (`bit0=F1, bit1=F2, bit2=F3, bit3=F4`).
    pub const fn from_mask(mask: u8) -> Self {
        Self {
            f1_reset_pairing: (mask & 0b0001) != 0,
            f2_full_membrane_reset: (mask & 0b0010) != 0,
            f3_natural_spiking: (mask & 0b0100) != 0,
            f4_all_units: (mask & 0b1000) != 0,
        }
    }

    /// Encode as a 4-bit mask in `0..16`.
    pub const fn to_mask(self) -> u8 {
        (self.f1_reset_pairing as u8)
            | ((self.f2_full_membrane_reset as u8) << 1)
            | ((self.f3_natural_spiking as u8) << 2)
            | ((self.f4_all_units as u8) << 3)
    }

    /// Enumerate all 16 rungs in mask order `0..16`.
    pub const fn all_16_rungs() -> [Self; 16] {
        [
            Self::from_mask(0),
            Self::from_mask(1),
            Self::from_mask(2),
            Self::from_mask(3),
            Self::from_mask(4),
            Self::from_mask(5),
            Self::from_mask(6),
            Self::from_mask(7),
            Self::from_mask(8),
            Self::from_mask(9),
            Self::from_mask(10),
            Self::from_mask(11),
            Self::from_mask(12),
            Self::from_mask(13),
            Self::from_mask(14),
            Self::from_mask(15),
        ]
    }

    /// Apply these four factor switches to a `Config`.
    pub fn apply_to(self, config: &Config) -> Config {
        config.clone().with_factor_mask(
            self.f1_reset_pairing,
            self.f2_full_membrane_reset,
            self.f3_natural_spiking,
            self.f4_all_units,
        )
    }
}

/// Fixed, non-learned spike encoder for `TemporalOrderExample` (GC4).
///
/// Converts row-major `[TEMPORAL_ORDER_T × TEMPORAL_ORDER_N_IN]` spike counts
/// into deterministic `(relative_tick, input_cell)` events across all 32 input
/// channels (`0..32`), with no learned parameters.
pub fn encode_temporal_order_spikes(
    example: &TemporalOrderExample,
    frame_stride: Tick,
) -> Vec<(Tick, CellId)> {
    let stride = frame_stride.max(1);
    let max_cell = (TEMPORAL_ORDER_N_IN - 1) as CellId;
    let mut events = Vec::new();
    for t in 0..TEMPORAL_ORDER_T {
        let row = &example.frames[t * TEMPORAL_ORDER_N_IN..(t + 1) * TEMPORAL_ORDER_N_IN];
        for (ch, &val) in row.iter().enumerate() {
            if val > 0.0 && val.is_finite() {
                let count = (val.round() as usize).max(1);
                let cell = (ch as CellId).min(max_cell);
                let base_t = (t as Tick).saturating_mul(stride);
                for k in 0..count {
                    events.push((base_t.saturating_add(k as Tick), cell));
                }
            }
        }
    }
    events
}

/// Per-seed outcome from running one rung on the live `binn-engine` CSR substrate.
#[derive(Clone, Debug, PartialEq)]
pub struct RungSeedOutcome {
    pub seed: u64,
    pub accuracy: f32,
    pub time_shuffle_accuracy: f32,
    /// GC7 mean activity sparsity logged via `Area::log_activity`.
    pub activity_sparsity: f32,
    /// Fraction of hidden units whose synaptic weights changed during training.
    pub credit_coverage: f32,
    /// Fraction of training trials with non-zero eligibility at reward time.
    pub eligibility_survival: f32,
    /// Exact synaptic parameter count (`nnz`) of the live CSR substrate.
    pub nnz: usize,
    /// FNV-1a fingerprint of final weights (GC3 determinism check).
    pub weights_fingerprint: u64,
}

/// Aggregated multi-seed summary for one rung of the 16-rung lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct RungSummary {
    pub mask: u8,
    pub factors: RungFactors,
    pub config_hash: String,
    pub accuracy: MultiSeedStats,
    pub time_shuffle_accuracy: MultiSeedStats,
    pub mean_activity_sparsity: f32,
    pub mean_credit_coverage: f32,
    pub mean_eligibility_survival: f32,
    pub nnz: usize,
    pub per_seed_accuracies: Vec<f32>,
}

/// Calibration result for one frozen `TemporalDifficulty` rung.
#[derive(Clone, Debug, PartialEq)]
pub struct DifficultyCalibration {
    pub difficulty: TemporalDifficulty,
    pub dense_pole: MultiSeedStats,
    pub bptt_baseline: BpttGridResult,
    pub in_t4_band: bool,
}

/// Reason a decomposition wave halts as NOT EVALUABLE.
#[derive(Clone, Debug, PartialEq)]
pub enum NotEvaluableReason {
    /// Clause T-4 failed: no frozen `TEMPORAL_DIFFICULTIES` rung placed the
    /// dense pole inside `[0.70, 0.90]`.
    T4GateMissed { best_dense_mean: f32 },
    /// Stopping rule: live pole and all single-factor knockouts collapsed to
    /// chance (`0.25`).
    LivePoleChanceCollapse {
        live_mean: f32,
        max_knockout_mean: f32,
    },
}

/// Preregistered clause evaluation over the 16-rung lattice.
#[derive(Clone, Debug, PartialEq)]
pub enum DecompVerdict {
    Evaluated {
        t1_met: bool,
        t2_met: bool,
        t3_met: bool,
        t4_met: bool,
        /// Single-factor knockout effects (`knockout_i - live_pole`) for `[F1, F2, F3, F4]`.
        knockout_effects: [f32; 4],
        /// Single-factor restoration effects (`dense_pole - restoration_i`) for `[F1, F2, F3, F4]`.
        restoration_effects: [f32; 4],
        /// Exact 4-factor Shapley attributions `[F1, F2, F3, F4]` summing to `dense - live`.
        shapley: [f32; 4],
        /// Total dense-minus-live gap (`v(15) - v(0)`).
        total_gap: f32,
    },
    NotEvaluable(NotEvaluableReason),
}

/// Full output of [`run_16_rung_decomposition`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalDecompReport {
    pub calibrations: Vec<DifficultyCalibration>,
    pub locked_difficulty: Option<TemporalDifficulty>,
    /// Populated only when T-4 passes (16 rungs in mask order `0..16`).
    pub rungs: Option<Vec<RungSummary>>,
    pub verdict: DecompVerdict,
}

/// Run one seed of a single `{F1, F2, F3, F4}` rung on the live `binn-engine`
/// CSR substrate using frozen `TemporalOrderExample` train/test splits.
pub fn run_temporal_order_rung_seed(
    config: &Config,
    seed: u64,
    train: &[TemporalOrderExample],
    test: &[TemporalOrderExample],
    epochs: usize,
) -> RungSeedOutcome {
    let n_in = TEMPORAL_ORDER_N_IN;
    let n_hidden = config.n_hidden;
    let n_classes = TEMPORAL_ORDER_N_CLASSES;
    let readout_start = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let (conn, init_w) = build_sparse_assembly_multiclass(config, seed, n_in, n_hidden, n_classes);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![init_w; nnz]);

    let readout_boost = (1.15 / init_w.max(1e-3)).clamp(1.0, 12.0);
    boost_readout_incoming_range(&mut eng, readout_start, n_classes, readout_boost);

    let initial_weights = eng.edge_w.clone();

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta)
        .with_selection_mode(config.selection_mode);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let dfa_fb = FixedRandomFeedback::new(n_cells, n_classes, seed ^ 0xDFA0_11FE);

    let reset_pairing = config.reset_pairing_state;
    let full_membrane_reset = config.full_membrane_reset;
    let natural_spiking = config.natural_spiking;

    let mut t_cursor: Tick = 0;
    let mut train_trials = 0usize;
    let mut elig_survived_trials = 0usize;

    for _epoch in 0..epochs.max(1) {
        for ex in train {
            let (_correct, survived) = run_temporal_order_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &dfa_fb,
                ex,
                readout_start,
                n_classes,
                t_cursor,
                true,
                reset_pairing,
                full_membrane_reset,
                natural_spiking,
            );
            train_trials += 1;
            if survived {
                elig_survived_trials += 1;
            }
            t_cursor = eng.time() + 20;
        }
    }

    // Measure credit coverage: fraction of hidden units with any weight delta > 1e-7.
    let mut hidden_touched = vec![false; n_hidden];
    for (idx, (pre, post)) in eng.conn.edges().enumerate() {
        if (eng.edge_w[idx] - initial_weights[idx]).abs() > 1e-7 {
            let pre_u = pre as usize;
            let post_u = post as usize;
            if (n_in..n_in + n_hidden).contains(&pre_u) {
                hidden_touched[pre_u - n_in] = true;
            }
            if (n_in..n_in + n_hidden).contains(&post_u) {
                hidden_touched[post_u - n_in] = true;
            }
        }
    }
    let credit_coverage = if n_hidden == 0 {
        0.0
    } else {
        hidden_touched.iter().filter(|&&t| t).count() as f32 / n_hidden as f32
    };
    let eligibility_survival = if train_trials == 0 {
        0.0
    } else {
        elig_survived_trials as f32 / train_trials as f32
    };

    // Held-out evaluation (no weight updates).
    let mut correct = 0usize;
    for ex in test {
        let (ok, _) = run_temporal_order_trial(
            &mut eng,
            &mut learner,
            &mut area,
            &dfa_fb,
            ex,
            readout_start,
            n_classes,
            t_cursor,
            false,
            reset_pairing,
            full_membrane_reset,
            natural_spiking,
        );
        if ok {
            correct += 1;
        }
        t_cursor = eng.time() + 20;
    }
    let accuracy = correct as f32 / test.len().max(1) as f32;

    // Automated temporal-shortcut negative control: time-shuffled test split.
    let shuffled_test = time_shuffle(test, seed ^ 0x540F_F1E0);
    let mut shuf_correct = 0usize;
    for ex in &shuffled_test {
        let (ok, _) = run_temporal_order_trial(
            &mut eng,
            &mut learner,
            &mut area,
            &dfa_fb,
            ex,
            readout_start,
            n_classes,
            t_cursor,
            false,
            reset_pairing,
            full_membrane_reset,
            natural_spiking,
        );
        if ok {
            shuf_correct += 1;
        }
        t_cursor = eng.time() + 20;
    }
    let time_shuffle_accuracy = shuf_correct as f32 / shuffled_test.len().max(1) as f32;

    let activity_sparsity = area.activity.mean_activity_sparsity();
    let weights_fingerprint = fnv1a_f32(&eng.edge_w);

    RungSeedOutcome {
        seed,
        accuracy,
        time_shuffle_accuracy,
        activity_sparsity,
        credit_coverage,
        eligibility_survival,
        nnz,
        weights_fingerprint,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_temporal_order_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    dfa_fb: &FixedRandomFeedback,
    example: &TemporalOrderExample,
    readout_start: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
    reset_pairing_state: bool,
    full_membrane_reset: bool,
    natural_spiking: bool,
) -> (bool, bool) {
    let hidden_range = area.cells.clone();
    let saved_thresholds: Option<Vec<f32>> = if hidden_range
        .clone()
        .all(|cell| eng.cell(cell).theta.to_bits() == binn_engine::THETA_REST.to_bits())
    {
        None
    } else {
        Some(
            hidden_range
                .clone()
                .map(|cell| eng.cell(cell).theta)
                .collect(),
        )
    };

    // F3: mute hidden thresholds unless natural_spiking is enabled.
    if !natural_spiking {
        for cell in hidden_range.clone() {
            eng.cell_mut(cell).theta = f32::INFINITY;
        }
    }

    // Fixed non-learned 32-channel spike injection (GC4).
    let encoded = encode_temporal_order_spikes(example, TEMPORAL_FRAME_STRIDE);
    let mut latest_input_at = t0;
    for (rel_t, cell) in encoded {
        let at = t0.saturating_add(rel_t);
        latest_input_at = latest_input_at.max(at);
        eng.force_spike(cell, at);
    }

    let selection_until = latest_input_at
        .checked_add(eng.max_synaptic_delay().max(1))
        .expect("selection window overflow");
    let _ = eng.step_until(selection_until);

    let scores: Vec<(CellId, f32)> = hidden_range
        .clone()
        .filter_map(|cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            let v = eng.cell(cell).v;
            (v.is_finite() && v > 0.0).then_some((cell, v))
        })
        .collect();

    // F4: HardKwta vs AllUnits selection via Area::select_winners, logging GC7 sparsity.
    let active_cells = area.select_winners(&scores);
    area.log_activity(active_cells.len());

    for cell in hidden_range.clone() {
        eng.cell_mut(cell).v = 0.0;
    }
    let winner_at = selection_until
        .checked_add(1)
        .expect("winner time overflow");
    for &cell in &active_cells {
        eng.force_spike(cell, winner_at);
    }

    let readout_until = winner_at
        .checked_add(eng.max_synaptic_delay().max(1) + 4)
        .expect("readout horizon overflow");
    let produced = eng.step_until(readout_until);

    let charges: Vec<f32> = (0..n_classes)
        .map(|c| eng.last_step_charge(readout_start + c as CellId))
        .collect();
    let fired: Vec<bool> = (0..n_classes)
        .map(|c| {
            let cell = readout_start + c as CellId;
            produced.as_slice().iter().any(|sp| sp.cell == cell)
        })
        .collect();

    let any_fired = fired.iter().any(|&f| f);
    let candidates: Vec<usize> = if any_fired {
        (0..n_classes).filter(|&c| fired[c]).collect()
    } else {
        (0..n_classes).collect()
    };
    let pred = if candidates.len() == 1 {
        candidates[0] as u32
    } else {
        let max_c = candidates
            .iter()
            .map(|&c| charges[c])
            .fold(f32::NEG_INFINITY, f32::max);
        let near_max: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&c| (max_c - charges[c]).abs() <= 1e-6)
            .collect();
        if near_max.len() == 1 {
            near_max[0] as u32
        } else {
            near_max[(t0 as usize) % near_max.len()] as u32
        }
    };

    let greedy_selected = readout_start + pred as CellId;
    let action_at = readout_until.checked_add(1).expect("action time overflow");
    let delay = eng.max_synaptic_delay().max(1) + 4;
    let mut elig_survived = false;

    if train {
        let probs = softmax_readout(&charges);
        eng.force_spike(greedy_selected, action_at);
        let until_sel = action_at
            .checked_add(delay)
            .expect("selected horizon overflow");
        let _ = eng.step_until(until_sel);

        // Observe spikes into eligibility before credit application so we can
        // measure eligibility survival at reward time.
        learner.observe_spikes(eng);
        elig_survived = eng
            .syn
            .as_slice()
            .iter()
            .any(|s| s.eligibility.abs() > 1e-8);

        let mut errors = vec![0.0f32; n_classes];
        for (c, err) in errors.iter_mut().enumerate() {
            let y_c = if c as u32 == example.label {
                1.0f32
            } else {
                0.0
            };
            *err = y_c - probs[c];
        }
        let mut signal = dfa_fb.project(&errors);
        for (c, &err) in errors.iter().enumerate() {
            signal.set(readout_start + c as CellId, err);
        }
        let _ = learner.update_with_credit_counted(eng, &signal);
        clear_eligibility(eng);
    } else {
        eng.force_spike(greedy_selected, action_at);
        let until = action_at
            .checked_add(delay)
            .expect("trial horizon overflow");
        let _ = eng.step_until(until);
    }

    // F2: full dynamic membrane reset vs canonical soma v + theta only.
    if full_membrane_reset {
        reset_c1_dynamic_state_range(eng, hidden_range, saved_thresholds.as_deref());
    } else if let Some(ref saved) = saved_thresholds {
        for (cell, &theta) in hidden_range.zip(saved.iter()) {
            let hidden = eng.cell_mut(cell);
            hidden.theta = theta;
            hidden.v = 0.0;
        }
    } else {
        for cell in hidden_range {
            let hidden = eng.cell_mut(cell);
            hidden.theta = binn_engine::THETA_REST;
            hidden.v = 0.0;
        }
    }
    // F1: independent STDP pairing residency reset.
    if reset_pairing_state {
        learner.reset_pairing_state();
    }
    eng.close_inhibited_cycle();

    (pred == example.label, elig_survived)
}

/// Exact 4-factor Shapley attributions over all 16 rungs of `{F1, F2, F3, F4}`.
///
/// `rung_means[mask]` is the mean accuracy for factor bitmask `mask ∈ 0..16`
/// (`bit0 = F1, bit1 = F2, bit2 = F3, bit3 = F4`).
/// Satisfies efficiency: `shapley.iter().sum::<f32>() == rung_means[15] - rung_means[0]`.
pub fn shapley_attributions(rung_means: &[f32; 16]) -> [f32; 4] {
    // 4! = 24; weights for |S| ∈ {0, 1, 2, 3} are |S|! * (3 - |S|)! / 24.
    const FACT: [f32; 5] = [1.0, 1.0, 2.0, 6.0, 24.0];
    let mut phi = [0.0f32; 4];
    for (factor, slot) in phi.iter_mut().enumerate() {
        let bit = 1usize << factor;
        let mut sum = 0.0f32;
        for s in 0..16usize {
            if (s & bit) == 0 {
                let sz = s.count_ones() as usize;
                let weight = (FACT[sz] * FACT[3 - sz]) / FACT[4];
                sum += weight * (rung_means[s | bit] - rung_means[s]);
            }
        }
        *slot = sum;
    }
    phi
}

/// Evaluate preregistered clauses T-1, T-2, T-3, and T-4 on the 16-rung lattice.
pub fn evaluate_clauses(rung_seed_accs: &[Vec<f32>; 16]) -> DecompVerdict {
    let mut rung_means = [0.0f32; 16];
    for i in 0..16 {
        rung_means[i] = MultiSeedStats::from_samples(&rung_seed_accs[i]).mean;
    }
    let live_mean = rung_means[0];
    let dense_mean = rung_means[15];

    // Clause T-4 gate: dense pole must be in [0.70, 0.90].
    if !(T4_BAND_MIN..=T4_BAND_MAX).contains(&dense_mean) {
        return DecompVerdict::NotEvaluable(NotEvaluableReason::T4GateMissed {
            best_dense_mean: dense_mean,
        });
    }

    let knockout_masks = [0b0001usize, 0b0010, 0b0100, 0b1000];
    let restoration_masks = [0b1110usize, 0b1101, 0b1011, 0b0111];

    let max_knockout_mean = knockout_masks
        .iter()
        .map(|&m| rung_means[m])
        .fold(f32::NEG_INFINITY, f32::max);

    // Stopping rule: live pole + all single-factor knockouts collapsed to chance (0.25).
    if live_mean <= TEMPORAL_ORDER_CHANCE + T1_EFFECT_MIN
        && max_knockout_mean <= TEMPORAL_ORDER_CHANCE + T1_EFFECT_MIN
    {
        return DecompVerdict::NotEvaluable(NotEvaluableReason::LivePoleChanceCollapse {
            live_mean,
            max_knockout_mean,
        });
    }

    let mut knockout_effects = [0.0f32; 4];
    let mut restoration_effects = [0.0f32; 4];
    let n_seeds = rung_seed_accs[0].len();
    let required_seeds = ((n_seeds as f32) * 0.8).ceil() as usize;
    let mut t1_met = false;

    for i in 0..4 {
        let km = knockout_masks[i];
        let rm = restoration_masks[i];
        knockout_effects[i] = rung_means[km] - live_mean;
        restoration_effects[i] = dense_mean - rung_means[rm];

        let moved_count = rung_seed_accs[km]
            .iter()
            .zip(&rung_seed_accs[0])
            .filter(|&(&k_acc, &l_acc)| (k_acc - l_acc).abs() > T1_EFFECT_MIN)
            .count();
        if n_seeds > 0 && moved_count >= required_seeds {
            t1_met = true;
        }
    }

    let total_gap = dense_mean - live_mean;
    let knockout_sum: f32 = knockout_effects.iter().sum();
    let t2_met = (knockout_sum - total_gap).abs() <= T2_ADDITIVITY_TOL;

    // T-3: F1 is the largest single-factor knockout effect.
    let f1_eff = knockout_effects[0];
    let t3_met = knockout_effects[1..].iter().all(|&other| f1_eff > other);

    let shapley = shapley_attributions(&rung_means);

    DecompVerdict::Evaluated {
        t1_met,
        t2_met,
        t3_met,
        t4_met: true,
        knockout_effects,
        restoration_effects,
        shapley,
        total_gap,
    }
}

/// Run the clause T-4 calibration sweep over the four frozen
/// `TEMPORAL_DIFFICULTIES` rungs with `RateAccessibility::Immune`, comparing
/// the dense pole against the matched 4-class BPTT baseline on identical splits.
pub fn calibrate_t4_difficulties(
    base_config: &Config,
    local_epochs: usize,
    bptt_lr_grid: &[f32],
) -> (Vec<DifficultyCalibration>, Option<TemporalDifficulty>) {
    let seeds = base_config.seeds();
    let mut calibrations = Vec::with_capacity(TEMPORAL_DIFFICULTIES.len());
    let mut locked: Option<TemporalDifficulty> = None;

    for difficulty in TEMPORAL_DIFFICULTIES {
        let dense_cfg = RungFactors::dense_pole()
            .apply_to(base_config)
            .with_temporal_difficulty(difficulty);

        let mut dense_accs = Vec::with_capacity(seeds.len());
        let mut bptt_splits = Vec::with_capacity(seeds.len());
        let mut live_nnz = 0usize;

        for &seed in &seeds {
            let split = TemporalOrderSplit::generate_with_rate_accessibility(
                dense_cfg.n_train,
                dense_cfg.n_test,
                difficulty,
                seed,
                RateAccessibility::Immune,
            )
            .expect("valid TemporalOrderSplit dimensions");

            let out = run_temporal_order_rung_seed(
                &dense_cfg,
                seed,
                &split.train,
                &split.test,
                local_epochs,
            );
            live_nnz = out.nnz;
            dense_accs.push(out.accuracy);

            let dense_train = temporal_order_to_dense_examples(&split.train);
            let dense_test = temporal_order_to_dense_examples(&split.test);
            bptt_splits.push((dense_train, dense_test, seed));
        }

        let dense_pole = MultiSeedStats::from_samples(&dense_accs);
        let bptt_baseline = tune_bptt_grid(
            &bptt_splits,
            dense_cfg.n_hidden,
            dense_cfg.bptt_epochs,
            Some(live_nnz),
            bptt_lr_grid,
        );
        let in_t4_band = (T4_BAND_MIN..=T4_BAND_MAX).contains(&dense_pole.mean);
        if in_t4_band && locked.is_none() {
            locked = Some(difficulty);
        }
        calibrations.push(DifficultyCalibration {
            difficulty,
            dense_pole,
            bptt_baseline,
            in_t4_band,
        });
    }

    (calibrations, locked)
}

/// Run the T-4 gate first, then all 16 `{F1, F2, F3, F4}` rungs across
/// `base_config.n_seeds` seeds on the locked `TemporalDifficulty` rung.
///
/// Halts immediately with `DecompVerdict::NotEvaluable` if T-4 fails across all
/// four frozen `TEMPORAL_DIFFICULTIES` rungs (preregistered stopping rule).
pub fn run_16_rung_decomposition(
    base_config: &Config,
    local_epochs: usize,
    bptt_lr_grid: &[f32],
) -> TemporalDecompReport {
    let (calibrations, locked_difficulty) =
        calibrate_t4_difficulties(base_config, local_epochs, bptt_lr_grid);

    let Some(difficulty) = locked_difficulty else {
        let best_dense_mean = calibrations
            .iter()
            .map(|c| c.dense_pole.mean)
            .fold(f32::NEG_INFINITY, f32::max);
        return TemporalDecompReport {
            calibrations,
            locked_difficulty: None,
            rungs: None,
            verdict: DecompVerdict::NotEvaluable(NotEvaluableReason::T4GateMissed {
                best_dense_mean,
            }),
        };
    };

    let seeds = base_config.seeds();
    let splits: Vec<(u64, TemporalOrderSplit)> = seeds
        .iter()
        .map(|&seed| {
            let split = TemporalOrderSplit::generate_with_rate_accessibility(
                base_config.n_train,
                base_config.n_test,
                difficulty,
                seed,
                RateAccessibility::Immune,
            )
            .expect("valid TemporalOrderSplit dimensions");
            (seed, split)
        })
        .collect();

    let mut summaries = Vec::with_capacity(16);
    let mut accs_by_mask: [Vec<f32>; 16] = std::array::from_fn(|_| Vec::with_capacity(seeds.len()));

    for factors in RungFactors::all_16_rungs() {
        let mask = factors.to_mask();
        let cfg = factors
            .apply_to(base_config)
            .with_temporal_difficulty(difficulty);

        let mut accs = Vec::with_capacity(seeds.len());
        let mut shuf_accs = Vec::with_capacity(seeds.len());
        let mut sparsities = Vec::with_capacity(seeds.len());
        let mut coverages = Vec::with_capacity(seeds.len());
        let mut survivals = Vec::with_capacity(seeds.len());
        let mut nnz = 0usize;

        for (seed, split) in &splits {
            let out =
                run_temporal_order_rung_seed(&cfg, *seed, &split.train, &split.test, local_epochs);
            nnz = out.nnz;
            accs.push(out.accuracy);
            shuf_accs.push(out.time_shuffle_accuracy);
            sparsities.push(out.activity_sparsity);
            coverages.push(out.credit_coverage);
            survivals.push(out.eligibility_survival);
        }

        accs_by_mask[mask as usize] = accs.clone();
        summaries.push(RungSummary {
            mask,
            factors,
            config_hash: cfg.hash_string(),
            accuracy: MultiSeedStats::from_samples(&accs),
            time_shuffle_accuracy: MultiSeedStats::from_samples(&shuf_accs),
            mean_activity_sparsity: crate::runner::mean(&sparsities),
            mean_credit_coverage: crate::runner::mean(&coverages),
            mean_eligibility_survival: crate::runner::mean(&survivals),
            nnz,
            per_seed_accuracies: accs,
        });
    }

    let verdict = evaluate_clauses(&accs_by_mask);
    TemporalDecompReport {
        calibrations,
        locked_difficulty: Some(difficulty),
        rungs: Some(summaries),
        verdict,
    }
}

fn fnv1a_f32(values: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in values {
        h ^= v.to_bits() as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Unused helper guard to keep `Rng` available if callers extend sampling.
#[allow(dead_code)]
fn _seeded_rng(seed: u64) -> Rng {
    Rng::new(seed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::C1_TEMPORAL_DECOMP_PROTOCOL_VERSION;
    use binn_learn::{TemporalOrderBpttBaseline, DEFAULT_TEMPORAL_BPTT_BETA};

    #[test]
    fn canonical_c1_hash_remains_bit_identical_and_opt_in_switches_hash_distinctly() {
        assert_eq!(Config::c1_default().hash_string(), "c1-118207fbc3eaba53");
        assert!(!Config::c1_default().is_temporal_decomp_protocol());
        assert!(!Config::c1_default().has_decoupled_factor_overrides());

        let base = Config::c1_temporal_decomp_quick();
        assert_eq!(base.protocol_version(), C1_TEMPORAL_DECOMP_PROTOCOL_VERSION);

        // All 16 factor combinations must hash to 16 distinct config hashes.
        let mut hashes: Vec<String> = RungFactors::all_16_rungs()
            .into_iter()
            .map(|f| f.apply_to(&base).hash_string())
            .collect();
        hashes.sort();
        hashes.dedup();
        assert_eq!(
            hashes.len(),
            16,
            "all 16 F1..F4 rungs must have unique hashes"
        );

        // All 4 TEMPORAL_DIFFICULTIES rungs must hash distinctly.
        let mut diff_hashes: Vec<String> = TEMPORAL_DIFFICULTIES
            .into_iter()
            .map(|d| base.clone().with_temporal_difficulty(d).hash_string())
            .collect();
        diff_hashes.sort();
        diff_hashes.dedup();
        assert_eq!(diff_hashes.len(), 4);
    }

    #[test]
    fn decoupled_f1_f2_f3_f4_execute_independently_on_live_engine() {
        let base = Config::c1_temporal_decomp_quick();
        let split = TemporalOrderSplit::generate_with_rate_accessibility(
            16,
            16,
            TEMPORAL_DIFFICULTIES[0],
            77,
            RateAccessibility::Immune,
        )
        .unwrap();

        let live = run_temporal_order_rung_seed(
            &RungFactors::live_pole().apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );
        let f1_only = run_temporal_order_rung_seed(
            &RungFactors::from_mask(0b0001).apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );
        let f2_only = run_temporal_order_rung_seed(
            &RungFactors::from_mask(0b0010).apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );
        let f3_only = run_temporal_order_rung_seed(
            &RungFactors::from_mask(0b0100).apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );
        let f4_only = run_temporal_order_rung_seed(
            &RungFactors::from_mask(0b1000).apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );

        // GC3 determinism: re-running live pole with the same seed is bit-identical.
        let live_replay = run_temporal_order_rung_seed(
            &RungFactors::live_pole().apply_to(&base),
            77,
            &split.train,
            &split.test,
            1,
        );
        assert_eq!(live, live_replay);

        // F4 AllUnits must bypass k-WTA and log higher activity sparsity than HardKwta.
        assert!(
            f4_only.activity_sparsity > live.activity_sparsity,
            "AllUnits sparsity ({}) should exceed HardKwta sparsity ({})",
            f4_only.activity_sparsity,
            live.activity_sparsity
        );
        // F1, F2, F3, F4 all produce valid finite diagnostics and non-zero nnz.
        for outcome in [&live, &f1_only, &f2_only, &f3_only, &f4_only] {
            assert!(outcome.nnz > 0);
            assert!(outcome.activity_sparsity.is_finite());
            assert!((0.0..=1.0).contains(&outcome.activity_sparsity));
            assert!((0.0..=1.0).contains(&outcome.credit_coverage));
            assert!((0.0..=1.0).contains(&outcome.eligibility_survival));
        }
    }

    #[test]
    fn multichannel_32_input_and_4_class_readout_no_clamping_or_panics() {
        let split = TemporalOrderSplit::generate_with_rate_accessibility(
            16,
            16,
            TEMPORAL_DIFFICULTIES[2],
            123,
            RateAccessibility::Immune,
        )
        .unwrap();

        // Confirm encoded spikes span channels >= 2 up to 31 (no `min(1)` clamp).
        let mut max_channel = 0u32;
        for ex in &split.train {
            for (_, cell) in encode_temporal_order_spikes(ex, TEMPORAL_FRAME_STRIDE) {
                assert!((cell as usize) < TEMPORAL_ORDER_N_IN);
                max_channel = max_channel.max(cell);
            }
        }
        assert!(
            max_channel >= 8,
            "expected distractor/motif channels >= 8, got max {max_channel}"
        );

        // Confirm dense pole (all 4 switches on) runs 32-in / 4-class without panics.
        let cfg = RungFactors::dense_pole().apply_to(&Config::c1_temporal_decomp_quick());
        let outcome = run_temporal_order_rung_seed(&cfg, 123, &split.train, &split.test, 1);
        assert!((0.0..=1.0).contains(&outcome.accuracy));
        assert!(outcome.nnz > 0);
    }

    #[test]
    fn time_shuffle_negative_control_scores_near_chance() {
        let cfg = RungFactors::dense_pole().apply_to(&Config::c1_temporal_decomp_quick());
        let mut shuf_accs = Vec::new();
        for seed in 10..20u64 {
            let split = TemporalOrderSplit::generate_with_rate_accessibility(
                16,
                32,
                TEMPORAL_DIFFICULTIES[0],
                seed,
                RateAccessibility::Immune,
            )
            .unwrap();
            let out = run_temporal_order_rung_seed(&cfg, seed, &split.train, &split.test, 1);
            shuf_accs.push(out.time_shuffle_accuracy);
        }
        let mean_shuf = MultiSeedStats::from_samples(&shuf_accs).mean;
        assert!(
            (mean_shuf - TEMPORAL_ORDER_CHANCE).abs() < 0.15,
            "time_shuffle negative control should score near chance (0.25), got {mean_shuf:.4}"
        );
    }

    #[test]
    fn matched_4class_bptt_baseline_runs_on_identical_frozen_splits() {
        let base = Config::c1_temporal_decomp_quick();
        let split = TemporalOrderSplit::generate_with_rate_accessibility(
            16,
            16,
            TEMPORAL_DIFFICULTIES[0],
            55,
            RateAccessibility::Immune,
        )
        .unwrap();
        let live_out = run_temporal_order_rung_seed(&base, 55, &split.train, &split.test, 1);
        let dense_train = temporal_order_to_dense_examples(&split.train);
        let dense_test = temporal_order_to_dense_examples(&split.test);

        let mut bptt = TemporalOrderBpttBaseline::new(
            base.n_hidden,
            0.05,
            DEFAULT_TEMPORAL_BPTT_BETA,
            Some(live_out.nnz),
            55,
        );
        assert_eq!(
            bptt.parameter_count(),
            live_out.nnz.min(bptt.parameter_count())
        );
        let report = bptt.train_and_evaluate(3, &dense_train, &dense_test);
        assert!((0.0..=1.0).contains(&report.accuracy));
        assert!(report.loss.is_finite());
    }

    #[test]
    fn shapley_attributions_satisfy_efficiency_and_clause_gating() {
        // Additive synthetic lattice where F1=+0.20, F2=+0.10, F3=+0.08, F4=+0.07,
        // live_pole=0.35, dense_pole=0.80 (inside T-4 band [0.70, 0.90]).
        let effects = [0.20f32, 0.10, 0.08, 0.07];
        let mut means = [0.0f32; 16];
        for (mask, slot) in means.iter_mut().enumerate() {
            let mut v = 0.35f32;
            for (i, &e) in effects.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    v += e;
                }
            }
            *slot = v;
        }
        let phi = shapley_attributions(&means);
        for (i, &e) in effects.iter().enumerate() {
            assert!((phi[i] - e).abs() < 1e-5, "Shapley mismatch for F{}", i + 1);
        }
        let sum_phi: f32 = phi.iter().sum();
        assert!((sum_phi - (means[15] - means[0])).abs() < 1e-5);

        let seed_accs: [Vec<f32>; 16] = std::array::from_fn(|m| vec![means[m]; 10]);
        match evaluate_clauses(&seed_accs) {
            DecompVerdict::Evaluated {
                t1_met,
                t2_met,
                t3_met,
                t4_met,
                ..
            } => {
                assert!(t1_met && t2_met && t3_met && t4_met);
            }
            other => panic!("expected Evaluated verdict, got {other:?}"),
        }

        // Saturated dense pole (> 0.90) must halt as NOT EVALUABLE under clause T-4.
        let saturated: [Vec<f32>; 16] = std::array::from_fn(|m| {
            if m == 15 {
                vec![0.96; 10]
            } else {
                vec![0.40; 10]
            }
        });
        assert!(matches!(
            evaluate_clauses(&saturated),
            DecompVerdict::NotEvaluable(NotEvaluableReason::T4GateMissed { .. })
        ));

        // Chance-collapsed live pole + knockouts must halt as NOT EVALUABLE.
        let collapsed: [Vec<f32>; 16] = std::array::from_fn(|m| {
            if m == 15 {
                vec![0.80; 10]
            } else {
                vec![0.25; 10]
            }
        });
        assert!(matches!(
            evaluate_clauses(&collapsed),
            DecompVerdict::NotEvaluable(NotEvaluableReason::LivePoleChanceCollapse { .. })
        ));
    }
}
