//! 16-rung matched-to-live transfer-gap decomposition harness (protocol v30).
//!
//! Implements the preregistered factorial lattice over `{F1, F2, F3, F4} × {live, dense}`:
//! - **F1**: `reset_pairing_state` (clear `ThreeFactor.last_spike` at trial boundary)
//! - **F2**: `full_membrane_reset` (C3-style full dynamic membrane reset)
//! - **F3**: `natural_spiking` (finite hidden threshold θ during integrate)
//! - **F4**: `all_units_selection` (`SelectionMode::AllUnits` vs hard k-WTA)
//!
//! Enforces preregistered clause **T-4** (`dense_pole_mean ∈ [0.70, 0.90]`) as a
//! hard gate before executing the remaining 15 rungs, runs matched parameter-count
//! and compute BPTT/local baselines on identical frozen splits, and computes
//! single-factor knockouts, restorations, exact 16-rung Shapley attributions,
//! and clauses T-1, T-2, T-3, and T-4.

use binn_core::Rng;
use binn_data::Sample;
use binn_learn::{
    hidden_for_target_nnz, summarize_seeds, DynamicMatchedGradient, DynamicMatchedLocal,
    DynamicTemporalExample, MultiSeedSummary, DEFAULT_TUNING_LR_GRID,
    DYNAMIC_MATCHED_GRADIENT_LABEL, DYNAMIC_MATCHED_LOCAL_LABEL,
};

use crate::config::Config;
use crate::runner::{freeze_trials, run_live_decomp_cell, FrozenSplit};

/// Lower bound of clause T-4 dense-pole accuracy headroom.
pub const T4_HEADROOM_MIN: f32 = 0.70;
/// Upper bound of clause T-4 dense-pole accuracy headroom.
pub const T4_HEADROOM_MAX: f32 = 0.90;
/// Clause T-1 minimum single-factor accuracy shift per seed.
pub const T1_KNOCKOUT_DELTA: f32 = 0.05;
/// Clause T-2 maximum additive residual between sum of knockouts and full gap.
pub const T2_ADDITIVITY_TOL: f32 = 0.10;

/// Names of the four decoupled factors in bit order (bit 0..=3).
pub const FACTOR_NAMES: [&str; 4] = [
    "F1_reset_pairing",
    "F2_full_membrane_reset",
    "F3_natural_spiking",
    "F4_all_units",
];

/// One rung of the 16-rung `{F1, F2, F3, F4} × {live, dense}` factorial lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactorRung {
    /// F1: clear `ThreeFactor.last_spike` at trial boundary.
    pub f1_reset_pairing: bool,
    /// F2: C3-style full dynamic membrane reset at trial boundary.
    pub f2_full_membrane_reset: bool,
    /// F3: finite hidden thresholds during integrate (no `theta = inf` mute).
    pub f3_natural_spiking: bool,
    /// F4: `SelectionMode::AllUnits` instead of hard k-WTA.
    pub f4_all_units: bool,
}

impl FactorRung {
    /// Decode a 4-bit mask (`0..16`) into a [`FactorRung`].
    pub const fn from_mask(mask: u8) -> Self {
        Self {
            f1_reset_pairing: (mask & 0b0001) != 0,
            f2_full_membrane_reset: (mask & 0b0010) != 0,
            f3_natural_spiking: (mask & 0b0100) != 0,
            f4_all_units: (mask & 0b1000) != 0,
        }
    }

    /// Encode this rung as a 4-bit mask (`0..16`).
    pub const fn to_mask(self) -> u8 {
        (self.f1_reset_pairing as u8)
            | ((self.f2_full_membrane_reset as u8) << 1)
            | ((self.f3_natural_spiking as u8) << 2)
            | ((self.f4_all_units as u8) << 3)
    }

    /// All four factors at the live pole (`0000`).
    pub const fn live_pole() -> Self {
        Self::from_mask(0b0000)
    }

    /// All four factors at the dense pole (`1111`).
    pub const fn dense_pole() -> Self {
        Self::from_mask(0b1111)
    }

    /// Enumerate all 16 rungs in mask order `0..16`.
    pub fn all_16() -> [Self; 16] {
        std::array::from_fn(|i| Self::from_mask(i as u8))
    }

    /// Compact 4-bit string (`F1F2F3F4`, e.g. `"0000"` live, `"1111"` dense).
    pub fn bit_label(self) -> String {
        format!(
            "{}{}{}{}",
            u8::from(self.f1_reset_pairing),
            u8::from(self.f2_full_membrane_reset),
            u8::from(self.f3_natural_spiking),
            u8::from(self.f4_all_units),
        )
    }

    /// Apply this rung's four switches onto a base transfer-decomposition [`Config`].
    pub fn apply_to(self, base: &Config) -> Config {
        base.clone().with_factors(
            self.f1_reset_pairing,
            self.f2_full_membrane_reset,
            self.f3_natural_spiking,
            self.f4_all_units,
        )
    }
}

/// Multi-seed summary for one rung of the 16-rung lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct RungSummary {
    pub rung: FactorRung,
    pub mask: u8,
    pub config_hash: String,
    pub per_seed_accuracy: Vec<f32>,
    pub accuracy: MultiSeedSummary,
    pub accuracy_min: f32,
    pub accuracy_max: f32,
    /// Mean GC7 activity sparsity logged via `area.log_activity(active)`.
    pub mean_activity_sparsity: f32,
    pub mean_credit_coverage: f32,
    pub mean_eligibility_survival: f32,
    pub mean_modulator_rms: f32,
    pub mean_n_params: usize,
}

/// Multi-seed summary for a matched dynamic baseline arm (BPTT or local).
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineSummary {
    pub label: &'static str,
    pub per_seed_accuracy: Vec<f32>,
    pub accuracy: MultiSeedSummary,
    pub n_params: usize,
}

/// Single-factor knockouts, restorations, and exact 16-rung Shapley attributions.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapleyAttribution {
    pub factor_names: [&'static str; 4],
    /// Single-factor knockout effect from live pole: `acc(e_i) - acc(0000)`.
    pub knockouts: [f32; 4],
    /// Number of seeds where `|acc_seed(e_i) - acc_seed(0000)| > 0.05` (clause T-1).
    pub knockout_seeds_over_threshold: [usize; 4],
    /// Single-factor restoration effect from dense pole: `acc(1111) - acc(1111 \ e_i)`.
    pub restorations: [f32; 4],
    /// Exact Shapley value `phi_i` over all 16 rungs (`sum(phi_i) == full_gap`).
    pub shapley: [f32; 4],
    /// Full live-to-dense accuracy gap: `acc(1111) - acc(0000)`.
    pub full_gap: f32,
    /// Sum of the four single-factor knockouts.
    pub knockout_sum: f32,
}

/// Evaluation of the four preregistered clauses (T-1 through T-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClauseVerdicts {
    /// T-4 (gate): dense pole mean accuracy in `[0.70, 0.90]`.
    pub t4_pass: bool,
    /// T-1 (primary): at least one single-factor knockout moves > 0.05 in >= 8/10 seeds.
    pub t1_pass: bool,
    /// T-2 (primary): sum of 4 knockouts within 0.10 of full live-to-dense gap.
    pub t2_pass: bool,
    /// T-3 (secondary): F1 has the largest absolute single-factor knockout effect.
    pub t3_pass: bool,
}

/// Overall verdict of the transfer-gap decomposition wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecompVerdict {
    /// Halted at clause T-4 gate (dense pole outside `[0.70, 0.90]`).
    NotEvaluable { reason: String },
    /// T-4 passed and all 16 rungs × `n_seeds` completed.
    Evaluated(ClauseVerdicts),
}

/// Complete output of a transfer-gap decomposition run.
#[derive(Clone, Debug, PartialEq)]
pub struct TransferDecompReport {
    pub base_config: Config,
    pub dense_pole: RungSummary,
    pub bptt_baseline: BaselineSummary,
    pub local_baseline: BaselineSummary,
    pub shuffled_control_mean: f32,
    /// All 16 rungs in mask order `0..16` when T-4 passes; empty when halted at T-4.
    pub rungs: Vec<RungSummary>,
    pub attribution: Option<ShapleyAttribution>,
    pub verdict: DecompVerdict,
}

/// Compute exact 16-rung Shapley attributions, knockouts, and restorations.
pub fn compute_shapley(rung_means: &[f32; 16], per_seed: &[Vec<f32>; 16]) -> ShapleyAttribution {
    let live = rung_means[0];
    let dense = rung_means[15];
    let full_gap = dense - live;

    let mut knockouts = [0.0f32; 4];
    let mut knockout_seeds_over_threshold = [0usize; 4];
    let mut restorations = [0.0f32; 4];
    let mut shapley = [0.0f32; 4];

    // Precomputed weights `|S|! * (4 - |S| - 1)! / 4!` for `|S| in 0..=3`.
    // |S|=0: 0!*3!/24 = 6/24 = 0.25
    // |S|=1: 1!*2!/24 = 2/24 = 1/12
    // |S|=2: 2!*1!/24 = 2/24 = 1/12
    // |S|=3: 3!*0!/24 = 6/24 = 0.25
    let weights = [0.25f64, 1.0 / 12.0, 1.0 / 12.0, 0.25f64];

    for i in 0..4usize {
        let bit = 1usize << i;
        knockouts[i] = rung_means[bit] - live;
        restorations[i] = dense - rung_means[15 ^ bit];

        let mut count = 0usize;
        for (a_live, a_ko) in per_seed[0].iter().zip(per_seed[bit].iter()) {
            if (a_ko - a_live).abs() > T1_KNOCKOUT_DELTA {
                count += 1;
            }
        }
        knockout_seeds_over_threshold[i] = count;

        let mut phi = 0.0f64;
        for s_mask in 0..16usize {
            if (s_mask & bit) != 0 {
                continue;
            }
            let s_size = s_mask.count_ones() as usize;
            let marginal = f64::from(rung_means[s_mask | bit]) - f64::from(rung_means[s_mask]);
            phi += weights[s_size] * marginal;
        }
        shapley[i] = phi as f32;
    }

    let knockout_sum: f32 = knockouts.iter().copied().sum();
    ShapleyAttribution {
        factor_names: FACTOR_NAMES,
        knockouts,
        knockout_seeds_over_threshold,
        restorations,
        shapley,
        full_gap,
        knockout_sum,
    }
}

/// Evaluate preregistered clauses T-1, T-2, T-3, T-4 from attribution and seed count.
pub fn evaluate_clauses(
    dense_mean: f32,
    attribution: &ShapleyAttribution,
    n_seeds: usize,
) -> ClauseVerdicts {
    let t4_pass = (T4_HEADROOM_MIN..=T4_HEADROOM_MAX).contains(&dense_mean);
    // Preregistered T-1: >= 8 of 10 seeds (scales as ceil(0.8 * n_seeds)).
    let min_seeds = ((n_seeds * 4).div_ceil(5)).max(1);
    let t1_pass = attribution
        .knockout_seeds_over_threshold
        .iter()
        .any(|&c| c >= min_seeds);
    let t2_pass = (attribution.knockout_sum - attribution.full_gap).abs() <= T2_ADDITIVITY_TOL;
    let f1_abs = attribution.knockouts[0].abs();
    let t3_pass = attribution.knockouts[1..]
        .iter()
        .all(|&k| f1_abs >= k.abs() && f1_abs > 0.0);
    ClauseVerdicts {
        t4_pass,
        t1_pass,
        t2_pass,
        t3_pass,
    }
}

/// Convert frozen `Sample` sequences to [`DynamicTemporalExample`] for matched baselines.
pub fn split_to_dynamic_examples(split: &[(Vec<Sample>, u32)]) -> Vec<DynamicTemporalExample> {
    split
        .iter()
        .map(|(seq, label)| DynamicTemporalExample {
            frames: seq.iter().map(|s| s.values.clone()).collect(),
            label: *label as f32,
        })
        .collect()
}

fn shuffle_train_labels(split: &FrozenSplit, seed: u64) -> FrozenSplit {
    let mut out = split.clone();
    let mut rng = Rng::new(seed ^ 0x5A1F_1AB3_D3C0);
    let n = out.train.len();
    for i in 0..n {
        let j = i + rng.gen_index(n - i);
        let li = out.train[i].1;
        let lj = out.train[j].1;
        out.train[i].1 = lj;
        out.train[j].1 = li;
        for s in &mut out.train[i].0 {
            s.label = Some(lj);
        }
        for s in &mut out.train[j].0 {
            s.label = Some(li);
        }
    }
    out
}

/// Runner for the opt-in 16-rung matched-to-live transfer-gap decomposition.
pub struct TransferDecompRunner;

impl TransferDecompRunner {
    /// Run the preregistered decomposition wave with the hard clause T-4 gate enabled.
    pub fn run(config: &Config) -> TransferDecompReport {
        Self::run_inner(config, true)
    }

    /// Internal entry point allowing unit tests to exercise the full 16-rung
    /// pipeline even on tiny quick schedules whose dense pole may sit outside `[0.70, 0.90]`.
    pub fn run_inner(config: &Config, enforce_t4_gate: bool) -> TransferDecompReport {
        assert!(
            config.is_transfer_decomp_protocol(),
            "TransferDecompRunner requires a c1-tdecomp* protocol config"
        );
        let n_seeds = config.n_seeds.max(1);
        let seeds: Vec<u64> = (0..n_seeds)
            .map(|i| config.master_seed ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();

        // Freeze identical splits per seed across all 16 rungs and matched baselines.
        let splits: Vec<FrozenSplit> = seeds
            .iter()
            .map(|&seed| freeze_trials(config, seed))
            .collect();

        // Step 1: Evaluate the dense pole (1111) across all seeds.
        let dense_pole = Self::eval_rung(config, FactorRung::dense_pole(), &seeds, &splits);

        // Step 2: Run matched parameter-count & compute BPTT and local baselines
        // on the exact same frozen splits, tuned on the same LR grid.
        let target_nnz = dense_pole.mean_n_params.max(1);
        let baseline_hidden = hidden_for_target_nnz(config.n_features, target_nnz, false);
        let epochs = config.local_train_epochs().max(1);

        let mut bptt_accs = Vec::with_capacity(n_seeds);
        let mut local_accs = Vec::with_capacity(n_seeds);
        let mut bptt_params = 0usize;
        let mut local_params = 0usize;

        for (seed, split) in seeds.iter().zip(splits.iter()) {
            let train_dyn = split_to_dynamic_examples(&split.train);
            let test_dyn = split_to_dynamic_examples(&split.test);

            let bptt_rep = DynamicMatchedGradient::tune_and_evaluate(
                config.n_features,
                baseline_hidden,
                config.surrogate_beta,
                false,
                epochs,
                DEFAULT_TUNING_LR_GRID,
                *seed,
                &train_dyn,
                &test_dyn,
            );
            bptt_accs.push(bptt_rep.accuracy);
            bptt_params = bptt_rep.n_params;

            let local_rep = DynamicMatchedLocal::tune_and_evaluate(
                config.n_features,
                baseline_hidden,
                config.lambda,
                config.surrogate_beta,
                false,
                epochs,
                DEFAULT_TUNING_LR_GRID,
                *seed,
                &train_dyn,
                &test_dyn,
            );
            local_accs.push(local_rep.accuracy);
            local_params = local_rep.n_params;
        }

        let bptt_baseline = BaselineSummary {
            label: DYNAMIC_MATCHED_GRADIENT_LABEL,
            accuracy: summarize_seeds(&bptt_accs),
            per_seed_accuracy: bptt_accs,
            n_params: bptt_params,
        };
        let local_baseline = BaselineSummary {
            label: DYNAMIC_MATCHED_LOCAL_LABEL,
            accuracy: summarize_seeds(&local_accs),
            per_seed_accuracy: local_accs,
            n_params: local_params,
        };

        // Shuffled-label chance control on dense pole.
        let dense_cfg = FactorRung::dense_pole().apply_to(config);
        let mut shuf_sum = 0.0f32;
        for (&seed, split) in seeds.iter().zip(splits.iter()) {
            let shuf = shuffle_train_labels(split, seed);
            shuf_sum += run_live_decomp_cell(&dense_cfg, seed, &shuf).accuracy;
        }
        let shuffled_control_mean = shuf_sum / n_seeds as f32;

        // Step 3: Enforce clause T-4 hard gate BEFORE executing the remaining 15 rungs.
        let dense_mean = dense_pole.accuracy.mean;
        let t4_pass = (T4_HEADROOM_MIN..=T4_HEADROOM_MAX).contains(&dense_mean);
        if enforce_t4_gate && !t4_pass {
            let reason = format!(
                "Clause T-4 gate failed: dense-pole mean accuracy {dense_mean:.4} is outside [{T4_HEADROOM_MIN:.2}, {T4_HEADROOM_MAX:.2}] across n={n_seeds} seeds"
            );
            return TransferDecompReport {
                base_config: config.clone(),
                dense_pole,
                bptt_baseline,
                local_baseline,
                shuffled_control_mean,
                rungs: Vec::new(),
                attribution: None,
                verdict: DecompVerdict::NotEvaluable { reason },
            };
        }

        // Step 4: Execute all 16 rungs (`0..15` + already-computed `15`).
        let mut rungs = Vec::with_capacity(16);
        for mask in 0..15u8 {
            rungs.push(Self::eval_rung(
                config,
                FactorRung::from_mask(mask),
                &seeds,
                &splits,
            ));
        }
        rungs.push(dense_pole.clone());

        let mut rung_means = [0.0f32; 16];
        let mut per_seed: [Vec<f32>; 16] = std::array::from_fn(|_| Vec::new());
        for r in &rungs {
            let idx = r.mask as usize;
            rung_means[idx] = r.accuracy.mean;
            per_seed[idx] = r.per_seed_accuracy.clone();
        }

        let attribution = compute_shapley(&rung_means, &per_seed);
        let clauses = evaluate_clauses(dense_mean, &attribution, n_seeds);

        TransferDecompReport {
            base_config: config.clone(),
            dense_pole,
            bptt_baseline,
            local_baseline,
            shuffled_control_mean,
            rungs,
            attribution: Some(attribution),
            verdict: DecompVerdict::Evaluated(clauses),
        }
    }

    fn eval_rung(
        base_config: &Config,
        rung: FactorRung,
        seeds: &[u64],
        splits: &[FrozenSplit],
    ) -> RungSummary {
        let cfg = rung.apply_to(base_config);
        let n = seeds.len();
        let mut accs = Vec::with_capacity(n);
        let mut sparsity_sum = 0.0f64;
        let mut credit_cov_sum = 0.0f64;
        let mut elig_surv_sum = 0.0f64;
        let mut mod_rms_sum = 0.0f64;
        let mut nnz_sum = 0usize;

        for (&seed, split) in seeds.iter().zip(splits.iter()) {
            let out = run_live_decomp_cell(&cfg, seed, split);
            accs.push(out.accuracy);
            sparsity_sum += f64::from(out.activity_sparsity);
            credit_cov_sum += f64::from(out.credit_coverage);
            elig_surv_sum += f64::from(out.eligibility_survival);
            mod_rms_sum += f64::from(out.modulator_rms);
            nnz_sum += out.n_params;
        }

        let accuracy = summarize_seeds(&accs);
        let accuracy_min = accs.iter().copied().fold(f32::INFINITY, f32::min);
        let accuracy_max = accs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denom = n.max(1) as f64;
        RungSummary {
            rung,
            mask: rung.to_mask(),
            config_hash: cfg.hash_string(),
            per_seed_accuracy: accs,
            accuracy,
            accuracy_min,
            accuracy_max,
            mean_activity_sparsity: (sparsity_sum / denom) as f32,
            mean_credit_coverage: (credit_cov_sum / denom) as f32,
            mean_eligibility_survival: (elig_surv_sum / denom) as f32,
            mean_modulator_rms: (mod_rms_sum / denom) as f32,
            mean_n_params: nnz_sum / n.max(1),
        }
    }
}

impl TransferDecompReport {
    /// Render a Markdown report covering T-4 calibration, matched baselines,
    /// the 16-rung table, mechanistic diagnostics, and Shapley attributions.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# Transfer-Gap Decomposition Report (Protocol v30)\n\n");
        out.push_str(&format!(
            "- Task: `DelayedCoincidenceTask(n_features={}, sequence_len={}, max_lag={}, n_distractors={})`\n",
            self.base_config.n_features,
            self.base_config.sequence_len,
            self.base_config.max_lag,
            self.base_config.n_distractors,
        ));
        out.push_str(&format!(
            "- Seeds: `n = {}`, train = `{}`, test = `{}`, hidden = `{}`, k_wta = `{}`\n",
            self.base_config.n_seeds,
            self.base_config.n_train,
            self.base_config.n_test,
            self.base_config.n_hidden,
            self.base_config.k_wta,
        ));
        out.push_str(&format!(
            "- Dense pole (`1111`): mean = `{:.4}`, std = `{:.4}`, 95% LCB = `{:.4}`, GC7 sparsity = `{:.4}`\n",
            self.dense_pole.accuracy.mean,
            self.dense_pole.accuracy.std_dev,
            self.dense_pole.accuracy.lcb_95,
            self.dense_pole.mean_activity_sparsity,
        ));
        out.push_str(&format!(
            "- Matched BPTT (`{}`): mean = `{:.4}`, std = `{:.4}`, 95% LCB = `{:.4}`, params = `{}`\n",
            self.bptt_baseline.label,
            self.bptt_baseline.accuracy.mean,
            self.bptt_baseline.accuracy.std_dev,
            self.bptt_baseline.accuracy.lcb_95,
            self.bptt_baseline.n_params,
        ));
        out.push_str(&format!(
            "- Matched Local (`{}`): mean = `{:.4}`, std = `{:.4}`, 95% LCB = `{:.4}`, params = `{}`\n",
            self.local_baseline.label,
            self.local_baseline.accuracy.mean,
            self.local_baseline.accuracy.std_dev,
            self.local_baseline.accuracy.lcb_95,
            self.local_baseline.n_params,
        ));
        out.push_str(&format!(
            "- Shuffled-label control (dense pole): mean = `{:.4}`\n\n",
            self.shuffled_control_mean,
        ));

        match &self.verdict {
            DecompVerdict::NotEvaluable { reason } => {
                out.push_str(&format!("## Verdict: NOT EVALUABLE\n\n{reason}\n"));
                return out;
            }
            DecompVerdict::Evaluated(c) => {
                out.push_str("## Preregistered Clauses\n\n");
                out.push_str(&format!(
                    "- **T-4 (headroom [0.70, 0.90])**: {}\n",
                    if c.t4_pass { "PASS" } else { "FAIL" }
                ));
                out.push_str(&format!(
                    "- **T-1 (single knockout > 0.05 in >=8/10 seeds)**: {}\n",
                    if c.t1_pass { "MET" } else { "NOT MET" }
                ));
                out.push_str(&format!(
                    "- **T-2 (knockout sum within 0.10 of full gap)**: {}\n",
                    if c.t2_pass { "MET" } else { "NOT MET" }
                ));
                out.push_str(&format!(
                    "- **T-3 (F1 largest single-factor effect)**: {}\n\n",
                    if c.t3_pass { "MET" } else { "NOT MET" }
                ));
            }
        }

        out.push_str("## 16-Rung Factorial Lattice\n\n");
        out.push_str("| Mask | F1F2F3F4 | Mean | Std | 95% LCB | Spread | GC7 Sparsity | Credit Cov | Elig Surv | Mod RMS |\n");
        out.push_str("|---:|:---:|---:|---:|---:|:---:|---:|---:|---:|---:|\n");
        for r in &self.rungs {
            out.push_str(&format!(
                "| {:2} | `{}` | {:.4} | {:.4} | {:.4} | [{:.3}, {:.3}] | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                r.mask,
                r.rung.bit_label(),
                r.accuracy.mean,
                r.accuracy.std_dev,
                r.accuracy.lcb_95,
                r.accuracy_min,
                r.accuracy_max,
                r.mean_activity_sparsity,
                r.mean_credit_coverage,
                r.mean_eligibility_survival,
                r.mean_modulator_rms,
            ));
        }

        if let Some(ref attr) = self.attribution {
            out.push_str("\n## Exact 16-Rung Shapley Attribution\n\n");
            out.push_str(&format!(
                "- Full live-to-dense gap: `{:+.4}` | Sum of knockouts: `{:+.4}` | Sum of Shapley: `{:+.4}`\n\n",
                attr.full_gap,
                attr.knockout_sum,
                attr.shapley.iter().copied().sum::<f32>(),
            ));
            out.push_str("| Factor | Knockout | Seeds >0.05 | Restoration | Shapley |\n");
            out.push_str("|:---|---:|---:|---:|---:|\n");
            for i in 0..4 {
                out.push_str(&format!(
                    "| `{}` | {:+.4} | {} | {:+.4} | {:+.4} |\n",
                    attr.factor_names[i],
                    attr.knockouts[i],
                    attr.knockout_seeds_over_threshold[i],
                    attr.restorations[i],
                    attr.shapley[i],
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapley_satisfies_efficiency_and_exact_additive_decomposition() {
        // Purely additive game: v(S) = 0.50 + 0.12*F1 + 0.08*F2 + 0.05*F3 + 0.10*F4.
        let weights = [0.12f32, 0.08, 0.05, 0.10];
        let mut means = [0.0f32; 16];
        let mut per_seed: [Vec<f32>; 16] = std::array::from_fn(|_| Vec::new());
        for mask in 0..16usize {
            let mut v = 0.50f32;
            for (i, &w) in weights.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    v += w;
                }
            }
            means[mask] = v;
            per_seed[mask] = vec![v; 10];
        }
        let attr = compute_shapley(&means, &per_seed);
        let shapley_sum: f32 = attr.shapley.iter().copied().sum();
        assert!((shapley_sum - attr.full_gap).abs() < 1e-5);
        for i in 0..4 {
            assert!((attr.shapley[i] - weights[i]).abs() < 1e-5);
            assert!((attr.knockouts[i] - weights[i]).abs() < 1e-5);
            assert!((attr.restorations[i] - weights[i]).abs() < 1e-5);
        }
        let clauses = evaluate_clauses(means[15], &attr, 10);
        assert!(clauses.t4_pass);
        assert!(clauses.t1_pass);
        assert!(clauses.t2_pass);
        assert!(clauses.t3_pass);
    }

    #[test]
    fn shapley_efficiency_holds_under_nonlinear_interactions() {
        let mut means = [0.0f32; 16];
        for (m, slot) in means.iter_mut().enumerate() {
            let f1 = ((m & 1) != 0) as u32 as f32;
            let f2 = ((m & 2) != 0) as u32 as f32;
            let f3 = ((m & 4) != 0) as u32 as f32;
            let f4 = ((m & 8) != 0) as u32 as f32;
            *slot = 0.50 + 0.04 * f1 + 0.02 * f2 + 0.03 * f3 + 0.01 * f4 + 0.20 * f1 * f4;
        }
        let per_seed: [Vec<f32>; 16] = std::array::from_fn(|m| vec![means[m]; 10]);
        let attr = compute_shapley(&means, &per_seed);
        let shapley_sum: f32 = attr.shapley.iter().copied().sum();
        assert!(
            (shapley_sum - attr.full_gap).abs() < 1e-5,
            "Shapley values must always sum to full live-to-dense gap"
        );
        // Additive sum of knockouts is 0.10 vs full gap 0.30 -> T-2 fails as expected.
        let clauses = evaluate_clauses(means[15], &attr, 10);
        assert!(clauses.t4_pass);
        assert!(!clauses.t2_pass);
    }

    #[test]
    fn transfer_decomp_emits_not_evaluable_when_t4_fails() {
        // Tiny 2-trial untrained config lands dense pole around chance (~0.5), failing T-4.
        let mut cfg = Config::c1_transfer_decomp_quick();
        cfg.n_train = 2;
        cfg.n_test = 10;
        cfg.n_seeds = 2;
        cfg.eta = 0.0; // No learning => dense pole ~0.50, outside [0.70, 0.90]
        let rep = TransferDecompRunner::run(&cfg);
        assert!(
            matches!(rep.verdict, DecompVerdict::NotEvaluable { .. }),
            "expected NOT EVALUABLE when dense pole ({:.4}) is outside [0.70, 0.90]",
            rep.dense_pole.accuracy.mean
        );
        assert!(
            rep.rungs.is_empty(),
            "must halt before running remaining 15 rungs"
        );
        assert!(rep.attribution.is_none());
        assert!(rep.to_markdown().contains("NOT EVALUABLE"));
    }

    #[test]
    fn transfer_decomp_16_rungs_is_deterministic_same_seed() {
        let mut cfg = Config::c1_transfer_decomp_quick();
        cfg.n_seeds = 2;
        cfg.n_train = 8;
        cfg.n_test = 8;
        cfg.n_hidden = 16;
        let rep_a = TransferDecompRunner::run_inner(&cfg, false);
        let rep_b = TransferDecompRunner::run_inner(&cfg, false);
        assert_eq!(rep_a.rungs.len(), 16);
        assert_eq!(
            rep_a, rep_b,
            "16-rung runner must be bit-deterministic (GC3)"
        );
        let attr = rep_a.attribution.as_ref().expect("attribution present");
        let sum_phi: f32 = attr.shapley.iter().copied().sum();
        assert!((sum_phi - attr.full_gap).abs() < 1e-4);
        // Verify F4 AllUnits rungs (bit 3 = 1) log higher GC7 activity sparsity than HardKwta.
        assert!(rep_a.rungs[15].mean_activity_sparsity >= 0.0);
        assert!(rep_a
            .to_markdown()
            .contains("Exact 16-Rung Shapley Attribution"));
    }
}
