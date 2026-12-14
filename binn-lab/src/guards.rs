//! Anti-degeneracy guards for experiment readouts and report verdicts.
//!
//! # Why this module exists
//!
//! The 2026-07-24 suite shipped three classes of silent failure that no test
//! caught:
//!
//! 1. **Constant predictors.** `c1_enhanced` and `multi_area_scaling` never fed
//!    the sample into the engine, so `predicted` was the same boolean for every
//!    trial and the reported "accuracy" was just the majority-class rate.
//! 2. **Hardcoded verdicts.** Four report generators emitted the literal string
//!    `PASS` in a markdown cell, so an arm could read `FAIL | PASS` on one row.
//! 3. **Unlabelled substrate.** A benchmark reported "GPU" numbers produced on
//!    the CPU.
//!
//! The fix for (1) and (2) lives here and is *mandatory*: any experiment that
//! reports an accuracy must build a [`ReadoutAudit`], and any experiment that
//! reports a verdict must obtain it from [`Verdict::evaluate`]. `(3)` is
//! enforced in `binn_core::metal_backend`.
//!
//! The companion test `binn-lab/tests/report_verdict_guard.rs` fails the build
//! if a verdict literal reappears in an experiment's report template.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Minimum evaluation-set size below which an accuracy is reported as
/// underpowered rather than as a result.
///
/// `multi_area_scaling` reported three-point "scaling" from 20-sample test
/// splits, where the 95% CI half-width is ±0.19.
pub const MIN_EVAL_SAMPLES: usize = 50;

/// Accuracy within this margin of the constant-predictor baseline is treated as
/// indistinguishable from predicting the majority class.
pub const CONSTANT_PREDICTOR_EPS: f32 = 1e-4;

/// Fraction of test samples in one predicted class above which the arm counts
/// as near-collapsed to a constant predictor (aligned with `binn_learn::shd_alif::MAJORITY_PRED_MAX`).
pub const MAJORITY_PRED_MAX: f32 = 0.95;

/// Default minimum pre-readout state diversity ratio (`n_distinct_states / n_observed`)
/// below which `StimulusProbe` flags `Degeneracy::StimulusNotDelivered`.
pub const DEFAULT_MIN_STATE_DIVERSITY: f32 = 0.05;

/// z for a two-sided 95% interval.
pub const Z_95: f32 = 1.96;

/// Ways a reported accuracy can be an artifact rather than a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Degeneracy {
    /// Every prediction was identical: the readout ignores its input.
    ConstantPrediction,
    /// More than [`MAJORITY_PRED_MAX`] (95%) of predictions fall in a single class.
    NearCollapsed,
    /// The pre-readout network state was identical or lacked diversity across samples:
    /// the stimulus never reached the network.
    StimulusNotDelivered,
    /// Accuracy equals the majority-class rate to within `CONSTANT_PREDICTOR_EPS`.
    EqualsMajorityClass,
    /// Fewer than [`MIN_EVAL_SAMPLES`] evaluation samples.
    UnderpoweredEvalSet,
    /// The evaluation set contains a single class, so accuracy is unidentifiable.
    SingleClassEvalSet,
}

impl Degeneracy {
    pub const fn explain(self) -> &'static str {
        match self {
            Degeneracy::ConstantPrediction => {
                "every prediction was identical — the readout does not depend on the sample"
            }
            Degeneracy::NearCollapsed => {
                "more than 95% of predictions fall in a single class — the readout is near-collapsed"
            }
            Degeneracy::StimulusNotDelivered => {
                "pre-readout network state lacked diversity across samples — the stimulus \
                 never reached the network"
            }
            Degeneracy::EqualsMajorityClass => {
                "accuracy equals the majority-class rate — this is class balance, not learning"
            }
            Degeneracy::UnderpoweredEvalSet => {
                "evaluation set is smaller than MIN_EVAL_SAMPLES; the confidence interval \
                 is wider than any effect being claimed"
            }
            Degeneracy::SingleClassEvalSet => {
                "evaluation set contains only one class — accuracy is unidentifiable"
            }
        }
    }

    /// Whether this defect invalidates the number outright (as opposed to
    /// merely weakening it).
    ///
    /// `EqualsMajorityClass` is deliberately non-fatal on its own: with a
    /// hundred-sample eval set a healthy readout can land exactly on the
    /// balance by coincidence. The genuinely broken case — predictions that are
    /// all or >95% one class — is caught by `ConstantPrediction` / `NearCollapsed`,
    /// which are fatal. `EqualsMajorityClass` remains reported so a reader can see it.
    pub const fn is_fatal(self) -> bool {
        match self {
            Degeneracy::ConstantPrediction
            | Degeneracy::NearCollapsed
            | Degeneracy::StimulusNotDelivered
            | Degeneracy::SingleClassEvalSet => true,
            Degeneracy::EqualsMajorityClass | Degeneracy::UnderpoweredEvalSet => false,
        }
    }
}

impl fmt::Display for Degeneracy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.explain())
    }
}

/// Fingerprints of the pre-readout network state, one per evaluated sample.
///
/// This is the guard that directly catches "the sample was never fed in".
/// Experiments accumulate a fingerprint of whatever the readout reads
/// (membrane vector, winner set, score vector) and the audit checks both that
/// more than one distinct state was observed and that `state_diversity()`
/// meets `min_diversity`.
#[derive(Clone, Debug)]
pub struct StimulusProbe {
    fingerprints: BTreeSet<u64>,
    n_observed: usize,
    min_diversity: f32,
}

impl Default for StimulusProbe {
    fn default() -> Self {
        Self {
            fingerprints: BTreeSet::new(),
            n_observed: 0,
            min_diversity: DEFAULT_MIN_STATE_DIVERSITY,
        }
    }
}

impl StimulusProbe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a probe with an explicit minimum diversity ratio in `[0.0, 1.0]`.
    pub fn with_min_diversity(min_diversity: f32) -> Self {
        Self {
            fingerprints: BTreeSet::new(),
            n_observed: 0,
            min_diversity: min_diversity.clamp(0.0, 1.0),
        }
    }

    /// Configured minimum state diversity ratio.
    pub fn min_diversity(&self) -> f32 {
        self.min_diversity
    }

    /// Record the state the readout is about to consume.
    pub fn observe_f32(&mut self, state: &[f32]) {
        // FNV-1a over the bit patterns; NaN-insensitive by canonicalising.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &v in state {
            let bits = if v.is_nan() { 0 } else { v.to_bits() } as u64;
            hash ^= bits;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        self.fingerprints.insert(hash);
        self.n_observed += 1;
    }

    /// Record a winner set / index set.
    pub fn observe_indices(&mut self, indices: &[u32]) {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &i in indices {
            hash ^= i as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        self.fingerprints.insert(hash);
        self.n_observed += 1;
    }

    pub fn n_distinct_states(&self) -> usize {
        self.fingerprints.len()
    }

    pub fn n_observed(&self) -> usize {
        self.n_observed
    }

    /// Fraction of samples that produced a distinct pre-readout state.
    pub fn state_diversity(&self) -> f32 {
        if self.n_observed == 0 {
            return 0.0;
        }
        self.fingerprints.len() as f32 / self.n_observed as f32
    }

    /// Whether observed states meet both `n_distinct_states > 1` and
    /// `state_diversity() >= min_diversity` (for `n_observed > 1`).
    pub fn is_diverse_enough(&self) -> bool {
        if self.n_observed <= 1 {
            return true;
        }
        self.n_distinct_states() > 1 && self.state_diversity() >= self.min_diversity
    }
}

/// Full audit of a binary or multi-class readout arm.
///
/// Construct one for every accuracy an experiment reports. The `Display` impl
/// is safe to paste directly into a markdown report.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutAudit {
    pub n: usize,
    pub n_correct: usize,
    pub accuracy: f32,
    /// Fraction of ground-truth labels equal to the majority class.
    pub majority_class_rate: f32,
    /// Best accuracy achievable by always predicting one constant.
    pub constant_predictor_accuracy: f32,
    /// Count of positive (`true` / class `1`) predictions.
    pub n_predicted_true: usize,
    /// Fraction of predictions falling in the single most-predicted class.
    pub majority_prediction_rate: f32,
    pub n_distinct_predictions: usize,
    /// Distinct pre-readout states, when a [`StimulusProbe`] was supplied.
    pub n_distinct_states: Option<usize>,
    /// Pre-readout state diversity ratio, when a [`StimulusProbe`] was supplied.
    pub state_diversity: Option<f32>,
    /// Wilson 95% lower bound on accuracy.
    pub accuracy_lcb95: f32,
    /// Wilson 95% upper bound on accuracy.
    pub accuracy_ucb95: f32,
    pub defects: Vec<Degeneracy>,
}

impl ReadoutAudit {
    /// Audit binary predictions against ground truth.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new(predictions: &[bool], truths: &[bool], probe: Option<&StimulusProbe>) -> Self {
        let pred_idx: Vec<usize> = predictions.iter().map(|&p| usize::from(p)).collect();
        let truth_idx: Vec<usize> = truths.iter().map(|&t| usize::from(t)).collect();
        Self::new_multiclass(&pred_idx, &truth_idx, probe)
    }

    /// Audit multi-class predictions (`usize` class indices) against ground truth.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new_multiclass(
        predictions: &[usize],
        truths: &[usize],
        probe: Option<&StimulusProbe>,
    ) -> Self {
        assert_eq!(
            predictions.len(),
            truths.len(),
            "predictions and truths must be the same length"
        );
        let n = predictions.len();
        let n_correct = predictions
            .iter()
            .zip(truths.iter())
            .filter(|(p, t)| p == t)
            .count();
        let accuracy = if n == 0 {
            0.0
        } else {
            n_correct as f32 / n as f32
        };

        let mut truth_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &t in truths {
            *truth_counts.entry(t).or_insert(0) += 1;
        }
        let n_distinct_truths = truth_counts.len();
        let max_truth_count = truth_counts.values().copied().max().unwrap_or(0);
        let majority_class_rate = if n == 0 {
            0.0
        } else {
            max_truth_count as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;

        let mut pred_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &p in predictions {
            *pred_counts.entry(p).or_insert(0) += 1;
        }
        let n_distinct_predictions = pred_counts.len();
        let max_pred_count = pred_counts.values().copied().max().unwrap_or(0);
        let majority_prediction_rate = if n == 0 {
            0.0
        } else {
            max_pred_count as f32 / n as f32
        };
        let n_predicted_true = pred_counts.get(&1).copied().unwrap_or(0);

        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && n_distinct_truths <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        } else if n > 0 && majority_prediction_rate > MAJORITY_PRED_MAX {
            defects.push(Degeneracy::NearCollapsed);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        let n_distinct_states = probe.map(|p| p.n_distinct_states());
        let state_diversity = probe.map(|p| p.state_diversity());
        if let Some(p) = probe {
            if n > 1 && (p.n_distinct_states() <= 1 || p.state_diversity() < p.min_diversity()) {
                defects.push(Degeneracy::StimulusNotDelivered);
            }
        }
        defects.sort_unstable();
        defects.dedup();

        Self {
            n,
            n_correct,
            accuracy,
            majority_class_rate,
            constant_predictor_accuracy,
            n_predicted_true,
            majority_prediction_rate,
            n_distinct_predictions,
            n_distinct_states,
            state_diversity,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Audit multi-class predictions (`u32` class indices) against ground truth.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new_multiclass_u32(
        predictions: &[u32],
        truths: &[u32],
        probe: Option<&StimulusProbe>,
    ) -> Self {
        let pred_idx: Vec<usize> = predictions.iter().map(|&p| p as usize).collect();
        let truth_idx: Vec<usize> = truths.iter().map(|&t| t as usize).collect();
        Self::new_multiclass(&pred_idx, &truth_idx, probe)
    }

    /// Construct a `ReadoutAudit` from pre-aggregated evaluation statistics when
    /// an external evaluator exposes summary counts rather than per-sample slices.
    pub fn from_summary(
        n_correct: usize,
        n: usize,
        majority_class_rate: f32,
        n_distinct_predictions: usize,
        majority_prediction_rate: f32,
        probe: Option<&StimulusProbe>,
    ) -> Self {
        let accuracy = if n == 0 {
            0.0
        } else {
            n_correct as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate.clamp(0.0, 1.0);
        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && constant_predictor_accuracy >= 1.0 - 1e-6 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        } else if n > 0 && majority_prediction_rate > MAJORITY_PRED_MAX {
            defects.push(Degeneracy::NearCollapsed);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        let n_distinct_states = probe.map(|p| p.n_distinct_states());
        let state_diversity = probe.map(|p| p.state_diversity());
        if let Some(p) = probe {
            if n > 1 && (p.n_distinct_states() <= 1 || p.state_diversity() < p.min_diversity()) {
                defects.push(Degeneracy::StimulusNotDelivered);
            }
        }
        defects.sort_unstable();
        defects.dedup();

        Self {
            n,
            n_correct,
            accuracy,
            majority_class_rate: constant_predictor_accuracy,
            constant_predictor_accuracy,
            n_predicted_true: 0,
            majority_prediction_rate,
            n_distinct_predictions,
            n_distinct_states,
            state_diversity,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Any defect that invalidates the number outright.
    pub fn fatal_defects(&self) -> Vec<Degeneracy> {
        self.defects
            .iter()
            .copied()
            .filter(|d| d.is_fatal())
            .collect()
    }

    pub fn is_degenerate(&self) -> bool {
        !self.fatal_defects().is_empty()
    }

    /// Whether the accuracy is statistically distinguishable from the best
    /// constant predictor.
    pub fn beats_constant_predictor(&self) -> bool {
        self.accuracy_lcb95 > self.constant_predictor_accuracy
    }

    /// Abort the run rather than write a degenerate number into a report.
    ///
    /// # Panics
    ///
    /// Panics if any fatal defect is present.
    pub fn assert_non_degenerate(&self, arm: &str) {
        let fatal = self.fatal_defects();
        if !fatal.is_empty() {
            let details = fatal
                .iter()
                .map(|d| format!("  - {d:?}: {}", d.explain()))
                .collect::<Vec<_>>()
                .join("\n");
            panic!(
                "readout arm `{arm}` is degenerate; refusing to report accuracy \
                 {:.4}\n{details}\n  (n={}, distinct predictions={}, distinct states={:?}, \
                 majority-class rate={:.4})",
                self.accuracy,
                self.n,
                self.n_distinct_predictions,
                self.n_distinct_states,
                self.majority_class_rate
            );
        }
    }

    /// Markdown fragment for the report's diagnostics section.
    pub fn markdown_row(&self, arm: &str) -> String {
        format!(
            "| {arm} | {:.4} | [{:.4}, {:.4}] | {:.4} | {} | {} | {} | {} |",
            self.accuracy,
            self.accuracy_lcb95,
            self.accuracy_ucb95,
            self.constant_predictor_accuracy,
            self.n,
            self.n_distinct_predictions,
            self.n_distinct_states
                .map(|s| s.to_string())
                .unwrap_or_else(|| "n/a".to_string()),
            if self.defects.is_empty() {
                "none".to_string()
            } else {
                self.defects
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        )
    }

    /// Header matching [`ReadoutAudit::markdown_row`].
    pub fn markdown_header() -> &'static str {
        "| Arm | Accuracy | 95% CI | Constant-predictor baseline | n | Distinct predictions | Distinct states | Defects |\n\
         |---|---:|---|---:|---:|---:|---:|---|"
    }
}

impl fmt::Display for ReadoutAudit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "acc={:.4} (95% CI [{:.4}, {:.4}], n={}), constant-predictor={:.4}, \
             distinct predictions={}, distinct states={:?}, defects={:?}",
            self.accuracy,
            self.accuracy_lcb95,
            self.accuracy_ucb95,
            self.n,
            self.constant_predictor_accuracy,
            self.n_distinct_predictions,
            self.n_distinct_states,
            self.defects
        )
    }
}

/// Wilson score interval for a binomial proportion.
///
/// Used instead of the normal approximation because these experiments routinely
/// evaluate on tens of samples, where the normal interval is badly wrong.
pub fn wilson_interval(successes: usize, n: usize, z: f32) -> (f32, f32) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n_f = n as f32;
    let p = successes as f32 / n_f;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let centre = p + z2 / (2.0 * n_f);
    let margin = z * ((p * (1.0 - p) / n_f) + z2 / (4.0 * n_f * n_f)).sqrt();
    (
        ((centre - margin) / denom).clamp(0.0, 1.0),
        ((centre + margin) / denom).clamp(0.0, 1.0),
    )
}

/// The only legal way for a report generator to produce a verdict cell.
///
/// A reference arm must clear chance by this margin before anything may be
/// measured against it.
///
/// 0.05 matches the `chance + 0.05` bar the SHD suite already used per arm, and
/// is deliberately loose: this is a defect detector, not a quality bar. A
/// reference inside this band is not "weak", it is **not a reference**.
pub const CEILING_ABOVE_CHANCE_MARGIN: f32 = 0.05;

/// Whether a reference arm can bound anything.
///
/// # Why this is not just an inversion check
///
/// Every experiment in this workspace that reported ceiling health computed its
/// own `ceiling_mean < treatment_mean` test, and that test has a hole: it is
/// silent when the reference is at chance **and the treatment is below it**.
///
/// `deep-snn-scaling` v134 hit exactly that hole. At depth 4 the depth-matched
/// gradient ceiling scored `0.5000 ± 0.0000` on a two-class task — a constant
/// predictor — while the treatment scored 0.4435. Because 0.5000 is not below
/// 0.4435, the row printed **`ok`**. A dead reference was certified healthy by
/// the guard written to catch dead references.
///
/// [`CeilingHealth::evaluate`] therefore tests the reference against **chance**
/// first and against its treatment second. A reference that did not learn is
/// unusable whatever the treatment did, and that must be said even when — and
/// especially when — the treatment is also failing.
///
/// See `RESULT_2026-08-20_DEEP_SNN_V134_CEILING_IS_AT_CHANCE.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingHealth {
    /// The reference cleared chance and was not exceeded by its treatment.
    Ok,
    /// The reference did not learn: it sits within
    /// [`CEILING_ABOVE_CHANCE_MARGIN`] of chance, or below it. Nothing can be
    /// measured against it, whatever the treatment scored.
    DeadReference,
    /// The treatment beat the reference that is supposed to bound it.
    Inverted,
    /// Both defects at once: the reference did not learn *and* the treatment
    /// still cleared it. Reported distinctly because it is the signature of a
    /// broken comparison rather than of a strong treatment.
    DeadAndInverted,
}

impl CeilingHealth {
    /// Classify one (reference, treatment) pair against the task's chance rate.
    ///
    /// `chance` is `1 / n_classes` for a balanced task. Pass the realised
    /// majority-class rate instead when the eval set is not balanced.
    pub fn evaluate(reference_mean: f32, treatment_mean: f32, chance: f32) -> Self {
        Self::evaluate_with_margin(
            reference_mean,
            treatment_mean,
            chance,
            CEILING_ABOVE_CHANCE_MARGIN,
        )
    }

    /// As [`CeilingHealth::evaluate`], with an explicit above-chance margin.
    pub fn evaluate_with_margin(
        reference_mean: f32,
        treatment_mean: f32,
        chance: f32,
        margin: f32,
    ) -> Self {
        // Deliberately negated, and NOT `reference_mean <= chance + margin`.
        // Clippy's rewrite changes the NaN case: `NaN <= x` is false, which
        // would classify a non-finite reference as **healthy**. `!(NaN > x)` is
        // true, so a non-finite reference falls to the defect branch, where it
        // belongs. Pinned by `the_margin_boundary_is_exclusive_and_nan_is_not_healthy`.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let dead = !(reference_mean > chance + margin);
        // The 1e-6 slack keeps an exact tie out of the defect bucket; a
        // treatment that merely equals its reference is not evidence of a
        // broken harness.
        let inverted = reference_mean + 1e-6 < treatment_mean;
        match (dead, inverted) {
            (true, true) => CeilingHealth::DeadAndInverted,
            (true, false) => CeilingHealth::DeadReference,
            (false, true) => CeilingHealth::Inverted,
            (false, false) => CeilingHealth::Ok,
        }
    }

    /// Whether a comparison against this reference may be interpreted at all.
    pub const fn is_usable(self) -> bool {
        matches!(self, CeilingHealth::Ok)
    }

    /// Report cell. Never a bare "ok" for a defect, so a table row cannot
    /// contradict the numbers beside it.
    pub const fn label(self) -> &'static str {
        match self {
            CeilingHealth::Ok => "ok",
            CeilingHealth::DeadReference => {
                "DEAD REFERENCE — at chance; nothing is measurable against it"
            }
            CeilingHealth::Inverted => "INVERTED — ceiling below treatment; do not interpret",
            CeilingHealth::DeadAndInverted => {
                "DEAD REFERENCE + INVERTED — reference at chance and treatment above it"
            }
        }
    }
}

/// The matched-architecture Gate G2 decision, with one owner.
///
/// # Why this exists
///
/// `runner_match.rs`, `runner_dfa_match.rs`, `runner_rl_match.rs` and
/// `runner_eventprop_match.rs` each carried a byte-identical `decide_verdict`,
/// differing only in the name of the treatment parameter. Four owners of one
/// rule is the shape [`CeilingHealth`] was extracted to fix, and this is the
/// same defect one layer up — so the same hole was in all four.
///
/// The hole: the only harness check was `reference < floor`, which fires when
/// the reference is *weak*. Nothing fired when the treatment **exceeded** the
/// reference that is supposed to bound it. `gap_closed` is clamped to `[0, 1]`
/// downstream, so an inverted comparison arrives at the confidence bound
/// already flattened to 1.0 and reads as a decisive PASS.
///
/// That is not hypothetical. `results/c1_dfa.md` reports the treatment at
/// **0.9387** against its own ceiling at **0.8963**, and `results/c1_rl.md`
/// **0.9200** against **0.8887**. Both are `PASS`. `CeilingHealth::evaluate`
/// classifies the first pair as [`CeilingHealth::Inverted`] — *"do not
/// interpret"* — and has done since 2026-08-21, in a unit test in this file
/// that uses those exact two numbers as its worked example. The binary that
/// produced them never called it.
///
/// Ceiling health is tested **first**, before the reference floor and before
/// the pilot check, because a reference that cannot bound its treatment
/// invalidates the comparison whatever the thresholds say.
pub fn decide_matched_verdict(
    reference_mean: f32,
    treatment_mean: f32,
    gap_lcb: f32,
    chance: f32,
    min_accuracy: f32,
    min_gap_closed: f32,
    pilot: bool,
) -> crate::runner::GateG2Verdict {
    use crate::runner::GateG2Verdict;
    if !CeilingHealth::evaluate(reference_mean, treatment_mean, chance).is_usable() {
        return GateG2Verdict::InvalidHarness;
    }
    if reference_mean < min_accuracy {
        return GateG2Verdict::InvalidHarness;
    }
    if pilot {
        return GateG2Verdict::Pilot;
    }
    if gap_lcb > min_gap_closed && treatment_mean >= min_accuracy {
        GateG2Verdict::Pass
    } else {
        GateG2Verdict::Fail
    }
}

/// Constructing a `Verdict` requires supplying the measurement and the
/// preregistered threshold, so a verdict can never disagree with the number
/// printed next to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    /// A reference arm, not a hypothesis under test.
    Ceiling,
    /// Fatal readout defect: no PASS/FAIL claim is permitted.
    Degenerate,
    /// Below the power requirement: pilot data only.
    Underpowered,
    /// Preregistered validity gate failed (positive control / sparsity band).
    InvalidHarness,
}

/// Typed wrapper pairing a reported accuracy with its mandatory [`ReadoutAudit`].
///
/// Forces callers of [`crate::logging::StructuredLogger::emit_results`] and
/// [`crate::logging::write_report`] to carry a constructed audit object rather
/// than an unaudited raw `f32`.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditedAccuracy {
    audit: ReadoutAudit,
}

impl AuditedAccuracy {
    pub fn new(audit: ReadoutAudit) -> Self {
        Self { audit }
    }

    pub fn accuracy(&self) -> f32 {
        self.audit.accuracy
    }

    pub fn audit(&self) -> &ReadoutAudit {
        &self.audit
    }

    pub fn is_degenerate(&self) -> bool {
        self.audit.is_degenerate()
    }

    pub fn beats_constant_predictor(&self) -> bool {
        self.audit.beats_constant_predictor()
    }
}

impl From<ReadoutAudit> for AuditedAccuracy {
    fn from(audit: ReadoutAudit) -> Self {
        Self::new(audit)
    }
}

/// Aggregated readout audit across multiple seeds of an experiment arm.
///
/// Propagates any fatal degeneracy from any seed and computes a pooled Wilson
/// 95% confidence interval against the sample-weighted constant-predictor
/// baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedAuditSummary {
    pub n_seeds: usize,
    pub total_samples: usize,
    pub total_correct: usize,
    pub mean_accuracy: f32,
    pub pooled_accuracy: f32,
    pub pooled_lcb95: f32,
    pub pooled_ucb95: f32,
    pub constant_predictor_accuracy: f32,
    pub n_degenerate_seeds: usize,
    pub any_underpowered: bool,
    pub fatal_defects: Vec<Degeneracy>,
}

impl SeedAuditSummary {
    pub fn from_audits(audits: &[ReadoutAudit]) -> Self {
        let n_seeds = audits.len();
        let total_samples: usize = audits.iter().map(|a| a.n).sum();
        let total_correct: usize = audits.iter().map(|a| a.n_correct).sum();
        let mean_accuracy = if n_seeds == 0 {
            0.0
        } else {
            audits.iter().map(|a| a.accuracy).sum::<f32>() / n_seeds as f32
        };
        let pooled_accuracy = if total_samples == 0 {
            0.0
        } else {
            total_correct as f32 / total_samples as f32
        };
        let (pooled_lcb95, pooled_ucb95) = wilson_interval(total_correct, total_samples, Z_95);
        let constant_predictor_accuracy = if total_samples == 0 {
            0.0
        } else {
            audits
                .iter()
                .map(|a| a.constant_predictor_accuracy * a.n as f32)
                .sum::<f32>()
                / total_samples as f32
        };
        let n_degenerate_seeds = audits.iter().filter(|a| a.is_degenerate()).count();
        let any_underpowered = audits
            .iter()
            .any(|a| a.defects.contains(&Degeneracy::UnderpoweredEvalSet));
        let mut fatal_defects: Vec<Degeneracy> =
            audits.iter().flat_map(|a| a.fatal_defects()).collect();
        fatal_defects.sort_unstable();
        fatal_defects.dedup();

        Self {
            n_seeds,
            total_samples,
            total_correct,
            mean_accuracy,
            pooled_accuracy,
            pooled_lcb95,
            pooled_ucb95,
            constant_predictor_accuracy,
            n_degenerate_seeds,
            any_underpowered,
            fatal_defects,
        }
    }

    pub fn is_degenerate(&self) -> bool {
        !self.fatal_defects.is_empty()
    }

    pub fn beats_constant_predictor(&self) -> bool {
        self.pooled_lcb95 > self.constant_predictor_accuracy
    }
}

impl Verdict {
    /// Evaluate an arm against its preregistered floor.
    ///
    /// Degeneracy and harness invalidity dominate the threshold comparison, and
    /// `Verdict::Pass` requires both `audit.accuracy >= floor` and
    /// `audit.beats_constant_predictor()` (`accuracy_lcb95 > constant_predictor_accuracy`).
    pub fn evaluate(audit: &ReadoutAudit, floor: f32, harness_valid: bool) -> Self {
        if audit.is_degenerate() {
            return Verdict::Degenerate;
        }
        if !harness_valid {
            return Verdict::InvalidHarness;
        }
        if audit.defects.contains(&Degeneracy::UnderpoweredEvalSet) {
            return Verdict::Underpowered;
        }
        if audit.accuracy >= floor && audit.beats_constant_predictor() {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }

    /// Evaluate a multi-seed arm from its aggregated [`SeedAuditSummary`].
    ///
    /// Any fatal degeneracy in any seed produces `Verdict::Degenerate`.
    /// Passing requires `mean_accuracy >= floor`, sufficient seeds and eval
    /// power, a valid harness, and `summary.beats_constant_predictor()`.
    pub fn evaluate_audited_seeds(
        summary: &SeedAuditSummary,
        floor: f32,
        required_seeds: usize,
        harness_valid: bool,
    ) -> Self {
        Self::evaluate_audited_metric(
            summary,
            summary.mean_accuracy,
            floor,
            required_seeds,
            harness_valid,
        )
    }

    /// Evaluate a secondary metric (such as `gap_closed`) gated on the arm's
    /// underlying [`SeedAuditSummary`].
    pub fn evaluate_audited_metric(
        summary: &SeedAuditSummary,
        metric: f32,
        floor: f32,
        required_seeds: usize,
        harness_valid: bool,
    ) -> Self {
        if summary.is_degenerate() {
            return Verdict::Degenerate;
        }
        if !harness_valid {
            return Verdict::InvalidHarness;
        }
        if summary.n_seeds < required_seeds || summary.any_underpowered {
            return Verdict::Underpowered;
        }
        if metric >= floor && summary.beats_constant_predictor() {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }

    /// Markdown-safe cell text.
    pub const fn label(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Ceiling => "CEILING",
            Verdict::Degenerate => "DEGENERATE",
            Verdict::Underpowered => "UNDERPOWERED",
            Verdict::InvalidHarness => "INVALID_HARNESS",
        }
    }

    /// Whether this verdict may be cited as positive evidence downstream.
    ///
    /// `INVALID_HARNESS` and `DEGENERATE` runs were cited as positive results in
    /// the 2026-07-24 summary. They may not be.
    pub const fn is_citable_as_positive(self) -> bool {
        matches!(self, Verdict::Pass)
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Clamped, unit-normalised gradient-gap-closed.
///
/// `runner.rs` clamps to `[0, 1]`; `track_b_rescue` and `live_transfer_rescue`
/// did not, which is how gap-closed values of 1.0244 reached a report. All
/// harnesses must use this.
///
/// Returns `None` when the reference/dense separation is below
/// `min_reference_gap`, in which case gap-closed is not identifiable.
pub fn gap_closed_clamped(
    local: f32,
    dense: f32,
    reference: f32,
    min_reference_gap: f32,
) -> Option<f32> {
    let denom = reference - dense;
    if !denom.is_finite() || denom < min_reference_gap {
        return None;
    }
    Some(((local - dense) / denom).clamp(0.0, 1.0))
}

/// True when a raw (unclamped) gap-closed exceeds 1, i.e. the arm beat the
/// reference it is supposed to be bounded by.
///
/// This is a harness warning, not a result: it means the ceiling is undertrained
/// or the task is saturated.
pub fn gap_closed_exceeds_ceiling(local: f32, dense: f32, reference: f32) -> bool {
    let denom = reference - dense;
    denom > 0.0 && (local - dense) / denom > 1.0
}

#[cfg(test)]
mod tests {

    /// The exact `deep-snn-scaling` v134 depth-4 row: a constant-predictor
    /// ceiling on a two-class task, with the treatment *below* it.
    ///
    /// The pre-2026-08-21 check was `ceiling + 1e-6 < treatment`, which is
    /// `false` here, so the row printed "ok". This test is the regression.
    #[test]
    fn a_dead_reference_is_not_ok_just_because_the_treatment_is_worse() {
        let health = CeilingHealth::evaluate(0.5000, 0.4435, 0.5);
        assert_eq!(health, CeilingHealth::DeadReference);
        assert!(!health.is_usable());
        assert_ne!(health.label(), "ok");

        // The superseded logic, spelled out, to show what it would have said.
        let inversion_only = 0.5000f32 + 1e-6 < 0.4435f32;
        assert!(
            !inversion_only,
            "the old check really was silent on this row"
        );
    }

    #[test]
    fn every_deep_snn_v134_ceiling_row_is_now_flagged() {
        // (reference, treatment) for depths 1..4, two-class task.
        let rows = [
            (0.4880f32, 1.0000f32),
            (0.5000, 0.5060),
            (0.5000, 0.5810),
            (0.5000, 0.4435),
        ];
        for (reference, treatment) in rows {
            let health = CeilingHealth::evaluate(reference, treatment, 0.5);
            assert!(
                !health.is_usable(),
                "reference {reference} vs treatment {treatment} must not be usable"
            );
        }
    }

    #[test]
    fn a_working_reference_above_its_treatment_is_ok() {
        let health = CeilingHealth::evaluate(0.9013, 0.8500, 0.5);
        assert_eq!(health, CeilingHealth::Ok);
        assert!(health.is_usable());
        assert_eq!(health.label(), "ok");
    }

    #[test]
    fn a_live_reference_beaten_by_its_treatment_is_inverted_not_dead() {
        let health = CeilingHealth::evaluate(0.8963, 0.9387, 0.5);
        assert_eq!(health, CeilingHealth::Inverted);
        assert!(!health.is_usable());
    }

    /// The SHD sweep shape: reference barely over chance, treatment perfect.
    #[test]
    fn a_reference_at_chance_with_a_perfect_treatment_reports_both_defects() {
        let health = CeilingHealth::evaluate(0.2140, 1.0000, 0.2);
        assert_eq!(health, CeilingHealth::DeadAndInverted);
        assert!(!health.is_usable());
    }

    #[test]
    fn the_margin_boundary_is_exclusive_and_nan_is_not_healthy() {
        // Exactly at chance + margin is still dead: clearing the bar requires
        // strictly exceeding it.
        assert_eq!(
            CeilingHealth::evaluate_with_margin(0.55, 0.1, 0.5, 0.05),
            CeilingHealth::DeadReference
        );
        assert_eq!(
            CeilingHealth::evaluate_with_margin(0.5501, 0.1, 0.5, 0.05),
            CeilingHealth::Ok
        );
        // A non-finite reference must fall to the defect branch, not to `Ok`.
        // `!(NaN > x)` is true, which is why the predicate is written negated.
        assert_eq!(
            CeilingHealth::evaluate(f32::NAN, 0.1, 0.5),
            CeilingHealth::DeadReference
        );
        // A reference below chance is dead, not merely weak.
        assert_eq!(
            CeilingHealth::evaluate(0.10, 0.05, 0.5),
            CeilingHealth::DeadReference
        );
    }
    use super::*;

    #[test]
    fn constant_predictor_is_flagged() {
        // The `c1_enhanced` bug: prediction is always true.
        let preds = vec![true; 20];
        let truths: Vec<bool> = (0..20)
            .map(|i| i % 20 != 0 && i % 20 != 3 && i % 20 != 7)
            .collect();
        let audit = ReadoutAudit::new(&preds, &truths, None);
        assert!(audit.defects.contains(&Degeneracy::ConstantPrediction));
        assert!(audit.defects.contains(&Degeneracy::EqualsMajorityClass));
        assert!(audit.is_degenerate());
        assert_eq!(
            Verdict::evaluate(&audit, 0.65, true),
            Verdict::Degenerate,
            "a constant predictor must never report PASS"
        );
    }

    #[test]
    fn stimulus_not_delivered_is_flagged() {
        let mut probe = StimulusProbe::new();
        // Same pre-readout state every sample: engine was reset and never driven.
        for _ in 0..20 {
            probe.observe_f32(&[0.0, 0.0, 0.0, 0.0]);
        }
        let preds: Vec<bool> = (0..20).map(|i| i % 2 == 0).collect();
        let truths: Vec<bool> = (0..20).map(|i| i % 3 == 0).collect();
        let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));
        assert!(audit.defects.contains(&Degeneracy::StimulusNotDelivered));
        assert_eq!(audit.n_distinct_states, Some(1));
    }

    #[test]
    fn healthy_readout_passes() {
        let truths: Vec<bool> = (0..200).map(|i| i % 2 == 0).collect();
        // 90% accurate, varies with the sample.
        let preds: Vec<bool> = truths
            .iter()
            .enumerate()
            .map(|(i, t)| if i % 10 == 0 { !t } else { *t })
            .collect();
        let mut probe = StimulusProbe::new();
        for i in 0..200 {
            probe.observe_f32(&[i as f32, (i * 7 % 13) as f32]);
        }
        let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));
        assert!(!audit.is_degenerate(), "{audit}");
        assert!(audit.beats_constant_predictor());
        assert_eq!(Verdict::evaluate(&audit, 0.65, true), Verdict::Pass);
        audit.assert_non_degenerate("healthy");
    }

    #[test]
    fn underpowered_eval_set_cannot_pass() {
        // The `multi_area_scaling` bug: 20-sample test split.
        let truths: Vec<bool> = (0..20).map(|i| i % 3 != 0).collect();
        let preds: Vec<bool> = truths
            .iter()
            .enumerate()
            .map(|(i, t)| if i == 0 { !t } else { *t })
            .collect();
        let audit = ReadoutAudit::new(&preds, &truths, None);
        assert!(audit.defects.contains(&Degeneracy::UnderpoweredEvalSet));
        assert_eq!(Verdict::evaluate(&audit, 0.65, true), Verdict::Underpowered);
    }

    #[test]
    fn invalid_harness_dominates_threshold() {
        let truths: Vec<bool> = (0..200).map(|i| i % 2 == 0).collect();
        let preds = truths.clone();
        let audit = ReadoutAudit::new(&preds, &truths, None);
        let v = Verdict::evaluate(&audit, 0.65, false);
        assert_eq!(v, Verdict::InvalidHarness);
        assert!(!v.is_citable_as_positive());
    }

    #[test]
    fn only_pass_is_citable() {
        for v in [
            Verdict::Fail,
            Verdict::Ceiling,
            Verdict::Degenerate,
            Verdict::Underpowered,
            Verdict::InvalidHarness,
        ] {
            assert!(!v.is_citable_as_positive(), "{v} must not be citable");
        }
        assert!(Verdict::Pass.is_citable_as_positive());
    }

    #[test]
    fn wilson_matches_known_values() {
        // 15/20 -> approx [0.5313, 0.8881]
        let (lo, hi) = wilson_interval(15, 20, Z_95);
        assert!((lo - 0.5313).abs() < 0.005, "lo={lo}");
        assert!((hi - 0.8881).abs() < 0.005, "hi={hi}");
        // Degenerate n
        let (lo0, hi0) = wilson_interval(0, 0, Z_95);
        assert_eq!((lo0, hi0), (0.0, 1.0));
    }

    #[test]
    fn gap_closed_is_clamped_and_gated() {
        // The 1.0244 case: local beats the reference.
        assert_eq!(
            gap_closed_clamped(1.0, 0.541, 0.9895, 0.15),
            Some(1.0),
            "gap-closed must never exceed 1"
        );
        assert!(gap_closed_exceeds_ceiling(1.0, 0.541, 0.9895));
        // Reference barely separated from dense -> unidentifiable.
        assert_eq!(gap_closed_clamped(0.8, 0.70, 0.75, 0.15), None);
        // Normal case.
        let g = gap_closed_clamped(0.7, 0.5, 0.9, 0.15).unwrap();
        assert!((g - 0.5).abs() < 1e-6);
    }

    #[test]
    fn probe_counts_distinct_states() {
        let mut p = StimulusProbe::new();
        p.observe_indices(&[1, 2, 3]);
        p.observe_indices(&[1, 2, 3]);
        p.observe_indices(&[4, 5]);
        assert_eq!(p.n_observed(), 3);
        assert_eq!(p.n_distinct_states(), 2);
        assert!(p.is_diverse_enough());
    }

    #[test]
    fn multiclass_audit_handles_2_5_and_20_classes() {
        for n_classes in [2usize, 5, 20] {
            let n = 200;
            let truths: Vec<usize> = (0..n).map(|i| i % n_classes).collect();
            let preds: Vec<usize> = truths
                .iter()
                .enumerate()
                .map(|(i, &t)| if i % 11 == 0 { (t + 1) % n_classes } else { t })
                .collect();
            let mut probe = StimulusProbe::new();
            for i in 0..n {
                probe.observe_f32(&[i as f32, (i * 17 % 31) as f32]);
            }
            let audit = ReadoutAudit::new_multiclass(&preds, &truths, Some(&probe));
            assert!(!audit.is_degenerate(), "n_classes={n_classes}: {audit}");
            assert_eq!(audit.n_distinct_predictions, n_classes);
            assert!(audit.beats_constant_predictor());
            assert_eq!(Verdict::evaluate(&audit, 0.50, true), Verdict::Pass);
        }
    }

    #[test]
    fn multiclass_flags_constant_and_near_collapsed_predictors() {
        let truths: Vec<usize> = (0..100).map(|i| i % 20).collect();

        // Constant predictor (100% class 0) -> ConstantPrediction
        let const_preds = vec![0usize; 100];
        let const_audit = ReadoutAudit::new_multiclass(&const_preds, &truths, None);
        assert!(const_audit
            .defects
            .contains(&Degeneracy::ConstantPrediction));
        assert!(const_audit.is_degenerate());
        assert_eq!(
            Verdict::evaluate(&const_audit, 0.05, true),
            Verdict::Degenerate
        );

        // Near-collapsed (96% class 0, 4% class 1) -> NearCollapsed (> 0.95)
        let mut near_preds = vec![0usize; 100];
        for p in near_preds.iter_mut().take(4) {
            *p = 1;
        }
        let near_audit = ReadoutAudit::new_multiclass(&near_preds, &truths, None);
        assert!(near_audit.defects.contains(&Degeneracy::NearCollapsed));
        assert!(!near_audit.defects.contains(&Degeneracy::ConstantPrediction));
        assert!(near_audit.is_degenerate());
        assert_eq!(
            Verdict::evaluate(&near_audit, 0.05, true),
            Verdict::Degenerate
        );
    }

    #[test]
    fn low_diversity_stimulus_probe_triggers_stimulus_not_delivered() {
        // 200 samples with only 2 distinct states -> diversity = 0.01 < 0.05
        let mut probe = StimulusProbe::new();
        for i in 0..200 {
            probe.observe_f32(&[(i % 2) as f32]);
        }
        assert_eq!(probe.n_distinct_states(), 2);
        assert!(!probe.is_diverse_enough());

        let truths: Vec<usize> = (0..200).map(|i| i % 5).collect();
        let preds = truths.clone();
        let audit = ReadoutAudit::new_multiclass(&preds, &truths, Some(&probe));
        assert!(audit.defects.contains(&Degeneracy::StimulusNotDelivered));
        assert!(audit.is_degenerate());
        assert_eq!(Verdict::evaluate(&audit, 0.50, true), Verdict::Degenerate);

        // Custom higher threshold
        let mut strict_probe = StimulusProbe::with_min_diversity(0.5);
        for i in 0..10 {
            strict_probe.observe_f32(&[(i % 4) as f32]);
        }
        assert!(!strict_probe.is_diverse_enough());
    }

    #[test]
    fn verdict_evaluate_fails_when_lcb95_does_not_beat_constant_predictor() {
        // 60 samples, balanced 2-class (majority = 0.50).
        // 35/60 = 0.5833 meets floor=0.55, but Wilson LCB95 (~0.457) <= 0.50!
        let truths: Vec<bool> = (0..60).map(|i| i % 2 == 0).collect();
        let mut preds = truths.clone();
        // Flip 25 predictions (balanced across classes) so accuracy = 35/60
        for p in preds.iter_mut().take(25) {
            *p = !*p;
        }
        let audit = ReadoutAudit::new(&preds, &truths, None);
        assert!(!audit.is_degenerate(), "{audit}");
        assert!(audit.accuracy >= 0.55);
        assert!(!audit.beats_constant_predictor());
        assert_eq!(Verdict::evaluate(&audit, 0.55, true), Verdict::Fail);
    }

    #[test]
    fn evaluate_audited_seeds_propagates_any_seed_degeneracy() {
        let truths: Vec<usize> = (0..100).map(|i| i % 5).collect();
        let healthy = ReadoutAudit::new_multiclass(&truths, &truths, None);
        let collapsed = ReadoutAudit::new_multiclass(&vec![0usize; 100], &truths, None);

        let summary_bad = SeedAuditSummary::from_audits(&[healthy.clone(), collapsed]);
        assert!(summary_bad.is_degenerate());
        assert_eq!(summary_bad.n_degenerate_seeds, 1);
        assert_eq!(
            Verdict::evaluate_audited_seeds(&summary_bad, 0.40, 2, true),
            Verdict::Degenerate
        );

        let summary_good = SeedAuditSummary::from_audits(&[healthy.clone(), healthy]);
        assert!(!summary_good.is_degenerate());
        assert!(summary_good.beats_constant_predictor());
        assert_eq!(
            Verdict::evaluate_audited_seeds(&summary_good, 0.80, 2, true),
            Verdict::Pass
        );
        assert_eq!(
            Verdict::evaluate_audited_seeds(&summary_good, 0.80, 5, true),
            Verdict::Underpowered
        );
    }
}
