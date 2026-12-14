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

/// z for a two-sided 95% interval.
pub const Z_95: f32 = 1.96;

/// Ways a reported accuracy can be an artifact rather than a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Degeneracy {
    /// Every prediction was identical: the readout ignores its input.
    ConstantPrediction,
    /// The pre-readout network state was identical for every sample: the
    /// stimulus never reached the network.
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
            Degeneracy::StimulusNotDelivered => {
                "pre-readout network state was identical across samples — the stimulus \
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
    /// all the majority class — is caught by `ConstantPrediction`, which is
    /// fatal. `EqualsMajorityClass` remains reported so a reader can see it.
    pub const fn is_fatal(self) -> bool {
        match self {
            Degeneracy::ConstantPrediction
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
/// (membrane vector, winner set, score vector) and the audit checks that more
/// than one distinct state was observed.
#[derive(Clone, Debug, Default)]
pub struct StimulusProbe {
    fingerprints: BTreeSet<u64>,
    n_observed: usize,
}

impl StimulusProbe {
    pub fn new() -> Self {
        Self::default()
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
}

/// Full audit of a binary or multiclass readout arm.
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
    pub n_predicted_true: usize,
    pub n_distinct_predictions: usize,
    /// Distinct pre-readout states, when a [`StimulusProbe`] was supplied.
    pub n_distinct_states: Option<usize>,
    /// Wilson 95% lower bound on accuracy.
    pub accuracy_lcb95: f32,
    /// Wilson 95% upper bound on accuracy.
    pub accuracy_ucb95: f32,
    pub defects: Vec<Degeneracy>,
}

impl ReadoutAudit {
    /// Audit predictions against ground truth.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new(predictions: &[bool], truths: &[bool], probe: Option<&StimulusProbe>) -> Self {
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

        let n_true_labels = truths.iter().filter(|t| **t).count();
        let pos_rate = if n == 0 {
            0.0
        } else {
            n_true_labels as f32 / n as f32
        };
        let majority_class_rate = pos_rate.max(1.0 - pos_rate);
        // Always-true scores `pos_rate`; always-false scores `1 - pos_rate`.
        let constant_predictor_accuracy = majority_class_rate;

        let n_predicted_true = predictions.iter().filter(|p| **p).count();
        let n_distinct_predictions = if n == 0 {
            0
        } else if n_predicted_true == 0 || n_predicted_true == n {
            1
        } else {
            2
        };

        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && (n_true_labels == 0 || n_true_labels == n) {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        let n_distinct_states = probe.map(|p| p.n_distinct_states());
        if let Some(states) = n_distinct_states {
            if n > 1 && states <= 1 {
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
            n_distinct_predictions,
            n_distinct_states,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Audit multiclass predictions against ground truth.
    ///
    /// Detects constant predictors, single-class evaluation sets, underpowered
    /// evaluation splits, majority-class coincidence, and undelivered stimuli
    /// via [`StimulusProbe`].
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new_multiclass(
        predictions: &[u32],
        truths: &[u32],
        n_classes: usize,
        probe: Option<&StimulusProbe>,
    ) -> Self {
        assert_eq!(
            predictions.len(),
            truths.len(),
            "predictions and truths must be the same length"
        );
        let _ = n_classes;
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

        let mut truth_counts: BTreeMap<u32, usize> = BTreeMap::new();
        for &t in truths {
            *truth_counts.entry(t).or_insert(0) += 1;
        }
        let max_truth_count = truth_counts.values().copied().max().unwrap_or(0);
        let majority_class_rate = if n == 0 {
            0.0
        } else {
            max_truth_count as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;

        let pred_set: BTreeSet<u32> = predictions.iter().copied().collect();
        let n_distinct_predictions = pred_set.len();
        let n_predicted_true = predictions.iter().filter(|&&p| p == 1).count();

        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && truth_counts.len() <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        let n_distinct_states = probe.map(|p| p.n_distinct_states());
        if let Some(states) = n_distinct_states {
            if n > 1 && states <= 1 {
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
            n_distinct_predictions,
            n_distinct_states,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Reconstruct a [`ReadoutAudit`] from pre-computed counts (e.g. across an
    /// isolated subprocess JSON boundary or multi-seed aggregation).
    #[allow(clippy::too_many_arguments)]
    pub fn from_counts(
        n: usize,
        n_correct: usize,
        majority_class_rate: f32,
        n_distinct_truth_classes: usize,
        n_predicted_true: usize,
        n_distinct_predictions: usize,
        n_distinct_states: Option<usize>,
    ) -> Self {
        let accuracy = if n == 0 {
            0.0
        } else {
            n_correct as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;
        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && n_distinct_truth_classes <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        if let Some(states) = n_distinct_states {
            if n > 1 && states <= 1 {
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
            n_distinct_predictions,
            n_distinct_states,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Pool multiple per-seed [`ReadoutAudit`]s into an aggregate audit.
    ///
    /// If any constituent seed had a fatal defect (such as a constant predictor
    /// or undelivered stimulus), that fatal defect is preserved on the pooled
    /// audit so a broken seed cannot hide inside a multi-seed average.
    pub fn pool(audits: &[ReadoutAudit]) -> Self {
        if audits.is_empty() {
            return Self::from_counts(0, 0, 0.0, 0, 0, 0, None);
        }
        let n: usize = audits.iter().map(|a| a.n).sum();
        let n_correct: usize = audits.iter().map(|a| a.n_correct).sum();
        let majority_class_rate = if n == 0 {
            0.0
        } else {
            audits
                .iter()
                .map(|a| a.majority_class_rate as f64 * a.n as f64)
                .sum::<f64>() as f32
                / n as f32
        };
        let n_predicted_true: usize = audits.iter().map(|a| a.n_predicted_true).sum();
        let n_distinct_predictions = audits
            .iter()
            .map(|a| a.n_distinct_predictions)
            .max()
            .unwrap_or(0);
        let n_distinct_states = if audits.iter().all(|a| a.n_distinct_states.is_some()) {
            Some(
                audits
                    .iter()
                    .filter_map(|a| a.n_distinct_states)
                    .min()
                    .unwrap_or(0),
            )
        } else {
            None
        };
        let accuracy = if n == 0 {
            0.0
        } else {
            n_correct as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;
        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES
            || audits
                .iter()
                .any(|a| a.defects.contains(&Degeneracy::UnderpoweredEvalSet))
        {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        for a in audits {
            for &d in &a.defects {
                if d.is_fatal() {
                    defects.push(d);
                }
            }
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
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
            n_distinct_predictions,
            n_distinct_states,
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

impl Verdict {
    /// Evaluate an arm against its preregistered floor.
    ///
    /// Degeneracy and harness invalidity dominate the threshold comparison, so
    /// a broken run cannot report PASS.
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
        if audit.accuracy >= floor {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }

    /// Evaluate a plain mean against a floor, for arms aggregated over seeds.
    ///
    /// `n_seeds` must meet `required_seeds` or the verdict is `Underpowered`.
    pub fn evaluate_mean(
        mean: f32,
        floor: f32,
        n_seeds: usize,
        required_seeds: usize,
        harness_valid: bool,
    ) -> Self {
        if !harness_valid {
            return Verdict::InvalidHarness;
        }
        if n_seeds < required_seeds {
            return Verdict::Underpowered;
        }
        if mean >= floor {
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

// ---------------------------------------------------------------------------
// Unified StatisticalGate engine (Gates G2, G3, G5)
// ---------------------------------------------------------------------------

/// Two-sided 95% Student-t critical value `t_{0.975, df}` for `df` degrees of
/// freedom (`n - 1`).
///
/// Exact tabulated values for `df = 1..=30` plus standard reference knots up to
/// `df = 120` with linear interpolation in `1 / df`, and a Cornish-Fisher
/// expansion for `df > 120` converging to `z_{0.975} = 1.959963984540054`.
///
/// Returns `f64::INFINITY` when `df == 0` so a single-seed sample (`n <= 1`)
/// can never clear a confidence bound.
pub fn t_critical_95(df: usize) -> f64 {
    if df == 0 {
        return f64::INFINITY;
    }
    // Exact two-sided 95% (alpha/2 = 0.025) Student-t quantiles for df = 1..=30.
    const TABLE_1_TO_30: [f64; 30] = [
        12.706_204_736_432_095,  // df = 1
        4.302_652_729_911_275,   // df = 2
        3.182_446_305_284_263,   // df = 3
        2.776_445_105_197_798_7, // df = 4
        2.570_581_836_614_739_5, // df = 5
        2.446_911_848_791_680_6, // df = 6
        2.364_624_251_010_299_3, // df = 7
        2.306_004_135_033_370_4, // df = 8
        2.262_157_162_740_991_5, // df = 9
        2.228_138_851_964_938_5, // df = 10
        2.200_985_160_082_949,   // df = 11
        2.178_812_829_663_417_7, // df = 12
        2.160_368_656_461_012_7, // df = 13
        2.144_786_687_916_927_3, // df = 14
        2.131_449_545_559_323,   // df = 15
        2.119_905_299_221_011_2, // df = 16
        2.109_815_577_833_180_6, // df = 17
        2.100_922_040_240_96,    // df = 18
        2.093_024_054_408_263,   // df = 19
        2.085_963_447_265_836_4, // df = 20
        2.079_613_844_727_662,   // df = 21
        2.073_873_067_904_014_7, // df = 22
        2.068_657_610_419_040_6, // df = 23
        2.063_898_561_628_020_5, // df = 24
        2.059_538_552_753_294,   // df = 25
        2.055_529_438_642_871,   // df = 26
        2.051_830_516_480_283_3, // df = 27
        2.048_407_141_795_244,   // df = 28
        2.045_229_642_132_703,   // df = 29
        2.042_272_456_301_237_3, // df = 30
    ];
    if df <= 30 {
        return TABLE_1_TO_30[df - 1];
    }
    // Cornish-Fisher expansion for Student-t quantile around z = 1.959963984540054.
    // Accurate to < 1e-6 for all df > 30.
    let z = 1.959_963_984_540_054f64;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let d = df as f64;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0;
    z + g1 / d + g2 / (d * d) + g3 / (d * d * d) + g4 / (d * d * d * d)
}

/// One-sample or paired Student-t 95% confidence interval and paired Cohen's `dz`.
#[derive(Clone, Debug, PartialEq)]
pub struct StudentTInterval {
    pub n: usize,
    pub df: usize,
    pub mean: f64,
    /// Bessel-corrected sample variance (`n - 1` denominator).
    pub variance: f64,
    pub std_dev: f64,
    pub std_error: f64,
    pub t_crit_95: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    /// Paired/one-sample Cohen's `dz = mean / std_dev` (`0.0` when `mean == 0`
    /// and `std_dev == 0`, `±inf` when `std_dev == 0` and `mean != 0`).
    pub cohens_dz: f64,
}

impl StudentTInterval {
    /// Compute a two-sided 95% Student-t CI and Cohen's `dz` from `xs`.
    pub fn from_samples(xs: &[f64]) -> Self {
        let n = xs.len();
        if n == 0 {
            return Self {
                n: 0,
                df: 0,
                mean: f64::NAN,
                variance: f64::NAN,
                std_dev: f64::NAN,
                std_error: f64::NAN,
                t_crit_95: f64::INFINITY,
                ci95_low: f64::NEG_INFINITY,
                ci95_high: f64::INFINITY,
                cohens_dz: 0.0,
            };
        }
        let mean = xs.iter().sum::<f64>() / n as f64;
        if n == 1 {
            return Self {
                n: 1,
                df: 0,
                mean,
                variance: 0.0,
                std_dev: 0.0,
                std_error: 0.0,
                t_crit_95: f64::INFINITY,
                ci95_low: f64::NEG_INFINITY,
                ci95_high: f64::INFINITY,
                cohens_dz: 0.0,
            };
        }
        let df = n - 1;
        let ss: f64 = xs.iter().map(|&x| (x - mean) * (x - mean)).sum();
        let variance = ss / df as f64;
        let std_dev = variance.sqrt();
        let std_error = (variance / n as f64).sqrt();
        let t_crit_95 = t_critical_95(df);
        let half = t_crit_95 * std_error;
        let ci95_low = mean - half;
        let ci95_high = mean + half;
        let cohens_dz = if std_dev > 1e-12 {
            mean / std_dev
        } else if mean.abs() <= 1e-12 {
            0.0
        } else {
            mean.signum() * f64::INFINITY
        };
        Self {
            n,
            df,
            mean,
            variance,
            std_dev,
            std_error,
            t_crit_95,
            ci95_low,
            ci95_high,
            cohens_dz,
        }
    }

    /// Compute a paired Student-t 95% CI and paired Cohen's `dz` on `a[i] - b[i]`.
    ///
    /// # Panics
    ///
    /// Panics if `a.len() != b.len()`.
    pub fn from_paired(a: &[f64], b: &[f64]) -> Self {
        assert_eq!(a.len(), b.len(), "paired slices must have equal length");
        let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
        Self::from_samples(&diffs)
    }

    /// True when the lower 95% Student-t bound is at or above `-margin` (`margin >= 0`).
    pub fn is_non_inferior(&self, margin: f64) -> bool {
        assert!(margin.is_finite() && margin >= 0.0);
        self.n >= 2 && self.ci95_low.is_finite() && self.ci95_low >= -margin
    }

    /// True when the lower 95% Student-t bound strictly exceeds `threshold`.
    pub fn is_superior_gt(&self, threshold: f64) -> bool {
        self.n >= 2 && self.ci95_low.is_finite() && self.ci95_low > threshold
    }

    /// True when the lower 95% Student-t bound meets or exceeds `floor`.
    pub fn clears_floor(&self, floor: f64) -> bool {
        self.n >= 2 && self.ci95_low.is_finite() && self.ci95_low >= floor
    }

    /// True when the upper 95% Student-t bound is strictly below `threshold`.
    pub fn is_superior_lt(&self, threshold: f64) -> bool {
        self.n >= 2 && self.ci95_high.is_finite() && self.ci95_high < threshold
    }

    /// Format Cohen's `dz` cleanly for markdown reports.
    pub fn format_dz(&self) -> String {
        if self.cohens_dz.is_finite() {
            format!("{:.3}", self.cohens_dz)
        } else if self.cohens_dz.is_sign_positive() {
            "+inf".to_string()
        } else if self.cohens_dz.is_sign_negative() {
            "-inf".to_string()
        } else {
            "n/a".to_string()
        }
    }
}

/// Unified five-state verdict produced by [`StatisticalGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateVerdict {
    /// Scientific run passed all readout audits, harness checks, negative
    /// controls, and primary Student-t CI criteria.
    Pass,
    /// Scientific run had valid harness and non-degenerate readouts but missed
    /// at least one preregistered primary or negative-control criterion.
    Fail,
    /// Quick schedule, insufficient seeds, or underpowered evaluation split.
    Pilot,
    /// Fatal readout degeneracy (constant predictor, undelivered stimulus, or
    /// single-class evaluation set).
    Degenerate,
    /// Harness validity check failed (positive control LCB, sparsity band,
    /// ceiling health, undefined forgetting denominator, or missing arm).
    InvalidHarness,
}

impl GateVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Pilot => "PILOT",
            Self::Degenerate => "DEGENERATE",
            Self::InvalidHarness => "INVALID_HARNESS",
        }
    }

    pub const fn label(self) -> &'static str {
        self.as_str()
    }

    pub const fn is_citable_as_positive(self) -> bool {
        matches!(self, Self::Pass)
    }
}

impl fmt::Display for GateVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single statistical or harness check evaluated inside [`StatisticalGate`].
#[derive(Clone, Debug, PartialEq)]
pub struct GateCheck {
    pub name: String,
    pub interval: Option<StudentTInterval>,
    pub threshold: String,
    pub passed: bool,
    pub detail: String,
}

/// A negative-control check evaluated inside [`StatisticalGate`].
#[derive(Clone, Debug, PartialEq)]
pub struct NegativeControlCheck {
    pub name: String,
    pub interval: StudentTInterval,
    pub threshold: String,
    pub passed: bool,
    /// If true, failing this negative control prevents [`GateVerdict::Pass`].
    pub gating: bool,
    pub detail: String,
}

/// Evaluated output of [`StatisticalGate::evaluate`], ready for structured
/// inspection and uniform Markdown rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct StatisticalGateReport {
    pub gate_name: String,
    pub verdict: GateVerdict,
    pub is_pilot: bool,
    pub harness_checks: Vec<GateCheck>,
    pub primary_checks: Vec<GateCheck>,
    pub negative_controls: Vec<NegativeControlCheck>,
    pub readout_audits: Vec<(String, ReadoutAudit)>,
}

impl StatisticalGateReport {
    /// Render a uniform Markdown summary with Student-t 95% CIs, Cohen's `dz`,
    /// negative controls, and readout audit table. Contains zero hardcoded
    /// verdict literals.
    pub fn render_markdown_summary(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!("## Statistical Gate ({})\n\n", self.gate_name));
        md.push_str(&format!(
            "- unified verdict: **{}**\n\n",
            self.verdict.as_str()
        ));

        md.push_str("### Primary & harness checks (95% Student-t CI)\n\n");
        md.push_str(
            "| Kind | Check | Mean | 95% Student-t CI | Cohen's dz | Threshold | Status |\n",
        );
        md.push_str("|---|---|---:|---|---:|---|---|\n");
        for (kind, checks) in [
            ("harness", &self.harness_checks),
            ("primary", &self.primary_checks),
        ] {
            for c in checks {
                let status = if c.passed { "ok" } else { "missed" };
                match &c.interval {
                    Some(iv) => {
                        md.push_str(&format!(
                            "| {kind} | {} | {:.4} | [{:.4}, {:.4}] (df={}, t={:.3}) | {} | {} | {status} |\n",
                            c.name,
                            iv.mean,
                            iv.ci95_low,
                            iv.ci95_high,
                            iv.df,
                            iv.t_crit_95,
                            iv.format_dz(),
                            c.threshold,
                        ));
                    }
                    None => {
                        md.push_str(&format!(
                            "| {kind} | {} | — | {} | — | {} | {status} |\n",
                            c.name, c.detail, c.threshold,
                        ));
                    }
                }
            }
        }
        md.push('\n');

        if !self.negative_controls.is_empty() {
            md.push_str("### Negative controls\n\n");
            md.push_str(
                "| Control | Mean | 95% Student-t CI | Cohen's dz | Criterion | Status |\n",
            );
            md.push_str("|---|---:|---|---:|---|---|\n");
            for nc in &self.negative_controls {
                let status = if nc.passed { "ok" } else { "alert" };
                md.push_str(&format!(
                    "| {} | {:.4} | [{:.4}, {:.4}] (df={}, t={:.3}) | {} | {} | {status} |\n",
                    nc.name,
                    nc.interval.mean,
                    nc.interval.ci95_low,
                    nc.interval.ci95_high,
                    nc.interval.df,
                    nc.interval.t_crit_95,
                    nc.interval.format_dz(),
                    nc.threshold,
                ));
            }
            md.push('\n');
        }

        if !self.readout_audits.is_empty() {
            md.push_str("### Readout audits\n\n");
            md.push_str(ReadoutAudit::markdown_header());
            md.push('\n');
            for (arm, audit) in &self.readout_audits {
                md.push_str(&audit.markdown_row(arm));
                md.push('\n');
            }
            md.push('\n');
        }

        md
    }
}

/// Shared statistical gate evaluator used by Gates G2, G3, and G5.
#[derive(Clone, Debug)]
pub struct StatisticalGate {
    gate_name: String,
    is_pilot: bool,
    harness_checks: Vec<GateCheck>,
    primary_checks: Vec<GateCheck>,
    negative_controls: Vec<NegativeControlCheck>,
    readout_audits: Vec<(String, ReadoutAudit)>,
}

impl StatisticalGate {
    pub fn new(gate_name: impl Into<String>, is_pilot: bool) -> Self {
        Self {
            gate_name: gate_name.into(),
            is_pilot,
            harness_checks: Vec::new(),
            primary_checks: Vec::new(),
            negative_controls: Vec::new(),
            readout_audits: Vec::new(),
        }
    }

    pub fn add_readout_audit(&mut self, arm: impl Into<String>, audit: ReadoutAudit) -> &mut Self {
        self.readout_audits.push((arm.into(), audit));
        self
    }

    pub fn add_harness_check(&mut self, check: GateCheck) -> &mut Self {
        self.harness_checks.push(check);
        self
    }

    pub fn add_primary_check(&mut self, check: GateCheck) -> &mut Self {
        self.primary_checks.push(check);
        self
    }

    pub fn add_negative_control(&mut self, check: NegativeControlCheck) -> &mut Self {
        self.negative_controls.push(check);
        self
    }

    /// Convenience helper for a paired non-inferiority check (`treatment - reference >= -margin`).
    pub fn add_paired_non_inferiority(
        &mut self,
        name: impl Into<String>,
        treatment: &[f64],
        reference: &[f64],
        margin: f64,
    ) -> StudentTInterval {
        let interval = StudentTInterval::from_paired(treatment, reference);
        let passed = interval.is_non_inferior(margin);
        self.add_primary_check(GateCheck {
            name: name.into(),
            interval: Some(interval.clone()),
            threshold: format!("CI95_low >= -{margin:.4}"),
            passed,
            detail: format!("non-inferiority margin {margin:.4}"),
        });
        interval
    }

    /// Convenience helper for a paired superiority check (`a - b > min_margin`).
    pub fn add_paired_superiority(
        &mut self,
        name: impl Into<String>,
        a: &[f64],
        b: &[f64],
        min_margin: f64,
    ) -> StudentTInterval {
        let interval = StudentTInterval::from_paired(a, b);
        let passed = interval.is_superior_gt(min_margin);
        self.add_primary_check(GateCheck {
            name: name.into(),
            interval: Some(interval.clone()),
            threshold: format!("CI95_low > {min_margin:.4}"),
            passed,
            detail: format!("paired superiority margin {min_margin:.4}"),
        });
        interval
    }

    /// Evaluate the gate using strict precedence:
    ///
    /// 1. Any fatal readout degeneracy -> [`GateVerdict::Degenerate`]
    /// 2. Any failed harness check -> [`GateVerdict::InvalidHarness`]
    /// 3. Pilot schedule or underpowered eval split -> [`GateVerdict::Pilot`]
    /// 4. All primary checks and gating negative controls pass -> [`GateVerdict::Pass`],
    ///    otherwise [`GateVerdict::Fail`].
    pub fn evaluate(self) -> StatisticalGateReport {
        let any_degenerate = self
            .readout_audits
            .iter()
            .any(|(_, audit)| audit.is_degenerate());
        let any_underpowered = self
            .readout_audits
            .iter()
            .any(|(_, audit)| audit.defects.contains(&Degeneracy::UnderpoweredEvalSet));
        let harness_ok = self.harness_checks.iter().all(|c| c.passed);
        let primary_ok = self.primary_checks.iter().all(|c| c.passed);
        let neg_controls_ok = self
            .negative_controls
            .iter()
            .filter(|c| c.gating)
            .all(|c| c.passed);

        let verdict = if any_degenerate {
            GateVerdict::Degenerate
        } else if !harness_ok {
            GateVerdict::InvalidHarness
        } else if self.is_pilot || any_underpowered {
            GateVerdict::Pilot
        } else if primary_ok && neg_controls_ok && !self.primary_checks.is_empty() {
            GateVerdict::Pass
        } else {
            GateVerdict::Fail
        };

        StatisticalGateReport {
            gate_name: self.gate_name,
            verdict,
            is_pilot: self.is_pilot,
            harness_checks: self.harness_checks,
            primary_checks: self.primary_checks,
            negative_controls: self.negative_controls,
            readout_audits: self.readout_audits,
        }
    }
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
    }

    #[test]
    fn t_critical_95_exceeds_z_and_is_monotone() {
        assert!((t_critical_95(1) - 12.7062).abs() < 1e-3);
        assert!((t_critical_95(19) - 2.0930).abs() < 1e-3);
        let mut prev = f64::INFINITY;
        for df in [1, 2, 5, 10, 19, 30, 60, 120, 500] {
            let t = t_critical_95(df);
            assert!(t > 1.95996, "t_crit_95({df}) = {t} must exceed z_95");
            assert!(t < prev, "t_crit_95 must decrease with df");
            prev = t;
        }
    }

    #[test]
    fn student_t_interval_computes_paired_ci_and_cohens_dz() {
        let a = [0.80, 0.82, 0.78, 0.81, 0.79];
        let b = [0.60, 0.61, 0.59, 0.60, 0.60];
        let iv = StudentTInterval::from_paired(&a, &b);
        assert_eq!(iv.n, 5);
        assert_eq!(iv.df, 4);
        assert!((iv.mean - 0.20).abs() < 1e-9);
        assert!(iv.t_crit_95 > 2.7);
        assert!(iv.ci95_low > 0.15 && iv.ci95_high < 0.25);
        assert!(iv.cohens_dz > 5.0);
        assert!(iv.is_superior_gt(0.10));
        assert!(iv.is_non_inferior(0.02));
        assert!(iv.clears_floor(0.15));
    }

    #[test]
    fn multiclass_readout_audit_flags_constant_single_class_and_dead_readouts() {
        let labels: Vec<u32> = (0..60).map(|i| (i % 4) as u32).collect();
        let preds_const = vec![0u32; 60];
        let mut probe_live = StimulusProbe::new();
        for i in 0..60 {
            probe_live.observe_f32(&[i as f32, 0.0, 0.0, 0.0]);
        }
        let a_const = ReadoutAudit::new_multiclass(&preds_const, &labels, 4, Some(&probe_live));
        assert!(a_const.is_degenerate());
        assert!(a_const.defects.contains(&Degeneracy::ConstantPrediction));

        let mut probe_dead = StimulusProbe::new();
        for _ in 0..60 {
            probe_dead.observe_f32(&[0.0, 0.0, 0.0, 0.0]);
        }
        let a_dead = ReadoutAudit::new_multiclass(&labels, &labels, 4, Some(&probe_dead));
        assert!(a_dead.is_degenerate());
        assert!(a_dead.defects.contains(&Degeneracy::StimulusNotDelivered));

        let single_labels = vec![2u32; 60];
        let a_single = ReadoutAudit::new_multiclass(&labels, &single_labels, 4, Some(&probe_live));
        assert!(a_single.is_degenerate());
        assert!(a_single.defects.contains(&Degeneracy::SingleClassEvalSet));

        let a_ok = ReadoutAudit::new_multiclass(&labels, &labels, 4, Some(&probe_live));
        assert!(!a_ok.is_degenerate());
        assert!((a_ok.accuracy - 1.0).abs() < 1e-6);
        assert!((a_ok.majority_class_rate - 0.25).abs() < 1e-6);
    }

    #[test]
    fn statistical_gate_enforces_precedence_and_blocks_degeneracy_and_chance() {
        let labels: Vec<bool> = (0..60).map(|i| i % 2 == 0).collect();
        let mut live_probe = StimulusProbe::new();
        let mut dead_probe = StimulusProbe::new();
        for i in 0..60 {
            live_probe.observe_f32(&[i as f32, 1.0]);
            dead_probe.observe_f32(&[0.0, 0.0]);
        }
        let healthy = ReadoutAudit::new(&labels, &labels, Some(&live_probe));
        let constant = ReadoutAudit::new(&labels, &[false; 60], Some(&live_probe));
        let dead = ReadoutAudit::new(&labels, &labels, Some(&dead_probe));

        // 1. Constant predictor -> Degenerate (never Pass).
        let mut g_const = StatisticalGate::new("test", false);
        g_const.add_readout_audit("arm", constant);
        g_const.add_primary_check(GateCheck {
            name: "primary".into(),
            interval: None,
            threshold: "ok".into(),
            passed: true,
            detail: String::new(),
        });
        assert_eq!(g_const.evaluate().verdict, GateVerdict::Degenerate);

        // 2. Dead readout -> Degenerate (never Pass).
        let mut g_dead = StatisticalGate::new("test", false);
        g_dead.add_readout_audit("arm", dead);
        g_dead.add_primary_check(GateCheck {
            name: "primary".into(),
            interval: None,
            threshold: "ok".into(),
            passed: true,
            detail: String::new(),
        });
        assert_eq!(g_dead.evaluate().verdict, GateVerdict::Degenerate);

        // 3. Chance-level tie -> Fail via gating negative control (never Pass).
        let mut g_chance = StatisticalGate::new("test", false);
        g_chance.add_readout_audit("arm", healthy);
        g_chance.add_primary_check(GateCheck {
            name: "primary".into(),
            interval: None,
            threshold: "ok".into(),
            passed: true,
            detail: String::new(),
        });
        let chance_iv = StudentTInterval::from_samples(&[0.0, 0.01, -0.01, 0.0, 0.0]);
        g_chance.add_negative_control(NegativeControlCheck {
            name: "acc_minus_chance".into(),
            interval: chance_iv.clone(),
            threshold: "CI95_low > 0".into(),
            passed: chance_iv.is_superior_gt(0.0),
            gating: true,
            detail: String::new(),
        });
        assert_eq!(g_chance.evaluate().verdict, GateVerdict::Fail);
    }
}
