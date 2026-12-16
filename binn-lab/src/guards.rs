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

use binn_learn::EvalPredictions;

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

    /// Record a pre-computed FNV-1a digest of the pre-readout state.
    pub fn observe_digest(&mut self, digest: u64) {
        self.fingerprints.insert(digest);
        self.n_observed += 1;
    }

    /// Build a probe from per-sample pre-readout digests.
    pub fn from_digests(digests: &[u64]) -> Self {
        let mut probe = Self::new();
        for &d in digests {
            probe.observe_digest(d);
        }
        probe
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
    /// Handles binary (`{0, 1}`) and arbitrary `K`-way multiclass tasks (e.g.,
    /// 20-way SHD, 10-way N-MNIST, 11-way DVS128 Gesture).
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new_multiclass(
        predictions: &[u32],
        truths: &[u32],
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

        let mut truth_counts: BTreeMap<u32, usize> = BTreeMap::new();
        for &t in truths {
            *truth_counts.entry(t).or_insert(0) += 1;
        }
        let max_truth = truth_counts.values().copied().max().unwrap_or(0);
        let majority_class_rate = if n == 0 {
            0.0
        } else {
            max_truth as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;

        let pred_set: BTreeSet<u32> = predictions.iter().copied().collect();
        let n_distinct_predictions = pred_set.len();
        let n_predicted_true = predictions.iter().filter(|&&p| p != 0).count();

        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n == 0 || truth_counts.len() <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n == 0 || n_distinct_predictions <= 1 {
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

/// Sealed accuracy value that can only be constructed by auditing per-sample
/// predictions against ground-truth labels and a [`StimulusProbe`].
///
/// The inner [`ReadoutAudit`] is private so bare `f32` values cannot be forged
/// into an `AuditedAccuracy`.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditedAccuracy {
    audit: ReadoutAudit,
}

impl AuditedAccuracy {
    /// Audit binary predictions with a mandatory [`StimulusProbe`].
    pub fn new_binary(predictions: &[bool], truths: &[bool], probe: &StimulusProbe) -> Self {
        Self {
            audit: ReadoutAudit::new(predictions, truths, Some(probe)),
        }
    }

    /// Audit multiclass predictions with a mandatory [`StimulusProbe`].
    pub fn new_multiclass(predictions: &[u32], truths: &[u32], probe: &StimulusProbe) -> Self {
        Self {
            audit: ReadoutAudit::new_multiclass(predictions, truths, Some(probe)),
        }
    }

    /// Audit a trainer's [`EvalPredictions`] carrier directly.
    pub fn from_eval(eval: &EvalPredictions) -> Self {
        let probe = StimulusProbe::from_digests(&eval.state_digests);
        Self::new_multiclass(&eval.predictions, &eval.truths, &probe)
    }

    /// Audited accuracy in `[0, 1]`.
    pub fn accuracy(&self) -> f32 {
        self.audit.accuracy
    }

    /// Underlying [`ReadoutAudit`] diagnostics.
    pub fn audit(&self) -> &ReadoutAudit {
        &self.audit
    }

    /// True if any fatal degeneracy defect is present.
    pub fn is_degenerate(&self) -> bool {
        self.audit.is_degenerate()
    }

    /// Whether accuracy statistically clears the constant-predictor baseline.
    pub fn beats_constant_predictor(&self) -> bool {
        self.audit.beats_constant_predictor()
    }

    /// Abort the run rather than write a degenerate number into a report.
    pub fn assert_non_degenerate(&self, arm: &str) {
        self.audit.assert_non_degenerate(arm);
    }

    /// Markdown diagnostics row matching [`ReadoutAudit::markdown_header`].
    pub fn markdown_row(&self, arm: &str) -> String {
        self.audit.markdown_row(arm)
    }
}

impl fmt::Display for AuditedAccuracy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.audit.fmt(f)
    }
}

/// Sealed multi-seed accuracy aggregate constructed solely from per-seed
/// [`AuditedAccuracy`] values.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditedSummary {
    mean: f32,
    variance: f32,
    n_seeds: usize,
    n_degenerate_seeds: usize,
    n_underpowered_seeds: usize,
    total_samples: usize,
    min_distinct_predictions: usize,
    min_distinct_states: usize,
    mean_majority_class_rate: f32,
}

impl AuditedSummary {
    /// Aggregate per-seed [`AuditedAccuracy`] values.
    pub fn from_seeds(seeds: &[AuditedAccuracy]) -> Self {
        if seeds.is_empty() {
            return Self {
                mean: 0.0,
                variance: 0.0,
                n_seeds: 0,
                n_degenerate_seeds: 0,
                n_underpowered_seeds: 0,
                total_samples: 0,
                min_distinct_predictions: 0,
                min_distinct_states: 0,
                mean_majority_class_rate: 0.0,
            };
        }
        let n = seeds.len();
        let mean = seeds.iter().map(|s| s.accuracy()).sum::<f32>() / n as f32;
        let variance = if n > 1 {
            seeds
                .iter()
                .map(|s| {
                    let d = s.accuracy() - mean;
                    d * d
                })
                .sum::<f32>()
                / (n - 1) as f32
        } else {
            0.0
        };
        let n_degenerate_seeds = seeds.iter().filter(|s| s.is_degenerate()).count();
        let n_underpowered_seeds = seeds
            .iter()
            .filter(|s| s.audit().defects.contains(&Degeneracy::UnderpoweredEvalSet))
            .count();
        let total_samples = seeds.iter().map(|s| s.audit().n).sum();
        let min_distinct_predictions = seeds
            .iter()
            .map(|s| s.audit().n_distinct_predictions)
            .min()
            .unwrap_or(0);
        let min_distinct_states = seeds
            .iter()
            .map(|s| s.audit().n_distinct_states.unwrap_or(0))
            .min()
            .unwrap_or(0);
        let mean_majority_class_rate = seeds
            .iter()
            .map(|s| s.audit().majority_class_rate)
            .sum::<f32>()
            / n as f32;

        Self {
            mean,
            variance,
            n_seeds: n,
            n_degenerate_seeds,
            n_underpowered_seeds,
            total_samples,
            min_distinct_predictions,
            min_distinct_states,
            mean_majority_class_rate,
        }
    }

    pub fn mean(&self) -> f32 {
        self.mean
    }

    pub fn variance(&self) -> f32 {
        self.variance
    }

    pub fn std_err(&self) -> f32 {
        if self.n_seeds <= 1 {
            0.0
        } else {
            (self.variance / self.n_seeds as f32).sqrt()
        }
    }

    pub fn n_seeds(&self) -> usize {
        self.n_seeds
    }

    pub fn n_degenerate_seeds(&self) -> usize {
        self.n_degenerate_seeds
    }

    pub fn n_underpowered_seeds(&self) -> usize {
        self.n_underpowered_seeds
    }

    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    pub fn min_distinct_predictions(&self) -> usize {
        self.min_distinct_predictions
    }

    pub fn min_distinct_states(&self) -> usize {
        self.min_distinct_states
    }

    pub fn mean_majority_class_rate(&self) -> f32 {
        self.mean_majority_class_rate
    }

    /// True if no seeds were evaluated or any seed had a fatal readout defect.
    pub fn is_degenerate(&self) -> bool {
        self.n_seeds == 0 || self.n_degenerate_seeds > 0
    }

    /// Markdown header for multi-seed readout audit tables.
    pub fn markdown_header() -> &'static str {
        "| Arm | Mean acc | SE | Seeds | Degenerate seeds | Min distinct preds | Min distinct states | Majority baseline |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|"
    }

    /// Markdown row matching [`AuditedSummary::markdown_header`].
    pub fn markdown_row(&self, arm: &str) -> String {
        format!(
            "| {arm} | {:.4} | {:.4} | {} | {} | {} | {} | {:.4} |",
            self.mean,
            self.std_err(),
            self.n_seeds,
            self.n_degenerate_seeds,
            self.min_distinct_predictions,
            self.min_distinct_states,
            self.mean_majority_class_rate,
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
    reference: &AuditedSummary,
    treatment: &AuditedSummary,
    gap_lcb: f32,
    chance: f32,
    min_accuracy: f32,
    min_gap_closed: f32,
    pilot: bool,
) -> crate::runner::GateG2Verdict {
    use crate::runner::GateG2Verdict;
    if reference.is_degenerate() || treatment.is_degenerate() {
        return GateG2Verdict::InvalidHarness;
    }
    let reference_mean = reference.mean();
    let treatment_mean = treatment.mean();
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
    /// Evaluate an audited arm against its preregistered floor.
    ///
    /// Degeneracy and harness invalidity dominate the threshold comparison, so
    /// a broken run cannot report PASS.
    pub fn evaluate(audited: &AuditedAccuracy, floor: f32, harness_valid: bool) -> Self {
        let audit = audited.audit();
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

    /// Evaluate an audited multi-seed summary against a floor.
    ///
    /// Any degenerate seed forces `Degenerate`; `n_seeds < required_seeds`
    /// forces `Underpowered`.
    pub fn evaluate_summary(
        summary: &AuditedSummary,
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
        if summary.n_seeds() < required_seeds {
            return Verdict::Underpowered;
        }
        if summary.mean() >= floor {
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
        let mut probe = StimulusProbe::new();
        for i in 0..20 {
            probe.observe_f32(&[i as f32]);
        }
        let audited = AuditedAccuracy::new_binary(&preds, &truths, &probe);
        assert!(audited
            .audit()
            .defects
            .contains(&Degeneracy::ConstantPrediction));
        assert!(audited
            .audit()
            .defects
            .contains(&Degeneracy::EqualsMajorityClass));
        assert!(audited.is_degenerate());
        assert_eq!(
            Verdict::evaluate(&audited, 0.65, true),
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
        let audited = AuditedAccuracy::new_binary(&preds, &truths, &probe);
        assert!(audited
            .audit()
            .defects
            .contains(&Degeneracy::StimulusNotDelivered));
        assert_eq!(audited.audit().n_distinct_states, Some(1));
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
        let audited = AuditedAccuracy::new_binary(&preds, &truths, &probe);
        assert!(!audited.is_degenerate(), "{audited}");
        assert!(audited.beats_constant_predictor());
        assert_eq!(Verdict::evaluate(&audited, 0.65, true), Verdict::Pass);
        audited.assert_non_degenerate("healthy");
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
        let mut probe = StimulusProbe::new();
        for i in 0..20 {
            probe.observe_f32(&[i as f32]);
        }
        let audited = AuditedAccuracy::new_binary(&preds, &truths, &probe);
        assert!(audited
            .audit()
            .defects
            .contains(&Degeneracy::UnderpoweredEvalSet));
        assert_eq!(
            Verdict::evaluate(&audited, 0.65, true),
            Verdict::Underpowered
        );
    }

    #[test]
    fn invalid_harness_dominates_threshold() {
        let truths: Vec<bool> = (0..200).map(|i| i % 2 == 0).collect();
        let preds = truths.clone();
        let mut probe = StimulusProbe::new();
        for i in 0..200 {
            probe.observe_f32(&[i as f32]);
        }
        let audited = AuditedAccuracy::new_binary(&preds, &truths, &probe);
        let v = Verdict::evaluate(&audited, 0.65, false);
        assert_eq!(v, Verdict::InvalidHarness);
        assert!(!v.is_citable_as_positive());
    }

    #[test]
    fn multiclass_constant_predictor_is_flagged() {
        // 20-way SHD constant predictor: always predicts class 7.
        let truths: Vec<u32> = (0..200).map(|i| (i % 20) as u32).collect();
        let preds = vec![7u32; 200];
        let digests: Vec<u64> = (0..200).map(|i| i as u64).collect();
        let eval = EvalPredictions::new(preds, truths, digests);
        let audited = AuditedAccuracy::from_eval(&eval);
        assert!(audited.is_degenerate());
        assert!(audited
            .audit()
            .defects
            .contains(&Degeneracy::ConstantPrediction));
        assert!((audited.audit().majority_class_rate - 0.05).abs() < 1e-6);
        assert_eq!(Verdict::evaluate(&audited, 0.10, true), Verdict::Degenerate);
    }

    #[test]
    fn multiclass_healthy_readout_passes() {
        let truths: Vec<u32> = (0..200).map(|i| (i % 20) as u32).collect();
        let preds: Vec<u32> = truths
            .iter()
            .enumerate()
            .map(|(i, &t)| if i % 5 == 0 { (t + 1) % 20 } else { t })
            .collect();
        let digests: Vec<u64> = (0..200).map(|i| i as u64 + 1).collect();
        let eval = EvalPredictions::new(preds, truths, digests);
        let audited = AuditedAccuracy::from_eval(&eval);
        assert!(!audited.is_degenerate(), "{audited}");
        assert!((audited.accuracy() - 0.80).abs() < 1e-6);
        assert!(audited.beats_constant_predictor());
        assert_eq!(Verdict::evaluate(&audited, 0.50, true), Verdict::Pass);
    }

    #[test]
    fn decide_matched_verdict_rejects_degenerate_arm() {
        let truths: Vec<u32> = (0..100).map(|i| (i % 2) as u32).collect();
        let healthy_preds: Vec<u32> = truths
            .iter()
            .enumerate()
            .map(|(i, &t)| if i % 10 == 0 { 1 - t } else { t })
            .collect();
        let const_preds = vec![0u32; 100];
        let digests: Vec<u64> = (0..100).map(|i| i as u64).collect();
        let ref_seed = AuditedAccuracy::from_eval(&EvalPredictions::new(
            healthy_preds,
            truths.clone(),
            digests.clone(),
        ));
        let bad_seed =
            AuditedAccuracy::from_eval(&EvalPredictions::new(const_preds, truths, digests));
        let ref_summary = AuditedSummary::from_seeds(&[ref_seed]);
        let bad_summary = AuditedSummary::from_seeds(&[bad_seed]);
        assert_eq!(
            decide_matched_verdict(&ref_summary, &bad_summary, 0.9, 0.5, 0.65, 0.5, false),
            crate::runner::GateG2Verdict::InvalidHarness
        );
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
}
