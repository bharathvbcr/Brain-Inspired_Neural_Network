//! Shared anti-degeneracy evaluation pipeline: [`ReadoutAudit`], [`StimulusProbe`],
//! [`Degeneracy`], [`Verdict`], and [`EvaluatedArm`].
//!
//! Lives in `binn-core` so both `binn-learn` evaluators and `binn-lab`
//! harnesses/reports share one canonical, mandatory audit layer without
//! duplicating degeneracy logic or returning raw `f32` accuracies.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Minimum evaluation-set size below which an accuracy is reported as
/// underpowered rather than as a result.
pub const MIN_EVAL_SAMPLES: usize = 50;

/// Accuracy within this margin of the constant-predictor baseline is treated as
/// indistinguishable from predicting the majority class.
pub const CONSTANT_PREDICTOR_EPS: f32 = 1e-4;

/// z for a two-sided 95% interval.
pub const Z_95: f32 = 1.96;

/// Fraction of test samples in one predicted class above which the arm counts
/// as near-collapsed to a constant predictor.
pub const MAJORITY_PRED_MAX: f32 = 0.95;

/// Minimum fraction of evaluated samples that must produce distinct pre-readout
/// network states when a [`StimulusProbe`] is supplied.
pub const MIN_STATE_DIVERSITY: f32 = 0.05;

/// Healthy spiking activity band. Outside this range a spiking arm is silent
/// or saturated, and its accuracy says nothing about the credit rule.
pub const ACTIVITY_MIN: f32 = 0.001;
pub const ACTIVITY_MAX: f32 = 0.500;

/// Ways a reported accuracy can be an artifact rather than a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Degeneracy {
    /// Every prediction was identical: the readout ignores its input.
    ConstantPrediction,
    /// More than [`MAJORITY_PRED_MAX`] (95%) of predictions fell in one class.
    NearCollapsed,
    /// The pre-readout network state was identical across samples or below
    /// [`MIN_STATE_DIVERSITY`]: the stimulus never reached the network.
    StimulusNotDelivered,
    /// Accuracy equals the majority-class rate to within [`CONSTANT_PREDICTOR_EPS`].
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
                "more than 95% of predictions fell in a single class — readout is near-collapsed"
            }
            Degeneracy::StimulusNotDelivered => {
                "pre-readout network state lacked diversity across samples — the stimulus \
                 did not drive distinct network responses"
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
    /// balance by coincidence. The genuinely broken cases — constant or
    /// near-collapsed predictions — are caught by `ConstantPrediction` and
    /// `NearCollapsed`, which are fatal.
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
/// Evaluators accumulate a fingerprint of whatever the readout reads
/// (membrane vector, hidden rate vector, winner set, score vector) and the
/// audit checks that more than one distinct state was observed and that
/// [`StimulusProbe::state_diversity`] clears [`MIN_STATE_DIVERSITY`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StimulusProbe {
    fingerprints: BTreeSet<u64>,
    n_observed: usize,
}

impl StimulusProbe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the pre-readout `f32` state vector the readout is about to consume.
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

/// Full audit of a binary or multi-class readout arm.
///
/// Construct one for every accuracy an experiment reports. The `Display` impl
/// and [`ReadoutAudit::markdown_row`] are safe to render directly in reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutAudit {
    pub n: usize,
    pub n_correct: usize,
    pub accuracy: f32,
    /// Fraction of ground-truth labels equal to the majority class.
    pub majority_class_rate: f32,
    /// Best accuracy achievable by always predicting one constant class.
    pub constant_predictor_accuracy: f32,
    /// Count of predictions equal to `true` (binary) or class `1` (multi-class).
    pub n_predicted_true: usize,
    /// Number of distinct predicted classes observed.
    pub n_distinct_predictions: usize,
    /// Fraction of predictions assigned to the single most-predicted class.
    pub majority_pred_frac: f32,
    /// Number of distinct ground-truth classes present in the evaluation set.
    pub n_distinct_classes: usize,
    /// Distinct pre-readout states, when a [`StimulusProbe`] was supplied.
    pub n_distinct_states: Option<usize>,
    /// Pre-readout state diversity (`n_distinct_states / n_observed`), when a
    /// [`StimulusProbe`] was supplied.
    pub state_diversity: Option<f32>,
    /// Wilson 95% lower bound on accuracy.
    pub accuracy_lcb95: f32,
    /// Wilson 95% upper bound on accuracy.
    pub accuracy_ucb95: f32,
    pub defects: Vec<Degeneracy>,
}

impl ReadoutAudit {
    /// Audit binary predictions against binary ground truth.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()`.
    pub fn new(predictions: &[bool], truths: &[bool], probe: Option<&StimulusProbe>) -> Self {
        let preds: Vec<u32> = predictions.iter().map(|&p| u32::from(p)).collect();
        let trs: Vec<u32> = truths.iter().map(|&t| u32::from(t)).collect();
        Self::new_multiclass(&preds, &trs, probe)
    }

    /// Audit multi-class (or binary) `u32` predictions against ground truth.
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
        let n_distinct_classes = truth_counts.len();
        let majority_truth_count = truth_counts.values().copied().max().unwrap_or(0);
        let majority_class_rate = if n == 0 {
            0.0
        } else {
            majority_truth_count as f32 / n as f32
        };
        let constant_predictor_accuracy = majority_class_rate;

        let mut pred_counts: BTreeMap<u32, usize> = BTreeMap::new();
        for &p in predictions {
            *pred_counts.entry(p).or_insert(0) += 1;
        }
        let n_distinct_predictions = pred_counts.len();
        let n_predicted_true = pred_counts.get(&1).copied().unwrap_or(0);
        let majority_pred_count = pred_counts.values().copied().max().unwrap_or(0);
        let majority_pred_frac = if n == 0 {
            0.0
        } else {
            majority_pred_count as f32 / n as f32
        };

        let (accuracy_lcb95, accuracy_ucb95) = wilson_interval(n_correct, n, Z_95);

        let mut defects = Vec::new();
        if n < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n > 0 && n_distinct_classes <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        } else if n > 0 && majority_pred_frac > MAJORITY_PRED_MAX {
            defects.push(Degeneracy::NearCollapsed);
        }
        if n > 0 && (accuracy - constant_predictor_accuracy).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }

        let n_distinct_states = probe.map(|p| p.n_distinct_states());
        let state_diversity = probe.map(|p| p.state_diversity());
        if let Some(p) = probe {
            if n > 1 && (p.n_distinct_states() <= 1 || p.state_diversity() < MIN_STATE_DIVERSITY) {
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
            majority_pred_frac,
            n_distinct_classes,
            n_distinct_states,
            state_diversity,
            accuracy_lcb95,
            accuracy_ucb95,
            defects,
        }
    }

    /// Construct a degenerate empty audit representing a diverged run.
    pub fn diverged() -> Self {
        Self {
            n: 0,
            n_correct: 0,
            accuracy: 0.0,
            majority_class_rate: 0.0,
            constant_predictor_accuracy: 0.0,
            n_predicted_true: 0,
            n_distinct_predictions: 0,
            majority_pred_frac: 1.0,
            n_distinct_classes: 0,
            n_distinct_states: Some(0),
            state_diversity: Some(0.0),
            accuracy_lcb95: 0.0,
            accuracy_ucb95: 1.0,
            defects: vec![
                Degeneracy::ConstantPrediction,
                Degeneracy::UnderpoweredEvalSet,
            ],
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
    /// constant predictor (`accuracy_lcb95 > constant_predictor_accuracy`).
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
                 {:.4}\n{details}\n  (n={}, distinct predictions={}, majority pred frac={:.4}, \
                 distinct states={:?}, state diversity={:?}, majority-class rate={:.4})",
                self.accuracy,
                self.n,
                self.n_distinct_predictions,
                self.majority_pred_frac,
                self.n_distinct_states,
                self.state_diversity,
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
             distinct predictions={}, majority_pred_frac={:.4}, distinct states={:?}, defects={:?}",
            self.accuracy,
            self.accuracy_lcb95,
            self.accuracy_ucb95,
            self.n,
            self.constant_predictor_accuracy,
            self.n_distinct_predictions,
            self.majority_pred_frac,
            self.n_distinct_states,
            self.defects
        )
    }
}

/// Optional spiking/activity diagnostics captured alongside a [`ReadoutAudit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivityDiagnostics {
    /// Mean spikes per neuron per timestep at evaluation time.
    pub mean_activity: f32,
    /// Training produced non-finite weights or activity.
    pub diverged: bool,
}

impl ActivityDiagnostics {
    /// Reasons the spiking activity invalidates the arm, empty when healthy.
    pub fn defects(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if self.diverged {
            v.push("DIVERGED (non-finite weights or activity during training)");
            return v;
        }
        if !self.mean_activity.is_finite() {
            v.push("NON-FINITE ACTIVITY");
        } else if self.mean_activity < ACTIVITY_MIN {
            v.push("SILENT (hidden layer barely spikes)");
        } else if self.mean_activity > ACTIVITY_MAX {
            v.push("SATURATED (runaway recurrent activity)");
        }
        v
    }

    pub fn is_degenerate(&self) -> bool {
        !self.defects().is_empty()
    }
}

/// Mandatory evaluation result returned by every `binn-learn` evaluator.
///
/// Couples accuracy to its [`ReadoutAudit`] (populated with a [`StimulusProbe`]),
/// evaluation loss, and optional spiking activity diagnostics so callers cannot
/// obtain an accuracy without also carrying its readout audit.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluatedArm {
    /// Human-readable arm label.
    pub label: &'static str,
    /// Full anti-degeneracy readout audit.
    pub audit: ReadoutAudit,
    /// Mean evaluation loss (cross-entropy / BCE).
    pub loss: f32,
    /// Optional hidden-layer spiking activity and divergence diagnostics.
    pub activity: Option<ActivityDiagnostics>,
    /// Per-example predicted class labels.
    pub predictions: Vec<u32>,
    /// Whether evaluation verified that parameters did not mutate during test.
    pub no_test_update: bool,
}

impl EvaluatedArm {
    /// Construct an [`EvaluatedArm`] from an audit and loss.
    pub fn new(label: &'static str, audit: ReadoutAudit, loss: f32) -> Self {
        Self {
            label,
            audit,
            loss,
            activity: None,
            predictions: Vec::new(),
            no_test_update: true,
        }
    }

    /// Attach spiking/activity diagnostics.
    pub fn with_activity(mut self, mean_activity: f32, diverged: bool) -> Self {
        self.activity = Some(ActivityDiagnostics {
            mean_activity,
            diverged,
        });
        self
    }

    /// Attach per-example predicted labels.
    pub fn with_predictions(mut self, predictions: Vec<u32>) -> Self {
        self.predictions = predictions;
        self
    }

    /// Record whether test evaluation verified no weight updates occurred.
    pub fn with_no_test_update(mut self, no_test_update: bool) -> Self {
        self.no_test_update = no_test_update;
        self
    }

    /// Sentinel result for a run that diverged to non-finite weights or activity.
    pub fn diverged(label: &'static str) -> Self {
        Self {
            label,
            audit: ReadoutAudit::diverged(),
            loss: f32::NAN,
            activity: Some(ActivityDiagnostics {
                mean_activity: f32::NAN,
                diverged: true,
            }),
            predictions: Vec::new(),
            no_test_update: true,
        }
    }

    /// Held-out accuracy from the underlying [`ReadoutAudit`].
    #[inline]
    pub fn accuracy(&self) -> f32 {
        self.audit.accuracy
    }

    /// Mean spiking activity when activity diagnostics were recorded.
    #[inline]
    pub fn mean_activity(&self) -> Option<f32> {
        self.activity.map(|a| a.mean_activity)
    }

    /// Whether training diverged to non-finite weights or activity.
    #[inline]
    pub fn is_diverged(&self) -> bool {
        self.activity.is_some_and(|a| a.diverged)
    }

    /// Whether this arm has any fatal readout or activity defect.
    pub fn is_degenerate(&self) -> bool {
        self.audit.is_degenerate() || self.activity.is_some_and(|a| a.is_degenerate())
    }

    /// Human-readable list of all fatal readout and activity defects (empty when healthy).
    pub fn defects(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if let Some(act) = self.activity {
            if act.diverged {
                out.push("DIVERGED (non-finite weights or activity during training)");
                return out;
            }
        }
        for d in self.audit.fatal_defects() {
            match d {
                Degeneracy::ConstantPrediction => {
                    out.push("COLLAPSED (predicts a single class)");
                }
                Degeneracy::NearCollapsed => {
                    out.push("NEAR-COLLAPSED (>95% of predictions in one class)");
                }
                Degeneracy::StimulusNotDelivered => {
                    out.push("STIMULUS NOT DELIVERED (low pre-readout state diversity)");
                }
                Degeneracy::SingleClassEvalSet => {
                    out.push("SINGLE-CLASS EVAL SET");
                }
                Degeneracy::EqualsMajorityClass | Degeneracy::UnderpoweredEvalSet => {}
            }
        }
        if let Some(act) = self.activity {
            out.extend(act.defects());
        }
        out
    }

    /// Evaluate this arm against a preregistered floor using [`Verdict::evaluate`].
    pub fn verdict(&self, floor: f32, harness_valid: bool) -> Verdict {
        if self.is_degenerate() {
            return Verdict::Degenerate;
        }
        Verdict::evaluate(&self.audit, floor, harness_valid)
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
    /// Degeneracy and harness invalidity dominate the threshold comparison, and
    /// [`Verdict::Pass`] requires `audit.accuracy_lcb95 > audit.constant_predictor_accuracy`
    /// so an arm that does not statistically beat the constant predictor cannot pass.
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

    /// Evaluate a multi-seed collection of [`EvaluatedArm`]s against a floor.
    ///
    /// Blocks [`Verdict::Pass`] whenever any seed is degenerate, fewer than
    /// `required_seeds` were evaluated, the harness is invalid, or the pooled
    /// 95% lower confidence bound fails to clear the constant-predictor baseline.
    pub fn evaluate_arms(
        arms: &[&EvaluatedArm],
        floor: f32,
        required_seeds: usize,
        harness_valid: bool,
    ) -> Self {
        if arms.iter().any(|arm| arm.is_degenerate()) {
            return Verdict::Degenerate;
        }
        if !harness_valid {
            return Verdict::InvalidHarness;
        }
        if arms.is_empty() || arms.len() < required_seeds {
            return Verdict::Underpowered;
        }
        let total_n: usize = arms.iter().map(|a| a.audit.n).sum();
        let total_correct: usize = arms.iter().map(|a| a.audit.n_correct).sum();
        if total_n < MIN_EVAL_SAMPLES {
            return Verdict::Underpowered;
        }
        let mean_acc = arms.iter().map(|a| a.accuracy()).sum::<f32>() / arms.len() as f32;
        let max_const = arms
            .iter()
            .map(|a| a.audit.constant_predictor_accuracy)
            .fold(0.0f32, f32::max);
        let (pooled_lcb95, _) = wilson_interval(total_correct, total_n, Z_95);
        if mean_acc >= floor && pooled_lcb95 > max_const {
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
    pub const fn is_citable_as_positive(self) -> bool {
        matches!(self, Verdict::Pass)
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_predictor_is_flagged() {
        let preds = vec![true; 20];
        let truths: Vec<bool> = (0..20)
            .map(|i| i % 20 != 0 && i % 20 != 3 && i % 20 != 7)
            .collect();
        let audit = ReadoutAudit::new(&preds, &truths, None);
        assert!(audit.defects.contains(&Degeneracy::ConstantPrediction));
        assert!(audit.defects.contains(&Degeneracy::EqualsMajorityClass));
        assert!(audit.is_degenerate());
        assert_eq!(Verdict::evaluate(&audit, 0.65, true), Verdict::Degenerate);
    }

    #[test]
    fn multiclass_audit_computes_histograms_and_near_collapsed() {
        // 100 samples across 4 balanced classes, but 96% predicted as class 0.
        let truths: Vec<u32> = (0..100).map(|i| (i % 4) as u32).collect();
        let mut preds = vec![0u32; 100];
        preds[1] = 1;
        preds[2] = 2;
        preds[3] = 3;
        preds[4] = 1;
        let audit = ReadoutAudit::new_multiclass(&preds, &truths, None);
        assert_eq!(audit.n_distinct_classes, 4);
        assert_eq!(audit.n_distinct_predictions, 4);
        assert!((audit.majority_class_rate - 0.25).abs() < 1e-6);
        assert!((audit.majority_pred_frac - 0.96).abs() < 1e-6);
        assert!(audit.defects.contains(&Degeneracy::NearCollapsed));
        assert!(audit.is_degenerate());
        assert_eq!(Verdict::evaluate(&audit, 0.10, true), Verdict::Degenerate);
    }

    #[test]
    fn low_state_diversity_flags_stimulus_not_delivered() {
        let mut probe = StimulusProbe::new();
        // Only 2 distinct states over 100 samples -> diversity = 0.02 < MIN_STATE_DIVERSITY (0.05).
        for i in 0..100 {
            let v = if i % 2 == 0 { 0.0 } else { 1.0 };
            probe.observe_f32(&[v, 0.0]);
        }
        assert!(probe.state_diversity() < MIN_STATE_DIVERSITY);
        let truths: Vec<u32> = (0..100).map(|i| (i % 2) as u32).collect();
        let preds = truths.clone();
        let audit = ReadoutAudit::new_multiclass(&preds, &truths, Some(&probe));
        assert!(audit.defects.contains(&Degeneracy::StimulusNotDelivered));
        assert!(audit.is_degenerate());
        assert_eq!(Verdict::evaluate(&audit, 0.50, true), Verdict::Degenerate);
    }

    #[test]
    fn verdict_pass_requires_lcb95_above_constant_predictor() {
        // 100 balanced binary samples, 56% accuracy: above a 0.55 floor,
        // but Wilson LCB95 (~0.462) does NOT beat the 0.50 constant predictor.
        let truths: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let mut preds = truths.clone();
        for p in preds.iter_mut().take(44) {
            *p = !*p;
        }
        let mut probe = StimulusProbe::new();
        for i in 0..100 {
            probe.observe_f32(&[i as f32]);
        }
        let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));
        assert!(!audit.is_degenerate());
        assert!(audit.accuracy >= 0.55);
        assert!(!audit.beats_constant_predictor());
        assert_eq!(
            Verdict::evaluate(&audit, 0.55, true),
            Verdict::Fail,
            "accuracy_lcb95 <= constant_predictor_accuracy must not PASS"
        );
    }

    #[test]
    fn evaluated_arm_and_multi_seed_verdict_block_degenerate_seed() {
        let truths: Vec<u32> = (0..100).map(|i| (i % 5) as u32).collect();
        let good_preds = truths.clone();
        let bad_preds = vec![0u32; 100];
        let mut probe = StimulusProbe::new();
        for i in 0..100 {
            probe.observe_f32(&[i as f32, (i * 3) as f32]);
        }
        let good = EvaluatedArm::new(
            "arm",
            ReadoutAudit::new_multiclass(&good_preds, &truths, Some(&probe)),
            0.1,
        );
        let bad = EvaluatedArm::new(
            "arm",
            ReadoutAudit::new_multiclass(&bad_preds, &truths, Some(&probe)),
            1.6,
        );
        assert_eq!(good.verdict(0.50, true), Verdict::Pass);
        assert_eq!(bad.verdict(0.50, true), Verdict::Degenerate);
        assert_eq!(
            Verdict::evaluate_arms(&[&good, &bad], 0.50, 2, true),
            Verdict::Degenerate
        );
        assert_eq!(
            Verdict::evaluate_arms(&[&good, &good], 0.50, 2, true),
            Verdict::Pass
        );
    }
}
