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

use std::collections::BTreeSet;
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

/// Full audit of a binary readout arm.
///
/// Construct one for every accuracy an experiment reports. The `Display` impl
/// is safe to paste directly into a markdown report.
#[derive(Clone, Debug)]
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

/// Best-effort peak resident set size in bytes (0 if unavailable).
pub fn peak_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        // `ps` reports RSS in KiB on Darwin.
        use std::process::Command;
        let pid = std::process::id().to_string();
        if let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                let kb: u64 = s.trim().parse().unwrap_or(0);
                return kb.saturating_mul(1024);
            }
        }
        0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

/// Disclosed parameter, schedule, optimizer, and compute budget for one benchmark arm.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmBudget {
    /// Human-readable arm identifier.
    pub arm_label: String,
    /// Trainable forward/recurrent/readout parameter count.
    pub n_params: usize,
    /// Auxiliary parameters outside the forward path (e.g., feedback matrices, critics).
    pub aux_params: usize,
    /// Training epochs over the training split.
    pub train_epochs: usize,
    /// Optimizer class (e.g., `"three_factor"`, `"sgd"`, `"adam"`).
    pub optimizer_label: String,
    /// Disclosed work counters (`source_spikes`, `synaptic_deliveries`, `cell_updates`, `plasticity_updates`).
    pub work: binn_data::WorkCounters,
    /// Elapsed wall-clock seconds for this arm.
    pub wall_secs: f64,
    /// Peak resident set size in bytes.
    pub peak_rss_bytes: u64,
}

impl ArmBudget {
    /// Markdown table header matching [`ArmBudget::markdown_row`].
    pub const fn markdown_header() -> &'static str {
        "| Arm | n_params | aux_params | train_epochs | optimizer | source_spikes | synaptic_deliveries | cell_updates | plasticity_updates | wall_secs | peak_rss_bytes |\n\
         |---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"
    }

    /// Markdown table row for this arm's disclosed budget.
    pub fn markdown_row(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.4} | {} |",
            self.arm_label,
            self.n_params,
            self.aux_params,
            self.train_epochs,
            self.optimizer_label,
            self.work.source_spikes,
            self.work.synaptic_deliveries,
            self.work.cell_updates,
            self.work.plasticity_updates,
            self.wall_secs,
            self.peak_rss_bytes,
        )
    }

    /// Total parameter count including auxiliary matrices (`n_params + aux_params`).
    #[inline]
    pub const fn total_params(&self) -> usize {
        self.n_params.saturating_add(self.aux_params)
    }
}

/// Tolerance policy enforced by [`ParityGuard::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityPolicy {
    /// Maximum allowed ratio `max(p_a, p_b) / min(p_a, p_b)` for `n_params`.
    pub max_param_ratio: f64,
    /// Maximum allowed ratio `max(e_a, e_b) / min(e_a, e_b)` for `train_epochs`.
    pub max_epoch_ratio: f64,
    /// Whether compared arms must use the same optimizer class.
    pub require_same_optimizer: bool,
    /// Whether `aux_params` are included when checking parameter-count parity.
    pub include_aux_in_param_ratio: bool,
}

impl Default for ParityPolicy {
    fn default() -> Self {
        Self {
            max_param_ratio: 1.05,
            max_epoch_ratio: 1.0,
            require_same_optimizer: true,
            include_aux_in_param_ratio: false,
        }
    }
}

impl ParityPolicy {
    /// Strict exact parity: 1.0 parameter ratio, 1.0 epoch ratio, identical optimizer.
    pub const fn strict() -> Self {
        Self {
            max_param_ratio: 1.0,
            max_epoch_ratio: 1.0,
            require_same_optimizer: true,
            include_aux_in_param_ratio: false,
        }
    }

    /// Parity policy allowing up to `max_param_ratio` parameter mismatch while
    /// enforcing exact epoch parity and matching optimizer class.
    pub const fn with_param_tolerance(max_param_ratio: f64) -> Self {
        Self {
            max_param_ratio,
            max_epoch_ratio: 1.0,
            require_same_optimizer: true,
            include_aux_in_param_ratio: false,
        }
    }

    /// Parity policy that permits different optimizer classes (e.g., local three-factor
    /// plasticity vs SGD gradient reference) while still enforcing parameter and epoch parity.
    pub const fn cross_rule_default() -> Self {
        Self {
            max_param_ratio: 1.05,
            max_epoch_ratio: 1.0,
            require_same_optimizer: false,
            include_aux_in_param_ratio: false,
        }
    }
}

/// Specific parity violation detected by [`ParityGuard::evaluate`].
#[derive(Clone, Debug, PartialEq)]
pub enum ParityViolation {
    ParameterRatioExceeded {
        treatment_params: usize,
        reference_params: usize,
        ratio: f64,
        max_allowed: f64,
    },
    EpochRatioExceeded {
        treatment_epochs: usize,
        reference_epochs: usize,
        ratio: f64,
        max_allowed: f64,
    },
    OptimizerMismatch {
        treatment_optimizer: String,
        reference_optimizer: String,
    },
}

impl fmt::Display for ParityViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParityViolation::ParameterRatioExceeded {
                treatment_params,
                reference_params,
                ratio,
                max_allowed,
            } => write!(
                f,
                "parameter mismatch: treatment={treatment_params}, reference={reference_params}, \
                 ratio={ratio:.4}x > max {max_allowed:.4}x"
            ),
            ParityViolation::EpochRatioExceeded {
                treatment_epochs,
                reference_epochs,
                ratio,
                max_allowed,
            } => write!(
                f,
                "epoch mismatch: treatment={treatment_epochs}, reference={reference_epochs}, \
                 ratio={ratio:.4}x > max {max_allowed:.4}x"
            ),
            ParityViolation::OptimizerMismatch {
                treatment_optimizer,
                reference_optimizer,
            } => write!(
                f,
                "optimizer mismatch: treatment=`{treatment_optimizer}` vs reference=`{reference_optimizer}`"
            ),
        }
    }
}

/// Output of [`ParityGuard::evaluate`], suitable for report storage and markdown rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityReport {
    pub treatment_arm: String,
    pub reference_arm: String,
    pub param_ratio: f64,
    pub total_param_ratio: f64,
    pub epoch_ratio: f64,
    pub optimizer_matched: bool,
    pub policy: ParityPolicy,
    pub violations: Vec<ParityViolation>,
}

impl ParityReport {
    /// True when no parity policy constraint was violated.
    pub fn is_valid(&self) -> bool {
        self.violations.is_empty()
    }

    /// Compact human-readable status label for markdown reports.
    pub fn status_label(&self) -> &'static str {
        if self.is_valid() {
            "OK"
        } else {
            "VIOLATED (INVALID_HARNESS)"
        }
    }

    /// Render a standardized `## Budget and parity disclosure` markdown section
    /// containing every arm's [`ArmBudget`] row and this [`ParityGuard`] summary.
    pub fn render_markdown(&self, arms: &[ArmBudget]) -> String {
        let mut md = String::new();
        md.push_str("## Budget and parity disclosure\n\n");
        md.push_str(ArmBudget::markdown_header());
        md.push('\n');
        for arm in arms {
            md.push_str(&arm.markdown_row());
            md.push('\n');
        }
        md.push('\n');
        md.push_str(&format!(
            "- **ParityGuard status:** **{}** (`{}` vs `{}`)\n\
             - **Parameter ratio (trainable):** {:.4}x (max {:.4}x); **total incl. aux:** {:.4}x\n\
             - **Epoch ratio:** {:.4}x (max {:.4}x)\n\
             - **Optimizer match:** {} (required: {})\n",
            self.status_label(),
            self.treatment_arm,
            self.reference_arm,
            self.param_ratio,
            self.policy.max_param_ratio,
            self.total_param_ratio,
            self.epoch_ratio,
            self.policy.max_epoch_ratio,
            self.optimizer_matched,
            self.policy.require_same_optimizer,
        ));
        if !self.violations.is_empty() {
            md.push_str("- **Parity violations:**\n");
            for v in &self.violations {
                md.push_str(&format!("  - {v}\n"));
            }
        }
        md.push('\n');
        md
    }
}

/// Canonical owner for benchmark budget and compute parity checks.
///
/// Every local-versus-reference runner and experiment binary evaluates its compared
/// arms through [`ParityGuard::evaluate`]. When a scientific run violates
/// [`ParityPolicy`], the verdict is downgraded to `INVALID_HARNESS`.
pub struct ParityGuard;

fn symmetric_ratio(a: usize, b: usize) -> f64 {
    if a == b {
        1.0
    } else if a == 0 || b == 0 {
        f64::INFINITY
    } else {
        (a.max(b) as f64) / (a.min(b) as f64)
    }
}

impl ParityGuard {
    /// Evaluate parameter ratio, epoch ratio, and optimizer parity between two arms.
    pub fn evaluate(
        treatment: &ArmBudget,
        reference: &ArmBudget,
        policy: ParityPolicy,
    ) -> ParityReport {
        let param_ratio = symmetric_ratio(treatment.n_params, reference.n_params);
        let total_param_ratio = symmetric_ratio(treatment.total_params(), reference.total_params());
        let epoch_ratio = symmetric_ratio(treatment.train_epochs, reference.train_epochs);
        let optimizer_matched = treatment
            .optimizer_label
            .trim()
            .eq_ignore_ascii_case(reference.optimizer_label.trim());

        let mut violations = Vec::new();
        let (checked_t_params, checked_r_params, checked_ratio) =
            if policy.include_aux_in_param_ratio {
                (
                    treatment.total_params(),
                    reference.total_params(),
                    total_param_ratio,
                )
            } else {
                (treatment.n_params, reference.n_params, param_ratio)
            };
        // Negated comparison so NaN policy bounds fail safely instead of passing.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(checked_ratio <= policy.max_param_ratio) {
            violations.push(ParityViolation::ParameterRatioExceeded {
                treatment_params: checked_t_params,
                reference_params: checked_r_params,
                ratio: checked_ratio,
                max_allowed: policy.max_param_ratio,
            });
        }
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(epoch_ratio <= policy.max_epoch_ratio) {
            violations.push(ParityViolation::EpochRatioExceeded {
                treatment_epochs: treatment.train_epochs,
                reference_epochs: reference.train_epochs,
                ratio: epoch_ratio,
                max_allowed: policy.max_epoch_ratio,
            });
        }
        if policy.require_same_optimizer && !optimizer_matched {
            violations.push(ParityViolation::OptimizerMismatch {
                treatment_optimizer: treatment.optimizer_label.clone(),
                reference_optimizer: reference.optimizer_label.clone(),
            });
        }

        ParityReport {
            treatment_arm: treatment.arm_label.clone(),
            reference_arm: reference.arm_label.clone(),
            param_ratio,
            total_param_ratio,
            epoch_ratio,
            optimizer_matched,
            policy,
            violations,
        }
    }

    /// Downgrade a scientific [`GateG2Verdict`] to `InvalidHarness` if `report`
    /// recorded any parity violation. Pilot runs remain `Pilot` while still
    /// reporting all parity violations in the markdown report.
    pub fn enforce_g2_verdict(
        report: &ParityReport,
        verdict: crate::runner::GateG2Verdict,
        scientific: bool,
    ) -> crate::runner::GateG2Verdict {
        if scientific && !report.is_valid() {
            crate::runner::GateG2Verdict::InvalidHarness
        } else {
            verdict
        }
    }

    /// Downgrade a scientific [`Verdict`] to `InvalidHarness` if `report`
    /// recorded any parity violation.
    pub fn enforce_verdict(report: &ParityReport, verdict: Verdict, scientific: bool) -> Verdict {
        if scientific && !report.is_valid() && verdict != Verdict::Degenerate {
            Verdict::InvalidHarness
        } else {
            verdict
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

    fn sample_arm(
        label: &str,
        n_params: usize,
        aux_params: usize,
        train_epochs: usize,
        optimizer_label: &str,
    ) -> ArmBudget {
        ArmBudget {
            arm_label: label.to_string(),
            n_params,
            aux_params,
            train_epochs,
            optimizer_label: optimizer_label.to_string(),
            work: binn_data::WorkCounters::default(),
            wall_secs: 0.1,
            peak_rss_bytes: 1024,
        }
    }

    #[test]
    fn parity_guard_accepts_matched_arms() {
        let treatment = sample_arm("local", 1000, 0, 20, "sgd");
        let reference = sample_arm("gradient", 1020, 0, 20, "sgd");
        let report = ParityGuard::evaluate(&treatment, &reference, ParityPolicy::default());
        assert!(report.is_valid(), "{report:?}");
        assert!((report.param_ratio - 1.02).abs() < 1e-6);
        assert!((report.epoch_ratio - 1.0).abs() < 1e-6);
        assert!(report.optimizer_matched);
        assert_eq!(
            ParityGuard::enforce_g2_verdict(&report, crate::runner::GateG2Verdict::Pass, true),
            crate::runner::GateG2Verdict::Pass
        );
    }

    #[test]
    fn parity_guard_rejects_80_to_1_epoch_mismatch_and_downgrades_verdict() {
        let treatment = sample_arm("local_assembly", 5000, 0, 1, "three_factor");
        let reference = sample_arm("gradient_reference", 5000, 0, 80, "sgd");
        let report =
            ParityGuard::evaluate(&treatment, &reference, ParityPolicy::cross_rule_default());
        assert!(!report.is_valid());
        assert!((report.epoch_ratio - 80.0).abs() < 1e-6);
        assert!(report
            .violations
            .iter()
            .any(|v| matches!(v, ParityViolation::EpochRatioExceeded { ratio, .. } if (*ratio - 80.0).abs() < 1e-6)));
        assert_eq!(
            ParityGuard::enforce_g2_verdict(&report, crate::runner::GateG2Verdict::Pass, true),
            crate::runner::GateG2Verdict::InvalidHarness
        );
        assert_eq!(
            ParityGuard::enforce_verdict(&report, Verdict::Pass, true),
            Verdict::InvalidHarness
        );
    }

    #[test]
    fn parity_guard_rejects_unmatched_parameters_and_optimizer_mismatch() {
        let treatment = sample_arm("learned_fb", 2048, 256, 40, "sgd");
        let reference = sample_arm("bptt", 16769, 0, 40, "adam");
        let report = ParityGuard::evaluate(&treatment, &reference, ParityPolicy::default());
        assert!(!report.is_valid());
        assert!(report.param_ratio > 8.0);
        assert!(!report.optimizer_matched);
        assert!(report
            .violations
            .iter()
            .any(|v| matches!(v, ParityViolation::ParameterRatioExceeded { .. })));
        assert!(report
            .violations
            .iter()
            .any(|v| matches!(v, ParityViolation::OptimizerMismatch { .. })));
        assert_eq!(
            ParityGuard::enforce_g2_verdict(&report, crate::runner::GateG2Verdict::Fail, true),
            crate::runner::GateG2Verdict::InvalidHarness
        );
        let md = report.render_markdown(&[treatment, reference]);
        assert!(md.contains("## Budget and parity disclosure"));
        assert!(md.contains("ParityGuard status"));
        assert!(md.contains("VIOLATED (INVALID_HARNESS)"));
    }
}
