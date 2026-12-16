//! Unified benchmark execution, budget matching, parity gating, and report rendering.
//!
//! All local-versus-backprop benchmark suites in `binn-lab` route arm execution
//! through [`BenchmarkHarness`]. The harness executes the local arm first, extracts
//! its exact [`BudgetTarget`] (`n_params`, `train_epochs`, and [`WorkCounters`]),
//! passes that target to reference and contrast arms, enforces a parity gate before
//! final verdicts are issued, and renders the canonical markdown budget and parity
//! section via [`BenchmarkHarness::render_budget_section`].

use binn_data::{Metrics, WorkCosts, WorkCounters};

use crate::runner::BudgetDisclosure;

/// Default maximum relative parameter difference `|ref - local| / max(local, 1)`.
pub const DEFAULT_MAX_PARAM_REL_DIFF: f64 = 0.10;

/// Default maximum epoch ratio `max(ref, local) / max(min(ref, local), 1)`.
pub const DEFAULT_MAX_EPOCH_RATIO: f64 = 1.0;

/// Role of an arm within a benchmark comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmRole {
    /// Primary local-learning arm under test; executed first to define [`BudgetTarget`].
    Local,
    /// Gradient or eligibility reference arm; gated for parameter and epoch parity.
    Reference,
    /// Secondary contrast or ablation arm; metered and disclosed in the budget table.
    Contrast,
}

impl ArmRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Reference => "reference",
            Self::Contrast => "contrast",
        }
    }
}

/// Resource budget extracted from the local arm before constructing reference arms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetTarget {
    pub n_params: usize,
    pub train_epochs: usize,
    pub work: WorkCounters,
}

/// Measured execution outcome for one benchmark arm, carrying an optional runner payload.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredArm<T = ()> {
    pub label: String,
    pub role: ArmRole,
    pub accuracy: f32,
    pub activity_sparsity: f32,
    pub n_cells: usize,
    pub n_params: usize,
    pub train_epochs: usize,
    pub work: WorkCounters,
    pub wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub work_per_accuracy: f64,
    pub payload: T,
}

/// Payload-free summary of a [`MeasuredArm`] suitable for reports and markdown rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredArmSummary {
    pub label: String,
    pub role: ArmRole,
    pub accuracy: f32,
    pub activity_sparsity: f32,
    pub n_cells: usize,
    pub n_params: usize,
    pub train_epochs: usize,
    pub work: WorkCounters,
    pub wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub work_per_accuracy: f64,
}

impl<T> MeasuredArm<T> {
    /// Extract the payload-free summary for report storage and markdown rendering.
    pub fn summary(&self) -> MeasuredArmSummary {
        MeasuredArmSummary {
            label: self.label.clone(),
            role: self.role,
            accuracy: self.accuracy,
            activity_sparsity: self.activity_sparsity,
            n_cells: self.n_cells,
            n_params: self.n_params,
            train_epochs: self.train_epochs,
            work: self.work,
            wall_secs: self.wall_secs,
            peak_rss_bytes: self.peak_rss_bytes,
            work_per_accuracy: self.work_per_accuracy,
        }
    }

    /// Extract the [`BudgetTarget`] defined by this arm's measured execution.
    pub fn budget_target(&self) -> BudgetTarget {
        BudgetTarget {
            n_params: self.n_params,
            train_epochs: self.train_epochs,
            work: self.work,
        }
    }

    /// Convert to legacy [`BudgetDisclosure`] for backward-compatible fields.
    pub fn to_budget_disclosure(&self) -> BudgetDisclosure {
        BudgetDisclosure {
            n_cells: self.n_cells,
            n_params: self.n_params,
            work: self.work,
            wall_secs: self.wall_secs,
            peak_rss_bytes: self.peak_rss_bytes,
            work_per_accuracy: self.work_per_accuracy,
        }
    }
}

/// One executable arm inside a [`BenchmarkHarness`] run.
pub trait BenchmarkArm {
    type Output;

    /// Stable arm identifier shown in reports and parity checks.
    fn label(&self) -> &str;

    /// Whether this arm is the local arm, a parity-gated reference, or a contrast arm.
    fn role(&self) -> ArmRole;

    /// Execute the arm.
    ///
    /// Local arms receive `None`; reference and contrast arms receive `Some(target)`
    /// extracted from the local arm's completed execution.
    fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<Self::Output>;
}

/// Policy governing parameter and epoch parity gating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityPolicy {
    /// Maximum allowed relative parameter difference `|arm - local| / max(local, 1)`.
    pub max_param_rel_diff: f64,
    /// Maximum allowed epoch ratio `max(arm, local) / max(min(arm, local), 1)`.
    pub max_epoch_ratio: f64,
    /// When `true`, mismatches emit an explicit legacy compatibility banner instead
    /// of forcing `INVALID_HARNESS` (preserves pinned historical presets).
    pub legacy_compat: bool,
}

impl ParityPolicy {
    /// Strict parity policy: references must match local parameters within 10% and
    /// train for the exact same number of epochs.
    pub const fn strict() -> Self {
        Self {
            max_param_rel_diff: DEFAULT_MAX_PARAM_REL_DIFF,
            max_epoch_ratio: DEFAULT_MAX_EPOCH_RATIO,
            legacy_compat: false,
        }
    }

    /// Legacy compatibility policy for pinned historical presets (`Config::c1_default()`,
    /// quick presets, etc.): measures and discloses exact ratios with a mismatch banner
    /// without altering legacy verdicts or hashes.
    pub const fn legacy_compat() -> Self {
        Self {
            max_param_rel_diff: DEFAULT_MAX_PARAM_REL_DIFF,
            max_epoch_ratio: DEFAULT_MAX_EPOCH_RATIO,
            legacy_compat: true,
        }
    }
}

impl Default for ParityPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

/// Overall parity status for a benchmark run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParityStatus {
    /// All reference arms satisfied parameter and epoch parity tolerances.
    ParityOk,
    /// At least one reference arm violated parity under strict enforcement.
    InvalidHarness,
    /// At least one reference arm violated parity under legacy compatibility mode.
    LegacyMismatchBanner,
}

impl ParityStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParityOk => "PARITY_OK",
            Self::InvalidHarness => "INVALID_HARNESS",
            Self::LegacyMismatchBanner => "LEGACY_MISMATCH",
        }
    }
}

/// Per-reference parity check against the local arm's [`BudgetTarget`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArmParityCheck {
    pub arm_label: String,
    pub role: ArmRole,
    pub local_params: usize,
    pub arm_params: usize,
    /// Exact ratio `arm_params / max(local_params, 1)`.
    pub param_ratio: f64,
    /// Relative difference `|arm_params - local_params| / max(local_params, 1)`.
    pub param_rel_diff: f64,
    pub local_epochs: usize,
    pub arm_epochs: usize,
    /// Exact ratio `arm_epochs / max(local_epochs, 1)`.
    pub epoch_ratio: f64,
    pub params_ok: bool,
    pub epochs_ok: bool,
    pub passed: bool,
}

/// Aggregated parity report for a harness run.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityReport {
    pub status: ParityStatus,
    pub local_target: BudgetTarget,
    pub checks: Vec<ArmParityCheck>,
}

impl ParityReport {
    /// Empty passing report (used when constructing synthetic reports in unit tests).
    pub fn empty_ok() -> Self {
        Self {
            status: ParityStatus::ParityOk,
            local_target: BudgetTarget::default(),
            checks: Vec::new(),
        }
    }

    /// Returns `true` when all reference arms passed parity checks.
    pub fn is_ok(&self) -> bool {
        self.status == ParityStatus::ParityOk
    }

    /// Returns `true` when strict parity enforcement requires an `INVALID_HARNESS` verdict.
    pub fn requires_invalid_harness(&self) -> bool {
        self.status == ParityStatus::InvalidHarness
    }

    /// Returns `true` when legacy compatibility mode detected a budget mismatch.
    pub fn is_legacy_mismatch(&self) -> bool {
        self.status == ParityStatus::LegacyMismatchBanner
    }
}

/// Complete result of executing local and reference/contrast arms via [`BenchmarkHarness`].
#[derive(Clone, Debug, PartialEq)]
pub struct HarnessRun<T = ()> {
    pub local: MeasuredArm<T>,
    pub budget_target: BudgetTarget,
    pub references: Vec<MeasuredArm<T>>,
    pub parity: ParityReport,
}

impl<T> HarnessRun<T> {
    /// Summaries of all executed arms (local first, followed by references/contrasts).
    pub fn summaries(&self) -> Vec<MeasuredArmSummary> {
        let mut out = Vec::with_capacity(1 + self.references.len());
        out.push(self.local.summary());
        for arm in &self.references {
            out.push(arm.summary());
        }
        out
    }

    /// Render the canonical markdown budget and parity section for this run.
    pub fn render_budget_section(&self) -> String {
        let summaries = self.summaries();
        BenchmarkHarness::render_budget_section(&summaries, &self.parity)
    }
}

/// Unified benchmark execution, parity gating, and budget reporting harness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchmarkHarness {
    policy: ParityPolicy,
}

impl Default for BenchmarkHarness {
    fn default() -> Self {
        Self::strict()
    }
}

impl BenchmarkHarness {
    /// Construct a harness with an explicit [`ParityPolicy`].
    pub const fn new(policy: ParityPolicy) -> Self {
        Self { policy }
    }

    /// Construct a strict parity-enforcing harness.
    pub const fn strict() -> Self {
        Self {
            policy: ParityPolicy::strict(),
        }
    }

    /// Construct a legacy-compatibility harness for pinned historical presets.
    pub const fn legacy_compat() -> Self {
        Self {
            policy: ParityPolicy::legacy_compat(),
        }
    }

    /// Active parity policy.
    pub const fn policy(&self) -> ParityPolicy {
        self.policy
    }

    /// Whether this harness is running in legacy compatibility mode.
    pub const fn is_legacy_compat(&self) -> bool {
        self.policy.legacy_compat
    }

    /// Execute the local arm first, extract its [`BudgetTarget`], execute all
    /// reference/contrast arms with that target, and evaluate parity.
    pub fn run<T>(
        &self,
        local: &mut dyn BenchmarkArm<Output = T>,
        others: &mut [&mut dyn BenchmarkArm<Output = T>],
    ) -> HarnessRun<T> {
        assert_eq!(
            local.role(),
            ArmRole::Local,
            "BenchmarkHarness::run requires a local arm first (got {:?} for `{}`)",
            local.role(),
            local.label()
        );
        let local_measured = local.run(None);
        let budget_target = local_measured.budget_target();

        let mut references = Vec::with_capacity(others.len());
        for arm in others.iter_mut() {
            references.push(arm.run(Some(budget_target)));
        }

        let ref_summaries: Vec<MeasuredArmSummary> =
            references.iter().map(MeasuredArm::summary).collect();
        let parity = self.evaluate_parity(budget_target, &ref_summaries);

        HarnessRun {
            local: local_measured,
            budget_target,
            references,
            parity,
        }
    }

    /// Evaluate parity of measured reference arms against `local_target`.
    pub fn evaluate_parity(
        &self,
        local_target: BudgetTarget,
        arms: &[MeasuredArmSummary],
    ) -> ParityReport {
        let mut checks = Vec::new();
        let mut any_failed = false;

        for arm in arms {
            if arm.role != ArmRole::Reference {
                continue;
            }
            let local_p = local_target.n_params.max(1) as f64;
            let arm_p = arm.n_params as f64;
            let param_ratio = arm_p / local_p;
            let param_rel_diff = (arm_p - local_target.n_params as f64).abs() / local_p;
            let params_ok = param_rel_diff <= self.policy.max_param_rel_diff + 1e-12;

            let local_e = local_target.train_epochs.max(1) as f64;
            let arm_e = arm.train_epochs as f64;
            let epoch_ratio = arm_e / local_e;
            let symmetric_epoch_ratio = if arm.train_epochs == 0 || local_target.train_epochs == 0 {
                if arm.train_epochs == local_target.train_epochs {
                    1.0
                } else {
                    f64::INFINITY
                }
            } else {
                let hi = arm.train_epochs.max(local_target.train_epochs) as f64;
                let lo = arm.train_epochs.min(local_target.train_epochs) as f64;
                hi / lo
            };
            let epochs_ok = symmetric_epoch_ratio <= self.policy.max_epoch_ratio + 1e-12;

            let passed = params_ok && epochs_ok;
            if !passed {
                any_failed = true;
            }
            checks.push(ArmParityCheck {
                arm_label: arm.label.clone(),
                role: arm.role,
                local_params: local_target.n_params,
                arm_params: arm.n_params,
                param_ratio,
                param_rel_diff,
                local_epochs: local_target.train_epochs,
                arm_epochs: arm.train_epochs,
                epoch_ratio,
                params_ok,
                epochs_ok,
                passed,
            });
        }

        let status = if !any_failed {
            ParityStatus::ParityOk
        } else if self.policy.legacy_compat {
            ParityStatus::LegacyMismatchBanner
        } else {
            ParityStatus::InvalidHarness
        };

        ParityReport {
            status,
            local_target,
            checks,
        }
    }

    /// Canonical markdown renderer for parameter/compute budgets and parity gating.
    ///
    /// No runner should format budget or parity tables manually; every suite
    /// delegates here.
    pub fn render_budget_section(arms: &[MeasuredArmSummary], parity: &ParityReport) -> String {
        let mut md = String::new();
        md.push_str("## Parameter / compute budgets\n\n");
        md.push_str(&format!(
            "- harness parity: **{}** (local budget: {} params, {} train epochs)\n\n",
            parity.status.as_str(),
            parity.local_target.n_params,
            parity.local_target.train_epochs,
        ));

        match parity.status {
            ParityStatus::ParityOk => {}
            ParityStatus::LegacyMismatchBanner => {
                md.push_str(
                    "> **LEGACY COMPATIBILITY MISMATCH BANNER:** This run uses a pinned legacy \
                     preset whose reference arm(s) do not match the local arm's parameter count \
                     or training epoch budget. Historical replay hashes and verdicts are preserved \
                     for auditability; see exact ratios below.\n\n",
                );
            }
            ParityStatus::InvalidHarness => {
                md.push_str(
                    "> **PARITY GATE FAILED (`INVALID_HARNESS`):** At least one reference arm \
                     violated parameter or epoch parity against the local arm's measured budget. \
                     Scientific PASS/FAIL claims are prohibited until parity is restored.\n\n",
                );
            }
        }

        md.push_str(
            "| condition | role | n_cells | n_params | train_epochs | wall_secs | peak_rss_bytes | work_per_accuracy | spikes | deliveries | cell_updates | plasticity | event_work | naive_activity_work | work_vs_activity |\n",
        );
        md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for arm in arms {
            let sparsity = arm.activity_sparsity.clamp(0.0, 1.0);
            let acct = Metrics::activity_compute_account(
                arm.work,
                WorkCosts::unit(),
                arm.n_cells,
                sparsity,
            );
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {:.4} | {} | {:.4} | {} | {} | {} | {} | {:.1} | {:.1} | {:.2} |\n",
                arm.label,
                arm.role.as_str(),
                arm.n_cells,
                arm.n_params,
                arm.train_epochs,
                arm.wall_secs,
                arm.peak_rss_bytes,
                arm.work_per_accuracy,
                arm.work.source_spikes,
                arm.work.synaptic_deliveries,
                arm.work.cell_updates,
                arm.work.plasticity_updates,
                acct.event_work,
                acct.naive_activity_work,
                acct.work_vs_activity_ratio
            ));
        }

        if !parity.checks.is_empty() {
            md.push_str("\n### Parity gate\n\n");
            md.push_str(
                "| reference arm | local_params | arm_params | param_ratio | local_epochs | arm_epochs | epoch_ratio | status |\n",
            );
            md.push_str("|---|---:|---:|---:|---:|---:|---:|---|\n");
            for check in &parity.checks {
                let row_status = if check.passed {
                    "PARITY_OK"
                } else if parity.is_legacy_mismatch() {
                    "LEGACY_MISMATCH"
                } else {
                    "INVALID_HARNESS"
                };
                md.push_str(&format!(
                    "| {} | {} | {} | {:.4}x | {} | {} | {:.4}x | {} |\n",
                    check.arm_label,
                    check.local_params,
                    check.arm_params,
                    check.param_ratio,
                    check.local_epochs,
                    check.arm_epochs,
                    check.epoch_ratio,
                    row_status,
                ));
            }
        }
        md.push('\n');
        md
    }
}

/// Convenience helper for computing `work_per_accuracy` with a safe floor on accuracy.
pub fn safe_work_per_accuracy(work: WorkCounters, accuracy: f32) -> f64 {
    Metrics::work_per_accuracy(work, WorkCosts::unit(), accuracy.max(1e-6) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_learn::{
        EpropReference, ParameterCount, SurrogateLifReference, DEFAULT_SURROGATE_BETA,
    };

    struct SyntheticLocalArm {
        n_params: usize,
        epochs: usize,
    }

    impl BenchmarkArm for SyntheticLocalArm {
        type Output = ();

        fn label(&self) -> &str {
            "local-assembly"
        }

        fn role(&self) -> ArmRole {
            ArmRole::Local
        }

        fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<()> {
            assert!(
                budget_target.is_none(),
                "local arm must execute first without a prior budget target"
            );
            let work = WorkCounters {
                source_spikes: 100,
                synaptic_deliveries: 400,
                cell_updates: 200,
                plasticity_updates: (self.n_params * self.epochs) as u64,
            };
            MeasuredArm {
                label: self.label().to_string(),
                role: self.role(),
                accuracy: 0.75,
                activity_sparsity: 0.02,
                n_cells: 130,
                n_params: self.n_params,
                train_epochs: self.epochs,
                work,
                wall_secs: 0.01,
                peak_rss_bytes: 1024,
                work_per_accuracy: safe_work_per_accuracy(work, 0.75),
                payload: (),
            }
        }
    }

    struct BudgetSizedSurrogateArm {
        override_epochs: Option<usize>,
        override_params: Option<usize>,
    }

    impl BenchmarkArm for BudgetSizedSurrogateArm {
        type Output = ();

        fn label(&self) -> &str {
            "gradient-reference"
        }

        fn role(&self) -> ArmRole {
            ArmRole::Reference
        }

        fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<()> {
            let target = budget_target.expect("reference arm must receive local BudgetTarget");
            let model = SurrogateLifReference::for_param_budget(
                self.override_params.unwrap_or(target.n_params),
                0.05,
                DEFAULT_SURROGATE_BETA,
                7,
            );
            let epochs = self.override_epochs.unwrap_or(target.train_epochs);
            let n_params = model.n_params();
            let work = WorkCounters {
                source_spikes: 0,
                synaptic_deliveries: (epochs * 64) as u64,
                cell_updates: (epochs * model.hidden() * 8) as u64,
                plasticity_updates: (epochs * n_params) as u64,
            };
            MeasuredArm {
                label: self.label().to_string(),
                role: self.role(),
                accuracy: 0.90,
                activity_sparsity: 1.0,
                n_cells: model.hidden() + 2,
                n_params,
                train_epochs: epochs,
                work,
                wall_secs: 0.02,
                peak_rss_bytes: 2048,
                work_per_accuracy: safe_work_per_accuracy(work, 0.90),
                payload: (),
            }
        }
    }

    struct BudgetSizedEpropArm;

    impl BenchmarkArm for BudgetSizedEpropArm {
        type Output = ();

        fn label(&self) -> &str {
            "eligibility-reference"
        }

        fn role(&self) -> ArmRole {
            ArmRole::Reference
        }

        fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<()> {
            let target = budget_target.expect("eprop arm must receive local BudgetTarget");
            let model =
                EpropReference::for_param_budget(target.n_params, 0.05, DEFAULT_SURROGATE_BETA, 9);
            let n_params = model.n_params();
            let work = WorkCounters {
                source_spikes: 0,
                synaptic_deliveries: (target.train_epochs * 64) as u64,
                cell_updates: (target.train_epochs * model.hidden() * 8) as u64,
                plasticity_updates: (target.train_epochs * n_params) as u64,
            };
            MeasuredArm {
                label: self.label().to_string(),
                role: self.role(),
                accuracy: 0.85,
                activity_sparsity: 1.0,
                n_cells: model.hidden() + 2,
                n_params,
                train_epochs: target.train_epochs,
                work,
                wall_secs: 0.015,
                peak_rss_bytes: 1536,
                work_per_accuracy: safe_work_per_accuracy(work, 0.85),
                payload: (),
            }
        }
    }

    #[test]
    fn parity_matched_schedule_passes_and_renders_parity_ok() {
        let harness = BenchmarkHarness::strict();
        let mut local = SyntheticLocalArm {
            n_params: 4_289,
            epochs: 10,
        };
        let mut surr = BudgetSizedSurrogateArm {
            override_epochs: None,
            override_params: None,
        };
        let mut eprop = BudgetSizedEpropArm;

        let run = harness.run(&mut local, &mut [&mut surr, &mut eprop]);
        assert!(run.parity.is_ok());
        assert_eq!(run.parity.status, ParityStatus::ParityOk);
        assert!(!run.parity.requires_invalid_harness());
        assert_eq!(run.parity.checks.len(), 2);
        for check in &run.parity.checks {
            assert!(check.passed);
            assert!((check.epoch_ratio - 1.0).abs() < 1e-12);
        }

        let md = run.render_budget_section();
        assert!(md.contains("PARITY_OK"));
        assert!(!md.contains("INVALID_HARNESS"));
        assert!(!md.contains("LEGACY COMPATIBILITY MISMATCH BANNER"));
    }

    #[test]
    fn intentionally_mismatched_schedule_emits_invalid_harness_with_exact_ratios() {
        let harness = BenchmarkHarness::strict();
        let mut local = SyntheticLocalArm {
            n_params: 1_000,
            epochs: 1,
        };
        let mut mismatched = BudgetSizedSurrogateArm {
            override_epochs: Some(80),
            override_params: Some(16_769),
        };

        let run = harness.run(&mut local, &mut [&mut mismatched]);
        assert_eq!(run.parity.status, ParityStatus::InvalidHarness);
        assert!(run.parity.requires_invalid_harness());
        let check = &run.parity.checks[0];
        assert!(!check.params_ok);
        assert!(!check.epochs_ok);
        assert!((check.epoch_ratio - 80.0).abs() < 1e-12);
        assert!((check.param_ratio - (16_769.0 / 1_000.0)).abs() < 1e-6);

        let md = run.render_budget_section();
        assert!(md.contains("INVALID_HARNESS"));
        assert!(md.contains("80.0000x"));
        assert!(md.contains("16.7690x"));
    }

    #[test]
    fn legacy_compat_adapter_emits_explicit_mismatch_banner_without_invalid_harness() {
        let harness = BenchmarkHarness::legacy_compat();
        let mut local = SyntheticLocalArm {
            n_params: 1_000,
            epochs: 1,
        };
        let mut mismatched = BudgetSizedSurrogateArm {
            override_epochs: Some(80),
            override_params: Some(16_769),
        };

        let run = harness.run(&mut local, &mut [&mut mismatched]);
        assert_eq!(run.parity.status, ParityStatus::LegacyMismatchBanner);
        assert!(!run.parity.requires_invalid_harness());
        assert!(run.parity.is_legacy_mismatch());

        let md = run.render_budget_section();
        assert!(md.contains("LEGACY COMPATIBILITY MISMATCH BANNER"));
        assert!(md.contains("LEGACY_MISMATCH"));
        assert!(md.contains("80.0000x"));
    }
}
