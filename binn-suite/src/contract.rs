//! Compile-time enforced benchmark contracts for `binn-suite`.
//!
//! Every benchmark registered in `binn-suite` must implement [`DomainBenchmark`],
//! supplying:
//! - a [`DomainId`] from the six priority domains,
//! - a [`SotaEntryId`] bound to `benchmarks/sota_registry.json`,
//! - a [`ParameterParitySpec`] for matched-budget comparisons,
//! - a [`KillGateSpec`] for [`binn_lab::guards::Verdict::evaluate`],
//! - a [`GateStatus`] surfacing any legacy or uncalibrated-instrument gates, and
//! - an [`DomainBenchmark::execute`] implementation returning raw predictions,
//!   truths, [`StimulusProbe`], and `activity_sparsity` (GC7) so the harness can
//!   enforce [`binn_lab::guards::ReadoutAudit`] without bypass.

use std::fmt;

use binn_lab::guards::StimulusProbe;

use crate::sota::SotaEntryId;

/// The six priority BINN benchmark domains governed by `binn-suite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DomainId {
    /// C1 temporal coincidence & local credit assignment (Gate G2).
    C1Coincidence,
    /// Spiking Heidelberg Digits neuromorphic audio classification.
    ShdAudio,
    /// Replay-free class-incremental continual learning (C2 / Gate G3).
    ContinualLearning,
    /// Shortcut-resistant long-horizon temporal order & credit depth (C3).
    TemporalOrder,
    /// Multi-area structural scaling & k-WTA assembly routing (R1 / R2).
    MultiAreaScaling,
    /// Event-driven sparse efficiency & F5 work-per-accuracy (U18–U20 / Gate G5).
    SparseEfficiency,
}

impl DomainId {
    /// All six priority domains in canonical execution order.
    pub const ALL: [DomainId; 6] = [
        DomainId::C1Coincidence,
        DomainId::ShdAudio,
        DomainId::ContinualLearning,
        DomainId::TemporalOrder,
        DomainId::MultiAreaScaling,
        DomainId::SparseEfficiency,
    ];

    /// Machine-readable domain identifier matching `benchmarks/sota_registry.json`.
    pub const fn as_str(self) -> &'static str {
        match self {
            DomainId::C1Coincidence => "c1_coincidence",
            DomainId::ShdAudio => "shd_audio",
            DomainId::ContinualLearning => "continual_learning",
            DomainId::TemporalOrder => "temporal_order",
            DomainId::MultiAreaScaling => "multi_area_scaling",
            DomainId::SparseEfficiency => "sparse_efficiency",
        }
    }

    /// Parse a machine-readable domain identifier.
    pub fn from_str_id(s: &str) -> Option<Self> {
        match s {
            "c1_coincidence" => Some(DomainId::C1Coincidence),
            "shd_audio" => Some(DomainId::ShdAudio),
            "continual_learning" => Some(DomainId::ContinualLearning),
            "temporal_order" => Some(DomainId::TemporalOrder),
            "multi_area_scaling" => Some(DomainId::MultiAreaScaling),
            "sparse_efficiency" => Some(DomainId::SparseEfficiency),
            _ => None,
        }
    }
}

impl fmt::Display for DomainId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution budget profile for the benchmark suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunProfile {
    /// Fast smoke/CI profile with reduced epochs and fixture datasets.
    Quick,
    /// Full scientific profile.
    Full,
}

impl RunProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            RunProfile::Quick => "quick",
            RunProfile::Full => "full",
        }
    }
}

impl fmt::Display for RunProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Authorization / legacy-gate state of a domain benchmark.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateStatus {
    /// Fully authorized for scientific campaign execution.
    Authorized,
    /// Flagged as gated by an active legacy or instrument-calibration gate.
    LegacyGated {
        gate_name: &'static str,
        reason: String,
    },
}

impl GateStatus {
    pub fn label(&self) -> String {
        match self {
            GateStatus::Authorized => "authorized".to_string(),
            GateStatus::LegacyGated { gate_name, .. } => format!("legacy-gated({gate_name})"),
        }
    }

    pub fn is_legacy_gated(&self) -> bool {
        matches!(self, GateStatus::LegacyGated { .. })
    }
}

/// Scientific role of an arm inside a domain benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaselineKind {
    /// Local biological learning treatment under test.
    LocalTreatment,
    /// Dense local control without sparse assembly structure.
    DenseLocal,
    /// Matched surrogate-gradient / BPTT ceiling arm.
    GradientCeiling,
    /// Label-shuffled negative control.
    ShuffleControl,
}

impl BaselineKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            BaselineKind::LocalTreatment => "local_treatment",
            BaselineKind::DenseLocal => "dense_local",
            BaselineKind::GradientCeiling => "gradient_ceiling",
            BaselineKind::ShuffleControl => "shuffle_control",
        }
    }
}

/// Raw, pre-audit output of one evaluated arm.
///
/// The harness converts every [`BaselineArm`] into a [`binn_lab::guards::ReadoutAudit`]
/// so no domain can publish an unaudited accuracy.
#[derive(Clone, Debug)]
pub struct BaselineArm {
    pub name: String,
    pub kind: BaselineKind,
    pub param_count: usize,
    pub predictions: Vec<bool>,
    pub truths: Vec<bool>,
    pub probe: StimulusProbe,
    pub activity_sparsity: f32,
    pub work_per_accuracy: Option<f64>,
}

/// Preregistered parameter-parity contract between treatment and baseline ceiling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterParitySpec {
    /// Maximum tolerated relative parameter delta `|treat - base| / max(treat, base)`.
    pub max_relative_delta: f64,
    /// Whether the treatment and ceiling share an identical forward topology.
    pub require_matched_architecture: bool,
    /// Brief note documenting how parameters are counted.
    pub notes: &'static str,
}

/// Result of evaluating [`ParameterParitySpec`] on realised parameter counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterParityCheck {
    pub treatment_params: usize,
    pub baseline_params: usize,
    pub relative_delta: f64,
    pub passed: bool,
}

impl ParameterParityCheck {
    /// Evaluate parameter parity between treatment and ceiling arms.
    pub fn evaluate(
        spec: &ParameterParitySpec,
        treatment_params: usize,
        baseline_params: usize,
    ) -> Self {
        let denom = treatment_params.max(baseline_params);
        let relative_delta = if denom == 0 {
            1.0
        } else {
            (treatment_params as f64 - baseline_params as f64).abs() / denom as f64
        };
        let passed = treatment_params > 0
            && baseline_params > 0
            && relative_delta <= spec.max_relative_delta;
        Self {
            treatment_params,
            baseline_params,
            relative_delta,
            passed,
        }
    }
}

/// Preregistered kill-gate thresholds enforced by [`crate::harness::SuiteHarness`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KillGateSpec {
    pub gate_id: &'static str,
    pub min_accuracy: f32,
    pub min_eval_samples: usize,
    pub chance_rate: f32,
    pub min_sparsity: f32,
    pub max_sparsity: f32,
    pub requires_ceiling_health: bool,
}

/// Raw execution payload returned by [`DomainBenchmark::execute`].
#[derive(Clone, Debug)]
pub struct DomainRawOutput {
    pub treatment: BaselineArm,
    pub ceiling: BaselineArm,
    pub extra_arms: Vec<BaselineArm>,
    /// GC7 activity sparsity reported for the domain (`None` causes harness/serializer refusal).
    pub activity_sparsity: Option<f32>,
    /// Domain-specific harness validity flag (e.g. partitioned-engine parity).
    pub harness_valid: bool,
    pub notes: String,
}

/// Compile-time enforced contract implemented by every BINN domain benchmark.
pub trait DomainBenchmark: Send + Sync {
    /// Canonical domain identifier.
    fn domain_id(&self) -> DomainId;

    /// Human-readable title for reports and scorecards.
    fn display_name(&self) -> &'static str;

    /// Legacy `binn-lab` binaries consolidated or governed by this domain.
    fn legacy_binaries(&self) -> &'static [&'static str];

    /// Primary SOTA reference ID in `benchmarks/sota_registry.json`.
    fn sota_entry_id(&self) -> SotaEntryId;

    /// Parameter-parity specification between treatment and ceiling arms.
    fn parameter_parity_spec(&self) -> ParameterParitySpec;

    /// Kill-gate thresholds evaluated via `binn_lab::guards::Verdict::evaluate`.
    fn kill_gate_spec(&self) -> KillGateSpec;

    /// Current authorization or legacy-gate status.
    fn gate_status(&self) -> GateStatus;

    /// Execute the benchmark deterministically for `(profile, seed)`.
    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_parity_check_enforces_tolerance_and_nonzero_counts() {
        let spec = ParameterParitySpec {
            max_relative_delta: 0.05,
            require_matched_architecture: true,
            notes: "matched hidden layer",
        };
        let exact = ParameterParityCheck::evaluate(&spec, 1024, 1024);
        assert!(exact.passed);
        assert_eq!(exact.relative_delta, 0.0);

        let mismatch = ParameterParityCheck::evaluate(&spec, 1024, 2048);
        assert!(!mismatch.passed);

        let zero = ParameterParityCheck::evaluate(&spec, 0, 0);
        assert!(!zero.passed);
    }
}
