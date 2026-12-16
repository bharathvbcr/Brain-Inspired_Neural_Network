//! `binn-suite`: compile-time enforced multi-domain benchmark platform for BINN.
//!
//! Governs all six priority domains under one [`DomainBenchmark`] contract with:
//! - compiled SOTA references from `benchmarks/sota_registry.json` ([`SotaRegistry`]),
//! - mandatory [`binn_lab::guards::ReadoutAudit`] and [`binn_lab::guards::Verdict::evaluate`],
//! - explicit [`ParameterParityCheck`] and [`KillGateSpec`] guardrails, and
//! - unified `scorecard.json`, `scorecard.csv`, and `scorecard.md` serialization
//!   with GC7 `activity_sparsity` refusal ([`ScorecardSerializer`]).

pub mod contract;
pub mod domains;
pub mod harness;
pub mod scorecard;
pub mod sota;

pub use contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParityCheck, ParameterParitySpec, RunProfile,
};
pub use domains::{all_domains, domain_by_id};
pub use harness::{HarnessError, SuiteHarness};
pub use scorecard::{
    ScorecardRow, ScorecardSerializer, SuiteScorecard, WrittenArtifacts, SCORECARD_SCHEMA_VERSION,
};
pub use sota::{SotaEntry, SotaEntryId, SotaRegistry, EMBEDDED_SOTA_REGISTRY_JSON};
