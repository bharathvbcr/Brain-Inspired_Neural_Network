//! Execution harness enforcing `ReadoutAudit`, `CeilingHealth`,
//! `ParameterParityCheck`, `Verdict::evaluate`, SOTA bindings, and GC7 logging
//! across every [`DomainBenchmark`].

use std::fmt;

use binn_lab::guards::{CeilingHealth, ReadoutAudit, Verdict};
use binn_lab::{EmitError, RunLog, StructuredLogger};

use crate::contract::{DomainBenchmark, DomainId, ParameterParityCheck, RunProfile};
use crate::domains::all_domains;
use crate::scorecard::{ScorecardRow, SuiteScorecard, SCORECARD_SCHEMA_VERSION};
use crate::sota::SotaRegistry;

/// Errors that prevent a domain or suite from producing a valid scorecard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarnessError {
    /// The benchmark referenced a SOTA entry ID missing from `benchmarks/sota_registry.json`.
    MissingSotaEntry { domain: DomainId, sota_id: String },
    /// GC7: missing or non-finite `activity_sparsity`.
    MissingActivitySparsity(DomainId),
    /// SOTA registry failed to load.
    RegistryLoad(String),
    /// GC7 logger refused emission.
    Emit(EmitError),
}

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HarnessError::MissingSotaEntry { domain, sota_id } => {
                write!(
                    f,
                    "domain `{domain}` references missing SOTA entry `{sota_id}`"
                )
            }
            HarnessError::MissingActivitySparsity(domain) => {
                write!(f, "GC7: domain `{domain}` omitted finite activity_sparsity")
            }
            HarnessError::RegistryLoad(msg) => write!(f, "SOTA registry error: {msg}"),
            HarnessError::Emit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for HarnessError {}

/// Authoritative execution harness for `binn-suite`.
pub struct SuiteHarness {
    sota: SotaRegistry,
}

impl SuiteHarness {
    /// Construct a harness backed by the compile-time embedded `SotaRegistry`.
    pub fn new() -> Result<Self, HarnessError> {
        let sota = SotaRegistry::load_embedded().map_err(HarnessError::RegistryLoad)?;
        Ok(Self { sota })
    }

    /// Access the compiled [`SotaRegistry`].
    pub fn sota(&self) -> &SotaRegistry {
        &self.sota
    }

    /// Execute one [`DomainBenchmark`] under mandatory scientific guardrails.
    pub fn run_domain(
        &self,
        benchmark: &dyn DomainBenchmark,
        profile: RunProfile,
        seed: u64,
    ) -> Result<ScorecardRow, HarnessError> {
        let domain_id = benchmark.domain_id();
        let sota_id = benchmark.sota_entry_id();
        let sota = self
            .sota
            .get(sota_id)
            .ok_or_else(|| HarnessError::MissingSotaEntry {
                domain: domain_id,
                sota_id: sota_id.as_str().to_string(),
            })?;

        let parity_spec = benchmark.parameter_parity_spec();
        let kill_gate = benchmark.kill_gate_spec();
        let gate_status = benchmark.gate_status();

        let raw = benchmark.execute(profile, seed);

        // Enforce GC7 activity sparsity presence and finiteness before proceeding.
        let sparsity = match raw.activity_sparsity {
            Some(s) if s.is_finite() => s,
            _ => return Err(HarnessError::MissingActivitySparsity(domain_id)),
        };

        // Mandatory ReadoutAudit for both treatment and ceiling arms.
        let treatment_audit = ReadoutAudit::new(
            &raw.treatment.predictions,
            &raw.treatment.truths,
            Some(&raw.treatment.probe),
        );
        let ceiling_audit = ReadoutAudit::new(
            &raw.ceiling.predictions,
            &raw.ceiling.truths,
            Some(&raw.ceiling.probe),
        );

        // Mandatory CeilingHealth evaluation.
        let ceiling_health = CeilingHealth::evaluate(
            ceiling_audit.accuracy,
            treatment_audit.accuracy,
            kill_gate.chance_rate,
        );

        // Mandatory ParameterParityCheck evaluation.
        let parity_check = ParameterParityCheck::evaluate(
            &parity_spec,
            raw.treatment.param_count,
            raw.ceiling.param_count,
        );

        // Verify sparsity is inside the declared kill-gate band.
        let sparsity_in_band =
            sparsity >= kill_gate.min_sparsity && sparsity <= kill_gate.max_sparsity;
        let ceiling_ok = !kill_gate.requires_ceiling_health || ceiling_health.is_usable();
        let eval_power_ok = treatment_audit.n >= kill_gate.min_eval_samples;
        let effective_harness_valid = raw.harness_valid
            && parity_check.passed
            && sparsity_in_band
            && ceiling_ok
            && eval_power_ok;

        // Mandatory Verdict::evaluate (no hardcoded verdicts anywhere).
        let verdict = Verdict::evaluate(
            &treatment_audit,
            kill_gate.min_accuracy,
            effective_harness_valid,
        );

        // Double-check GC7 emission through binn_lab::StructuredLogger.
        let mut logger = StructuredLogger::new();
        let mut log = RunLog::new(
            format!("suite-{}-{}", domain_id.as_str(), profile.as_str()),
            seed,
            raw.treatment.name.clone(),
        )
        .with_activity_sparsity(sparsity);
        log.accuracy = treatment_audit.accuracy;
        log.work_per_accuracy = raw.treatment.work_per_accuracy;
        logger.emit_results(&log).map_err(HarnessError::Emit)?;

        Ok(ScorecardRow {
            domain_id,
            display_name: benchmark.display_name().to_string(),
            profile,
            seed,
            gate_status: gate_status.label(),
            legacy_gated: gate_status.is_legacy_gated(),
            treatment_arm: raw.treatment.name,
            treatment_accuracy: treatment_audit.accuracy,
            treatment_ci_lo: treatment_audit.accuracy_lcb95,
            treatment_ci_hi: treatment_audit.accuracy_ucb95,
            treatment_n: treatment_audit.n,
            ceiling_arm: raw.ceiling.name,
            ceiling_accuracy: ceiling_audit.accuracy,
            ceiling_health,
            sota_id: sota.id.clone(),
            sota_method: sota.method.clone(),
            sota_value: sota.metric_value,
            sota_citation: sota.citation.clone(),
            treatment_params: parity_check.treatment_params,
            ceiling_params: parity_check.baseline_params,
            param_parity_delta: parity_check.relative_delta,
            param_parity_ok: parity_check.passed,
            activity_sparsity: Some(sparsity),
            work_per_accuracy: raw.treatment.work_per_accuracy,
            readout_defects: treatment_audit.defects,
            kill_gate_id: kill_gate.gate_id.to_string(),
            kill_gate_min_accuracy: kill_gate.min_accuracy,
            verdict,
            legacy_binaries: benchmark
                .legacy_binaries()
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            notes: raw.notes,
        })
    }

    /// Run all six priority domains and assemble a deterministic [`SuiteScorecard`].
    pub fn run_all(&self, profile: RunProfile, seed: u64) -> Result<SuiteScorecard, HarnessError> {
        let domains = all_domains();
        self.run_selected(&domains, profile, seed)
    }

    /// Run an explicit slice of domain benchmarks and assemble a [`SuiteScorecard`].
    pub fn run_selected(
        &self,
        domains: &[Box<dyn DomainBenchmark>],
        profile: RunProfile,
        seed: u64,
    ) -> Result<SuiteScorecard, HarnessError> {
        let mut rows = Vec::with_capacity(domains.len());
        for domain in domains {
            let domain_seed = seed ^ ((domain.domain_id() as u64 + 1).wrapping_mul(0x9E37_79B9));
            rows.push(self.run_domain(domain.as_ref(), profile, domain_seed)?);
        }
        let fingerprint = SuiteScorecard::compute_fingerprint(profile, seed, &rows);
        Ok(SuiteScorecard {
            schema_version: SCORECARD_SCHEMA_VERSION,
            profile,
            seed,
            fingerprint,
            rows,
        })
    }
}
