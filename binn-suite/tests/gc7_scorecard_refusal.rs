//! GC7 refusal and anti-degeneracy enforcement tests for `binn-suite`.

use binn_lab::guards::{Degeneracy, StimulusProbe, Verdict};
use binn_lab::EmitError;
use binn_suite::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    HarnessError, KillGateSpec, ParameterParitySpec, RunProfile, ScorecardSerializer, SotaEntryId,
    SuiteHarness,
};

struct MissingSparsityDomain;

impl DomainBenchmark for MissingSparsityDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::C1Coincidence
    }
    fn display_name(&self) -> &'static str {
        "Missing Sparsity Test"
    }
    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[]
    }
    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("c1_matched_bptt_ceiling")
    }
    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "test",
        }
    }
    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "TEST",
            min_accuracy: 0.65,
            min_eval_samples: 50,
            chance_rate: 0.5,
            min_sparsity: 0.01,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }
    fn gate_status(&self) -> GateStatus {
        GateStatus::Authorized
    }
    fn execute(&self, _profile: RunProfile, _seed: u64) -> DomainRawOutput {
        let mut probe = StimulusProbe::new();
        for i in 0..60 {
            probe.observe_f32(&[i as f32]);
        }
        let truths: Vec<bool> = (0..60).map(|i| i % 2 == 0).collect();
        let arm = BaselineArm {
            name: "test".to_string(),
            kind: BaselineKind::LocalTreatment,
            param_count: 16,
            predictions: truths.clone(),
            truths,
            probe,
            activity_sparsity: 0.1,
            work_per_accuracy: None,
        };
        DomainRawOutput {
            treatment: arm.clone(),
            ceiling: arm,
            extra_arms: Vec::new(),
            activity_sparsity: None,
            harness_valid: true,
            notes: String::new(),
        }
    }
}

struct ConstantPredictorDomain;

impl DomainBenchmark for ConstantPredictorDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::C1Coincidence
    }
    fn display_name(&self) -> &'static str {
        "Constant Predictor Test"
    }
    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[]
    }
    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("c1_matched_bptt_ceiling")
    }
    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "test",
        }
    }
    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "TEST-CONST",
            min_accuracy: 0.50,
            min_eval_samples: 50,
            chance_rate: 0.5,
            min_sparsity: 0.01,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }
    fn gate_status(&self) -> GateStatus {
        GateStatus::Authorized
    }
    fn execute(&self, _profile: RunProfile, _seed: u64) -> DomainRawOutput {
        let mut probe = StimulusProbe::new();
        for i in 0..60 {
            probe.observe_f32(&[i as f32]);
        }
        let truths: Vec<bool> = (0..60).map(|i| i % 2 == 0).collect();
        let treatment = BaselineArm {
            name: "constant".to_string(),
            kind: BaselineKind::LocalTreatment,
            param_count: 16,
            predictions: vec![true; 60],
            truths: truths.clone(),
            probe: probe.clone(),
            activity_sparsity: 0.125,
            work_per_accuracy: None,
        };
        let ceiling = BaselineArm {
            name: "healthy".to_string(),
            kind: BaselineKind::GradientCeiling,
            param_count: 16,
            predictions: truths.clone(),
            truths,
            probe,
            activity_sparsity: 0.5,
            work_per_accuracy: None,
        };
        DomainRawOutput {
            treatment,
            ceiling,
            extra_arms: Vec::new(),
            activity_sparsity: Some(0.125),
            harness_valid: true,
            notes: String::new(),
        }
    }
}

#[test]
fn harness_refuses_domain_without_activity_sparsity() {
    let harness = SuiteHarness::new().expect("harness");
    let err = harness
        .run_domain(&MissingSparsityDomain, RunProfile::Quick, 1)
        .expect_err("GC7 must reject missing activity_sparsity");
    assert_eq!(
        err,
        HarnessError::MissingActivitySparsity(DomainId::C1Coincidence)
    );
}

#[test]
fn serializer_refuses_none_or_nan_activity_sparsity() {
    let harness = SuiteHarness::new().expect("harness");
    let mut scorecard = harness
        .run_selected(&[Box::new(ConstantPredictorDomain)], RunProfile::Quick, 7)
        .expect("run");

    // Missing sparsity -> refused across all three formats.
    scorecard.rows[0].activity_sparsity = None;
    assert_eq!(
        ScorecardSerializer::to_json(&scorecard),
        Err(EmitError::MissingActivitySparsity)
    );
    assert_eq!(
        ScorecardSerializer::to_csv(&scorecard),
        Err(EmitError::MissingActivitySparsity)
    );
    assert_eq!(
        ScorecardSerializer::to_markdown(&scorecard),
        Err(EmitError::MissingActivitySparsity)
    );

    // NaN sparsity -> also refused.
    scorecard.rows[0].activity_sparsity = Some(f32::NAN);
    assert_eq!(
        ScorecardSerializer::to_json(&scorecard),
        Err(EmitError::MissingActivitySparsity)
    );
}

#[test]
fn harness_enforces_readout_audit_on_constant_predictor() {
    let harness = SuiteHarness::new().expect("harness");
    let row = harness
        .run_domain(&ConstantPredictorDomain, RunProfile::Quick, 9)
        .expect("row produced");
    assert!(row
        .readout_defects
        .contains(&Degeneracy::ConstantPrediction));
    assert_eq!(
        row.verdict,
        Verdict::Degenerate,
        "constant predictor must always evaluate to Verdict::Degenerate"
    );
}
