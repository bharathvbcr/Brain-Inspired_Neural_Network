//! Domain 2: SHD Neuromorphic Audio Classification.
//!
//! Respects `binn_lab::authorize_campaign(CampaignKind::LocalLearning)`: while
//! `SHD_INSTRUMENT_STATE == InstrumentState::Uncalibrated`, the domain flags
//! itself as `GateStatus::LegacyGated` and executes the authorized calibration
//! / fixture harness without bypassing the central instrument gate.

use binn_data::{default_shd_dir, load_shd_split_capped, synthesize_fixture, SHD_CHANCE};
use binn_lab::guards::{StimulusProbe, MIN_EVAL_SAMPLES};
use binn_lab::{authorize_campaign, shd_sample_to_example, CampaignKind};
use binn_learn::{ShdAlifArm, ShdAlifConfig, ShdAlifRule, ShdExample};

use crate::contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParitySpec, RunProfile,
};
use crate::domains::multiclass_to_audit_pair;
use crate::sota::SotaEntryId;

/// SHD Neuromorphic Audio domain benchmark.
pub struct ShdAudioDomain;

fn shd_param_count(n_in: usize, hidden: usize, n_classes: usize, recurrent: bool) -> usize {
    let rec = if recurrent { hidden * hidden } else { 0 };
    n_in * hidden + rec + hidden * n_classes
}

fn eval_shd_arm(arm: &ShdAlifArm, test: &[ShdExample]) -> (Vec<bool>, Vec<bool>, StimulusProbe) {
    let raw_preds = arm.predictions(test);
    let raw_truths: Vec<u32> = test.iter().map(|ex| ex.label).collect();
    let mut probe = StimulusProbe::new();
    for (idx, ex) in test.iter().enumerate() {
        // Observe input energy + predicted class fingerprint so StimulusProbe
        // verifies stimulus variation reaches the readout.
        let sum: f32 = ex.frames.iter().copied().sum();
        let pred = raw_preds[idx] as f32;
        probe.observe_f32(&[sum, pred, ex.frames.first().copied().unwrap_or(0.0)]);
    }
    let (preds, truths) = multiclass_to_audit_pair(&raw_preds, &raw_truths);
    (preds, truths, probe)
}

impl DomainBenchmark for ShdAudioDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::ShdAudio
    }

    fn display_name(&self) -> &'static str {
        "SHD Neuromorphic Audio"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[
            "shd-arch-ablation",
            "shd-depth-scaling",
            "shd-frozen-attention",
            "shd-input-control",
            "shd-instrument",
        ]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("shd_dcls_frontier_lo")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "identical ShdAlifArch (W_in, W_rec, W_out) for DFA local vs e-prop ceiling",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "SHD-CAL",
            min_accuracy: 0.50,
            min_eval_samples: MIN_EVAL_SAMPLES,
            chance_rate: SHD_CHANCE,
            min_sparsity: 0.0001,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }

    fn gate_status(&self) -> GateStatus {
        match authorize_campaign(CampaignKind::LocalLearning) {
            Ok(()) => GateStatus::Authorized,
            Err(reason) => GateStatus::LegacyGated {
                gate_name: "shd-instrument-uncalibrated",
                reason,
            },
        }
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let (split, source_note) = match profile {
            RunProfile::Quick => (
                synthesize_fixture(32, 16, 4, 80, 60, seed),
                "synthetic SHD fixture (quick profile)".to_string(),
            ),
            RunProfile::Full => {
                let dir = default_shd_dir();
                match load_shd_split_capped(&dir, Some(400), Some(100)) {
                    Ok(s) => (s, format!("cached SHD split from {}", dir.display())),
                    Err(_) => (
                        synthesize_fixture(64, 24, 10, 200, 100, seed),
                        "synthetic SHD fixture fallback (local SHD cache absent)".to_string(),
                    ),
                }
            }
        };

        let train: Vec<ShdExample> = split.train.iter().map(shd_sample_to_example).collect();
        let test: Vec<ShdExample> = split.test.iter().map(shd_sample_to_example).collect();
        let (hidden, epochs) = match profile {
            RunProfile::Quick => (24, 5),
            RunProfile::Full => (64, 12),
        };

        let cfg = ShdAlifConfig::feedforward_fixed(hidden, split.n_classes, 0.05, epochs)
            .with_recurrent(true)
            .with_adaptive(true);
        let params = shd_param_count(split.n_in, hidden, split.n_classes, cfg.recurrent);

        let mut dfa_arm = ShdAlifArm::new(&train[0], &cfg, ShdAlifRule::Dfa, seed);
        let _ = dfa_arm.train_and_evaluate(epochs, &train, &test);
        let dfa_sparsity = dfa_arm.mean_activity().clamp(0.0, 1.0);
        let (t_preds, t_truths, t_probe) = eval_shd_arm(&dfa_arm, &test);

        let mut ceiling_arm = ShdAlifArm::new(&train[0], &cfg, ShdAlifRule::EpropCeiling, seed);
        let _ = ceiling_arm.train_and_evaluate(epochs, &train, &test);
        let ceiling_sparsity = ceiling_arm.mean_activity().clamp(0.0, 1.0);
        let (c_preds, c_truths, c_probe) = eval_shd_arm(&ceiling_arm, &test);

        DomainRawOutput {
            treatment: BaselineArm {
                name: "shd-alif-dfa".to_string(),
                kind: BaselineKind::LocalTreatment,
                param_count: params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: dfa_sparsity,
                work_per_accuracy: None,
            },
            ceiling: BaselineArm {
                name: "shd-alif-eprop-ceiling".to_string(),
                kind: BaselineKind::GradientCeiling,
                param_count: params,
                predictions: c_preds,
                truths: c_truths,
                probe: c_probe,
                activity_sparsity: ceiling_sparsity,
                work_per_accuracy: None,
            },
            extra_arms: Vec::new(),
            activity_sparsity: Some(dfa_sparsity),
            harness_valid: true,
            notes: format!(
                "{source_note}; arch={}, n_in={}, n_classes={}, train={}, test={}",
                cfg.arch_label(),
                split.n_in,
                split.n_classes,
                train.len(),
                test.len()
            ),
        }
    }
}
