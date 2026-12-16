//! Domain 1: C1 Temporal Coincidence & Local Credit Assignment (Gate G2).
//!
//! Compares online learned feedback alignment against a parameter-matched
//! surrogate-gradient BPTT ceiling on the shared temporal coincidence forward
//! architecture (`SharedTemporalNet`).

use binn_engine::{DEFAULT_TAU_M, THETA_REST};
use binn_lab::guards::{StimulusProbe, MIN_EVAL_SAMPLES};
use binn_lab::{freeze_trials, samples_to_dense_temporal_examples, Config};
use binn_learn::{
    random_feedback, train_bptt, train_learned_feedback_adam, SharedTemporalNet,
    DEFAULT_MATCHED_BETA,
};

use crate::contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParitySpec, RunProfile,
};
use crate::sota::SotaEntryId;

/// C1 Temporal Coincidence domain benchmark.
pub struct C1CoincidenceDomain;

fn shared_param_count(n_in: usize, widths: &[usize], n_classes: usize) -> usize {
    let mut total = 0usize;
    let mut prev = n_in;
    for &w in widths {
        total += w * prev + w;
        prev = w;
    }
    total + n_classes * prev + n_classes
}

fn eval_shared_binary(
    model: &SharedTemporalNet,
    examples: &[binn_learn::DenseTemporalExample],
) -> (Vec<bool>, Vec<bool>, StimulusProbe, f32) {
    let mut preds = Vec::with_capacity(examples.len());
    let mut truths = Vec::with_capacity(examples.len());
    let mut probe = StimulusProbe::new();
    let mut activity_sum = 0.0f64;
    let mut activity_count = 0usize;

    for ex in examples {
        let fwd = model.forward(ex);
        probe.observe_f32(&fwd.final_rates);
        for &r in &fwd.final_rates {
            activity_sum += r as f64;
            activity_count += 1;
        }
        preds.push(fwd.prediction == 1);
        truths.push(ex.label == 1);
    }

    let sparsity = if activity_count == 0 {
        0.0
    } else {
        (activity_sum / activity_count as f64) as f32
    };
    (preds, truths, probe, sparsity)
}

impl DomainBenchmark for C1CoincidenceDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::C1Coincidence
    }

    fn display_name(&self) -> &'static str {
        "C1 Temporal Coincidence (Local Credit)"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[
            "c1",
            "credit-assignment",
            "c1-enhanced",
            "deep-snn-scaling",
            "credit-depth-scaling",
        ]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("c1_matched_bptt_ceiling")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "identical SharedTemporalNet topology for learned-feedback and BPTT ceiling",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "G2-C1",
            min_accuracy: 0.65,
            min_eval_samples: MIN_EVAL_SAMPLES,
            chance_rate: 0.50,
            min_sparsity: 0.001,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }

    fn gate_status(&self) -> GateStatus {
        GateStatus::Authorized
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let mut cfg = match profile {
            RunProfile::Quick => Config::c1_quick(),
            RunProfile::Full => Config::c1_default(),
        };
        if cfg.n_test < MIN_EVAL_SAMPLES {
            cfg.n_test = MIN_EVAL_SAMPLES;
        }
        let (hidden, epochs) = match profile {
            RunProfile::Quick => (32, 6),
            RunProfile::Full => (64, 15),
        };
        let widths = [hidden];
        let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();

        let split = freeze_trials(&cfg, seed);
        let n_in = 2;
        let train = samples_to_dense_temporal_examples(&split.train, n_in);
        let test = samples_to_dense_temporal_examples(&split.test, n_in);
        let timesteps = train[0].timesteps;
        let n_classes = 2;
        let params = shared_param_count(n_in, &widths, n_classes);

        let mut local_net = SharedTemporalNet::new(
            n_in,
            timesteps,
            n_classes,
            &widths,
            alpha,
            THETA_REST,
            DEFAULT_MATCHED_BETA,
            seed,
        );
        let mut fb = random_feedback(&local_net, seed ^ 0xF00D_0001);
        train_learned_feedback_adam(&mut local_net, &mut fb, &train, epochs, 0.01);

        let mut ceiling_net = SharedTemporalNet::new(
            n_in,
            timesteps,
            n_classes,
            &widths,
            alpha,
            THETA_REST,
            DEFAULT_MATCHED_BETA,
            seed,
        );
        train_bptt(&mut ceiling_net, &train, epochs);

        let (t_preds, t_truths, t_probe, t_sparsity) = eval_shared_binary(&local_net, &test);
        let (c_preds, c_truths, c_probe, c_sparsity) = eval_shared_binary(&ceiling_net, &test);

        DomainRawOutput {
            treatment: BaselineArm {
                name: "local-learned-feedback".to_string(),
                kind: BaselineKind::LocalTreatment,
                param_count: params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: t_sparsity,
                work_per_accuracy: None,
            },
            ceiling: BaselineArm {
                name: "matched-bptt-ceiling".to_string(),
                kind: BaselineKind::GradientCeiling,
                param_count: params,
                predictions: c_preds,
                truths: c_truths,
                probe: c_probe,
                activity_sparsity: c_sparsity,
                work_per_accuracy: None,
            },
            extra_arms: Vec::new(),
            activity_sparsity: Some(t_sparsity),
            harness_valid: true,
            notes: format!(
                "SharedTemporalNet hidden={hidden}, epochs={epochs}, train={}, test={}",
                train.len(),
                test.len()
            ),
        }
    }
}
