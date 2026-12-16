//! Domain 4: Long-Horizon Shortcut-Resistant Temporal Order (C3).
//!
//! Evaluates local learned feedback vs matched surrogate-gradient BPTT on
//! `TemporalOrderSplit`, where per-channel event counts are identical across
//! classes so rate shortcuts cannot solve the task.

use binn_data::{
    TemporalOrderSplit, TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_CHANCE, TEMPORAL_ORDER_N_CLASSES,
    TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_engine::{DEFAULT_TAU_M, THETA_REST};
use binn_lab::guards::{StimulusProbe, MIN_EVAL_SAMPLES};
use binn_lab::temporal_order_to_dense_examples;
use binn_learn::{
    random_feedback, train_bptt, train_learned_feedback_adam, DenseTemporalExample,
    SharedTemporalNet, DEFAULT_MATCHED_BETA,
};

use crate::contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParitySpec, RunProfile,
};
use crate::domains::multiclass_to_audit_pair;
use crate::sota::SotaEntryId;

/// Long-Horizon Temporal Order domain benchmark.
pub struct TemporalOrderDomain;

fn eval_temporal_multiclass(
    model: &SharedTemporalNet,
    examples: &[DenseTemporalExample],
) -> (Vec<bool>, Vec<bool>, StimulusProbe, f32) {
    let mut raw_preds = Vec::with_capacity(examples.len());
    let mut raw_truths = Vec::with_capacity(examples.len());
    let mut probe = StimulusProbe::new();
    let mut act_sum = 0.0f64;
    let mut act_cnt = 0usize;

    for ex in examples {
        let fwd = model.forward(ex);
        probe.observe_f32(&fwd.final_rates);
        for &r in &fwd.final_rates {
            act_sum += r as f64;
            act_cnt += 1;
        }
        raw_preds.push(fwd.prediction);
        raw_truths.push(ex.label);
    }

    let (preds, truths) = multiclass_to_audit_pair(&raw_preds, &raw_truths);
    let sparsity = if act_cnt == 0 {
        0.0
    } else {
        (act_sum / act_cnt as f64) as f32
    };
    (preds, truths, probe, sparsity)
}

impl DomainBenchmark for TemporalOrderDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::TemporalOrder
    }

    fn display_name(&self) -> &'static str {
        "Temporal Order & Credit Depth (C3)"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[
            "c3",
            "c3-production",
            "temporal-deep-campaign",
            "temporal-eligibility-diagnostic",
            "temporal-optimizer-control",
            "shortcut-accessibility-contrast",
            "transfer-falsifier",
        ]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("temporal_order_eprop_ref")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "matched SharedTemporalNet over 4-class rate-shortcut-immune temporal order",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "C3-TEMPORAL",
            min_accuracy: 0.40,
            min_eval_samples: MIN_EVAL_SAMPLES,
            chance_rate: TEMPORAL_ORDER_CHANCE,
            min_sparsity: 0.0001,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }

    fn gate_status(&self) -> GateStatus {
        GateStatus::LegacyGated {
            gate_name: "post-g2-c3",
            reason: "legacy c3 binary requires --enable-c3; temporal-order harness audited here"
                .to_string(),
        }
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let (n_train, n_test, hidden, epochs) = match profile {
            RunProfile::Quick => (64, 60, 24, 4),
            RunProfile::Full => (160, 80, 48, 12),
        };
        let split = TemporalOrderSplit::generate(n_train, n_test, TEMPORAL_DIFFICULTIES[0], seed)
            .expect("valid temporal order split sizes");
        let train = temporal_order_to_dense_examples(&split.train);
        let test = temporal_order_to_dense_examples(&split.test);

        let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();
        let widths = [hidden];
        let params = hidden * TEMPORAL_ORDER_N_IN
            + hidden
            + TEMPORAL_ORDER_N_CLASSES * hidden
            + TEMPORAL_ORDER_N_CLASSES;

        let mut local_net = SharedTemporalNet::new(
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            &widths,
            alpha,
            THETA_REST,
            DEFAULT_MATCHED_BETA,
            seed,
        );
        let mut fb = random_feedback(&local_net, seed ^ 0xC3C3_0001);
        train_learned_feedback_adam(&mut local_net, &mut fb, &train, epochs, 0.01);

        let mut ceiling_net = SharedTemporalNet::new(
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            &widths,
            alpha,
            THETA_REST,
            DEFAULT_MATCHED_BETA,
            seed,
        );
        train_bptt(&mut ceiling_net, &train, epochs);

        let (t_preds, t_truths, t_probe, t_sparsity) = eval_temporal_multiclass(&local_net, &test);
        let (c_preds, c_truths, c_probe, c_sparsity) =
            eval_temporal_multiclass(&ceiling_net, &test);

        DomainRawOutput {
            treatment: BaselineArm {
                name: "temporal-local-feedback".to_string(),
                kind: BaselineKind::LocalTreatment,
                param_count: params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: t_sparsity,
                work_per_accuracy: None,
            },
            ceiling: BaselineArm {
                name: "temporal-bptt-ceiling".to_string(),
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
                "TemporalOrderSplit difficulty=0 (rate-shortcut-immune), hidden={hidden}, epochs={epochs}, train={n_train}, test={n_test}"
            ),
        }
    }
}
