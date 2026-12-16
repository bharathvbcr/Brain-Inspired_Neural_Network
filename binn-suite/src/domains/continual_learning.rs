//! Domain 3: Replay-Free Continual Learning (C2 / Gate G3).
//!
//! Migrated from `binn-lab/experiments/continual_learning.rs` into the typed
//! `DomainBenchmark` contract with full `ReadoutAudit`, `StimulusProbe`,
//! parameter-parity checks, and GC7 sparsity logging.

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

/// Replay-free Continual Learning domain benchmark.
pub struct ContinualLearningDomain;

fn eval_retention(
    model: &SharedTemporalNet,
    task_tests: &[Vec<binn_learn::DenseTemporalExample>],
) -> (Vec<bool>, Vec<bool>, StimulusProbe, f32) {
    let mut preds = Vec::new();
    let mut truths = Vec::new();
    let mut probe = StimulusProbe::new();
    let mut act_sum = 0.0f64;
    let mut act_cnt = 0usize;

    for test in task_tests {
        for ex in test {
            let fwd = model.forward(ex);
            probe.observe_f32(&fwd.final_rates);
            for &r in &fwd.final_rates {
                act_sum += r as f64;
                act_cnt += 1;
            }
            preds.push(fwd.prediction == 1);
            truths.push(ex.label == 1);
        }
    }
    let sparsity = if act_cnt == 0 {
        0.0
    } else {
        (act_sum / act_cnt as f64) as f32
    };
    (preds, truths, probe, sparsity)
}

impl DomainBenchmark for ContinualLearningDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::ContinualLearning
    }

    fn display_name(&self) -> &'static str {
        "Continual Learning (Replay-Free Retention)"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &["continual-learning", "c2"]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("cl_ewc_no_replay")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "identical SharedTemporalNet topology trained sequentially without replay",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "G3-CL",
            min_accuracy: 0.55,
            min_eval_samples: MIN_EVAL_SAMPLES,
            chance_rate: 0.50,
            min_sparsity: 0.001,
            max_sparsity: 0.99,
            requires_ceiling_health: false,
        }
    }

    fn gate_status(&self) -> GateStatus {
        GateStatus::LegacyGated {
            gate_name: "post-g2-c2",
            reason: "legacy c2 binary requires --enable-c2 post-G2 override; replay-free retention pilot audited here".to_string(),
        }
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let (n_tasks, hidden, epochs_per_task) = match profile {
            RunProfile::Quick => (3, 32, 4),
            RunProfile::Full => (3, 64, 12),
        };
        let mut cfg = Config::c1_quick();
        cfg.n_test = 24;
        let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();
        let widths = [hidden];
        let n_in = 2;
        let n_classes = 2;
        let params = hidden * n_in + hidden + n_classes * hidden + n_classes;

        let splits: Vec<_> = (0..n_tasks)
            .map(|t| {
                let task_seed = seed ^ ((t as u64 + 1).wrapping_mul(0x1111_0222));
                freeze_trials(&cfg, task_seed)
            })
            .collect();
        let task_trains: Vec<_> = splits
            .iter()
            .map(|s| samples_to_dense_temporal_examples(&s.train, n_in))
            .collect();
        let task_tests: Vec<_> = splits
            .iter()
            .map(|s| samples_to_dense_temporal_examples(&s.test, n_in))
            .collect();
        let timesteps = task_trains[0][0].timesteps;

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
        let mut fb = random_feedback(&local_net, seed ^ 0xC2C2_0001);

        let mut bptt_net = SharedTemporalNet::new(
            n_in,
            timesteps,
            n_classes,
            &widths,
            alpha,
            THETA_REST,
            DEFAULT_MATCHED_BETA,
            seed,
        );

        for train in &task_trains {
            train_learned_feedback_adam(&mut local_net, &mut fb, train, epochs_per_task, 0.01);
            train_bptt(&mut bptt_net, train, epochs_per_task);
        }

        let (t_preds, t_truths, t_probe, t_sparsity) = eval_retention(&local_net, &task_tests);
        let (c_preds, c_truths, c_probe, c_sparsity) = eval_retention(&bptt_net, &task_tests);

        DomainRawOutput {
            treatment: BaselineArm {
                name: "local-learned-fb-no-replay".to_string(),
                kind: BaselineKind::LocalTreatment,
                param_count: params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: t_sparsity,
                work_per_accuracy: None,
            },
            ceiling: BaselineArm {
                name: "bptt-no-replay".to_string(),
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
                "sequential n_tasks={n_tasks}, hidden={hidden}, epochs/task={epochs_per_task}, no experience replay"
            ),
        }
    }
}
