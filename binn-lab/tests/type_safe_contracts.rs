//! Compile-time API assertions and runtime regression tests for:
//! 1. Type-safe `MatchedForward` / `MatchedArmBuilder` topology enforcement.
//! 2. `PositiveControlRunner` with `PositiveControlScope::ActiveRule` across all
//!    12 live-RFB protocols plus `DfaSpikeRunner` and `EpropTrueRunner` (14 total).
//! 3. Private `run_positive_control` in `runner.rs` (no external delegation).
//! 4. Label-free `EvalTrace` / `finish_eval_trial` in `runner_dfa_spike.rs` and
//!    `runner_eprop_true.rs`.
//! 5. Immutable canonical C1 default hash `c1-118207fbc3eaba53`.

use std::fs;
use std::path::Path;

use binn_lab::{
    C1Runner, Config, CreditRunner, DfaSpikeConfig, DfaSpikeRunner, EpropTrueConfig,
    EpropTrueRunner, MatchedArmBuilder, PositiveControlRunner, PositiveControlScope, Runner,
};
use binn_learn::{MatchedForward, DEFAULT_MATCHED_BETA};

fn assert_positive_control_runner<R: PositiveControlRunner>(runner: &R) {
    assert_eq!(
        runner.positive_control_scope(),
        PositiveControlScope::ActiveRule
    );
}

#[test]
fn compile_time_positive_control_runner_trait_bounds() {
    assert_positive_control_runner(&C1Runner::new());
    assert_positive_control_runner(&Runner::new());
    assert_positive_control_runner(&DfaSpikeRunner::new());
    assert_positive_control_runner(&EpropTrueRunner::new());
    assert_positive_control_runner(&CreditRunner::new());
}

#[test]
fn canonical_c1_default_hash_is_unchanged() {
    assert_eq!(Config::c1_default().hash_string(), "c1-118207fbc3eaba53");
}

#[test]
fn matched_arm_builder_enforces_topology_parity_across_all_arms() {
    let ff = MatchedArmBuilder::new(
        MatchedForward::FeedForward,
        12,
        DEFAULT_MATCHED_BETA,
        0x1234,
    );
    assert_eq!(ff.forward(), MatchedForward::FeedForward);

    assert!(ff.gradient(0.02).arch().wrec().is_none());
    assert!(ff.local(0.05, 0.001).arch().wrec().is_none());
    assert!(ff.eventprop(0.02).arch().wrec().is_none());
    assert!(ff.dfa(0.05, 0.001).arch().wrec().is_none());
    assert!(ff.broadcast_err(0.05, 0.001).arch().wrec().is_none());
    assert!(ff.rl_graded(0.05, 0.001).arch().wrec().is_none());
    assert!(ff.rl_reinforce_fb(0.05, 0.001).arch().wrec().is_none());
    assert!(ff.rl_flat(0.05, 0.001).arch().wrec().is_none());

    let rec = MatchedArmBuilder::new(MatchedForward::Recurrent, 12, DEFAULT_MATCHED_BETA, 0x1234);
    assert_eq!(rec.forward(), MatchedForward::Recurrent);

    assert_eq!(
        rec.gradient(0.02).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.local(0.05, 0.001).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.eventprop(0.02).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.dfa(0.05, 0.001).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.broadcast_err(0.05, 0.001)
            .arch()
            .wrec()
            .map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.rl_graded(0.05, 0.001).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.rl_reinforce_fb(0.05, 0.001)
            .arch()
            .wrec()
            .map(<[f32]>::len),
        Some(144)
    );
    assert_eq!(
        rec.rl_flat(0.05, 0.001).arch().wrec().map(<[f32]>::len),
        Some(144)
    );
}

#[test]
fn run_positive_control_is_private_and_never_resets_experiment_to_c1() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let runner_src = fs::read_to_string(src_dir.join("runner.rs")).expect("read runner.rs");

    assert!(
        !runner_src.contains("pub(crate) fn run_positive_control")
            && !runner_src.contains("pub fn run_positive_control"),
        "run_positive_control must be private to runner.rs"
    );
    assert!(
        runner_src.contains("fn run_positive_control("),
        "private fn run_positive_control must exist in runner.rs"
    );
    assert!(
        !runner_src.contains("cfg.experiment = \"c1\".into()"),
        "run_positive_control must not reset live-RFB protocols to default c1"
    );

    for external in [
        "runner_dfa_spike.rs",
        "runner_eprop_true.rs",
        "runner_credit.rs",
    ] {
        let text = fs::read_to_string(src_dir.join(external)).expect("read external runner");
        assert!(
            !text.contains("run_positive_control("),
            "{external} must not call runner::run_positive_control directly"
        );
    }
}

#[test]
fn spiking_eval_trace_omits_label_and_finish_eval_never_forces_target_spikes() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for file in ["runner_dfa_spike.rs", "runner_eprop_true.rs"] {
        let text = fs::read_to_string(src_dir.join(file)).expect("read spiking runner");
        assert!(
            text.contains("struct EvalTrace") && text.contains("struct TrainTrace"),
            "{file} must split EvalTrace and TrainTrace"
        );
        assert!(
            text.contains("fn forward_eval(&mut self, seq: &[Sample]) -> EvalTrace"),
            "{file} forward_eval must not accept a label parameter"
        );
        assert!(
            text.contains("fn finish_eval_trial(&mut self, trace: EvalTrace)"),
            "{file} finish_eval_trial must accept label-free EvalTrace"
        );
        let eval_struct_start = text.find("struct EvalTrace").expect("EvalTrace");
        let eval_struct_end = eval_struct_start
            + text[eval_struct_start..]
                .find('}')
                .expect("EvalTrace closing brace");
        let eval_struct_body = &text[eval_struct_start..eval_struct_end];
        assert!(
            !eval_struct_body.contains("label"),
            "{file} EvalTrace must not contain a label field"
        );
    }
}

#[test]
fn all_14_protocols_run_active_rule_positive_controls() {
    let c1_runner = C1Runner::new();
    let live_rfb_protocols: [(&str, Config); 12] = [
        ("v13 reinforce_fb", Config::c1_reinforce_fb_quick()),
        (
            "v14 reinforce_fb_epoch",
            Config::c1_reinforce_fb_epoch_quick(),
        ),
        (
            "v22 reinforce_fb_learned",
            Config::c1_reinforce_fb_learned_quick(),
        ),
        ("v15 structured_fb", Config::c1_structured_fb_quick()),
        (
            "v16 structured_fb_epoch",
            Config::c1_structured_fb_epoch_quick(),
        ),
        (
            "v17 structured_fb_capacity",
            Config::c1_structured_fb_capacity_quick(),
        ),
        ("v18 elig_rfb", Config::c1_elig_rfb_quick()),
        (
            "v19 structured_fb_teach",
            Config::c1_structured_fb_teach_quick(),
        ),
        (
            "v21 structured_fb_soft",
            Config::c1_structured_fb_soft_quick(),
        ),
        (
            "v23 structured_fb_finth",
            Config::c1_structured_fb_finth_quick(),
        ),
        (
            "v24 structured_fb_cont",
            Config::c1_structured_fb_cont_quick(),
        ),
        ("v25 counterfactual", Config::c1_counterfactual_quick()),
    ];

    for (name, mut cfg) in live_rfb_protocols {
        assert!(
            cfg.uses_live_reinforce_feedback(),
            "{name} must be a live-RFB protocol"
        );
        // Keep test fast while exercising the full active-rule PC path.
        cfg.n_seeds = 1;
        let seed = cfg.seeds()[0];
        let outcome = c1_runner.run_active_positive_control(&cfg, seed);
        assert_eq!(
            outcome.scope,
            PositiveControlScope::ActiveRule,
            "{name} must report ActiveRule PC scope"
        );
        assert!(
            outcome.accuracy.is_finite() && (0.0..=1.0).contains(&outcome.accuracy),
            "{name} PC accuracy out of range: {}",
            outcome.accuracy
        );
    }

    // Protocol 13: DfaSpikeRunner
    let mut dfa_cfg = DfaSpikeConfig::quick();
    dfa_cfg.base.n_seeds = 1;
    dfa_cfg.matched_epochs = 1;
    let dfa_outcome =
        DfaSpikeRunner::new().run_active_positive_control(&dfa_cfg, dfa_cfg.seeds()[0]);
    assert_eq!(dfa_outcome.scope, PositiveControlScope::ActiveRule);
    assert!(dfa_outcome.accuracy.is_finite() && (0.0..=1.0).contains(&dfa_outcome.accuracy));

    // Protocol 14: EpropTrueRunner
    let mut eprop_cfg = EpropTrueConfig::quick();
    eprop_cfg.base.n_seeds = 1;
    eprop_cfg.matched_epochs = 1;
    let eprop_outcome =
        EpropTrueRunner::new().run_active_positive_control(&eprop_cfg, eprop_cfg.seeds()[0]);
    assert_eq!(eprop_outcome.scope, PositiveControlScope::ActiveRule);
    assert!(eprop_outcome.accuracy.is_finite() && (0.0..=1.0).contains(&eprop_outcome.accuracy));
}
