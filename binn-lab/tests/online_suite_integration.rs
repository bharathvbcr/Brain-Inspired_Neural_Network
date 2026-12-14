//! Integration tests for the trait-driven streaming and meta-learning benchmark framework.
//!
//! Covers:
//! 1. Move-only single-pass stream consumption (`NeuromorphicStream` and `EpisodeStream`).
//! 2. O(1) temporal memory bounds for local plasticity, OTTT, and SLTT vs O(T) for BPTT.
//! 3. Pre-run parameter-count and compute-budget parity rejection.
//! 4. Bit-exact seed determinism across all four protocol presets.
//! 5. Valid `ReadoutAudit` and GC7 `activity_sparsity` emission on CI fixtures.

use binn_data::{
    ClassIncConfig, ClassIncrementalStream, ClassIncrementalStreamAdapter, EpisodeStream,
    FewShotEpisodeStream, FrequencyGeometry, NeuromorphicStream, ShdEvent, ShdEventContract,
    ShdEventSample, ShdEventStream, TemporalOrderSplit, TemporalOrderStream, TEMPORAL_DIFFICULTIES,
};
use binn_lab::{
    verify_post_run_memory, verify_pre_run_parity, ArmBudgetSpec, EmitError, OnlineProtocol,
    OnlineSuiteConfig, OnlineSuiteRunner, ParityTolerance, RunLog, StructuredLogger,
};
use binn_learn::{
    MultiAreaOnlineLearner, OnlineBaselineLearner, OnlineSgdBpttBaseline, OnlineStepLearner,
    OtttBaseline, SlttBaseline, TemporalMemoryOrder, ThreeFactorOnlineLearner,
};

#[test]
fn move_only_streams_consume_items_exactly_once() {
    // 1. SHD Event Contract adapter.
    let shd_samples = vec![
        ShdEventSample {
            label: 0,
            events: vec![ShdEvent {
                time_s: 0.05,
                channel: 3,
            }],
        },
        ShdEventSample {
            label: 1,
            events: vec![ShdEvent {
                time_s: 0.15,
                channel: 12,
            }],
        },
    ];
    let mut shd_stream = ShdEventStream::new(
        shd_samples,
        ShdEventContract::fixed(100).unwrap(),
        FrequencyGeometry::AdjacentSum5,
    );
    let mut n = 0;
    while let Some(item) = shd_stream.next_item() {
        assert_eq!(item.n_in, 140);
        n += 1;
    }
    assert_eq!(n, 2);
    assert!(shd_stream.next_item().is_none());

    // 2. ClassIncrementalStream adapter.
    let ci_cfg = ClassIncConfig::quick(13);
    let expected = ci_cfg.n_classes * ci_cfg.train_per_class;
    let mut ci_stream = ClassIncrementalStreamAdapter::new(ClassIncrementalStream::new(ci_cfg));
    let mut ci_count = 0;
    while ci_stream.next_item().is_some() {
        ci_count += 1;
    }
    assert_eq!(ci_count, expected);
    assert!(ci_stream.next_item().is_none());

    // 3. TemporalOrderSplit adapter.
    let split = TemporalOrderSplit::generate(12, 8, TEMPORAL_DIFFICULTIES[0], 19).unwrap();
    let (mut to_stream, test) = TemporalOrderStream::from_split(split);
    assert_eq!(test.len(), 8);
    let mut to_count = 0;
    while to_stream.next_item().is_some() {
        to_count += 1;
    }
    assert_eq!(to_count, 12);
    assert!(to_stream.next_item().is_none());

    // 4. EpisodeStream adapter.
    let pool = FewShotEpisodeStream::synthesize_pool(6, 10, 16, 6, 0.05, 29);
    let mut ep_stream = FewShotEpisodeStream::new(pool, 5, 1, 2, 3, 31, "few-shot-5w1s").unwrap();
    let mut eps = 0;
    while let Some(ep) = ep_stream.next_episode() {
        assert_eq!(ep.support.len(), 5);
        assert_eq!(ep.query.len(), 10);
        eps += 1;
    }
    assert_eq!(eps, 3);
    assert!(ep_stream.next_episode().is_none());
}

#[test]
fn constant_o1_vs_linear_ot_temporal_memory_audit() {
    let short_seq = vec![vec![0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 4];
    let long_seq = vec![vec![0.0, 0.0, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0]; 96];

    let mut tf = ThreeFactorOnlineLearner::new(8, 16, 4, 0.05, 1e-4, 8.0, 7);
    let mut ma = MultiAreaOnlineLearner::new(8, 16, 4, 0.05, 0.01, 1e-4, 8.0, 7);
    let mut ottt = OtttBaseline::new(8, 16, 4, 0.05, 7);
    let mut sltt = SlttBaseline::new(8, 16, 4, 0.05, 7);
    let mut bptt = OnlineSgdBpttBaseline::new(8, 16, 4, 0.05, 7);

    let tf_s = tf.predict_and_observe(&short_seq, 0);
    let tf_l = tf.predict_and_observe(&long_seq, 1);
    assert_eq!(tf_s.peak_temporal_bytes, tf_l.peak_temporal_bytes);

    let ma_s = ma.predict_and_observe(&short_seq, 0);
    let ma_l = ma.predict_and_observe(&long_seq, 1);
    assert_eq!(ma_s.peak_temporal_bytes, ma_l.peak_temporal_bytes);

    let o_s = ottt.step_online(&short_seq, 0);
    let o_l = ottt.step_online(&long_seq, 1);
    assert_eq!(o_s.peak_temporal_bytes, o_l.peak_temporal_bytes);

    let s_s = sltt.step_online(&short_seq, 0);
    let s_l = sltt.step_online(&long_seq, 1);
    assert_eq!(s_s.peak_temporal_bytes, s_l.peak_temporal_bytes);

    let b_s = bptt.step_online(&short_seq, 0);
    let b_l = bptt.step_online(&long_seq, 1);
    assert!(
        b_l.peak_temporal_bytes >= 16 * b_s.peak_temporal_bytes,
        "BPTT must exhibit O(T) growth: short={} long={}",
        b_s.peak_temporal_bytes,
        b_l.peak_temporal_bytes
    );

    let specs = vec![
        ArmBudgetSpec {
            arm_name: tf.name().to_string(),
            param_count: tf.param_count(),
            ops_per_step: tf.ops_per_step(),
            step_state_bytes: tf.step_state_bytes(),
            peak_temporal_bytes: tf.peak_temporal_bytes(),
            temporal_memory_order: tf.temporal_memory_order(),
        },
        ArmBudgetSpec {
            arm_name: ma.name().to_string(),
            param_count: ma.param_count(),
            ops_per_step: ma.ops_per_step(),
            step_state_bytes: ma.step_state_bytes(),
            peak_temporal_bytes: ma.peak_temporal_bytes(),
            temporal_memory_order: ma.temporal_memory_order(),
        },
        ArmBudgetSpec {
            arm_name: ottt.name().to_string(),
            param_count: ottt.param_count(),
            ops_per_step: ottt.ops_per_step(),
            step_state_bytes: ottt.step_state_bytes(),
            peak_temporal_bytes: ottt.peak_temporal_bytes(),
            temporal_memory_order: ottt.temporal_memory_order(),
        },
        ArmBudgetSpec {
            arm_name: sltt.name().to_string(),
            param_count: sltt.param_count(),
            ops_per_step: sltt.ops_per_step(),
            step_state_bytes: sltt.step_state_bytes(),
            peak_temporal_bytes: sltt.peak_temporal_bytes(),
            temporal_memory_order: sltt.temporal_memory_order(),
        },
        ArmBudgetSpec {
            arm_name: bptt.name().to_string(),
            param_count: bptt.param_count(),
            ops_per_step: bptt.ops_per_step(),
            step_state_bytes: bptt.step_state_bytes(),
            peak_temporal_bytes: bptt.peak_temporal_bytes(),
            temporal_memory_order: TemporalMemoryOrder::LinearOT,
        },
    ];
    let tol = ParityTolerance::default();
    assert!(verify_pre_run_parity(&specs, &tol).is_ok());
    assert!(verify_post_run_memory(&specs, &tol).is_ok());
}

#[test]
fn all_four_quick_presets_are_bit_exact_deterministic_and_audited() {
    for protocol in [
        OnlineProtocol::OnePassShd,
        OnlineProtocol::FewShot5w1s,
        OnlineProtocol::FewShot5w5s,
        OnlineProtocol::ContinualStream,
    ] {
        let cfg = OnlineSuiteConfig::for_protocol(protocol, true);
        let r1 = OnlineSuiteRunner::run(&cfg).expect("first run must succeed");
        let r2 = OnlineSuiteRunner::run(&cfg).expect("second run must succeed");

        assert_eq!(r1.config_hash, r2.config_hash);
        assert!(r1.parity_verified);
        assert!(r1.memory_verified);
        assert_eq!(r1.arms.len(), r2.arms.len());

        for (a, b) in r1.arms.iter().zip(r2.arms.iter()) {
            assert_eq!(a.arm_name, b.arm_name);
            assert_eq!(a.mean_accuracy.to_bits(), b.mean_accuracy.to_bits());
            assert_eq!(a.mean_loss.to_bits(), b.mean_loss.to_bits());
            assert_eq!(a.activity_sparsity.to_bits(), b.activity_sparsity.to_bits());
            assert_eq!(a.work, b.work);
            assert_eq!(a.verdict, b.verdict);
            assert!(!a.run_logs.is_empty(), "GC7 run logs must be emitted");
            assert!(
                a.run_logs.iter().all(|l| l.contains("activity_sparsity=")),
                "every emitted log line must record activity_sparsity"
            );
            assert!(
                !a.readout_audit.is_degenerate(),
                "arm `{}` in `{}` must not be degenerate: {}",
                a.arm_name,
                protocol.as_str(),
                a.readout_audit
            );
        }
    }
}

#[test]
fn gc7_refuses_run_log_without_activity_sparsity() {
    let mut logger = StructuredLogger::new();
    let log = RunLog::new("online-test", 1, "binn-three-factor");
    assert_eq!(
        logger.emit_results(&log),
        Err(EmitError::MissingActivitySparsity)
    );
}
