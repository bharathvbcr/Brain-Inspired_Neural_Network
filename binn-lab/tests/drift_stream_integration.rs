//! Integration tests for `drift-stream` (`DriftRunner`, `DriftRunConfig`,
//! `ReadoutAudit`, `StimulusProbe`, GC7 sparsity rejection, and parameter parity).

use binn_data::DriftRegime;
use binn_lab::{DriftRunConfig, DriftRunner, DriftSuite, EmitError, RunLog, StructuredLogger};

#[test]
fn drift_runner_quick_synth_passes_audits_and_param_parity() {
    for regime in [
        DriftRegime::AbruptConceptSwap,
        DriftRegime::GradualFeatureDrift,
        DriftRegime::SensorBurstDropout,
    ] {
        let cfg = DriftRunConfig::quick(DriftSuite::Synth, regime);
        let mut runner = DriftRunner::new();
        let report = runner.run(&cfg).expect("quick synth drift run");

        assert!(
            report.all_param_parity_passed,
            "parameter parity failed for synth regime {regime:?}"
        );
        assert!(
            report.all_audits_non_degenerate,
            "degenerate readout audit for synth regime {regime:?}"
        );
        assert_eq!(report.structured_logs.len(), cfg.seeds.len() * 3);
        for line in &report.structured_logs {
            assert!(
                line.contains("activity_sparsity="),
                "GC7 activity_sparsity missing from log line: {line}"
            );
        }

        // Verify markdown and JSONL rendering succeed cleanly.
        let md = DriftRunner::render_markdown(&report, &cfg);
        assert!(md.contains(&report.config_hash));
        let jsonl = DriftRunner::render_jsonl(&report);
        assert!(jsonl.contains("\"kind\":\"summary\""));
        assert!(jsonl.contains("\"kind\":\"step\""));
    }
}

#[test]
fn drift_runner_quick_shd_fixture_test_only_passes_audits_and_param_parity() {
    let mut cfg = DriftRunConfig::quick(DriftSuite::Shd, DriftRegime::SensorBurstDropout);
    cfg.test_only = true;
    cfg.stream.test_only_corruption = true;

    let mut runner = DriftRunner::new();
    let report = runner.run(&cfg).expect("quick shd test-only drift run");

    assert!(report.test_only);
    assert!(
        report.all_param_parity_passed,
        "SHD parameter parity failed"
    );
    assert!(
        report.all_audits_non_degenerate,
        "SHD readout audit was degenerate"
    );
    assert_eq!(report.structured_logs.len(), cfg.seeds.len() * 3);
    for s in &report.seeds {
        assert!(s.local.audit.n_distinct_states.unwrap_or(0) > 1);
        assert!(s.sgd.audit.n_distinct_states.unwrap_or(0) > 1);
        assert!(s.bptt.audit.n_distinct_states.unwrap_or(0) > 1);
    }
}

#[test]
fn drift_runner_is_bit_deterministic_per_seed() {
    let mut cfg = DriftRunConfig::quick(DriftSuite::Synth, DriftRegime::AbruptConceptSwap);
    cfg.seeds = vec![6010001];

    let mut r1 = DriftRunner::new();
    let mut r2 = DriftRunner::new();
    let rep1 = r1.run(&cfg).expect("run 1");
    let rep2 = r2.run(&cfg).expect("run 2");

    assert_eq!(rep1.config_hash, rep2.config_hash);
    assert_eq!(rep1.mean_acc_local.to_bits(), rep2.mean_acc_local.to_bits());
    assert_eq!(rep1.mean_acc_sgd.to_bits(), rep2.mean_acc_sgd.to_bits());
    assert_eq!(rep1.mean_acc_bptt.to_bits(), rep2.mean_acc_bptt.to_bits());
    assert_eq!(rep1.structured_logs, rep2.structured_logs);
    assert_eq!(
        DriftRunner::render_jsonl(&rep1),
        DriftRunner::render_jsonl(&rep2)
    );
}

#[test]
fn drift_runner_rejects_missing_activity_sparsity_gc7() {
    let mut logger = StructuredLogger::new();
    let log = RunLog::new("drift-test", 6010001, "three-factor-local");
    let err = logger
        .emit_results(&log)
        .expect_err("GC7 must reject RunLog without activity_sparsity");
    assert_eq!(err, EmitError::MissingActivitySparsity);
    assert!(logger.lines().is_empty());
}
