//! Integration tests for `binn-verdict`, `SeedMetricRecord` JSONL logging,
//! preregistered `.gate` specifications, and Wave 29 verdict reproduction.

use std::path::PathBuf;
use std::process::Command;

use binn_lab::verdict::{
    evaluate_gate, load_records_from_path, render_jsonl, render_markdown, CheckStatus, GateSpec,
    OverallVerdict,
};
use binn_lab::{
    C2Config, C2Runner, C3BpttConfig, C3BpttRunner, C3Config, C3Runner, R1Config, R1Runner,
    R2Config, R2Runner, SeedMetricLog, SeedMetricRecord, VERDICT_PIPED_ENV,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("binn-lab should live under workspace root")
        .to_path_buf()
}

fn temp_file(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("binn_verdict_test_{}_{name}", std::process::id()));
    p
}

#[test]
fn all_repository_gate_files_parse_cleanly() {
    let gates_dir = repo_root().join("gates");
    let mut count = 0usize;
    for entry in std::fs::read_dir(&gates_dir).expect("gates/ directory must exist") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("gate") {
            let spec = GateSpec::from_file(&path)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert!(
                !spec.gate_id.is_empty(),
                "{} must define gate_id",
                path.display()
            );
            assert!(
                !spec.checks.is_empty(),
                "{} must define at least one check",
                path.display()
            );
            count += 1;
        }
    }
    assert!(
        count >= 10,
        "expected at least 10 preregistered .gate files, found {count}"
    );
}

#[test]
fn wave29_reproduces_verdicts_and_flags_shared_mask_seed() {
    let root = repo_root();
    let w29_dir = root.join("results/shd_attention_wave29_local");
    let plan_path = w29_dir.join("plan_w29.json");
    let gate_path = root.join("gates/wave29.gate");

    let records = load_records_from_path(&w29_dir, Some(&plan_path)).expect("load wave29 records");
    assert_eq!(records.len(), 48, "Wave 29 local directory holds 48 cells");

    let gate = GateSpec::from_file(&gate_path).expect("parse wave29.gate");
    let report = evaluate_gate(&records, &gate).expect("evaluate wave29 gate");
    let report_repeat = evaluate_gate(&records, &gate).expect("repeat wave29 evaluation");

    // Determinism: identical reports and JSONL output across runs.
    assert_eq!(report, report_repeat);
    assert_eq!(render_jsonl(&report), render_jsonl(&report_repeat));

    assert_eq!(report.overall, OverallVerdict::Pass);
    assert_eq!(report.records_retained, 48);
    assert_eq!(report.distinct_training_seeds, 12);
    assert_eq!(report.records_filtered_seed, 0);
    assert_eq!(report.records_filtered_invalid, 0);

    // Sensitivity gate: 12/12 pairs > 0.03, mean drop ~ +0.1112.
    let sens = report
        .checks
        .iter()
        .find(|c| c.name == "sensitivity")
        .expect("sensitivity check");
    assert_eq!(sens.status, CheckStatus::Pass);
    assert_eq!(sens.n_pairs, 12);
    assert_eq!(sens.passing_pairs, Some(12));
    let sens_mean = sens.bootstrap.expect("sensitivity bootstrap").mean;
    assert!(
        (sens_mean - 0.1112).abs() < 1e-3,
        "expected sensitivity mean ~ +0.1112, got {sens_mean}"
    );

    // H29-1: MET 12/12, mean DiD ~ -0.0467.
    let h1 = report
        .checks
        .iter()
        .find(|c| c.name == "H29-1")
        .expect("H29-1 check");
    assert_eq!(h1.status, CheckStatus::Pass);
    assert_eq!(h1.n_pairs, 12);
    assert_eq!(h1.passing_pairs, Some(12));
    let h1_mean = h1.bootstrap.expect("H29-1 bootstrap").mean;
    assert!(
        (h1_mean - (-0.0467)).abs() < 1e-3,
        "expected H29-1 DiD ~ -0.0467, got {h1_mean}"
    );

    // H29-2: MET 11/12, mean DiD ~ -0.0467.
    let h2 = report
        .checks
        .iter()
        .find(|c| c.name == "H29-2")
        .expect("H29-2 check");
    assert_eq!(h2.status, CheckStatus::Pass);
    assert_eq!(h2.n_pairs, 12);
    assert_eq!(h2.passing_pairs, Some(11));

    // H29-3: descriptive only.
    let h3 = report
        .checks
        .iter()
        .find(|c| c.name == "H29-3")
        .expect("H29-3 check");
    assert_eq!(h3.status, CheckStatus::Descriptive);

    // Shared dataset/deletion-mask seed audit must flag 5170001.
    assert!(
        report
            .shared_seed_warnings
            .iter()
            .any(|w| w.shared_dataset_seed == 5170001),
        "expected SHARED_DATASET_SEED warning for 5170001, got: {:?}",
        report.shared_seed_warnings
    );

    // Rejecting Wave 28 forbidden seeds (5170001..=5170012).
    let mut with_borrowed = records.clone();
    with_borrowed.push(
        SeedMetricRecord::new(
            "w29asy",
            "shd-cal-cell-v1",
            1,
            5170001,
            5170001,
            "ff+fixed:intact",
        )
        .with_metric("accuracy", 0.99),
    );
    let filtered_report = evaluate_gate(&with_borrowed, &gate).expect("filter forbidden seed");
    assert_eq!(filtered_report.records_filtered_seed, 1);
    assert_eq!(filtered_report.records_retained, 48);
}

#[test]
fn non_c1_runners_emit_parseable_jsonl_graded_as_pilot_below_min_seeds() {
    let root = repo_root();

    // C2 quick run -> JSONL roundtrip -> gates/c2.gate -> PILOT.
    let mut c2_cfg = C2Config::c2_quick();
    c2_cfg.n_seeds = 2;
    c2_cfg.kill_gate_override = true;
    let c2_report = C2Runner::new().run_c2(&c2_cfg);
    let c2_records = C2Runner::seed_metric_records(&c2_report, &c2_cfg);
    assert!(!c2_records.is_empty());
    let c2_path = temp_file("c2.jsonl");
    let mut c2_log = SeedMetricLog::new();
    c2_log.extend(c2_records);
    c2_log.write_jsonl(&c2_path).expect("write c2 jsonl");
    let c2_loaded = SeedMetricLog::read_jsonl(&c2_path).expect("read c2 jsonl");
    let _ = std::fs::remove_file(&c2_path);
    let c2_gate = GateSpec::from_file(root.join("gates/c2.gate")).expect("c2.gate");
    let c2_verdict = evaluate_gate(&c2_loaded, &c2_gate).expect("eval c2");
    assert_eq!(c2_verdict.overall, OverallVerdict::Pilot);
    assert!(render_markdown(&c2_verdict).contains("PILOT"));

    // C3 quick run -> JSONL roundtrip -> gates/c3.gate -> PILOT.
    let mut c3_cfg = C3Config::c3_quick();
    c3_cfg.n_seeds = 2;
    c3_cfg.kill_gate_override = true;
    let c3_report = C3Runner::new().run_c3(&c3_cfg);
    let c3_records = C3Runner::seed_metric_records(&c3_report, &c3_cfg);
    assert!(!c3_records.is_empty());
    let c3_gate = GateSpec::from_file(root.join("gates/c3.gate")).expect("c3.gate");
    let c3_verdict = evaluate_gate(&c3_records, &c3_gate).expect("eval c3");
    assert_eq!(c3_verdict.overall, OverallVerdict::Pilot);

    // C3 BPTT quick run -> JSONL roundtrip -> gates/c3_bptt.gate -> PILOT.
    let mut bptt_cfg = C3BpttConfig::quick();
    bptt_cfg.n_seeds = 2;
    bptt_cfg.kill_gate_override = true;
    let bptt_report = C3BpttRunner::new().run(&bptt_cfg);
    let bptt_records = C3BpttRunner::seed_metric_records(&bptt_report, &bptt_cfg);
    assert!(!bptt_records.is_empty());
    let bptt_gate = GateSpec::from_file(root.join("gates/c3_bptt.gate")).expect("c3_bptt.gate");
    let bptt_verdict = evaluate_gate(&bptt_records, &bptt_gate).expect("eval c3_bptt");
    assert_eq!(bptt_verdict.overall, OverallVerdict::Pilot);

    // R1 quick run -> JSONL roundtrip -> gates/r1.gate -> PILOT.
    let mut r1_cfg = R1Config::r1_quick();
    r1_cfg.n_seeds = 2;
    r1_cfg.kill_gate_override = true;
    let r1_report = R1Runner::new().run_r1(&r1_cfg);
    let r1_records = R1Runner::seed_metric_records(&r1_report, &r1_cfg);
    assert!(!r1_records.is_empty());
    let r1_gate = GateSpec::from_file(root.join("gates/r1.gate")).expect("r1.gate");
    let r1_verdict = evaluate_gate(&r1_records, &r1_gate).expect("eval r1");
    assert_eq!(r1_verdict.overall, OverallVerdict::Pilot);

    // R2 quick run -> JSONL roundtrip -> gates/r2.gate -> PILOT.
    let mut r2_cfg = R2Config::r2_quick();
    r2_cfg.n_seeds = 2;
    r2_cfg.kill_gate_override = true;
    let r2_report = R2Runner::new().run_r2(&r2_cfg);
    let r2_records = R2Runner::seed_metric_records(&r2_report, &r2_cfg);
    assert!(!r2_records.is_empty());
    let r2_gate = GateSpec::from_file(root.join("gates/r2.gate")).expect("r2.gate");
    let r2_verdict = evaluate_gate(&r2_records, &r2_gate).expect("eval r2");
    assert_eq!(r2_verdict.overall, OverallVerdict::Pilot);
}

#[test]
fn hierarchical_bootstrap_roundtrips_through_jsonl_and_gate_evaluator() {
    let mut records = Vec::new();
    let labels = vec![0u32, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    for seed in 1u64..=10 {
        let mut hidden_preds = labels.clone();
        // 90% accurate hidden arm
        let flip = (seed as usize) % labels.len();
        hidden_preds[flip] = 1 - hidden_preds[flip];
        // 50% accurate input-only arm
        let input_preds = vec![0u32; labels.len()];
        records.push(
            SeedMetricRecord::new("hier_test", "cfg_hier", 1, seed * 100, seed, "hidden")
                .with_metric("accuracy", 0.9)
                .with_predictions(hidden_preds, labels.clone()),
        );
        records.push(
            SeedMetricRecord::new("hier_test", "cfg_hier", 1, seed * 100, seed, "input_only")
                .with_metric("accuracy", 0.5)
                .with_predictions(input_preds, labels.clone()),
        );
    }

    let path = temp_file("hier.jsonl");
    let mut log = SeedMetricLog::new();
    log.extend(records);
    log.write_jsonl(&path).expect("write hier jsonl");
    let loaded = SeedMetricLog::read_jsonl(&path).expect("read hier jsonl");
    let _ = std::fs::remove_file(&path);

    let gate = GateSpec::parse(
        "gate_id = hier_gate\n\
         experiment = hier_test\n\
         min_seeds = 10\n\
         bootstrap_draws = 500\n\
         [check.hidden_beats_input]\n\
         kind = hierarchical_equivalence\n\
         arm_a = hidden\n\
         arm_b = input_only\n\
         metric = accuracy\n\
         direction = greater\n\
         threshold = 0.0\n",
    )
    .expect("parse hier gate");

    let report = evaluate_gate(&loaded, &gate).expect("eval hier gate");
    assert_eq!(report.overall, OverallVerdict::Pass);
    let check = &report.checks[0];
    assert_eq!(check.status, CheckStatus::Pass);
    let hier = check.hierarchical.expect("hierarchical summary");
    assert!(hier.hidden_clearly_better);
    assert!(hier.lower_95 > 0.0);
}

#[test]
fn c2_cli_emits_ungated_banner_and_jsonl_evaluated_by_binn_verdict() {
    let root = repo_root();
    let jsonl_path = temp_file("cli_c2.jsonl");
    let md_path = temp_file("cli_c2_report.md");

    let c2_bin = env!("CARGO_BIN_EXE_c2");
    let verdict_bin = env!("CARGO_BIN_EXE_binn-verdict");

    // Without BINN_VERDICT_PIPED, runner must emit UNGATED_LOG banner on stderr.
    let out = Command::new(c2_bin)
        .env_remove(VERDICT_PIPED_ENV)
        .args([
            "--enable-c2",
            "--quick",
            "--out",
            md_path.to_str().unwrap(),
            "--log-jsonl",
            jsonl_path.to_str().unwrap(),
        ])
        .output()
        .expect("run c2 binary");
    assert!(
        out.status.success(),
        "c2 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("UNGATED_LOG"),
        "expected UNGATED_LOG banner on stderr, got: {stderr}"
    );

    // Pipe JSONL into binn-verdict with gates/c2.gate.
    let verdict_out = Command::new(verdict_bin)
        .args([
            "--log",
            jsonl_path.to_str().unwrap(),
            "--gate",
            root.join("gates/c2.gate").to_str().unwrap(),
            "--format",
            "markdown",
        ])
        .output()
        .expect("run binn-verdict");
    assert!(
        verdict_out.status.success(),
        "binn-verdict failed: {}",
        String::from_utf8_lossy(&verdict_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&verdict_out.stdout);
    assert!(
        stdout.contains("Overall verdict:** **PILOT**"),
        "expected PILOT verdict for --quick run, got:\n{stdout}"
    );

    let _ = std::fs::remove_file(&jsonl_path);
    let _ = std::fs::remove_file(&md_path);
}
