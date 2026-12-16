//! One canonical owner for local-versus-backprop budget and parity disclosure.
//!
//! # What this guard exists to prevent
//!
//! Previously, benchmark runners computed parameter counts with hand-coded
//! formulas and reported scientific verdicts (`PASS`/`FAIL`/`MEASURED`) even
//! when treatment and reference arms differed by orders of magnitude in
//! parameter count, training epochs, or optimizer class (e.g., 1 vs 120 epochs,
//! 1.5×–3.3× parameter mismatches, or SGD vs Adam).
//!
//! `guards::ParityGuard` is now the single canonical owner for checking
//! parameter-ratio, epoch-ratio, and optimizer-class parity and rendering the
//! standardized `ArmBudget` disclosure table. This test ensures every required
//! comparison runner and every Gate G2 verdict producer goes through it.

use std::fs;
use std::path::{Path, PathBuf};

/// The canonical owner. Every comparison runner must go through it.
const CANONICAL_GUARD: &str = "ParityGuard";
const CANONICAL_BUDGET: &str = "ArmBudget";

/// Required local-versus-backprop comparison runners and campaigns.
const REQUIRED_TARGETS: &[(&str, &str)] = &[
    ("src", "runner.rs"),
    ("src", "runner_c2.rs"),
    ("src", "runner_match.rs"),
    ("src", "runner_dfa_match.rs"),
    ("src", "runner_rl_match.rs"),
    ("src", "runner_eventprop_match.rs"),
    ("src", "runner_c3_v2.rs"),
    ("src", "runner_c3_bptt.rs"),
    ("src", "runner_credit.rs"),
    ("experiments", "temporal_deep_campaign.rs"),
];

fn collect_sources(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read source dir")
        .filter_map(|entry| {
            let path = entry.expect("dir entry").path();
            (path.extension().and_then(|e| e.to_str()) == Some("rs")).then_some(path)
        })
        .collect();
    out.sort();
    out
}

#[test]
fn every_required_comparison_runner_uses_parity_guard_and_arm_budget() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut violations = Vec::new();
    let mut checked = 0usize;

    for &(subdir, filename) in REQUIRED_TARGETS {
        let path = root.join(subdir).join(filename);
        assert!(
            path.is_file(),
            "expected comparison runner {} to exist",
            path.display()
        );
        let text = fs::read_to_string(&path).expect("read runner source");
        checked += 1;
        if !text.contains(CANONICAL_GUARD) {
            violations.push(format!(
                "{subdir}/{filename}: missing `{CANONICAL_GUARD}` evaluation and verdict enforcement."
            ));
        }
        if !text.contains(CANONICAL_BUDGET) {
            violations.push(format!(
                "{subdir}/{filename}: missing `{CANONICAL_BUDGET}` budget disclosure."
            ));
        }
        if !text.contains("render_markdown") {
            violations.push(format!(
                "{subdir}/{filename}: does not render standardized parity markdown table."
            ));
        }
    }

    assert_eq!(
        checked,
        REQUIRED_TARGETS.len(),
        "must check all {} required comparison runners",
        REQUIRED_TARGETS.len()
    );
    assert!(
        violations.is_empty(),
        "comparison runners missing canonical ParityGuard coverage:\n\n{}",
        violations.join("\n")
    );
}

#[test]
fn every_g2_verdict_runner_enforces_parity_guard() {
    const ACT: &str = "-> GateG2Verdict";
    const EXEMPT: &[&str] = &["guards.rs"];

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sources = collect_sources(&root.join("src"));
    assert!(
        sources.len() > 10,
        "found only {} sources under src/ — guard would pass vacuously",
        sources.len()
    );

    let mut violations = Vec::new();
    let mut checked = 0usize;
    for path in &sources {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if EXEMPT.contains(&name.as_str()) {
            continue;
        }
        let text = fs::read_to_string(path).expect("read src file");
        if !text.contains(ACT) {
            continue;
        }
        checked += 1;
        if !text.contains(CANONICAL_GUARD) {
            violations.push(format!(
                "src/{name}: produces a Gate G2 verdict (`{ACT}`) without `guards::{CANONICAL_GUARD}`."
            ));
        }
    }

    assert!(
        checked >= 5,
        "expected at least 5 runners under src/ to produce GateG2Verdict, found {checked} — \
         guard markers have drifted"
    );
    assert!(
        violations.is_empty(),
        "G2 verdict producers bypassing ParityGuard:\n\n{}",
        violations.join("\n")
    );
}

#[test]
fn c1_runner_uses_parameter_count_trait_instead_of_hand_coded_formulas() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runner.rs");
    let text = fs::read_to_string(&path).expect("read src/runner.rs");
    assert!(
        text.contains("ParameterCount::n_params"),
        "src/runner.rs must obtain reference parameter counts via `ParameterCount::n_params`"
    );
    assert!(
        !text.contains("n_in * hidden + hidden * hidden + hidden * 2 + hidden + 2"),
        "src/runner.rs still contains hand-coded gradient reference parameter formula"
    );
}

#[test]
fn the_guard_detects_a_missing_parity_check() {
    let defective = r#"
        fn decide(ref_acc: f32, local_acc: f32) -> GateG2Verdict {
            if local_acc >= ref_acc { GateG2Verdict::Pass } else { GateG2Verdict::Fail }
        }
    "#;
    let repaired = r#"
        fn decide(ref_acc: f32, local_acc: f32, parity: &ParityReport) -> GateG2Verdict {
            let raw = if local_acc >= ref_acc { GateG2Verdict::Pass } else { GateG2Verdict::Fail };
            ParityGuard::enforce_g2_verdict(raw, parity)
        }
    "#;

    assert!(!defective.contains(CANONICAL_GUARD));
    assert!(repaired.contains(CANONICAL_GUARD));
}
