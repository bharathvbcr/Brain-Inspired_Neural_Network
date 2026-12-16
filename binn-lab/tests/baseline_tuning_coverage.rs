//! Every module running a backprop baseline must tune it via `TuningCertificate`
//! (produced by `ValidationTuner::select` on a `SealedEvaluationSplit`) or be
//! explicitly listed in [`KNOWN_UNTUNED`].
//!
//! Modeled directly on `binn-lab/tests/readout_audit_coverage.rs`:
//!
//! * A **new** runner or experiment referencing any backprop baseline type
//!   without a `TuningCertificate` fails CI immediately.
//! * A listed legacy file that gains `TuningCertificate` **also** fails until
//!   it is removed from [`KNOWN_UNTUNED`], guaranteeing the debt list only
//!   shrinks.
//! * A self-calibration test (`rejects_synthetic_untuned_baseline_invocation`)
//!   proves the detector catches untuned invocations even when a comment names
//!   `TuningCertificate`.

use std::fs;
use std::path::{Path, PathBuf};

/// Backprop baseline symbols governed by the validation-tuning contract.
const BASELINE_MARKERS: &[&str] = &[
    "MatchedGradient",
    "SurrogateLifReference",
    "BpttBaseline",
    "EpropReference",
    "C2ReplayBaseline",
    "GradientCreditReference",
    "train_bptt",
];

/// Proof marker that the module tunes its baseline on a validation split and
/// unlocks test evaluation with a `TuningCertificate`.
const TUNING_MARKERS: &[&str] = &["TuningCertificate"];

/// Legacy modules referencing a backprop baseline that have not yet been
/// migrated onto `SealedEvaluationSplit` + `ValidationTuner`.
///
/// This list may only shrink. Remove an entry as soon as it gains a
/// `TuningCertificate`.
const KNOWN_UNTUNED: &[&str] = &[
    "experiments/continual_learning.rs",
    "experiments/credit_depth_scaling.rs",
    "experiments/deep_snn_scaling.rs",
    "experiments/live_transfer_rescue.rs",
    "experiments/shd_depth_scaling.rs",
    "experiments/shortcut_accessibility_contrast.rs",
    "experiments/temporal_eligibility_diagnostic.rs",
    "experiments/track_b_rescue.rs",
    "experiments/transfer_falsifier.rs",
    "src/runner_dfa_match.rs",
    "src/runner_eventprop_match.rs",
    "src/runner_rl_match.rs",
];

fn manifest_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// Files that run experiments or runners in `binn-lab`.
fn scanned_sources() -> Vec<(String, String)> {
    let root = manifest_dir();
    let mut out = Vec::new();
    for (dir, prefix) in [
        (root.join("experiments"), "experiments"),
        (root.join("src"), "src"),
    ] {
        let entries =
            fs::read_dir(&dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            if prefix == "src" && !name.starts_with("runner") {
                continue;
            }
            let text = fs::read_to_string(&path).expect("read source");
            out.push((format!("{prefix}/{name}"), text));
        }
    }
    out.sort();
    assert!(
        out.len() > 20,
        "found only {} sources; the scan root is wrong and this test would pass \
         by looking at nothing",
        out.len()
    );
    out
}

/// Strip line and block comments so prose mentioning `TuningCertificate` or
/// baseline types cannot fool the coverage ratchet.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut in_string = false;
    let mut block_depth = 0usize;
    while let Some(c) = chars.next() {
        if block_depth > 0 {
            if c == '*' && chars.peek() == Some(&'/') {
                chars.next();
                block_depth -= 1;
            } else if c == '/' && chars.peek() == Some(&'*') {
                chars.next();
                block_depth += 1;
            }
            continue;
        }
        if in_string {
            out.push(c);
            if c == '\\' {
                if let Some(escaped) = chars.next() {
                    out.push(escaped);
                }
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_string = true;
                out.push(c);
            }
            '/' if chars.peek() == Some(&'/') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                block_depth += 1;
            }
            _ => out.push(c),
        }
    }
    out
}

/// True if `code` contains `ident` as a standalone Rust identifier token.
fn contains_ident(code: &str, ident: &str) -> bool {
    let bytes = code.as_bytes();
    let needle = ident.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = code[start..].find(ident) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = abs == 0 || !is_ident_char(bytes[abs - 1]);
        let after_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn uses_backprop_baseline(text: &str) -> bool {
    let code = strip_comments(text);
    BASELINE_MARKERS
        .iter()
        .any(|marker| contains_ident(&code, marker))
}

fn has_tuning_certificate(text: &str) -> bool {
    let code = strip_comments(text);
    TUNING_MARKERS
        .iter()
        .any(|marker| contains_ident(&code, marker))
}

fn is_untuned_violation(text: &str) -> bool {
    uses_backprop_baseline(text) && !has_tuning_certificate(text)
}

#[test]
fn every_module_running_a_backprop_baseline_tunes_it_or_is_listed() {
    let mut unlisted: Vec<String> = Vec::new();
    let mut tuned_count = 0usize;
    for (name, text) in scanned_sources() {
        if !uses_backprop_baseline(&text) {
            continue;
        }
        if has_tuning_certificate(&text) {
            tuned_count += 1;
            continue;
        }
        if !KNOWN_UNTUNED.contains(&name.as_str()) {
            unlisted.push(name);
        }
    }
    assert!(
        tuned_count >= 5,
        "expected at least 5 migrated modules using TuningCertificate, found {tuned_count}"
    );
    assert!(
        unlisted.is_empty(),
        "these modules invoke a backprop baseline without a TuningCertificate and \
         are not in KNOWN_UNTUNED: {unlisted:#?}\n\n\
         Use SealedEvaluationSplit + ValidationTuner::select to obtain a \
         TuningCertificate before evaluating on the test split."
    );
}

#[test]
fn the_known_untuned_list_only_shrinks() {
    let sources = scanned_sources();
    let mut fixed: Vec<&str> = Vec::new();
    let mut missing: Vec<&str> = Vec::new();
    for name in KNOWN_UNTUNED {
        match sources.iter().find(|(file, _)| file == name) {
            None => missing.push(name),
            Some((_, text)) => {
                if has_tuning_certificate(text) || !uses_backprop_baseline(text) {
                    fixed.push(name);
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "KNOWN_UNTUNED names files that no longer exist: {missing:#?}. Remove them."
    );
    assert!(
        fixed.is_empty(),
        "these modules now use TuningCertificate (or no longer invoke a raw baseline) \
         and must be removed from KNOWN_UNTUNED: {fixed:#?}"
    );
}

#[test]
fn rejects_synthetic_untuned_baseline_invocation() {
    let untuned_matched_gradient = r#"
        use binn_learn::MatchedGradient;
        fn run(train: &[GradientExample], test: &[GradientExample]) -> f32 {
            let mut g = MatchedGradient::new_feedforward(64, 0.01, 5.0, 1);
            g.train_and_evaluate(10, train, test).accuracy
        }
    "#;
    assert!(
        is_untuned_violation(untuned_matched_gradient),
        "must reject raw untuned MatchedGradient invocation"
    );

    // A comment mentioning TuningCertificate must NOT bypass the check.
    let comment_spoofed_bptt = r#"
        // TODO: use TuningCertificate later
        fn run(model: &mut SharedTemporalNet, train: &[DenseTemporalExample]) {
            train_bptt(model, train, 20);
        }
    "#;
    assert!(
        is_untuned_violation(comment_spoofed_bptt),
        "must reject untuned train_bptt even when a comment mentions TuningCertificate"
    );

    // A genuinely tuned invocation using TuningCertificate must pass.
    let properly_tuned = r#"
        use binn_lab::{SealedEvaluationSplit, TuningCertificate, ValidationTuner};
        fn run(split: SealedEvaluationSplit<GradientExample>) -> f32 {
            let tuner = ValidationTuner::new(42);
            let (lr, cert): (f32, TuningCertificate) = tuner.select(
                &split,
                &[0.01, 0.05],
                |lr| format!("lr={lr}"),
                |tr, va, &lr, seed| {
                    let mut g = MatchedGradient::new_feedforward(64, lr, 5.0, seed);
                    g.train_and_evaluate(10, tr, va).accuracy
                },
            );
            let tr = split.train().to_vec();
            split.evaluate_once(&cert, |test| {
                let mut g = MatchedGradient::new_feedforward(64, lr, 5.0, 1);
                g.train_and_evaluate(10, &tr, test).accuracy
            })
        }
    "#;
    assert!(
        !is_untuned_violation(properly_tuned),
        "properly tuned baseline with TuningCertificate must pass"
    );
}
