//! Build-time guard against hardcoded verdicts in report templates.
//!
//! # The bug this prevents
//!
//! `deep_snn_scaling.rs` emitted:
//!
//! ```text
//! | 2-Hidden-Layer Deep Learned FB | {hidden} → {hidden} | {m_l2:.4} | {se_l2:.4} | {} | PASS |
//! ```
//!
//! The "Clears Floor" cell was computed; the "Verdict" cell was the literal
//! `PASS`. The shipped report therefore contained rows reading `FAIL | PASS`.
//! The same defect was present in `ei_inhibition_sweep.rs` (every sweep row),
//! `multi_channel_neuromod.rs` (both rows) and `live_transfer_rescue.rs`.
//!
//! This test scans every experiment source for markdown table cells that are a
//! verdict *literal* rather than a formatted value, and fails the build.
//!
//! # Escape hatch
//!
//! A row that is legitimately constant (e.g. a reference arm always labelled
//! `CEILING`) may opt out with a comment on the same or preceding line:
//!
//! ```text
//! // verdict-literal-ok: reference arm, not a hypothesis under test
//! ```

use std::fs;
use std::path::{Path, PathBuf};

/// Cell contents that must never be hardcoded.
const VERDICT_LITERALS: &[&str] = &[
    "PASS",
    "FAIL",
    "DEGENERATE",
    "UNDERPOWERED",
    "INVALID_HARNESS",
    "PASS (matched)",
    "PASS (matched schedule)",
];

const OPT_OUT: &str = "verdict-literal-ok";
const STAT_GATE_OPT_OUT: &str = "stat-gate-ok";

fn experiments_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("experiments")
}

fn runner_sources() -> Vec<PathBuf> {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(&src_dir) else {
        panic!("cannot read src dir: {}", src_dir.display());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("runner") && name.ends_with(".rs") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Strip the inline `#[cfg(test)]` tail of a Rust source file so static guards
/// only inspect production runner/experiment code.
fn non_test_lines(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim() == "#[cfg(test)]" {
            break;
        }
        out.push((idx + 1, line));
    }
    out
}

/// Returns true if a non-comment line uses a `+ 1e-6` or `- 1e-6` offset
/// characteristic of unguarded point-estimate verdict comparisons (e.g.
/// `mean_a < mean_b - 1e-6` or `mean_a + 1e-6 >= target`).
fn is_unguarded_1e6_verdict_line(line: &str) -> bool {
    let code = line.split("//").next().unwrap_or("").trim();
    if code.is_empty() || !code.contains("1e-6") {
        return false;
    }
    code.contains("+ 1e-6")
        || code.contains("- 1e-6")
        || code.contains("+1e-6")
        || code.contains("-1e-6")
}

/// Returns true if a non-comment line multiplies by `Z_95` or `1.96` (normal
/// approximation on small seed slices instead of `stat_gate::t_crit_95(n - 1)`).
fn is_bare_z95_seed_ci_line(line: &str) -> bool {
    let code = line.split("//").next().unwrap_or("").trim();
    if code.is_empty() {
        return false;
    }
    code.contains("Z_95 *")
        || code.contains("* Z_95")
        || code.contains("Z_95*")
        || code.contains("*Z_95")
        || code.contains("1.96 *")
        || code.contains("* 1.96")
        || code.contains("1.96*")
        || code.contains("*1.96")
}

/// Strip markdown emphasis and whitespace from a table cell.
fn normalise_cell(cell: &str) -> String {
    cell.trim()
        .trim_matches('*')
        .trim()
        .trim_end_matches("\\n")
        .trim_end_matches('\\')
        .trim()
        .to_string()
}

/// A line is a candidate table row if it has at least three pipes, which is the
/// minimum for a two-column markdown row.
fn is_table_row(line: &str) -> bool {
    line.matches('|').count() >= 3
}

/// Cells that came from a format placeholder are fine; only bare literals fail.
fn contains_placeholder(cell: &str) -> bool {
    cell.contains('{') && cell.contains('}')
}

fn collect_sources(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        panic!("cannot read experiments dir: {}", dir.display());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    out.sort();
    out
}

#[test]
fn no_hardcoded_verdicts_in_report_templates() {
    let dir = experiments_dir();
    let sources = collect_sources(&dir);
    assert!(
        !sources.is_empty(),
        "found no experiment sources under {}",
        dir.display()
    );

    let mut violations: Vec<String> = Vec::new();

    for path in &sources {
        let text = fs::read_to_string(path).expect("read experiment source");
        let lines: Vec<&str> = text.lines().collect();

        for (idx, line) in lines.iter().enumerate() {
            if !is_table_row(line) {
                continue;
            }
            // Opt-out on this line or the one above it.
            let prev_opt_out = idx > 0 && lines[idx - 1].contains(OPT_OUT);
            if line.contains(OPT_OUT) || prev_opt_out {
                continue;
            }
            // Separator rows like |---|---:| are not verdicts.
            let is_separator = line
                .chars()
                .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\\' | 'n' | '"'));
            if is_separator {
                continue;
            }

            for cell in line.split('|') {
                if contains_placeholder(cell) {
                    continue;
                }
                let normalised = normalise_cell(cell);
                if normalised.is_empty() {
                    continue;
                }
                if VERDICT_LITERALS
                    .iter()
                    .any(|lit| normalised.eq_ignore_ascii_case(lit))
                {
                    violations.push(format!(
                        "{}:{}: hardcoded verdict cell `{}` in\n    {}",
                        path.file_name().unwrap().to_string_lossy(),
                        idx + 1,
                        normalised,
                        line.trim()
                    ));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "hardcoded verdict literals found in report templates.\n\
         A verdict cell must come from `binn_lab::guards::Verdict::evaluate(..).label()`, \
         so it can never contradict the number printed beside it.\n\
         If a row is legitimately constant, add `// {OPT_OUT}: <reason>` above it.\n\n{}",
        violations.join("\n")
    );
}

/// The guard is only useful if it actually fires. This proves the detector
/// catches the exact shape of the shipped bug.
#[test]
fn guard_detects_the_original_deep_snn_defect() {
    let offending =
        "        | 2-Hidden-Layer Deep Learned FB | {hidden} | {m_l2:.4} | {se_l2:.4} | {} | PASS |\\n\\";
    assert!(is_table_row(offending));
    let flagged = offending
        .split('|')
        .filter(|c| !contains_placeholder(c))
        .map(normalise_cell)
        .any(|c| VERDICT_LITERALS.iter().any(|l| c.eq_ignore_ascii_case(l)));
    assert!(flagged, "detector failed to catch the known-bad row");
}

/// Placeholder-driven verdict cells must not be flagged.
#[test]
fn guard_allows_computed_verdicts() {
    let good = "        | 2-Hidden-Layer Deep Learned FB | {m_l2:.4} | {se_l2:.4} | {v_l2} |\\n\\";
    let flagged = good
        .split('|')
        .filter(|c| !contains_placeholder(c))
        .map(normalise_cell)
        .any(|c| VERDICT_LITERALS.iter().any(|l| c.eq_ignore_ascii_case(l)));
    assert!(!flagged, "detector false-positived on a computed verdict");
}

#[test]
fn no_unguarded_1e6_verdict_comparisons() {
    let mut sources = collect_sources(&experiments_dir());
    sources.extend(runner_sources());
    assert!(!sources.is_empty(), "found no runner or experiment sources");

    let mut violations: Vec<String> = Vec::new();
    for path in &sources {
        let text = fs::read_to_string(path).expect("read source");
        let lines = non_test_lines(&text);
        for (i, &(line_no, line)) in lines.iter().enumerate() {
            if !is_unguarded_1e6_verdict_line(line) {
                continue;
            }
            let prev_opt_out = i > 0 && lines[i - 1].1.contains(STAT_GATE_OPT_OUT);
            if line.contains(STAT_GATE_OPT_OUT) || prev_opt_out {
                continue;
            }
            violations.push(format!(
                "{}:{}: unguarded 1e-6 verdict comparison:\n    {}",
                path.file_name().unwrap().to_string_lossy(),
                line_no,
                line.trim()
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "unguarded `1e-6` verdict comparisons found in runner/experiment code.\n\
         Use `binn_lab::stat_gate::StatGate` or `binn_lab::guards::Verdict::evaluate_paired` \
         with a preregistered `LossGateSpec` instead of bare `± 1e-6` point-estimate checks.\n\
         If a line is legitimately exempt, add `// {STAT_GATE_OPT_OUT}: <reason>` above it.\n\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_bare_z95_on_seed_slices() {
    let mut sources = collect_sources(&experiments_dir());
    sources.extend(runner_sources());
    assert!(!sources.is_empty(), "found no runner or experiment sources");

    let mut violations: Vec<String> = Vec::new();
    for path in &sources {
        let text = fs::read_to_string(path).expect("read source");
        let lines = non_test_lines(&text);
        for (i, &(line_no, line)) in lines.iter().enumerate() {
            if !is_bare_z95_seed_ci_line(line) {
                continue;
            }
            let prev_opt_out = i > 0 && lines[i - 1].1.contains(STAT_GATE_OPT_OUT);
            if line.contains(STAT_GATE_OPT_OUT) || prev_opt_out {
                continue;
            }
            violations.push(format!(
                "{}:{}: bare Z_95 / 1.96 multiplier on seed-level statistic:\n    {}",
                path.file_name().unwrap().to_string_lossy(),
                line_no,
                line.trim()
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "bare `Z_95` / `1.96` confidence interval multipliers found in runner/experiment code.\n\
         Use `binn_lab::stat_gate::t_crit_95(n - 1)` or `binn_lab::guards::seed_interval_95` \
         for small-sample seed intervals.\n\
         If a line is legitimately exempt, add `// {STAT_GATE_OPT_OUT}: <reason>` above it.\n\n{}",
        violations.join("\n")
    );
}

#[test]
fn guard_detects_unguarded_1e6_verdict_comparison() {
    assert!(is_unguarded_1e6_verdict_line(
        "let direction_ok = mean_forgetting_local < mean_forgetting_baseline - 1e-6;"
    ));
    assert!(is_unguarded_1e6_verdict_line(
        "let pass = mean_local + 1e-6 >= mean_target;"
    ));
    assert!(is_unguarded_1e6_verdict_line("if acc >= floor - 1e-6 {"));
}

#[test]
fn guard_allows_numeric_1e6_tolerances() {
    assert!(!is_unguarded_1e6_verdict_line(
        "if (boost - 1.0).abs() < 1e-6 {"
    ));
    assert!(!is_unguarded_1e6_verdict_line(
        "let wpa = Metrics::work_per_accuracy(work, WorkCosts::unit(), accuracy.max(1e-6) as f64);"
    ));
    assert!(!is_unguarded_1e6_verdict_line(
        "// was a bare `me + 1e-6 < md` inversion test"
    ));
}

#[test]
fn guard_detects_bare_z95_on_seed_slices() {
    assert!(is_bare_z95_seed_ci_line("let lo = mean - Z_95 * se;"));
    assert!(is_bare_z95_seed_ci_line("let hi = mean + 1.96 * std_err;"));
    assert!(is_bare_z95_seed_ci_line("let margin = se * Z_95;"));
}

#[test]
fn guard_allows_student_t_and_wilson_z95() {
    assert!(!is_bare_z95_seed_ci_line(
        "let lo = mean - t_crit_95(n - 1) * se;"
    ));
    assert!(!is_bare_z95_seed_ci_line(
        "let (lo, hi) = wilson_interval(hits, n_test, Z_95);"
    ));
    assert!(!is_bare_z95_seed_ci_line(
        "\"Power analysis: formula n=⌈(1.96+0.8416)²σ²/δ²⌉\""
    ));
}
