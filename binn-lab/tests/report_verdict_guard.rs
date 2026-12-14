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
//! This test scans:
//! - `binn-lab/experiments/*.rs`
//! - `binn-lab/src/runner*.rs` and `binn-lab/src/shd_sweep_runner.rs`
//! - `scripts/aws/*.py`
//!
//! for:
//! 1. Markdown table cells whose non-placeholder content is a verdict literal
//!    (stripping `{...}` placeholders first so `| {score} PASS |` cannot bypass
//!    the guard).
//! 2. Non-table verdict lines (e.g. `Verdict: PASS`, `**Verdict:** **FAIL**`)
//!    whose non-placeholder right-hand side is a hardcoded verdict literal.
//!
//! # Escape hatch
//!
//! A line that is legitimately constant (e.g. a reference arm always labelled
//! `CEILING`) may opt out with a comment on the same or preceding line:
//!
//! ```text
//! // verdict-literal-ok: reference arm, not a hypothesis under test
//! ```

use std::fs;
use std::path::{Path, PathBuf};

/// Verdict strings that must never be hardcoded in report templates.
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

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("binn-lab sits directly under workspace root")
        .to_path_buf()
}

fn experiments_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("experiments")
}

fn lab_src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn aws_scripts_dir() -> PathBuf {
    workspace_root().join("scripts").join("aws")
}

/// Remove `{...}` format placeholders (handling nested braces, e.g. Python
/// f-strings or Rust format specs) while keeping surrounding literal text.
/// Escaped literal braces `{{` / `}}` are treated as literal characters.
fn strip_placeholders(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    let mut depth = 0usize;
    while let Some(c) = chars.next() {
        if depth == 0 {
            if c == '{' {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    out.push('{');
                } else {
                    depth = 1;
                }
            } else if c == '}' && chars.peek() == Some(&'}') {
                chars.next();
                out.push('}');
            } else {
                out.push(c);
            }
        } else if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
        }
    }
    out
}

/// Strip markdown emphasis, quotes, trailing escape tokens, and whitespace.
fn normalise_cell(cell: &str) -> String {
    let mut s = cell.trim().to_string();
    loop {
        let prev = s.clone();
        s = s
            .trim()
            .trim_matches('*')
            .trim_matches('`')
            .trim_matches('"')
            .trim_matches('\'')
            .trim_end_matches("\\n")
            .trim_end_matches('\\')
            .trim_end_matches(',')
            .trim_end_matches(';')
            .trim_end_matches(')')
            .trim()
            .to_string();
        if s == prev {
            break;
        }
    }
    s
}

/// A line is a candidate table row if it has at least three pipes, which is the
/// minimum for a two-column markdown row.
fn is_table_row(line: &str) -> bool {
    line.matches('|').count() >= 3
}

/// Returns true if a line is a pure comment or doc-comment line in Rust or Python.
fn is_comment_line(line: &str, is_python: bool) -> bool {
    let t = line.trim_start();
    if is_python {
        t.starts_with('#')
    } else {
        t.starts_with("//")
    }
}

/// Returns true if `normalised` matches any hardcoded verdict literal.
fn is_verdict_literal(normalised: &str) -> bool {
    if normalised.is_empty() {
        return false;
    }
    VERDICT_LITERALS
        .iter()
        .any(|lit| normalised.eq_ignore_ascii_case(lit))
}

/// Check a markdown table row for any cell whose non-placeholder text is a
/// hardcoded verdict literal.
fn find_table_cell_verdict(line: &str) -> Option<String> {
    if !is_table_row(line) {
        return None;
    }
    // Separator rows like |---|---:| are not verdicts.
    let is_separator = line
        .chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\\' | 'n' | '"'));
    if is_separator {
        return None;
    }
    for cell in line.split('|') {
        let stripped = strip_placeholders(cell);
        let normalised = normalise_cell(&stripped);
        if is_verdict_literal(&normalised) {
            return Some(normalised);
        }
    }
    None
}

/// Check a non-table line for hardcoded verdict declarations such as:
/// - `Verdict: PASS`
/// - `**Verdict:** **FAIL**`
/// - `- verdict: **PASS**`
/// - `**Verdict**: DEGENERATE`
///
/// Computed lines such as `**Verdict:** **{verdict}**` or `Verdict: {}` strip
/// to empty after removing `{...}` placeholders and are allowed.
fn find_non_table_verdict(line: &str) -> Option<String> {
    let trimmed = line.trim();
    // Skip test assertions that verify rendered markdown output.
    if trimmed.starts_with("assert")
        || trimmed.contains("assert!")
        || trimmed.contains("assert_eq!")
        || trimmed.contains("assert_ne!")
        || trimmed.contains(".contains(")
    {
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    let idx = lower.find("verdict")?;
    let after_word = &trimmed[idx + "verdict".len()..];
    // Allow optional markdown bold/code markers between `verdict` and `:`.
    let after_emphasis = after_word.trim_start_matches(['*', '`', ' ']);
    let rhs = after_emphasis.strip_prefix(':')?;

    let stripped = strip_placeholders(rhs);
    let normalised = normalise_cell(&stripped);
    if is_verdict_literal(&normalised) {
        return Some(normalised);
    }
    None
}

fn collect_all_monitored_sources() -> Vec<(PathBuf, bool)> {
    let mut out: Vec<(PathBuf, bool)> = Vec::new();

    // 1. binn-lab/experiments/*.rs
    let exp_dir = experiments_dir();
    let exp_entries = fs::read_dir(&exp_dir)
        .unwrap_or_else(|e| panic!("cannot read experiments dir {}: {e}", exp_dir.display()));
    for entry in exp_entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push((path, false));
        }
    }

    // 2. binn-lab/src/runner*.rs and binn-lab/src/shd_sweep_runner.rs
    let src_dir = lab_src_dir();
    let src_entries = fs::read_dir(&src_dir)
        .unwrap_or_else(|e| panic!("cannot read src dir {}: {e}", src_dir.display()));
    for entry in src_entries.flatten() {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if (name.starts_with("runner") || name == "shd_sweep_runner.rs") && name.ends_with(".rs") {
            out.push((path, false));
        }
    }

    // 3. scripts/aws/*.py
    let aws_dir = aws_scripts_dir();
    if aws_dir.is_dir() {
        let aws_entries = fs::read_dir(&aws_dir)
            .unwrap_or_else(|e| panic!("cannot read aws scripts dir {}: {e}", aws_dir.display()));
        for entry in aws_entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("py") {
                out.push((path, true));
            }
        }
    }

    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn scan_source(path: &Path, is_python: bool, text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let display = path
        .strip_prefix(workspace_root())
        .unwrap_or(path)
        .display()
        .to_string();

    for (idx, line) in lines.iter().enumerate() {
        if is_comment_line(line, is_python) {
            continue;
        }
        // Opt-out on this line or the one above it.
        let prev_opt_out = idx > 0 && lines[idx - 1].contains(OPT_OUT);
        if line.contains(OPT_OUT) || prev_opt_out {
            continue;
        }

        if let Some(lit) = find_table_cell_verdict(line) {
            violations.push(format!(
                "{display}:{}: hardcoded verdict cell `{lit}` in\n    {}",
                idx + 1,
                line.trim()
            ));
        } else if let Some(lit) = find_non_table_verdict(line) {
            violations.push(format!(
                "{display}:{}: hardcoded non-table verdict `{lit}` in\n    {}",
                idx + 1,
                line.trim()
            ));
        }
    }
    violations
}

#[test]
fn no_hardcoded_verdicts_in_report_templates() {
    let sources = collect_all_monitored_sources();
    assert!(
        sources
            .iter()
            .any(|(p, _)| p.starts_with(experiments_dir())),
        "found no experiment sources under {}",
        experiments_dir().display()
    );
    assert!(
        sources.iter().any(|(p, _)| p.starts_with(lab_src_dir())),
        "found no runner sources under {}",
        lab_src_dir().display()
    );
    assert!(
        sources
            .iter()
            .any(|(p, _)| p.starts_with(aws_scripts_dir())),
        "found no Python AWS scripts under {}",
        aws_scripts_dir().display()
    );

    let mut violations: Vec<String> = Vec::new();
    for (path, is_python) in &sources {
        let text = fs::read_to_string(path).expect("read monitored source");
        violations.extend(scan_source(path, *is_python, &text));
    }

    assert!(
        violations.is_empty(),
        "hardcoded verdict literals found in report templates.\n\
         A verdict must come from `binn_lab::guards::Verdict::evaluate(..).label()` \
         (or a typed `ReportBuilder` verdict method), so it can never contradict the \
         number printed beside it.\n\
         If a line is legitimately constant, add `// {OPT_OUT}: <reason>` (or `# {OPT_OUT}: <reason>` in Python) above it.\n\n{}",
        violations.join("\n")
    );
}

/// The guard is only useful if it actually fires. This proves the detector
/// catches the exact shape of the shipped bug.
#[test]
fn guard_detects_the_original_deep_snn_defect() {
    let offending =
        "        | 2-Hidden-Layer Deep Learned FB | {hidden} | {m_l2:.4} | {se_l2:.4} | {} | PASS |\\n\\";
    assert_eq!(
        find_table_cell_verdict(offending).as_deref(),
        Some("PASS"),
        "detector failed to catch the known-bad row"
    );
}

/// Placeholder-driven verdict cells must not be flagged.
#[test]
fn guard_allows_computed_verdicts() {
    let good = "        | 2-Hidden-Layer Deep Learned FB | {m_l2:.4} | {se_l2:.4} | {v_l2} |\\n\\";
    assert_eq!(
        find_table_cell_verdict(good),
        None,
        "detector false-positived on a computed verdict"
    );
}

/// A table cell mixing a placeholder and a hardcoded verdict literal MUST be caught.
#[test]
fn guard_detects_placeholder_mixed_with_hardcoded_verdict() {
    let tricky = "        | Arm A | {m_l2:.4} | {tag} PASS |\\n\\";
    assert_eq!(
        find_table_cell_verdict(tricky).as_deref(),
        Some("PASS"),
        "detector bypassed when placeholder shared a cell with a verdict literal"
    );
}

/// Non-table hardcoded verdict lines must be caught.
#[test]
fn guard_detects_non_table_hardcoded_verdicts() {
    assert_eq!(
        find_non_table_verdict(r#"    "**Verdict:** **PASS**\n""#).as_deref(),
        Some("PASS")
    );
    assert_eq!(
        find_non_table_verdict(r#"    "- verdict: **FAIL**\n""#).as_deref(),
        Some("FAIL")
    );
    assert_eq!(
        find_non_table_verdict(r#"    print(f"Verdict: {score:.3f} PASS")"#).as_deref(),
        Some("PASS")
    );
    assert_eq!(
        find_non_table_verdict(r#"    "**Verdict:** **{verdict}**\n""#),
        None
    );
    assert_eq!(
        find_non_table_verdict(r#"    print(f"verdict: {'PASS' if ok else 'FAIL'}")"#),
        None
    );
}

/// Python f-string computed table cells are allowed, while hardcoded Python table cells are caught.
#[test]
fn guard_handles_python_fstrings() {
    let py_bad = r#"    lines.append(f"| {cell} | {acc:.4f} | PASS |")"#;
    assert_eq!(find_table_cell_verdict(py_bad).as_deref(), Some("PASS"));

    let py_good = r#"    lines.append(f"| {cell} | {acc:.4f} | {'PASS' if ok else 'FAIL'} |")"#;
    assert_eq!(find_table_cell_verdict(py_good), None);
}
