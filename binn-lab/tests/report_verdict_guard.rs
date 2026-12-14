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
//!
//! * `binn-lab/experiments/*.rs`
//! * `binn-lab/src/runner*.rs`
//! * `scripts/aws/*.py`
//!
//! It flags hardcoded verdict literals in:
//!
//! 1. Markdown table cells (including cells where a verdict literal is
//!    concatenated next to a `{...}` format placeholder such as `| {x:.4} PASS |`).
//! 2. Non-table markdown/report lines such as `- **verdict: PASS**` or
//!    `Verdict: FAIL`.
//!
//! # Escape hatch
//!
//! A row that is legitimately constant (e.g. a reference arm always labelled
//! `CEILING`) may opt out ONLY if BOTH:
//!
//! 1. The line (or the line immediately above it) carries an explicit reason:
//!    `// verdict-literal-ok: <non-empty reason>` (or `# verdict-literal-ok: <reason>` in Python).
//! 2. The relative file path is explicitly listed in [`ALLOWED_VERDICT_LITERALS`].

use std::fs;
use std::path::{Path, PathBuf};

/// Cell or non-table verdict values that must never be hardcoded.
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

/// Explicit allowlist of files permitted to use `verdict-literal-ok: <reason>`.
///
/// A file cannot exempt itself solely by writing a comment; it must also be
/// listed here so every exception is centrally audited.
const ALLOWED_VERDICT_LITERALS: &[&str] = &[];

fn manifest_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn repo_root() -> PathBuf {
    manifest_dir()
        .parent()
        .expect("binn-lab should live inside workspace root")
        .to_path_buf()
}

/// Strip `{...}` format placeholders from a string so that literals concatenated
/// next to placeholders (e.g. `{score:.4} PASS`) are still exposed.
fn strip_placeholders(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
            }
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Strip markdown emphasis, punctuation wrappers, and whitespace from a table cell.
fn normalise_cell(cell: &str) -> String {
    cell.trim()
        .trim_end_matches("\\n")
        .trim_end_matches('\\')
        .trim()
        .trim_matches(|c| matches!(c, '*' | '`' | '"' | '\'' | ',' | ';'))
        .trim()
        .to_string()
}

/// A line is a candidate table row if it has at least three pipes, which is the
/// minimum for a two-column markdown row.
fn is_table_row(line: &str) -> bool {
    line.matches('|').count() >= 3
}

fn is_comment_line(line: &str, is_python: bool) -> bool {
    let trimmed = line.trim_start();
    if is_python {
        trimmed.starts_with('#')
    } else {
        trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*')
    }
}

/// Extract the reason string from a `verdict-literal-ok: <reason>` opt-out.
///
/// Returns:
/// - `None` if the line does not mention `verdict-literal-ok`.
/// - `Some(Ok(reason))` if a non-empty reason is present after `:`.
/// - `Some(Err(msg))` if `verdict-literal-ok` is present without a valid reason.
fn parse_opt_out(line: &str) -> Option<Result<&str, &'static str>> {
    let idx = line.find(OPT_OUT)?;
    let after = &line[idx + OPT_OUT.len()..];
    let Some(rest) = after.strip_prefix(':') else {
        return Some(Err(
            "opt-out must include `: <reason>` (e.g. `verdict-literal-ok: reference arm`)",
        ));
    };
    let reason = rest.trim();
    if reason.is_empty() {
        return Some(Err("opt-out reason after `verdict-literal-ok:` is empty"));
    }
    Some(Ok(reason))
}

fn matches_verdict_literal(s: &str) -> bool {
    VERDICT_LITERALS
        .iter()
        .any(|lit| s.eq_ignore_ascii_case(lit))
}

/// Check a single table cell for a hardcoded verdict literal, even when
/// concatenated next to a `{...}` format placeholder.
fn check_table_cell(cell: &str) -> Option<String> {
    let without_placeholders = strip_placeholders(cell);
    let normalised = normalise_cell(&without_placeholders);
    if normalised.is_empty() {
        return None;
    }
    if matches_verdict_literal(&normalised) {
        return Some(normalised);
    }
    None
}

/// Check a non-table line for hardcoded verdict templates such as
/// `- **verdict: PASS**`, `**Verdict:** FAIL`, or `Verdict: DEGENERATE`.
fn check_non_table_line(line: &str) -> Option<String> {
    let without_placeholders = strip_placeholders(line);
    let lower = without_placeholders.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("verdict") {
        let pos = search_from + rel;
        search_from = pos + "verdict".len();

        // Ensure "verdict" is a word boundary on the left.
        if pos > 0 {
            let prev = without_placeholders.as_bytes()[pos - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                continue;
            }
        }

        let after_word = &without_placeholders[pos + "verdict".len()..];
        // Skip optional closing emphasis/backticks and whitespace before `:`.
        let trimmed = after_word.trim_start_matches(|c: char| {
            c.is_ascii_whitespace() || matches!(c, '*' | '`' | '_' | '"' | '\'')
        });
        // Reject Rust path separator `Verdict::Pass` — only match single `:` or `=`.
        let after_sep = if let Some(rest) = trimmed.strip_prefix(':') {
            if rest.starts_with(':') {
                continue;
            }
            rest
        } else if let Some(rest) = trimmed.strip_prefix('=') {
            if rest.starts_with('=') {
                continue;
            }
            rest
        } else {
            continue;
        };

        // Skip whitespace and markdown emphasis/quotes after separator.
        let value_region = after_sep.trim_start_matches(|c: char| {
            c.is_ascii_whitespace() || matches!(c, '*' | '`' | '_' | '"' | '\'')
        });

        for &lit in VERDICT_LITERALS {
            if value_region.len() >= lit.len()
                && value_region[..lit.len()].eq_ignore_ascii_case(lit)
            {
                let next_char = value_region[lit.len()..].chars().next();
                let boundary_ok = match next_char {
                    None => true,
                    Some(c) => !c.is_ascii_alphanumeric() && c != '_',
                };
                if boundary_ok {
                    return Some(lit.to_string());
                }
            }
        }
    }
    None
}

/// Scan one source file and return human-readable violation strings.
fn scan_source(rel_path: &str, text: &str) -> Vec<String> {
    let is_python = rel_path.ends_with(".py");
    let lines: Vec<&str> = text.lines().collect();
    let mut violations = Vec::new();

    // Track `#[cfg(test)]` blocks in Rust files so unit-test fixtures are not
    // misclassified as production report templates.
    let mut in_cfg_test_pending = false;
    let mut cfg_test_brace_depth: usize = 0;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();

        if !is_python {
            if cfg_test_brace_depth > 0 {
                for ch in line.chars() {
                    if ch == '{' {
                        cfg_test_brace_depth += 1;
                    } else if ch == '}' {
                        cfg_test_brace_depth = cfg_test_brace_depth.saturating_sub(1);
                    }
                }
                continue;
            }
            if in_cfg_test_pending {
                if line.contains('{') {
                    for ch in line.chars() {
                        if ch == '{' {
                            cfg_test_brace_depth += 1;
                        } else if ch == '}' {
                            cfg_test_brace_depth = cfg_test_brace_depth.saturating_sub(1);
                        }
                    }
                    in_cfg_test_pending = false;
                } else if trimmed.ends_with(';') {
                    in_cfg_test_pending = false;
                }
                continue;
            }
            if trimmed == "#[cfg(test)]" {
                in_cfg_test_pending = true;
                continue;
            }
        }

        // Validate every `verdict-literal-ok` comment regardless of whether
        // the line is a comment or code.
        if let Some(opt) = parse_opt_out(line) {
            match opt {
                Err(reason_err) => {
                    violations.push(format!(
                        "{rel_path}:{}: invalid `{OPT_OUT}` suppression: {reason_err}\n    {}",
                        idx + 1,
                        trimmed
                    ));
                }
                Ok(_) if !ALLOWED_VERDICT_LITERALS.contains(&rel_path) => {
                    violations.push(format!(
                        "{rel_path}:{}: `{OPT_OUT}` used in file not listed in ALLOWED_VERDICT_LITERALS\n    {}",
                        idx + 1,
                        trimmed
                    ));
                }
                Ok(_) => {}
            }
        }

        if is_comment_line(line, is_python) {
            continue;
        }

        // Valid opt-out on this line or the immediately preceding line.
        let valid_opt_out = |l: &str| {
            ALLOWED_VERDICT_LITERALS.contains(&rel_path) && matches!(parse_opt_out(l), Some(Ok(_)))
        };
        if valid_opt_out(line) || (idx > 0 && valid_opt_out(lines[idx - 1])) {
            continue;
        }

        if is_table_row(line) {
            // Separator rows like |---|---:| are not verdicts.
            let is_separator = line
                .chars()
                .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\\' | 'n' | '"'));
            if is_separator {
                continue;
            }

            for cell in line.split('|') {
                if let Some(found) = check_table_cell(cell) {
                    violations.push(format!(
                        "{rel_path}:{}: hardcoded verdict cell `{found}` in\n    {trimmed}",
                        idx + 1
                    ));
                }
            }
        } else if let Some(found) = check_non_table_line(line) {
            violations.push(format!(
                "{rel_path}:{}: hardcoded non-table verdict `{found}` in\n    {trimmed}",
                idx + 1
            ));
        }
    }

    violations
}

fn collect_scanned_sources() -> Vec<(String, PathBuf)> {
    let manifest = manifest_dir();
    let root = repo_root();
    let mut out = Vec::new();

    // 1. binn-lab/experiments/*.rs
    let exp_dir = manifest.join("experiments");
    let mut exp_count = 0usize;
    for entry in fs::read_dir(&exp_dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", exp_dir.display()))
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let name = path.file_name().unwrap().to_string_lossy();
            out.push((format!("experiments/{name}"), path));
            exp_count += 1;
        }
    }
    assert!(
        exp_count > 0,
        "found no experiment sources under {}",
        exp_dir.display()
    );

    // 2. binn-lab/src/runner*.rs
    let src_dir = manifest.join("src");
    let mut runner_count = 0usize;
    for entry in fs::read_dir(&src_dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", src_dir.display()))
        .flatten()
    {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") && name.starts_with("runner") {
            out.push((format!("src/{name}"), path));
            runner_count += 1;
        }
    }
    assert!(
        runner_count > 0,
        "found no runner*.rs sources under {}",
        src_dir.display()
    );

    // 3. scripts/aws/*.py
    let aws_dir = root.join("scripts/aws");
    let mut aws_count = 0usize;
    for entry in fs::read_dir(&aws_dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", aws_dir.display()))
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("py") {
            let name = path.file_name().unwrap().to_string_lossy();
            out.push((format!("scripts/aws/{name}"), path));
            aws_count += 1;
        }
    }
    assert!(
        aws_count > 0,
        "found no Python scripts under {}",
        aws_dir.display()
    );

    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn no_hardcoded_verdicts_in_report_templates() {
    let sources = collect_scanned_sources();
    let mut violations: Vec<String> = Vec::new();

    for (rel_path, path) in &sources {
        let text = fs::read_to_string(path).expect("read source");
        violations.extend(scan_source(rel_path, &text));
    }

    assert!(
        violations.is_empty(),
        "hardcoded verdict literals or invalid suppressions found in report templates.\n\
         A verdict must come from `binn_lab::guards::Verdict::evaluate(..).label()`, \
         so it can never contradict the number printed beside it.\n\
         If a row is legitimately constant, add `// {OPT_OUT}: <reason>` AND add the \
         file to `ALLOWED_VERDICT_LITERALS`.\n\n{}",
        violations.join("\n")
    );
}

#[test]
fn allowed_verdict_literals_has_no_stale_entries() {
    let sources = collect_scanned_sources();
    for &allowed in ALLOWED_VERDICT_LITERALS {
        let Some((_, path)) = sources.iter().find(|(rel, _)| rel == allowed) else {
            panic!("ALLOWED_VERDICT_LITERALS entry `{allowed}` does not exist");
        };
        let text = fs::read_to_string(path).expect("read allowed source");
        assert!(
            text.contains(OPT_OUT),
            "ALLOWED_VERDICT_LITERALS entry `{allowed}` no longer uses `{OPT_OUT}`; remove it"
        );
    }
}

/// The guard is only useful if it actually fires. This proves the detector
/// catches the exact shape of the shipped bug.
#[test]
fn guard_detects_the_original_deep_snn_defect() {
    let offending =
        "        | 2-Hidden-Layer Deep Learned FB | {hidden} | {m_l2:.4} | {se_l2:.4} | {} | PASS |\\n\\";
    let v = scan_source("experiments/deep_snn_scaling.rs", offending);
    assert!(!v.is_empty(), "detector failed to catch the known-bad row");
}

/// Placeholder-driven verdict cells must not be flagged.
#[test]
fn guard_allows_computed_verdicts() {
    let good = "        | 2-Hidden-Layer Deep Learned FB | {m_l2:.4} | {se_l2:.4} | {v_l2} |\\n\\";
    let v = scan_source("experiments/deep_snn_scaling.rs", good);
    assert!(
        v.is_empty(),
        "detector false-positived on a computed verdict: {v:?}"
    );
}

/// Verdict literals concatenated next to format placeholders must be caught.
#[test]
fn guard_catches_placeholder_concatenated_verdict() {
    let bad = "        | Arm A | {score:.4} PASS |\\n\\";
    let v = scan_source("src/runner_match.rs", bad);
    assert!(
        !v.is_empty(),
        "detector failed to catch verdict literal next to format placeholder"
    );
}

/// Non-table markdown verdict lines must be caught in runners and Python scripts.
#[test]
fn guard_catches_non_table_hardcoded_verdicts() {
    let rust_bad = "    report.push_str(\"- **verdict: PASS**\\n\");";
    let v_rs = scan_source("src/runner_c2.rs", rust_bad);
    assert!(
        !v_rs.is_empty(),
        "detector failed to catch non-table verdict in runner*.rs"
    );

    let py_bad = "lines.append(\"- **verdict: FAIL**\")";
    let v_py = scan_source("scripts/aws/analyse_results.py", py_bad);
    assert!(
        !v_py.is_empty(),
        "detector failed to catch non-table verdict in scripts/aws/*.py"
    );

    let rust_good = "    report.push_str(&format!(\"- **verdict: {}**\\n\", verdict.label()));";
    let v_good = scan_source("src/runner_c2.rs", rust_good);
    assert!(
        v_good.is_empty(),
        "detector false-positived on dynamic non-table verdict: {v_good:?}"
    );

    let enum_code = "    let verdict = Verdict::Pass;";
    let v_enum = scan_source("src/runner_c2.rs", enum_code);
    assert!(
        v_enum.is_empty(),
        "detector false-positived on Verdict::Pass enum variant: {v_enum:?}"
    );
}

/// Unchecked or unallowlisted `verdict-literal-ok` suppressions must be rejected.
#[test]
fn guard_rejects_unchecked_opt_outs() {
    let bare = "// verdict-literal-ok\n| Arm A | 0.9 | PASS |";
    let v_bare = scan_source("experiments/foo.rs", bare);
    assert!(
        !v_bare.is_empty(),
        "detector failed to reject bare `// verdict-literal-ok` without reason"
    );

    let unallowlisted = "// verdict-literal-ok: reference ceiling\n| Arm A | 0.9 | PASS |";
    let v_unallow = scan_source("experiments/foo.rs", unallowlisted);
    assert!(
        !v_unallow.is_empty(),
        "detector failed to reject `verdict-literal-ok` in unallowlisted file"
    );
}
