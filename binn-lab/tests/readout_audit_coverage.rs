//! Every module that reports an accuracy must audit that accuracy for degeneracy
//! through the sealed [`AuditedAccuracy`] / [`AuditedSummary`] types.
//!
//! `binn-lab/src/guards.rs` makes building a [`ReadoutAudit`] + [`StimulusProbe`]
//! **mandatory** via the sealed [`AuditedAccuracy`] type for any experiment or
//! runner reporting an accuracy. Previously `runner_match.rs` and
//! `runner_eventprop_match.rs` published `0.5000` with variance `0.000000` across
//! twenty seeds — the exact majority-class rate of a hidden layer that cannot
//! spike — and no check anywhere looked at it.
//! See `results/FINDING_2026-08-22_THE_MATCHED_ARCHITECTURE_CANNOT_SPIKE.md`.
//!
//! # Zero exemptions and string-literal stripping
//!
//! * There is **no** allow-list (`KNOWN_UNAUDITED` has been removed completely).
//!   Every accuracy-reporting module in `experiments/*.rs` and `src/runner*.rs`
//!   must construct or consume the sealed [`AuditedAccuracy`] / [`AuditedSummary`]
//!   types in real Rust code.
//! * Audit marker detection strips both **comments** and **string literals**
//!   (normal, raw, byte, and raw-byte strings) before matching, so printing a
//!   markdown header like `"### Degeneracy"` or naming `AuditedAccuracy` in a
//!   doc comment or string literal cannot satisfy this guard.

use std::fs;
use std::path::{Path, PathBuf};

/// Sealed audit types whose only constructors require a `ReadoutAudit` and
/// `StimulusProbe` (or aggregate validated `AuditedAccuracy` values).
const AUDIT_MARKERS: &[&str] = &["AuditedAccuracy", "AuditedSummary"];

fn manifest_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// Files that assemble a reported accuracy: the experiment binaries and the
/// runner modules they delegate to.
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
            // In `src/`, only the runner modules assemble reports; the rest are
            // configuration, logging and plotting.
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

/// Source with comments removed (preserving string literals so `reports_accuracy`
/// still sees markdown report headers like `"| Arm | Accuracy |"`).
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

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Source with all comments AND string literals removed.
///
/// Handles:
/// - `// ...` line comments
/// - nested `/* ... */` block comments
/// - normal strings `"..."`, byte strings `b"..."`, C-strings `c"..."` (with `\` escapes)
/// - raw strings `r"..."` / `r#"..."#`, raw byte strings `br#"..."#`, raw C-strings `cr#"..."#`
/// - char literals `'"'`, `'\''`, `b'"'`, etc. without confusing Rust lifetimes (`'a`)
fn strip_comments_and_strings(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut prev_ident = false;

    while i < len {
        let c = chars[i];

        if block_depth > 0 {
            if c == '*' && i + 1 < len && chars[i + 1] == '/' {
                block_depth -= 1;
                i += 2;
            } else if c == '/' && i + 1 < len && chars[i + 1] == '*' {
                block_depth += 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        // Line comment
        if c == '/' && i + 1 < len && chars[i + 1] == '/' {
            i += 2;
            while i < len && chars[i] != '\n' {
                i += 1;
            }
            if i < len {
                out.push('\n');
                i += 1;
            }
            prev_ident = false;
            continue;
        }

        // Block comment
        if c == '/' && i + 1 < len && chars[i + 1] == '*' {
            block_depth += 1;
            i += 2;
            prev_ident = false;
            continue;
        }

        // Raw string: r"...", r#"..."#, br#"..."#, cr#"..."#
        if !prev_ident {
            let raw_r_pos = if c == 'r' {
                Some(i)
            } else if (c == 'b' || c == 'c') && i + 1 < len && chars[i + 1] == 'r' {
                Some(i + 1)
            } else {
                None
            };
            if let Some(r_pos) = raw_r_pos {
                let mut j = r_pos + 1;
                while j < len && chars[j] == '#' {
                    j += 1;
                }
                if j < len && chars[j] == '"' {
                    let hashes = j - (r_pos + 1);
                    j += 1; // skip opening '"'
                    while j < len {
                        if chars[j] == '"' {
                            let mut k = 0usize;
                            while k < hashes && j + 1 + k < len && chars[j + 1 + k] == '#' {
                                k += 1;
                            }
                            if k == hashes {
                                j = j + 1 + hashes;
                                break;
                            }
                        }
                        j += 1;
                    }
                    out.push(' ');
                    i = j;
                    prev_ident = false;
                    continue;
                }
            }

            // Byte / C string: b"..." or c"..."
            if (c == 'b' || c == 'c') && i + 1 < len && chars[i + 1] == '"' {
                i += 2; // skip b" or c"
                while i < len {
                    if chars[i] == '\\' {
                        i += 2;
                    } else if chars[i] == '"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                out.push(' ');
                prev_ident = false;
                continue;
            }

            // Byte char literal: b'...'
            if c == 'b' && i + 1 < len && chars[i + 1] == '\'' {
                let mut j = i + 2;
                if j < len && chars[j] == '\\' {
                    j += 2;
                    while j < len && chars[j] != '\'' {
                        j += 1;
                    }
                    if j < len {
                        j += 1;
                    }
                    out.push(' ');
                    i = j;
                    prev_ident = false;
                    continue;
                } else if j + 1 < len && chars[j + 1] == '\'' {
                    out.push(' ');
                    i = j + 2;
                    prev_ident = false;
                    continue;
                }
            }
        }

        // Normal string literal: "..."
        if c == '"' {
            i += 1;
            while i < len {
                if chars[i] == '\\' {
                    i += 2;
                } else if chars[i] == '"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            prev_ident = false;
            continue;
        }

        // Char literal: 'x', '\'', '\"', '\u{...}' (without eating lifetimes like 'a)
        if c == '\'' && i + 1 < len {
            if chars[i + 1] == '\\' {
                let mut j = i + 2;
                if j < len {
                    j += 1;
                }
                while j < len && chars[j] != '\'' {
                    j += 1;
                }
                if j < len {
                    j += 1;
                }
                out.push(' ');
                i = j;
                prev_ident = false;
                continue;
            } else if i + 2 < len && chars[i + 2] == '\'' {
                out.push(' ');
                i += 3;
                prev_ident = false;
                continue;
            }
        }

        out.push(c);
        prev_ident = is_ident_char(c);
        i += 1;
    }

    out
}

fn reports_accuracy(text: &str) -> bool {
    strip_comments(text).contains("accuracy")
}

fn has_audit(text: &str) -> bool {
    let code = strip_comments_and_strings(text);
    AUDIT_MARKERS.iter().any(|marker| code.contains(marker))
}

#[test]
fn every_module_reporting_an_accuracy_uses_audited_accuracy() {
    let mut unaudited: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for (name, text) in scanned_sources() {
        if !reports_accuracy(&text) {
            continue;
        }
        checked += 1;
        if !has_audit(&text) {
            unaudited.push(name);
        }
    }
    assert!(
        checked >= 30,
        "expected at least 30 accuracy-reporting modules, found {checked} — \
         the scan root or marker has drifted"
    );
    assert!(
        unaudited.is_empty(),
        "these modules report an accuracy without using sealed `AuditedAccuracy` / \
         `AuditedSummary`: {unaudited:#?}\n\n\
         Every accuracy-reporting module in `experiments/*.rs` and `src/runner*.rs` \
         must construct or consume `binn_lab::guards::AuditedAccuracy` (or \
         `AuditedSummary`) in real code — comments and string literals do not count."
    );
}

#[test]
fn strip_comments_and_strings_rejects_string_literal_bypass() {
    let fake_header = r####"
        fn main() {
            println!("### Degeneracy");
            println!("AuditedAccuracy");
            let s = r#"AuditedSummary"#;
            let b = b"AuditedAccuracy";
            let br = br##"AuditedSummary"##;
            /// AuditedAccuracy in a doc comment
            /* AuditedSummary in a block comment */
            let accuracy = 0.5000_f32;
            println!("accuracy = {accuracy}");
        }
    "####;
    assert!(reports_accuracy(fake_header));
    assert!(
        !has_audit(fake_header),
        "string literals and comments must never satisfy the readout audit guard"
    );
}

#[test]
fn strip_comments_and_strings_preserves_real_code_and_char_literals() {
    let real_code = r#"
        fn summarize<'a>(quote: char, a: &'a AuditedAccuracy) -> f32 {
            let _q = '"';
            let _e = '\'';
            let _bq = b'"';
            let _s = "string with \"escaped\" quotes";
            a.accuracy()
        }
    "#;
    assert!(reports_accuracy(real_code));
    assert!(
        has_audit(real_code),
        "real code referencing AuditedAccuracy after char/string literals and lifetimes must pass"
    );
}
