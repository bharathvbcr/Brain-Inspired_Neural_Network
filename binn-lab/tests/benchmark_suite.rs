//! Integration tests for the unified `benchmark-suite` binary and JSON SOTA registry.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use binn_lab::suite::json::parse_json;
use binn_lab::suite::PRIORITY_DOMAINS;
use binn_lab::{InstrumentState, SHD_INSTRUMENT_STATE};

fn suite_bin() -> Command {
    let key = "CARGO_BIN_EXE_benchmark-suite";
    if let Ok(path) = std::env::var(key) {
        Command::new(path)
    } else {
        let mut c = Command::new("cargo");
        c.args([
            "run",
            "-q",
            "-p",
            "binn-lab",
            "--bin",
            "benchmark-suite",
            "--",
        ]);
        c
    }
}

fn temp_out_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("binn-benchmark-suite-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn quick_suite_emits_valid_scorecards_and_replays_bit_identically() {
    let out1 = temp_out_dir("run1");
    let res1 = suite_bin()
        .args(["--quick", "--out-dir"])
        .arg(&out1)
        .output()
        .expect("spawn benchmark-suite run1");
    assert_eq!(
        res1.status.code(),
        Some(0),
        "benchmark-suite --quick failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&res1.stdout),
        String::from_utf8_lossy(&res1.stderr)
    );

    let json_path1 = out1.join("scorecard.json");
    let csv_path1 = out1.join("scorecard.csv");
    let md_path1 = out1.join("scorecard.md");
    assert!(json_path1.is_file(), "missing scorecard.json");
    assert!(csv_path1.is_file(), "missing scorecard.csv");
    assert!(md_path1.is_file(), "missing scorecard.md");

    let json_text1 = fs::read_to_string(&json_path1).expect("read scorecard.json");
    let csv_text1 = fs::read_to_string(&csv_path1).expect("read scorecard.csv");
    let md_text1 = fs::read_to_string(&md_path1).expect("read scorecard.md");

    let parsed = parse_json(&json_text1).expect("valid JSON in scorecard.json");
    let root = parsed.as_object().expect("root object");
    let emitted_hash = root
        .get("config_hash")
        .and_then(|v| v.as_str())
        .expect("suite config_hash")
        .to_string();
    let rows = root
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("rows array");
    assert!(!rows.is_empty(), "scorecard rows must not be empty");

    let mut seen_domains = std::collections::BTreeSet::new();
    let mut saw_shd_blocked = false;
    for row in rows {
        let obj = row.as_object().expect("row object");
        for required_key in [
            "domain",
            "arm",
            "config_hash",
            "activity_sparsity",
            "param_count",
            "verdict",
            "gate_status",
            "sota_ref_id",
        ] {
            assert!(
                obj.contains_key(required_key),
                "scorecard row missing required key `{required_key}`: {obj:?}"
            );
        }
        let domain = obj.get("domain").and_then(|v| v.as_str()).unwrap();
        let arm = obj.get("arm").and_then(|v| v.as_str()).unwrap();
        let gate_status = obj.get("gate_status").and_then(|v| v.as_str()).unwrap();
        seen_domains.insert(domain.to_string());
        if domain == "shd" && arm == "shd-local-learning" && gate_status == "blocked_uncalibrated" {
            saw_shd_blocked = true;
        }
    }

    for domain in PRIORITY_DOMAINS {
        assert!(
            seen_domains.contains(domain),
            "scorecard missing priority domain `{domain}`"
        );
    }
    if SHD_INSTRUMENT_STATE == InstrumentState::Uncalibrated {
        assert!(
            saw_shd_blocked,
            "SHD local-learning must be recorded as blocked_uncalibrated while SHD_INSTRUMENT_STATE is Uncalibrated"
        );
    }

    // Deterministic replay via --config-hash must produce bit-identical artifacts.
    let out2 = temp_out_dir("run2");
    let res2 = suite_bin()
        .args(["--config-hash", &emitted_hash, "--out-dir"])
        .arg(&out2)
        .output()
        .expect("spawn benchmark-suite replay");
    assert_eq!(
        res2.status.code(),
        Some(0),
        "replay with --config-hash failed:\nstderr: {}",
        String::from_utf8_lossy(&res2.stderr)
    );

    let json_text2 = fs::read_to_string(out2.join("scorecard.json")).expect("read replay json");
    let csv_text2 = fs::read_to_string(out2.join("scorecard.csv")).expect("read replay csv");
    let md_text2 = fs::read_to_string(out2.join("scorecard.md")).expect("read replay md");

    assert_eq!(json_text1, json_text2, "scorecard.json replay drift");
    assert_eq!(csv_text1, csv_text2, "scorecard.csv replay drift");
    assert_eq!(md_text1, md_text2, "scorecard.md replay drift");

    let _ = fs::remove_dir_all(&out1);
    let _ = fs::remove_dir_all(&out2);
}

#[test]
fn domain_filter_and_overwrite_guard_work() {
    // Filtering to a subset of domains succeeds.
    let out = temp_out_dir("subset");
    let res = suite_bin()
        .args(["--quick", "--domains", "shd,efficiency", "--out-dir"])
        .arg(&out)
        .output()
        .expect("spawn subset");
    assert_eq!(res.status.code(), Some(0));
    let text = fs::read_to_string(out.join("scorecard.json")).expect("read subset json");
    let parsed = parse_json(&text).expect("parse subset json");
    let rows = parsed
        .as_object()
        .unwrap()
        .get("rows")
        .unwrap()
        .as_array()
        .unwrap();
    for row in rows {
        let d = row
            .as_object()
            .unwrap()
            .get("domain")
            .unwrap()
            .as_str()
            .unwrap();
        assert!(d == "shd" || d == "efficiency", "unexpected domain {d}");
    }
    let _ = fs::remove_dir_all(&out);

    // Refuses to overwrite committed results/ directory directly.
    let bad_out = suite_bin()
        .args(["--quick", "--out-dir", "results"])
        .output()
        .expect("spawn bad out-dir");
    assert_ne!(bad_out.status.code(), Some(0));

    // Refuses unknown config hash.
    let bad_hash = suite_bin()
        .args([
            "--config-hash",
            "suite-deadbeefdeadbeef",
            "--out-dir",
            "/tmp/unused_suite_dir",
        ])
        .output()
        .expect("spawn bad hash");
    assert_ne!(bad_hash.status.code(), Some(0));
}
