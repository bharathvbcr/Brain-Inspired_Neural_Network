//! Every campaign binary the SHD instrument gate blocks must actually be
//! blocked, and must say so.
//!
//! # The bug this prevents
//!
//! `binn_lab::instrument_status` tests [`authorize_campaign`] as a function.
//! That is not the same claim as "the binary is refused": a binary can call it
//! with the wrong [`CampaignKind`], call it after doing work, or not call it at
//! all, and the gate's own unit test stays green. Nothing checked the binaries
//! until this file.
//!
//! Each entry below spawns the real binary and requires a nonzero exit **and**
//! the gate's own message on stderr, so a binary that exits nonzero for an
//! unrelated reason — a missing `--out`, an absent data file — cannot pass this
//! test by accident.
//!
//! When `SHD_INSTRUMENT_STATE` is eventually moved to `Calibrated`, these
//! expectations become wrong by design; the test reads the constant and skips
//! rather than pinning the project to the uncalibrated state.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Output};

use binn_lab::{CampaignKind, InstrumentState, SHD_INSTRUMENT_STATE};

/// The binaries whose entry point requests a campaign the gate refuses while
/// the instrument is uncalibrated, with the arguments needed to reach it.
const BLOCKED: &[(&str, CampaignKind, &[&str])] = &[
    ("c1", CampaignKind::LocalLearning, &["--shd-cal"]),
    ("c1", CampaignKind::LocalLearning, &["--shd-full"]),
    ("shd-input-control", CampaignKind::LocalLearning, &[]),
    ("shd-depth-scaling", CampaignKind::LocalLearning, &["run"]),
    ("shd-frozen-attention", CampaignKind::LocalLearning, &[]),
    ("shd-arch-ablation", CampaignKind::LocalLearning, &[]),
    ("synthetic-arm-smoke", CampaignKind::LocalLearning, &[]),
    (
        "shortcut-accessibility-contrast",
        CampaignKind::LocalLearning,
        &[],
    ),
    ("temporal-deep-campaign", CampaignKind::LocalLearning, &[]),
    (
        "temporal-eligibility-diagnostic",
        CampaignKind::LocalLearning,
        &[],
    ),
    ("transfer-falsifier", CampaignKind::Transfer, &[]),
    ("temporal-optimizer-control", CampaignKind::Optimizer, &[]),
];

/// Every other `[[bin]]` target in `binn-lab/Cargo.toml`, classified explicitly
/// so a newly added SHD binary cannot bypass the gate by omission.
const NON_BLOCKED: &[(&str, &str)] = &[
    ("c2", "non-SHD synthetic experiment"),
    ("c3", "non-SHD synthetic experiment"),
    ("r1", "non-SHD synthetic experiment"),
    ("r2", "non-SHD synthetic experiment"),
    ("efficiency", "non-SHD synthetic experiment"),
    ("extensions", "non-SHD synthetic experiment"),
    ("credit-assignment", "non-SHD synthetic experiment"),
    ("c3-production", "non-SHD synthetic experiment"),
    ("track-b-rescue", "non-SHD synthetic experiment"),
    ("live-transfer-rescue", "non-SHD synthetic experiment"),
    ("continual-learning", "non-SHD synthetic experiment"),
    ("deep-snn-scaling", "non-SHD synthetic experiment"),
    ("ei-inhibition-sweep", "non-SHD synthetic experiment"),
    ("a6-ceiling-health", "non-SHD synthetic experiment"),
    ("multi-channel-neuromod", "non-SHD synthetic experiment"),
    ("c1-enhanced", "non-SHD synthetic experiment"),
    ("multi-area-scaling", "non-SHD synthetic experiment"),
    ("paper-figures", "plotting-only binary (plots feature)"),
    (
        "shd-instrument",
        "calibration, parity, and harness-validation instrument",
    ),
    ("credit-depth-scaling", "non-SHD synthetic experiment"),
];

fn spawn(name: &str, args: &[&str]) -> Output {
    let key = format!("CARGO_BIN_EXE_{name}");
    let mut command = match std::env::var(&key) {
        Ok(path) => Command::new(path),
        Err(_) => {
            let mut cargo = Command::new("cargo");
            cargo.args(["run", "-q", "-p", "binn-lab", "--bin", name, "--"]);
            cargo
        }
    };
    command.args(args);
    command
        .output()
        .unwrap_or_else(|e| panic!("spawn {name}: {e}"))
}

#[test]
fn every_blocked_campaign_binary_is_refused_and_says_why() {
    if SHD_INSTRUMENT_STATE != InstrumentState::Uncalibrated {
        return;
    }
    for (name, kind, args) in BLOCKED {
        assert!(
            binn_lab::authorize_campaign(*kind).is_err(),
            "{name} is listed as blocked but {} is authorized",
            kind.as_str()
        );
        let out = spawn(name, args);
        assert_ne!(
            out.status.code(),
            Some(0),
            "{name} must exit nonzero while the instrument is uncalibrated"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("UNCALIBRATED") && stderr.contains(kind.as_str()),
            "{name} exited nonzero but not because of the gate; stderr was:\n{stderr}"
        );
    }
}

/// The one command of `shd-depth-scaling` that trains nothing and reports no
/// accuracy is *not* blocked, so the refusal above is the gate discriminating
/// between campaign classes rather than the binary being broken.
#[test]
fn the_harness_validation_command_is_not_refused_by_the_gate() {
    let out = spawn(
        "shd-depth-scaling",
        &["activity-probe", "--events", "/nonexistent"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("UNCALIBRATED"),
        "the probe must not be refused by the instrument gate; stderr was:\n{stderr}"
    );
}

/// Asking for a command that does not exist must not be reported as a gate
/// refusal, or a typo would read as a scientific block.
#[test]
fn an_unknown_command_is_not_reported_as_a_gate_refusal() {
    let out = spawn("shd-depth-scaling", &["not-a-command"]);
    assert_ne!(out.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown command"), "stderr was:\n{stderr}");
    assert!(!stderr.contains("UNCALIBRATED"), "stderr was:\n{stderr}");
}

#[test]
fn every_bin_target_in_cargo_toml_is_classified() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", manifest_path.display()));
    let mut manifest_bins = BTreeSet::new();
    let mut in_bin_section = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_bin_section = trimmed == "[[bin]]";
            continue;
        }
        if in_bin_section {
            if let Some(rest) = trimmed.strip_prefix("name") {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('=') {
                    let name = rest.trim().trim_matches('"');
                    if !name.is_empty() {
                        manifest_bins.insert(name.to_string());
                    }
                }
            }
        }
    }
    assert!(
        manifest_bins.len() > 20,
        "expected >20 [[bin]] targets in binn-lab/Cargo.toml, found {}",
        manifest_bins.len()
    );

    let blocked: BTreeSet<String> = BLOCKED.iter().map(|(n, _, _)| (*n).to_string()).collect();
    let non_blocked: BTreeSet<String> = NON_BLOCKED.iter().map(|(n, _)| (*n).to_string()).collect();
    let overlap: Vec<_> = blocked.intersection(&non_blocked).cloned().collect();
    assert!(
        overlap.is_empty(),
        "binaries listed in both BLOCKED and NON_BLOCKED: {overlap:?}"
    );

    let classified: BTreeSet<String> = blocked.union(&non_blocked).cloned().collect();
    assert_eq!(
        manifest_bins, classified,
        "mismatch between binn-lab/Cargo.toml [[bin]] targets and campaign_gate_refuse tables"
    );
}
