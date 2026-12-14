//! Class-Incremental Continual Learning Benchmark (Tier 3).
//!
//! Migrated from offline 40-epoch loops to the audited one-pass streaming runner
//! (`OnlineProtocol::ContinualStream`), enforcing move-only single-pass data
//! consumption (`batch_size = 1`), parameter/compute parity, O(1) temporal
//! memory auditing, `ReadoutAudit`, `StimulusProbe`, and GC7 `activity_sparsity`
//! logging.

use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{write_report, OnlineProtocol, OnlineSuiteConfig, OnlineSuiteRunner, ReadoutAudit};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut quick = false;
    let mut out_path: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--out" => match args.next() {
                Some(p) => out_path = Some(PathBuf::from(p)),
                None => {
                    eprintln!("error: --out requires a file path");
                    return ExitCode::FAILURE;
                }
            },
            "--help" | "-h" => {
                println!("Usage: continual-learning [--quick] [--out PATH]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unrecognized argument `{other}`");
                return ExitCode::FAILURE;
            }
        }
    }

    let cfg = OnlineSuiteConfig::for_protocol(OnlineProtocol::ContinualStream, quick);
    let report = match OnlineSuiteRunner::run(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("continual-learning streaming suite failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    for arm in &report.arms {
        let audit: &ReadoutAudit = &arm.readout_audit;
        if audit.is_degenerate() {
            eprintln!(
                "warning: arm `{}` flagged degenerate ({})",
                arm.arm_name, audit
            );
        }
    }

    let markdown = report.to_markdown();
    println!("{markdown}");

    if let Some(path) = out_path {
        if let Err(err) = write_report(&path, &markdown) {
            eprintln!("failed to write report to {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
