//! Unified CLI for declarative online streaming, continual, and few-shot suites.
//!
//! Usage:
//! ```text
//! online-suite --protocol <one-pass-shd|few-shot-5w1s|few-shot-5w5s|continual-stream> [--quick] [--seeds N] [--out PATH]
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{
    write_report, OnlineProtocol, OnlineSuiteConfig, OnlineSuiteRunner, ReadoutAudit, Verdict,
};

fn parse_args() -> Result<(OnlineProtocol, bool, Option<usize>, Option<PathBuf>), String> {
    let mut args = std::env::args().skip(1);
    let mut protocol = OnlineProtocol::OnePassShd;
    let mut quick = false;
    let mut seeds_override: Option<usize> = None;
    let mut out_path: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--protocol" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--protocol requires a value".to_string())?;
                protocol = OnlineProtocol::parse(&value)?;
            }
            "--quick" => {
                quick = true;
            }
            "--seeds" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seeds requires a positive integer".to_string())?;
                let n: usize = value
                    .parse()
                    .map_err(|_| format!("invalid --seeds value: `{value}`"))?;
                if n == 0 {
                    return Err("--seeds must be >= 1".to_string());
                }
                seeds_override = Some(n);
            }
            "--out" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--out requires a file path".to_string())?;
                out_path = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: online-suite --protocol <one-pass-shd|few-shot-5w1s|few-shot-5w5s|continual-stream> [--quick] [--seeds N] [--out PATH]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!("unrecognized argument: `{other}`"));
            }
        }
    }
    Ok((protocol, quick, seeds_override, out_path))
}

fn main() -> ExitCode {
    let (protocol, quick, seeds_override, out_path) = match parse_args() {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut cfg = OnlineSuiteConfig::for_protocol(protocol, quick);
    if let Some(n) = seeds_override {
        cfg.seeds = (0..n).map(|i| 101 + i as u64 * 101).collect();
    }

    let report = match OnlineSuiteRunner::run(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("online-suite failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Explicitly verify every arm's ReadoutAudit and Verdict are populated.
    for arm in &report.arms {
        let audit: &ReadoutAudit = &arm.readout_audit;
        let verdict: Verdict = arm.verdict;
        if audit.is_degenerate() {
            eprintln!(
                "warning: arm `{}` flagged degenerate ({}) -> {}",
                arm.arm_name,
                audit,
                verdict.label()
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
