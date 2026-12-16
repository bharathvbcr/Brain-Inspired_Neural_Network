//! CLI entry point for the preregistered split-SoA structural delay-rewiring kill-gate suite.
//!
//! Compares `soa-delay-rewiring`, `static-heterogeneous-delays`, `delay-1-local`,
//! and `matched-gradient-reference` on `TemporalOrderSplit` and SHD.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::delay_rewire_config::{DelayBenchmarkKind, DelayRewireSuiteConfig};
use binn_lab::runner_delay_rewire::DelayRewireRunner;
use binn_lab::{authorize_campaign, write_report, CampaignKind};

fn main() -> ExitCode {
    // Harness-validation / structural-substrate comparison (reports fixture disclosure explicitly).
    if let Err(err) = authorize_campaign(CampaignKind::HarnessValidation) {
        eprintln!("delay-rewire-suite: {err}");
        return ExitCode::from(3);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("delay-rewire-suite: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cfg = DelayRewireSuiteConfig::pilot();
    let mut shd_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => {
                cfg = DelayRewireSuiteConfig::pilot();
            }
            "--scientific" => {
                cfg = DelayRewireSuiteConfig::scientific();
            }
            "--seeds" => {
                i += 1;
                cfg.n_seeds = args
                    .get(i)
                    .ok_or_else(|| "--seeds requires an integer".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --seeds: {e}"))?;
            }
            "--benchmark" => {
                i += 1;
                cfg.benchmark = match args
                    .get(i)
                    .ok_or_else(|| "--benchmark requires temporal-order|shd|both".to_string())?
                    .as_str()
                {
                    "temporal-order" => DelayBenchmarkKind::TemporalOrder,
                    "shd" => DelayBenchmarkKind::Shd,
                    "both" => DelayBenchmarkKind::Both,
                    other => return Err(format!("unknown --benchmark `{other}`")),
                };
            }
            "--shd-dir" => {
                i += 1;
                shd_dir = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--shd-dir requires a path".to_string())?,
                ));
            }
            "--config-hash" => {
                i += 1;
                let h = args
                    .get(i)
                    .ok_or_else(|| "--config-hash requires a hash".to_string())?;
                cfg = DelayRewireSuiteConfig::from_hash(h)?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                ));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: delay-rewire-suite [--quick|--scientific] [--seeds N] \
                     [--benchmark temporal-order|shd|both] [--shd-dir PATH] \
                     [--config-hash HASH] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 1;
    }

    let report = DelayRewireRunner::run(&cfg, shd_dir.as_deref())?;
    let markdown = report.to_markdown();
    if let Some(path) = out_path {
        write_report(&path, &markdown)?;
        println!(
            "delay-rewire-suite: wrote {} (config_hash={})",
            path.display(),
            report.config_hash
        );
    } else {
        print!("{markdown}");
    }
    Ok(())
}
