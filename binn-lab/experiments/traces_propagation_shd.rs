//! Preregistered SHD experiment comparing Traces Propagation (global contrastive
//! projector) against `ShdDfa`, `ShdAlifRule::EpropCeiling`, and parameter- and
//! compute-matched `MatchedArm::REC_ALIF` BPTT.
//!
//! Usage:
//!   cargo run --release -p binn-lab --bin traces-propagation-shd -- --quick
//!   cargo run --release -p binn-lab --bin traces-propagation-shd -- --pilot
//!   cargo run --release -p binn-lab --bin traces-propagation-shd -- --full --out results/traces_prop_shd.md

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{write_report, TracesPropConfig, TracesPropRunner};

fn print_usage() {
    println!(
        "Usage: cargo run --release -p binn-lab --bin traces-propagation-shd -- \\\n\
         \x20 [--quick | --pilot | --full] [--seeds N] [--hidden N] [--epochs N] [--out PATH]\n\n\
         --quick     CI fixture smoke test (fast, fixture data allowed)\n\
         --pilot     5-seed pilot on capped SHD (2000/500)\n\
         --full      20-seed preregistered SHD evaluation (default when no schedule flag)\n\
         --seeds N   override seed count\n\
         --hidden N  override hidden width\n\
         --epochs N  override training epochs\n\
         --out PATH  write Markdown report to PATH"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cfg = TracesPropConfig::full();
    let mut out: Option<PathBuf> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--quick" => cfg = TracesPropConfig::quick(),
            "--pilot" => cfg = TracesPropConfig::pilot(),
            "--full" => cfg = TracesPropConfig::full(),
            "--seeds" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n >= 1 => cfg.n_seeds = n,
                    _ => {
                        eprintln!("--seeds requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--hidden" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(h) if h >= 1 => cfg.hidden = h,
                    _ => {
                        eprintln!("--hidden requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--epochs" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(e) if e >= 1 => cfg.epochs = e,
                    _ => {
                        eprintln!("--epochs requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--out" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                out = Some(PathBuf::from(path));
            }
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let mut runner = TracesPropRunner::new();
    let report = match runner.run(&cfg) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("traces-propagation-shd error: {err}");
            return ExitCode::from(1);
        }
    };

    let markdown = TracesPropRunner::render_markdown(&report, &cfg);
    if let Some(path) = out {
        if let Err(err) = write_report(&path, &markdown) {
            eprintln!("failed to write report to {}: {err}", path.display());
            return ExitCode::from(1);
        }
        println!("Report written to {}", path.display());
    }
    println!("{markdown}");

    // Clean negative verdicts still exit 0 so CI records reproducible artifacts
    // without manual overrides.
    ExitCode::SUCCESS
}
