//! Unified CLI runner for composable non-stationary drift benchmarks.
//!
//! Examples:
//! ```bash
//! cargo run --release -p binn-lab --bin drift-stream -- \
//!   --suite synth --regime abrupt --seeds 6010001..6010012
//!
//! cargo run --release -p binn-lab --bin drift-stream -- \
//!   --suite shd --regime burst --test-only --quick
//! ```

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::DriftRegime;
use binn_lab::guards::{Degeneracy, ReadoutAudit};
use binn_lab::{
    parse_seed_spec, write_report, DriftRunConfig, DriftRunner, DriftSuite, DRIFT_PROTOCOL_VERSION,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut suite = DriftSuite::Synth;
    let mut regime = DriftRegime::AbruptConceptSwap;
    let mut seeds_override: Option<Vec<u64>> = None;
    let mut quick = false;
    let mut test_only = false;
    let mut checkpoint: Option<PathBuf> = None;
    let mut shd_dir: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;
    let mut out_jsonl: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--suite requires a value (synth|shd)");
                    return ExitCode::from(2);
                }
                match DriftSuite::from_str_label(&args[i]) {
                    Some(s) => suite = s,
                    None => {
                        eprintln!("unknown --suite `{}` (expected: synth|shd)", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--regime" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--regime requires a value (abrupt|gradual|burst)");
                    return ExitCode::from(2);
                }
                match DriftRegime::from_str_label(&args[i]) {
                    Some(r) => regime = r,
                    None => {
                        eprintln!(
                            "unknown --regime `{}` (expected: abrupt|gradual|burst)",
                            args[i]
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            "--seeds" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--seeds requires a value (e.g. 6010001..6010012)");
                    return ExitCode::from(2);
                }
                match parse_seed_spec(&args[i]) {
                    Ok(s) => seeds_override = Some(s),
                    Err(e) => {
                        eprintln!("invalid --seeds `{}`: {e}", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--quick" => quick = true,
            "--test-only" => test_only = true,
            "--checkpoint" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--checkpoint requires a path to a SHDWGT1 file");
                    return ExitCode::from(2);
                }
                checkpoint = Some(PathBuf::from(&args[i]));
            }
            "--shd-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--shd-dir requires a directory path");
                    return ExitCode::from(2);
                }
                shd_dir = Some(PathBuf::from(&args[i]));
            }
            "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--out requires a markdown report path");
                    return ExitCode::from(2);
                }
                out_md = Some(PathBuf::from(&args[i]));
            }
            "--trace-out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--trace-out requires a JSONL path");
                    return ExitCode::from(2);
                }
                out_jsonl = Some(PathBuf::from(&args[i]));
            }
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_help();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let mut config = if quick {
        DriftRunConfig::quick(suite, regime)
    } else {
        DriftRunConfig::scientific(suite, regime)
    };
    if let Some(seeds) = seeds_override {
        config.seeds = seeds;
    }
    config.test_only = test_only;
    config.stream.test_only_corruption = test_only;
    config.checkpoint_path = checkpoint;
    config.shd_dir = shd_dir;

    println!("drift-stream config hash: {}", config.hash_string());
    println!("protocol version: {DRIFT_PROTOCOL_VERSION}");
    println!(
        "suite={} regime={} test_only={} quick={} seeds={}",
        config.suite.as_str(),
        config.regime.as_str(),
        config.test_only,
        config.quick,
        config.seeds.len()
    );

    let mut runner = DriftRunner::new();
    let report = match runner.run(&config) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("drift-stream failed: {e}");
            return ExitCode::from(1);
        }
    };

    let md = DriftRunner::render_markdown(&report, &config);
    let jsonl = DriftRunner::render_jsonl(&report);

    let md_path = out_md.unwrap_or_else(|| {
        PathBuf::from(format!(
            "results/drift_{}_{}{}.md",
            config.suite.as_str(),
            config.regime.as_str(),
            if config.quick { "_quick" } else { "" }
        ))
    });
    let jsonl_path = out_jsonl.unwrap_or_else(|| {
        PathBuf::from(format!(
            "results/drift_{}_{}{}.jsonl",
            config.suite.as_str(),
            config.regime.as_str(),
            if config.quick { "_quick" } else { "" }
        ))
    });

    if let Err(e) = write_report(&md_path, &md) {
        eprintln!("failed to write {}: {e}", md_path.display());
        return ExitCode::from(1);
    }
    if let Err(e) = write_report(&jsonl_path, &jsonl) {
        eprintln!("failed to write {}: {e}", jsonl_path.display());
        return ExitCode::from(1);
    }

    let fatal_defects: Vec<(u64, &str, Vec<Degeneracy>)> = report
        .seeds
        .iter()
        .flat_map(|s| {
            [
                (s.seed, s.local.arm.as_str(), &s.local.audit),
                (s.seed, s.sgd.arm.as_str(), &s.sgd.audit),
                (s.seed, s.bptt.arm.as_str(), &s.bptt.audit),
            ]
        })
        .filter_map(|(seed, arm, audit): (u64, &str, &ReadoutAudit)| {
            let defects = audit.fatal_defects();
            if defects.is_empty() {
                None
            } else {
                Some((seed, arm, defects))
            }
        })
        .collect();
    for (seed, arm, defects) in &fatal_defects {
        eprintln!("readout audit degeneracy on seed={seed} arm={arm}: {defects:?}");
    }

    println!(
        "mean accuracy: local={:.4} sgd={:.4} bptt={:.4}",
        report.mean_acc_local, report.mean_acc_sgd, report.mean_acc_bptt
    );
    println!(
        "activity_sparsity: local={:.4} sgd={:.4} bptt={:.4}",
        report.mean_sparsity_local, report.mean_sparsity_sgd, report.mean_sparsity_bptt
    );
    println!(
        "param_parity_passed={} audits_non_degenerate={} fatal_degeneracy_arms={}",
        report.all_param_parity_passed,
        report.all_audits_non_degenerate,
        fatal_defects.len()
    );
    println!("report written to {}", md_path.display());
    println!("traces written to {}", jsonl_path.display());

    ExitCode::SUCCESS
}

fn print_help() {
    println!(
        "drift-stream — composable non-stationary drift benchmark runner\n\
         \n\
         FLAGS:\n\
           --suite synth|shd          Benchmark suite (default: synth)\n\
           --regime abrupt|gradual|burst  Drift regime (default: abrupt)\n\
           --seeds START..END|LIST    Seed range or comma-separated list\n\
           --test-only                Corrupt SHD inputs only during test evaluation\n\
           --checkpoint PATH          Load read-only SHDWGT1 checkpoint for SHD test-only\n\
           --shd-dir PATH             SHD cache directory (falls back to fixture in --quick)\n\
           --quick                    Short PILOT / CI smoke schedule\n\
           --out PATH                 Markdown report output path\n\
           --trace-out PATH           JSONL trace output path\n\
           -h, --help                 Show this help message"
    );
}
