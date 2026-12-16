//! Authoritative CLI for `binn-suite`.
//!
//! Usage:
//!   cargo run --locked --release -p binn-suite -- run --quick --out-dir /tmp/binn_suite_out
//!   cargo run --locked --release -p binn-suite -- run --profile full --out-dir results/runs/<stamp>
//!   cargo run --locked --release -p binn-suite -- list
//!   cargo run --locked --release -p binn-suite -- sota

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_suite::{
    all_domains, domain_by_id, DomainId, RunProfile, ScorecardSerializer, SuiteHarness,
};

const DEFAULT_MASTER_SEED: u64 = 0x00B1_AA50_0000_0001;

fn print_help() {
    println!(
        "binn-suite — compile-time enforced BINN multi-domain benchmark platform\n\n\
         USAGE:\n\
           binn-suite run [--quick | --profile quick|full] [--seed <u64>] [--domain <id>] [--out-dir <dir>]\n\
           binn-suite list\n\
           binn-suite sota\n\n\
         DOMAINS:\n\
           c1_coincidence, shd_audio, continual_learning, temporal_order,\n\
           multi_area_scaling, sparse_efficiency"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_help();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "list" => cmd_list(),
        "sota" => cmd_sota(),
        "run" => cmd_run(&args[1..]),
        other => {
            eprintln!("unknown subcommand `{other}`");
            print_help();
            ExitCode::from(2)
        }
    }
}

fn cmd_list() -> ExitCode {
    let domains = all_domains();
    println!("Registered BINN priority domains ({}):", domains.len());
    for d in domains {
        let gate = d.gate_status();
        let kg = d.kill_gate_spec();
        println!(
            "  - {:20} | {:42} | sota={} | gate={} | kill_gate={} (>={:.2}) | legacy=[{}]",
            d.domain_id().as_str(),
            d.display_name(),
            d.sota_entry_id(),
            gate.label(),
            kg.gate_id,
            kg.min_accuracy,
            d.legacy_binaries().join(", ")
        );
    }
    ExitCode::SUCCESS
}

fn cmd_sota() -> ExitCode {
    let harness = match SuiteHarness::new() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("failed to load SOTA registry: {e}");
            return ExitCode::from(1);
        }
    };
    let sota = harness.sota();
    println!(
        "BINN SOTA Registry (schema v{}, {} entries):",
        sota.schema_version,
        sota.entries().len()
    );
    for entry in sota.entries() {
        println!(
            "  [{}] {:28} {:7.4} ({}) — {}",
            entry.domain.as_str(),
            entry.id,
            entry.metric_value,
            entry.locality,
            entry.method
        );
    }
    ExitCode::SUCCESS
}

fn cmd_run(args: &[String]) -> ExitCode {
    let mut profile = RunProfile::Quick;
    let mut seed = DEFAULT_MASTER_SEED;
    let mut out_dir = PathBuf::from("results/runs/latest_suite");
    let mut selected_domains: Vec<DomainId> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => profile = RunProfile::Quick,
            "--full" => profile = RunProfile::Full,
            "--profile" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--profile requires `quick` or `full`");
                    return ExitCode::from(2);
                };
                profile = match val.as_str() {
                    "quick" => RunProfile::Quick,
                    "full" => RunProfile::Full,
                    other => {
                        eprintln!("unknown profile `{other}` (expected `quick` or `full`)");
                        return ExitCode::from(2);
                    }
                };
            }
            "--seed" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--seed requires an integer");
                    return ExitCode::from(2);
                };
                match val.parse::<u64>() {
                    Ok(parsed) => seed = parsed,
                    Err(_) => {
                        eprintln!("invalid --seed `{val}`");
                        return ExitCode::from(2);
                    }
                }
            }
            "--domain" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--domain requires a domain id");
                    return ExitCode::from(2);
                };
                match DomainId::from_str_id(val) {
                    Some(id) => selected_domains.push(id),
                    None => {
                        eprintln!("unknown domain `{val}`");
                        return ExitCode::from(2);
                    }
                }
            }
            "--out-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out-dir requires a directory path");
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(val);
            }
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument `{other}`");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let harness = match SuiteHarness::new() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("harness initialization failed: {e}");
            return ExitCode::from(1);
        }
    };

    let scorecard = if selected_domains.is_empty() {
        harness.run_all(profile, seed)
    } else {
        let domains: Vec<_> = selected_domains.into_iter().map(domain_by_id).collect();
        harness.run_selected(&domains, profile, seed)
    };

    let scorecard = match scorecard {
        Ok(sc) => sc,
        Err(e) => {
            eprintln!("suite execution failed: {e}");
            return ExitCode::from(1);
        }
    };

    match ScorecardSerializer::write_all(&scorecard, &out_dir) {
        Ok(written) => {
            println!(
                "binn-suite complete (profile={}, seed={}, fingerprint={:016x}, domains={}):",
                scorecard.profile,
                scorecard.seed,
                scorecard.fingerprint,
                scorecard.rows.len()
            );
            for row in &scorecard.rows {
                println!(
                    "  {:20} | acc={:.4} | ceil={:.4} | sota={:.4} | sparsity={:.4} | gate={} | verdict={}",
                    row.domain_id.as_str(),
                    row.treatment_accuracy,
                    row.ceiling_accuracy,
                    row.sota_value,
                    row.activity_sparsity.unwrap_or(f32::NAN),
                    row.gate_status,
                    row.verdict.label(),
                );
            }
            println!("Artifacts written:");
            println!("  JSON:     {}", written.json_path.display());
            println!("  CSV:      {}", written.csv_path.display());
            println!("  Markdown: {}", written.markdown_path.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("failed to serialize scorecard: {e}");
            ExitCode::from(1)
        }
    }
}
