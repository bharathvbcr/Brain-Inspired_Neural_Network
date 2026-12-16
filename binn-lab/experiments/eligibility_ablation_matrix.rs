//! Temporal-Order Eligibility & Credit Ablation Matrix entrypoint.
//!
//! Executes all six opt-in BINN plasticity & credit primitives on frozen
//! [`binn_data::TemporalOrderSplit`] splits with matched baselines, 20-seed
//! scientific schedules, GC7 `activity_sparsity` logging, and [`ReadoutAudit`]
//! checks (including the live spiking E4.2 `SurrogateEligibility` arm).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::guards::ReadoutAudit;
use binn_lab::{run_temporal_ablation_matrix, TemporalAblationArm, TemporalAblationConfig};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut list_hashes = false;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--list-hashes" => list_hashes = true,
            "--out" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                out = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cargo run --release -p binn-lab --bin eligibility-ablation-matrix [-- --quick] [--list-hashes] [--out PATH]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let config = if quick {
        TemporalAblationConfig::quick()
    } else {
        TemporalAblationConfig::scientific()
    };

    if list_hashes {
        for arm in TemporalAblationArm::ALL {
            println!("{} {}", arm.as_str(), config.hash_string_for_arm(arm));
        }
        return ExitCode::SUCCESS;
    }

    let report = run_temporal_ablation_matrix(&config);
    let md = report.render_markdown();
    let _ = ReadoutAudit::markdown_header();
    println!("{md}");
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(err) = fs::write(&path, &md) {
            eprintln!("failed to write {}: {err}", path.display());
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}
