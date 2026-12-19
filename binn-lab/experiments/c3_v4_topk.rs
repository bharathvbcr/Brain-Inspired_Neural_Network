//! Protocol v4 C3 top-k margin routing with `CandidateSpike` entrypoint.
//!
//! Writes versioned reports to `protocol-v4-results/c3-topk-margin-v4/` by
//! default and never touches frozen `results/` or `hybrid-results/`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{C3V4Arm, C3V4Config, C3V4RoutingMode, C3V4Runner};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut list_hashes = false;
    let mut out_dir = PathBuf::from("protocol-v4-results/c3-topk-margin-v4");
    let mut custom_k: Option<usize> = None;
    let mut custom_scale: Option<f32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--list-hashes" => list_hashes = true,
            "--out-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out-dir requires a directory path");
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(val);
            }
            "--k" => {
                i += 1;
                let Some(val) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("--k requires an integer >= 2");
                    return ExitCode::from(2);
                };
                custom_k = Some(val);
            }
            "--candidate-scale" => {
                i += 1;
                let Some(val) = args.get(i).and_then(|s| s.parse::<f32>().ok()) else {
                    eprintln!("--candidate-scale requires a non-negative finite float");
                    return ExitCode::from(2);
                };
                custom_scale = Some(val);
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

    if list_hashes {
        for preset in C3V4Config::known_presets() {
            println!(
                "{}",
                if preset.quick {
                    "PILOT/quick [c3v4-topk-*]"
                } else {
                    "SCIENTIFIC/held-out [c3v4-topk-*]"
                }
            );
            println!(
                "  {} {}",
                C3V4Arm::BpttTerminal.as_str(),
                preset.hash_string_for(C3V4RoutingMode::TopKMargin, C3V4Arm::BpttTerminal)
            );
            for routing in C3V4RoutingMode::ALL {
                for arm in C3V4Arm::LOCAL_ARMS {
                    println!(
                        "  {} / {} {}",
                        routing.as_str(),
                        arm.as_str(),
                        preset.hash_string_for(routing, arm)
                    );
                }
            }
        }
        return ExitCode::SUCCESS;
    }

    // Refuse writing into frozen benchmark directories.
    if out_dir.starts_with("results") || out_dir.starts_with("hybrid-results") {
        eprintln!(
            "refusing to write into frozen directory `{}`; choose a new versioned directory",
            out_dir.display()
        );
        return ExitCode::from(2);
    }

    let mut config = if quick {
        C3V4Config::quick()
    } else {
        C3V4Config::scientific()
    };
    if let Some(k) = custom_k {
        if k < 2 {
            eprintln!("--k must be >= 2 for top-k margin routing");
            return ExitCode::from(2);
        }
        config.routing_k = k;
    }
    if let Some(scale) = custom_scale {
        if !scale.is_finite() || scale < 0.0 {
            eprintln!("--candidate-scale must be finite and >= 0.0");
            return ExitCode::from(2);
        }
        config.candidate_scale = scale;
    }

    println!(
        "Protocol v{} C3 top-k margin routing: schedule={} test_seeds={} val_seeds={} depths={}..={} k={} candidate_scale={:.3}",
        binn_lab::C3_V4_PROTOCOL_VERSION,
        if config.quick { "PILOT" } else { "SCIENTIFIC" },
        config.n_seeds,
        config.n_val_seeds,
        config.min_depth,
        config.max_depth,
        config.routing_k,
        config.candidate_scale,
    );

    let mut runner = C3V4Runner::new();
    let report = runner.run(&config);
    let markdown = C3V4Runner::render_markdown(&report, &config);
    let csv = C3V4Runner::render_csv(&report);

    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create {}: {err}", out_dir.display());
        return ExitCode::from(1);
    }

    let md_name = if config.quick {
        "REPORT_QUICK.md"
    } else {
        "REPORT.md"
    };
    let csv_name = if config.quick {
        "summary_quick.csv"
    } else {
        "summary.csv"
    };
    let md_path = out_dir.join(md_name);
    let csv_path = out_dir.join(csv_name);

    if let Err(err) = fs::write(&md_path, markdown) {
        eprintln!("failed to write {}: {err}", md_path.display());
        return ExitCode::from(1);
    }
    if let Err(err) = fs::write(&csv_path, csv) {
        eprintln!("failed to write {}: {err}", csv_path.display());
        return ExitCode::from(1);
    }

    println!(
        "kill verdict: {} ({})",
        report.kill_verdict.as_str(),
        report.kill_reason
    );
    println!("report written: {}", md_path.display());
    println!("csv written: {}", csv_path.display());
    ExitCode::SUCCESS
}

fn print_help() {
    eprintln!(
        "Usage: c3-v4-topk [--quick] [--k K] [--candidate-scale S] [--out-dir DIR] [--list-hashes]\n\
         \n\
         Runs Protocol v4 C3 top-k margin routing (k >= 2) with CandidateSpike\n\
         near-miss eligibility and ThreeFactor::reset_pairing_state against\n\
         hard k=1 baseline and matched smooth bptt-terminal."
    );
}
