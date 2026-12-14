//! Production-engine C3 v3 local-objective CLI (`C3_V3_LOCAL_OBJ_PROTOCOL_VERSION = 3`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{C3V3LocalObjArm, C3V3LocalObjConfig, C3V3LocalObjRunner};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut held_out = false;
    let mut enabled = false;
    let mut list_hashes = false;
    let mut out_dir = PathBuf::from("results/c3_v3_local_obj");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--held-out" => held_out = true,
            "--dev" => held_out = false,
            "--enable-c3-v3" => enabled = true,
            "--list-hashes" => list_hashes = true,
            "--out-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out-dir requires a path");
                    return ExitCode::from(2);
                };
                out_dir = PathBuf::from(val);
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
        for preset in C3V3LocalObjConfig::known_presets() {
            println!("{} [c3v3-local-obj-*]", preset.schedule.as_str());
            for arm in C3V3LocalObjArm::ALL {
                println!("  {} {}", arm.as_str(), preset.hash_string_for_arm(arm));
            }
        }
        return ExitCode::SUCCESS;
    }

    if !enabled {
        eprintln!(
            "C3 v3 local-objective protocol requires explicit --enable-c3-v3 \
             (acknowledging unchanged canonical C1 G2 FAIL and frozen C3 v2)."
        );
        return ExitCode::from(2);
    }

    let mut config = if quick {
        C3V3LocalObjConfig::quick()
    } else if held_out {
        C3V3LocalObjConfig::held_out()
    } else {
        C3V3LocalObjConfig::development()
    };
    config.kill_gate_override = true;

    println!(
        "C3 v3 local-obj schedule={} seeds={} depths={}..={}",
        config.schedule.as_str(),
        config.n_seeds,
        config.min_depth,
        config.max_depth
    );

    let mut runner = C3V3LocalObjRunner::new();
    let report = runner.run(&config);
    let md = C3V3LocalObjRunner::render_markdown(&report, &config);
    let csv = C3V3LocalObjRunner::render_csv(&report);

    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create {}: {err}", out_dir.display());
        return ExitCode::from(1);
    }
    let stem = format!(
        "c3_v3_local_obj_{}",
        config.schedule.as_str().to_ascii_lowercase()
    );
    let md_path = out_dir.join(format!("{stem}.md"));
    let csv_path = out_dir.join(format!("{stem}.csv"));
    if let Err(err) = fs::write(&md_path, md) {
        eprintln!("failed to write {}: {err}", md_path.display());
        return ExitCode::from(1);
    }
    if let Err(err) = fs::write(&csv_path, csv) {
        eprintln!("failed to write {}: {err}", csv_path.display());
        return ExitCode::from(1);
    }

    for summary in &report.arm_summaries {
        println!(
            "{} D*={} compute={:.2}x verdict={}",
            summary.arm.as_str(),
            summary
                .d_star
                .map(|d| d.to_string())
                .unwrap_or_else(|| "none".into()),
            summary.mean_compute_ratio_vs_bptt,
            summary.verdict.as_str()
        );
    }
    println!("markdown: {}", md_path.display());
    println!("csv: {}", csv_path.display());
    ExitCode::SUCCESS
}

fn print_help() {
    eprintln!(
        "Usage: c3-v3-local-obj --enable-c3-v3 [--quick | --dev | --held-out] [--out-dir DIR]\n\
         c3-v3-local-obj --list-hashes\n\
         \n\
         Evaluates local contrastive Traces Propagation and depth-stabilized local predictive\n\
         coding against matched-budget BPTT, privileged oracle, and shuffled-label control."
    );
}
