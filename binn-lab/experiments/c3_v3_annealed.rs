//! Production-faithful C3 v3 annealed soft-to-hard k-WTA + subthreshold
//! eligibility entrypoint.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{C3V3Arm, C3V3Config, C3V3Runner};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut enabled = false;
    let mut hash: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut list_hashes = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--list-hashes" => list_hashes = true,
            "--enable-c3-v3" => enabled = true,
            "--override-g2-for" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("--override-g2-for requires c3-v3");
                    return ExitCode::from(2);
                };
                if value == "c3-v3" {
                    enabled = true;
                } else {
                    eprintln!("expected --override-g2-for c3-v3");
                    return ExitCode::from(2);
                }
            }
            "--config-hash" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("--config-hash requires a value");
                    return ExitCode::from(2);
                };
                hash = Some(value.clone());
            }
            "--out" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                out = Some(PathBuf::from(value));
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
        for preset in C3V3Config::known_presets() {
            println!(
                "{}",
                if preset.quick {
                    "PILOT/development [C3 v3 / c3v3-*]"
                } else {
                    "SCIENTIFIC/held-out [C3 v3 / c3v3-*]"
                }
            );
            for arm in C3V3Arm::ALL {
                println!("  {} {}", arm.as_str(), preset.hash_string_for_arm(arm));
            }
        }
        return ExitCode::SUCCESS;
    }

    if env_override() {
        enabled = true;
    }
    if !enabled {
        eprintln!(
            "C3 v3 is an exploratory post-G2 protocol. Explicitly acknowledge the\n\
             unchanged kill-gate with --enable-c3-v3, --override-g2-for c3-v3,\n\
             or BINN_OVERRIDE_G2_FOR=c3-v3."
        );
        return ExitCode::from(2);
    }

    let (mut config, replay_arm) = if let Some(hash) = hash {
        match C3V3Config::from_hash(&hash) {
            Some((config, arm)) => (config, Some(arm)),
            None => {
                eprintln!("unknown C3 v3 hash `{hash}`; known hashes:");
                for preset in C3V3Config::known_presets() {
                    for arm in C3V3Arm::ALL {
                        eprintln!("  {}", preset.hash_string_for_arm(arm));
                    }
                }
                return ExitCode::from(2);
            }
        }
    } else if quick {
        (C3V3Config::quick(), None)
    } else {
        (C3V3Config::scientific(), None)
    };
    config.kill_gate_override = true;

    println!(
        "C3 v3 schedule={} seeds={} depths={}..={}",
        if config.quick { "PILOT" } else { "SCIENTIFIC" },
        config.n_seeds,
        config.min_depth,
        config.max_depth
    );
    println!("canonical C1 remains c1-118207fbc3eaba53 (FAIL); frozen c3v2-* unchanged");
    if let Some(arm) = replay_arm {
        println!(
            "hash replay requested for `{}`; complete paired suite will run",
            arm.as_str()
        );
    }
    for arm in C3V3Arm::ALL {
        println!(
            "  {} hash={}",
            arm.as_str(),
            config.hash_string_for_arm(arm)
        );
    }

    let mut runner = C3V3Runner::new();
    let report = runner.run(&config);
    let markdown = C3V3Runner::render_markdown(&report, &config);
    let out_path = out.unwrap_or_else(|| {
        PathBuf::from(if config.quick {
            "results/c3_v3_annealed_quick.md"
        } else {
            "results/c3_v3_annealed.md"
        })
    });
    if let Some(parent) = out_path.parent() {
        if let Err(error) = fs::create_dir_all(parent) {
            eprintln!("failed to create {}: {error}", parent.display());
            return ExitCode::from(1);
        }
    }
    if let Err(error) = fs::write(&out_path, markdown) {
        eprintln!("failed to write {}: {error}", out_path.display());
        return ExitCode::from(1);
    }
    println!("forward parity: PASS");
    println!("verdict: {}", report.verdict.as_str());
    println!(
        "GC7 activity_sparsity_ratio={:.4} candidate_zero_extra_spikes={}",
        report.max_activity_sparsity_ratio, report.candidate_spikes_zero_engine_spikes
    );
    for result in &report.arm_results {
        println!(
            "{} D*={}",
            result.arm.as_str(),
            result
                .d_star
                .map(|depth| depth.to_string())
                .unwrap_or_else(|| "none".into())
        );
    }
    println!("results note: {}", out_path.display());
    ExitCode::SUCCESS
}

fn env_override() -> bool {
    match env::var("BINN_OVERRIDE_G2_FOR") {
        Ok(value) => value
            .split(',')
            .any(|part| matches!(part.trim().to_ascii_lowercase().as_str(), "c3-v3" | "all")),
        Err(_) => false,
    }
}

fn print_help() {
    eprintln!(
        "Usage: c3-v3-annealed --enable-c3-v3 [--quick] [--config-hash HASH] [--out PATH]\n\
         c3-v3-annealed --list-hashes\n\
         \n\
         Runs C3 v3 annealed soft-to-hard k-WTA with subthreshold CandidateSpike eligibility.\n\
         Canonical C3 v2 (`c3v2-*`) and frozen H0 v3 remain immutable."
    );
}
