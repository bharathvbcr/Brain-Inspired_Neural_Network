//! Protocol v4.3 wake-sleep local credit replay and shared-parameter D4
//! continual-shift benchmark entrypoint.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{C3V43Arm, C3V43Config, C3V43Runner, ContinualShiftKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunMode {
    All,
    Depth,
    Shift,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut list_hashes = false;
    let mut mode = RunMode::All;
    let mut shift_kind: Option<ContinualShiftKind> = None;
    let mut hash: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--list-hashes" => list_hashes = true,
            "--mode" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--mode requires one of: all, depth, shift");
                    return ExitCode::from(2);
                };
                mode = match val.as_str() {
                    "all" => RunMode::All,
                    "depth" => RunMode::Depth,
                    "shift" => RunMode::Shift,
                    other => {
                        eprintln!("unknown --mode `{other}` (expected all|depth|shift)");
                        return ExitCode::from(2);
                    }
                };
            }
            "--shift-kind" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--shift-kind requires one of: remap, perm");
                    return ExitCode::from(2);
                };
                match ContinualShiftKind::parse(val) {
                    Some(k) => shift_kind = Some(k),
                    None => {
                        eprintln!(
                            "unknown --shift-kind `{val}` (expected remap|d4-table-remap|perm|readout-permutation)"
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            "--config-hash" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--config-hash requires a hash value");
                    return ExitCode::from(2);
                };
                hash = Some(val.clone());
            }
            "--out-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out-dir requires a directory path");
                    return ExitCode::from(2);
                };
                out_dir = Some(PathBuf::from(val));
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
        for preset in C3V43Config::known_presets() {
            println!(
                "{} [shift={}] suite={}",
                if preset.quick {
                    "PILOT/quick"
                } else {
                    "SCIENTIFIC/12-seed"
                },
                preset.shift_kind.as_str(),
                preset.suite_hash_string()
            );
            for arm in C3V43Arm::ALL {
                println!("  {} {}", arm.as_str(), preset.hash_string_for_arm(arm));
            }
        }
        return ExitCode::SUCCESS;
    }

    let mut config = if let Some(ref h) = hash {
        match C3V43Config::from_hash(h) {
            Some((cfg, _arm)) => cfg,
            None => {
                eprintln!("unknown Protocol v4.3 config hash `{h}`; run --list-hashes");
                return ExitCode::from(2);
            }
        }
    } else if quick {
        C3V43Config::quick()
    } else {
        C3V43Config::scientific()
    };

    if let Some(kind) = shift_kind {
        config.shift_kind = kind;
    }

    println!(
        "Protocol v4.3 schedule={} seeds={} depths={:?} shift={} suite_hash={}",
        if config.quick { "PILOT" } else { "SCIENTIFIC" },
        config.n_seeds,
        config.depths,
        config.shift_kind.as_str(),
        config.suite_hash_string()
    );
    for arm in C3V43Arm::ALL {
        println!(
            "  {} hash={}",
            arm.as_str(),
            config.hash_string_for_arm(arm)
        );
    }

    let runner = C3V43Runner::new();
    let report = match mode {
        RunMode::All => runner.run_all(&config),
        RunMode::Depth => runner.run_depth_suite(&config),
        RunMode::Shift => {
            let shift = runner.run_continual_shift(&config);
            binn_lab::C3V43Report {
                protocol_version: binn_lab::C3_V4_3_PROTOCOL_VERSION,
                schedule: if config.quick || config.n_seeds < config.scientific_n_seeds {
                    binn_lab::C3V43Schedule::Pilot
                } else {
                    binn_lab::C3V43Schedule::Scientific
                },
                suite_hash: config.suite_hash_string(),
                depth_results: Vec::new(),
                arm_summaries: Vec::new(),
                continual_shift: Some(shift),
            }
        }
    };

    let markdown = C3V43Runner::render_markdown(&report, &config);
    let csv = C3V43Runner::render_csv(&report);
    let json = C3V43Runner::render_json(&report, &config);

    println!("\n{markdown}");

    if let Some(dir) = out_dir {
        if let Err(err) = fs::create_dir_all(&dir) {
            eprintln!("failed to create {}: {err}", dir.display());
            return ExitCode::from(1);
        }
        let md_path = dir.join("summary.md");
        let csv_path = dir.join("results.csv");
        let json_path = dir.join("summary.json");
        for (path, content) in [
            (&md_path, &markdown),
            (&csv_path, &csv),
            (&json_path, &json),
        ] {
            if let Err(err) = fs::write(path, content) {
                eprintln!("failed to write {}: {err}", path.display());
                return ExitCode::from(1);
            }
        }
        println!("Wrote deterministic artifacts to {}", dir.display());
    }

    ExitCode::SUCCESS
}

fn print_help() {
    eprintln!(
        "Usage: c3-wake-sleep-replay [--quick] [--mode all|depth|shift] \
         [--shift-kind remap|perm] [--config-hash HASH] [--out-dir DIR]\n\
         c3-wake-sleep-replay --list-hashes\n\
         \n\
         Runs Protocol v4.3A wake-sleep local credit replay on C3 (D=1..=6) and\n\
         the shared-parameter D4 continual-shift benchmark."
    );
}
