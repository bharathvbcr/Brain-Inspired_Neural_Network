//! Event-driven binary-spike compositional credit-depth CLI (`c3-binary-spike`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{C3BinarySpikeArm, C3BinarySpikeConfig, C3BinarySpikeRunner, ReadoutAudit};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut enabled = false;
    let mut list_hashes = false;
    let mut only_depth: Option<usize> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--list-hashes" => list_hashes = true,
            "--enable-c3-binary-spike" => enabled = true,
            "--override-g2-for" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("--override-g2-for requires c3-binary-spike");
                    return ExitCode::from(2);
                };
                if value == "c3-binary-spike" {
                    enabled = true;
                } else {
                    eprintln!("expected --override-g2-for c3-binary-spike");
                    return ExitCode::from(2);
                }
            }
            "--depth" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("--depth requires a positive integer");
                    return ExitCode::from(2);
                };
                match value.parse::<usize>() {
                    Ok(d) if d >= 1 => only_depth = Some(d),
                    _ => {
                        eprintln!("invalid --depth value: {value}");
                        return ExitCode::from(2);
                    }
                }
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
        for preset in C3BinarySpikeConfig::known_presets() {
            println!(
                "{}",
                if preset.quick {
                    "PILOT/development [c3bs-*]"
                } else {
                    "SCIENTIFIC/locked-12-seed [c3bs-*]"
                }
            );
            for arm in C3BinarySpikeArm::ALL {
                println!("  {} {}", arm.as_str(), preset.hash_string_for_arm(arm));
            }
        }
        return ExitCode::SUCCESS;
    }

    if env::var("BINN_OVERRIDE_G2_FOR")
        .map(|v| v.trim() == "c3-binary-spike")
        .unwrap_or(false)
    {
        enabled = true;
    }

    if !enabled {
        eprintln!(
            "c3-binary-spike is an exploratory post-G2 protocol. Explicitly acknowledge\n\
             the unchanged kill-gate with --enable-c3-binary-spike,\n\
             --override-g2-for c3-binary-spike, or BINN_OVERRIDE_G2_FOR=c3-binary-spike."
        );
        return ExitCode::from(2);
    }

    let mut config = if quick {
        C3BinarySpikeConfig::quick()
    } else {
        C3BinarySpikeConfig::scientific()
    };
    config.kill_gate_override = true;
    if let Some(d) = only_depth {
        config.min_depth = d;
        config.max_depth = d;
    }

    // Ensure ReadoutAudit is referenced for readout_audit_coverage transparency;
    // the actual per-seed audits run inside C3BinarySpikeRunner::run.
    let _ = ReadoutAudit::markdown_header();

    println!(
        "C3 binary-spike schedule={} seeds={} depths={}..={} hidden_width={}",
        if config.quick { "PILOT" } else { "SCIENTIFIC" },
        config.n_seeds,
        config.min_depth,
        config.max_depth,
        config.hidden_width
    );

    let mut runner = C3BinarySpikeRunner::new();
    let report = runner.run(&config);
    let md = C3BinarySpikeRunner::render_markdown(&report, &config);

    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(err) = fs::create_dir_all(parent) {
                    eprintln!("failed to create directory {}: {err}", parent.display());
                    return ExitCode::from(1);
                }
            }
        }
        if let Err(err) = fs::write(&path, &md) {
            eprintln!("failed to write {}: {err}", path.display());
            return ExitCode::from(1);
        }
        println!("wrote report to {}", path.display());
    } else {
        println!("{md}");
    }

    ExitCode::SUCCESS
}

fn print_help() {
    println!(
        "Usage: c3-binary-spike [OPTIONS]\n\
         \n\
         Options:\n\
         \x20 --enable-c3-binary-spike          Acknowledge post-G2 override\n\
         \x20 --override-g2-for c3-binary-spike Same as above\n\
         \x20 --quick                           Run 3-seed pilot schedule\n\
         \x20 --list-hashes                     Print known c3bs-* hashes\n\
         \x20 --out <PATH>                      Write markdown report to PATH\n\
         \x20 -h, --help                        Print this help"
    );
}
