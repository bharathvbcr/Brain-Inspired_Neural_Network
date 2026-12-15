//! Unified Split-SHD continual learning suite CLI (`continual-suite`).
//!
//! **Opt-in only.** Gate G2 FAIL under `c1-118207fbc3eaba53` still stands.
//! Refuses to run unless `--enable-c2`, `--override-g2-for c2`, or
//! `BINN_OVERRIDE_G2_FOR=c2` is explicitly provided.
//!
//! ```bash
//! cargo run -p binn-lab --bin continual-suite -- --enable-c2 --quick
//! cargo run -p binn-lab --release --bin continual-suite -- --enable-c2 --out results/continual_suite.md
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{ContinualDataset, ContinualSuiteConfig, ContinualSuiteRunner};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut dataset = ContinualDataset::SplitShd;
    let mut shd_dir: Option<PathBuf> = None;
    let mut force_fixture = false;
    let mut n_seeds: Option<usize> = None;
    let mut master_seed: Option<u64> = None;
    let mut replay_capacity: Option<usize> = None;
    let mut out: Option<PathBuf> = None;
    let mut enable_c2 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--fixture" => force_fixture = true,
            "--enable-c2" => enable_c2 = true,
            "--override-g2-for" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--override-g2-for requires a value (expected: c2)");
                    return ExitCode::from(2);
                }
                if args[i].eq_ignore_ascii_case("c2") {
                    enable_c2 = true;
                } else {
                    eprintln!(
                        "--override-g2-for {} is not supported (only `c2` in this binary)",
                        args[i]
                    );
                    return ExitCode::from(2);
                }
            }
            "--dataset" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dataset requires `split-shd` or `synthetic`");
                    return ExitCode::from(2);
                }
                dataset = match args[i].as_str() {
                    "split-shd" => ContinualDataset::SplitShd,
                    "synthetic" => ContinualDataset::Synthetic,
                    other => {
                        eprintln!("unknown --dataset `{other}` (expected: split-shd | synthetic)");
                        return ExitCode::from(2);
                    }
                };
            }
            "--shd-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--shd-dir requires a directory path");
                    return ExitCode::from(2);
                }
                shd_dir = Some(PathBuf::from(&args[i]));
            }
            "--seeds" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--seeds requires an integer");
                    return ExitCode::from(2);
                }
                match args[i].parse::<usize>() {
                    Ok(n) if n > 0 => n_seeds = Some(n),
                    _ => {
                        eprintln!("invalid --seeds `{}`", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--seed" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--seed requires a u64");
                    return ExitCode::from(2);
                }
                let raw = args[i].trim_start_matches("0x");
                let parsed = if args[i].starts_with("0x") {
                    u64::from_str_radix(raw, 16)
                } else {
                    args[i].parse::<u64>()
                };
                match parsed {
                    Ok(s) => master_seed = Some(s),
                    Err(_) => {
                        eprintln!("invalid --seed `{}`", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--replay-capacity" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--replay-capacity requires an integer");
                    return ExitCode::from(2);
                }
                match args[i].parse::<usize>() {
                    Ok(cap) => replay_capacity = Some(cap),
                    Err(_) => {
                        eprintln!("invalid --replay-capacity `{}`", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                }
                out = Some(PathBuf::from(&args[i]));
            }
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown arg: {other}");
                print_help();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if env_override_c2() {
        enable_c2 = true;
    }

    if !enable_c2 {
        eprintln!(
            "continual-suite is blocked by the v8 G2 kill-gate (FAIL under c1-118207fbc3eaba53).\n\
             \n\
             This is an exploratory post-kill-gate branch. To run continual-suite you must\n\
             explicitly override the gate:\n\
             \n\
               cargo run -p binn-lab --bin continual-suite -- --enable-c2 [--quick]\n\
               cargo run -p binn-lab --bin continual-suite -- --override-g2-for c2 [--quick]\n\
               BINN_OVERRIDE_G2_FOR=c2 cargo run -p binn-lab --bin continual-suite -- [--quick]\n"
        );
        return ExitCode::from(2);
    }

    let mut config = match (dataset, quick) {
        (ContinualDataset::SplitShd, true) => ContinualSuiteConfig::quick_split_shd(),
        (ContinualDataset::SplitShd, false) => ContinualSuiteConfig::scientific_split_shd(),
        (ContinualDataset::Synthetic, _) => {
            let mut c = ContinualSuiteConfig::quick_synthetic();
            c.quick = quick;
            c
        }
    };
    if force_fixture {
        config.use_fixture = true;
    }
    if let Some(dir) = shd_dir {
        config.shd_dir = Some(dir);
    }
    if let Some(n) = n_seeds {
        config.n_seeds = n;
    }
    if let Some(s) = master_seed {
        config.master_seed = s;
    }
    if let Some(cap) = replay_capacity {
        config.replay_capacity = cap;
    }
    config.kill_gate_override = true;

    let mut runner = ContinualSuiteRunner::new();
    let report = match runner.run(&config) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("continual-suite error: {e}");
            return ExitCode::from(1);
        }
    };
    let md = ContinualSuiteRunner::render_results_markdown(&report, &config);

    if let Some(out_path) = out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(&out_path, &md) {
            eprintln!("failed to write {}: {e}", out_path.display());
            return ExitCode::from(1);
        }
    }

    print!("{md}");
    ExitCode::SUCCESS
}

fn env_override_c2() -> bool {
    match env::var("BINN_OVERRIDE_G2_FOR") {
        Ok(v) => v.split(',').any(|p| p.trim().eq_ignore_ascii_case("c2")),
        Err(_) => false,
    }
}

fn print_help() {
    eprintln!(
        "Usage: continual-suite --enable-c2 [--quick] [--dataset split-shd|synthetic] \\\n\
         \t[--shd-dir DIR] [--fixture] [--seeds N] [--seed U64] [--replay-capacity N] [--out PATH]\n\
         \n\
         Kill-gate override (required; pick one):\n\
           --enable-c2\n\
           --override-g2-for c2\n\
           BINN_OVERRIDE_G2_FOR=c2\n"
    );
}
