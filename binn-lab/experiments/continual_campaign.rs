//! Multi-dataset Split-SHD and Split-N-MNIST continual learning campaign CLI.
//!
//! **Opt-in only.** Gate G2 FAIL under `c1-118207fbc3eaba53` still stands.
//! Requires `--enable-c2`, `--override-g2-for c2`, or `BINN_OVERRIDE_G2_FOR=c2`.
//!
//! ```bash
//! cargo run --release -p binn-lab --bin continual-campaign -- \
//!   --enable-c2 --quick --track all
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::ContinualTrack;
use binn_lab::{
    render_campaign_markdown, run_continual_campaign, ContinualCampaignConfig,
    CONTINUAL_CAMPAIGN_PROTOCOL_VERSION,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut enable_c2 = env_override_c2();
    let mut quick = false;
    let mut track_arg = String::from("all");
    let mut seeds_override: Option<usize> = None;
    let mut shd_dir: Option<PathBuf> = None;
    let mut nmnist_dir: Option<PathBuf> = None;
    let mut out_jsonl: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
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
                        "--override-g2-for {} is not supported (expected `c2`)",
                        args[i]
                    );
                    return ExitCode::from(2);
                }
            }
            "--quick" => quick = true,
            "--track" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--track requires a value (synthetic|shd|nmnist|all)");
                    return ExitCode::from(2);
                }
                track_arg = args[i].clone();
            }
            "--seeds" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--seeds requires a positive integer");
                    return ExitCode::from(2);
                }
                match args[i].parse::<usize>() {
                    Ok(n) if n > 0 => seeds_override = Some(n),
                    _ => {
                        eprintln!("invalid --seeds value: {}", args[i]);
                        return ExitCode::from(2);
                    }
                }
            }
            "--shd-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--shd-dir requires a path");
                    return ExitCode::from(2);
                }
                shd_dir = Some(PathBuf::from(&args[i]));
            }
            "--nmnist-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--nmnist-dir requires a path");
                    return ExitCode::from(2);
                }
                nmnist_dir = Some(PathBuf::from(&args[i]));
            }
            "--out-jsonl" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--out-jsonl requires a path");
                    return ExitCode::from(2);
                }
                out_jsonl = Some(PathBuf::from(&args[i]));
            }
            "--out-md" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--out-md requires a path");
                    return ExitCode::from(2);
                }
                out_md = Some(PathBuf::from(&args[i]));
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

    if !enable_c2 {
        eprintln!(
            "continual-campaign is blocked by the v8 G2 kill-gate (FAIL under c1-118207fbc3eaba53).\n\
             \n\
             To run continual-campaign you must explicitly override the gate:\n\
               cargo run --release -p binn-lab --bin continual-campaign -- --enable-c2 --quick --track all\n\
               cargo run --release -p binn-lab --bin continual-campaign -- --override-g2-for c2 --quick --track all"
        );
        return ExitCode::from(2);
    }

    let tracks = match track_arg.to_ascii_lowercase().as_str() {
        "synthetic" => vec![ContinualTrack::Synthetic],
        "shd" | "split-shd" => vec![ContinualTrack::SplitShd],
        "nmnist" | "split-nmnist" => vec![ContinualTrack::SplitNmnist],
        "all" => vec![
            ContinualTrack::Synthetic,
            ContinualTrack::SplitShd,
            ContinualTrack::SplitNmnist,
        ],
        other => {
            eprintln!("unknown --track `{other}` (expected: synthetic|shd|nmnist|all)");
            return ExitCode::from(2);
        }
    };

    let mut cfg = if quick {
        ContinualCampaignConfig::quick(tracks)
    } else {
        ContinualCampaignConfig::scientific(tracks)
    };
    if let Some(n) = seeds_override {
        cfg.c2.n_seeds = n;
    }
    cfg.shd_dir = shd_dir;
    cfg.nmnist_dir = nmnist_dir;
    cfg.c2.kill_gate_override = true;

    println!("continual-campaign config_hash: {}", cfg.hash_string());
    println!("c2_config_hash: {}", cfg.c2.hash_string());
    println!("protocol_version: {CONTINUAL_CAMPAIGN_PROTOCOL_VERSION}");
    println!("WARNING: kill-gate override active — G2 FAIL (c1-118207fbc3eaba53) still stands");

    let report = run_continual_campaign(&cfg);
    let jsonl = report.to_jsonl();
    let md = render_campaign_markdown(&report, &cfg);

    let default_stem = if quick {
        "results/continual_campaign_quick"
    } else {
        "results/continual_campaign"
    };
    let jsonl_path = out_jsonl.unwrap_or_else(|| PathBuf::from(format!("{default_stem}.jsonl")));
    let md_path = out_md.unwrap_or_else(|| PathBuf::from(format!("{default_stem}.md")));

    for (path, content) in [(&jsonl_path, &jsonl), (&md_path, &md)] {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(path, content) {
            eprintln!("failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
    }

    println!("wrote JSONL: {}", jsonl_path.display());
    println!("wrote report: {}", md_path.display());
    println!("cells emitted: {}", report.cells.len());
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
        "Usage: continual-campaign --enable-c2 [--quick] [--track synthetic|shd|nmnist|all]\n\
         \t[--seeds N] [--shd-dir DIR] [--nmnist-dir DIR] [--out-jsonl PATH] [--out-md PATH]\n\
         \n\
         Kill-gate override (required; pick one):\n\
           --enable-c2\n\
           --override-g2-for c2\n\
           BINN_OVERRIDE_G2_FOR=c2"
    );
}
