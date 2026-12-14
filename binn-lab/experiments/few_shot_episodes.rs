//! N-way K-shot episodic few-shot benchmark binary (`few-shot-episodes`).
//!
//! Samples deterministic N-way K-shot support/query episodes over unseen
//! meta-test classes, adapts `ThreeFactor`, nearest-centroid `ProtoNet`, and
//! K-shot online-BPTT, audits every arm with [`ReadoutAudit`], emits GC7
//! `activity_sparsity` + `WorkCounters`, and prints [`Verdict::evaluate`]
//! verdicts.

use std::env;
use std::path::PathBuf;

use binn_lab::guards::ReadoutAudit;
use binn_lab::logging::write_report;
use binn_lab::online_bench_config::{FewShotBenchConfig, OnlineDatasetSource};
use binn_lab::runner_online_bench::run_few_shot_episodes;

fn parse_args() -> Result<(FewShotBenchConfig, Option<PathBuf>), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let mut cfg = if quick {
        FewShotBenchConfig::quick()
    } else {
        FewShotBenchConfig::scientific()
    };
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => {}
            "--help" | "-h" => {
                println!(
                    "Usage: few-shot-episodes [--quick] [--seeds N] [--hidden H] \
                     [--n-way N] [--k-shot K] [--episodes E] [--dataset <shd-dir|synthetic>] [--out <path>]"
                );
                std::process::exit(0);
            }
            "--seeds" => {
                i += 1;
                let v = args.get(i).ok_or("--seeds requires a value")?;
                cfg.n_seeds = v.parse().map_err(|_| format!("invalid --seeds: {v}"))?;
            }
            "--hidden" => {
                i += 1;
                let v = args.get(i).ok_or("--hidden requires a value")?;
                cfg.hidden = v.parse().map_err(|_| format!("invalid --hidden: {v}"))?;
            }
            "--n-way" => {
                i += 1;
                let v = args.get(i).ok_or("--n-way requires a value")?;
                cfg.n_way = v.parse().map_err(|_| format!("invalid --n-way: {v}"))?;
            }
            "--k-shot" => {
                i += 1;
                let v = args.get(i).ok_or("--k-shot requires a value")?;
                let k: usize = v.parse().map_err(|_| format!("invalid --k-shot: {v}"))?;
                cfg.k_shots = vec![k];
            }
            "--episodes" => {
                i += 1;
                let v = args.get(i).ok_or("--episodes requires a value")?;
                cfg.n_episodes = v.parse().map_err(|_| format!("invalid --episodes: {v}"))?;
            }
            "--dataset" => {
                i += 1;
                let v = args.get(i).ok_or("--dataset requires a value")?;
                cfg.dataset = match v.as_str() {
                    "synthetic" => OnlineDatasetSource::SyntheticFixture,
                    other => OnlineDatasetSource::ShdDir(PathBuf::from(other)),
                };
            }
            "--out" => {
                i += 1;
                let v = args.get(i).ok_or("--out requires a path")?;
                out_path = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    Ok((cfg, out_path))
}

fn main() -> Result<(), String> {
    let (cfg, out_path) = parse_args()?;
    let report = run_few_shot_episodes(&cfg)?;
    let _audits: Vec<&ReadoutAudit> = report
        .blocks
        .iter()
        .flat_map(|b| b.arms.iter().map(|a| &a.audit))
        .collect();

    let markdown = report.render_markdown();
    if let Some(path) = out_path {
        write_report(&path, &markdown)?;
    }

    println!("{markdown}");
    println!("## Structured Run Logs (GC7)");
    for line in &report.run_logs {
        println!("{line}");
    }
    Ok(())
}
