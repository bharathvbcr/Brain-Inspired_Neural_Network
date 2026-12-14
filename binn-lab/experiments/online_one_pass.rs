//! Single-pass online streaming benchmark binary (`online-one-pass`).
//!
//! Streams each example once (`epochs = 1`, `batch_size = 1`), predicts before
//! updating, logs GC7 `activity_sparsity` and disjoint `WorkCounters`, audits
//! every arm with [`ReadoutAudit`], and prints automated [`Verdict::evaluate`]
//! verdicts.

use std::env;
use std::path::PathBuf;

use binn_lab::guards::ReadoutAudit;
use binn_lab::logging::write_report;
use binn_lab::online_bench_config::{OnlineDatasetSource, OnlineOnePassConfig};
use binn_lab::runner_online_bench::run_online_one_pass;

fn parse_args() -> Result<(OnlineOnePassConfig, Option<PathBuf>), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let mut cfg = if quick {
        OnlineOnePassConfig::quick()
    } else {
        OnlineOnePassConfig::scientific()
    };
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => {}
            "--help" | "-h" => {
                println!(
                    "Usage: online-one-pass [--quick] [--seeds N] [--hidden H] \
                     [--dataset <shd-dir|temporal-order|synthetic>] [--out <path>]"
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
            "--dataset" => {
                i += 1;
                let v = args.get(i).ok_or("--dataset requires a value")?;
                cfg.dataset = match v.as_str() {
                    "synthetic" => OnlineDatasetSource::SyntheticFixture,
                    "temporal-order" => OnlineDatasetSource::TemporalOrderAccessible,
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
    let report = run_online_one_pass(&cfg)?;
    let _audits: Vec<&ReadoutAudit> = report.arms.iter().map(|a| &a.audit).collect();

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
