//! Preregistered kill-gate CLI for local three-factor discrete delay plasticity.
//!
//! Runs three arms (`local-delay-plasticity`, `fixed-delay1-local`,
//! `matched-gradient-reference`) across >= 5 ChaCha12 seeds on
//! `TemporalOrderSplit` (default) or `SHDEVT1` caches, logging GC7 activity
//! sparsity and disjoint `EngineWorkCounters`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{write_report, DelayDataset, DelayPlasticityConfig, DelayPlasticityRunner};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("delay-plasticity: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let mut dataset = "temporal-order".to_string();
    let mut difficulty_idx: usize = 0;
    let mut seeds: Option<usize> = None;
    let mut epochs: Option<usize> = None;
    let mut shd_train = PathBuf::from("data/shd/fixture/train.bin");
    let mut shd_test = PathBuf::from("data/shd/fixture/test.bin");
    let mut out: Option<PathBuf> = None;
    let mut expected_hash: Option<String> = None;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dataset" => {
                i += 1;
                dataset = args
                    .get(i)
                    .ok_or_else(|| "--dataset requires temporal-order or shd".to_string())?
                    .clone();
            }
            "--difficulty" => {
                i += 1;
                difficulty_idx = args
                    .get(i)
                    .ok_or_else(|| "--difficulty requires 0..=3".to_string())?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --difficulty: {e}"))?;
            }
            "--seeds" => {
                i += 1;
                seeds = Some(
                    args.get(i)
                        .ok_or_else(|| "--seeds requires a positive integer".to_string())?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --seeds: {e}"))?,
                );
            }
            "--epochs" => {
                i += 1;
                epochs = Some(
                    args.get(i)
                        .ok_or_else(|| "--epochs requires a positive integer".to_string())?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --epochs: {e}"))?,
                );
            }
            "--shd-train" => {
                i += 1;
                shd_train = PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--shd-train requires a path".to_string())?,
                );
            }
            "--shd-test" => {
                i += 1;
                shd_test = PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--shd-test requires a path".to_string())?,
                );
            }
            "--config-hash" => {
                i += 1;
                expected_hash = Some(
                    args.get(i)
                        .ok_or_else(|| "--config-hash requires a hash".to_string())?
                        .clone(),
                );
            }
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                ));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: delay-plasticity [--dataset temporal-order|shd] [--difficulty 0..3] \
                     [--seeds N] [--epochs E] [--shd-train PATH] [--shd-test PATH] \
                     [--config-hash HASH] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }

    let mut cfg = match dataset.as_str() {
        "temporal-order" => {
            let mut c = DelayPlasticityConfig::temporal_order_pilot();
            c.dataset = DelayDataset::TemporalOrder { difficulty_idx };
            c
        }
        "shd" => DelayPlasticityConfig::shd_pilot(),
        other => return Err(format!("unsupported --dataset {other}")),
    };
    if let Some(n) = seeds {
        cfg.n_seeds = n;
    }
    if let Some(e) = epochs {
        cfg.epochs = e;
    }

    let actual_hash = cfg.config_hash();
    if let Some(req) = expected_hash {
        if req != actual_hash {
            return Err(format!(
                "config hash mismatch: requested {req}, expected {actual_hash}"
            ));
        }
    }

    let report = match cfg.dataset {
        DelayDataset::TemporalOrder { .. } => DelayPlasticityRunner::run_temporal_order(&cfg)?,
        DelayDataset::Shd => DelayPlasticityRunner::run_shd(&cfg, &shd_train, &shd_test)?,
    };

    let md = report.to_markdown();
    println!("{md}");
    if let Some(path) = out {
        write_report(&path, &md)?;
    }
    Ok(())
}
