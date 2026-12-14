//! Preregistered benchmark binary for Predictive E-prop and StochEP on
//! recurrent ALIF (`rec+alif`) networks.
//!
//! Compares `PredictiveEprop`, `StochEP`, `ShdDfa`, `EpropCeiling`, and
//! `MatchedArm::REC_ALIF` BPTT under matched parameter counts, shared
//! hyperparameter grid tuning, honest F5 `WorkCounters` / `RunLog` accounting,
//! GC7 `activity_sparsity` logging for both free and nudged phases,
//! `ReadoutAudit` diagnostics, shuffled-label control, and preregistered kill
//! gates.
//!
//! Kill-gate failures emit a valid negative report and exit cleanly (`0`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::{default_shd_dir, load_fixture, load_shd_split_capped};
use binn_lab::runner_recurrent_local::{
    RecurrentLocalConfig, RecurrentLocalRunner, REQUIRED_FINAL_SEEDS,
};
use binn_lab::{shd_sample_to_example, write_report};
use binn_learn::ShdExample;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut hidden: Option<usize> = None;
    let mut epochs: Option<usize> = None;
    let mut pilot_seeds: Option<usize> = None;
    let mut final_seeds: Option<usize> = None;
    let mut max_train: Option<usize> = Some(2000);
    let mut max_test: Option<usize> = Some(500);
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--full" => {
                max_train = None;
                max_test = None;
            }
            "--hidden" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(h) if h >= 1 => hidden = Some(h),
                    _ => {
                        eprintln!("--hidden requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--epochs" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(e) if e >= 1 => epochs = Some(e),
                    _ => {
                        eprintln!("--epochs requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--pilot-seeds" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n >= 1 => pilot_seeds = Some(n),
                    _ => {
                        eprintln!("--pilot-seeds requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--final-seeds" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n >= 1 => final_seeds = Some(n),
                    _ => {
                        eprintln!("--final-seeds requires a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--out" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                out_path = Some(PathBuf::from(p));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cargo run --release -p binn-lab --bin recurrent-local-rules -- \\\n\
                     \x20 [--quick] [--full] [--hidden N] [--epochs N] [--pilot-seeds N] [--final-seeds N] [--out PATH]\n\n\
                     --quick          fixture-scale smoke run (fast verification)\n\
                     --full           uncapped official SHD splits (8156/2264)\n\
                     --hidden N       hidden layer size (default: 32 quick, 128 full)\n\
                     --epochs N       training epochs per arm\n\
                     --pilot-seeds N  pilot seeds for shared hyperparameter grid (default: 2 quick, 5 full)\n\
                     --final-seeds N  final seeds (default: 3 quick, {} full)\n\
                     --out PATH       write Markdown report to PATH",
                    REQUIRED_FINAL_SEEDS
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let (train, test, n_classes, dataset_label): (Vec<ShdExample>, Vec<ShdExample>, usize, String) =
        if quick {
            let split = match load_fixture() {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("recurrent-local-rules: failed to load SHD fixture: {err}");
                    return ExitCode::from(1);
                }
            };
            let tr: Vec<ShdExample> = split.train.iter().map(shd_sample_to_example).collect();
            let te: Vec<ShdExample> = split.test.iter().map(shd_sample_to_example).collect();
            let nc = split.n_classes;
            (
                tr,
                te,
                nc,
                format!(
                    "SHD fixture (--quick, train={}, test={})",
                    split.train.len(),
                    split.test.len()
                ),
            )
        } else {
            let dir = default_shd_dir();
            let split = match load_shd_split_capped(&dir, max_train, max_test) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!(
                        "recurrent-local-rules: SHD dataset not available at {}: {err}\n\
                         Refusing to silently fall back to fixture outside --quick.",
                        dir.display()
                    );
                    return ExitCode::from(1);
                }
            };
            let tr: Vec<ShdExample> = split.train.iter().map(shd_sample_to_example).collect();
            let te: Vec<ShdExample> = split.test.iter().map(shd_sample_to_example).collect();
            let nc = split.n_classes;
            (
                tr,
                te,
                nc,
                format!(
                    "SHD ({}, train={}, test={})",
                    dir.display(),
                    split.train.len(),
                    split.test.len()
                ),
            )
        };

    let mut cfg = if quick {
        RecurrentLocalConfig::quick(hidden.unwrap_or(32), n_classes)
    } else {
        RecurrentLocalConfig::full(hidden.unwrap_or(128), n_classes)
    };
    cfg.dataset_label = dataset_label;
    if let Some(e) = epochs {
        cfg.epochs = e;
    }
    if let Some(p) = pilot_seeds {
        cfg.pilot_seeds = p;
    }
    if let Some(f) = final_seeds {
        cfg.final_seeds = f;
    }

    let runner = RecurrentLocalRunner::new(cfg);
    let report = runner.run(&train, &test);
    let markdown = report.render_markdown();

    if let Some(path) = out_path {
        if let Err(err) = write_report(&path, &markdown) {
            eprintln!("recurrent-local-rules: failed to write report: {err}");
            return ExitCode::from(1);
        }
        println!("Report written to {}", path.display());
    } else {
        println!("{markdown}");
    }

    // Kill-gate failures emit a valid negative report and exit cleanly.
    ExitCode::SUCCESS
}
