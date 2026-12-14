//! Unified neuromorphic calibration and local-vs-BPTT benchmark CLI across
//! SHD, N-MNIST, and DVS128 Gesture.
//!
//! Examples:
//! ```text
//! cargo run --locked -p binn-lab --bin neuromorphic-benchmark -- \
//!   --dataset all --mode full --fixture --out /tmp/neuromorphic_report.md
//! ```

use std::path::PathBuf;

use binn_lab::{
    write_report, DatasetId, InstrumentRegistry, NeuromorphicBenchmarkConfig, NeuromorphicRunner,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunMode {
    Calibrate,
    Benchmark,
    Full,
}

fn main() {
    if let Err(err) = run(std::env::args().skip(1).collect()) {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}

fn run(argv: Vec<String>) -> Result<(), String> {
    let mut datasets: Vec<DatasetId> = DatasetId::ALL.to_vec();
    let mut mode = RunMode::Full;
    let mut use_fixture = true;
    let mut data_dir: Option<PathBuf> = None;
    let mut n_seeds: Option<usize> = None;
    let mut epochs: Option<usize> = None;
    let mut hidden: Option<usize> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--dataset" => {
                i += 1;
                let val = argv.get(i).ok_or("--dataset needs value")?;
                datasets = if val.eq_ignore_ascii_case("all") {
                    DatasetId::ALL.to_vec()
                } else {
                    vec![DatasetId::from_str_id(val)?]
                };
            }
            "--mode" => {
                i += 1;
                let val = argv.get(i).ok_or("--mode needs value")?;
                mode = match val.to_ascii_lowercase().as_str() {
                    "calibrate" | "calibration" => RunMode::Calibrate,
                    "benchmark" => RunMode::Benchmark,
                    "full" => RunMode::Full,
                    other => {
                        return Err(format!(
                            "unknown --mode `{other}` (expected calibrate, benchmark, or full)"
                        ));
                    }
                };
            }
            "--fixture" => use_fixture = true,
            "--no-fixture" => use_fixture = false,
            "--data-dir" => {
                i += 1;
                data_dir = Some(PathBuf::from(argv.get(i).ok_or("--data-dir needs value")?));
                use_fixture = false;
            }
            "--seeds" => {
                i += 1;
                n_seeds = Some(
                    argv.get(i)
                        .ok_or("--seeds needs value")?
                        .parse()
                        .map_err(|e| format!("--seeds: {e}"))?,
                );
            }
            "--epochs" => {
                i += 1;
                epochs = Some(
                    argv.get(i)
                        .ok_or("--epochs needs value")?
                        .parse()
                        .map_err(|e| format!("--epochs: {e}"))?,
                );
            }
            "--hidden" => {
                i += 1;
                hidden = Some(
                    argv.get(i)
                        .ok_or("--hidden needs value")?
                        .parse()
                        .map_err(|e| format!("--hidden: {e}"))?,
                );
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(argv.get(i).ok_or("--out needs value")?));
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    let runner = NeuromorphicRunner::new();
    let mut registry = InstrumentRegistry::new();
    let mut combined_report = String::new();

    for dataset in datasets {
        let mut cfg = NeuromorphicBenchmarkConfig::smoke_fixture(dataset);
        cfg.use_fixture = use_fixture;
        cfg.data_dir = data_dir.clone();
        if let Some(s) = n_seeds {
            cfg.n_seeds = s;
        }
        if let Some(e) = epochs {
            cfg.epochs = e;
        }
        if let Some(h) = hidden {
            cfg.hidden = h;
        }

        match mode {
            RunMode::Calibrate => {
                let cal = runner.run_calibration(&cfg, &mut registry)?;
                combined_report.push_str(&format!(
                    "# Calibration Report — {}\n\n\
                     - **Config hash:** `{}`\n\
                     - **Fixture:** `{}`\n\
                     - **Fingerprint:** `0x{:016x}`\n\
                     - **Forward/Gradient parity:** `passed={}` (`max_abs_grad_diff={:.6}`)\n\
                     - **BPTT seed accuracies:** `{:?}` (floor `{:.2}`)\n\
                     - **Instrument state:** `{:?}`\n\
                     - **GC7 log lines:** `{}`\n\n",
                    dataset.display_name(),
                    cal.config_hash,
                    cal.fixture,
                    cal.data_fingerprint,
                    cal.parity.passed,
                    cal.parity.max_abs_grad_diff,
                    cal.checklist.clean_bptt_seed_accuracies,
                    dataset.calibration_floor(),
                    cal.state,
                    cal.gc7_logs.len()
                ));
            }
            RunMode::Benchmark => {
                let report = runner.run_matrix(&cfg, &registry, None, false)?;
                combined_report.push_str(&report.to_markdown());
                combined_report.push('\n');
            }
            RunMode::Full => {
                let cal = runner.run_calibration(&cfg, &mut registry)?;
                let report = runner.run_matrix(&cfg, &registry, Some(cal), use_fixture)?;
                combined_report.push_str(&report.to_markdown());
                combined_report.push('\n');
            }
        }
    }

    if let Some(ref path) = out_path {
        write_report(path, &combined_report)?;
        println!("wrote report to {}", path.display());
    } else {
        print!("{combined_report}");
    }
    Ok(())
}

fn print_help() {
    eprintln!(
        "neuromorphic-benchmark — multi-dataset calibration & local-vs-BPTT harness\n\n\
         Options:\n\
           --dataset NAME      shd | nmnist | dvs-gesture | all (default: all)\n\
           --mode MODE         calibrate | benchmark | full (default: full)\n\
           --fixture           use tracked CI smoke fixtures (default)\n\
           --data-dir DIR      use non-fixture BINNEVT1 cache directory\n\
           --seeds N           number of seeds (default: 3)\n\
           --epochs N          training epochs per seed (default: 4)\n\
           --hidden N          hidden layer width (default: 24)\n\
           --out PATH          write Markdown report to PATH\n"
    );
}
