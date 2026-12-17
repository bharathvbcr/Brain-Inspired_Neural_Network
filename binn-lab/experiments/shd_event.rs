//! CLI entrypoint for the native event-driven SHD runner (`binn_engine::Engine`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{write_report, ShdEventConfig, ShdEventRunner};

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("shd-event: {err}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut cfg = ShdEventConfig::quick();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => {
                cfg = ShdEventConfig::quick();
            }
            "--train-events" => {
                i += 1;
                let p = args.get(i).ok_or("missing path for --train-events")?;
                cfg.train_events_path = Some(PathBuf::from(p));
                cfg.use_fixture = false;
            }
            "--test-events" => {
                i += 1;
                let p = args.get(i).ok_or("missing path for --test-events")?;
                cfg.test_events_path = Some(PathBuf::from(p));
                cfg.use_fixture = false;
            }
            "--max-train" => {
                i += 1;
                cfg.max_train = args
                    .get(i)
                    .ok_or("missing value for --max-train")?
                    .parse()
                    .map_err(|_| "invalid --max-train")?;
            }
            "--max-test" => {
                i += 1;
                cfg.max_test = args
                    .get(i)
                    .ok_or("missing value for --max-test")?
                    .parse()
                    .map_err(|_| "invalid --max-test")?;
            }
            "--out" => {
                i += 1;
                let p = args.get(i).ok_or("missing path for --out")?;
                out_path = Some(PathBuf::from(p));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let mut runner = ShdEventRunner::new();
    let report = runner.run(&cfg)?;
    let md = ShdEventRunner::render_markdown(&report, &cfg);
    println!("{md}");
    if let Some(path) = out_path {
        write_report(&path, &md)?;
    }
    Ok(())
}
