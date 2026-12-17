//! Standalone `binn-verdict` CLI binary for grading unified `SeedMetricRecord`
//! JSONL logs (and legacy `shd-cal-cell-v1` directories) against preregistered
//! `.gate` specifications.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::logging::write_report;
use binn_lab::verdict::{
    evaluate_gate, load_records_from_path, render_jsonl, render_markdown, GateSpec, OverallVerdict,
};

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(verdict) => match verdict {
            OverallVerdict::Pass | OverallVerdict::Pilot => ExitCode::SUCCESS,
            OverallVerdict::Fail | OverallVerdict::NotEvaluable => ExitCode::from(1),
        },
        Err(err) => {
            eprintln!("binn-verdict: {err}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<OverallVerdict, String> {
    let mut log_path: Option<PathBuf> = None;
    let mut gate_path: Option<PathBuf> = None;
    let mut plan_path: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;
    let mut out_jsonl: Option<PathBuf> = None;
    let mut format = "md".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--log" => {
                i += 1;
                log_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--log requires a path".to_string())?,
                ));
            }
            "--gate" => {
                i += 1;
                gate_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--gate requires a path".to_string())?,
                ));
            }
            "--plan" => {
                i += 1;
                plan_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--plan requires a path".to_string())?,
                ));
            }
            "--out-md" => {
                i += 1;
                out_md = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out-md requires a path".to_string())?,
                ));
            }
            "--out-jsonl" => {
                i += 1;
                out_jsonl = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out-jsonl requires a path".to_string())?,
                ));
            }
            "--format" => {
                i += 1;
                format = args
                    .get(i)
                    .ok_or_else(|| "--format requires md|jsonl|both".to_string())?
                    .to_ascii_lowercase();
            }
            "-h" | "--help" => {
                print_help();
                return Ok(OverallVerdict::Pass);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let log_path = log_path.ok_or_else(|| "missing required --log <PATH>".to_string())?;
    let gate_path = gate_path.ok_or_else(|| "missing required --gate <PATH>".to_string())?;

    let gate = GateSpec::from_file(&gate_path)?;
    let records = load_records_from_path(&log_path, plan_path.as_deref())?;
    let report = evaluate_gate(&records, &gate)?;

    let md = render_markdown(&report);
    let jsonl = render_jsonl(&report);

    if let Some(ref path) = out_md {
        write_report(path, &md)?;
    }
    if let Some(ref path) = out_jsonl {
        write_report(path, &jsonl)?;
    }

    match format.as_str() {
        "md" | "markdown" => print!("{md}"),
        "jsonl" => print!("{jsonl}"),
        "both" => {
            print!("{md}");
            println!("\n```jsonl\n{jsonl}```");
        }
        other => {
            return Err(format!(
                "invalid --format `{other}` (expected md|jsonl|both)"
            ))
        }
    }

    Ok(report.overall)
}

fn print_help() {
    eprintln!(
        "Usage: binn-verdict --log <PATH.jsonl|DIR> --gate <PATH.gate> [OPTIONS]\n\
         \n\
         Options:\n\
           --log PATH        SeedMetricRecord JSONL file or SHD cell directory\n\
           --gate PATH       Preregistered .gate specification file\n\
           --plan PATH       Optional plan_*.json for SHD cell directories\n\
           --out-md PATH     Write reproducible Markdown verdict summary\n\
           --out-jsonl PATH  Write reproducible JSONL verdict summary\n\
           --format FMT      Stdout format: md (default), jsonl, or both\n\
         \n\
         Exit codes:\n\
           0  PASS or PILOT\n\
           1  FAIL or NOT_EVALUABLE\n\
           2  CLI or parse error"
    );
}
