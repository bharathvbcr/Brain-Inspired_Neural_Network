//! Unified cross-domain BINN benchmark suite CLI.
//!
//! Dispatches authorized domain adapters in process, enforces `ReadoutAudit`
//! and `Verdict::evaluate`, records `activity_sparsity` through
//! `StructuredLogger::emit_results`, and emits deterministic `scorecard.json`,
//! `scorecard.csv`, and `scorecard.md` artifacts.

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    binn_lab::suite::run_from_args(&args)
}
