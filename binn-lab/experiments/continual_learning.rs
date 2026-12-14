//! Deprecated single-seed ad-hoc continual learning entry (`continual-learning`).
//!
//! Routed through the shared multi-seed [`ContinualSuiteRunner`] and its
//! parameter-matched reporting tables (local BINN, EWC, SI, reservoir ER, DER++).
//! Prefer invoking `continual-suite` directly:
//!
//! ```bash
//! cargo run -p binn-lab --bin continual-suite -- --enable-c2 --quick
//! ```

use std::env;
use std::process::ExitCode;

use binn_lab::{ContinualSuiteConfig, ContinualSuiteRunner};

fn main() -> ExitCode {
    eprintln!(
        "DEPRECATED: `continual-learning` is deprecated; routing through shared multi-seed \
         `ContinualSuiteRunner`. Use `continual-suite --enable-c2 [--quick]` directly."
    );

    let args: Vec<String> = env::args().skip(1).collect();
    let mut enable_c2 = env_override_c2();
    let mut quick = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--enable-c2" => enable_c2 = true,
            "--override-g2-for" => {
                i += 1;
                if i < args.len() && args[i].eq_ignore_ascii_case("c2") {
                    enable_c2 = true;
                }
            }
            "--quick" => quick = true,
            "--scientific" => quick = false,
            _ => {}
        }
        i += 1;
    }

    if !enable_c2 {
        eprintln!(
            "continual-learning requires explicit kill-gate override (--enable-c2 / \
             --override-g2-for c2 / BINN_OVERRIDE_G2_FOR=c2); Gate G2 FAIL under \
             c1-118207fbc3eaba53 still stands."
        );
        return ExitCode::from(2);
    }

    let mut cfg = if quick {
        ContinualSuiteConfig::quick_split_shd()
    } else {
        ContinualSuiteConfig::scientific_split_shd()
    };
    cfg.kill_gate_override = true;

    let mut runner = ContinualSuiteRunner::new();
    match runner.run(&cfg) {
        Ok(report) => {
            let md = ContinualSuiteRunner::render_results_markdown(&report, &cfg);
            print!("{md}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("continual-learning error: {e}");
            ExitCode::from(1)
        }
    }
}

fn env_override_c2() -> bool {
    match env::var("BINN_OVERRIDE_G2_FOR") {
        Ok(v) => v.split(',').any(|p| p.trim().eq_ignore_ascii_case("c2")),
        Err(_) => false,
    }
}
