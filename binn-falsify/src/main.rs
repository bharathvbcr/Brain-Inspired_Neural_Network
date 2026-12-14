//! CLI binary for `binn-falsify`.
//!
//! Usage examples:
//! - `cargo run -p binn-falsify -- --quick`
//! - `cargo run -p binn-falsify -- --manifest binn-falsify/controls.toml --gates g2,g3,g4,g5`
//! - `cargo run -p binn-falsify -- --quick --gates g2,g3 --controls single-compartment,nonlinear-dendrite,no-modulator`

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_falsify::{
    build_adapter, AuditBundle, ControlId, ControlManifest, FalsificationEvaluator, GateId,
};

fn usage() -> &'static str {
    "Usage: binn-falsify [OPTIONS]\n\n\
     Options:\n  \
       --manifest <PATH>           Declarative TOML control manifest (defaults to embedded controls.toml)\n  \
       --gates <g2,g3,g4,g5>       Comma-separated gates to audit\n  \
       --controls <LIST>           Comma-separated control IDs to run\n  \
       --override-g2-for <LIST>    Acknowledge post-G2 gates (must also be acknowledged in manifest when --manifest is given)\n  \
       --quick                     Use quick/PILOT schedules across selected gates\n  \
       --out-md <PATH>             Markdown report output path (default: results/falsification_audit[_quick].md)\n  \
       --out-json <PATH>           JSON audit bundle output path (default: results/falsification_audit[_quick].json)\n  \
       -h, --help                  Show this help message\n"
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }

    let mut manifest_path: Option<PathBuf> = None;
    let mut cli_gates: Option<Vec<GateId>> = None;
    let mut cli_controls: Option<Vec<ControlId>> = None;
    let mut cli_override: Option<Vec<GateId>> = None;
    let mut cli_quick = false;
    let mut out_md: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --manifest requires a path");
                    return ExitCode::from(2);
                };
                manifest_path = Some(PathBuf::from(val));
            }
            "--gates" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --gates requires a comma-separated list");
                    return ExitCode::from(2);
                };
                let mut parsed = Vec::new();
                for tok in val.split(',').filter(|s| !s.trim().is_empty()) {
                    match GateId::parse(tok) {
                        Ok(g) => {
                            if !parsed.contains(&g) {
                                parsed.push(g);
                            }
                        }
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(2);
                        }
                    }
                }
                cli_gates = Some(parsed);
            }
            "--controls" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --controls requires a comma-separated list");
                    return ExitCode::from(2);
                };
                let mut parsed = Vec::new();
                for tok in val.split(',').filter(|s| !s.trim().is_empty()) {
                    match ControlId::parse(tok) {
                        Ok(c) => {
                            if !parsed.contains(&c) {
                                parsed.push(c);
                            }
                        }
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(2);
                        }
                    }
                }
                cli_controls = Some(parsed);
            }
            "--override-g2-for" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --override-g2-for requires a comma-separated gate list");
                    return ExitCode::from(2);
                };
                let mut parsed = Vec::new();
                for tok in val.split(',').filter(|s| !s.trim().is_empty()) {
                    if tok.trim().eq_ignore_ascii_case("all") {
                        parsed = vec![GateId::G3, GateId::G4, GateId::G5];
                        break;
                    }
                    match GateId::parse(tok) {
                        Ok(g) => {
                            if !parsed.contains(&g) {
                                parsed.push(g);
                            }
                        }
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(2);
                        }
                    }
                }
                cli_override = Some(parsed);
            }
            "--quick" => {
                cli_quick = true;
            }
            "--out-md" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --out-md requires a path");
                    return ExitCode::from(2);
                };
                out_md = Some(PathBuf::from(val));
            }
            "--out-json" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --out-json requires a path");
                    return ExitCode::from(2);
                };
                out_json = Some(PathBuf::from(val));
            }
            other => {
                eprintln!("error: unknown argument '{other}'\n\n{}", usage());
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let mut manifest = match manifest_path {
        Some(ref path) => match ControlManifest::from_file(path) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        },
        None => ControlManifest::default_manifest(),
    };

    if cli_quick {
        manifest.quick = true;
    }

    let gates = cli_gates.unwrap_or_else(|| manifest.gates.clone());
    let controls = cli_controls.unwrap_or_else(|| manifest.controls.clone());

    if gates.is_empty() {
        eprintln!("error: no gates selected");
        return ExitCode::from(2);
    }
    if controls.is_empty() {
        eprintln!("error: no controls selected");
        return ExitCode::from(2);
    }

    // Require explicit override_g2_for acknowledgment inside the manifest before
    // executing G3, G4, or G5 adapters.
    if let Err(e) = manifest.validate_overrides(&gates) {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }
    if let Some(ref cli_ov) = cli_override {
        let missing_cli: Vec<&str> = gates
            .iter()
            .copied()
            .filter(|g| g.requires_g2_override() && !cli_ov.contains(g))
            .map(GateId::as_str)
            .collect();
        if !missing_cli.is_empty() {
            eprintln!(
                "error: --override-g2-for did not include requested post-G2 gate(s): {}",
                missing_cli.join(", ")
            );
            return ExitCode::from(2);
        }
    }

    let evaluator = FalsificationEvaluator::new(manifest.bootstrap_resamples, manifest.alpha);
    let mut reports = Vec::with_capacity(gates.len());
    for &gate in &gates {
        let adapter = build_adapter(gate, manifest.quick);
        let report = evaluator.evaluate_gate(adapter.as_ref(), &controls);
        println!(
            "[{}] {} | hash={} | baseline={:.4} | raw={} -> audit={}",
            report.gate.as_str().to_ascii_uppercase(),
            report.name,
            report.config_hash,
            report.baseline_mean,
            report.raw_verdict.as_str(),
            report.audit_status.as_str(),
        );
        reports.push(report);
    }

    let bundle = AuditBundle::from_reports(
        manifest.quick,
        manifest.bootstrap_resamples,
        manifest.alpha,
        manifest.override_g2_for.clone(),
        controls,
        reports,
    );

    let md_path = out_md.unwrap_or_else(|| {
        PathBuf::from(if manifest.quick {
            "results/falsification_audit_quick.md"
        } else {
            "results/falsification_audit.md"
        })
    });
    let json_path = out_json.unwrap_or_else(|| {
        PathBuf::from(if manifest.quick {
            "results/falsification_audit_quick.json"
        } else {
            "results/falsification_audit.json"
        })
    });

    if let Err(e) = bundle.write_artifacts(&md_path, &json_path) {
        eprintln!("error: {e}");
        return ExitCode::from(1);
    }

    println!(
        "Wrote falsification audit artifacts:\n  markdown: {}\n  json:     {}\n  overall:  {}",
        md_path.display(),
        json_path.display(),
        bundle.overall_status.as_str()
    );

    ExitCode::SUCCESS
}
