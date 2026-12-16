//! CLI driver for the `benchmark-suite` binary.

use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use crate::logging::{write_report, StructuredLogger};
use crate::suite::adapters::run_domain;
use crate::suite::manifest::SuiteManifest;
use crate::suite::scorecard::Scorecard;
use crate::suite::sota::SotaRegistry;
use crate::timestamp::{iso8601_utc, unix_seconds};

/// Parsed CLI options for `benchmark-suite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteCliArgs {
    pub manifest_path: PathBuf,
    pub sota_registry_path: Option<PathBuf>,
    pub domains: Option<Vec<String>>,
    pub quick: bool,
    pub config_hash: Option<String>,
    pub out_dir: Option<PathBuf>,
    pub show_help: bool,
}

impl Default for SuiteCliArgs {
    fn default() -> Self {
        Self {
            manifest_path: PathBuf::from("benchmarks/suite_manifest.json"),
            sota_registry_path: None,
            domains: None,
            quick: false,
            config_hash: None,
            out_dir: None,
            show_help: false,
        }
    }
}

/// Parse CLI arguments (excluding argv[0]).
pub fn parse_args(args: &[String]) -> Result<SuiteCliArgs, String> {
    let mut parsed = SuiteCliArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                parsed.show_help = true;
                return Ok(parsed);
            }
            "--manifest" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--manifest requires a path argument".to_string())?;
                parsed.manifest_path = PathBuf::from(val);
                i += 2;
            }
            "--sota-registry" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--sota-registry requires a path argument".to_string())?;
                parsed.sota_registry_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--domains" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--domains requires a comma-separated list".to_string())?;
                let list: Vec<String> = val
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if list.is_empty() {
                    return Err("--domains requires at least one domain id".to_string());
                }
                parsed.domains = Some(list);
                i += 2;
            }
            "--quick" => {
                parsed.quick = true;
                i += 1;
            }
            "--config-hash" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--config-hash requires a hash argument".to_string())?;
                parsed.config_hash = Some(val.trim().to_string());
                i += 2;
            }
            "--out-dir" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--out-dir requires a directory path".to_string())?;
                parsed.out_dir = Some(PathBuf::from(val));
                i += 2;
            }
            unknown => {
                return Err(format!(
                    "unknown argument '{unknown}' (pass --help for usage)"
                ));
            }
        }
    }
    Ok(parsed)
}

/// Guard against overwriting committed files in top-level `results/`.
pub fn validate_out_dir(out_dir: &Path) -> Result<(), String> {
    let components: Vec<String> = out_dir
        .components()
        .filter_map(|c| match c {
            Component::Normal(os) => Some(os.to_string_lossy().to_string()),
            _ => None,
        })
        .collect();

    if components.last().map(String::as_str) == Some("results") {
        return Err(format!(
            "refusing to write directly into committed directory '{}'; use a dedicated run subdirectory such as 'results/runs/<stamp>' or '/tmp/suite_out'",
            out_dir.display()
        ));
    }

    // Also refuse writing into a direct child of `results/` unless it is under `results/runs/`.
    if let Some(pos) = components.iter().position(|c| c == "results") {
        let after = &components[pos + 1..];
        if after.is_empty() || after[0] != "runs" {
            return Err(format!(
                "refusing to write into protected results path '{}'; use 'results/runs/<stamp>' or an external --out-dir",
                out_dir.display()
            ));
        }
    }

    Ok(())
}

/// Resolve a path relative to the current working directory, falling back to workspace root.
fn resolve_repo_path(path: &Path) -> PathBuf {
    if path.exists() {
        return path.to_path_buf();
    }
    if let Some(ws_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
        let candidate = ws_root.join(path);
        if candidate.exists() {
            return candidate;
        }
    }
    path.to_path_buf()
}

/// Execute the benchmark suite and emit `scorecard.json`, `scorecard.csv`, `scorecard.md`,
/// and `structured_log.txt`.
pub fn run_suite(args: &SuiteCliArgs) -> Result<(Scorecard, PathBuf), String> {
    let manifest_path = resolve_repo_path(&args.manifest_path);
    let manifest = SuiteManifest::load(&manifest_path)?;

    let sota_path = args
        .sota_registry_path
        .as_deref()
        .map(resolve_repo_path)
        .unwrap_or_else(|| resolve_repo_path(Path::new(&manifest.sota_registry_path)));
    let sota = SotaRegistry::load(&sota_path)?;

    let selected = manifest.select_domains(args.domains.as_deref())?;

    // Resolve quick vs scientific mode when --config-hash is supplied.
    let mut quick = args.quick;
    let suite_hash = if let Some(ref requested_hash) = args.config_hash {
        let quick_hash = manifest.suite_config_hash(&selected, true);
        let sci_hash = manifest.suite_config_hash(&selected, false);
        if requested_hash == &quick_hash {
            quick = true;
            quick_hash
        } else if requested_hash == &sci_hash {
            quick = false;
            sci_hash
        } else {
            return Err(format!(
                "requested --config-hash '{requested_hash}' does not match manifest hash (quick='{quick_hash}', scientific='{sci_hash}')"
            ));
        }
    } else {
        manifest.suite_config_hash(&selected, quick)
    };

    let out_dir = args.out_dir.clone().unwrap_or_else(|| {
        let stamp = iso8601_utc(unix_seconds()).replace(':', "");
        PathBuf::from(format!("results/runs/{stamp}"))
    });
    validate_out_dir(&out_dir)?;

    let mut rows = Vec::new();
    for spec in &selected {
        let domain_rows = run_domain(spec, &sota, quick, manifest.protocol_version)?;
        rows.extend(domain_rows);
    }

    let scorecard = Scorecard {
        schema_version: manifest.schema_version,
        suite_name: manifest.suite_name.clone(),
        suite_config_hash: suite_hash,
        quick,
        rows,
    };

    // GC7: enforce StructuredLogger::emit_results with activity_sparsity before writing outputs.
    let mut logger = StructuredLogger::new();
    scorecard
        .record_structured_logs(&mut logger)
        .map_err(|e| format!("GC7 structured logging failed: {e}"))?;

    write_report(&out_dir.join("scorecard.json"), &scorecard.to_json_string())?;
    write_report(&out_dir.join("scorecard.csv"), &scorecard.to_csv_string())?;
    write_report(
        &out_dir.join("scorecard.md"),
        &scorecard.to_markdown_string(),
    )?;
    write_report(&out_dir.join("structured_log.txt"), &logger.render())?;

    Ok((scorecard, out_dir))
}

/// Top-level entrypoint used by `binn-lab/experiments/benchmark_suite.rs`.
pub fn run_from_args(raw_args: &[String]) -> ExitCode {
    let parsed = match parse_args(raw_args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("benchmark-suite error: {e}");
            return ExitCode::from(2);
        }
    };

    if parsed.show_help {
        println!(
            "Usage: benchmark-suite [OPTIONS]\n\n\
             Options:\n  \
               --manifest <path>       Path to suite_manifest.json (default: benchmarks/suite_manifest.json)\n  \
               --sota-registry <path>  Override path to sota_registry.json\n  \
               --domains <list>        Comma-separated subset of priority domains\n  \
               --quick                 Run quick deterministic pilot schedule\n  \
               --config-hash <hash>    Replay and verify exact suite config hash\n  \
               --out-dir <path>        Output directory for scorecard.json/.csv/.md\n  \
               -h, --help              Print this help message"
        );
        return ExitCode::SUCCESS;
    }

    match run_suite(&parsed) {
        Ok((scorecard, out_dir)) => {
            println!("benchmark-suite complete");
            println!("config_hash: {}", scorecard.suite_config_hash);
            println!("rows: {}", scorecard.rows.len());
            println!("out_dir: {}", out_dir.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("benchmark-suite failed: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_direct_results_directory_overwrite() {
        assert!(validate_out_dir(Path::new("results")).is_err());
        assert!(validate_out_dir(Path::new("results/c1_match")).is_err());
        assert!(validate_out_dir(Path::new("results/runs/2026-12-15")).is_ok());
        assert!(validate_out_dir(Path::new("/tmp/suite_out")).is_ok());
    }
}
