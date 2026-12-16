//! Unified scorecard schema and GC7-enforcing JSON / CSV / Markdown serializer.
//!
//! All three artifacts (`scorecard.json`, `scorecard.csv`, `scorecard.md`) are
//! produced by [`ScorecardSerializer`] from one [`SuiteScorecard`] value. Any
//! row missing `activity_sparsity` (or carrying a non-finite value) is rejected
//! with [`binn_lab::EmitError::MissingActivitySparsity`] (GC7).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use binn_lab::guards::{CeilingHealth, Degeneracy, Verdict};
use binn_lab::{json_escape, write_report, EmitError};

use crate::contract::{DomainId, RunProfile};

/// Current machine-readable scorecard schema version.
pub const SCORECARD_SCHEMA_VERSION: u32 = 1;

/// One audited row in the multi-domain suite scorecard.
#[derive(Clone, Debug)]
pub struct ScorecardRow {
    pub domain_id: DomainId,
    pub display_name: String,
    pub profile: RunProfile,
    pub seed: u64,
    pub gate_status: String,
    pub legacy_gated: bool,
    pub treatment_arm: String,
    pub treatment_accuracy: f32,
    pub treatment_ci_lo: f32,
    pub treatment_ci_hi: f32,
    pub treatment_n: usize,
    pub ceiling_arm: String,
    pub ceiling_accuracy: f32,
    pub ceiling_health: CeilingHealth,
    pub sota_id: String,
    pub sota_method: String,
    pub sota_value: f64,
    pub sota_citation: String,
    pub treatment_params: usize,
    pub ceiling_params: usize,
    pub param_parity_delta: f64,
    pub param_parity_ok: bool,
    /// GC7 mandatory field; `None` or non-finite causes [`ScorecardSerializer`] refusal.
    pub activity_sparsity: Option<f32>,
    pub work_per_accuracy: Option<f64>,
    pub readout_defects: Vec<Degeneracy>,
    pub kill_gate_id: String,
    pub kill_gate_min_accuracy: f32,
    pub verdict: Verdict,
    pub legacy_binaries: Vec<String>,
    pub notes: String,
}

/// Complete multi-domain scorecard produced by [`crate::harness::SuiteHarness`].
#[derive(Clone, Debug)]
pub struct SuiteScorecard {
    pub schema_version: u32,
    pub profile: RunProfile,
    pub seed: u64,
    pub fingerprint: u64,
    pub rows: Vec<ScorecardRow>,
}

impl SuiteScorecard {
    /// Deterministic FNV-1a 64-bit fingerprint of all measured rows (GC3).
    pub fn compute_fingerprint(profile: RunProfile, seed: u64, rows: &[ScorecardRow]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        };
        mix(profile.as_str().as_bytes());
        mix(&seed.to_le_bytes());
        for row in rows {
            mix(row.domain_id.as_str().as_bytes());
            mix(row.gate_status.as_bytes());
            mix(&row.treatment_accuracy.to_bits().to_le_bytes());
            mix(&row.ceiling_accuracy.to_bits().to_le_bytes());
            mix(&(row.treatment_params as u64).to_le_bytes());
            mix(&(row.ceiling_params as u64).to_le_bytes());
            let sp_bits = row.activity_sparsity.unwrap_or(f32::NAN).to_bits();
            mix(&sp_bits.to_le_bytes());
            mix(row.verdict.label().as_bytes());
            mix(row.ceiling_health.label().as_bytes());
        }
        h
    }
}

/// Paths of the three artifacts written by [`ScorecardSerializer::write_all`].
#[derive(Clone, Debug)]
pub struct WrittenArtifacts {
    pub json_path: PathBuf,
    pub csv_path: PathBuf,
    pub markdown_path: PathBuf,
}

/// Single authoritative serializer for `scorecard.json`, `scorecard.csv`, and `scorecard.md`.
pub struct ScorecardSerializer;

impl ScorecardSerializer {
    /// GC7 validation: refuse emission if any row omits `activity_sparsity` or is non-finite.
    pub fn validate_gc7(scorecard: &SuiteScorecard) -> Result<(), EmitError> {
        for row in &scorecard.rows {
            match row.activity_sparsity {
                Some(s) if s.is_finite() => {}
                _ => return Err(EmitError::MissingActivitySparsity),
            }
        }
        Ok(())
    }

    /// Serialize to machine-readable JSON (GC7-checked).
    pub fn to_json(scorecard: &SuiteScorecard) -> Result<String, EmitError> {
        Self::validate_gc7(scorecard)?;
        let mut out = String::new();
        let _ = writeln!(&mut out, "{{");
        let _ = writeln!(
            &mut out,
            "  \"schema_version\": {},",
            scorecard.schema_version
        );
        let _ = writeln!(
            &mut out,
            "  \"profile\": \"{}\",",
            json_escape(scorecard.profile.as_str())
        );
        let _ = writeln!(&mut out, "  \"seed\": {},", scorecard.seed);
        let _ = writeln!(
            &mut out,
            "  \"fingerprint\": \"{:016x}\",",
            scorecard.fingerprint
        );
        let _ = writeln!(&mut out, "  \"rows\": [");
        for (idx, row) in scorecard.rows.iter().enumerate() {
            let sparsity = row
                .activity_sparsity
                .ok_or(EmitError::MissingActivitySparsity)?;
            let _ = writeln!(&mut out, "    {{");
            let _ = writeln!(
                &mut out,
                "      \"domain_id\": \"{}\",",
                json_escape(row.domain_id.as_str())
            );
            let _ = writeln!(
                &mut out,
                "      \"display_name\": \"{}\",",
                json_escape(&row.display_name)
            );
            let _ = writeln!(
                &mut out,
                "      \"profile\": \"{}\",",
                json_escape(row.profile.as_str())
            );
            let _ = writeln!(&mut out, "      \"seed\": {},", row.seed);
            let _ = writeln!(
                &mut out,
                "      \"gate_status\": \"{}\",",
                json_escape(&row.gate_status)
            );
            let _ = writeln!(&mut out, "      \"legacy_gated\": {},", row.legacy_gated);
            let _ = writeln!(
                &mut out,
                "      \"treatment_arm\": \"{}\",",
                json_escape(&row.treatment_arm)
            );
            let _ = writeln!(
                &mut out,
                "      \"treatment_accuracy\": {:.6},",
                row.treatment_accuracy
            );
            let _ = writeln!(
                &mut out,
                "      \"treatment_ci_lo\": {:.6},",
                row.treatment_ci_lo
            );
            let _ = writeln!(
                &mut out,
                "      \"treatment_ci_hi\": {:.6},",
                row.treatment_ci_hi
            );
            let _ = writeln!(&mut out, "      \"treatment_n\": {},", row.treatment_n);
            let _ = writeln!(
                &mut out,
                "      \"ceiling_arm\": \"{}\",",
                json_escape(&row.ceiling_arm)
            );
            let _ = writeln!(
                &mut out,
                "      \"ceiling_accuracy\": {:.6},",
                row.ceiling_accuracy
            );
            let _ = writeln!(
                &mut out,
                "      \"ceiling_health\": \"{}\",",
                json_escape(row.ceiling_health.label())
            );
            let _ = writeln!(
                &mut out,
                "      \"sota_id\": \"{}\",",
                json_escape(&row.sota_id)
            );
            let _ = writeln!(
                &mut out,
                "      \"sota_method\": \"{}\",",
                json_escape(&row.sota_method)
            );
            let _ = writeln!(&mut out, "      \"sota_value\": {:.6},", row.sota_value);
            let _ = writeln!(
                &mut out,
                "      \"sota_citation\": \"{}\",",
                json_escape(&row.sota_citation)
            );
            let _ = writeln!(
                &mut out,
                "      \"treatment_params\": {},",
                row.treatment_params
            );
            let _ = writeln!(
                &mut out,
                "      \"ceiling_params\": {},",
                row.ceiling_params
            );
            let _ = writeln!(
                &mut out,
                "      \"param_parity_delta\": {:.6},",
                row.param_parity_delta
            );
            let _ = writeln!(
                &mut out,
                "      \"param_parity_ok\": {},",
                row.param_parity_ok
            );
            let _ = writeln!(&mut out, "      \"activity_sparsity\": {:.6},", sparsity);
            let _ = writeln!(&mut out, "      \"activity-sparsity\": {:.6},", sparsity);
            match row.work_per_accuracy {
                Some(v) if v.is_finite() => {
                    let _ = writeln!(&mut out, "      \"work_per_accuracy\": {:.6},", v);
                }
                _ => {
                    let _ = writeln!(&mut out, "      \"work_per_accuracy\": null,");
                }
            }
            let defects_json: Vec<String> = row
                .readout_defects
                .iter()
                .map(|d| format!("\"{}\"", json_escape(&format!("{d:?}"))))
                .collect();
            let _ = writeln!(
                &mut out,
                "      \"readout_defects\": [{}],",
                defects_json.join(", ")
            );
            let _ = writeln!(
                &mut out,
                "      \"kill_gate_id\": \"{}\",",
                json_escape(&row.kill_gate_id)
            );
            let _ = writeln!(
                &mut out,
                "      \"kill_gate_min_accuracy\": {:.6},",
                row.kill_gate_min_accuracy
            );
            let _ = writeln!(
                &mut out,
                "      \"verdict\": \"{}\",",
                json_escape(row.verdict.label())
            );
            let bins_json: Vec<String> = row
                .legacy_binaries
                .iter()
                .map(|b| format!("\"{}\"", json_escape(b)))
                .collect();
            let _ = writeln!(
                &mut out,
                "      \"legacy_binaries\": [{}],",
                bins_json.join(", ")
            );
            let _ = writeln!(&mut out, "      \"notes\": \"{}\"", json_escape(&row.notes));
            if idx + 1 < scorecard.rows.len() {
                let _ = writeln!(&mut out, "    }},");
            } else {
                let _ = writeln!(&mut out, "    }}");
            }
        }
        let _ = writeln!(&mut out, "  ]");
        let _ = writeln!(&mut out, "}}");
        Ok(out)
    }

    /// Serialize to RFC-4180 CSV (GC7-checked).
    pub fn to_csv(scorecard: &SuiteScorecard) -> Result<String, EmitError> {
        Self::validate_gc7(scorecard)?;
        let mut out = String::new();
        out.push_str(
            "domain_id,display_name,profile,seed,gate_status,legacy_gated,treatment_arm,\
             treatment_accuracy,treatment_ci_lo,treatment_ci_hi,treatment_n,ceiling_arm,\
             ceiling_accuracy,ceiling_health,sota_id,sota_value,treatment_params,ceiling_params,\
             param_parity_delta,param_parity_ok,activity_sparsity,work_per_accuracy,\
             readout_defects,kill_gate_id,kill_gate_min_accuracy,verdict\n",
        );
        for row in &scorecard.rows {
            let sparsity = row
                .activity_sparsity
                .ok_or(EmitError::MissingActivitySparsity)?;
            let defects = if row.readout_defects.is_empty() {
                "none".to_string()
            } else {
                row.readout_defects
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
                    .join(";")
            };
            let wpa = row
                .work_per_accuracy
                .filter(|v| v.is_finite())
                .map(|v| format!("{v:.6}"))
                .unwrap_or_default();
            let _ = writeln!(
                &mut out,
                "{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{},{},{:.6},{},{},{:.6},{},{},{:.6},{},{:.6},{},{},{},{:.6},{}",
                csv_cell(row.domain_id.as_str()),
                csv_cell(&row.display_name),
                csv_cell(row.profile.as_str()),
                row.seed,
                csv_cell(&row.gate_status),
                row.legacy_gated,
                csv_cell(&row.treatment_arm),
                row.treatment_accuracy,
                row.treatment_ci_lo,
                row.treatment_ci_hi,
                row.treatment_n,
                csv_cell(&row.ceiling_arm),
                row.ceiling_accuracy,
                csv_cell(row.ceiling_health.label()),
                csv_cell(&row.sota_id),
                row.sota_value,
                row.treatment_params,
                row.ceiling_params,
                row.param_parity_delta,
                row.param_parity_ok,
                sparsity,
                wpa,
                csv_cell(&defects),
                csv_cell(&row.kill_gate_id),
                row.kill_gate_min_accuracy,
                csv_cell(row.verdict.label()),
            );
        }
        Ok(out)
    }

    /// Serialize to Markdown compatible with `scripts/build_results_index.py` (GC7-checked).
    ///
    /// Every verdict cell is interpolated from `Verdict::label()` so no verdict
    /// literal is hardcoded in the template (enforced by `report_verdict_guard`).
    pub fn to_markdown(scorecard: &SuiteScorecard) -> Result<String, EmitError> {
        Self::validate_gc7(scorecard)?;
        let mut out = String::new();
        let _ = writeln!(
            &mut out,
            "# BINN Suite Comparative Scorecard ({})",
            scorecard.profile.as_str()
        );
        let _ = writeln!(&mut out);
        let _ = writeln!(
            &mut out,
            "- **Schema version:** {}",
            scorecard.schema_version
        );
        let _ = writeln!(&mut out, "- **Profile:** `{}`", scorecard.profile.as_str());
        let _ = writeln!(&mut out, "- **Master seed:** `{}`", scorecard.seed);
        let _ = writeln!(
            &mut out,
            "- **Determinism fingerprint (GC3):** `{:016x}`",
            scorecard.fingerprint
        );
        let _ = writeln!(
            &mut out,
            "- **Domains evaluated:** {}",
            scorecard.rows.len()
        );
        let _ = writeln!(&mut out);
        let _ = writeln!(
            &mut out,
            "| Domain | Gate Status | Treatment Acc (95% CI) | Ceiling Acc | Ceiling Health | SOTA Ref | Param Parity | Activity Sparsity | Kill-Gate | Verdict |"
        );
        let _ = writeln!(&mut out, "|---|---|---:|---:|---|---:|---|---:|---|---|");
        for row in &scorecard.rows {
            let sparsity = row
                .activity_sparsity
                .ok_or(EmitError::MissingActivitySparsity)?;
            let parity_cell = if row.param_parity_ok {
                format!(
                    "ok ({}/{} params, d={:.3})",
                    row.treatment_params, row.ceiling_params, row.param_parity_delta
                )
            } else {
                format!(
                    "mismatch ({}/{} params, d={:.3})",
                    row.treatment_params, row.ceiling_params, row.param_parity_delta
                )
            };
            let verdict_label = row.verdict.label();
            let ceiling_label = row.ceiling_health.label();
            let _ = writeln!(
                &mut out,
                "| {} (`{}`) | {} | {:.4} [{:.4}, {:.4}] (n={}) | {:.4} | {} | {:.4} (`{}`) | {} | {:.4} | `{}` >= {:.2} | {} |",
                row.display_name,
                row.domain_id.as_str(),
                row.gate_status,
                row.treatment_accuracy,
                row.treatment_ci_lo,
                row.treatment_ci_hi,
                row.treatment_n,
                row.ceiling_accuracy,
                ceiling_label,
                row.sota_value,
                row.sota_id,
                parity_cell,
                sparsity,
                row.kill_gate_id,
                row.kill_gate_min_accuracy,
                verdict_label,
            );
        }
        let _ = writeln!(&mut out);
        let _ = writeln!(&mut out, "## SOTA Citations & Legacy Binary Mapping");
        let _ = writeln!(&mut out);
        for row in &scorecard.rows {
            let defects = if row.readout_defects.is_empty() {
                "none".to_string()
            } else {
                row.readout_defects
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                &mut out,
                "- **{}** (`{}`): SOTA `{}` = {:.4} — {}. Legacy binaries: `{}`. Readout defects: `{}`. Notes: {}",
                row.display_name,
                row.domain_id.as_str(),
                row.sota_method,
                row.sota_value,
                row.sota_citation,
                row.legacy_binaries.join(", "),
                defects,
                row.notes,
            );
        }
        Ok(out)
    }

    /// Write `scorecard.json`, `scorecard.csv`, and `scorecard.md` into `out_dir`.
    pub fn write_all(
        scorecard: &SuiteScorecard,
        out_dir: &Path,
    ) -> Result<WrittenArtifacts, String> {
        let json = Self::to_json(scorecard).map_err(|e| e.to_string())?;
        let csv = Self::to_csv(scorecard).map_err(|e| e.to_string())?;
        let markdown = Self::to_markdown(scorecard).map_err(|e| e.to_string())?;

        let json_path = out_dir.join("scorecard.json");
        let csv_path = out_dir.join("scorecard.csv");
        let markdown_path = out_dir.join("scorecard.md");

        write_report(&json_path, &json)?;
        write_report(&csv_path, &csv)?;
        write_report(&markdown_path, &markdown)?;

        Ok(WrittenArtifacts {
            json_path,
            csv_path,
            markdown_path,
        })
    }
}

fn csv_cell(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}
