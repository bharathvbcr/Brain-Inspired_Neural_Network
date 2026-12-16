//! Unified cross-domain scorecard with GC7 `StructuredLogger` enforcement and
//! deterministic JSON, CSV, and Markdown artifact emission.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::guards::Verdict;
use crate::logging::{EmitError, RunLog, StructuredLogger};
use crate::suite::json::JsonValue;

/// One arm row in the unified benchmark scorecard.
#[derive(Clone, Debug, PartialEq)]
pub struct ScorecardRow {
    pub domain: String,
    pub arm: String,
    pub config_hash: String,
    pub metric_name: String,
    pub metric_value: f32,
    pub activity_sparsity: f32,
    pub param_count: usize,
    pub param_budget: usize,
    pub param_parity_ok: bool,
    pub verdict: Verdict,
    pub gate_status: String,
    pub sota_ref_id: String,
    pub sota_value: f64,
    pub sota_delta: f64,
    pub audit_summary: String,
    pub seed_count: usize,
}

impl ScorecardRow {
    fn to_json_value(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("domain".into(), JsonValue::String(self.domain.clone()));
        obj.insert("arm".into(), JsonValue::String(self.arm.clone()));
        obj.insert(
            "config_hash".into(),
            JsonValue::String(self.config_hash.clone()),
        );
        obj.insert(
            "metric_name".into(),
            JsonValue::String(self.metric_name.clone()),
        );
        obj.insert(
            "metric_value".into(),
            JsonValue::Number(round6(self.metric_value as f64)),
        );
        obj.insert(
            "activity_sparsity".into(),
            JsonValue::Number(round6(self.activity_sparsity as f64)),
        );
        obj.insert(
            "param_count".into(),
            JsonValue::Number(self.param_count as f64),
        );
        obj.insert(
            "param_budget".into(),
            JsonValue::Number(self.param_budget as f64),
        );
        obj.insert(
            "param_parity_ok".into(),
            JsonValue::Bool(self.param_parity_ok),
        );
        obj.insert(
            "verdict".into(),
            JsonValue::String(self.verdict.label().to_string()),
        );
        obj.insert(
            "gate_status".into(),
            JsonValue::String(self.gate_status.clone()),
        );
        obj.insert(
            "sota_ref_id".into(),
            JsonValue::String(self.sota_ref_id.clone()),
        );
        obj.insert(
            "sota_value".into(),
            JsonValue::Number(round6(self.sota_value)),
        );
        obj.insert(
            "sota_delta".into(),
            JsonValue::Number(round6(self.sota_delta)),
        );
        obj.insert(
            "audit_summary".into(),
            JsonValue::String(self.audit_summary.clone()),
        );
        obj.insert(
            "seed_count".into(),
            JsonValue::Number(self.seed_count as f64),
        );
        JsonValue::Object(obj)
    }
}

/// Complete cross-domain benchmark scorecard.
#[derive(Clone, Debug, PartialEq)]
pub struct Scorecard {
    pub schema_version: u64,
    pub suite_name: String,
    pub suite_config_hash: String,
    pub quick: bool,
    pub rows: Vec<ScorecardRow>,
}

impl Scorecard {
    /// Enforce GC7 by emitting every row through [`StructuredLogger::emit_results`]
    /// with `activity_sparsity` populated before any output artifact is written.
    pub fn record_structured_logs(&self, logger: &mut StructuredLogger) -> Result<(), EmitError> {
        for (idx, row) in self.rows.iter().enumerate() {
            let mut log = RunLog::new(
                row.config_hash.clone(),
                idx as u64,
                format!("{}/{}", row.domain, row.arm),
            )
            .with_activity_sparsity(row.activity_sparsity);
            log.accuracy = row.metric_value;
            log.note = format!(
                "verdict={} gate_status={} sota_ref={}",
                row.verdict.label(),
                row.gate_status,
                row.sota_ref_id
            );
            logger.emit_results(&log)?;
        }
        Ok(())
    }

    /// Render deterministic `scorecard.json`.
    pub fn to_json_string(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert(
            "schema_version".into(),
            JsonValue::Number(self.schema_version as f64),
        );
        root.insert(
            "suite_name".into(),
            JsonValue::String(self.suite_name.clone()),
        );
        root.insert(
            "config_hash".into(),
            JsonValue::String(self.suite_config_hash.clone()),
        );
        root.insert("quick".into(), JsonValue::Bool(self.quick));
        root.insert(
            "rows".into(),
            JsonValue::Array(self.rows.iter().map(ScorecardRow::to_json_value).collect()),
        );
        JsonValue::Object(root).to_pretty_string()
    }

    /// Render deterministic `scorecard.csv`.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::from(
            "domain,arm,config_hash,metric_name,metric_value,activity_sparsity,param_count,param_budget,param_parity_ok,verdict,gate_status,sota_ref_id,sota_value,sota_delta,seed_count\n",
        );
        for row in &self.rows {
            let _ = writeln!(
                &mut out,
                "{},{},{},{},{:.6},{:.6},{},{},{},{},{},{},{:.6},{:.6},{}",
                csv_escape(&row.domain),
                csv_escape(&row.arm),
                csv_escape(&row.config_hash),
                csv_escape(&row.metric_name),
                row.metric_value,
                row.activity_sparsity,
                row.param_count,
                row.param_budget,
                row.param_parity_ok,
                csv_escape(row.verdict.label()),
                csv_escape(&row.gate_status),
                csv_escape(&row.sota_ref_id),
                row.sota_value,
                row.sota_delta,
                row.seed_count
            );
        }
        out
    }

    /// Render deterministic `scorecard.md` with computed verdict cells (zero hardcoded literals).
    pub fn to_markdown_string(&self) -> String {
        let mut md = String::new();
        let _ = writeln!(&mut md, "# BINN Cross-Domain Benchmark Scorecard\n");
        let _ = writeln!(&mut md, "- suite: `{}`", self.suite_name);
        let _ = writeln!(&mut md, "- config_hash: `{}`", self.suite_config_hash);
        let _ = writeln!(
            &mut md,
            "- schedule: `{}`",
            if self.quick { "quick" } else { "scientific" }
        );
        let _ = writeln!(&mut md, "- arms_recorded: {}\n", self.rows.len());
        md.push_str(
            "| Domain | Arm | Config Hash | Metric | Value | Sparsity | Params | Parity | Verdict | Gate Status | SOTA Ref | SOTA | Delta |\n\
             |---|---|---|---|---:|---:|---:|---|---|---|---|---:|---:|\n",
        );
        for row in &self.rows {
            let verdict_cell = row.verdict.label();
            let _ = writeln!(
                &mut md,
                "| {} | {} | `{}` | {} | {:.4} | {:.4} | {} | {} | {} | {} | `{}` | {:.4} | {:+.4} |",
                row.domain,
                row.arm,
                row.config_hash,
                row.metric_name,
                row.metric_value,
                row.activity_sparsity,
                row.param_count,
                row.param_parity_ok,
                verdict_cell,
                row.gate_status,
                row.sota_ref_id,
                row.sota_value,
                row.sota_delta,
            );
        }
        md.push_str("\n## Readout Audit Summary\n\n");
        for row in &self.rows {
            let _ = writeln!(
                &mut md,
                "- `{}/{}`: {}",
                row.domain, row.arm, row.audit_summary
            );
        }
        md
    }
}

fn round6(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorecard_enforces_gc7_and_renders_all_three_formats() {
        let card = Scorecard {
            schema_version: 1,
            suite_name: "test-suite".into(),
            suite_config_hash: "suite-0123456789abcdef".into(),
            quick: true,
            rows: vec![ScorecardRow {
                domain: "temporal_credit".into(),
                arm: "local-assembly".into(),
                config_hash: "suite-temporal_credit-0000000000000001".into(),
                metric_name: "accuracy".into(),
                metric_value: 0.75,
                activity_sparsity: 0.03125,
                param_count: 1024,
                param_budget: 100000,
                param_parity_ok: true,
                verdict: Verdict::Underpowered,
                gate_status: "authorized".into(),
                sota_ref_id: "temporal_credit_superspike_bptt".into(),
                sota_value: 0.995,
                sota_delta: -0.245,
                audit_summary: "ok".into(),
                seed_count: 2,
            }],
        };

        let mut logger = StructuredLogger::new();
        card.record_structured_logs(&mut logger).expect("GC7 pass");
        assert_eq!(logger.lines().len(), 1);
        assert!(logger.lines()[0].contains("activity_sparsity=0.031250"));

        let json_str = card.to_json_string();
        assert!(json_str.contains("\"activity_sparsity\""));
        assert!(json_str.contains("\"sota_ref_id\""));
        let csv_str = card.to_csv_string();
        assert!(csv_str.lines().count() == 2);
        let md_str = card.to_markdown_string();
        assert!(md_str.contains("temporal_credit"));
    }
}
