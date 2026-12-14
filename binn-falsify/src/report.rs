//! Markdown and structured JSON audit report emitters for `binn-falsify`.
//!
//! Zero external serialization dependencies — uses `binn_lab::json_escape` and
//! finite-number formatting so outputs stay deterministic and local in `results/`.

use std::fs;
use std::path::Path;

use binn_lab::json_escape;

use crate::evaluator::{AuditStatus, ControlAuditResult, GateAuditReport};
use crate::manifest::{ControlId, GateId};

/// Combined falsification audit bundle across all executed gates.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditBundle {
    pub quick: bool,
    pub bootstrap_resamples: usize,
    pub alpha: f64,
    pub override_g2_for: Vec<GateId>,
    pub requested_controls: Vec<ControlId>,
    pub overall_status: AuditStatus,
    pub gates: Vec<GateAuditReport>,
}

impl AuditBundle {
    pub fn from_reports(
        quick: bool,
        bootstrap_resamples: usize,
        alpha: f64,
        override_g2_for: Vec<GateId>,
        requested_controls: Vec<ControlId>,
        gates: Vec<GateAuditReport>,
    ) -> Self {
        let overall_status = gates
            .iter()
            .map(|g| g.audit_status)
            .max_by_key(|s| s.severity())
            .unwrap_or(AuditStatus::Pilot);
        Self {
            quick,
            bootstrap_resamples,
            alpha,
            override_g2_for,
            requested_controls,
            overall_status,
            gates,
        }
    }

    /// Write both Markdown and JSON audit artifacts to disk.
    pub fn write_artifacts(&self, md_path: &Path, json_path: &Path) -> Result<(), String> {
        if let Some(parent) = md_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
        }
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
        }
        fs::write(md_path, render_markdown(self))
            .map_err(|e| format!("failed to write {}: {e}", md_path.display()))?;
        fs::write(json_path, render_json(self))
            .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;
        Ok(())
    }
}

/// Render human-readable Markdown falsification audit report.
pub fn render_markdown(bundle: &AuditBundle) -> String {
    let mut md = String::new();
    md.push_str("# BINN Falsification Audit Report\n\n");
    md.push_str(&format!(
        "- overall audit status: **{}**\n",
        bundle.overall_status.as_str()
    ));
    md.push_str(&format!(
        "- schedule: {}\n",
        if bundle.quick {
            "quick/PILOT"
        } else {
            "scientific"
        }
    ));
    md.push_str(&format!(
        "- bootstrap resamples: {} (alpha = {:.3})\n",
        bundle.bootstrap_resamples, bundle.alpha
    ));
    let overrides: Vec<&str> = bundle.override_g2_for.iter().map(|g| g.as_str()).collect();
    md.push_str(&format!(
        "- override_g2_for: `{}`\n",
        if overrides.is_empty() {
            "none".to_string()
        } else {
            overrides.join(", ")
        }
    ));
    md.push_str(&format!("- gates audited: {}\n\n", bundle.gates.len()));

    md.push_str("## Gate Summary\n\n");
    md.push_str(
        "| Gate | Config Hash | Metric | Baseline Mean | Raw Verdict | Audit Status | Downgrades |\n",
    );
    md.push_str("|---|---|---|---:|---|---|---:|\n");
    for g in &bundle.gates {
        md.push_str(&format!(
            "| {} ({}) | `{}` | `{}` | {:.4} | {} | **{}** | {} |\n",
            g.gate.as_str().to_ascii_uppercase(),
            g.name,
            g.config_hash,
            g.primary_metric_name,
            g.baseline_mean,
            g.raw_verdict.as_str(),
            g.audit_status.as_str(),
            g.downgrade_reasons.len()
        ));
    }

    for g in &bundle.gates {
        md.push_str(&format!(
            "\n## {} — {}\n\n",
            g.gate.as_str().to_ascii_uppercase(),
            g.name
        ));
        md.push_str(&format!("- config hash: `{}`\n", g.config_hash));
        md.push_str(&format!("- chance level: {:.4}\n", g.chance_level));
        md.push_str(&format!(
            "- raw verdict: `{}` → audit status: **{}**\n",
            g.raw_verdict.as_str(),
            g.audit_status.as_str()
        ));
        if !g.downgrade_reasons.is_empty() {
            md.push_str("- downgrade reasons:\n");
            for reason in &g.downgrade_reasons {
                md.push_str(&format!("  - {reason}\n"));
            }
        }
        md.push_str("\n| Control | Family | Baseline | Control | Paired Δ | 95% Paired CI | Chance UB | Check |\n");
        md.push_str("|---|---|---:|---:|---:|---|---:|---|\n");
        for c in &g.controls {
            let ub = c
                .chance_upper_bound
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into());
            let status_label = if c.passed { "CLEAR" } else { "FLAGGED" };
            md.push_str(&format!(
                "| `{}` | `{}` | {:.4} | {:.4} | {:+.4} | [{:+.4}, {:+.4}] | {} | {} |\n",
                c.control.as_str(),
                c.family.as_str(),
                c.baseline_mean,
                c.control_mean,
                c.paired_ci.mean_delta,
                c.paired_ci.ci_low,
                c.paired_ci.ci_high,
                ub,
                status_label,
            ));
        }
    }

    md
}

/// Render machine-readable structured JSON audit bundle.
pub fn render_json(bundle: &AuditBundle) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"overall_status\": \"{}\",\n",
        json_escape(bundle.overall_status.as_str())
    ));
    out.push_str(&format!("  \"quick\": {},\n", bundle.quick));
    out.push_str(&format!(
        "  \"bootstrap_resamples\": {},\n",
        bundle.bootstrap_resamples
    ));
    out.push_str(&format!("  \"alpha\": {},\n", fmt_f64(bundle.alpha)));

    out.push_str("  \"override_g2_for\": [");
    for (i, g) in bundle.override_g2_for.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("\"{}\"", g.as_str()));
    }
    out.push_str("],\n");

    out.push_str("  \"requested_controls\": [");
    for (i, c) in bundle.requested_controls.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("\"{}\"", c.as_str()));
    }
    out.push_str("],\n");

    out.push_str("  \"gates\": [\n");
    for (gi, g) in bundle.gates.iter().enumerate() {
        write_gate_json(&mut out, g);
        if gi + 1 < bundle.gates.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

fn write_gate_json(out: &mut String, g: &GateAuditReport) {
    out.push_str("    {\n");
    out.push_str(&format!("      \"gate\": \"{}\",\n", g.gate.as_str()));
    out.push_str(&format!("      \"name\": \"{}\",\n", json_escape(&g.name)));
    out.push_str(&format!(
        "      \"config_hash\": \"{}\",\n",
        json_escape(&g.config_hash)
    ));
    out.push_str(&format!(
        "      \"primary_metric_name\": \"{}\",\n",
        json_escape(&g.primary_metric_name)
    ));
    out.push_str(&format!(
        "      \"chance_level\": {},\n",
        fmt_f32(g.chance_level)
    ));
    out.push_str(&format!("      \"quick\": {},\n", g.quick));
    out.push_str(&format!(
        "      \"raw_verdict\": \"{}\",\n",
        g.raw_verdict.as_str()
    ));
    out.push_str(&format!(
        "      \"audit_status\": \"{}\",\n",
        g.audit_status.as_str()
    ));
    out.push_str(&format!(
        "      \"baseline_mean\": {},\n",
        fmt_f32(g.baseline_mean)
    ));

    out.push_str("      \"downgrade_reasons\": [");
    for (i, r) in g.downgrade_reasons.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("\"{}\"", json_escape(r)));
    }
    out.push_str("],\n");

    out.push_str("      \"baseline_seeds\": [\n");
    for (si, s) in g.baseline_seeds.iter().enumerate() {
        out.push_str(&format!(
            "        {{\"seed\": {}, \"primary_metric\": {}, \"secondary_metric\": {}, \"activity_sparsity\": {}, \"n_params\": {}, \"n_eval_samples\": {}}}",
            s.seed,
            fmt_f32(s.primary_metric),
            fmt_opt_f32(s.secondary_metric),
            fmt_opt_f32(s.activity_sparsity),
            s.n_params,
            s.n_eval_samples,
        ));
        if si + 1 < g.baseline_seeds.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("      ],\n");

    out.push_str("      \"controls\": [\n");
    for (ci, c) in g.controls.iter().enumerate() {
        write_control_json(out, c);
        if ci + 1 < g.controls.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("      ]\n");
    out.push_str("    }");
}

fn write_control_json(out: &mut String, c: &ControlAuditResult) {
    out.push_str("        {\n");
    out.push_str(&format!(
        "          \"control\": \"{}\",\n",
        c.control.as_str()
    ));
    out.push_str(&format!(
        "          \"family\": \"{}\",\n",
        c.family.as_str()
    ));
    out.push_str(&format!(
        "          \"baseline_mean\": {},\n",
        fmt_f32(c.baseline_mean)
    ));
    out.push_str(&format!(
        "          \"control_mean\": {},\n",
        fmt_f32(c.control_mean)
    ));
    out.push_str(&format!(
        "          \"paired_ci\": {{\"mean_delta\": {}, \"std_error\": {}, \"ci_low\": {}, \"ci_high\": {}, \"n_seeds\": {}, \"bootstrap_resamples\": {}}},\n",
        fmt_f32(c.paired_ci.mean_delta),
        fmt_f32(c.paired_ci.std_error),
        fmt_f32(c.paired_ci.ci_low),
        fmt_f32(c.paired_ci.ci_high),
        c.paired_ci.n_seeds,
        c.paired_ci.bootstrap_resamples,
    ));
    out.push_str(&format!(
        "          \"chance_upper_bound\": {},\n",
        fmt_opt_f32(c.chance_upper_bound)
    ));
    out.push_str(&format!("          \"passed\": {},\n", c.passed));
    out.push_str(&format!(
        "          \"claim_flagged\": {},\n",
        c.claim_flagged
    ));
    match &c.note {
        Some(n) => out.push_str(&format!("          \"note\": \"{}\",\n", json_escape(n))),
        None => out.push_str("          \"note\": null,\n"),
    }
    out.push_str("          \"per_seed\": [\n");
    for (pi, p) in c.per_seed.iter().enumerate() {
        out.push_str(&format!(
            "            {{\"seed\": {}, \"baseline\": {}, \"control\": {}, \"delta\": {}, \"control_secondary\": {}, \"n_eval_samples\": {}}}",
            p.seed,
            fmt_f32(p.baseline),
            fmt_f32(p.control),
            fmt_f32(p.delta),
            fmt_opt_f32(p.control_secondary),
            p.n_eval_samples,
        ));
        if pi + 1 < c.per_seed.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("          ]\n");
    out.push_str("        }");
}

fn fmt_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".into()
    }
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".into()
    }
}

fn fmt_opt_f32(v: Option<f32>) -> String {
    match v {
        Some(x) => fmt_f32(x),
        None => "null".into(),
    }
}
