//! Versioned literature SOTA registry loader and schema validator.

use std::collections::BTreeSet;
use std::path::Path;

use crate::suite::json::{parse_json, req_f64, req_str, req_u64, JsonValue};

/// The six priority domains required in `benchmarks/sota_registry.json`.
pub const PRIORITY_DOMAINS: [&str; 6] = [
    "temporal_credit",
    "shd",
    "continual_learning",
    "efficiency",
    "neuromorphic_vision",
    "nonstationary_drift",
];

/// One sourced SOTA reference record.
#[derive(Clone, Debug, PartialEq)]
pub struct SotaEntry {
    pub id: String,
    pub domain: String,
    pub method: String,
    pub metric_name: String,
    pub value: f64,
    pub uncertainty_band: f64,
    pub citation: String,
    pub protocol_tag: String,
    pub notes: String,
}

/// Loaded and schema-validated SOTA registry.
#[derive(Clone, Debug, PartialEq)]
pub struct SotaRegistry {
    pub schema_version: u64,
    pub updated_at: String,
    pub domains: Vec<String>,
    pub entries: Vec<SotaEntry>,
}

impl SotaRegistry {
    /// Load and validate a SOTA registry JSON file from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read SOTA registry {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// Parse and validate a SOTA registry JSON document.
    pub fn parse(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "SOTA registry root must be a JSON object".to_string())?;

        let schema_version = req_u64(obj, "schema_version")?;
        if schema_version == 0 {
            return Err("schema_version must be >= 1".to_string());
        }
        let updated_at = req_str(obj, "updated_at")?.to_string();
        if updated_at.trim().is_empty() {
            return Err("updated_at must not be empty".to_string());
        }

        let domains_arr = obj
            .get("domains")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing or non-array 'domains' field".to_string())?;
        let mut domains = Vec::with_capacity(domains_arr.len());
        for item in domains_arr {
            let d = item
                .as_str()
                .ok_or_else(|| "every item in 'domains' must be a string".to_string())?;
            domains.push(d.to_string());
        }

        let entries_arr = obj
            .get("entries")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing or non-array 'entries' field".to_string())?;
        if entries_arr.is_empty() {
            return Err("SOTA registry 'entries' must not be empty".to_string());
        }

        let mut seen_ids = BTreeSet::new();
        let mut covered_domains = BTreeSet::new();
        let mut entries = Vec::with_capacity(entries_arr.len());

        for (idx, item) in entries_arr.iter().enumerate() {
            let e = item
                .as_object()
                .ok_or_else(|| format!("SOTA entry[{idx}] must be an object"))?;
            let id = req_str(e, "id")?.to_string();
            let domain = req_str(e, "domain")?.to_string();
            let method = req_str(e, "method")?.to_string();
            let metric_name = req_str(e, "metric_name")?.to_string();
            let value = req_f64(e, "value")?;
            let uncertainty_band = req_f64(e, "uncertainty_band")?;
            let citation = req_str(e, "citation")?.to_string();
            let protocol_tag = req_str(e, "protocol_tag")?.to_string();
            let notes = e
                .get("notes")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();

            if id.trim().is_empty()
                || domain.trim().is_empty()
                || method.trim().is_empty()
                || metric_name.trim().is_empty()
                || citation.trim().is_empty()
                || protocol_tag.trim().is_empty()
            {
                return Err(format!(
                    "SOTA entry[{idx}] ({id}) has an empty required string field"
                ));
            }
            if !value.is_finite() || !uncertainty_band.is_finite() || uncertainty_band < 0.0 {
                return Err(format!(
                    "SOTA entry[{idx}] ({id}) has non-finite value or negative uncertainty_band"
                ));
            }
            if !seen_ids.insert(id.clone()) {
                return Err(format!("duplicate SOTA entry id '{id}'"));
            }
            covered_domains.insert(domain.clone());
            entries.push(SotaEntry {
                id,
                domain,
                method,
                metric_name,
                value,
                uncertainty_band,
                citation,
                protocol_tag,
                notes,
            });
        }

        for required in PRIORITY_DOMAINS {
            if !covered_domains.contains(required) {
                return Err(format!(
                    "SOTA registry is missing required priority domain '{required}'"
                ));
            }
        }

        Ok(Self {
            schema_version,
            updated_at,
            domains,
            entries,
        })
    }

    /// Look up a SOTA entry by its unique id.
    pub fn get(&self, id: &str) -> Option<&SotaEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Return all entries belonging to a domain.
    pub fn by_domain(&self, domain: &str) -> Vec<&SotaEntry> {
        self.entries.iter().filter(|e| e.domain == domain).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .to_path_buf()
    }

    fn extract_rust_const_f64(source: &str, name: &str) -> f64 {
        let needle = format!("const {name}:");
        for line in source.lines() {
            if let Some(pos) = line.find(&needle) {
                let after = &line[pos + needle.len()..];
                if let Some(eq) = after.find('=') {
                    let rhs = after[eq + 1..].trim().trim_end_matches(';').trim();
                    return rhs
                        .parse::<f64>()
                        .unwrap_or_else(|e| panic!("failed to parse {name} = '{rhs}': {e}"));
                }
            }
        }
        panic!("constant `{name}` not found in source");
    }

    #[test]
    fn sota_registry_passes_schema_and_covers_all_six_domains() {
        let reg = SotaRegistry::load(&repo_root().join("benchmarks/sota_registry.json"))
            .expect("load benchmarks/sota_registry.json");
        assert_eq!(reg.schema_version, 1);
        for domain in PRIORITY_DOMAINS {
            assert!(
                !reg.by_domain(domain).is_empty(),
                "expected at least one SOTA entry for domain `{domain}`"
            );
        }
    }

    #[test]
    fn shd_paper_figures_constants_match_sota_registry() {
        let root = repo_root();
        let reg = SotaRegistry::load(&root.join("benchmarks/sota_registry.json"))
            .expect("load sota_registry.json");
        let paper_src =
            std::fs::read_to_string(root.join("binn-lab/src/paper_figures.rs")).expect("read");

        let checks = [
            ("FIELD_FRONTIER_LO", "shd_frontier_lo_dcls", false),
            ("FIELD_FRONTIER_HI", "shd_frontier_hi_s7", false),
            ("FIELD_STSC_SNN", "shd_stsc_snn", false),
            ("FIELD_TA_SNN", "shd_ta_snn", false),
            ("FIELD_NO_DELAY", "shd_no_delay_cramer", false),
            ("FIELD_NO_DELAY_SD", "shd_no_delay_cramer", true),
            ("FIELD_UNRESOLVABLE", "shd_unresolvable_band", false),
        ];

        for (const_name, sota_id, check_sd) in checks {
            let src_val = extract_rust_const_f64(&paper_src, const_name);
            let entry = reg
                .get(sota_id)
                .unwrap_or_else(|| panic!("missing SOTA entry `{sota_id}`"));
            let reg_val = if check_sd {
                entry.uncertainty_band
            } else {
                entry.value
            };
            assert!(
                (src_val - reg_val).abs() < 1e-9,
                "paper_figures::{const_name} ({src_val}) != sota_registry[{sota_id}] ({reg_val})"
            );
        }
    }

    #[test]
    fn shd_arch_ablation_constants_match_sota_registry() {
        let root = repo_root();
        let reg = SotaRegistry::load(&root.join("benchmarks/sota_registry.json"))
            .expect("load sota_registry.json");
        let ablation_src =
            std::fs::read_to_string(root.join("binn-lab/experiments/shd_arch_ablation.rs"))
                .expect("read");

        let checks = [
            ("REF_BPTT_DELAYS", "shd_ref_bptt_delays"),
            ("REF_EPROP", "shd_ref_eprop"),
            ("REF_ETLP", "shd_ref_etlp"),
        ];

        for (const_name, sota_id) in checks {
            let src_val = extract_rust_const_f64(&ablation_src, const_name);
            let entry = reg
                .get(sota_id)
                .unwrap_or_else(|| panic!("missing SOTA entry `{sota_id}`"));
            assert!(
                (src_val - entry.value).abs() < 1e-6,
                "shd_arch_ablation::{const_name} ({src_val}) != sota_registry[{sota_id}] ({})",
                entry.value
            );
        }
    }
}
