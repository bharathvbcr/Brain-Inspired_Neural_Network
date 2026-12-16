//! Declarative benchmark suite manifest loader and deterministic config hashing.

use std::collections::BTreeSet;
use std::path::Path;

use crate::instrument_status::CampaignKind;
use crate::suite::json::{parse_json, req_f64, req_str, req_u64, JsonValue};

/// Prefix for suite-level deterministic configuration hashes.
pub const SUITE_HASH_PREFIX: &str = "suite-";

/// Declarative configuration for one priority domain in `benchmarks/suite_manifest.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainSpec {
    pub id: String,
    pub title: String,
    pub runner_kind: String,
    pub campaign_kind: CampaignKind,
    pub scientific_seeds: Vec<u64>,
    pub quick_seeds: Vec<u64>,
    pub param_budget: usize,
    pub matched_baseline: String,
    pub kill_gate_floor: f32,
    pub sota_ref_id: String,
}

impl DomainSpec {
    pub fn active_seeds(&self, quick: bool) -> &[u64] {
        if quick {
            &self.quick_seeds
        } else {
            &self.scientific_seeds
        }
    }

    /// Deterministic FNV-1a 64-bit hash for this domain configuration.
    pub fn config_hash(&self, quick: bool, protocol_version: u64) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        mix_u64(&mut h, protocol_version);
        mix_str(&mut h, &self.id);
        mix_str(&mut h, &self.runner_kind);
        mix_str(&mut h, self.campaign_kind.as_str());
        mix_u64(&mut h, if quick { 1 } else { 0 });
        for &s in self.active_seeds(quick) {
            mix_u64(&mut h, s);
        }
        mix_u64(&mut h, self.param_budget as u64);
        mix_str(&mut h, &self.matched_baseline);
        mix_u64(&mut h, self.kill_gate_floor.to_bits() as u64);
        mix_str(&mut h, &self.sota_ref_id);
        format!("{SUITE_HASH_PREFIX}{}-{h:016x}", self.id)
    }
}

/// Top-level benchmark suite manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteManifest {
    pub schema_version: u64,
    pub suite_name: String,
    pub protocol_version: u64,
    pub sota_registry_path: String,
    pub domains: Vec<DomainSpec>,
}

impl SuiteManifest {
    /// Load and validate a suite manifest from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read suite manifest {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// Parse and validate a suite manifest JSON string.
    pub fn parse(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "suite manifest root must be a JSON object".to_string())?;

        let schema_version = req_u64(obj, "schema_version")?;
        if schema_version == 0 {
            return Err("manifest schema_version must be >= 1".to_string());
        }
        let suite_name = req_str(obj, "suite_name")?.to_string();
        let protocol_version = req_u64(obj, "protocol_version")?;
        let sota_registry_path = req_str(obj, "sota_registry_path")?.to_string();

        let domains_arr = obj
            .get("domains")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "manifest missing 'domains' array".to_string())?;
        if domains_arr.is_empty() {
            return Err("manifest 'domains' array must not be empty".to_string());
        }

        let mut seen = BTreeSet::new();
        let mut domains = Vec::with_capacity(domains_arr.len());
        for (idx, item) in domains_arr.iter().enumerate() {
            let d = item
                .as_object()
                .ok_or_else(|| format!("manifest domains[{idx}] must be an object"))?;
            let id = req_str(d, "id")?.to_string();
            if !seen.insert(id.clone()) {
                return Err(format!("duplicate domain id '{id}' in manifest"));
            }
            let title = req_str(d, "title")?.to_string();
            let runner_kind = req_str(d, "runner_kind")?.to_string();
            let campaign_kind = parse_campaign_kind(req_str(d, "campaign_kind")?)?;
            let scientific_seeds = parse_seed_list(d.get("scientific_seeds"), "scientific_seeds")?;
            let quick_seeds = parse_seed_list(d.get("quick_seeds"), "quick_seeds")?;
            let param_budget = req_u64(d, "param_budget")? as usize;
            let matched_baseline = req_str(d, "matched_baseline")?.to_string();
            let kill_gate_floor = req_f64(d, "kill_gate_floor")? as f32;
            let sota_ref_id = req_str(d, "sota_ref_id")?.to_string();

            domains.push(DomainSpec {
                id,
                title,
                runner_kind,
                campaign_kind,
                scientific_seeds,
                quick_seeds,
                param_budget,
                matched_baseline,
                kill_gate_floor,
                sota_ref_id,
            });
        }

        Ok(Self {
            schema_version,
            suite_name,
            protocol_version,
            sota_registry_path,
            domains,
        })
    }

    /// Filter domains by an optional list of domain ids.
    pub fn select_domains(&self, filter: Option<&[String]>) -> Result<Vec<DomainSpec>, String> {
        let Some(names) = filter else {
            return Ok(self.domains.clone());
        };
        let mut selected = Vec::new();
        for name in names {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let spec = self
                .domains
                .iter()
                .find(|d| d.id == trimmed)
                .ok_or_else(|| {
                    let known: Vec<&str> = self.domains.iter().map(|d| d.id.as_str()).collect();
                    format!(
                        "unknown domain '{trimmed}'; known domains: {}",
                        known.join(", ")
                    )
                })?;
            selected.push(spec.clone());
        }
        if selected.is_empty() {
            return Err("--domains filter selected zero domains".to_string());
        }
        Ok(selected)
    }

    /// Deterministic FNV-1a 64-bit hash over the selected domains and schedule mode.
    pub fn suite_config_hash(&self, selected: &[DomainSpec], quick: bool) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        mix_u64(&mut h, self.schema_version);
        mix_str(&mut h, &self.suite_name);
        mix_u64(&mut h, self.protocol_version);
        mix_u64(&mut h, if quick { 1 } else { 0 });
        for d in selected {
            mix_str(&mut h, &d.config_hash(quick, self.protocol_version));
        }
        format!("{SUITE_HASH_PREFIX}{h:016x}")
    }
}

fn parse_campaign_kind(raw: &str) -> Result<CampaignKind, String> {
    match raw {
        "calibration" => Ok(CampaignKind::Calibration),
        "parity" => Ok(CampaignKind::Parity),
        "harness-validation" => Ok(CampaignKind::HarnessValidation),
        "local-learning" => Ok(CampaignKind::LocalLearning),
        "transfer" => Ok(CampaignKind::Transfer),
        "optimizer" => Ok(CampaignKind::Optimizer),
        other => Err(format!("unknown campaign_kind '{other}'")),
    }
}

fn parse_seed_list(val: Option<&JsonValue>, field: &str) -> Result<Vec<u64>, String> {
    let arr = val
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array '{field}'"))?;
    if arr.is_empty() {
        return Err(format!("'{field}' must contain at least one seed"));
    }
    let mut seeds = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_u64()
            .ok_or_else(|| format!("every seed in '{field}' must be a non-negative integer"))?;
        seeds.push(s);
    }
    Ok(seeds)
}

fn mix_u64(h: &mut u64, word: u64) {
    *h ^= word;
    *h = (*h).wrapping_mul(0x0100_0000_01b3);
}

fn mix_str(h: &mut u64, s: &str) {
    for b in s.as_bytes() {
        mix_u64(h, *b as u64);
    }
    mix_u64(h, 0xff);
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

    #[test]
    fn manifest_loads_six_domains_and_hashes_deterministically() {
        let manifest = SuiteManifest::load(&repo_root().join("benchmarks/suite_manifest.json"))
            .expect("load suite_manifest.json");
        assert_eq!(manifest.domains.len(), 6);
        let h1 = manifest.suite_config_hash(&manifest.domains, true);
        let h2 = manifest.suite_config_hash(&manifest.domains, true);
        let h_sci = manifest.suite_config_hash(&manifest.domains, false);
        assert_eq!(h1, h2);
        assert_ne!(h1, h_sci);
        assert!(h1.starts_with(SUITE_HASH_PREFIX));
    }
}
