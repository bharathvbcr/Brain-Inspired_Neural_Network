//! Schema and single-source-of-truth sync test for `benchmarks/sota_registry.json`.
//!
//! Verifies that:
//! 1. All six priority domains have SOTA entries with citations and protocol tags.
//! 2. Every registered `DomainBenchmark::sota_entry_id()` resolves in `SotaRegistry`.
//! 3. Every SHD SOTA constant in `binn-lab/src/paper_figures.rs` and
//!    `binn-lab/experiments/shd_arch_ablation.rs` matches `benchmarks/sota_registry.json`.

use std::fs;
use std::path::{Path, PathBuf};

use binn_suite::{all_domains, DomainId, SotaRegistry};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn parse_rust_float_const(source: &str, name: &str) -> f64 {
    let needle = format!("const {name}:");
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.contains(&needle) {
            let rhs = trimmed
                .split('=')
                .nth(1)
                .expect("const assignment")
                .trim()
                .trim_end_matches(';')
                .trim();
            return rhs
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("failed to parse {name} = `{rhs}`: {e}"));
        }
    }
    panic!("constant `{name}` not found in source");
}

#[test]
fn sota_registry_covers_all_six_domains_and_matches_disk() {
    let embedded = SotaRegistry::load_embedded().expect("embedded registry");
    let disk_path = workspace_root().join("benchmarks/sota_registry.json");
    let from_disk = SotaRegistry::load_from_path(&disk_path).expect("disk registry");

    assert_eq!(embedded.entries().len(), from_disk.entries().len());
    for domain in DomainId::ALL {
        let entries = embedded.for_domain(domain);
        assert!(
            !entries.is_empty(),
            "domain {} must have >= 1 SOTA entry",
            domain.as_str()
        );
        for entry in entries {
            assert!(!entry.citation.trim().is_empty());
            assert!(!entry.protocol_tags.is_empty());
        }
    }

    for domain in all_domains() {
        let entry = embedded.get(domain.sota_entry_id()).unwrap_or_else(|| {
            panic!(
                "domain {} SOTA id `{}` missing from benchmarks/sota_registry.json",
                domain.domain_id(),
                domain.sota_entry_id()
            )
        });
        assert_eq!(entry.domain, domain.domain_id());
    }
}

#[test]
fn paper_figures_and_shd_arch_ablation_constants_resolve_from_sota_registry() {
    let reg = SotaRegistry::load_embedded().expect("embedded registry");
    let root = workspace_root();

    let paper_figures = fs::read_to_string(root.join("binn-lab/src/paper_figures.rs"))
        .expect("read binn-lab/src/paper_figures.rs");
    let shd_ablation = fs::read_to_string(root.join("binn-lab/experiments/shd_arch_ablation.rs"))
        .expect("read binn-lab/experiments/shd_arch_ablation.rs");

    let paper_checks = [
        ("FIELD_FRONTIER_LO", "paper_figures::FIELD_FRONTIER_LO"),
        ("FIELD_FRONTIER_HI", "paper_figures::FIELD_FRONTIER_HI"),
        ("FIELD_STSC_SNN", "paper_figures::FIELD_STSC_SNN"),
        ("FIELD_TA_SNN", "paper_figures::FIELD_TA_SNN"),
        ("FIELD_NO_DELAY", "paper_figures::FIELD_NO_DELAY"),
        ("FIELD_UNRESOLVABLE", "paper_figures::FIELD_UNRESOLVABLE"),
    ];
    for (const_name, registry_key) in paper_checks {
        let code_val = parse_rust_float_const(&paper_figures, const_name);
        let entry = reg.by_source_constant(registry_key).unwrap_or_else(|| {
            panic!("missing sota_registry entry for `{registry_key}`");
        });
        assert!(
            (code_val - entry.metric_value).abs() < 1e-6,
            "{const_name} drift: code={code_val}, sota_registry={}",
            entry.metric_value
        );
    }

    // Also verify FIELD_NO_DELAY_SD matches shd_cramer_no_delay.metric_sd.
    let sd_code = parse_rust_float_const(&paper_figures, "FIELD_NO_DELAY_SD");
    let cramer = reg
        .by_source_constant("paper_figures::FIELD_NO_DELAY")
        .expect("cramer entry");
    assert!(
        (sd_code - cramer.metric_sd.expect("cramer metric_sd")).abs() < 1e-6,
        "FIELD_NO_DELAY_SD drift: code={sd_code}, sota_registry={:?}",
        cramer.metric_sd
    );

    let ablation_checks = [
        ("REF_BPTT_DELAYS", "shd_arch_ablation::REF_BPTT_DELAYS"),
        ("REF_EPROP", "shd_arch_ablation::REF_EPROP"),
        ("REF_ETLP", "shd_arch_ablation::REF_ETLP"),
    ];
    for (const_name, registry_key) in ablation_checks {
        let code_val = parse_rust_float_const(&shd_ablation, const_name);
        let entry = reg.by_source_constant(registry_key).unwrap_or_else(|| {
            panic!("missing sota_registry entry for `{registry_key}`");
        });
        assert!(
            (code_val - entry.metric_value).abs() < 1e-6,
            "{const_name} drift: code={code_val}, sota_registry={}",
            entry.metric_value
        );
    }
}
