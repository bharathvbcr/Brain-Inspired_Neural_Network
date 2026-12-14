//! Declarative TOML control manifest parser and override enforcement.
//!
//! Pure-Rust parser (zero external crate dependencies) so `binn-falsify`
//! preserves the workspace `--locked` / GC2 dependency discipline.

use std::fmt;
use std::fs;
use std::path::Path;

use binn_engine::DendriteMode;
use binn_lab::FalsificationControls;

/// Embedded default manifest (`binn-falsify/controls.toml`).
pub const DEFAULT_CONTROLS_TOML: &str = include_str!("../controls.toml");

/// Canonical BINN evaluation gates supported by `binn-falsify`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GateId {
    G2,
    G3,
    G4,
    G5,
}

impl GateId {
    /// All four canonical gates in order.
    pub const ALL: [GateId; 4] = [GateId::G2, GateId::G3, GateId::G4, GateId::G5];

    /// Parse a case-insensitive gate identifier (`g2`, `c1`, `g3`, `c2`, `g4`, `r2`, `g5`, `efficiency`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "g2" | "c1" => Ok(Self::G2),
            "g3" | "c2" => Ok(Self::G3),
            "g4" | "r2" => Ok(Self::G4),
            "g5" | "efficiency" | "u20" => Ok(Self::G5),
            other => Err(format!(
                "unknown gate '{other}'; expected one of g2, g3, g4, g5"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::G2 => "g2",
            Self::G3 => "g3",
            Self::G4 => "g4",
            Self::G5 => "g5",
        }
    }

    /// True for post-G2 gates (G3, G4, G5) that require explicit
    /// `override_g2_for` acknowledgment inside the manifest.
    pub const fn requires_g2_override(self) -> bool {
        !matches!(self, Self::G2)
    }
}

impl fmt::Display for GateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The seven required falsification control families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlFamily {
    ShuffledLabels,
    FrozenWeights,
    ReadoutOnly,
    KwtaAblation,
    DendriteAblation,
    EligibilityAblation,
    NeuromodulationAblation,
}

impl ControlFamily {
    pub const ALL: [ControlFamily; 7] = [
        ControlFamily::ShuffledLabels,
        ControlFamily::FrozenWeights,
        ControlFamily::ReadoutOnly,
        ControlFamily::KwtaAblation,
        ControlFamily::DendriteAblation,
        ControlFamily::EligibilityAblation,
        ControlFamily::NeuromodulationAblation,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShuffledLabels => "shuffled-labels",
            Self::FrozenWeights => "frozen-weights",
            Self::ReadoutOnly => "readout-only",
            Self::KwtaAblation => "kwta-ablation",
            Self::DendriteAblation => "dendrite-ablation",
            Self::EligibilityAblation => "eligibility-ablation",
            Self::NeuromodulationAblation => "neuromodulation-ablation",
        }
    }
}

/// Concrete falsification / mechanistic ablation arms covering all seven families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlId {
    /// Negative control: shuffled training labels (features & test labels intact).
    ShuffledLabels,
    /// Negative control: frozen synaptic weights (zero plasticity).
    FrozenWeights,
    /// Mechanistic control: postsynaptic readout-only plasticity mask.
    ReadoutOnly,
    /// Mechanistic ablation: bypass k-WTA lateral inhibition.
    NoKwta,
    /// Dendrite ablation: collapse all synapses onto branch 0.
    SingleCompartment,
    /// Dendrite mechanistic mode: nonlinear plateau + coincidence + plateau-gated eligibility.
    NonlinearDendrite,
    /// Plasticity ablation: disable eligibility traces (`e ≡ 0`).
    NoEligibility,
    /// Neuromodulation ablation: disable modulators (`M ≡ 0`).
    NoModulator,
    /// Neuromodulation ablation: constant modulator (`M = 1.0`).
    ConstantModulator,
}

impl ControlId {
    /// Complete canonical control matrix (all 7 families, 9 concrete arms).
    pub const ALL: [ControlId; 9] = [
        ControlId::ShuffledLabels,
        ControlId::FrozenWeights,
        ControlId::ReadoutOnly,
        ControlId::NoKwta,
        ControlId::SingleCompartment,
        ControlId::NonlinearDendrite,
        ControlId::NoEligibility,
        ControlId::NoModulator,
        ControlId::ConstantModulator,
    ];

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "shuffled-labels" | "shuffled_labels" => Ok(Self::ShuffledLabels),
            "frozen-weights" | "frozen_weights" => Ok(Self::FrozenWeights),
            "readout-only" | "readout_only" => Ok(Self::ReadoutOnly),
            "no-kwta" | "no_kwta" | "kwta-ablation" => Ok(Self::NoKwta),
            "single-compartment" | "single_compartment" => Ok(Self::SingleCompartment),
            "nonlinear-dendrite" | "nonlinear_dendrite" | "nonlinear-plateau" => {
                Ok(Self::NonlinearDendrite)
            }
            "no-eligibility" | "no_eligibility" => Ok(Self::NoEligibility),
            "no-modulator" | "no_modulator" => Ok(Self::NoModulator),
            "constant-modulator" | "constant_modulator" => Ok(Self::ConstantModulator),
            other => Err(format!("unknown control '{other}'")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShuffledLabels => "shuffled-labels",
            Self::FrozenWeights => "frozen-weights",
            Self::ReadoutOnly => "readout-only",
            Self::NoKwta => "no-kwta",
            Self::SingleCompartment => "single-compartment",
            Self::NonlinearDendrite => "nonlinear-dendrite",
            Self::NoEligibility => "no-eligibility",
            Self::NoModulator => "no-modulator",
            Self::ConstantModulator => "constant-modulator",
        }
    }

    pub const fn family(self) -> ControlFamily {
        match self {
            Self::ShuffledLabels => ControlFamily::ShuffledLabels,
            Self::FrozenWeights => ControlFamily::FrozenWeights,
            Self::ReadoutOnly => ControlFamily::ReadoutOnly,
            Self::NoKwta => ControlFamily::KwtaAblation,
            Self::SingleCompartment | Self::NonlinearDendrite => ControlFamily::DendriteAblation,
            Self::NoEligibility => ControlFamily::EligibilityAblation,
            Self::NoModulator | Self::ConstantModulator => ControlFamily::NeuromodulationAblation,
        }
    }

    /// Convert to [`FalsificationControls`] for `binn-lab` runner hooks.
    pub fn to_controls(self) -> FalsificationControls {
        let mut c = FalsificationControls::baseline();
        match self {
            Self::ShuffledLabels => c.shuffled_labels = true,
            Self::FrozenWeights => c.frozen_weights = true,
            Self::ReadoutOnly => c.readout_only = true,
            Self::NoKwta => c.bypass_kwta = true,
            Self::SingleCompartment => c.dendrite_mode = DendriteMode::SingleCompartment,
            Self::NonlinearDendrite => c.dendrite_mode = DendriteMode::NonlinearPlateau,
            Self::NoEligibility => c.disable_eligibility = true,
            Self::NoModulator => c.disable_modulator = true,
            Self::ConstantModulator => c.constant_modulator = Some(1.0),
        }
        c
    }
}

impl fmt::Display for ControlId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declarative falsification manifest parsed from TOML.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlManifest {
    pub quick: bool,
    pub bootstrap_resamples: usize,
    pub alpha: f64,
    pub override_g2_for: Vec<GateId>,
    pub gates: Vec<GateId>,
    pub controls: Vec<ControlId>,
}

impl ControlManifest {
    /// Load the embedded default `controls.toml` manifest.
    pub fn default_manifest() -> Self {
        Self::from_toml_str(DEFAULT_CONTROLS_TOML)
            .expect("embedded controls.toml must parse cleanly")
    }

    /// Read and parse a manifest from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read manifest {}: {e}", path.display()))?;
        Self::from_toml_str(&text)
    }

    /// Parse a declarative TOML control manifest.
    ///
    /// Supports top-level key-value pairs (`quick`, `bootstrap_resamples`,
    /// `alpha`, `override_g2_for`, `gates`, `controls`), single-line and
    /// multi-line string arrays, and `#` comments.
    pub fn from_toml_str(input: &str) -> Result<Self, String> {
        let mut quick = false;
        let mut bootstrap_resamples = 1000usize;
        let mut alpha = 0.05f64;
        let mut override_g2_for: Vec<GateId> = Vec::new();
        let mut gates: Vec<GateId> = Vec::new();
        let mut controls: Vec<ControlId> = Vec::new();

        // Strip `#` comments outside quoted strings and join multi-line arrays.
        let mut logical_lines: Vec<String> = Vec::new();
        let mut acc = String::new();
        let mut bracket_depth: i32 = 0;

        for raw_line in input.lines() {
            let clean = strip_comment(raw_line).trim();
            if clean.is_empty() {
                continue;
            }
            if !acc.is_empty() {
                acc.push(' ');
            }
            acc.push_str(clean);
            for ch in clean.chars() {
                match ch {
                    '[' => bracket_depth += 1,
                    ']' => bracket_depth -= 1,
                    _ => {}
                }
            }
            if bracket_depth <= 0 {
                logical_lines.push(std::mem::take(&mut acc));
                bracket_depth = 0;
            }
        }
        if !acc.is_empty() {
            logical_lines.push(acc);
        }

        for line in logical_lines {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('[') {
                // Ignore section headers for forward compatibility.
                continue;
            }
            let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
                return Err(format!("invalid TOML line (missing '='): {trimmed}"));
            };
            let key = raw_key.trim();
            let val = raw_val.trim();
            match key {
                "quick" => {
                    quick = match val {
                        "true" => true,
                        "false" => false,
                        other => return Err(format!("invalid boolean for quick: '{other}'")),
                    };
                }
                "bootstrap_resamples" => {
                    bootstrap_resamples = val
                        .parse::<usize>()
                        .map_err(|_| format!("invalid usize for bootstrap_resamples: '{val}'"))?;
                }
                "alpha" => {
                    alpha = val
                        .parse::<f64>()
                        .map_err(|_| format!("invalid f64 for alpha: '{val}'"))?;
                    if !(0.0..1.0).contains(&alpha) {
                        return Err(format!("alpha must be in (0, 1), got {alpha}"));
                    }
                }
                "override_g2_for" => {
                    override_g2_for.clear();
                    for item in parse_string_array(val)? {
                        if item.eq_ignore_ascii_case("all") {
                            override_g2_for = vec![GateId::G3, GateId::G4, GateId::G5];
                            break;
                        }
                        let g = GateId::parse(&item)?;
                        if !override_g2_for.contains(&g) {
                            override_g2_for.push(g);
                        }
                    }
                }
                "gates" => {
                    gates.clear();
                    for item in parse_string_array(val)? {
                        let g = GateId::parse(&item)?;
                        if !gates.contains(&g) {
                            gates.push(g);
                        }
                    }
                }
                "controls" => {
                    controls.clear();
                    for item in parse_string_array(val)? {
                        let c = ControlId::parse(&item)?;
                        if !controls.contains(&c) {
                            controls.push(c);
                        }
                    }
                }
                other => {
                    return Err(format!("unknown manifest key '{other}'"));
                }
            }
        }

        if gates.is_empty() {
            gates = GateId::ALL.to_vec();
        }
        if controls.is_empty() {
            controls = ControlId::ALL.to_vec();
        }

        Ok(Self {
            quick,
            bootstrap_resamples,
            alpha,
            override_g2_for,
            gates,
            controls,
        })
    }

    /// Enforce explicit `override_g2_for` acknowledgment inside the manifest
    /// before executing any post-G2 gate adapter (G3, G4, or G5).
    pub fn validate_overrides(&self, requested_gates: &[GateId]) -> Result<(), String> {
        let missing: Vec<&'static str> = requested_gates
            .iter()
            .copied()
            .filter(|g| g.requires_g2_override() && !self.override_g2_for.contains(g))
            .map(GateId::as_str)
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "refusing to run post-G2 gate(s) [{}] without explicit override_g2_for acknowledgment in manifest (or --override-g2-for)",
                missing.join(", ")
            ))
        }
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_string_array(val: &str) -> Result<Vec<String>, String> {
    let s = val.trim();
    if !(s.starts_with('[') && s.ends_with(']')) {
        return Err(format!("expected TOML array '[...]', got '{s}'"));
    }
    let inner = s[1..s.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for raw in inner.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        if !(item.starts_with('"') && item.ends_with('"') && item.len() >= 2) {
            return Err(format!("expected quoted string in array, got '{item}'"));
        }
        out.push(item[1..item.len() - 1].to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_manifest_covers_all_gates_and_all_seven_control_families() {
        let m = ControlManifest::default_manifest();
        assert_eq!(
            m.gates,
            vec![GateId::G2, GateId::G3, GateId::G4, GateId::G5]
        );
        assert!(m.validate_overrides(&m.gates).is_ok());

        for fam in ControlFamily::ALL {
            assert!(
                m.controls.iter().any(|c| c.family() == fam),
                "default manifest missing control family {:?}",
                fam
            );
        }
    }

    #[test]
    fn manifest_rejects_post_g2_gates_without_override_acknowledgment() {
        let toml = r#"
quick = true
gates = ["g2", "g3", "g4", "g5"]
override_g2_for = []
"#;
        let m = ControlManifest::from_toml_str(toml).expect("valid TOML");
        assert!(m.validate_overrides(&[GateId::G2]).is_ok());
        let err = m
            .validate_overrides(&[GateId::G2, GateId::G3, GateId::G5])
            .expect_err("must reject G3 and G5 without override_g2_for");
        assert!(err.contains("g3"));
        assert!(err.contains("g5"));
    }
}
