//! Shared falsification controls and mechanistic ablations (`ControlSpec`)
//! across `binn-lab` harnesses (Gates G2, G3, G4, and G5).
//!
//! `ControlSpec::None` is the default and is intentionally excluded from config
//! FNV-1a hashes so archived hashes (`c1-118207fbc3eaba53`, `c2-*`,
//! `r2-afafa0fa6f43e3fc`) stay bit-identical.

use binn_engine::DendriteMode;

/// Falsification control or mechanistic ablation applied to an experiment arm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ControlSpec {
    /// No control / ablation (default main arm; excluded from config hash).
    #[default]
    None,
    /// Negative control: deterministically shuffle training labels on the frozen
    /// split while leaving held-out test labels untouched.
    ShuffledLabels,
    /// Negative control: freeze all synaptic weights at initialization (skip all
    /// plasticity updates while preserving forward dynamics).
    FrozenWeights,
    /// Negative control: update only synapses targeting readout cells; leave all
    /// hidden synapses frozen.
    ReadoutOnly,
    /// Mechanistic ablation: bypass k-WTA / soft-k-WTA so all positive-membrane
    /// hidden cells fire without top-k competition.
    NoKwta,
    /// Mechanistic ablation: collapse multi-compartment dendrites into a single
    /// compartment (`DendriteMode::SingleCompartment`).
    SingleCompartment,
    /// Mechanistic ablation: disable eligibility traces (`e ≡ 0`).
    NoEligibility,
    /// Mechanistic ablation: disable neuromodulation (`M ≡ 0`).
    NoModulator,
    /// Extended dendritic mode: nonlinear dendritic plateau gain +
    /// `PlateauGatedEligibility`.
    NonlinearPlateau,
    /// Extended eligibility ablation: zero-memory co-firing (`|Δt| <= 1` tick).
    ZeroMemoryEligibility,
    /// Extended modulator ablation: constant modulator (`M ≡ 1.0`, unmodulated STDP).
    ConstantModulator,
}

/// Predefined suite of controls runnable in a single CLI invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControlSuite {
    /// All seven canonical controls (3 negative controls + 4 mechanistic ablations).
    All,
    /// The three negative falsification controls.
    Negative,
    /// The four canonical mechanistic ablations.
    Ablations,
}

impl ControlSuite {
    /// Canonical CLI name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Negative => "negative",
            Self::Ablations => "ablations",
        }
    }

    /// Parse a `--control-suite` argument.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Some(Self::All),
            "negative" | "neg" => Some(Self::Negative),
            "ablations" | "ablation" | "mech" => Some(Self::Ablations),
            _ => None,
        }
    }

    /// Ordered slice of controls in this suite.
    #[inline]
    pub const fn controls(self) -> &'static [ControlSpec] {
        match self {
            Self::All => &[
                ControlSpec::ShuffledLabels,
                ControlSpec::FrozenWeights,
                ControlSpec::ReadoutOnly,
                ControlSpec::NoKwta,
                ControlSpec::SingleCompartment,
                ControlSpec::NoEligibility,
                ControlSpec::NoModulator,
            ],
            Self::Negative => &[
                ControlSpec::ShuffledLabels,
                ControlSpec::FrozenWeights,
                ControlSpec::ReadoutOnly,
            ],
            Self::Ablations => &[
                ControlSpec::NoKwta,
                ControlSpec::SingleCompartment,
                ControlSpec::NoEligibility,
                ControlSpec::NoModulator,
            ],
        }
    }
}

impl ControlSpec {
    /// Canonical kebab-case identifier used in CLI flags, logs, and reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ShuffledLabels => "shuffled-labels",
            Self::FrozenWeights => "frozen-weights",
            Self::ReadoutOnly => "readout-only",
            Self::NoKwta => "no-kwta",
            Self::SingleCompartment => "single-compartment",
            Self::NoEligibility => "no-eligibility",
            Self::NoModulator => "no-modulator",
            Self::NonlinearPlateau => "nonlinear-plateau",
            Self::ZeroMemoryEligibility => "zero-memory-eligibility",
            Self::ConstantModulator => "constant-modulator",
        }
    }

    /// High-level category for report tables.
    #[inline]
    pub const fn category(self) -> &'static str {
        match self {
            Self::None => "baseline",
            Self::ShuffledLabels | Self::FrozenWeights | Self::ReadoutOnly => "negative",
            Self::NoKwta
            | Self::SingleCompartment
            | Self::NoEligibility
            | Self::NoModulator
            | Self::ZeroMemoryEligibility
            | Self::ConstantModulator => "ablation",
            Self::NonlinearPlateau => "mechanism",
        }
    }

    /// Parse a `--control` argument.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "baseline" => Some(Self::None),
            "shuffled-labels" | "shuffle-labels" | "shuffled" => Some(Self::ShuffledLabels),
            "frozen-weights" | "frozen" | "no-plasticity" => Some(Self::FrozenWeights),
            "readout-only" | "readout" => Some(Self::ReadoutOnly),
            "no-kwta" | "no-wta" | "bypass-kwta" => Some(Self::NoKwta),
            "single-compartment" | "single-comp" | "no-dendrites" => Some(Self::SingleCompartment),
            "no-eligibility" | "no-elig" => Some(Self::NoEligibility),
            "no-modulator" | "no-mod" => Some(Self::NoModulator),
            "nonlinear-plateau" | "plateau" => Some(Self::NonlinearPlateau),
            "zero-memory-eligibility" | "zero-memory" | "co-firing" => {
                Some(Self::ZeroMemoryEligibility)
            }
            "constant-modulator" | "unmodulated-stdp" | "const-mod" => {
                Some(Self::ConstantModulator)
            }
            _ => None,
        }
    }

    /// Stable non-zero FNV-1a domain tag (zero for [`ControlSpec::None`]).
    #[inline]
    pub const fn hash_tag(self) -> u64 {
        match self {
            Self::None => 0,
            Self::ShuffledLabels => 0xC712_0001,
            Self::FrozenWeights => 0xC712_0002,
            Self::ReadoutOnly => 0xC712_0003,
            Self::NoKwta => 0xC712_0004,
            Self::SingleCompartment => 0xC712_0005,
            Self::NoEligibility => 0xC712_0006,
            Self::NoModulator => 0xC712_0007,
            Self::NonlinearPlateau => 0xC712_0008,
            Self::ZeroMemoryEligibility => 0xC712_0009,
            Self::ConstantModulator => 0xC712_000A,
        }
    }

    /// Effective [`DendriteMode`] when this control is active on top of `base`.
    #[inline]
    pub const fn effective_dendrite_mode(self, base: DendriteMode) -> DendriteMode {
        match self {
            Self::SingleCompartment => DendriteMode::SingleCompartment,
            Self::NonlinearPlateau => DendriteMode::NonlinearPlateau,
            _ => base,
        }
    }

    /// Human-readable list of all accepted `--control` names.
    pub const fn valid_names_help() -> &'static str {
        "shuffled-labels, frozen-weights, readout-only, no-kwta, single-compartment, \
         no-eligibility, no-modulator, nonlinear-plateau, zero-memory-eligibility, \
         constant-modulator"
    }
}

/// Append a control to `dest` without duplicates, preserving first-seen order.
pub fn push_unique_control(dest: &mut Vec<ControlSpec>, ctrl: ControlSpec) {
    if ctrl != ControlSpec::None && !dest.contains(&ctrl) {
        dest.push(ctrl);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn control_suites_cover_seven_canonical_controls() {
        assert_eq!(ControlSuite::Negative.controls().len(), 3);
        assert_eq!(ControlSuite::Ablations.controls().len(), 4);
        assert_eq!(ControlSuite::All.controls().len(), 7);
        let all: HashSet<_> = ControlSuite::All.controls().iter().copied().collect();
        assert_eq!(all.len(), 7);
        for &c in ControlSuite::Negative.controls() {
            assert!(all.contains(&c));
        }
        for &c in ControlSuite::Ablations.controls() {
            assert!(all.contains(&c));
        }
    }

    #[test]
    fn parse_and_as_str_round_trip_and_distinct_hash_tags() {
        let all_variants = [
            ControlSpec::None,
            ControlSpec::ShuffledLabels,
            ControlSpec::FrozenWeights,
            ControlSpec::ReadoutOnly,
            ControlSpec::NoKwta,
            ControlSpec::SingleCompartment,
            ControlSpec::NoEligibility,
            ControlSpec::NoModulator,
            ControlSpec::NonlinearPlateau,
            ControlSpec::ZeroMemoryEligibility,
            ControlSpec::ConstantModulator,
        ];
        let mut tags = HashSet::new();
        for v in all_variants {
            assert_eq!(ControlSpec::parse(v.as_str()), Some(v));
            assert!(tags.insert(v.hash_tag()), "duplicate hash_tag for {v:?}");
        }
        assert_eq!(ControlSpec::None.hash_tag(), 0);
    }
}
