//! R2 protocol-v2 / Gate G4 configuration and stable hashing (`r2-v2-*`).
//!
//! Separate from frozen protocol-v1 `r2-afafa0fa6f43e3fc` (`r2_config.rs`) and
//! `r2-credit-2f5647981724c62b` (`r2_credit_config.rs`), which remain immutable
//! for historical replay.
//!
//! Protocol v2 executes multi-area [`binn_areas::Hub`] graphs inside
//! [`binn_engine::Engine`] with LIF cells, `LatencyEncoder`, per-area `k_wta`,
//! `ThreeFactor` plasticity (with optional directed credit via
//! `FixedRandomFeedback` or `ReinforceFeedback`), `ReadoutAudit` +
//! `StimulusProbe`, positive-control / activity-sparsity validity checks, and
//! confidence-bounded curve classification.
//!
//! Gate G4 is a **DECISION** gate (not a kill): a healthy non-plateauing curve
//! *justifies the next order of magnitude* — it is **not** proof the curve
//! continues to 10⁴–10⁶ areas.

use binn_core::Tick;

use crate::guards::Z_95;

/// Prefix for protocol-v2 R2 config hashes (distinct from frozen `r2-` and `r2-credit-`).
pub const R2_V2_HASH_PREFIX: &str = "r2-v2-";

/// Scientific protocol version mixed into every protocol-v2 R2 config hash.
pub const R2_V2_PROTOCOL_VERSION: u64 = 2;

/// Experiment name for the default protocol-v2 R2 preset.
pub const R2_V2_EXPERIMENT: &str = "r2-v2";

/// Plasticity / credit-assignment mode for protocol-v2 spiking Gate G4 runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum R2V2CreditMode {
    /// Local broadcast reward modulator (`Modulators::reward`) via `ThreeFactor`.
    LocalThreeFactor,
    /// Directed graded feedback (`FixedRandomFeedback`) via `ThreeFactor::update_with_credit_counted`.
    GradedDfa,
    /// Directed REINFORCE × frozen per-neuron feedback (`ReinforceFeedback`) via `ThreeFactor`.
    ReinforceFb,
}

impl R2V2CreditMode {
    /// Stable lowercase label for CLI, hashes, and markdown reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalThreeFactor => "local-three-factor",
            Self::GradedDfa => "graded-dfa",
            Self::ReinforceFb => "reinforce-fb",
        }
    }

    /// Parse a CLI credit-mode argument.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" | "local-three-factor" | "three-factor" => Some(Self::LocalThreeFactor),
            "dfa" | "graded-dfa" => Some(Self::GradedDfa),
            "rfb" | "reinforce" | "reinforce-fb" => Some(Self::ReinforceFb),
            _ => None,
        }
    }

    const fn hash_tag(self) -> u64 {
        match self {
            Self::LocalThreeFactor => 1,
            Self::GradedDfa => 2,
            Self::ReinforceFb => 3,
        }
    }
}

/// Public, hashable protocol-v2 R2 configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct R2V2Config {
    /// Experiment name (`"r2-v2"`, …).
    pub experiment: String,
    /// Master seed (fresh lineage distinct from frozen v1 `0xA200_0000_0001`).
    pub master_seed: u64,
    /// Number of independent seeds per area count.
    pub n_seeds: usize,
    /// Inclusive minimum number of areas.
    pub min_areas: usize,
    /// Inclusive maximum number of areas (disclosed sweep ceiling; never extrapolate to 10⁴).
    pub max_areas: usize,
    /// Step between area counts.
    pub area_step: usize,
    /// Cells per area.
    pub cells_per_area: usize,
    /// Per-area k-WTA cap.
    pub k_wta: usize,
    /// Intra-area edge probability.
    pub p_intra: f32,
    /// Inter-area edge probability.
    pub p_inter: f32,
    /// Training trials per `(seed, n_areas)` point.
    pub n_train: usize,
    /// Evaluation trials per `(seed, n_areas)` point (must be >= `MIN_EVAL_SAMPLES` for non-underpowered audit).
    pub n_test: usize,
    /// `ThreeFactor` learning rate `η`.
    pub eta: f32,
    /// `ThreeFactor` weight decay `λ`.
    pub lambda: f32,
    /// `ThreeFactor` eligibility decay constant `τ_e`.
    pub tau_e: f32,
    /// Maximum latency delay (ticks) for [`binn_data::LatencyEncoder`].
    pub latency_max_delay: Tick,
    /// Plasticity / credit mode applied on `binn_engine::Engine`.
    pub credit_mode: R2V2CreditMode,
    /// Preregistered chance floor for the final-point 95% lower confidence bound.
    /// Binary majority chance is 0.50; 0.55 requires clearing chance by 5 percentage points.
    pub chance_floor: f32,
    /// Plateau detection (absolute accuracy points): `last - first < plateau_abs_eps` => plateau.
    pub plateau_abs_eps: f32,
    /// Mid-curve collapse / degrade detection (absolute accuracy points):
    /// `last + degrade_abs_eps < peak` unconditionally triggers `Degrade`, even when `last >= first`.
    pub degrade_abs_eps: f32,
    /// Z-multiplier for two-sided 95% confidence bounds (`1.96`).
    pub confidence_z: f32,
    /// Minimum positive-control accuracy required for a valid harness.
    pub positive_control_min_accuracy: f32,
    /// Minimum allowed mean activity sparsity for a valid harness.
    pub activity_sparsity_min: f32,
    /// Maximum allowed mean activity sparsity for a valid harness.
    pub activity_sparsity_max: f32,
    /// Minimum scientific seeds for a non-PILOT G4 decision.
    pub scientific_n_seeds: usize,
    /// When true, short PILOT schedule (never emits scientific GO or NO-GO).
    pub quick: bool,
    /// Explicit kill-gate override acknowledgment (not mixed into hash).
    pub kill_gate_override: bool,
}

impl R2V2Config {
    /// Default scientific protocol-v2 R2 schedule (local `ThreeFactor`, 3..=24 step 3, 8 seeds).
    pub fn scientific() -> Self {
        Self {
            experiment: R2_V2_EXPERIMENT.into(),
            master_seed: 0xA202_0000_0001,
            n_seeds: 8,
            min_areas: 3,
            max_areas: 24,
            area_step: 3,
            cells_per_area: 16,
            k_wta: 2,
            p_intra: 0.35,
            p_inter: 0.05,
            n_train: 300,
            n_test: 100,
            eta: 0.08,
            lambda: 0.001,
            tau_e: 20.0,
            latency_max_delay: 8,
            credit_mode: R2V2CreditMode::LocalThreeFactor,
            chance_floor: 0.55,
            plateau_abs_eps: 0.02,
            degrade_abs_eps: 0.05,
            confidence_z: Z_95,
            positive_control_min_accuracy: 0.70,
            activity_sparsity_min: 0.01,
            activity_sparsity_max: 0.50,
            scientific_n_seeds: 8,
            quick: false,
            kill_gate_override: false,
        }
    }

    /// Quick/PILOT protocol-v2 schedule (tiny disclosed sweep: 3, 6, 9; 2 seeds).
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.experiment = format!("{R2_V2_EXPERIMENT}-quick");
        c.quick = true;
        c.n_seeds = 2;
        c.min_areas = 3;
        c.max_areas = 9;
        c.area_step = 3;
        c.cells_per_area = 8;
        c.k_wta = 1;
        c.n_train = 80;
        c.n_test = 60;
        c
    }

    /// Scientific protocol-v2 schedule using directed `FixedRandomFeedback` (graded DFA).
    pub fn scientific_dfa() -> Self {
        let mut c = Self::scientific();
        c.experiment = format!("{R2_V2_EXPERIMENT}-dfa");
        c.credit_mode = R2V2CreditMode::GradedDfa;
        c
    }

    /// Scientific protocol-v2 schedule using directed `ReinforceFeedback`.
    pub fn scientific_reinforce_fb() -> Self {
        let mut c = Self::scientific();
        c.experiment = format!("{R2_V2_EXPERIMENT}-reinforce-fb");
        c.credit_mode = R2V2CreditMode::ReinforceFb;
        c
    }

    /// Known presets for hash round-trips.
    pub fn known_presets() -> Vec<Self> {
        vec![
            Self::scientific(),
            Self::quick(),
            Self::scientific_dfa(),
            Self::scientific_reinforce_fb(),
        ]
    }

    /// Reproduce a run from a previously printed hex hash of a known preset.
    pub fn from_hash(hash: &str) -> Option<Self> {
        let h = hash
            .trim()
            .trim_start_matches("0x")
            .trim_start_matches(R2_V2_HASH_PREFIX)
            .to_lowercase();
        for preset in Self::known_presets() {
            if h == format!("{:016x}", preset.hash()) {
                return Some(preset);
            }
        }
        None
    }

    /// Stable FNV-1a fingerprint. `kill_gate_override` is not mixed in.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, R2_V2_PROTOCOL_VERSION);
        for b in self.experiment.as_bytes() {
            mix(&mut h, *b as u64);
        }
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.min_areas as u64);
        mix(&mut h, self.max_areas as u64);
        mix(&mut h, self.area_step as u64);
        mix(&mut h, self.cells_per_area as u64);
        mix(&mut h, self.k_wta as u64);
        mix(&mut h, self.p_intra.to_bits() as u64);
        mix(&mut h, self.p_inter.to_bits() as u64);
        mix(&mut h, self.n_train as u64);
        mix(&mut h, self.n_test as u64);
        mix(&mut h, self.eta.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.latency_max_delay);
        mix(&mut h, self.credit_mode.hash_tag());
        mix(&mut h, self.chance_floor.to_bits() as u64);
        mix(&mut h, self.plateau_abs_eps.to_bits() as u64);
        mix(&mut h, self.degrade_abs_eps.to_bits() as u64);
        mix(&mut h, self.confidence_z.to_bits() as u64);
        mix(&mut h, self.positive_control_min_accuracy.to_bits() as u64);
        mix(&mut h, self.activity_sparsity_min.to_bits() as u64);
        mix(&mut h, self.activity_sparsity_max.to_bits() as u64);
        mix(&mut h, self.scientific_n_seeds as u64);
        mix(&mut h, u64::from(self.quick));
        h
    }

    /// Hex string form (`r2-v2-<16 hex>`).
    #[inline]
    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", R2_V2_HASH_PREFIX, self.hash())
    }

    /// Deterministic seed list derived from `master_seed`.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|i| self.master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1))
            .collect()
    }

    /// Area counts in the disclosed sweep.
    pub fn area_counts(&self) -> Vec<usize> {
        let step = self.area_step.max(1);
        let mut v = Vec::new();
        let mut n = self.min_areas;
        while n <= self.max_areas {
            v.push(n);
            n = n.saturating_add(step);
            if n == 0 {
                break;
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::r2_config::R2Config;
    use crate::r2_credit_config::R2CreditConfig;

    #[test]
    fn r2_v2_hashes_diverge_from_frozen_v1_and_credit() {
        let v2 = R2V2Config::scientific();
        let v1 = R2Config::r2_default();
        let credit = R2CreditConfig::scientific();
        assert!(v2.hash_string().starts_with(R2_V2_HASH_PREFIX));
        assert_ne!(v2.hash_string(), v1.hash_string());
        assert_ne!(v2.hash_string(), credit.hash_string());
        // Frozen v1 hashes stay immutable.
        assert_eq!(v1.hash_string(), "r2-afafa0fa6f43e3fc");
        assert_eq!(credit.hash_string(), "r2-credit-2f5647981724c62b");
    }

    #[test]
    fn r2_v2_presets_round_trip_and_are_distinct() {
        let presets = R2V2Config::known_presets();
        assert!(presets.len() >= 4);
        let mut seen = std::collections::BTreeSet::new();
        for p in &presets {
            let h = p.hash_string();
            assert!(h.starts_with(R2_V2_HASH_PREFIX));
            assert!(seen.insert(h.clone()), "duplicate preset hash {h}");
            assert_eq!(R2V2Config::from_hash(&h).unwrap(), *p);
        }
    }

    #[test]
    fn kill_gate_override_does_not_mutate_hash() {
        let a = R2V2Config::scientific();
        let mut b = a.clone();
        b.kill_gate_override = true;
        assert_eq!(a.hash_string(), b.hash_string());
    }

    #[test]
    fn area_counts_match_disclosed_grid() {
        assert_eq!(
            R2V2Config::scientific().area_counts(),
            vec![3, 6, 9, 12, 15, 18, 21, 24]
        );
        assert_eq!(R2V2Config::quick().area_counts(), vec![3, 6, 9]);
    }
}
