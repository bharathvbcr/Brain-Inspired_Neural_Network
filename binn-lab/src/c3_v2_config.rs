//! Production-faithful C3 v2 preregistration.
//!
//! C3 v1 remains the tabular proxy.  This separate protocol runs actual
//! event-engine transition areas and production `ThreeFactor` eligibility.

use crate::config::CounterfactualCredit;

pub const C3_V2_HASH_PREFIX: &str = "c3v2-";
pub const C3_V2_PROTOCOL_VERSION: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum C3V2Arm {
    Broadcast,
    Rpe,
    StabilizedThreeFactor,
    Eprop,
    Dfa,
    MatchedGradient,
}

impl C3V2Arm {
    pub const ALL: [Self; 6] = [
        Self::Broadcast,
        Self::Rpe,
        Self::StabilizedThreeFactor,
        Self::Eprop,
        Self::Dfa,
        Self::MatchedGradient,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast-three-factor",
            Self::Rpe => "rpe-three-factor",
            Self::StabilizedThreeFactor => "stabilized-three-factor",
            Self::Eprop => "eprop-postsynaptic",
            Self::Dfa => "dfa-fixed-feedback",
            Self::MatchedGradient => "matched-forward-oracle-gradient-reference",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V2Config {
    pub master_seed: u64,
    pub n_seeds: usize,
    pub min_depth: usize,
    pub max_depth: usize,
    pub n_states: usize,
    pub n_operations: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub init_w: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub accuracy_floor: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
    /// Optional synaptic weight bounds `(w_min, w_max)` applied by `ThreeFactor`.
    pub weight_bounds: Option<(f32, f32)>,
    /// Optional multiplier scaling `tau_e` proportionally with rollout duration
    /// (`5 * (depth - 1) + 1` ticks).
    pub tau_e_depth_scale: Option<f32>,
    /// Optional counterfactual near-miss `CandidateSpike` eligibility parameters.
    pub counterfactual: Option<CounterfactualCredit>,
}

impl C3V2Config {
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3F2_5C1E_0001,
            n_seeds: 20,
            min_depth: 1,
            max_depth: 8,
            n_states: 4,
            n_operations: 2,
            n_train: 2_000,
            n_test: 500,
            init_w: 0.15,
            eta: 0.08,
            lambda: 0.0,
            tau_e: 40.0,
            accuracy_floor: 0.65,
            scientific_n_seeds: 20,
            quick: false,
            kill_gate_override: false,
            weight_bounds: None,
            tau_e_depth_scale: None,
            counterfactual: None,
        }
    }

    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3D2_5EED_0001;
        c.n_seeds = 3;
        c.max_depth = 4;
        c.n_train = 120;
        c.n_test = 80;
        c.quick = true;
        c
    }

    /// Preregistered stabilized local three-factor scientific preset (20 seeds).
    ///
    /// Combines causal reward centering (`RunningMeanBaseline`), bounded
    /// homeostatic weights with positive `lambda`, depth-scaled `tau_e`, and
    /// counterfactual near-miss `CandidateSpike` eligibility while preserving
    /// the unshared `32 * depth` layer topology and forward parity.
    pub fn stabilized_scientific() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3F2_57AB_0001;
        c.n_train = 12_000;
        c.eta = 0.04;
        c.lambda = 1e-4;
        c.weight_bounds = Some((-2.0, 3.0));
        c.tau_e_depth_scale = Some(8.0);
        c.counterfactual = Some(CounterfactualCredit {
            lambda: 0.06,
            sigma_frac: 1.0,
            max_candidates: 2,
        });
        c
    }

    /// Quick/PILOT schedule for the stabilized local three-factor preset.
    pub fn stabilized_quick() -> Self {
        let mut c = Self::stabilized_scientific();
        c.master_seed = 0xC3D2_57AB_0001;
        c.n_seeds = 3;
        c.max_depth = 4;
        c.n_train = 120;
        c.n_test = 80;
        c.quick = true;
        c
    }

    /// Whether any stabilization mechanism is enabled on this preset.
    #[inline]
    pub fn is_stabilized(&self) -> bool {
        self.weight_bounds.is_some()
            || self.tau_e_depth_scale.is_some()
            || self.counterfactual.is_some()
    }

    /// Rollout duration in ticks from layer-0 winner spike to terminal update
    /// (`5 * (depth - 1) + 1`).
    #[inline]
    pub fn rollout_ticks(depth: usize) -> usize {
        5 * depth.saturating_sub(1) + 1
    }

    /// Effective eligibility time constant `tau_e` at `depth`.
    ///
    /// Legacy presets (`tau_e_depth_scale == None`) return `self.tau_e`
    /// unchanged. Stabilized presets scale `tau_e` proportionally with rollout
    /// duration so layer-0 eligibility does not decay to `0.4066` at depth 8.
    #[inline]
    pub fn effective_tau_e(&self, depth: usize) -> f32 {
        match self.tau_e_depth_scale {
            Some(scale) => {
                assert!(
                    scale.is_finite() && scale > 0.0,
                    "tau_e_depth_scale must be finite and positive"
                );
                self.tau_e.max(scale * Self::rollout_ticks(depth) as f32)
            }
            None => self.tau_e,
        }
    }

    pub fn known_presets() -> Vec<Self> {
        vec![
            Self::scientific(),
            Self::quick(),
            Self::stabilized_scientific(),
            Self::stabilized_quick(),
        ]
    }

    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|index| self.master_seed ^ GOLDEN.wrapping_mul(index as u64 + 1))
            .collect()
    }

    pub fn hash_for_arm(&self, arm: C3V2Arm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_V2_PROTOCOL_VERSION);
        for byte in arm.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for word in [
            self.master_seed,
            self.n_seeds as u64,
            self.min_depth as u64,
            self.max_depth as u64,
            self.n_states as u64,
            self.n_operations as u64,
            self.n_train as u64,
            self.n_test as u64,
            u64::from(self.init_w.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        // Only mix stabilization knobs when enabled so legacy `scientific()` and
        // `quick()` FNV-64 hashes stay bit-identical.
        if self.is_stabilized() {
            mix(&mut h, 0x57AB_1112_0001);
            match self.weight_bounds {
                Some((w_min, w_max)) => {
                    mix(&mut h, 1);
                    mix(&mut h, u64::from(w_min.to_bits()));
                    mix(&mut h, u64::from(w_max.to_bits()));
                }
                None => mix(&mut h, 0),
            }
            match self.tau_e_depth_scale {
                Some(scale) => {
                    mix(&mut h, 1);
                    mix(&mut h, u64::from(scale.to_bits()));
                }
                None => mix(&mut h, 0),
            }
            match self.counterfactual {
                Some(cf) => {
                    mix(&mut h, 1);
                    mix(&mut h, u64::from(cf.lambda.to_bits()));
                    mix(&mut h, u64::from(cf.sigma_frac.to_bits()));
                    mix(&mut h, cf.max_candidates as u64);
                }
                None => mix(&mut h, 0),
            }
        }
        h
    }

    pub fn hash_string_for_arm(&self, arm: C3V2Arm) -> String {
        format!(
            "{C3_V2_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }

    pub fn from_hash(hash: &str) -> Option<(Self, C3V2Arm)> {
        for preset in Self::known_presets() {
            for arm in C3V2Arm::ALL {
                if hash
                    .trim()
                    .eq_ignore_ascii_case(&preset.hash_string_for_arm(arm))
                {
                    return Some((preset, arm));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{C3Config, Config};

    #[test]
    fn v2_hashes_are_separate_from_c1_and_c3_v1() {
        let c = C3V2Config::scientific();
        for arm in C3V2Arm::ALL {
            let hash = c.hash_string_for_arm(arm);
            assert!(hash.starts_with(C3_V2_HASH_PREFIX));
            assert_ne!(hash, Config::c1_default().hash_string());
            assert_ne!(hash, C3Config::c3_default().hash_string());
        }
    }

    #[test]
    fn hashes_round_trip_and_override_is_neutral() {
        for preset in C3V2Config::known_presets() {
            for arm in C3V2Arm::ALL {
                let hash = preset.hash_string_for_arm(arm);
                let (decoded, decoded_arm) = C3V2Config::from_hash(&hash).unwrap();
                assert_eq!(decoded, preset);
                assert_eq!(decoded_arm, arm);
                let mut overridden = preset.clone();
                overridden.kill_gate_override = true;
                assert_eq!(overridden.hash_for_arm(arm), preset.hash_for_arm(arm));
            }
        }
    }

    #[test]
    fn legacy_scientific_and_quick_hashes_are_pinned_and_decodable() {
        let legacy_scientific = [
            (
                C3V2Arm::Broadcast,
                "c3v2-broadcast-three-factor-c97b35589d7791c1",
            ),
            (C3V2Arm::Rpe, "c3v2-rpe-three-factor-c0469d6f35801d37"),
            (C3V2Arm::Eprop, "c3v2-eprop-postsynaptic-d2b46d8fae0b8981"),
            (C3V2Arm::Dfa, "c3v2-dfa-fixed-feedback-9ad49817f517bead"),
            (
                C3V2Arm::MatchedGradient,
                "c3v2-matched-forward-oracle-gradient-reference-5582ce8e7c3d56a9",
            ),
        ];
        for (arm, expected) in legacy_scientific {
            assert_eq!(C3V2Config::scientific().hash_string_for_arm(arm), expected);
            let (decoded, decoded_arm) = C3V2Config::from_hash(expected).unwrap();
            assert_eq!(decoded, C3V2Config::scientific());
            assert_eq!(decoded_arm, arm);
        }

        let legacy_quick = [
            (
                C3V2Arm::Broadcast,
                "c3v2-broadcast-three-factor-fc10827e2776e689",
            ),
            (C3V2Arm::Rpe, "c3v2-rpe-three-factor-8cabaab122b87343"),
            (C3V2Arm::Eprop, "c3v2-eprop-postsynaptic-653b4bf5754d4449"),
            (C3V2Arm::Dfa, "c3v2-dfa-fixed-feedback-839dcf673873f2fd"),
            (
                C3V2Arm::MatchedGradient,
                "c3v2-matched-forward-oracle-gradient-reference-c5a089fda3ae7471",
            ),
        ];
        for (arm, expected) in legacy_quick {
            assert_eq!(C3V2Config::quick().hash_string_for_arm(arm), expected);
            let (decoded, decoded_arm) = C3V2Config::from_hash(expected).unwrap();
            assert_eq!(decoded, C3V2Config::quick());
            assert_eq!(decoded_arm, arm);
        }
    }

    #[test]
    fn full_uses_twenty_fresh_seeds() {
        let full = C3V2Config::scientific();
        let quick = C3V2Config::quick();
        let stab = C3V2Config::stabilized_scientific();
        let stab_quick = C3V2Config::stabilized_quick();
        assert_eq!(full.n_seeds, 20);
        assert_eq!(stab.n_seeds, 20);
        assert!(full
            .seeds()
            .iter()
            .all(|seed| !quick.seeds().contains(seed)));
        assert!(stab
            .seeds()
            .iter()
            .all(|seed| !full.seeds().contains(seed) && !stab_quick.seeds().contains(seed)));
    }

    #[test]
    fn effective_tau_e_scales_with_rollout_ticks_only_when_stabilized() {
        let legacy = C3V2Config::scientific();
        assert_eq!(legacy.effective_tau_e(1), 40.0);
        assert_eq!(legacy.effective_tau_e(8), 40.0);

        let stab = C3V2Config::stabilized_scientific();
        assert_eq!(C3V2Config::rollout_ticks(1), 1);
        assert_eq!(C3V2Config::rollout_ticks(8), 36);
        assert!(stab.effective_tau_e(8) > stab.effective_tau_e(1));
        assert!(stab.effective_tau_e(8) >= 36.0 * 8.0);
    }
}
