//! Production-faithful C3 v3 preregistration: 25% k-WTA sparsity floor with
//! Straight-Through Estimator (STE), counterfactual `CandidateSpike`
//! eligibility, and operation-conditioned Kolen-Pollack local feedback.
//!
//! C3 v2 (`c3v2-*`) remains untouched and frozen. This separate protocol
//! family (`c3v3-*`) evaluates whether enforcing `k * 4 >= N` (e.g. `k=8` of
//! `N=32` state cells per compositional layer) restores `D*=6` under
//! strict-local credit on the event-driven `Engine` and `ThreeFactor`
//! substrate.

use binn_areas::Area;

pub const C3_V3_HASH_PREFIX: &str = "c3v3-";
pub const C3_V3_PROTOCOL_VERSION: u64 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum C3V3Arm {
    /// Production strict-local arm: 25% hard k-WTA + STE `CandidateSpike`
    /// eligibility + `OperationConditionedKolenPollackFeedback` + `ThreeFactor`.
    LocalKpSte,
    /// Matched-forward reference on the identical `Engine` topology, weights,
    /// k-WTA STE selection, and `ThreeFactor` update path using exact
    /// current-weight transpose credit.
    MatchedGradient,
}

impl C3V3Arm {
    pub const ALL: [Self; 2] = [Self::LocalKpSte, Self::MatchedGradient];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalKpSte => "local-kp-ste",
            Self::MatchedGradient => "matched-forward-oracle-gradient-reference",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C3V3Config {
    pub master_seed: u64,
    pub n_seeds: usize,
    pub min_depth: usize,
    pub max_depth: usize,
    pub n_states: usize,
    pub n_operations: usize,
    pub cells_per_layer: usize,
    pub k_wta: usize,
    pub ste_temperature: f32,
    pub candidate_scale: f32,
    pub n_train: usize,
    pub n_test: usize,
    pub init_w_scale: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub kp_lr: f32,
    pub kp_decay: f32,
    pub accuracy_floor: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
}

impl C3V3Config {
    /// 12-seed scientific C3 v3 configuration (`N=32, k=8`, 25% active floor).
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3F3_5C1E_0001,
            n_seeds: 12,
            min_depth: 1,
            max_depth: 6,
            n_states: 4,
            n_operations: 2,
            cells_per_layer: 32,
            k_wta: 8,
            ste_temperature: 0.5,
            candidate_scale: 0.5,
            n_train: 15_000,
            n_test: 400,
            init_w_scale: 0.15,
            eta: 0.05,
            lambda: 0.0005,
            tau_e: 400.0,
            kp_lr: 0.05,
            kp_decay: 0.0005,
            accuracy_floor: 0.65,
            scientific_n_seeds: 12,
            quick: false,
            kill_gate_override: false,
        }
    }

    /// Fast PILOT configuration for unit tests and mechanics checks.
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3D3_5EED_0001;
        c.n_seeds = 2;
        c.max_depth = 3;
        c.n_train = 200;
        c.n_test = 80;
        c.quick = true;
        c
    }

    pub fn known_presets() -> Vec<Self> {
        vec![Self::scientific(), Self::quick()]
    }

    /// Validate that the configured compositional layers obey `k * 4 >= N`.
    pub fn validate_sparsity_floor(&self) -> Result<(), binn_areas::CompositionalSparsityError> {
        let probe = Area::try_new_compositional(0..self.cells_per_layer as u32, self.k_wta)?;
        probe.validate_compositional_sparsity()
    }

    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|index| self.master_seed ^ GOLDEN.wrapping_mul(index as u64 + 1))
            .collect()
    }

    pub fn hash_for_arm(&self, arm: C3V3Arm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_V3_PROTOCOL_VERSION);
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
            self.cells_per_layer as u64,
            self.k_wta as u64,
            u64::from(self.ste_temperature.to_bits()),
            u64::from(self.candidate_scale.to_bits()),
            self.n_train as u64,
            self.n_test as u64,
            u64::from(self.init_w_scale.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.kp_lr.to_bits()),
            u64::from(self.kp_decay.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        h
    }

    pub fn hash_string_for_arm(&self, arm: C3V3Arm) -> String {
        format!(
            "{C3_V3_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }

    pub fn from_hash(hash: &str) -> Option<(Self, C3V3Arm)> {
        for preset in Self::known_presets() {
            for arm in C3V3Arm::ALL {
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
    use crate::{C3V2Arm, C3V2Config};

    #[test]
    fn v3_hashes_are_separate_from_v2() {
        let v3 = C3V3Config::scientific();
        let v2 = C3V2Config::scientific();
        assert_eq!(v3.n_seeds, 12);
        assert_eq!(v3.cells_per_layer, 32);
        assert_eq!(v3.k_wta, 8);
        assert!(v3.validate_sparsity_floor().is_ok());

        for arm in C3V3Arm::ALL {
            let h3 = v3.hash_string_for_arm(arm);
            assert!(h3.starts_with(C3_V3_HASH_PREFIX));
            for arm2 in C3V2Arm::ALL {
                assert_ne!(h3, v2.hash_string_for_arm(arm2));
            }
        }
    }

    #[test]
    fn v3_hashes_round_trip_and_override_is_neutral() {
        for preset in C3V3Config::known_presets() {
            for arm in C3V3Arm::ALL {
                let hash = preset.hash_string_for_arm(arm);
                let (decoded, decoded_arm) = C3V3Config::from_hash(&hash).unwrap();
                assert_eq!(decoded, preset);
                assert_eq!(decoded_arm, arm);
                let mut overridden = preset.clone();
                overridden.kill_gate_override = true;
                assert_eq!(overridden.hash_for_arm(arm), preset.hash_for_arm(arm));
            }
        }
    }

    #[test]
    fn v3_config_rejects_sub_25_percent_sparsity() {
        let mut bad = C3V3Config::quick();
        bad.cells_per_layer = 32;
        bad.k_wta = 4;
        assert!(bad.validate_sparsity_floor().is_err());
    }
}
