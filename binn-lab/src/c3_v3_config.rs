//! Production-faithful C3 v3 preregistration: annealed soft-to-hard k-WTA
//! curriculum with subthreshold `CandidateSpike` eligibility.
//!
//! This is a separate successor protocol (`c3v3-`, version 3). Canonical C3 v2
//! (`c3v2-`) and frozen H0 v3 (`binn-hybrid-h0-v3-caedeec1a47475a5`) remain
//! immutable and untouched.

pub const C3_V3_HASH_PREFIX: &str = "c3v3-";
pub const C3_V3_PROTOCOL_VERSION: u64 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum C3V3Arm {
    AnnealedSubthresholdLocal,
    AnnealedSubthresholdRpe,
    HardWtaLocalBaseline,
    MatchedBudgetBptt,
    MatchedForwardOracle,
    ShuffledLabelControl,
}

impl C3V3Arm {
    pub const ALL: [Self; 6] = [
        Self::AnnealedSubthresholdLocal,
        Self::AnnealedSubthresholdRpe,
        Self::HardWtaLocalBaseline,
        Self::MatchedBudgetBptt,
        Self::MatchedForwardOracle,
        Self::ShuffledLabelControl,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AnnealedSubthresholdLocal => "annealed-subthreshold-local",
            Self::AnnealedSubthresholdRpe => "annealed-subthreshold-rpe",
            Self::HardWtaLocalBaseline => "hard-wta-local-baseline",
            Self::MatchedBudgetBptt => "matched-budget-bptt",
            Self::MatchedForwardOracle => "matched-forward-oracle-gradient-reference",
            Self::ShuffledLabelControl => "shuffled-label-control",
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
    pub n_train: usize,
    pub n_test: usize,
    pub init_w: f32,
    pub eta: f32,
    pub learning_rates: Vec<f32>,
    pub lambda: f32,
    pub tau_e: f32,
    pub t_start: f32,
    pub t_end: f32,
    pub hard_final_stage_fraction: f32,
    pub margin_sigma: f32,
    pub candidate_scale: f32,
    pub bptt_hidden_width: usize,
    pub accuracy_floor: f32,
    pub kill_min_d_star: usize,
    pub kill_min_elig_support_depth6: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
}

impl C3V3Config {
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3F3_5C1E_0001,
            n_seeds: 20,
            min_depth: 1,
            max_depth: 8,
            n_states: 4,
            n_operations: 2,
            n_train: 2_000,
            n_test: 500,
            init_w: 0.15,
            eta: 0.08,
            learning_rates: vec![0.04, 0.08, 0.16],
            lambda: 0.0,
            tau_e: 40.0,
            t_start: 2.0,
            t_end: 0.0,
            hard_final_stage_fraction: 0.20,
            margin_sigma: 0.5,
            candidate_scale: 0.5,
            bptt_hidden_width: 16,
            accuracy_floor: 0.65,
            kill_min_d_star: 6,
            kill_min_elig_support_depth6: 0.15,
            scientific_n_seeds: 20,
            quick: false,
            kill_gate_override: false,
        }
    }

    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3D3_5EED_0001;
        c.n_seeds = 3;
        c.max_depth = 4;
        c.n_train = 120;
        c.n_test = 80;
        c.learning_rates = vec![0.08];
        c.quick = true;
        c
    }

    pub fn known_presets() -> Vec<Self> {
        vec![Self::scientific(), Self::quick()]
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
            self.n_train as u64,
            self.n_test as u64,
            u64::from(self.init_w.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.t_start.to_bits()),
            u64::from(self.t_end.to_bits()),
            u64::from(self.hard_final_stage_fraction.to_bits()),
            u64::from(self.margin_sigma.to_bits()),
            u64::from(self.candidate_scale.to_bits()),
            self.bptt_hidden_width as u64,
            u64::from(self.accuracy_floor.to_bits()),
            self.kill_min_d_star as u64,
            u64::from(self.kill_min_elig_support_depth6.to_bits()),
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        for &lr in &self.learning_rates {
            mix(&mut h, u64::from(lr.to_bits()));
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
    use crate::{C3BpttConfig, C3Config, C3V2Arm, C3V2Config, Config};

    #[test]
    fn v3_hashes_are_separate_from_v2_v1_and_c1() {
        let v3 = C3V3Config::scientific();
        let v2 = C3V2Config::scientific();
        for arm in C3V3Arm::ALL {
            let hash = v3.hash_string_for_arm(arm);
            assert!(hash.starts_with(C3_V3_HASH_PREFIX));
            assert_ne!(hash, Config::c1_default().hash_string());
            assert_ne!(hash, C3Config::c3_default().hash_string());
            for v2_arm in C3V2Arm::ALL {
                assert_ne!(hash, v2.hash_string_for_arm(v2_arm));
            }
        }
    }

    #[test]
    fn hashes_round_trip_and_override_is_neutral() {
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
    fn v3_seeds_are_twenty_fresh_and_disjoint_from_v2_and_bptt() {
        let v3_full = C3V3Config::scientific();
        let v3_quick = C3V3Config::quick();
        let v2_full = C3V2Config::scientific();
        let v2_quick = C3V2Config::quick();
        let bptt_full = C3BpttConfig::scientific();

        assert_eq!(v3_full.n_seeds, 20);
        for seed in v3_full.seeds() {
            assert!(!v3_quick.seeds().contains(&seed));
            assert!(!v2_full.seeds().contains(&seed));
            assert!(!v2_quick.seeds().contains(&seed));
            assert!(!bptt_full.seeds().contains(&seed));
        }
    }
}
