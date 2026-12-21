//! Configuration and deterministic hashing for the event-driven binary-spike
//! compositional credit-depth protocol (`c3bs-*`).
//!
//! This protocol is separate from frozen `C3V2Config` (`c3v2-*`) and `C3BpttConfig`
//! (`c3-bptt-*`), leaving all existing canonical presets untouched.

pub const C3_BINARY_SPIKE_HASH_PREFIX: &str = "c3bs-";
pub const C3_BINARY_SPIKE_PROTOCOL_VERSION: u64 = 1;

/// Learning arms compared on the identical event-driven binary-spike forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum C3BinarySpikeArm {
    /// Strictly local operation-conditioned Kolen-Pollack credit via `CreditSignal`,
    /// local surrogate derivative around each cell's adaptive `theta`, per-synapse
    /// `clamp(-5.0, 5.0)`, and local weight decay.
    OpCondKolenPollack,
    /// Matched binary-spike BPTT reference on the exact same `Engine` forward
    /// pass (terminal error backpropagated through layer weights + same local
    /// surrogate derivative; disclosed reference only).
    MatchedBptt,
}

impl C3BinarySpikeArm {
    pub const ALL: [Self; 2] = [Self::OpCondKolenPollack, Self::MatchedBptt];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpCondKolenPollack => "dkp-pc-opcond-strict-local",
            Self::MatchedBptt => "bptt-terminal",
        }
    }
}

/// Configuration for the event-driven binary-spike compositional runner.
#[derive(Clone, Debug, PartialEq)]
pub struct C3BinarySpikeConfig {
    pub master_seed: u64,
    pub n_seeds: usize,
    pub min_depth: usize,
    pub max_depth: usize,
    pub n_states: usize,
    pub n_operations: usize,
    pub hidden_width: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub eta: f32,
    pub lambda: f32,
    pub surrogate_width: f32,
    pub accuracy_floor: f32,
    pub lcb95_floor: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
}

impl C3BinarySpikeConfig {
    /// Locked 12-seed scientific preset targeting `D*=6` with 95% LCB >= 0.90.
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3B5_5C1E_0001,
            n_seeds: 12,
            min_depth: 1,
            max_depth: 6,
            n_states: 4,
            n_operations: 2,
            hidden_width: 32,
            n_train: 20_000,
            n_test: 256,
            eta: 0.05,
            lambda: 2e-4,
            surrogate_width: 1.5,
            accuracy_floor: 0.90,
            lcb95_floor: 0.90,
            scientific_n_seeds: 12,
            quick: false,
            kill_gate_override: false,
        }
    }

    /// Fast development pilot preset (disjoint seeds from scientific).
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3B5_DE00_0001;
        c.n_seeds = 3;
        c.n_train = 1_500;
        c.n_test = 128;
        c.quick = true;
        c
    }

    pub fn known_presets() -> Vec<Self> {
        vec![Self::scientific(), Self::quick()]
    }

    /// Deterministic seed schedule.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|index| self.master_seed ^ GOLDEN.wrapping_mul(index as u64 + 1))
            .collect()
    }

    /// FNV-1a config hash for one arm (independent of `kill_gate_override`).
    pub fn hash_for_arm(&self, arm: C3BinarySpikeArm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_BINARY_SPIKE_PROTOCOL_VERSION);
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
            self.hidden_width as u64,
            self.n_train as u64,
            self.n_test as u64,
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.surrogate_width.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            u64::from(self.lcb95_floor.to_bits()),
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        h
    }

    pub fn hash_string_for_arm(&self, arm: C3BinarySpikeArm) -> String {
        format!(
            "{C3_BINARY_SPIKE_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }

    pub fn from_hash(hash: &str) -> Option<(Self, C3BinarySpikeArm)> {
        for preset in Self::known_presets() {
            for arm in C3BinarySpikeArm::ALL {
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
    use crate::{C3V2Config, Config};

    #[test]
    fn hashes_are_separate_from_c1_and_c3_v2() {
        let c = C3BinarySpikeConfig::scientific();
        for arm in C3BinarySpikeArm::ALL {
            let hash = c.hash_string_for_arm(arm);
            assert!(hash.starts_with(C3_BINARY_SPIKE_HASH_PREFIX));
            assert_ne!(hash, Config::c1_default().hash_string());
            assert_ne!(
                hash,
                C3V2Config::scientific().hash_string_for_arm(crate::C3V2Arm::Broadcast)
            );
        }
    }

    #[test]
    fn hashes_round_trip_and_override_is_neutral() {
        for preset in C3BinarySpikeConfig::known_presets() {
            for arm in C3BinarySpikeArm::ALL {
                let hash = preset.hash_string_for_arm(arm);
                let (decoded, decoded_arm) = C3BinarySpikeConfig::from_hash(&hash).unwrap();
                assert_eq!(decoded, preset);
                assert_eq!(decoded_arm, arm);
                let mut overridden = preset.clone();
                overridden.kill_gate_override = true;
                assert_eq!(overridden.hash_for_arm(arm), preset.hash_for_arm(arm));
            }
        }
    }

    #[test]
    fn scientific_uses_twelve_locked_seeds_disjoint_from_quick() {
        let full = C3BinarySpikeConfig::scientific();
        let quick = C3BinarySpikeConfig::quick();
        assert_eq!(full.n_seeds, 12);
        assert_eq!(full.max_depth, 6);
        assert!(full
            .seeds()
            .iter()
            .all(|seed| !quick.seeds().contains(seed)));
    }
}
