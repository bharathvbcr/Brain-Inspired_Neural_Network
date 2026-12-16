//! Multi-layer spiking C3 v3 configuration and stable hashing (`c3v3-*`).
//!
//! Replaces frozen `c3v2-*` and `c3-bptt-*` with a genuine multi-layer spiking
//! CSR graph (inter-layer synapses `output(l, s) -> trans(l + 1, s, op)`,
//! spiking context gating `op_ctx(l, op) -> trans(l, s, op)`), deterministic
//! disjoint universe partitioning (0% exact `(start, operations)` overlap,
//! `>= MIN_EVAL_SAMPLES` held-out test items at every depth), zero oracle
//! pulses in non-oracle arms, mandatory negative controls, `ReadoutAudit` +
//! `StimulusProbe`, and CI-gated contiguous `D*`.
//!
//! Frozen `c3-*`, `c3v2-*`, and `c3-bptt-*` presets and hashes remain untouched.

pub const C3_V3_HASH_PREFIX: &str = "c3v3-";
pub const C3_V3_PROTOCOL_VERSION: u64 = 3;

/// Experiment arms evaluated on the shared multi-layer spiking CSR substrate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C3V3Arm {
    /// Production `ThreeFactor` with terminal scalar ±1 reward (no oracle pulses).
    Broadcast,
    /// Production `ThreeFactor` with running-mean RPE advantage (no oracle pulses).
    Rpe,
    /// Production `ThreeFactor` with downstream-weight e-prop postsynaptic credit.
    Eprop,
    /// Production `ThreeFactor` with immutable random feedback alignment (DFA).
    Dfa,
    /// Labeled SuperSpike surrogate BPTT reference baseline (GC1-labeled, no oracle pulses).
    SuperSpikeBptt,
    /// Mandatory negative control: trains on deterministically shuffled targets.
    ShuffledTargetControl,
    /// Mandatory negative control: frozen weights (zero plasticity).
    ZeroPlasticityControl,
}

impl C3V3Arm {
    pub const ALL: [Self; 7] = [
        Self::Broadcast,
        Self::Rpe,
        Self::Eprop,
        Self::Dfa,
        Self::SuperSpikeBptt,
        Self::ShuffledTargetControl,
        Self::ZeroPlasticityControl,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast-three-factor",
            Self::Rpe => "rpe-three-factor",
            Self::Eprop => "eprop-postsynaptic",
            Self::Dfa => "dfa-fixed-feedback",
            Self::SuperSpikeBptt => "superspike-bptt-baseline",
            Self::ShuffledTargetControl => "control-shuffled-target",
            Self::ZeroPlasticityControl => "control-zero-plasticity",
        }
    }

    pub const fn is_negative_control(self) -> bool {
        matches!(
            self,
            Self::ShuffledTargetControl | Self::ZeroPlasticityControl
        )
    }

    pub const fn is_gradient_baseline(self) -> bool {
        matches!(self, Self::SuperSpikeBptt)
    }
}

/// Public, hashable C3 v3 configuration.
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
    pub gate_w: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub surrogate_beta: f32,
    pub accuracy_floor: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
}

impl C3V3Config {
    /// Scientific multi-layer spiking C3 v3 schedule.
    ///
    /// With `n_states = 8` and `n_operations = 16`, all 16 dihedral operations
    /// are distinct bijections on `0..8`, and even at `depth = 1` the finite
    /// universe has `8 * 16 = 128` unique examples (64 train / 64 test,
    /// clearing `MIN_EVAL_SAMPLES = 50` with 0% overlap at every depth).
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3F3_5C1E_0001,
            n_seeds: 10,
            min_depth: 1,
            max_depth: 6,
            n_states: 8,
            n_operations: 16,
            n_train: 600,
            n_test: 100,
            init_w: 0.15,
            gate_w: 0.60,
            eta: 0.08,
            lambda: 0.0,
            tau_e: 40.0,
            surrogate_beta: 5.0,
            accuracy_floor: 0.65,
            scientific_n_seeds: 10,
            quick: false,
            kill_gate_override: false,
        }
    }

    /// Quick/PILOT schedule for CI and smoke validation (still >= MIN_EVAL_SAMPLES).
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3F3_D3ED_0001;
        c.n_seeds = 3;
        c.max_depth = 4;
        c.n_train = 120;
        c.n_test = 60;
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

    /// Stable FNV-1a 64-bit hash per arm (`kill_gate_override` is neutral).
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
            u64::from(self.gate_w.to_bits()),
            u64::from(self.eta.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            u64::from(self.surrogate_beta.to_bits()),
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
    use crate::{C3BpttArm, C3BpttConfig, C3Config, C3V2Arm, C3V2Config, Config};

    #[test]
    fn v3_hashes_are_distinct_from_all_legacy_families() {
        let v3 = C3V3Config::scientific();
        let v2 = C3V2Config::scientific();
        let bptt = C3BpttConfig::scientific();
        for arm in C3V3Arm::ALL {
            let h = v3.hash_string_for_arm(arm);
            assert!(h.starts_with(C3_V3_HASH_PREFIX));
            assert_ne!(h, Config::c1_default().hash_string());
            assert_ne!(h, C3Config::c3_default().hash_string());
            for a2 in C3V2Arm::ALL {
                assert_ne!(h, v2.hash_string_for_arm(a2));
            }
            for ab in C3BpttArm::ALL {
                assert_ne!(h, bptt.hash_string_for_arm(ab));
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
}
