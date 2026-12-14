//! Protocol v3 preregistration for layer-wise local contrastive and predictive
//! targets on deep C3 (`C3_V3_LOCAL_OBJ_PROTOCOL_VERSION = 3`).
//!
//! Disjoint from frozen C3 v2 (`c3v2-*`), C3 BPTT (`c3-bptt-*`), and canonical
//! C1 (`c1-118207fbc3eaba53`). Provides disjoint 20-seed development and
//! held-out schedules plus a fast development pilot (`quick`).

pub const C3_V3_LOCAL_OBJ_PROTOCOL_VERSION: u64 = 3;
pub const C3_V3_LOCAL_OBJ_HASH_PREFIX: &str = "c3v3-local-obj-";

/// Disjoint seed schedules for C3 v3 local-objective evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum C3V3LocalObjSchedule {
    /// 20-seed development schedule (disjoint from held-out, C3 v2, and H0).
    Development,
    /// 20-seed held-out scientific schedule (disjoint from development, C3 v2, and H0).
    HeldOut,
    /// Fast pilot schedule for mechanics and CI verification only.
    Quick,
}

impl C3V3LocalObjSchedule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Development => "DEVELOPMENT",
            Self::HeldOut => "HELD_OUT",
            Self::Quick => "PILOT",
        }
    }
}

/// Arms evaluated side-by-side on identical frozen splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C3V3LocalObjArm {
    /// Contrastive Traces Propagation extending `ContrastiveWakeSleepLearner`.
    ContrastiveTraces,
    /// Depth-stabilized local predictive coding (μPC-style, `1/sqrt(n_states)`).
    PredictiveCoding,
    /// Tuned, parameter-matched BPTT baseline (`binn_learn::shared_bptt`).
    TunedBptt,
    /// Privileged intermediate-target oracle (`D*=8` ceiling).
    PrivilegedOracle,
    /// Shuffled terminal-label negative control (`D*=none` expected).
    ShuffledLabel,
}

impl C3V3LocalObjArm {
    pub const ALL: [Self; 5] = [
        Self::ContrastiveTraces,
        Self::PredictiveCoding,
        Self::TunedBptt,
        Self::PrivilegedOracle,
        Self::ShuffledLabel,
    ];

    pub const LOCAL_ARMS: [Self; 2] = [Self::ContrastiveTraces, Self::PredictiveCoding];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContrastiveTraces => "contrastive-traces-prop",
            Self::PredictiveCoding => "local-predictive-coding",
            Self::TunedBptt => "tuned-matched-bptt",
            Self::PrivilegedOracle => "privileged-intermediate-oracle",
            Self::ShuffledLabel => "shuffled-label-control",
        }
    }

    pub fn is_local_objective(self) -> bool {
        matches!(self, Self::ContrastiveTraces | Self::PredictiveCoding)
    }
}

/// Preregistered configuration for C3 v3 local-objective experiments.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V3LocalObjConfig {
    pub schedule: C3V3LocalObjSchedule,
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
    pub settling_lr: f32,
    pub n_settling_steps: usize,
    pub weight_limit: f32,
    pub accuracy_floor: f32,
    pub confidence_z: f32,
    pub min_pass_depth: usize,
    pub max_compute_ratio: f32,
    pub scientific_n_seeds: usize,
    pub kill_gate_override: bool,
}

impl C3V3LocalObjConfig {
    /// 20-seed development schedule (disjoint from held-out and all prior protocols).
    pub fn development() -> Self {
        Self {
            schedule: C3V3LocalObjSchedule::Development,
            master_seed: 0xC303_DE70_0001,
            n_seeds: 20,
            min_depth: 1,
            max_depth: 8,
            n_states: 4,
            n_operations: 2,
            n_train: 2_000,
            n_test: 500,
            init_w: 0.15,
            eta: 0.08,
            lambda: 1e-4,
            tau_e: 40.0,
            settling_lr: 0.25,
            n_settling_steps: 2,
            weight_limit: 4.0,
            accuracy_floor: 0.65,
            confidence_z: 1.96,
            min_pass_depth: 6,
            max_compute_ratio: 2.0,
            scientific_n_seeds: 20,
            kill_gate_override: false,
        }
    }

    /// 20-seed held-out scientific schedule (disjoint from development and all prior protocols).
    pub fn held_out() -> Self {
        let mut c = Self::development();
        c.schedule = C3V3LocalObjSchedule::HeldOut;
        c.master_seed = 0xC303_4E1D_0001;
        c
    }

    /// Compact pilot schedule for mechanics, parity, and CI verification only.
    pub fn quick() -> Self {
        let mut c = Self::development();
        c.schedule = C3V3LocalObjSchedule::Quick;
        c.master_seed = 0xC303_01C4_0001;
        c.n_seeds = 3;
        c.max_depth = 4;
        c.n_train = 120;
        c.n_test = 80;
        c
    }

    pub fn known_presets() -> Vec<Self> {
        vec![Self::development(), Self::held_out(), Self::quick()]
    }

    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|index| self.master_seed ^ GOLDEN.wrapping_mul(index as u64 + 1))
            .collect()
    }

    pub fn hash_for_arm(&self, arm: C3V3LocalObjArm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_V3_LOCAL_OBJ_PROTOCOL_VERSION);
        for byte in arm.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for byte in self.schedule.as_str().as_bytes() {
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
            u64::from(self.settling_lr.to_bits()),
            self.n_settling_steps as u64,
            u64::from(self.weight_limit.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            u64::from(self.confidence_z.to_bits()),
            self.min_pass_depth as u64,
            u64::from(self.max_compute_ratio.to_bits()),
            self.scientific_n_seeds as u64,
        ] {
            mix(&mut h, word);
        }
        h
    }

    pub fn hash_string_for_arm(&self, arm: C3V3LocalObjArm) -> String {
        format!(
            "{C3_V3_LOCAL_OBJ_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }

    pub fn from_hash(hash: &str) -> Option<(Self, C3V3LocalObjArm)> {
        for preset in Self::known_presets() {
            for arm in C3V3LocalObjArm::ALL {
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
    use crate::{C3BpttConfig, C3V2Arm, C3V2Config, Config};

    #[test]
    fn v3_protocol_version_and_hashes_are_separate_from_frozen_v2_and_c1() {
        assert_eq!(C3_V3_LOCAL_OBJ_PROTOCOL_VERSION, 3);
        let dev = C3V3LocalObjConfig::development();
        let held = C3V3LocalObjConfig::held_out();
        let v2 = C3V2Config::scientific();
        for arm in C3V3LocalObjArm::ALL {
            let h_dev = dev.hash_string_for_arm(arm);
            let h_held = held.hash_string_for_arm(arm);
            assert!(h_dev.starts_with(C3_V3_LOCAL_OBJ_HASH_PREFIX));
            assert!(h_held.starts_with(C3_V3_LOCAL_OBJ_HASH_PREFIX));
            assert_ne!(h_dev, h_held);
            assert_ne!(h_dev, Config::c1_default().hash_string());
            for v2_arm in C3V2Arm::ALL {
                assert_ne!(h_dev, v2.hash_string_for_arm(v2_arm));
                assert_ne!(h_held, v2.hash_string_for_arm(v2_arm));
            }
        }
    }

    #[test]
    fn dev_held_out_and_quick_seeds_are_disjoint_from_each_other_and_v2() {
        let dev = C3V3LocalObjConfig::development().seeds();
        let held = C3V3LocalObjConfig::held_out().seeds();
        let quick = C3V3LocalObjConfig::quick().seeds();
        let v2_sci = C3V2Config::scientific().seeds();
        let v2_quick = C3V2Config::quick().seeds();
        let bptt_sci = C3BpttConfig::scientific().seeds();

        assert_eq!(dev.len(), 20);
        assert_eq!(held.len(), 20);
        for s in &dev {
            assert!(!held.contains(s));
            assert!(!quick.contains(s));
            assert!(!v2_sci.contains(s));
            assert!(!v2_quick.contains(s));
            assert!(!bptt_sci.contains(s));
        }
        for s in &held {
            assert!(!quick.contains(s));
            assert!(!v2_sci.contains(s));
            assert!(!v2_quick.contains(s));
            assert!(!bptt_sci.contains(s));
        }
    }

    #[test]
    fn hashes_round_trip_and_override_is_neutral() {
        for preset in C3V3LocalObjConfig::known_presets() {
            for arm in C3V3LocalObjArm::ALL {
                let hash = preset.hash_string_for_arm(arm);
                let (decoded, decoded_arm) = C3V3LocalObjConfig::from_hash(&hash).unwrap();
                assert_eq!(decoded, preset);
                assert_eq!(decoded_arm, arm);
                let mut overridden = preset.clone();
                overridden.kill_gate_override = true;
                assert_eq!(overridden.hash_for_arm(arm), preset.hash_for_arm(arm));
            }
        }
    }
}
