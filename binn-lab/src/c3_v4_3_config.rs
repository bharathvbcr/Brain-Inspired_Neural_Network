//! Protocol v4.3 preregistered configuration and stable hashing for
//! wake-sleep local credit replay and shared-parameter D4 continual shift.
//!
//! Separate from frozen `c1-*`, `c3-*`, `c3v2-*`, and `c3-bptt-*` families.
//! Uses prefix `c3v43-` and hashes arm names, seeds, replay cadence, buffer
//! size, learning-rate grids, and continual-shift parameters.

pub const C3_V4_3_HASH_PREFIX: &str = "c3v43-";
pub const C3_V4_3_PROTOCOL_VERSION: u64 = 1;

/// The four preregistered Protocol v4.3A credit-depth replay arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum C3V43Arm {
    /// Exact BPTT from terminal cross-entropy loss (disclosed reference ceiling).
    BpttTerminal,
    /// Scalar RPE three-factor rule with offline episodic replay.
    RpeThreeFactorReplay,
    /// Unconditioned Kolen-Pollack feedback (one shared `B` per layer) + replay.
    DkpUncondReplay,
    /// Operation-conditioned Kolen-Pollack wake-sleep feedback + episodic replay.
    DkpWakeSleepReplay,
}

impl C3V43Arm {
    pub const ALL: [Self; 4] = [
        Self::BpttTerminal,
        Self::RpeThreeFactorReplay,
        Self::DkpUncondReplay,
        Self::DkpWakeSleepReplay,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BpttTerminal => "bptt-terminal",
            Self::RpeThreeFactorReplay => "rpe-three-factor-replay",
            Self::DkpUncondReplay => "dkp-uncond-replay",
            Self::DkpWakeSleepReplay => "dkp-wake-sleep-replay",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|arm| arm.as_str() == value)
    }

    /// Whether this arm is the disclosed gradient reference ceiling.
    pub fn is_reference(self) -> bool {
        matches!(self, Self::BpttTerminal)
    }
}

/// Shared-parameter continual-shift target transformation between Block A and Block B.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContinualShiftKind {
    /// Remap D4 transition generators between Block A and Block B.
    D4TableRemap,
    /// Permute terminal readout states between Block A and Block B.
    ReadoutPermutation,
}

impl ContinualShiftKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::D4TableRemap => "d4-table-remap",
            Self::ReadoutPermutation => "readout-permutation",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "remap" | "d4-table-remap" => Some(Self::D4TableRemap),
            "perm" | "readout-permutation" => Some(Self::ReadoutPermutation),
            _ => None,
        }
    }
}

/// Preregistered Protocol v4.3 configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V43Config {
    pub master_seed: u64,
    pub n_seeds: usize,
    pub depths: Vec<usize>,
    pub n_states: usize,
    pub n_operations: usize,
    pub hidden_width: usize,
    pub n_train_steps: usize,
    pub replay_cadence: usize,
    pub replay_buffer_size: usize,
    pub replay_steps_per_sleep: usize,
    pub sleep_align_steps: usize,
    pub lr_grid: Vec<f32>,
    pub feedback_lr: f32,
    pub weight_decay: f32,
    pub accuracy_floor: f32,
    pub gap_closed_floor: f32,
    pub shift_depth: usize,
    pub shift_block_steps: usize,
    pub shift_kind: ContinualShiftKind,
    pub scientific_n_seeds: usize,
    pub quick: bool,
    pub kill_gate_override: bool,
}

impl C3V43Config {
    /// Locked 12-seed scientific Protocol v4.3 schedule.
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC343_5C1E_0001,
            n_seeds: 12,
            depths: vec![1, 2, 3, 4, 5, 6],
            n_states: 4,
            n_operations: 2,
            hidden_width: 24,
            n_train_steps: 8_000,
            replay_cadence: 32,
            replay_buffer_size: 256,
            replay_steps_per_sleep: 16,
            sleep_align_steps: 12,
            lr_grid: vec![0.02, 0.05, 0.08],
            feedback_lr: 0.08,
            weight_decay: 1e-4,
            accuracy_floor: 0.65,
            gap_closed_floor: 0.80,
            shift_depth: 6,
            shift_block_steps: 6_000,
            shift_kind: ContinualShiftKind::D4TableRemap,
            scientific_n_seeds: 12,
            quick: false,
            kill_gate_override: false,
        }
    }

    /// Compact quick/PILOT schedule that completes well within 60 seconds.
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC343_D3ED_0001;
        c.n_seeds = 3;
        c.hidden_width = 20;
        c.n_train_steps = 3_500;
        c.shift_block_steps = 3_000;
        c.quick = true;
        c
    }

    /// Known presets for `--list-hashes` and `--config-hash` round-trips.
    pub fn known_presets() -> Vec<Self> {
        let mut sci_perm = Self::scientific();
        sci_perm.shift_kind = ContinualShiftKind::ReadoutPermutation;
        let mut quick_perm = Self::quick();
        quick_perm.shift_kind = ContinualShiftKind::ReadoutPermutation;
        vec![Self::scientific(), Self::quick(), sci_perm, quick_perm]
    }

    /// Deterministic per-seed list derived from `master_seed`.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|index| self.master_seed ^ GOLDEN.wrapping_mul(index as u64 + 1))
            .collect()
    }

    /// Stable FNV-1a 64-bit hash covering arm name, seeds, replay cadence,
    /// buffer size, learning-rate grid, and all scientific parameters.
    ///
    /// `kill_gate_override` is deliberately excluded (CLI gate, not a scientific knob).
    pub fn hash_for_arm(&self, arm: C3V43Arm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_V4_3_PROTOCOL_VERSION);
        for byte in arm.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for byte in self.shift_kind.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for word in [
            self.master_seed,
            self.n_seeds as u64,
            self.depths.len() as u64,
            self.n_states as u64,
            self.n_operations as u64,
            self.hidden_width as u64,
            self.n_train_steps as u64,
            self.replay_cadence as u64,
            self.replay_buffer_size as u64,
            self.replay_steps_per_sleep as u64,
            self.sleep_align_steps as u64,
            self.lr_grid.len() as u64,
            u64::from(self.feedback_lr.to_bits()),
            u64::from(self.weight_decay.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            u64::from(self.gap_closed_floor.to_bits()),
            self.shift_depth as u64,
            self.shift_block_steps as u64,
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        for &d in &self.depths {
            mix(&mut h, d as u64);
        }
        for &lr in &self.lr_grid {
            mix(&mut h, u64::from(lr.to_bits()));
        }
        h
    }

    /// Suite-wide hash combining all four arms.
    pub fn suite_hash_string(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for arm in C3V43Arm::ALL {
            h ^= self.hash_for_arm(arm);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        format!("{C3_V4_3_HASH_PREFIX}suite-{h:016x}")
    }

    pub fn hash_string_for_arm(&self, arm: C3V43Arm) -> String {
        format!(
            "{C3_V4_3_HASH_PREFIX}{}-{:016x}",
            arm.as_str(),
            self.hash_for_arm(arm)
        )
    }

    pub fn from_hash(hash: &str) -> Option<(Self, Option<C3V43Arm>)> {
        let trimmed = hash.trim();
        for preset in Self::known_presets() {
            if trimmed.eq_ignore_ascii_case(&preset.suite_hash_string()) {
                return Some((preset, None));
            }
            for arm in C3V43Arm::ALL {
                if trimmed.eq_ignore_ascii_case(&preset.hash_string_for_arm(arm)) {
                    return Some((preset, Some(arm)));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{C3Config, C3V2Arm, C3V2Config, Config};

    #[test]
    fn v4_3_hashes_are_separate_from_c1_c3_v1_and_c3_v2() {
        let cfg = C3V43Config::scientific();
        let v2 = C3V2Config::scientific();
        for arm in C3V43Arm::ALL {
            let hash = cfg.hash_string_for_arm(arm);
            assert!(hash.starts_with(C3_V4_3_HASH_PREFIX));
            assert_ne!(hash, Config::c1_default().hash_string());
            assert_ne!(hash, C3Config::c3_default().hash_string());
            for v2_arm in C3V2Arm::ALL {
                assert_ne!(hash, v2.hash_string_for_arm(v2_arm));
            }
        }
    }

    #[test]
    fn hashes_round_trip_and_respond_to_replay_and_lr_grid() {
        for preset in C3V43Config::known_presets() {
            let suite_hash = preset.suite_hash_string();
            let (decoded, decoded_arm) = C3V43Config::from_hash(&suite_hash).unwrap();
            assert_eq!(decoded, preset);
            assert_eq!(decoded_arm, None);

            for arm in C3V43Arm::ALL {
                let hash = preset.hash_string_for_arm(arm);
                let (decoded, decoded_arm) = C3V43Config::from_hash(&hash).unwrap();
                assert_eq!(decoded, preset);
                assert_eq!(decoded_arm, Some(arm));

                let mut overridden = preset.clone();
                overridden.kill_gate_override = true;
                assert_eq!(overridden.hash_for_arm(arm), preset.hash_for_arm(arm));
            }
        }

        let base = C3V43Config::scientific();
        let mut cadence = base.clone();
        cadence.replay_cadence += 1;
        assert_ne!(
            base.hash_for_arm(C3V43Arm::DkpWakeSleepReplay),
            cadence.hash_for_arm(C3V43Arm::DkpWakeSleepReplay)
        );

        let mut buf = base.clone();
        buf.replay_buffer_size += 16;
        assert_ne!(
            base.hash_for_arm(C3V43Arm::DkpWakeSleepReplay),
            buf.hash_for_arm(C3V43Arm::DkpWakeSleepReplay)
        );

        let mut lr = base.clone();
        lr.lr_grid.push(0.12);
        assert_ne!(
            base.hash_for_arm(C3V43Arm::DkpWakeSleepReplay),
            lr.hash_for_arm(C3V43Arm::DkpWakeSleepReplay)
        );
    }

    #[test]
    fn scientific_uses_twelve_seeds_disjoint_from_quick() {
        let sci = C3V43Config::scientific();
        let quick = C3V43Config::quick();
        assert_eq!(sci.n_seeds, 12);
        assert!(sci.seeds().iter().all(|s| !quick.seeds().contains(s)));
    }
}
