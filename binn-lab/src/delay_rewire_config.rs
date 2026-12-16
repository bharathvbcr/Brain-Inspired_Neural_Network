//! Preregistered configuration for the split-SoA structural delay-rewiring kill-gate suite.
//!
//! Compares four arms at matched CSR `nnz` on `TemporalOrderSplit` and SHD:
//! 1. `soa-delay-rewiring`: SoA `edge_delay` + local three-factor learning + periodic rewiring.
//! 2. `static-heterogeneous-delays`: SoA `edge_delay` initialized randomly, held fixed.
//! 3. `delay-1-local`: Uniform delay 1 + local three-factor learning.
//! 4. `matched-gradient-reference`: `SharedTemporalNet` + `train_bptt` (labeled reference).

use binn_core::Tick;

/// Experiment family identifier.
pub const DELAY_REWIRE_EXPERIMENT: &str = "delay-rewire-suite";
/// Hash prefix for preregistered delay-rewiring configurations.
pub const DELAY_REWIRE_HASH_PREFIX: &str = "dr-";
/// Protocol version.
pub const DELAY_REWIRE_PROTOCOL_VERSION: u32 = 1;

/// Which arms are evaluated by the delay-rewiring kill-gate suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayRewireArm {
    SoaDelayRewiring,
    StaticHeterogeneousDelays,
    Delay1Local,
    MatchedGradientReference,
}

impl DelayRewireArm {
    pub const ALL: [Self; 4] = [
        Self::SoaDelayRewiring,
        Self::StaticHeterogeneousDelays,
        Self::Delay1Local,
        Self::MatchedGradientReference,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoaDelayRewiring => "soa-delay-rewiring",
            Self::StaticHeterogeneousDelays => "static-heterogeneous-delays",
            Self::Delay1Local => "delay-1-local",
            Self::MatchedGradientReference => "matched-gradient-reference",
        }
    }

    pub const fn is_gradient_reference(self) -> bool {
        matches!(self, Self::MatchedGradientReference)
    }
}

/// Which benchmark(s) to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayBenchmarkKind {
    TemporalOrder,
    Shd,
    Both,
}

impl DelayBenchmarkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TemporalOrder => "temporal-order",
            Self::Shd => "shd",
            Self::Both => "both",
        }
    }
}

/// Preregistered suite configuration with deterministic FNV-1a config hashing.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayRewireSuiteConfig {
    pub experiment: String,
    pub protocol_version: u32,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub benchmark: DelayBenchmarkKind,
    /// `TemporalOrderSplit` train/test sizes (must be positive multiples of 4).
    pub temporal_train: usize,
    pub temporal_test: usize,
    /// Index into `binn_data::TEMPORAL_DIFFICULTIES` (0..4).
    pub temporal_difficulty_idx: usize,
    /// Number of readout coincidence cells per class in the spiking `Engine`.
    pub cells_per_class: usize,
    /// Maximum axonal delay (ticks, `>= 1`).
    pub max_delay: Tick,
    /// Fraction of weakest active edges rewired per cycle in `[0, 1]`.
    pub rewire_fraction: f32,
    /// Number of training epochs over the split.
    pub epochs: usize,
    /// Three-factor learning rate `eta`.
    pub eta: f32,
    /// Weight decay `lambda`.
    pub lambda: f32,
    /// Eligibility decay `tau_e`.
    pub tau_e: f32,
    /// Initial synaptic weight.
    pub init_weight: f32,
    /// Hidden width for the `matched-gradient-reference` (`SharedTemporalNet`).
    pub ref_hidden: usize,
}

impl DelayRewireSuiteConfig {
    /// 5-seed preregistered pilot preset covering both `TemporalOrderSplit` and SHD.
    pub fn pilot() -> Self {
        Self {
            experiment: DELAY_REWIRE_EXPERIMENT.to_string(),
            protocol_version: DELAY_REWIRE_PROTOCOL_VERSION,
            master_seed: 0xD31A_50A1_0000_0001,
            n_seeds: 5,
            benchmark: DelayBenchmarkKind::Both,
            temporal_train: 80,
            temporal_test: 60,
            temporal_difficulty_idx: 0,
            cells_per_class: 4,
            max_delay: 28,
            rewire_fraction: 0.60,
            epochs: 4,
            eta: 0.025,
            lambda: 0.002,
            tau_e: 16.0,
            init_weight: 0.10,
            ref_hidden: 24,
        }
    }

    /// 10-seed scientific preset.
    pub fn scientific() -> Self {
        let mut cfg = Self::pilot();
        cfg.master_seed = 0xD31A_50A1_0000_0002;
        cfg.n_seeds = 10;
        cfg.temporal_train = 160;
        cfg.temporal_test = 100;
        cfg.epochs = 6;
        cfg.ref_hidden = 32;
        cfg
    }

    /// All preregistered presets for `--config-hash` resolution.
    pub fn known_presets() -> Vec<Self> {
        vec![Self::pilot(), Self::scientific()]
    }

    /// Deterministic seed schedule derived from `master_seed`.
    pub fn seeds(&self) -> Vec<u64> {
        (0..self.n_seeds)
            .map(|i| {
                self.master_seed
                    .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            })
            .collect()
    }

    /// Stable FNV-1a configuration hash (`dr-<16 hex>`).
    pub fn hash_string(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, self.experiment.as_bytes());
        mix(&mut h, &self.protocol_version.to_le_bytes());
        mix(&mut h, &self.master_seed.to_le_bytes());
        mix(&mut h, &(self.n_seeds as u64).to_le_bytes());
        mix(&mut h, self.benchmark.as_str().as_bytes());
        mix(&mut h, &(self.temporal_train as u64).to_le_bytes());
        mix(&mut h, &(self.temporal_test as u64).to_le_bytes());
        mix(&mut h, &(self.temporal_difficulty_idx as u64).to_le_bytes());
        mix(&mut h, &(self.cells_per_class as u64).to_le_bytes());
        mix(&mut h, &self.max_delay.to_le_bytes());
        mix(&mut h, &self.rewire_fraction.to_bits().to_le_bytes());
        mix(&mut h, &(self.epochs as u64).to_le_bytes());
        mix(&mut h, &self.eta.to_bits().to_le_bytes());
        mix(&mut h, &self.lambda.to_bits().to_le_bytes());
        mix(&mut h, &self.tau_e.to_bits().to_le_bytes());
        mix(&mut h, &self.init_weight.to_bits().to_le_bytes());
        mix(&mut h, &(self.ref_hidden as u64).to_le_bytes());
        format!("{DELAY_REWIRE_HASH_PREFIX}{h:016x}")
    }

    /// Resolve a preregistered config hash from `known_presets()`.
    pub fn from_hash(hash: &str) -> Result<Self, String> {
        Self::known_presets()
            .into_iter()
            .find(|cfg| cfg.hash_string() == hash)
            .ok_or_else(|| format!("unknown delay-rewire config hash `{hash}`"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_presets_round_trip_by_hash() {
        let presets = DelayRewireSuiteConfig::known_presets();
        assert!(presets.len() >= 2);
        for preset in presets {
            let h = preset.hash_string();
            assert!(h.starts_with(DELAY_REWIRE_HASH_PREFIX));
            assert_eq!(DelayRewireSuiteConfig::from_hash(&h).unwrap(), preset);
        }
    }
}
