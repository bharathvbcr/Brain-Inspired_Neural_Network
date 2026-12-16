//! Preregistered configuration for the local three-factor delay-plasticity kill-gate.
//!
//! Compares three arms on identical splits and ChaCha12 seeds:
//! 1. `local-delay-plasticity` (`Engine` + `set_connectivity_with_delays` + `ThreeFactorDelay`)
//! 2. `fixed-delay1-local` (`Engine` + `set_connectivity` + `ThreeFactor`, delay = 1)
//! 3. `matched-gradient-reference` (parameter-matched `SharedTemporalNet` + `train_bptt`)

use binn_core::Tick;

/// Protocol version for the delay-plasticity kill-gate.
pub const DELAY_PLASTICITY_PROTOCOL_VERSION: u64 = 1;
/// Experiment identifier.
pub const DELAY_PLASTICITY_EXPERIMENT: &str = "delay-plasticity-kill-gate";
/// Prefix for preregistered config hashes.
pub const DELAY_PLASTICITY_HASH_PREFIX: &str = "delay-plast";

/// Dataset selection for the delay-plasticity harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayDataset {
    /// Four-class shortcut-resistant `TemporalOrderSplit` (default).
    TemporalOrder { difficulty_idx: usize },
    /// Spiking Heidelberg Digits (`SHDEVT1` event cache).
    Shd,
}

/// Frozen configuration for one delay-plasticity kill-gate run.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayPlasticityConfig {
    pub protocol_version: u64,
    pub dataset: DelayDataset,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub epochs: usize,
    pub cells_per_class: usize,
    pub max_delay: Tick,
    pub detector_tau_m: f32,
    pub detector_tau_d: f32,
    pub eta_w: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub eta_d: f32,
    pub tau_d: f32,
    pub tau_e_d: f32,
    pub bptt_epochs: usize,
}

impl DelayPlasticityConfig {
    /// Default preregistered pilot on `TemporalOrderSplit` (`>= 5` ChaCha12 seeds).
    pub fn temporal_order_pilot() -> Self {
        Self {
            protocol_version: DELAY_PLASTICITY_PROTOCOL_VERSION,
            dataset: DelayDataset::TemporalOrder { difficulty_idx: 0 },
            master_seed: 0xDE1A_7000_0000_0001,
            n_seeds: 5,
            n_train: 160,
            n_test: 80,
            epochs: 15,
            cells_per_class: 8,
            max_delay: 20,
            detector_tau_m: 4.0,
            detector_tau_d: 4.0,
            eta_w: 0.012,
            lambda: 1e-3,
            tau_e: 24.0,
            eta_d: 1.8,
            tau_d: 12.0,
            tau_e_d: 24.0,
            bptt_epochs: 15,
        }
    }

    /// Preset for SHD event-cache evaluation (`>= 5` ChaCha12 seeds).
    pub fn shd_pilot() -> Self {
        Self {
            protocol_version: DELAY_PLASTICITY_PROTOCOL_VERSION,
            dataset: DelayDataset::Shd,
            master_seed: 0xDE1A_5AD0_0000_0001,
            n_seeds: 5,
            n_train: 80,
            n_test: 40,
            epochs: 8,
            cells_per_class: 2,
            max_delay: 25,
            detector_tau_m: 6.0,
            detector_tau_d: 6.0,
            eta_w: 0.008,
            lambda: 5e-4,
            tau_e: 30.0,
            eta_d: 1.0,
            tau_d: 15.0,
            tau_e_d: 30.0,
            bptt_epochs: 10,
        }
    }

    /// Deterministic per-replicate ChaCha12 seed derived from `master_seed`.
    #[inline]
    pub fn seed_for(&self, index: usize) -> u64 {
        self.master_seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// Stable FNV-1a config hash for provenance verification (`GC3`).
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |hash: &mut u64, word: u64| {
            *hash ^= word;
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        };
        mix(&mut h, self.protocol_version);
        match self.dataset {
            DelayDataset::TemporalOrder { difficulty_idx } => {
                mix(&mut h, 1);
                mix(&mut h, difficulty_idx as u64);
            }
            DelayDataset::Shd => {
                mix(&mut h, 2);
            }
        }
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.n_train as u64);
        mix(&mut h, self.n_test as u64);
        mix(&mut h, self.epochs as u64);
        mix(&mut h, self.cells_per_class as u64);
        mix(&mut h, self.max_delay);
        mix(&mut h, self.detector_tau_m.to_bits() as u64);
        mix(&mut h, self.detector_tau_d.to_bits() as u64);
        mix(&mut h, self.eta_w.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.eta_d.to_bits() as u64);
        mix(&mut h, self.tau_d.to_bits() as u64);
        mix(&mut h, self.tau_e_d.to_bits() as u64);
        mix(&mut h, self.bptt_epochs as u64);
        format!("{DELAY_PLASTICITY_HASH_PREFIX}-{h:016x}")
    }
}
