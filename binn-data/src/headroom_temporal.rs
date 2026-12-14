//! Configurable-headroom temporal coincidence task family.
//!
//! Decouples matched-architecture and transfer-gap benchmarks from the
//! hardcoded `n_features = 2`, `sequence_len = 8` parameters of
//! [`crate::datasets::CoincidenceTask`], which now saturates SuperSpike BPTT
//! ceilings at `1.0000`.
//!
//! ## Design
//!
//! Each trial is a dense `[sequence_len × n_features]` spike-frame sequence
//! with strict 50/50 binary labels:
//! - Channels `0` and `1` carry a marked target pair `(t0, t1)` with amplitude
//!   `target_amplitude`: positive (`label = 1`) iff `t1 - t0 <= max_lag`,
//!   negative (`label = 0`) iff `t1 - t0 > max_lag`.
//! - Distractor channels `2..n_features` receive `distractor_events` random
//!   impulses of amplitude `noise_amplitude`.
//! - Signal channels `0..2` optionally receive `signal_clutter_events` random
//!   impulses of amplitude `clutter_amplitude`.
//!
//! Because positive and negative trials have identical expected per-channel
//! event counts, rate-only readouts cannot exploit a trivial channel-count
//! shortcut; the task requires temporal coincidence detection under
//! configurable channel and temporal clutter.
//!
//! Also provides an adapter from [`crate::temporal_order::TemporalOrderSplit`]
//! (with frozen [`crate::temporal_order::TEMPORAL_DIFFICULTIES`]) so both
//! task families share the same runtime-sized example representation.

use binn_core::Rng;

use crate::encoder::Sample;
use crate::temporal_order::{
    TemporalOrderExample, TemporalOrderSplit, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};

/// Chance accuracy for binary headroom temporal classification.
pub const HEADROOM_CHANCE: f32 = 0.5;

/// Runtime configuration for the configurable-headroom temporal task.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadroomTemporalConfig {
    /// Number of input channels (`>= 2`; channels 0 and 1 carry the target pair).
    pub n_features: usize,
    /// Sequence length in timesteps (`>= max_lag + 2`).
    pub sequence_len: usize,
    /// Maximum linear lag `t1 - t0` counted as coincident (positive class).
    pub max_lag: usize,
    /// Number of distractor impulses placed on channels `2..n_features`.
    pub distractor_events: usize,
    /// Number of clutter impulses placed on signal channels `0..2`.
    pub signal_clutter_events: usize,
    /// Amplitude of the true coincidence pair on channels 0 and 1.
    pub target_amplitude: f32,
    /// Amplitude of distractor impulses on channels `2..n_features`.
    pub noise_amplitude: f32,
    /// Amplitude of clutter impulses on channels `0..2`.
    pub clutter_amplitude: f32,
}

impl HeadroomTemporalConfig {
    /// Construct a validated configuration.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        n_features: usize,
        sequence_len: usize,
        max_lag: usize,
        distractor_events: usize,
        signal_clutter_events: usize,
        target_amplitude: f32,
        noise_amplitude: f32,
        clutter_amplitude: f32,
    ) -> Self {
        Self {
            n_features,
            sequence_len,
            max_lag,
            distractor_events,
            signal_clutter_events,
            target_amplitude,
            noise_amplitude,
            clutter_amplitude,
        }
    }

    /// Validate runtime invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_features < 2 {
            return Err("HeadroomTemporalConfig requires n_features >= 2".into());
        }
        if self.max_lag < 1 {
            return Err("HeadroomTemporalConfig requires max_lag >= 1".into());
        }
        if self.sequence_len < self.max_lag + 2 {
            return Err(format!(
                "HeadroomTemporalConfig requires sequence_len ({}) >= max_lag + 2 ({})",
                self.sequence_len,
                self.max_lag + 2
            ));
        }
        if !self.target_amplitude.is_finite() || self.target_amplitude <= 0.0 {
            return Err("target_amplitude must be finite and positive".into());
        }
        if !self.noise_amplitude.is_finite() || self.noise_amplitude < 0.0 {
            return Err("noise_amplitude must be finite and non-negative".into());
        }
        if !self.clutter_amplitude.is_finite() || self.clutter_amplitude < 0.0 {
            return Err("clutter_amplitude must be finite and non-negative".into());
        }
        Ok(())
    }

    /// Mix all configuration fields into an FNV-1a hash.
    pub fn mix_into_hash(&self, hash: &mut u64) {
        mix(hash, self.n_features as u64);
        mix(hash, self.sequence_len as u64);
        mix(hash, self.max_lag as u64);
        mix(hash, self.distractor_events as u64);
        mix(hash, self.signal_clutter_events as u64);
        mix(hash, self.target_amplitude.to_bits() as u64);
        mix(hash, self.noise_amplitude.to_bits() as u64);
        mix(hash, self.clutter_amplitude.to_bits() as u64);
    }

    /// Standalone 64-bit fingerprint of this config.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        self.mix_into_hash(&mut h);
        h
    }
}

/// Frozen four-rung difficulty ladder for headroom calibration.
///
/// Rungs progress monotonically in channel count, temporal horizon, and
/// distractor/clutter load so calibration can select a rung whose tuned
/// SuperSpike BPTT ceiling lands strictly inside the T-4 band `(0.70, 0.90)`.
pub const HEADROOM_DIFFICULTIES: [HeadroomTemporalConfig; 4] = [
    // Rung 0: mild distractor load (high ceiling)
    HeadroomTemporalConfig::new(6, 12, 2, 8, 0, 0.95, 0.95, 0.0),
    // Rung 1: moderate channel + mild signal clutter
    HeadroomTemporalConfig::new(8, 14, 2, 14, 1, 0.95, 0.95, 0.55),
    // Rung 2: heavier channel + signal clutter
    HeadroomTemporalConfig::new(12, 16, 2, 24, 2, 0.95, 0.95, 0.60),
    // Rung 3: severe channel + signal clutter
    HeadroomTemporalConfig::new(16, 20, 2, 36, 3, 0.95, 0.95, 0.65),
];

/// One dense runtime-sized temporal example (`row-major [timesteps × n_features]`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadroomTemporalExample {
    /// Flattened `[t * n_features + c]` input frames.
    pub frames: Vec<f32>,
    pub timesteps: usize,
    pub n_features: usize,
    /// Binary label (`0` or `1`) or multi-class label when adapted from `TemporalOrderSplit`.
    pub label: u32,
}

impl HeadroomTemporalExample {
    /// Convert to fixed-encoder [`Sample`] frames compatible with the live C1 engine.
    pub fn to_samples(&self) -> Vec<Sample> {
        (0..self.timesteps)
            .map(|t| {
                let start = t * self.n_features;
                let end = start + self.n_features;
                Sample {
                    values: self.frames[start..end].to_vec(),
                    label: Some(self.label),
                }
            })
            .collect()
    }

    /// Adapt a [`TemporalOrderExample`] into the runtime-sized representation.
    ///
    /// When `binary_order_only` is true, maps classes `{0, 1}` (motif A before B)
    /// to label `0` and `{2, 3}` (motif B before A) to label `1`, preserving the
    /// exact byte-identical channel-count property of `TemporalOrderSplit`.
    pub fn from_temporal_order(ex: &TemporalOrderExample, binary_order_only: bool) -> Self {
        let label = if binary_order_only {
            u32::from(ex.label >= 2)
        } else {
            ex.label
        };
        Self {
            frames: ex.frames.clone(),
            timesteps: TEMPORAL_ORDER_T,
            n_features: TEMPORAL_ORDER_N_IN,
            label,
        }
    }
}

/// Deterministic train/test split for the headroom temporal task.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadroomTemporalSplit {
    pub train: Vec<HeadroomTemporalExample>,
    pub test: Vec<HeadroomTemporalExample>,
    pub config: HeadroomTemporalConfig,
    pub seed: u64,
}

impl HeadroomTemporalSplit {
    /// Generate balanced train and test splits from `seed` and `config`.
    pub fn generate(
        n_train: usize,
        n_test: usize,
        config: HeadroomTemporalConfig,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        if n_train < 2 || n_test < 2 {
            return Err("HeadroomTemporalSplit requires n_train >= 2 and n_test >= 2".into());
        }
        let mut train_task = HeadroomTemporalTask::new(seed ^ 0x7A11_4EAD_0000_0001, config)?;
        let mut test_task = HeadroomTemporalTask::new(seed ^ 0x7E57_4EAD_0000_0001, config)?;
        let train = (0..n_train).map(|_| train_task.next_example()).collect();
        let test = (0..n_test).map(|_| test_task.next_example()).collect();
        Ok(Self {
            train,
            test,
            config,
            seed,
        })
    }

    /// Stable FNV-1a fingerprint of config, seed, and every frame/label.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut h, self.seed);
        self.config.mix_into_hash(&mut h);
        for ex in self.train.iter().chain(&self.test) {
            mix(&mut h, ex.label as u64);
            for &v in &ex.frames {
                mix(&mut h, v.to_bits() as u64);
            }
        }
        h
    }
}

/// Adapt a [`TemporalOrderSplit`] into `(train, test)` [`HeadroomTemporalExample`] vectors.
pub fn adapt_temporal_order_split(
    split: &TemporalOrderSplit,
    binary_order_only: bool,
) -> (Vec<HeadroomTemporalExample>, Vec<HeadroomTemporalExample>) {
    let train = split
        .train
        .iter()
        .map(|ex| HeadroomTemporalExample::from_temporal_order(ex, binary_order_only))
        .collect();
    let test = split
        .test
        .iter()
        .map(|ex| HeadroomTemporalExample::from_temporal_order(ex, binary_order_only))
        .collect();
    (train, test)
}

/// Stateful seeded generator for configurable-headroom temporal coincidence trials.
#[derive(Clone, Debug)]
pub struct HeadroomTemporalTask {
    config: HeadroomTemporalConfig,
    rng: Rng,
    trial_id: u64,
}

impl HeadroomTemporalTask {
    /// Construct a new task generator from `seed` and `config`.
    pub fn new(seed: u64, config: HeadroomTemporalConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            rng: Rng::new(seed ^ 0x4EAD_C01A_0000_0001),
            trial_id: 0,
        })
    }

    /// Read the task configuration.
    #[inline]
    pub fn config(&self) -> HeadroomTemporalConfig {
        self.config
    }

    /// Draw the next dense runtime-sized example with strict 50/50 label alternation.
    pub fn next_example(&mut self) -> HeadroomTemporalExample {
        let cfg = self.config;
        let len = cfg.sequence_len;
        let n_in = cfg.n_features;
        let positive = (self.trial_id & 1) == 0;
        self.trial_id = self.trial_id.wrapping_add(1);

        let (t0, t1) = if positive {
            let lag = self.rng.gen_index(cfg.max_lag + 1); // 0..=max_lag
            let hi = len - 1 - lag;
            let a = self.rng.gen_index(hi + 1);
            (a, a + lag)
        } else {
            let span = (len - 1) - (cfg.max_lag + 1);
            let lag = cfg.max_lag + 1 + self.rng.gen_index(span + 1); // > max_lag
            let hi = len - 1 - lag;
            let a = self.rng.gen_index(hi + 1);
            (a, a + lag)
        };
        let label = u32::from((t1 - t0) <= cfg.max_lag);
        debug_assert_eq!(label, u32::from(positive));

        let mut frames = vec![0.0f32; len * n_in];
        // Signal pair on channels 0 and 1.
        frames[t0 * n_in] = cfg.target_amplitude;
        frames[t1 * n_in + 1] = cfg.target_amplitude;

        // Distractor impulses on channels 2..n_features.
        if n_in > 2 && cfg.noise_amplitude > 0.0 {
            for _ in 0..cfg.distractor_events {
                let t = self.rng.gen_index(len);
                let ch = 2 + self.rng.gen_index(n_in - 2);
                frames[t * n_in + ch] = (frames[t * n_in + ch] + cfg.noise_amplitude).min(1.0);
            }
        }

        // Clutter impulses on signal channels 0..2 (avoiding overwriting the exact
        // target slot so the true pair amplitude is preserved).
        if cfg.clutter_amplitude > 0.0 {
            for _ in 0..cfg.signal_clutter_events {
                let ch = self.rng.gen_index(2);
                let target_t = if ch == 0 { t0 } else { t1 };
                let mut t = self.rng.gen_index(len);
                if t == target_t {
                    t = (t + 1) % len;
                }
                frames[t * n_in + ch] = (frames[t * n_in + ch] + cfg.clutter_amplitude).min(1.0);
            }
        }

        HeadroomTemporalExample {
            frames,
            timesteps: len,
            n_features: n_in,
            label,
        }
    }

    /// Draw one trial as `(Vec<Sample>, label)` for live-engine runners.
    pub fn next_trial(&mut self) -> (Vec<Sample>, u32) {
        let ex = self.next_example();
        let label = ex.label;
        (ex.to_samples(), label)
    }

    /// Config fingerprint.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }
}

#[inline]
fn mix(hash: &mut u64, word: u64) {
    *hash ^= word;
    *hash = (*hash).wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal_order::TEMPORAL_DIFFICULTIES;

    #[test]
    fn headroom_split_is_deterministic_gc3() {
        let cfg = HEADROOM_DIFFICULTIES[2];
        let a = HeadroomTemporalSplit::generate(80, 40, cfg, 42).expect("split a");
        let b = HeadroomTemporalSplit::generate(80, 40, cfg, 42).expect("split b");
        assert_eq!(a, b);
        assert_eq!(a.fingerprint(), b.fingerprint());

        let c = HeadroomTemporalSplit::generate(80, 40, cfg, 43).expect("split c");
        assert_ne!(a.fingerprint(), c.fingerprint());
    }

    #[test]
    fn headroom_split_is_strictly_balanced() {
        for cfg in HEADROOM_DIFFICULTIES {
            let split = HeadroomTemporalSplit::generate(80, 40, cfg, 7).expect("split");
            let pos_train = split.train.iter().filter(|e| e.label == 1).count();
            let pos_test = split.test.iter().filter(|e| e.label == 1).count();
            assert_eq!(pos_train, 40);
            assert_eq!(pos_test, 20);
            for ex in split.train.iter().chain(&split.test) {
                assert_eq!(ex.frames.len(), cfg.sequence_len * cfg.n_features);
                assert_eq!(ex.timesteps, cfg.sequence_len);
                assert_eq!(ex.n_features, cfg.n_features);
            }
        }
    }

    #[test]
    fn headroom_next_trial_produces_valid_samples() {
        let cfg = HEADROOM_DIFFICULTIES[1];
        let mut task = HeadroomTemporalTask::new(99, cfg).expect("task");
        let (samples, label) = task.next_trial();
        assert_eq!(samples.len(), cfg.sequence_len);
        assert!(label <= 1);
        for s in &samples {
            assert_eq!(s.values.len(), cfg.n_features);
            assert_eq!(s.label, Some(label));
        }
    }

    #[test]
    fn temporal_order_adapter_preserves_shape_and_balance() {
        let split = TemporalOrderSplit::generate(32, 16, TEMPORAL_DIFFICULTIES[1], 19)
            .expect("temporal order split");
        let (train, test) = adapt_temporal_order_split(&split, true);
        assert_eq!(train.len(), 32);
        assert_eq!(test.len(), 16);
        assert_eq!(train.iter().filter(|e| e.label == 1).count(), 16);
        assert_eq!(test.iter().filter(|e| e.label == 1).count(), 8);
        assert_eq!(train[0].timesteps, TEMPORAL_ORDER_T);
        assert_eq!(train[0].n_features, TEMPORAL_ORDER_N_IN);
    }

    #[test]
    fn config_validation_rejects_invalid_shapes() {
        let bad_in = HeadroomTemporalConfig::new(1, 8, 1, 0, 0, 0.95, 0.5, 0.5);
        assert!(bad_in.validate().is_err());
        let bad_len = HeadroomTemporalConfig::new(4, 3, 2, 0, 0, 0.95, 0.5, 0.5);
        assert!(bad_len.validate().is_err());
    }
}
