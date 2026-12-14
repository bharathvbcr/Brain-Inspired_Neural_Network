//! Synthetic event-stream generators with known ground truth (U12).
//!
//! Spike-/time-friendly by construction — not statically-encoded image benchmarks.

use binn_core::Rng;

use crate::encoder::Sample;

/// Disjoint ChaCha12 substream salt for drift/burst noise (GC3).
const DRIFT_SUBSTREAM_SALT: u64 = 0xD12F_7000_5A17_C4A1;

/// Non-stationary concept-drift or test-time sensor burst schedule for [`SyntheticStream`].
#[derive(Clone, Debug, PartialEq)]
pub enum DriftSchedule {
    /// Abrupt prototype swap at `change_step`: class prototypes cyclically shift
    /// by `shift` slots (modulo `n_classes`) for every step `>= change_step`.
    Abrupt { change_step: u64, shift: usize },
    /// Gradual prototype rotation over `[start_step, end_step]`: linearly
    /// interpolates from the initial prototype to the `shift`-rotated prototype.
    Gradual {
        start_step: u64,
        end_step: u64,
        shift: usize,
    },
    /// Per-step sensor burst noise: starts a burst of `burst_len` consecutive
    /// steps with probability `rate`, mixing `intensity` uniform burst noise
    /// drawn from a disjoint ChaCha12 substream.
    BurstNoise {
        rate: f32,
        burst_len: usize,
        intensity: f32,
    },
}

/// Public config that reproduces a stream byte-for-byte (same seed ⇒ same samples).
#[derive(Clone, Debug, PartialEq)]
pub struct SynthConfig {
    /// ChaCha seed (GC3).
    pub seed: u64,
    /// Feature dimensionality.
    pub n_features: usize,
    /// Number of discrete classes.
    pub n_classes: usize,
    /// Length of each temporal sequence (1 = iid samples).
    pub sequence_len: usize,
    /// Noise / class-overlap knob in `[0, 1]` (0 = linearly separable).
    pub difficulty: f32,
    /// Compositional depth (reserved for C3 credit-depth tasks; ≥ 1).
    pub depth: usize,
    /// Optional non-stationary drift schedule. `None` preserves the exact legacy
    /// stationary stream and FNV-1a fingerprint.
    pub drift: Option<DriftSchedule>,
}

impl SynthConfig {
    /// Sensible defaults for unit tests (temporal, multi-class).
    pub fn toy(seed: u64) -> Self {
        Self {
            seed,
            n_features: 4,
            n_classes: 3,
            sequence_len: 8,
            difficulty: 0.1,
            depth: 1,
            drift: None,
        }
    }

    /// Attach a [`DriftSchedule`] to this configuration.
    #[inline]
    pub fn with_drift(mut self, drift: DriftSchedule) -> Self {
        self.drift = Some(drift);
        self
    }

    /// Stable fingerprint of the public config (not the drawn samples).
    ///
    /// When `drift` is `None`, this hashes the exact original six fields so
    /// legacy fingerprints are preserved bit-for-bit.
    pub fn fingerprint(&self) -> u64 {
        // FNV-1a 64 over the config fields.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for word in [
            self.seed,
            self.n_features as u64,
            self.n_classes as u64,
            self.sequence_len as u64,
            self.difficulty.to_bits() as u64,
            self.depth as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        if let Some(ref drift) = self.drift {
            let mix = |acc: &mut u64, word: u64| {
                *acc ^= word;
                *acc = acc.wrapping_mul(0x100_0000_01b3);
            };
            match drift {
                DriftSchedule::Abrupt { change_step, shift } => {
                    mix(&mut h, 1);
                    mix(&mut h, *change_step);
                    mix(&mut h, *shift as u64);
                }
                DriftSchedule::Gradual {
                    start_step,
                    end_step,
                    shift,
                } => {
                    mix(&mut h, 2);
                    mix(&mut h, *start_step);
                    mix(&mut h, *end_step);
                    mix(&mut h, *shift as u64);
                }
                DriftSchedule::BurstNoise {
                    rate,
                    burst_len,
                    intensity,
                } => {
                    mix(&mut h, 3);
                    mix(&mut h, rate.to_bits() as u64);
                    mix(&mut h, *burst_len as u64);
                    mix(&mut h, intensity.to_bits() as u64);
                }
            }
        }
        h
    }
}

/// Parametric, seeded, ground-truthed synthetic stream.
#[derive(Clone, Debug)]
pub struct SyntheticStream {
    config: SynthConfig,
    rng: Rng,
    drift_rng: Rng,
    burst_remaining: usize,
    index: u64,
}

impl SyntheticStream {
    /// Open a stream from `config`. Identical configs yield identical draws.
    ///
    /// # Panics
    ///
    /// Panics if `n_features == 0`, `n_classes == 0`, `sequence_len == 0`, or
    /// `depth == 0`.
    pub fn new(config: SynthConfig) -> Self {
        assert!(config.n_features > 0);
        assert!(config.n_classes > 0);
        assert!(config.sequence_len > 0);
        assert!(config.depth > 0);
        let rng = Rng::new(config.seed);
        let drift_rng = Rng::new(config.seed ^ DRIFT_SUBSTREAM_SALT);
        Self {
            config,
            rng,
            drift_rng,
            burst_remaining: 0,
            index: 0,
        }
    }

    /// Borrow the public config.
    #[inline]
    pub fn config(&self) -> &SynthConfig {
        &self.config
    }

    /// Number of samples drawn so far.
    #[inline]
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Config fingerprint (dataset byte-identity for harness logs).
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }

    /// Draw the next labeled sample.
    ///
    /// Ground truth: class `c` owns a one-hot-ish prototype on a cyclic feature
    /// subset; `difficulty` mixes in uniform noise. Depth > 1 XOR-folds extra
    /// latent bits into the label (compositional / credit-depth knob).
    ///
    /// When `config.drift` is `None`, the draw sequence is bit-identical to the
    /// legacy stationary generator. When `Some`, abrupt swaps, gradual prototype
    /// rotation, or disjoint-substream burst noise is applied at the current step.
    pub fn next_sample(&mut self) -> Sample {
        let n_f = self.config.n_features;
        let n_c = self.config.n_classes;
        let diff = self.config.difficulty.clamp(0.0, 1.0);

        let base_class = self.rng.gen_index(n_c) as u32;
        let mut label = base_class;
        // Compositional depth: XOR additional latent bits into the label.
        for _ in 1..self.config.depth {
            let bit = self.rng.gen_index(n_c) as u32;
            label ^= bit;
        }
        label %= n_c as u32;

        let mut values = Vec::with_capacity(n_f);
        match &self.config.drift {
            None => {
                for i in 0..n_f {
                    let proto = if i % n_c == label as usize {
                        0.85
                    } else {
                        0.15
                    };
                    let noise = self.rng.next_f32();
                    let v = (1.0 - diff) * proto + diff * noise;
                    values.push(v.clamp(0.0, 1.0));
                }
            }
            Some(DriftSchedule::Abrupt { change_step, shift }) => {
                let effective_class = if self.index >= *change_step {
                    (label as usize + *shift) % n_c
                } else {
                    label as usize
                };
                for i in 0..n_f {
                    let proto = if i % n_c == effective_class {
                        0.85
                    } else {
                        0.15
                    };
                    let noise = self.rng.next_f32();
                    let v = (1.0 - diff) * proto + diff * noise;
                    values.push(v.clamp(0.0, 1.0));
                }
            }
            Some(DriftSchedule::Gradual {
                start_step,
                end_step,
                shift,
            }) => {
                let alpha = if self.index <= *start_step {
                    0.0_f32
                } else if self.index >= *end_step {
                    1.0_f32
                } else {
                    let span = (*end_step).saturating_sub(*start_step).max(1);
                    (self.index - *start_step) as f32 / span as f32
                };
                let old_class = label as usize;
                let new_class = (label as usize + *shift) % n_c;
                for i in 0..n_f {
                    let proto_old = if i % n_c == old_class { 0.85 } else { 0.15 };
                    let proto_new = if i % n_c == new_class { 0.85 } else { 0.15 };
                    let proto = (1.0 - alpha) * proto_old + alpha * proto_new;
                    let noise = self.rng.next_f32();
                    let v = (1.0 - diff) * proto + diff * noise;
                    values.push(v.clamp(0.0, 1.0));
                }
            }
            Some(DriftSchedule::BurstNoise {
                rate,
                burst_len,
                intensity,
            }) => {
                let rate = rate.clamp(0.0, 1.0);
                let intensity = intensity.clamp(0.0, 1.0);
                if self.burst_remaining == 0 && rate > 0.0 && self.drift_rng.next_f32() < rate {
                    self.burst_remaining = (*burst_len).max(1);
                }
                let in_burst = self.burst_remaining > 0;
                if in_burst {
                    self.burst_remaining -= 1;
                }
                for i in 0..n_f {
                    let proto = if i % n_c == label as usize {
                        0.85
                    } else {
                        0.15
                    };
                    let noise = self.rng.next_f32();
                    let mut v = (1.0 - diff) * proto + diff * noise;
                    if in_burst {
                        let burst_val = self.drift_rng.next_f32();
                        v = (1.0 - intensity) * v + intensity * burst_val;
                    }
                    values.push(v.clamp(0.0, 1.0));
                }
            }
        }

        self.index += 1;
        Sample::with_label(values, label)
    }

    /// Draw a temporal sequence of length `config.sequence_len`.
    ///
    /// All frames share one ground-truth label (spike-friendly temporal object).
    pub fn next_sequence(&mut self) -> Vec<Sample> {
        let len = self.config.sequence_len;
        let first = self.next_sample();
        let label = first.label;
        let mut seq = Vec::with_capacity(len);
        seq.push(first);
        for _ in 1..len {
            let mut s = self.next_sample();
            // Preserve sequence-level label; keep per-frame feature jitter.
            s.label = label;
            seq.push(s);
        }
        // We over-advanced index by `len` already via next_sample; fine.
        seq
    }
}

/// Backward-compatible alias used by early stubs.
pub type Synth = SyntheticStream;

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_fingerprint(
        seed: u64,
        n_features: usize,
        n_classes: usize,
        sequence_len: usize,
        difficulty: f32,
        depth: usize,
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for word in [
            seed,
            n_features as u64,
            n_classes as u64,
            sequence_len as u64,
            difficulty.to_bits() as u64,
            depth as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    #[test]
    fn same_seed_reproduces_samples() {
        let cfg = SynthConfig::toy(0xB177_DA7A);
        let mut a = SyntheticStream::new(cfg.clone());
        let mut b = SyntheticStream::new(cfg);
        for _ in 0..32 {
            assert_eq!(a.next_sample(), b.next_sample());
        }
        assert_eq!(a.config_fingerprint(), b.config_fingerprint());
    }

    #[test]
    fn drift_none_preserves_legacy_fingerprint_and_samples_bit_for_bit() {
        let cfg = SynthConfig::toy(0xB177_DA7A);
        assert!(cfg.drift.is_none());
        let expected_fp = legacy_fingerprint(
            cfg.seed,
            cfg.n_features,
            cfg.n_classes,
            cfg.sequence_len,
            cfg.difficulty,
            cfg.depth,
        );
        assert_eq!(cfg.fingerprint(), expected_fp);

        // Independently replay the exact legacy generator loop.
        let mut legacy_rng = Rng::new(cfg.seed);
        let mut stream = SyntheticStream::new(cfg.clone());
        for _ in 0..16 {
            let label = legacy_rng.gen_index(cfg.n_classes) as u32 % cfg.n_classes as u32;
            let mut expected_vals = Vec::with_capacity(cfg.n_features);
            for i in 0..cfg.n_features {
                let proto = if i % cfg.n_classes == label as usize {
                    0.85
                } else {
                    0.15
                };
                let noise = legacy_rng.next_f32();
                let v = (1.0 - cfg.difficulty) * proto + cfg.difficulty * noise;
                expected_vals.push(v.clamp(0.0, 1.0));
            }
            let got = stream.next_sample();
            assert_eq!(got.label, Some(label));
            let got_bits: Vec<u32> = got.values.iter().map(|v| v.to_bits()).collect();
            let exp_bits: Vec<u32> = expected_vals.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, exp_bits);
        }
    }

    #[test]
    fn abrupt_drift_swaps_prototypes_deterministically() {
        let base_cfg = SynthConfig {
            seed: 99,
            n_features: 6,
            n_classes: 3,
            sequence_len: 1,
            difficulty: 0.0,
            depth: 1,
            drift: None,
        };
        let drift_cfg = base_cfg.clone().with_drift(DriftSchedule::Abrupt {
            change_step: 5,
            shift: 1,
        });
        assert_ne!(base_cfg.fingerprint(), drift_cfg.fingerprint());

        let mut s_base = SyntheticStream::new(base_cfg);
        let mut s_a = SyntheticStream::new(drift_cfg.clone());
        let mut s_b = SyntheticStream::new(drift_cfg);

        for step in 0..12 {
            let ref_sample = s_base.next_sample();
            let a = s_a.next_sample();
            let b = s_b.next_sample();
            assert_eq!(a, b, "abrupt drift must replay bit-identically");
            assert_eq!(a.label, ref_sample.label);
            if step < 5 {
                assert_eq!(a.values, ref_sample.values);
            } else {
                let shifted = (a.label.unwrap() as usize + 1) % 3;
                assert!((a.values[shifted] - 0.85).abs() < 1e-6);
                assert!((a.values[a.label.unwrap() as usize] - 0.15).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn gradual_drift_interpolates_prototypes_deterministically() {
        let cfg = SynthConfig {
            seed: 123,
            n_features: 4,
            n_classes: 2,
            sequence_len: 1,
            difficulty: 0.0,
            depth: 1,
            drift: Some(DriftSchedule::Gradual {
                start_step: 2,
                end_step: 6,
                shift: 1,
            }),
        };
        let mut a = SyntheticStream::new(cfg.clone());
        let mut b = SyntheticStream::new(cfg);

        for step in 0..8 {
            let sa = a.next_sample();
            let sb = b.next_sample();
            assert_eq!(sa, sb, "gradual drift must replay bit-identically");
            let c = sa.label.unwrap() as usize;
            if step == 4 {
                // Midpoint alpha = 0.5 => both prototypes equal 0.50
                assert!((sa.values[c] - 0.5).abs() < 1e-6);
                assert!((sa.values[1 - c] - 0.5).abs() < 1e-6);
            } else if step >= 6 {
                assert!((sa.values[1 - c] - 0.85).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn burst_noise_is_deterministic_and_perturbs_values() {
        let base_cfg = SynthConfig {
            seed: 55,
            n_features: 6,
            n_classes: 3,
            sequence_len: 1,
            difficulty: 0.05,
            depth: 1,
            drift: None,
        };
        let burst_cfg = base_cfg.clone().with_drift(DriftSchedule::BurstNoise {
            rate: 0.35,
            burst_len: 3,
            intensity: 0.8,
        });
        assert_ne!(base_cfg.fingerprint(), burst_cfg.fingerprint());

        let mut s_base = SyntheticStream::new(base_cfg);
        let mut s_a = SyntheticStream::new(burst_cfg.clone());
        let mut s_b = SyntheticStream::new(burst_cfg);

        let mut changed = 0usize;
        for _ in 0..40 {
            let r = s_base.next_sample();
            let a = s_a.next_sample();
            let b = s_b.next_sample();
            assert_eq!(a, b, "burst noise must replay bit-identically");
            assert_eq!(a.label, r.label);
            if a.values != r.values {
                changed += 1;
            }
        }
        assert!(changed > 0, "burst noise must perturb at least some steps");
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = SyntheticStream::new(SynthConfig::toy(1));
        let mut b = SyntheticStream::new(SynthConfig::toy(2));
        assert_ne!(a.next_sample(), b.next_sample());
    }

    #[test]
    fn sequences_are_labeled_and_temporal() {
        let mut s = SyntheticStream::new(SynthConfig::toy(7));
        let seq = s.next_sequence();
        assert_eq!(seq.len(), 8);
        let label = seq[0].label;
        assert!(label.is_some());
        assert!(seq.iter().all(|x| x.label == label));
    }
}
