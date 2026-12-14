//! Composable non-stationary drift streams for synthetic and SHD benchmarks.
//!
//! Learner-facing [`DriftSample`] exposes only `(sequence, label)` — never
//! regime IDs, change-point flags, or noise masks. Regime identity and
//! change-point schedules are harness-private accessors on [`DriftStream`] and
//! [`ShdDriftStream`], matching [`crate::ClassIncrementalStream`].
//!
//! Determinism (GC3): stream generation and noise/burst corruption draw from
//! disjoint ChaCha12 substreams (`binn_core::Rng`), so identical
//! [`DriftConfig`] fingerprints reproduce bit-identical samples and masks.

use binn_core::Rng;

use crate::encoder::Sample;
use crate::shd::{ShdSample, ShdSplit};

/// Disjoint ChaCha12 domain-separation tags (GC3).
const TAG_SYNTH_GEN: u64 = 0xD81F_76E4_0000_0001;
const TAG_SYNTH_NOISE: u64 = 0xD81F_76E4_0000_0002;
const TAG_SHD_ORDER: u64 = 0xD81F_58D0_0000_0001;
const TAG_SHD_NOISE: u64 = 0xD81F_58D0_0000_0002;

/// Non-stationary drift regimes supported by the composable drift suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriftRegime {
    /// Abrupt concept swap: class-to-prototype or label mapping swaps at each
    /// scheduled change point `t_c`.
    AbruptConceptSwap,
    /// Gradual feature drift: continuous channel-gain modulation and feature
    /// rotation across `[t_c, t_c + drift_window]`.
    GradualFeatureDrift,
    /// Sensor burst / spike dropout: per-step ChaCha12 dropout and burst noise
    /// masks applied during burst windows or test-time-only evaluation.
    SensorBurstDropout,
}

impl DriftRegime {
    /// Stable lowercase identifier for CLI flags, config hashes, and logs.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AbruptConceptSwap => "abrupt",
            Self::GradualFeatureDrift => "gradual",
            Self::SensorBurstDropout => "burst",
        }
    }

    /// Parse a CLI regime string (`abrupt`, `gradual`, `burst`).
    pub fn from_str_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "abrupt" | "abrupt-concept-swap" | "abrupt_concept_swap" => {
                Some(Self::AbruptConceptSwap)
            }
            "gradual" | "gradual-feature-drift" | "gradual_feature_drift" => {
                Some(Self::GradualFeatureDrift)
            }
            "burst" | "sensor-burst-dropout" | "sensor_burst_dropout" => {
                Some(Self::SensorBurstDropout)
            }
            _ => None,
        }
    }

    /// Stable numeric code for config fingerprinting.
    #[inline]
    pub const fn code(self) -> u64 {
        match self {
            Self::AbruptConceptSwap => 1,
            Self::GradualFeatureDrift => 2,
            Self::SensorBurstDropout => 3,
        }
    }
}

/// Public, hashable configuration for a composable drift stream.
#[derive(Clone, Debug, PartialEq)]
pub struct DriftConfig {
    /// Master ChaCha12 seed (GC3). Substreams are derived with disjoint tags.
    pub seed: u64,
    /// Non-stationary regime.
    pub regime: DriftRegime,
    /// Feature / channel dimensionality (for synthetic streams; SHD uses split dims).
    pub n_features: usize,
    /// Number of discrete classes (`>= 2`).
    pub n_classes: usize,
    /// Frames per temporal sequence (`>= 1`).
    pub sequence_len: usize,
    /// Total stream steps.
    pub total_steps: usize,
    /// Harness-private change-point ticks `t_c` (sorted, `< total_steps`).
    pub change_points: Vec<usize>,
    /// Transition width in steps for [`DriftRegime::GradualFeatureDrift`].
    pub drift_window: usize,
    /// Active duration in steps for each [`DriftRegime::SensorBurstDropout`] window.
    pub burst_duration: usize,
    /// Probability in `[0, 1]` that a channel/spike is dropped during a burst.
    pub burst_dropout_prob: f32,
    /// Probability in `[0, 1]` that a spurious burst impulse is injected.
    pub burst_noise_rate: f32,
    /// Base feature noise level in `[0, 1]`.
    pub difficulty: f32,
    /// When true, corruption is applied only during test-time evaluation steps.
    pub test_only_corruption: bool,
}

impl DriftConfig {
    /// Quick/PILOT preset for CI smoke and unit tests.
    pub fn quick(seed: u64, regime: DriftRegime) -> Self {
        Self {
            seed,
            regime,
            n_features: 8,
            n_classes: 4,
            sequence_len: 4,
            total_steps: 96,
            change_points: vec![32, 64],
            drift_window: 16,
            burst_duration: 16,
            burst_dropout_prob: 0.45,
            burst_noise_rate: 0.15,
            difficulty: 0.08,
            test_only_corruption: false,
        }
    }

    /// Scientific-scale preset for preregistered confirmatory runs.
    pub fn scientific(seed: u64, regime: DriftRegime) -> Self {
        Self {
            seed,
            regime,
            n_features: 12,
            n_classes: 4,
            sequence_len: 6,
            total_steps: 400,
            change_points: vec![120, 240, 320],
            drift_window: 40,
            burst_duration: 40,
            burst_dropout_prob: 0.50,
            burst_noise_rate: 0.20,
            difficulty: 0.10,
            test_only_corruption: false,
        }
    }

    /// Stable FNV-1a 64-bit fingerprint over all configuration fields.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, self.seed);
        mix(&mut h, self.regime.code());
        mix(&mut h, self.n_features as u64);
        mix(&mut h, self.n_classes as u64);
        mix(&mut h, self.sequence_len as u64);
        mix(&mut h, self.total_steps as u64);
        mix(&mut h, self.change_points.len() as u64);
        for &cp in &self.change_points {
            mix(&mut h, cp as u64);
        }
        mix(&mut h, self.drift_window as u64);
        mix(&mut h, self.burst_duration as u64);
        mix(&mut h, self.burst_dropout_prob.to_bits() as u64);
        mix(&mut h, self.burst_noise_rate.to_bits() as u64);
        mix(&mut h, self.difficulty.to_bits() as u64);
        mix(&mut h, u64::from(self.test_only_corruption));
        h
    }
}

/// Learner-facing sample: temporal frames + class label ONLY.
///
/// Regime IDs, change-point ticks, and noise masks are strictly excluded from
/// this struct (harness-private on [`DriftStream`] / [`ShdDriftStream`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DriftSample {
    /// Temporal sequence of frames (all frames share `label`).
    pub sequence: Vec<Sample>,
    /// Ground-truth class label in `0..n_classes`.
    pub label: u32,
}

impl DriftSample {
    /// Mean feature vector across sequence frames (for flat baselines).
    pub fn flat_features(&self) -> Vec<f32> {
        let Some(first) = self.sequence.first() else {
            return Vec::new();
        };
        let n_f = first.values.len();
        let mut out = vec![0.0f32; n_f];
        let inv = 1.0 / (self.sequence.len().max(1) as f32);
        for frame in &self.sequence {
            for (dst, &val) in out.iter_mut().zip(frame.values.iter()) {
                *dst += val * inv;
            }
        }
        out
    }

    /// Raw frame vectors for sequence-consuming baselines.
    pub fn frame_vectors(&self) -> Vec<Vec<f32>> {
        self.sequence.iter().map(|s| s.values.clone()).collect()
    }
}

/// Composable synthetic non-stationary drift stream.
///
/// Uses disjoint ChaCha12 substreams for sample generation and noise/burst
/// corruption so every step and mask is bit-exact per seed.
#[derive(Clone, Debug)]
pub struct DriftStream {
    config: DriftConfig,
    gen_rng: Rng,
    noise_rng: Rng,
    step: usize,
    last_noise_mask: Vec<f32>,
}

impl DriftStream {
    /// Open a synthetic drift stream from `config`.
    ///
    /// # Panics
    ///
    /// Panics if `n_features == 0`, `n_classes < 2`, `sequence_len == 0`, or
    /// `total_steps == 0`.
    pub fn new(config: DriftConfig) -> Self {
        assert!(config.n_features > 0, "n_features must be > 0");
        assert!(config.n_classes >= 2, "n_classes must be >= 2");
        assert!(config.sequence_len > 0, "sequence_len must be > 0");
        assert!(config.total_steps > 0, "total_steps must be > 0");
        let gen_rng = Rng::new(config.seed ^ TAG_SYNTH_GEN);
        let noise_rng = Rng::new(config.seed ^ TAG_SYNTH_NOISE);
        Self {
            config,
            gen_rng,
            noise_rng,
            step: 0,
            last_noise_mask: Vec::new(),
        }
    }

    /// Borrow the public config.
    #[inline]
    pub fn config(&self) -> &DriftConfig {
        &self.config
    }

    /// Config fingerprint for harness logs.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }

    /// Harness-private: active drift regime (never exposed on [`DriftSample`]).
    #[inline]
    pub fn regime_id(&self) -> DriftRegime {
        self.config.regime
    }

    /// Harness-private: scheduled change-point ticks.
    #[inline]
    pub fn change_points(&self) -> &[usize] {
        &self.config.change_points
    }

    /// Harness-private: current stream step (number of samples emitted so far).
    #[inline]
    pub fn current_step(&self) -> usize {
        self.step
    }

    /// Harness-private: true when `step` is a scheduled change point.
    #[inline]
    pub fn is_change_point(&self, step: usize) -> bool {
        self.config.change_points.contains(&step)
    }

    /// Harness-private: noise/dropout mask applied to the most recent sample.
    #[inline]
    pub fn last_noise_mask(&self) -> &[f32] {
        &self.last_noise_mask
    }

    /// True when all `total_steps` samples have been emitted.
    #[inline]
    pub fn exhausted(&self) -> bool {
        self.step >= self.config.total_steps
    }

    /// Emit the next learner-facing [`DriftSample`].
    pub fn next_sample(&mut self) -> Option<DriftSample> {
        if self.step >= self.config.total_steps {
            return None;
        }
        let t = self.step;
        let n_f = self.config.n_features;
        let n_c = self.config.n_classes;
        let diff = self.config.difficulty.clamp(0.0, 1.0);
        let len = self.config.sequence_len;

        let raw_label = self.gen_rng.gen_index(n_c) as u32;
        let concept_shift = count_passed_change_points(&self.config.change_points, t);

        // For AbruptConceptSwap, prototype assignment shifts abruptly at each t_c.
        let proto_class = match self.config.regime {
            DriftRegime::AbruptConceptSwap => (raw_label as usize + concept_shift) % n_c,
            DriftRegime::GradualFeatureDrift | DriftRegime::SensorBurstDropout => {
                raw_label as usize
            }
        };

        let grad_progress = gradual_progress(
            &self.config.change_points,
            t,
            self.config.drift_window.max(1),
        );
        let in_burst = self.config.regime == DriftRegime::SensorBurstDropout
            && is_in_burst_window(
                &self.config.change_points,
                t,
                self.config.burst_duration.max(1),
            );

        self.last_noise_mask.clear();
        self.last_noise_mask.resize(len * n_f, 1.0);

        let mut sequence = Vec::with_capacity(len);
        for frame_idx in 0..len {
            let mut base = Vec::with_capacity(n_f);
            for i in 0..n_f {
                let proto = if i % n_c == proto_class { 0.88 } else { 0.12 };
                let noise = self.gen_rng.next_f32();
                base.push(((1.0 - diff) * proto + diff * noise).clamp(0.0, 1.0));
            }

            let mut values = match self.config.regime {
                DriftRegime::GradualFeatureDrift => {
                    apply_gradual_rotation_and_gain(&base, grad_progress, concept_shift, frame_idx)
                }
                DriftRegime::AbruptConceptSwap | DriftRegime::SensorBurstDropout => base,
            };

            if in_burst {
                let mask_slice = &mut self.last_noise_mask[frame_idx * n_f..(frame_idx + 1) * n_f];
                apply_burst_corruption(
                    &mut values,
                    mask_slice,
                    self.config.burst_dropout_prob,
                    self.config.burst_noise_rate,
                    &mut self.noise_rng,
                );
            }

            sequence.push(Sample::with_label(values, raw_label));
        }

        self.step += 1;
        Some(DriftSample {
            sequence,
            label: raw_label,
        })
    }
}

/// Online SHD drift wrapper over an immutable [`ShdSplit`].
///
/// Never mutates the underlying [`ShdSplit`] or on-disk cache. Supports:
/// - Abrupt label swaps at scheduled change points.
/// - Gradual channel-gain modulation and frequency shift drift.
/// - Test-time-only sensor burst / spike dropout from a disjoint ChaCha12 seed.
#[derive(Clone, Debug)]
pub struct ShdDriftStream {
    split: ShdSplit,
    config: DriftConfig,
    order_rng: Rng,
    noise_rng: Rng,
    step: usize,
    use_test_split: bool,
    last_noise_mask: Vec<f32>,
}

impl ShdDriftStream {
    /// Wrap an [`ShdSplit`] for online prequential streaming.
    ///
    /// When `use_test_split` is `true`, draws from `split.test`; otherwise draws
    /// from `split.train`. When `config.test_only_corruption` is `true`,
    /// corruption is applied only if `use_test_split` is `true`.
    pub fn new(split: ShdSplit, config: DriftConfig, use_test_split: bool) -> Self {
        let source_len = if use_test_split {
            split.test.len()
        } else {
            split.train.len()
        };
        assert!(source_len > 0, "ShdDriftStream requires non-empty split");
        assert!(config.total_steps > 0, "total_steps must be > 0");
        let order_rng = Rng::new(config.seed ^ TAG_SHD_ORDER ^ u64::from(use_test_split));
        let noise_rng = Rng::new(config.seed ^ TAG_SHD_NOISE ^ u64::from(use_test_split));
        Self {
            split,
            config,
            order_rng,
            noise_rng,
            step: 0,
            use_test_split,
            last_noise_mask: Vec::new(),
        }
    }

    /// Borrow underlying split metadata.
    #[inline]
    pub fn split(&self) -> &ShdSplit {
        &self.split
    }

    /// Borrow public drift config.
    #[inline]
    pub fn config(&self) -> &DriftConfig {
        &self.config
    }

    /// Config fingerprint for harness logs.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }

    /// Harness-private: active drift regime.
    #[inline]
    pub fn regime_id(&self) -> DriftRegime {
        self.config.regime
    }

    /// Harness-private: scheduled change-point ticks.
    #[inline]
    pub fn change_points(&self) -> &[usize] {
        &self.config.change_points
    }

    /// Harness-private: current stream step.
    #[inline]
    pub fn current_step(&self) -> usize {
        self.step
    }

    /// Harness-private: last applied noise/dropout mask (length `t * n_in`).
    #[inline]
    pub fn last_noise_mask(&self) -> &[f32] {
        &self.last_noise_mask
    }

    /// True when all `total_steps` examples have been emitted.
    #[inline]
    pub fn exhausted(&self) -> bool {
        self.step >= self.config.total_steps
    }

    /// Emit the next learner-facing [`DriftSample`] from the wrapped SHD split.
    pub fn next_sample(&mut self) -> Option<DriftSample> {
        if self.step >= self.config.total_steps {
            return None;
        }
        let t = self.step;
        let pool: &[ShdSample] = if self.use_test_split {
            &self.split.test
        } else {
            &self.split.train
        };
        let idx = self.order_rng.gen_index(pool.len());
        let src = &pool[idx];
        let n_in = src.n_in;
        let n_t = src.t;
        let n_c = self.split.n_classes.max(2);

        let should_corrupt = !self.config.test_only_corruption || self.use_test_split;
        let concept_shift = count_passed_change_points(&self.config.change_points, t);

        let label = if should_corrupt && self.config.regime == DriftRegime::AbruptConceptSwap {
            ((src.label as usize + concept_shift) % n_c) as u32
        } else {
            src.label
        };

        let grad_progress = gradual_progress(
            &self.config.change_points,
            t,
            self.config.drift_window.max(1),
        );
        let in_burst = should_corrupt
            && self.config.regime == DriftRegime::SensorBurstDropout
            && (self.config.test_only_corruption
                || is_in_burst_window(
                    &self.config.change_points,
                    t,
                    self.config.burst_duration.max(1),
                ));

        self.last_noise_mask.clear();
        self.last_noise_mask.resize(n_t * n_in, 1.0);

        let mut sequence = Vec::with_capacity(n_t);
        for frame_idx in 0..n_t {
            let base = src.frame(frame_idx);
            let mut values =
                if should_corrupt && self.config.regime == DriftRegime::GradualFeatureDrift {
                    apply_gradual_rotation_and_gain(base, grad_progress, concept_shift, frame_idx)
                } else {
                    base.to_vec()
                };

            if in_burst {
                let mask_slice =
                    &mut self.last_noise_mask[frame_idx * n_in..(frame_idx + 1) * n_in];
                apply_burst_corruption(
                    &mut values,
                    mask_slice,
                    self.config.burst_dropout_prob,
                    self.config.burst_noise_rate,
                    &mut self.noise_rng,
                );
            }

            sequence.push(Sample::with_label(values, label));
        }

        self.step += 1;
        Some(DriftSample { sequence, label })
    }
}

fn count_passed_change_points(change_points: &[usize], step: usize) -> usize {
    change_points.iter().filter(|&&cp| step >= cp).count()
}

fn gradual_progress(change_points: &[usize], step: usize, drift_window: usize) -> f32 {
    let mut total = 0.0f32;
    let w = drift_window.max(1) as f32;
    for &cp in change_points {
        if step >= cp {
            let elapsed = (step - cp) as f32;
            total += (elapsed / w).clamp(0.0, 1.0);
        }
    }
    total
}

fn is_in_burst_window(change_points: &[usize], step: usize, burst_duration: usize) -> bool {
    if change_points.is_empty() {
        return true;
    }
    change_points
        .iter()
        .any(|&cp| step >= cp && step < cp.saturating_add(burst_duration))
}

/// Smoothly rotate adjacent feature pairs and modulate channel gains.
fn apply_gradual_rotation_and_gain(
    base: &[f32],
    progress: f32,
    _concept_shift: usize,
    frame_idx: usize,
) -> Vec<f32> {
    if progress <= 0.0 || base.is_empty() {
        return base.to_vec();
    }
    let n = base.len();
    let mut out = base.to_vec();
    let theta = progress * std::f32::consts::FRAC_PI_2;
    let (sin_t, cos_t) = theta.sin_cos();

    // Pairwise Givens-like feature mixing across adjacent channels.
    let mut i = 0;
    while i + 1 < n {
        let a = out[i];
        let b = out[i + 1];
        out[i] = (a * cos_t + b * sin_t).clamp(0.0, 1.0);
        out[i + 1] = (b * cos_t + a * sin_t * 0.5).clamp(0.0, 1.0);
        i += 2;
    }

    // Smooth channel-gain tilt.
    let denom = n.max(1) as f32;
    for (ch, v) in out.iter_mut().enumerate() {
        let phase = ((ch + frame_idx) as f32 / denom) * std::f32::consts::TAU;
        let gain = 1.0 + 0.35 * progress.min(1.0) * phase.sin();
        *v = (*v * gain).clamp(0.0, 1.0);
    }
    out
}

/// Per-step sensor dropout and spurious burst injection from a disjoint ChaCha12 RNG.
fn apply_burst_corruption(
    values: &mut [f32],
    mask: &mut [f32],
    dropout_prob: f32,
    noise_rate: f32,
    rng: &mut Rng,
) {
    let p_drop = dropout_prob.clamp(0.0, 1.0);
    let p_burst = noise_rate.clamp(0.0, 1.0);
    for (v, m) in values.iter_mut().zip(mask.iter_mut()) {
        let u_drop = rng.next_f32();
        if u_drop < p_drop {
            *v = 0.0;
            *m = 0.0;
        } else {
            *m = 1.0;
        }
        let u_burst = rng.next_f32();
        if u_burst < p_burst {
            let amp = 0.65 + 0.35 * rng.next_f32();
            *v = (*v + amp).clamp(0.0, 1.0);
            *m = -amp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd::synthesize_fixture;

    #[test]
    fn synth_drift_bit_identical_per_seed_all_regimes() {
        for regime in [
            DriftRegime::AbruptConceptSwap,
            DriftRegime::GradualFeatureDrift,
            DriftRegime::SensorBurstDropout,
        ] {
            let cfg = DriftConfig::quick(0x6010_0001, regime);
            let mut a = DriftStream::new(cfg.clone());
            let mut b = DriftStream::new(cfg);
            assert_eq!(a.config_fingerprint(), b.config_fingerprint());
            assert_eq!(a.regime_id(), regime);
            while let (Some(sa), Some(sb)) = (a.next_sample(), b.next_sample()) {
                assert_eq!(sa, sb, "sample mismatch in regime {regime:?}");
                assert_eq!(
                    a.last_noise_mask(),
                    b.last_noise_mask(),
                    "noise mask mismatch in regime {regime:?}"
                );
            }
            assert!(a.exhausted() && b.exhausted());
        }
    }

    #[test]
    fn shd_drift_bit_identical_per_seed_all_regimes() {
        let split = synthesize_fixture(24, 16, 12, 8, 4, 0x58D_F187);
        for regime in [
            DriftRegime::AbruptConceptSwap,
            DriftRegime::GradualFeatureDrift,
            DriftRegime::SensorBurstDropout,
        ] {
            let mut cfg = DriftConfig::quick(0x6020_0001, regime);
            cfg.total_steps = 32;
            cfg.change_points = vec![10, 20];
            cfg.burst_duration = 8;
            cfg.drift_window = 8;
            let mut a = ShdDriftStream::new(split.clone(), cfg.clone(), true);
            let mut b = ShdDriftStream::new(split.clone(), cfg, true);
            assert_eq!(a.config_fingerprint(), b.config_fingerprint());
            while let (Some(sa), Some(sb)) = (a.next_sample(), b.next_sample()) {
                assert_eq!(sa, sb, "SHD sample mismatch in regime {regime:?}");
                assert_eq!(
                    a.last_noise_mask(),
                    b.last_noise_mask(),
                    "SHD noise mask mismatch in regime {regime:?}"
                );
            }
            assert!(a.exhausted() && b.exhausted());
        }
    }

    #[test]
    fn test_only_corruption_leaves_train_intact_and_corrupts_test() {
        let split = synthesize_fixture(16, 16, 12, 6, 4, 0xABCD);
        let mut cfg = DriftConfig::quick(42, DriftRegime::SensorBurstDropout);
        cfg.total_steps = 16;
        cfg.change_points = vec![0];
        cfg.burst_duration = 16;
        cfg.burst_dropout_prob = 0.5;
        cfg.burst_noise_rate = 0.25;
        cfg.test_only_corruption = true;

        let mut train_stream = ShdDriftStream::new(split.clone(), cfg.clone(), false);
        let mut test_stream = ShdDriftStream::new(split, cfg, true);

        let _ = train_stream.next_sample().unwrap();
        assert!(
            train_stream.last_noise_mask().iter().all(|&m| m == 1.0),
            "test_only_corruption must not corrupt training stream"
        );

        let _ = test_stream.next_sample().unwrap();
        assert!(
            test_stream.last_noise_mask().iter().any(|&m| m != 1.0),
            "test_only_corruption must apply noise mask to test stream"
        );
    }

    #[test]
    fn drift_sample_exposes_no_regime_or_change_point_fields() {
        let cfg = DriftConfig::quick(7, DriftRegime::AbruptConceptSwap);
        let mut stream = DriftStream::new(cfg);
        let sample = stream.next_sample().unwrap();
        // Destructuring proves DriftSample contains ONLY sequence + label.
        let DriftSample { sequence, label } = sample;
        assert!(!sequence.is_empty());
        assert!(label < 4);
        assert_eq!(stream.regime_id(), DriftRegime::AbruptConceptSwap);
        assert_eq!(stream.change_points(), &[32, 64]);
    }
}
