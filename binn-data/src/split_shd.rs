//! Split-SHD class-incremental continual stream + shared [`ContinualStream`] trait.
//!
//! Wraps [`ShdSplit`](crate::shd::ShdSplit) into sequential class-incremental
//! phases (default 5 phases of 4 classes each = 20 SHD spoken-digit classes).
//!
//! Learner-facing API exposes only `(frames, label)` via [`SplitShdExample`] —
//! **no task or phase IDs**. Phase boundaries and held-out probes remain
//! harness-private, matching [`crate::class_incremental::ClassIncrementalStream`].

use binn_core::Rng;

use crate::encoder::Sample;
use crate::shd::{load_fixture, load_shd_split, ShdSample, ShdSplit, SHD_N_CLASSES};

/// Shared contract for class-incremental continual learning streams.
///
/// Learner-facing examples returned by [`ContinualStream::next_train`] must
/// contain only input features/frames and the class label — never task IDs.
/// Phase accessors and held-out probes are harness-private evaluation hooks.
pub trait ContinualStream {
    /// Learner-facing example type (no task/phase ID fields).
    type Example;

    /// Total number of classes in the curriculum.
    fn n_classes(&self) -> usize;

    /// Input feature / channel dimensionality.
    fn n_features(&self) -> usize;

    /// Total number of sequential phases in the curriculum.
    fn n_phases(&self) -> usize;

    /// Harness-private: current phase index in `0..n_phases()`.
    fn phase(&self) -> usize;

    /// Harness-private: class labels introduced in `phase`.
    fn phase_classes(&self, phase: usize) -> Vec<u32>;

    /// Harness-private: number of classes seen so far (inclusive of current phase).
    fn seen_classes(&self) -> usize;

    /// True when every phase has been exhausted.
    fn exhausted(&self) -> bool;

    /// Advance to the next phase. Returns `false` once all phases are complete.
    fn advance_phase(&mut self) -> bool;

    /// Remaining training examples in the current phase.
    fn remaining_in_phase(&self) -> usize;

    /// Next training example from the current phase (learner-facing, task-free).
    fn next_train(&mut self) -> Option<Self::Example>;

    /// Drain all remaining training examples in the current phase (harness helper).
    fn drain_phase_train(&mut self) -> Vec<Self::Example> {
        let mut out = Vec::with_capacity(self.remaining_in_phase());
        while let Some(ex) = self.next_train() {
            out.push(ex);
        }
        out
    }

    /// Harness-private: held-out probe examples for a single class.
    fn probe_class(&self, class: u32) -> Vec<Self::Example>;

    /// Harness-private: held-out probe examples for all classes in `phase`.
    fn probe_phase(&self, phase: usize) -> Vec<Self::Example> {
        let mut out = Vec::new();
        for c in self.phase_classes(phase) {
            out.extend(self.probe_class(c));
        }
        out
    }

    /// Stable configuration fingerprint for reproducible harness logs.
    fn config_fingerprint(&self) -> u64;
}

/// Public, hashable config for [`SplitShdStream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitShdConfig {
    /// ChaCha12 stream seed (GC3) used to shuffle within-phase example order.
    pub seed: u64,
    /// Number of sequential phases (default 5 for 20-class SHD).
    pub n_phases: usize,
    /// Number of distinct classes presented per phase (default 4).
    pub classes_per_phase: usize,
    /// Optional cap on training examples retained per class (None = all).
    pub max_train_per_class: Option<usize>,
    /// Optional cap on held-out probe examples retained per class (None = all).
    pub max_test_per_class: Option<usize>,
}

impl SplitShdConfig {
    /// Default scientific Split-SHD schedule: 5 sequential phases of 4 classes each.
    pub fn scientific(seed: u64) -> Self {
        Self {
            seed,
            n_phases: 5,
            classes_per_phase: 4,
            max_train_per_class: None,
            max_test_per_class: None,
        }
    }

    /// Quick / CI preset: 5 sequential phases of 4 classes each with capped per-class counts.
    pub fn quick(seed: u64) -> Self {
        Self {
            seed,
            n_phases: 5,
            classes_per_phase: 4,
            max_train_per_class: Some(12),
            max_test_per_class: Some(6),
        }
    }

    /// Stable FNV-1a fingerprint of the stream config.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for word in [
            0x51D_5917u64,
            self.seed,
            self.n_phases as u64,
            self.classes_per_phase as u64,
            self.max_train_per_class.unwrap_or(0) as u64,
            self.max_test_per_class.unwrap_or(0) as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
}

/// Learner-facing Split-SHD example: passthrough spike frames + class label only.
///
/// Structurally carries **no task or phase ID field**.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitShdExample {
    /// Row-major dense spike frames `[t * n_in + c]` in `[0, 1]`.
    pub frames: Vec<f32>,
    /// Number of time bins `T`.
    pub t: usize,
    /// Number of cochlear input channels `N_IN`.
    pub n_in: usize,
    /// Ground-truth spoken-digit class label in `0..n_classes`.
    pub label: u32,
}

impl SplitShdExample {
    /// Construct from a raw [`ShdSample`].
    pub fn from_shd(sample: &ShdSample) -> Self {
        Self {
            frames: sample.frames.clone(),
            t: sample.t,
            n_in: sample.n_in,
            label: sample.label,
        }
    }

    /// Borrow frame row at time bin `t` (length `n_in`).
    #[inline]
    pub fn frame(&self, t: usize) -> &[f32] {
        let start = t * self.n_in;
        &self.frames[start..start + self.n_in]
    }

    /// Time-averaged firing rate per input channel (length `n_in`, in `[0, 1]`).
    ///
    /// Used by non-spiking continual baselines (EWC, SI, ER, DER++).
    pub fn flat_features(&self) -> Vec<f32> {
        if self.t == 0 || self.n_in == 0 {
            return vec![0.0; self.n_in];
        }
        let mut out = vec![0.0f32; self.n_in];
        for tt in 0..self.t {
            let row = self.frame(tt);
            for (dst, &v) in out.iter_mut().zip(row.iter()) {
                *dst += v;
            }
        }
        let inv_t = 1.0 / self.t as f32;
        for v in &mut out {
            *v = (*v * inv_t).clamp(0.0, 1.0);
        }
        out
    }

    /// Convert frames into [`Sample`] sequence for encoder-based harnesses.
    pub fn to_samples(&self) -> Vec<Sample> {
        (0..self.t)
            .map(|tt| Sample::with_label(self.frame(tt).to_vec(), self.label))
            .collect()
    }
}

/// Split-SHD class-incremental stream wrapping [`ShdSplit`].
///
/// Presents `n_phases` sequential phases (default 5 phases × 4 classes = 20 classes).
/// Within each phase, training examples from that phase's classes are deterministically
/// shuffled using [`binn_core::Rng`] seeded from `config.seed`.
#[derive(Clone, Debug)]
pub struct SplitShdStream {
    config: SplitShdConfig,
    n_in: usize,
    t: usize,
    n_classes: usize,
    fixture: bool,
    /// Per-phase shuffled training queues (harness-private).
    train_phases: Vec<Vec<SplitShdExample>>,
    /// Per-class held-out test probes (harness-private).
    test_by_class: Vec<Vec<SplitShdExample>>,
    /// Current phase index in `0..config.n_phases` (`== n_phases` when exhausted).
    phase: usize,
    /// Index of next training example within the current phase.
    cursor: usize,
}

impl SplitShdStream {
    /// Wrap an already-loaded [`ShdSplit`] into sequential class-incremental phases.
    pub fn from_split(split: &ShdSplit, config: SplitShdConfig) -> Self {
        assert!(config.n_phases > 0, "SplitShdConfig requires n_phases > 0");
        assert!(
            config.classes_per_phase > 0,
            "SplitShdConfig requires classes_per_phase > 0"
        );
        let n_classes = split.n_classes.max(SHD_N_CLASSES);
        let total_phase_classes = config.n_phases * config.classes_per_phase;
        assert!(
            total_phase_classes <= n_classes,
            "n_phases ({}) * classes_per_phase ({}) exceeds split.n_classes ({})",
            config.n_phases,
            config.classes_per_phase,
            n_classes
        );

        let mut train_by_class: Vec<Vec<SplitShdExample>> = vec![Vec::new(); n_classes];
        for s in &split.train {
            let c = s.label as usize;
            if c < n_classes {
                if let Some(cap) = config.max_train_per_class {
                    if train_by_class[c].len() >= cap {
                        continue;
                    }
                }
                train_by_class[c].push(SplitShdExample::from_shd(s));
            }
        }

        let mut test_by_class: Vec<Vec<SplitShdExample>> = vec![Vec::new(); n_classes];
        for s in &split.test {
            let c = s.label as usize;
            if c < n_classes {
                if let Some(cap) = config.max_test_per_class {
                    if test_by_class[c].len() >= cap {
                        continue;
                    }
                }
                test_by_class[c].push(SplitShdExample::from_shd(s));
            }
        }

        let mut train_phases = Vec::with_capacity(config.n_phases);
        for p in 0..config.n_phases {
            let start_c = p * config.classes_per_phase;
            let end_c = start_c + config.classes_per_phase;
            let mut phase_examples = Vec::new();
            for bucket in train_by_class.iter().take(end_c).skip(start_c) {
                phase_examples.extend(bucket.iter().cloned());
            }
            // Deterministic Fisher-Yates shuffle seeded per phase (GC3).
            let mut rng =
                Rng::new(config.seed ^ 0x51D_5917 ^ (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for i in (1..phase_examples.len()).rev() {
                let j = rng.gen_index(i + 1);
                phase_examples.swap(i, j);
            }
            train_phases.push(phase_examples);
        }

        Self {
            config,
            n_in: split.n_in,
            t: split.t,
            n_classes: total_phase_classes,
            fixture: split.fixture,
            train_phases,
            test_by_class,
            phase: 0,
            cursor: 0,
        }
    }

    /// Load Split-SHD from a cached `BINNSHD1` directory (`train.bin` + `test.bin`).
    pub fn from_dir(dir: &std::path::Path, config: SplitShdConfig) -> Result<Self, String> {
        let split = load_shd_split(dir)?;
        Ok(Self::from_split(&split, config))
    }

    /// Load Split-SHD from the repo CI fixture.
    pub fn from_fixture(config: SplitShdConfig) -> Result<Self, String> {
        let split = load_fixture()?;
        Ok(Self::from_split(&split, config))
    }

    /// Borrow config.
    #[inline]
    pub fn config(&self) -> &SplitShdConfig {
        &self.config
    }

    /// Number of time bins per example.
    #[inline]
    pub fn t(&self) -> usize {
        self.t
    }

    /// True if backed by the CI/smoke fixture rather than the full SHD cache.
    #[inline]
    pub fn is_fixture(&self) -> bool {
        self.fixture
    }

    /// Total training examples across all phases.
    pub fn total_train_examples(&self) -> usize {
        self.train_phases.iter().map(Vec::len).sum()
    }

    /// Total held-out probe examples across all classes.
    pub fn total_test_examples(&self) -> usize {
        self.test_by_class.iter().map(Vec::len).sum()
    }
}

impl ContinualStream for SplitShdStream {
    type Example = SplitShdExample;

    #[inline]
    fn n_classes(&self) -> usize {
        self.n_classes
    }

    #[inline]
    fn n_features(&self) -> usize {
        self.n_in
    }

    #[inline]
    fn n_phases(&self) -> usize {
        self.config.n_phases
    }

    #[inline]
    fn phase(&self) -> usize {
        self.phase
    }

    fn phase_classes(&self, phase: usize) -> Vec<u32> {
        if phase >= self.config.n_phases {
            return Vec::new();
        }
        let start = phase * self.config.classes_per_phase;
        let end = start + self.config.classes_per_phase;
        (start..end).map(|c| c as u32).collect()
    }

    #[inline]
    fn seen_classes(&self) -> usize {
        ((self.phase + 1) * self.config.classes_per_phase).min(self.n_classes)
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.phase >= self.config.n_phases
    }

    fn advance_phase(&mut self) -> bool {
        if self.phase + 1 >= self.config.n_phases {
            self.phase = self.config.n_phases;
            self.cursor = 0;
            return false;
        }
        self.phase += 1;
        self.cursor = 0;
        true
    }

    #[inline]
    fn remaining_in_phase(&self) -> usize {
        if self.exhausted() {
            0
        } else {
            self.train_phases[self.phase]
                .len()
                .saturating_sub(self.cursor)
        }
    }

    fn next_train(&mut self) -> Option<Self::Example> {
        if self.exhausted() {
            return None;
        }
        let phase_vec = &self.train_phases[self.phase];
        if self.cursor >= phase_vec.len() {
            return None;
        }
        let ex = phase_vec[self.cursor].clone();
        self.cursor += 1;
        Some(ex)
    }

    fn probe_class(&self, class: u32) -> Vec<Self::Example> {
        let idx = class as usize;
        if idx >= self.test_by_class.len() {
            return Vec::new();
        }
        self.test_by_class[idx].clone()
    }

    #[inline]
    fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd::synthesize_fixture;

    fn balanced_fixture(seed: u64) -> ShdSplit {
        // Synthesize enough examples that every one of the 20 classes is populated.
        let mut split = synthesize_fixture(32, 12, 20, 200, 100, seed);
        // Ensure deterministic class coverage 0..20 in both train and test.
        for (i, s) in split.train.iter_mut().enumerate() {
            s.label = (i % 20) as u32;
        }
        for (i, s) in split.test.iter_mut().enumerate() {
            s.label = (i % 20) as u32;
        }
        split
    }

    #[test]
    fn split_shd_exposes_only_frames_and_label_in_five_four_class_phases() {
        let split = balanced_fixture(42);
        let mut stream = SplitShdStream::from_split(&split, SplitShdConfig::scientific(7));
        assert_eq!(stream.n_phases(), 5);
        assert_eq!(stream.n_classes(), 20);
        assert_eq!(stream.n_features(), 32);

        let mut phase_count = 0usize;
        while !stream.exhausted() {
            let p = stream.phase();
            let allowed = stream.phase_classes(p);
            assert_eq!(allowed.len(), 4);
            let batch = stream.drain_phase_train();
            assert!(!batch.is_empty());
            for ex in &batch {
                // Learner-facing struct has only frames, t, n_in, label (no task_id).
                assert_eq!(ex.frames.len(), ex.t * ex.n_in);
                assert!(
                    allowed.contains(&ex.label),
                    "phase {p} yielded label {} outside {:?}",
                    ex.label,
                    allowed
                );
            }
            phase_count += 1;
            if !stream.advance_phase() {
                break;
            }
        }
        assert_eq!(phase_count, 5);
        assert!(stream.exhausted());
    }

    #[test]
    fn split_shd_is_deterministic_across_identical_seeds() {
        let split = balanced_fixture(99);
        let mut a = SplitShdStream::from_split(&split, SplitShdConfig::scientific(12345));
        let mut b = SplitShdStream::from_split(&split, SplitShdConfig::scientific(12345));
        assert_eq!(a.config_fingerprint(), b.config_fingerprint());
        while !a.exhausted() {
            assert_eq!(a.drain_phase_train(), b.drain_phase_train());
            let adv_a = a.advance_phase();
            let adv_b = b.advance_phase();
            assert_eq!(adv_a, adv_b);
            if !adv_a {
                break;
            }
        }
        for c in 0..20u32 {
            assert_eq!(a.probe_class(c), b.probe_class(c));
        }
    }

    #[test]
    fn split_shd_loads_repo_ci_fixture_without_panicking() {
        let mut stream = SplitShdStream::from_fixture(SplitShdConfig::quick(11)).unwrap();
        assert!(stream.is_fixture());
        assert_eq!(stream.n_phases(), 5);
        assert_eq!(stream.n_classes(), 20);
        let mut total_seen = 0usize;
        while !stream.exhausted() {
            total_seen += stream.drain_phase_train().len();
            if !stream.advance_phase() {
                break;
            }
        }
        assert!(total_seen > 0);
    }

    #[test]
    fn flat_features_are_bounded_rate_vectors() {
        let split = balanced_fixture(5);
        let mut stream = SplitShdStream::from_split(&split, SplitShdConfig::quick(5));
        let ex = stream.next_train().expect("example");
        let flat = ex.flat_features();
        assert_eq!(flat.len(), ex.n_in);
        assert!(flat.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}
