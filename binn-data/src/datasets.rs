//! Dataset loaders (U12).
//!
//! Live synthetic temporal / coincidence / class-incremental streams used by the
//! C1 harness and tests. Prefer natively-temporal / spike-friendly tasks;
//! statically-encoded image benchmarks (e.g. MNIST) are intentionally **not**
//! first-class here.

use crate::encoder::Sample;
use crate::synth::{SynthConfig, SyntheticStream};

/// Temporal multi-class classification stream (synthetic).
#[derive(Clone, Debug)]
pub struct TemporalClassification {
    stream: SyntheticStream,
}

impl TemporalClassification {
    /// Open from an explicit synth config.
    #[inline]
    pub fn new(config: SynthConfig) -> Self {
        Self {
            stream: SyntheticStream::new(config),
        }
    }

    /// Default toy temporal task (seeded).
    #[inline]
    pub fn toy(seed: u64) -> Self {
        Self::new(SynthConfig::toy(seed))
    }

    /// Tunable compositional depth (C3 credit-depth knob; usable now for tests).
    pub fn with_depth(seed: u64, depth: usize) -> Self {
        let mut cfg = SynthConfig::toy(seed);
        cfg.depth = depth.max(1);
        Self::new(cfg)
    }

    /// Borrow the underlying stream.
    #[inline]
    pub fn stream(&self) -> &SyntheticStream {
        &self.stream
    }

    /// Mutable access for drawing.
    #[inline]
    pub fn stream_mut(&mut self) -> &mut SyntheticStream {
        &mut self.stream
    }

    /// Next temporal sequence.
    #[inline]
    pub fn next_sequence(&mut self) -> Vec<Sample> {
        self.stream.next_sequence()
    }

    /// Next iid sample.
    #[inline]
    pub fn next_sample(&mut self) -> Sample {
        self.stream.next_sample()
    }

    /// Config fingerprint for harness logs.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.stream.config_fingerprint()
    }
}

/// Coincidence / temporal-pairing task used by crux-style unit tests.
///
/// Positive class: two marked channels fire within a short lag.
/// Negative class: the same channels fire far apart (or only one fires).
#[derive(Clone, Debug)]
pub struct CoincidenceTask {
    stream: SyntheticStream,
    /// Max lag (in sequence index units) counted as coincident.
    pub max_lag: usize,
}

impl CoincidenceTask {
    /// Seeded coincidence task with `sequence_len` frames and binary labels.
    pub fn new(seed: u64, sequence_len: usize, max_lag: usize) -> Self {
        let max_lag = max_lag.max(1);
        let cfg = SynthConfig {
            seed,
            n_features: 2,
            n_classes: 2,
            // Guarantee a non-coincident placement always fits (len >= max_lag + 2)
            // so both classes are constructible without wrap-around.
            sequence_len: sequence_len.max(max_lag + 2),
            difficulty: 0.05,
            depth: 1,
        };
        Self {
            stream: SyntheticStream::new(cfg),
            max_lag,
        }
    }

    /// Draw one sequence and its coincidence label.
    ///
    /// Label `1` iff the peak frames of feature 0 and feature 1 differ by at
    /// most `max_lag`.
    pub fn next_trial(&mut self) -> (Vec<Sample>, u32) {
        let draw_id = self.stream.index();
        let mut seq = self.stream.next_sequence();
        let len = seq.len();
        // `stream.index()` advances by `sequence_len` per trial (one sample per
        // frame). Parity of the sample index is therefore always even when
        // `sequence_len` is even — use the trial ordinal for strict 50/50.
        let trial_id = draw_id / len.max(1) as u64;
        // Deterministic pseudo-random spread from draw_id (splitmix64), so
        // placement varies across trials without an external RNG.
        let mut h = draw_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        // Strict alternation ⇒ exactly 50/50 labels over any even-length run,
        // so the constant-predictor chance rate is 0.5. Positions use *linear*
        // (non-wrapping) distance, so the constructed lag always matches the
        // label rule (the previous `% len` wrap could flip a positive to 0).
        let positive = (trial_id & 1) == 0;
        let (t0, t1) = if positive {
            let lag = (h % (self.max_lag as u64 + 1)) as usize; // 0..=max_lag
            let hi = len - 1 - lag; // keep t1 < len (no wrap)
            let a = (h >> 8) as usize % (hi + 1);
            (a, a + lag)
        } else {
            // len >= max_lag + 2 guarantees this range is non-empty.
            let span = (len - 1) - (self.max_lag + 1);
            let lag = self.max_lag + 1 + (h % (span as u64 + 1)) as usize; // > max_lag
            let hi = len - 1 - lag;
            let a = (h >> 8) as usize % (hi + 1);
            (a, a + lag)
        };
        let lag = t1 - t0; // linear distance, no wrap
        let label = u32::from(lag <= self.max_lag);
        debug_assert_eq!(
            label,
            u32::from(positive),
            "construction must agree with the coincidence label rule"
        );

        for (t, s) in seq.iter_mut().enumerate() {
            s.values = vec![0.0, 0.0];
            if t == t0 {
                s.values[0] = 0.95;
            }
            if t == t1 {
                s.values[1] = 0.95;
            }
            s.label = Some(label);
        }
        (seq, label)
    }

    /// Config fingerprint.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.stream.config_fingerprint() ^ (self.max_lag as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// Parameterized multi-feature delayed temporal coincidence task.
///
/// Designed for the 16-rung transfer-gap decomposition (clause T-4 headroom
/// in `[0.70, 0.90]`) without altering [`CoincidenceTask`].
///
/// Signal channels are features `0` and `1`:
/// - Positive class (`label = 1`): peak frames `t0` and `t1` satisfy `|t1 - t0| <= max_lag`.
/// - Negative class (`label = 0`): peak frames satisfy `|t1 - t0| > max_lag`.
///
/// Distractor channels `2..n_features` receive `n_distractors` equal-amplitude
/// pulses (`0.95`) placed deterministically via splitmix64, preventing trivial
/// rate or channel-agnostic shortcuts while keeping the signal-channel lag rule
/// exact and labels strictly 50/50 balanced.
#[derive(Clone, Debug)]
pub struct DelayedCoincidenceTask {
    seed: u64,
    n_features: usize,
    sequence_len: usize,
    max_lag: usize,
    n_distractors: usize,
    trial_index: u64,
}

impl DelayedCoincidenceTask {
    /// Construct a seeded multi-feature delayed coincidence task.
    ///
    /// Enforces `n_features >= 2`, `max_lag >= 1`, and `sequence_len >= max_lag + 2`
    /// so both positive and negative linear lags are always constructible.
    pub fn new(
        seed: u64,
        n_features: usize,
        sequence_len: usize,
        max_lag: usize,
        n_distractors: usize,
    ) -> Self {
        let n_features = n_features.max(2);
        let max_lag = max_lag.max(1);
        let sequence_len = sequence_len.max(max_lag + 2);
        Self {
            seed,
            n_features,
            sequence_len,
            max_lag,
            n_distractors,
            trial_index: 0,
        }
    }

    /// Number of input feature channels.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Sequence length in frames.
    #[inline]
    pub fn sequence_len(&self) -> usize {
        self.sequence_len
    }

    /// Maximum lag (in frames) counted as coincident.
    #[inline]
    pub fn max_lag(&self) -> usize {
        self.max_lag
    }

    /// Number of distractor pulses injected per trial on channels `2..n_features`.
    #[inline]
    pub fn n_distractors(&self) -> usize {
        self.n_distractors
    }

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Draw one sequence and its binary coincidence label.
    pub fn next_trial(&mut self) -> (Vec<Sample>, u32) {
        let trial_id = self.trial_index;
        self.trial_index = self.trial_index.wrapping_add(1);

        let len = self.sequence_len;
        let h = Self::splitmix64(
            self.seed ^ trial_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03,
        );

        // Strict alternation => exact 50/50 balance over any even-length run.
        let positive = (trial_id & 1) == 0;
        let (t0, t1) = if positive {
            let lag = (h % (self.max_lag as u64 + 1)) as usize; // 0..=max_lag
            let hi = len - 1 - lag;
            let a = ((h >> 16) as usize) % (hi + 1);
            if ((h >> 32) & 1) == 0 {
                (a, a + lag)
            } else {
                (a + lag, a)
            }
        } else {
            let span = (len - 1) - (self.max_lag + 1);
            let lag = self.max_lag + 1 + (h % (span as u64 + 1)) as usize; // > max_lag
            let hi = len - 1 - lag;
            let a = ((h >> 16) as usize) % (hi + 1);
            if ((h >> 32) & 1) == 0 {
                (a, a + lag)
            } else {
                (a + lag, a)
            }
        };

        let lag = t0.abs_diff(t1);
        let label = u32::from(lag <= self.max_lag);
        debug_assert_eq!(
            label,
            u32::from(positive),
            "DelayedCoincidenceTask construction must agree with lag rule"
        );

        let mut seq: Vec<Sample> = (0..len)
            .map(|_| Sample::with_label(vec![0.0; self.n_features], label))
            .collect();
        seq[t0].values[0] = 0.95;
        seq[t1].values[1] = 0.95;

        let distractor_channels = self.n_features.saturating_sub(2);
        if distractor_channels > 0 && self.n_distractors > 0 {
            for d in 0..self.n_distractors {
                let dh = Self::splitmix64(h ^ ((d as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB)));
                let ch = 2 + (dh as usize % distractor_channels);
                let frame = ((dh >> 24) as usize) % len;
                seq[frame].values[ch] = 0.95;
            }
        }

        (seq, label)
    }

    /// Deterministic config fingerprint for harness logs (GC3).
    pub fn config_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for word in [
            0x4445_4C41_5945_4431u64, // "DELAYED1"
            self.seed,
            self.n_features as u64,
            self.sequence_len as u64,
            self.max_lag as u64,
            self.n_distractors as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
}

/// Placeholder handle retained for scaffold naming.
pub type Datasets = TemporalClassification;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_classification_is_seeded() {
        let mut a = TemporalClassification::toy(11);
        let mut b = TemporalClassification::toy(11);
        assert_eq!(a.next_sample(), b.next_sample());
        assert_eq!(a.config_fingerprint(), b.config_fingerprint());
    }

    #[test]
    fn with_depth_changes_fingerprint_and_labels() {
        let d1 = TemporalClassification::with_depth(5, 1);
        let d3 = TemporalClassification::with_depth(5, 3);
        assert_ne!(d1.config_fingerprint(), d3.config_fingerprint());
        assert_eq!(d1.stream().config().depth, 1);
        assert_eq!(d3.stream().config().depth, 3);
    }

    #[test]
    fn coincidence_task_labels_match_lag_rule() {
        let mut task = CoincidenceTask::new(99, 16, 2);
        for _ in 0..20 {
            let (seq, label) = task.next_trial();
            assert_eq!(seq.len(), 16);
            let mut t0 = None;
            let mut t1 = None;
            for (t, s) in seq.iter().enumerate() {
                if s.values[0] > 0.5 {
                    t0 = Some(t);
                }
                if s.values[1] > 0.5 {
                    t1 = Some(t);
                }
            }
            let lag = t0.unwrap().abs_diff(t1.unwrap());
            let expected = u32::from(lag <= 2);
            assert_eq!(label, expected);
        }
    }

    #[test]
    fn coincidence_task_is_label_balanced() {
        // Chance-rate sanity: a constant predictor must score 0.5, so labels
        // must be balanced. Strict alternation gives exactly 50/50.
        for (seed, len, max_lag) in [(7u64, 8usize, 1usize), (13, 12, 2), (21, 6, 1)] {
            let mut task = CoincidenceTask::new(seed, len, max_lag);
            let n = 400usize;
            let ones: usize = (0..n).map(|_| task.next_trial().1 as usize).sum();
            assert_eq!(ones, n / 2, "labels must be 50/50 (chance predictor = 0.5)");
        }
    }

    #[test]
    fn delayed_coincidence_task_is_deterministic_same_seed() {
        let mut a = DelayedCoincidenceTask::new(42, 8, 16, 2, 6);
        let mut b = DelayedCoincidenceTask::new(42, 8, 16, 2, 6);
        assert_eq!(a.config_fingerprint(), b.config_fingerprint());
        for _ in 0..32 {
            assert_eq!(a.next_trial(), b.next_trial());
        }
        let c = DelayedCoincidenceTask::new(43, 8, 16, 2, 6);
        assert_ne!(a.config_fingerprint(), c.config_fingerprint());
    }

    #[test]
    fn delayed_coincidence_task_is_label_balanced_and_matches_lag_rule() {
        for (seed, n_feat, len, max_lag, n_dist) in [
            (7u64, 4usize, 12usize, 2usize, 4usize),
            (13, 8, 16, 2, 8),
            (21, 16, 24, 3, 12),
        ] {
            let mut task = DelayedCoincidenceTask::new(seed, n_feat, len, max_lag, n_dist);
            let n = 200usize;
            let mut ones = 0usize;
            let mut saw_distractor = false;
            for _ in 0..n {
                let (seq, label) = task.next_trial();
                assert_eq!(seq.len(), len);
                let mut t0 = None;
                let mut t1 = None;
                for (t, s) in seq.iter().enumerate() {
                    assert_eq!(s.values.len(), n_feat);
                    assert_eq!(s.label, Some(label));
                    if s.values[0] > 0.5 {
                        assert!(t0.is_none(), "feature 0 must fire once per trial");
                        t0 = Some(t);
                    }
                    if s.values[1] > 0.5 {
                        assert!(t1.is_none(), "feature 1 must fire once per trial");
                        t1 = Some(t);
                    }
                    if s.values[2..].iter().any(|&v| v > 0.5) {
                        saw_distractor = true;
                    }
                }
                let lag = t0.unwrap().abs_diff(t1.unwrap());
                assert_eq!(label, u32::from(lag <= max_lag));
                ones += label as usize;
            }
            assert_eq!(ones, n / 2, "DelayedCoincidenceTask must be strictly 50/50");
            assert!(saw_distractor, "distractor channels must carry pulses");
        }
    }
}
