//! Continuous-time `SpikeEvent` temporal benchmark suite and rasterizer adapter.
//!
//! Provides native millisecond-timestamped (`1 Tick = 1 ms`) event streams for:
//! - **Delayed Match-to-Sample (DMS)** with configurable delay up to 700 ms
//!   (following arXiv:2603.08949).
//! - **Cue Accumulation** with configurable delay up to 1000 ms
//!   (following arXiv:2603.08949).
//! - **Delayed-XOR** with configurable inter-cue delay and exact per-channel
//!   spike-count parity across classes.
//!
//! All three benchmarks encode binary symbols via **balanced temporal doublets**
//! on paired stimulus channels (symbol `0` fires `ch_a` then `ch_b`; symbol `1`
//! fires `ch_b` then `ch_a`) combined with paired/matched distractor activity.
//! Consequently:
//! - Per-channel total spike counts are strictly identical across classes
//!   (**NoTD** collapses to exact chance).
//! - Isolated time windows contain zero marginal mutual information with the
//!   trial label (**SDBP** collapses to chance).
//! - Bin-level timestamp permutation destroys doublet ordering and cross-delay
//!   pairing (**STBP** collapses to chance).
//!
//! All randomness uses [`binn_core::Rng`] (ChaCha12) for GC2/GC3 compliance.

use binn_core::{Rng, Tick};

use crate::encoder::{CellId, SpikeEvent};

/// Maximum supported DMS delay in milliseconds (preregistered protocol v149).
pub const MAX_DMS_DELAY_MS: u32 = 700;
/// Maximum supported Cue Accumulation delay in milliseconds (preregistered protocol v149).
pub const MAX_CUE_DELAY_MS: u32 = 1000;
/// Maximum supported Delayed-XOR inter-cue delay in milliseconds.
pub const MAX_XOR_DELAY_MS: u32 = 1000;

/// Default number of input channels across the continuous-time temporal suite.
pub const DEFAULT_TEMPORAL_STREAM_CHANNELS: usize = 16;
/// Default rasterization bin width in milliseconds.
pub const DEFAULT_RASTER_DT_MS: u32 = 20;

/// Which benchmark in the continuous-time temporal suite to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemporalSuiteKind {
    /// Delayed Match-to-Sample (up to 700 ms delay).
    Dms,
    /// Multi-cue Evidence Accumulation + delay + reference recall (up to 1000 ms delay).
    CueAccumulation,
    /// Delayed-XOR with exact per-channel spike-count parity across classes.
    DelayedXor,
}

impl TemporalSuiteKind {
    /// Parse CLI name (`dms`, `cue`, `xor`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "dms" | "delayed-match-to-sample" => Some(Self::Dms),
            "cue" | "cue-accumulation" | "cue_accumulation" => Some(Self::CueAccumulation),
            "xor" | "delayed-xor" | "delayed_xor" => Some(Self::DelayedXor),
            _ => None,
        }
    }

    /// Canonical short name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dms => "dms",
            Self::CueAccumulation => "cue",
            Self::DelayedXor => "xor",
        }
    }

    /// Default delay (ms) for this benchmark.
    pub const fn default_delay_ms(self) -> u32 {
        match self {
            Self::Dms => MAX_DMS_DELAY_MS,
            Self::CueAccumulation => MAX_CUE_DELAY_MS,
            Self::DelayedXor => 400,
        }
    }
}

/// One native continuous-time spike trial with millisecond timestamps (`1 Tick = 1 ms`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalSpikeTrial {
    /// Canonically sorted by `(t, cell)` native spike events.
    pub events: Vec<SpikeEvent>,
    /// Ground-truth binary class label (`0` or `1`).
    pub label: u32,
    /// Total trial duration in milliseconds (`events` satisfy `t < duration_ms`).
    pub duration_ms: u64,
    /// Number of input channels (`events` satisfy `cell < n_channels`).
    pub n_channels: usize,
    /// Deterministic FNV-1a 64-bit fingerprint of `(label, duration_ms, n_channels, events)`.
    pub fingerprint: u64,
}

impl TemporalSpikeTrial {
    /// Build a trial, canonically sorting events by `(t, cell)` and computing its fingerprint.
    pub fn new(
        mut events: Vec<SpikeEvent>,
        label: u32,
        duration_ms: u64,
        n_channels: usize,
    ) -> Self {
        assert!(duration_ms > 0, "trial duration_ms must be > 0");
        assert!(n_channels > 0, "trial n_channels must be > 0");
        for ev in &mut events {
            assert!(
                (ev.cell as usize) < n_channels,
                "spike cell {} out of range (n_channels={n_channels})",
                ev.cell
            );
            if ev.t >= duration_ms {
                ev.t = duration_ms - 1;
            }
        }
        canonical_sort_events(&mut events);
        let fingerprint = fingerprint_trial(label, duration_ms, n_channels, &events);
        Self {
            events,
            label,
            duration_ms,
            n_channels,
            fingerprint,
        }
    }

    /// Per-channel total spike counts over the entire trial.
    pub fn channel_spike_counts(&self) -> Vec<u64> {
        let mut counts = vec![0u64; self.n_channels];
        for ev in &self.events {
            counts[ev.cell as usize] += 1;
        }
        counts
    }
}

/// Deterministic train/test split of native `SpikeEvent` trials.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalStreamSplit {
    pub suite: TemporalSuiteKind,
    pub delay_ms: u32,
    pub n_channels: usize,
    pub n_classes: usize,
    pub duration_ms: u64,
    pub seed: u64,
    pub train: Vec<TemporalSpikeTrial>,
    pub test: Vec<TemporalSpikeTrial>,
    pub fingerprint: u64,
}

impl TemporalStreamSplit {
    /// Compute deterministic FNV-1a fingerprint over metadata and all trials.
    pub fn compute_fingerprint(
        suite: TemporalSuiteKind,
        delay_ms: u32,
        n_channels: usize,
        duration_ms: u64,
        seed: u64,
        train: &[TemporalSpikeTrial],
        test: &[TemporalSpikeTrial],
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut h, suite as u64);
        mix(&mut h, delay_ms as u64);
        mix(&mut h, n_channels as u64);
        mix(&mut h, duration_ms);
        mix(&mut h, seed);
        mix(&mut h, train.len() as u64);
        mix(&mut h, test.len() as u64);
        for tr in train.iter().chain(test.iter()) {
            mix(&mut h, tr.fingerprint);
        }
        h
    }
}

/// Trait implemented by every continuous-time `SpikeEvent` benchmark generator.
pub trait TemporalBenchmarkStream {
    /// Benchmark kind.
    fn kind(&self) -> TemporalSuiteKind;
    /// Short identifier string.
    fn name(&self) -> &'static str {
        self.kind().as_str()
    }
    /// Number of input channels.
    fn n_channels(&self) -> usize;
    /// Number of target classes (2 for DMS, Cue Accumulation, Delayed-XOR).
    fn n_classes(&self) -> usize {
        2
    }
    /// Configured delay period in milliseconds.
    fn delay_ms(&self) -> u32;
    /// Total trial duration in milliseconds.
    fn duration_ms(&self) -> u64;
    /// Generate balanced, deterministic train/test splits of native `SpikeEvent` trials.
    ///
    /// Both `n_train` and `n_test` must be positive multiples of 4 so every quartet
    /// covers all four balanced symbol combinations with matched nuisance spikes.
    fn generate_split(&self, n_train: usize, n_test: usize, seed: u64) -> TemporalStreamSplit;
}

/// Delayed Match-to-Sample continuous-time spike stream (configurable delay up to 700 ms).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmsStream {
    pub delay_ms: u32,
    pub n_channels: usize,
    /// Half-width separation between Phase 1 and Phase 2 of each stimulus doublet (ms).
    pub doublet_sep_ms: u64,
    /// Number of paired distractor spikes added to background channels per trial.
    pub distractor_spikes: usize,
    /// Maximum timestamp jitter in milliseconds applied identically within each quartet.
    pub jitter_ms: u64,
}

impl DmsStream {
    /// Construct a DMS stream with delay in `1..=700` ms.
    pub fn new(delay_ms: u32) -> Self {
        assert!(
            (1..=MAX_DMS_DELAY_MS).contains(&delay_ms),
            "DMS delay_ms must be in 1..={MAX_DMS_DELAY_MS}, got {delay_ms}"
        );
        Self {
            delay_ms,
            n_channels: DEFAULT_TEMPORAL_STREAM_CHANNELS,
            doublet_sep_ms: 40,
            distractor_spikes: 26,
            jitter_ms: 9,
        }
    }

    /// Override distractor count and jitter for calibration sweeps.
    pub fn with_noise(mut self, distractor_spikes: usize, jitter_ms: u64) -> Self {
        self.distractor_spikes = distractor_spikes;
        self.jitter_ms = jitter_ms;
        self
    }

    /// Sample window start (ms).
    pub const fn sample_start_ms(&self) -> u64 {
        20
    }

    /// Test/probe window start (ms).
    pub fn test_start_ms(&self) -> u64 {
        self.sample_start_ms() + 80 + self.delay_ms as u64
    }
}

impl TemporalBenchmarkStream for DmsStream {
    fn kind(&self) -> TemporalSuiteKind {
        TemporalSuiteKind::Dms
    }

    fn n_channels(&self) -> usize {
        self.n_channels
    }

    fn delay_ms(&self) -> u32 {
        self.delay_ms
    }

    fn duration_ms(&self) -> u64 {
        self.test_start_ms() + 100
    }

    fn generate_split(&self, n_train: usize, n_test: usize, seed: u64) -> TemporalStreamSplit {
        validate_split_sizes(n_train, n_test);
        let train = self.generate_trials(n_train, seed ^ 0xD115_7A11_0000_0001);
        let test = self.generate_trials(n_test, seed ^ 0xD115_7E57_0000_0001);
        let duration_ms = self.duration_ms();
        let fingerprint = TemporalStreamSplit::compute_fingerprint(
            self.kind(),
            self.delay_ms,
            self.n_channels,
            duration_ms,
            seed,
            &train,
            &test,
        );
        TemporalStreamSplit {
            suite: self.kind(),
            delay_ms: self.delay_ms,
            n_channels: self.n_channels,
            n_classes: 2,
            duration_ms,
            seed,
            train,
            test,
            fingerprint,
        }
    }
}

impl DmsStream {
    fn generate_trials(&self, n: usize, seed: u64) -> Vec<TemporalSpikeTrial> {
        let mut rng = Rng::new(seed);
        let duration = self.duration_ms();
        let mut trials = Vec::with_capacity(n);
        let n_quartets = n / 4;
        // Quartet-matched background spikes span all channels (0..n_channels) so
        // signal channels carry realistic nuisance firing while preserving exact
        // per-trial per-channel spike-count parity across every quartet.
        for _ in 0..n_quartets {
            let sample_jitter = sample_jitter_offset(&mut rng, self.jitter_ms);
            let test_jitter = sample_jitter_offset(&mut rng, self.jitter_ms);
            let distractors = sample_distractors(
                &mut rng,
                self.distractor_spikes,
                duration,
                0,
                self.n_channels,
            );
            // Four combinations (s1, s2) in {(0,0), (0,1), (1,0), (1,1)}:
            // label = 1 if s1 == s2 (Match), 0 if s1 != s2 (Non-match).
            // All four members share identical per-channel spike counts and identical
            // distractor realizations.
            for (s1, s2) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
                let label = u32::from(s1 == s2);
                let mut events = distractors.clone();
                let t_sample = self.sample_start_ms() + sample_jitter;
                let t_test = self.test_start_ms() + test_jitter;
                push_doublet(
                    &mut events,
                    t_sample,
                    self.doublet_sep_ms,
                    &[0, 1, 2, 3],
                    &[4, 5, 6, 7],
                    s1,
                );
                push_doublet(
                    &mut events,
                    t_test,
                    self.doublet_sep_ms,
                    &[0, 1, 2, 3],
                    &[4, 5, 6, 7],
                    s2,
                );
                trials.push(TemporalSpikeTrial::new(
                    events,
                    label,
                    duration,
                    self.n_channels,
                ));
            }
        }
        trials
    }
}

/// Cue Accumulation continuous-time spike stream (configurable delay up to 1000 ms).
///
/// Presents `n_cues` balanced temporal-doublet evidence cues (each `+1` or `-1`)
/// followed by a `delay_ms` retention period and a post-delay reference polarity
/// doublet `c_ref ∈ {-1, +1}`. The target label is `1` iff the accumulated evidence
/// sign matches `c_ref`. This guarantees:
/// - Exact per-channel spike-count parity across classes (NoTD = 0.50).
/// - Zero mutual information between any isolated window and the label (SDBP = 0.50).
/// - Temporal-order dependence destroyed by bin permutation (STBP = 0.50).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CueAccumulationStream {
    pub delay_ms: u32,
    pub n_channels: usize,
    /// Odd number of evidence cues to accumulate before the delay.
    pub n_cues: usize,
    /// Spacing between successive cues (ms).
    pub cue_stride_ms: u64,
    /// Intra-doublet phase separation (ms).
    pub doublet_sep_ms: u64,
    /// Number of paired distractor spikes per trial.
    pub distractor_spikes: usize,
    /// Maximum timestamp jitter in ms.
    pub jitter_ms: u64,
}

impl CueAccumulationStream {
    /// Construct a Cue Accumulation stream with delay in `1..=1000` ms.
    pub fn new(delay_ms: u32) -> Self {
        assert!(
            (1..=MAX_CUE_DELAY_MS).contains(&delay_ms),
            "Cue Accumulation delay_ms must be in 1..={MAX_CUE_DELAY_MS}, got {delay_ms}"
        );
        Self {
            delay_ms,
            n_channels: DEFAULT_TEMPORAL_STREAM_CHANNELS,
            n_cues: 3,
            cue_stride_ms: 100,
            doublet_sep_ms: 40,
            distractor_spikes: 14,
            jitter_ms: 7,
        }
    }

    /// Override distractor count and jitter for calibration sweeps.
    pub fn with_noise(mut self, distractor_spikes: usize, jitter_ms: u64) -> Self {
        self.distractor_spikes = distractor_spikes;
        self.jitter_ms = jitter_ms;
        self
    }

    /// Start of the post-delay reference cue (ms).
    pub fn ref_start_ms(&self) -> u64 {
        20 + (self.n_cues as u64) * self.cue_stride_ms + self.delay_ms as u64
    }
}

impl TemporalBenchmarkStream for CueAccumulationStream {
    fn kind(&self) -> TemporalSuiteKind {
        TemporalSuiteKind::CueAccumulation
    }

    fn n_channels(&self) -> usize {
        self.n_channels
    }

    fn delay_ms(&self) -> u32 {
        self.delay_ms
    }

    fn duration_ms(&self) -> u64 {
        self.ref_start_ms() + 80
    }

    fn generate_split(&self, n_train: usize, n_test: usize, seed: u64) -> TemporalStreamSplit {
        validate_split_sizes(n_train, n_test);
        let train = self.generate_trials(n_train, seed ^ 0xC0E0_7A11_0000_0001);
        let test = self.generate_trials(n_test, seed ^ 0xC0E0_7E57_0000_0001);
        let duration_ms = self.duration_ms();
        let fingerprint = TemporalStreamSplit::compute_fingerprint(
            self.kind(),
            self.delay_ms,
            self.n_channels,
            duration_ms,
            seed,
            &train,
            &test,
        );
        TemporalStreamSplit {
            suite: self.kind(),
            delay_ms: self.delay_ms,
            n_channels: self.n_channels,
            n_classes: 2,
            duration_ms,
            seed,
            train,
            test,
            fingerprint,
        }
    }
}

impl CueAccumulationStream {
    fn generate_trials(&self, n: usize, seed: u64) -> Vec<TemporalSpikeTrial> {
        let mut rng = Rng::new(seed);
        let duration = self.duration_ms();
        let mut trials = Vec::with_capacity(n);
        let n_quartets = n / 4;

        for _ in 0..n_quartets {
            let cue_jitters: Vec<u64> = (0..self.n_cues)
                .map(|_| sample_jitter_offset(&mut rng, self.jitter_ms))
                .collect();
            let ref_jitter = sample_jitter_offset(&mut rng, self.jitter_ms);
            let distractors = sample_distractors(
                &mut rng,
                self.distractor_spikes,
                duration,
                0,
                self.n_channels,
            );
            // Draw a base pattern of `n_cues` signs with majority (+1); 1/8 of quartets
            // contain a minority distractor cue to calibrate difficulty into the 0.70–0.90
            // ceiling band while preserving exact per-trial per-channel spike-count parity.
            let n_minority = if rng.gen_index(8) == 0 { 1 } else { 0 }.min(self.n_cues / 2);
            let mut base_cues = vec![1u8; self.n_cues];
            let mut flipped = 0usize;
            while flipped < n_minority {
                let idx = rng.gen_index(self.n_cues);
                if base_cues[idx] == 1 {
                    base_cues[idx] = 0;
                    flipped += 1;
                }
            }

            // Four combinations: (majority_sign in {0,1}, ref_sign in {0,1}).
            // label = 1 iff majority_sign == ref_sign.
            for (maj, ref_sign) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
                let label = u32::from(maj == ref_sign);
                let mut events = distractors.clone();
                for (k, &base_sym) in base_cues.iter().enumerate() {
                    let sym = if maj == 1 { base_sym } else { 1 - base_sym };
                    let t_cue = 20 + (k as u64) * self.cue_stride_ms + cue_jitters[k];
                    push_doublet(
                        &mut events,
                        t_cue,
                        self.doublet_sep_ms,
                        &[0, 1, 2, 3],
                        &[4, 5, 6, 7],
                        sym,
                    );
                }
                let t_ref = self.ref_start_ms() + ref_jitter;
                push_doublet(
                    &mut events,
                    t_ref,
                    self.doublet_sep_ms,
                    &[0, 1, 2, 3],
                    &[4, 5, 6, 7],
                    ref_sign,
                );
                trials.push(TemporalSpikeTrial::new(
                    events,
                    label,
                    duration,
                    self.n_channels,
                ));
            }
        }
        trials
    }
}

/// Delayed-XOR continuous-time spike stream with exact per-channel spike-count parity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelayedXorStream {
    pub delay_ms: u32,
    pub n_channels: usize,
    /// Intra-doublet phase separation (ms).
    pub doublet_sep_ms: u64,
    /// Number of paired distractor spikes per trial.
    pub distractor_spikes: usize,
    /// Maximum timestamp jitter in ms.
    pub jitter_ms: u64,
}

impl DelayedXorStream {
    /// Construct a Delayed-XOR stream with inter-cue delay in `1..=1000` ms.
    pub fn new(delay_ms: u32) -> Self {
        assert!(
            (1..=MAX_XOR_DELAY_MS).contains(&delay_ms),
            "Delayed-XOR delay_ms must be in 1..={MAX_XOR_DELAY_MS}, got {delay_ms}"
        );
        Self {
            delay_ms,
            n_channels: DEFAULT_TEMPORAL_STREAM_CHANNELS,
            doublet_sep_ms: 40,
            distractor_spikes: 24,
            jitter_ms: 9,
        }
    }

    /// Override distractor count and jitter for calibration sweeps.
    pub fn with_noise(mut self, distractor_spikes: usize, jitter_ms: u64) -> Self {
        self.distractor_spikes = distractor_spikes;
        self.jitter_ms = jitter_ms;
        self
    }

    pub const fn cue1_start_ms(&self) -> u64 {
        20
    }

    pub fn cue2_start_ms(&self) -> u64 {
        self.cue1_start_ms() + 80 + self.delay_ms as u64
    }
}

impl TemporalBenchmarkStream for DelayedXorStream {
    fn kind(&self) -> TemporalSuiteKind {
        TemporalSuiteKind::DelayedXor
    }

    fn n_channels(&self) -> usize {
        self.n_channels
    }

    fn delay_ms(&self) -> u32 {
        self.delay_ms
    }

    fn duration_ms(&self) -> u64 {
        self.cue2_start_ms() + 100
    }

    fn generate_split(&self, n_train: usize, n_test: usize, seed: u64) -> TemporalStreamSplit {
        validate_split_sizes(n_train, n_test);
        let train = self.generate_trials(n_train, seed ^ 0xA0B0_7A11_0000_0001);
        let test = self.generate_trials(n_test, seed ^ 0xA0B0_7E57_0000_0001);
        let duration_ms = self.duration_ms();
        let fingerprint = TemporalStreamSplit::compute_fingerprint(
            self.kind(),
            self.delay_ms,
            self.n_channels,
            duration_ms,
            seed,
            &train,
            &test,
        );
        TemporalStreamSplit {
            suite: self.kind(),
            delay_ms: self.delay_ms,
            n_channels: self.n_channels,
            n_classes: 2,
            duration_ms,
            seed,
            train,
            test,
            fingerprint,
        }
    }
}

impl DelayedXorStream {
    fn generate_trials(&self, n: usize, seed: u64) -> Vec<TemporalSpikeTrial> {
        let mut rng = Rng::new(seed);
        let duration = self.duration_ms();
        let mut trials = Vec::with_capacity(n);
        let n_quartets = n / 4;
        for _ in 0..n_quartets {
            let j1 = sample_jitter_offset(&mut rng, self.jitter_ms);
            let j2 = sample_jitter_offset(&mut rng, self.jitter_ms);
            let distractors = sample_distractors(
                &mut rng,
                self.distractor_spikes,
                duration,
                0,
                self.n_channels,
            );
            for (x1, x2) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
                let label = u32::from((x1 ^ x2) != 0);
                let mut events = distractors.clone();
                let t1 = self.cue1_start_ms() + j1;
                let t2 = self.cue2_start_ms() + j2;
                push_doublet(
                    &mut events,
                    t1,
                    self.doublet_sep_ms,
                    &[0, 1, 2, 3],
                    &[4, 5, 6, 7],
                    x1,
                );
                // Invert channel mapping on Cue 2 so XOR (x1 != x2) corresponds to
                // constructive same-order recurrence while preserving exact per-trial
                // per-channel spike-count parity across every quartet.
                push_doublet(
                    &mut events,
                    t2,
                    self.doublet_sep_ms,
                    &[4, 5, 6, 7],
                    &[0, 1, 2, 3],
                    x2,
                );
                trials.push(TemporalSpikeTrial::new(
                    events,
                    label,
                    duration,
                    self.n_channels,
                ));
            }
        }
        trials
    }
}

/// Construct a boxed [`TemporalBenchmarkStream`] from [`TemporalSuiteKind`] and optional delay.
pub fn build_temporal_stream(
    kind: TemporalSuiteKind,
    delay_ms: Option<u32>,
) -> Box<dyn TemporalBenchmarkStream> {
    let d = delay_ms.unwrap_or_else(|| kind.default_delay_ms());
    match kind {
        TemporalSuiteKind::Dms => Box::new(DmsStream::new(d)),
        TemporalSuiteKind::CueAccumulation => Box::new(CueAccumulationStream::new(d)),
        TemporalSuiteKind::DelayedXor => Box::new(DelayedXorStream::new(d)),
    }
}

/// Fixed-`dt` rasterized view of a [`TemporalSpikeTrial`] for gradient baselines.
#[derive(Clone, Debug, PartialEq)]
pub struct RasterizedTrial {
    /// Row-major `[n_steps × n_channels]` spike counts per bin.
    pub frames: Vec<f32>,
    pub n_steps: usize,
    pub n_channels: usize,
    pub dt_ms: u32,
    pub label: u32,
    /// Exact total spike count from the source `SpikeEvent` trial.
    pub total_spikes: u64,
    /// Exact fingerprint of the source `TemporalSpikeTrial`.
    pub source_fingerprint: u64,
}

impl RasterizedTrial {
    /// Sum of all frame entries (equals `total_spikes` as `f32`).
    pub fn frame_spike_sum(&self) -> f32 {
        self.frames.iter().sum()
    }
}

/// Fixed-`dt` rasterized view of an entire [`TemporalStreamSplit`].
#[derive(Clone, Debug, PartialEq)]
pub struct RasterizedSplit {
    pub suite: TemporalSuiteKind,
    pub delay_ms: u32,
    pub dt_ms: u32,
    pub n_steps: usize,
    pub n_channels: usize,
    pub n_classes: usize,
    pub seed: u64,
    pub source_fingerprint: u64,
    pub train: Vec<RasterizedTrial>,
    pub test: Vec<RasterizedTrial>,
}

/// Project a native [`TemporalSpikeTrial`] into fixed-`dt` frames.
///
/// Preserves exact total spike count and carries the source trial fingerprint.
pub fn rasterize_trial(trial: &TemporalSpikeTrial, dt_ms: u32) -> RasterizedTrial {
    assert!(dt_ms > 0, "rasterizer dt_ms must be > 0");
    let dt = dt_ms as u64;
    let n_steps = trial.duration_ms.div_ceil(dt) as usize;
    let mut frames = vec![0.0f32; n_steps * trial.n_channels];
    for ev in &trial.events {
        let step = ((ev.t / dt) as usize).min(n_steps - 1);
        let ch = ev.cell as usize;
        frames[step * trial.n_channels + ch] += 1.0;
    }
    RasterizedTrial {
        frames,
        n_steps,
        n_channels: trial.n_channels,
        dt_ms,
        label: trial.label,
        total_spikes: trial.events.len() as u64,
        source_fingerprint: trial.fingerprint,
    }
}

/// Project an entire [`TemporalStreamSplit`] into fixed-`dt` frames.
pub fn rasterize_split(split: &TemporalStreamSplit, dt_ms: u32) -> RasterizedSplit {
    assert!(dt_ms > 0, "rasterizer dt_ms must be > 0");
    let n_steps = split.duration_ms.div_ceil(dt_ms as u64) as usize;
    let train = split
        .train
        .iter()
        .map(|t| rasterize_trial(t, dt_ms))
        .collect();
    let test = split
        .test
        .iter()
        .map(|t| rasterize_trial(t, dt_ms))
        .collect();
    RasterizedSplit {
        suite: split.suite,
        delay_ms: split.delay_ms,
        dt_ms,
        n_steps,
        n_channels: split.n_channels,
        n_classes: split.n_classes,
        seed: split.seed,
        source_fingerprint: split.fingerprint,
        train,
        test,
    }
}

/// Sort spike events canonically by `(t, cell)`.
pub fn canonical_sort_events(events: &mut [SpikeEvent]) {
    events.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
}

fn validate_split_sizes(n_train: usize, n_test: usize) {
    assert!(
        n_train > 0 && n_train.is_multiple_of(4),
        "n_train must be a positive multiple of 4, got {n_train}"
    );
    assert!(
        n_test > 0 && n_test.is_multiple_of(4),
        "n_test must be a positive multiple of 4, got {n_test}"
    );
}

fn sample_jitter_offset(rng: &mut Rng, jitter_ms: u64) -> u64 {
    if jitter_ms == 0 {
        0
    } else {
        rng.gen_index(jitter_ms as usize + 1) as u64
    }
}

fn sample_distractors(
    rng: &mut Rng,
    count: usize,
    duration_ms: u64,
    ch_start: usize,
    n_channels: usize,
) -> Vec<SpikeEvent> {
    let mut out = Vec::with_capacity(count);
    let span = n_channels.saturating_sub(ch_start).max(1);
    for _ in 0..count {
        let t = rng.gen_index(duration_ms as usize) as Tick;
        let cell = (ch_start + rng.gen_index(span)) as CellId;
        out.push(SpikeEvent { t, cell });
    }
    out
}

/// Emit a per-trial spike-count-matched temporal doublet (`group_a` then `group_b` for
/// `symbol == 0`, reversed for `symbol == 1`). Every trial emits identical per-channel
/// spike counts across both groups so NoTD is strictly uninformative (chance = 0.50).
fn push_doublet(
    events: &mut Vec<SpikeEvent>,
    t_start: u64,
    sep_ms: u64,
    group_a: &[CellId],
    group_b: &[CellId],
    symbol: u8,
) {
    let (first, second) = if symbol == 0 {
        (group_a, group_b)
    } else {
        (group_b, group_a)
    };
    for &cell in first {
        events.push(SpikeEvent { t: t_start, cell });
        events.push(SpikeEvent {
            t: t_start + 10,
            cell,
        });
    }
    for &cell in second {
        events.push(SpikeEvent {
            t: t_start + sep_ms,
            cell,
        });
        events.push(SpikeEvent {
            t: t_start + sep_ms + 10,
            cell,
        });
    }
}

fn fingerprint_trial(
    label: u32,
    duration_ms: u64,
    n_channels: usize,
    events: &[SpikeEvent],
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    mix(&mut h, label as u64);
    mix(&mut h, duration_ms);
    mix(&mut h, n_channels as u64);
    mix(&mut h, events.len() as u64);
    for ev in events {
        mix(&mut h, ev.t);
        mix(&mut h, ev.cell as u64);
    }
    h
}

#[inline]
fn mix(hash: &mut u64, word: u64) {
    *hash ^= word;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dms_700ms_is_deterministic_balanced_and_count_matched() {
        let stream = DmsStream::new(700);
        let a = stream.generate_split(40, 20, 42);
        let b = stream.generate_split(40, 20, 42);
        assert_eq!(a, b);
        assert_eq!(a.fingerprint, b.fingerprint);
        assert_ne!(a.fingerprint, stream.generate_split(40, 20, 43).fingerprint);
        assert_eq!(a.delay_ms, 700);

        let pos_train = a.train.iter().filter(|t| t.label == 1).count();
        assert_eq!(pos_train, 20);
        let pos_test = a.test.iter().filter(|t| t.label == 1).count();
        assert_eq!(pos_test, 10);

        for quartet in a.train.chunks(4) {
            let mut class0 = vec![0u64; a.n_channels];
            let mut class1 = vec![0u64; a.n_channels];
            for tr in quartet {
                let c = tr.channel_spike_counts();
                let dst = if tr.label == 0 {
                    &mut class0
                } else {
                    &mut class1
                };
                for (d, v) in dst.iter_mut().zip(c) {
                    *d += v;
                }
                assert!(tr
                    .events
                    .windows(2)
                    .all(|w| (w[0].t, w[0].cell) <= (w[1].t, w[1].cell)));
            }
            assert_eq!(
                class0, class1,
                "DMS quartet must have exact class-level per-channel parity"
            );
        }
    }

    #[test]
    fn cue_accumulation_1000ms_is_deterministic_balanced_and_count_matched() {
        let stream = CueAccumulationStream::new(1000);
        let a = stream.generate_split(40, 20, 17);
        let b = stream.generate_split(40, 20, 17);
        assert_eq!(a, b);
        assert_eq!(a.delay_ms, 1000);
        assert_eq!(a.train.iter().filter(|t| t.label == 1).count(), 20);
        for quartet in a.train.chunks(4) {
            let mut class0 = vec![0u64; a.n_channels];
            let mut class1 = vec![0u64; a.n_channels];
            for tr in quartet {
                let c = tr.channel_spike_counts();
                let dst = if tr.label == 0 {
                    &mut class0
                } else {
                    &mut class1
                };
                for (d, v) in dst.iter_mut().zip(c) {
                    *d += v;
                }
            }
            assert_eq!(
                class0, class1,
                "Cue Accumulation quartet must have exact class-level parity"
            );
        }
    }

    #[test]
    fn delayed_xor_has_exact_per_channel_spike_count_parity() {
        let stream = DelayedXorStream::new(400);
        let split = stream.generate_split(40, 20, 99);
        assert_eq!(split.train.iter().filter(|t| t.label == 1).count(), 20);
        assert_eq!(split.test.iter().filter(|t| t.label == 1).count(), 10);
        for quartet in split.train.chunks(4) {
            let mut class0 = vec![0u64; split.n_channels];
            let mut class1 = vec![0u64; split.n_channels];
            for tr in quartet {
                let c = tr.channel_spike_counts();
                let dst = if tr.label == 0 {
                    &mut class0
                } else {
                    &mut class1
                };
                for (d, v) in dst.iter_mut().zip(c) {
                    *d += v;
                }
            }
            assert_eq!(
                class0, class1,
                "Delayed-XOR quartet must have exact class-level per-channel parity"
            );
        }
    }

    #[test]
    fn rasterizer_preserves_total_spike_counts_and_fingerprints() {
        for kind in [
            TemporalSuiteKind::Dms,
            TemporalSuiteKind::CueAccumulation,
            TemporalSuiteKind::DelayedXor,
        ] {
            let stream = build_temporal_stream(kind, None);
            let split = stream.generate_split(16, 8, 7);
            let raster = rasterize_split(&split, DEFAULT_RASTER_DT_MS);
            assert_eq!(raster.source_fingerprint, split.fingerprint);
            for (raw, ras) in split.train.iter().zip(&raster.train) {
                assert_eq!(ras.source_fingerprint, raw.fingerprint);
                assert_eq!(ras.total_spikes, raw.events.len() as u64);
                assert_eq!(ras.frame_spike_sum(), raw.events.len() as f32);
                assert_eq!(ras.label, raw.label);
            }
        }
    }
}
