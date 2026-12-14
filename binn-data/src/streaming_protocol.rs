//! Move-only streaming and episodic meta-learning protocol contracts.
//!
//! Enforces single-pass (`batch_size = 1`) consumption at compile time:
//! [`NeuromorphicStream::next_item`] and [`EpisodeStream::next_episode`] yield
//! items **by value** and expose no `reset`, `rewind`, or random-access slice
//! APIs, preventing online arms from indexing past training samples.

use std::collections::BTreeMap;
use std::vec::IntoIter;

use binn_core::Rng;

use crate::class_incremental::{ClassIncExample, ClassIncrementalStream};
use crate::shd::{ShdSample, ShdSplit};
use crate::shd_contract::{
    frame_events, FramedShdSample, FrequencyGeometry, ShdEventContract, ShdEventSample,
};
use crate::temporal_order::{
    TemporalOrderExample, TemporalOrderSplit, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};

/// Single neuromorphic item consumed by value (`batch_size = 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreamSample {
    /// Time-major frames: `frames[t]` has length `n_in`.
    pub frames: Vec<Vec<f32>>,
    /// Input channel count.
    pub n_in: usize,
    /// Ground-truth class label.
    pub label: u32,
}

impl StreamSample {
    /// Number of timesteps `T`.
    #[inline]
    pub fn n_steps(&self) -> usize {
        self.frames.len()
    }

    /// Mean per-channel rate vector across all timesteps.
    pub fn rate_features(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_in];
        if self.frames.is_empty() {
            return out;
        }
        let inv_t = 1.0 / self.frames.len() as f32;
        for frame in &self.frames {
            for (dst, &v) in out.iter_mut().zip(frame.iter()) {
                *dst += v * inv_t;
            }
        }
        out
    }

    /// Convert a [`FramedShdSample`] into a dense [`StreamSample`].
    pub fn from_framed_shd(framed: FramedShdSample) -> Self {
        let n_in = framed.n_inputs;
        let frames = framed
            .frames
            .into_iter()
            .map(|sf| {
                let mut row = vec![0.0f32; n_in];
                for (ch, val) in sf.values {
                    if ch < n_in {
                        row[ch] = val;
                    }
                }
                row
            })
            .collect();
        Self {
            frames,
            n_in,
            label: framed.label,
        }
    }

    /// Convert a passthrough [`ShdSample`] into a [`StreamSample`].
    pub fn from_shd_sample(sample: ShdSample) -> Self {
        let n_in = sample.n_in;
        let mut frames = Vec::with_capacity(sample.t);
        for t in 0..sample.t {
            let start = t * n_in;
            frames.push(sample.frames[start..start + n_in].to_vec());
        }
        Self {
            frames,
            n_in,
            label: sample.label,
        }
    }

    /// Convert a [`ClassIncExample`] into a [`StreamSample`].
    pub fn from_class_inc(example: ClassIncExample) -> Self {
        let n_in = example.sequence.first().map_or(0, |s| s.values.len());
        let frames = example.sequence.into_iter().map(|s| s.values).collect();
        Self {
            frames,
            n_in,
            label: example.label,
        }
    }

    /// Convert a [`TemporalOrderExample`] into a [`StreamSample`].
    pub fn from_temporal_order(example: TemporalOrderExample) -> Self {
        let mut frames = Vec::with_capacity(TEMPORAL_ORDER_T);
        for t in 0..TEMPORAL_ORDER_T {
            let start = t * TEMPORAL_ORDER_N_IN;
            frames.push(example.frames[start..start + TEMPORAL_ORDER_N_IN].to_vec());
        }
        Self {
            frames,
            n_in: TEMPORAL_ORDER_N_IN,
            label: example.label,
        }
    }
}

/// Move-only single-pass neuromorphic data stream (`batch_size = 1`).
///
/// By design, this trait exposes no `reset()`, `len()`-indexed random access,
/// or slice borrowing of previously yielded samples. Once an item is moved out
/// by [`Self::next_item`], the stream drops its ownership and cannot replay it.
pub trait NeuromorphicStream {
    type Item;

    /// Consume and yield the next item by value, or `None` when exhausted.
    fn next_item(&mut self) -> Option<Self::Item>;

    /// Stable protocol identifier for logging and provenance.
    fn protocol_id(&self) -> &'static str;

    /// Optional upper-bound hint on remaining items (never exposes past items).
    fn remaining_hint(&self) -> Option<usize> {
        None
    }
}

/// Single N-way K-shot meta-learning episode consumed by value.
#[derive(Clone, Debug, PartialEq)]
pub struct Episode {
    pub episode_id: usize,
    pub n_way: usize,
    pub k_shot: usize,
    pub q_query: usize,
    /// Relabeled support items with local episode labels in `0..n_way`.
    pub support: Vec<StreamSample>,
    /// Relabeled query items with local episode labels in `0..n_way`.
    pub query: Vec<StreamSample>,
}

/// Move-only episode stream for few-shot meta-learning benchmarks.
pub trait EpisodeStream {
    /// Consume and yield the next episode by value, or `None` when exhausted.
    fn next_episode(&mut self) -> Option<Episode>;

    /// Stable protocol identifier for logging and provenance.
    fn protocol_id(&self) -> &'static str;

    /// Optional remaining episode count.
    fn remaining_episodes(&self) -> Option<usize> {
        None
    }
}

/// Move-only adapter for [`ShdEventContract`] and SHD event samples.
///
/// Owns an `IntoIter` over raw event samples, framing each sample lazily on
/// [`NeuromorphicStream::next_item`] and immediately dropping it from the stream.
#[derive(Debug)]
pub struct ShdEventStream {
    iter: IntoIter<ShdEventSample>,
    contract: ShdEventContract,
    geometry: FrequencyGeometry,
    consumed: usize,
}

impl ShdEventStream {
    /// Construct a move-only stream from owned SHD event samples and a contract.
    pub fn new(
        samples: Vec<ShdEventSample>,
        contract: ShdEventContract,
        geometry: FrequencyGeometry,
    ) -> Self {
        Self {
            iter: samples.into_iter(),
            contract,
            geometry,
            consumed: 0,
        }
    }

    /// Number of samples already consumed from this stream.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// Active SHD event framing contract.
    #[inline]
    pub fn contract(&self) -> ShdEventContract {
        self.contract
    }

    /// Active frequency geometry.
    #[inline]
    pub fn geometry(&self) -> FrequencyGeometry {
        self.geometry
    }
}

impl NeuromorphicStream for ShdEventStream {
    type Item = StreamSample;

    fn next_item(&mut self) -> Option<Self::Item> {
        let raw = self.iter.next()?;
        let framed = frame_events(&raw, self.contract, self.geometry);
        self.consumed += 1;
        Some(StreamSample::from_framed_shd(framed))
    }

    fn protocol_id(&self) -> &'static str {
        "shd-event-stream"
    }

    fn remaining_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

/// Move-only adapter for pre-framed [`ShdSplit`] samples (used with CI fixtures).
#[derive(Debug)]
pub struct ShdSplitStream {
    iter: IntoIter<ShdSample>,
    consumed: usize,
}

impl ShdSplitStream {
    /// Move the training split of an [`ShdSplit`] into a single-pass stream,
    /// returning `(train_stream, held_out_test)`.
    pub fn from_split(split: ShdSplit) -> (Self, Vec<StreamSample>) {
        let test = split
            .test
            .into_iter()
            .map(StreamSample::from_shd_sample)
            .collect();
        let stream = Self {
            iter: split.train.into_iter(),
            consumed: 0,
        };
        (stream, test)
    }

    /// Number of training samples consumed so far.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }
}

impl NeuromorphicStream for ShdSplitStream {
    type Item = StreamSample;

    fn next_item(&mut self) -> Option<Self::Item> {
        let sample = self.iter.next()?;
        self.consumed += 1;
        Some(StreamSample::from_shd_sample(sample))
    }

    fn protocol_id(&self) -> &'static str {
        "shd-split-stream"
    }

    fn remaining_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

/// Move-only adapter wrapping [`ClassIncrementalStream`].
///
/// Advances class phases automatically as each phase is exhausted and never
/// retains a raw-example replay buffer.
#[derive(Debug)]
pub struct ClassIncrementalStreamAdapter {
    inner: ClassIncrementalStream,
    consumed: usize,
}

impl ClassIncrementalStreamAdapter {
    /// Take ownership of a [`ClassIncrementalStream`] as a move-only stream.
    pub fn new(inner: ClassIncrementalStream) -> Self {
        Self { inner, consumed: 0 }
    }

    /// Harness-private access to held-out class probes (regenerated from seed).
    pub fn probe_class(&self, class: u32) -> Vec<StreamSample> {
        self.inner
            .probe_class(class)
            .into_iter()
            .map(StreamSample::from_class_inc)
            .collect()
    }

    /// Harness-private current class phase.
    #[inline]
    pub fn current_phase(&self) -> usize {
        self.inner.phase()
    }

    /// Total classes in the curriculum.
    #[inline]
    pub fn n_classes(&self) -> usize {
        self.inner.config().n_classes
    }

    /// Number of items consumed so far.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }
}

impl NeuromorphicStream for ClassIncrementalStreamAdapter {
    type Item = StreamSample;

    fn next_item(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(ex) = self.inner.next_train() {
                self.consumed += 1;
                return Some(StreamSample::from_class_inc(ex));
            }
            if !self.inner.advance_phase() {
                return None;
            }
        }
    }

    fn protocol_id(&self) -> &'static str {
        "class-incremental-stream"
    }

    fn remaining_hint(&self) -> Option<usize> {
        if self.inner.exhausted() {
            return Some(0);
        }
        let future_phases = self
            .inner
            .config()
            .n_classes
            .saturating_sub(self.inner.phase() + 1);
        Some(self.inner.remaining_in_phase() + future_phases * self.inner.config().train_per_class)
    }
}

/// Move-only adapter for [`TemporalOrderSplit`].
///
/// Consumes `split.train` by value one sample at a time (`batch_size = 1`).
#[derive(Debug)]
pub struct TemporalOrderStream {
    iter: IntoIter<TemporalOrderExample>,
    consumed: usize,
}

impl TemporalOrderStream {
    /// Move `split.train` into a single-pass stream, returning `(train_stream, test)`.
    pub fn from_split(split: TemporalOrderSplit) -> (Self, Vec<StreamSample>) {
        let test = split
            .test
            .into_iter()
            .map(StreamSample::from_temporal_order)
            .collect();
        let stream = Self {
            iter: split.train.into_iter(),
            consumed: 0,
        };
        (stream, test)
    }

    /// Number of training items consumed so far.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }
}

impl NeuromorphicStream for TemporalOrderStream {
    type Item = StreamSample;

    fn next_item(&mut self) -> Option<Self::Item> {
        let ex = self.iter.next()?;
        self.consumed += 1;
        Some(StreamSample::from_temporal_order(ex))
    }

    fn protocol_id(&self) -> &'static str {
        "temporal-order-stream"
    }

    fn remaining_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

/// Deterministic N-way K-shot episode stream backed by `binn_core::Rng`.
///
/// Samples episodes without mutating or leaking held-out class pools across
/// disjoint meta-train and meta-test splits.
#[derive(Debug)]
pub struct FewShotEpisodeStream {
    by_class: Vec<(u32, Vec<StreamSample>)>,
    n_way: usize,
    k_shot: usize,
    q_query: usize,
    total_episodes: usize,
    emitted: usize,
    rng: Rng,
    protocol: &'static str,
}

impl FewShotEpisodeStream {
    /// Construct a deterministic N-way K-shot episode stream from labeled samples.
    ///
    /// Returns an error if fewer than `n_way` classes have at least
    /// `k_shot + q_query` samples.
    pub fn new(
        samples: Vec<StreamSample>,
        n_way: usize,
        k_shot: usize,
        q_query: usize,
        total_episodes: usize,
        seed: u64,
        protocol: &'static str,
    ) -> Result<Self, String> {
        if n_way < 2 || k_shot == 0 || q_query == 0 {
            return Err("few-shot episode requires n_way >= 2, k_shot >= 1, q_query >= 1".into());
        }
        let mut grouped: BTreeMap<u32, Vec<StreamSample>> = BTreeMap::new();
        for s in samples {
            grouped.entry(s.label).or_default().push(s);
        }
        let min_per_class = k_shot + q_query;
        let by_class: Vec<(u32, Vec<StreamSample>)> = grouped
            .into_iter()
            .filter(|(_, items)| items.len() >= min_per_class)
            .collect();
        if by_class.len() < n_way {
            return Err(format!(
                "few-shot pool has only {} qualifying classes (need n_way={n_way} with >= {min_per_class} samples each)",
                by_class.len()
            ));
        }
        Ok(Self {
            by_class,
            n_way,
            k_shot,
            q_query,
            total_episodes,
            emitted: 0,
            rng: Rng::new(seed ^ 0xFE54_07E0),
            protocol,
        })
    }

    /// Synthesize a deterministic neuromorphic few-shot pool with `n_classes`
    /// distinct temporal-spatial prototypes (for CI fixtures and meta-split locks).
    pub fn synthesize_pool(
        n_classes: usize,
        samples_per_class: usize,
        n_in: usize,
        t_steps: usize,
        noise: f32,
        seed: u64,
    ) -> Vec<StreamSample> {
        let mut rng = Rng::new(seed ^ 0x51A7_FE54);
        let mut out = Vec::with_capacity(n_classes * samples_per_class);
        for class in 0..n_classes {
            // Each class gets a distinct set of preferred channels and temporal phase.
            let primary_a = (class * 3) % n_in;
            let primary_b = (class * 3 + 1) % n_in;
            let primary_c = (class * 3 + 2) % n_in;
            let phase = class % t_steps.max(1);
            for _ in 0..samples_per_class {
                let mut frames = Vec::with_capacity(t_steps);
                for t in 0..t_steps {
                    let mut row = vec![0.0f32; n_in];
                    let in_phase = (t + phase).is_multiple_of(3);
                    for (ch, slot) in row.iter_mut().enumerate() {
                        let base = if ch == primary_a || ch == primary_b || ch == primary_c {
                            if in_phase {
                                0.95
                            } else {
                                0.35
                            }
                        } else {
                            0.04
                        };
                        let jitter = (rng.next_f32() - 0.5) * 2.0 * noise;
                        *slot = (base + jitter).clamp(0.0, 1.0);
                    }
                    frames.push(row);
                }
                out.push(StreamSample {
                    frames,
                    n_in,
                    label: class as u32,
                });
            }
        }
        out
    }
}

impl EpisodeStream for FewShotEpisodeStream {
    fn next_episode(&mut self) -> Option<Episode> {
        if self.emitted >= self.total_episodes {
            return None;
        }
        let n_avail = self.by_class.len();
        let mut class_indices: Vec<usize> = (0..n_avail).collect();
        for i in 0..self.n_way {
            let j = i + self.rng.gen_index(n_avail - i);
            class_indices.swap(i, j);
        }

        let mut support = Vec::with_capacity(self.n_way * self.k_shot);
        let mut query = Vec::with_capacity(self.n_way * self.q_query);
        let needed = self.k_shot + self.q_query;

        for (local_label, &class_idx) in class_indices.iter().take(self.n_way).enumerate() {
            let pool = &self.by_class[class_idx].1;
            let mut item_indices: Vec<usize> = (0..pool.len()).collect();
            for i in 0..needed {
                let j = i + self.rng.gen_index(pool.len() - i);
                item_indices.swap(i, j);
            }
            for &idx in item_indices.iter().take(self.k_shot) {
                let mut s = pool[idx].clone();
                s.label = local_label as u32;
                support.push(s);
            }
            for &idx in item_indices.iter().skip(self.k_shot).take(self.q_query) {
                let mut q = pool[idx].clone();
                q.label = local_label as u32;
                query.push(q);
            }
        }

        let episode_id = self.emitted;
        self.emitted += 1;
        Some(Episode {
            episode_id,
            n_way: self.n_way,
            k_shot: self.k_shot,
            q_query: self.q_query,
            support,
            query,
        })
    }

    fn protocol_id(&self) -> &'static str {
        self.protocol
    }

    fn remaining_episodes(&self) -> Option<usize> {
        Some(self.total_episodes.saturating_sub(self.emitted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class_incremental::ClassIncConfig;
    use crate::shd_contract::ShdEvent;
    use crate::temporal_order::TEMPORAL_DIFFICULTIES;

    #[test]
    fn shd_event_stream_is_single_pass_move_only() {
        let samples = vec![
            ShdEventSample {
                label: 1,
                events: vec![ShdEvent {
                    time_s: 0.05,
                    channel: 10,
                }],
            },
            ShdEventSample {
                label: 2,
                events: vec![ShdEvent {
                    time_s: 0.12,
                    channel: 25,
                }],
            },
        ];
        let mut stream = ShdEventStream::new(
            samples,
            ShdEventContract::fixed(100).unwrap(),
            FrequencyGeometry::AdjacentSum5,
        );
        assert_eq!(stream.remaining_hint(), Some(2));
        let first = stream.next_item().expect("first sample");
        assert_eq!(first.label, 1);
        assert_eq!(first.n_in, 140);
        assert_eq!(first.n_steps(), 100);
        assert_eq!(stream.remaining_hint(), Some(1));

        let second = stream.next_item().expect("second sample");
        assert_eq!(second.label, 2);
        assert_eq!(stream.remaining_hint(), Some(0));
        assert!(stream.next_item().is_none());
        assert_eq!(stream.consumed(), 2);
    }

    #[test]
    fn class_incremental_adapter_consumes_all_phases_once() {
        let cfg = ClassIncConfig::quick(42);
        let expected_total = cfg.n_classes * cfg.train_per_class;
        let mut stream = ClassIncrementalStreamAdapter::new(ClassIncrementalStream::new(cfg));
        let mut count = 0usize;
        let mut seen_labels = Vec::new();
        while let Some(item) = stream.next_item() {
            seen_labels.push(item.label);
            count += 1;
        }
        assert_eq!(count, expected_total);
        assert_eq!(stream.consumed(), expected_total);
        assert_eq!(stream.remaining_hint(), Some(0));
        assert!(stream.next_item().is_none());
        assert_eq!(seen_labels.first().copied(), Some(0));
        assert_eq!(seen_labels.last().copied(), Some(3));
    }

    #[test]
    fn temporal_order_stream_consumes_train_once() {
        let split = TemporalOrderSplit::generate(16, 8, TEMPORAL_DIFFICULTIES[0], 7).unwrap();
        let (mut stream, test) = TemporalOrderStream::from_split(split);
        assert_eq!(test.len(), 8);
        assert_eq!(stream.remaining_hint(), Some(16));
        let mut count = 0usize;
        while let Some(item) = stream.next_item() {
            assert_eq!(item.n_in, TEMPORAL_ORDER_N_IN);
            assert_eq!(item.n_steps(), TEMPORAL_ORDER_T);
            count += 1;
        }
        assert_eq!(count, 16);
        assert!(stream.next_item().is_none());
    }

    #[test]
    fn few_shot_episode_stream_is_deterministic_and_bounded() {
        let pool = FewShotEpisodeStream::synthesize_pool(8, 12, 32, 8, 0.08, 123);
        let mut s1 =
            FewShotEpisodeStream::new(pool.clone(), 5, 1, 2, 4, 999, "few-shot-5w1s").unwrap();
        let mut s2 = FewShotEpisodeStream::new(pool, 5, 1, 2, 4, 999, "few-shot-5w1s").unwrap();
        for ep_idx in 0..4 {
            let e1 = s1.next_episode().expect("episode 1");
            let e2 = s2.next_episode().expect("episode 2");
            assert_eq!(e1, e2);
            assert_eq!(e1.episode_id, ep_idx);
            assert_eq!(e1.support.len(), 5);
            assert_eq!(e1.query.len(), 10);
        }
        assert!(s1.next_episode().is_none());
    }
}
