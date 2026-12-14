//! Single-pass online streaming iterator (`epochs = 1`, `batch_size = 1`).
//!
//! Provides [`OnePassStream`] over [`ShdSplit`], [`ShdEventContract`]-framed
//! [`ShdEventSample`] slices, and [`TemporalOrderSplit`].
//!
//! Invariants:
//! - Deterministic arrival order seeded via [`binn_core::Rng`] (GC3).
//! - Strictly one epoch (`epochs = 1`) and single-example steps (`batch_size = 1`).
//! - Zero replay buffering: each example is yielded at most once and cannot be
//!   re-visited after the iterator advances past it.

use binn_core::Rng;

use crate::shd::{ShdSample, ShdSplit};
use crate::shd_contract::{frame_events, FrequencyGeometry, ShdEventContract, ShdEventSample};
use crate::temporal_order::{TemporalOrderSplit, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T};

/// One dense spike-frame example yielded by [`OnePassStream`].
#[derive(Clone, Debug, PartialEq)]
pub struct OnlineSample {
    /// Row-major `[t × n_in]` spike counts / occupancy frames.
    pub frames: Vec<f32>,
    /// Number of timesteps `T`.
    pub t: usize,
    /// Number of input channels `N_IN`.
    pub n_in: usize,
    /// Ground-truth class label.
    pub label: u32,
    /// Original index in the source dataset (for single-pass uniqueness audits).
    pub source_index: usize,
}

impl OnlineSample {
    /// Frame slice at timestep `step` (length `n_in`).
    pub fn frame(&self, step: usize) -> &[f32] {
        let start = step * self.n_in;
        &self.frames[start..start + self.n_in]
    }
}

/// Strict single-pass (`epochs = 1`, `batch_size = 1`), zero-replay stream.
///
/// Internally consumes items from a deterministically shuffled vector via a
/// forward-only cursor; no replay buffer is retained and no epoch loop exists.
#[derive(Clone, Debug)]
pub struct OnePassStream {
    items: Vec<Option<OnlineSample>>,
    cursor: usize,
    n_in: usize,
    t: usize,
    n_classes: usize,
    seed: u64,
}

impl OnePassStream {
    /// Enforced epoch count (always 1).
    #[inline]
    pub const fn epochs(&self) -> usize {
        1
    }

    /// Enforced batch size (always 1).
    #[inline]
    pub const fn batch_size(&self) -> usize {
        1
    }

    /// Replay buffer capacity (always 0).
    #[inline]
    pub const fn replay_buffer_len(&self) -> usize {
        0
    }

    /// Total number of samples in this single pass.
    #[inline]
    pub fn total_samples(&self) -> usize {
        self.items.len()
    }

    /// Number of samples already yielded.
    #[inline]
    pub fn yielded(&self) -> usize {
        self.cursor
    }

    /// Number of samples remaining in this single pass.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.items.len().saturating_sub(self.cursor)
    }

    /// Input channel width `N_IN`.
    #[inline]
    pub const fn n_in(&self) -> usize {
        self.n_in
    }

    /// Sequence length `T`.
    #[inline]
    pub const fn timesteps(&self) -> usize {
        self.t
    }

    /// Number of classes in the stream.
    #[inline]
    pub const fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Seed used to determine arrival order.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Build a one-pass stream from arbitrary pre-built [`OnlineSample`] items.
    pub fn from_samples(mut samples: Vec<OnlineSample>, n_classes: usize, seed: u64) -> Self {
        let (t, n_in) = samples.first().map_or((0, 0), |s| (s.t, s.n_in));
        for s in &samples {
            assert_eq!(s.t, t, "OnePassStream requires uniform timesteps T");
            assert_eq!(s.n_in, n_in, "OnePassStream requires uniform n_in");
            assert_eq!(
                s.frames.len(),
                t * n_in,
                "OnlineSample frames length must equal t * n_in"
            );
        }
        shuffle_deterministic(&mut samples, seed ^ 0x0E1E_BA55_0000_0001);
        let items = samples.into_iter().map(Some).collect();
        Self {
            items,
            cursor: 0,
            n_in,
            t,
            n_classes,
            seed,
        }
    }

    /// Build a one-pass stream over the training split of an [`ShdSplit`].
    pub fn from_shd_split(split: &ShdSplit, seed: u64) -> Self {
        Self::from_shd_samples(&split.train, split.n_classes, seed)
    }

    /// Build a one-pass stream over a slice of [`ShdSample`] values.
    pub fn from_shd_samples(samples: &[ShdSample], n_classes: usize, seed: u64) -> Self {
        let converted: Vec<OnlineSample> = samples
            .iter()
            .enumerate()
            .map(|(idx, s)| OnlineSample {
                frames: s.frames.clone(),
                t: s.t,
                n_in: s.n_in,
                label: s.label,
                source_index: idx,
            })
            .collect();
        Self::from_samples(converted, n_classes, seed)
    }

    /// Build a one-pass stream from raw [`ShdEventSample`] records framed under
    /// an explicit [`ShdEventContract`] and [`FrequencyGeometry`].
    ///
    /// Sequences shorter than `timesteps` are zero-padded and longer ones are
    /// truncated, matching the dense temporal contract.
    pub fn from_shd_events(
        events: &[ShdEventSample],
        contract: ShdEventContract,
        geometry: FrequencyGeometry,
        timesteps: usize,
        n_classes: usize,
        seed: u64,
    ) -> Self {
        assert!(timesteps > 0, "timesteps must be > 0");
        let n_in = geometry.n_inputs();
        let converted: Vec<OnlineSample> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| {
                let framed = frame_events(ev, contract, geometry);
                let mut frames = vec![0.0f32; timesteps * n_in];
                for (step, frame) in framed.frames.iter().enumerate().take(timesteps) {
                    for &(ch, val) in &frame.values {
                        if ch < n_in {
                            frames[step * n_in + ch] = val;
                        }
                    }
                }
                OnlineSample {
                    frames,
                    t: timesteps,
                    n_in,
                    label: framed.label,
                    source_index: idx,
                }
            })
            .collect();
        Self::from_samples(converted, n_classes, seed)
    }

    /// Build a one-pass stream over a [`TemporalOrderSplit`] (concatenating
    /// train + test when `include_test` is true, or train only otherwise).
    pub fn from_temporal_order_split(
        split: &TemporalOrderSplit,
        include_test: bool,
        seed: u64,
    ) -> Self {
        let mut converted =
            Vec::with_capacity(split.train.len() + if include_test { split.test.len() } else { 0 });
        for (idx, ex) in split.train.iter().enumerate() {
            converted.push(OnlineSample {
                frames: ex.frames.clone(),
                t: TEMPORAL_ORDER_T,
                n_in: TEMPORAL_ORDER_N_IN,
                label: ex.label,
                source_index: idx,
            });
        }
        if include_test {
            let offset = split.train.len();
            for (idx, ex) in split.test.iter().enumerate() {
                converted.push(OnlineSample {
                    frames: ex.frames.clone(),
                    t: TEMPORAL_ORDER_T,
                    n_in: TEMPORAL_ORDER_N_IN,
                    label: ex.label,
                    source_index: offset + idx,
                });
            }
        }
        Self::from_samples(
            converted,
            crate::temporal_order::TEMPORAL_ORDER_N_CLASSES,
            seed,
        )
    }
}

impl Iterator for OnePassStream {
    type Item = OnlineSample;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.items.len() {
            return None;
        }
        let item = self.items[self.cursor].take();
        self.cursor += 1;
        item
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.remaining();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for OnePassStream {}

/// Deterministic Fisher-Yates shuffle using [`binn_core::Rng`].
fn shuffle_deterministic<T>(slice: &mut [T], seed: u64) {
    if slice.len() <= 1 {
        return;
    }
    let mut rng = Rng::new(seed);
    for i in (1..slice.len()).rev() {
        let j = rng.gen_index(i + 1);
        slice.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::shd::synthesize_fixture;
    use crate::shd_contract::ShdEvent;
    use crate::temporal_order::{RateAccessibility, TEMPORAL_DIFFICULTIES};

    #[test]
    fn one_pass_stream_yields_each_sample_at_most_once() {
        let split = synthesize_fixture(16, 12, 4, 40, 10, 42);
        let mut stream = OnePassStream::from_shd_split(&split, 12345);
        assert_eq!(stream.epochs(), 1);
        assert_eq!(stream.batch_size(), 1);
        assert_eq!(stream.replay_buffer_len(), 0);
        assert_eq!(stream.total_samples(), 40);

        let mut seen = BTreeSet::new();
        for sample in stream.by_ref() {
            assert!(
                seen.insert(sample.source_index),
                "sample {} yielded more than once",
                sample.source_index
            );
        }
        assert_eq!(seen.len(), 40);
        assert_eq!(stream.remaining(), 0);
        assert!(stream.next().is_none(), "stream must not wrap or replay");
    }

    #[test]
    fn one_pass_stream_is_bit_exact_deterministic_per_seed() {
        let split = synthesize_fixture(16, 10, 4, 32, 8, 7);
        let a: Vec<OnlineSample> = OnePassStream::from_shd_split(&split, 999).collect();
        let b: Vec<OnlineSample> = OnePassStream::from_shd_split(&split, 999).collect();
        let c: Vec<OnlineSample> = OnePassStream::from_shd_split(&split, 1000).collect();
        assert_eq!(a, b);
        let order_a: Vec<usize> = a.iter().map(|s| s.source_index).collect();
        let order_c: Vec<usize> = c.iter().map(|s| s.source_index).collect();
        assert_ne!(order_a, order_c);
    }

    #[test]
    fn one_pass_stream_supports_shd_event_contract() {
        let events = vec![
            ShdEventSample {
                label: 0,
                events: vec![
                    ShdEvent {
                        time_s: 0.05,
                        channel: 10,
                    },
                    ShdEvent {
                        time_s: 0.25,
                        channel: 15,
                    },
                ],
            },
            ShdEventSample {
                label: 1,
                events: vec![ShdEvent {
                    time_s: 0.10,
                    channel: 20,
                }],
            },
        ];
        let contract = ShdEventContract::fixed(100).unwrap();
        let stream = OnePassStream::from_shd_events(
            &events,
            contract,
            FrequencyGeometry::AdjacentSum5,
            100,
            2,
            77,
        );
        assert_eq!(stream.n_in(), 140);
        assert_eq!(stream.timesteps(), 100);
        let items: Vec<OnlineSample> = stream.collect();
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|s| s.frames.len() == 100 * 140));
    }

    #[test]
    fn one_pass_stream_supports_temporal_order_split() {
        let split = TemporalOrderSplit::generate_with_rate_accessibility(
            24,
            8,
            TEMPORAL_DIFFICULTIES[0],
            55,
            RateAccessibility::Accessible,
        )
        .unwrap();
        let stream = OnePassStream::from_temporal_order_split(&split, false, 88);
        assert_eq!(stream.total_samples(), 24);
        assert_eq!(stream.n_in(), TEMPORAL_ORDER_N_IN);
        assert_eq!(stream.timesteps(), TEMPORAL_ORDER_T);
        let items: Vec<OnlineSample> = stream.collect();
        assert_eq!(items.len(), 24);
    }
}
