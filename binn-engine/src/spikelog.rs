//! Spike log (U05) with configurable unbounded or bounded ring-buffer retention
//! and optional archival drain sink.

#![deny(unsafe_code)]

use std::collections::VecDeque;
use std::fmt;
use std::iter::FusedIterator;
use std::sync::{Arc, Mutex};

use binn_core::time::Tick;

use crate::cell::CellId;

/// Default bounded ring-buffer capacity for [`crate::Engine`].
///
/// Large enough to exceed the maximum spikes emitted in any single unconsumed
/// trial or resting-state window while bounding heap memory to ~1 MiB.
pub const DEFAULT_RING_CAPACITY: usize = 65_536;

/// One recorded spike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spike {
    /// Emission tick.
    pub t: Tick,
    /// Firing cell.
    pub cell: CellId,
}

/// Retention policy for [`SpikeLog`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpikeRetentionPolicy {
    /// Retain every spike without eviction.
    #[default]
    Unbounded,
    /// Retain at most `usize` most recent spikes in a circular ring buffer.
    Bounded(usize),
}

/// Returned by [`SpikeLog::since_cursor`] when the requested cursor precedes
/// the oldest retained spike (`requested_cursor < base_index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikeEvictionError {
    /// Monotonic cursor requested by the caller.
    pub requested_cursor: u64,
    /// Monotonic index of the oldest spike still retained in the log.
    pub base_index: u64,
}

impl fmt::Display for SpikeEvictionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "spike cursor {} fell behind evicted ring-buffer base_index {}",
            self.requested_cursor, self.base_index
        )
    }
}

impl std::error::Error for SpikeEvictionError {}

/// Sink that receives spikes evicted from a bounded [`SpikeLog`] before their
/// ring slots are overwritten.
pub trait SpikeArchiveSink: Send {
    /// Receive a single evicted spike in exact recording order.
    fn on_evict(&mut self, spike: Spike);

    /// Receive a batch of evicted spikes in exact recording order.
    fn on_evict_slice(&mut self, spikes: &[Spike]) {
        for &spike in spikes {
            self.on_evict(spike);
        }
    }
}

impl SpikeArchiveSink for Vec<Spike> {
    #[inline]
    fn on_evict(&mut self, spike: Spike) {
        self.push(spike);
    }

    #[inline]
    fn on_evict_slice(&mut self, spikes: &[Spike]) {
        self.extend_from_slice(spikes);
    }
}

impl SpikeArchiveSink for Arc<Mutex<Vec<Spike>>> {
    #[inline]
    fn on_evict(&mut self, spike: Spike) {
        self.lock()
            .expect("spike archive mutex poisoned")
            .push(spike);
    }

    #[inline]
    fn on_evict_slice(&mut self, spikes: &[Spike]) {
        self.lock()
            .expect("spike archive mutex poisoned")
            .extend_from_slice(spikes);
    }
}

/// Zero-copy two-slice view over a contiguous logical range of a [`SpikeLog`].
///
/// Backed by [`VecDeque::as_slices`] so wrap-around reads require zero copies
/// and zero `make_contiguous()` shifts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpikeSpan<'a> {
    first: &'a [Spike],
    second: &'a [Spike],
}

impl<'a> SpikeSpan<'a> {
    /// Construct a span from two slices in recording order.
    #[inline]
    pub fn new(first: &'a [Spike], second: &'a [Spike]) -> Self {
        Self { first, second }
    }

    /// Empty span.
    #[inline]
    pub fn empty() -> Self {
        Self {
            first: &[],
            second: &[],
        }
    }

    /// Borrow the underlying `(first, second)` slice pair.
    #[inline]
    pub fn as_slices(&self) -> (&'a [Spike], &'a [Spike]) {
        (self.first, self.second)
    }

    /// Total number of spikes in this span.
    #[inline]
    pub fn len(&self) -> usize {
        self.first.len() + self.second.len()
    }

    /// True when the span contains no spikes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.first.is_empty() && self.second.is_empty()
    }

    /// Index into the logical span without copying.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&'a Spike> {
        if index < self.first.len() {
            self.first.get(index)
        } else {
            self.second.get(index - self.first.len())
        }
    }

    /// First spike in the span, if non-empty.
    #[inline]
    pub fn first(&self) -> Option<&'a Spike> {
        self.first.first().or_else(|| self.second.first())
    }

    /// Last spike in the span, if non-empty.
    #[inline]
    pub fn last(&self) -> Option<&'a Spike> {
        self.second.last().or_else(|| self.first.last())
    }

    /// True when spike timestamps are monotonically non-decreasing across both slices.
    #[inline]
    pub fn is_chronological(&self) -> bool {
        let first_ok = self.first.windows(2).all(|w| w[0].t <= w[1].t);
        if !first_ok {
            return false;
        }
        let second_ok = self.second.windows(2).all(|w| w[0].t <= w[1].t);
        if !second_ok {
            return false;
        }
        match (self.first.last(), self.second.first()) {
            (Some(a), Some(b)) => a.t <= b.t,
            _ => true,
        }
    }

    /// Iterate spikes in recording order across both slices.
    #[inline]
    pub fn iter(&self) -> SpikeSpanIter<'a> {
        SpikeSpanIter {
            first: self.first.iter(),
            second: self.second.iter(),
        }
    }

    /// Copy the span into an owned, unbounded [`SpikeLog`].
    pub fn to_spike_log(&self) -> SpikeLog {
        let mut events = VecDeque::with_capacity(self.len());
        events.extend(self.first.iter().copied());
        events.extend(self.second.iter().copied());
        SpikeLog {
            events,
            policy: SpikeRetentionPolicy::Unbounded,
            base_index: 0,
        }
    }
}

/// Zero-copy iterator over a [`SpikeSpan`].
#[derive(Clone, Debug)]
pub struct SpikeSpanIter<'a> {
    first: std::slice::Iter<'a, Spike>,
    second: std::slice::Iter<'a, Spike>,
}

impl<'a> Iterator for SpikeSpanIter<'a> {
    type Item = &'a Spike;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.first.next().or_else(|| self.second.next())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.first.len() + self.second.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for SpikeSpanIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.second.next_back().or_else(|| self.first.next_back())
    }
}

impl ExactSizeIterator for SpikeSpanIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.first.len() + self.second.len()
    }
}

impl FusedIterator for SpikeSpanIter<'_> {}

impl<'a> IntoIterator for SpikeSpan<'a> {
    type Item = &'a Spike;
    type IntoIter = SpikeSpanIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &SpikeSpan<'a> {
    type Item = &'a Spike;
    type IntoIter = SpikeSpanIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Recorded spike train with configurable unbounded or bounded ring-buffer retention.
#[derive(Clone, Debug)]
pub struct SpikeLog {
    events: VecDeque<Spike>,
    policy: SpikeRetentionPolicy,
    /// Monotonic index of the oldest spike currently retained in `events`.
    base_index: u64,
}

impl Default for SpikeLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for SpikeLog {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.base_index == other.base_index && self.events == other.events
    }
}

impl Eq for SpikeLog {}

impl SpikeLog {
    /// Empty unbounded log.
    #[inline]
    pub fn new() -> Self {
        Self::with_policy(SpikeRetentionPolicy::Unbounded)
    }

    /// Empty log configured with `policy`.
    #[inline]
    pub fn with_policy(policy: SpikeRetentionPolicy) -> Self {
        Self {
            events: VecDeque::new(),
            policy,
            base_index: 0,
        }
    }

    /// Active retention policy.
    #[inline]
    pub fn policy(&self) -> SpikeRetentionPolicy {
        self.policy
    }

    /// Update the retention policy, evicting oldest excess spikes if shrinking.
    pub fn set_policy(&mut self, policy: SpikeRetentionPolicy) {
        self.set_policy_with_sink(policy, None);
    }

    /// Update the retention policy, flushing any evicted excess spikes into `sink`.
    pub fn set_policy_with_sink(
        &mut self,
        policy: SpikeRetentionPolicy,
        mut sink: Option<&mut dyn SpikeArchiveSink>,
    ) {
        self.policy = policy;
        if let SpikeRetentionPolicy::Bounded(cap) = policy {
            while self.events.len() > cap {
                if let Some(evicted) = self.events.pop_front() {
                    if let Some(ref mut s) = sink {
                        s.on_evict(evicted);
                    }
                    self.base_index = self
                        .base_index
                        .checked_add(1)
                        .expect("spike base_index overflow");
                }
            }
        }
    }

    /// Number of currently retained spikes.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// True when no spikes are currently retained.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Monotonic index of the oldest retained spike (number of spikes evicted so far).
    #[inline]
    pub fn base_index(&self) -> u64 {
        self.base_index
    }

    /// Monotonic end cursor (total spikes pushed since construction or last [`Self::clear`]).
    #[inline]
    pub fn total_count(&self) -> u64 {
        self.base_index
            .checked_add(self.events.len() as u64)
            .expect("spike total_count overflow")
    }

    /// Clear recorded spikes and reset the monotonic base index to 0.
    #[inline]
    pub fn clear(&mut self) {
        self.events.clear();
        self.base_index = 0;
    }

    /// Append a spike without an archival sink.
    #[inline]
    pub fn push(&mut self, t: Tick, cell: CellId) {
        self.push_with_sink(t, cell, None);
    }

    /// Append a spike, flushing any evicted spike into `sink` before overwriting.
    #[inline]
    pub fn push_with_sink(
        &mut self,
        t: Tick,
        cell: CellId,
        sink: Option<&mut dyn SpikeArchiveSink>,
    ) {
        let spike = Spike { t, cell };
        match self.policy {
            SpikeRetentionPolicy::Unbounded => {
                self.events.push_back(spike);
            }
            SpikeRetentionPolicy::Bounded(0) => {
                if let Some(s) = sink {
                    s.on_evict(spike);
                }
                self.base_index = self
                    .base_index
                    .checked_add(1)
                    .expect("spike base_index overflow");
            }
            SpikeRetentionPolicy::Bounded(cap) => {
                if self.events.len() >= cap {
                    if let Some(evicted) = self.events.pop_front() {
                        if let Some(s) = sink {
                            s.on_evict(evicted);
                        }
                        self.base_index = self
                            .base_index
                            .checked_add(1)
                            .expect("spike base_index overflow");
                    }
                }
                self.events.push_back(spike);
            }
        }
    }

    /// Zero-copy two-slice view over all currently retained spikes.
    #[inline]
    pub fn as_span(&self) -> SpikeSpan<'_> {
        let (first, second) = self.events.as_slices();
        SpikeSpan::new(first, second)
    }

    /// Rearrange the ring buffer in place so all retained spikes form a single contiguous slice.
    #[inline]
    pub fn make_contiguous(&mut self) -> &[Spike] {
        self.events.make_contiguous()
    }

    /// Index into the currently retained spikes (`0..self.len()`).
    #[inline]
    pub fn get(&self, index: usize) -> Option<&Spike> {
        self.events.get(index)
    }

    /// Iterate currently retained spikes in recording order (double-ended).
    #[inline]
    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, Spike> {
        self.events.iter()
    }

    /// Return all spikes pushed at or after monotonic `cursor`, along with the new end cursor.
    ///
    /// Returns [`Err(SpikeEvictionError)`] if `cursor < self.base_index()`, ensuring
    /// slow consumers fail loudly rather than silently missing evicted spikes.
    #[inline]
    pub fn since_cursor(&self, cursor: u64) -> Result<(SpikeSpan<'_>, u64), SpikeEvictionError> {
        if cursor < self.base_index {
            return Err(SpikeEvictionError {
                requested_cursor: cursor,
                base_index: self.base_index,
            });
        }
        let end = self.total_count();
        if cursor >= end {
            return Ok((SpikeSpan::empty(), end));
        }
        let offset = (cursor - self.base_index) as usize;
        let (first, second) = self.events.as_slices();
        let span = if offset < first.len() {
            SpikeSpan::new(&first[offset..], second)
        } else {
            SpikeSpan::new(&second[offset - first.len()..], &[])
        };
        Ok((span, end))
    }

    /// Append all retained spikes from `other`.
    pub fn extend_from(&mut self, other: &SpikeLog) {
        for &spike in other.iter() {
            self.push(spike.t, spike.cell);
        }
    }

    /// Append all spikes from `span`.
    pub fn extend_from_span(&mut self, span: SpikeSpan<'_>) {
        for &spike in span.iter() {
            self.push(spike.t, spike.cell);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_ring_buffer_wrap_around_archival_ordering_and_cursor_eviction() {
        let cap = 4usize;
        let mut log = SpikeLog::with_policy(SpikeRetentionPolicy::Bounded(cap));
        let mut archive: Vec<Spike> = Vec::new();

        // Push 10 spikes through a 4-slot ring buffer to force multiple wrap-arounds.
        for i in 0..10u64 {
            log.push_with_sink(i * 3, i as CellId, Some(&mut archive));
        }

        assert_eq!(log.len(), cap);
        assert_eq!(log.base_index(), 6);
        assert_eq!(log.total_count(), 10);

        // Evicted spikes 0..6 must appear in exact FIFO recording order.
        let expected_archived: Vec<Spike> = (0..6u64)
            .map(|i| Spike {
                t: i * 3,
                cell: i as CellId,
            })
            .collect();
        assert_eq!(archive, expected_archived);

        // Retained spikes 6..10 must match exact recording order across two-slice span.
        let expected_retained: Vec<Spike> = (6..10u64)
            .map(|i| Spike {
                t: i * 3,
                cell: i as CellId,
            })
            .collect();
        let span = log.as_span();
        assert_eq!(span.len(), cap);
        assert!(span.is_chronological());
        assert_eq!(span.iter().copied().collect::<Vec<_>>(), expected_retained);
        assert_eq!(
            span.iter().rev().copied().collect::<Vec<_>>(),
            expected_retained.iter().rev().copied().collect::<Vec<_>>()
        );
        for (idx, exp) in expected_retained.iter().enumerate() {
            assert_eq!(span.get(idx), Some(exp));
        }
        assert_eq!(span.first(), expected_retained.first());
        assert_eq!(span.last(), expected_retained.last());

        // Cursor behind base_index must fail loudly with SpikeEvictionError.
        for stale in 0..6u64 {
            assert_eq!(
                log.since_cursor(stale),
                Err(SpikeEvictionError {
                    requested_cursor: stale,
                    base_index: 6,
                })
            );
        }

        // Valid cursors 6..=10 return exact tails with zero copies.
        for cursor in 6..=10u64 {
            let (tail, next) = log.since_cursor(cursor).expect("valid cursor");
            assert_eq!(next, 10);
            let got: Vec<Spike> = tail.iter().copied().collect();
            let want = &expected_retained[(cursor - 6) as usize..];
            assert_eq!(got.as_slice(), want);
        }

        // Reconstructing full history from archive + retained matches 0..10 bit-for-bit.
        let mut combined = archive;
        combined.extend(log.iter().copied());
        let expected_all: Vec<Spike> = (0..10u64)
            .map(|i| Spike {
                t: i * 3,
                cell: i as CellId,
            })
            .collect();
        assert_eq!(combined, expected_all);
    }

    #[test]
    fn bounded_zero_and_shrinking_policy_flush_to_sink() {
        let mut log = SpikeLog::with_policy(SpikeRetentionPolicy::Bounded(0));
        let mut archive = Vec::new();
        log.push_with_sink(1, 7, Some(&mut archive));
        log.push_with_sink(2, 8, Some(&mut archive));
        assert!(log.is_empty());
        assert_eq!(log.base_index(), 2);
        assert_eq!(log.total_count(), 2);
        assert_eq!(
            archive,
            vec![Spike { t: 1, cell: 7 }, Spike { t: 2, cell: 8 }]
        );
        assert!(log.since_cursor(1).is_err());
        assert_eq!(log.since_cursor(2).unwrap().0.len(), 0);

        // Shrinking an existing log flushes excess oldest spikes in order.
        let mut log2 = SpikeLog::new();
        for i in 0..5u64 {
            log2.push(i, i as CellId);
        }
        let mut shrink_archive = Vec::new();
        log2.set_policy_with_sink(SpikeRetentionPolicy::Bounded(2), Some(&mut shrink_archive));
        assert_eq!(log2.len(), 2);
        assert_eq!(log2.base_index(), 3);
        assert_eq!(
            shrink_archive,
            vec![
                Spike { t: 0, cell: 0 },
                Spike { t: 1, cell: 1 },
                Spike { t: 2, cell: 2 },
            ]
        );
        assert_eq!(
            log2.as_span().iter().copied().collect::<Vec<_>>(),
            vec![Spike { t: 3, cell: 3 }, Spike { t: 4, cell: 4 }]
        );
    }

    #[test]
    fn span_is_chronological_checks_boundary_between_slices() {
        let a = [Spike { t: 1, cell: 0 }, Spike { t: 5, cell: 1 }];
        let b_ok = [Spike { t: 5, cell: 2 }, Spike { t: 9, cell: 3 }];
        let b_bad = [Spike { t: 4, cell: 2 }, Spike { t: 9, cell: 3 }];
        assert!(SpikeSpan::new(&a, &b_ok).is_chronological());
        assert!(!SpikeSpan::new(&a, &b_bad).is_chronological());
    }
}
