//! Spike log (U05).

use binn_core::time::Tick;

use crate::cell::CellId;

/// One recorded spike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spike {
    /// Emission tick.
    pub t: Tick,
    /// Firing cell.
    pub cell: CellId,
}

/// Recorded spike train (append-only, deterministic order).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpikeLog {
    events: Vec<Spike>,
    /// Monotonic count of spikes compacted away from the front of `events`.
    base_index: usize,
}

impl SpikeLog {
    /// Empty log.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a standalone log from a borrowed spike slice.
    #[inline]
    pub fn from_slice(spikes: &[Spike]) -> Self {
        Self {
            events: spikes.to_vec(),
            base_index: 0,
        }
    }

    /// Number of currently retained spikes.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Monotonic total number of spikes ever recorded since creation or [`Self::clear`].
    #[inline]
    pub fn total_len(&self) -> usize {
        self.base_index.saturating_add(self.events.len())
    }

    /// Monotonic index of the first spike currently retained in [`Self::as_slice`].
    #[inline]
    pub fn base_index(&self) -> usize {
        self.base_index
    }

    /// True when no spikes are currently retained.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Clear recorded spikes and reset the monotonic base index to `0`.
    #[inline]
    pub fn clear(&mut self) {
        self.events.clear();
        self.base_index = 0;
    }

    /// Compact retained spikes while advancing [`Self::base_index`] so monotonic
    /// cursors remain valid.
    #[inline]
    pub fn clear_advancing_base(&mut self) {
        self.base_index = self.base_index.saturating_add(self.events.len());
        self.events.clear();
    }

    /// Append a spike.
    #[inline]
    pub fn push(&mut self, t: Tick, cell: CellId) {
        self.events.push(Spike { t, cell });
    }

    /// Borrow the spike sequence.
    #[inline]
    pub fn as_slice(&self) -> &[Spike] {
        &self.events
    }

    /// Return the unread spike tail starting at monotonic `cursor`, along with
    /// the updated cursor (`self.total_len()`).
    ///
    /// If `cursor < self.base_index()` (compaction advanced past `cursor`) or
    /// `cursor > self.total_len()` (log was reset via [`Self::clear`]), this
    /// clamps safely to the start of the currently retained slice so spikes
    /// are never silently skipped or out-of-bounds indexed.
    #[inline]
    pub fn since_cursor(&self, cursor: usize) -> (&[Spike], usize) {
        let total = self.total_len();
        let local = if cursor < self.base_index || cursor > total {
            0
        } else {
            cursor - self.base_index
        };
        (&self.events[local..], total)
    }

    /// Borrow all retained spikes with `start_t <= sp.t <= end_t` using binary
    /// search (`partition_point`) over non-decreasing spike timestamps.
    #[inline]
    pub fn spikes_in_tick_range(&self, start_t: Tick, end_t: Tick) -> &[Spike] {
        if start_t > end_t || self.events.is_empty() {
            return &[];
        }
        let lo = self.events.partition_point(|sp| sp.t < start_t);
        let hi = self.events.partition_point(|sp| sp.t <= end_t);
        if lo >= hi {
            &[]
        } else {
            &self.events[lo..hi]
        }
    }

    /// Iterate spikes in recording order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &Spike> {
        self.events.iter()
    }

    /// Append all spikes from `other`.
    pub fn extend_from(&mut self, other: &SpikeLog) {
        self.events.extend_from_slice(other.as_slice());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_tracks_compaction_clamping_and_reset() {
        let mut log = SpikeLog::new();
        assert_eq!(log.base_index(), 0);
        assert_eq!(log.total_len(), 0);

        log.push(1, 10);
        log.push(2, 20);
        let (tail, cur) = log.since_cursor(0);
        assert_eq!(tail.len(), 2);
        assert_eq!(cur, 2);
        assert_eq!(log.since_cursor(cur), (&[][..], 2));

        log.clear_advancing_base();
        assert!(log.is_empty());
        assert_eq!(log.base_index(), 2);
        assert_eq!(log.total_len(), 2);

        log.push(5, 30);
        log.push(8, 40);
        assert_eq!(log.len(), 2);
        assert_eq!(log.total_len(), 4);

        // Normal cursor at base_index returns the two new spikes.
        let (tail2, cur2) = log.since_cursor(cur);
        assert_eq!(tail2, &[Spike { t: 5, cell: 30 }, Spike { t: 8, cell: 40 }]);
        assert_eq!(cur2, 4);

        // Stale cursor below base_index clamps to retained start without skipping.
        let (clamped, cur_clamped) = log.since_cursor(0);
        assert_eq!(clamped, tail2);
        assert_eq!(cur_clamped, 4);

        // Full clear resets base_index to 0; cursor > total_len resets safely.
        log.clear();
        assert_eq!(log.base_index(), 0);
        assert_eq!(log.total_len(), 0);
        log.push(1, 99);
        let (after_reset, cur_reset) = log.since_cursor(cur2);
        assert_eq!(after_reset, &[Spike { t: 1, cell: 99 }]);
        assert_eq!(cur_reset, 1);
    }

    #[test]
    fn spikes_in_tick_range_uses_inclusive_bounds() {
        let mut log = SpikeLog::new();
        for (t, c) in [(2, 0), (5, 1), (5, 2), (7, 3), (10, 4)] {
            log.push(t, c);
        }
        assert_eq!(log.spikes_in_tick_range(5, 7).len(), 3);
        assert_eq!(log.spikes_in_tick_range(5, 5).len(), 2);
        assert_eq!(log.spikes_in_tick_range(6, 6).len(), 0);
        assert_eq!(log.spikes_in_tick_range(11, 20).len(), 0);
        assert_eq!(log.spikes_in_tick_range(8, 3).len(), 0);
        assert_eq!(log.spikes_in_tick_range(0, 100).len(), 5);
    }
}
