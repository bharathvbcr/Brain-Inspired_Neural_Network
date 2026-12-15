//! Deterministic graph partition plan for parallel delta stepping (U18 / F1).
//!
//! Same-tick cell jobs that do not share membrane state can run in parallel.
//! Spike reset / fan-out still serializes across ticks (F1 barrier). Thin ticks
//! (few distinct target cells) stay sequential to avoid rayon overhead.

use std::ops::Range;

use binn_core::Csr;

/// Minimum distinct target cells in a delta bucket before rayon is used.
///
/// Below this threshold, in-place sequential integration is both faster and
/// observationally identical. Raised above the original 8-cell U18 value so
/// thin ticks avoid cross-partition Rayon barrier overhead.
pub const PARALLEL_CELL_THRESHOLD: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionPlan {
    owner: Vec<usize>,
    cell_to_slot: Vec<u32>,
    slot_to_cell: Vec<u32>,
    partition_ranges: Vec<Range<usize>>,
    n_partitions: usize,
    cut_edges: usize,
    plan_hash: u64,
}

impl PartitionPlan {
    /// Greedy degree-balanced assignment in stable cell order, together with a
    /// deterministic cell permutation grouped into contiguous `[start..end)`
    /// ranges per partition `0..P`.
    pub fn degree_balanced(conn: &Csr, n_partitions: usize) -> Self {
        assert!(n_partitions > 0);
        let n_cells = conn.nrows();
        let n_partitions = n_partitions.min(n_cells.max(1));
        let mut owner = vec![0usize; n_cells];
        let mut loads = vec![0usize; n_partitions];
        let mut counts = vec![0usize; n_partitions];
        for (cell, slot) in owner.iter_mut().enumerate() {
            let partition = loads
                .iter()
                .enumerate()
                .min_by_key(|&(partition, load)| (*load, partition))
                .map(|(partition, _)| partition)
                .unwrap_or(0);
            *slot = partition;
            loads[partition] += conn.row_cols(cell).len().max(1);
            counts[partition] += 1;
        }

        let mut partition_ranges = Vec::with_capacity(n_partitions);
        let mut cursors = Vec::with_capacity(n_partitions);
        let mut offset = 0usize;
        for &cnt in &counts {
            let end = offset + cnt;
            partition_ranges.push(offset..end);
            cursors.push(offset);
            offset = end;
        }

        let mut cell_to_slot = vec![0u32; n_cells];
        let mut slot_to_cell = vec![0u32; n_cells];
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ (n_partitions as u64);
        for (cell, &part) in owner.iter().enumerate() {
            let slot = cursors[part];
            cursors[part] = slot + 1;
            cell_to_slot[cell] = slot as u32;
            slot_to_cell[slot] = cell as u32;
            hash ^= (part as u64).wrapping_add((cell as u64) << 16);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }

        let cut_edges = conn
            .edges()
            .filter(|&(pre, post)| owner[pre as usize] != owner[post as usize])
            .count();
        Self {
            owner,
            cell_to_slot,
            slot_to_cell,
            partition_ranges,
            n_partitions,
            cut_edges,
            plan_hash: hash,
        }
    }

    #[inline]
    pub fn owner(&self, cell: u32) -> usize {
        self.owner[cell as usize]
    }

    #[inline]
    pub fn n_partitions(&self) -> usize {
        self.n_partitions
    }

    #[inline]
    pub fn cut_edges(&self) -> usize {
        self.cut_edges
    }

    #[inline]
    pub fn n_cells(&self) -> usize {
        self.owner.len()
    }

    /// Map external `CellId` to its permuted storage slot.
    #[inline]
    pub fn slot_of(&self, cell: u32) -> usize {
        self.cell_to_slot[cell as usize] as usize
    }

    /// Map a permuted storage slot back to its external `CellId`.
    #[inline]
    pub fn cell_at(&self, slot: usize) -> u32 {
        self.slot_to_cell[slot]
    }

    /// Full external `CellId` -> permuted slot table.
    #[inline]
    pub fn cell_to_slot(&self) -> &[u32] {
        &self.cell_to_slot
    }

    /// Full permuted slot -> external `CellId` table.
    #[inline]
    pub fn slot_to_cell(&self) -> &[u32] {
        &self.slot_to_cell
    }

    /// Contiguous slot range `[start..end)` owned by `partition`.
    #[inline]
    pub fn partition_range(&self, partition: usize) -> Range<usize> {
        self.partition_ranges[partition].clone()
    }

    /// Contiguous slot ranges `[start..end)` for all partitions `0..P`.
    #[inline]
    pub fn partition_ranges(&self) -> &[Range<usize>] {
        &self.partition_ranges
    }

    /// Deterministic fingerprint of this plan's assignment for backend caching.
    #[inline]
    pub(crate) fn plan_hash(&self) -> u64 {
        self.plan_hash
    }
}

/// Per-run F1 characterization of same-tick parallelism headroom.
///
/// Resets / cross-tick fan-out remain sequential barriers; this only describes
/// how wide each delta bucket is (distinct target cells at one tick).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParallelismProfile {
    /// Delta buckets (ticks that had at least one event).
    pub ticks_with_events: usize,
    /// Buckets integrated with rayon (`distinct_cells >= PARALLEL_CELL_THRESHOLD`).
    pub parallel_ticks: usize,
    /// Buckets kept sequential (thin width).
    pub sequential_ticks: usize,
    /// Sum of distinct target cells across buckets.
    pub total_cell_jobs: usize,
    /// Max distinct target cells in any single bucket.
    pub max_width: usize,
    /// Sum of event counts across buckets.
    pub total_events: usize,
}

impl ParallelismProfile {
    /// Mean distinct cells per eventful tick (`0` when empty).
    #[inline]
    pub fn mean_width(&self) -> f64 {
        if self.ticks_with_events == 0 {
            0.0
        } else {
            self.total_cell_jobs as f64 / self.ticks_with_events as f64
        }
    }

    /// Fraction of eventful ticks that used the parallel path.
    #[inline]
    pub fn parallel_tick_fraction(&self) -> f64 {
        if self.ticks_with_events == 0 {
            0.0
        } else {
            self.parallel_ticks as f64 / self.ticks_with_events as f64
        }
    }

    /// Rough headroom proxy: mean width relative to threshold (capped at 1).
    ///
    /// Values ≪ 1 mean most buckets are below the parallel threshold (reset /
    /// sparsity limited). Values near 1 mean buckets are wide enough to use
    /// rayon often.
    #[inline]
    pub fn width_headroom(&self) -> f64 {
        (self.mean_width() / PARALLEL_CELL_THRESHOLD as f64).min(1.0)
    }

    pub(crate) fn record_bucket(&mut self, distinct_cells: usize, n_events: usize) {
        self.ticks_with_events = self.ticks_with_events.saturating_add(1);
        self.total_cell_jobs = self.total_cell_jobs.saturating_add(distinct_cells);
        self.total_events = self.total_events.saturating_add(n_events);
        self.max_width = self.max_width.max(distinct_cells);
        if distinct_cells >= PARALLEL_CELL_THRESHOLD {
            self.parallel_ticks = self.parallel_ticks.saturating_add(1);
        } else {
            self.sequential_ticks = self.sequential_ticks.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    #[test]
    fn plan_is_stable_balanced_and_counts_cuts() {
        let conn = Csr::from_adjacency(&[vec![1, 2], vec![0, 3], vec![0, 3], vec![1, 2]]);
        let a = PartitionPlan::degree_balanced(&conn, 2);
        let b = PartitionPlan::degree_balanced(&conn, 2);
        assert_eq!(a, b);
        assert_eq!(a.n_partitions(), 2);
        assert_eq!(a.n_cells(), 4);
        assert!(a.cut_edges() <= conn.nnz());

        // Permutation is a bijection and partition ranges are contiguous and disjoint.
        let mut cursor = 0usize;
        for (p, range) in a.partition_ranges().iter().enumerate() {
            assert_eq!(range.start, cursor);
            for slot in range.clone() {
                let cell = a.cell_at(slot);
                assert_eq!(a.slot_of(cell), slot);
                assert_eq!(a.owner(cell), p);
            }
            cursor = range.end;
        }
        assert_eq!(cursor, a.n_cells());
    }

    #[test]
    fn partitioned_delta_step_matches_sequential_engine() {
        let conn = Csr::from_adjacency(&[vec![2, 3], vec![2, 3], vec![4], vec![4], vec![]]);
        let weights = vec![0.6; conn.nnz()];
        let mut sequential = Engine::with_cells(5);
        sequential.set_connectivity(conn.clone(), weights.clone());
        let mut parallel = Engine::with_cells(5);
        parallel.set_connectivity(conn.clone(), weights);
        for engine in [&mut sequential, &mut parallel] {
            engine.force_spike(0, 2);
            engine.force_spike(1, 2);
            engine.inject_weighted(2, 1, 3, 0.4);
            engine.force_spike(0, 8);
            engine.force_spike(1, 8);
        }
        let expected = sequential.step_until(20);
        let plan = PartitionPlan::degree_balanced(&conn, 3);
        let observed = parallel.step_until_partitioned(20, &plan);
        assert_eq!(observed, expected);
        assert_eq!(parallel.spikes(), sequential.spikes());
        assert_eq!(parallel.work(), sequential.work());
        for cell in 0..5u32 {
            assert_eq!(parallel.cell(cell).v, sequential.cell(cell).v);
            assert_eq!(parallel.cell(cell).theta, sequential.cell(cell).theta);
        }
    }

    #[test]
    fn profile_records_thin_vs_wide_ticks() {
        let mut profile = ParallelismProfile::default();
        profile.record_bucket(2, 4);
        profile.record_bucket(PARALLEL_CELL_THRESHOLD, 16);
        assert_eq!(profile.ticks_with_events, 2);
        assert_eq!(profile.sequential_ticks, 1);
        assert_eq!(profile.parallel_ticks, 1);
        assert_eq!(profile.max_width, PARALLEL_CELL_THRESHOLD);
        assert!((profile.parallel_tick_fraction() - 0.5).abs() < 1e-12);
    }
}
