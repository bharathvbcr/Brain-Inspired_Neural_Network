//! Audited disjoint mutable slice access for parallel same-tick stepping.
//!
//! Rayon's safe slice iterators cannot directly express scatter-indexed mutable
//! borrows into `&mut [Cell]` by unique `CellId`s or variable-length disjoint
//! sub-slices of a reusable scratch buffer without per-tick allocations or
//! cloning 64-byte [`Cell`] structs. This module isolates all `unsafe` required
//! for those two patterns behind debug-checked `pub(crate)` entry points.

use rayon::prelude::*;

use crate::cell::{Cell, CellId};

/// Wrapper allowing a raw mutable pointer to be shared across Rayon worker
/// threads when each worker accesses a proven-disjoint index or sub-slice.
struct SyncMutPtr<T> {
    ptr: *mut T,
    len: usize,
}

// `SyncMutPtr<T>` is only used inside `par_for_each_disjoint_cells` and
// `par_for_each_disjoint_slices`, which guarantee that every parallel task
// touches a pairwise-disjoint element or sub-slice of the underlying `&mut [T]`.
// SAFETY: disjoint-access invariant is upheld by callers and `T: Send` permits cross-thread access.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    fn from_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Return `&mut T` at `index`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `index < self.len` and no other reference aliases
    /// `self.ptr.add(index)`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    // SAFETY: caller upholds bounds (`index < self.len`) and disjoint-access invariant.
    unsafe fn get_mut(&self, index: usize) -> &mut T {
        debug_assert!(index < self.len);
        &mut *self.ptr.add(index)
    }

    /// Return `&mut [T]` for `[start..end)`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `start <= end <= self.len` and no other reference
    /// aliases any element in `[start..end)`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    // SAFETY: caller upholds bounds (`start <= end <= self.len`) and disjoint-slice invariant.
    unsafe fn slice_mut(&self, start: usize, end: usize) -> &mut [T] {
        debug_assert!(start <= end && end <= self.len);
        std::slice::from_raw_parts_mut(self.ptr.add(start), end - start)
    }
}

/// Integrate active cells in place in parallel across `jobs`.
///
/// Each element `i` of `jobs` receives:
/// - `&mut jobs[i]`
/// - `&mut cells[active_cells[i] as usize]`
/// - `&mut grouped_events[bucket_offsets[i]..bucket_offsets[i + 1]]`
///
/// # Invariants
///
/// - Every `id` in `active_cells` must be `< cells.len()` and pairwise distinct.
/// - `seen_scratch` must have length `>= cells.len()` and contain `u32::MAX` at
///   every index present in `active_cells` (used in debug builds to verify
///   uniqueness in `O(D)` with zero heap allocations).
/// - `bucket_offsets` must have length `jobs.len() + 1`, be monotonically
///   non-decreasing, and satisfy `bucket_offsets[jobs.len()] <= grouped_events.len()`.
pub(crate) fn par_for_each_disjoint_cells<J, E, F>(
    cells: &mut [Cell],
    active_cells: &[CellId],
    seen_scratch: &mut [u32],
    bucket_offsets: &[usize],
    grouped_events: &mut [E],
    jobs: &mut [J],
    f: F,
) where
    J: Send,
    E: Send,
    F: Fn(usize, &mut J, &mut Cell, &mut [E]) + Sync,
{
    let n = jobs.len();
    assert_eq!(
        active_cells.len(),
        n,
        "active_cells length must match jobs length"
    );
    assert_eq!(
        bucket_offsets.len(),
        n + 1,
        "bucket_offsets length must be jobs.len() + 1"
    );
    assert!(
        bucket_offsets[n] <= grouped_events.len(),
        "bucket_offsets end exceeds grouped_events length"
    );

    #[cfg(debug_assertions)]
    {
        debug_assert!(
            seen_scratch.len() >= cells.len(),
            "seen_scratch must cover all cells"
        );
        for &id in active_cells {
            let idx = id as usize;
            debug_assert!(
                idx < cells.len(),
                "active cell id {id} out of range (len={})",
                cells.len()
            );
            debug_assert_eq!(
                seen_scratch[idx],
                u32::MAX,
                "duplicate active cell id {id} would alias &mut Cell"
            );
            seen_scratch[idx] = 0;
        }
        for &id in active_cells {
            seen_scratch[id as usize] = u32::MAX;
        }
        for w in bucket_offsets.windows(2) {
            debug_assert!(
                w[0] <= w[1],
                "bucket_offsets must be monotonically non-decreasing"
            );
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = seen_scratch;

    let cells_ptr = SyncMutPtr::from_slice(cells);
    let events_ptr = SyncMutPtr::from_slice(grouped_events);

    jobs.par_iter_mut().enumerate().for_each(|(i, job)| {
        let cell_idx = active_cells[i] as usize;
        let ev_start = bucket_offsets[i];
        let ev_end = bucket_offsets[i + 1];

        // 1. `active_cells` contains pairwise-distinct in-bounds indices into
        //    `cells` (enforced by `cell_to_active` deduplication and verified
        //    by `debug_assert!` above). Since `i` is unique per invocation,
        //    no two threads can alias `&mut cells[cell_idx]`.
        // 2. `bucket_offsets` is monotonically non-decreasing with
        //    `bucket_offsets[n] <= grouped_events.len()`, so the half-open
        //    ranges `[ev_start, ev_end)` are pairwise disjoint and in bounds.
        // 3. Neither `cells` nor `grouped_events` is accessed outside this
        //    parallel scope while `par_iter_mut` is executing.
        // SAFETY: disjoint cell and event slice invariants (1)-(3) hold above.
        let (cell, ev_slice) = unsafe {
            (
                cells_ptr.get_mut(cell_idx),
                events_ptr.slice_mut(ev_start, ev_end),
            )
        };
        f(i, job, cell, ev_slice);
    });
}

/// Process disjoint variable-length sub-slices of `buf` in parallel.
///
/// Each element `i` of `meta` receives `(i, &mut meta[i], &mut buf[offsets[i]..offsets[i + 1]])`.
///
/// # Invariants
///
/// - `offsets` must have length `meta.len() + 1`, be monotonically
///   non-decreasing, and satisfy `offsets[meta.len()] <= buf.len()`.
pub(crate) fn par_for_each_disjoint_slices<M, T, F>(
    meta: &mut [M],
    offsets: &[usize],
    buf: &mut [T],
    f: F,
) where
    M: Send,
    T: Send,
    F: Fn(usize, &mut M, &mut [T]) + Sync,
{
    let n = meta.len();
    assert_eq!(
        offsets.len(),
        n + 1,
        "offsets length must be meta.len() + 1"
    );
    assert!(offsets[n] <= buf.len(), "offsets end exceeds buf length");

    #[cfg(debug_assertions)]
    {
        for w in offsets.windows(2) {
            debug_assert!(w[0] <= w[1], "offsets must be monotonically non-decreasing");
        }
    }

    let buf_ptr = SyncMutPtr::from_slice(buf);

    meta.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let start = offsets[i];
        let end = offsets[i + 1];

        // 1. `offsets` is monotonically non-decreasing with
        //    `offsets[n] <= buf.len()`, so `[start, end)` is in bounds and
        //    pairwise disjoint across distinct `i`.
        // 2. `buf` is exclusively borrowed for the duration of this function
        //    and is not accessed elsewhere while `par_iter_mut` runs.
        // SAFETY: disjoint sub-slice invariants (1)-(2) hold above.
        let slice = unsafe { buf_ptr.slice_mut(start, end) };
        f(i, slot, slice);
    });
}
