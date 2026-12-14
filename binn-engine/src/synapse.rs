//! Synapse storage (U05).
//!
//! Weight, trainable delay, and eligibility live here in a Structure-of-Arrays
//! (SoA) layout. Plasticity update rules are applied by L5 (`binn-learn`); this
//! module is storage only.

use std::sync::atomic::{AtomicU64, Ordering};

use binn_core::time::Tick;

const DIRTY_MAX_DELAY: u64 = u64::MAX;

/// Synaptic parameters as a standalone value type (storage only; `Δw` is owned by L5).
///
/// Used by unit-level `binn-learn` helpers (`eligibility`, `contrastive`) and
/// [`Synapses::push`]. Bulk engine storage uses the SoA columns inside [`Synapses`].
#[derive(Clone, Debug)]
pub struct Synapse {
    /// Synaptic weight.
    pub weight: f32,
    /// Axonal / synaptic delay in ticks.
    pub delay: Tick,
    /// Eligibility trace (decayed / STDP-updated by L5).
    pub eligibility: f32,
    /// Tick of the last eligibility touch (for lazy decay in L5).
    pub last_elig_update: Tick,
    /// Slow eligibility trace (decayed / STDP-updated by L5 for temporal context).
    pub elig_slow: f32,
}

impl Synapse {
    /// Synapse with the given weight and delay; eligibility starts at zero.
    #[inline]
    pub fn new(weight: f32, delay: Tick) -> Self {
        // A zero delay makes `Engine::step_until` non-terminating. Its loop
        // drains the queue while the earliest tick is <= `until`, and delivery
        // re-inserts at `at + delay`; with `delay == 0` the new event lands on
        // the *same* tick, so the earliest tick never advances. The only damper
        // is the per-spike threshold rise of 0.2, which stops damping once
        // theta reaches 2^22, where an f32 half-ulp exceeds 0.2 and the
        // addition becomes a no-op — after which a zero-delay cycle re-fires
        // forever at a fixed threshold.
        assert!(delay > 0, "Synapse delay must be >= 1 (got {delay})");
        Self {
            weight,
            delay,
            eligibility: 0.0,
            last_elig_update: 0,
            elig_slow: 0.0,
        }
    }
}

/// Compact synaptic delay column: zero per-edge heap overhead when all edges
/// share a uniform delay, promoting to a dense `Vec<Tick>` only when a
/// distinct per-edge delay is introduced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DelayStorage {
    /// Every synapse shares `delay` (`len == 0` represents an empty table).
    Uniform { delay: Tick, len: usize },
    /// Heterogeneous per-edge delays aligned with CSR nnz order.
    PerEdge(Vec<Tick>),
}

impl Default for DelayStorage {
    #[inline]
    fn default() -> Self {
        Self::Uniform { delay: 1, len: 0 }
    }
}

impl DelayStorage {
    /// Number of stored delay entries.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Uniform { len, .. } => *len,
            Self::PerEdge(v) => v.len(),
        }
    }

    /// True when no entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Delay for edge `id`.
    #[inline]
    pub fn get(&self, id: usize) -> Option<Tick> {
        match self {
            Self::Uniform { delay, len } => (id < *len).then_some(*delay),
            Self::PerEdge(v) => v.get(id).copied(),
        }
    }

    /// Uniform delay when non-empty and homogeneous.
    #[inline]
    pub fn uniform(&self) -> Option<Tick> {
        match self {
            Self::Uniform { delay, len } if *len > 0 => Some(*delay),
            _ => None,
        }
    }

    /// Dense per-edge slice when heterogeneous.
    #[inline]
    pub fn as_per_edge(&self) -> Option<&[Tick]> {
        match self {
            Self::PerEdge(v) => Some(v.as_slice()),
            Self::Uniform { .. } => None,
        }
    }

    /// Heap bytes allocated for delay storage.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Uniform { .. } => 0,
            Self::PerEdge(v) => v.capacity() * std::mem::size_of::<Tick>(),
        }
    }
}

#[inline]
fn is_clean_finite_weight(w: f32) -> bool {
    w.is_finite() && w.to_bits() != (-0.0f32).to_bits()
}

/// Flat Structure-of-Arrays (SoA) synapse table owned by the engine.
///
/// Columns are aligned with CSR nnz order after [`Self::rebuild_from_weights`]
/// or [`Self::rebuild_from_weights_vec`].
///
/// Per-edge column footprint:
/// - Uniform delays: `weights` (4 B) + `eligibility` (4 B) +
///   `last_elig_update` (8 B) + `elig_slow` (4 B) = **20 B/edge**
///   (plus 1 B/edge `elig_dirty_flag` and 12 B/edge CSR+CSC = **33 B/edge** in `Engine`).
/// - Heterogeneous delays: +8 B/edge `DelayStorage::PerEdge` = **28 B/edge**
///   (**41 B/edge** in `Engine`).
#[derive(Debug)]
pub struct Synapses {
    weights: Vec<f32>,
    delays: DelayStorage,
    eligibility: Vec<f32>,
    last_elig_update: Vec<Tick>,
    elig_slow: Vec<f32>,
    weights_clean_finite: bool,
    dirty_elig_edges: Vec<u32>,
    elig_dirty_flag: Vec<u8>,
    elig_all_dirty: bool,
    elig_floor_tick: Tick,
    cached_max_delay: AtomicU64,
}

impl Default for Synapses {
    #[inline]
    fn default() -> Self {
        Self {
            weights: Vec::new(),
            delays: DelayStorage::default(),
            eligibility: Vec::new(),
            last_elig_update: Vec::new(),
            elig_slow: Vec::new(),
            weights_clean_finite: true,
            dirty_elig_edges: Vec::new(),
            elig_dirty_flag: Vec::new(),
            elig_all_dirty: false,
            elig_floor_tick: 0,
            cached_max_delay: AtomicU64::new(0),
        }
    }
}

impl Clone for Synapses {
    fn clone(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            delays: self.delays.clone(),
            eligibility: self.eligibility.clone(),
            last_elig_update: self.last_elig_update.clone(),
            elig_slow: self.elig_slow.clone(),
            weights_clean_finite: self.weights_clean_finite,
            dirty_elig_edges: self.dirty_elig_edges.clone(),
            elig_dirty_flag: self.elig_dirty_flag.clone(),
            elig_all_dirty: self.elig_all_dirty,
            elig_floor_tick: self.elig_floor_tick,
            cached_max_delay: AtomicU64::new(self.cached_max_delay.load(Ordering::Relaxed)),
        }
    }
}

impl Synapses {
    /// Empty table.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored synapses.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True when no synapses are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Materialize any deferred `elig_floor_tick` onto idle synapses.
    pub fn flush_elig_floor_tick(&mut self) {
        let floor = self.elig_floor_tick;
        if floor == 0 {
            return;
        }
        for last in &mut self.last_elig_update {
            if *last < floor {
                *last = floor;
            }
        }
        self.elig_floor_tick = 0;
    }

    /// Append a synapse; returns its index.
    ///
    /// # Panics
    ///
    /// Panics if `syn.delay == 0`.
    pub fn push(&mut self, mut syn: Synapse) -> usize {
        let d = syn.delay;
        assert!(d > 0, "Synapse delay must be >= 1 (got {d})");
        let id = self.weights.len();
        match &mut self.delays {
            DelayStorage::Uniform { delay, len } if *len == 0 => {
                *delay = d;
                *len = 1;
            }
            DelayStorage::Uniform { delay, len } if *delay == d => {
                *len += 1;
            }
            DelayStorage::Uniform { delay, len } => {
                let mut per_edge = Vec::with_capacity(*len + 1);
                per_edge.resize(*len, *delay);
                per_edge.push(d);
                self.delays = DelayStorage::PerEdge(per_edge);
            }
            DelayStorage::PerEdge(v) => {
                v.push(d);
            }
        }
        let cur = self.cached_max_delay.load(Ordering::Relaxed);
        if cur != DIRTY_MAX_DELAY {
            self.cached_max_delay.store(cur.max(d), Ordering::Relaxed);
        }
        if !is_clean_finite_weight(syn.weight) {
            self.weights_clean_finite = false;
        }
        if syn.last_elig_update < self.elig_floor_tick && syn.eligibility.to_bits() == 0 {
            syn.last_elig_update = self.elig_floor_tick;
        } else if syn.last_elig_update < self.elig_floor_tick {
            self.flush_elig_floor_tick();
        }
        let elig_dirty = syn.eligibility.to_bits() != 0;
        self.elig_dirty_flag.push(u8::from(elig_dirty));
        if elig_dirty && !self.elig_all_dirty {
            self.dirty_elig_edges.push(id as u32);
        }
        self.weights.push(syn.weight);
        self.eligibility.push(syn.eligibility);
        self.last_elig_update.push(syn.last_elig_update);
        self.elig_slow.push(syn.elig_slow);
        id
    }

    /// Borrow the canonical weight column.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Mutably borrow the canonical weight column without invalidating delay
    /// summaries or sparse eligibility tracking.
    #[inline]
    pub fn weights_mut(&mut self) -> &mut [f32] {
        self.weights_clean_finite = false;
        &mut self.weights
    }

    /// Read synaptic weight `id`.
    #[inline]
    pub fn weight(&self, id: usize) -> f32 {
        self.weights[id]
    }

    /// Update one synaptic weight, preserving delay summaries and tracking
    /// `weights_clean_finite`.
    #[inline]
    pub fn set_weight(&mut self, id: usize, weight: f32) {
        self.weights[id] = weight;
        if !is_clean_finite_weight(weight) {
            self.weights_clean_finite = false;
        }
    }

    /// Borrow the delay storage representation.
    #[inline]
    pub fn delays(&self) -> &DelayStorage {
        &self.delays
    }

    /// Read synaptic delay for edge `id`.
    #[inline]
    pub fn delay(&self, id: usize) -> Tick {
        self.delays
            .get(id)
            .expect("synapse delay index out of range")
    }

    /// Update synaptic delay for edge `id`.
    ///
    /// Keeps [`DelayStorage::Uniform`] intact if `delay` equals the existing
    /// uniform delay (or if `self.len() == 1`); otherwise promotes to
    /// [`DelayStorage::PerEdge`].
    ///
    /// # Panics
    ///
    /// Panics if `delay == 0` or `id >= self.len()`.
    pub fn set_delay(&mut self, id: usize, delay: Tick) {
        assert!(delay > 0, "Synapse delay must be >= 1 (got {delay})");
        assert!(
            id < self.weights.len(),
            "synapse index {id} out of range (len={})",
            self.weights.len()
        );
        match &mut self.delays {
            DelayStorage::Uniform {
                delay: prev_delay,
                len,
            } => {
                if *prev_delay == delay {
                    return;
                }
                if *len == 1 {
                    *prev_delay = delay;
                    self.cached_max_delay.store(delay, Ordering::Relaxed);
                    return;
                }
                let prev = *prev_delay;
                let mut per_edge = vec![prev; *len];
                per_edge[id] = delay;
                self.delays = DelayStorage::PerEdge(per_edge);
                self.cached_max_delay
                    .store(prev.max(delay), Ordering::Relaxed);
            }
            DelayStorage::PerEdge(v) => {
                let prev = v[id];
                v[id] = delay;
                let cur = self.cached_max_delay.load(Ordering::Relaxed);
                if cur != DIRTY_MAX_DELAY {
                    if delay >= cur {
                        self.cached_max_delay.store(delay, Ordering::Relaxed);
                    } else if prev == cur {
                        self.cached_max_delay
                            .store(DIRTY_MAX_DELAY, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// Borrow the eligibility column.
    #[inline]
    pub fn eligibility(&self) -> &[f32] {
        &self.eligibility
    }

    /// Mutably borrow the eligibility column without invalidating delay summaries
    /// or `weights_clean_finite`.
    #[inline]
    pub fn eligibility_mut(&mut self) -> &mut [f32] {
        self.flush_elig_floor_tick();
        self.elig_all_dirty = true;
        &mut self.eligibility
    }

    /// Borrow the `last_elig_update` timestamp column.
    ///
    /// Call [`Self::flush_elig_floor_tick`] first when reading timestamps of
    /// potentially idle synapses.
    #[inline]
    pub fn last_elig_update(&self) -> &[Tick] {
        &self.last_elig_update
    }

    /// Mutably borrow the `last_elig_update` timestamp column.
    #[inline]
    pub fn last_elig_update_mut(&mut self) -> &mut [Tick] {
        self.flush_elig_floor_tick();
        &mut self.last_elig_update
    }

    /// Borrow the slow eligibility column.
    #[inline]
    pub fn elig_slow(&self) -> &[f32] {
        &self.elig_slow
    }

    /// Mutably borrow the slow eligibility column.
    #[inline]
    pub fn elig_slow_mut(&mut self) -> &mut [f32] {
        &mut self.elig_slow
    }

    /// Mutably borrow `(eligibility, last_elig_update)` together without
    /// invalidating delay summaries or `weights_clean_finite`.
    #[inline]
    pub fn elig_parts_mut(&mut self) -> (&mut [f32], &mut [Tick]) {
        self.flush_elig_floor_tick();
        self.elig_all_dirty = true;
        (&mut self.eligibility, &mut self.last_elig_update)
    }

    /// Mutably borrow `(weights, eligibility, last_elig_update)` together without
    /// invalidating delay summaries.
    #[inline]
    pub fn weights_and_elig_mut(&mut self) -> (&mut [f32], &mut [f32], &mut [Tick]) {
        self.flush_elig_floor_tick();
        self.weights_clean_finite = false;
        self.elig_all_dirty = true;
        (
            &mut self.weights,
            &mut self.eligibility,
            &mut self.last_elig_update,
        )
    }

    /// True when every synapse may carry non-zero eligibility (`elig_all_dirty`).
    #[inline]
    pub fn is_all_elig_dirty(&self) -> bool {
        self.elig_all_dirty
    }

    /// True when synapse `id` may carry non-zero eligibility.
    #[inline]
    pub fn is_elig_dirty(&self, id: usize) -> bool {
        self.elig_all_dirty || self.elig_dirty_flag[id] != 0
    }

    /// Advance `last_elig_update` to `t` on a synapse whose eligibility is
    /// already guaranteed `+0.0`, without adding it to `dirty_elig_edges`.
    #[inline]
    pub fn stamp_clean_elig_time(&mut self, id: usize, t: Tick) {
        if t < self.elig_floor_tick {
            self.flush_elig_floor_tick();
        }
        self.last_elig_update[id] = t;
    }

    /// Mutably borrow `(eligibility, last_elig_update)` when
    /// [`Self::is_all_elig_dirty`] is already true (preserves
    /// `weights_clean_finite` and delay caches).
    #[inline]
    pub fn elig_parts_mut_for_all_dirty(&mut self) -> (&mut [f32], &mut [Tick]) {
        debug_assert!(self.elig_all_dirty);
        self.flush_elig_floor_tick();
        (&mut self.eligibility, &mut self.last_elig_update)
    }

    /// Mutably borrow one synapse's `(eligibility, last_elig_update)` purely for
    /// eligibility / timestamp updates (preserves delay summaries,
    /// `weights_clean_finite`, and sparse dirty-eligibility tracking).
    #[inline]
    pub fn touch_elig_parts(&mut self, id: usize) -> (&mut f32, &mut Tick) {
        if !self.elig_all_dirty {
            let flag = &mut self.elig_dirty_flag[id];
            if *flag == 0 {
                *flag = 1;
                self.dirty_elig_edges.push(id as u32);
            }
        }
        let last = &mut self.last_elig_update[id];
        if *last < self.elig_floor_tick {
            *last = self.elig_floor_tick;
        }
        (&mut self.eligibility[id], last)
    }

    /// True when sparse dirty-eligibility tracking is active and every stored
    /// weight is guaranteed finite and not `-0.0`.
    #[inline]
    pub fn can_sparse_apply_weights(&self) -> bool {
        !self.elig_all_dirty
            && self.weights_clean_finite
            && self.dirty_elig_edges.len() <= self.weights.len() / 2
    }

    /// Apply a closure over only the synapses in `dirty_elig_edges`, keeping
    /// `weights_clean_finite`, `elig_floor_tick`, and `dirty_elig_edges`
    /// synchronized in `O(|dirty_elig_edges|)`.
    pub fn apply_dirty_elig_weights(
        &mut self,
        now: Tick,
        mut f: impl FnMut(usize, &mut f32, &mut f32, &mut Tick),
    ) {
        let floor = self.elig_floor_tick;
        let weights = self.weights.as_mut_slice();
        let elig = self.eligibility.as_mut_slice();
        let last_upd = self.last_elig_update.as_mut_slice();
        let flags = self.elig_dirty_flag.as_mut_slice();
        let mut clean = self.weights_clean_finite;
        let mut write_pos = 0usize;
        for read_pos in 0..self.dirty_elig_edges.len() {
            let edge = self.dirty_elig_edges[read_pos];
            let idx = edge as usize;
            if last_upd[idx] < floor {
                last_upd[idx] = floor;
            }
            f(idx, &mut weights[idx], &mut elig[idx], &mut last_upd[idx]);
            if !is_clean_finite_weight(weights[idx]) {
                clean = false;
            }
            if elig[idx].to_bits() == 0 {
                flags[idx] = 0;
            } else {
                self.dirty_elig_edges[write_pos] = edge;
                write_pos += 1;
            }
        }
        self.dirty_elig_edges.truncate(write_pos);
        self.weights_clean_finite = clean;
        if now > self.elig_floor_tick {
            self.elig_floor_tick = now;
        }
    }

    /// Apply a closure over every synapse's `(weight, eligibility, last_elig_update)`
    /// in a single dense pass without invalidating delay summaries.
    #[inline]
    pub fn apply_all_weights(&mut self, mut f: impl FnMut(usize, &mut f32, &mut f32, &mut Tick)) {
        self.flush_elig_floor_tick();
        self.elig_all_dirty = true;
        self.weights_clean_finite = false;
        let weights = self.weights.as_mut_slice();
        let elig = self.eligibility.as_mut_slice();
        let last_upd = self.last_elig_update.as_mut_slice();
        for idx in 0..weights.len() {
            f(idx, &mut weights[idx], &mut elig[idx], &mut last_upd[idx]);
        }
    }

    /// Reset all non-zero eligibility traces to `0.0` in `O(dirty)` when tracked,
    /// without dirtying already zeroed cache lines or invalidating cached delay summaries.
    pub fn zero_eligibilities(&mut self) {
        if self.elig_all_dirty || self.dirty_elig_edges.len() > self.weights.len() / 2 {
            for e in &mut self.eligibility {
                if e.to_bits() != 0 {
                    *e = 0.0;
                }
            }
            let mut clean = true;
            for &w in &self.weights {
                if !is_clean_finite_weight(w) {
                    clean = false;
                }
            }
            for edge in self.dirty_elig_edges.drain(..) {
                self.elig_dirty_flag[edge as usize] = 0;
            }
            if self.elig_all_dirty {
                self.elig_dirty_flag.fill(0);
                self.elig_dirty_flag.resize(self.weights.len(), 0);
                self.elig_all_dirty = false;
            }
            self.weights_clean_finite = clean;
        } else {
            for edge in self.dirty_elig_edges.drain(..) {
                let idx = edge as usize;
                self.elig_dirty_flag[idx] = 0;
                if self.eligibility[idx].to_bits() != 0 {
                    self.eligibility[idx] = 0.0;
                }
            }
        }
    }

    /// Largest installed synaptic delay, or `0` when empty (`O(1)` when cached).
    #[inline]
    pub fn max_delay(&self) -> Tick {
        let cached = self.cached_max_delay.load(Ordering::Relaxed);
        if cached != DIRTY_MAX_DELAY {
            return cached;
        }
        let max_d = match &self.delays {
            DelayStorage::Uniform { delay, len } => {
                if *len == 0 {
                    0
                } else {
                    *delay
                }
            }
            DelayStorage::PerEdge(v) => v.iter().copied().max().unwrap_or(0),
        };
        self.cached_max_delay.store(max_d, Ordering::Relaxed);
        max_d
    }

    /// Uniform delay shared by every synapse when non-empty and homogeneous.
    #[inline]
    pub fn uniform_delay(&self) -> Option<Tick> {
        self.delays.uniform()
    }

    /// Rebuild one synapse per edge weight from an owned `Vec<f32>` (eligibility
    /// reset to zero), avoiding an extra copy of the weight buffer.
    ///
    /// Index `i` matches CSR nnz order.
    pub fn rebuild_from_weights_vec(&mut self, weights: Vec<f32>, delay: Tick) {
        assert!(delay > 0, "Synapse delay must be >= 1 (got {delay})");
        let n = weights.len();
        let mut clean = true;
        for &w in &weights {
            if !is_clean_finite_weight(w) {
                clean = false;
            }
        }
        self.weights = weights;
        self.delays = DelayStorage::Uniform { delay, len: n };
        self.eligibility.clear();
        self.eligibility.resize(n, 0.0);
        self.last_elig_update.clear();
        self.last_elig_update.resize(n, 0);
        self.elig_slow.clear();
        self.elig_slow.resize(n, 0.0);
        self.weights_clean_finite = clean;
        self.dirty_elig_edges.clear();
        self.elig_dirty_flag.clear();
        self.elig_dirty_flag.resize(n, 0);
        self.elig_all_dirty = false;
        self.elig_floor_tick = 0;
        if n == 0 {
            self.cached_max_delay.store(0, Ordering::Relaxed);
        } else {
            self.cached_max_delay.store(delay, Ordering::Relaxed);
        }
    }

    /// Rebuild one synapse per edge weight (eligibility reset to zero).
    ///
    /// Index `i` matches CSR nnz order.
    pub fn rebuild_from_weights(&mut self, weights: &[f32], delay: Tick) {
        assert!(delay > 0, "Synapse delay must be >= 1 (got {delay})");
        let n = weights.len();
        self.weights.clear();
        self.weights.extend_from_slice(weights);
        let mut clean = true;
        for &w in &self.weights {
            if !is_clean_finite_weight(w) {
                clean = false;
            }
        }
        self.delays = DelayStorage::Uniform { delay, len: n };
        self.eligibility.clear();
        self.eligibility.resize(n, 0.0);
        self.last_elig_update.clear();
        self.last_elig_update.resize(n, 0);
        self.elig_slow.clear();
        self.elig_slow.resize(n, 0.0);
        self.weights_clean_finite = clean;
        self.dirty_elig_edges.clear();
        self.elig_dirty_flag.clear();
        self.elig_dirty_flag.resize(n, 0);
        self.elig_all_dirty = false;
        self.elig_floor_tick = 0;
        if n == 0 {
            self.cached_max_delay.store(0, Ordering::Relaxed);
        } else {
            self.cached_max_delay.store(delay, Ordering::Relaxed);
        }
    }

    /// Exact per-edge heap bytes used by the synapse columns (`weights`,
    /// `delays`, `eligibility`, `last_elig_update`, `elig_slow`), excluding
    /// sparse dirty-tracking metadata.
    #[inline]
    pub fn column_heap_bytes(&self) -> usize {
        self.weights.capacity() * std::mem::size_of::<f32>()
            + self.delays.heap_bytes()
            + self.eligibility.capacity() * std::mem::size_of::<f32>()
            + self.last_elig_update.capacity() * std::mem::size_of::<Tick>()
            + self.elig_slow.capacity() * std::mem::size_of::<f32>()
    }

    /// Heap bytes used by `elig_dirty_flag`.
    #[inline]
    pub fn elig_dirty_flag_heap_bytes(&self) -> usize {
        self.elig_dirty_flag.capacity() * std::mem::size_of::<u8>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "Synapse delay must be >= 1")]
    fn a_zero_delay_is_refused_at_construction() {
        Synapse::new(1.0, 0);
    }

    #[test]
    fn a_delay_of_one_is_the_smallest_accepted() {
        assert_eq!(Synapse::new(1.0, 1).delay, 1);
    }

    #[test]
    #[should_panic(expected = "Synapse delay must be >= 1")]
    fn rebuilding_from_weights_refuses_a_zero_delay_too() {
        Synapses::default().rebuild_from_weights(&[0.5, 0.25], 0);
    }

    #[test]
    #[should_panic(expected = "Synapse delay must be >= 1")]
    fn push_refuses_a_zero_delay() {
        let mut s = Synapses::new();
        s.push(Synapse {
            weight: 0.5,
            delay: 0,
            eligibility: 0.0,
            last_elig_update: 0,
            elig_slow: 0.0,
        });
    }

    #[test]
    #[should_panic(expected = "Synapse delay must be >= 1")]
    fn set_delay_refuses_a_zero_delay() {
        let mut s = Synapses::new();
        s.rebuild_from_weights(&[0.5, 0.25], 1);
        s.set_delay(0, 0);
    }

    #[test]
    fn soa_layout_uses_20_bytes_uniform_and_28_bytes_heterogeneous_per_edge() {
        // Compiler-verified element sizes for SoA columns.
        const WEIGHT_B: usize = std::mem::size_of::<f32>();
        const ELIG_B: usize = std::mem::size_of::<f32>();
        const LAST_UPD_B: usize = std::mem::size_of::<Tick>();
        const ELIG_SLOW_B: usize = std::mem::size_of::<f32>();
        const DELAY_B: usize = std::mem::size_of::<Tick>();
        const UNIFORM_B_PER_EDGE: usize = WEIGHT_B + ELIG_B + LAST_UPD_B + ELIG_SLOW_B;
        const HETERO_B_PER_EDGE: usize = UNIFORM_B_PER_EDGE + DELAY_B;

        assert_eq!(UNIFORM_B_PER_EDGE, 20);
        assert_eq!(HETERO_B_PER_EDGE, 28);

        let n = 4_096usize;
        let mut s = Synapses::new();
        s.rebuild_from_weights_vec(vec![0.25; n], 1);
        assert_eq!(s.delays().heap_bytes(), 0);
        assert_eq!(s.column_heap_bytes(), n * 20);
        assert_eq!(s.elig_dirty_flag_heap_bytes(), n);

        // Setting the same delay preserves Uniform storage (0 delay heap bytes).
        s.set_delay(10, 1);
        assert_eq!(s.uniform_delay(), Some(1));
        assert_eq!(s.delays().heap_bytes(), 0);
        assert_eq!(s.column_heap_bytes(), n * 20);

        // Introducing a distinct delay promotes to PerEdge (28 B/edge).
        s.set_delay(10, 3);
        assert_eq!(s.uniform_delay(), None);
        assert_eq!(s.delays().heap_bytes(), n * 8);
        assert_eq!(s.column_heap_bytes(), n * 28);
    }

    #[test]
    fn column_scoped_accessors_preserve_delay_cache_and_promote_on_set_delay() {
        let mut s = Synapses::new();
        assert_eq!(s.max_delay(), 0);
        assert_eq!(s.uniform_delay(), None);

        s.rebuild_from_weights(&[0.1, 0.2, 0.3], 2);
        assert_eq!(s.max_delay(), 2);
        assert_eq!(s.uniform_delay(), Some(2));

        // Weight/eligibility-only operations keep the delay summary valid.
        s.set_weight(1, 0.9);
        assert_eq!(s.weight(1), 0.9);
        s.weights_mut()[0] = 0.4;
        assert_eq!(s.uniform_delay(), Some(2));
        assert_eq!(s.max_delay(), 2);

        s.eligibility_mut()[0] = 1.25;
        s.eligibility_mut()[2] = -0.0;
        s.zero_eligibilities();
        assert!(s.can_sparse_apply_weights());
        assert_eq!(s.eligibility()[0].to_bits(), 0);
        assert_eq!(s.eligibility()[2].to_bits(), 0);
        assert_eq!(s.max_delay(), 2);
        assert_eq!(s.uniform_delay(), Some(2));

        // `set_delay` with a distinct value promotes and updates `max_delay`.
        s.set_delay(1, 7);
        assert_eq!(s.uniform_delay(), None);
        assert_eq!(s.max_delay(), 7);
        s.set_delay(2, 11);
        assert_eq!(s.max_delay(), 11);
        // Lowering the current max recomputes exact max lazily.
        s.set_delay(2, 3);
        assert_eq!(s.max_delay(), 7);
    }

    #[test]
    fn sparse_dirty_eligibility_tracks_touches_zeros_and_floor_ticks() {
        let mut s = Synapses::new();
        s.rebuild_from_weights(&[0.2, 0.4, 0.6, 0.8], 1);
        assert!(s.can_sparse_apply_weights());

        {
            let (e, last) = s.touch_elig_parts(2);
            *e = 0.5;
            *last = 10;
        }
        s.apply_dirty_elig_weights(20, |_idx, w, e, _last| {
            *w += 0.1 * *e;
        });
        assert!((s.weight(2) - 0.65).abs() < 1e-6);

        // Idle synapse acquires floor tick lazily on next touch or flush.
        assert_eq!(*s.touch_elig_parts(0).1, 20);
        s.zero_eligibilities();
        assert_eq!(s.eligibility()[2].to_bits(), 0);
        s.flush_elig_floor_tick();
        assert_eq!(s.last_elig_update()[1], 20);
        assert_eq!(s.last_elig_update()[3], 20);
    }
}
