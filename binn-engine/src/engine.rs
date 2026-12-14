//! Event-driven engine loop (U05).
//!
//! Pop event → lazy-integrate multi-compartment cell → deposit into a dendritic
//! compartment → maybe somatic spike → log spike.
//! Work scales with events, not with the idle cell population.

use binn_core::sparse::{Csc, Csr};
use binn_core::time::Tick;
use rayon::prelude::*;

use crate::cell::{Cell, CellId, INJECT_WEIGHT, K};
use crate::parallel::{ParallelismProfile, PartitionPlan, PARALLEL_CELL_THRESHOLD};
use crate::queue::{Event, PartitionWheel, TaggedEvent, TimingWheel};
use crate::spikelog::SpikeLog;
use crate::synapse::{Synapse, Synapses};

/// Disjoint event-work counters for U12 / U13 efficiency disclosure.
///
/// Mirrors `binn_data::WorkCounters` without creating a crate cycle; the lab
/// copies these into `WorkCounters` when emitting metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineWorkCounters {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
}

/// Compact permuted outgoing edge target stored contiguously per source partition.
#[derive(Clone, Copy)]
struct PermTarget {
    post_local_slot: u32,
    post_part: u16,
    branch: u8,
}

/// Spike emitted inside a partition during Phase 2, tagged with its exact
/// global FIFO sequence number.
#[derive(Clone, Copy)]
struct LocalFired {
    seq: u64,
    cell: CellId,
    local_slot: u32,
}

/// Merged global spike record ordered by `seq` during Phase 3.
#[derive(Clone, Copy)]
struct GlobalFired {
    seq: u64,
    src_part: u16,
    cell: CellId,
    local_slot: u32,
}

/// Per-source-partition firing dispatch record with its assigned base sequence
/// number for outgoing CSR edges (`seq = seq_base + edge_offset`).
#[derive(Clone, Copy)]
struct FiredDispatch {
    local_slot: u32,
    seq_base: u64,
}

/// Event staged by a source partition for a destination partition's wheel.
#[derive(Clone, Copy)]
struct StagedEvent {
    delivery_at: Tick,
    event: Event,
    seq: u64,
}

/// Read-only synapse view selected once per tick before parallel Phase 4a.
#[derive(Clone, Copy)]
enum FanOutMode<'a> {
    UniformSynced {
        delivery_at: Tick,
        edge_w: &'a [f32],
    },
    UniformUnsynced {
        delivery_at: Tick,
        syns: &'a [Synapse],
    },
    Heterogeneous {
        tick: Tick,
        syns: &'a [Synapse],
    },
}

const MAX_STACK_MERGE: usize = 16;

/// Stack-backed k-way merge iterator over sorted `&[StagedEvent]` slices
/// ordered by strictly ascending `seq` (`(global_ordinal, edge_offset)`).
///
/// Caches each active slice's current head `seq` in a dense array so finding
/// the next minimum requires only register comparisons with zero pointer chasing.
#[allow(clippy::large_enum_variant)]
enum KWayMergeIter<'a> {
    Stack {
        slices: [&'a [StagedEvent]; MAX_STACK_MERGE],
        cursors: [usize; MAX_STACK_MERGE],
        head_seq: [u64; MAX_STACK_MERGE],
        k: usize,
        remaining: usize,
    },
    Heap {
        slices: Vec<&'a [StagedEvent]>,
        cursors: Vec<usize>,
        head_seq: Vec<u64>,
        remaining: usize,
    },
}

impl<'a> KWayMergeIter<'a> {
    fn from_slices(active: &[&'a [StagedEvent]]) -> Self {
        let k = active.len();
        let remaining: usize = active.iter().map(|s| s.len()).sum();
        if k <= MAX_STACK_MERGE {
            let mut slices: [&'a [StagedEvent]; MAX_STACK_MERGE] = [&[]; MAX_STACK_MERGE];
            let mut head_seq = [u64::MAX; MAX_STACK_MERGE];
            for (i, &s) in active.iter().enumerate() {
                slices[i] = s;
                if !s.is_empty() {
                    head_seq[i] = s[0].seq;
                }
            }
            Self::Stack {
                slices,
                cursors: [0; MAX_STACK_MERGE],
                head_seq,
                k,
                remaining,
            }
        } else {
            let head_seq = active
                .iter()
                .map(|s| s.first().map_or(u64::MAX, |e| e.seq))
                .collect();
            Self::Heap {
                slices: active.to_vec(),
                cursors: vec![0; k],
                head_seq,
                remaining,
            }
        }
    }
}

impl Iterator for KWayMergeIter<'_> {
    type Item = StagedEvent;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Stack {
                slices,
                cursors,
                head_seq,
                k,
                remaining,
            } => {
                if *remaining == 0 {
                    return None;
                }
                let mut best_idx = 0usize;
                let mut best_seq = head_seq[0];
                for (i, &seq) in head_seq.iter().enumerate().take(*k).skip(1) {
                    if seq < best_seq {
                        best_seq = seq;
                        best_idx = i;
                    }
                }
                let cur = cursors[best_idx];
                let slice = slices[best_idx];
                let item = slice[cur];
                let next_cur = cur + 1;
                cursors[best_idx] = next_cur;
                head_seq[best_idx] = if next_cur < slice.len() {
                    slice[next_cur].seq
                } else {
                    u64::MAX
                };
                *remaining -= 1;
                Some(item)
            }
            Self::Heap {
                slices,
                cursors,
                head_seq,
                remaining,
            } => {
                if *remaining == 0 {
                    return None;
                }
                let mut best_idx = 0usize;
                let mut best_seq = head_seq[0];
                for (i, &seq) in head_seq.iter().enumerate().skip(1) {
                    if seq < best_seq {
                        best_seq = seq;
                        best_idx = i;
                    }
                }
                let cur = cursors[best_idx];
                let slice = slices[best_idx];
                let item = slice[cur];
                let next_cur = cur + 1;
                cursors[best_idx] = next_cur;
                head_seq[best_idx] = if next_cur < slice.len() {
                    slice[next_cur].seq
                } else {
                    u64::MAX
                };
                *remaining -= 1;
                Some(item)
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = match self {
            Self::Stack { remaining, .. } | Self::Heap { remaining, .. } => *remaining,
        };
        (rem, Some(rem))
    }
}

/// Self-contained per-partition state owning its own [`PartitionWheel`],
/// contiguous permuted [`Cell`] storage, charge accumulators, permuted CSR
/// target rows, and reusable scratch buffers.
struct PartitionState {
    wheel: PartitionWheel,
    cells: Vec<Cell>,
    last_step_charge: Vec<f32>,
    dirty_cell_slots: Vec<u32>,
    cell_dirty: Vec<u8>,
    slot_to_cell: Vec<CellId>,
    perm_row_ptr: Vec<u32>,
    orig_row_start: Vec<u32>,
    perm_targets: Vec<PermTarget>,
    drained: Vec<TaggedEvent>,
    fired: Vec<LocalFired>,
    dispatch: Vec<FiredDispatch>,
    seen_gen: Vec<u32>,
    gen: u32,
    tick_distinct: usize,
    tick_events: usize,
    tick_cell_updates: u64,
    tick_synaptic_deliveries: u64,
}

impl PartitionState {
    #[inline]
    fn row_len(&self, local_slot: u32) -> usize {
        let idx = local_slot as usize;
        (self.perm_row_ptr[idx + 1] - self.perm_row_ptr[idx]) as usize
    }

    /// Phase 2: drain `self.wheel` at `tick`, decode events, integrate
    /// `&mut self.cells[local_slot]` in place without `unsafe` or `Cell` copies,
    /// and collect local fired spikes.
    fn process_tick(&mut self, tick: Tick) {
        self.fired.clear();
        self.tick_distinct = 0;
        self.tick_events = 0;
        self.tick_cell_updates = 0;
        self.tick_synaptic_deliveries = 0;

        if self.wheel.peek_earliest_tick() != Some(tick) {
            return;
        }
        let popped_tick = self
            .wheel
            .drain_earliest_into(&mut self.drained)
            .expect("earliest tick matched");
        debug_assert_eq!(popped_tick, tick);

        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.seen_gen.fill(0);
            self.gen = 1;
        }
        let gen = self.gen;

        let mut distinct = 0usize;
        let mut cell_updates = 0u64;
        let mut synaptic_deliveries = 0u64;
        let n_events = self.drained.len();

        for &tagged in &self.drained {
            let (local_slot, branch, amount, forced) = decode_event(tagged.event);
            let idx = local_slot as usize;

            if self.seen_gen[idx] != gen {
                self.seen_gen[idx] = gen;
                distinct += 1;
            }
            if self.cell_dirty[idx] == 0 {
                self.cell_dirty[idx] = 1;
                self.dirty_cell_slots.push(local_slot);
            }

            cell_updates = cell_updates.saturating_add(1);
            let cell = &mut self.cells[idx];
            cell.advance_to(tick);
            let did_fire = if forced {
                cell.v = cell.theta;
                cell.try_fire()
            } else {
                synaptic_deliveries = synaptic_deliveries.saturating_add(1);
                self.last_step_charge[idx] += amount;
                cell.deposit(branch, amount)
            };
            if did_fire {
                self.fired.push(LocalFired {
                    seq: tagged.seq,
                    cell: self.slot_to_cell[idx],
                    local_slot,
                });
            }
        }

        self.tick_distinct = distinct;
        self.tick_events = n_events;
        self.tick_cell_updates = cell_updates;
        self.tick_synaptic_deliveries = synaptic_deliveries;
    }

    /// Phase 4a: walk permuted CSR rows for local fired spikes and stage
    /// encoded `(delivery_at, Event, seq)` records into per-destination outboxes.
    fn stage_fan_out(&self, outboxes_p: &mut [Vec<StagedEvent>], mode: FanOutMode<'_>) {
        for ob in outboxes_p.iter_mut() {
            ob.clear();
        }
        if self.dispatch.is_empty() {
            return;
        }
        match mode {
            FanOutMode::UniformSynced {
                delivery_at,
                edge_w,
            } => {
                for &FiredDispatch {
                    local_slot,
                    seq_base,
                } in &self.dispatch
                {
                    let idx = local_slot as usize;
                    let perm_start = self.perm_row_ptr[idx] as usize;
                    let perm_end = self.perm_row_ptr[idx + 1] as usize;
                    let orig_start = self.orig_row_start[idx] as usize;
                    let len = perm_end - perm_start;
                    let targets = &self.perm_targets[perm_start..perm_end];
                    let weights = &edge_w[orig_start..orig_start + len];
                    for (offset, (&target, &weight)) in
                        targets.iter().zip(weights.iter()).enumerate()
                    {
                        if weight == 0.0 {
                            continue;
                        }
                        let event =
                            encode_event(target.post_local_slot, target.branch, weight, false);
                        outboxes_p[target.post_part as usize].push(StagedEvent {
                            delivery_at,
                            event,
                            seq: seq_base + offset as u64,
                        });
                    }
                }
            }
            FanOutMode::UniformUnsynced { delivery_at, syns } => {
                for &FiredDispatch {
                    local_slot,
                    seq_base,
                } in &self.dispatch
                {
                    let idx = local_slot as usize;
                    let perm_start = self.perm_row_ptr[idx] as usize;
                    let perm_end = self.perm_row_ptr[idx + 1] as usize;
                    let orig_start = self.orig_row_start[idx] as usize;
                    let len = perm_end - perm_start;
                    let targets = &self.perm_targets[perm_start..perm_end];
                    let syn_slice = &syns[orig_start..orig_start + len];
                    for (offset, (&target, syn)) in targets.iter().zip(syn_slice.iter()).enumerate()
                    {
                        if syn.weight == 0.0 {
                            continue;
                        }
                        let event =
                            encode_event(target.post_local_slot, target.branch, syn.weight, false);
                        outboxes_p[target.post_part as usize].push(StagedEvent {
                            delivery_at,
                            event,
                            seq: seq_base + offset as u64,
                        });
                    }
                }
            }
            FanOutMode::Heterogeneous { tick, syns } => {
                for &FiredDispatch {
                    local_slot,
                    seq_base,
                } in &self.dispatch
                {
                    let idx = local_slot as usize;
                    let perm_start = self.perm_row_ptr[idx] as usize;
                    let perm_end = self.perm_row_ptr[idx + 1] as usize;
                    let orig_start = self.orig_row_start[idx] as usize;
                    let len = perm_end - perm_start;
                    let targets = &self.perm_targets[perm_start..perm_end];
                    let syn_slice = &syns[orig_start..orig_start + len];
                    for (offset, (&target, syn)) in targets.iter().zip(syn_slice.iter()).enumerate()
                    {
                        if syn.weight == 0.0 {
                            continue;
                        }
                        let delivery_at = tick
                            .checked_add(syn.delay)
                            .expect("synaptic delay overflow");
                        let event =
                            encode_event(target.post_local_slot, target.branch, syn.weight, false);
                        outboxes_p[target.post_part as usize].push(StagedEvent {
                            delivery_at,
                            event,
                            seq: seq_base + offset as u64,
                        });
                    }
                }
            }
        }
    }

    /// Phase 4b: merge all incoming outboxes for destination partition `q` in
    /// strictly ascending `seq` (`(global_ordinal, edge_offset)`) order and
    /// insert into `self.wheel`.
    fn merge_and_insert_outboxes(
        &mut self,
        dest_part: usize,
        all_outboxes: &[Vec<Vec<StagedEvent>>],
        uniform_delivery_at: Option<Tick>,
    ) {
        let mut stack_buf: [&[StagedEvent]; MAX_STACK_MERGE] = [&[]; MAX_STACK_MERGE];
        let mut heap_buf: Vec<&[StagedEvent]> = Vec::new();
        let mut count = 0usize;
        if all_outboxes.len() <= MAX_STACK_MERGE {
            for src_outboxes in all_outboxes {
                let slice = src_outboxes[dest_part].as_slice();
                if !slice.is_empty() {
                    stack_buf[count] = slice;
                    count += 1;
                }
            }
        } else {
            heap_buf.reserve(all_outboxes.len());
            for src_outboxes in all_outboxes {
                let slice = src_outboxes[dest_part].as_slice();
                if !slice.is_empty() {
                    heap_buf.push(slice);
                }
            }
            count = heap_buf.len();
        }
        let active: &[&[StagedEvent]] = if all_outboxes.len() <= MAX_STACK_MERGE {
            &stack_buf[..count]
        } else {
            &heap_buf
        };

        if active.is_empty() {
            return;
        }
        if active.len() == 1 {
            let slice = active[0];
            if let Some(delivery_at) = uniform_delivery_at {
                self.wheel.insert_batch_at(
                    delivery_at,
                    slice.iter().map(|s| TaggedEvent {
                        event: s.event,
                        seq: s.seq,
                    }),
                );
            } else {
                for s in slice {
                    self.wheel.insert(
                        s.delivery_at,
                        TaggedEvent {
                            event: s.event,
                            seq: s.seq,
                        },
                    );
                }
            }
            return;
        }

        let merged = KWayMergeIter::from_slices(active);
        if let Some(delivery_at) = uniform_delivery_at {
            self.wheel.insert_batch_at(
                delivery_at,
                merged.map(|s| TaggedEvent {
                    event: s.event,
                    seq: s.seq,
                }),
            );
        } else {
            for s in merged {
                self.wheel.insert(
                    s.delivery_at,
                    TaggedEvent {
                        event: s.event,
                        seq: s.seq,
                    },
                );
            }
        }
    }
}

/// Partition-owned timing-wheel backend with permuted contiguous cell storage.
struct PartitionedBackend {
    plan_hash: u64,
    n_cells: usize,
    n_partitions: usize,
    conn_nrows: usize,
    conn_nnz: usize,
    topology_epoch: u64,
    synced_cells_epoch: u64,
    cell_to_part: Vec<u16>,
    cell_to_local_slot: Vec<u32>,
    partitions: Vec<PartitionState>,
    outboxes: Vec<Vec<Vec<StagedEvent>>>,
    global_fired: Vec<GlobalFired>,
    next_seq: u64,
}

impl PartitionedBackend {
    fn build(
        cells: &[Cell],
        conn: &Csr,
        plan: &PartitionPlan,
        topology_epoch: u64,
        cells_epoch: u64,
    ) -> Self {
        let n_cells = cells.len();
        let n_partitions = plan.n_partitions();
        assert!(
            n_partitions <= u16::MAX as usize,
            "partition count {n_partitions} exceeds u16::MAX"
        );

        let mut cell_to_part = vec![0u16; n_cells];
        let mut cell_to_local_slot = vec![0u32; n_cells];
        for (p, range) in plan.partition_ranges().iter().enumerate() {
            for (local, slot) in range.clone().enumerate() {
                let cell_id = plan.cell_at(slot) as usize;
                cell_to_part[cell_id] = p as u16;
                cell_to_local_slot[cell_id] = local as u32;
            }
        }

        let has_conn = conn.nrows() == n_cells && conn.nrows() > 0;
        let mut partitions = Vec::with_capacity(n_partitions);
        for range in plan.partition_ranges() {
            let local_len = range.len();
            let mut local_cells = Vec::with_capacity(local_len);
            let mut slot_to_cell = Vec::with_capacity(local_len);
            let mut perm_row_ptr = Vec::with_capacity(local_len + 1);
            let mut orig_row_start = Vec::with_capacity(local_len);
            perm_row_ptr.push(0u32);

            let mut total_edges = 0usize;
            for slot in range.clone() {
                let cell_id = plan.cell_at(slot);
                local_cells.push(cells[cell_id as usize].clone());
                slot_to_cell.push(cell_id);
                if has_conn {
                    let row = cell_id as usize;
                    let start = conn.row_ptr[row] as usize;
                    let end = conn.row_ptr[row + 1] as usize;
                    orig_row_start.push(start as u32);
                    total_edges += end - start;
                    perm_row_ptr.push(total_edges as u32);
                } else {
                    orig_row_start.push(0);
                    perm_row_ptr.push(0);
                }
            }

            let mut perm_targets = Vec::with_capacity(total_edges);
            if has_conn {
                for &cell_id in &slot_to_cell {
                    let row = cell_id as usize;
                    let start = conn.row_ptr[row] as usize;
                    let end = conn.row_ptr[row + 1] as usize;
                    for (offset, &post) in conn.col[start..end].iter().enumerate() {
                        let post_idx = post as usize;
                        perm_targets.push(PermTarget {
                            post_local_slot: cell_to_local_slot[post_idx],
                            post_part: cell_to_part[post_idx],
                            branch: ((start + offset) % K) as u8,
                        });
                    }
                }
            }

            partitions.push(PartitionState {
                wheel: PartitionWheel::new(),
                cells: local_cells,
                last_step_charge: vec![0.0; local_len],
                dirty_cell_slots: Vec::with_capacity(local_len.min(256)),
                cell_dirty: vec![0; local_len],
                slot_to_cell,
                perm_row_ptr,
                orig_row_start,
                perm_targets,
                drained: Vec::with_capacity(256),
                fired: Vec::with_capacity(64),
                dispatch: Vec::with_capacity(64),
                seen_gen: vec![0; local_len],
                gen: 0,
                tick_distinct: 0,
                tick_events: 0,
                tick_cell_updates: 0,
                tick_synaptic_deliveries: 0,
            });
        }

        let outbox_cap = if conn.nnz() > 0 {
            (conn.nnz() / (n_partitions * n_partitions * 8)).clamp(64, 4096)
        } else {
            0
        };
        let outboxes = (0..n_partitions)
            .map(|_| {
                (0..n_partitions)
                    .map(|_| Vec::with_capacity(outbox_cap))
                    .collect()
            })
            .collect();

        Self {
            plan_hash: plan.plan_hash(),
            n_cells,
            n_partitions,
            conn_nrows: conn.nrows(),
            conn_nnz: conn.nnz(),
            topology_epoch,
            synced_cells_epoch: cells_epoch,
            cell_to_part,
            cell_to_local_slot,
            partitions,
            outboxes,
            global_fired: Vec::new(),
            next_seq: 0,
        }
    }

    #[inline]
    fn matches(
        &self,
        plan: &PartitionPlan,
        conn: &Csr,
        n_cells: usize,
        topology_epoch: u64,
    ) -> bool {
        self.plan_hash == plan.plan_hash()
            && self.n_cells == n_cells
            && self.n_partitions == plan.n_partitions()
            && self.conn_nrows == conn.nrows()
            && self.conn_nnz == conn.nnz()
            && self.topology_epoch == topology_epoch
    }

    #[inline]
    fn has_queued_events(&self) -> bool {
        self.partitions.iter().any(|p| !p.wheel.is_empty())
    }

    fn clear_wheels(&mut self) {
        for part in &mut self.partitions {
            part.wheel.clear();
        }
    }

    fn sync_cells_from(&mut self, cells: &[Cell], cells_epoch: u64) {
        if self.synced_cells_epoch == cells_epoch {
            return;
        }
        for part in &mut self.partitions {
            for (dst, &cell_id) in part.cells.iter_mut().zip(part.slot_to_cell.iter()) {
                *dst = cells[cell_id as usize].clone();
            }
            for slot in part.dirty_cell_slots.drain(..) {
                part.cell_dirty[slot as usize] = 0;
            }
        }
        self.synced_cells_epoch = cells_epoch;
    }

    fn ingest_main_queue(&mut self, queue: &mut TimingWheel) {
        while let Some((at, ev)) = queue.pop_earliest() {
            let (cell, branch, amount, forced) = decode_event(ev);
            let idx = cell as usize;
            let part = self.cell_to_part[idx] as usize;
            let local_slot = self.cell_to_local_slot[idx];
            let seq = self.next_seq;
            self.next_seq = self
                .next_seq
                .checked_add(1)
                .expect("partitioned event sequence overflow");
            let local_ev = encode_event(local_slot, branch, amount, forced);
            self.partitions[part].wheel.insert(
                at,
                TaggedEvent {
                    event: local_ev,
                    seq,
                },
            );
        }
    }
}

/// Event-driven substrate engine.
pub struct Engine {
    cells: Vec<Cell>,
    /// Synapse storage (plasticity rules live in L5).
    pub syn: Synapses,
    /// Directed sparse connectivity: row = presynaptic cell, col = postsynaptic cell.
    ///
    /// Topology is owned here so L4 (`project` / `associate`) can read and update
    /// edges without a second world object. Generation lives in `binn-areas::wire`.
    pub conn: Csr,
    /// Reverse adjacency (CSC) over `conn` for O(fan-in) postsynaptic lookup.
    /// Edge indices point into CSR nnz / synapse / `edge_w` order.
    pub conn_rev: Csc,
    /// Per-edge weights aligned with [`Csr::col`] / `conn.nnz()` order.
    pub edge_w: Vec<f32>,
    queue: TimingWheel,
    /// Current simulation time (last processed event tick, or `step_until` target).
    t: Tick,
    spikes: SpikeLog,
    /// Charge delivered to each cell during the most recent bounded step.
    last_step_charge: Vec<f32>,
    /// Cells whose `last_step_charge` became non-zero during the current step,
    /// so resetting `last_step_charge` is O(D) instead of an O(n) memset.
    dirty_charge_cells: Vec<CellId>,
    /// Cells touched since the last [`Self::reset_state`] (`O(D)` lazy reset).
    dirty_cells: Vec<CellId>,
    /// Deduplication flags (`0` = guaranteed at rest, `1` = queued in `dirty_cells`).
    cell_dirty: Vec<u8>,
    /// Armed lazily on the first [`Self::reset_state`] so one-shot engines pay
    /// zero `cell_dirty` allocation or per-delivery dirty-list overhead.
    dirty_cells_armed: bool,
    /// Lazily constructed partition-owned timing-wheel backend.
    partitioned: Option<PartitionedBackend>,
    /// Monotonic counter bumped on connectivity / cell-count mutations.
    topology_epoch: u64,
    /// Monotonic counter bumped when `self.cells` is mutated outside the
    /// partitioned backend.
    cells_epoch: u64,
    /// Cumulative work counters since construction / [`Self::reset_work`].
    work: EngineWorkCounters,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Empty engine at tick 0.
    pub fn new() -> Self {
        Self {
            cells: Vec::new(),
            syn: Synapses::new(),
            conn: Csr::empty(0),
            conn_rev: Csc::empty(0),
            edge_w: Vec::new(),
            queue: TimingWheel::new(),
            t: 0,
            spikes: SpikeLog::new(),
            last_step_charge: Vec::new(),
            dirty_charge_cells: Vec::new(),
            dirty_cells: Vec::new(),
            cell_dirty: Vec::new(),
            dirty_cells_armed: false,
            partitioned: None,
            topology_epoch: 0,
            cells_epoch: 0,
            work: EngineWorkCounters::default(),
        }
    }

    /// Engine with `n` default-parameter cells.
    pub fn with_cells(n: usize) -> Self {
        let mut eng = Self::new();
        eng.cells.resize_with(n, Cell::default_params);
        eng.last_step_charge.resize(n, 0.0);
        eng.conn = Csr::empty(n);
        eng.conn_rev = Csc::empty(n);
        eng.edge_w.clear();
        eng
    }

    /// Install directed connectivity and per-edge weights.
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != conn.nnz()`, if `conn.nrows()` is neither `0`
    /// nor `num_cells()`, or if any column index is out of range.
    pub fn set_connectivity(&mut self, conn: Csr, weights: Vec<f32>) {
        assert_eq!(
            weights.len(),
            conn.nnz(),
            "edge weights must align with CSR nnz ({} vs {})",
            weights.len(),
            conn.nnz()
        );
        let n = self.cells.len();
        assert!(
            conn.nrows() == n || (conn.nrows() == 0 && n == 0),
            "connectivity nrows ({}) must equal num_cells ({n})",
            conn.nrows()
        );
        for &c in &conn.col {
            assert!(
                (c as usize) < n,
                "connectivity column {c} out of range (n={n})"
            );
        }
        self.conn_rev = Csc::from_csr(&conn);
        self.conn = conn;
        self.edge_w = weights;
        // Keep synapse table (eligibility storage) aligned with CSR nnz order.
        self.syn.rebuild_from_weights(&self.edge_w, 1);
        self.flush_partitioned_queue_to_main();
        self.partitioned = None;
        self.topology_epoch = self.topology_epoch.wrapping_add(1);
    }

    /// Install connectivity with unit weights on every edge.
    pub fn set_connectivity_unit(&mut self, conn: Csr) {
        let w = vec![1.0f32; conn.nnz()];
        self.set_connectivity(conn, w);
    }

    /// Potentiate one existing CSR edge while keeping both weight views aligned.
    pub fn potentiate_edge(&mut self, edge: usize, delta: f32) {
        assert!(edge < self.edge_w.len(), "edge index out of range");
        assert!(delta.is_finite(), "weight delta must be finite");
        self.edge_w[edge] += delta;
        self.syn.set_weight_keeping_delay(edge, self.edge_w[edge]);
    }

    /// Largest installed synaptic delay, or zero when disconnected.
    #[inline]
    pub fn max_synaptic_delay(&self) -> Tick {
        self.syn.max_delay()
    }

    /// Close a bounded externally inhibited cycle and discard later activity.
    ///
    /// Assembly projection uses this after its measurement window. General
    /// simulations should normally retain pending events and not call it.
    pub fn close_inhibited_cycle(&mut self) {
        self.queue.clear();
        if let Some(ref mut backend) = self.partitioned {
            backend.clear_wheels();
        }
    }

    #[inline]
    fn clear_last_step_charge(&mut self) {
        if self.dirty_charge_cells.len() > self.last_step_charge.len() / 2 {
            self.last_step_charge.fill(0.0);
            self.dirty_charge_cells.clear();
        } else {
            for cell in self.dirty_charge_cells.drain(..) {
                self.last_step_charge[cell as usize] = 0.0;
            }
        }
    }

    #[inline]
    fn add_step_charge(&mut self, cell: CellId, amount: f32) {
        let next = self.last_step_charge[cell as usize] + amount;
        self.set_step_charge(cell, next);
    }

    #[inline]
    fn set_step_charge(&mut self, cell: CellId, next: f32) {
        let slot = &mut self.last_step_charge[cell as usize];
        let prev = *slot;
        *slot = next;
        if prev.to_bits() == 0 && next.to_bits() != 0 {
            self.dirty_charge_cells.push(cell);
        }
    }

    /// Current simulation time.
    #[inline]
    pub fn time(&self) -> Tick {
        self.t
    }

    /// Number of cells.
    #[inline]
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// Borrow cell table.
    #[inline]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Borrow cell `id`.
    #[inline]
    pub fn cell(&self, id: CellId) -> &Cell {
        &self.cells[id as usize]
    }

    #[inline]
    fn mark_cell_dirty(&mut self, cell: CellId) {
        if !self.dirty_cells_armed {
            return;
        }
        let flag = &mut self.cell_dirty[cell as usize];
        if *flag == 0 {
            *flag = 1;
            self.dirty_cells.push(cell);
        }
    }

    /// Mutably borrow cell `id` (does not advance time).
    #[inline]
    pub fn cell_mut(&mut self, id: CellId) -> &mut Cell {
        self.mark_cell_dirty(id);
        self.cells_epoch = self.cells_epoch.wrapping_add(1);
        &mut self.cells[id as usize]
    }

    /// Append a cell; returns its id.
    pub fn push_cell(&mut self, cell: Cell) -> CellId {
        let id = self.cells.len() as CellId;
        let dirty = !cell.is_at_rest();
        self.cells.push(cell);
        self.last_step_charge.push(0.0);
        if self.dirty_cells_armed {
            self.cell_dirty.push(u8::from(dirty));
            if dirty {
                self.dirty_cells.push(id);
            }
        }
        self.flush_partitioned_queue_to_main();
        self.partitioned = None;
        self.topology_epoch = self.topology_epoch.wrapping_add(1);
        self.cells_epoch = self.cells_epoch.wrapping_add(1);
        id
    }

    /// Schedule an external inject onto `cell` / `branch` at tick `at`.
    ///
    /// # Panics
    ///
    /// Panics if `at < self.time()`, `cell` is out of range, or `branch >= K`.
    pub fn inject(&mut self, cell: CellId, branch: u8, at: Tick) {
        self.inject_weighted(cell, branch, at, INJECT_WEIGHT);
    }

    /// Schedule a finite weighted voltage impulse.
    pub fn inject_weighted(&mut self, cell: CellId, branch: u8, at: Tick, amount: f32) {
        assert!(
            at >= self.t,
            "inject requires at >= engine time (at={at}, t={})",
            self.t
        );
        assert!(
            (cell as usize) < self.cells.len(),
            "cell id {cell} out of range (n={})",
            self.cells.len()
        );
        assert!(
            (branch as usize) < K,
            "branch index {branch} out of range (K={K})"
        );
        assert!(amount.is_finite(), "inject amount must be finite");
        self.queue
            .insert(at, encode_event(cell, branch, amount, false));
    }

    /// Explicitly activate a cell at `at` (Assembly-Calculus `fire` primitive).
    /// The emitted spike propagates through ordinary weighted synapses.
    pub fn force_spike(&mut self, cell: CellId, at: Tick) {
        assert!(at >= self.t, "force_spike requires at >= engine time");
        assert!((cell as usize) < self.cells.len(), "cell id out of range");
        self.queue.insert(at, encode_event(cell, 0, 0.0, true));
    }

    /// Advance simulation until tick `until` (inclusive upper bound on events).
    ///
    /// Processes every queued event with `at <= until` in tick order (insertion
    /// order for ties). Returns the spikes produced during this call; the full
    /// train is available via [`spikes`](Self::spikes).
    pub fn step_until(&mut self, until: Tick) -> SpikeLog {
        assert!(
            until >= self.t,
            "step_until requires until >= engine time (until={until}, t={})",
            self.t
        );

        if self.partitioned.is_some() {
            self.flush_partitioned_queue_to_main();
        }

        let mut produced = SpikeLog::new();
        self.clear_last_step_charge();

        while self
            .queue
            .peek_earliest_tick()
            .is_some_and(|at| at <= until)
        {
            let (at, ev) = self
                .queue
                .pop_earliest()
                .expect("peek reported a queued event");
            self.t = at;
            let (cell, branch, amount, forced) = decode_event(ev);
            self.work.cell_updates = self.work.cell_updates.saturating_add(1);
            if !forced {
                self.work.synaptic_deliveries = self.work.synaptic_deliveries.saturating_add(1);
            }
            self.deliver(cell, branch, amount, forced, at, &mut produced);
        }

        self.cells_epoch = self.cells_epoch.wrapping_add(1);
        self.t = until;
        produced
    }

    /// Flush any pending events stored in partition-owned wheels back into the
    /// single sequential `self.queue` in exact `(tick, seq)` FIFO order.
    fn flush_partitioned_queue_to_main(&mut self) {
        let Some(ref mut backend) = self.partitioned else {
            return;
        };
        if !backend.has_queued_events() {
            return;
        }
        let mut pending: Vec<(Tick, u64, Event)> = Vec::new();
        for part in &mut backend.partitions {
            while let Some((at, tagged)) = part.wheel.pop_earliest() {
                let (local_slot, branch, amount, forced) = decode_event(tagged.event);
                let cell_id = part.slot_to_cell[local_slot as usize];
                pending.push((
                    at,
                    tagged.seq,
                    encode_event(cell_id, branch, amount, forced),
                ));
            }
        }
        pending.sort_unstable_by_key(|&(at, seq, _)| (at, seq));
        if self.queue.is_empty() {
            for (at, _, ev) in pending {
                self.queue.insert(at, ev);
            }
        } else {
            let mut existing = Vec::new();
            while let Some((at, ev)) = self.queue.pop_earliest() {
                existing.push((at, ev));
            }
            for (at, _, ev) in pending {
                self.queue.insert(at, ev);
            }
            for (at, ev) in existing {
                self.queue.insert(at, ev);
            }
        }
    }

    /// Pre-build (or refresh) the partition-owned timing-wheel backend for
    /// `plan` and migrate any queued events into partition wheels.
    ///
    /// Calling this before timed [`Self::step_until_partitioned`] loops avoids
    /// one-time CSR/cell permutation setup inside the hot step path.
    pub fn prepare_partitioned(&mut self, plan: &PartitionPlan) {
        assert_eq!(
            plan.n_cells(),
            self.cells.len(),
            "partition plan must cover every cell"
        );
        let needs_rebuild = match &self.partitioned {
            Some(backend) => {
                !backend.matches(plan, &self.conn, self.cells.len(), self.topology_epoch)
            }
            None => true,
        };
        if needs_rebuild {
            self.flush_partitioned_queue_to_main();
            let backend = PartitionedBackend::build(
                &self.cells,
                &self.conn,
                plan,
                self.topology_epoch,
                self.cells_epoch,
            );
            self.partitioned = Some(backend);
        }
        let backend = self
            .partitioned
            .as_mut()
            .expect("partitioned backend initialized");
        backend.sync_cells_from(&self.cells, self.cells_epoch);
        backend.ingest_main_queue(&mut self.queue);
    }

    /// Deterministic graph-partitioned delta stepping (U18 / F1).
    ///
    /// All events at the same tick are drained as one delta bucket, grouped by
    /// target cell. Wide buckets (`>= PARALLEL_CELL_THRESHOLD` distinct cells)
    /// integrate in parallel; thin buckets stay sequential in-place to avoid
    /// rayon overhead. Spike logging and fan-out remain FIFO-ordered so the
    /// observable result matches [`Self::step_until`].
    pub fn step_until_partitioned(&mut self, until: Tick, plan: &PartitionPlan) -> SpikeLog {
        self.step_until_partitioned_profiled(until, plan).0
    }

    /// Same as [`Self::step_until_partitioned`], plus an F1 [`ParallelismProfile`].
    pub fn step_until_partitioned_profiled(
        &mut self,
        until: Tick,
        plan: &PartitionPlan,
    ) -> (SpikeLog, ParallelismProfile) {
        self.step_until_partitioned_threshold(until, plan, PARALLEL_CELL_THRESHOLD)
    }

    /// Partitioned step with an explicit parallel-width threshold (F1 benches).
    ///
    /// Pass `threshold = 0` or `1` to force the rayon path on every non-empty
    /// bucket (legacy always-parallel behavior). Observables still match
    /// [`Self::step_until`] when the plan covers all cells.
    pub fn step_until_partitioned_threshold(
        &mut self,
        until: Tick,
        plan: &PartitionPlan,
        parallel_threshold: usize,
    ) -> (SpikeLog, ParallelismProfile) {
        assert!(
            until >= self.t,
            "step_until_partitioned requires until >= engine time"
        );
        assert_eq!(
            plan.n_cells(),
            self.cells.len(),
            "partition plan must cover every cell"
        );

        let mut produced = SpikeLog::new();
        let mut profile = ParallelismProfile::default();
        self.clear_last_step_charge();

        if self.cells.is_empty() {
            self.t = until;
            return (produced, profile);
        }

        self.prepare_partitioned(plan);
        let mut backend = self
            .partitioned
            .take()
            .expect("prepare_partitioned initialized backend");

        let n_parts = backend.n_partitions;
        let has_conn = self.conn.nrows() > 0;
        let phase2_par_threshold = if parallel_threshold <= 1 {
            1
        } else {
            parallel_threshold.max(128)
        };
        let fanout_par_threshold = if parallel_threshold <= 1 {
            1
        } else {
            parallel_threshold.saturating_mul(64)
        };

        loop {
            // Phase 1: global earliest tick across all P partition wheels in O(P).
            let mut min_tick = u64::MAX;
            let mut active_parts = 0usize;
            let mut events_hint = 0usize;
            for part in &backend.partitions {
                if let Some(t) = part.wheel.peek_earliest_tick() {
                    if t < min_tick {
                        min_tick = t;
                        active_parts = 1;
                        events_hint = part.wheel.peek_earliest_len_hint();
                    } else if t == min_tick {
                        active_parts += 1;
                        events_hint =
                            events_hint.saturating_add(part.wheel.peek_earliest_len_hint());
                    }
                }
            }
            if min_tick > until {
                break;
            }
            self.t = min_tick;

            // Phase 2: drain wheels[p], decode events, integrate contiguous
            // `&mut cells[range_p]` in place, and collect local fired spikes.
            let run_phase2_par = active_parts > 1
                && (parallel_threshold <= 1 || events_hint >= phase2_par_threshold);
            if run_phase2_par {
                backend
                    .partitions
                    .par_iter_mut()
                    .for_each(|part| part.process_tick(min_tick));
            } else {
                for part in &mut backend.partitions {
                    part.process_tick(min_tick);
                }
            }

            let mut total_distinct = 0usize;
            let mut total_events = 0usize;
            let mut firing_parts = 0usize;
            backend.global_fired.clear();
            for (p, part) in backend.partitions.iter_mut().enumerate() {
                total_distinct += part.tick_distinct;
                total_events += part.tick_events;
                self.work.cell_updates = self
                    .work
                    .cell_updates
                    .saturating_add(part.tick_cell_updates);
                self.work.synaptic_deliveries = self
                    .work
                    .synaptic_deliveries
                    .saturating_add(part.tick_synaptic_deliveries);
                part.dispatch.clear();
                if !part.fired.is_empty() {
                    firing_parts += 1;
                    let src_part = p as u16;
                    for &f in &part.fired {
                        backend.global_fired.push(GlobalFired {
                            seq: f.seq,
                            src_part,
                            cell: f.cell,
                            local_slot: f.local_slot,
                        });
                    }
                }
            }
            profile.record_bucket(total_distinct, total_events);

            if backend.global_fired.is_empty() {
                continue;
            }

            // Phase 3: merge fired spikes in deterministic global FIFO order,
            // log into `self.spikes`, and assign each spike's global edge-sequence base.
            if firing_parts > 1 {
                backend.global_fired.sort_unstable_by_key(|f| f.seq);
            }
            let mut total_fanout_edges = 0usize;
            for &f in &backend.global_fired {
                self.work.source_spikes = self.work.source_spikes.saturating_add(1);
                self.spikes.push(min_tick, f.cell);
                produced.push(min_tick, f.cell);
                if has_conn {
                    let part = &mut backend.partitions[f.src_part as usize];
                    let deg = part.row_len(f.local_slot);
                    if deg > 0 {
                        let seq_base = backend.next_seq;
                        backend.next_seq = backend
                            .next_seq
                            .checked_add(deg as u64)
                            .expect("partitioned event sequence overflow");
                        part.dispatch.push(FiredDispatch {
                            local_slot: f.local_slot,
                            seq_base,
                        });
                        total_fanout_edges += deg;
                    }
                }
            }

            if !has_conn || total_fanout_edges == 0 {
                continue;
            }

            assert_eq!(
                self.syn.len(),
                self.conn.nnz(),
                "synapses must align with CSR"
            );

            // Phase 4a: stage CSR fan-out into per-destination-partition outboxes.
            let (mode, uniform_delivery_at) = if let Some(d) = self.syn.uniform_delay() {
                let delivery_at = min_tick.checked_add(d).expect("synaptic delay overflow");
                if self.syn.is_edge_w_synced() && self.edge_w.len() == self.syn.len() {
                    (
                        FanOutMode::UniformSynced {
                            delivery_at,
                            edge_w: &self.edge_w,
                        },
                        Some(delivery_at),
                    )
                } else {
                    (
                        FanOutMode::UniformUnsynced {
                            delivery_at,
                            syns: self.syn.as_slice(),
                        },
                        Some(delivery_at),
                    )
                }
            } else {
                (
                    FanOutMode::Heterogeneous {
                        tick: min_tick,
                        syns: self.syn.as_slice(),
                    },
                    None,
                )
            };

            let run_stage_par = firing_parts > 1 && total_fanout_edges >= fanout_par_threshold;
            if run_stage_par {
                backend
                    .partitions
                    .par_iter()
                    .zip(backend.outboxes.par_iter_mut())
                    .for_each(|(part, outboxes_p)| part.stage_fan_out(outboxes_p, mode));
            } else {
                for (part, outboxes_p) in backend.partitions.iter().zip(backend.outboxes.iter_mut())
                {
                    part.stage_fan_out(outboxes_p, mode);
                }
            }

            // Phase 4b: merge incoming outboxes in `(global_ordinal, edge_offset)`
            // (`seq`) order and insert into each destination partition's wheel.
            let run_insert_par = n_parts > 1 && total_fanout_edges >= fanout_par_threshold;
            let all_outboxes = &backend.outboxes;
            if run_insert_par {
                backend
                    .partitions
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(q, part)| {
                        part.merge_and_insert_outboxes(q, all_outboxes, uniform_delivery_at);
                    });
            } else {
                for (q, part) in backend.partitions.iter_mut().enumerate() {
                    part.merge_and_insert_outboxes(q, all_outboxes, uniform_delivery_at);
                }
            }
        }

        // Sync modified cells and last_step_charge back to Engine's canonical
        // external-CellId storage while keeping `backend.partitions[p].cells` warm.
        for part in &mut backend.partitions {
            for local_slot in part.dirty_cell_slots.drain(..) {
                let idx = local_slot as usize;
                part.cell_dirty[idx] = 0;
                let cell_id = part.slot_to_cell[idx];
                self.cells[cell_id as usize] = part.cells[idx].clone();
                self.mark_cell_dirty(cell_id);
                let charge = part.last_step_charge[idx];
                if charge.to_bits() != 0 {
                    part.last_step_charge[idx] = 0.0;
                    self.set_step_charge(cell_id, charge);
                }
            }
        }
        backend.synced_cells_epoch = self.cells_epoch;
        self.partitioned = Some(backend);
        self.t = until;
        (produced, profile)
    }

    /// Full recorded spike train.
    #[inline]
    pub fn spikes(&self) -> &SpikeLog {
        &self.spikes
    }

    /// Split-borrow the immutable spike log and connectivity matrices alongside
    /// mutable synapse storage so L5 plasticity (`ThreeFactor::absorb_spikes`)
    /// can walk chronological engine spikes with zero intermediate `Vec` copies.
    #[inline]
    pub fn spikes_and_topology_with_syn_mut(&mut self) -> (&SpikeLog, &Csr, &Csc, &mut Synapses) {
        (&self.spikes, &self.conn, &self.conn_rev, &mut self.syn)
    }

    /// Cumulative work counters (source spikes, deliveries, cell updates).
    #[inline]
    pub fn work(&self) -> EngineWorkCounters {
        self.work
    }

    /// Zero the work counters (does not clear spikes or connectivity).
    #[inline]
    pub fn reset_work(&mut self) {
        self.work = EngineWorkCounters::default();
    }

    /// Completely reset all cell states, clear event queue and spike log, and reset tick to 0.
    pub fn reset_state(&mut self) {
        if !self.dirty_cells_armed {
            for c in &mut self.cells {
                c.reset();
            }
            self.cell_dirty.clear();
            self.cell_dirty.resize(self.cells.len(), 0);
            self.dirty_cells.clear();
            self.dirty_cells.reserve(self.cells.len().min(1_024));
            self.dirty_cells_armed = true;
        } else if self.dirty_cells.len() > self.cells.len() / 2 {
            for c in &mut self.cells {
                c.reset();
            }
            for id in self.dirty_cells.drain(..) {
                self.cell_dirty[id as usize] = 0;
            }
        } else {
            for id in self.dirty_cells.drain(..) {
                let idx = id as usize;
                self.cell_dirty[idx] = 0;
                self.cells[idx].reset();
            }
        }
        self.queue.clear();
        if let Some(ref mut backend) = self.partitioned {
            backend.clear_wheels();
            backend.next_seq = 0;
        }
        self.cells_epoch = self.cells_epoch.wrapping_add(1);
        self.spikes.clear();
        self.clear_last_step_charge();
        self.t = 0;
    }

    /// Charge delivered to `cell` during the most recent bounded step.
    #[inline]
    pub fn last_step_charge(&self, cell: CellId) -> f32 {
        self.last_step_charge[cell as usize]
    }

    fn deliver(
        &mut self,
        cell: CellId,
        branch: u8,
        amount: f32,
        forced: bool,
        at: Tick,
        produced: &mut SpikeLog,
    ) {
        self.mark_cell_dirty(cell);
        let fired = {
            let c = &mut self.cells[cell as usize];
            c.advance_to(at);
            if forced {
                c.v = c.theta;
                c.try_fire()
            } else {
                let res = c.deposit(branch, amount);
                self.add_step_charge(cell, amount);
                res
            }
        };

        if fired {
            self.work.source_spikes = self.work.source_spikes.saturating_add(1);
            self.spikes.push(at, cell);
            produced.push(at, cell);
            self.schedule_fan_out(cell, at);
        }
    }

    fn schedule_fan_out(&mut self, pre: CellId, at: Tick) {
        if self.conn.nrows() == 0 {
            return;
        }
        let row = pre as usize;
        let start = self.conn.row_ptr[row] as usize;
        let end = self.conn.row_ptr[row + 1] as usize;
        assert_eq!(
            self.syn.len(),
            self.conn.nnz(),
            "synapses must align with CSR"
        );

        // Take both spans as slices once, so the per-edge bounds check and the
        // `Option` branch from `self.syn.get(edge).expect(..)` collapse into a
        // single check here. The `assert_eq!` above already guarantees
        // `end <= syn.len()`.
        //
        // Note this still strides the 32-byte AoS `Synapse` to read 12 bytes of
        // payload (`weight`, `delay`) — 2 synapses per cache line instead of 5.
        // `edge_w` already holds the weights in SoA form; splitting `delay` out
        // too would let this loop stream two dense arrays. Left for a measured
        // pass, see results/PERF_AUDIT_2026-08-02.md §5.
        let cols = &self.conn.col[start..end];
        if let Some(d) = self.syn.uniform_delay() {
            let delivery_at = at.checked_add(d).expect("synaptic delay overflow");
            if self.syn.is_edge_w_synced() && self.edge_w.len() == self.syn.len() {
                let weights = &self.edge_w[start..end];
                debug_assert!(
                    weights
                        .iter()
                        .zip(&self.syn.as_slice()[start..end])
                        .all(|(w, s)| w.to_bits() == s.weight.to_bits()),
                    "Engine::edge_w diverged from Synapses while marked synced"
                );
                self.queue.insert_batch_at(
                    delivery_at,
                    cols.iter()
                        .zip(weights.iter())
                        .enumerate()
                        .filter(|&(_, (_, &weight))| weight != 0.0)
                        .map(|(offset, (&post, &weight))| {
                            let branch = ((start + offset) % K) as u8;
                            encode_event(post, branch, weight, false)
                        }),
                );
            } else {
                let syns = &self.syn.as_slice()[start..end];
                self.queue.insert_batch_at(
                    delivery_at,
                    cols.iter()
                        .zip(syns.iter())
                        .enumerate()
                        .filter(|&(_, (_, syn))| syn.weight != 0.0)
                        .map(|(offset, (&post, syn))| {
                            let branch = ((start + offset) % K) as u8;
                            encode_event(post, branch, syn.weight, false)
                        }),
                );
            }
        } else {
            let syns = &self.syn.as_slice()[start..end];
            for (offset, (&post, syn)) in cols.iter().zip(syns.iter()).enumerate() {
                if syn.weight == 0.0 {
                    continue;
                }
                let delivery_at = at.checked_add(syn.delay).expect("synaptic delay overflow");
                let branch = ((start + offset) % K) as u8;
                self.queue
                    .insert(delivery_at, encode_event(post, branch, syn.weight, false));
            }
        }
    }
}

/// Pack `(cell, branch)` into a wheel [`Event`].
#[inline]
fn encode_event(cell: CellId, branch: u8, amount: f32, forced: bool) -> Event {
    const FORCE_BIT: u64 = 1 << 63;
    let id = ((cell as u64) << 8) | u64::from(branch) | if forced { FORCE_BIT } else { 0 };
    Event::with_amount(id, amount)
}

/// Unpack a wheel [`Event`] into `(cell, branch)`.
#[inline]
fn decode_event(ev: Event) -> (CellId, u8, f32, bool) {
    const FORCE_BIT: u64 = 1 << 63;
    let forced = ev.id & FORCE_BIT != 0;
    let cell = ((ev.id & !FORCE_BIT) >> 8) as CellId;
    let branch = (ev.id & 0xff) as u8;
    (cell, branch, ev.amount(), forced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::{analytic_lif, THETA_REST};
    use binn_core::Rng;

    #[test]
    fn analytic_membrane_via_engine_touch() {
        // Uncoupled dendrite: tonic branch current → analytic LIF on v_dend.
        let tau = 10.0f32;
        let i = 0.5f32;
        let mut eng = Engine::new();
        let mut cell = Cell::new(tau);
        cell.g_c = 0.0;
        cell.set_branch_current(0, i);
        let id = eng.push_cell(cell);

        eng.cell_mut(id).advance_to(100);
        let expected = analytic_lif(0.0, i, tau, 100.0);
        assert!((eng.cell(id).v_dend[0] - expected).abs() <= 1e-5);
        assert!(eng.cell(id).v.abs() <= 1e-5);
    }

    #[test]
    fn inject_and_step_produces_spike() {
        let mut eng = Engine::with_cells(1);
        // v=0, theta=1, inject weight=1 ⇒ spike
        eng.inject(0, 0, 5);
        let produced = eng.step_until(10);
        assert_eq!(produced.len(), 1);
        assert_eq!(produced.as_slice()[0].t, 5);
        assert_eq!(produced.as_slice()[0].cell, 0);
        assert_eq!(eng.spikes().len(), 1);
        assert!(eng.cell(0).theta > THETA_REST);
        assert_eq!(eng.time(), 10);
    }

    #[test]
    fn step_until_leaves_future_events() {
        let mut eng = Engine::with_cells(1);
        eng.inject(0, 0, 5);
        eng.inject_weighted(0, 0, 50, 2.0);
        let p1 = eng.step_until(10);
        assert_eq!(p1.len(), 1);
        assert_eq!(eng.spikes().len(), 1);
        let p2 = eng.step_until(60);
        assert_eq!(p2.len(), 1);
        assert_eq!(eng.spikes().len(), 2);
        assert_eq!(eng.spikes().as_slice()[1].t, 50);
    }

    #[test]
    fn partial_step_allows_intermediate_injection_with_multiple_future_events() {
        let mut eng = Engine::with_cells(1);
        eng.inject(0, 0, 100);
        eng.inject(0, 0, 200);
        assert!(eng.step_until(50).is_empty());
        eng.inject(0, 0, 75);
        let produced = eng.step_until(80);
        assert_eq!(produced.as_slice()[0].t, 75);
    }

    #[test]
    fn spike_propagates_with_weight_and_delay() {
        let mut eng = Engine::with_cells(2);
        let conn = Csr::from_adjacency(&[vec![1], vec![]]);
        eng.set_connectivity(conn, vec![1.0]);
        eng.force_spike(0, 5);
        let produced = eng.step_until(6);
        let observed: Vec<(Tick, CellId)> = produced.iter().map(|s| (s.t, s.cell)).collect();
        assert_eq!(observed, vec![(5, 0), (6, 1)]);
        assert_eq!(eng.last_step_charge(1), 1.0);
    }

    /// U05 / G0: weighted spikes propagate across a 2→3-cell chain at exact delays.
    ///
    /// Topology `0 → 1 → 2` with distinct synaptic delays (2 and 3 ticks). Force
    /// spike cell 0 at t=5 ⇒ cell 1 at t=7, cell 2 at t=10.
    #[test]
    fn spike_propagates_across_three_cell_delayed_network() {
        let mut eng = Engine::with_cells(3);
        let conn = Csr::from_adjacency(&[vec![1], vec![2], vec![]]);
        eng.set_connectivity(conn, vec![1.0, 1.0]);
        eng.syn.get_mut(0).expect("0→1 synapse").delay = 2;
        eng.syn.get_mut(1).expect("1→2 synapse").delay = 3;

        eng.force_spike(0, 5);
        let produced = eng.step_until(20);
        let observed: Vec<(Tick, CellId)> = produced.iter().map(|s| (s.t, s.cell)).collect();
        assert_eq!(
            observed,
            vec![(5, 0), (7, 1), (10, 2)],
            "2→3-cell chain must fire at exact cumulative delays"
        );
        assert_eq!(eng.last_step_charge(2), 1.0);
    }

    #[test]
    fn equal_tick_events_follow_insertion_order() {
        let mut eng = Engine::with_cells(3);
        eng.inject(2, 0, 10);
        eng.inject(0, 0, 10);
        eng.inject(1, 0, 10);
        let produced = eng.step_until(10);
        let cells: Vec<CellId> = produced.iter().map(|s| s.cell).collect();
        assert_eq!(cells, vec![2, 0, 1]);
    }

    /// GC3 / G0: same seed ⇒ identical spike train.
    fn spike_train_for_seed(seed: u64) -> SpikeLog {
        let mut rng = Rng::new(seed);
        let n_cells = 8usize;
        let mut eng = Engine::with_cells(n_cells);
        let mut t: Tick = 0;
        for _ in 0..64 {
            t = t.saturating_add(1 + rng.gen_index(4) as Tick);
            let cell = rng.gen_index(n_cells) as CellId;
            let branch = rng.gen_index(K) as u8;
            eng.inject(cell, branch, t);
        }
        eng.step_until(t.saturating_add(1));
        eng.spikes().clone()
    }

    #[test]
    fn seed_identical_spike_train() {
        let seed = 0xB177_C0DE_0000_0005;
        let a = spike_train_for_seed(seed);
        let b = spike_train_for_seed(seed);
        assert_eq!(a, b, "same seed must yield identical spike trains");
        assert!(
            !a.is_empty(),
            "expected a non-empty spike train for determinism coverage"
        );

        let other = spike_train_for_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
        // Different seed almost surely differs; if equal, still determinism holds.
        let _ = other;
    }

    #[test]
    fn different_seeds_diverge() {
        let a = spike_train_for_seed(1);
        let b = spike_train_for_seed(2);
        assert_ne!(a, b);
    }

    /// F1: wide same-tick buckets take the rayon path and still match sequential.
    #[test]
    fn wide_tick_partitioned_matches_sequential() {
        use crate::parallel::{PartitionPlan, PARALLEL_CELL_THRESHOLD};

        let n = PARALLEL_CELL_THRESHOLD * 2;
        let rows: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
        let conn = Csr::from_adjacency(&rows);
        let mut sequential = Engine::with_cells(n);
        sequential.set_connectivity_unit(conn.clone());
        let mut parallel = Engine::with_cells(n);
        parallel.set_connectivity_unit(conn.clone());
        for cell in 0..n as u32 {
            sequential.force_spike(cell, 5);
            parallel.force_spike(cell, 5);
        }
        let expected = sequential.step_until(5);
        let plan = PartitionPlan::degree_balanced(&conn, 4);
        let (observed, profile) = parallel.step_until_partitioned_profiled(5, &plan);
        assert_eq!(observed, expected);
        assert_eq!(parallel.work(), sequential.work());
        assert_eq!(profile.parallel_ticks, 1);
        assert_eq!(profile.max_width, n);
        assert!(profile.width_headroom() >= 1.0 - 1e-12);
    }

    #[test]
    fn mixed_thin_wide_and_cancelling_charges_match_sequential_bit_exact() {
        use crate::parallel::PartitionPlan;

        let n = 24usize;
        let rows: Vec<Vec<u32>> = (0..n)
            .map(|r| vec![((r + 1) % n) as u32, ((r + 5) % n) as u32])
            .collect();
        let conn = Csr::from_adjacency(&rows);
        let weights = vec![0.35_f32; conn.nnz()];
        let plan = PartitionPlan::degree_balanced(&conn, 4);

        let mut seq = Engine::with_cells(n);
        seq.set_connectivity(conn.clone(), weights.clone());
        let mut par_adapt = Engine::with_cells(n);
        par_adapt.set_connectivity(conn.clone(), weights.clone());
        let mut par_always = Engine::with_cells(n);
        par_always.set_connectivity(conn, weights);

        let mut rng = Rng::new(0xE176_17E5_2026);
        for round in 0..3u64 {
            let base = round * 20;
            // Cancelling deposits (+0.5 then -0.5) followed by +0.25 on same cell.
            for eng in [&mut seq, &mut par_adapt, &mut par_always] {
                eng.inject_weighted(3, 0, base + 1, 0.5);
                eng.inject_weighted(3, 0, base + 1, -0.5);
                eng.inject_weighted(3, 1, base + 2, 0.25);
            }
            // Interleaved multi-event thin tick (base + 4) and wide burst (base + 6).
            for i in 0..5usize {
                let c = (i % 3) as CellId;
                let w = 0.4 + 0.1 * (i as f32);
                for eng in [&mut seq, &mut par_adapt, &mut par_always] {
                    eng.inject_weighted(c, (i % K) as u8, base + 4, w);
                }
            }
            for i in 0..18usize {
                let c = ((i * 7) % n) as CellId;
                let w = 0.6 + 0.05 * ((i % 4) as f32);
                for eng in [&mut seq, &mut par_adapt, &mut par_always] {
                    if i % 5 == 0 {
                        eng.force_spike(c, base + 6);
                    } else {
                        eng.inject_weighted(c, (i % K) as u8, base + 6, w);
                    }
                }
            }
            let _ = rng.next_f32();

            let until = base + 15;
            let s_out = seq.step_until(until);
            let a_out = par_adapt.step_until_partitioned(until, &plan);
            let (w_out, _) = par_always.step_until_partitioned_threshold(until, &plan, 1);
            assert_eq!(a_out, s_out);
            assert_eq!(w_out, s_out);
            assert_eq!(par_adapt.work(), seq.work());
            assert_eq!(par_always.work(), seq.work());
            for c in 0..n as CellId {
                assert_eq!(
                    par_adapt.last_step_charge(c).to_bits(),
                    seq.last_step_charge(c).to_bits()
                );
                assert_eq!(
                    par_always.last_step_charge(c).to_bits(),
                    seq.last_step_charge(c).to_bits()
                );
                assert_eq!(par_adapt.cell(c).v.to_bits(), seq.cell(c).v.to_bits());
                assert_eq!(par_always.cell(c).v.to_bits(), seq.cell(c).v.to_bits());
            }
        }

        // Empty step must clear all previously dirty charges to exact +0.0.
        let _ = seq.step_until(100);
        let _ = par_adapt.step_until_partitioned(100, &plan);
        for c in 0..n as CellId {
            assert_eq!(seq.last_step_charge(c).to_bits(), 0);
            assert_eq!(par_adapt.last_step_charge(c).to_bits(), 0);
        }
    }

    #[test]
    fn lazy_reset_state_and_batched_fan_out_match_eager_reset_bit_for_bit() {
        let n = 64usize;
        let adj: Vec<Vec<u32>> = (0..n)
            .map(|r| {
                let mut v: Vec<u32> = (1..=6).map(|k| ((r + k * 5) % n) as u32).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let conn = Csr::from_adjacency(&adj);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|i| {
                if i % 7 == 0 {
                    0.0
                } else {
                    0.45 + 0.1 * ((i % 4) as f32)
                }
            })
            .collect();

        let mut eng = Engine::with_cells(n);
        let mut custom = Cell::new(15.0);
        custom.v = -0.0;
        let extra = eng.push_cell(custom);
        assert_eq!(extra as usize, n);
        // Re-align connectivity to n+1 cells.
        let mut adj_ext = adj;
        adj_ext.push(vec![0, 1]);
        let conn_ext = Csr::from_adjacency(&adj_ext);
        let mut w_ext = weights;
        w_ext.extend_from_slice(&[0.8, 0.6]);
        eng.set_connectivity(conn_ext.clone(), w_ext.clone());

        // Trial 1: sparse touches (< 50% dirty) + cell_mut with -0.0.
        eng.cell_mut(3).v_dend[2] = -0.0;
        eng.force_spike(0, 2);
        let log1 = eng.step_until(8);
        assert!(!log1.is_empty());
        eng.reset_state();
        for id in 0..=n as CellId {
            assert!(
                eng.cell(id).is_at_rest(),
                "cell {id} not cleanly reset after sparse trial"
            );
        }
        assert!((eng.cell(extra).tau_m - 15.0).abs() <= 1e-6);

        // Trial 2: dense touches (> 50% dirty) via partitioned stepping + unsynced Synapses.
        let plan = PartitionPlan::degree_balanced(&conn_ext, 4);
        eng.syn.as_mut_slice_keeping_delays()[0].eligibility = 0.5;
        assert!(!eng.syn.is_edge_w_synced());
        for c in 0..40u32 {
            eng.inject_weighted(c, (c as usize % K) as u8, 1, 1.1);
        }
        let _ = eng.step_until_partitioned(10, &plan);
        eng.reset_state();
        for id in 0..=n as CellId {
            assert!(
                eng.cell(id).is_at_rest(),
                "cell {id} not cleanly reset after dense trial"
            );
        }

        // Trial 3: re-synced edge_w must produce bit-identical spikes to fresh engine.
        eng.syn.mark_edge_w_synced();
        let mut fresh = Engine::with_cells(n);
        let mut fresh_custom = Cell::new(15.0);
        fresh_custom.reset();
        fresh.push_cell(fresh_custom);
        fresh.set_connectivity(conn_ext, w_ext);

        for target in [&mut eng, &mut fresh] {
            target.force_spike(0, 1);
            target.inject_weighted(extra, 1, 2, 1.25);
        }
        let got = eng.step_until(12);
        let exp = fresh.step_until(12);
        assert_eq!(got, exp);
        for id in 0..=n as CellId {
            assert_eq!(eng.cell(id).v.to_bits(), fresh.cell(id).v.to_bits());
            assert_eq!(eng.cell(id).theta.to_bits(), fresh.cell(id).theta.to_bits());
        }
    }

    fn assert_engines_bit_exact(observed: &Engine, expected: &Engine, label: &str) {
        assert_eq!(
            observed.spikes(),
            expected.spikes(),
            "{label}: SpikeLog mismatch"
        );
        assert_eq!(
            observed.work(),
            expected.work(),
            "{label}: EngineWorkCounters mismatch"
        );
        assert_eq!(observed.num_cells(), expected.num_cells());
        for c in 0..expected.num_cells() as CellId {
            assert_eq!(
                observed.last_step_charge(c).to_bits(),
                expected.last_step_charge(c).to_bits(),
                "{label}: last_step_charge mismatch at cell {c}"
            );
            let oc = observed.cell(c);
            let ec = expected.cell(c);
            assert_eq!(
                oc.v.to_bits(),
                ec.v.to_bits(),
                "{label}: cell {c} v mismatch"
            );
            assert_eq!(
                oc.theta.to_bits(),
                ec.theta.to_bits(),
                "{label}: cell {c} theta mismatch"
            );
            assert_eq!(oc.last, ec.last, "{label}: cell {c} last tick mismatch");
            for k in 0..K {
                assert_eq!(
                    oc.v_dend[k].to_bits(),
                    ec.v_dend[k].to_bits(),
                    "{label}: cell {c} v_dend[{k}] mismatch"
                );
            }
        }
    }

    fn build_connected_parity_graph(n: usize, d_out: usize, seed: u64) -> (Csr, Vec<f32>) {
        let mut rng = Rng::new(seed);
        let mut rows = Vec::with_capacity(n);
        for r in 0..n {
            let mut targets = Vec::with_capacity(d_out);
            for _ in 0..d_out {
                let mut dst = rng.gen_index(n);
                if dst == r {
                    dst = (dst + 1) % n;
                }
                targets.push(dst as u32);
            }
            targets.sort_unstable();
            targets.dedup();
            rows.push(targets);
        }
        let conn = Csr::from_adjacency(&rows);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|i| {
                if i % 19 == 0 {
                    0.0
                } else if i % 7 == 0 {
                    -0.12
                } else {
                    0.18 + 0.04 * ((i % 5) as f32)
                }
            })
            .collect();
        (conn, weights)
    }

    #[derive(Clone, Copy, Debug)]
    enum ParityRegime {
        UniformSynced,
        UniformUnsynced,
        HeterogeneousDelays,
    }

    fn configure_parity_engine(
        n: usize,
        conn: &Csr,
        weights: &[f32],
        regime: ParityRegime,
    ) -> Engine {
        let mut eng = Engine::with_cells(n);
        eng.set_connectivity(conn.clone(), weights.to_vec());
        match regime {
            ParityRegime::UniformSynced => {}
            ParityRegime::UniformUnsynced => {
                // Mutate Synapses weights directly so `is_edge_w_synced() == false`.
                let syns = eng.syn.as_mut_slice_keeping_delays();
                for (i, syn) in syns.iter_mut().enumerate() {
                    if i % 3 == 0 {
                        syn.weight += 0.05;
                    }
                    syn.eligibility = 0.1 * ((i % 4) as f32);
                }
                assert!(!eng.syn.is_edge_w_synced());
            }
            ParityRegime::HeterogeneousDelays => {
                for edge in 0..conn.nnz() {
                    let delay = 1 + (edge % 5) as Tick;
                    eng.syn.get_mut(edge).expect("edge exists").delay = delay;
                }
                assert!(eng.syn.uniform_delay().is_none());
            }
        }
        eng
    }

    fn inject_parity_stimulus(eng: &mut Engine, n: usize, base_tick: Tick) {
        for i in 0..48usize {
            let cell = ((i * 11 + 3) % n) as CellId;
            if i % 4 == 0 {
                eng.force_spike(cell, base_tick + 1);
            } else {
                eng.inject_weighted(
                    cell,
                    (i % K) as u8,
                    base_tick + 1 + (i % 3) as Tick,
                    0.55 + 0.1 * ((i % 4) as f32),
                );
            }
        }
        // Cancelling pair on a shared cell at the same tick.
        eng.inject_weighted(5, 0, base_tick + 2, 0.4);
        eng.inject_weighted(5, 0, base_tick + 2, -0.4);
    }

    #[test]
    fn partitioned_wheels_bit_exact_parity_across_threads_and_partitions() {
        let n = 128usize;
        let d_out = 12usize;
        let (conn, weights) = build_connected_parity_graph(n, d_out, 0xD00D_F00D_2026);
        let regimes = [
            ParityRegime::UniformSynced,
            ParityRegime::UniformUnsynced,
            ParityRegime::HeterogeneousDelays,
        ];

        for &regime in &regimes {
            let mut seq = configure_parity_engine(n, &conn, &weights, regime);
            inject_parity_stimulus(&mut seq, n, 0);
            let seq_p1 = seq.step_until(8);
            if matches!(regime, ParityRegime::UniformSynced) {
                seq.potentiate_edge(0, 0.15);
                seq.potentiate_edge(conn.nnz() / 2, -0.05);
            }
            inject_parity_stimulus(&mut seq, n, 8);
            let seq_p2 = seq.step_until(22);
            assert!(
                !seq.spikes().is_empty() && seq.work().synaptic_deliveries > 0,
                "parity workload must exercise synaptic fan-out ({regime:?})"
            );

            for &n_parts in &[1usize, 2, 4, 8] {
                let plan = PartitionPlan::degree_balanced(&conn, n_parts);
                if n_parts > 1 {
                    assert!(
                        plan.cut_edges() > 0,
                        "connected graph with P={n_parts} must have cross-partition cut edges"
                    );
                }

                for &threads in &[1usize, 2, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("build rayon thread pool");
                    pool.install(|| {
                        let mut par = configure_parity_engine(n, &conn, &weights, regime);
                        inject_parity_stimulus(&mut par, n, 0);
                        par.prepare_partitioned(&plan);
                        let (par_p1, _) = par.step_until_partitioned_threshold(8, &plan, 1);
                        assert_eq!(par_p1, seq_p1);

                        if matches!(regime, ParityRegime::UniformSynced) {
                            par.potentiate_edge(0, 0.15);
                            par.potentiate_edge(conn.nnz() / 2, -0.05);
                        }
                        inject_parity_stimulus(&mut par, n, 8);
                        let par_p2 = par.step_until_partitioned(22, &plan);
                        assert_eq!(par_p2, seq_p2);

                        let label = format!("regime={regime:?} P={n_parts} threads={threads}");
                        assert_engines_bit_exact(&par, &seq, &label);
                    });
                }
            }
        }

        // Verify reset_state() and switching from partitioned -> sequential with pending events.
        let plan = PartitionPlan::degree_balanced(&conn, 4);
        let mut seq =
            configure_parity_engine(n, &conn, &weights, ParityRegime::HeterogeneousDelays);
        let mut mix =
            configure_parity_engine(n, &conn, &weights, ParityRegime::HeterogeneousDelays);
        inject_parity_stimulus(&mut seq, n, 0);
        inject_parity_stimulus(&mut mix, n, 0);
        let s1 = seq.step_until(5);
        let m1 = mix.step_until_partitioned(5, &plan);
        assert_eq!(m1, s1);
        // Now switch `mix` back to sequential `step_until` while future events remain queued.
        let s2 = seq.step_until(20);
        let m2 = mix.step_until(20);
        assert_eq!(m2, s2);
        assert_engines_bit_exact(&mix, &seq, "partitioned_then_sequential");

        // Reset both and re-run partitioned to confirm clean reset across wheels and permuted cells.
        seq.reset_state();
        mix.reset_state();
        inject_parity_stimulus(&mut seq, n, 0);
        inject_parity_stimulus(&mut mix, n, 0);
        let s3 = seq.step_until(15);
        let m3 = mix.step_until_partitioned(15, &plan);
        assert_eq!(m3, s3);
        assert_engines_bit_exact(&mix, &seq, "post_reset_partitioned");
    }
}
