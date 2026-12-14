//! Canonical, zero-allocation operation accounting ledger (L2).
//!
//! Provides a single workspace-wide counter substrate (`Phase`, `OpBucket`,
//! `OpLedger`) so `binn-engine`, `binn-learn`, `binn-data`, and `binn-lab`
//! record exact, phase-separated AC/MAC, routing, cell-update, and plasticity
//! counts without crate cycles or post-hoc analytic formulas.

/// Execution phase separating training work from inference/evaluation work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Forward, backward/eligibility, and weight-update work during training.
    #[default]
    Train,
    /// Forward-only work during evaluation / inference.
    Inference,
}

/// Disjoint saturating `u64` operation counters for a single [`Phase`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpBucket {
    /// Sparse accumulate (add-only) operations (e.g. spike-gated synaptic deliveries).
    pub ac_ops: u64,
    /// Multiply-accumulate operations (e.g. dense projections, attention, BPTT).
    pub mac_ops: u64,
    /// Spike / event routing emissions.
    pub routing_events: u64,
    /// Neuron / cell state updates.
    pub cell_updates: u64,
    /// Synaptic / parameter plasticity updates.
    pub plasticity_updates: u64,
}

impl OpBucket {
    /// All-zero operation bucket.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ac_ops: 0,
            mac_ops: 0,
            routing_events: 0,
            cell_updates: 0,
            plasticity_updates: 0,
        }
    }

    /// Merge another bucket into `self` using saturating integer addition.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.ac_ops = self.ac_ops.saturating_add(other.ac_ops);
        self.mac_ops = self.mac_ops.saturating_add(other.mac_ops);
        self.routing_events = self.routing_events.saturating_add(other.routing_events);
        self.cell_updates = self.cell_updates.saturating_add(other.cell_updates);
        self.plasticity_updates = self
            .plasticity_updates
            .saturating_add(other.plasticity_updates);
    }

    /// Saturating sum of all counters in this bucket.
    #[inline]
    pub const fn total_ops(&self) -> u64 {
        self.ac_ops
            .saturating_add(self.mac_ops)
            .saturating_add(self.routing_events)
            .saturating_add(self.cell_updates)
            .saturating_add(self.plasticity_updates)
    }

    /// Returns `true` iff every counter is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.ac_ops == 0
            && self.mac_ops == 0
            && self.routing_events == 0
            && self.cell_updates == 0
            && self.plasticity_updates == 0
    }
}

/// Phase-separated operation accounting ledger.
///
/// Zero-allocation, `Copy`, and deterministic under parallel chunk reduction
/// because `u64::saturating_add` is associative and commutative.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpLedger {
    /// Operations accumulated during [`Phase::Train`].
    pub train: OpBucket,
    /// Operations accumulated during [`Phase::Inference`].
    pub inference: OpBucket,
}

impl OpLedger {
    /// Empty ledger with all counters zeroed.
    #[inline]
    pub const fn new() -> Self {
        Self {
            train: OpBucket::new(),
            inference: OpBucket::new(),
        }
    }

    /// Borrow the bucket for `phase`.
    #[inline]
    pub const fn bucket(&self, phase: Phase) -> &OpBucket {
        match phase {
            Phase::Train => &self.train,
            Phase::Inference => &self.inference,
        }
    }

    /// Mutably borrow the bucket for `phase`.
    #[inline]
    pub fn bucket_mut(&mut self, phase: Phase) -> &mut OpBucket {
        match phase {
            Phase::Train => &mut self.train,
            Phase::Inference => &mut self.inference,
        }
    }

    /// Record `count` accumulate (AC) operations in `phase`.
    #[inline]
    pub fn record_ac(&mut self, phase: Phase, count: u64) {
        let b = self.bucket_mut(phase);
        b.ac_ops = b.ac_ops.saturating_add(count);
    }

    /// Record `count` multiply-accumulate (MAC) operations in `phase`.
    #[inline]
    pub fn record_mac(&mut self, phase: Phase, count: u64) {
        let b = self.bucket_mut(phase);
        b.mac_ops = b.mac_ops.saturating_add(count);
    }

    /// Record `count` routing events (emitted source spikes) in `phase`.
    #[inline]
    pub fn record_routing(&mut self, phase: Phase, count: u64) {
        let b = self.bucket_mut(phase);
        b.routing_events = b.routing_events.saturating_add(count);
    }

    /// Record `count` cell state updates in `phase`.
    #[inline]
    pub fn record_cell_update(&mut self, phase: Phase, count: u64) {
        let b = self.bucket_mut(phase);
        b.cell_updates = b.cell_updates.saturating_add(count);
    }

    /// Record `count` plasticity / parameter updates in `phase`.
    #[inline]
    pub fn record_plasticity(&mut self, phase: Phase, count: u64) {
        let b = self.bucket_mut(phase);
        b.plasticity_updates = b.plasticity_updates.saturating_add(count);
    }

    /// Merge another ledger into `self` phase-by-phase with saturating addition.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.train.merge(&other.train);
        self.inference.merge(&other.inference);
    }

    /// Return a new ledger containing the phase-wise saturating sum of `self` and `other`.
    #[inline]
    pub fn merged(mut self, other: &Self) -> Self {
        self.merge(other);
        self
    }

    /// Combined `train + inference` counters (saturating).
    #[inline]
    pub fn total(&self) -> OpBucket {
        let mut combined = self.train;
        combined.merge(&self.inference);
        combined
    }

    /// Zero both phases.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn phase_isolation() {
        let mut ledger = OpLedger::new();
        ledger.record_ac(Phase::Train, 10);
        ledger.record_mac(Phase::Train, 20);
        ledger.record_routing(Phase::Train, 3);
        ledger.record_cell_update(Phase::Train, 4);
        ledger.record_plasticity(Phase::Train, 5);

        assert_eq!(
            ledger.train,
            OpBucket {
                ac_ops: 10,
                mac_ops: 20,
                routing_events: 3,
                cell_updates: 4,
                plasticity_updates: 5,
            }
        );
        assert!(ledger.inference.is_empty());

        ledger.record_ac(Phase::Inference, 7);
        ledger.record_mac(Phase::Inference, 11);
        ledger.record_routing(Phase::Inference, 2);
        ledger.record_cell_update(Phase::Inference, 9);

        assert_eq!(ledger.train.ac_ops, 10);
        assert_eq!(ledger.train.mac_ops, 20);
        assert_eq!(ledger.inference.ac_ops, 7);
        assert_eq!(ledger.inference.mac_ops, 11);
        assert_eq!(ledger.inference.plasticity_updates, 0);

        let total = ledger.total();
        assert_eq!(total.ac_ops, 17);
        assert_eq!(total.mac_ops, 31);
        assert_eq!(total.routing_events, 5);
        assert_eq!(total.cell_updates, 13);
        assert_eq!(total.plasticity_updates, 5);
    }

    #[test]
    fn saturating_integer_math() {
        let mut ledger = OpLedger::new();
        ledger.record_ac(Phase::Train, u64::MAX - 5);
        ledger.record_ac(Phase::Train, 100);
        assert_eq!(ledger.train.ac_ops, u64::MAX);

        ledger.record_mac(Phase::Inference, u64::MAX);
        ledger.record_mac(Phase::Inference, 1);
        assert_eq!(ledger.inference.mac_ops, u64::MAX);

        ledger.record_routing(Phase::Train, u64::MAX - 1);
        ledger.record_cell_update(Phase::Train, u64::MAX - 1);
        ledger.record_plasticity(Phase::Train, u64::MAX - 1);

        let mut other = OpLedger::new();
        other.record_ac(Phase::Train, 10);
        other.record_routing(Phase::Train, 10);
        other.record_cell_update(Phase::Train, 10);
        other.record_plasticity(Phase::Train, 10);
        other.record_mac(Phase::Inference, 10);

        ledger.merge(&other);
        assert_eq!(ledger.train.ac_ops, u64::MAX);
        assert_eq!(ledger.train.routing_events, u64::MAX);
        assert_eq!(ledger.train.cell_updates, u64::MAX);
        assert_eq!(ledger.train.plasticity_updates, u64::MAX);
        assert_eq!(ledger.inference.mac_ops, u64::MAX);
        assert_eq!(ledger.total().total_ops(), u64::MAX);
    }

    #[test]
    fn deterministic_merging_across_parallel_worker_chunks() {
        let items: Vec<u64> = (1..=1024).collect();

        let mut serial = OpLedger::new();
        for &x in &items {
            serial.record_ac(Phase::Train, x);
            serial.record_mac(Phase::Train, x * 2);
            serial.record_routing(Phase::Train, x % 7);
            serial.record_cell_update(Phase::Inference, x * 3);
            serial.record_ac(Phase::Inference, x % 11);
            serial.record_plasticity(Phase::Train, 1);
        }

        let parallel_fold = items
            .par_chunks(17)
            .map(|chunk| {
                let mut local = OpLedger::new();
                for &x in chunk {
                    local.record_ac(Phase::Train, x);
                    local.record_mac(Phase::Train, x * 2);
                    local.record_routing(Phase::Train, x % 7);
                    local.record_cell_update(Phase::Inference, x * 3);
                    local.record_ac(Phase::Inference, x % 11);
                    local.record_plasticity(Phase::Train, 1);
                }
                local
            })
            .reduce(OpLedger::new, |mut acc, chunk_ledger| {
                acc.merge(&chunk_ledger);
                acc
            });

        assert_eq!(serial, parallel_fold);

        // Reverse-order merge must also be identical.
        let mut reverse = OpLedger::new();
        for chunk in items.chunks(17).rev() {
            let mut local = OpLedger::new();
            for &x in chunk {
                local.record_ac(Phase::Train, x);
                local.record_mac(Phase::Train, x * 2);
                local.record_routing(Phase::Train, x % 7);
                local.record_cell_update(Phase::Inference, x * 3);
                local.record_ac(Phase::Inference, x % 11);
                local.record_plasticity(Phase::Train, 1);
            }
            reverse.merge(&local);
        }
        assert_eq!(serial, reverse);
    }
}
