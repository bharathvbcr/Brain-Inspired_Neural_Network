//! Metrics (U12): work-per-accuracy, forgetting, sparsity, overlap.
//!
//! Efficiency accounting follows v7 F5 / v8 U12: **synaptic events × fan-out
//! including per-event overhead**, never a linear-in-activity estimate.

use crate::encoder::CellId;

/// Disjoint operation counters for auditable efficiency accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkCounters {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

/// Measured or calibrated cost per operation in a disclosed common unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkCosts {
    pub routing: f64,
    pub delivery: f64,
    pub cell_update: f64,
    pub plasticity_update: f64,
}

impl WorkCosts {
    /// Unit-cost reference; real reports should additionally disclose wall time.
    pub const fn unit() -> Self {
        Self {
            routing: 1.0,
            delivery: 1.0,
            cell_update: 1.0,
            plasticity_update: 1.0,
        }
    }
}

/// F5 activity≠compute disclosure: event work vs naive activity-scaled proxy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivityComputeAccount {
    /// Modeled event work from disjoint counters.
    pub event_work: f64,
    /// Naive proxy `n_cells × activity_sparsity` (active-cell count as work).
    pub naive_activity_work: f64,
    /// `event_work / max(naive_activity_work, ε)` — ≫1 means activity understates compute.
    pub work_vs_activity_ratio: f64,
    /// Activity sparsity used for the naive proxy.
    pub activity_sparsity: f32,
    /// Population size used for the naive proxy.
    pub n_cells: usize,
}

/// Stateless metric helpers used by the lab harness and unit tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics;

impl Metrics {
    /// Auditable modeled work from disjoint counters.
    pub fn total_work(counts: WorkCounters, costs: WorkCosts) -> f64 {
        for cost in [
            costs.routing,
            costs.delivery,
            costs.cell_update,
            costs.plasticity_update,
        ] {
            assert!(
                cost.is_finite() && cost >= 0.0,
                "costs must be finite and non-negative"
            );
        }
        counts.source_spikes as f64 * costs.routing
            + counts.synaptic_deliveries as f64 * costs.delivery
            + counts.cell_updates as f64 * costs.cell_update
            + counts.plasticity_updates as f64 * costs.plasticity_update
    }

    /// Modeled work per unit accuracy. Reports must accompany this proxy with
    /// measured wall-clock time and peak memory rather than calling it energy.
    pub fn work_per_accuracy(counts: WorkCounters, costs: WorkCosts, accuracy: f64) -> f64 {
        assert!(
            accuracy.is_finite() && accuracy > 0.0,
            "accuracy must be > 0"
        );
        Self::total_work(counts, costs) / accuracy
    }

    /// **Incorrect** linear-in-activity estimate — kept only so tests / reports
    /// can contrast F5-honest work against the naive figure.
    #[inline]
    pub fn naive_linear_activity_work(dense_ops: f64, activity_fraction: f64) -> f64 {
        assert!((0.0..=1.0).contains(&activity_fraction));
        dense_ops * activity_fraction
    }

    /// F5: contrast event-counter work against a naive `n_cells × activity` proxy.
    ///
    /// Engineering accounting only — not a biology claim and not a G2 reopen.
    pub fn activity_compute_account(
        counts: WorkCounters,
        costs: WorkCosts,
        n_cells: usize,
        activity_sparsity: f32,
    ) -> ActivityComputeAccount {
        assert!(
            (0.0..=1.0).contains(&activity_sparsity),
            "activity_sparsity must be in [0, 1]"
        );
        let event_work = Self::total_work(counts, costs);
        let naive_activity_work = n_cells as f64 * f64::from(activity_sparsity);
        let work_vs_activity_ratio = event_work / naive_activity_work.max(1e-12);
        ActivityComputeAccount {
            event_work,
            naive_activity_work,
            work_vs_activity_ratio,
            activity_sparsity,
            n_cells,
        }
    }

    /// Relative forgetting: `(acc_initial − acc_after) / acc_initial`.
    ///
    /// Returns `0` when `acc_initial ≤ 0`. Clamped to `[0, 1]`.
    pub fn forgetting(acc_initial: f64, acc_after: f64) -> f64 {
        if acc_initial <= 0.0 {
            return 0.0;
        }
        ((acc_initial - acc_after) / acc_initial).clamp(0.0, 1.0)
    }

    /// Activity sparsity `active / population` (GC7 field name: activity_sparsity).
    ///
    /// Returns `0` when `population == 0`.
    pub fn sparsity(active: usize, population: usize) -> f32 {
        if population == 0 {
            return 0.0;
        }
        assert!(active <= population, "active exceeds population");
        active as f32 / population as f32
    }

    /// Jaccard overlap of two assemblies (cell-id sets): `|A ∩ B| / |A ∪ B|`.
    ///
    /// Empty∪empty → `0`. Duplicate ids within a side are ignored.
    pub fn overlap(a: &[CellId], b: &[CellId]) -> f32 {
        let mut aa: Vec<CellId> = a.to_vec();
        let mut bb: Vec<CellId> = b.to_vec();
        aa.sort_unstable();
        aa.dedup();
        bb.sort_unstable();
        bb.dedup();
        if aa.is_empty() && bb.is_empty() {
            return 0.0;
        }
        let mut i = 0usize;
        let mut j = 0usize;
        let mut inter = 0usize;
        while i < aa.len() && j < bb.len() {
            match aa[i].cmp(&bb[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    inter += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        let union = aa.len() + bb.len() - inter;
        inter as f32 / union as f32
    }
}

/// Fixed-window ring buffer tracking prequential rolling accuracy over a stream.
#[derive(Clone, Debug)]
pub struct RollingAccuracyTracker {
    window: usize,
    buf: Vec<bool>,
    cursor: usize,
    correct_in_window: usize,
    total_seen: usize,
    total_correct: usize,
    min_rolling: Option<f64>,
}

impl RollingAccuracyTracker {
    /// Create a tracker with a fixed window of `window` steps.
    ///
    /// # Panics
    ///
    /// Panics if `window == 0`.
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "rolling accuracy window must be >= 1");
        Self {
            window,
            buf: Vec::with_capacity(window),
            cursor: 0,
            correct_in_window: 0,
            total_seen: 0,
            total_correct: 0,
            min_rolling: None,
        }
    }

    /// Record one prediction outcome and return the updated rolling accuracy.
    pub fn record(&mut self, correct: bool) -> f64 {
        self.total_seen += 1;
        if correct {
            self.total_correct += 1;
        }
        if self.buf.len() < self.window {
            self.buf.push(correct);
            if correct {
                self.correct_in_window += 1;
            }
        } else {
            let old = self.buf[self.cursor];
            if old {
                self.correct_in_window -= 1;
            }
            self.buf[self.cursor] = correct;
            if correct {
                self.correct_in_window += 1;
            }
            self.cursor = (self.cursor + 1) % self.window;
        }
        let acc = self.rolling_accuracy();
        if self.buf.len() == self.window {
            self.min_rolling = Some(match self.min_rolling {
                Some(prev) => prev.min(acc),
                None => acc,
            });
        }
        acc
    }

    /// Current rolling accuracy over the active window (`0.0` before any samples).
    #[inline]
    pub fn rolling_accuracy(&self) -> f64 {
        if self.buf.is_empty() {
            return 0.0;
        }
        self.correct_in_window as f64 / self.buf.len() as f64
    }

    /// Cumulative accuracy across all recorded steps (`0.0` before any samples).
    #[inline]
    pub fn cumulative_accuracy(&self) -> f64 {
        if self.total_seen == 0 {
            return 0.0;
        }
        self.total_correct as f64 / self.total_seen as f64
    }

    /// Minimum rolling accuracy observed once the window has filled.
    #[inline]
    pub fn min_rolling_accuracy(&self) -> Option<f64> {
        self.min_rolling
    }

    /// Configured window length.
    #[inline]
    pub fn window_size(&self) -> usize {
        self.window
    }

    /// Total number of outcomes recorded.
    #[inline]
    pub fn count(&self) -> usize {
        self.total_seen
    }

    /// Whether the rolling window has reached full capacity.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.buf.len() == self.window
    }
}

/// Measures post-change-point recovery steps until rolling accuracy regains a
/// target threshold.
#[derive(Clone, Debug)]
pub struct RecoveryTimeMetric {
    change_point: usize,
    target_accuracy: f64,
    sustained_steps: usize,
    streak: usize,
    recovered_at: Option<usize>,
    min_post_change_accuracy: Option<f64>,
}

impl RecoveryTimeMetric {
    /// Track recovery after `change_point` until rolling accuracy reaches
    /// `target_accuracy` in `[0, 1]`.
    pub fn new(change_point: usize, target_accuracy: f64) -> Self {
        assert!(
            target_accuracy.is_finite() && (0.0..=1.0).contains(&target_accuracy),
            "target_accuracy must be in [0, 1]"
        );
        Self {
            change_point,
            target_accuracy,
            sustained_steps: 1,
            streak: 0,
            recovered_at: None,
            min_post_change_accuracy: None,
        }
    }

    /// Require `steps` consecutive post-change-point observations at or above
    /// `target_accuracy` before declaring recovery.
    pub fn with_sustained_steps(mut self, steps: usize) -> Self {
        assert!(steps > 0, "sustained_steps must be >= 1");
        self.sustained_steps = steps;
        self
    }

    /// Observe rolling accuracy at `step`.
    pub fn observe(&mut self, step: usize, rolling_accuracy: f64) {
        if step < self.change_point {
            return;
        }
        self.min_post_change_accuracy = Some(match self.min_post_change_accuracy {
            Some(prev) => prev.min(rolling_accuracy),
            None => rolling_accuracy,
        });
        if self.recovered_at.is_some() {
            return;
        }
        if rolling_accuracy >= self.target_accuracy {
            self.streak += 1;
            if self.streak >= self.sustained_steps {
                self.recovered_at = Some(step);
            }
        } else {
            self.streak = 0;
        }
    }

    /// Steps elapsed from `change_point` until recovery, or `None` if not yet
    /// recovered.
    #[inline]
    pub fn recovery_steps(&self) -> Option<usize> {
        self.recovered_at.map(|t| t - self.change_point)
    }

    /// Absolute step index at which recovery occurred.
    #[inline]
    pub fn recovered_at(&self) -> Option<usize> {
        self.recovered_at
    }

    /// Minimum rolling accuracy observed at or after `change_point`.
    #[inline]
    pub fn min_post_change_accuracy(&self) -> Option<f64> {
        self.min_post_change_accuracy
    }

    /// Configured change-point step.
    #[inline]
    pub fn change_point(&self) -> usize {
        self.change_point
    }

    /// Configured recovery accuracy threshold.
    #[inline]
    pub fn target_accuracy(&self) -> f64 {
        self.target_accuracy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_per_accuracy_includes_per_event_overhead() {
        let counts = WorkCounters {
            source_spikes: 1_000,
            synaptic_deliveries: 10_000,
            cell_updates: 10_000,
            plasticity_updates: 500,
        };
        let costs = WorkCosts {
            routing: 4.0,
            delivery: 1.0,
            cell_update: 0.5,
            plasticity_update: 2.0,
        };
        let acc = 0.5;
        let honest = Metrics::work_per_accuracy(counts, costs, acc);
        let expected = (4_000.0 + 10_000.0 + 5_000.0 + 1_000.0) / acc;
        assert!((honest - expected).abs() < 1e-9);

        let activity = 0.02;
        let dense_ops = counts.synaptic_deliveries as f64 / activity;
        let naive = Metrics::naive_linear_activity_work(dense_ops, activity);
        let honest_work = Metrics::total_work(counts, costs);
        assert!((naive - counts.synaptic_deliveries as f64).abs() < 1e-9);
        assert!(honest_work > naive);
    }

    #[test]
    fn f5_activity_compute_account_shows_event_overhead() {
        let counts = WorkCounters {
            source_spikes: 100,
            synaptic_deliveries: 800,
            cell_updates: 800,
            plasticity_updates: 0,
        };
        let acct = Metrics::activity_compute_account(counts, WorkCosts::unit(), 10_000, 0.02);
        // naive ≈ 10000 * 0.02 (f32→f64 may not be bit-exact 200)
        assert!((acct.naive_activity_work - 200.0).abs() < 1e-3);
        // event = 100 + 800 + 800 = 1700
        assert!((acct.event_work - 1700.0).abs() < 1e-9);
        assert!(acct.work_vs_activity_ratio > 8.0);
    }

    #[test]
    fn forgetting_and_sparsity_and_overlap() {
        assert!((Metrics::forgetting(0.9, 0.6) - (0.3 / 0.9)).abs() < 1e-12);
        assert_eq!(Metrics::forgetting(0.0, 0.5), 0.0);
        assert!((Metrics::sparsity(2, 100) - 0.02).abs() < 1e-6);

        let a = [1u32, 2, 3, 3];
        let b = [2u32, 3, 4];
        // ∩={2,3} ∪={1,2,3,4} → 0.5
        assert!((Metrics::overlap(&a, &b) - 0.5).abs() < 1e-6);
        assert_eq!(Metrics::overlap(&[], &[]), 0.0);
    }

    #[test]
    fn rolling_accuracy_tracker_evicts_oldest_outcomes() {
        let mut tracker = RollingAccuracyTracker::new(4);
        assert_eq!(tracker.rolling_accuracy(), 0.0);
        assert!(!tracker.is_full());
        assert_eq!(tracker.record(true), 1.0);
        assert_eq!(tracker.record(false), 0.5);
        assert_eq!(tracker.record(false), 1.0 / 3.0);
        assert_eq!(tracker.record(false), 0.25);
        assert!(tracker.is_full());
        assert_eq!(tracker.min_rolling_accuracy(), Some(0.25));
        // Evicts first `true`, adds `true` => still 0.25
        assert_eq!(tracker.record(true), 0.25);
        // Evicts `false`, adds `true` => 0.5
        assert_eq!(tracker.record(true), 0.5);
        assert_eq!(tracker.count(), 6);
        assert!((tracker.cumulative_accuracy() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn recovery_time_metric_measures_post_change_steps() {
        let mut recovery = RecoveryTimeMetric::new(10, 0.75).with_sustained_steps(2);
        // Pre-change observations are ignored.
        recovery.observe(8, 0.9);
        recovery.observe(9, 0.9);
        assert_eq!(recovery.recovery_steps(), None);

        // Post-change drop and recovery.
        recovery.observe(10, 0.25);
        recovery.observe(11, 0.50);
        recovery.observe(12, 0.75); // streak = 1
        assert_eq!(recovery.recovery_steps(), None);
        recovery.observe(13, 0.60); // streak resets
        recovery.observe(14, 0.80); // streak = 1
        recovery.observe(15, 0.85); // streak = 2 => recovered at 15
        assert_eq!(recovery.recovered_at(), Some(15));
        assert_eq!(recovery.recovery_steps(), Some(5));
        assert_eq!(recovery.min_post_change_accuracy(), Some(0.25));
    }
}
