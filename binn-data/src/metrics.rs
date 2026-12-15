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

/// Fixed-window rolling accuracy tracker over the last `W` prequential steps.
#[derive(Clone, Debug)]
pub struct RollingAccuracyTracker {
    window: usize,
    ring: Vec<bool>,
    cursor: usize,
    filled: usize,
    correct: usize,
    total_steps: usize,
}

impl RollingAccuracyTracker {
    /// Create a tracker with fixed window size `window >= 1`.
    ///
    /// # Panics
    ///
    /// Panics if `window == 0`.
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "rolling accuracy window must be >= 1");
        Self {
            window,
            ring: vec![false; window],
            cursor: 0,
            filled: 0,
            correct: 0,
            total_steps: 0,
        }
    }

    /// Record one step's correctness and return the updated rolling accuracy.
    pub fn push(&mut self, is_correct: bool) -> f64 {
        if self.filled == self.window {
            if self.ring[self.cursor] {
                self.correct -= 1;
            }
        } else {
            self.filled += 1;
        }
        self.ring[self.cursor] = is_correct;
        if is_correct {
            self.correct += 1;
        }
        self.cursor = (self.cursor + 1) % self.window;
        self.total_steps += 1;
        self.accuracy()
    }

    /// Current rolling accuracy in `[0.0, 1.0]` (`0.0` before any step).
    #[inline]
    pub fn accuracy(&self) -> f64 {
        if self.filled == 0 {
            0.0
        } else {
            self.correct as f64 / self.filled as f64
        }
    }

    /// Configured window size `W`.
    #[inline]
    pub fn window(&self) -> usize {
        self.window
    }

    /// Number of observations currently inside the window (`<= W`).
    #[inline]
    pub fn len(&self) -> usize {
        self.filled
    }

    /// True if zero observations have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// True once at least `W` observations have been recorded.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.filled == self.window
    }

    /// Total steps recorded since creation or last reset.
    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Clear all observations while preserving window size.
    pub fn reset(&mut self) {
        self.ring.fill(false);
        self.cursor = 0;
        self.filled = 0;
        self.correct = 0;
        self.total_steps = 0;
    }
}

/// Recovery summary for a single change point `t_c`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryEvent {
    /// Change-point step index `t_c`.
    pub change_point: usize,
    /// Mean rolling accuracy over the pre-drift baseline window before `t_c`.
    pub pre_drift_baseline: f64,
    /// Lowest rolling accuracy observed in the post-drift segment.
    pub post_drift_min: f64,
    /// Steps from `t_c` until rolling accuracy returns within `epsilon` of
    /// `pre_drift_baseline`, or `None` if unrecovered before the next change
    /// point / end of stream.
    pub recovery_steps: Option<usize>,
}

/// Computes post-drift recovery times from rolling-accuracy trajectories.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecoveryTimeMetric;

impl RecoveryTimeMetric {
    /// Compute [`RecoveryEvent`] for each change point `t_c` in `change_points`.
    ///
    /// - `pre_drift_baseline` is the mean of `rolling_curve[t_c - baseline_window .. t_c]`.
    /// - Within the segment `[t_c, next_t_c)`, if rolling accuracy never drops
    ///   below `pre_drift_baseline - epsilon`, recovery is `Some(0)`.
    /// - Otherwise, once a drop occurs at `t_drop >= t_c`, recovery is
    ///   `Some(t - t_c)` at the first `t > t_drop` where
    ///   `rolling_curve[t] >= pre_drift_baseline - epsilon`, or `None` if
    ///   unrecovered before the segment ends.
    pub fn compute(
        rolling_curve: &[f64],
        change_points: &[usize],
        baseline_window: usize,
        epsilon: f64,
    ) -> Vec<RecoveryEvent> {
        assert!(
            epsilon.is_finite() && epsilon >= 0.0,
            "epsilon must be finite and non-negative"
        );
        let bw = baseline_window.max(1);
        let mut sorted_cps: Vec<usize> = change_points
            .iter()
            .copied()
            .filter(|&cp| cp < rolling_curve.len())
            .collect();
        sorted_cps.sort_unstable();
        sorted_cps.dedup();

        let mut events = Vec::with_capacity(sorted_cps.len());
        for (idx, &t_c) in sorted_cps.iter().enumerate() {
            let pre_start = t_c.saturating_sub(bw);
            let pre_slice = &rolling_curve[pre_start..t_c];
            let pre_drift_baseline = if pre_slice.is_empty() {
                rolling_curve[t_c]
            } else {
                pre_slice.iter().sum::<f64>() / pre_slice.len() as f64
            };
            let target = pre_drift_baseline - epsilon;
            let seg_end = sorted_cps
                .get(idx + 1)
                .copied()
                .unwrap_or(rolling_curve.len());

            let mut post_drift_min = f64::INFINITY;
            let mut dropped_at: Option<usize> = None;
            let mut recovered_at: Option<usize> = None;

            for (t, &acc) in rolling_curve.iter().enumerate().take(seg_end).skip(t_c) {
                if acc < post_drift_min {
                    post_drift_min = acc;
                }
                if dropped_at.is_none() {
                    if acc < target {
                        dropped_at = Some(t);
                    }
                } else if acc >= target {
                    recovered_at = Some(t - t_c);
                    break;
                }
            }

            if !post_drift_min.is_finite() {
                post_drift_min = pre_drift_baseline;
            }
            let recovery_steps = if dropped_at.is_none() {
                Some(0)
            } else {
                recovered_at
            };

            events.push(RecoveryEvent {
                change_point: t_c,
                pre_drift_baseline,
                post_drift_min,
                recovery_steps,
            });
        }
        events
    }

    /// Mean recovery time across recovered events (`None` if no event recovered).
    pub fn mean_recovery_time(events: &[RecoveryEvent]) -> Option<f64> {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for ev in events {
            if let Some(steps) = ev.recovery_steps {
                sum += steps as f64;
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some(sum / count as f64)
        }
    }

    /// Fraction of change points that recovered within their segment.
    pub fn recovery_rate(events: &[RecoveryEvent]) -> f64 {
        if events.is_empty() {
            return 1.0;
        }
        let ok = events.iter().filter(|e| e.recovery_steps.is_some()).count();
        ok as f64 / events.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_accuracy_tracker_fixed_window() {
        let mut tracker = RollingAccuracyTracker::new(4);
        assert_eq!(tracker.accuracy(), 0.0);
        assert!(tracker.is_empty());
        assert!(!tracker.is_full());

        assert!((tracker.push(true) - 1.0).abs() < 1e-12);
        assert!((tracker.push(false) - 0.5).abs() < 1e-12);
        assert!((tracker.push(true) - (2.0 / 3.0)).abs() < 1e-12);
        assert!((tracker.push(true) - 0.75).abs() < 1e-12);
        assert!(tracker.is_full());

        // Evicts first `true`, inserts `false` -> [false, false, true, true] = 0.5
        assert!((tracker.push(false) - 0.5).abs() < 1e-12);
        assert_eq!(tracker.len(), 4);
        assert_eq!(tracker.total_steps(), 5);

        tracker.reset();
        assert!(tracker.is_empty());
        assert_eq!(tracker.total_steps(), 0);
    }

    #[test]
    fn recovery_time_metric_step_change_and_unrecovered() {
        // Pre-drift baseline ~0.90 over steps 0..10;
        // Change point 1 at t=10: drops to 0.40, climbs back to >=0.85 at t=15 (recovery = 5).
        // Change point 2 at t=20: drops to 0.30 and stays at 0.50 (unrecovered => None).
        let mut curve = vec![0.90; 10];
        curve.extend_from_slice(&[0.70, 0.40, 0.55, 0.72, 0.80, 0.86, 0.90, 0.90, 0.90, 0.90]);
        curve.extend_from_slice(&[0.50, 0.30, 0.40, 0.45, 0.50, 0.50]);

        let events = RecoveryTimeMetric::compute(&curve, &[10, 20], 5, 0.05);
        assert_eq!(events.len(), 2);

        assert_eq!(events[0].change_point, 10);
        assert!((events[0].pre_drift_baseline - 0.90).abs() < 1e-12);
        assert!((events[0].post_drift_min - 0.40).abs() < 1e-12);
        assert_eq!(events[0].recovery_steps, Some(5));

        assert_eq!(events[1].change_point, 20);
        assert!((events[1].pre_drift_baseline - 0.892).abs() < 1e-12);
        assert!((events[1].post_drift_min - 0.30).abs() < 1e-12);
        assert_eq!(events[1].recovery_steps, None);

        assert_eq!(RecoveryTimeMetric::mean_recovery_time(&events), Some(5.0));
        assert!((RecoveryTimeMetric::recovery_rate(&events) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn recovery_time_metric_no_drop_returns_zero() {
        let curve = vec![0.85; 20];
        let events = RecoveryTimeMetric::compute(&curve, &[10], 5, 0.05);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].recovery_steps, Some(0));
    }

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
}
