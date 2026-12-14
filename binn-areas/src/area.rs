//! Area population + GC7 activity-sparsity log hooks (U06).

use std::ops::Range;

use binn_engine::CellId;

/// One recorded k-WTA cycle for an area (GC7 activity-sparsity field).
#[derive(Clone, Debug, PartialEq)]
pub struct ActivitySample {
    /// Monotone cycle index within this area's log.
    pub cycle: u64,
    /// Population size `N`.
    pub n: usize,
    /// Number of winners that fired (`≤ k`).
    pub winners: usize,
    /// Activity sparsity `winners / N` (GC7 field name).
    pub activity_sparsity: f32,
}

/// Append-only activity log for GC7 (harness refuse lands in U13).
#[derive(Clone, Debug, Default)]
pub struct ActivityLog {
    samples: Vec<ActivitySample>,
}

impl ActivityLog {
    /// Empty log.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of recorded cycles.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// True when no cycles have been logged.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Borrow recorded samples.
    #[inline]
    pub fn samples(&self) -> &[ActivitySample] {
        &self.samples
    }

    /// Mean activity sparsity over recorded cycles, or `0.0` if empty.
    pub fn mean_activity_sparsity(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples.iter().map(|s| s.activity_sparsity).sum();
        sum / self.samples.len() as f32
    }

    /// Record one cycle. `winners` must be `≤ n`.
    pub fn record(&mut self, n: usize, winners: usize) {
        assert!(winners <= n, "winners ({winners}) exceed population ({n})");
        let cycle = self.samples.len() as u64;
        let activity_sparsity = if n == 0 {
            0.0
        } else {
            winners as f32 / n as f32
        };
        self.samples.push(ActivitySample {
            cycle,
            n,
            winners,
            activity_sparsity,
        });
    }
}

/// Operating phase for contrastive wake-sleep area dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Phase {
    #[default]
    Wake,
    Sleep,
}

/// Winner selection mode for an [`Area`] (F4 switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectionMode {
    /// Canonical hard k-WTA: at most `k` highest-scoring units fire.
    #[default]
    HardKwta,
    /// All-units selection (F4 dense pole): every unit with finite positive score fires.
    AllUnits,
}

/// Neural area: a contiguous population with a shared k-WTA cap.
#[derive(Clone, Debug)]
pub struct Area {
    /// Inclusive-exclusive cell-id range owned by this area.
    pub cells: Range<CellId>,
    /// Maximum winners per cycle.
    pub k: usize,
    /// Per-cycle activity log (GC7 hook).
    pub activity: ActivityLog,
    /// Operating phase for contrastive wake-sleep.
    pub phase: Phase,
    /// Winner selection mode (defaults to [`SelectionMode::HardKwta`]).
    pub selection_mode: SelectionMode,
}

impl Area {
    /// Area over `cells` with WTA cap `k`.
    ///
    /// # Panics
    ///
    /// Panics if `k == 0` or `cells` is empty.
    pub fn new(cells: Range<CellId>, k: usize) -> Self {
        assert!(!cells.is_empty(), "area requires a non-empty cell range");
        assert!(k > 0, "area requires k > 0");
        Self {
            cells,
            k,
            activity: ActivityLog::new(),
            phase: Phase::Wake,
            selection_mode: SelectionMode::HardKwta,
        }
    }

    /// Builder that sets the winner [`SelectionMode`] (F4 switch).
    #[inline]
    pub fn with_selection_mode(mut self, selection_mode: SelectionMode) -> Self {
        self.selection_mode = selection_mode;
        self
    }

    /// Select active cells according to [`Self::selection_mode`].
    pub fn select_winners(&self, scores: &[(CellId, f32)]) -> Vec<CellId> {
        match self.selection_mode {
            SelectionMode::HardKwta => crate::wta::k_wta(scores, self.effective_k()),
            SelectionMode::AllUnits => crate::wta::all_units_select(scores),
        }
    }

    /// Population size `N`.
    #[inline]
    pub fn len(&self) -> usize {
        (self.cells.end - self.cells.start) as usize
    }

    /// Always false for a valid area (constructor rejects empty ranges).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// True when `id` lies in this area's cell range.
    #[inline]
    pub fn contains(&self, id: CellId) -> bool {
        self.cells.contains(&id)
    }

    /// Effective WTA cap for this population (`min(k, N)`).
    #[inline]
    pub fn effective_k(&self) -> usize {
        self.k.min(self.len())
    }

    /// Log a firing cycle with `winners` active cells (GC7).
    pub fn log_activity(&mut self, winners: usize) {
        let n = self.len();
        let capped = winners.min(n);
        self.activity.record(n, capped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_defaults_to_hard_kwta() {
        let area = Area::new(2..10, 2);
        assert_eq!(area.selection_mode, SelectionMode::HardKwta);
        let scores = [(2, 0.2), (3, 0.9), (4, 0.5), (5, 0.8), (6, 0.0), (7, -1.0)];
        let winners = area.select_winners(&scores);
        assert_eq!(winners, vec![3, 5]);
    }

    #[test]
    fn selection_mode_all_units_activates_all_positive_and_logs_gc7() {
        let mut area = Area::new(2..10, 2).with_selection_mode(SelectionMode::AllUnits);
        assert_eq!(area.selection_mode, SelectionMode::AllUnits);
        let scores = [
            (2, 0.2),
            (3, 0.9),
            (4, 0.5),
            (5, 0.8),
            (6, 0.0),
            (7, -1.0),
            (8, f32::NAN),
            (9, f32::INFINITY),
        ];
        let winners_a = area.select_winners(&scores);
        let winners_b = area.select_winners(&scores);
        assert_eq!(winners_a, vec![2, 3, 4, 5]);
        assert_eq!(
            winners_a, winners_b,
            "AllUnits selection must be deterministic"
        );
        area.log_activity(winners_a.len());
        assert_eq!(area.activity.len(), 1);
        assert_eq!(area.activity.samples()[0].winners, 4);
        assert_eq!(area.activity.samples()[0].n, 8);
        assert!((area.activity.mean_activity_sparsity() - 0.5).abs() < 1e-6);
    }
}
