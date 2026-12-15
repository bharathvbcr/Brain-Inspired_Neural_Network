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

/// Winner selection mode for an [`Area`] (F4 in transfer gap decomposition).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectionMode {
    /// Hard k-WTA: at most `k` highest-scoring cells fire and receive credit.
    #[default]
    HardKwta,
    /// All-units selection: every finite-scored cell in the population fires
    /// and receives credit (bypasses `k_wta`).
    AllUnits,
}

/// Neural area: a contiguous population with a shared k-WTA cap.
#[derive(Clone, Debug)]
pub struct Area {
    /// Inclusive-exclusive cell-id range owned by this area.
    pub cells: Range<CellId>,
    /// Maximum winners per cycle.
    pub k: usize,
    /// Selection mode (`HardKwta` by default; `AllUnits` bypasses `k_wta`).
    pub selection_mode: SelectionMode,
    /// Per-cycle activity log (GC7 hook).
    pub activity: ActivityLog,
    /// Operating phase for contrastive wake-sleep.
    pub phase: Phase,
}

impl Area {
    /// Area over `cells` with WTA cap `k` and default [`SelectionMode::HardKwta`].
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
            selection_mode: SelectionMode::HardKwta,
            activity: ActivityLog::new(),
            phase: Phase::Wake,
        }
    }

    /// Configure the winner [`SelectionMode`] for this area.
    #[inline]
    pub fn with_selection_mode(mut self, mode: SelectionMode) -> Self {
        self.selection_mode = mode;
        self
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

    /// Select active cells according to [`Self::selection_mode`].
    ///
    /// Under [`SelectionMode::HardKwta`], delegates to [`crate::wta::k_wta`]
    /// with [`Self::effective_k`]. Under [`SelectionMode::AllUnits`], bypasses
    /// `k_wta` and returns every finite-scored cell in ascending `CellId` order.
    pub fn select_winners(&self, scores: &[(CellId, f32)]) -> Vec<CellId> {
        match self.selection_mode {
            SelectionMode::HardKwta => crate::wta::k_wta(scores, self.effective_k()),
            SelectionMode::AllUnits => {
                let mut winners: Vec<CellId> = scores
                    .iter()
                    .filter(|&&(_, s)| s.is_finite())
                    .map(|&(id, _)| id)
                    .collect();
                winners.sort_unstable();
                winners
            }
        }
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
    fn selection_mode_defaults_to_hard_kwta() {
        let area = Area::new(0..8, 2);
        assert_eq!(area.selection_mode, SelectionMode::HardKwta);
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0)];
        assert_eq!(area.select_winners(&scores), vec![1, 3]);
    }

    #[test]
    fn all_units_mode_bypasses_kwta_and_logs_full_sparsity() {
        let mut area = Area::new(0..4, 1).with_selection_mode(SelectionMode::AllUnits);
        assert_eq!(area.selection_mode, SelectionMode::AllUnits);
        let scores = [(3, 0.2), (1, 5.0), (0, 1.0), (2, f32::NAN)];
        let winners = area.select_winners(&scores);
        assert_eq!(winners, vec![0, 1, 3]);
        area.log_activity(winners.len());
        assert_eq!(area.activity.len(), 1);
        assert!((area.activity.mean_activity_sparsity() - 0.75).abs() < 1e-6);
    }
}
