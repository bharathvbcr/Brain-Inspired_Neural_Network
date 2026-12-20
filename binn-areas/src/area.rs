//! Area population + GC7 activity-sparsity log hooks (U06).

use std::fmt;
use std::ops::Range;

use binn_engine::CellId;

/// Minimum active-unit fraction numerator/denominator for compositional areas:
/// `effective_k() * COMPOSITIONAL_SPARSITY_DENOM >= len()` (25% active floor).
pub const COMPOSITIONAL_SPARSITY_DENOM: usize = 4;

/// Error returned when a compositional [`Area`] violates the 25% active-unit
/// k-WTA sparsity floor (`effective_k() * 4 < len()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositionalSparsityError {
    /// Population size `N`.
    pub n: usize,
    /// Requested WTA cap `k`.
    pub k: usize,
    /// Effective WTA cap `min(k, N)`.
    pub effective_k: usize,
    /// Minimum `k` required to satisfy the 25% compositional floor (`ceil(N / 4)`).
    pub min_k: usize,
}

impl fmt::Display for CompositionalSparsityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "compositional area sparsity floor violated: effective_k={} / N={} ({:.2}%) < 25.00% (requires k >= {})",
            self.effective_k,
            self.n,
            if self.n == 0 {
                0.0
            } else {
                (self.effective_k as f64 / self.n as f64) * 100.0
            },
            self.min_k
        )
    }
}

impl std::error::Error for CompositionalSparsityError {}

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
    /// Whether this area is a compositional transition layer subject to the
    /// 25% active-unit k-WTA sparsity floor (`effective_k() * 4 >= len()`).
    pub compositional: bool,
}

impl Area {
    /// Area over `cells` with WTA cap `k`.
    ///
    /// Non-compositional by default so sensory/C1/C2 areas keep their existing
    /// sparsity budgets unchanged. Use [`Self::new_compositional`] or
    /// [`Self::try_new_compositional`] for compositional transition layers.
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
            compositional: false,
        }
    }

    /// Minimum `k` required to satisfy the 25% compositional sparsity floor
    /// for a population of size `n` (`ceil(n / 4)`, at least 1).
    #[inline]
    pub const fn min_compositional_k(n: usize) -> usize {
        let min_k = n.div_ceil(COMPOSITIONAL_SPARSITY_DENOM);
        if min_k == 0 {
            1
        } else {
            min_k
        }
    }

    /// Fallible constructor for a compositional [`Area`] that enforces the
    /// 25% k-WTA sparsity floor (`effective_k() * 4 >= len()`).
    ///
    /// # Panics
    ///
    /// Panics if `cells` is empty or `k == 0`.
    pub fn try_new_compositional(
        cells: Range<CellId>,
        k: usize,
    ) -> Result<Self, CompositionalSparsityError> {
        let mut area = Self::new(cells, k);
        area.compositional = true;
        area.validate_compositional_sparsity()?;
        Ok(area)
    }

    /// Constructor for a compositional [`Area`] that enforces the 25% k-WTA
    /// sparsity floor (`effective_k() * 4 >= len()`).
    ///
    /// # Panics
    ///
    /// Panics if `cells` is empty, `k == 0`, or `effective_k() * 4 < len()`.
    pub fn new_compositional(cells: Range<CellId>, k: usize) -> Self {
        Self::try_new_compositional(cells, k).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Validate that this area satisfies the compositional 25% active-unit
    /// floor (`effective_k() * 4 >= len()`) when `self.compositional` is true.
    ///
    /// Non-compositional areas always return `Ok(())`.
    pub fn validate_compositional_sparsity(&self) -> Result<(), CompositionalSparsityError> {
        if !self.compositional {
            return Ok(());
        }
        let n = self.len();
        let eff_k = self.effective_k();
        if eff_k.saturating_mul(COMPOSITIONAL_SPARSITY_DENOM) < n {
            return Err(CompositionalSparsityError {
                n,
                k: self.k,
                effective_k: eff_k,
                min_k: Self::min_compositional_k(n),
            });
        }
        Ok(())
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
    fn compositional_area_accepts_25_percent_and_above() {
        let area = Area::try_new_compositional(0..32, 8).expect("k=8, N=32 is 25%");
        assert!(area.compositional);
        assert_eq!(area.len(), 32);
        assert_eq!(area.effective_k(), 8);
        assert!(area.validate_compositional_sparsity().is_ok());

        let denser = Area::new_compositional(0..32, 12);
        assert_eq!(denser.effective_k(), 12);
        assert!(denser.validate_compositional_sparsity().is_ok());

        // Non-multiple of 4: ceil(5 / 4) = 2.
        assert_eq!(Area::min_compositional_k(5), 2);
        assert!(Area::try_new_compositional(0..5, 2).is_ok());
    }

    #[test]
    fn compositional_area_rejects_below_25_percent() {
        let err_k1 = Area::try_new_compositional(0..32, 1).unwrap_err();
        assert_eq!(
            err_k1,
            CompositionalSparsityError {
                n: 32,
                k: 1,
                effective_k: 1,
                min_k: 8,
            }
        );

        let err_k7 = Area::try_new_compositional(0..32, 7).unwrap_err();
        assert_eq!(err_k7.min_k, 8);
        assert_eq!(err_k7.effective_k, 7);

        // Non-multiple of 4: k=1 of N=5 is 20% < 25%.
        assert!(Area::try_new_compositional(0..5, 1).is_err());
    }

    #[test]
    #[should_panic(expected = "compositional area sparsity floor violated")]
    fn new_compositional_panics_below_25_percent() {
        let _ = Area::new_compositional(0..32, 1);
    }

    #[test]
    fn non_compositional_area_preserves_ultra_sparse_settings() {
        let sensory = Area::new(0..32, 1);
        assert!(!sensory.compositional);
        assert_eq!(sensory.effective_k(), 1);
        assert!(sensory.validate_compositional_sparsity().is_ok());
    }

    #[test]
    fn compositional_area_logs_deterministic_activity_sparsity() {
        let mut area = Area::new_compositional(0..32, 8);
        area.log_activity(8);
        area.log_activity(8);
        assert_eq!(area.activity.len(), 2);
        assert!((area.activity.mean_activity_sparsity() - 0.25).abs() < 1e-6);
        assert!(area
            .activity
            .samples()
            .iter()
            .all(|s| s.activity_sparsity >= 0.25));
    }
}
