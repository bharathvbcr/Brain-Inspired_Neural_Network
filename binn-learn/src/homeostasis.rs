//! Per-cell local homeostatic synaptic scaling (C2 bounded excitatory plasticity).
//!
//! Tracks each postsynaptic cell's recent firing rate over a fixed sliding
//! window and multiplicatively rescales its incoming excitatory afferent
//! synapses (`afferent_pre -> hidden_cells`) toward a positive target afferent
//! L1 norm — **without requiring non-zero eligibility** (`e == 0` silent cells
//! still recover).
//!
//! Purely local (no task IDs, no phase-boundary notifications, no replay
//! buffer, no dense matrix multiplications, deterministic under GC3).

use std::ops::Range;

use binn_engine::{CellId, Engine};

/// Local per-cell homeostatic synaptic scaler over a sliding trial window.
#[derive(Clone, Debug)]
pub struct HomeostaticScaler {
    /// Postsynaptic population whose firing rates and afferents are regulated.
    hidden_cells: Range<CellId>,
    /// Presynaptic afferent range (e.g., input cells `0..n_in`).
    afferent_pre: Range<CellId>,
    /// Sliding window length in trials (`>= 1`).
    window: usize,
    /// Target firing rate per trial (typically `k_wta / n_hidden`).
    target_rate: f32,
    /// Positive target afferent L1 norm per postsynaptic cell.
    target_norm: f32,
    /// Multiplicative relaxation rate per trial in `(0, 1]`.
    scale_rate: f32,
    /// Damping factor applied to target norm when `rate > target_rate`.
    overactivity_damping: f32,
    /// Strictly positive excitatory lower bound per synapse.
    w_min: f32,
    /// Positive excitatory upper bound per synapse.
    w_max: f32,
    /// Flat ring buffer of shape `window * n_hidden` storing `0` or `1`.
    history: Vec<u8>,
    /// Running firing count per hidden cell over the active window.
    fire_counts: Vec<u32>,
    /// Current ring-buffer write slot in `0..window`.
    cursor: usize,
    /// Total trials recorded so far.
    trials_seen: usize,
}

impl HomeostaticScaler {
    /// Construct a new local homeostatic scaler.
    ///
    /// # Panics
    ///
    /// Panics if `hidden_cells` is empty, `window == 0`, or numeric parameters
    /// are non-finite / out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_cells: Range<CellId>,
        afferent_pre: Range<CellId>,
        window: usize,
        target_rate: f32,
        target_norm: f32,
        scale_rate: f32,
        overactivity_damping: f32,
        w_min: f32,
        w_max: f32,
    ) -> Self {
        assert!(
            !hidden_cells.is_empty(),
            "hidden_cells range must be non-empty"
        );
        assert!(window > 0, "homeostasis window must be > 0");
        assert!(
            target_rate.is_finite() && (0.0..=1.0).contains(&target_rate),
            "target_rate must be finite in [0, 1] (got {target_rate})"
        );
        assert!(
            target_norm.is_finite() && target_norm > 0.0,
            "target_norm must be finite and > 0 (got {target_norm})"
        );
        assert!(
            scale_rate.is_finite() && scale_rate > 0.0 && scale_rate <= 1.0,
            "scale_rate must be finite in (0, 1] (got {scale_rate})"
        );
        assert!(
            overactivity_damping.is_finite() && overactivity_damping >= 0.0,
            "overactivity_damping must be finite and >= 0 (got {overactivity_damping})"
        );
        assert!(
            w_min.is_finite() && w_min > 0.0,
            "w_min must be finite and > 0 (got {w_min})"
        );
        assert!(
            w_max.is_finite() && w_max >= w_min,
            "w_max must be finite and >= w_min (got {w_max} < {w_min})"
        );

        let n_hidden = (hidden_cells.end - hidden_cells.start) as usize;
        Self {
            hidden_cells,
            afferent_pre,
            window,
            target_rate,
            target_norm,
            scale_rate,
            overactivity_damping,
            w_min,
            w_max,
            history: vec![0u8; window * n_hidden],
            fire_counts: vec![0u32; n_hidden],
            cursor: 0,
            trials_seen: 0,
        }
    }

    /// Number of hidden cells tracked.
    #[inline]
    pub fn n_hidden(&self) -> usize {
        (self.hidden_cells.end - self.hidden_cells.start) as usize
    }

    /// Total trials observed so far.
    #[inline]
    pub fn trials_seen(&self) -> usize {
        self.trials_seen
    }

    /// Current sliding-window firing rate for hidden cell `cell`.
    pub fn firing_rate(&self, cell: CellId) -> f32 {
        if !self.hidden_cells.contains(&cell) || self.trials_seen == 0 {
            return 0.0;
        }
        let idx = (cell - self.hidden_cells.start) as usize;
        let denom = self.trials_seen.min(self.window) as f32;
        self.fire_counts[idx] as f32 / denom
    }

    /// Record which hidden cells fired in the completed trial.
    pub fn record_activity(&mut self, active_cells: &[CellId]) {
        let n_hidden = self.n_hidden();
        let row_offset = self.cursor * n_hidden;

        // Evict the oldest slot for every cell before writing the new trial.
        for i in 0..n_hidden {
            let old = self.history[row_offset + i];
            if old != 0 {
                self.fire_counts[i] -= 1;
                self.history[row_offset + i] = 0;
            }
        }

        // Mark active cells in this trial (deduplicated via the row slot).
        for &cell in active_cells {
            if self.hidden_cells.contains(&cell) {
                let i = (cell - self.hidden_cells.start) as usize;
                if self.history[row_offset + i] == 0 {
                    self.history[row_offset + i] = 1;
                    self.fire_counts[i] += 1;
                }
            }
        }

        self.cursor = (self.cursor + 1) % self.window;
        self.trials_seen += 1;
    }

    /// Apply local homeostatic synaptic scaling to all `afferent_pre -> hidden_cells`
    /// synapses in `engine`, regardless of synapse eligibility.
    ///
    /// Returns the number of synapses touched.
    pub fn apply(&self, engine: &mut Engine) -> usize {
        let denom = self.trials_seen.min(self.window).max(1) as f32;
        let mut touched = 0usize;
        let start = self.hidden_cells.start;
        let end = self.hidden_cells.end;

        for cell in start..end {
            let idx = (cell - start) as usize;
            let rate = self.fire_counts[idx] as f32 / denom;

            // Compute current positive afferent L1 norm and fan-in.
            let mut norm = 0.0f32;
            let mut fan_in = 0usize;
            for (pre, edge) in engine.conn_rev.incoming(cell as usize) {
                if self.afferent_pre.contains(&pre) {
                    let w = engine.edge_w[edge as usize].max(self.w_min);
                    norm += w;
                    fan_in += 1;
                }
            }
            if fan_in == 0 {
                continue;
            }

            // Homeostatic synaptic scaling:
            // - Silent / under-active cells (rate <= target_rate): rescale UPWARD
            //   toward `target_norm` only when `norm < target_norm`, so previously
            //   learned assemblies that are currently quiescent are never erased.
            // - Over-active cells (rate > target_rate): apply gentle upper-norm
            //   regulation only when `overactivity_damping > 0` and `norm > cap`.
            let desired_norm = if rate <= self.target_rate {
                if norm < self.target_norm {
                    norm + self.scale_rate * (self.target_norm - norm)
                } else {
                    continue;
                }
            } else if self.overactivity_damping > 0.0 {
                let excess = rate - self.target_rate;
                let cap = self.target_norm / (1.0 + self.overactivity_damping * excess);
                if norm > cap {
                    norm + self.scale_rate * (cap - norm)
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let scale = if norm > 1e-12 {
                desired_norm / norm
            } else {
                1.0
            };

            for (pre, edge) in engine.conn_rev.incoming(cell as usize) {
                if self.afferent_pre.contains(&pre) {
                    let e = edge as usize;
                    let base_w = engine.edge_w[e].max(self.w_min);
                    let new_w = (base_w * scale).clamp(self.w_min, self.w_max);
                    if engine.edge_w[e].to_bits() != new_w.to_bits() {
                        engine.edge_w[e] = new_w;
                        engine.syn.set_weight_keeping_delay(e, new_w);
                    }
                    touched += 1;
                }
            }
        }

        touched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Csr;

    fn make_two_hidden_engine(w0: f32, w1: f32) -> Engine {
        // 2 inputs (0, 1) -> 2 hidden (2, 3)
        let mut eng = Engine::with_cells(4);
        let rows = vec![vec![2u32], vec![3u32], vec![], vec![]];
        let conn = Csr::from_adjacency(&rows);
        eng.set_connectivity(conn, vec![w0, w1]);
        eng
    }

    #[test]
    fn silent_cell_recovers_without_eligibility() {
        let mut eng = make_two_hidden_engine(0.01, 0.50);
        // Zero eligibility everywhere; cell 2 stays silent while cell 3 fires.
        let mut scaler = HomeostaticScaler::new(2..4, 0..2, 10, 0.5, 0.40, 0.25, 0.5, 0.01, 2.0);
        for _ in 0..10 {
            scaler.record_activity(&[3]);
            scaler.apply(&mut eng);
        }
        assert!(
            eng.edge_w[0] > 0.30,
            "silent cell afferent should scale up toward target norm, got {}",
            eng.edge_w[0]
        );
        assert!(
            eng.edge_w[1] < 0.50,
            "over-active cell afferent should damp slightly, got {}",
            eng.edge_w[1]
        );
        assert!(eng.edge_w[0] >= 0.01 && eng.edge_w[1] >= 0.01);
        assert_eq!(
            eng.edge_w[0].to_bits(),
            eng.syn.get(0).unwrap().weight.to_bits()
        );
        assert_eq!(
            eng.edge_w[1].to_bits(),
            eng.syn.get(1).unwrap().weight.to_bits()
        );
    }

    #[test]
    fn homeostasis_is_bit_deterministic() {
        let mut e1 = make_two_hidden_engine(0.05, 0.45);
        let mut e2 = make_two_hidden_engine(0.05, 0.45);
        let mut s1 = HomeostaticScaler::new(2..4, 0..2, 8, 0.5, 0.35, 0.2, 0.4, 0.02, 1.5);
        let mut s2 = HomeostaticScaler::new(2..4, 0..2, 8, 0.5, 0.35, 0.2, 0.4, 0.02, 1.5);
        for step in 0..12 {
            let active = if step % 3 == 0 { vec![2] } else { vec![3] };
            s1.record_activity(&active);
            s2.record_activity(&active);
            s1.apply(&mut e1);
            s2.apply(&mut e2);
        }
        for (a, b) in e1.edge_w.iter().zip(e2.edge_w.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
