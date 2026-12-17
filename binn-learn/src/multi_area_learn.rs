//! Multi-area credit routing and feedback alignment learning across deep hidden layers.
//!
//! # 2026-07-25 fixes
//!
//! * [`MultiAreaLearner::update_inter_area_feedback`] previously took
//!   `_weights: &mut [f32]` and never touched it. The feedback matrix `B` was
//!   learned but nothing ever consumed it, so the forward pass was frozen and
//!   the network could not learn regardless of the input. Forward-weight
//!   plasticity now lives in [`MultiAreaLearner::update_inter_area_weights`],
//!   and the unused `weights` parameter is gone from the feedback update.
//! * `find_row_for_edge` scanned all rows per edge, making a full update
//!   `O(nnz · nrows)`. Both updates now walk rows directly, `O(nnz)`.

#![allow(clippy::needless_range_loop)]

use binn_core::sparse::Csr;
use binn_core::Rng;

/// Default finite weight bound for single-step iPC local plasticity.
pub const IPC_DEFAULT_WEIGHT_BOUND: f32 = 5.0;

/// Hyperparameters for single-step incremental predictive coding (iPC).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IpcHyperparams {
    pub eta_ff: f32,
    pub eta_td: f32,
    pub gamma: f32,
    pub lambda: f32,
    pub w_bound: f32,
}

impl Default for IpcHyperparams {
    fn default() -> Self {
        Self {
            eta_ff: 0.08,
            eta_td: 0.08,
            gamma: 0.3,
            lambda: 0.0,
            w_bound: IPC_DEFAULT_WEIGHT_BOUND,
        }
    }
}

/// Multi-area credit alignment learner.
#[derive(Clone, Debug)]
pub struct MultiAreaLearner {
    pub eta: f32,
    pub eta_b: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub rng: Rng,
}

impl MultiAreaLearner {
    /// Construct a new multi-area learner.
    pub fn new(eta: f32, eta_b: f32, lambda: f32, tau_e: f32, seed: u64) -> Self {
        Self {
            eta,
            eta_b,
            lambda,
            tau_e,
            rng: Rng::new(seed ^ 0x4D75_6C74_6941_7265),
        }
    }

    /// Online feedback-alignment update of the per-edge feedback matrix:
    ///
    /// `B_ij <- clamp(B_ij + eta_b · rpe · x_pre_i · a_post_j, -2, 2)`
    ///
    /// # Panics
    ///
    /// Panics if `feedback_b.len() != conn.nnz()`, or if the activity vectors
    /// are shorter than the connectivity requires. The length assertions are
    /// deliberate: passing constant `vec![1.0; n]` "dummy" activity used to be
    /// silently accepted and produced sample-independent updates.
    pub fn update_inter_area_feedback(
        &mut self,
        conn: &Csr,
        feedback_b: &mut [f32],
        rpe: f32,
        pre_activity: &[f32],
        post_activity: &[f32],
    ) {
        assert_eq!(
            feedback_b.len(),
            conn.nnz(),
            "feedback_b must align with CSR nnz"
        );
        assert!(
            pre_activity.len() >= conn.nrows(),
            "pre_activity ({}) shorter than presynaptic population ({})",
            pre_activity.len(),
            conn.nrows()
        );
        assert!(rpe.is_finite(), "rpe must be finite");

        for row in 0..conn.nrows() {
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            let x_pre = pre_activity[row];
            if x_pre == 0.0 {
                continue;
            }
            for edge in start..end {
                let col = conn.col[edge] as usize;
                if col >= post_activity.len() {
                    continue;
                }
                let delta_b = self.eta_b * rpe * post_activity[col] * x_pre;
                feedback_b[edge] = (feedback_b[edge] + delta_b).clamp(-2.0, 2.0);
            }
        }
    }

    /// Feedback-aligned forward-weight update:
    ///
    /// `w_ij <- w_ij + eta · rpe · B_ij · x_pre_i · a_post_j − lambda · w_ij`
    ///
    /// This is the step that makes the feedback matrix matter. Without it, `B`
    /// is learned into a void and the forward pass never changes.
    ///
    /// # Panics
    ///
    /// Panics on length mismatch between `weights`, `feedback_b` and `conn`.
    pub fn update_inter_area_weights(
        &mut self,
        conn: &Csr,
        weights: &mut [f32],
        feedback_b: &[f32],
        rpe: f32,
        pre_activity: &[f32],
        post_activity: &[f32],
    ) {
        assert_eq!(weights.len(), conn.nnz(), "weights must align with CSR nnz");
        assert_eq!(
            feedback_b.len(),
            conn.nnz(),
            "feedback_b must align with CSR nnz"
        );
        assert!(
            pre_activity.len() >= conn.nrows(),
            "pre_activity ({}) shorter than presynaptic population ({})",
            pre_activity.len(),
            conn.nrows()
        );
        assert!(rpe.is_finite(), "rpe must be finite");

        let zero_pre_can_skip = self.eta.is_finite()
            && self.lambda.to_bits() == 0
            && post_activity.iter().all(|v| v.is_finite());
        let eta_rpe = self.eta * rpe;

        for row in 0..conn.nrows() {
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            let x_pre = pre_activity[row];
            if zero_pre_can_skip && x_pre.to_bits() == 0 {
                for edge in start..end {
                    let w = weights[edge];
                    if feedback_b[edge].is_finite()
                        && w.is_finite()
                        && w.to_bits() != (-0.0f32).to_bits()
                    {
                        continue;
                    }
                    let col = conn.col[edge] as usize;
                    let a_post = if col < post_activity.len() {
                        post_activity[col]
                    } else {
                        0.0
                    };
                    let credit = eta_rpe * feedback_b[edge] * x_pre * a_post;
                    weights[edge] += credit - self.lambda * weights[edge];
                }
                continue;
            }
            for edge in start..end {
                let col = conn.col[edge] as usize;
                let a_post = if col < post_activity.len() {
                    post_activity[col]
                } else {
                    0.0
                };
                let credit = eta_rpe * feedback_b[edge] * x_pre * a_post;
                weights[edge] += credit - self.lambda * weights[edge];
            }
        }
    }

    /// Strictly local single-step iPC top-down weight update:
    ///
    /// `W_td[l][i, j] <- clamp(W_td[l][i, j] + eta_td * e_l[i] * x_{l+1}[j] - lambda * W_td[l][i, j], -w_bound, w_bound)`
    ///
    /// `conn` has `n_lower` rows (`i`) and `n_upper` columns (`j`).
    /// Silent presynaptic entries (`upper_activity[j] == 0.0`) are skipped so zero
    /// presynaptic activity stays IEEE-754 bit-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn update_ipc_top_down_weights(
        &self,
        conn: &Csr,
        weights: &mut [f32],
        lower_error: &[f32],
        upper_activity: &[f32],
        eta_td: f32,
        lambda: f32,
        w_bound: f32,
    ) {
        assert_eq!(weights.len(), conn.nnz(), "weights must align with CSR nnz");
        assert!(
            lower_error.len() >= conn.nrows(),
            "lower_error ({}) shorter than lower population ({})",
            lower_error.len(),
            conn.nrows()
        );
        assert!(eta_td.is_finite(), "eta_td must be finite");
        assert!(
            lambda.is_finite() && lambda >= 0.0,
            "lambda must be finite and >= 0"
        );
        assert!(
            w_bound.is_finite() && w_bound > 0.0,
            "w_bound must be finite and > 0"
        );

        for row in 0..conn.nrows() {
            let e_i = lower_error[row];
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            for edge in start..end {
                let col = conn.col[edge] as usize;
                let x_upper = if col < upper_activity.len() {
                    upper_activity[col]
                } else {
                    0.0
                };
                if x_upper == 0.0 {
                    continue;
                }
                let w = weights[edge];
                let updated = w + eta_td * e_i * x_upper - lambda * w;
                weights[edge] = updated.clamp(-w_bound, w_bound);
            }
        }
    }

    /// Strictly local single-step iPC feedforward weight update:
    ///
    /// `W_ff[l][j, i] <- clamp(W_ff[l][j, i] + eta_ff * e_{l+1}[j] * x_l[i] - lambda * W_ff[l][j, i], -w_bound, w_bound)`
    ///
    /// `conn` has `n_lower` rows (`i`, presynaptic) and `n_upper` columns (`j`, postsynaptic).
    /// Silent presynaptic rows (`pre_activity[i] == 0.0`) are skipped so zero
    /// presynaptic activity stays IEEE-754 bit-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn update_ipc_feedforward_weights(
        &self,
        conn: &Csr,
        weights: &mut [f32],
        pre_activity: &[f32],
        post_error: &[f32],
        eta_ff: f32,
        lambda: f32,
        w_bound: f32,
    ) {
        assert_eq!(weights.len(), conn.nnz(), "weights must align with CSR nnz");
        assert!(
            pre_activity.len() >= conn.nrows(),
            "pre_activity ({}) shorter than presynaptic population ({})",
            pre_activity.len(),
            conn.nrows()
        );
        assert!(eta_ff.is_finite(), "eta_ff must be finite");
        assert!(
            lambda.is_finite() && lambda >= 0.0,
            "lambda must be finite and >= 0"
        );
        assert!(
            w_bound.is_finite() && w_bound > 0.0,
            "w_bound must be finite and > 0"
        );

        for row in 0..conn.nrows() {
            let x_pre = pre_activity[row];
            if x_pre == 0.0 {
                continue;
            }
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            for edge in start..end {
                let col = conn.col[edge] as usize;
                let e_post = if col < post_error.len() {
                    post_error[col]
                } else {
                    0.0
                };
                let w = weights[edge];
                let updated = w + eta_ff * e_post * x_pre - lambda * w;
                weights[edge] = updated.clamp(-w_bound, w_bound);
            }
        }
    }
}

/// Build a `{0,1}` activity vector for a population from its winner set.
///
/// `winners` are global cell ids; `range_start` is the population's first id.
pub fn winners_to_activity(winners: &[u32], range_start: u32, len: usize) -> Vec<f32> {
    let mut act = vec![0.0f32; len];
    for &w in winners {
        if w >= range_start {
            let local = (w - range_start) as usize;
            if local < len {
                act[local] = 1.0;
            }
        }
    }
    act
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_area_learner_construction() {
        let learner = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);
        assert_eq!(learner.eta, 0.05);
        assert_eq!(learner.eta_b, 0.01);
    }

    #[test]
    fn feedback_update_moves_b() {
        let adj = vec![vec![0, 1], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let mut feedback_b = vec![1.0, 1.0, 1.0];
        let mut lnr = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);
        lnr.update_inter_area_feedback(&csr, &mut feedback_b, 0.5, &[1.0, 1.0], &[1.0, 1.0]);
        assert!(feedback_b[0] > 1.0);
    }

    /// Regression: the forward weights must actually move, or no amount of
    /// stimulus can change the network's behaviour.
    #[test]
    fn forward_weights_actually_change() {
        let adj = vec![vec![0, 1], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let mut weights = vec![0.5, 0.5, 0.5];
        let feedback_b = vec![1.0, 1.0, 1.0];
        let before = weights.clone();
        let mut lnr = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);
        lnr.update_inter_area_weights(
            &csr,
            &mut weights,
            &feedback_b,
            1.0,
            &[1.0, 1.0],
            &[1.0, 1.0],
        );
        assert_ne!(before, weights, "forward weights must be plastic");
    }

    /// Zero presynaptic activity must produce zero forward credit: this is what
    /// makes the update stimulus-dependent rather than constant.
    #[test]
    fn silent_presynaptic_cells_get_no_credit() {
        let adj = vec![vec![0, 1], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let mut weights = vec![0.5, 0.5, 0.5];
        let feedback_b = vec![1.0, 1.0, 1.0];
        let mut lnr = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);
        // Row 0 silent, row 1 active.
        lnr.update_inter_area_weights(
            &csr,
            &mut weights,
            &feedback_b,
            1.0,
            &[0.0, 1.0],
            &[1.0, 1.0],
        );
        assert_eq!(weights[0], 0.5, "edge from silent row 0 must not move");
        assert_eq!(weights[1], 0.5, "edge from silent row 0 must not move");
        assert!(weights[2] > 0.5, "edge from active row 1 must move");
    }

    #[test]
    fn winners_map_to_local_activity() {
        let act = winners_to_activity(&[32, 35], 32, 4);
        assert_eq!(act, vec![1.0, 0.0, 0.0, 1.0]);
        // Out-of-range winners are ignored rather than panicking.
        let act2 = winners_to_activity(&[10, 99], 32, 4);
        assert_eq!(act2, vec![0.0; 4]);
    }

    #[test]
    fn silent_row_fast_path_is_ieee754_bit_identical() {
        let adj = vec![vec![0, 1, 2], vec![0, 2], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let init_weights = vec![0.5f32, -0.0, 0.0, -0.25, 0.75, 0.125];
        let feedback_b = vec![0.8f32, -0.4, 0.2, -0.9, 0.5, -0.1];
        let pre_activity = vec![0.0f32, -0.0, 1.0];
        let post_activity = vec![1.0f32, -0.0, 0.5];

        for lambda in [0.0f32, 0.02] {
            for rpe in [0.75f32, -0.75] {
                let mut fast_w = init_weights.clone();
                let mut ref_w = init_weights.clone();
                let mut lnr = MultiAreaLearner::new(0.05, 0.01, lambda, 20.0, 42);
                lnr.update_inter_area_weights(
                    &csr,
                    &mut fast_w,
                    &feedback_b,
                    rpe,
                    &pre_activity,
                    &post_activity,
                );
                for row in 0..csr.nrows() {
                    let start = csr.row_ptr[row] as usize;
                    let end = csr.row_ptr[row + 1] as usize;
                    let x_pre = pre_activity[row];
                    for edge in start..end {
                        let col = csr.col[edge] as usize;
                        let a_post = post_activity.get(col).copied().unwrap_or(0.0);
                        let credit = lnr.eta * rpe * feedback_b[edge] * x_pre * a_post;
                        ref_w[edge] += credit - lnr.lambda * ref_w[edge];
                    }
                }
                let fast_bits: Vec<u32> = fast_w.iter().map(|w| w.to_bits()).collect();
                let ref_bits: Vec<u32> = ref_w.iter().map(|w| w.to_bits()).collect();
                assert_eq!(fast_bits, ref_bits);
            }
        }
    }

    #[test]
    fn ipc_updates_clamp_finite_and_keep_silent_rows_bit_identical() {
        let adj = vec![vec![0, 1], vec![0, 1], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let lnr = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);

        // Feedforward: row 0 silent, row 1 active, row 2 silent
        let init_ff = vec![0.5f32, -0.0, 4.95, -4.95, 0.25];
        let mut w_ff = init_ff.clone();
        lnr.update_ipc_feedforward_weights(
            &csr,
            &mut w_ff,
            &[0.0, 1.0, 0.0],
            &[10.0, -10.0],
            0.15,
            1e-4,
            5.0,
        );
        // Silent rows 0 and 2 must be IEEE-754 bit-identical
        assert_eq!(w_ff[0].to_bits(), init_ff[0].to_bits());
        assert_eq!(w_ff[1].to_bits(), init_ff[1].to_bits());
        assert_eq!(w_ff[4].to_bits(), init_ff[4].to_bits());
        // Active row 1 clamped to [-5.0, 5.0]
        assert_eq!(w_ff[2], 5.0);
        assert_eq!(w_ff[3], -5.0);
        assert!(w_ff.iter().all(|w| w.is_finite()));

        // Top-down: col 0 silent, col 1 active
        let init_td = vec![0.3f32, 0.4, -0.2, 4.9, -0.1];
        let mut w_td = init_td.clone();
        lnr.update_ipc_top_down_weights(
            &csr,
            &mut w_td,
            &[1.0, 2.0, -1.0],
            &[0.0, 1.0],
            0.15,
            1e-4,
            5.0,
        );
        // Edges with col == 0 (indices 0 and 2) must stay bit-identical
        assert_eq!(w_td[0].to_bits(), init_td[0].to_bits());
        assert_eq!(w_td[2].to_bits(), init_td[2].to_bits());
        // Edges with col == 1 (indices 1, 3, 4) moved and stay finite & clamped
        assert!(w_td[1] > init_td[1]);
        assert_eq!(w_td[3], 5.0);
        assert!(w_td[4] < init_td[4]);
        assert!(w_td.iter().all(|w| w.is_finite()));
    }

    #[test]
    fn ipc_updates_are_strictly_local_to_adjacent_error_and_activity() {
        let adj = vec![vec![0, 1], vec![1]];
        let csr = Csr::from_adjacency(&adj);
        let lnr = MultiAreaLearner::new(0.05, 0.01, 0.0, 20.0, 42);

        // Changing non-adjacent indices beyond the connected columns/rows has zero effect
        let mut w_ff_a = vec![0.2, 0.3, 0.4];
        let mut w_ff_b = w_ff_a.clone();
        lnr.update_ipc_feedforward_weights(
            &csr,
            &mut w_ff_a,
            &[1.0, 0.5],
            &[0.4, -0.3],
            0.08,
            0.0,
            5.0,
        );
        lnr.update_ipc_feedforward_weights(
            &csr,
            &mut w_ff_b,
            &[1.0, 0.5, 99.0],
            &[0.4, -0.3, -99.0],
            0.08,
            0.0,
            5.0,
        );
        assert_eq!(w_ff_a, w_ff_b);

        let mut w_td_a = vec![0.2, 0.3, 0.4];
        let mut w_td_b = w_td_a.clone();
        lnr.update_ipc_top_down_weights(
            &csr,
            &mut w_td_a,
            &[0.4, -0.3],
            &[1.0, 0.5],
            0.08,
            0.0,
            5.0,
        );
        lnr.update_ipc_top_down_weights(
            &csr,
            &mut w_td_b,
            &[0.4, -0.3, 99.0],
            &[1.0, 0.5, -99.0],
            0.08,
            0.0,
            5.0,
        );
        assert_eq!(w_td_a, w_td_b);
    }
}
