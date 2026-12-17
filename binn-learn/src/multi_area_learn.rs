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

use binn_areas::{PredictiveHierarchy, PredictiveMode, SettlingStats};
use binn_core::sparse::Csr;
use binn_core::Rng;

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

/// Running telemetry for variational free-energy settling across training steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FreeEnergyTracker {
    pub n_steps: u64,
    pub n_energy_decreased: u64,
    pub n_energy_non_decreased: u64,
    pub sum_fe_before: f64,
    pub sum_fe_after: f64,
    pub sum_reduction_ratio: f64,
    pub total_sparse_macs: u64,
}

impl FreeEnergyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, stats: &SettlingStats, extra_macs: u64) {
        self.n_steps += 1;
        if stats.energy_decreased {
            self.n_energy_decreased += 1;
        } else {
            self.n_energy_non_decreased += 1;
        }
        if stats.free_energy_before.is_finite() {
            self.sum_fe_before += f64::from(stats.free_energy_before);
        }
        if stats.free_energy_after.is_finite() {
            self.sum_fe_after += f64::from(stats.free_energy_after);
        }
        if stats.reduction_ratio.is_finite() {
            self.sum_reduction_ratio += f64::from(stats.reduction_ratio);
        }
        self.total_sparse_macs = self
            .total_sparse_macs
            .saturating_add(stats.sparse_macs)
            .saturating_add(extra_macs);
    }

    /// Mean post-settling / pre-settling free-energy ratio (`< 1.0` means decrease).
    pub fn mean_reduction_ratio(&self) -> f32 {
        if self.n_steps == 0 {
            return 1.0;
        }
        (self.sum_reduction_ratio / self.n_steps as f64) as f32
    }

    /// Fraction of training steps where free energy failed to decrease.
    pub fn non_decrease_fraction(&self) -> f32 {
        if self.n_steps == 0 {
            return 0.0;
        }
        self.n_energy_non_decreased as f32 / self.n_steps as f32
    }

    /// Mean sparse multiply-adds per training sample (settling + weight update).
    pub fn mean_macs_per_sample(&self) -> f64 {
        if self.n_steps == 0 {
            return 0.0;
        }
        self.total_sparse_macs as f64 / self.n_steps as f64
    }
}

/// Strictly local equilibrium Hebbian plasticity learner for
/// [`PredictiveHierarchy`] (Rao & Ballard 1999; Whittington & Bogacz 2017).
#[derive(Clone, Debug)]
pub struct PredictiveCodingLearner {
    pub eta_w: f32,
    pub lambda: f32,
    pub alpha_x: f32,
    pub k_steps: usize,
    pub tracker: FreeEnergyTracker,
}

impl PredictiveCodingLearner {
    pub fn new(eta_w: f32, lambda: f32, alpha_x: f32, k_steps: usize) -> Self {
        assert!(eta_w >= 0.0 && eta_w.is_finite());
        assert!(lambda >= 0.0 && lambda.is_finite());
        assert!(alpha_x > 0.0 && alpha_x.is_finite());
        Self {
            eta_w,
            lambda,
            alpha_x,
            k_steps,
            tracker: FreeEnergyTracker::new(),
        }
    }

    /// Local top-down weight update at settled equilibrium:
    ///
    /// `W_td[l][i,j] <- W_td[l][i,j] + eta_w * e_l[i] * f(x_{l+1}[j]) - lambda * W_td[l][i,j]`
    ///
    /// Returns the number of sparse multiply-adds performed.
    pub fn update_top_down_weights(
        &self,
        conn: &Csr,
        w_td: &mut [f32],
        e_lower: &[f32],
        f_upper: &[f32],
    ) -> u64 {
        assert_eq!(w_td.len(), conn.nnz(), "w_td must align with td_conn nnz");
        assert_eq!(e_lower.len(), conn.nrows());
        let mut macs = 0u64;
        for row in 0..conn.nrows() {
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            let err = e_lower[row];
            let scaled_err = self.eta_w * err;
            for edge in start..end {
                let col = conn.col[edge] as usize;
                let pre = f_upper[col];
                w_td[edge] += scaled_err * pre - self.lambda * w_td[edge];
            }
            macs += (end - start) as u64;
        }
        macs
    }

    /// Local feedforward encoder weight update at settled equilibrium:
    ///
    /// `W_ff[l][j,i] <- W_ff[l][j,i] + eta_w * e_{l+1}[j] * f(x_l[i]) - lambda * W_ff[l][j,i]`
    ///
    /// Returns the number of sparse multiply-adds performed.
    pub fn update_feedforward_weights(
        &self,
        conn: &Csr,
        w_ff: &mut [f32],
        e_upper: &[f32],
        f_lower: &[f32],
    ) -> u64 {
        assert_eq!(w_ff.len(), conn.nnz(), "w_ff must align with ff_conn nnz");
        assert_eq!(e_upper.len(), conn.nrows());
        let mut macs = 0u64;
        for row in 0..conn.nrows() {
            let start = conn.row_ptr[row] as usize;
            let end = conn.row_ptr[row + 1] as usize;
            let err = e_upper[row];
            let scaled_err = self.eta_w * err;
            for edge in start..end {
                let col = conn.col[edge] as usize;
                let pre = f_lower[col];
                w_ff[edge] += scaled_err * pre - self.lambda * w_ff[edge];
            }
            macs += (end - start) as u64;
        }
        macs
    }

    /// Run K-step variational settling with input (`x_0`) and target (`x_D`)
    /// clamped, then apply strictly local equilibrium Hebbian weight updates.
    ///
    /// No intermediate per-layer oracle targets are used; every weight update
    /// uses only adjacent area error and activation nodes.
    pub fn train_step(
        &mut self,
        hierarchy: &mut PredictiveHierarchy,
        input: &[f32],
        target: &[f32],
    ) -> SettlingStats {
        let init_macs = match hierarchy.mode {
            PredictiveMode::Discriminative => hierarchy.forward_initialize(input),
            PredictiveMode::TopDown => hierarchy.top_down_initialize(target),
        };
        let stats =
            hierarchy.settle_inference(self.k_steps, self.alpha_x, Some(input), Some(target));

        let n_areas = hierarchy.num_areas();
        let f_vals: Vec<Vec<f32>> = hierarchy
            .x
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .map(|&v| hierarchy.activation.apply(v))
                    .collect()
            })
            .collect();

        let mut update_macs = init_macs;
        for l in 0..n_areas - 1 {
            match hierarchy.mode {
                PredictiveMode::TopDown => {
                    update_macs += self.update_top_down_weights(
                        &hierarchy.td_conn[l],
                        &mut hierarchy.w_td[l],
                        &hierarchy.e[l],
                        &f_vals[l + 1],
                    );
                }
                PredictiveMode::Discriminative => {
                    update_macs += self.update_feedforward_weights(
                        &hierarchy.ff_conn[l],
                        &mut hierarchy.w_ff[l],
                        &hierarchy.e[l + 1],
                        &f_vals[l],
                    );
                }
            }
        }

        self.tracker.record(&stats, update_macs);
        stats
    }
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
    fn equilibrium_local_weight_updates_match_exact_backprop_on_3_layer_linear_probe() {
        use binn_areas::{PredictiveActivation, PredictiveHierarchy, PredictiveMode};

        // 3-layer linear probe: x_0 (dim 4) -> W_0 -> x_1 (dim 5) -> W_1 -> x_2 (dim 3).
        let mut h = PredictiveHierarchy::new_full_csr(
            &[4, 5, 3],
            0.4,
            PredictiveActivation::Linear,
            PredictiveMode::Discriminative,
            2026,
        );
        // Nudge precision beta on the output layer (Whittington & Bogacz 2017 Theorem 1).
        let beta = 1e-3f32;
        h.set_area_precision(2, beta);

        let input = [0.7f32, -0.4, 0.9, -0.2];
        let target = [1.0f32, -0.5, 0.25];

        // Compute exact analytical backpropagation gradients for L = 0.5 * ||y - W_1 W_0 x_0||^2.
        let _ = h.forward_initialize(&input);
        let h1 = h.x[1].clone();
        let y_hat = h.x[2].clone();
        let err_out: Vec<f32> = target
            .iter()
            .zip(y_hat.iter())
            .map(|(&y, &yh)| y - yh)
            .collect();

        // Exact -dL/dW_1[j, i] = err_out[j] * h1[i]
        let mut exact_dw1 = vec![0.0f32; h.w_ff[1].len()];
        for row in 0..h.ff_conn[1].nrows() {
            let start = h.ff_conn[1].row_ptr[row] as usize;
            let end = h.ff_conn[1].row_ptr[row + 1] as usize;
            for edge in start..end {
                let col = h.ff_conn[1].col[edge] as usize;
                exact_dw1[edge] = err_out[row] * h1[col];
            }
        }
        // Exact delta_1 = W_1^T * err_out, -dL/dW_0[j, i] = delta_1[j] * input[i]
        let mut delta_1 = vec![0.0f32; 5];
        for row in 0..h.ff_conn[1].nrows() {
            let start = h.ff_conn[1].row_ptr[row] as usize;
            let end = h.ff_conn[1].row_ptr[row + 1] as usize;
            for edge in start..end {
                let col = h.ff_conn[1].col[edge] as usize;
                delta_1[col] += h.w_ff[1][edge] * err_out[row];
            }
        }
        let mut exact_dw0 = vec![0.0f32; h.w_ff[0].len()];
        for row in 0..h.ff_conn[0].nrows() {
            let start = h.ff_conn[0].row_ptr[row] as usize;
            let end = h.ff_conn[0].row_ptr[row + 1] as usize;
            for edge in start..end {
                let col = h.ff_conn[0].col[edge] as usize;
                exact_dw0[edge] = delta_1[row] * input[col];
            }
        }

        let w0_before = h.w_ff[0].clone();
        let w1_before = h.w_ff[1].clone();

        // Settle to equilibrium and apply strictly local Hebbian weight updates.
        let eta_w = 1.0f32;
        let mut learner = PredictiveCodingLearner::new(eta_w, 0.0, 0.25, 120);
        let stats = learner.train_step(&mut h, &input, &target);
        assert!(stats.energy_decreased);
        assert!(learner.tracker.mean_macs_per_sample() > 0.0);

        let pc_dw0: Vec<f32> = h.w_ff[0]
            .iter()
            .zip(w0_before.iter())
            .map(|(&a, &b)| (a - b) / (eta_w * beta))
            .collect();
        let pc_dw1: Vec<f32> = h.w_ff[1]
            .iter()
            .zip(w1_before.iter())
            .map(|(&a, &b)| (a - b) / (eta_w * beta))
            .collect();

        for (idx, (&pc, &bp)) in pc_dw0.iter().zip(exact_dw0.iter()).enumerate() {
            assert!(
                (pc - bp).abs() < 5e-3,
                "layer 0 edge {idx}: pc={pc} vs exact_bp={bp}"
            );
        }
        for (idx, (&pc, &bp)) in pc_dw1.iter().zip(exact_dw1.iter()).enumerate() {
            assert!(
                (pc - bp).abs() < 5e-3,
                "layer 1 edge {idx}: pc={pc} vs exact_bp={bp}"
            );
        }
    }
}
