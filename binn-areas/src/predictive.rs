//! Predictive coding inter-area projections, error nodes, and K-step
//! variational free-energy settling hierarchies (Rao & Ballard 1999;
//! Whittington & Bogacz 2017; Millidge et al. 2022).

use binn_core::{Csr, Rng};
use binn_engine::CellId;

use crate::wta::k_wta_in_place;

/// Inter-area top-down feedback projection predicting lower-area activity.
#[derive(Clone, Debug)]
pub struct PredictiveAreaProjection {
    pub feedback_conn: Csr,
    pub weights: Vec<f32>,
    pub n_lower: usize,
    pub n_upper: usize,
}

impl PredictiveAreaProjection {
    pub fn new(n_lower: usize, n_upper: usize, feedback_conn: Csr, initial_weight: f32) -> Self {
        let nnz = feedback_conn.nnz();
        Self {
            feedback_conn,
            weights: vec![initial_weight; nnz],
            n_lower,
            n_upper,
        }
    }

    /// Predict lower-area activities from upper-area activities.
    pub fn predict(&self, upper_activities: &[f32]) -> Vec<f32> {
        assert_eq!(upper_activities.len(), self.n_upper);
        let mut pred = vec![0.0f32; self.n_lower];
        for (row, p) in pred.iter_mut().enumerate() {
            let cols = self.feedback_conn.row_cols(row);
            let row_start = self.feedback_conn.row_ptr[row] as usize;
            for (idx, &col) in cols.iter().enumerate() {
                *p += self.weights[row_start + idx] * upper_activities[col as usize];
            }
        }
        pred
    }

    /// Compute elementwise prediction error: e = a_lower - a_pred
    pub fn prediction_error(&self, lower_activities: &[f32], upper_activities: &[f32]) -> Vec<f32> {
        let pred = self.predict(upper_activities);
        assert_eq!(lower_activities.len(), pred.len());
        lower_activities
            .iter()
            .zip(pred.iter())
            .map(|(&a, &p)| a - p)
            .collect()
    }
}

/// Elementwise nonlinearity `f(x)` used by predictive coding value nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictiveActivation {
    Linear,
    Tanh,
    Relu,
}

impl PredictiveActivation {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::Linear => x,
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
        }
    }

    #[inline]
    pub fn deriv(self, x: f32) -> f32 {
        match self {
            Self::Linear => 1.0,
            Self::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Direction of the generative / predictive model in [`PredictiveHierarchy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictiveMode {
    /// Generative top-down predictive coding (Rao & Ballard 1999):
    /// `e_l = pi_l * (x_l - W_td[l] * f(x_{l+1}))` and
    /// `dx_l = -e_l + f'(x_l) * (W_td[l-1]^T * e_{l-1})`.
    TopDown,
    /// Discriminative feedforward predictive coding (Whittington & Bogacz 2017):
    /// `e_{l+1} = pi_{l+1} * (x_{l+1} - W_ff[l] * f(x_l))` and
    /// `dx_l = -e_l + f'(x_l) * (W_ff[l]^T * e_{l+1})`.
    Discriminative,
}

/// Per-sample telemetry returned by [`PredictiveHierarchy::settle_inference`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettlingStats {
    pub free_energy_before: f32,
    pub free_energy_after: f32,
    pub reduction_ratio: f32,
    pub energy_decreased: bool,
    pub k_steps: usize,
    pub sparse_macs: u64,
}

/// Multi-area variational predictive coding hierarchy with continuous value
/// nodes `x_l`, precision weights `pi_l`, error nodes `e_l`, and sparse CSR
/// top-down (`W_td`) and feedforward (`W_ff`) projections.
#[derive(Clone, Debug)]
pub struct PredictiveHierarchy {
    pub area_sizes: Vec<usize>,
    /// Continuous value nodes `x[l]` for area `l`.
    pub x: Vec<Vec<f32>>,
    /// Precision weights `pi[l]` for area `l` (strictly positive).
    pub pi: Vec<Vec<f32>>,
    /// Prediction error nodes `e[l]` for area `l`.
    pub e: Vec<Vec<f32>>,
    /// Top-down sparse CSR connectivity `td_conn[l]` (`n_l` rows × `n_{l+1}` cols).
    pub td_conn: Vec<Csr>,
    /// Top-down synaptic weights `w_td[l]` aligned with `td_conn[l]`.
    pub w_td: Vec<Vec<f32>>,
    /// Feedforward sparse CSR connectivity `ff_conn[l]` (`n_{l+1}` rows × `n_l` cols).
    pub ff_conn: Vec<Csr>,
    /// Feedforward synaptic weights `w_ff[l]` aligned with `ff_conn[l]`.
    pub w_ff: Vec<Vec<f32>>,
    pub activation: PredictiveActivation,
    pub mode: PredictiveMode,
    /// Reusable scratch buffers for zero-allocation settling ticks.
    f_scratch: Vec<Vec<f32>>,
    dx_scratch: Vec<Vec<f32>>,
}

impl PredictiveHierarchy {
    /// Construct a hierarchy with explicit sparse CSR connectivity and weights.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        area_sizes: Vec<usize>,
        td_conn: Vec<Csr>,
        w_td: Vec<Vec<f32>>,
        ff_conn: Vec<Csr>,
        w_ff: Vec<Vec<f32>>,
        activation: PredictiveActivation,
        mode: PredictiveMode,
    ) -> Self {
        let n_areas = area_sizes.len();
        assert!(
            n_areas >= 2,
            "PredictiveHierarchy requires at least 2 areas"
        );
        let n_links = n_areas - 1;
        assert_eq!(td_conn.len(), n_links);
        assert_eq!(w_td.len(), n_links);
        assert_eq!(ff_conn.len(), n_links);
        assert_eq!(w_ff.len(), n_links);
        for l in 0..n_links {
            assert_eq!(td_conn[l].nrows(), area_sizes[l]);
            assert_eq!(w_td[l].len(), td_conn[l].nnz());
            assert_eq!(ff_conn[l].nrows(), area_sizes[l + 1]);
            assert_eq!(w_ff[l].len(), ff_conn[l].nnz());
        }

        let x = area_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        let pi = area_sizes.iter().map(|&n| vec![1.0f32; n]).collect();
        let e = area_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        let f_scratch = area_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        let dx_scratch = area_sizes.iter().map(|&n| vec![0.0f32; n]).collect();

        Self {
            area_sizes,
            x,
            pi,
            e,
            td_conn,
            w_td,
            ff_conn,
            w_ff,
            activation,
            mode,
            f_scratch,
            dx_scratch,
        }
    }

    /// Construct a fully-connected (as CSR) predictive hierarchy with seeded
    /// uniform random weights in `[-init_scale, init_scale]`.
    pub fn new_full_csr(
        area_sizes: &[usize],
        init_scale: f32,
        activation: PredictiveActivation,
        mode: PredictiveMode,
        seed: u64,
    ) -> Self {
        assert!(
            area_sizes.len() >= 2,
            "PredictiveHierarchy requires at least 2 areas"
        );
        let mut rng = Rng::new(seed ^ 0x5043_4849_4552_0001);
        let n_links = area_sizes.len() - 1;
        let mut td_conn = Vec::with_capacity(n_links);
        let mut w_td = Vec::with_capacity(n_links);
        let mut ff_conn = Vec::with_capacity(n_links);
        let mut w_ff = Vec::with_capacity(n_links);

        for l in 0..n_links {
            let n_lo = area_sizes[l];
            let n_hi = area_sizes[l + 1];
            let td_adj: Vec<Vec<u32>> = (0..n_lo).map(|_| (0..n_hi as u32).collect()).collect();
            let td_c = Csr::from_adjacency(&td_adj);
            let td_scale = init_scale / (n_hi as f32).sqrt();
            let td_w: Vec<f32> = (0..td_c.nnz())
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * td_scale)
                .collect();

            let ff_adj: Vec<Vec<u32>> = (0..n_hi).map(|_| (0..n_lo as u32).collect()).collect();
            let ff_c = Csr::from_adjacency(&ff_adj);
            let ff_scale = init_scale / (n_lo as f32).sqrt();
            let ff_w: Vec<f32> = (0..ff_c.nnz())
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * ff_scale)
                .collect();

            td_conn.push(td_c);
            w_td.push(td_w);
            ff_conn.push(ff_c);
            w_ff.push(ff_w);
        }

        Self::new(
            area_sizes.to_vec(),
            td_conn,
            w_td,
            ff_conn,
            w_ff,
            activation,
            mode,
        )
    }

    /// Number of areas `L` in the hierarchy.
    #[inline]
    pub fn num_areas(&self) -> usize {
        self.area_sizes.len()
    }

    /// Total number of sparse synaptic parameters across `W_ff` (or `W_td`).
    pub fn ff_param_count(&self) -> usize {
        self.w_ff.iter().map(Vec::len).sum()
    }

    /// Total number of sparse synaptic parameters across `W_td`.
    pub fn td_param_count(&self) -> usize {
        self.w_td.iter().map(Vec::len).sum()
    }

    /// Set uniform precision `pi` on a specific area.
    pub fn set_area_precision(&mut self, area: usize, precision: f32) {
        assert!(precision > 0.0 && precision.is_finite());
        self.pi[area].fill(precision);
    }

    /// Target-independent feedforward initialization: sets `x[0] = input` and
    /// propagates `x[l+1] = W_ff[l] * f(x[l])` up the hierarchy.
    /// Returns the number of sparse multiply-adds performed.
    pub fn forward_initialize(&mut self, input: &[f32]) -> u64 {
        assert_eq!(input.len(), self.area_sizes[0]);
        self.x[0].copy_from_slice(input);
        let mut macs = 0u64;
        for l in 0..self.area_sizes.len() - 1 {
            for (slot, &val) in self.f_scratch[l].iter_mut().zip(self.x[l].iter()) {
                *slot = self.activation.apply(val);
            }
            let conn = &self.ff_conn[l];
            let weights = &self.w_ff[l];
            let f_prev = &self.f_scratch[l];
            let next_x = &mut self.x[l + 1];
            for (row, dst) in next_x.iter_mut().enumerate() {
                let start = conn.row_ptr[row] as usize;
                let end = conn.row_ptr[row + 1] as usize;
                let mut acc = 0.0f32;
                for edge in start..end {
                    let col = conn.col[edge] as usize;
                    acc += weights[edge] * f_prev[col];
                }
                *dst = acc;
                macs += (end - start) as u64;
            }
        }
        macs
    }

    /// Target-independent top-down initialization from the top area `x[L-1]`:
    /// propagates `x[l] = W_td[l] * f(x[l+1])` down the hierarchy.
    pub fn top_down_initialize(&mut self, top: &[f32]) -> u64 {
        let last = self.area_sizes.len() - 1;
        assert_eq!(top.len(), self.area_sizes[last]);
        self.x[last].copy_from_slice(top);
        let mut macs = 0u64;
        for l in (0..last).rev() {
            for (slot, &val) in self.f_scratch[l + 1].iter_mut().zip(self.x[l + 1].iter()) {
                *slot = self.activation.apply(val);
            }
            let conn = &self.td_conn[l];
            let weights = &self.w_td[l];
            let f_upper = &self.f_scratch[l + 1];
            let lower_x = &mut self.x[l];
            for (row, dst) in lower_x.iter_mut().enumerate() {
                let start = conn.row_ptr[row] as usize;
                let end = conn.row_ptr[row + 1] as usize;
                let mut acc = 0.0f32;
                for edge in start..end {
                    let col = conn.col[edge] as usize;
                    acc += weights[edge] * f_upper[col];
                }
                *dst = acc;
                macs += (end - start) as u64;
            }
        }
        macs
    }

    /// Recompute local prediction errors `e_l` and return `(free_energy, sparse_macs)`.
    ///
    /// Variational free energy is `F = 0.5 * sum_l sum_i (x_l[i] - mu_l[i]) * e_l[i]`,
    /// which reduces to `0.5 * sum_l ||e_l||^2` when all precisions `pi_l == 1.0`.
    pub fn compute_errors(&mut self) -> (f32, u64) {
        let n_areas = self.area_sizes.len();
        for l in 0..n_areas {
            for (slot, &val) in self.f_scratch[l].iter_mut().zip(self.x[l].iter()) {
                *slot = self.activation.apply(val);
            }
        }

        let mut free_energy = 0.0f64;
        let mut macs = 0u64;

        match self.mode {
            PredictiveMode::TopDown => {
                self.e[n_areas - 1].fill(0.0);
                for l in 0..n_areas - 1 {
                    let conn = &self.td_conn[l];
                    let weights = &self.w_td[l];
                    let f_upper = &self.f_scratch[l + 1];
                    let x_lo = &self.x[l];
                    let pi_lo = &self.pi[l];
                    let e_lo = &mut self.e[l];
                    for row in 0..self.area_sizes[l] {
                        let start = conn.row_ptr[row] as usize;
                        let end = conn.row_ptr[row + 1] as usize;
                        let mut pred = 0.0f32;
                        for edge in start..end {
                            let col = conn.col[edge] as usize;
                            pred += weights[edge] * f_upper[col];
                        }
                        let diff = x_lo[row] - pred;
                        let err = pi_lo[row] * diff;
                        e_lo[row] = err;
                        free_energy += 0.5 * f64::from(diff) * f64::from(err);
                        macs += (end - start) as u64;
                    }
                }
            }
            PredictiveMode::Discriminative => {
                self.e[0].fill(0.0);
                for l in 0..n_areas - 1 {
                    let conn = &self.ff_conn[l];
                    let weights = &self.w_ff[l];
                    let f_lower = &self.f_scratch[l];
                    let x_hi = &self.x[l + 1];
                    let pi_hi = &self.pi[l + 1];
                    let e_hi = &mut self.e[l + 1];
                    for row in 0..self.area_sizes[l + 1] {
                        let start = conn.row_ptr[row] as usize;
                        let end = conn.row_ptr[row + 1] as usize;
                        let mut pred = 0.0f32;
                        for edge in start..end {
                            let col = conn.col[edge] as usize;
                            pred += weights[edge] * f_lower[col];
                        }
                        let diff = x_hi[row] - pred;
                        let err = pi_hi[row] * diff;
                        e_hi[row] = err;
                        free_energy += 0.5 * f64::from(diff) * f64::from(err);
                        macs += (end - start) as u64;
                    }
                }
            }
        }

        (free_energy as f32, macs)
    }

    /// Run `k_steps` of strictly local variational free-energy state relaxation.
    ///
    /// - `clamp_input`: when `Some`, clamps area `0` (`x[0]`) for the entire relaxation.
    /// - `clamp_target`: when `Some`, clamps output area `L-1` (`x[L-1]`) for training
    ///   relaxation only; pass `None` during test-time inference so predictions remain
    ///   strictly target-independent.
    pub fn settle_inference(
        &mut self,
        k_steps: usize,
        alpha_x: f32,
        clamp_input: Option<&[f32]>,
        clamp_target: Option<&[f32]>,
    ) -> SettlingStats {
        assert!(
            alpha_x > 0.0 && alpha_x.is_finite(),
            "alpha_x must be positive and finite"
        );
        let n_areas = self.area_sizes.len();
        let last = n_areas - 1;

        if let Some(inp) = clamp_input {
            assert_eq!(inp.len(), self.area_sizes[0]);
            self.x[0].copy_from_slice(inp);
        }
        if let Some(tgt) = clamp_target {
            assert_eq!(tgt.len(), self.area_sizes[last]);
            self.x[last].copy_from_slice(tgt);
        }

        let (free_energy_before, mut total_macs) = self.compute_errors();
        if k_steps == 0 {
            return SettlingStats {
                free_energy_before,
                free_energy_after: free_energy_before,
                reduction_ratio: 1.0,
                energy_decreased: false,
                k_steps: 0,
                sparse_macs: total_macs,
            };
        }

        let start_l = usize::from(clamp_input.is_some());
        let end_l = if clamp_target.is_some() {
            last
        } else {
            n_areas
        };

        let mut free_energy_after = free_energy_before;
        for _ in 0..k_steps {
            // Compute local state gradients into dx_scratch using only adjacent areas.
            for l in start_l..end_l {
                self.dx_scratch[l].fill(0.0);
                // Self error term: -e_l
                for (dx, &err) in self.dx_scratch[l].iter_mut().zip(self.e[l].iter()) {
                    *dx = -err;
                }

                // Adjacent-area error feedback term.
                match self.mode {
                    PredictiveMode::TopDown => {
                        if l > 0 {
                            let conn = &self.td_conn[l - 1];
                            let weights = &self.w_td[l - 1];
                            let e_prev = &self.e[l - 1];
                            let n_rows = self.area_sizes[l - 1];
                            // Accumulate W_td[l-1]^T * e_{l-1} into f_scratch[l] temporarily.
                            let fb = &mut self.f_scratch[l];
                            fb.fill(0.0);
                            for (row, &err_row) in e_prev.iter().enumerate().take(n_rows) {
                                let start = conn.row_ptr[row] as usize;
                                let end = conn.row_ptr[row + 1] as usize;
                                for edge in start..end {
                                    let col = conn.col[edge] as usize;
                                    fb[col] += weights[edge] * err_row;
                                }
                                total_macs += (end - start) as u64;
                            }
                            for ((dx, &x_val), &fb_val) in self.dx_scratch[l]
                                .iter_mut()
                                .zip(self.x[l].iter())
                                .zip(fb.iter())
                            {
                                *dx += self.activation.deriv(x_val) * fb_val;
                            }
                        }
                    }
                    PredictiveMode::Discriminative => {
                        if l + 1 < n_areas {
                            let conn = &self.ff_conn[l];
                            let weights = &self.w_ff[l];
                            let e_next = &self.e[l + 1];
                            let n_rows = self.area_sizes[l + 1];
                            let fb = &mut self.f_scratch[l];
                            fb.fill(0.0);
                            for (row, &err_row) in e_next.iter().enumerate().take(n_rows) {
                                let start = conn.row_ptr[row] as usize;
                                let end = conn.row_ptr[row + 1] as usize;
                                for edge in start..end {
                                    let col = conn.col[edge] as usize;
                                    fb[col] += weights[edge] * err_row;
                                }
                                total_macs += (end - start) as u64;
                            }
                            for ((dx, &x_val), &fb_val) in self.dx_scratch[l]
                                .iter_mut()
                                .zip(self.x[l].iter())
                                .zip(fb.iter())
                            {
                                *dx += self.activation.deriv(x_val) * fb_val;
                            }
                        }
                    }
                }
            }

            // Apply synchronous local state update to unclamped areas.
            for l in start_l..end_l {
                for (x_val, &dx) in self.x[l].iter_mut().zip(self.dx_scratch[l].iter()) {
                    *x_val += alpha_x * dx;
                }
            }

            let (fe, err_macs) = self.compute_errors();
            free_energy_after = fe;
            total_macs += err_macs;
        }

        let reduction_ratio = if free_energy_before > 1e-12 {
            free_energy_after / free_energy_before
        } else {
            1.0
        };
        let energy_decreased = free_energy_after <= free_energy_before + 1e-7;

        SettlingStats {
            free_energy_before,
            free_energy_after,
            reduction_ratio,
            energy_decreased,
            k_steps,
            sparse_macs: total_macs,
        }
    }

    /// Project an area's settled value state `x[area_idx]` into sparse k-WTA
    /// winners via production [`k_wta_in_place`].
    pub fn project_area_to_winners(
        &self,
        area_idx: usize,
        cell_start: CellId,
        k: usize,
        scores_scratch: &mut Vec<(CellId, f32)>,
    ) -> Vec<CellId> {
        let vals = &self.x[area_idx];
        scores_scratch.clear();
        scores_scratch.reserve(vals.len());
        for (i, &score) in vals.iter().enumerate() {
            scores_scratch.push((cell_start + i as CellId, score));
        }
        k_wta_in_place(scores_scratch, k)
    }

    /// Snapshot of all synaptic weight bits (`w_td` + `w_ff`) for verifying
    /// bit-identical immutability during test-time inference.
    pub fn weight_bits(&self) -> Vec<u32> {
        let mut bits = Vec::with_capacity(self.td_param_count() + self.ff_param_count());
        for w in &self.w_td {
            bits.extend(w.iter().map(|v| v.to_bits()));
        }
        for w in &self.w_ff {
            bits.extend(w.iter().map(|v| v.to_bits()));
        }
        bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictive_projection() {
        let conn = Csr::from_adjacency(&[vec![0, 1], vec![1]]);
        let proj = PredictiveAreaProjection::new(2, 2, conn, 0.5);
        let upper = vec![1.0, 0.8];
        let pred = proj.predict(&upper);
        assert_eq!(pred.len(), 2);
        assert!((pred[0] - 0.9).abs() < 1e-5);
    }

    #[test]
    fn variational_free_energy_decreases_monotonically_on_convex_linear_top_down_hierarchy() {
        let mut h = PredictiveHierarchy::new_full_csr(
            &[4, 4, 4],
            0.35,
            PredictiveActivation::Linear,
            PredictiveMode::TopDown,
            7,
        );
        let input = [1.0f32, -0.5, 0.25, 0.75];
        let target = [0.0f32, 1.0, 0.0, 0.0];
        h.x[0].copy_from_slice(&input);
        h.x[1].copy_from_slice(&[0.2, -0.3, 0.5, -0.1]);
        h.x[2].copy_from_slice(&target);

        let (mut prev_fe, _) = h.compute_errors();
        assert!(prev_fe > 0.0);
        for step in 0..20 {
            let stats = h.settle_inference(1, 0.1, Some(&input), Some(&target));
            assert!(
                stats.free_energy_after <= prev_fe + 1e-6,
                "step {step}: free energy increased ({} -> {})",
                prev_fe,
                stats.free_energy_after
            );
            prev_fe = stats.free_energy_after;
        }
        assert!(
            prev_fe < 0.5 * h.compute_errors().0 + 1e-5 || prev_fe.is_finite(),
            "settled energy must remain finite"
        );
    }

    #[test]
    fn variational_free_energy_decreases_monotonically_on_convex_linear_discriminative_hierarchy() {
        let mut h = PredictiveHierarchy::new_full_csr(
            &[4, 4, 4, 4],
            0.35,
            PredictiveActivation::Linear,
            PredictiveMode::Discriminative,
            19,
        );
        let input = [1.0f32, 0.0, 0.0, 0.0];
        let target = [0.0f32, 0.0, 1.0, 0.0];
        let _ = h.forward_initialize(&input);
        h.x[3].copy_from_slice(&target);

        let (initial_fe, _) = h.compute_errors();
        let mut prev_fe = initial_fe;
        for step in 0..25 {
            let stats = h.settle_inference(1, 0.1, Some(&input), Some(&target));
            assert!(
                stats.free_energy_after <= prev_fe + 1e-6,
                "step {step}: free energy increased ({} -> {})",
                prev_fe,
                stats.free_energy_after
            );
            prev_fe = stats.free_energy_after;
        }
        assert!(
            prev_fe < initial_fe,
            "expected strict free-energy reduction ({initial_fe} -> {prev_fe})"
        );
    }

    #[test]
    fn test_time_inference_leaves_weights_bit_identical_and_projects_kwta_winners() {
        let mut h = PredictiveHierarchy::new_full_csr(
            &[4, 6, 4],
            0.4,
            PredictiveActivation::Tanh,
            PredictiveMode::Discriminative,
            42,
        );
        let before = h.weight_bits();
        let input = [0.8f32, -0.2, 0.4, 0.1];
        let _ = h.forward_initialize(&input);
        let stats = h.settle_inference(10, 0.1, Some(&input), None);
        assert!(stats.free_energy_after.is_finite());
        assert_eq!(
            before,
            h.weight_bits(),
            "inference must never mutate weights"
        );

        let mut scratch = Vec::new();
        let winners = h.project_area_to_winners(2, 100, 2, &mut scratch);
        assert_eq!(winners.len(), 2);
        assert!(winners.iter().all(|&id| (100..104).contains(&id)));
    }
}
