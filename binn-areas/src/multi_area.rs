//! Multi-area population topology and fused inter-area projection layers.
//!
//! Manages M connected k-WTA areas (A_0, A_1, ..., A_{M-1}) and fuses presynaptic
//! winner collection, inter-area CSR SpMV projection, dendritic coincidence
//! integration, and destination k-WTA winner selection into a single pass.

use std::ops::Range;

use binn_core::sparse::Csr;
use binn_engine::{CellId, Engine};

use crate::area::{ActivityLog, Area};
use crate::predictive::PredictiveAreaProjection;
use crate::wta::{k_wta_in_place, soft_k_wta};

/// Directed projection layer connecting source area `src` to destination area `dst`.
#[derive(Clone, Debug)]
pub struct InterAreaProjection {
    pub src_range: Range<CellId>,
    pub dst_range: Range<CellId>,
    pub conn: Csr,
    pub weights: Vec<f32>,
    pub feedback_b: Vec<f32>,
}

impl InterAreaProjection {
    /// Create a new inter-area projection layer.
    pub fn new(
        src_range: Range<CellId>,
        dst_range: Range<CellId>,
        conn: Csr,
        weights: Vec<f32>,
    ) -> Self {
        assert_eq!(weights.len(), conn.nnz());
        let nnz = conn.nnz();
        let feedback_b = vec![1.0f32; nnz];
        Self {
            src_range,
            dst_range,
            conn,
            weights,
            feedback_b,
        }
    }
}

/// Options for [`MultiAreaNetwork::ipc_step`].
#[derive(Clone, Copy, Debug)]
pub struct IpcStepOpts<'a> {
    pub temperature: f32,
    pub seed: u64,
    /// Top-down state correction step size `gamma`.
    pub gamma: f32,
    /// Optional per-area stimulus bias slices (length `n_areas`).
    pub area_biases: Option<&'a [&'a [f32]]>,
    /// Optional top-area target/readout error injected at the top area during training.
    /// Must be `None` during inference/test so forward execution is target-independent.
    pub top_error: Option<&'a [f32]>,
}

impl<'a> IpcStepOpts<'a> {
    pub fn new(temperature: f32, seed: u64, gamma: f32) -> Self {
        Self {
            temperature,
            seed,
            gamma,
            area_biases: None,
            top_error: None,
        }
    }

    pub fn with_area_biases(mut self, biases: &'a [&'a [f32]]) -> Self {
        self.area_biases = Some(biases);
        self
    }

    pub fn with_top_error(mut self, top_error: &'a [f32]) -> Self {
        self.top_error = Some(top_error);
        self
    }
}

/// Output of a single-step incremental predictive coding pass.
#[derive(Clone, Debug)]
pub struct IpcStepResult {
    /// Per-area winner cell IDs from the bottom-up k-WTA pass.
    pub winners: Vec<Vec<CellId>>,
    /// Per-area activity states after one top-down correction step `x_l <- x_l + gamma * (-e_l + delta_bu[l])`.
    pub states: Vec<Vec<f32>>,
    /// Per-area local prediction errors `e_l = x_l - W_td[l] * x_{l+1}`.
    pub errors: Vec<Vec<f32>>,
}

/// Multi-area network container supporting M interconnected k-WTA areas.
#[derive(Clone, Debug)]
pub struct MultiAreaNetwork {
    pub areas: Vec<Area>,
    pub projections: Vec<InterAreaProjection>,
    pub predictive_projections: Vec<PredictiveAreaProjection>,
    pub activity_logs: Vec<ActivityLog>,
    dst_charge_scratch: Vec<f32>,
    scores_scratch: Vec<(CellId, f32)>,
    state_scratch: Vec<Vec<f32>>,
    error_scratch: Vec<Vec<f32>>,
    delta_bu_scratch: Vec<Vec<f32>>,
    pred_scratch: Vec<f32>,
}

impl MultiAreaNetwork {
    /// Construct a multi-area network with `n_areas` populations of `cells_per_area`.
    pub fn new(n_areas: usize, cells_per_area: usize, k: usize) -> Self {
        assert!(n_areas >= 2, "multi-area network requires at least 2 areas");
        assert!(cells_per_area > 0, "cells_per_area must be positive");
        assert!(k > 0, "k must be positive");

        let mut areas = Vec::with_capacity(n_areas);
        let mut activity_logs = Vec::with_capacity(n_areas);
        let mut state_scratch = Vec::with_capacity(n_areas);
        let mut error_scratch = Vec::with_capacity(n_areas);
        let mut delta_bu_scratch = Vec::with_capacity(n_areas);
        for i in 0..n_areas {
            let start = (i * cells_per_area) as CellId;
            let end = start + cells_per_area as CellId;
            areas.push(Area::new(start..end, k));
            activity_logs.push(ActivityLog::new());
            state_scratch.push(vec![0.0f32; cells_per_area]);
            error_scratch.push(vec![0.0f32; cells_per_area]);
            delta_bu_scratch.push(vec![0.0f32; cells_per_area]);
        }

        Self {
            areas,
            projections: Vec::new(),
            predictive_projections: Vec::new(),
            activity_logs,
            dst_charge_scratch: Vec::with_capacity(cells_per_area),
            scores_scratch: Vec::with_capacity(cells_per_area),
            state_scratch,
            error_scratch,
            delta_bu_scratch,
            pred_scratch: vec![0.0f32; cells_per_area],
        }
    }

    /// Add a feedforward projection from area index `src_idx` to `dst_idx`.
    pub fn add_projection(&mut self, src_idx: usize, dst_idx: usize, conn: Csr, weights: Vec<f32>) {
        assert!(src_idx < self.areas.len());
        assert!(dst_idx < self.areas.len());
        let src_range = self.areas[src_idx].cells.clone();
        let dst_range = self.areas[dst_idx].cells.clone();
        let proj = InterAreaProjection::new(src_range, dst_range, conn, weights);
        self.projections.push(proj);
    }

    /// Add a top-down predictive projection from `upper_idx` predicting `lower_idx`.
    pub fn add_predictive_projection(
        &mut self,
        upper_idx: usize,
        lower_idx: usize,
        conn: Csr,
        weights: Vec<f32>,
    ) {
        assert!(upper_idx < self.areas.len());
        assert!(lower_idx < self.areas.len());
        let n_lower = self.areas[lower_idx].len();
        let n_upper = self.areas[upper_idx].len();
        let proj = PredictiveAreaProjection::from_weights(n_lower, n_upper, conn, weights)
            .with_area_indices(upper_idx, lower_idx);
        self.predictive_projections.push(proj);
    }

    /// Single-step incremental predictive coding (iPC) pass:
    ///
    /// 1. One bottom-up k-WTA pass across areas `0 -> 1 -> ... -> M-1` starting
    ///    from `area0_winners`.
    /// 2. One top-down prediction error pass over all `predictive_projections`:
    ///    `mu_l = W_td[l] * x_{upper}`, `e_l = x_l - mu_l`, and CSR scatter-add
    ///    `delta_bu[upper] += W_td[l]^T * e_l`.
    /// 3. One state correction step per area:
    ///    `x_l <- x_l + gamma * (-e_l + delta_bu[l])`.
    pub fn ipc_step(
        &mut self,
        engine: &mut Engine,
        area0_winners: &[CellId],
        opts: IpcStepOpts<'_>,
    ) -> IpcStepResult {
        assert!(opts.gamma.is_finite(), "gamma must be finite");
        let n_areas = self.areas.len();
        if let Some(biases) = opts.area_biases {
            assert_eq!(biases.len(), n_areas, "area_biases must match n_areas");
        }

        // 1. Bottom-up k-WTA pass
        let mut winners = Vec::with_capacity(n_areas);
        winners.push(area0_winners.to_vec());
        self.write_winners_into_state(0, area0_winners);

        for idx in 0..(n_areas - 1) {
            let mut step_opts = InterAreaStepOpts::new(opts.temperature, opts.seed + idx as u64);
            if let Some(biases) = opts.area_biases {
                step_opts = step_opts.with_bias(biases[idx + 1]);
            }
            let next_winners =
                self.fused_inter_area_step(engine, idx, idx + 1, &winners[idx], step_opts);
            self.write_winners_into_state(idx + 1, &next_winners);
            winners.push(next_winners);
        }

        // 2. Clear reusable error and bottom-up delta buffers
        for idx in 0..n_areas {
            let len = self.areas[idx].len();
            self.error_scratch[idx].resize(len, 0.0);
            self.error_scratch[idx].fill(0.0);
            self.delta_bu_scratch[idx].resize(len, 0.0);
            self.delta_bu_scratch[idx].fill(0.0);
        }

        // Optional top-area error (e.g. readout error during training)
        if let Some(top_err) = opts.top_error {
            let top = n_areas - 1;
            assert_eq!(top_err.len(), self.areas[top].len());
            self.error_scratch[top].copy_from_slice(top_err);
        }

        // 3. Single top-down prediction error pass + CSR scatter-add bottom-up error routing
        for proj_idx in 0..self.predictive_projections.len() {
            let upper = self.predictive_projections[proj_idx].upper_idx;
            let lower = self.predictive_projections[proj_idx].lower_idx;
            let n_lower = self.areas[lower].len();
            self.pred_scratch.resize(n_lower, 0.0);
            self.predictive_projections[proj_idx]
                .predict_into(&self.state_scratch[upper], &mut self.pred_scratch);
            for (err_slot, (&x_l, &mu_l)) in self.error_scratch[lower].iter_mut().zip(
                self.state_scratch[lower]
                    .iter()
                    .zip(self.pred_scratch.iter()),
            ) {
                *err_slot = x_l - mu_l;
            }
            self.predictive_projections[proj_idx].accumulate_error_bottom_up(
                &self.error_scratch[lower],
                &mut self.delta_bu_scratch[upper],
            );
        }

        // 4. One-step state correction: x_l <- x_l + gamma * (-e_l + delta_bu[l])
        let gamma = opts.gamma;
        for idx in 0..n_areas {
            for ((x, &e), &d_bu) in self.state_scratch[idx]
                .iter_mut()
                .zip(self.error_scratch[idx].iter())
                .zip(self.delta_bu_scratch[idx].iter())
            {
                *x += gamma * (-e + d_bu);
            }
        }

        IpcStepResult {
            winners,
            states: self.state_scratch.clone(),
            errors: self.error_scratch.clone(),
        }
    }

    fn write_winners_into_state(&mut self, area_idx: usize, winners: &[CellId]) {
        let range = self.areas[area_idx].cells.clone();
        let len = self.areas[area_idx].len();
        let buf = &mut self.state_scratch[area_idx];
        buf.resize(len, 0.0);
        buf.fill(0.0);
        for &w in winners {
            if w >= range.start && w < range.end {
                buf[(w - range.start) as usize] = 1.0;
            }
        }
    }

    /// Fused inter-area step: propagates activity from source winners through
    /// inter-area CSR SpMV to target cells, applies dendritic coincidence integration,
    /// and selects destination winners using Soft-to-Hard k-WTA.
    ///
    /// `extra_charge`, when provided, is added to the destination charge before
    /// k-WTA. Deep stacks of pure winner→SpMV→k-WTA erase the stimulus
    /// (identical final winner sets across samples); a weak per-area stimulus
    /// residual keeps the destination state sample-dependent.
    pub fn fused_inter_area_step(
        &mut self,
        engine: &mut Engine,
        src_idx: usize,
        dst_idx: usize,
        src_winners: &[CellId],
        opts: InterAreaStepOpts<'_>,
    ) -> Vec<CellId> {
        let src_cells = self.areas[src_idx].cells.clone();
        let dst_cells = self.areas[dst_idx].cells.clone();
        let dst_start = dst_cells.start;
        let dst_len = self.areas[dst_idx].len();
        let effective_k = self.areas[dst_idx].effective_k();

        self.dst_charge_scratch.clear();
        self.dst_charge_scratch.resize(dst_len, 0.0);
        let dst_charge = &mut self.dst_charge_scratch[..dst_len];

        // Find relevant projection
        if let Some(proj) = self
            .projections
            .iter()
            .find(|p| p.src_range == src_cells && p.dst_range == dst_cells)
        {
            // Sparse inter-area projection from src_winners
            let src_start = src_cells.start;
            for &w in src_winners {
                let local_src = (w - src_start) as usize;
                if local_src < proj.conn.nrows() {
                    let start_edge = proj.conn.row_ptr[local_src] as usize;
                    let end_edge = proj.conn.row_ptr[local_src + 1] as usize;
                    let cols = &proj.conn.col[start_edge..end_edge];
                    let ws = &proj.weights[start_edge..end_edge];
                    for (&post_col_u32, &weight) in cols.iter().zip(ws.iter()) {
                        let post_col = post_col_u32 as usize;
                        if post_col < dst_len {
                            dst_charge[post_col] += weight;
                        }
                    }
                }
            }
        }

        if let Some(extra) = opts.extra_charge {
            assert_eq!(
                extra.len(),
                dst_len,
                "extra_charge length must match destination area"
            );
            for (slot, &bias) in dst_charge.iter_mut().zip(extra.iter()) {
                *slot += bias;
            }
        }

        // Combine charge + dendritic coincidence score in reusable scratch.
        let cells = engine.cells();
        self.scores_scratch.clear();
        self.scores_scratch.reserve(dst_len);
        for (i, &charge) in dst_charge.iter().enumerate() {
            let id = dst_start + i as CellId;
            let dend_score = cells[id as usize].dendritic_coincidence_score();
            self.scores_scratch.push((id, charge + dend_score));
        }

        let winners = if opts.temperature > 0.0 {
            soft_k_wta(
                &self.scores_scratch,
                effective_k,
                opts.temperature,
                opts.seed,
            )
        } else {
            k_wta_in_place(&mut self.scores_scratch, effective_k)
        };

        self.activity_logs[dst_idx].record(dst_len, winners.len());
        winners
    }
}

/// Options for [`MultiAreaNetwork::fused_inter_area_step`].
#[derive(Clone, Copy, Debug)]
pub struct InterAreaStepOpts<'a> {
    pub temperature: f32,
    pub seed: u64,
    pub extra_charge: Option<&'a [f32]>,
}

impl<'a> InterAreaStepOpts<'a> {
    pub fn new(temperature: f32, seed: u64) -> Self {
        Self {
            temperature,
            seed,
            extra_charge: None,
        }
    }

    pub fn with_bias(mut self, extra_charge: &'a [f32]) -> Self {
        self.extra_charge = Some(extra_charge);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_area_network_construction() {
        let net = MultiAreaNetwork::new(3, 32, 4);
        assert_eq!(net.areas.len(), 3);
        assert_eq!(net.areas[0].len(), 32);
        assert_eq!(net.areas[1].len(), 32);
        assert_eq!(net.areas[2].len(), 32);
        assert_eq!(net.areas[0].cells, 0..32);
        assert_eq!(net.areas[1].cells, 32..64);
        assert_eq!(net.areas[2].cells, 64..96);
    }

    #[test]
    fn fused_inter_area_step_reuses_scratch_and_clears_between_steps() {
        let mut net = MultiAreaNetwork::new(2, 16, 3);
        let mut eng = Engine::with_cells(32);
        let csr = Csr::from_adjacency(&[
            vec![1, 5, 9],
            vec![2, 5, 11],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ]);
        net.add_projection(0, 1, csr, vec![0.4, 0.9, 0.2, 0.8, 0.7, 0.1]);

        let w1 = net.fused_inter_area_step(&mut eng, 0, 1, &[0, 1], InterAreaStepOpts::new(0.0, 0));
        let charge_ptr_1 = net.dst_charge_scratch.as_ptr();
        let scores_ptr_1 = net.scores_scratch.as_ptr();
        assert_eq!(w1, vec![17, 18, 21]); // 16 + {1, 2, 5}

        // Second step with different winners must not leak prior step's charge
        // and must reuse the existing scratch allocations.
        let bias = [
            0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0,
        ];
        let w2 = net.fused_inter_area_step(
            &mut eng,
            0,
            1,
            &[],
            InterAreaStepOpts::new(0.0, 0).with_bias(&bias),
        );
        assert_eq!(w2, vec![19, 23, 28]); // 16 + {3, 7, 12}
        assert_eq!(net.dst_charge_scratch.as_ptr(), charge_ptr_1);
        assert_eq!(net.scores_scratch.as_ptr(), scores_ptr_1);
    }

    #[test]
    fn ipc_step_reuses_scratch_produces_finite_errors_and_corrects_states() {
        let mut net = MultiAreaNetwork::new(3, 8, 2);
        let mut eng = Engine::with_cells(24);
        let adj = vec![
            vec![0, 1],
            vec![1, 2],
            vec![2, 3],
            vec![3, 4],
            vec![4, 5],
            vec![5, 6],
            vec![6, 7],
            vec![7, 0],
        ];
        let csr01 = Csr::from_adjacency(&adj);
        let csr12 = Csr::from_adjacency(&adj);
        let w01 = vec![0.4f32; csr01.nnz()];
        let w12 = vec![0.4f32; csr12.nnz()];
        net.add_projection(0, 1, csr01.clone(), w01.clone());
        net.add_projection(1, 2, csr12.clone(), w12.clone());
        net.add_predictive_projection(1, 0, csr01, vec![0.25f32; 16]);
        net.add_predictive_projection(2, 1, csr12, vec![0.25f32; 16]);

        let err_ptr_0 = net.error_scratch[0].as_ptr();
        let dbu_ptr_1 = net.delta_bu_scratch[1].as_ptr();
        let res1 = net.ipc_step(&mut eng, &[0, 1], IpcStepOpts::new(0.0, 42, 0.3));
        assert_eq!(res1.winners.len(), 3);
        assert_eq!(res1.states.len(), 3);
        assert_eq!(res1.errors.len(), 3);
        for l in 0..3 {
            let err_norm: f32 = res1.errors[l].iter().map(|e| e * e).sum::<f32>().sqrt();
            assert!(err_norm.is_finite(), "area {l} error norm must be finite");
            assert!(
                res1.states[l].iter().all(|x| x.is_finite()),
                "area {l} states must be finite"
            );
        }
        // Second call reuses scratch allocations
        let res2 = net.ipc_step(&mut eng, &[2, 3], IpcStepOpts::new(0.0, 43, 0.3));
        assert_eq!(net.error_scratch[0].as_ptr(), err_ptr_0);
        assert_eq!(net.delta_bu_scratch[1].as_ptr(), dbu_ptr_1);
        assert_ne!(res1.errors[0], res2.errors[0]);
    }
}
