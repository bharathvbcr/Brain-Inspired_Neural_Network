//! Strictly local surrogate derivatives and operation-conditioned Kolen-Pollack
//! credit assignment for event-driven binary-spike compositional layers.
//!
//! Every quantity here is cell-local or synapse-local:
//! - Surrogate derivatives depend solely on a cell's own pre-spike membrane
//!   drive `v_pre` and its own adaptive threshold `theta` (zero cross-neuron
//!   normalization or area-wide sorting).
//! - Operation-conditioned feedback weights `B[layer][op]` and readout feedback
//!   `B_out` are updated with the exact same local Hebbian product and local
//!   weight decay as forward CSR synapses (Kolen-Pollack alignment without
//!   weight transport).
//! - Every per-synapse update is clamped locally to `[-LOCAL_CREDIT_CLAMP,
//!   LOCAL_CREDIT_CLAMP]` (`[-5.0, 5.0]`) with zero global norm reduction.
//! - Memory footprint is `O(cells + synapses)` and execution is bit-exact under
//!   `binn_core::Rng`.

use binn_core::Rng;
use binn_engine::{CellId, Engine};

use crate::{CreditSignal, PostSynapticCredit};

/// Per-cell / per-synapse local credit clamp bound (`[-5.0, 5.0]`).
pub const LOCAL_CREDIT_CLAMP: f32 = 5.0;

/// Symmetric per-synapse weight bound to prevent numerical overflow.
pub const LOCAL_WEIGHT_BOUND: f32 = 8.0;

/// Strictly cell-local triangular surrogate derivative around threshold `theta`:
/// `max(0.0, 1.0 - |v_pre - theta| / width)`.
#[inline]
pub fn local_triangular_surrogate(v_pre: f32, theta: f32, width: f32) -> f32 {
    debug_assert!(width > 0.0 && width.is_finite());
    (1.0 - (v_pre - theta).abs() / width).max(0.0)
}

/// Strictly cell-local SuperSpike surrogate derivative around threshold `theta`:
/// `1.0 / (1.0 + beta * |v_pre - theta|)^2`.
#[inline]
pub fn local_superspike_surrogate(v_pre: f32, theta: f32, beta: f32) -> f32 {
    debug_assert!(beta > 0.0 && beta.is_finite());
    let denom = 1.0 + beta * (v_pre - theta).abs();
    1.0 / (denom * denom)
}

/// Strictly cell-local postsynaptic surrogate derivative family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurrogateKind {
    /// Triangular window `(1.0 - |v_pre - theta| / width).max(0.0)`.
    Triangular { width: f32 },
    /// SuperSpike rational window `1.0 / (1.0 + beta * |v_pre - theta|)^2`.
    SuperSpike { beta: f32 },
}

impl SurrogateKind {
    /// Evaluate the cell-local surrogate derivative at `(v_pre, theta)`.
    #[inline]
    pub fn derivative(self, v_pre: f32, theta: f32) -> f32 {
        match self {
            Self::Triangular { width } => local_triangular_surrogate(v_pre, theta, width),
            Self::SuperSpike { beta } => local_superspike_surrogate(v_pre, theta, beta),
        }
    }
}

/// Operation-conditioned Kolen-Pollack feedback tables for a `depth`-layer
/// binary-spike compositional network.
///
/// Memory is strictly `O(synapses)`:
/// - `b_out`: `hidden_width × n_outputs` (maps terminal error to final hidden layer).
/// - `b_hidden[l][op]`: `hidden_width × hidden_width` for `l in 0..depth - 1`
///   and `op in 0..n_operations` (maps layer `l + 1` credit to layer `l` under
///   operation `operations[l + 1]`).
#[derive(Clone, Debug)]
pub struct OpConditionedKolenPollack {
    depth: usize,
    n_operations: usize,
    hidden_width: usize,
    n_outputs: usize,
    surrogate: SurrogateKind,
    b_out: Vec<f32>,
    b_hidden: Vec<Vec<Vec<f32>>>,
}

impl OpConditionedKolenPollack {
    /// Deterministically initialize operation-conditioned feedback tables.
    pub fn new(
        depth: usize,
        n_operations: usize,
        hidden_width: usize,
        n_outputs: usize,
        surrogate: SurrogateKind,
        seed: u64,
    ) -> Self {
        assert!(depth >= 1, "depth must be >= 1");
        assert!(n_operations >= 1, "n_operations must be >= 1");
        assert!(hidden_width >= 1, "hidden_width must be >= 1");
        assert!(n_outputs >= 1, "n_outputs must be >= 1");

        let mut rng = Rng::new(seed ^ 0x4B50_0C0D_E001_u64);
        let out_scale = 0.55;
        let b_out: Vec<f32> = (0..hidden_width * n_outputs)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        let hid_scale = 1.15 * (3.0 / hidden_width as f32).sqrt();
        let mut b_hidden = Vec::with_capacity(depth.saturating_sub(1));
        for _ in 0..depth.saturating_sub(1) {
            let mut per_op = Vec::with_capacity(n_operations);
            for _ in 0..n_operations {
                let mat: Vec<f32> = (0..hidden_width * hidden_width)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * hid_scale)
                    .collect();
                per_op.push(mat);
            }
            b_hidden.push(per_op);
        }

        Self {
            depth,
            n_operations,
            hidden_width,
            n_outputs,
            surrogate,
            b_out,
            b_hidden,
        }
    }

    /// Resident heap bytes for feedback tables (`O(synapses)`).
    pub fn resident_bytes(&self) -> usize {
        let mut bytes = self.b_out.len() * std::mem::size_of::<f32>();
        for layer in &self.b_hidden {
            for mat in layer {
                bytes += mat.len() * std::mem::size_of::<f32>();
            }
        }
        bytes
    }

    /// Borrow readout feedback weights (`hidden_width × n_outputs`).
    #[inline]
    pub fn b_out(&self) -> &[f32] {
        &self.b_out
    }

    /// Borrow hidden feedback weights for `(layer, op)` where `layer < depth - 1`.
    #[inline]
    pub fn b_hidden(&self, layer: usize, op: usize) -> &[f32] {
        &self.b_hidden[layer][op]
    }

    /// Compute strictly local operation-conditioned postsynaptic credit across
    /// all layers and package it into a [`PostSynapticCredit`] (`CreditSignal`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_credit(
        &self,
        n_cells: usize,
        hidden_cell_id: impl Fn(usize, usize) -> CellId,
        readout_cell_id: impl Fn(usize) -> CellId,
        operations: &[usize],
        v_pre: &[Vec<f32>],
        theta: &[Vec<f32>],
        terminal_error: &[f32],
    ) -> PostSynapticCredit {
        assert_eq!(operations.len(), self.depth);
        assert_eq!(v_pre.len(), self.depth);
        assert_eq!(theta.len(), self.depth);
        assert_eq!(terminal_error.len(), self.n_outputs);

        let mut signal = PostSynapticCredit::zeros(n_cells);
        for (out_idx, &err) in terminal_error.iter().enumerate() {
            let clamped = err.clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP);
            signal.set(readout_cell_id(out_idx), clamped);
        }

        let mut layer_delta = vec![vec![0.0f32; self.hidden_width]; self.depth];

        // Final hidden layer receives readout feedback via b_out.
        let last = self.depth - 1;
        for j in 0..self.hidden_width {
            let row = &self.b_out[j * self.n_outputs..(j + 1) * self.n_outputs];
            let mut fb = 0.0f32;
            for (out_idx, &err) in terminal_error.iter().enumerate() {
                fb += row[out_idx] * err;
            }
            let deriv = self.surrogate.derivative(v_pre[last][j], theta[last][j]);
            let delta = (fb * deriv).clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP);
            layer_delta[last][j] = delta;
            signal.set(hidden_cell_id(last, j), delta);
        }

        // Earlier hidden layers receive operation-conditioned feedback via b_hidden[l][op_{l+1}].
        for l in (0..last).rev() {
            let next_op = operations[l + 1];
            assert!(next_op < self.n_operations, "operation index out of range");
            let b_mat = &self.b_hidden[l][next_op];
            for i in 0..self.hidden_width {
                let row = &b_mat[i * self.hidden_width..(i + 1) * self.hidden_width];
                let mut fb = 0.0f32;
                for (j, &b_ij) in row.iter().enumerate() {
                    fb += b_ij * layer_delta[l + 1][j];
                }
                let deriv = self.surrogate.derivative(v_pre[l][i], theta[l][i]);
                let delta = (fb * deriv).clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP);
                layer_delta[l][i] = delta;
                signal.set(hidden_cell_id(l, i), delta);
            }
        }

        signal
    }

    /// Update Kolen-Pollack feedback weights `B_out` and active `B[l][op_{l+1}]`
    /// with the exact same strictly local Hebbian product and weight decay as
    /// forward synapses, plus strictly local predictive-coding reconstruction
    /// error `e_pc[i] = s_pre[i] - Σ_j B[i, j] * s_post[j]` (zero weight
    /// transport, self-stabilizing pseudo-inverse alignment).
    #[allow(clippy::too_many_arguments)]
    pub fn update_feedback_local<S: CreditSignal>(
        &mut self,
        signal: &S,
        hidden_cell_id: impl Fn(usize, usize) -> CellId,
        readout_cell_id: impl Fn(usize) -> CellId,
        operations: &[usize],
        spikes: &[Vec<bool>],
        eta: f32,
        lambda: f32,
        eta_pc: f32,
    ) {
        assert_eq!(operations.len(), self.depth);
        assert_eq!(spikes.len(), self.depth);

        let last = self.depth - 1;
        for j in 0..self.hidden_width {
            let pre_fired = spikes[last][j];
            let row = &mut self.b_out[j * self.n_outputs..(j + 1) * self.n_outputs];
            for (out_idx, b_slot) in row.iter_mut().enumerate() {
                let raw = if pre_fired {
                    signal
                        .for_post(readout_cell_id(out_idx))
                        .clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP)
                } else {
                    0.0
                };
                *b_slot = (*b_slot + eta * raw - lambda * *b_slot)
                    .clamp(-LOCAL_WEIGHT_BOUND, LOCAL_WEIGHT_BOUND);
            }
        }

        for l in 0..last {
            let next_op = operations[l + 1];
            let b_mat = &mut self.b_hidden[l][next_op];
            let post_spikes = &spikes[l + 1];
            for i in 0..self.hidden_width {
                let pre_fired = spikes[l][i];
                let pre_val = if pre_fired { 1.0f32 } else { 0.0f32 };
                let row = &mut b_mat[i * self.hidden_width..(i + 1) * self.hidden_width];

                // Strictly cell-local top-down prediction: s_hat_i = Σ_j B[i, j] * s_post[j].
                let pc_err = if eta_pc > 0.0 {
                    let mut s_hat = 0.0f32;
                    for (j, &b_ij) in row.iter().enumerate() {
                        if post_spikes[j] {
                            s_hat += b_ij;
                        }
                    }
                    (pre_val - s_hat).clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP)
                } else {
                    0.0
                };

                for (j, b_slot) in row.iter_mut().enumerate() {
                    let raw = if pre_fired {
                        signal
                            .for_post(hidden_cell_id(l + 1, j))
                            .clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP)
                    } else {
                        0.0
                    };
                    let pc_delta = if eta_pc > 0.0 && post_spikes[j] {
                        eta_pc * pc_err
                    } else {
                        0.0
                    };
                    *b_slot = (*b_slot + eta * raw + pc_delta - lambda * *b_slot)
                        .clamp(-LOCAL_WEIGHT_BOUND, LOCAL_WEIGHT_BOUND);
                }
            }
        }
    }
}

/// Apply strictly synapse-local updates to forward CSR edges in [`Engine`]
/// using [`CreditSignal::for_post`], per-synapse `clamp(-5.0, 5.0)`, and local
/// weight decay `lambda`.
///
/// `active_pres` lists `(pre_cell, pre_fired)` for all presynaptic cells on the
/// active operation path (including silent presynaptic cells in the active
/// operation group so weight decay matches Kolen-Pollack feedback decay).
pub fn apply_local_credit_to_edges<S: CreditSignal>(
    engine: &mut Engine,
    signal: &S,
    active_pres: &[(CellId, bool)],
    eta: f32,
    lambda: f32,
) -> u64 {
    let mut updated = 0u64;
    for &(pre, pre_fired) in active_pres {
        let row = pre as usize;
        if row >= engine.conn.nrows() {
            continue;
        }
        let start = engine.conn.row_ptr[row] as usize;
        let end = engine.conn.row_ptr[row + 1] as usize;
        for edge in start..end {
            let post = engine.conn.col[edge];
            let raw = if pre_fired {
                signal
                    .for_post(post)
                    .clamp(-LOCAL_CREDIT_CLAMP, LOCAL_CREDIT_CLAMP)
            } else {
                0.0
            };
            let w = engine.edge_w[edge];
            let w_new = (w + eta * raw - lambda * w).clamp(-LOCAL_WEIGHT_BOUND, LOCAL_WEIGHT_BOUND);
            engine.edge_w[edge] = w_new;
            engine.syn.set_weight_keeping_delay(edge, w_new);
            updated = updated.saturating_add(1);
        }
    }
    updated
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Csr;

    #[test]
    fn triangular_and_superspike_surrogates_peak_at_local_threshold() {
        let theta = 1.2;
        assert!((local_triangular_surrogate(theta, theta, 1.0) - 1.0).abs() < 1e-6);
        assert!((local_triangular_surrogate(theta + 0.5, theta, 1.0) - 0.5).abs() < 1e-6);
        assert_eq!(local_triangular_surrogate(theta + 1.5, theta, 1.0), 0.0);
        assert_eq!(local_triangular_surrogate(theta - 1.5, theta, 1.0), 0.0);

        assert!((local_superspike_surrogate(theta, theta, 5.0) - 1.0).abs() < 1e-6);
        assert!(
            local_superspike_surrogate(theta + 0.2, theta, 5.0)
                < local_superspike_surrogate(theta, theta, 5.0)
        );
    }

    #[test]
    fn kolen_pollack_feedback_aligns_to_forward_weights_locally() {
        // 1-layer readout check: W_out and B_out receive identical local updates + decay.
        let hidden = 4;
        let outputs = 2;
        let n_cells = hidden + outputs;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        for row in rows.iter_mut().take(hidden) {
            for s in 0..outputs {
                row.push((hidden + s) as CellId);
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let mut rng = Rng::new(12345);
        let init_w: Vec<f32> = (0..conn.nnz()).map(|_| rng.next_f32() - 0.5).collect();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, init_w);

        let mut kp = OpConditionedKolenPollack::new(
            1,
            2,
            hidden,
            outputs,
            SurrogateKind::Triangular { width: 1.0 },
            999,
        );

        let initial_diff: f32 = engine
            .edge_w
            .iter()
            .zip(kp.b_out().iter())
            .map(|(w, b)| (w - b).abs())
            .sum();
        assert!(initial_diff > 0.1);

        let eta = 0.05;
        let lambda = 0.05;
        for step in 0..200 {
            let mut sig = PostSynapticCredit::zeros(n_cells);
            sig.set(hidden as CellId, if step % 2 == 0 { 1.0 } else { -1.0 });
            sig.set(
                (hidden + 1) as CellId,
                if step % 2 == 0 { -1.0 } else { 1.0 },
            );
            let spikes = vec![vec![step % 2 == 0, step % 3 == 0, true, false]];
            let active_pres: Vec<(CellId, bool)> =
                (0..hidden).map(|j| (j as CellId, spikes[0][j])).collect();
            apply_local_credit_to_edges(&mut engine, &sig, &active_pres, eta, lambda);
            kp.update_feedback_local(
                &sig,
                |_, j| j as CellId,
                |s| (hidden + s) as CellId,
                &[0],
                &spikes,
                eta,
                lambda,
                0.0,
            );
        }

        let final_diff: f32 = engine
            .edge_w
            .iter()
            .zip(kp.b_out().iter())
            .map(|(w, b)| (w - b).abs())
            .sum();
        assert!(
            final_diff < initial_diff * 1e-3,
            "Kolen-Pollack B should align to W: initial={initial_diff}, final={final_diff}"
        );
    }

    #[test]
    fn per_synapse_credit_is_clamped_to_five() {
        let mut engine = Engine::with_cells(2);
        let conn = Csr::from_adjacency(&[vec![1], vec![]]);
        engine.set_connectivity(conn, vec![0.0]);
        let mut sig = PostSynapticCredit::zeros(2);
        sig.set(1, 100.0);
        apply_local_credit_to_edges(&mut engine, &sig, &[(0, true)], 0.1, 0.0);
        assert!(
            (engine.edge_w[0] - 0.5).abs() < 1e-6,
            "expected 0.1 * clamp(100, -5, 5) = 0.5, got {}",
            engine.edge_w[0]
        );
    }
}
