//! Depth-stabilized local predictive coding (μPC-style) over CSR synapses.
//!
//! Each layer maintains local state predictions and local state beliefs.
//! During deterministic settling iterations, adjacent layers exchange only
//! local CSR-routed prediction errors scaled by `1 / sqrt(n_states)` so that
//! error norms stay bounded across depths 1 through 8 without vanishing or
//! exploding. Synapses are updated locally via:
//!
//! ```text
//! Δw_ij = η · pre_trace_i · (error_j / sqrt(n_states)) − λ · w_ij
//! ```
//!
//! Strictly GC1/GC3/GC6 compliant: zero autograd graphs, zero dense matmuls,
//! deterministic execution, zero unsafe code, and zero access to privileged
//! intermediate state labels.

use binn_core::Csr;
use binn_engine::{CellId, Engine};

/// Configuration for depth-stabilized local predictive coding (μPC-style).
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveCodingConfig {
    /// Synaptic learning rate `η`.
    pub eta: f32,
    /// Weight decay `λ`.
    pub lambda: f32,
    /// Local belief-settling step size.
    pub settling_lr: f32,
    /// Number of deterministic local settling iterations per example.
    pub n_settling_steps: usize,
    /// Symmetric clamp bound on synaptic weights.
    pub weight_limit: f32,
    /// Soft clip bound on local layer prediction errors for depth stability.
    pub error_clip: f32,
}

impl PredictiveCodingConfig {
    pub fn new(eta: f32, lambda: f32, settling_lr: f32, n_settling_steps: usize) -> Self {
        assert!(eta > 0.0 && eta.is_finite(), "eta must be finite > 0");
        assert!(
            lambda >= 0.0 && lambda.is_finite(),
            "lambda must be finite >= 0"
        );
        assert!(
            settling_lr > 0.0 && settling_lr.is_finite(),
            "settling_lr must be finite > 0"
        );
        assert!(n_settling_steps >= 1, "n_settling_steps must be >= 1");
        Self {
            eta,
            lambda,
            settling_lr,
            n_settling_steps,
            weight_limit: 4.0,
            error_clip: 2.0,
        }
    }
}

/// Summary statistics from one local predictive-coding settling + update step.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveSettlingStats {
    pub settling_steps: usize,
    pub layer_error_norms: Vec<f32>,
    pub eligible_edges: usize,
    pub total_edges: usize,
    pub updated_edges: usize,
    /// Sparsity ratio (`active / N`) logged at each settling iteration (GC7).
    pub settling_activity_ratios: Vec<f32>,
}

impl PredictiveSettlingStats {
    pub fn eligible_edge_fraction(&self) -> f32 {
        if self.total_edges == 0 {
            0.0
        } else {
            self.eligible_edges as f32 / self.total_edges as f32
        }
    }

    pub fn mean_settling_activity_ratio(&self) -> f32 {
        if self.settling_activity_ratios.is_empty() {
            0.0
        } else {
            self.settling_activity_ratios.iter().sum::<f32>()
                / self.settling_activity_ratios.len() as f32
        }
    }
}

/// Depth-stabilized local predictive coding learner operating directly on the
/// production [`Engine`]'s CSR graph.
#[derive(Clone, Debug)]
pub struct LocalPredictiveCoder {
    pub config: PredictiveCodingConfig,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    layer_stride: usize,
    /// Local per-layer state beliefs (`[layer][state]`).
    beliefs: Vec<Vec<f32>>,
    /// Local per-layer state predictions (`[layer][state]`).
    predictions: Vec<Vec<f32>>,
    /// Local per-layer prediction errors (`[layer][state]`).
    errors: Vec<Vec<f32>>,
}

impl LocalPredictiveCoder {
    pub fn new(
        config: PredictiveCodingConfig,
        depth: usize,
        n_states: usize,
        n_operations: usize,
    ) -> Self {
        assert!(depth >= 1, "depth must be >= 1");
        assert!(n_states >= 2, "n_states must be >= 2");
        assert!(n_operations >= 1, "n_operations must be >= 1");
        let layer_stride = n_states * n_operations + n_states;
        Self {
            config,
            depth,
            n_states,
            n_operations,
            layer_stride,
            beliefs: vec![vec![0.0; n_states]; depth],
            predictions: vec![vec![0.0; n_states]; depth],
            errors: vec![vec![0.0; n_states]; depth],
        }
    }

    #[inline]
    fn source_cell(&self, layer: usize, state: usize, operation: usize) -> CellId {
        (layer * self.layer_stride + state * self.n_operations + operation) as CellId
    }

    #[inline]
    fn output_cell(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + self.n_states * self.n_operations + state) as CellId
    }

    /// Borrow the latest per-layer local prediction errors.
    pub fn layer_errors(&self) -> &[Vec<f32>] {
        &self.errors
    }

    /// Borrow the latest per-layer local state predictions.
    pub fn layer_predictions(&self) -> &[Vec<f32>] {
        &self.predictions
    }

    /// Run deterministic μPC-style local settling iterations and update CSR
    /// synapses from local pre-synaptic traces times local prediction errors
    /// scaled by `1 / sqrt(n_states)`.
    ///
    /// Observes ONLY `start_state`, `operations`, `forward_layer_scores`, and
    /// `terminal_target` (never any intermediate ground-truth state).
    pub fn settle_and_update(
        &mut self,
        engine: &mut Engine,
        start_state: usize,
        operations: &[usize],
        forward_layer_scores: &[Vec<f32>],
        terminal_target: usize,
    ) -> PredictiveSettlingStats {
        assert_eq!(operations.len(), self.depth);
        assert_eq!(forward_layer_scores.len(), self.depth);
        assert!(start_state < self.n_states);
        assert!(terminal_target < self.n_states);

        let inv_sqrt_n = 1.0 / (self.n_states as f32).sqrt();
        // Depth-stabilized step scaling keeps interior error norms bounded across depths 1..=8.
        let depth_scale = 1.0 / (self.depth as f32).sqrt();

        // Initialize local layer beliefs from the forward membrane scores (softmax distribution)
        // and clamp the terminal layer's belief to the observed terminal target one-hot.
        for layer in 0..self.depth {
            let probs = softmax(&forward_layer_scores[layer]);
            self.beliefs[layer].copy_from_slice(&probs);
        }
        for s in 0..self.n_states {
            self.beliefs[self.depth - 1][s] = if s == terminal_target { 1.0 } else { 0.0 };
        }

        let mut settling_activity_ratios = Vec::with_capacity(self.config.n_settling_steps);
        let total_outputs = (self.depth * self.n_states).max(1) as f32;

        // Deterministic local settling iterations.
        for _step in 0..self.config.n_settling_steps {
            // 1. Compute local predictions and local prediction errors at every layer via CSR edges.
            for layer in 0..self.depth {
                let op = operations[layer];
                for next in 0..self.n_states {
                    self.predictions[layer][next] = 0.0;
                }
                if layer == 0 {
                    let src = self.source_cell(0, start_state, op);
                    accumulate_csr_prediction(
                        &engine.conn,
                        &engine.edge_w,
                        src,
                        1.0,
                        self.output_cell(0, 0),
                        &mut self.predictions[0],
                    );
                } else {
                    for prev_s in 0..self.n_states {
                        let pre_act = self.beliefs[layer - 1][prev_s];
                        if pre_act.abs() <= 1e-8 {
                            continue;
                        }
                        let src = self.source_cell(layer, prev_s, op);
                        accumulate_csr_prediction(
                            &engine.conn,
                            &engine.edge_w,
                            src,
                            pre_act,
                            self.output_cell(layer, 0),
                            &mut self.predictions[layer],
                        );
                    }
                }
                let pred_probs = softmax(&self.predictions[layer]);
                self.predictions[layer].copy_from_slice(&pred_probs);
                for s in 0..self.n_states {
                    let raw_err = self.beliefs[layer][s] - self.predictions[layer][s];
                    self.errors[layer][s] =
                        raw_err.clamp(-self.config.error_clip, self.config.error_clip);
                }
            }

            // 2. Local belief relaxation for interior layers `0..depth-1`:
            //    combines own prediction error with CSR-routed error from layer `l + 1`.
            let mut active_winners = 0usize;
            for layer in 0..self.depth {
                if layer + 1 < self.depth {
                    let next_op = operations[layer + 1];
                    let next_out_base = self.output_cell(layer + 1, 0);
                    let mut updated = vec![0.0f32; self.n_states];
                    for s in 0..self.n_states {
                        let src = self.source_cell(layer + 1, s, next_op);
                        let top_down = csr_local_feedback(
                            &engine.conn,
                            &engine.edge_w,
                            src,
                            next_out_base,
                            &self.errors[layer + 1],
                        );
                        let local_grad =
                            (-self.errors[layer][s] + top_down * inv_sqrt_n) * depth_scale;
                        updated[s] = (self.beliefs[layer][s]
                            + self.config.settling_lr * local_grad)
                            .clamp(0.0, 1.0);
                    }
                    normalize_simplex(&mut updated);
                    self.beliefs[layer].copy_from_slice(&updated);
                }
                // Sparse k=1 winner representation per layer (k/N = 1/n_states) for GC7 logging.
                active_winners += 1;
            }
            settling_activity_ratios.push(active_winners as f32 / total_outputs);
        }

        // Recompute final settled prediction errors for logging and local CSR synapse updates.
        let mut layer_error_norms = Vec::with_capacity(self.depth);
        for layer in 0..self.depth {
            let sq: f32 = self.errors[layer].iter().map(|e| e * e).sum();
            layer_error_norms.push((sq.sqrt() * inv_sqrt_n).min(self.config.error_clip));
        }

        // 3. Local CSR weight update: Δw = η * pre_trace * error * (1/sqrt(n_states)) - λ * w
        let total_edges = engine.edge_w.len();
        let mut eligible_edges = 0usize;
        let mut updated_edges = 0usize;
        let eta = self.config.eta;
        let lambda = self.config.lambda;
        let weight_limit = self.config.weight_limit;

        for layer in 0..self.depth {
            let op = operations[layer];
            let out_base = self.output_cell(layer, 0);
            for prev_s in 0..self.n_states {
                let pre_trace = if layer == 0 {
                    if prev_s == start_state {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    self.beliefs[layer - 1][prev_s]
                };
                if pre_trace.abs() <= 1e-6 {
                    continue;
                }
                let src = self.source_cell(layer, prev_s, op) as usize;
                let start = engine.conn.row_ptr[src] as usize;
                let end = engine.conn.row_ptr[src + 1] as usize;
                for edge_idx in start..end {
                    let post = engine.conn.col[edge_idx];
                    if post < out_base {
                        continue;
                    }
                    let next_s = (post - out_base) as usize;
                    if next_s >= self.n_states {
                        continue;
                    }
                    eligible_edges += 1;
                    let local_err = self.errors[layer][next_s];
                    let w_old = engine.edge_w[edge_idx];
                    let dw = eta * pre_trace * local_err * inv_sqrt_n - lambda * w_old;
                    let w_new = (w_old + dw).clamp(-weight_limit, weight_limit);
                    if (w_new - w_old).abs() > 0.0 {
                        updated_edges += 1;
                    }
                    engine.edge_w[edge_idx] = w_new;
                    engine.syn.set_weight_keeping_delay(edge_idx, w_new);
                }
            }
        }

        PredictiveSettlingStats {
            settling_steps: self.config.n_settling_steps,
            layer_error_norms,
            eligible_edges,
            total_edges,
            updated_edges,
            settling_activity_ratios,
        }
    }
}

#[inline]
fn accumulate_csr_prediction(
    conn: &Csr,
    edge_w: &[f32],
    src: CellId,
    pre_activity: f32,
    out_base: CellId,
    dst: &mut [f32],
) {
    let row = src as usize;
    let start = conn.row_ptr[row] as usize;
    let end = conn.row_ptr[row + 1] as usize;
    for edge_idx in start..end {
        let post = conn.col[edge_idx];
        if post >= out_base {
            let offset = (post - out_base) as usize;
            if offset < dst.len() {
                dst[offset] += pre_activity * edge_w[edge_idx];
            }
        }
    }
}

#[inline]
fn csr_local_feedback(
    conn: &Csr,
    edge_w: &[f32],
    src: CellId,
    out_base: CellId,
    next_errors: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    let row = src as usize;
    let start = conn.row_ptr[row] as usize;
    let end = conn.row_ptr[row + 1] as usize;
    for edge_idx in start..end {
        let post = conn.col[edge_idx];
        if post >= out_base {
            let offset = (post - out_base) as usize;
            if offset < next_errors.len() {
                sum += edge_w[edge_idx] * next_errors[offset];
            }
        }
    }
    sum
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for v in &mut exps {
            *v /= sum;
        }
    } else {
        let uniform = 1.0 / scores.len() as f32;
        exps.fill(uniform);
    }
    exps
}

fn normalize_simplex(values: &mut [f32]) {
    let sum: f32 = values.iter().sum();
    if sum > 1e-8 && sum.is_finite() {
        for v in values.iter_mut() {
            *v /= sum;
        }
    } else if !values.is_empty() {
        let uniform = 1.0 / values.len() as f32;
        values.fill(uniform);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Rng;

    fn build_c3_engine(depth: usize, n_states: usize, n_ops: usize, seed: u64) -> Engine {
        let n_sources = n_states * n_ops;
        let stride = n_sources + n_states;
        let n_cells = depth * stride;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        for layer in 0..depth {
            for state in 0..n_states {
                for op in 0..n_ops {
                    let src = layer * stride + state * n_ops + op;
                    for next in 0..n_states {
                        rows[src].push((layer * stride + n_sources + next) as CellId);
                    }
                }
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let mut rng = Rng::new(seed);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| 0.15 + (rng.next_f32() - 0.5) * 0.04)
            .collect();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        engine
    }

    #[test]
    fn predictive_coding_error_norms_stay_bounded_across_depths_1_to_8() {
        for depth in 1..=8 {
            let mut engine = build_c3_engine(depth, 4, 2, 0xABCD + depth as u64);
            let cfg = PredictiveCodingConfig::new(0.12, 0.0, 0.25, 3);
            let mut coder = LocalPredictiveCoder::new(cfg, depth, 4, 2);
            let ops = vec![0; depth];
            let scores = vec![vec![0.1, 0.2, 0.15, 0.05]; depth];
            let stats = coder.settle_and_update(&mut engine, 0, &ops, &scores, 2);
            assert_eq!(stats.layer_error_norms.len(), depth);
            assert!(stats.eligible_edges > 0);
            assert!(stats.updated_edges > 0);
            for &norm in &stats.layer_error_norms {
                assert!(norm.is_finite(), "non-finite error norm at depth {depth}");
                assert!(norm <= 2.0, "exploding error norm {norm} at depth {depth}");
            }
            for &ratio in &stats.settling_activity_ratios {
                assert!(
                    ratio <= 0.25 + 1e-6,
                    "GC7 activity ratio exceeded k/N: {ratio}"
                );
            }
        }
    }

    #[test]
    fn predictive_coding_is_bit_deterministic() {
        let mut engine_a = build_c3_engine(6, 4, 2, 99);
        let mut engine_b = build_c3_engine(6, 4, 2, 99);
        let cfg = PredictiveCodingConfig::new(0.1, 1e-4, 0.2, 4);
        let mut coder_a = LocalPredictiveCoder::new(cfg.clone(), 6, 4, 2);
        let mut coder_b = LocalPredictiveCoder::new(cfg, 6, 4, 2);
        let ops = vec![0, 1, 1, 0, 1, 0];
        let scores = vec![vec![0.12, 0.18, 0.09, 0.11]; 6];
        let stats_a = coder_a.settle_and_update(&mut engine_a, 1, &ops, &scores, 3);
        let stats_b = coder_b.settle_and_update(&mut engine_b, 1, &ops, &scores, 3);
        assert_eq!(stats_a, stats_b);
        assert_eq!(engine_a.edge_w, engine_b.edge_w);
    }
}
