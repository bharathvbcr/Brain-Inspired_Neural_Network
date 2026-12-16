use binn_core::{Csr, Rng};
use binn_engine::Engine;
use binn_hybrid_learn::{topology_signature, CreditFeatures};

/// A terminal-loss-only trace. No intermediate target labels are represented.
#[derive(Clone, Debug)]
pub struct TerminalTrace {
    pub activations: Vec<f32>,
    pub pre_activations: Vec<f32>,
    pub logits: Vec<f32>,
    pub prediction: usize,
}

#[derive(Clone, Debug)]
pub struct TeacherTargets {
    pub loss: f32,
    pub edge_deltas: Vec<f32>,
    pub post_credits: Vec<f32>,
    pub features: Vec<CreditFeatures>,
}

pub trait TerminalTeacher {
    fn targets(
        &self,
        model: &SparseTerminalModel,
        trace: &TerminalTrace,
        terminal_label: usize,
        learning_rate: f32,
    ) -> TeacherTargets;
}

/// Hand-coded reverse pass for the smooth surrogate used by H0.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerminalTraceTeacher;

impl TerminalTeacher for TerminalTraceTeacher {
    fn targets(
        &self,
        model: &SparseTerminalModel,
        trace: &TerminalTrace,
        terminal_label: usize,
        learning_rate: f32,
    ) -> TeacherTargets {
        assert!(terminal_label < model.output_size());
        let probabilities = softmax(&trace.logits);
        let loss = -probabilities[terminal_label].max(1e-12).ln();
        let mut cell_credit = vec![0.0f32; model.n_cells()];
        let output_start = model.layer_offsets[model.layer_sizes.len() - 1];
        for (index, probability) in probabilities.iter().copied().enumerate() {
            cell_credit[output_start + index] = f32::from(index == terminal_label) - probability;
        }

        for layer in (1..model.layer_sizes.len() - 1).rev() {
            let start = model.layer_offsets[layer];
            let end = start + model.layer_sizes[layer];
            for pre in start..end {
                let outgoing = edge_range(&model.engine.conn, pre);
                let downstream = outgoing
                    .clone()
                    .map(|edge| {
                        let post = model.engine.conn.col[edge] as usize;
                        model.engine.edge_w[edge] * cell_credit[post]
                    })
                    .sum::<f32>();
                let activation = trace.activations[pre];
                cell_credit[pre] = downstream * (1.0 - activation * activation);
            }
        }

        let mut edge_deltas = vec![0.0f32; model.engine.edge_w.len()];
        for (pre, &pre_act) in trace.activations.iter().enumerate().take(model.n_cells()) {
            for edge in edge_range(&model.engine.conn, pre) {
                let post = model.engine.conn.col[edge] as usize;
                let delta = learning_rate * pre_act * cell_credit[post];
                edge_deltas[edge] = delta;
            }
        }
        TeacherTargets {
            loss,
            edge_deltas,
            post_credits: cell_credit
                .into_iter()
                .map(|credit| learning_rate * credit)
                .collect(),
            features: model.credit_features(trace, None),
        }
    }
}

/// Fixed deterministic feedback matrices for multi-step direct feedback alignment.
///
/// Matrices are generated exclusively from a seeded ChaCha12 RNG (`binn_core::Rng`)
/// so projections are bit-reproducible across platforms (GC3). The final step
/// uses the identity projection (`y - p`); earlier steps project the terminal
/// softmax error through a fixed residual-aligned feedback matrix `B_t`.
#[derive(Clone, Debug)]
pub struct FeedbackAlignmentProjector {
    dim: usize,
    max_depth: usize,
    /// Per-step `dim x dim` row-major feedback matrices for steps `0..max_depth`.
    matrices: Vec<Vec<f32>>,
}

impl FeedbackAlignmentProjector {
    /// Construct fixed ChaCha12-seeded feedback matrices for up to `max_depth` steps.
    pub fn new(dim: usize, max_depth: usize, seed: u64) -> Self {
        assert!(dim > 0, "feedback projection dimension must be positive");
        assert!(max_depth > 0, "max_depth must be positive");
        let mut rng = Rng::new(seed);
        let scale = 0.35 / (dim as f32).sqrt();
        let mut matrices = Vec::with_capacity(max_depth);
        for _step in 0..max_depth {
            let mut matrix = vec![0.0f32; dim * dim];
            for row in 0..dim {
                let mut row_norm_sq = 0.0f32;
                for col in 0..dim {
                    let noise = (rng.next_f32() * 2.0 - 1.0) * scale;
                    let value = if row == col { 1.0 + noise } else { noise };
                    matrix[row * dim + col] = value;
                    row_norm_sq += value * value;
                }
                let inv_norm = 1.0 / row_norm_sq.sqrt().max(1e-12);
                for col in 0..dim {
                    matrix[row * dim + col] *= inv_norm;
                }
            }
            matrices.push(matrix);
        }
        Self {
            dim,
            max_depth,
            matrices,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Project terminal softmax error `(y - p)` onto composition step `step` of `depth`.
    ///
    /// At the terminal step (`step + 1 == depth`), returns `terminal_error` verbatim.
    /// At earlier steps, applies the fixed deterministic feedback matrix `B_step`.
    pub fn project(&self, step: usize, depth: usize, terminal_error: &[f32]) -> Vec<f32> {
        assert_eq!(terminal_error.len(), self.dim);
        assert!(depth > 0 && depth <= self.max_depth);
        assert!(step < depth);
        if step + 1 == depth {
            return terminal_error.to_vec();
        }
        let matrix = &self.matrices[step];
        let mut projected = vec![0.0f32; self.dim];
        for (row, slot) in projected.iter_mut().enumerate() {
            let row_offset = row * self.dim;
            let mut acc = 0.0f32;
            for (col, &err) in terminal_error.iter().enumerate() {
                acc += matrix[row_offset + col] * err;
            }
            *slot = acc;
        }
        projected
    }
}

/// Terminal-only local auxiliary credit teacher using direct feedback alignment (DFA).
///
/// Projects only the terminal softmax error `(y - p)` onto each hidden layer via
/// fixed ChaCha12-seeded feedback matrices combined with local pre-activation scores.
#[derive(Clone, Debug)]
pub struct LocalAuxiliaryTeacher {
    feedback_seed: u64,
}

impl LocalAuxiliaryTeacher {
    pub fn new(feedback_seed: u64) -> Self {
        Self { feedback_seed }
    }
}

impl TerminalTeacher for LocalAuxiliaryTeacher {
    fn targets(
        &self,
        model: &SparseTerminalModel,
        trace: &TerminalTrace,
        terminal_label: usize,
        learning_rate: f32,
    ) -> TeacherTargets {
        assert!(terminal_label < model.output_size());
        let probabilities = softmax(&trace.logits);
        let loss = -probabilities[terminal_label].max(1e-12).ln();
        let terminal_error = probabilities
            .iter()
            .copied()
            .enumerate()
            .map(|(index, probability)| f32::from(index == terminal_label) - probability)
            .collect::<Vec<_>>();

        let mut cell_credit = vec![0.0f32; model.n_cells()];
        let output_start = model.layer_offsets[model.layer_sizes.len() - 1];
        for (index, &error) in terminal_error.iter().enumerate() {
            cell_credit[output_start + index] = error;
        }

        let mut rng = Rng::new(self.feedback_seed);
        let scale = 1.0 / (model.output_size() as f32).sqrt();
        for layer in 1..model.layer_sizes.len() - 1 {
            let start = model.layer_offsets[layer];
            let end = start + model.layer_sizes[layer];
            for cell in start..end {
                let mut projected = 0.0f32;
                for &error in &terminal_error {
                    let b = (rng.next_f32() * 2.0 - 1.0) * scale;
                    projected += b * error;
                }
                let activation = trace.activations[cell];
                cell_credit[cell] = projected * (1.0 - activation * activation);
            }
        }

        let mut edge_deltas = vec![0.0f32; model.engine.edge_w.len()];
        for (pre, &pre_act) in trace.activations.iter().enumerate().take(model.n_cells()) {
            for edge in edge_range(&model.engine.conn, pre) {
                let post = model.engine.conn.col[edge] as usize;
                edge_deltas[edge] = learning_rate * pre_act * cell_credit[post];
            }
        }
        TeacherTargets {
            loss,
            edge_deltas,
            post_credits: cell_credit
                .into_iter()
                .map(|credit| learning_rate * credit)
                .collect(),
            features: model.credit_features(trace, None),
        }
    }
}

/// Compute per-cell winner margins from a population's membrane scores.
///
/// The winning cell receives `winner_score - runner_up_score >= 0.0`; every
/// non-winning cell receives `score - winner_score <= 0.0`, separating winners
/// from near-miss and far-loser competitors.
pub(crate) fn winner_margins(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    if scores.len() == 1 {
        return vec![0.0];
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut second_val = f32::NEG_INFINITY;
    for (idx, &score) in scores.iter().enumerate() {
        if score > best_val {
            second_val = best_val;
            best_val = score;
            best_idx = idx;
        } else if score > second_val {
            second_val = score;
        }
    }
    scores
        .iter()
        .enumerate()
        .map(|(idx, &score)| {
            if idx == best_idx {
                best_val - second_val
            } else {
                score - best_val
            }
        })
        .collect()
}

/// A sparse, layer-structured smooth surrogate whose weights are stored in the
/// production `Engine` representation.
///
/// It is intentionally an H0 matched sparse surrogate, not a claim that the
/// hard event dynamics are differentiable.
pub struct SparseTerminalModel {
    pub engine: Engine,
    pub(crate) layer_sizes: Vec<usize>,
    pub(crate) layer_offsets: Vec<usize>,
}

impl Clone for SparseTerminalModel {
    fn clone(&self) -> Self {
        let mut engine = Engine::with_cells(self.n_cells());
        engine.set_connectivity(self.engine.conn.clone(), self.engine.edge_w.clone());
        Self {
            engine,
            layer_sizes: self.layer_sizes.clone(),
            layer_offsets: self.layer_offsets.clone(),
        }
    }
}

impl SparseTerminalModel {
    pub fn new(layer_sizes: Vec<usize>, seed: u64) -> Self {
        assert!(layer_sizes.len() >= 2);
        assert!(layer_sizes.iter().all(|&size| size > 0));
        let mut layer_offsets = Vec::with_capacity(layer_sizes.len());
        let mut n_cells = 0usize;
        for &size in &layer_sizes {
            layer_offsets.push(n_cells);
            n_cells += size;
        }
        let mut rows = vec![Vec::new(); n_cells];
        for layer in 0..layer_sizes.len() - 1 {
            let pre_start = layer_offsets[layer];
            let post_start = layer_offsets[layer + 1];
            for row in rows.iter_mut().skip(pre_start).take(layer_sizes[layer]) {
                row.extend((post_start..post_start + layer_sizes[layer + 1]).map(|v| v as u32));
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let mut rng = LocalRng::new(seed);
        let weights = (0..conn.nnz())
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.22)
            .collect::<Vec<_>>();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        Self {
            engine,
            layer_sizes,
            layer_offsets,
        }
    }

    pub fn n_cells(&self) -> usize {
        self.engine.num_cells()
    }

    pub fn output_size(&self) -> usize {
        *self.layer_sizes.last().expect("layers")
    }

    pub fn signature(&self) -> u64 {
        topology_signature(&self.engine)
    }

    pub fn forward(&self, input: &[f32]) -> TerminalTrace {
        assert_eq!(input.len(), self.layer_sizes[0]);
        let mut activations = vec![0.0f32; self.n_cells()];
        let mut pre_activations = vec![0.0f32; self.n_cells()];
        activations[..input.len()].copy_from_slice(input);
        pre_activations[..input.len()].copy_from_slice(input);
        for layer in 1..self.layer_sizes.len() {
            let start = self.layer_offsets[layer];
            let end = start + self.layer_sizes[layer];
            for post in start..end {
                let mut sum = 0.0f32;
                for (pre, &activation) in activations.iter().enumerate().take(start) {
                    if let Some(edge) = edge_index(&self.engine.conn, pre, post) {
                        sum += self.engine.edge_w[edge] * activation;
                    }
                }
                pre_activations[post] = sum;
                activations[post] = if layer + 1 == self.layer_sizes.len() {
                    sum
                } else {
                    sum.tanh()
                };
            }
        }
        let output_start = *self.layer_offsets.last().expect("output offset");
        let logits = activations[output_start..].to_vec();
        let prediction = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
            .unwrap_or(0);
        TerminalTrace {
            activations,
            pre_activations,
            logits,
            prediction,
        }
    }

    pub fn credit_features(
        &self,
        trace: &TerminalTrace,
        broadcast_reward: Option<f32>,
    ) -> Vec<CreditFeatures> {
        let mut margins = vec![0.0f32; self.n_cells()];
        for (&offset, &size) in self.layer_offsets.iter().zip(&self.layer_sizes) {
            let layer_margins = winner_margins(&trace.pre_activations[offset..offset + size]);
            margins[offset..offset + size].copy_from_slice(&layer_margins);
        }
        let mut features = Vec::with_capacity(self.engine.edge_w.len());
        for pre in 0..self.n_cells() {
            for edge in edge_range(&self.engine.conn, pre) {
                let post = self.engine.conn.col[edge] as usize;
                features.push(CreditFeatures {
                    pre_trace: trace.activations[pre],
                    post_trace: trace.activations[post],
                    eligibility: trace.activations[pre] * trace.activations[post],
                    weight: self.engine.edge_w[edge],
                    pre_membrane: trace.pre_activations[pre],
                    post_membrane: trace.pre_activations[post],
                    pre_threshold: 0.0,
                    post_threshold: 0.0,
                    pre_activity: trace.activations[pre].abs(),
                    post_activity: trace.activations[post].abs(),
                    post_winner_margin: margins[post],
                    structural_id: ((pre as u32) << 16) ^ post as u32,
                    broadcast_reward,
                });
            }
        }
        features
    }

    pub fn apply_deltas(&mut self, deltas: &[f32]) {
        assert_eq!(deltas.len(), self.engine.edge_w.len());
        for (edge, &delta) in deltas.iter().enumerate() {
            let updated = (self.engine.edge_w[edge] + delta).clamp(-8.0, 8.0);
            self.engine.edge_w[edge] = updated;
            self.engine.syn.set_weight_keeping_delay(edge, updated);
        }
    }
}

pub(crate) fn edge_index(conn: &Csr, pre: usize, post: usize) -> Option<usize> {
    edge_range(conn, pre).find(|&edge| conn.col[edge] as usize == post)
}

pub(crate) fn edge_range(conn: &Csr, pre: usize) -> std::ops::Range<usize> {
    conn.row_ptr[pre] as usize..conn.row_ptr[pre + 1] as usize
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values = logits
        .iter()
        .map(|value| (*value - max).exp())
        .collect::<Vec<_>>();
    let sum = values.iter().sum::<f32>().max(1e-12);
    for value in &mut values {
        *value /= sum;
    }
    values
}

#[derive(Clone, Copy)]
pub(crate) struct LocalRng(u64);

impl LocalRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.0 = value;
        value.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(crate) fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    pub(crate) fn index(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_teacher_matches_finite_difference() {
        let model = SparseTerminalModel::new(vec![3, 4, 2], 7);
        let input = [0.3, -0.7, 0.9];
        let trace = model.forward(&input);
        let targets = TerminalTraceTeacher.targets(&model, &trace, 1, 1.0);
        let epsilon = 1e-3f32;
        for edge in 0..model.engine.edge_w.len() {
            let mut plus = model.clone();
            plus.engine.edge_w[edge] += epsilon;
            plus.engine.syn.as_mut_slice()[edge].weight = plus.engine.edge_w[edge];
            let plus_loss = TerminalTraceTeacher
                .targets(&plus, &plus.forward(&input), 1, 1.0)
                .loss;
            let mut minus = model.clone();
            minus.engine.edge_w[edge] -= epsilon;
            minus.engine.syn.as_mut_slice()[edge].weight = minus.engine.edge_w[edge];
            let minus_loss = TerminalTraceTeacher
                .targets(&minus, &minus.forward(&input), 1, 1.0)
                .loss;
            let descent = -(plus_loss - minus_loss) / (2.0 * epsilon);
            assert!(
                (targets.edge_deltas[edge] - descent).abs() < 2e-3,
                "edge {edge}: analytic={} numeric={descent}",
                targets.edge_deltas[edge]
            );
        }
    }

    #[test]
    fn feedback_projector_is_deterministic_and_identity_at_terminal_step() {
        let a = FeedbackAlignmentProjector::new(4, 6, 0x1234_5678);
        let b = FeedbackAlignmentProjector::new(4, 6, 0x1234_5678);
        let err = [0.7, -0.2, -0.3, -0.2];
        for step in 0..6 {
            let pa = a.project(step, 6, &err);
            let pb = b.project(step, 6, &err);
            assert_eq!(pa, pb);
            assert!(pa.iter().all(|v| v.is_finite()));
        }
        assert_eq!(a.project(5, 6, &err), err);
    }

    #[test]
    fn local_auxiliary_teacher_reduces_loss_on_sparse_terminal_model() {
        let mut model = SparseTerminalModel::new(vec![3, 4, 2], 19);
        let teacher = LocalAuxiliaryTeacher::new(0xabcd_ef01);
        let input = [0.4, -0.6, 0.8];
        let before = model.forward(&input);
        let targets = teacher.targets(&model, &before, 1, 0.05);
        model.apply_deltas(&targets.edge_deltas);
        let after = model.forward(&input);
        let after_loss = teacher.targets(&model, &after, 1, 0.05).loss;
        assert!(
            after_loss < targets.loss,
            "expected loss drop: before={} after={after_loss}",
            targets.loss
        );
    }
}
