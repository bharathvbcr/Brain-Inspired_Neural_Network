//! Matched-parameter and matched-compute backpropagation baselines for
//! variational predictive coding comparisons on C3 v2 and R1 (GC1-exempt
//! `*_baseline.rs` reference module).
//!
//! Following the [`crate::matched_deep_gradient`] contract, every baseline here
//! starts from the exact same parameter count and initial weights as its
//! predictive coding counterpart and discloses exact multiply-add counts per
//! training sample for both single-pass (`1×`) and matched-compute (`K`-step
//! equivalent) budgets.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

/// Stable reference label for matched-parameter / matched-compute backprop.
pub const PC_MATCHED_BACKPROP_LABEL: &str = "PC_MATCHED_PARAMETER_COMPUTE_BACKPROP_BASELINE";

/// Depth-matched backpropagation baseline for C3 v2 transition chains.
///
/// Stores `depth` layers, each with `n_operations` transition matrices of shape
/// `n_states × n_states` (row-major: `next * n_states + prev`), matching the
/// exact synaptic parameter count and initialization of `C3ProductionGraph`.
#[derive(Clone, Debug)]
pub struct MatchedChainBackprop {
    pub depth: usize,
    pub n_states: usize,
    pub n_operations: usize,
    /// `weights[layer][op][next * n_states + prev]`
    pub weights: Vec<Vec<Vec<f32>>>,
    pub lr: f32,
    pub lambda: f32,
    pub total_macs: u64,
    pub total_steps: u64,
}

impl MatchedChainBackprop {
    /// Construct directly from initial per-(layer, op) weight slices so weight
    /// initialization is bit-identical to `C3ProductionGraph`.
    pub fn from_layer_weights(
        depth: usize,
        n_states: usize,
        n_operations: usize,
        weights: Vec<Vec<Vec<f32>>>,
        lr: f32,
        lambda: f32,
    ) -> Self {
        assert_eq!(weights.len(), depth);
        for layer in &weights {
            assert_eq!(layer.len(), n_operations);
            for mat in layer {
                assert_eq!(mat.len(), n_states * n_states);
            }
        }
        Self {
            depth,
            n_states,
            n_operations,
            weights,
            lr,
            lambda,
            total_macs: 0,
            total_steps: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        self.depth * self.n_operations * self.n_states * self.n_states
    }

    /// Forward pass through the chain with continuous linear activations,
    /// returning all layer activations `acts[0..=depth]` and MAC count.
    pub fn forward(&self, start: usize, operations: &[usize]) -> (Vec<Vec<f32>>, u64) {
        assert_eq!(operations.len(), self.depth);
        let mut acts = Vec::with_capacity(self.depth + 1);
        let mut cur = vec![0.0f32; self.n_states];
        cur[start] = 1.0;
        acts.push(cur);

        let mut macs = 0u64;
        for (l, &op) in operations.iter().enumerate() {
            let prev = &acts[l];
            let w = &self.weights[l][op];
            let mut next = vec![0.0f32; self.n_states];
            for row in 0..self.n_states {
                let mut acc = 0.0f32;
                let base = row * self.n_states;
                for col in 0..self.n_states {
                    acc += w[base + col] * prev[col];
                }
                next[row] = acc;
            }
            macs += (self.n_states * self.n_states) as u64;
            acts.push(next);
        }
        (acts, macs)
    }

    /// Continuous forward readout: `argmax(acts[depth])` (matches projecting
    /// settled output values `x_D` with `k_wta_in_place(..., 1)`).
    pub fn predict_continuous(&self, start: usize, operations: &[usize]) -> usize {
        let (acts, _) = self.forward(start, operations);
        let out = &acts[self.depth];
        let mut best_next = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (s, &score) in out.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_next = s;
            }
        }
        best_next
    }

    /// Argmax prediction using the discrete winner-take-all rollout matching
    /// `C3ProductionGraph::forward` (strictly target-independent, zero updates).
    pub fn predict_wta(&self, start: usize, operations: &[usize]) -> usize {
        let mut state = start;
        for (l, &op) in operations.iter().enumerate() {
            let w = &self.weights[l][op];
            let mut best_next = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for next in 0..self.n_states {
                let score = w[next * self.n_states + state];
                if score > best_score {
                    best_score = score;
                    best_next = next;
                }
            }
            state = best_next;
        }
        state
    }

    /// Single-pass exact backpropagation update for MSE loss
    /// `L = 0.5 * ||one_hot(target) - acts[depth]||^2`, repeated `inner_steps`
    /// times when matching the compute budget of K-step settling.
    pub fn train_example(
        &mut self,
        start: usize,
        operations: &[usize],
        target: usize,
        inner_steps: usize,
    ) -> u64 {
        let mut sample_macs = 0u64;
        for _ in 0..inner_steps.max(1) {
            let (acts, fwd_macs) = self.forward(start, operations);
            sample_macs += fwd_macs;

            // Output error: y - y_hat
            let mut delta = vec![0.0f32; self.n_states];
            for s in 0..self.n_states {
                delta[s] = f32::from(s == target) - acts[self.depth][s];
            }

            // Backpropagate through layers from depth-1 down to 0.
            let mut prev_delta = vec![0.0f32; self.n_states];
            for l in (0..self.depth).rev() {
                let op = operations[l];
                let prev_act = &acts[l];
                let w = &mut self.weights[l][op];

                if l > 0 {
                    prev_delta.fill(0.0);
                    for row in 0..self.n_states {
                        let d = delta[row];
                        let base = row * self.n_states;
                        for col in 0..self.n_states {
                            prev_delta[col] += w[base + col] * d;
                        }
                    }
                    sample_macs += (self.n_states * self.n_states) as u64;
                }

                for row in 0..self.n_states {
                    let g = self.lr * delta[row];
                    let base = row * self.n_states;
                    for col in 0..self.n_states {
                        let idx = base + col;
                        w[idx] += g * prev_act[col] - self.lambda * w[idx];
                    }
                }
                sample_macs += (self.n_states * self.n_states) as u64;

                if l > 0 {
                    std::mem::swap(&mut delta, &mut prev_delta);
                }
            }
            self.total_steps += 1;
        }
        self.total_macs = self.total_macs.saturating_add(sample_macs);
        sample_macs
    }

    pub fn mean_macs_per_sample(&self, n_samples: usize) -> f64 {
        if n_samples == 0 {
            return 0.0;
        }
        self.total_macs as f64 / n_samples as f64
    }

    pub fn weight_bits(&self) -> Vec<u32> {
        let mut bits = Vec::with_capacity(self.param_count());
        for layer in &self.weights {
            for op in layer {
                bits.extend(op.iter().map(|v| v.to_bits()));
            }
        }
        bits
    }
}

/// Matched-parameter / matched-compute 2-layer `Tanh` backpropagation baseline
/// for R1 multi-area hub composition (`n_in -> n_hidden -> n_out`).
#[derive(Clone, Debug)]
pub struct MatchedHubBackprop {
    pub n_in: usize,
    pub n_hidden: usize,
    pub n_out: usize,
    /// `n_hidden × n_in` (row-major)
    pub w1: Vec<f32>,
    /// `n_out × n_hidden` (row-major)
    pub w2: Vec<f32>,
    pub lr: f32,
    pub lambda: f32,
    pub total_macs: u64,
    pub total_samples: u64,
}

impl MatchedHubBackprop {
    /// Construct with seeded initialization matching `PredictiveHierarchy::new_full_csr`.
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_out: usize,
        init_scale: f32,
        lr: f32,
        lambda: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed ^ 0x5043_4855_4242_0001);
        let s1 = init_scale / (n_in as f32).sqrt();
        let w1 = (0..n_hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * s1)
            .collect();
        let s2 = init_scale / (n_hidden as f32).sqrt();
        let w2 = (0..n_out * n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * s2)
            .collect();
        Self {
            n_in,
            n_hidden,
            n_out,
            w1,
            w2,
            lr,
            lambda,
            total_macs: 0,
            total_samples: 0,
        }
    }

    /// Construct from explicit weight slices for bit-identical initialization
    /// against a `PredictiveHierarchy` (`w_ff[0]`, `w_ff[1]`).
    pub fn from_weights(
        n_in: usize,
        n_hidden: usize,
        n_out: usize,
        w1: Vec<f32>,
        w2: Vec<f32>,
        lr: f32,
        lambda: f32,
    ) -> Self {
        assert_eq!(w1.len(), n_hidden * n_in);
        assert_eq!(w2.len(), n_out * n_hidden);
        Self {
            n_in,
            n_hidden,
            n_out,
            w1,
            w2,
            lr,
            lambda,
            total_macs: 0,
            total_samples: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len() + self.w2.len()
    }

    /// Forward pass: `f0 = tanh(x)`, `h_pre = W1 * f0`, `h = tanh(h_pre)`,
    /// `out = W2 * h` (matches `PredictiveHierarchy` with `PredictiveActivation::Tanh`).
    pub fn forward(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u64) {
        assert_eq!(input.len(), self.n_in);
        let f0: Vec<f32> = input.iter().map(|&v| v.tanh()).collect();
        let mut h_pre = vec![0.0f32; self.n_hidden];
        for j in 0..self.n_hidden {
            let mut acc = 0.0f32;
            let base = j * self.n_in;
            for i in 0..self.n_in {
                acc += self.w1[base + i] * f0[i];
            }
            h_pre[j] = acc;
        }
        let h: Vec<f32> = h_pre.iter().map(|&v| v.tanh()).collect();
        let mut out = vec![0.0f32; self.n_out];
        for k in 0..self.n_out {
            let mut acc = 0.0f32;
            let base = k * self.n_hidden;
            for j in 0..self.n_hidden {
                acc += self.w2[base + j] * h[j];
            }
            out[k] = acc;
        }
        let macs = (self.n_hidden * self.n_in + self.n_out * self.n_hidden) as u64;
        (f0, h_pre, h, out, macs)
    }

    /// Train on one example with exact backprop for `inner_steps` steps.
    pub fn train_example(&mut self, input: &[f32], target: &[f32], inner_steps: usize) -> u64 {
        assert_eq!(target.len(), self.n_out);
        let mut sample_macs = 0u64;
        for _ in 0..inner_steps.max(1) {
            let (f0, _h_pre, h, out, fwd_macs) = self.forward(input);
            sample_macs += fwd_macs;

            let err_out: Vec<f32> = target
                .iter()
                .zip(out.iter())
                .map(|(&y, &o)| y - o)
                .collect();
            let mut delta_h = vec![0.0f32; self.n_hidden];
            for k in 0..self.n_out {
                let eo = err_out[k];
                let base = k * self.n_hidden;
                for j in 0..self.n_hidden {
                    delta_h[j] += self.w2[base + j] * eo;
                }
            }
            sample_macs += (self.n_out * self.n_hidden) as u64;

            for j in 0..self.n_hidden {
                let deriv = 1.0 - h[j] * h[j];
                delta_h[j] *= deriv;
            }

            // Update W2
            for k in 0..self.n_out {
                let g = self.lr * err_out[k];
                let base = k * self.n_hidden;
                for j in 0..self.n_hidden {
                    let idx = base + j;
                    self.w2[idx] += g * h[j] - self.lambda * self.w2[idx];
                }
            }
            sample_macs += (self.n_out * self.n_hidden) as u64;

            // Update W1
            for j in 0..self.n_hidden {
                let g = self.lr * delta_h[j];
                let base = j * self.n_in;
                for i in 0..self.n_in {
                    let idx = base + i;
                    self.w1[idx] += g * f0[i] - self.lambda * self.w1[idx];
                }
            }
            sample_macs += (self.n_hidden * self.n_in) as u64;
        }
        self.total_macs = self.total_macs.saturating_add(sample_macs);
        self.total_samples += 1;
        sample_macs
    }

    pub fn predict_class(&self, input: &[f32]) -> u32 {
        let (_, _, _, out, _) = self.forward(input);
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in out.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        best_idx as u32
    }

    pub fn mean_macs_per_sample(&self) -> f64 {
        if self.total_samples == 0 {
            return 0.0;
        }
        self.total_macs as f64 / self.total_samples as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_chain_backprop_learns_2_layer_permutation() {
        let mut rng = Rng::new(77);
        let weights: Vec<Vec<Vec<f32>>> = (0..2)
            .map(|_| {
                (0..2)
                    .map(|_| {
                        (0..16)
                            .map(|_| 0.15 + (rng.next_f32() - 0.5) * 0.2)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut bp = MatchedChainBackprop::from_layer_weights(2, 4, 2, weights, 0.05, 0.0);
        assert_eq!(bp.param_count(), 64);

        for _ in 0..800 {
            let start = (rng.next_u64() as usize) % 4;
            let op0 = (rng.next_u64() as usize) % 2;
            let op1 = (rng.next_u64() as usize) % 2;
            let s1 = if op0 == 0 {
                (start + 1) % 4
            } else {
                (start * 3 + 1) % 4
            };
            let tgt = if op1 == 0 {
                (s1 + 1) % 4
            } else {
                (s1 * 3 + 1) % 4
            };
            bp.train_example(start, &[op0, op1], tgt, 1);
        }
        let mut correct = 0usize;
        for start in 0..4 {
            for op0 in 0..2 {
                for op1 in 0..2 {
                    let s1 = if op0 == 0 {
                        (start + 1) % 4
                    } else {
                        (start * 3 + 1) % 4
                    };
                    let tgt = if op1 == 0 {
                        (s1 + 1) % 4
                    } else {
                        (s1 * 3 + 1) % 4
                    };
                    if bp.predict_continuous(start, &[op0, op1]) == tgt {
                        correct += 1;
                    }
                }
            }
        }
        assert!(correct >= 15, "expected >= 15/16, got {correct}/16");
    }

    #[test]
    fn matched_hub_backprop_learns_nonlinear_xor_like_separable_task() {
        let mut bp = MatchedHubBackprop::new(4, 12, 2, 0.5, 0.05, 0.0, 99);
        assert_eq!(bp.param_count(), 4 * 12 + 12 * 2);
        let mut rng = Rng::new(123);
        for _ in 0..500 {
            let b0 = usize::from(rng.next_f32() >= 0.5);
            let b1 = usize::from(rng.next_f32() >= 0.5);
            let b2 = usize::from(rng.next_f32() >= 0.5);
            let x = [b0 as f32 - 0.5, b1 as f32 - 0.5, b2 as f32 - 0.5, 0.5];
            let label = usize::from(b0 + b1 + b2 >= 2);
            let target = [f32::from(label == 0), f32::from(label == 1)];
            bp.train_example(&x, &target, 1);
        }
        let mut correct = 0usize;
        for _ in 0..100 {
            let b0 = usize::from(rng.next_f32() >= 0.5);
            let b1 = usize::from(rng.next_f32() >= 0.5);
            let b2 = usize::from(rng.next_f32() >= 0.5);
            let x = [b0 as f32 - 0.5, b1 as f32 - 0.5, b2 as f32 - 0.5, 0.5];
            let label = u32::from(b0 + b1 + b2 >= 2);
            if bp.predict_class(&x) == label {
                correct += 1;
            }
        }
        assert!(correct >= 90, "expected >= 90/100, got {correct}/100");
    }
}
