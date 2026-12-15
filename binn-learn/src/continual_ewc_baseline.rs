//! Parameter-matched hidden-layer Elastic Weight Consolidation (EWC) baseline.
//!
//! **GC1 exempt** (`*_baseline.rs`). Must never be imported into `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` paths.
//!
//! Pure-Rust 1-hidden-layer ReLU MLP (`n_in -> n_hidden -> n_classes`) trained
//! with online SGD + diagonal Fisher EWC quadratic penalty (Kirkpatrick et al.,
//! 2017). Uses `binn_core::Rng` (ChaCha12) for deterministic initialization.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

use crate::continual_capacity::mlp_param_count;

/// Stable label for continual-suite reporting.
pub const CONTINUAL_EWC_BASELINE_LABEL: &str = "CONTINUAL_EWC_HIDDEN_MLP_BASELINE";

/// 1-hidden-layer ReLU MLP with diagonal Fisher EWC consolidation.
#[derive(Clone, Debug)]
pub struct ContinualEwcBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    lambda_ewc: f32,
    /// Flat parameter vector: `[W1 (h*in), b1 (h), W2 (c*h), b2 (c)]`.
    params: Vec<f32>,
    /// Snapshot of parameters at the end of the previous consolidated task.
    anchor: Vec<f32>,
    /// Accumulated empirical diagonal Fisher information.
    fisher: Vec<f32>,
    /// Whether at least one task has been consolidated.
    has_anchor: bool,
}

impl ContinualEwcBaseline {
    /// Construct a new EWC baseline with deterministic He-scaled initialization.
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        lr: f32,
        lambda_ewc: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        assert!(lr > 0.0 && lr.is_finite());
        assert!(lambda_ewc >= 0.0 && lambda_ewc.is_finite());

        let n_params = mlp_param_count(n_in, n_hidden, n_classes);
        let mut params = vec![0.0f32; n_params];
        let mut rng = Rng::new(seed ^ 0xEFC0_BA5E_0001);

        let w1_len = n_hidden * n_in;
        let b1_off = w1_len;
        let w2_off = b1_off + n_hidden;
        let w2_len = n_classes * n_hidden;

        let scale1 = (2.0 / n_in as f32).sqrt() * 0.5;
        for w in &mut params[..w1_len] {
            *w = (rng.next_f32() * 2.0 - 1.0) * scale1;
        }
        let scale2 = (1.0 / n_hidden as f32).sqrt() * 0.5;
        for w in &mut params[w2_off..w2_off + w2_len] {
            *w = (rng.next_f32() * 2.0 - 1.0) * scale2;
        }

        Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            lambda_ewc,
            anchor: vec![0.0; n_params],
            fisher: vec![0.0; n_params],
            params,
            has_anchor: false,
        }
    }

    /// Exact trainable parameter count.
    #[inline]
    pub fn n_params(&self) -> usize {
        self.params.len()
    }

    /// Hidden width.
    #[inline]
    pub fn n_hidden(&self) -> usize {
        self.n_hidden
    }

    /// Configured EWC penalty weight `lambda_ewc`.
    #[inline]
    pub fn lambda_ewc(&self) -> f32 {
        self.lambda_ewc
    }

    /// Forward pass returning `(hidden_activations, logits)`.
    fn forward(&self, features: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(features.len(), self.n_in);
        let w1_len = self.n_hidden * self.n_in;
        let b1_off = w1_len;
        let w2_off = b1_off + self.n_hidden;
        let b2_off = w2_off + self.n_classes * self.n_hidden;

        let mut h = vec![0.0f32; self.n_hidden];
        for j in 0..self.n_hidden {
            let row = j * self.n_in;
            let mut s = self.params[b1_off + j];
            for i in 0..self.n_in {
                s += self.params[row + i] * features[i];
            }
            h[j] = s.max(0.0);
        }

        let mut logits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            let row = w2_off + c * self.n_hidden;
            let mut s = self.params[b2_off + c];
            for j in 0..self.n_hidden {
                s += self.params[row + j] * h[j];
            }
            logits[c] = s;
        }
        (h, logits)
    }

    /// Compute softmax cross-entropy gradient vector `dL/dtheta` for one example.
    fn ce_gradient(&self, features: &[f32], label: u32) -> Vec<f32> {
        let (h, logits) = self.forward(features);
        let probs = softmax(&logits);
        let y = label as usize;
        assert!(y < self.n_classes, "label {y} out of range");

        let w1_len = self.n_hidden * self.n_in;
        let b1_off = w1_len;
        let w2_off = b1_off + self.n_hidden;
        let b2_off = w2_off + self.n_classes * self.n_hidden;

        let mut grad = vec![0.0f32; self.params.len()];
        let mut d_logits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            d_logits[c] = probs[c] - if c == y { 1.0 } else { 0.0 };
            grad[b2_off + c] = d_logits[c];
            let row = w2_off + c * self.n_hidden;
            for j in 0..self.n_hidden {
                grad[row + j] = d_logits[c] * h[j];
            }
        }

        for j in 0..self.n_hidden {
            if h[j] <= 0.0 {
                continue;
            }
            let mut dh = 0.0f32;
            for c in 0..self.n_classes {
                dh += self.params[w2_off + c * self.n_hidden + j] * d_logits[c];
            }
            grad[b1_off + j] = dh;
            let row = j * self.n_in;
            for i in 0..self.n_in {
                grad[row + i] = dh * features[i];
            }
        }
        grad
    }

    /// Observe one training example and apply a single SGD + EWC penalty step.
    pub fn observe(&mut self, features: &[f32], label: u32) {
        let grad = self.ce_gradient(features, label);
        if self.has_anchor && self.lambda_ewc > 0.0 {
            for i in 0..self.params.len() {
                let reg = self.lambda_ewc * self.fisher[i] * (self.params[i] - self.anchor[i]);
                let step = (grad[i] + reg).clamp(-5.0, 5.0);
                self.params[i] -= self.lr * step;
            }
        } else {
            for i in 0..self.params.len() {
                let step = grad[i].clamp(-5.0, 5.0);
                self.params[i] -= self.lr * step;
            }
        }
    }

    /// Consolidate after a phase by accumulating empirical diagonal Fisher information
    /// over `task_examples` and updating the anchor parameters `theta*`.
    pub fn consolidate_task(&mut self, task_examples: &[(Vec<f32>, u32)]) {
        if !task_examples.is_empty() {
            let inv_n = 1.0 / task_examples.len() as f32;
            let mut task_fisher = vec![0.0f32; self.params.len()];
            for (feat, label) in task_examples {
                let grad = self.ce_gradient(feat, *label);
                for (dst, &g) in task_fisher.iter_mut().zip(grad.iter()) {
                    *dst += g * g;
                }
            }
            for (dst, &f) in self.fisher.iter_mut().zip(task_fisher.iter()) {
                *dst += f * inv_n;
            }
        }
        self.anchor.copy_from_slice(&self.params);
        self.has_anchor = true;
    }

    /// Output logits for `features`.
    pub fn logits(&self, features: &[f32]) -> Vec<f32> {
        self.forward(features).1
    }

    /// Predict class label for `features`.
    pub fn predict(&self, features: &[f32]) -> u32 {
        self.logits(features)
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    /// Classification accuracy on a probe set.
    pub fn accuracy(&self, probe: &[(Vec<f32>, u32)]) -> f32 {
        if probe.is_empty() {
            return 0.0;
        }
        let ok = probe.iter().filter(|(x, y)| self.predict(x) == *y).count();
        ok as f32 / probe.len() as f32
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ewc_param_count_and_determinism() {
        let mut a = ContinualEwcBaseline::new(8, 16, 4, 0.05, 10.0, 42);
        let mut b = ContinualEwcBaseline::new(8, 16, 4, 0.05, 10.0, 42);
        assert_eq!(a.n_params(), mlp_param_count(8, 16, 4));
        assert_eq!(a.n_params(), 8 * 16 + 16 + 16 * 4 + 4);

        let ex = vec![0.2, 0.8, 0.1, 0.0, 0.5, 0.3, 0.7, 0.4];
        a.observe(&ex, 1);
        b.observe(&ex, 1);
        a.consolidate_task(&[(ex.clone(), 1)]);
        b.consolidate_task(&[(ex.clone(), 1)]);
        assert_eq!(a.logits(&ex), b.logits(&ex));
        assert!(a.fisher.iter().any(|&f| f > 0.0));
    }

    #[test]
    fn ewc_learns_separable_classes() {
        let mut m = ContinualEwcBaseline::new(4, 16, 4, 0.15, 5.0, 7);
        for _ in 0..40 {
            for c in 0..4u32 {
                let mut x = vec![0.1; 4];
                x[c as usize] = 0.9;
                m.observe(&x, c);
            }
        }
        let probe: Vec<_> = (0..4u32)
            .map(|c| {
                let mut x = vec![0.1; 4];
                x[c as usize] = 0.9;
                (x, c)
            })
            .collect();
        assert!(m.accuracy(&probe) >= 0.99);
    }
}
