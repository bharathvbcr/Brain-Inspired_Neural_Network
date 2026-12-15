//! Parameter-matched hidden-layer Synaptic Intelligence (SI) baseline.
//!
//! **GC1 exempt** (`*_baseline.rs`). Must never be imported into `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` paths.
//!
//! Pure-Rust 1-hidden-layer ReLU MLP (`n_in -> n_hidden -> n_classes`) with
//! online path-integral synaptic importance tracking (Zenke et al., 2017).
//! Uses `binn_core::Rng` (ChaCha12) for deterministic initialization.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

use crate::continual_capacity::mlp_param_count;

/// Stable label for continual-suite reporting.
pub const CONTINUAL_SI_BASELINE_LABEL: &str = "CONTINUAL_SI_HIDDEN_MLP_BASELINE";

/// 1-hidden-layer ReLU MLP with online Synaptic Intelligence consolidation.
#[derive(Clone, Debug)]
pub struct ContinualSiBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    /// Surrogate quadratic penalty weight `c`.
    c_si: f32,
    /// Damping constant `xi` preventing division by zero in importance updates.
    xi: f32,
    /// Flat parameter vector: `[W1 (h*in), b1 (h), W2 (c*h), b2 (c)]`.
    params: Vec<f32>,
    /// Parameter snapshot at the start of the current task (`theta_prev`).
    anchor: Vec<f32>,
    /// Online path integral `w_i = sum_t (-g_i * delta_theta_i)` during the current task.
    path_integral: Vec<f32>,
    /// Consolidated synaptic importance `Omega_i` accumulated across past tasks.
    omega: Vec<f32>,
    /// Whether at least one task has been consolidated.
    has_anchor: bool,
}

impl ContinualSiBaseline {
    /// Construct a new SI baseline with deterministic He-scaled initialization.
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        lr: f32,
        c_si: f32,
        xi: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        assert!(lr > 0.0 && lr.is_finite());
        assert!(c_si >= 0.0 && c_si.is_finite());
        assert!(xi > 0.0 && xi.is_finite());

        let n_params = mlp_param_count(n_in, n_hidden, n_classes);
        let mut params = vec![0.0f32; n_params];
        let mut rng = Rng::new(seed ^ 0x5100_BA5E_0001);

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

        let anchor = params.clone();
        Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            c_si,
            xi,
            params,
            anchor,
            path_integral: vec![0.0; n_params],
            omega: vec![0.0; n_params],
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

    /// Configured SI penalty weight `c_si`.
    #[inline]
    pub fn c_si(&self) -> f32 {
        self.c_si
    }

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

    /// Observe one training example, apply SGD + SI penalty, and accumulate path integral.
    pub fn observe(&mut self, features: &[f32], label: u32) {
        let grad = self.ce_gradient(features, label);
        for i in 0..self.params.len() {
            let reg = if self.has_anchor && self.c_si > 0.0 {
                2.0 * self.c_si * self.omega[i] * (self.params[i] - self.anchor[i])
            } else {
                0.0
            };
            let total_grad = (grad[i] + reg).clamp(-5.0, 5.0);
            let delta = -self.lr * total_grad;
            self.params[i] += delta;
            // Zenke et al. (2017): w_i += -g_task_i * delta_theta_i
            self.path_integral[i] += -grad[i] * delta;
        }
    }

    /// Consolidate path-integral importance `Omega_i` at the end of a phase.
    pub fn consolidate_task(&mut self) {
        for i in 0..self.params.len() {
            let delta_task = self.params[i] - self.anchor[i];
            let denom = delta_task * delta_task + self.xi;
            let contrib = self.path_integral[i].max(0.0) / denom;
            self.omega[i] += contrib;
            self.path_integral[i] = 0.0;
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
    fn si_param_count_and_determinism() {
        let mut a = ContinualSiBaseline::new(8, 16, 4, 0.05, 1.0, 0.1, 42);
        let mut b = ContinualSiBaseline::new(8, 16, 4, 0.05, 1.0, 0.1, 42);
        assert_eq!(a.n_params(), mlp_param_count(8, 16, 4));

        let ex = vec![0.2, 0.8, 0.1, 0.0, 0.5, 0.3, 0.7, 0.4];
        a.observe(&ex, 2);
        b.observe(&ex, 2);
        a.consolidate_task();
        b.consolidate_task();
        assert_eq!(a.logits(&ex), b.logits(&ex));
        assert!(a.omega.iter().any(|&w| w > 0.0));
    }

    #[test]
    fn si_learns_separable_classes() {
        let mut m = ContinualSiBaseline::new(4, 16, 4, 0.15, 0.5, 0.1, 9);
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
