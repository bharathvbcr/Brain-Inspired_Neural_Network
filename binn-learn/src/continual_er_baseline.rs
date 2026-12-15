//! Parameter-matched hidden-layer Experience Replay (ER) and Dark Experience
//! Replay++ (DER++) baselines with deterministic Algorithm R reservoir sampling.
//!
//! **GC1 exempt** (`*_baseline.rs`). Must never be imported into `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` paths.
//!
//! Pure-Rust 1-hidden-layer ReLU MLP (`n_in -> n_hidden -> n_classes`) storing
//! input-label-logit tuples `(x, y, z)` under a disclosed fixed memory budget
//! (Buzzega et al., 2020). Uses `binn_core::Rng` (ChaCha12) for initialization,
//! Algorithm R reservoir insertion, and replay sampling.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

use crate::continual_capacity::mlp_param_count;

/// Stable label for reservoir ER reporting.
pub const CONTINUAL_ER_BASELINE_LABEL: &str = "CONTINUAL_ER_RESERVOIR_MLP_BASELINE";

/// Stable label for DER++ reporting.
pub const CONTINUAL_DERPP_BASELINE_LABEL: &str = "CONTINUAL_DERPP_RESERVOIR_MLP_BASELINE";

/// One reservoir-stored replay entry (input features, ground-truth label,
/// and network logits at insertion time for DER++ dark knowledge distillation).
#[derive(Clone, Debug, PartialEq)]
pub struct DarkReplayEntry {
    pub features: Vec<f32>,
    pub label: u32,
    pub logits: Vec<f32>,
}

/// 1-hidden-layer ReLU MLP supporting reservoir ER (`alpha = 0`) and DER++ (`alpha > 0`).
#[derive(Clone, Debug)]
pub struct ContinualErBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    /// Weight on DER++ logit MSE distillation (`0.0` for plain ER).
    alpha: f32,
    /// Weight on replayed label cross-entropy (`1.0` for ER, `> 0` for DER++).
    beta: f32,
    /// Number of reservoir rehearsal samples drawn per observed example.
    rehearsal_draws: usize,
    /// Flat parameter vector: `[W1 (h*in), b1 (h), W2 (c*h), b2 (c)]`.
    params: Vec<f32>,
    /// Fixed-capacity Algorithm R reservoir buffer (disclosed; baseline-only).
    buffer: Vec<DarkReplayEntry>,
    replay_capacity: usize,
    seen: usize,
    rng: Rng,
}

impl ContinualErBaseline {
    /// Construct a reservoir-sampled Experience Replay (ER) baseline (`alpha = 0, beta = 1`).
    pub fn new_er(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        lr: f32,
        replay_capacity: usize,
        seed: u64,
    ) -> Self {
        Self::new_with_weights(
            n_in,
            n_hidden,
            n_classes,
            lr,
            0.0,
            1.0,
            replay_capacity,
            4,
            seed ^ 0xE120_BA5E_0001,
        )
    }

    /// Construct a Dark Experience Replay++ (DER++) baseline storing input-logit pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn new_derpp(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        lr: f32,
        alpha: f32,
        beta: f32,
        replay_capacity: usize,
        seed: u64,
    ) -> Self {
        Self::new_with_weights(
            n_in,
            n_hidden,
            n_classes,
            lr,
            alpha,
            beta,
            replay_capacity,
            4,
            seed ^ 0xDE12_BA5E_0002,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_weights(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        lr: f32,
        alpha: f32,
        beta: f32,
        replay_capacity: usize,
        rehearsal_draws: usize,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        assert!(lr > 0.0 && lr.is_finite());
        assert!(alpha >= 0.0 && alpha.is_finite());
        assert!(beta >= 0.0 && beta.is_finite());

        let n_params = mlp_param_count(n_in, n_hidden, n_classes);
        let mut params = vec![0.0f32; n_params];
        let mut init_rng = Rng::new(seed ^ 0x1A17_0001);

        let w1_len = n_hidden * n_in;
        let b1_off = w1_len;
        let w2_off = b1_off + n_hidden;
        let w2_len = n_classes * n_hidden;

        let scale1 = (2.0 / n_in as f32).sqrt() * 0.5;
        for w in &mut params[..w1_len] {
            *w = (init_rng.next_f32() * 2.0 - 1.0) * scale1;
        }
        let scale2 = (1.0 / n_hidden as f32).sqrt() * 0.5;
        for w in &mut params[w2_off..w2_off + w2_len] {
            *w = (init_rng.next_f32() * 2.0 - 1.0) * scale2;
        }

        Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            alpha,
            beta,
            rehearsal_draws: rehearsal_draws.max(1),
            params,
            buffer: Vec::with_capacity(replay_capacity),
            replay_capacity,
            seen: 0,
            rng: Rng::new(seed ^ 0x5E5E_0002),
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

    /// Disclosed replay buffer capacity.
    #[inline]
    pub fn replay_capacity(&self) -> usize {
        self.replay_capacity
    }

    /// Current replay buffer occupancy.
    #[inline]
    pub fn replay_len(&self) -> usize {
        self.buffer.len()
    }

    /// Disclosed replay buffer policy.
    #[inline]
    pub fn replay_policy(&self) -> &'static str {
        "reservoir-algorithm-r"
    }

    /// Borrow stored replay entries (for auditing phase balance).
    #[inline]
    pub fn replay_entries(&self) -> &[DarkReplayEntry] {
        &self.buffer
    }

    /// True if configured in DER++ mode (`alpha > 0`).
    #[inline]
    pub fn is_derpp(&self) -> bool {
        self.alpha > 0.0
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

    /// Apply one gradient step given a precomputed output-logit derivative `d_logits`.
    fn apply_d_logits(&mut self, features: &[f32], h: &[f32], d_logits: &[f32], scale: f32) {
        let w1_len = self.n_hidden * self.n_in;
        let b1_off = w1_len;
        let w2_off = b1_off + self.n_hidden;
        let b2_off = w2_off + self.n_classes * self.n_hidden;

        // Compute hidden-layer error before updating W2.
        let mut dh = vec![0.0f32; self.n_hidden];
        for j in 0..self.n_hidden {
            if h[j] <= 0.0 {
                continue;
            }
            let mut acc = 0.0f32;
            for c in 0..self.n_classes {
                acc += self.params[w2_off + c * self.n_hidden + j] * d_logits[c];
            }
            dh[j] = acc;
        }

        let eff_lr = self.lr * scale;
        for c in 0..self.n_classes {
            let dl = d_logits[c].clamp(-5.0, 5.0);
            self.params[b2_off + c] -= eff_lr * dl;
            let row = w2_off + c * self.n_hidden;
            for j in 0..self.n_hidden {
                self.params[row + j] -= eff_lr * (dl * h[j]).clamp(-5.0, 5.0);
            }
        }

        for j in 0..self.n_hidden {
            if h[j] <= 0.0 {
                continue;
            }
            let dj = dh[j].clamp(-5.0, 5.0);
            self.params[b1_off + j] -= eff_lr * dj;
            let row = j * self.n_in;
            for i in 0..self.n_in {
                self.params[row + i] -= eff_lr * (dj * features[i]).clamp(-5.0, 5.0);
            }
        }
    }

    /// Observe one training example:
    /// 1. Forward pass + online cross-entropy SGD step.
    /// 2. Rehearse from the Algorithm R reservoir (ER cross-entropy and/or DER++ logit MSE).
    /// 3. Insert `(features, label, logits)` into the reservoir using Algorithm R.
    pub fn observe(&mut self, features: &[f32], label: u32) {
        let (h, logits) = self.forward(features);
        let probs = softmax(&logits);
        let y = label as usize;
        assert!(y < self.n_classes, "label {y} out of range");

        let mut d_logits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            d_logits[c] = probs[c] - if c == y { 1.0 } else { 0.0 };
        }
        self.apply_d_logits(features, &h, &d_logits, 1.0);

        // Rehearse from existing reservoir entries before inserting the new sample.
        if !self.buffer.is_empty() {
            let n_draws = self.rehearsal_draws.min(self.buffer.len());
            let draw_scale = 1.0 / n_draws as f32;
            for _ in 0..n_draws {
                let idx = self.rng.gen_index(self.buffer.len());
                let entry = self.buffer[idx].clone();
                let (rh, rlogits) = self.forward(&entry.features);
                let mut rd = vec![0.0f32; self.n_classes];

                if self.beta > 0.0 {
                    let rprobs = softmax(&rlogits);
                    let ry = entry.label as usize;
                    for c in 0..self.n_classes {
                        rd[c] += self.beta * (rprobs[c] - if c == ry { 1.0 } else { 0.0 });
                    }
                }
                if self.alpha > 0.0 {
                    let inv_c = 1.0 / self.n_classes as f32;
                    for c in 0..self.n_classes {
                        rd[c] += self.alpha * (rlogits[c] - entry.logits[c]) * inv_c;
                    }
                }
                self.apply_d_logits(&entry.features, &rh, &rd, draw_scale);
            }
        }

        // Algorithm R reservoir insertion storing input-label-logit tuple.
        if self.replay_capacity == 0 {
            return;
        }
        self.seen = self.seen.saturating_add(1);
        let entry = DarkReplayEntry {
            features: features.to_vec(),
            label,
            logits,
        };
        if self.buffer.len() < self.replay_capacity {
            self.buffer.push(entry);
        } else {
            let j = self.rng.gen_index(self.seen);
            if j < self.replay_capacity {
                self.buffer[j] = entry;
            }
        }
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
    fn er_and_derpp_param_count_and_determinism() {
        let mut a = ContinualErBaseline::new_derpp(8, 16, 4, 0.05, 0.5, 0.5, 32, 42);
        let mut b = ContinualErBaseline::new_derpp(8, 16, 4, 0.05, 0.5, 0.5, 32, 42);
        assert_eq!(a.n_params(), mlp_param_count(8, 16, 4));
        assert!(a.is_derpp());
        assert_eq!(a.replay_policy(), "reservoir-algorithm-r");

        for step in 0..50 {
            let mut x = vec![0.05; 8];
            let label = (step % 4) as u32;
            x[label as usize] = 0.9;
            a.observe(&x, label);
            b.observe(&x, label);
        }
        assert_eq!(a.replay_len(), 32);
        assert_eq!(a.replay_entries(), b.replay_entries());
        let q = vec![0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05];
        assert_eq!(a.logits(&q), b.logits(&q));
    }

    #[test]
    fn algorithm_r_reservoir_balances_five_sequential_phases() {
        let mut m = ContinualErBaseline::new_er(5, 16, 5, 0.1, 64, 19);
        assert!(!m.is_derpp());
        for phase in 0..5u32 {
            for _ in 0..80 {
                let mut x = vec![0.1; 5];
                x[phase as usize] = 0.9;
                m.observe(&x, phase);
            }
        }
        assert_eq!(m.replay_len(), 64);
        let mut counts = [0usize; 5];
        for e in m.replay_entries() {
            counts[e.label as usize] += 1;
        }
        for (phase, &c) in counts.iter().enumerate() {
            assert!(
                c > 0,
                "phase {phase} missing from reservoir (counts={counts:?})"
            );
        }
    }
}
