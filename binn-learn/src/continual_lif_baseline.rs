//! Shared parameter-matched surrogate-LIF backbone for continual learning baselines.
//!
//! **GC1 exempt** (`*_baseline.rs`). Never referenced from `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` learning code.
//!
//! Reuses `MatchedForward`, `DEFAULT_MATCHED_BETA`, `DEFAULT_TAU_M`, `THETA_REST`,
//! and `V_RESET` from [`crate::matched_local_baseline`] / `binn_engine` so every
//! continual backprop baseline (EWC, SI, MAS, ER, DER++) runs on an identical
//! parameter-matched recurrent or feedforward surrogate-LIF computational graph.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::matched_local_baseline::{MatchedForward, DEFAULT_MATCHED_BETA, MATCHED_INPUT_SCALE};

/// Configuration for the shared continual surrogate-LIF backbone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinualLifConfig {
    pub n_in: usize,
    pub n_hidden: usize,
    pub n_classes: usize,
    pub forward: MatchedForward,
    pub beta: f32,
    pub lr: f32,
    pub seed: u64,
}

impl ContinualLifConfig {
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, seed: u64) -> Self {
        Self {
            n_in,
            n_hidden,
            n_classes,
            forward: MatchedForward::Recurrent,
            beta: DEFAULT_MATCHED_BETA,
            lr: 0.03,
            seed,
        }
    }
}

/// Forward pass cache for surrogate BPTT.
#[derive(Clone, Debug)]
pub struct ContinualLifCache {
    pub t: usize,
    pub u: Vec<f32>,
    pub s: Vec<f32>,
    pub rates: Vec<f32>,
    pub logits: Vec<f32>,
    pub activity_sparsity: f32,
}

/// Parameter-matched recurrent/feedforward surrogate-LIF network for continual baselines.
///
/// Flat parameter layout `theta`:
/// - `win`: `n_hidden × n_in`
/// - `wrec`: `n_hidden × n_hidden` (only if `forward.is_recurrent()`)
/// - `wout`: `n_classes × n_hidden`
/// - `bout`: `n_classes`
#[derive(Clone, Debug)]
pub struct ContinualLifNet {
    pub n_in: usize,
    pub n_hidden: usize,
    pub n_classes: usize,
    pub forward: MatchedForward,
    pub beta: f32,
    pub alpha: f32,
    pub theta: Vec<f32>,
    off_wrec: usize,
    off_wout: usize,
    off_bout: usize,
}

impl ContinualLifNet {
    pub fn new(cfg: ContinualLifConfig) -> Self {
        assert!(cfg.n_in > 0 && cfg.n_hidden > 0 && cfg.n_classes >= 2);
        assert!(cfg.beta > 0.0);
        let n_win = cfg.n_hidden * cfg.n_in;
        let n_wrec = if cfg.forward.is_recurrent() {
            cfg.n_hidden * cfg.n_hidden
        } else {
            0
        };
        let n_wout = cfg.n_classes * cfg.n_hidden;
        let n_bout = cfg.n_classes;
        let total = n_win + n_wrec + n_wout + n_bout;

        let mut rng = Rng::new(cfg.seed ^ 0xC0A7_1F01);
        let mut theta = vec![0.0f32; total];
        let in_scale = MATCHED_INPUT_SCALE;
        for w in &mut theta[..n_win] {
            *w = (rng.next_f32() * 2.0 - 1.0) * in_scale;
        }
        let off_wrec = n_win;
        if n_wrec > 0 {
            let rec_scale = 0.25 / (cfg.n_hidden as f32).sqrt();
            for w in &mut theta[off_wrec..off_wrec + n_wrec] {
                *w = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
            }
        }
        let off_wout = off_wrec + n_wrec;
        let out_scale = 1.0 / (cfg.n_hidden as f32).sqrt();
        for w in &mut theta[off_wout..off_wout + n_wout] {
            *w = (rng.next_f32() * 2.0 - 1.0) * out_scale;
        }
        let off_bout = off_wout + n_wout;
        let alpha = (-1.0 / DEFAULT_TAU_M).exp();

        Self {
            n_in: cfg.n_in,
            n_hidden: cfg.n_hidden,
            n_classes: cfg.n_classes,
            forward: cfg.forward,
            beta: cfg.beta,
            alpha,
            theta,
            off_wrec,
            off_wout,
            off_bout,
        }
    }

    /// Choose a hidden width so `ContinualLifNet::n_params()` closely matches `target_params`.
    pub fn matched_hidden_for_params(
        n_in: usize,
        n_classes: usize,
        forward: MatchedForward,
        target_params: usize,
    ) -> usize {
        let mut best_h = 4usize;
        let mut best_diff = usize::MAX;
        for h in 4..=512 {
            let p = Self::param_count(n_in, h, n_classes, forward);
            let diff = p.abs_diff(target_params);
            if diff < best_diff {
                best_diff = diff;
                best_h = h;
            }
            if p > target_params && diff > best_diff {
                break;
            }
        }
        best_h
    }

    pub const fn param_count(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        forward: MatchedForward,
    ) -> usize {
        let n_win = n_hidden * n_in;
        let n_wrec = if forward.is_recurrent() {
            n_hidden * n_hidden
        } else {
            0
        };
        let n_wout = n_classes * n_hidden;
        n_win + n_wrec + n_wout + n_classes
    }

    #[inline]
    pub fn n_params(&self) -> usize {
        self.theta.len()
    }

    #[inline]
    pub fn param_memory_bytes(&self) -> usize {
        self.theta.len() * std::mem::size_of::<f32>()
    }

    /// Run forward pass over `[t × n_in]` frames, returning membrane/spike cache and activity sparsity.
    pub fn forward(&self, frames: &[f32], t: usize) -> ContinualLifCache {
        assert_eq!(frames.len(), t * self.n_in);
        let h = self.n_hidden;
        let mut u = vec![0.0f32; t * h];
        let mut s = vec![0.0f32; t * h];
        let mut rates = vec![0.0f32; h];

        let mut u_prev = vec![0.0f32; h];
        let mut s_prev = vec![0.0f32; h];
        let mut total_spikes = 0.0f32;
        let recurrent = self.forward.is_recurrent();

        for tt in 0..t {
            let x_row = &frames[tt * self.n_in..(tt + 1) * self.n_in];
            for j in 0..h {
                let win_row = &self.theta[j * self.n_in..(j + 1) * self.n_in];
                let mut drive = 0.0f32;
                for i in 0..self.n_in {
                    let xv = x_row[i];
                    if xv != 0.0 {
                        drive += win_row[i] * xv;
                    }
                }
                if recurrent && tt > 0 {
                    let rec_row = &self.theta[self.off_wrec + j * h..self.off_wrec + (j + 1) * h];
                    for k in 0..h {
                        if s_prev[k] != 0.0 {
                            drive += rec_row[k] * s_prev[k];
                        }
                    }
                }
                let mem_prev = if s_prev[j] > 0.5 { V_RESET } else { u_prev[j] };
                let u_t = self.alpha * mem_prev + drive;
                let sp = if u_t >= THETA_REST { 1.0 } else { 0.0 };
                u[tt * h + j] = u_t;
                s[tt * h + j] = sp;
                rates[j] += sp;
                total_spikes += sp;
            }
            for j in 0..h {
                u_prev[j] = u[tt * h + j];
                s_prev[j] = s[tt * h + j];
            }
        }

        let inv_t = 1.0 / t.max(1) as f32;
        for r in &mut rates {
            *r *= inv_t;
        }
        let mut logits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            let mut acc = self.theta[self.off_bout + c];
            let out_row = &self.theta[self.off_wout + c * h..self.off_wout + (c + 1) * h];
            for j in 0..h {
                acc += out_row[j] * rates[j];
            }
            logits[c] = acc;
        }
        let denom = (t * h).max(1) as f32;
        let activity_sparsity = (total_spikes / denom).clamp(0.0, 1.0);

        ContinualLifCache {
            t,
            u,
            s,
            rates,
            logits,
            activity_sparsity,
        }
    }

    /// Surrogate BPTT backward pass given `d_logits` (length `n_classes`).
    pub fn backward_from_dlogits(
        &self,
        frames: &[f32],
        cache: &ContinualLifCache,
        d_logits: &[f32],
    ) -> Vec<f32> {
        let t = cache.t;
        let h = self.n_hidden;
        let mut grad = vec![0.0f32; self.theta.len()];

        // Readout gradients and d_rates.
        let mut d_rates = vec![0.0f32; h];
        for c in 0..self.n_classes {
            let dl = d_logits[c];
            grad[self.off_bout + c] += dl;
            let out_off = self.off_wout + c * h;
            for j in 0..h {
                grad[out_off + j] += dl * cache.rates[j];
                d_rates[j] += dl * self.theta[out_off + j];
            }
        }

        let inv_t = 1.0 / t.max(1) as f32;
        let recurrent = self.forward.is_recurrent();
        let mut du_next = vec![0.0f32; h];

        for tt in (0..t).rev() {
            let x_row = &frames[tt * self.n_in..(tt + 1) * self.n_in];
            let mut du = vec![0.0f32; h];
            for j in 0..h {
                let mut ds = d_rates[j] * inv_t;
                if recurrent && tt + 1 < t {
                    for k in 0..h {
                        ds += du_next[k] * self.theta[self.off_wrec + k * h + j];
                    }
                }
                let u_t = cache.u[tt * h + j];
                let sg = surrogate_deriv(u_t, self.beta);
                let carry = if tt + 1 < t && cache.s[tt * h + j] < 0.5 {
                    self.alpha * du_next[j]
                } else {
                    0.0
                };
                du[j] = ds * sg + carry;
            }

            for j in 0..h {
                let duj = du[j];
                if duj == 0.0 {
                    continue;
                }
                let win_off = j * self.n_in;
                for i in 0..self.n_in {
                    let xv = x_row[i];
                    if xv != 0.0 {
                        grad[win_off + i] += duj * xv;
                    }
                }
                if recurrent && tt > 0 {
                    let rec_off = self.off_wrec + j * h;
                    let s_prev = &cache.s[(tt - 1) * h..tt * h];
                    for k in 0..h {
                        if s_prev[k] != 0.0 {
                            grad[rec_off + k] += duj * s_prev[k];
                        }
                    }
                }
            }
            du_next = du;
        }
        grad
    }

    /// Cross-entropy loss gradient `d_logits` for target `label`.
    pub fn ce_dlogits(logits: &[f32], label: u32) -> Vec<f32> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum: f32 = probs.iter().sum::<f32>().max(1e-12);
        for p in &mut probs {
            *p /= sum;
        }
        let y = label as usize;
        if y < probs.len() {
            probs[y] -= 1.0;
        }
        probs
    }

    /// Predict class label and return `(predicted_label, activity_sparsity)`.
    pub fn predict_with_sparsity(&self, frames: &[f32], t: usize) -> (u32, f32) {
        let cache = self.forward(frames, t);
        let pred = cache
            .logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        (pred, cache.activity_sparsity)
    }

    /// Evaluate accuracy and mean `activity_sparsity` on a probe set.
    pub fn evaluate_with_sparsity(&self, probe: &[(&[f32], usize, u32)]) -> (f32, f32) {
        if probe.is_empty() {
            return (0.0, 0.0);
        }
        let mut ok = 0usize;
        let mut sparsity_sum = 0.0f32;
        for &(frames, t, label) in probe {
            let (pred, sp) = self.predict_with_sparsity(frames, t);
            if pred == label {
                ok += 1;
            }
            sparsity_sum += sp;
        }
        (
            ok as f32 / probe.len() as f32,
            sparsity_sum / probe.len() as f32,
        )
    }

    /// Apply clipped gradient descent step to `self.theta`.
    pub fn apply_grad_step(&mut self, grad: &[f32], lr: f32) {
        let norm_sq: f32 = grad.iter().map(|&g| g * g).sum();
        let norm = norm_sq.sqrt();
        let scale = if norm > 5.0 { 5.0 / norm } else { 1.0 };
        for (w, &g) in self.theta.iter_mut().zip(grad.iter()) {
            *w -= lr * g * scale;
        }
    }
}

#[inline]
fn surrogate_deriv(u: f32, beta: f32) -> f32 {
    let denom = 1.0 + beta * (u - THETA_REST).abs();
    1.0 / (denom * denom)
}
