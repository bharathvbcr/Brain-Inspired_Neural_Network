//! Dynamically-sized matched-architecture BPTT and local baselines.
//!
//! **GC1 exempt** (this is a `*_baseline.rs` file). Do not call from production
//! learning paths. Production code must use the online three-factor rule in
//! `three_factor`.
//!
//! Unlike `bptt_baseline.rs` (`REFERENCE_SEQUENCE_LEN = 8`) and
//! `matched_local_baseline.rs` (`N_IN = 2`), this module supports arbitrary
//! `n_in` and `sequence_len` for the preregistered 16-rung transfer-gap
//! decomposition without altering any archived G2 constants or numbers.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::matched_local_baseline::{DEFAULT_MATCHED_BETA, MATCHED_INPUT_SCALE};

/// Stable label for the dynamically-sized matched BPTT reference.
pub const DYNAMIC_MATCHED_GRADIENT_LABEL: &str = "DYNAMIC_MATCHED_GRADIENT_BPTT";
/// Stable label for the dynamically-sized matched local reference.
pub const DYNAMIC_MATCHED_LOCAL_LABEL: &str = "DYNAMIC_MATCHED_LOCAL_THREE_FACTOR";

/// Default shared learning-rate tuning grid used by both arms.
pub const DEFAULT_TUNING_LR_GRID: &[f32] = &[0.005, 0.01, 0.02, 0.05];

/// One variable-length, variable-width temporal example.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicTemporalExample {
    /// Frames of shape `[sequence_len][n_in]`.
    pub frames: Vec<Vec<f32>>,
    /// Binary target label (`0.0` or `1.0`).
    pub label: f32,
}

/// Evaluation report for a dynamically-sized matched baseline arm.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicBaselineReport {
    /// Stable arm label.
    pub label: &'static str,
    /// Held-out accuracy in `[0, 1]`.
    pub accuracy: f32,
    /// Held-out mean binary cross-entropy loss.
    pub loss: f32,
    /// Exact trainable parameter count (`nnz`).
    pub n_params: usize,
    /// Selected learning rate (from grid or direct call).
    pub best_lr: f32,
}

/// Multi-seed summary statistics (mean, sample std dev, 95% normal LCB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiSeedSummary {
    pub mean: f32,
    pub std_dev: f32,
    pub lcb_95: f32,
    pub n_seeds: usize,
}

/// Compute multi-seed mean, sample standard deviation, and 95% LCB.
pub fn summarize_seeds(values: &[f32]) -> MultiSeedSummary {
    let n = values.len();
    if n == 0 {
        return MultiSeedSummary {
            mean: 0.0,
            std_dev: 0.0,
            lcb_95: 0.0,
            n_seeds: 0,
        };
    }
    let mean = values.iter().copied().sum::<f32>() / n as f32;
    let var = if n > 1 {
        values
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (n - 1) as f32
    } else {
        0.0
    };
    let std_dev = var.sqrt();
    let lcb_95 = if n > 1 {
        mean - 1.96 * std_dev / (n as f32).sqrt()
    } else {
        mean
    };
    MultiSeedSummary {
        mean,
        std_dev,
        lcb_95,
        n_seeds: n,
    }
}

/// Choose hidden width `H >= 1` whose dense-LIF parameter count is closest to
/// (and does not exceed when possible) `target_nnz`.
pub fn hidden_for_target_nnz(n_in: usize, target_nnz: usize, recurrent: bool) -> usize {
    let n_in = n_in.max(1);
    if target_nnz <= n_in + 2 {
        return 1;
    }
    if !recurrent {
        // params = H * (n_in + 1) + 1
        ((target_nnz.saturating_sub(1)) / (n_in + 1)).max(1)
    } else {
        // params = H^2 + H * (n_in + 1) + 1 <= target_nnz
        let b = (n_in + 1) as f64;
        let c = (target_nnz.saturating_sub(1)) as f64;
        let h = ((-b + (b * b + 4.0 * c).sqrt()) * 0.5).floor() as usize;
        h.max(1)
    }
}

/// Shared dynamically-sized dense-LIF forward weights.
#[derive(Clone, Debug)]
pub struct DynamicMatchedArch {
    pub n_in: usize,
    pub hidden: usize,
    pub recurrent: bool,
    pub beta: f32,
    pub alpha: f32,
    pub win: Vec<f32>,
    pub wrec: Vec<f32>,
    pub wout: Vec<f32>,
    pub by: f32,
}

/// Forward pass cache for arbitrary `T` and `n_in`.
pub struct DynamicForwardCache {
    pub seq_len: usize,
    pub x: Vec<Vec<f32>>,
    pub u: Vec<Vec<f32>>,
    pub s: Vec<Vec<f32>>,
    pub rates: Vec<f32>,
    pub logit: f32,
}

impl DynamicMatchedArch {
    /// Construct a fresh dynamically-sized dense-LIF architecture.
    pub fn new(n_in: usize, hidden: usize, beta: f32, recurrent: bool, seed: u64) -> Self {
        assert!(n_in >= 1, "DynamicMatchedArch requires n_in >= 1");
        assert!(hidden >= 1, "DynamicMatchedArch requires hidden >= 1");
        let beta = if beta > 0.0 {
            beta
        } else {
            DEFAULT_MATCHED_BETA
        };
        let mut rng = Rng::new(seed ^ 0x5171_0000_00F1);
        let in_scale = MATCHED_INPUT_SCALE / (n_in as f32 / 2.0).max(1.0).sqrt();
        let rec_scale = 0.3f32 / (hidden as f32).sqrt();
        let out_scale = 0.2f32;
        let win: Vec<f32> = (0..hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let mut wrec: Vec<f32> = (0..hidden * hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * rec_scale)
            .collect();
        if !recurrent {
            wrec.fill(0.0);
        }
        let wout: Vec<f32> = (0..hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        Self {
            n_in,
            hidden,
            recurrent,
            beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            win,
            wrec,
            wout,
            by: 0.0,
        }
    }

    /// Exact number of active trainable parameters.
    #[inline]
    pub fn param_count(&self) -> usize {
        let rec = if self.recurrent {
            self.hidden * self.hidden
        } else {
            0
        };
        self.hidden * self.n_in + rec + self.hidden + 1
    }

    /// Dense-LIF forward pass over a sequence of frames.
    pub fn forward(&self, frames: &[Vec<f32>]) -> DynamicForwardCache {
        let seq_len = frames.len();
        let h = self.hidden;
        let n_in = self.n_in;
        let theta = THETA_REST;
        let mut u = vec![vec![0.0f32; seq_len]; h];
        let mut s = vec![vec![0.0f32; seq_len]; h];

        for t in 0..seq_len {
            let xt = &frames[t];
            for i in 0..h {
                let mut cur = 0.0f32;
                let row_in = i * n_in;
                for c in 0..n_in.min(xt.len()) {
                    cur += self.win[row_in + c] * xt[c];
                }
                if self.recurrent && t > 0 {
                    let row_rec = i * h;
                    for k in 0..h {
                        cur += self.wrec[row_rec + k] * s[k][t - 1];
                    }
                }
                let u_prev = if t > 0 { u[i][t - 1] } else { V_RESET };
                let s_prev = if t > 0 { s[i][t - 1] } else { 0.0 };
                let ui = self.alpha * u_prev + cur - theta * s_prev;
                u[i][t] = ui;
                s[i][t] = if ui >= theta { 1.0 } else { 0.0 };
            }
        }

        let mut rates = vec![0.0f32; h];
        let mut logit = self.by;
        for i in 0..h {
            let r: f32 = s[i].iter().copied().sum();
            rates[i] = r;
            logit += self.wout[i] * r;
        }
        DynamicForwardCache {
            seq_len,
            x: frames.to_vec(),
            u,
            s,
            rates,
            logit,
        }
    }

    /// Evaluate accuracy and mean BCE loss on a split.
    pub fn evaluate(&self, split: &[DynamicTemporalExample]) -> (f32, f32) {
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        for ex in split {
            let cache = self.forward(&ex.frames);
            let p = sigmoid(cache.logit);
            loss_sum += bce(p, ex.label);
            let pred = if p >= 0.5 { 1.0 } else { 0.0 };
            if (pred - ex.label).abs() < 0.5 {
                correct += 1;
            }
        }
        let n = split.len().max(1) as f32;
        (correct as f32 / n, loss_sum / n)
    }
}

/// Dynamically-sized SuperSpike BPTT baseline (`*_baseline.rs`, GC1-exempt).
#[derive(Clone, Debug)]
pub struct DynamicMatchedGradient {
    pub arch: DynamicMatchedArch,
    pub lr: f32,
}

impl DynamicMatchedGradient {
    /// Create a fresh dynamic BPTT baseline.
    pub fn new(n_in: usize, hidden: usize, lr: f32, beta: f32, recurrent: bool, seed: u64) -> Self {
        Self {
            arch: DynamicMatchedArch::new(n_in, hidden, beta, recurrent, seed),
            lr,
        }
    }

    /// Exact trainable parameter count.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.arch.param_count()
    }

    /// Train for `epochs` on `train` and evaluate on `test`.
    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[DynamicTemporalExample],
        test: &[DynamicTemporalExample],
    ) -> DynamicBaselineReport {
        assert!(!train.is_empty(), "DynamicMatchedGradient needs train data");
        assert!(!test.is_empty(), "DynamicMatchedGradient needs test data");
        for _ in 0..epochs {
            for ex in train {
                let cache = self.arch.forward(&ex.frames);
                let dlogit = sigmoid(cache.logit) - ex.label;
                self.backward_step(&cache, dlogit);
            }
        }
        let (accuracy, loss) = self.arch.evaluate(test);
        DynamicBaselineReport {
            label: DYNAMIC_MATCHED_GRADIENT_LABEL,
            accuracy,
            loss,
            n_params: self.arch.param_count(),
            best_lr: self.lr,
        }
    }

    /// Tune learning rate over `lr_grid` using a deterministic 80/20 split of
    /// `train` (never peeking at `test`), then retrain on full `train` with the
    /// best LR and evaluate on `test`.
    #[allow(clippy::too_many_arguments)]
    pub fn tune_and_evaluate(
        n_in: usize,
        hidden: usize,
        beta: f32,
        recurrent: bool,
        epochs: usize,
        lr_grid: &[f32],
        seed: u64,
        train: &[DynamicTemporalExample],
        test: &[DynamicTemporalExample],
    ) -> DynamicBaselineReport {
        let grid = if lr_grid.is_empty() {
            DEFAULT_TUNING_LR_GRID
        } else {
            lr_grid
        };
        let split_at = ((train.len() * 4) / 5)
            .max(1)
            .min(train.len().saturating_sub(1).max(1));
        let (sub_train, sub_val) = if train.len() >= 4 {
            (&train[..split_at], &train[split_at..])
        } else {
            (train, train)
        };
        let mut best_lr = grid[0];
        let mut best_val_acc = -1.0f32;
        let mut best_val_loss = f32::INFINITY;
        for &lr in grid {
            let mut probe = Self::new(n_in, hidden, lr, beta, recurrent, seed);
            let rep = probe.train_and_evaluate(epochs, sub_train, sub_val);
            if rep.accuracy > best_val_acc
                || ((rep.accuracy - best_val_acc).abs() < 1e-6 && rep.loss < best_val_loss)
            {
                best_val_acc = rep.accuracy;
                best_val_loss = rep.loss;
                best_lr = lr;
            }
        }
        let mut final_model = Self::new(n_in, hidden, best_lr, beta, recurrent, seed);
        final_model.train_and_evaluate(epochs, train, test)
    }

    fn backward_step(&mut self, cache: &DynamicForwardCache, dlogit: f32) {
        let h = self.arch.hidden;
        let n_in = self.arch.n_in;
        let seq_len = cache.seq_len;
        let theta = THETA_REST;
        let alpha = self.arch.alpha;
        let beta = self.arch.beta;

        let mut dwin = vec![0.0f32; h * n_in];
        let mut dwrec = if self.arch.recurrent {
            vec![0.0f32; h * h]
        } else {
            Vec::new()
        };
        let mut dwout = vec![0.0f32; h];
        let dby = dlogit;

        let mut g_r = vec![0.0f32; h];
        for i in 0..h {
            dwout[i] = dlogit * cache.rates[i];
            g_r[i] = dlogit * self.arch.wout[i];
        }

        let mut du_next = vec![0.0f32; h];
        for t in (0..seq_len).rev() {
            let mut du = vec![0.0f32; h];
            for i in 0..h {
                let mut ds = g_r[i] - theta * du_next[i];
                if self.arch.recurrent {
                    for m in 0..h {
                        ds += du_next[m] * self.arch.wrec[m * h + i];
                    }
                }
                let surr = surrogate(cache.u[i][t] - theta, beta);
                du[i] = ds * surr + alpha * du_next[i];
            }
            let xt = &cache.x[t];
            for i in 0..h {
                let row_in = i * n_in;
                for c in 0..n_in.min(xt.len()) {
                    dwin[row_in + c] += du[i] * xt[c];
                }
                if self.arch.recurrent && t > 0 {
                    let row_rec = i * h;
                    for k in 0..h {
                        dwrec[row_rec + k] += du[i] * cache.s[k][t - 1];
                    }
                }
            }
            du_next = du;
        }

        let grad_clip = 5.0f32;
        for (w, dw) in self.arch.win.iter_mut().zip(dwin.iter()) {
            *w -= self.lr * dw.clamp(-grad_clip, grad_clip);
        }
        if self.arch.recurrent {
            for (w, dw) in self.arch.wrec.iter_mut().zip(dwrec.iter()) {
                *w -= self.lr * dw.clamp(-grad_clip, grad_clip);
            }
        }
        for (w, dw) in self.arch.wout.iter_mut().zip(dwout.iter()) {
            *w -= self.lr * dw.clamp(-grad_clip, grad_clip);
        }
        self.arch.by -= self.lr * dby.clamp(-grad_clip, grad_clip);
    }
}

/// Dynamically-sized matched local three-factor baseline (`*_baseline.rs`).
#[derive(Clone, Debug)]
pub struct DynamicMatchedLocal {
    pub arch: DynamicMatchedArch,
    pub eta: f32,
    pub lambda: f32,
    rng: Rng,
}

impl DynamicMatchedLocal {
    /// Create a fresh dynamic local baseline.
    pub fn new(
        n_in: usize,
        hidden: usize,
        eta: f32,
        lambda: f32,
        beta: f32,
        recurrent: bool,
        seed: u64,
    ) -> Self {
        Self {
            arch: DynamicMatchedArch::new(n_in, hidden, beta, recurrent, seed),
            eta,
            lambda,
            rng: Rng::new(seed ^ 0x3FAC_7012_0000_00F1),
        }
    }

    /// Exact trainable parameter count.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.arch.param_count()
    }

    /// Train for `epochs` on `train` and evaluate on `test`.
    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[DynamicTemporalExample],
        test: &[DynamicTemporalExample],
    ) -> DynamicBaselineReport {
        assert!(!train.is_empty(), "DynamicMatchedLocal needs train data");
        assert!(!test.is_empty(), "DynamicMatchedLocal needs test data");
        for _ in 0..epochs {
            for ex in train {
                self.local_step(&ex.frames, ex.label);
            }
        }
        let (accuracy, loss) = self.arch.evaluate(test);
        DynamicBaselineReport {
            label: DYNAMIC_MATCHED_LOCAL_LABEL,
            accuracy,
            loss,
            n_params: self.arch.param_count(),
            best_lr: self.eta,
        }
    }

    /// Tune `eta` over the same `lr_grid` as [`DynamicMatchedGradient`] on a
    /// deterministic 80/20 split of `train`, then retrain on full `train`.
    #[allow(clippy::too_many_arguments)]
    pub fn tune_and_evaluate(
        n_in: usize,
        hidden: usize,
        lambda: f32,
        beta: f32,
        recurrent: bool,
        epochs: usize,
        lr_grid: &[f32],
        seed: u64,
        train: &[DynamicTemporalExample],
        test: &[DynamicTemporalExample],
    ) -> DynamicBaselineReport {
        let grid = if lr_grid.is_empty() {
            DEFAULT_TUNING_LR_GRID
        } else {
            lr_grid
        };
        let split_at = ((train.len() * 4) / 5)
            .max(1)
            .min(train.len().saturating_sub(1).max(1));
        let (sub_train, sub_val) = if train.len() >= 4 {
            (&train[..split_at], &train[split_at..])
        } else {
            (train, train)
        };
        let mut best_eta = grid[0];
        let mut best_val_acc = -1.0f32;
        let mut best_val_loss = f32::INFINITY;
        for &eta in grid {
            let mut probe = Self::new(n_in, hidden, eta, lambda, beta, recurrent, seed);
            let rep = probe.train_and_evaluate(epochs, sub_train, sub_val);
            if rep.accuracy > best_val_acc
                || ((rep.accuracy - best_val_acc).abs() < 1e-6 && rep.loss < best_val_loss)
            {
                best_val_acc = rep.accuracy;
                best_val_loss = rep.loss;
                best_eta = eta;
            }
        }
        let mut final_model = Self::new(n_in, hidden, best_eta, lambda, beta, recurrent, seed);
        final_model.train_and_evaluate(epochs, train, test)
    }

    fn local_step(&mut self, frames: &[Vec<f32>], y: f32) {
        let cache = self.arch.forward(frames);
        let h = self.arch.hidden;
        let n_in = self.arch.n_in;
        let seq_len = cache.seq_len;
        let alpha = self.arch.alpha;
        let beta = self.arch.beta;
        let theta = THETA_REST;

        let p = sigmoid(cache.logit);
        let action = if self.rng.next_f32() < p { 1.0f32 } else { 0.0 };
        let m = if (action - y).abs() < 0.5 {
            1.0f32
        } else {
            -1.0
        };

        // Readout update: local (action - p) * rate * M.
        let r_err = m * (action - p);
        for i in 0..h {
            self.arch.wout[i] +=
                self.eta * r_err * cache.rates[i] - self.lambda * self.arch.wout[i];
        }
        self.arch.by += self.eta * r_err;

        // Hidden eligibility traces (O(1) per synapse in sequence length).
        let mut trace_x = vec![0.0f32; n_in];
        let mut trace_s = vec![0.0f32; h];
        let mut elig_in = vec![0.0f32; h * n_in];
        let mut elig_rec = if self.arch.recurrent {
            vec![0.0f32; h * h]
        } else {
            Vec::new()
        };

        for t in 0..seq_len {
            let xt = &cache.x[t];
            for c in 0..n_in {
                let v = xt.get(c).copied().unwrap_or(0.0);
                trace_x[c] = alpha * trace_x[c] + v;
            }
            for i in 0..h {
                let psi = surrogate(cache.u[i][t] - theta, beta);
                let row_in = i * n_in;
                for c in 0..n_in {
                    elig_in[row_in + c] += psi * trace_x[c];
                }
                if self.arch.recurrent && t > 0 {
                    let row_rec = i * h;
                    for k in 0..h {
                        elig_rec[row_rec + k] += psi * trace_s[k];
                    }
                }
            }
            for i in 0..h {
                trace_s[i] = alpha * trace_s[i] + cache.s[i][t];
            }
        }

        let scale = self.eta * m / (seq_len.max(1) as f32);
        for (w, e) in self.arch.win.iter_mut().zip(elig_in.iter()) {
            *w += scale * *e - self.lambda * *w;
        }
        if self.arch.recurrent {
            for (w, e) in self.arch.wrec.iter_mut().zip(elig_rec.iter()) {
                *w += scale * *e - self.lambda * *w;
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn bce(p: f32, y: f32) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

#[inline]
fn surrogate(du: f32, beta: f32) -> f32 {
    let denom = 1.0 + beta * du.abs();
    1.0 / (denom * denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_delayed(
        seed: u64,
        n_in: usize,
        seq_len: usize,
        n: usize,
    ) -> Vec<DynamicTemporalExample> {
        let mut rng = Rng::new(seed);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let positive = (i & 1) == 0;
            let (t0, t1) = if positive {
                let a = rng.gen_index(seq_len - 2);
                (a, a + 1)
            } else {
                (0, seq_len - 1)
            };
            let mut frames = vec![vec![0.0f32; n_in]; seq_len];
            frames[t0][0] = 0.95;
            frames[t1][1] = 0.95;
            for ch in 2..n_in {
                let dt = rng.gen_index(seq_len);
                frames[dt][ch] = 0.95;
            }
            out.push(DynamicTemporalExample {
                frames,
                label: if positive { 1.0 } else { 0.0 },
            });
        }
        out
    }

    #[test]
    fn dynamic_matched_baselines_are_deterministic_and_match_param_budget() {
        let train = make_synthetic_delayed(11, 8, 16, 40);
        let test = make_synthetic_delayed(12, 8, 16, 20);
        let hidden = hidden_for_target_nnz(8, 250, false);
        let mut g1 = DynamicMatchedGradient::new(8, hidden, 0.02, DEFAULT_MATCHED_BETA, false, 7);
        let mut g2 = DynamicMatchedGradient::new(8, hidden, 0.02, DEFAULT_MATCHED_BETA, false, 7);
        let r1 = g1.train_and_evaluate(6, &train, &test);
        let r2 = g2.train_and_evaluate(6, &train, &test);
        assert_eq!(r1, r2);
        assert!(r1.n_params <= 250);

        let mut l1 =
            DynamicMatchedLocal::new(8, hidden, 0.01, 0.001, DEFAULT_MATCHED_BETA, false, 7);
        let mut l2 =
            DynamicMatchedLocal::new(8, hidden, 0.01, 0.001, DEFAULT_MATCHED_BETA, false, 7);
        assert_eq!(
            l1.train_and_evaluate(6, &train, &test),
            l2.train_and_evaluate(6, &train, &test)
        );
    }

    #[test]
    fn summarize_seeds_computes_mean_std_and_lcb() {
        let s = summarize_seeds(&[0.80, 0.82, 0.78, 0.80]);
        assert_eq!(s.n_seeds, 4);
        assert!((s.mean - 0.80).abs() < 1e-6);
        assert!(s.std_dev > 0.0);
        assert!(s.lcb_95 < s.mean);
    }
}
