//! Labeled 4-class **surrogate-gradient LIF BPTT** baseline for `TemporalOrderSplit`.
//!
//! **GC1 exempt** (this is a `*_baseline.rs` file). Do not call from production
//! learning paths. Production code must use the online three-factor rule in
//! `three_factor`. This module exists solely as a matched parameter-count and
//! compute BPTT reference for the 16-rung transfer gap decomposition on
//! 32-channel, 32-step, 4-class temporal order.
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER** (GC1 / GC2). Hand-rolled
//! surrogate-gradient BPTT only; zero external ML frameworks.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST};

use crate::shared_bptt::DenseTemporalExample;

/// Stable label for 4-class temporal-order BPTT reporting.
pub const TEMPORAL_ORDER_BPTT_LABEL: &str = "TEMPORAL_ORDER_4CLASS_BPTT_BASELINE";

/// Default surrogate steepness `β` for `σ'(u) = 1 / (1 + β|u − θ|)²`.
pub const DEFAULT_TEMPORAL_BPTT_BETA: f32 = 5.0;

/// Fixed task dimensions matching `binn-data::temporal_order`.
pub const TEMPORAL_BPTT_N_IN: usize = 32;
pub const TEMPORAL_BPTT_T: usize = 32;
pub const TEMPORAL_BPTT_N_CLASSES: usize = 4;

/// Multi-seed summary statistics (mean, sample std, 95% lower confidence bound).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiSeedStats {
    pub n_seeds: usize,
    pub mean: f32,
    pub std: f32,
    pub lcb_95: f32,
}

impl MultiSeedStats {
    /// Compute mean, Bessel-corrected standard deviation, and 95% LCB (`z = 1.96`).
    pub fn from_samples(samples: &[f32]) -> Self {
        let n = samples.len();
        if n == 0 {
            return Self {
                n_seeds: 0,
                mean: 0.0,
                std: 0.0,
                lcb_95: 0.0,
            };
        }
        let mean = samples.iter().sum::<f32>() / n as f32;
        if n == 1 {
            return Self {
                n_seeds: 1,
                mean,
                std: 0.0,
                lcb_95: mean,
            };
        }
        let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / (n as f32 - 1.0);
        let std = var.sqrt();
        let lcb_95 = mean - 1.96 * (var / n as f32).sqrt();
        Self {
            n_seeds: n,
            mean,
            std,
            lcb_95,
        }
    }
}

/// Evaluation report for one seed of [`TemporalOrderBpttBaseline`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalOrderBpttReport {
    pub label: &'static str,
    pub accuracy: f32,
    pub loss: f32,
    pub parameter_count: usize,
    pub epochs: usize,
    pub lr: f32,
}

/// Result of tuning [`TemporalOrderBpttBaseline`] over a learning-rate grid.
#[derive(Clone, Debug, PartialEq)]
pub struct BpttGridResult {
    pub best_lr: f32,
    pub stats: MultiSeedStats,
    pub per_seed_accuracies: Vec<f32>,
    pub parameter_count: usize,
}

/// Hand-rolled 4-class surrogate-gradient LIF BPTT baseline with optional
/// deterministic sparse mask to match a target synaptic parameter count (`nnz`).
#[derive(Clone, Debug)]
pub struct TemporalOrderBpttBaseline {
    n_in: usize,
    timesteps: usize,
    n_classes: usize,
    hidden: usize,
    lr: f32,
    beta: f32,
    alpha: f32,
    /// `hidden × n_in`
    win: Vec<f32>,
    /// `hidden × hidden`
    wrec: Vec<f32>,
    /// `n_classes × hidden`
    wout: Vec<f32>,
    /// `n_classes`
    bout: Vec<f32>,
    /// Optional binary connectivity masks (`1.0` = active synapse, `0.0` = pruned)
    /// used to match the live CSR substrate's synaptic `nnz`.
    mask_in: Vec<f32>,
    mask_rec: Vec<f32>,
    mask_out: Vec<f32>,
    active_synapses: usize,
}

struct ForwardCache {
    x: Vec<f32>,      // timesteps × n_in
    u: Vec<f32>,      // timesteps × hidden
    s: Vec<f32>,      // timesteps × hidden
    rates: Vec<f32>,  // hidden
    logits: Vec<f32>, // n_classes
}

struct Grads {
    dwin: Vec<f32>,
    dwrec: Vec<f32>,
    dwout: Vec<f32>,
    dbout: Vec<f32>,
}

impl TemporalOrderBpttBaseline {
    /// Construct a fresh 4-class surrogate-LIF BPTT baseline.
    ///
    /// When `target_nnz` is `Some(nnz)`, a deterministic sparse connectivity mask
    /// is constructed so the active synaptic parameter count equals `nnz.min(full_synapses)`,
    /// matching the live CSR substrate's synaptic budget while preserving input→hidden
    /// and hidden→readout connectivity whenever the budget allows.
    pub fn new(hidden: usize, lr: f32, beta: f32, target_nnz: Option<usize>, seed: u64) -> Self {
        Self::with_dims(
            TEMPORAL_BPTT_N_IN,
            TEMPORAL_BPTT_T,
            TEMPORAL_BPTT_N_CLASSES,
            hidden,
            lr,
            beta,
            target_nnz,
            seed,
        )
    }

    /// Construct with explicit dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn with_dims(
        n_in: usize,
        timesteps: usize,
        n_classes: usize,
        hidden: usize,
        lr: f32,
        beta: f32,
        target_nnz: Option<usize>,
        seed: u64,
    ) -> Self {
        assert!(n_in >= 1 && timesteps >= 1 && n_classes >= 2 && hidden >= 1);
        assert!(lr > 0.0 && lr.is_finite());
        assert!(beta > 0.0 && beta.is_finite());

        let mut rng = Rng::new(seed ^ 0x4C1A_55B7_0000_0001);
        let in_scale = 0.45f32 / (n_in as f32).sqrt().max(1.0);
        let rec_scale = 0.35f32 / (hidden as f32).sqrt();
        let out_scale = 0.25f32 / (hidden as f32).sqrt();

        let n_win = hidden * n_in;
        let n_wrec = hidden * hidden;
        let n_wout = n_classes * hidden;
        let full_synapses = n_win + n_wrec + n_wout;

        let mut win: Vec<f32> = (0..n_win)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let mut wrec: Vec<f32> = (0..n_wrec)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * rec_scale)
            .collect();
        let mut wout: Vec<f32> = (0..n_wout)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        let bout = vec![0.0f32; n_classes];

        let mut mask_in = vec![1.0f32; n_win];
        let mut mask_rec = vec![1.0f32; n_wrec];
        let mut mask_out = vec![1.0f32; n_wout];

        let active_synapses = if let Some(target) = target_nnz {
            let cap = target.min(full_synapses);
            if cap < full_synapses {
                let mut mask_rng = Rng::new(seed ^ 0x5A5E_0000_4C1A);
                let io_synapses = n_win + n_wout;
                if cap >= io_synapses {
                    // Keep all input->hidden and hidden->readout edges; sample
                    // recurrent edges to match the exact target `nnz`.
                    mask_rec.fill(0.0);
                    let rec_keep = cap - io_synapses;
                    let mut indices: Vec<usize> = (0..n_wrec).collect();
                    fisher_yates(&mut indices, &mut mask_rng);
                    for &idx in indices.iter().take(rec_keep) {
                        mask_rec[idx] = 1.0;
                    }
                } else {
                    // Small budget: sample across all synaptic pools uniformly.
                    mask_in.fill(0.0);
                    mask_rec.fill(0.0);
                    mask_out.fill(0.0);
                    let mut indices: Vec<usize> = (0..full_synapses).collect();
                    fisher_yates(&mut indices, &mut mask_rng);
                    for &idx in indices.iter().take(cap) {
                        if idx < n_win {
                            mask_in[idx] = 1.0;
                        } else if idx < n_win + n_wrec {
                            mask_rec[idx - n_win] = 1.0;
                        } else {
                            mask_out[idx - n_win - n_wrec] = 1.0;
                        }
                    }
                }
                for (w, &m) in win.iter_mut().zip(&mask_in) {
                    *w *= m;
                }
                for (w, &m) in wrec.iter_mut().zip(&mask_rec) {
                    *w *= m;
                }
                for (w, &m) in wout.iter_mut().zip(&mask_out) {
                    *w *= m;
                }
            }
            cap
        } else {
            full_synapses
        };

        Self {
            n_in,
            timesteps,
            n_classes,
            hidden,
            lr,
            beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            win,
            wrec,
            wout,
            bout,
            mask_in,
            mask_rec,
            mask_out,
            active_synapses,
        }
    }

    /// Number of active (unmasked) synaptic weights.
    #[inline]
    pub fn parameter_count(&self) -> usize {
        self.active_synapses
    }

    /// Train for `epochs` on `train` and evaluate on `test`.
    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[DenseTemporalExample],
        test: &[DenseTemporalExample],
    ) -> TemporalOrderBpttReport {
        assert!(!train.is_empty(), "BPTT baseline needs training data");
        assert!(!test.is_empty(), "BPTT baseline needs test data");

        for _ in 0..epochs {
            for ex in train {
                debug_assert_eq!(ex.n_in, self.n_in);
                debug_assert_eq!(ex.timesteps, self.timesteps);
                let cache = self.forward(&ex.frames);
                let probs = softmax(&cache.logits);
                let mut dlogits = probs;
                dlogits[ex.label as usize] -= 1.0;
                let grads = self.backward(&cache, &dlogits);
                self.apply_grads(&grads);
            }
        }

        let (accuracy, loss) = self.evaluate(test);
        TemporalOrderBpttReport {
            label: TEMPORAL_ORDER_BPTT_LABEL,
            accuracy,
            loss,
            parameter_count: self.active_synapses,
            epochs,
            lr: self.lr,
        }
    }

    /// Evaluate accuracy and mean cross-entropy loss without updating weights.
    pub fn evaluate(&self, examples: &[DenseTemporalExample]) -> (f32, f32) {
        assert!(!examples.is_empty());
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        for ex in examples {
            let cache = self.forward(&ex.frames);
            let probs = softmax(&cache.logits);
            let y = ex.label as usize;
            loss_sum += -probs[y].max(1e-7).ln();
            let pred = argmax(&cache.logits);
            if pred == y {
                correct += 1;
            }
        }
        (
            correct as f32 / examples.len() as f32,
            loss_sum / examples.len() as f32,
        )
    }

    fn forward(&self, frames: &[f32]) -> ForwardCache {
        let h = self.hidden;
        let t_len = self.timesteps;
        let mut u = vec![0.0f32; t_len * h];
        let mut s = vec![0.0f32; t_len * h];
        let mut rates = vec![0.0f32; h];

        for t in 0..t_len {
            let x_row = &frames[t * self.n_in..(t + 1) * self.n_in];
            for i in 0..h {
                let mut current = 0.0f32;
                let win_row = &self.win[i * self.n_in..(i + 1) * self.n_in];
                for j in 0..self.n_in {
                    let xv = x_row[j];
                    if xv != 0.0 {
                        current += win_row[j] * xv;
                    }
                }
                let u_prev = if t > 0 { u[(t - 1) * h + i] } else { 0.0 };
                let s_prev_self = if t > 0 { s[(t - 1) * h + i] } else { 0.0 };
                if t > 0 {
                    let wrec_row = &self.wrec[i * h..(i + 1) * h];
                    let s_prev_row = &s[(t - 1) * h..t * h];
                    for k in 0..h {
                        let sk = s_prev_row[k];
                        if sk != 0.0 {
                            current += wrec_row[k] * sk;
                        }
                    }
                }
                let u_t = self.alpha * u_prev + current - THETA_REST * s_prev_self;
                let spike = if u_t >= THETA_REST { 1.0f32 } else { 0.0 };
                u[t * h + i] = u_t;
                s[t * h + i] = spike;
                rates[i] += spike;
            }
        }

        let inv_t = 1.0 / t_len as f32;
        for r in &mut rates {
            *r *= inv_t;
        }

        let mut logits = self.bout.clone();
        for c in 0..self.n_classes {
            let row = &self.wout[c * h..(c + 1) * h];
            let mut sum = logits[c];
            for i in 0..h {
                sum += row[i] * rates[i];
            }
            logits[c] = sum;
        }

        ForwardCache {
            x: frames.to_vec(),
            u,
            s,
            rates,
            logits,
        }
    }

    fn backward(&self, cache: &ForwardCache, dlogits: &[f32]) -> Grads {
        let h = self.hidden;
        let t_len = self.timesteps;
        let inv_t = 1.0 / t_len as f32;

        let mut dwin = vec![0.0f32; self.win.len()];
        let mut dwrec = vec![0.0f32; self.wrec.len()];
        let mut dwout = vec![0.0f32; self.wout.len()];
        let dbout = dlogits.to_vec();

        // Readout gradients and dL/d(rate_i).
        let mut drates = vec![0.0f32; h];
        for c in 0..self.n_classes {
            let dl = dlogits[c];
            let wout_row = &self.wout[c * h..(c + 1) * h];
            let dwout_row = &mut dwout[c * h..(c + 1) * h];
            for i in 0..h {
                dwout_row[i] += dl * cache.rates[i];
                drates[i] += dl * wout_row[i];
            }
        }

        let mut du_next = vec![0.0f32; h];
        let mut du = vec![0.0f32; h];

        for t in (0..t_len).rev() {
            let x_row = &cache.x[t * self.n_in..(t + 1) * self.n_in];
            for i in 0..h {
                // Direct spike gradient from rate readout + recurrent/reset paths from t+1.
                let mut ds_i = drates[i] * inv_t;
                if t + 1 < t_len {
                    ds_i -= THETA_REST * du_next[i];
                    for m in 0..h {
                        ds_i += self.wrec[m * h + i] * du_next[m];
                    }
                }
                let u_t = cache.u[t * h + i];
                let surr = superspike_derivative(u_t, self.beta);
                let du_i = ds_i * surr
                    + if t + 1 < t_len {
                        self.alpha * du_next[i]
                    } else {
                        0.0
                    };
                du[i] = du_i;

                if du_i != 0.0 {
                    let dwin_row = &mut dwin[i * self.n_in..(i + 1) * self.n_in];
                    for j in 0..self.n_in {
                        let xv = x_row[j];
                        if xv != 0.0 {
                            dwin_row[j] += du_i * xv;
                        }
                    }
                    if t > 0 {
                        let s_prev = &cache.s[(t - 1) * h..t * h];
                        let dwrec_row = &mut dwrec[i * h..(i + 1) * h];
                        for k in 0..h {
                            let sk = s_prev[k];
                            if sk != 0.0 {
                                dwrec_row[k] += du_i * sk;
                            }
                        }
                    }
                }
            }
            du_next.copy_from_slice(&du);
        }

        Grads {
            dwin,
            dwrec,
            dwout,
            dbout,
        }
    }

    fn apply_grads(&mut self, grads: &Grads) {
        // Clip global L2 norm to 5.0 to prevent exploding surrogate gradients.
        let norm_sq: f32 = grads
            .dwin
            .iter()
            .chain(&grads.dwrec)
            .chain(&grads.dwout)
            .chain(&grads.dbout)
            .map(|&g| g * g)
            .sum();
        let norm = norm_sq.sqrt();
        let clip = if norm > 5.0 { 5.0 / norm } else { 1.0 };
        let step = self.lr * clip;

        for ((w, &g), &m) in self.win.iter_mut().zip(&grads.dwin).zip(&self.mask_in) {
            if m != 0.0 {
                *w -= step * g;
            }
        }
        for ((w, &g), &m) in self.wrec.iter_mut().zip(&grads.dwrec).zip(&self.mask_rec) {
            if m != 0.0 {
                *w -= step * g;
            }
        }
        for ((w, &g), &m) in self.wout.iter_mut().zip(&grads.dwout).zip(&self.mask_out) {
            if m != 0.0 {
                *w -= step * g;
            }
        }
        for (b, &g) in self.bout.iter_mut().zip(&grads.dbout) {
            *b -= step * g;
        }
    }
}

/// Evaluate [`TemporalOrderBpttBaseline`] over a learning-rate grid on identical
/// per-seed frozen splits, selecting the best `lr` by multi-seed mean accuracy.
pub fn tune_bptt_grid(
    splits: &[(Vec<DenseTemporalExample>, Vec<DenseTemporalExample>, u64)],
    hidden: usize,
    epochs: usize,
    target_nnz: Option<usize>,
    lr_grid: &[f32],
) -> BpttGridResult {
    assert!(!splits.is_empty(), "need at least one seed split");
    assert!(!lr_grid.is_empty(), "need at least one lr grid value");

    let mut best: Option<BpttGridResult> = None;
    for &lr in lr_grid {
        let mut accs = Vec::with_capacity(splits.len());
        let mut param_count = 0usize;
        for (train, test, seed) in splits {
            let mut model = TemporalOrderBpttBaseline::new(
                hidden,
                lr,
                DEFAULT_TEMPORAL_BPTT_BETA,
                target_nnz,
                *seed,
            );
            let report = model.train_and_evaluate(epochs, train, test);
            param_count = report.parameter_count;
            accs.push(report.accuracy);
        }
        let stats = MultiSeedStats::from_samples(&accs);
        let candidate = BpttGridResult {
            best_lr: lr,
            stats,
            per_seed_accuracies: accs,
            parameter_count: param_count,
        };
        let replace = match &best {
            None => true,
            Some(prev) => candidate.stats.mean > prev.stats.mean,
        };
        if replace {
            best = Some(candidate);
        }
    }
    best.expect("non-empty lr_grid produces a result")
}

#[inline]
fn superspike_derivative(u: f32, beta: f32) -> f32 {
    let denom = 1.0 + beta * (u - THETA_REST).abs();
    1.0 / (denom * denom)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        let uniform = 1.0 / logits.len().max(1) as f32;
        probs.fill(uniform);
    }
    probs
}

fn argmax(values: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn fisher_yates(indices: &mut [usize], rng: &mut Rng) {
    for i in (1..indices.len()).rev() {
        let j = rng.gen_index(i + 1);
        indices.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_4class_temporal(n: usize, seed: u64) -> Vec<DenseTemporalExample> {
        let mut rng = Rng::new(seed);
        let mut out = Vec::with_capacity(n);
        for _ in 0..(n / 4) {
            let distractors: Vec<(usize, usize)> = (0..4)
                .map(|_| (rng.gen_index(TEMPORAL_BPTT_T), 8 + rng.gen_index(24)))
                .collect();
            for label in 0..4u32 {
                let mut frames = vec![0.0f32; TEMPORAL_BPTT_T * TEMPORAL_BPTT_N_IN];
                let reverse = label >= 2;
                let lag = if label % 2 == 0 { 6 } else { 14 };
                let (a_t, b_t) = if reverse { (7 + lag, 7) } else { (7, 7 + lag) };
                for k in 0..4 {
                    frames[(a_t + k) * TEMPORAL_BPTT_N_IN + k] += 1.0;
                    frames[(b_t + k) * TEMPORAL_BPTT_N_IN + (4 + k)] += 1.0;
                }
                for &(t, ch) in &distractors {
                    frames[t * TEMPORAL_BPTT_N_IN + ch] += 1.0;
                }
                out.push(DenseTemporalExample {
                    frames,
                    timesteps: TEMPORAL_BPTT_T,
                    n_in: TEMPORAL_BPTT_N_IN,
                    label,
                });
            }
        }
        out
    }

    #[test]
    fn matched_nnz_parameter_count_is_exact() {
        let target = 720usize;
        let model =
            TemporalOrderBpttBaseline::new(16, 0.05, DEFAULT_TEMPORAL_BPTT_BETA, Some(target), 7);
        assert_eq!(model.parameter_count(), target);
        let active_in = model.mask_in.iter().filter(|&&m| m > 0.5).count();
        let active_rec = model.mask_rec.iter().filter(|&&m| m > 0.5).count();
        let active_out = model.mask_out.iter().filter(|&&m| m > 0.5).count();
        assert_eq!(active_in + active_rec + active_out, target);
    }

    #[test]
    fn deterministic_same_seed_replay() {
        let train = synthetic_4class_temporal(16, 11);
        let test = synthetic_4class_temporal(16, 12);
        let mut a =
            TemporalOrderBpttBaseline::new(16, 0.05, DEFAULT_TEMPORAL_BPTT_BETA, Some(640), 42);
        let mut b =
            TemporalOrderBpttBaseline::new(16, 0.05, DEFAULT_TEMPORAL_BPTT_BETA, Some(640), 42);
        let ra = a.train_and_evaluate(3, &train, &test);
        let rb = b.train_and_evaluate(3, &train, &test);
        assert_eq!(ra, rb);
    }

    #[test]
    fn multi_seed_stats_computes_mean_std_and_lcb95() {
        let samples = [0.70f32, 0.80, 0.90, 0.80];
        let stats = MultiSeedStats::from_samples(&samples);
        assert_eq!(stats.n_seeds, 4);
        assert!((stats.mean - 0.80).abs() < 1e-6);
        assert!(stats.std > 0.0);
        assert!(stats.lcb_95 < stats.mean);
    }
}
