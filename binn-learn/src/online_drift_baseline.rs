//! Pure-Rust online non-stationary drift backpropagation baselines.
//!
//! **GC1 exempt** (`*_baseline.rs`). Must never be used on the production BINN
//! learning path (`ThreeFactor` + `binn-areas` k-WTA).
//!
//! Implements:
//! - [`SlidingWindowSgdBaseline`]: bounded sliding-window multiclass SGD with
//!   explicit parameter count and disjoint [`BaselineWorkCounters`].
//! - [`ContinualBpttBaseline`]: online truncated-BPTT spiking LIF network with
//!   continual plasticity maintenance (utility-based low-utility unit renewal),
//!   supporting both dense feature streams and sparse [`MatchedShdSample`] frames.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

use crate::shd_matched::{MatchedShdSample, MATCHED_SURROGATE_ALPHA, MATCHED_THRESHOLD};
use crate::shd_matched_arms::ArmWeights;

/// Disjoint ChaCha12 substream salts for baseline initialization and renewal (GC3).
const SLIDING_WINDOW_SEED_SALT: u64 = 0x511D_1000_BA5E_0001;
const CONTINUAL_BPTT_INIT_SALT: u64 = 0xCB97_7000_BA5E_0002;
const CONTINUAL_BPTT_RENEW_SALT: u64 = 0xCB97_7000_2E4E_0003;

/// Stable baseline labels for structured harness reports.
pub const SLIDING_WINDOW_SGD_LABEL: &str = "SLIDING_WINDOW_SGD_BASELINE";
pub const CONTINUAL_BPTT_LABEL: &str = "CONTINUAL_BPTT_BASELINE";

/// Disjoint operation counters matching `binn_data::WorkCounters` without
/// introducing a reverse crate dependency (`binn-learn` → `binn-core`, `binn-engine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaselineWorkCounters {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

#[derive(Clone, Debug)]
struct WindowSample {
    features: Vec<f32>,
    label: u32,
}

/// Online multiclass logistic SGD with a bounded FIFO sliding window.
#[derive(Clone, Debug)]
pub struct SlidingWindowSgdBaseline {
    n_in: usize,
    n_classes: usize,
    lr: f32,
    weight_decay: f32,
    /// Weights laid out as `n_classes × n_in`.
    w: Vec<f32>,
    b: Vec<f32>,
    window: Vec<WindowSample>,
    window_capacity: usize,
    cursor: usize,
    rehearsal_steps: usize,
    rng: Rng,
    work: BaselineWorkCounters,
}

impl SlidingWindowSgdBaseline {
    /// Construct a deterministic sliding-window SGD baseline.
    ///
    /// # Panics
    ///
    /// Panics if `n_in == 0`, `n_classes < 2`, `lr <= 0.0`, or `window_capacity == 0`.
    pub fn new(n_in: usize, n_classes: usize, lr: f32, window_capacity: usize, seed: u64) -> Self {
        assert!(n_in > 0 && n_classes >= 2);
        assert!(lr.is_finite() && lr > 0.0);
        assert!(window_capacity > 0);
        let mut rng = Rng::new(seed ^ SLIDING_WINDOW_SEED_SALT);
        let mut w = vec![0.0_f32; n_classes * n_in];
        for wi in &mut w {
            *wi = (rng.next_f32() - 0.5) * 0.05;
        }
        Self {
            n_in,
            n_classes,
            lr,
            weight_decay: 1e-4,
            w,
            b: vec![0.0_f32; n_classes],
            window: Vec::with_capacity(window_capacity),
            window_capacity,
            cursor: 0,
            rehearsal_steps: 4,
            rng,
            work: BaselineWorkCounters::default(),
        }
    }

    /// Number of trainable scalar parameters (`n_classes * (n_in + 1)`).
    #[inline]
    pub fn n_params(&self) -> usize {
        self.n_classes * (self.n_in + 1)
    }

    /// Current number of raw examples held in the sliding window.
    #[inline]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Maximum bounded sliding-window capacity.
    #[inline]
    pub fn window_capacity(&self) -> usize {
        self.window_capacity
    }

    /// Cumulative disjoint work counters.
    #[inline]
    pub fn work_counters(&self) -> BaselineWorkCounters {
        self.work
    }

    /// Compute class logits for `features`.
    pub fn logits(&self, features: &[f32]) -> Vec<f32> {
        assert_eq!(features.len(), self.n_in);
        let mut out = vec![0.0_f32; self.n_classes];
        for c in 0..self.n_classes {
            let row = c * self.n_in;
            let mut s = self.b[c];
            for i in 0..self.n_in {
                s += self.w[row + i] * features[i];
            }
            out[c] = s;
        }
        out
    }

    /// Predict the argmax class for `features`.
    pub fn predict(&self, features: &[f32]) -> u32 {
        argmax_u32(&self.logits(features))
    }

    /// Prequential step: predict on `features`, then update online and rehearse
    /// from the bounded sliding window. Returns `(predicted_class, logits)`.
    pub fn observe(&mut self, features: &[f32], label: u32) -> (u32, Vec<f32>) {
        assert_eq!(features.len(), self.n_in);
        assert!((label as usize) < self.n_classes);

        let logits = self.logits(features);
        let pred = argmax_u32(&logits);

        self.sgd_step(features, label, &logits);

        let item = WindowSample {
            features: features.to_vec(),
            label,
        };
        if self.window.len() < self.window_capacity {
            self.window.push(item);
        } else {
            self.window[self.cursor] = item;
            self.cursor = (self.cursor + 1) % self.window_capacity;
        }

        let steps = self.rehearsal_steps.min(self.window.len());
        for _ in 0..steps {
            let idx = self.rng.gen_index(self.window.len());
            let feat = self.window[idx].features.clone();
            let lab = self.window[idx].label;
            let re_logits = self.logits(&feat);
            self.sgd_step(&feat, lab, &re_logits);
        }

        (pred, logits)
    }

    fn sgd_step(&mut self, features: &[f32], label: u32, logits: &[f32]) {
        let probs = softmax(logits);
        let y = label as usize;
        self.work.source_spikes += self.n_in as u64;
        self.work.synaptic_deliveries += (self.n_classes * self.n_in) as u64;
        self.work.cell_updates += self.n_classes as u64;
        self.work.plasticity_updates += self.n_params() as u64;

        for c in 0..self.n_classes {
            let target = if c == y { 1.0_f32 } else { 0.0_f32 };
            let err = probs[c] - target;
            let row = c * self.n_in;
            for i in 0..self.n_in {
                let g = err * features[i] + self.weight_decay * self.w[row + i];
                self.w[row + i] -= self.lr * g;
            }
            self.b[c] -= self.lr * err;
        }
    }
}

/// Pure-Rust continual-BPTT spiking LIF baseline with utility-based plasticity
/// maintenance (Continual Backprop style unit renewal).
#[derive(Clone, Debug)]
pub struct ContinualBpttBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    beta: f32,
    weight_decay: f32,
    replacement_interval: u64,
    step_count: u64,
    /// `n_hidden × n_in`
    w_in: Vec<f32>,
    /// `n_hidden × n_hidden`
    w_rec: Vec<f32>,
    /// `n_classes × n_hidden`
    w_out: Vec<f32>,
    /// `n_classes`
    b_out: Vec<f32>,
    /// Running exponential moving average of per-hidden-unit utility.
    unit_utility: Vec<f32>,
    /// Age (in steps) of each hidden unit since initialization or renewal.
    unit_age: Vec<u64>,
    renew_rng: Rng,
    work: BaselineWorkCounters,
}

impl ContinualBpttBaseline {
    /// Construct a fresh continual-BPTT spiking LIF baseline.
    ///
    /// # Panics
    ///
    /// Panics if `n_in == 0`, `n_hidden == 0`, `n_classes < 2`, or `lr <= 0.0`.
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, lr: f32, seed: u64) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        assert!(lr.is_finite() && lr > 0.0);
        let mut init_rng = Rng::new(seed ^ CONTINUAL_BPTT_INIT_SALT);
        let in_scale = (2.0 / (n_in + n_hidden) as f32).sqrt();
        let rec_scale = 0.25 * (1.0 / n_hidden as f32).sqrt();
        let out_scale = (2.0 / (n_hidden + n_classes) as f32).sqrt();

        let w_in = (0..n_hidden * n_in)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let w_rec = (0..n_hidden * n_hidden)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * rec_scale)
            .collect();
        let w_out = (0..n_classes * n_hidden)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            beta: 0.85,
            weight_decay: 1e-4,
            replacement_interval: 32,
            step_count: 0,
            w_in,
            w_rec,
            w_out,
            b_out: vec![0.0_f32; n_classes],
            unit_utility: vec![0.0_f32; n_hidden],
            unit_age: vec![0_u64; n_hidden],
            renew_rng: Rng::new(seed ^ CONTINUAL_BPTT_RENEW_SALT),
            work: BaselineWorkCounters::default(),
        }
    }

    /// Initialize directly from an intact-trained `SHDWGT` [`ArmWeights`] checkpoint.
    pub fn from_shd_weights(weights: &ArmWeights, lr: f32, seed: u64) -> Self {
        assert!(lr.is_finite() && lr > 0.0);
        let n_in = weights.base.n_inputs;
        let n_hidden = weights.base.hidden;
        let n_classes = weights.base.n_classes;
        let w_rec = if weights.w_rec.len() == n_hidden * n_hidden {
            weights.w_rec.clone()
        } else {
            vec![0.0_f32; n_hidden * n_hidden]
        };
        Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            beta: 0.85,
            weight_decay: 1e-4,
            replacement_interval: 32,
            step_count: 0,
            w_in: weights.base.w_in.clone(),
            w_rec,
            w_out: weights.base.w_out.clone(),
            b_out: weights.base.b_out.clone(),
            unit_utility: vec![0.0_f32; n_hidden],
            unit_age: vec![0_u64; n_hidden],
            renew_rng: Rng::new(seed ^ CONTINUAL_BPTT_RENEW_SALT),
            work: BaselineWorkCounters::default(),
        }
    }

    /// Explicit scalar parameter count across input, recurrent, and readout layers.
    #[inline]
    pub fn n_params(&self) -> usize {
        self.n_hidden * self.n_in
            + self.n_hidden * self.n_hidden
            + self.n_classes * self.n_hidden
            + self.n_classes
    }

    /// Cumulative disjoint work counters.
    #[inline]
    pub fn work_counters(&self) -> BaselineWorkCounters {
        self.work
    }

    /// Predict on a dense feature vector by presenting it over `T = 4` LIF steps.
    /// Returns `(predicted_class, logits, activity_sparsity)`.
    pub fn predict_dense(&mut self, features: &[f32]) -> (u32, Vec<f32>, f32) {
        assert_eq!(features.len(), self.n_in);
        let frames = dense_to_sparse_frames(features, 4);
        let fwd = self.forward_frames(&frames);
        let pred = argmax_u32(&fwd.logits);
        (pred, fwd.logits, fwd.activity_sparsity)
    }

    /// Prequential predict-then-update on a dense feature vector.
    /// Returns `(predicted_class, logits, activity_sparsity)`.
    pub fn observe_dense(&mut self, features: &[f32], label: u32) -> (u32, Vec<f32>, f32) {
        assert_eq!(features.len(), self.n_in);
        assert!((label as usize) < self.n_classes);
        let frames = dense_to_sparse_frames(features, 4);
        let (pred, logits, sparsity) = self.observe_frames(&frames, label as usize);
        (pred, logits, sparsity)
    }

    /// Predict on a sparse [`MatchedShdSample`].
    /// Returns `(predicted_class, logits, activity_sparsity)`.
    pub fn predict_shd(&mut self, sample: &MatchedShdSample) -> (u32, Vec<f32>, f32) {
        assert_eq!(sample.n_inputs, self.n_in);
        let fwd = self.forward_frames(&sample.frames);
        let pred = argmax_u32(&fwd.logits);
        (pred, fwd.logits, fwd.activity_sparsity)
    }

    /// Prequential predict-then-update on a sparse [`MatchedShdSample`].
    /// Returns `(predicted_class, logits, activity_sparsity)`.
    pub fn observe_shd(&mut self, sample: &MatchedShdSample) -> (u32, Vec<f32>, f32) {
        assert_eq!(sample.n_inputs, self.n_in);
        let label = sample.label as usize;
        assert!(label < self.n_classes);
        self.observe_frames(&sample.frames, label)
    }

    fn observe_frames(
        &mut self,
        frames: &[Vec<(usize, f32)>],
        label: usize,
    ) -> (u32, Vec<f32>, f32) {
        let fwd = self.forward_frames(frames);
        let pred = argmax_u32(&fwd.logits);
        self.bptt_update(frames, &fwd, label);
        self.maybe_renew_low_utility_unit(&fwd.rates);
        (pred, fwd.logits, fwd.activity_sparsity)
    }

    fn forward_frames(&mut self, frames: &[Vec<(usize, f32)>]) -> BpttForward {
        let t_steps = frames.len().max(1);
        let h = self.n_hidden;
        let mut pre_mem = vec![0.0_f32; t_steps * h];
        let mut spikes = vec![0.0_f32; t_steps * h];
        let mut rates = vec![0.0_f32; h];
        let mut mem = vec![0.0_f32; h];
        let mut prev_spikes = vec![0.0_f32; h];
        let mut total_spikes = 0.0_f32;

        for (t, frame) in frames.iter().enumerate() {
            self.work.source_spikes += frame.len() as u64;
            self.work.synaptic_deliveries += (frame.len() * h) as u64;
            self.work.cell_updates += h as u64;

            for j in 0..h {
                let mut drive = 0.0_f32;
                let row_in = j * self.n_in;
                for &(ch, count) in frame {
                    if ch < self.n_in {
                        drive += self.w_in[row_in + ch] * count;
                    }
                }
                let row_rec = j * h;
                for i in 0..h {
                    if prev_spikes[i] != 0.0 {
                        drive += self.w_rec[row_rec + i] * prev_spikes[i];
                    }
                }
                let v = self.beta * mem[j] + drive;
                pre_mem[t * h + j] = v;
                let sp = if v >= MATCHED_THRESHOLD {
                    1.0_f32
                } else {
                    0.0_f32
                };
                spikes[t * h + j] = sp;
                mem[j] = v - sp * MATCHED_THRESHOLD;
                rates[j] += sp;
                total_spikes += sp;
            }
            prev_spikes.copy_from_slice(&spikes[t * h..(t + 1) * h]);
        }

        let inv_t = 1.0_f32 / t_steps as f32;
        for r in &mut rates {
            *r *= inv_t;
        }
        let mut logits = self.b_out.clone();
        for c in 0..self.n_classes {
            let row = c * h;
            let mut s = self.b_out[c];
            for j in 0..h {
                s += self.w_out[row + j] * rates[j];
            }
            logits[c] = s;
        }
        let activity_sparsity = (total_spikes / (t_steps * h) as f32).clamp(0.0, 1.0);
        BpttForward {
            t_steps,
            pre_mem,
            spikes,
            rates,
            logits,
            activity_sparsity,
        }
    }

    fn bptt_update(&mut self, frames: &[Vec<(usize, f32)>], fwd: &BpttForward, label: usize) {
        let h = self.n_hidden;
        let probs = softmax(&fwd.logits);
        let mut d_logits = vec![0.0_f32; self.n_classes];
        for c in 0..self.n_classes {
            let target = if c == label { 1.0_f32 } else { 0.0_f32 };
            d_logits[c] = probs[c] - target;
        }

        // Readout gradients and backpropagated rate error.
        let mut d_rates = vec![0.0_f32; h];
        for c in 0..self.n_classes {
            let err = d_logits[c];
            let row = c * h;
            for j in 0..h {
                d_rates[j] += self.w_out[row + j] * err;
                let g = err * fwd.rates[j] + self.weight_decay * self.w_out[row + j];
                self.w_out[row + j] -= self.lr * g.clamp(-5.0, 5.0);
            }
            self.b_out[c] -= self.lr * err.clamp(-5.0, 5.0);
        }

        // Truncated BPTT through the LIF membrane recurrence.
        let inv_t = 1.0_f32 / fwd.t_steps as f32;
        let mut d_v_next = vec![0.0_f32; h];
        let mut d_w_in = vec![0.0_f32; self.w_in.len()];
        let mut d_w_rec = vec![0.0_f32; self.w_rec.len()];

        for t in (0..frames.len()).rev() {
            let mut d_v = vec![0.0_f32; h];
            for j in 0..h {
                let mut d_s = d_rates[j] * inv_t;
                if t + 1 < frames.len() {
                    for k in 0..h {
                        d_s += self.w_rec[k * h + j] * d_v_next[k];
                    }
                }
                let v = fwd.pre_mem[t * h + j];
                let denom = 1.0 + MATCHED_SURROGATE_ALPHA * (v - MATCHED_THRESHOLD).abs();
                let surr = 1.0 / (denom * denom);
                let carry =
                    self.beta * d_v_next[j] + (d_s - MATCHED_THRESHOLD * d_v_next[j]) * surr;
                d_v[j] = carry.clamp(-5.0, 5.0);
            }

            let frame = &frames[t];
            for j in 0..h {
                let dv = d_v[j];
                if dv == 0.0 {
                    continue;
                }
                let row_in = j * self.n_in;
                for &(ch, count) in frame {
                    if ch < self.n_in {
                        d_w_in[row_in + ch] += dv * count;
                    }
                }
                if t > 0 {
                    let row_rec = j * h;
                    let prev_off = (t - 1) * h;
                    for i in 0..h {
                        let sp = fwd.spikes[prev_off + i];
                        if sp != 0.0 {
                            d_w_rec[row_rec + i] += dv * sp;
                        }
                    }
                }
            }
            d_v_next = d_v;
        }

        for idx in 0..self.w_in.len() {
            let g = d_w_in[idx] + self.weight_decay * self.w_in[idx];
            self.w_in[idx] -= self.lr * g.clamp(-5.0, 5.0);
        }
        for idx in 0..self.w_rec.len() {
            let g = d_w_rec[idx] + self.weight_decay * self.w_rec[idx];
            self.w_rec[idx] -= self.lr * g.clamp(-5.0, 5.0);
        }
        self.work.plasticity_updates += self.n_params() as u64;
    }

    /// Continual-backprop plasticity renewal: maintain an EMA of each hidden
    /// unit's contribution and periodically reinitialize the lowest-utility mature unit.
    fn maybe_renew_low_utility_unit(&mut self, rates: &[f32]) {
        self.step_count += 1;
        let h = self.n_hidden;
        for j in 0..h {
            self.unit_age[j] += 1;
            let mut out_mag = 0.0_f32;
            for c in 0..self.n_classes {
                out_mag += self.w_out[c * h + j].abs();
            }
            let contrib = rates[j].abs() * out_mag;
            self.unit_utility[j] = 0.95 * self.unit_utility[j] + 0.05 * contrib;
        }

        if !self.step_count.is_multiple_of(self.replacement_interval) {
            return;
        }
        let mut worst_idx = None;
        let mut worst_val = f32::INFINITY;
        for j in 0..h {
            if self.unit_age[j] >= self.replacement_interval && self.unit_utility[j] < worst_val {
                worst_val = self.unit_utility[j];
                worst_idx = Some(j);
            }
        }
        if let Some(j) = worst_idx {
            let in_scale = (2.0 / (self.n_in + h) as f32).sqrt();
            let row_in = j * self.n_in;
            for i in 0..self.n_in {
                self.w_in[row_in + i] = (self.renew_rng.next_f32() * 2.0 - 1.0) * in_scale;
            }
            for c in 0..self.n_classes {
                self.w_out[c * h + j] = 0.0;
            }
            self.unit_utility[j] = 0.0;
            self.unit_age[j] = 0;
        }
    }
}

struct BpttForward {
    t_steps: usize,
    pre_mem: Vec<f32>,
    spikes: Vec<f32>,
    rates: Vec<f32>,
    logits: Vec<f32>,
    activity_sparsity: f32,
}

fn dense_to_sparse_frames(features: &[f32], steps: usize) -> Vec<Vec<(usize, f32)>> {
    let frame: Vec<(usize, f32)> = features
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(i, &v)| (i, v))
        .collect();
    vec![frame; steps.max(1)]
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

fn argmax_u32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_sgd_has_exact_params_bounded_memory_and_deterministic_replay() {
        let mut a = SlidingWindowSgdBaseline::new(6, 3, 0.25, 8, 777);
        let mut b = SlidingWindowSgdBaseline::new(6, 3, 0.25, 8, 777);
        assert_eq!(a.n_params(), 3 * (6 + 1));
        assert_eq!(a.window_capacity(), 8);

        for step in 0..32 {
            let label = (step % 3) as u32;
            let mut x = vec![0.15_f32; 6];
            x[label as usize] = 0.85;
            x[(label as usize) + 3] = 0.85;
            let out_a = a.observe(&x, label);
            let out_b = b.observe(&x, label);
            assert_eq!(out_a.0, out_b.0);
            let bits_a: Vec<u32> = out_a.1.iter().map(|v| v.to_bits()).collect();
            let bits_b: Vec<u32> = out_b.1.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits_a, bits_b);
            assert!(a.window_len() <= 8);
        }
        assert_eq!(a.window_len(), 8);
        assert_eq!(a.work_counters(), b.work_counters());
        assert!(a.work_counters().plasticity_updates > 0);
    }

    #[test]
    fn continual_bptt_reports_params_work_and_replays_deterministically() {
        let mut a = ContinualBpttBaseline::new(6, 12, 3, 0.1, 4242);
        let mut b = ContinualBpttBaseline::new(6, 12, 3, 0.1, 4242);
        assert_eq!(a.n_params(), 12 * 6 + 12 * 12 + 3 * 12 + 3);

        for step in 0..40 {
            let label = (step % 3) as u32;
            let mut x = vec![0.1_f32; 6];
            x[label as usize] = 0.9;
            let out_a = a.observe_dense(&x, label);
            let out_b = b.observe_dense(&x, label);
            assert_eq!(out_a.0, out_b.0);
            let bits_a: Vec<u32> = out_a.1.iter().map(|v| v.to_bits()).collect();
            let bits_b: Vec<u32> = out_b.1.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits_a, bits_b);
            assert_eq!(out_a.2.to_bits(), out_b.2.to_bits());
            assert!((0.0..=1.0).contains(&out_a.2));
        }
        assert_eq!(a.work_counters(), b.work_counters());
        assert!(a.work_counters().cell_updates > 0);
        assert!(a.work_counters().plasticity_updates > 0);
    }

    #[test]
    fn continual_bptt_handles_sparse_shd_samples_deterministically() {
        let sample = MatchedShdSample::new(
            1,
            vec![
                vec![(0, 1.0), (2, 2.0)],
                vec![(1, 1.0)],
                vec![(3, 1.0), (4, 1.0)],
                vec![(0, 1.0)],
            ],
            8,
            10.0,
        );
        let mut a = ContinualBpttBaseline::new(8, 10, 4, 0.05, 99);
        let mut b = ContinualBpttBaseline::new(8, 10, 4, 0.05, 99);
        let out_a = a.observe_shd(&sample);
        let out_b = b.observe_shd(&sample);
        assert_eq!(out_a.0, out_b.0);
        assert_eq!(out_a.1, out_b.1);
        assert_eq!(out_a.2.to_bits(), out_b.2.to_bits());
    }
}
