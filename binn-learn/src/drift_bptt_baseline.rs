//! Online gradient and continual-BPTT baselines for non-stationary drift streams.
//!
//! **GC1 exempt** (`*_baseline.rs`). Must never be used on the production BINN
//! learning path (production uses [`crate::ThreeFactor`] + `binn-areas` k-WTA).
//!
//! Pure Rust + `binn_core::Rng` (ChaCha12); zero external ML frameworks (GC2).
//!
//! Provides two matched online baselines:
//! 1. [`SlidingWindowSgdBaseline`]: configurable 1-hidden-layer MLP (or linear
//!    softmax when `hidden == 0`) with a strictly bounded FIFO sliding window
//!    of capacity `W_buf`.
//! 2. [`ContinualBpttBaseline`]: online truncated surrogate-LIF BPTT with a
//!    bounded rehearsal buffer and optional utility-based unit reinitialization
//!    (Continual Backprop style). Can also be initialized read-only from a
//!    `SHDWGT1` [`crate::MatchedWeights`] checkpoint.

#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST};

use crate::shd_matched::MatchedWeights;
use crate::three_factor::LearnWorkCounters;

/// Stable reporting label for the sliding-window SGD baseline.
pub const SLIDING_WINDOW_SGD_LABEL: &str = "SLIDING_WINDOW_SGD_BASELINE";
/// Stable reporting label for the continual surrogate-LIF BPTT baseline.
pub const CONTINUAL_BPTT_LABEL: &str = "CONTINUAL_BPTT_BASELINE";

const GRAD_CLIP_NORM: f32 = 5.0;
const TAG_SGD_INIT: u64 = 0x56D0_B45E_0000_0001;
const TAG_BPTT_INIT: u64 = 0xBF77_B45E_0000_0001;
const TAG_BPTT_REINIT: u64 = 0xBF77_B45E_0000_0002;

/// Pure-Rust online SGD baseline with a strictly bounded FIFO sliding window.
///
/// When `hidden == 0`, runs multiclass logistic regression (`n_classes * (n_in + 1)`
/// parameters). When `hidden > 0`, runs a 1-hidden-layer ReLU MLP
/// (`hidden * (n_in + 1) + n_classes * (hidden + 1)` parameters) so the harness
/// can match the production `ThreeFactor` assembly's parameter count.
#[derive(Clone, Debug)]
pub struct SlidingWindowSgdBaseline {
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    lr: f32,
    window_cap: usize,
    w1: Vec<f32>, // hidden * n_in (empty if hidden == 0)
    b1: Vec<f32>, // hidden
    w2: Vec<f32>, // n_classes * (hidden or n_in)
    b2: Vec<f32>, // n_classes
    window: VecDeque<(Vec<f32>, u32)>,
    work: LearnWorkCounters,
}

impl SlidingWindowSgdBaseline {
    /// Construct a deterministic sliding-window SGD baseline.
    ///
    /// # Panics
    ///
    /// Panics if `n_in == 0`, `n_classes < 2`, or `lr <= 0.0`.
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        window_cap: usize,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0, "n_in must be > 0");
        assert!(n_classes >= 2, "n_classes must be >= 2");
        assert!(lr.is_finite() && lr > 0.0, "lr must be positive and finite");
        let mut rng = Rng::new(seed ^ TAG_SGD_INIT);

        let (w1, b1, w2_in) = if hidden > 0 {
            let scale1 = (2.0 / (n_in + hidden) as f32).sqrt();
            let w1 = (0..hidden * n_in)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale1)
                .collect();
            (w1, vec![0.0; hidden], hidden)
        } else {
            (Vec::new(), Vec::new(), n_in)
        };
        let scale2 = (2.0 / (w2_in + n_classes) as f32).sqrt();
        let w2 = (0..n_classes * w2_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale2)
            .collect();

        Self {
            n_in,
            hidden,
            n_classes,
            lr,
            window_cap,
            w1,
            b1,
            w2,
            b2: vec![0.0; n_classes],
            window: VecDeque::with_capacity(window_cap.min(1024)),
            work: LearnWorkCounters::default(),
        }
    }

    /// Disclosed total learnable parameter count.
    #[inline]
    pub fn n_params(&self) -> usize {
        if self.hidden > 0 {
            self.hidden * (self.n_in + 1) + self.n_classes * (self.hidden + 1)
        } else {
            self.n_classes * (self.n_in + 1)
        }
    }

    /// Cumulative work counters for compute-parity verification.
    #[inline]
    pub fn work_counters(&self) -> LearnWorkCounters {
        self.work
    }

    /// Reset work counters.
    #[inline]
    pub fn reset_work_counters(&mut self) {
        self.work = LearnWorkCounters::default();
    }

    /// Current number of examples stored in the FIFO sliding window.
    #[inline]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Maximum FIFO sliding window capacity `W_buf`.
    #[inline]
    pub fn window_capacity(&self) -> usize {
        self.window_cap
    }

    /// Predict class label and return `(predicted_class, logits, activity_sparsity)`.
    pub fn predict(&mut self, features: &[f32]) -> (u32, Vec<f32>, f32) {
        assert_eq!(features.len(), self.n_in);
        let (h, logits, active_frac) = self.forward_raw(features);
        let _ = h;
        let pred = argmax_u32(&logits);
        (pred, logits, active_frac)
    }

    /// Observe one labeled example, push to bounded FIFO window, and apply
    /// online SGD on the current sample plus bounded recent window samples.
    pub fn observe(&mut self, features: &[f32], label: u32) {
        assert_eq!(features.len(), self.n_in);
        assert!((label as usize) < self.n_classes);
        self.sgd_step(features, label);

        if self.window_cap == 0 {
            return;
        }
        if self.window.len() == self.window_cap {
            self.window.pop_front();
        }
        self.window.push_back((features.to_vec(), label));

        // Rehearse a bounded mini-sweep from the recent FIFO window.
        let n_rehearse = self.window.len().min(4);
        let start = self.window.len().saturating_sub(n_rehearse);
        for idx in start..self.window.len() {
            let (feat, lab) = self.window[idx].clone();
            self.sgd_step(&feat, lab);
        }
    }

    /// Verify all weights and biases are finite.
    pub fn all_weights_finite(&self) -> bool {
        self.w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
            .all(|v| v.is_finite())
    }

    fn forward_raw(&mut self, features: &[f32]) -> (Vec<f32>, Vec<f32>, f32) {
        let active_inputs = features.iter().filter(|&&v| v.abs() > 1e-6).count() as u64;
        self.work.source_spikes = self.work.source_spikes.saturating_add(active_inputs);

        if self.hidden > 0 {
            let mut h = vec![0.0f32; self.hidden];
            let mut active_h = 0usize;
            for j in 0..self.hidden {
                let row = j * self.n_in;
                let mut acc = self.b1[j];
                for i in 0..self.n_in {
                    acc += self.w1[row + i] * features[i];
                }
                let act = acc.max(0.0);
                if act > 0.0 {
                    active_h += 1;
                }
                h[j] = act;
            }
            let mut logits = vec![0.0f32; self.n_classes];
            for c in 0..self.n_classes {
                let row = c * self.hidden;
                let mut acc = self.b2[c];
                for j in 0..self.hidden {
                    acc += self.w2[row + j] * h[j];
                }
                logits[c] = acc;
            }
            self.work.synaptic_deliveries = self
                .work
                .synaptic_deliveries
                .saturating_add((self.hidden * self.n_in + self.n_classes * self.hidden) as u64);
            self.work.cell_updates = self
                .work
                .cell_updates
                .saturating_add((self.hidden + self.n_classes) as u64);
            let sparsity = active_h as f32 / self.hidden as f32;
            (h, logits, sparsity)
        } else {
            let mut logits = vec![0.0f32; self.n_classes];
            for c in 0..self.n_classes {
                let row = c * self.n_in;
                let mut acc = self.b2[c];
                for i in 0..self.n_in {
                    acc += self.w2[row + i] * features[i];
                }
                logits[c] = acc;
            }
            self.work.synaptic_deliveries = self
                .work
                .synaptic_deliveries
                .saturating_add((self.n_classes * self.n_in) as u64);
            self.work.cell_updates = self.work.cell_updates.saturating_add(self.n_classes as u64);
            let sparsity = active_inputs as f32 / self.n_in.max(1) as f32;
            (Vec::new(), logits, sparsity)
        }
    }

    fn sgd_step(&mut self, features: &[f32], label: u32) {
        let (h, logits, _) = self.forward_raw(features);
        let probs = softmax(&logits);
        let y = label as usize;
        let mut dlogits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            dlogits[c] = probs[c] - if c == y { 1.0 } else { 0.0 };
        }

        if self.hidden > 0 {
            let mut dw2 = vec![0.0f32; self.w2.len()];
            let mut db2 = dlogits.clone();
            let mut dh = vec![0.0f32; self.hidden];

            for c in 0..self.n_classes {
                let row = c * self.hidden;
                let dl = dlogits[c];
                for j in 0..self.hidden {
                    dw2[row + j] = dl * h[j];
                    dh[j] += dl * self.w2[row + j];
                }
            }
            let mut dw1 = vec![0.0f32; self.w1.len()];
            let mut db1 = vec![0.0f32; self.hidden];
            for j in 0..self.hidden {
                if h[j] <= 0.0 {
                    continue;
                }
                let dj = dh[j];
                db1[j] = dj;
                let row = j * self.n_in;
                for i in 0..self.n_in {
                    dw1[row + i] = dj * features[i];
                }
            }

            let scale = clip_scale_slices(&[&dw1, &db1, &dw2, &db2], GRAD_CLIP_NORM);
            let step = self.lr * scale;
            for (w, g) in self.w1.iter_mut().zip(dw1.iter()) {
                *w -= step * *g;
            }
            for (b, g) in self.b1.iter_mut().zip(db1.iter()) {
                *b -= step * *g;
            }
            for (w, g) in self.w2.iter_mut().zip(dw2.iter()) {
                *w -= step * *g;
            }
            for (b, g) in self.b2.iter_mut().zip(db2.iter()) {
                *b -= step * *g;
            }
            let _ = &mut db2;
        } else {
            let mut dw2 = vec![0.0f32; self.w2.len()];
            for c in 0..self.n_classes {
                let row = c * self.n_in;
                let dl = dlogits[c];
                for i in 0..self.n_in {
                    dw2[row + i] = dl * features[i];
                }
            }
            let scale = clip_scale_slices(&[&dw2, &dlogits], GRAD_CLIP_NORM);
            let step = self.lr * scale;
            for (w, g) in self.w2.iter_mut().zip(dw2.iter()) {
                *w -= step * *g;
            }
            for (b, g) in self.b2.iter_mut().zip(dlogits.iter()) {
                *b -= step * *g;
            }
        }

        self.work.plasticity_updates = self
            .work
            .plasticity_updates
            .saturating_add(self.n_params() as u64);
    }
}

/// Pure-Rust online truncated surrogate-LIF BPTT baseline with bounded rehearsal
/// and optional utility-based hidden-unit reinitialization.
#[derive(Clone, Debug)]
pub struct ContinualBpttBaseline {
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    lr: f32,
    beta: f32,
    alpha: f32,
    truncation_steps: usize,
    rehearsal_cap: usize,
    reinit_rate: f32,
    w_in: Vec<f32>,  // hidden * n_in
    w_rec: Vec<f32>, // hidden * hidden (optional; zeros if loaded from feedforward SHDWGT)
    use_recurrent: bool,
    w_out: Vec<f32>, // n_classes * hidden
    b_out: Vec<f32>, // n_classes
    rehearsal: VecDeque<(Vec<Vec<f32>>, u32)>,
    unit_utility: Vec<f32>,
    unit_age: Vec<u32>,
    reinit_rng: Rng,
    reinit_events: u64,
    work: LearnWorkCounters,
}

impl ContinualBpttBaseline {
    /// Construct a deterministic continual surrogate-LIF BPTT baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        beta: f32,
        truncation_steps: usize,
        rehearsal_cap: usize,
        reinit_rate: f32,
        use_recurrent: bool,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && hidden > 0 && n_classes >= 2);
        assert!(lr.is_finite() && lr > 0.0);
        assert!(beta.is_finite() && beta > 0.0);
        assert!(truncation_steps > 0);
        let mut rng = Rng::new(seed ^ TAG_BPTT_INIT);
        let in_scale = (2.0 / (n_in + hidden) as f32).sqrt().max(0.25);
        let rec_scale = 0.25 / (hidden as f32).sqrt();
        let out_scale = (2.0 / (hidden + n_classes) as f32).sqrt().max(0.15);

        let w_in = (0..hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let w_rec = if use_recurrent {
            (0..hidden * hidden)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * rec_scale)
                .collect()
        } else {
            Vec::new()
        };
        let w_out = (0..n_classes * hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        Self {
            n_in,
            hidden,
            n_classes,
            lr,
            beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            truncation_steps,
            rehearsal_cap,
            reinit_rate: reinit_rate.clamp(0.0, 1.0),
            w_in,
            w_rec,
            use_recurrent,
            w_out,
            b_out: vec![0.0; n_classes],
            rehearsal: VecDeque::with_capacity(rehearsal_cap.min(512)),
            unit_utility: vec![0.0; hidden],
            unit_age: vec![0; hidden],
            reinit_rng: Rng::new(seed ^ TAG_BPTT_REINIT),
            reinit_events: 0,
            work: LearnWorkCounters::default(),
        }
    }

    /// Initialize read-only from an existing `SHDWGT1` [`MatchedWeights`] checkpoint.
    ///
    /// Copies the checkpoint weights into memory without modifying the file on
    /// disk, enabling `--test-only` online corruption and adaptation runs.
    pub fn from_matched_weights(
        weights: &MatchedWeights,
        lr: f32,
        beta: f32,
        truncation_steps: usize,
        rehearsal_cap: usize,
        reinit_rate: f32,
        seed: u64,
    ) -> Self {
        assert!(weights.n_inputs > 0 && weights.hidden > 0 && weights.n_classes >= 2);
        Self {
            n_in: weights.n_inputs,
            hidden: weights.hidden,
            n_classes: weights.n_classes,
            lr,
            beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            truncation_steps: truncation_steps.max(1),
            rehearsal_cap,
            reinit_rate: reinit_rate.clamp(0.0, 1.0),
            w_in: weights.w_in.clone(),
            w_rec: Vec::new(),
            use_recurrent: false,
            w_out: weights.w_out.clone(),
            b_out: weights.b_out.clone(),
            rehearsal: VecDeque::with_capacity(rehearsal_cap.min(512)),
            unit_utility: vec![0.0; weights.hidden],
            unit_age: vec![0; weights.hidden],
            reinit_rng: Rng::new(seed ^ TAG_BPTT_REINIT),
            reinit_events: 0,
            work: LearnWorkCounters::default(),
        }
    }

    /// Disclosed learnable parameter count.
    #[inline]
    pub fn n_params(&self) -> usize {
        self.w_in.len() + self.w_rec.len() + self.w_out.len() + self.b_out.len()
    }

    /// Cumulative work counters for compute-parity verification.
    #[inline]
    pub fn work_counters(&self) -> LearnWorkCounters {
        self.work
    }

    /// Reset work counters.
    #[inline]
    pub fn reset_work_counters(&mut self) {
        self.work = LearnWorkCounters::default();
    }

    /// Current occupancy of the bounded rehearsal buffer.
    #[inline]
    pub fn rehearsal_len(&self) -> usize {
        self.rehearsal.len()
    }

    /// Maximum rehearsal buffer capacity.
    #[inline]
    pub fn rehearsal_capacity(&self) -> usize {
        self.rehearsal_cap
    }

    /// Total utility-based hidden unit reinitializations performed.
    #[inline]
    pub fn reinit_events(&self) -> u64 {
        self.reinit_events
    }

    /// Verify all weights and biases are finite.
    pub fn all_weights_finite(&self) -> bool {
        self.w_in
            .iter()
            .chain(self.w_rec.iter())
            .chain(self.w_out.iter())
            .chain(self.b_out.iter())
            .all(|v| v.is_finite())
    }

    /// Forward-only prediction over a temporal sequence of frames.
    ///
    /// Returns `(predicted_class, logits, activity_sparsity)`.
    pub fn predict_sequence(&mut self, frames: &[Vec<f32>]) -> (u32, Vec<f32>, f32) {
        let cache = self.forward_sequence(frames);
        let pred = argmax_u32(&cache.logits);
        (pred, cache.logits, cache.activity_sparsity)
    }

    /// Online test-then-train update on one temporal sequence, plus bounded
    /// rehearsal and optional utility-based unit reinitialization.
    pub fn observe_sequence(&mut self, frames: &[Vec<f32>], label: u32) {
        assert!(!frames.is_empty());
        assert!((label as usize) < self.n_classes);

        let rates = self.bptt_step(frames, label);
        self.update_unit_utility(&rates);

        if self.rehearsal_cap > 0 {
            if self.rehearsal.len() == self.rehearsal_cap {
                self.rehearsal.pop_front();
            }
            self.rehearsal.push_back((frames.to_vec(), label));

            let n_rehearse = self.rehearsal.len().min(2);
            let start = self.rehearsal.len().saturating_sub(n_rehearse);
            for idx in start..self.rehearsal.len() {
                let (seq, lab) = self.rehearsal[idx].clone();
                let _ = self.bptt_step(&seq, lab);
            }
        }
    }

    fn forward_sequence(&mut self, frames: &[Vec<f32>]) -> LifCache {
        let t_total = frames.len();
        let h = self.hidden;
        let mut u_hist = vec![vec![0.0f32; h]; t_total];
        let mut s_hist = vec![vec![0.0f32; h]; t_total];
        let mut u = vec![0.0f32; h];
        let mut s_prev = vec![0.0f32; h];
        let mut rates = vec![0.0f32; h];
        let mut total_spikes = 0usize;

        for (t, x) in frames.iter().enumerate() {
            assert_eq!(x.len(), self.n_in);
            let active_in = x.iter().filter(|&&v| v.abs() > 1e-6).count() as u64;
            self.work.source_spikes = self.work.source_spikes.saturating_add(active_in);

            let mut s_cur = vec![0.0f32; h];
            for j in 0..h {
                let row_in = j * self.n_in;
                let mut cur = 0.0f32;
                for i in 0..self.n_in {
                    let xv = x[i];
                    if xv != 0.0 {
                        cur += self.w_in[row_in + i] * xv;
                    }
                }
                if self.use_recurrent {
                    let row_rec = j * h;
                    for k in 0..h {
                        if s_prev[k] != 0.0 {
                            cur += self.w_rec[row_rec + k] * s_prev[k];
                        }
                    }
                }
                let u_next = self.alpha * u[j] + cur - THETA_REST * s_prev[j];
                u[j] = u_next;
                if u_next >= THETA_REST {
                    s_cur[j] = 1.0;
                    rates[j] += 1.0;
                    total_spikes += 1;
                }
            }
            u_hist[t].copy_from_slice(&u);
            s_hist[t].copy_from_slice(&s_cur);
            s_prev = s_cur;

            let deliv = (h * self.n_in) + if self.use_recurrent { h * h } else { 0 };
            self.work.synaptic_deliveries =
                self.work.synaptic_deliveries.saturating_add(deliv as u64);
            self.work.cell_updates = self.work.cell_updates.saturating_add(h as u64);
        }

        let inv_t = 1.0 / (t_total.max(1) as f32);
        for r in &mut rates {
            *r *= inv_t;
        }

        let mut logits = self.b_out.clone();
        for c in 0..self.n_classes {
            let row = c * h;
            let mut acc = self.b_out[c];
            for j in 0..h {
                acc += self.w_out[row + j] * rates[j];
            }
            logits[c] = acc;
        }
        self.work.synaptic_deliveries = self
            .work
            .synaptic_deliveries
            .saturating_add((self.n_classes * h) as u64);
        self.work.cell_updates = self.work.cell_updates.saturating_add(self.n_classes as u64);

        let activity_sparsity = if t_total == 0 || h == 0 {
            0.0
        } else {
            (total_spikes as f32 / (t_total * h) as f32).clamp(0.0, 1.0)
        };

        LifCache {
            u_hist,
            s_hist,
            rates,
            logits,
            activity_sparsity,
        }
    }

    fn bptt_step(&mut self, frames: &[Vec<f32>], label: u32) -> Vec<f32> {
        let cache = self.forward_sequence(frames);
        let t_total = frames.len();
        let h = self.hidden;
        let probs = softmax(&cache.logits);
        let y = label as usize;

        let mut dlogits = vec![0.0f32; self.n_classes];
        for c in 0..self.n_classes {
            dlogits[c] = probs[c] - if c == y { 1.0 } else { 0.0 };
        }

        let mut dw_out = vec![0.0f32; self.w_out.len()];
        let db_out = dlogits.clone();
        let mut drate = vec![0.0f32; h];
        for c in 0..self.n_classes {
            let row = c * h;
            let dl = dlogits[c];
            for j in 0..h {
                dw_out[row + j] = dl * cache.rates[j];
                drate[j] += dl * self.w_out[row + j];
            }
        }

        // Truncated surrogate-LIF BPTT over the last `truncation_steps` frames.
        let t_start = t_total.saturating_sub(self.truncation_steps);
        let inv_t = 1.0 / (t_total.max(1) as f32);
        let mut dw_in = vec![0.0f32; self.w_in.len()];
        let mut dw_rec = vec![0.0f32; self.w_rec.len()];
        let mut du_next = vec![0.0f32; h];

        for t in (t_start..t_total).rev() {
            let mut du = vec![0.0f32; h];
            for j in 0..h {
                let mut ds = drate[j] * inv_t;
                if self.use_recurrent && t + 1 < t_total {
                    for m in 0..h {
                        ds += du_next[m] * self.w_rec[m * h + j];
                    }
                }
                let surr = superspike_surrogate(cache.u_hist[t][j], self.beta);
                du[j] = ds * surr + self.alpha * du_next[j];
            }

            let x = &frames[t];
            for j in 0..h {
                let duj = du[j];
                if duj == 0.0 {
                    continue;
                }
                let row_in = j * self.n_in;
                for i in 0..self.n_in {
                    let xv = x[i];
                    if xv != 0.0 {
                        dw_in[row_in + i] += duj * xv;
                    }
                }
                if self.use_recurrent && t > 0 {
                    let row_rec = j * h;
                    let sp = &cache.s_hist[t - 1];
                    for k in 0..h {
                        if sp[k] != 0.0 {
                            dw_rec[row_rec + k] += duj * sp[k];
                        }
                    }
                }
            }
            du_next = du;
        }

        let scale = clip_scale_slices(&[&dw_in, &dw_rec, &dw_out, &db_out], GRAD_CLIP_NORM);
        let step = self.lr * scale;
        for (w, g) in self.w_in.iter_mut().zip(dw_in.iter()) {
            *w -= step * *g;
        }
        for (w, g) in self.w_rec.iter_mut().zip(dw_rec.iter()) {
            *w -= step * *g;
        }
        for (w, g) in self.w_out.iter_mut().zip(dw_out.iter()) {
            *w -= step * *g;
        }
        for (b, g) in self.b_out.iter_mut().zip(db_out.iter()) {
            *b -= step * *g;
        }

        self.work.plasticity_updates = self
            .work
            .plasticity_updates
            .saturating_add(self.n_params() as u64);
        cache.rates
    }

    /// Continual Backprop style utility tracking and optional low-utility reinit.
    fn update_unit_utility(&mut self, rates: &[f32]) {
        if self.reinit_rate <= 0.0 || self.hidden == 0 {
            return;
        }
        const UTILITY_DECAY: f32 = 0.95;
        const MATURITY_STEPS: u32 = 16;

        for j in 0..self.hidden {
            self.unit_age[j] = self.unit_age[j].saturating_add(1);
            let mut out_l1 = 0.0f32;
            for c in 0..self.n_classes {
                out_l1 += self.w_out[c * self.hidden + j].abs();
            }
            let contrib = rates[j].abs() * out_l1;
            self.unit_utility[j] =
                UTILITY_DECAY * self.unit_utility[j] + (1.0 - UTILITY_DECAY) * contrib;
        }

        if self.reinit_rng.next_f32() < self.reinit_rate {
            // Find the lowest-utility mature unit.
            let mut candidate: Option<(usize, f32)> = None;
            for j in 0..self.hidden {
                if self.unit_age[j] < MATURITY_STEPS {
                    continue;
                }
                let u = self.unit_utility[j];
                if candidate.is_none_or(|(_, best_u)| u < best_u) {
                    candidate = Some((j, u));
                }
            }
            if let Some((j, _)) = candidate {
                let in_scale = (2.0 / (self.n_in + self.hidden) as f32).sqrt().max(0.25);
                let row_in = j * self.n_in;
                for i in 0..self.n_in {
                    self.w_in[row_in + i] = (self.reinit_rng.next_f32() * 2.0 - 1.0) * in_scale;
                }
                if self.use_recurrent {
                    let rec_scale = 0.25 / (self.hidden as f32).sqrt();
                    let row_rec = j * self.hidden;
                    for k in 0..self.hidden {
                        self.w_rec[row_rec + k] =
                            (self.reinit_rng.next_f32() * 2.0 - 1.0) * rec_scale;
                    }
                }
                for c in 0..self.n_classes {
                    self.w_out[c * self.hidden + j] = 0.0;
                }
                self.unit_utility[j] = 0.0;
                self.unit_age[j] = 0;
                self.reinit_events += 1;
            }
        }
    }
}

struct LifCache {
    u_hist: Vec<Vec<f32>>,
    s_hist: Vec<Vec<f32>>,
    rates: Vec<f32>,
    logits: Vec<f32>,
    activity_sparsity: f32,
}

#[inline]
fn superspike_surrogate(u: f32, beta: f32) -> f32 {
    let denom = 1.0 + beta * (u - THETA_REST).abs();
    1.0 / (denom * denom)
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

fn clip_scale_slices(slices: &[&[f32]], max_norm: f32) -> f32 {
    let mut sq = 0.0f64;
    for s in slices {
        for &v in *s {
            if !v.is_finite() {
                return 0.0;
            }
            sq += (v as f64) * (v as f64);
        }
    }
    let norm = sq.sqrt() as f32;
    if norm > max_norm && norm > 0.0 {
        max_norm / norm
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_sgd_bounded_memory_finite_and_deterministic() {
        let mut a = SlidingWindowSgdBaseline::new(6, 8, 3, 0.08, 10, 0x1234);
        let mut b = SlidingWindowSgdBaseline::new(6, 8, 3, 0.08, 10, 0x1234);
        assert_eq!(a.n_params(), 8 * 7 + 3 * 9);
        assert_eq!(a.window_capacity(), 10);

        for step in 0..32 {
            let lab = (step % 3) as u32;
            let mut feat = vec![0.1f32; 6];
            feat[(lab as usize) * 2] = 0.9;
            feat[(lab as usize) * 2 + 1] = 0.85;

            let (pa, la, sa) = a.predict(&feat);
            let (pb, lb, sb) = b.predict(&feat);
            assert_eq!(pa, pb);
            assert_eq!(la, lb);
            assert_eq!(sa.to_bits(), sb.to_bits());

            a.observe(&feat, lab);
            b.observe(&feat, lab);
            assert!(a.window_len() <= 10, "FIFO window exceeded W_buf");
            assert!(a.all_weights_finite());
        }
        assert_eq!(a.window_len(), 10);
        assert_eq!(a.work_counters(), b.work_counters());
        assert!(a.work_counters().plasticity_updates > 0);
    }

    #[test]
    fn continual_bptt_bounded_rehearsal_finite_and_deterministic() {
        let mut a = ContinualBpttBaseline::new(6, 10, 3, 0.05, 5.0, 4, 8, 0.25, true, 0xABCD);
        let mut b = ContinualBpttBaseline::new(6, 10, 3, 0.05, 5.0, 4, 8, 0.25, true, 0xABCD);
        assert_eq!(a.n_params(), 10 * 6 + 10 * 10 + 3 * 10 + 3);
        assert_eq!(a.rehearsal_capacity(), 8);

        for step in 0..36 {
            let lab = (step % 3) as u32;
            let mut frame = vec![0.1f32; 6];
            frame[(lab as usize) * 2] = 0.95;
            let seq = vec![frame; 4];

            let (pa, la, sa) = a.predict_sequence(&seq);
            let (pb, lb, sb) = b.predict_sequence(&seq);
            assert_eq!(pa, pb);
            assert_eq!(la, lb);
            assert_eq!(sa.to_bits(), sb.to_bits());

            a.observe_sequence(&seq, lab);
            b.observe_sequence(&seq, lab);
            assert!(a.rehearsal_len() <= 8, "rehearsal buffer exceeded cap");
            assert!(a.all_weights_finite());
        }
        assert_eq!(a.rehearsal_len(), 8);
        assert_eq!(a.work_counters(), b.work_counters());
        assert_eq!(a.reinit_events(), b.reinit_events());
        assert!(a.work_counters().plasticity_updates > 0);
    }

    #[test]
    fn continual_bptt_loads_from_matched_weights_read_only() {
        let weights = MatchedWeights::deterministic(12, 8, 4, 77);
        let mut bptt =
            ContinualBpttBaseline::from_matched_weights(&weights, 0.02, 5.0, 4, 4, 0.0, 77);
        assert_eq!(bptt.n_params(), 8 * 12 + 4 * 8 + 4);
        let seq = vec![vec![0.5f32; 12]; 4];
        let (pred, logits, sp) = bptt.predict_sequence(&seq);
        assert!(pred < 4);
        assert_eq!(logits.len(), 4);
        assert!((0.0..=1.0).contains(&sp));
    }
}
