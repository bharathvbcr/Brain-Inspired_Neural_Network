//! Parameter- and MAC-matched Full BPTT and Truncated BPTT(K) over rasterized
//! continuous-time spike streams, plus cross-substrate `binn-engine` parity checks.
//!
//! **GC1 exempt (`*_baseline.rs`).** Production learning must use
//! `binn_learn::three_factor::ThreeFactor` on `binn-engine` + `binn-areas` and
//! must never call gradient routines from this module.
//!
//! Pure Rust + [`binn_core::Rng`] (ChaCha12), zero external ML dependencies (GC2/GC3).

#![allow(clippy::needless_range_loop)]

use binn_core::{Csr, Rng};
use binn_engine::{Cell, CellId, Engine, DELTA_THETA, K as DEND_K, TAU_THETA, THETA_REST};

/// Stable report label for Full BPTT ceiling.
pub const EVENT_FULL_BPTT_LABEL: &str = "EVENT_FULL_BPTT_CEILING";
/// Stable report label for Truncated / Online BPTT(K) reference.
pub const EVENT_TRUNCATED_BPTT_LABEL: &str = "EVENT_TRUNCATED_BPTT_K";
/// Preregistered default cross-substrate firing-rate parity tolerance (MAE).
pub const DEFAULT_PARITY_TOLERANCE: f32 = 0.05;

/// Temporal credit horizon for the BPTT baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BpttMode {
    /// Exact backpropagation through all `T` raster steps.
    Full,
    /// Online / truncated backpropagation limited to the last `horizon` steps.
    Truncated { horizon: usize },
}

/// One rasterized spike trial accepted by [`EventBpttNet`].
#[derive(Clone, Debug, PartialEq)]
pub struct EventRasterSample {
    /// Row-major `[n_steps × n_in]` spike counts per bin.
    pub frames: Vec<f32>,
    pub n_steps: usize,
    pub n_in: usize,
    pub label: u32,
}

/// Configuration for [`EventBpttNet`].
#[derive(Clone, Debug, PartialEq)]
pub struct EventBpttConfig {
    pub n_in: usize,
    pub n_hidden: usize,
    pub n_classes: usize,
    /// Raster bin width in milliseconds.
    pub dt_ms: f32,
    /// Fast somatic membrane time constant in ms (first half of hidden units: doublet timing).
    pub tau_fast_ms: f32,
    /// Slow somatic membrane time constant in ms (second half of hidden units: working memory).
    pub tau_m_ms: f32,
    /// Spike threshold (matches `binn_engine::THETA_REST = 1.0`).
    pub theta: f32,
    /// Surrogate gradient slope `beta` for fast-sigmoid derivative.
    pub surrogate_beta: f32,
    /// Adam learning rate.
    pub lr: f32,
    /// Training epochs.
    pub epochs: usize,
    /// Number of final steps pooled for readout logits.
    pub readout_window_steps: usize,
    /// Full or Truncated BPTT(K).
    pub mode: BpttMode,
    /// Whether to use adaptive threshold matching `binn-engine::Cell`.
    pub adaptive_threshold: bool,
    /// When true, forward uses smooth sigmoid activation (exact analytic
    /// gradients for finite-difference verification); when false, uses hard
    /// Heaviside spikes with surrogate derivative.
    pub smooth_forward: bool,
}

impl EventBpttConfig {
    /// Default calibrated configuration for millisecond-scale temporal benchmarks.
    pub fn default_for(n_in: usize, n_hidden: usize, dt_ms: f32, mode: BpttMode) -> Self {
        Self {
            n_in,
            n_hidden,
            n_classes: 2,
            dt_ms,
            tau_fast_ms: 40.0,
            tau_m_ms: 1200.0,
            theta: THETA_REST,
            surrogate_beta: 1.5,
            lr: 0.005,
            epochs: 60,
            readout_window_steps: 8,
            mode,
            adaptive_threshold: false,
            smooth_forward: false,
        }
    }

    /// Per-hidden-unit effective membrane time constant (ms).
    #[inline]
    pub fn unit_tau_ms(&self, h: usize) -> f32 {
        if h < self.n_hidden / 2 {
            self.tau_fast_ms
        } else {
            self.tau_m_ms
        }
    }
}

/// Evaluation and training summary returned by [`EventBpttNet::train_and_evaluate`].
#[derive(Clone, Debug, PartialEq)]
pub struct EventBpttReport {
    pub label: &'static str,
    pub mode: BpttMode,
    pub train_accuracy: f32,
    pub test_accuracy: f32,
    pub test_loss: f32,
    pub test_predictions: Vec<u32>,
    pub test_logits: Vec<Vec<f32>>,
    pub activity_sparsity: f32,
    pub param_count: usize,
    pub macs_per_trial: u64,
}

/// Cross-substrate initialization parity summary between `binn-engine` and rasterized LIF.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossSubstrateParityReport {
    pub dt_ms: u32,
    pub engine_mean_rate: f32,
    pub raster_mean_rate: f32,
    pub mean_abs_rate_diff: f32,
    pub max_abs_rate_diff: f32,
    pub tolerance: f32,
    pub passed: bool,
}

/// Parameter gradients matching [`EventBpttNet`] layout.
#[derive(Clone, Debug, PartialEq)]
pub struct EventBpttGrads {
    pub dw_in: Vec<f32>,
    pub dw_rec: Vec<f32>,
    pub db_hid: Vec<f32>,
    pub dw_out: Vec<f32>,
    pub db_out: Vec<f32>,
}

impl EventBpttGrads {
    fn zeros(n_in: usize, n_hidden: usize, n_classes: usize) -> Self {
        Self {
            dw_in: vec![0.0; n_hidden * n_in],
            dw_rec: vec![0.0; n_hidden * n_hidden],
            db_hid: vec![0.0; n_hidden],
            dw_out: vec![0.0; n_classes * n_hidden],
            db_out: vec![0.0; n_classes],
        }
    }
}

struct ForwardCache {
    u_pre: Vec<f32>,  // [T * H] membrane before reset
    spikes: Vec<f32>, // [T * H] emitted spikes (0/1 or smooth)
    thetas: Vec<f32>, // [T * H] adaptive threshold at each step
    readout_rates: Vec<f32>,
    logits: Vec<f32>,
    n_steps: usize,
}

/// Recurrent LIF network trained with Full or Truncated BPTT(K).
#[derive(Clone, Debug)]
pub struct EventBpttNet {
    pub cfg: EventBpttConfig,
    /// Input-to-hidden weights `[n_hidden × n_in]`.
    pub w_in: Vec<f32>,
    /// Hidden-to-hidden recurrent weights `[n_hidden × n_hidden]`.
    pub w_rec: Vec<f32>,
    /// Per-hidden-unit tonic bias `[n_hidden]`.
    pub b_hid: Vec<f32>,
    /// Hidden-to-readout weights `[n_classes × n_hidden]`.
    pub w_out: Vec<f32>,
    /// Readout bias `[n_classes]`.
    pub b_out: Vec<f32>,
}

impl EventBpttNet {
    /// Deterministic initialization from `seed` via `binn_core::Rng`.
    pub fn new(cfg: EventBpttConfig, seed: u64) -> Self {
        assert!(cfg.n_in > 0 && cfg.n_hidden > 0 && cfg.n_classes >= 2);
        assert!(cfg.dt_ms > 0.0 && cfg.tau_m_ms > 0.0);
        let mut rng = Rng::new(seed);
        let scale_in = (2.0 / cfg.n_in as f32).sqrt();
        let scale_rec = (0.5 / cfg.n_hidden as f32).sqrt();
        let scale_out = (1.0 / cfg.n_hidden as f32).sqrt();

        let w_in = (0..cfg.n_hidden * cfg.n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_in)
            .collect();
        let mut w_rec: Vec<f32> = (0..cfg.n_hidden * cfg.n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_rec)
            .collect();
        // Zero self-connections to mirror engine CSR without self-loops.
        for h in 0..cfg.n_hidden {
            w_rec[h * cfg.n_hidden + h] = 0.0;
        }
        let b_hid = vec![0.0; cfg.n_hidden];
        let w_out = (0..cfg.n_classes * cfg.n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_out)
            .collect();
        let b_out = vec![0.0; cfg.n_classes];

        Self {
            cfg,
            w_in,
            w_rec,
            b_hid,
            w_out,
            b_out,
        }
    }

    /// Total trainable scalar parameters.
    pub fn param_count(&self) -> usize {
        self.w_in.len() + self.w_rec.len() + self.b_hid.len() + self.w_out.len() + self.b_out.len()
    }

    /// Multiply-accumulate count per forward trial of length `n_steps`.
    pub fn macs_per_trial(&self, n_steps: usize) -> u64 {
        let per_step =
            (self.cfg.n_hidden * self.cfg.n_in + self.cfg.n_hidden * self.cfg.n_hidden) as u64;
        let readout = (self.cfg.n_classes * self.cfg.n_hidden) as u64;
        (n_steps as u64) * per_step + readout
    }

    /// Per-step membrane decay factor `exp(-dt_ms / tau_m_ms(h))` for unit `h`.
    #[inline]
    pub fn unit_alpha(&self, h: usize) -> f32 {
        (-self.cfg.dt_ms / self.cfg.unit_tau_ms(h)).exp()
    }

    /// Per-step adaptive-threshold relaxation factor `exp(-dt_ms / TAU_THETA)`.
    #[inline]
    fn theta_decay(&self) -> f32 {
        (-self.cfg.dt_ms / TAU_THETA).exp()
    }

    /// Run forward pass and return `(logits, mean_hidden_firing_rate_per_step)`.
    pub fn forward_rates(&self, sample: &EventRasterSample) -> (Vec<f32>, Vec<f32>) {
        let cache = self.forward_cache(sample);
        let h_n = self.cfg.n_hidden;
        let mut rates = vec![0.0f32; h_n];
        for t in 0..cache.n_steps {
            let row = &cache.spikes[t * h_n..(t + 1) * h_n];
            for h in 0..h_n {
                rates[h] += row[h] / cache.n_steps as f32;
            }
        }
        (cache.logits, rates)
    }

    fn forward_cache(&self, sample: &EventRasterSample) -> ForwardCache {
        let n_steps = sample.n_steps;
        let n_in = self.cfg.n_in;
        let n_h = self.cfg.n_hidden;
        let n_c = self.cfg.n_classes;
        assert_eq!(sample.n_in, n_in);
        assert_eq!(sample.frames.len(), n_steps * n_in);

        let alphas: Vec<f32> = (0..n_h).map(|h| self.unit_alpha(h)).collect();
        let th_decay = self.theta_decay();
        let mut u = vec![0.0f32; n_h];
        let mut s_prev = vec![0.0f32; n_h];
        let mut theta = vec![self.cfg.theta; n_h];

        let mut u_pre = vec![0.0f32; n_steps * n_h];
        let mut spikes = vec![0.0f32; n_steps * n_h];
        let mut thetas = vec![0.0f32; n_steps * n_h];

        for t in 0..n_steps {
            let x = &sample.frames[t * n_in..(t + 1) * n_in];
            for h in 0..n_h {
                if self.cfg.adaptive_threshold && t > 0 {
                    theta[h] = self.cfg.theta + (theta[h] - self.cfg.theta) * th_decay;
                }
                let mut cur = self.b_hid[h];
                let in_row = &self.w_in[h * n_in..(h + 1) * n_in];
                for i in 0..n_in {
                    let xv = x[i];
                    if xv != 0.0 {
                        cur += in_row[i] * xv;
                    }
                }
                let rec_row = &self.w_rec[h * n_h..(h + 1) * n_h];
                for j in 0..n_h {
                    let sj = s_prev[j];
                    if sj != 0.0 {
                        cur += rec_row[j] * sj;
                    }
                }
                u[h] = alphas[h] * u[h] + cur;
                u_pre[t * n_h + h] = u[h];
                thetas[t * n_h + h] = theta[h];
            }

            for h in 0..n_h {
                let diff = u[h] - theta[h];
                let sp = if self.cfg.smooth_forward {
                    sigmoid(self.cfg.surrogate_beta * diff)
                } else if diff >= 0.0 {
                    1.0
                } else {
                    0.0
                };
                spikes[t * n_h + h] = sp;
                s_prev[h] = sp;
                if !self.cfg.smooth_forward && sp > 0.5 {
                    u[h] = 0.0;
                    if self.cfg.adaptive_threshold {
                        theta[h] += DELTA_THETA;
                    }
                } else if self.cfg.smooth_forward {
                    // Soft reset in smooth mode so forward is C^1 everywhere for finite-diff checks.
                    u[h] -= theta[h] * sp;
                }
            }
        }

        let win = self.cfg.readout_window_steps.clamp(1, n_steps);
        let t_start = n_steps - win;
        let mut readout_rates = vec![0.0f32; n_h];
        for t in t_start..n_steps {
            let s_row = &spikes[t * n_h..(t + 1) * n_h];
            let u_row = &u_pre[t * n_h..(t + 1) * n_h];
            for h in 0..n_h {
                readout_rates[h] += (0.5 * s_row[h] + 0.5 * u_row[h]) / win as f32;
            }
        }

        let mut logits = self.b_out.clone();
        for c in 0..n_c {
            let row = &self.w_out[c * n_h..(c + 1) * n_h];
            for h in 0..n_h {
                logits[c] += row[h] * readout_rates[h];
            }
        }

        ForwardCache {
            u_pre,
            spikes,
            thetas,
            readout_rates,
            logits,
            n_steps,
        }
    }

    /// Compute cross-entropy loss and gradients (Full BPTT or Truncated BPTT(K)).
    ///
    /// GC1-exempt `backward` implementation.
    pub fn loss_and_grads(&self, sample: &EventRasterSample) -> (f32, EventBpttGrads) {
        let cache = self.forward_cache(sample);
        let probs = softmax(&cache.logits);
        let label = sample.label as usize;
        assert!(label < self.cfg.n_classes);
        let loss = -(probs[label].max(1e-7)).ln();
        let mut dlogits = probs;
        dlogits[label] -= 1.0;

        let grads = self.backward(&cache, sample, &dlogits);
        (loss, grads)
    }

    /// Reverse-mode backpropagation through time (GC1-exempt).
    fn backward(
        &self,
        cache: &ForwardCache,
        sample: &EventRasterSample,
        dlogits: &[f32],
    ) -> EventBpttGrads {
        let n_steps = cache.n_steps;
        let n_in = self.cfg.n_in;
        let n_h = self.cfg.n_hidden;
        let n_c = self.cfg.n_classes;
        let alphas: Vec<f32> = (0..n_h).map(|h| self.unit_alpha(h)).collect();
        let win = self.cfg.readout_window_steps.clamp(1, n_steps);
        let t_readout_start = n_steps - win;

        let t_bptt_start = match self.cfg.mode {
            BpttMode::Full => 0,
            BpttMode::Truncated { horizon } => n_steps.saturating_sub(horizon.max(1)),
        };

        let mut grads = EventBpttGrads::zeros(n_in, n_h, n_c);
        for c in 0..n_c {
            grads.db_out[c] = dlogits[c];
            for h in 0..n_h {
                grads.dw_out[c * n_h + h] = dlogits[c] * cache.readout_rates[h];
            }
        }

        let mut dr_readout = vec![0.0f32; n_h];
        for c in 0..n_c {
            let row = &self.w_out[c * n_h..(c + 1) * n_h];
            for h in 0..n_h {
                dr_readout[h] += dlogits[c] * row[h] / win as f32;
            }
        }

        let mut du_next = vec![0.0f32; n_h];
        let mut ds_from_rec = vec![0.0f32; n_h];

        for t in (t_bptt_start..n_steps).rev() {
            let x = &sample.frames[t * n_in..(t + 1) * n_in];
            let mut du = vec![0.0f32; n_h];
            for h in 0..n_h {
                let (ds_readout, du_readout) = if t >= t_readout_start {
                    (0.5 * dr_readout[h], 0.5 * dr_readout[h])
                } else {
                    (0.0, 0.0)
                };
                let ds_total = ds_readout + ds_from_rec[h];
                let u_val = cache.u_pre[t * n_h + h];
                let th_val = cache.thetas[t * n_h + h];
                let sp = cache.spikes[t * n_h + h];
                let diff = u_val - th_val;
                let surr = if self.cfg.smooth_forward {
                    let sig = sigmoid(self.cfg.surrogate_beta * diff);
                    self.cfg.surrogate_beta * sig * (1.0 - sig)
                } else {
                    fast_sigmoid_grad(diff, self.cfg.surrogate_beta)
                };

                // In smooth mode: u_post = u_pre - theta * sp => dL/du_pre =
                //   du_readout + dL/ds * ds/du_pre + dL/du_post * (1 - theta * ds/du_pre)
                let d_u_post = alphas[h] * du_next[h];
                du[h] = if self.cfg.smooth_forward {
                    du_readout + ds_total * surr + d_u_post * (1.0 - th_val * surr)
                } else {
                    du_readout + ds_total * surr + d_u_post * (1.0 - sp)
                };
            }

            // Parameter gradients at step t.
            for h in 0..n_h {
                let g = du[h];
                grads.db_hid[h] += g;
                let in_row = &mut grads.dw_in[h * n_in..(h + 1) * n_in];
                for i in 0..n_in {
                    if x[i] != 0.0 {
                        in_row[i] += g * x[i];
                    }
                }
                if t > 0 {
                    let s_prev = &cache.spikes[(t - 1) * n_h..t * n_h];
                    let rec_row = &mut grads.dw_rec[h * n_h..(h + 1) * n_h];
                    for j in 0..n_h {
                        if j != h && s_prev[j] != 0.0 {
                            rec_row[j] += g * s_prev[j];
                        }
                    }
                }
            }

            // Propagate to step t - 1.
            ds_from_rec.fill(0.0);
            if t > t_bptt_start {
                for h in 0..n_h {
                    let g = du[h];
                    let rec_row = &self.w_rec[h * n_h..(h + 1) * n_h];
                    for j in 0..n_h {
                        ds_from_rec[j] += g * rec_row[j];
                    }
                }
            }
            du_next = du;
        }

        grads
    }

    /// Evaluate loss with temporal state before `t_bptt_start` detached (used to
    /// verify Truncated BPTT(K) against exact finite differences).
    pub fn loss_with_detached_prefix(
        &self,
        sample: &EventRasterSample,
        detached_u: &[f32],
        detached_s: &[f32],
        t_start: usize,
    ) -> f32 {
        let n_steps = sample.n_steps;
        let n_in = self.cfg.n_in;
        let n_h = self.cfg.n_hidden;
        let n_c = self.cfg.n_classes;
        let alphas: Vec<f32> = (0..n_h).map(|h| self.unit_alpha(h)).collect();
        let mut u = detached_u.to_vec();
        let mut s_prev = detached_s.to_vec();
        let mut spikes = vec![0.0f32; n_steps * n_h];
        let mut u_pre = vec![0.0f32; n_steps * n_h];
        for t in t_start..n_steps {
            let x = &sample.frames[t * n_in..(t + 1) * n_in];
            for h in 0..n_h {
                let mut cur = self.b_hid[h];
                for i in 0..n_in {
                    cur += self.w_in[h * n_in + i] * x[i];
                }
                for j in 0..n_h {
                    cur += self.w_rec[h * n_h + j] * s_prev[j];
                }
                u[h] = alphas[h] * u[h] + cur;
                u_pre[t * n_h + h] = u[h];
            }
            for h in 0..n_h {
                let sp = sigmoid(self.cfg.surrogate_beta * (u[h] - self.cfg.theta));
                spikes[t * n_h + h] = sp;
                s_prev[h] = sp;
                u[h] -= self.cfg.theta * sp;
            }
        }
        let win = self.cfg.readout_window_steps.clamp(1, n_steps);
        let t_r = n_steps - win;
        let mut rates = vec![0.0f32; n_h];
        for t in t_r..n_steps {
            for h in 0..n_h {
                rates[h] += (0.5 * spikes[t * n_h + h] + 0.5 * u_pre[t * n_h + h]) / win as f32;
            }
        }
        let mut logits = self.b_out.clone();
        for c in 0..n_c {
            for h in 0..n_h {
                logits[c] += self.w_out[c * n_h + h] * rates[h];
            }
        }
        let probs = softmax(&logits);
        -(probs[sample.label as usize].max(1e-7)).ln()
    }

    /// Train with deterministic Adam and evaluate on `test`.
    pub fn train_and_evaluate(
        &mut self,
        train: &[EventRasterSample],
        test: &[EventRasterSample],
        seed: u64,
    ) -> EventBpttReport {
        assert!(!train.is_empty() && !test.is_empty());
        let n_params_in = self.w_in.len();
        let n_params_rec = self.w_rec.len();
        let n_params_bhid = self.b_hid.len();
        let n_params_out = self.w_out.len();
        let n_params_b = self.b_out.len();

        let mut m_in = vec![0.0f32; n_params_in];
        let mut v_in = vec![0.0f32; n_params_in];
        let mut m_rec = vec![0.0f32; n_params_rec];
        let mut v_rec = vec![0.0f32; n_params_rec];
        let mut m_bhid = vec![0.0f32; n_params_bhid];
        let mut v_bhid = vec![0.0f32; n_params_bhid];
        let mut m_out = vec![0.0f32; n_params_out];
        let mut v_out = vec![0.0f32; n_params_out];
        let mut m_b = vec![0.0f32; n_params_b];
        let mut v_b = vec![0.0f32; n_params_b];

        let mut rng = Rng::new(seed ^ 0xB977_0000_0001);
        let mut order: Vec<usize> = (0..train.len()).collect();
        let mut step_num = 0u64;
        let batch_size = 8usize.min(train.len());

        for _ in 0..self.cfg.epochs {
            for i in (1..order.len()).rev() {
                let j = rng.gen_index(i + 1);
                order.swap(i, j);
            }
            for chunk in order.chunks(batch_size) {
                let mut acc =
                    EventBpttGrads::zeros(self.cfg.n_in, self.cfg.n_hidden, self.cfg.n_classes);
                let inv_b = 1.0 / chunk.len() as f32;
                for &idx in chunk {
                    let (_, g) = self.loss_and_grads(&train[idx]);
                    for (a, b) in acc.dw_in.iter_mut().zip(&g.dw_in) {
                        *a += *b * inv_b;
                    }
                    for (a, b) in acc.dw_rec.iter_mut().zip(&g.dw_rec) {
                        *a += *b * inv_b;
                    }
                    for (a, b) in acc.db_hid.iter_mut().zip(&g.db_hid) {
                        *a += *b * inv_b;
                    }
                    for (a, b) in acc.dw_out.iter_mut().zip(&g.dw_out) {
                        *a += *b * inv_b;
                    }
                    for (a, b) in acc.db_out.iter_mut().zip(&g.db_out) {
                        *a += *b * inv_b;
                    }
                }
                // Gradient norm clip at 5.0 for stability.
                clip_grads(&mut acc, 5.0);
                step_num += 1;
                adamw_update(
                    &mut self.w_in,
                    &acc.dw_in,
                    &mut m_in,
                    &mut v_in,
                    self.cfg.lr,
                    1e-3,
                    step_num,
                );
                adamw_update(
                    &mut self.w_rec,
                    &acc.dw_rec,
                    &mut m_rec,
                    &mut v_rec,
                    self.cfg.lr,
                    5e-3,
                    step_num,
                );
                // Keep zero diagonal on recurrent weights.
                for h in 0..self.cfg.n_hidden {
                    self.w_rec[h * self.cfg.n_hidden + h] = 0.0;
                }
                adamw_update(
                    &mut self.b_hid,
                    &acc.db_hid,
                    &mut m_bhid,
                    &mut v_bhid,
                    self.cfg.lr * 0.01,
                    0.1,
                    step_num,
                );
                adamw_update(
                    &mut self.w_out,
                    &acc.dw_out,
                    &mut m_out,
                    &mut v_out,
                    self.cfg.lr,
                    1e-3,
                    step_num,
                );
                adamw_update(
                    &mut self.b_out,
                    &acc.db_out,
                    &mut m_b,
                    &mut v_b,
                    self.cfg.lr,
                    0.0,
                    step_num,
                );
            }
        }

        let train_correct = train
            .iter()
            .filter(|s| {
                let (logits, _) = self.forward_rates(s);
                argmax(&logits) as u32 == s.label
            })
            .count();
        let train_accuracy = train_correct as f32 / train.len() as f32;

        let mut test_correct = 0usize;
        let mut loss_sum = 0.0f32;
        let mut sparsity_sum = 0.0f32;
        let mut test_predictions = Vec::with_capacity(test.len());
        let mut test_logits = Vec::with_capacity(test.len());
        for s in test {
            let (logits, rates) = self.forward_rates(s);
            let probs = softmax(&logits);
            loss_sum += -(probs[s.label as usize].max(1e-7)).ln();
            let pred = argmax(&logits) as u32;
            if pred == s.label {
                test_correct += 1;
            }
            let mean_rate = rates.iter().sum::<f32>() / rates.len() as f32;
            sparsity_sum += mean_rate.clamp(0.0, 1.0);
            test_predictions.push(pred);
            test_logits.push(logits);
        }

        let label = match self.cfg.mode {
            BpttMode::Full => EVENT_FULL_BPTT_LABEL,
            BpttMode::Truncated { .. } => EVENT_TRUNCATED_BPTT_LABEL,
        };

        EventBpttReport {
            label,
            mode: self.cfg.mode,
            train_accuracy,
            test_accuracy: test_correct as f32 / test.len() as f32,
            test_loss: loss_sum / test.len() as f32,
            test_predictions,
            test_logits,
            activity_sparsity: (sparsity_sum / test.len() as f32).clamp(0.0, 1.0),
            param_count: self.param_count(),
            macs_per_trial: self.macs_per_trial(test[0].n_steps),
        }
    }
}

/// Verify cross-substrate firing-rate parity between initialized `binn-engine::Engine`
/// and the rasterized [`EventBpttNet`] forward pass on identical input spike events.
///
/// `events` are `(t_ms, channel)` tuples with `channel < net.cfg.n_in`.
pub fn verify_engine_raster_parity(
    net: &EventBpttNet,
    events: &[(u64, u32)],
    duration_ms: u64,
    dt_ms: u32,
    tolerance: f32,
) -> CrossSubstrateParityReport {
    assert!(dt_ms > 0 && duration_ms > 0);
    let n_in = net.cfg.n_in;
    let n_h = net.cfg.n_hidden;
    let total_cells = n_in + n_h;

    // 1. Build Engine with matched effective tau_m and identical weights.
    let mut eng = Engine::new();
    for _ in 0..n_in {
        eng.push_cell(Cell::default_params());
    }
    for h in 0..n_h {
        let effective_cell_tau_m =
            net.cfg.unit_tau_ms(h) * (1.0 + DEND_K as f32 * binn_engine::DEFAULT_G_C);
        let mut c = Cell::new(effective_cell_tau_m);
        c.tau_d = 0.05; // Fast dendritic compartment so soma follows exact exp(-dt / unit_tau_ms).
        c.theta = net.cfg.theta;
        eng.push_cell(c);
    }

    let mut adj = vec![Vec::<u32>::new(); total_cells];
    let mut weights = Vec::<f32>::new();
    // Input -> hidden edges
    for i in 0..n_in {
        for h in 0..n_h {
            let w = net.w_in[h * n_in + i];
            if w != 0.0 {
                adj[i].push((n_in + h) as u32);
                weights.push(w);
            }
        }
    }
    // Hidden -> hidden edges
    for j in 0..n_h {
        for h in 0..n_h {
            if h == j {
                continue;
            }
            let w = net.w_rec[h * n_h + j];
            if w != 0.0 {
                adj[n_in + j].push((n_in + h) as u32);
                weights.push(w);
            }
        }
    }
    let csr = Csr::from_adjacency(&adj);
    eng.set_connectivity(csr, weights);
    // Set synaptic delay to `dt_ms` ticks so hidden->hidden recurrence aligns with 1 raster step.
    eng.syn.rebuild_from_weights(&eng.edge_w, dt_ms as u64);

    for &(t_ms, ch) in events {
        if (ch as usize) < n_in && t_ms < duration_ms {
            eng.force_spike(ch as CellId, t_ms);
        }
    }
    eng.step_until(duration_ms + dt_ms as u64);

    let n_steps = duration_ms.div_ceil(dt_ms as u64) as usize;
    let mut eng_counts = vec![0u32; n_h];
    for sp in eng.spikes().as_slice() {
        let cid = sp.cell as usize;
        if cid >= n_in && cid < total_cells && sp.t < duration_ms + dt_ms as u64 {
            eng_counts[cid - n_in] += 1;
        }
    }
    let eng_rates: Vec<f32> = eng_counts
        .iter()
        .map(|&c| c as f32 / n_steps as f32)
        .collect();

    // 2. Rasterize identical events and run EventBpttNet forward pass.
    let mut frames = vec![0.0f32; n_steps * n_in];
    for &(t_ms, ch) in events {
        if (ch as usize) < n_in && t_ms < duration_ms {
            let step = ((t_ms / dt_ms as u64) as usize).min(n_steps - 1);
            frames[step * n_in + ch as usize] += 1.0;
        }
    }
    let sample = EventRasterSample {
        frames,
        n_steps,
        n_in,
        label: 0,
    };
    let (_, raster_rates) = net.forward_rates(&sample);

    let mut abs_sum = 0.0f32;
    let mut max_diff = 0.0f32;
    for (e, r) in eng_rates.iter().zip(&raster_rates) {
        let d = (e - r).abs();
        abs_sum += d;
        if d > max_diff {
            max_diff = d;
        }
    }
    let mean_abs_rate_diff = abs_sum / n_h as f32;
    let engine_mean_rate = eng_rates.iter().sum::<f32>() / n_h as f32;
    let raster_mean_rate = raster_rates.iter().sum::<f32>() / n_h as f32;

    CrossSubstrateParityReport {
        dt_ms,
        engine_mean_rate,
        raster_mean_rate,
        mean_abs_rate_diff,
        max_abs_rate_diff: max_diff,
        tolerance,
        passed: mean_abs_rate_diff <= tolerance,
    }
}

/// Dampened triangular surrogate gradient (Bellec et al. 2020, Nature Comms):
/// compact support prevents phantom recurrent gradient explosion across silent
/// delay intervals while preserving exact threshold sensitivity.
#[inline]
fn fast_sigmoid_grad(x: f32, beta: f32) -> f32 {
    let scaled = x.abs() * beta;
    if scaled >= 1.0 {
        0.0
    } else {
        0.3 * (1.0 - scaled)
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&z| (z - max_v).exp()).collect();
    let sum = exps.iter().sum::<f32>().max(1e-12);
    for v in &mut exps {
        *v /= sum;
    }
    exps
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

fn clip_grads(g: &mut EventBpttGrads, max_norm: f32) {
    let sq: f32 = g
        .dw_in
        .iter()
        .chain(&g.dw_rec)
        .chain(&g.db_hid)
        .chain(&g.dw_out)
        .chain(&g.db_out)
        .map(|&v| v * v)
        .sum();
    let norm = sq.sqrt();
    if norm > max_norm && norm.is_finite() {
        let s = max_norm / norm;
        for v in g
            .dw_in
            .iter_mut()
            .chain(&mut g.dw_rec)
            .chain(&mut g.db_hid)
            .chain(&mut g.dw_out)
            .chain(&mut g.db_out)
        {
            *v *= s;
        }
    }
}

fn adamw_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    weight_decay: f32,
    step: u64,
) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let t = step as i32;
    let m_corr = 1.0 - b1.powi(t);
    let v_corr = 1.0 - b2.powi(t);
    for i in 0..params.len() {
        let g = grads[i];
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        let m_hat = m[i] / m_corr;
        let v_hat = v[i] / v_corr;
        params[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * params[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_for_grad_check() -> EventRasterSample {
        let n_steps = 6;
        let n_in = 4;
        let mut rng = Rng::new(1234);
        let frames: Vec<f32> = (0..n_steps * n_in)
            .map(|_| if rng.next_f32() < 0.35 { 1.0 } else { 0.0 })
            .collect();
        EventRasterSample {
            frames,
            n_steps,
            n_in,
            label: 1,
        }
    }

    #[test]
    fn full_bptt_passes_finite_difference_gradient_check() {
        let mut cfg = EventBpttConfig::default_for(4, 5, 10.0, BpttMode::Full);
        cfg.smooth_forward = true;
        cfg.adaptive_threshold = false;
        cfg.readout_window_steps = 2;
        let sample = sample_for_grad_check();
        let net = EventBpttNet::new(cfg, 42);
        let (_, grads) = net.loss_and_grads(&sample);

        let eps = 1e-3f32;
        // Check w_in
        for idx in 0..net.w_in.len() {
            let mut p = net.clone();
            let mut m = net.clone();
            p.w_in[idx] += eps;
            m.w_in[idx] -= eps;
            let num = (p.loss_and_grads(&sample).0 - m.loss_and_grads(&sample).0) / (2.0 * eps);
            let err = (num - grads.dw_in[idx]).abs();
            assert!(
                err < 2e-3,
                "full BPTT w_in[{idx}] grad mismatch: analytic={} numeric={num}",
                grads.dw_in[idx]
            );
        }
        // Check w_rec (off-diagonal)
        for h in 0..net.cfg.n_hidden {
            for j in 0..net.cfg.n_hidden {
                if h == j {
                    continue;
                }
                let idx = h * net.cfg.n_hidden + j;
                let mut p = net.clone();
                let mut m = net.clone();
                p.w_rec[idx] += eps;
                m.w_rec[idx] -= eps;
                let num = (p.loss_and_grads(&sample).0 - m.loss_and_grads(&sample).0) / (2.0 * eps);
                let err = (num - grads.dw_rec[idx]).abs();
                assert!(
                    err < 2e-3,
                    "full BPTT w_rec[{idx}] grad mismatch: analytic={} numeric={num}",
                    grads.dw_rec[idx]
                );
            }
        }
        // Check w_out
        for idx in 0..net.w_out.len() {
            let mut p = net.clone();
            let mut m = net.clone();
            p.w_out[idx] += eps;
            m.w_out[idx] -= eps;
            let num = (p.loss_and_grads(&sample).0 - m.loss_and_grads(&sample).0) / (2.0 * eps);
            let err = (num - grads.dw_out[idx]).abs();
            assert!(
                err < 2e-3,
                "full BPTT w_out[{idx}] grad mismatch: analytic={} numeric={num}",
                grads.dw_out[idx]
            );
        }
    }

    #[test]
    fn truncated_bptt_k_passes_finite_difference_gradient_check() {
        let horizon = 3usize;
        let mut cfg = EventBpttConfig::default_for(4, 5, 10.0, BpttMode::Truncated { horizon });
        cfg.smooth_forward = true;
        cfg.adaptive_threshold = false;
        cfg.readout_window_steps = 2;
        let sample = sample_for_grad_check();
        let net = EventBpttNet::new(cfg, 77);
        let cache = net.forward_cache(&sample);
        let (_, grads) = net.loss_and_grads(&sample);

        let t_start = sample.n_steps - horizon;
        let n_h = net.cfg.n_hidden;
        // Extract detached state right after step t_start - 1.
        let mut detached_u = vec![0.0f32; n_h];
        let mut detached_s = vec![0.0f32; n_h];
        for h in 0..n_h {
            let u_pre = cache.u_pre[(t_start - 1) * n_h + h];
            let sp = cache.spikes[(t_start - 1) * n_h + h];
            detached_s[h] = sp;
            detached_u[h] = u_pre - net.cfg.theta * sp;
        }

        let eps = 1e-3f32;
        for idx in 0..net.w_in.len() {
            let mut p = net.clone();
            let mut m = net.clone();
            p.w_in[idx] += eps;
            m.w_in[idx] -= eps;
            let lp = p.loss_with_detached_prefix(&sample, &detached_u, &detached_s, t_start);
            let lm = m.loss_with_detached_prefix(&sample, &detached_u, &detached_s, t_start);
            let num = (lp - lm) / (2.0 * eps);
            let err = (num - grads.dw_in[idx]).abs();
            assert!(
                err < 2e-3,
                "truncated BPTT({horizon}) w_in[{idx}] mismatch: analytic={} numeric={num}",
                grads.dw_in[idx]
            );
        }
        for idx in 0..net.w_out.len() {
            let mut p = net.clone();
            let mut m = net.clone();
            p.w_out[idx] += eps;
            m.w_out[idx] -= eps;
            let lp = p.loss_with_detached_prefix(&sample, &detached_u, &detached_s, t_start);
            let lm = m.loss_with_detached_prefix(&sample, &detached_u, &detached_s, t_start);
            let num = (lp - lm) / (2.0 * eps);
            let err = (num - grads.dw_out[idx]).abs();
            assert!(
                err < 2e-3,
                "truncated BPTT({horizon}) w_out[{idx}] mismatch: analytic={} numeric={num}",
                grads.dw_out[idx]
            );
        }
    }

    #[test]
    fn cross_substrate_engine_and_raster_firing_rates_match_within_dt_tolerance() {
        let dt_ms = 1u32;
        let cfg = EventBpttConfig::default_for(8, 12, dt_ms as f32, BpttMode::Full);
        let net = EventBpttNet::new(cfg, 99);
        let mut rng = Rng::new(314);
        let duration_ms = 120u64;
        let mut events = Vec::new();
        for _ in 0..48 {
            let t = rng.gen_index(duration_ms as usize) as u64;
            let ch = rng.gen_index(8) as u32;
            events.push((t, ch));
        }
        events.sort_unstable();
        let report = verify_engine_raster_parity(
            &net,
            &events,
            duration_ms,
            dt_ms,
            DEFAULT_PARITY_TOLERANCE,
        );
        assert!(
            report.passed,
            "cross-substrate parity exceeded tolerance: mae={} max={} eng={} ras={} tol={}",
            report.mean_abs_rate_diff,
            report.max_abs_rate_diff,
            report.engine_mean_rate,
            report.raster_mean_rate,
            report.tolerance
        );
    }

    #[test]
    fn event_bptt_is_bit_deterministic_per_seed() {
        let cfg = EventBpttConfig::default_for(4, 6, 10.0, BpttMode::Full);
        let s1 = sample_for_grad_check();
        let mut s2 = sample_for_grad_check();
        s2.label = 0;
        let train = vec![s1.clone(), s2.clone(), s1.clone(), s2.clone()];
        let test = vec![s1, s2];

        let mut a = EventBpttNet::new(cfg.clone(), 55);
        let mut b = EventBpttNet::new(cfg, 55);
        let ra = a.train_and_evaluate(&train, &test, 77);
        let rb = b.train_and_evaluate(&train, &test, 77);
        assert_eq!(ra, rb);
    }
}
