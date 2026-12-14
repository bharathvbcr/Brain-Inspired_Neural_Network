//! Shared-forward recurrent ALIF model with matched Full BPTT, Truncated BPTT,
//! and local ALIF eligibility arms (Protocol v149, GC1-exempt).
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.** This `*_baseline.rs` module is
//! GC1-exempt and exists solely as the matched-parameter reference instrument
//! for Protocol v149 long-horizon temporal benchmarks.
//!
//! # Shared forward dynamics
//!
//! Modeled on [`crate::shd_alif`] (`W_in`, zero-diagonal `W_rec`, adaptive
//! threshold `θ_t = θ_rest + β_a · a_{t-1}`, linear readout `W_out`, `b_out`)
//! with smooth sigmoid surrogate spikes and soft reset so that exact reverse-mode
//! BPTT and chunk-detached truncated BPTT are verifiable by central finite
//! differences:
//!
//! ```text
//! q_t      = α · u_{t-1} + W_in · x_t + W_rec · s_{t-1}   (diag(W_rec) == 0)
//! θ_t      = θ_rest + β_a · a_{t-1}
//! s_t      = σ(β · (q_t − θ_t))
//! u_t      = q_t − θ_t · s_t
//! a_t      = ρ · a_{t-1} + s_t
//! ```
//!
//! Readout pools spike activity over the decision window `[T − D .. T)`:
//! `r_i = (1 / D) · Σ_{t = T - D}^{T - 1} s_{t, i}`, `logits = W_out · r + b_out`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST};

use crate::shared_bptt::{
    DenseTemporalExample, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, GRADIENT_CLIP_NORM,
};
use crate::shd_alif::{DEFAULT_BETA_A, DEFAULT_TAU_A};
use crate::shd_eprop_baseline::shd_out_scale;

/// Stable arm labels for Protocol v149.
pub const TEMPORAL_FULL_BPTT_LABEL: &str = "ALIF_FULL_BPTT";
pub const TEMPORAL_TBPTT_LABEL: &str = "ALIF_TRUNCATED_BPTT";
pub const TEMPORAL_ONLINE_BPTT_LABEL: &str = "ALIF_ONLINE_BPTT_K1";
pub const TEMPORAL_LOCAL_EPROP_LABEL: &str = "ALIF_LOCAL_EPROP";
pub const TEMPORAL_LOCAL_DFA_LABEL: &str = "ALIF_LOCAL_DFA";
pub const TEMPORAL_LOCAL_BROADCAST_LABEL: &str = "ALIF_LOCAL_BROADCAST_PM1";

/// Configuration for the shared recurrent ALIF network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentAlifConfig {
    pub n_in: usize,
    pub hidden: usize,
    pub n_classes: usize,
    pub tau_m: f32,
    pub tau_a: f32,
    pub beta_a: f32,
    pub threshold: f32,
    pub surrogate_beta: f32,
    /// Number of trailing timesteps pooled into the linear readout.
    pub decision_duration: usize,
}

impl RecurrentAlifConfig {
    pub fn new(n_in: usize, hidden: usize, n_classes: usize, decision_duration: usize) -> Self {
        Self {
            n_in,
            hidden,
            n_classes,
            tau_m: DEFAULT_TAU_M,
            tau_a: DEFAULT_TAU_A,
            beta_a: DEFAULT_BETA_A,
            threshold: THETA_REST,
            surrogate_beta: 5.0,
            decision_duration,
        }
    }

    pub fn with_adaptation(mut self, tau_a: f32, beta_a: f32) -> Self {
        self.tau_a = tau_a;
        self.beta_a = beta_a;
        self
    }

    pub fn with_tau_m(mut self, tau_m: f32) -> Self {
        self.tau_m = tau_m;
        self
    }
}

/// Training arm selector for parameter-matched comparisons on one cloned network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalTrainingArm {
    /// Exact reverse-mode BPTT across the full sequence.
    FullBptt,
    /// Truncated (or online when `k == 1`) reverse-mode BPTT with window `k`.
    TruncatedBptt { k: usize },
    /// Forward-only ALIF eligibility traces × transported readout error (e-prop).
    LocalEprop,
    /// Forward-only ALIF eligibility traces × frozen scale-matched random feedback.
    LocalDfa,
    /// Forward-only ALIF eligibility traces × scalar ±1 reward broadcast.
    LocalBroadcastPm1,
}

impl TemporalTrainingArm {
    pub fn label(self) -> String {
        match self {
            TemporalTrainingArm::FullBptt => TEMPORAL_FULL_BPTT_LABEL.to_string(),
            TemporalTrainingArm::TruncatedBptt { k: 1 } => TEMPORAL_ONLINE_BPTT_LABEL.to_string(),
            TemporalTrainingArm::TruncatedBptt { k } => format!("{TEMPORAL_TBPTT_LABEL}_K{k}"),
            TemporalTrainingArm::LocalEprop => TEMPORAL_LOCAL_EPROP_LABEL.to_string(),
            TemporalTrainingArm::LocalDfa => TEMPORAL_LOCAL_DFA_LABEL.to_string(),
            TemporalTrainingArm::LocalBroadcastPm1 => TEMPORAL_LOCAL_BROADCAST_LABEL.to_string(),
        }
    }

    pub const fn is_gradient_baseline(self) -> bool {
        matches!(
            self,
            TemporalTrainingArm::FullBptt | TemporalTrainingArm::TruncatedBptt { .. }
        )
    }
}

/// Shared recurrent ALIF network cloned across local and gradient arms.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentAlifNet {
    cfg: RecurrentAlifConfig,
    alpha: f32,
    rho: f32,
    /// `[hidden × n_in]`
    pub w_in: Vec<f32>,
    /// `[hidden × hidden]`, strictly zero diagonal.
    pub w_rec: Vec<f32>,
    /// `[n_classes × hidden]`
    pub w_out: Vec<f32>,
    /// `[n_classes]`
    pub b_out: Vec<f32>,
}

/// Label-independent forward pass output.
#[derive(Clone, Debug, PartialEq)]
pub struct AlifForwardOutput {
    pub logits: Vec<f32>,
    pub prediction: u32,
    pub readout_rates: Vec<f32>,
    /// Mean spike activity per neuron per timestep in `[0, 1]` (GC7).
    pub activity_sparsity: f32,
    cache: AlifForwardCache,
}

#[derive(Clone, Debug, PartialEq)]
struct AlifForwardCache {
    timesteps: usize,
    readout_start: usize,
    readout_len: usize,
    /// All `[timesteps × hidden]`
    theta: Vec<f32>,
    s: Vec<f32>,
    u: Vec<f32>,
    a: Vec<f32>,
}

/// Parameter-matched gradients for [`RecurrentAlifNet`].
#[derive(Clone, Debug, PartialEq)]
pub struct AlifGradients {
    pub w_in: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

impl AlifGradients {
    pub fn zeros(net: &RecurrentAlifNet) -> Self {
        Self {
            w_in: vec![0.0; net.w_in.len()],
            w_rec: vec![0.0; net.w_rec.len()],
            w_out: vec![0.0; net.w_out.len()],
            b_out: vec![0.0; net.b_out.len()],
        }
    }

    fn iter_values(&self) -> impl Iterator<Item = f32> + '_ {
        self.w_in
            .iter()
            .chain(&self.w_rec)
            .chain(&self.w_out)
            .chain(&self.b_out)
            .copied()
    }

    /// Global L2 norm with conditional f64 widening on overflow.
    pub fn global_norm(&self) -> f32 {
        let mut sum = 0.0f32;
        for v in self.iter_values() {
            sum += v * v;
        }
        if sum.is_finite() {
            return sum.sqrt();
        }
        let mut wide = 0.0f64;
        for v in self.iter_values() {
            let w = f64::from(v);
            wide += w * w;
        }
        wide.sqrt() as f32
    }

    pub fn scale(&mut self, factor: f32) {
        for v in self
            .w_in
            .iter_mut()
            .chain(&mut self.w_rec)
            .chain(&mut self.w_out)
            .chain(&mut self.b_out)
        {
            *v *= factor;
        }
    }

    pub fn all_finite(&self) -> bool {
        self.iter_values().all(|v| v.is_finite())
    }
}

/// Deterministic Adam optimizer with global L2 norm clipping.
#[derive(Clone, Debug)]
pub struct AlifAdam {
    lr: f32,
    clip_norm: f32,
    step: u32,
    m_in: Vec<f32>,
    v_in: Vec<f32>,
    m_rec: Vec<f32>,
    v_rec: Vec<f32>,
    m_out: Vec<f32>,
    v_out: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl AlifAdam {
    pub fn new(net: &RecurrentAlifNet, lr: f32, clip_norm: f32) -> Self {
        assert!(lr > 0.0 && lr.is_finite());
        assert!(clip_norm > 0.0 && clip_norm.is_finite());
        Self {
            lr,
            clip_norm,
            step: 0,
            m_in: vec![0.0; net.w_in.len()],
            v_in: vec![0.0; net.w_in.len()],
            m_rec: vec![0.0; net.w_rec.len()],
            v_rec: vec![0.0; net.w_rec.len()],
            m_out: vec![0.0; net.w_out.len()],
            v_out: vec![0.0; net.w_out.len()],
            m_b: vec![0.0; net.b_out.len()],
            v_b: vec![0.0; net.b_out.len()],
        }
    }

    /// Apply one deterministic Adam step with global norm clipping and
    /// zero-diagonal enforcement on `w_rec`.
    pub fn update(&mut self, net: &mut RecurrentAlifNet, grads: &mut AlifGradients) {
        if !grads.all_finite() {
            return;
        }
        let norm = grads.global_norm();
        if norm > self.clip_norm && norm.is_finite() {
            grads.scale(self.clip_norm / norm);
        }
        self.step = self.step.saturating_add(1);
        let bc1 = 1.0 - ADAM_BETA1.powi(self.step as i32);
        let bc2 = 1.0 - ADAM_BETA2.powi(self.step as i32);
        let lr = self.lr;

        adam_group(
            &mut net.w_in,
            &grads.w_in,
            &mut self.m_in,
            &mut self.v_in,
            lr,
            bc1,
            bc2,
        );
        adam_group(
            &mut net.w_rec,
            &grads.w_rec,
            &mut self.m_rec,
            &mut self.v_rec,
            lr,
            bc1,
            bc2,
        );
        adam_group(
            &mut net.w_out,
            &grads.w_out,
            &mut self.m_out,
            &mut self.v_out,
            lr,
            bc1,
            bc2,
        );
        adam_group(
            &mut net.b_out,
            &grads.b_out,
            &mut self.m_b,
            &mut self.v_b,
            lr,
            bc1,
            bc2,
        );
        net.enforce_zero_diagonal();
    }
}

fn adam_group(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    bc1: f32,
    bc2: f32,
) {
    for i in 0..params.len() {
        let g = grads[i];
        m[i] = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * g;
        v[i] = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        params[i] -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
    }
}

/// Evaluation metrics returned for any trained arm.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalEvalReport {
    pub accuracy: f32,
    pub loss: f32,
    pub activity_sparsity: f32,
    pub predictions: Vec<u32>,
    pub readout_states: Vec<Vec<f32>>,
}

impl RecurrentAlifNet {
    /// Deterministic initialization using `binn_core::Rng` (ChaCha12).
    pub fn new(cfg: RecurrentAlifConfig, seed: u64) -> Self {
        assert!(cfg.n_in >= 1 && cfg.hidden >= 1 && cfg.n_classes >= 2);
        assert!(cfg.tau_m > 0.0 && cfg.tau_a > 0.0 && cfg.surrogate_beta > 0.0);
        assert!(cfg.decision_duration >= 1);

        let mut rng = Rng::new(seed ^ 0xA11F_0149_0000_00F1);
        let in_scale = 0.6f32 / (cfg.n_in as f32).sqrt();
        let rec_scale = 0.35f32 / (cfg.hidden as f32).sqrt();
        let out_scale = shd_out_scale(cfg.hidden);

        let w_in = (0..cfg.hidden * cfg.n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let mut w_rec = vec![0.0f32; cfg.hidden * cfg.hidden];
        for i in 0..cfg.hidden {
            for k in 0..cfg.hidden {
                if i != k {
                    w_rec[i * cfg.hidden + k] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
                }
            }
        }
        let w_out = (0..cfg.n_classes * cfg.hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        Self {
            cfg,
            alpha: (-1.0f32 / cfg.tau_m).exp(),
            rho: (-1.0f32 / cfg.tau_a).exp(),
            w_in,
            w_rec,
            w_out,
            b_out: vec![0.0; cfg.n_classes],
        }
    }

    pub const fn config(&self) -> RecurrentAlifConfig {
        self.cfg
    }

    /// Exact trainable parameter count (excluding the fixed zero diagonal of `w_rec`).
    pub fn parameter_count(&self) -> usize {
        self.w_in.len()
            + (self.cfg.hidden * self.cfg.hidden - self.cfg.hidden)
            + self.w_out.len()
            + self.b_out.len()
    }

    /// Enforce `w_rec[i, i] == 0.0` for all hidden units.
    pub fn enforce_zero_diagonal(&mut self) {
        let h = self.cfg.hidden;
        for i in 0..h {
            self.w_rec[i * h + i] = 0.0;
        }
    }

    /// Check that `w_rec` diagonal is identically zero.
    pub fn has_zero_diagonal(&self) -> bool {
        let h = self.cfg.hidden;
        (0..h).all(|i| self.w_rec[i * h + i] == 0.0)
    }

    /// Stable FNV-1a parameter fingerprint.
    pub fn parameter_fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &v in self
            .w_in
            .iter()
            .chain(&self.w_rec)
            .chain(&self.w_out)
            .chain(&self.b_out)
        {
            hash ^= v.to_bits() as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }

    /// Label-independent recurrent ALIF forward pass shared across all arms.
    pub fn forward(&self, example: &DenseTemporalExample) -> AlifForwardOutput {
        assert_eq!(example.n_in, self.cfg.n_in, "example n_in mismatch");
        assert!(example.timesteps >= 1, "example timesteps must be >= 1");
        assert_eq!(example.frames.len(), example.timesteps * example.n_in);

        let h = self.cfg.hidden;
        let n_in = self.cfg.n_in;
        let t_len = example.timesteps;
        let readout_len = self.cfg.decision_duration.min(t_len);
        let readout_start = t_len - readout_len;

        let mut theta = vec![0.0f32; t_len * h];
        let mut s = vec![0.0f32; t_len * h];
        let mut u = vec![0.0f32; t_len * h];
        let mut a = vec![0.0f32; t_len * h];
        let mut total_spikes = 0.0f32;

        for t in 0..t_len {
            let x_row = &example.frames[t * n_in..(t + 1) * n_in];
            for i in 0..h {
                let u_prev = if t == 0 { 0.0 } else { u[(t - 1) * h + i] };
                let a_prev = if t == 0 { 0.0 } else { a[(t - 1) * h + i] };

                let mut cur = 0.0f32;
                let in_off = i * n_in;
                for j in 0..n_in {
                    let xj = x_row[j];
                    if xj != 0.0 {
                        cur += self.w_in[in_off + j] * xj;
                    }
                }
                if t > 0 {
                    let rec_off = i * h;
                    let s_prev_row = &s[(t - 1) * h..t * h];
                    for k in 0..h {
                        if k != i {
                            cur += self.w_rec[rec_off + k] * s_prev_row[k];
                        }
                    }
                }

                let q = self.alpha * u_prev + cur;
                let th = self.cfg.threshold + self.cfg.beta_a * a_prev;
                let sp = sigmoid(self.cfg.surrogate_beta * (q - th));
                let u_next = q - th * sp;
                let a_next = self.rho * a_prev + sp;

                let idx = t * h + i;
                theta[idx] = th;
                s[idx] = sp;
                u[idx] = u_next;
                a[idx] = a_next;
                total_spikes += sp;
            }
        }

        let mut readout_rates = vec![0.0f32; h];
        let inv_r = 1.0 / readout_len as f32;
        for t in readout_start..t_len {
            let s_row = &s[t * h..(t + 1) * h];
            for i in 0..h {
                readout_rates[i] += s_row[i] * inv_r;
            }
        }

        let mut logits = self.b_out.clone();
        for c in 0..self.cfg.n_classes {
            let row = &self.w_out[c * h..(c + 1) * h];
            let mut acc = logits[c];
            for i in 0..h {
                acc += row[i] * readout_rates[i];
            }
            logits[c] = acc;
        }

        let activity_sparsity = total_spikes / (h * t_len) as f32;
        AlifForwardOutput {
            prediction: argmax(&logits) as u32,
            logits,
            readout_rates,
            activity_sparsity,
            cache: AlifForwardCache {
                timesteps: t_len,
                readout_start,
                readout_len,
                theta,
                s,
                u,
                a,
            },
        }
    }

    /// Cross-entropy loss for one example.
    pub fn loss(&self, example: &DenseTemporalExample) -> f32 {
        let out = self.forward(example);
        cross_entropy(&out.logits, example.label as usize)
    }

    /// Exact reverse-mode Full BPTT (`truncation_k = None`) or Truncated/Online
    /// BPTT (`truncation_k = Some(k)`, detaching recurrent states when
    /// `(T - t) % k == 0`).
    pub fn loss_and_gradients(
        &self,
        example: &DenseTemporalExample,
        truncation_k: Option<usize>,
    ) -> (f32, AlifGradients) {
        if let Some(k) = truncation_k {
            assert!(k >= 1, "truncation window k must be >= 1");
        }
        let fwd = self.forward(example);
        let loss = cross_entropy(&fwd.logits, example.label as usize);
        let mut grads = AlifGradients::zeros(self);

        let h = self.cfg.hidden;
        let n_in = self.cfg.n_in;
        let t_len = fwd.cache.timesteps;

        let mut delta = softmax(&fwd.logits);
        delta[example.label as usize] -= 1.0;

        for c in 0..self.cfg.n_classes {
            grads.b_out[c] = delta[c];
            let row = &mut grads.w_out[c * h..(c + 1) * h];
            for i in 0..h {
                row[i] = delta[c] * fwd.readout_rates[i];
            }
        }

        let mut d_rate = vec![0.0f32; h];
        for i in 0..h {
            let mut acc = 0.0f32;
            for c in 0..self.cfg.n_classes {
                acc += self.w_out[c * h + i] * delta[c];
            }
            d_rate[i] = acc;
        }

        let inv_r = 1.0 / fwd.cache.readout_len as f32;
        let mut du_next = vec![0.0f32; h];
        let mut da_next = vec![0.0f32; h];
        let mut ds_next = vec![0.0f32; h];
        let mut du_prev = vec![0.0f32; h];
        let mut da_prev = vec![0.0f32; h];
        let mut ds_prev = vec![0.0f32; h];

        for t in (0..t_len).rev() {
            du_prev.fill(0.0);
            da_prev.fill(0.0);
            ds_prev.fill(0.0);

            let x_row = &example.frames[t * n_in..(t + 1) * n_in];
            let in_readout = t >= fwd.cache.readout_start;

            for i in 0..h {
                let idx = t * h + i;
                let sp = fwd.cache.s[idx];
                let th = fwd.cache.theta[idx];
                let psi = self.cfg.surrogate_beta * sp * (1.0 - sp);

                let mut ds = ds_next[i] + da_next[i];
                if in_readout {
                    ds += d_rate[i] * inv_r;
                }
                let du = du_next[i];
                let dq_from_u = du;
                ds -= th * du;
                let dtheta_from_u = -sp * du;

                let dq = dq_from_u + ds * psi;
                let dtheta = dtheta_from_u - ds * psi;

                du_prev[i] = self.alpha * dq;
                da_prev[i] = self.rho * da_next[i] + self.cfg.beta_a * dtheta;

                let in_off = i * n_in;
                for j in 0..n_in {
                    let xj = x_row[j];
                    if xj != 0.0 {
                        grads.w_in[in_off + j] += dq * xj;
                    }
                }
                if t > 0 {
                    let rec_off = i * h;
                    let s_prev_row = &fwd.cache.s[(t - 1) * h..t * h];
                    for k in 0..h {
                        if k != i {
                            grads.w_rec[rec_off + k] += dq * s_prev_row[k];
                            ds_prev[k] += self.w_rec[rec_off + k] * dq;
                        }
                    }
                }
            }

            // Truncated BPTT boundary detachment aligned from the end of the
            // sequence so the final chunk always spans exact length `k`.
            let detach = truncation_k.is_some_and(|k| t > 0 && (t_len - t).is_multiple_of(k));
            if detach {
                du_next.fill(0.0);
                da_next.fill(0.0);
                ds_next.fill(0.0);
            } else {
                std::mem::swap(&mut du_next, &mut du_prev);
                std::mem::swap(&mut da_next, &mut da_prev);
                std::mem::swap(&mut ds_next, &mut ds_prev);
            }
        }

        // Guarantee zero diagonal on recurrent gradient.
        for i in 0..h {
            grads.w_rec[i * h + i] = 0.0;
        }
        (loss, grads)
    }

    /// Forward-only local ALIF eligibility gradients (no backward unroll).
    ///
    /// Uses the two-state ALIF eligibility trace from [`crate::shd_alif`]:
    /// `ε_v ← α·ε_v + pre`, `ε_a ← ψ·ε_v + (ρ − ψ·β_a)·ε_a`,
    /// `e_t = ψ·(ε_v − β_a·ε_a)`, pooled over the decision window and
    /// multiplied by the arm's local learning signal.
    pub fn local_eligibility_gradients(
        &self,
        example: &DenseTemporalExample,
        arm: TemporalTrainingArm,
        dfa_feedback: Option<&[f32]>,
    ) -> (f32, AlifGradients) {
        let fwd = self.forward(example);
        let loss = cross_entropy(&fwd.logits, example.label as usize);
        let mut grads = AlifGradients::zeros(self);

        let h = self.cfg.hidden;
        let n_in = self.cfg.n_in;
        let t_len = fwd.cache.timesteps;

        let mut delta = softmax(&fwd.logits);
        delta[example.label as usize] -= 1.0;

        for c in 0..self.cfg.n_classes {
            grads.b_out[c] = delta[c];
            let row = &mut grads.w_out[c * h..(c + 1) * h];
            for i in 0..h {
                row[i] = delta[c] * fwd.readout_rates[i];
            }
        }

        // Local learning signal per hidden unit.
        let mut learning_signal = vec![0.0f32; h];
        match arm {
            TemporalTrainingArm::LocalEprop => {
                for i in 0..h {
                    let mut acc = 0.0f32;
                    for c in 0..self.cfg.n_classes {
                        acc += self.w_out[c * h + i] * delta[c];
                    }
                    learning_signal[i] = acc;
                }
            }
            TemporalTrainingArm::LocalDfa => {
                let fb = dfa_feedback.expect("LocalDfa requires feedback matrix");
                assert_eq!(fb.len(), self.cfg.n_classes * h);
                for i in 0..h {
                    let mut acc = 0.0f32;
                    for c in 0..self.cfg.n_classes {
                        acc += fb[c * h + i] * delta[c];
                    }
                    learning_signal[i] = acc;
                }
            }
            TemporalTrainingArm::LocalBroadcastPm1 => {
                let reward = if fwd.prediction == example.label {
                    -1.0f32
                } else {
                    1.0f32
                };
                let scale = shd_out_scale(h);
                learning_signal.fill(reward * scale);
            }
            _ => panic!("local_eligibility_gradients called with non-local arm {arm:?}"),
        }

        // Forward-only two-state ALIF eligibility traces (O(1) in time).
        let mut eps_v_in = vec![0.0f32; n_in];
        let mut eps_a_in = vec![0.0f32; h * n_in];
        let mut eps_v_rec = vec![0.0f32; h];
        let mut eps_a_rec = vec![0.0f32; h * h];
        let inv_r = 1.0 / fwd.cache.readout_len as f32;

        for t in 0..t_len {
            let x_row = &example.frames[t * n_in..(t + 1) * n_in];
            for j in 0..n_in {
                eps_v_in[j] = self.alpha * eps_v_in[j] + x_row[j];
            }
            if t > 0 {
                let s_prev = &fwd.cache.s[(t - 1) * h..t * h];
                for k in 0..h {
                    eps_v_rec[k] = self.alpha * eps_v_rec[k] + s_prev[k];
                }
            }

            let in_readout = t >= fwd.cache.readout_start;
            for i in 0..h {
                let sp = fwd.cache.s[t * h + i];
                let psi = self.cfg.surrogate_beta * sp * (1.0 - sp);
                let decay_a = self.rho - psi * self.cfg.beta_a;
                let ls = learning_signal[i] * inv_r;

                let in_off = i * n_in;
                for j in 0..n_in {
                    let ev = eps_v_in[j];
                    let ea_next = psi * ev + decay_a * eps_a_in[in_off + j];
                    eps_a_in[in_off + j] = ea_next;
                    if in_readout {
                        let e_ij = psi * (ev - self.cfg.beta_a * ea_next);
                        grads.w_in[in_off + j] += ls * e_ij;
                    }
                }

                let rec_off = i * h;
                for k in 0..h {
                    if k == i {
                        continue;
                    }
                    let ev = eps_v_rec[k];
                    let ea_next = psi * ev + decay_a * eps_a_rec[rec_off + k];
                    eps_a_rec[rec_off + k] = ea_next;
                    if in_readout {
                        let e_ik = psi * (ev - self.cfg.beta_a * ea_next);
                        grads.w_rec[rec_off + k] += ls * e_ik;
                    }
                }
            }
        }

        (loss, grads)
    }

    /// Evaluate accuracy, mean cross-entropy loss, mean `activity_sparsity`,
    /// predictions, and pre-readout states on `examples` without mutating weights.
    pub fn evaluate(&self, examples: &[DenseTemporalExample]) -> TemporalEvalReport {
        assert!(!examples.is_empty());
        let mut correct = 0usize;
        let mut total_loss = 0.0f32;
        let mut total_sparsity = 0.0f32;
        let mut predictions = Vec::with_capacity(examples.len());
        let mut readout_states = Vec::with_capacity(examples.len());

        for ex in examples {
            let fwd = self.forward(ex);
            correct += usize::from(fwd.prediction == ex.label);
            total_loss += cross_entropy(&fwd.logits, ex.label as usize);
            total_sparsity += fwd.activity_sparsity;
            predictions.push(fwd.prediction);
            readout_states.push(fwd.readout_rates);
        }

        let n = examples.len() as f32;
        TemporalEvalReport {
            accuracy: correct as f32 / n,
            loss: total_loss / n,
            activity_sparsity: total_sparsity / n,
            predictions,
            readout_states,
        }
    }
}

/// Draw a frozen scale-matched random feedback matrix `[n_classes × hidden]`
/// for [`TemporalTrainingArm::LocalDfa`].
pub fn build_dfa_feedback(net: &RecurrentAlifNet, seed: u64) -> Vec<f32> {
    let cfg = net.config();
    let mut rng = Rng::new(seed ^ 0xDFA0_0149_0000_0001);
    let scale = shd_out_scale(cfg.hidden);
    (0..cfg.n_classes * cfg.hidden)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

/// Train a cloned [`RecurrentAlifNet`] under the specified arm with matched
/// deterministic Adam optimizer, global norm clipping, and compute budget.
pub fn train_temporal_arm(
    net: &mut RecurrentAlifNet,
    arm: TemporalTrainingArm,
    train: &[DenseTemporalExample],
    epochs: usize,
    lr: f32,
    seed: u64,
) {
    assert!(!train.is_empty());
    let mut adam = AlifAdam::new(net, lr, GRADIENT_CLIP_NORM);
    let dfa_fb = match arm {
        TemporalTrainingArm::LocalDfa => Some(build_dfa_feedback(net, seed)),
        _ => None,
    };

    for _ in 0..epochs {
        for ex in train {
            let (_, mut grads) = match arm {
                TemporalTrainingArm::FullBptt => net.loss_and_gradients(ex, None),
                TemporalTrainingArm::TruncatedBptt { k } => net.loss_and_gradients(ex, Some(k)),
                TemporalTrainingArm::LocalEprop
                | TemporalTrainingArm::LocalDfa
                | TemporalTrainingArm::LocalBroadcastPm1 => {
                    net.local_eligibility_gradients(ex, arm, dfa_fb.as_deref())
                }
            };
            adam.update(net, &mut grads);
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

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for v in &mut exps {
        *v /= sum;
    }
    exps
}

fn cross_entropy(logits: &[f32], label: usize) -> f32 {
    let probs = softmax(logits);
    -probs[label].max(1e-12).ln()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_example(n_in: usize, timesteps: usize, seed: u64) -> DenseTemporalExample {
        let mut rng = Rng::new(seed);
        let frames = (0..timesteps * n_in)
            .map(|_| if rng.next_f32() < 0.35 { 1.0 } else { 0.0 })
            .collect();
        DenseTemporalExample {
            frames,
            timesteps,
            n_in,
            label: 1,
        }
    }

    #[test]
    fn full_bptt_matches_central_finite_differences() {
        let cfg = RecurrentAlifConfig::new(4, 5, 2, 3);
        let net = RecurrentAlifNet::new(cfg, 0x149_FD01);
        let ex = synthetic_example(4, 10, 0x149_FD02);

        let (_, grads) = net.loss_and_gradients(&ex, None);
        let eps = 1e-3f32;
        let tol = 3e-3f32;

        // Check w_in
        for idx in 0..net.w_in.len() {
            let mut plus = net.clone();
            let mut minus = net.clone();
            plus.w_in[idx] += eps;
            minus.w_in[idx] -= eps;
            let fd = (plus.loss(&ex) - minus.loss(&ex)) / (2.0 * eps);
            assert!(
                (grads.w_in[idx] - fd).abs() < tol,
                "w_in[{idx}] analytic={} fd={fd}",
                grads.w_in[idx]
            );
        }

        // Check w_rec (off-diagonal) and zero diagonal
        let h = cfg.hidden;
        for i in 0..h {
            assert_eq!(grads.w_rec[i * h + i], 0.0);
            for k in 0..h {
                if i == k {
                    continue;
                }
                let idx = i * h + k;
                let mut plus = net.clone();
                let mut minus = net.clone();
                plus.w_rec[idx] += eps;
                minus.w_rec[idx] -= eps;
                let fd = (plus.loss(&ex) - minus.loss(&ex)) / (2.0 * eps);
                assert!(
                    (grads.w_rec[idx] - fd).abs() < tol,
                    "w_rec[{i},{k}] analytic={} fd={fd}",
                    grads.w_rec[idx]
                );
            }
        }

        // Check w_out and b_out
        for idx in 0..net.w_out.len() {
            let mut plus = net.clone();
            let mut minus = net.clone();
            plus.w_out[idx] += eps;
            minus.w_out[idx] -= eps;
            let fd = (plus.loss(&ex) - minus.loss(&ex)) / (2.0 * eps);
            assert!(
                (grads.w_out[idx] - fd).abs() < tol,
                "w_out[{idx}] analytic={} fd={fd}",
                grads.w_out[idx]
            );
        }
        for idx in 0..net.b_out.len() {
            let mut plus = net.clone();
            let mut minus = net.clone();
            plus.b_out[idx] += eps;
            minus.b_out[idx] -= eps;
            let fd = (plus.loss(&ex) - minus.loss(&ex)) / (2.0 * eps);
            assert!(
                (grads.b_out[idx] - fd).abs() < tol,
                "b_out[{idx}] analytic={} fd={fd}",
                grads.b_out[idx]
            );
        }
    }

    /// Helper: compute loss when a parameter perturbation is applied ONLY inside
    /// the final chunk `[T - k .. T)` while holding earlier states `(u, a, s)`
    /// fixed at `t = T - k - 1`. That is the exact mathematical definition of
    /// truncated BPTT with window `k` when the loss depends only on the final
    /// decision window `D <= k`.
    fn final_chunk_loss(
        base: &RecurrentAlifNet,
        perturbed: &RecurrentAlifNet,
        ex: &DenseTemporalExample,
        k: usize,
    ) -> f32 {
        let fwd_base = base.forward(ex);
        let h = base.cfg.hidden;
        let n_in = base.cfg.n_in;
        let t_len = ex.timesteps;
        let chunk_start = t_len.saturating_sub(k);
        let readout_len = base.cfg.decision_duration.min(t_len);
        let readout_start = t_len - readout_len;

        let mut u = vec![0.0f32; h];
        let mut a = vec![0.0f32; h];
        let mut s_prev = vec![0.0f32; h];
        if chunk_start > 0 {
            let p = chunk_start - 1;
            u.copy_from_slice(&fwd_base.cache.u[p * h..(p + 1) * h]);
            a.copy_from_slice(&fwd_base.cache.a[p * h..(p + 1) * h]);
            s_prev.copy_from_slice(&fwd_base.cache.s[p * h..(p + 1) * h]);
        }

        let mut readout_rates = vec![0.0f32; h];
        let inv_r = 1.0 / readout_len as f32;
        for t in readout_start..chunk_start {
            for i in 0..h {
                readout_rates[i] += fwd_base.cache.s[t * h + i] * inv_r;
            }
        }

        let mut s_now = vec![0.0f32; h];
        for t in chunk_start..t_len {
            let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
            for i in 0..h {
                let mut cur = 0.0f32;
                for j in 0..n_in {
                    cur += perturbed.w_in[i * n_in + j] * x_row[j];
                }
                if t > 0 {
                    for m in 0..h {
                        if m != i {
                            cur += perturbed.w_rec[i * h + m] * s_prev[m];
                        }
                    }
                }
                let q = perturbed.alpha * u[i] + cur;
                let th = perturbed.cfg.threshold + perturbed.cfg.beta_a * a[i];
                let sp = sigmoid(perturbed.cfg.surrogate_beta * (q - th));
                u[i] = q - th * sp;
                a[i] = perturbed.rho * a[i] + sp;
                s_now[i] = sp;
                if t >= readout_start {
                    readout_rates[i] += sp * inv_r;
                }
            }
            s_prev.copy_from_slice(&s_now);
        }

        let mut logits = perturbed.b_out.clone();
        for c in 0..perturbed.cfg.n_classes {
            for i in 0..h {
                logits[c] += perturbed.w_out[c * h + i] * readout_rates[i];
            }
        }
        cross_entropy(&logits, ex.label as usize)
    }

    #[test]
    fn truncated_bptt_matches_chunk_finite_differences_and_full_bptt_when_k_ge_t() {
        let cfg = RecurrentAlifConfig::new(4, 5, 2, 1);
        let net = RecurrentAlifNet::new(cfg, 0x149_7B01);
        let ex = synthetic_example(4, 10, 0x149_7B02);

        // When k >= T, truncated BPTT must be bit-identical to Full BPTT.
        let (loss_full, grad_full) = net.loss_and_gradients(&ex, None);
        let (loss_k10, grad_k10) = net.loss_and_gradients(&ex, Some(10));
        let (loss_k16, grad_k16) = net.loss_and_gradients(&ex, Some(16));
        assert_eq!(loss_full.to_bits(), loss_k10.to_bits());
        assert_eq!(grad_full, grad_k10);
        assert_eq!(loss_full.to_bits(), loss_k16.to_bits());
        assert_eq!(grad_full, grad_k16);

        // For k = 1 (online BPTT) and k = 4 (truncated BPTT), verify against
        // chunk-detached central finite differences.
        let eps = 1e-3f32;
        let tol = 3e-3f32;
        for k in [1usize, 4usize] {
            let (_, grads) = net.loss_and_gradients(&ex, Some(k));
            for idx in 0..net.w_in.len() {
                let mut plus = net.clone();
                let mut minus = net.clone();
                plus.w_in[idx] += eps;
                minus.w_in[idx] -= eps;
                let fd = (final_chunk_loss(&net, &plus, &ex, k)
                    - final_chunk_loss(&net, &minus, &ex, k))
                    / (2.0 * eps);
                assert!(
                    (grads.w_in[idx] - fd).abs() < tol,
                    "k={k} w_in[{idx}] analytic={} fd={fd}",
                    grads.w_in[idx]
                );
            }
            let h = cfg.hidden;
            for i in 0..h {
                for m in 0..h {
                    if i == m {
                        continue;
                    }
                    let idx = i * h + m;
                    let mut plus = net.clone();
                    let mut minus = net.clone();
                    plus.w_rec[idx] += eps;
                    minus.w_rec[idx] -= eps;
                    let fd = (final_chunk_loss(&net, &plus, &ex, k)
                        - final_chunk_loss(&net, &minus, &ex, k))
                        / (2.0 * eps);
                    assert!(
                        (grads.w_rec[idx] - fd).abs() < tol,
                        "k={k} w_rec[{i},{m}] analytic={} fd={fd}",
                        grads.w_rec[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn shared_forward_clone_parity_and_seed_determinism() {
        let cfg = RecurrentAlifConfig::new(8, 12, 2, 4);
        let initial = RecurrentAlifNet::new(cfg, 0x149_C10E);
        assert!(initial.has_zero_diagonal());

        let ex = synthetic_example(8, 16, 0x149_C10F);
        let mut local = initial.clone();
        let mut tbptt = initial.clone();
        let mut bptt = initial.clone();

        // Exact parameter count & bit-identical forward parity prior to training.
        assert_eq!(local.parameter_count(), tbptt.parameter_count());
        assert_eq!(local.parameter_count(), bptt.parameter_count());
        assert_eq!(local.forward(&ex), tbptt.forward(&ex));
        assert_eq!(local.forward(&ex), bptt.forward(&ex));

        let train = vec![
            synthetic_example(8, 16, 10),
            synthetic_example(8, 16, 11),
            synthetic_example(8, 16, 12),
            synthetic_example(8, 16, 13),
        ];

        train_temporal_arm(
            &mut local,
            TemporalTrainingArm::LocalEprop,
            &train,
            2,
            1e-3,
            77,
        );
        train_temporal_arm(
            &mut tbptt,
            TemporalTrainingArm::TruncatedBptt { k: 8 },
            &train,
            2,
            1e-3,
            77,
        );
        train_temporal_arm(
            &mut bptt,
            TemporalTrainingArm::FullBptt,
            &train,
            2,
            1e-3,
            77,
        );

        assert!(local.has_zero_diagonal());
        assert!(tbptt.has_zero_diagonal());
        assert!(bptt.has_zero_diagonal());

        // Bit-exact replay on repeated runs with the same seed.
        let mut bptt_replay = initial.clone();
        train_temporal_arm(
            &mut bptt_replay,
            TemporalTrainingArm::FullBptt,
            &train,
            2,
            1e-3,
            77,
        );
        assert_eq!(
            bptt.parameter_fingerprint(),
            bptt_replay.parameter_fingerprint()
        );
        assert_eq!(bptt.evaluate(&train), bptt_replay.evaluate(&train));
    }
}
