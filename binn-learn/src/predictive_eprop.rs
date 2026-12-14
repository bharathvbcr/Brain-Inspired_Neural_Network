//! Predictive E-prop on recurrent adaptive-threshold LIF (`rec+alif`) networks.
//!
//! # Mechanism
//!
//! Each recurrent ALIF neuron maintains the exact two-state eligibility traces
//! (`eps_v_in`, `eps_a_in`, `eps_v_rec`, `eps_a_rec`, `e_in`, `e_rec`) matching
//! [`crate::shd_alif::ShdAlifArch`], together with a strictly local presynaptic
//! trace prediction `u_pred_i(t)` built from the neuron's own incoming
//! recurrent weights and presynaptic voltage traces (`eps_v_rec`).
//!
//! * **Zero transported readout weights:** hidden-layer plasticity is driven
//!   purely by the local prediction error `err_i(t) = s_i(t) - sigmoid(u_pred_i(t))`
//!   (modulated optionally by a global scalar surprise gate when enabled, never
//!   by `wout^T`). The readout `(wout, bout)` is trained by its own local
//!   one-layer cross-entropy error.
//! * **O(1) temporal memory:** all workspace buffers are sized strictly by
//!   `(hidden, n_in, n_classes)` and never allocate any `T`-length history tape.
//! * **GC1/GC3/GC6 compliant:** zero `unsafe`, zero dense-framework deps,
//!   deterministic under [`binn_core::Rng`].

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::shd_alif::{AlifEval, DEFAULT_BETA_A, DEFAULT_TAU_A};
use crate::shd_eprop_baseline::{shd_out_scale, ShdArmReport, ShdExample};

/// Stable arm label for reports and logs.
pub const PREDICTIVE_EPROP_LABEL: &str = "PREDICTIVE_EPROP_REC_ALIF";

/// Disjoint step-level work counters matching `binn_data::WorkCounters` fields
/// without violating the upward crate DAG (`data -> learn`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PredictiveEpropWork {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

impl PredictiveEpropWork {
    /// Accumulate another counter block into `self`.
    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.source_spikes += other.source_spikes;
        self.synaptic_deliveries += other.synaptic_deliveries;
        self.cell_updates += other.cell_updates;
        self.plasticity_updates += other.plasticity_updates;
    }
}

/// Configuration for [`PredictiveEpropArm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictiveEpropConfig {
    pub hidden: usize,
    pub n_classes: usize,
    pub lr: f32,
    /// Surrogate steepness `beta` in `sigma'(u - theta) = 1 / (1 + beta |u - theta|)^2`.
    pub beta: f32,
    pub epochs: usize,
    pub recurrent: bool,
    pub adaptive: bool,
    pub tau_a: f32,
    pub beta_a: f32,
    /// Relative learning-rate multiplier for local predictive hidden updates.
    pub pred_lr_scale: f32,
    /// Weight decay applied to recurrent/input weights for stability.
    pub weight_decay: f32,
}

impl PredictiveEpropConfig {
    /// Default `rec+alif` configuration matching [`crate::shd_alif::ShdAlifConfig`].
    pub fn rec_alif(hidden: usize, n_classes: usize, lr: f32, epochs: usize) -> Self {
        Self {
            hidden,
            n_classes,
            lr,
            beta: 5.0,
            epochs,
            recurrent: true,
            adaptive: true,
            tau_a: DEFAULT_TAU_A,
            beta_a: DEFAULT_BETA_A,
            pred_lr_scale: 0.25,
            weight_decay: 1e-4,
        }
    }
}

/// Reusable O(1)-in-`T` scratch buffers for online Predictive E-prop.
///
/// None of these buffers grow with sequence length `T`.
#[derive(Clone, Debug, Default)]
struct PredictiveEpropWorkspace {
    u: Vec<f32>,
    a: Vec<f32>,
    s_prev: Vec<f32>,
    s_now: Vec<f32>,
    surr: Vec<f32>,
    eps_v_in: Vec<f32>,
    eps_a_in: Vec<f32>,
    eps_v_rec: Vec<f32>,
    eps_a_rec: Vec<f32>,
    e_in: Vec<f32>,
    e_rec: Vec<f32>,
    pred_err: Vec<f32>,
    features: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
    active: Vec<(usize, f32)>,
}

impl PredictiveEpropWorkspace {
    #[inline]
    fn clear_zeroed(buf: &mut Vec<f32>, len: usize) {
        buf.clear();
        buf.resize(len, 0.0);
    }

    fn ensure_allocated(
        &mut self,
        h: usize,
        n_in: usize,
        n_classes: usize,
        cfg: &PredictiveEpropConfig,
    ) {
        Self::clear_zeroed(&mut self.u, h);
        Self::clear_zeroed(&mut self.a, h);
        Self::clear_zeroed(&mut self.s_prev, h);
        Self::clear_zeroed(&mut self.s_now, h);
        Self::clear_zeroed(&mut self.surr, h);
        Self::clear_zeroed(&mut self.eps_v_in, n_in);
        if cfg.adaptive {
            Self::clear_zeroed(&mut self.eps_a_in, h * n_in);
        } else {
            self.eps_a_in.clear();
        }
        Self::clear_zeroed(&mut self.e_in, h * n_in);
        if cfg.recurrent {
            Self::clear_zeroed(&mut self.eps_v_rec, h);
            Self::clear_zeroed(&mut self.e_rec, h * h);
            if cfg.adaptive {
                Self::clear_zeroed(&mut self.eps_a_rec, h * h);
            } else {
                self.eps_a_rec.clear();
            }
        } else {
            self.eps_v_rec.clear();
            self.eps_a_rec.clear();
            self.e_rec.clear();
        }
        Self::clear_zeroed(&mut self.pred_err, h);
        Self::clear_zeroed(&mut self.features, h);
        Self::clear_zeroed(&mut self.logits, n_classes);
        Self::clear_zeroed(&mut self.probs, n_classes);
        self.active.clear();
        if self.active.capacity() < n_in {
            self.active.reserve(n_in - self.active.capacity());
        }
    }

    /// Total heap bytes currently allocated across all workspace buffers.
    ///
    /// Strictly independent of sequence length `T` (O(1) temporal memory).
    fn allocated_bytes(&self) -> usize {
        let f32_vecs = [
            &self.u,
            &self.a,
            &self.s_prev,
            &self.s_now,
            &self.surr,
            &self.eps_v_in,
            &self.eps_a_in,
            &self.eps_v_rec,
            &self.eps_a_rec,
            &self.e_in,
            &self.e_rec,
            &self.pred_err,
            &self.features,
            &self.logits,
            &self.probs,
        ];
        let f32_bytes: usize = f32_vecs
            .iter()
            .map(|v| v.capacity() * std::mem::size_of::<f32>())
            .sum();
        let active_bytes = self.active.capacity() * std::mem::size_of::<(usize, f32)>();
        f32_bytes + active_bytes
    }
}

/// Evaluation bundle carrying per-sample predictions and pre-readout feature
/// vectors for `ReadoutAudit` / `StimulusProbe`.
#[derive(Clone, Debug)]
pub struct PredictiveEpropProbeEval {
    pub eval: AlifEval,
    pub predictions: Vec<u32>,
    pub pre_readout_states: Vec<Vec<f32>>,
}

/// Recurrent ALIF network trained with spatially and temporally local
/// Predictive E-prop.
///
/// Parameter layout matches `ShdAlifArch` and `MatchedArm::REC_ALIF`
/// (`win`, `wrec` with zero diagonal, `wout`, `bout`).
#[derive(Clone, Debug)]
pub struct PredictiveEpropArm {
    cfg: PredictiveEpropConfig,
    n_in: usize,
    t: usize,
    alpha: f32,
    rho: f32,
    /// `hidden × n_in`
    win: Vec<f32>,
    /// `hidden × hidden`, zero diagonal always.
    wrec: Vec<f32>,
    /// `n_classes × hidden`
    wout: Vec<f32>,
    /// `n_classes`
    bout: Vec<f32>,
    last_activity: f32,
    work: PredictiveEpropWork,
    ws: PredictiveEpropWorkspace,
}

impl PredictiveEpropArm {
    /// Construct a deterministically initialized Predictive E-prop arm from
    /// `binn_core::Rng` (ChaCha12).
    pub fn new(ex: &ShdExample, cfg: PredictiveEpropConfig, seed: u64) -> Self {
        assert!(
            ex.n_in >= 1 && ex.t >= 1,
            "example must have n_in >= 1, t >= 1"
        );
        assert!(cfg.n_classes >= 2 && cfg.hidden >= 1);
        assert!(cfg.beta > 0.0, "surrogate beta must be positive");
        assert!(cfg.tau_a > 0.0, "adaptation tau_a must be positive");

        let mut rng = Rng::new(seed ^ 0x5052_ED1C_E000_00F1);
        // Match the workspace's silence-free input scale (PREREG_2026-08-22)
        // so sparse SHD and fixture rasters start mid-band in [0.001, 0.500].
        let in_scale = 2.8f32 / (ex.n_in as f32).sqrt();
        let rec_scale = 0.25f32 / (cfg.hidden as f32).sqrt();
        let out_scale = shd_out_scale(cfg.hidden);

        let win: Vec<f32> = (0..cfg.hidden * ex.n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();

        let mut wrec = vec![0.0f32; cfg.hidden * cfg.hidden];
        if cfg.recurrent {
            for i in 0..cfg.hidden {
                for k in 0..cfg.hidden {
                    if i != k {
                        wrec[i * cfg.hidden + k] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
                    }
                }
            }
        }

        let wout: Vec<f32> = (0..cfg.n_classes * cfg.hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        let mut ws = PredictiveEpropWorkspace::default();
        ws.ensure_allocated(cfg.hidden, ex.n_in, cfg.n_classes, &cfg);

        Self {
            cfg,
            n_in: ex.n_in,
            t: ex.t,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            rho: (-1.0f32 / cfg.tau_a).exp(),
            win,
            wrec,
            wout,
            bout: vec![0.0; cfg.n_classes],
            last_activity: 0.0,
            work: PredictiveEpropWork::default(),
            ws,
        }
    }

    /// Matched parameter count: `win + wrec + wout + bout`.
    pub fn parameter_count(&self) -> usize {
        self.win.len() + self.wrec.len() + self.wout.len() + self.bout.len()
    }

    /// Resident workspace memory in bytes (O(1) in sequence length `T`).
    pub fn workspace_bytes(&self) -> usize {
        self.ws.allocated_bytes()
    }

    /// Cumulative work counters across all training and evaluation calls.
    pub fn work_counters(&self) -> PredictiveEpropWork {
        self.work
    }

    /// Mean hidden firing activity over the last training epoch.
    pub fn mean_activity(&self) -> f32 {
        self.last_activity
    }

    /// Read-only view of `win` (`hidden × n_in`).
    pub fn win(&self) -> &[f32] {
        &self.win
    }

    /// Read-only view of `wrec` (`hidden × hidden`).
    pub fn wrec(&self) -> &[f32] {
        &self.wrec
    }

    /// Read-only view of `wout` (`n_classes × hidden`).
    pub fn wout(&self) -> &[f32] {
        &self.wout
    }

    /// Read-only view of `bout` (`n_classes`).
    pub fn bout(&self) -> &[f32] {
        &self.bout
    }

    #[inline]
    fn surrogate(&self, u_minus_theta: f32) -> f32 {
        let d = 1.0 + self.cfg.beta * u_minus_theta.abs();
        1.0 / (d * d)
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
    }

    fn weights_finite(&self) -> bool {
        self.win.iter().all(|w| w.is_finite())
            && self.wrec.iter().all(|w| w.is_finite())
            && self.wout.iter().all(|w| w.is_finite())
            && self.bout.iter().all(|w| w.is_finite())
    }

    /// Forward pass (and optional online local predictive eligibility accumulation).
    ///
    /// Returns mean spikes per neuron per timestep.
    fn run_forward(&mut self, frames: &[f32], update_elig: bool) -> f32 {
        let h = self.cfg.hidden;
        let n_in = self.n_in;
        let t_len = self.t;
        let n_classes = self.cfg.n_classes;
        assert!(
            frames.len() >= t_len * n_in,
            "frame buffer too small: got {}, need {}",
            frames.len(),
            t_len * n_in
        );

        self.ws.ensure_allocated(h, n_in, n_classes, &self.cfg);
        let mut total_spikes = 0.0f32;
        let inv_t = 1.0 / (t_len as f32);

        for t in 0..t_len {
            let base = t * n_in;
            let frame = &frames[base..base + n_in];
            self.ws.active.clear();
            for (j, &v) in frame.iter().enumerate() {
                if v != 0.0 {
                    self.ws.active.push((j, v));
                }
            }
            let active_in = self.ws.active.len() as u64;
            self.work.source_spikes += active_in;
            self.work.synaptic_deliveries += active_in * (h as u64);

            // Count active recurrent presynaptic spikes for honest work accounting.
            let mut active_rec = 0u64;
            if self.cfg.recurrent {
                for &sp in &self.ws.s_prev {
                    if sp != 0.0 {
                        active_rec += 1;
                    }
                }
                self.work.source_spikes += active_rec;
                self.work.synaptic_deliveries += active_rec * (h.saturating_sub(1) as u64);
            }

            // 1. Recurrent ALIF cell step + local presynaptic trace prediction.
            for i in 0..h {
                let mut cur = 0.0f32;
                let row = i * n_in;
                let win_row = &self.win[row..row + n_in];
                for &(j, v) in &self.ws.active {
                    cur += win_row[j] * v;
                }

                // Local presynaptic trace prediction from incoming recurrent synapses.
                let mut pred_drive = 0.0f32;
                if self.cfg.recurrent {
                    let rrow = i * h;
                    let wrec_row = &self.wrec[rrow..rrow + h];
                    for k in 0..h {
                        let sp = self.ws.s_prev[k];
                        if sp != 0.0 {
                            cur += wrec_row[k] * sp;
                        }
                        if update_elig {
                            let ev_k = self.ws.eps_v_rec[k];
                            if ev_k != 0.0 {
                                pred_drive += wrec_row[k] * ev_k;
                            }
                        }
                    }
                }

                let ui = self.alpha * self.ws.u[i] + cur;
                let theta_i = if self.cfg.adaptive {
                    THETA_REST + self.cfg.beta_a * self.ws.a[i]
                } else {
                    THETA_REST
                };
                let sg = self.surrogate(ui - theta_i);
                self.ws.surr[i] = sg;

                let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };
                self.ws.u[i] = if spike > 0.5 { V_RESET } else { ui };
                if self.cfg.adaptive {
                    self.ws.a[i] = self.rho * self.ws.a[i] + spike;
                }
                self.ws.s_now[i] = spike;
                self.ws.features[i] += spike * inv_t;
                total_spikes += spike;

                if update_elig {
                    // Local temporal prediction error: difference between realized
                    // spike activity and local presynaptic trace prediction.
                    // Uses zero transported readout weights.
                    let pred_prob = Self::sigmoid(pred_drive - theta_i);
                    let err_i = (spike - pred_prob).clamp(-1.0, 1.0);
                    self.ws.pred_err[i] += err_i * inv_t;
                }
            }
            self.work.cell_updates += h as u64;

            // 2. Online ALIF eligibility trace update (O(1) memory in T).
            if update_elig {
                for (ev, &pre) in self.ws.eps_v_in.iter_mut().zip(frame) {
                    *ev = self.alpha * *ev + pre;
                }
                if self.cfg.recurrent {
                    for (ev, &pre) in self.ws.eps_v_rec.iter_mut().zip(&self.ws.s_prev) {
                        *ev = self.alpha * *ev + pre;
                    }
                }
                let is_last = t + 1 == t_len;
                if self.cfg.adaptive {
                    for i in 0..h {
                        let sg = self.ws.surr[i];
                        let decay_a = self.rho - sg * self.cfg.beta_a;
                        let row = i * n_in;
                        let eps_a_row = &mut self.ws.eps_a_in[row..row + n_in];
                        if is_last {
                            let e_in_row = &mut self.ws.e_in[row..row + n_in];
                            for ((e_out, ea), &ev) in e_in_row
                                .iter_mut()
                                .zip(eps_a_row.iter_mut())
                                .zip(&self.ws.eps_v_in)
                            {
                                let next_ea = sg * ev + decay_a * *ea;
                                *ea = next_ea;
                                *e_out = sg * (ev - self.cfg.beta_a * next_ea);
                            }
                        } else {
                            for (ea, &ev) in eps_a_row.iter_mut().zip(&self.ws.eps_v_in) {
                                *ea = sg * ev + decay_a * *ea;
                            }
                        }
                        if self.cfg.recurrent {
                            let rrow = i * h;
                            let eps_a_rrow = &mut self.ws.eps_a_rec[rrow..rrow + h];
                            if is_last {
                                let e_rec_rrow = &mut self.ws.e_rec[rrow..rrow + h];
                                for ((e_out, ea), &ev) in e_rec_rrow
                                    .iter_mut()
                                    .zip(eps_a_rrow.iter_mut())
                                    .zip(&self.ws.eps_v_rec)
                                {
                                    let next_ea = sg * ev + decay_a * *ea;
                                    *ea = next_ea;
                                    *e_out = sg * (ev - self.cfg.beta_a * next_ea);
                                }
                            } else {
                                for (ea, &ev) in eps_a_rrow.iter_mut().zip(&self.ws.eps_v_rec) {
                                    *ea = sg * ev + decay_a * *ea;
                                }
                            }
                        }
                    }
                } else if is_last {
                    for i in 0..h {
                        let sg = self.ws.surr[i];
                        let row = i * n_in;
                        for (e_out, &ev) in self.ws.e_in[row..row + n_in]
                            .iter_mut()
                            .zip(&self.ws.eps_v_in)
                        {
                            *e_out = sg * ev;
                        }
                        if self.cfg.recurrent {
                            let rrow = i * h;
                            for (e_out, &ev) in self.ws.e_rec[rrow..rrow + h]
                                .iter_mut()
                                .zip(&self.ws.eps_v_rec)
                            {
                                *e_out = sg * ev;
                            }
                        }
                    }
                }
            }

            self.ws.s_prev.copy_from_slice(&self.ws.s_now);
        }

        // 3. Linear rate readout (forward only; never transported back to hidden).
        self.ws.logits.copy_from_slice(&self.bout);
        for c in 0..n_classes {
            let mut z = self.ws.logits[c];
            let wout_row = &self.wout[c * h..(c + 1) * h];
            for i in 0..h {
                z += wout_row[i] * self.ws.features[i];
            }
            self.ws.logits[c] = z;
        }
        self.work.cell_updates += n_classes as u64;

        total_spikes / (h as f32 * t_len as f32)
    }

    /// One online Predictive E-prop training step on `ex`.
    pub fn step(&mut self, ex: &ShdExample) -> f32 {
        let activity = self.run_forward(&ex.frames, true);
        let h = self.cfg.hidden;
        let n_in = self.n_in;
        let y = ex.label as usize;

        // Local one-layer readout update (dL/dz * rate_i); zero transport to hidden.
        softmax_into(&self.ws.logits, &mut self.ws.probs);
        let mut readout_updates = 0u64;
        for (c, &pc) in self.ws.probs.iter().enumerate() {
            let dk = pc - if c == y { 1.0 } else { 0.0 };
            let wout_row = &mut self.wout[c * h..(c + 1) * h];
            for (w, &feat) in wout_row.iter_mut().zip(&self.ws.features) {
                if feat != 0.0 {
                    *w -= self.cfg.lr * dk * feat;
                    readout_updates += 1;
                }
            }
            self.bout[c] -= self.cfg.lr * dk;
            readout_updates += 1;
        }

        // Hidden-layer local Predictive E-prop update:
        // Δw_ij = η_pred * err_pred_i * e_ij - λ * w_ij
        // Zero transported readout weights!
        let pred_lr = self.cfg.lr * self.cfg.pred_lr_scale;
        let wd = self.cfg.weight_decay;
        let mut hidden_updates = 0u64;
        for i in 0..h {
            let err_i = self.ws.pred_err[i];
            if err_i == 0.0 {
                continue;
            }
            let row = i * n_in;
            for (w, &e) in self.win[row..row + n_in]
                .iter_mut()
                .zip(&self.ws.e_in[row..row + n_in])
            {
                if e != 0.0 {
                    *w = (*w + pred_lr * err_i * e - wd * *w).clamp(-4.0, 4.0);
                    hidden_updates += 1;
                }
            }
            if self.cfg.recurrent {
                let rrow = i * h;
                for k in 0..h {
                    if i == k {
                        continue; // zero diagonal invariant
                    }
                    let e = self.ws.e_rec[rrow + k];
                    if e != 0.0 {
                        let w = &mut self.wrec[rrow + k];
                        *w = (*w + pred_lr * err_i * e - wd * *w).clamp(-2.0, 2.0);
                        hidden_updates += 1;
                    }
                }
            }
        }
        self.work.plasticity_updates += readout_updates + hidden_updates;

        activity
    }

    /// Evaluate on `test` and return degeneracy diagnostics.
    pub fn evaluate_detailed(&mut self, test: &[ShdExample]) -> AlifEval {
        self.evaluate_with_probe(test).eval
    }

    /// Evaluate on `test`, returning predictions and pre-readout feature states
    /// for [`binn_lab::guards::StimulusProbe`] / [`binn_lab::guards::ReadoutAudit`].
    pub fn evaluate_with_probe(&mut self, test: &[ShdExample]) -> PredictiveEpropProbeEval {
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        let mut activity_sum = 0.0f32;
        let mut pred_counts = vec![0usize; self.cfg.n_classes];
        let mut predictions = Vec::with_capacity(test.len());
        let mut pre_readout_states = Vec::with_capacity(test.len());

        for ex in test {
            let activity = self.run_forward(&ex.frames, false);
            activity_sum += activity;
            pre_readout_states.push(self.ws.features.clone());
            softmax_into(&self.ws.logits, &mut self.ws.probs);
            let mut pred = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (i, &pi) in self.ws.probs.iter().enumerate() {
                if pi > best {
                    best = pi;
                    pred = i;
                }
            }
            pred_counts[pred] += 1;
            predictions.push(pred as u32);
            loss_sum += -self.ws.probs[ex.label as usize].max(1e-12).ln();
            if pred == ex.label as usize {
                correct += 1;
            }
        }

        let n = test.len().max(1) as f32;
        let n_distinct_predicted = pred_counts.iter().filter(|&&c| c > 0).count();
        let majority = pred_counts.iter().copied().max().unwrap_or(0);
        let eval = AlifEval {
            accuracy: correct as f32 / n,
            loss: loss_sum / n,
            n_distinct_predicted,
            majority_pred_frac: majority as f32 / n,
            mean_activity: activity_sum / n,
            diverged: false,
        };
        PredictiveEpropProbeEval {
            eval,
            predictions,
            pre_readout_states,
        }
    }

    /// Train for `epochs` and return summary report.
    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> ShdArmReport {
        let e = self.train_and_evaluate_detailed(epochs, train, test);
        ShdArmReport {
            label: PREDICTIVE_EPROP_LABEL,
            accuracy: e.accuracy,
            loss: e.loss,
        }
    }

    /// Train for `epochs` and return detailed evaluation + degeneracy diagnostics.
    pub fn train_and_evaluate_detailed(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> AlifEval {
        self.train_and_evaluate_with_probe(epochs, train, test).eval
    }

    /// Train for `epochs` and return full probe evaluation for `ReadoutAudit`.
    pub fn train_and_evaluate_with_probe(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> PredictiveEpropProbeEval {
        assert!(!train.is_empty(), "PredictiveEpropArm needs training data");
        assert!(!test.is_empty(), "PredictiveEpropArm needs test data");

        for _ in 0..epochs {
            let mut act_sum = 0.0f32;
            for ex in train {
                act_sum += self.step(ex);
            }
            self.last_activity = act_sum / train.len() as f32;
            if !self.last_activity.is_finite() || !self.weights_finite() {
                return PredictiveEpropProbeEval {
                    eval: AlifEval::diverged(),
                    predictions: vec![0; test.len()],
                    pre_readout_states: vec![vec![0.0; self.cfg.hidden]; test.len()],
                };
            }
        }
        self.evaluate_with_probe(test)
    }
}

fn softmax_into(logits: &[f32], out: &mut Vec<f32>) {
    out.clear();
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    out.extend(logits.iter().map(|z| (z - m).exp()));
    let s: f32 = out.iter().sum::<f32>().max(1e-12);
    for e in out.iter_mut() {
        *e /= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd_alif::{ACTIVITY_MAX, ACTIVITY_MIN};

    fn toy_temporal_dataset(
        n: usize,
        n_in: usize,
        t: usize,
        n_classes: usize,
        seed: u64,
    ) -> Vec<ShdExample> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                let label = rng.gen_index(n_classes) as u32;
                let mut frames = vec![0.0f32; t * n_in];
                for tt in 0..t {
                    for rep in 0..4 {
                        let ch = (label as usize * 3 + rep + (tt % 2)) % n_in;
                        frames[tt * n_in + ch] = 2.0;
                    }
                }
                ShdExample {
                    frames,
                    t,
                    n_in,
                    label,
                }
            })
            .collect()
    }

    #[test]
    fn deterministic_same_seed_bit_identical() {
        let train = toy_temporal_dataset(24, 16, 12, 4, 101);
        let test = toy_temporal_dataset(16, 16, 12, 4, 202);
        let cfg = PredictiveEpropConfig::rec_alif(24, 4, 0.02, 4);

        let mut a = PredictiveEpropArm::new(&train[0], cfg, 42);
        let mut b = PredictiveEpropArm::new(&train[0], cfg, 42);

        let ea = a.train_and_evaluate_detailed(4, &train, &test);
        let eb = b.train_and_evaluate_detailed(4, &train, &test);

        assert_eq!(ea.accuracy.to_bits(), eb.accuracy.to_bits());
        assert_eq!(ea.loss.to_bits(), eb.loss.to_bits());
        assert_eq!(ea.mean_activity.to_bits(), eb.mean_activity.to_bits());
        assert_eq!(a.win(), b.win());
        assert_eq!(a.wrec(), b.wrec());
        assert_eq!(a.wout(), b.wout());
        assert_eq!(a.bout(), b.bout());
        assert_eq!(a.work_counters(), b.work_counters());
    }

    #[test]
    fn memory_is_o1_in_sequence_length() {
        let short_train = toy_temporal_dataset(4, 16, 10, 4, 7);
        let long_train = toy_temporal_dataset(4, 16, 200, 4, 7);
        let cfg = PredictiveEpropConfig::rec_alif(32, 4, 0.01, 1);

        let mut arm_short = PredictiveEpropArm::new(&short_train[0], cfg, 99);
        let mut arm_long = PredictiveEpropArm::new(&long_train[0], cfg, 99);

        arm_short.step(&short_train[0]);
        arm_long.step(&long_train[0]);

        assert_eq!(
            arm_short.workspace_bytes(),
            arm_long.workspace_bytes(),
            "Predictive E-prop workspace memory must be O(1) in sequence length T"
        );
    }

    #[test]
    fn zero_diagonal_and_matched_parameter_count() {
        let train = toy_temporal_dataset(8, 20, 10, 4, 55);
        let cfg = PredictiveEpropConfig::rec_alif(16, 4, 0.02, 2);
        let mut arm = PredictiveEpropArm::new(&train[0], cfg, 11);
        let expected_params = 16 * 20 + 16 * 16 + 4 * 16 + 4;
        assert_eq!(arm.parameter_count(), expected_params);

        for ex in &train {
            arm.step(ex);
        }
        for i in 0..16 {
            assert_eq!(
                arm.wrec()[i * 16 + i],
                0.0,
                "recurrent self-connection must remain pinned at zero"
            );
        }
    }

    #[test]
    fn learns_toy_task_within_healthy_activity_band() {
        let train = toy_temporal_dataset(40, 16, 12, 4, 303);
        let test = toy_temporal_dataset(24, 16, 12, 4, 404);
        let cfg = PredictiveEpropConfig::rec_alif(24, 4, 0.05, 8);
        let mut arm = PredictiveEpropArm::new(&train[0], cfg, 77);
        let eval = arm.train_and_evaluate_detailed(8, &train, &test);

        assert!(!eval.diverged);
        assert!(
            (ACTIVITY_MIN..=ACTIVITY_MAX).contains(&eval.mean_activity),
            "activity {} outside [{}, {}]",
            eval.mean_activity,
            ACTIVITY_MIN,
            ACTIVITY_MAX
        );
        assert!(
            eval.accuracy > 0.50,
            "expected Predictive E-prop to learn toy 4-class task above 0.50, got {}",
            eval.accuracy
        );
        assert!(arm.work_counters().cell_updates > 0);
        assert!(arm.work_counters().plasticity_updates > 0);
    }
}
