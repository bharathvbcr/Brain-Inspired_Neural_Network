//! Stochastic Equilibrium Propagation (StochEP) on recurrent LIF/ALIF networks.
//!
//! # Mechanism
//!
//! Inspired by Stochastic Equilibrium Propagation (Lin et al., 2025/2026), each
//! training example runs two deterministic ChaCha12-seeded forward settling
//! phases on a recurrent adaptive-threshold LIF network:
//!
//! 1. **Free phase (`beta = 0`):** forward recurrent ALIF settling over the
//!    input spike raster with zero-mean deterministic perturbations drawn from
//!    [`binn_core::Rng`]. Records free-phase presynaptic/postsynaptic traces,
//!    firing rates, readout probabilities, firing activity, and settling
//!    residual.
//! 2. **Weakly nudged phase (`beta = nudge_beta`):** re-runs the forward
//!    settling dynamics using the **coupled** ChaCha12 noise realization
//!    (Common Random Numbers for variance reduction) while injecting a weak
//!    local output-coupled nudge current `beta * sum_c wout[c, i] * (y_c - p_c)`.
//!    Records nudged-phase traces, firing activity, and settling residual.
//!
//! Synaptic weights are updated strictly from the local contrastive difference
//! between nudged-phase and free-phase pre/post trace correlations divided by
//! `nudge_beta`, with **no backward pass** and **no global autograd tape**.
//! When `nudge_beta == 0.0`, the nudged phase is bit-identical to the free
//! phase and every synaptic update vanishes identically.
//!
//! * **Honest compute accounting:** both free and nudged phases are charged to
//!   [`StochEpWork`] so two-phase settling cost is never hidden.
//! * **GC1/GC3/GC6 compliant:** zero `unsafe`, zero external ML deps, bit-exact
//!   same-seed determinism under [`binn_core::Rng`].

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::shd_alif::{AlifEval, DEFAULT_BETA_A, DEFAULT_TAU_A};
use crate::shd_eprop_baseline::{shd_out_scale, ShdArmReport, ShdExample};

/// Stable arm label for reports and logs.
pub const STOCHEP_LABEL: &str = "STOCHEP_REC_ALIF";

/// Disjoint step-level work counters charging BOTH free and nudged phases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StochEpWork {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
    pub free_phase_steps: u64,
    pub nudged_phase_steps: u64,
}

impl StochEpWork {
    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.source_spikes += other.source_spikes;
        self.synaptic_deliveries += other.synaptic_deliveries;
        self.cell_updates += other.cell_updates;
        self.plasticity_updates += other.plasticity_updates;
        self.free_phase_steps += other.free_phase_steps;
        self.nudged_phase_steps += other.nudged_phase_steps;
    }
}

/// Per-phase equilibrium stability and firing-activity diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StochEpPhaseStats {
    /// Mean spikes per hidden neuron per step during the free phase.
    pub free_activity: f32,
    /// Mean spikes per hidden neuron per step during the nudged phase.
    pub nudged_activity: f32,
    /// L2 settling residual at the end of the free phase.
    pub free_residual: f32,
    /// L2 settling residual at the end of the nudged phase.
    pub nudged_residual: f32,
}

/// Configuration for [`StochEpArm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochEpConfig {
    pub hidden: usize,
    pub n_classes: usize,
    pub lr: f32,
    /// Surrogate / gain slope used for smooth post-synaptic trace correlation.
    pub beta: f32,
    pub epochs: usize,
    pub recurrent: bool,
    pub adaptive: bool,
    pub tau_a: f32,
    pub beta_a: f32,
    /// Number of equilibrium settling sub-steps per phase (at least 1).
    pub settling_steps: usize,
    /// Weak nudging strength `beta` for the nudged phase (`0.0` ⇒ zero update).
    pub nudge_beta: f32,
    /// Standard deviation scale of zero-mean ChaCha12 stochastic perturbations.
    pub noise_sigma: f32,
    /// Mild weight decay for recurrent stability.
    pub weight_decay: f32,
}

impl StochEpConfig {
    /// Default `rec+alif` StochEP configuration.
    pub fn rec_alif(
        hidden: usize,
        n_classes: usize,
        lr: f32,
        epochs: usize,
        settling_steps: usize,
        nudge_beta: f32,
    ) -> Self {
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
            settling_steps: settling_steps.max(1),
            nudge_beta,
            noise_sigma: 0.05,
            weight_decay: 1e-4,
        }
    }
}

/// Reusable scratch buffers for free and nudged settling phases.
#[derive(Clone, Debug, Default)]
struct StochEpWorkspace {
    u: Vec<f32>,
    a: Vec<f32>,
    s_prev: Vec<f32>,
    s_now: Vec<f32>,
    prev_rates: Vec<f32>,
    eps_v_in: Vec<f32>,
    eps_v_rec: Vec<f32>,
    free_rates: Vec<f32>,
    nudged_rates: Vec<f32>,
    free_post: Vec<f32>,
    nudged_post: Vec<f32>,
    free_pre_in: Vec<f32>,
    nudged_pre_in: Vec<f32>,
    free_pre_rec: Vec<f32>,
    nudged_pre_rec: Vec<f32>,
    nudge_cur: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
    active: Vec<(usize, f32)>,
}

impl StochEpWorkspace {
    #[inline]
    fn clear_zeroed(buf: &mut Vec<f32>, len: usize) {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// Evaluation bundle carrying per-sample predictions and pre-readout feature
/// vectors for `ReadoutAudit` / `StimulusProbe`.
#[derive(Clone, Debug)]
pub struct StochEpProbeEval {
    pub eval: AlifEval,
    pub predictions: Vec<u32>,
    pub pre_readout_states: Vec<Vec<f32>>,
    pub phase_stats: StochEpPhaseStats,
}

/// Recurrent ALIF network trained with two-phase Stochastic Equilibrium
/// Propagation (StochEP).
///
/// Parameter layout matches `ShdAlifArch` and `MatchedArm::REC_ALIF`
/// (`win`, `wrec` with zero diagonal, `wout`, `bout`).
#[derive(Clone, Debug)]
pub struct StochEpArm {
    cfg: StochEpConfig,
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
    rng: Rng,
    last_phase_stats: StochEpPhaseStats,
    work: StochEpWork,
    ws: StochEpWorkspace,
}

impl StochEpArm {
    /// Construct a deterministically initialized StochEP arm driven
    /// exclusively by [`binn_core::Rng`] (ChaCha12).
    pub fn new(ex: &ShdExample, cfg: StochEpConfig, seed: u64) -> Self {
        assert!(
            ex.n_in >= 1 && ex.t >= 1,
            "example must have n_in >= 1, t >= 1"
        );
        assert!(cfg.n_classes >= 2 && cfg.hidden >= 1);
        assert!(cfg.beta > 0.0, "surrogate beta must be positive");
        assert!(cfg.tau_a > 0.0, "adaptation tau_a must be positive");
        assert!(cfg.settling_steps >= 1, "settling_steps must be >= 1");
        assert!(
            cfg.nudge_beta.is_finite() && cfg.nudge_beta >= 0.0,
            "nudge_beta must be finite and non-negative"
        );

        let mut init_rng = Rng::new(seed ^ 0x570C_4E90_0000_00F1);
        // Match the workspace's silence-free input scale (PREREG_2026-08-22)
        // so sparse SHD and fixture rasters start mid-band in [0.001, 0.500].
        let in_scale = 2.8f32 / (ex.n_in as f32).sqrt();
        let rec_scale = 0.25f32 / (cfg.hidden as f32).sqrt();
        let out_scale = shd_out_scale(cfg.hidden);

        let win: Vec<f32> = (0..cfg.hidden * ex.n_in)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();

        let mut wrec = vec![0.0f32; cfg.hidden * cfg.hidden];
        if cfg.recurrent {
            for i in 0..cfg.hidden {
                for k in 0..cfg.hidden {
                    if i != k {
                        wrec[i * cfg.hidden + k] = (init_rng.next_f32() * 2.0 - 1.0) * rec_scale;
                    }
                }
            }
        }

        let wout: Vec<f32> = (0..cfg.n_classes * cfg.hidden)
            .map(|_| (init_rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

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
            rng: Rng::new(seed ^ 0x570C_4E90_5EED_CAFE),
            last_phase_stats: StochEpPhaseStats::default(),
            work: StochEpWork::default(),
            ws: StochEpWorkspace::default(),
        }
    }

    /// Matched parameter count: `win + wrec + wout + bout`.
    pub fn parameter_count(&self) -> usize {
        self.win.len() + self.wrec.len() + self.wout.len() + self.bout.len()
    }

    /// Cumulative work counters across BOTH free and nudged phases.
    pub fn work_counters(&self) -> StochEpWork {
        self.work
    }

    /// Per-phase firing activity and settling residual from the most recent
    /// epoch or step.
    pub fn last_phase_stats(&self) -> StochEpPhaseStats {
        self.last_phase_stats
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
    fn smooth_activity(&self, u_minus_theta: f32) -> f32 {
        // Smooth local post-synaptic firing probability proxy for low-variance
        // contrastive trace correlation alongside hard-reset ALIF spikes.
        1.0 / (1.0 + (-self.cfg.beta * u_minus_theta).clamp(-12.0, 12.0).exp())
    }

    #[inline]
    fn sample_zero_mean_noise(rng: &mut Rng, sigma: f32) -> f32 {
        if sigma == 0.0 {
            return 0.0;
        }
        // Uniform on [-sqrt(3), +sqrt(3)] has exact mean 0 and variance 1.
        const SQRT_3: f32 = 1.732_050_8;
        (rng.next_f32() * 2.0 - 1.0) * SQRT_3 * sigma
    }

    fn weights_finite(&self) -> bool {
        self.win.iter().all(|w| w.is_finite())
            && self.wrec.iter().all(|w| w.is_finite())
            && self.wout.iter().all(|w| w.is_finite())
            && self.bout.iter().all(|w| w.is_finite())
    }

    /// Run one settling phase (either free with `nudge = None`, or nudged with
    /// `nudge = Some(&nudge_cur)`).
    ///
    /// Returns `(mean_activity, settling_residual)`.
    fn run_phase(&mut self, frames: &[f32], phase_rng: &mut Rng, is_nudged: bool) -> (f32, f32) {
        let h = self.cfg.hidden;
        let n_in = self.n_in;
        let t_len = self.t;
        let k_settle = self.cfg.settling_steps;
        let total_steps = t_len * k_settle;
        let inv_total = 1.0 / (total_steps as f32);

        assert!(
            frames.len() >= t_len * n_in,
            "frame buffer too small: got {}, need {}",
            frames.len(),
            t_len * n_in
        );

        StochEpWorkspace::clear_zeroed(&mut self.ws.u, h);
        StochEpWorkspace::clear_zeroed(&mut self.ws.a, h);
        StochEpWorkspace::clear_zeroed(&mut self.ws.s_prev, h);
        StochEpWorkspace::clear_zeroed(&mut self.ws.s_now, h);
        StochEpWorkspace::clear_zeroed(&mut self.ws.prev_rates, h);
        StochEpWorkspace::clear_zeroed(&mut self.ws.eps_v_in, n_in);
        StochEpWorkspace::clear_zeroed(&mut self.ws.eps_v_rec, h);

        if is_nudged {
            StochEpWorkspace::clear_zeroed(&mut self.ws.nudged_rates, h);
            StochEpWorkspace::clear_zeroed(&mut self.ws.nudged_post, h);
            StochEpWorkspace::clear_zeroed(&mut self.ws.nudged_pre_in, n_in);
            StochEpWorkspace::clear_zeroed(&mut self.ws.nudged_pre_rec, h);
        } else {
            StochEpWorkspace::clear_zeroed(&mut self.ws.free_rates, h);
            StochEpWorkspace::clear_zeroed(&mut self.ws.free_post, h);
            StochEpWorkspace::clear_zeroed(&mut self.ws.free_pre_in, n_in);
            StochEpWorkspace::clear_zeroed(&mut self.ws.free_pre_rec, h);
        }

        let mut total_spikes = 0.0f32;
        let mut last_residual = 0.0f32;

        for settle_iter in 0..k_settle {
            let mut iter_rates = vec![0.0f32; h];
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

                if self.cfg.recurrent {
                    let mut active_rec = 0u64;
                    for &sp in &self.ws.s_prev {
                        if sp != 0.0 {
                            active_rec += 1;
                        }
                    }
                    self.work.source_spikes += active_rec;
                    self.work.synaptic_deliveries += active_rec * (h.saturating_sub(1) as u64);
                }

                for i in 0..h {
                    let mut cur = 0.0f32;
                    let row = i * n_in;
                    let win_row = &self.win[row..row + n_in];
                    for &(j, v) in &self.ws.active {
                        cur += win_row[j] * v;
                    }
                    if self.cfg.recurrent {
                        let rrow = i * h;
                        let wrec_row = &self.wrec[rrow..rrow + h];
                        for k in 0..h {
                            let sp = self.ws.s_prev[k];
                            if sp != 0.0 {
                                cur += wrec_row[k] * sp;
                            }
                        }
                    }
                    if is_nudged {
                        cur += self.ws.nudge_cur[i];
                    }
                    let xi = Self::sample_zero_mean_noise(phase_rng, self.cfg.noise_sigma);
                    let ui = self.alpha * self.ws.u[i] + cur + xi;
                    let theta_i = if self.cfg.adaptive {
                        THETA_REST + self.cfg.beta_a * self.ws.a[i]
                    } else {
                        THETA_REST
                    };

                    let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };
                    let post_act = 0.5 * spike + 0.5 * self.smooth_activity(ui - theta_i);

                    self.ws.u[i] = if spike > 0.5 { V_RESET } else { ui };
                    if self.cfg.adaptive {
                        self.ws.a[i] = self.rho * self.ws.a[i] + spike;
                    }
                    self.ws.s_now[i] = spike;
                    iter_rates[i] += spike * inv_t;
                    total_spikes += spike;

                    if is_nudged {
                        self.ws.nudged_rates[i] += spike * inv_total;
                        self.ws.nudged_post[i] += post_act * inv_total;
                    } else {
                        self.ws.free_rates[i] += spike * inv_total;
                        self.ws.free_post[i] += post_act * inv_total;
                    }
                }
                self.work.cell_updates += h as u64;

                // Update presynaptic filtered traces for local correlation.
                for (ev, &pre) in self.ws.eps_v_in.iter_mut().zip(frame) {
                    *ev = self.alpha * *ev + pre;
                }
                if self.cfg.recurrent {
                    for (ev, &pre) in self.ws.eps_v_rec.iter_mut().zip(&self.ws.s_prev) {
                        *ev = self.alpha * *ev + pre;
                    }
                }
                if is_nudged {
                    for (acc, &ev) in self.ws.nudged_pre_in.iter_mut().zip(&self.ws.eps_v_in) {
                        *acc += ev * inv_total;
                    }
                    if self.cfg.recurrent {
                        for (acc, &ev) in self.ws.nudged_pre_rec.iter_mut().zip(&self.ws.eps_v_rec)
                        {
                            *acc += ev * inv_total;
                        }
                    }
                    self.work.nudged_phase_steps += 1;
                } else {
                    for (acc, &ev) in self.ws.free_pre_in.iter_mut().zip(&self.ws.eps_v_in) {
                        *acc += ev * inv_total;
                    }
                    if self.cfg.recurrent {
                        for (acc, &ev) in self.ws.free_pre_rec.iter_mut().zip(&self.ws.eps_v_rec) {
                            *acc += ev * inv_total;
                        }
                    }
                    self.work.free_phase_steps += 1;
                }

                self.ws.s_prev.copy_from_slice(&self.ws.s_now);
            }

            // Compute L2 settling residual between consecutive settling iterations.
            let mut diff_sq = 0.0f32;
            for i in 0..h {
                let d = iter_rates[i] - self.ws.prev_rates[i];
                diff_sq += d * d;
            }
            last_residual = (diff_sq / (h as f32)).sqrt();
            self.ws.prev_rates.copy_from_slice(&iter_rates);
            let _ = settle_iter;
        }

        let mean_activity = total_spikes / (h as f32 * total_steps as f32);
        (mean_activity, last_residual)
    }

    fn compute_logits_from_rates(&mut self, rates: &[f32]) {
        let h = self.cfg.hidden;
        let n_classes = self.cfg.n_classes;
        self.ws.logits.clear();
        self.ws.logits.extend_from_slice(&self.bout);
        for c in 0..n_classes {
            let mut z = self.ws.logits[c];
            let wout_row = &self.wout[c * h..(c + 1) * h];
            for i in 0..h {
                z += wout_row[i] * rates[i];
            }
            self.ws.logits[c] = z;
        }
        self.work.cell_updates += n_classes as u64;
    }

    /// Run one two-phase StochEP training step on `ex`.
    ///
    /// Returns per-phase activity and settling residual diagnostics.
    pub fn step(&mut self, ex: &ShdExample) -> StochEpPhaseStats {
        let h = self.cfg.hidden;
        let n_in = self.n_in;
        let n_classes = self.cfg.n_classes;
        let y = ex.label as usize;

        // Coupled ChaCha12 RNG stream for free and nudged phases (Common Random
        // Numbers): guarantees low-variance contrastive estimates and exact
        // zero updates when `nudge_beta == 0.0`.
        let phase_seed = self.rng.next_u64();
        let mut free_rng = Rng::new(phase_seed);
        let mut nudged_rng = Rng::new(phase_seed);

        // 1. Free phase (nudge_beta = 0).
        let (free_activity, free_residual) = self.run_phase(&ex.frames, &mut free_rng, false);

        // Compute free-phase readout logits & probabilities.
        let free_rates_snapshot = self.ws.free_rates.clone();
        self.compute_logits_from_rates(&free_rates_snapshot);
        softmax_into(&self.ws.logits, &mut self.ws.probs);

        // 2. Construct weak local output-coupled nudge current for hidden cells:
        //    I_nudge[i] = nudge_beta * sum_c wout[c, i] * (y_c - p_c)
        StochEpWorkspace::clear_zeroed(&mut self.ws.nudge_cur, h);
        let beta_nudge = self.cfg.nudge_beta;
        if beta_nudge != 0.0 {
            for c in 0..n_classes {
                let err_c = if c == y { 1.0 } else { 0.0 } - self.ws.probs[c];
                let scaled = beta_nudge * err_c;
                let wout_row = &self.wout[c * h..(c + 1) * h];
                for i in 0..h {
                    self.ws.nudge_cur[i] += scaled * wout_row[i];
                }
            }
        }

        // 3. Nudged phase (coupled noise + weak nudge current).
        let (nudged_activity, nudged_residual) = self.run_phase(&ex.frames, &mut nudged_rng, true);

        let stats = StochEpPhaseStats {
            free_activity,
            nudged_activity,
            free_residual,
            nudged_residual,
        };
        self.last_phase_stats = stats;

        // 4. Local contrastive Hebbian weight updates:
        //    When nudge_beta == 0.0, nudged == free bit-identically and all
        //    updates vanish cleanly.
        if beta_nudge == 0.0 {
            return stats;
        }

        let inv_beta = 1.0 / beta_nudge;
        let lr = self.cfg.lr;
        let wd = self.cfg.weight_decay;
        let mut updates = 0u64;

        // Readout contrastive update: Δwout[c, i] = (lr / beta) * (y_nudged_c * r_nudged_i - p_free_c * r_free_i)
        // where y_nudged_c = p_free_c + beta * (target_c - p_free_c).
        for c in 0..n_classes {
            let p_free = self.ws.probs[c];
            let target = if c == y { 1.0f32 } else { 0.0 };
            let y_nudged = p_free + beta_nudge * (target - p_free);
            let wout_row = &mut self.wout[c * h..(c + 1) * h];
            for i in 0..h {
                let corr_diff = y_nudged * self.ws.nudged_rates[i] - p_free * self.ws.free_rates[i];
                if corr_diff != 0.0 {
                    wout_row[i] += lr * inv_beta * corr_diff;
                    updates += 1;
                }
            }
            let b_diff = y_nudged - p_free;
            if b_diff != 0.0 {
                self.bout[c] += lr * inv_beta * b_diff;
                updates += 1;
            }
        }

        // Input and recurrent hidden contrastive Hebbian updates:
        // Δw_ij = (lr / beta) * (post_nudged_i * pre_nudged_j - post_free_i * pre_free_j) - wd * w_ij
        for i in 0..h {
            let post_n = self.ws.nudged_post[i];
            let post_f = self.ws.free_post[i];
            let row = i * n_in;
            for j in 0..n_in {
                let corr_diff = post_n * self.ws.nudged_pre_in[j] - post_f * self.ws.free_pre_in[j];
                if corr_diff != 0.0 {
                    let w = &mut self.win[row + j];
                    *w = (*w + lr * inv_beta * corr_diff - wd * *w).clamp(-4.0, 4.0);
                    updates += 1;
                }
            }
            if self.cfg.recurrent {
                let rrow = i * h;
                for k in 0..h {
                    if i == k {
                        continue; // zero diagonal invariant
                    }
                    let corr_diff =
                        post_n * self.ws.nudged_pre_rec[k] - post_f * self.ws.free_pre_rec[k];
                    if corr_diff != 0.0 {
                        let w = &mut self.wrec[rrow + k];
                        *w = (*w + lr * inv_beta * corr_diff - wd * *w).clamp(-2.0, 2.0);
                        updates += 1;
                    }
                }
            }
        }
        self.work.plasticity_updates += updates;

        stats
    }

    /// Evaluate on `test` using the free settling phase (deterministic noise
    /// disabled during evaluation for clean readout measurement).
    pub fn evaluate_detailed(&mut self, test: &[ShdExample]) -> AlifEval {
        self.evaluate_with_probe(test).eval
    }

    /// Evaluate on `test`, returning predictions, pre-readout states, and
    /// phase diagnostics for `ReadoutAudit` / `StimulusProbe`.
    pub fn evaluate_with_probe(&mut self, test: &[ShdExample]) -> StochEpProbeEval {
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        let mut activity_sum = 0.0f32;
        let mut residual_sum = 0.0f32;
        let mut pred_counts = vec![0usize; self.cfg.n_classes];
        let mut predictions = Vec::with_capacity(test.len());
        let mut pre_readout_states = Vec::with_capacity(test.len());

        let saved_sigma = self.cfg.noise_sigma;
        self.cfg.noise_sigma = 0.0;
        let mut eval_rng = Rng::new(0xE0A1_570C_4E90_0001);

        for ex in test {
            let (activity, residual) = self.run_phase(&ex.frames, &mut eval_rng, false);
            activity_sum += activity;
            residual_sum += residual;
            let rates = self.ws.free_rates.clone();
            self.compute_logits_from_rates(&rates);
            pre_readout_states.push(rates);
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
        self.cfg.noise_sigma = saved_sigma;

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
        let mut phase_stats = self.last_phase_stats;
        if phase_stats.free_activity == 0.0 {
            phase_stats.free_activity = activity_sum / n;
            phase_stats.free_residual = residual_sum / n;
        }
        StochEpProbeEval {
            eval,
            predictions,
            pre_readout_states,
            phase_stats,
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
            label: STOCHEP_LABEL,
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

    /// Train for `epochs` and return full probe evaluation + phase stability stats.
    pub fn train_and_evaluate_with_probe(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> StochEpProbeEval {
        assert!(!train.is_empty(), "StochEpArm needs training data");
        assert!(!test.is_empty(), "StochEpArm needs test data");

        for _ in 0..epochs {
            let mut free_act = 0.0f32;
            let mut nudged_act = 0.0f32;
            let mut free_res = 0.0f32;
            let mut nudged_res = 0.0f32;
            for ex in train {
                let s = self.step(ex);
                free_act += s.free_activity;
                nudged_act += s.nudged_activity;
                free_res += s.free_residual;
                nudged_res += s.nudged_residual;
            }
            let n = train.len() as f32;
            self.last_phase_stats = StochEpPhaseStats {
                free_activity: free_act / n,
                nudged_activity: nudged_act / n,
                free_residual: free_res / n,
                nudged_residual: nudged_res / n,
            };
            if !self.last_phase_stats.free_activity.is_finite()
                || !self.last_phase_stats.nudged_activity.is_finite()
                || !self.weights_finite()
            {
                return StochEpProbeEval {
                    eval: AlifEval::diverged(),
                    predictions: vec![0; test.len()],
                    pre_readout_states: vec![vec![0.0; self.cfg.hidden]; test.len()],
                    phase_stats: self.last_phase_stats,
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
        let train = toy_temporal_dataset(20, 16, 10, 4, 111);
        let test = toy_temporal_dataset(16, 16, 10, 4, 222);
        let cfg = StochEpConfig::rec_alif(24, 4, 0.02, 3, 2, 0.2);

        let mut a = StochEpArm::new(&train[0], cfg, 42);
        let mut b = StochEpArm::new(&train[0], cfg, 42);

        let ea = a.train_and_evaluate_with_probe(3, &train, &test);
        let eb = b.train_and_evaluate_with_probe(3, &train, &test);

        assert_eq!(ea.eval.accuracy.to_bits(), eb.eval.accuracy.to_bits());
        assert_eq!(ea.eval.loss.to_bits(), eb.eval.loss.to_bits());
        assert_eq!(
            ea.phase_stats.free_activity.to_bits(),
            eb.phase_stats.free_activity.to_bits()
        );
        assert_eq!(
            ea.phase_stats.nudged_activity.to_bits(),
            eb.phase_stats.nudged_activity.to_bits()
        );
        assert_eq!(a.win(), b.win());
        assert_eq!(a.wrec(), b.wrec());
        assert_eq!(a.wout(), b.wout());
        assert_eq!(a.bout(), b.bout());
        assert_eq!(a.work_counters(), b.work_counters());
    }

    #[test]
    fn zero_nudge_strength_produces_exact_zero_updates() {
        let train = toy_temporal_dataset(12, 16, 10, 4, 333);
        let cfg = StochEpConfig::rec_alif(16, 4, 0.05, 1, 2, 0.0);
        let mut arm = StochEpArm::new(&train[0], cfg, 77);

        let win_before = arm.win().to_vec();
        let wrec_before = arm.wrec().to_vec();
        let wout_before = arm.wout().to_vec();
        let bout_before = arm.bout().to_vec();

        for ex in &train {
            let stats = arm.step(ex);
            // Coupled ChaCha12 noise + zero nudge ⇒ free and nudged phases are bit-identical.
            assert_eq!(
                stats.free_activity.to_bits(),
                stats.nudged_activity.to_bits(),
                "zero nudge must yield identical free and nudged firing activity"
            );
            assert_eq!(
                stats.free_residual.to_bits(),
                stats.nudged_residual.to_bits(),
                "zero nudge must yield identical free and nudged settling residuals"
            );
        }

        assert_eq!(arm.win(), win_before.as_slice());
        assert_eq!(arm.wrec(), wrec_before.as_slice());
        assert_eq!(arm.wout(), wout_before.as_slice());
        assert_eq!(arm.bout(), bout_before.as_slice());
        assert_eq!(arm.work_counters().plasticity_updates, 0);
        // Both free and nudged forward phases were still honestly accounted.
        assert_eq!(
            arm.work_counters().free_phase_steps,
            arm.work_counters().nudged_phase_steps
        );
        assert!(arm.work_counters().free_phase_steps > 0);
    }

    #[test]
    fn charges_both_free_and_nudged_phases_to_work_counters() {
        let train = toy_temporal_dataset(8, 16, 10, 4, 444);
        let cfg = StochEpConfig::rec_alif(16, 4, 0.03, 1, 2, 0.25);
        let mut arm = StochEpArm::new(&train[0], cfg, 19);

        arm.step(&train[0]);
        let work = arm.work_counters();
        // 1 example × 10 timesteps × 2 settling_steps = 20 steps per phase.
        assert_eq!(work.free_phase_steps, 20);
        assert_eq!(work.nudged_phase_steps, 20);
        // Cell updates include both free (20*16) + nudged (20*16) + readout (4).
        assert_eq!(work.cell_updates, 20 * 16 * 2 + 4);
    }

    #[test]
    fn learns_toy_task_within_healthy_activity_band() {
        let train = toy_temporal_dataset(40, 16, 10, 4, 505);
        let test = toy_temporal_dataset(24, 16, 10, 4, 606);
        let cfg = StochEpConfig::rec_alif(24, 4, 0.05, 8, 2, 0.25);
        let mut arm = StochEpArm::new(&train[0], cfg, 88);
        let out = arm.train_and_evaluate_with_probe(8, &train, &test);

        assert!(!out.eval.diverged);
        assert!(
            (ACTIVITY_MIN..=ACTIVITY_MAX).contains(&out.phase_stats.free_activity),
            "free activity {} outside [{}, {}]",
            out.phase_stats.free_activity,
            ACTIVITY_MIN,
            ACTIVITY_MAX
        );
        assert!(
            (ACTIVITY_MIN..=ACTIVITY_MAX).contains(&out.phase_stats.nudged_activity),
            "nudged activity {} outside [{}, {}]",
            out.phase_stats.nudged_activity,
            ACTIVITY_MIN,
            ACTIVITY_MAX
        );
        assert!(
            out.eval.accuracy > 0.50,
            "expected StochEP to learn toy 4-class task above 0.50, got {}",
            out.eval.accuracy
        );
    }
}
