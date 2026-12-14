//! Recurrent ALIF e-prop with dual-timescale temporal eligibility and local rate homeostasis.
//!
//! Production-path strictly synapse-local learner for temporal spike-order credit
//! assignment without autograd, dense matrix-multiply kernels, or external ML frameworks.
//!
//! # Dynamics
//!
//! Each hidden neuron `i` maintains membrane potential `u_i` with leak
//! `alpha = exp(-1 / tau_m)` and adaptive threshold `theta_i(t) = THETA_REST + beta_a * a_i(t-1)`
//! with adaptation decay `rho = exp(-1 / tau_a)`:
//!
//! ```text
//! cur_i(t)   = bin_i + sum_j win[i, j] * x_j(t) + sum_{k != i} wrec[i, k] * z_k(t-1)
//! u_i(t)     = alpha * u_i(t-1) + cur_i(t)
//! theta_i(t) = THETA_REST + beta_a * a_i(t-1)
//! z_i(t)     = H(u_i(t) - theta_i(t))
//! u_i(t)    <- V_RESET if z_i(t) == 1 else u_i(t)
//! a_i(t)     = rho * a_i(t-1) + z_i(t)
//! ```
//!
//! # Online dual-timescale e-prop eligibility
//!
//! Across all timesteps `t = 0..T` (no terminal-only truncation), every input synapse,
//! off-diagonal recurrent synapse, and bias maintains the two-state ALIF eligibility
//! (`eps_v`, `eps_a`) and low-pass filters instantaneous eligibility `e_inst(t)` through
//! paired fast and slow exponential traces (`f_fast`, `f_slow`), matching the dual-timescale
//! semantics of [`crate::eligibility::DualEligibility`].
//!
//! # Credit delivery & local homeostasis
//!
//! Per-neuron credit is delivered by [`crate::credit::FixedRandomFeedback`] with per-step
//! RMS parity normalization. A strictly local homeostatic bias nudge drives silent or
//! hyperactive neurons toward a healthy firing band `[target_rate_low, target_rate_high]`.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::credit::FixedRandomFeedback;
use crate::shared_bptt::DenseTemporalExample;
use crate::shd_eprop_baseline::shd_out_scale;

/// Default surrogate steepness `beta` in `sigma'(x) = 1 / (1 + beta * |x|)^2`.
pub const DEFAULT_ALIF_SURROGATE_BETA: f32 = 5.0;
/// Default dual-timescale mixing weight `alpha` (fast share).
pub const DEFAULT_DUAL_ELIG_ALPHA: f32 = 0.5;
/// Default ratio of fast eligibility filter decay to slow filter decay (`tau_f_fast = tau_f / 2.5`).
pub const DEFAULT_FAST_FILTER_DIVISOR: f32 = 2.5;
/// Default target active fraction for strictly local homeostatic intrinsic plasticity.
/// Equilibrium `E[I(rate >= 0.01)] = DEFAULT_TARGET_ACTIVE_FRAC` keeps hidden active
/// fraction cleanly inside `[0.05, 0.50]`.
pub const DEFAULT_TARGET_ACTIVE_FRAC: f32 = 0.35;
/// Default upper bound of per-neuron firing rate before extra down-regulation.
pub const DEFAULT_TARGET_RATE_HIGH: f32 = 0.25;
/// Default strictly local homeostatic threshold-bias nudge rate.
pub const DEFAULT_HOMEOSTASIS_LR: f32 = 0.004;
/// Activity threshold for counting a neuron as active (matches v148 reporting).
pub const ALIF_ACTIVE_RATE_MIN: f32 = 0.01;
/// Activity threshold for counting a neuron as saturated (matches v148 reporting).
pub const ALIF_SATURATED_RATE_MIN: f32 = 0.99;

/// Configuration for [`RecurrentAlifNet`] and its local e-prop trainer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentAlifConfig {
    pub n_in: usize,
    pub timesteps: usize,
    pub n_classes: usize,
    pub hidden: usize,
    /// Membrane leak time constant `tau_m` (ticks).
    pub tau_m: f32,
    /// Adaptive threshold decay time constant `tau_a` (ticks).
    pub tau_a: f32,
    /// Adaptive threshold coupling `beta_a`.
    pub beta_a: f32,
    /// Surrogate steepness `beta`.
    pub surrogate_beta: f32,
    /// Slow eligibility/readout low-pass filter time constant `tau_f` (ticks).
    pub tau_f: f32,
    /// Dual-timescale fast-vs-slow mixing weight in `[0, 1]`.
    pub dual_alpha: f32,
    /// Strictly local homeostatic target active fraction (in `(0, 1)`).
    pub target_active_frac: f32,
    /// Strictly local homeostatic firing-rate ceiling.
    pub target_rate_high: f32,
    /// Strictly local homeostatic threshold-bias nudge rate (`>= 0.0`).
    pub homeostasis_lr: f32,
}

impl RecurrentAlifConfig {
    /// Construct a validated recurrent ALIF configuration.
    pub fn new(
        n_in: usize,
        timesteps: usize,
        n_classes: usize,
        hidden: usize,
        tau_a: f32,
        beta_a: f32,
        tau_f: f32,
    ) -> Self {
        assert!(n_in >= 1, "n_in must be >= 1");
        assert!(timesteps >= 1, "timesteps must be >= 1");
        assert!(n_classes >= 2, "n_classes must be >= 2");
        assert!(
            hidden >= 2,
            "hidden must be >= 2 for recurrent connectivity"
        );
        assert!(tau_a > 0.0 && tau_a.is_finite(), "tau_a must be finite > 0");
        assert!(
            beta_a >= 0.0 && beta_a.is_finite(),
            "beta_a must be finite >= 0"
        );
        assert!(tau_f > 0.0 && tau_f.is_finite(), "tau_f must be finite > 0");
        Self {
            n_in,
            timesteps,
            n_classes,
            hidden,
            tau_m: DEFAULT_TAU_M,
            tau_a,
            beta_a,
            surrogate_beta: DEFAULT_ALIF_SURROGATE_BETA,
            tau_f,
            dual_alpha: DEFAULT_DUAL_ELIG_ALPHA,
            target_active_frac: DEFAULT_TARGET_ACTIVE_FRAC,
            target_rate_high: DEFAULT_TARGET_RATE_HIGH,
            homeostasis_lr: DEFAULT_HOMEOSTASIS_LR,
        }
    }

    /// Membrane leak factor `alpha = exp(-1 / tau_m)`.
    #[inline]
    pub fn alpha(&self) -> f32 {
        (-1.0f32 / self.tau_m).exp()
    }

    /// Adaptation decay factor `rho = exp(-1 / tau_a)`.
    #[inline]
    pub fn rho(&self) -> f32 {
        (-1.0f32 / self.tau_a).exp()
    }

    /// Fast eligibility/readout filter decay factor `kappa_fast = exp(-1 / (tau_f / 4))`.
    #[inline]
    pub fn kappa_fast(&self) -> f32 {
        let tau_fast = (self.tau_f / DEFAULT_FAST_FILTER_DIVISOR).max(0.5);
        (-1.0f32 / tau_fast).exp()
    }

    /// Slow eligibility/readout filter decay factor `kappa_slow = exp(-1 / tau_f)`.
    #[inline]
    pub fn kappa_slow(&self) -> f32 {
        (-1.0f32 / self.tau_f).exp()
    }

    /// Geometric normalization sum `sum_{t=0}^{T-1} kappa^t` so filtered rates stay in `[0, 1]`.
    #[inline]
    pub fn filter_norm(&self, kappa: f32) -> f32 {
        let mut sum = 0.0f32;
        let mut pow = 1.0f32;
        for _ in 0..self.timesteps {
            sum += pow;
            pow *= kappa;
        }
        sum.max(f32::EPSILON)
    }
}

/// Sparsity and firing-rate summary across an evaluation split (GC7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentAlifActivity {
    pub mean_rate: f32,
    pub active_fraction: f32,
    pub saturated_fraction: f32,
}

impl RecurrentAlifActivity {
    /// Whether every sparsity metric is finite and within `[0, 1]`.
    #[inline]
    pub fn is_valid(self) -> bool {
        [
            self.mean_rate,
            self.active_fraction,
            self.saturated_fraction,
        ]
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    }
}

/// Diagnostics returned for one training step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentAlifStepDiagnostics {
    pub loss: f32,
    pub modulator_rms: f32,
    pub mean_rate: f32,
}

/// Forward pass summary for evaluation and probing.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentAlifForward {
    pub logits: Vec<f32>,
    pub prediction: u32,
    /// Filtered readout features consumed by the linear readout (`len == hidden`).
    pub features: Vec<f32>,
    /// Per-neuron raw firing rates `spike_count / T` (`len == hidden`).
    pub firing_rates: Vec<f32>,
}

/// Reusable scratch buffers for online forward + dual-timescale eligibility accumulation.
#[derive(Clone, Debug, Default)]
pub struct RecurrentAlifWorkspace {
    pub u: Vec<f32>,
    pub a: Vec<f32>,
    pub s_prev: Vec<f32>,
    pub s_now: Vec<f32>,
    pub surr: Vec<f32>,
    pub r_fast: Vec<f32>,
    pub r_slow: Vec<f32>,
    pub spike_counts: Vec<f32>,
    pub features: Vec<f32>,
    pub firing_rates: Vec<f32>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub delta: Vec<f32>,
    pub mods: Vec<f32>,
    pub active_in: Vec<(usize, f32)>,
    pub active_rec: Vec<usize>,
    // Two-state ALIF eligibility traces (eps_v factored by presynapse)
    pub eps_v_in: Vec<f32>,
    pub eps_v_rec: Vec<f32>,
    pub eps_v_bias: f32,
    pub eps_a_in: Vec<f32>,
    pub eps_a_rec: Vec<f32>,
    pub eps_a_bias: Vec<f32>,
    // Dual-timescale low-pass filtered eligibility traces across 0..T
    pub f_fast_in: Vec<f32>,
    pub f_slow_in: Vec<f32>,
    pub f_fast_rec: Vec<f32>,
    pub f_slow_rec: Vec<f32>,
    pub f_fast_bias: Vec<f32>,
    pub f_slow_bias: Vec<f32>,
    // Combined terminal filtered eligibility F_ji(T-1)
    pub elig_in: Vec<f32>,
    pub elig_rec: Vec<f32>,
    pub elig_bias: Vec<f32>,
}

impl RecurrentAlifWorkspace {
    #[inline]
    fn reset_zeroed(buf: &mut Vec<f32>, len: usize) {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// Shared recurrent ALIF network used by both the local e-prop learner and the
/// parameter-matched BPTT comparators.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentAlifNet {
    pub config: RecurrentAlifConfig,
    /// Input-to-hidden weights (`hidden * n_in`, row-major).
    pub win: Vec<f32>,
    /// Recurrent hidden-to-hidden weights (`hidden * hidden`, row-major, zero diagonal).
    pub wrec: Vec<f32>,
    /// Per-neuron membrane bias (`hidden`).
    pub bin: Vec<f32>,
    /// Readout weights (`n_classes * hidden`, row-major).
    pub wout: Vec<f32>,
    /// Readout bias (`n_classes`).
    pub bout: Vec<f32>,
}

impl RecurrentAlifNet {
    /// Deterministic initialization from `seed` via [`binn_core::Rng`].
    pub fn new(config: RecurrentAlifConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xA11F_E909_0000_00F1);
        let h = config.hidden;
        let n_in = config.n_in;
        let n_classes = config.n_classes;

        let in_scale = 0.8f32 / (n_in as f32).sqrt();
        let rec_scale = 0.5f32 / (h as f32).sqrt();
        let out_scale = shd_out_scale(h);

        let win: Vec<f32> = (0..h * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();

        let mut wrec = vec![0.0f32; h * h];
        for i in 0..h {
            for k in 0..h {
                // Zero self-connection: self-loops confound threshold adaptation.
                if i != k {
                    wrec[i * h + k] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
                }
            }
        }

        // Initialize membrane bias near 0 so neurons are input-selective at start
        // rather than firing unconditionally or collapsing to zero.
        let bin = vec![0.02f32; h];

        let wout: Vec<f32> = (0..n_classes * h)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        let bout = vec![0.0f32; n_classes];

        Self {
            config,
            win,
            wrec,
            bin,
            wout,
            bout,
        }
    }

    /// Exact number of trainable parameters (excluding fixed-zero `wrec` diagonal).
    pub fn trainable_parameter_count(&self) -> usize {
        let h = self.config.hidden;
        let n_in = self.config.n_in;
        let c = self.config.n_classes;
        h * n_in + h * (h - 1) + h + c * h + c
    }

    /// Whether every trainable parameter is finite and the `wrec` diagonal is strictly zero.
    pub fn all_parameters_finite(&self) -> bool {
        let h = self.config.hidden;
        let diag_zero = (0..h).all(|i| self.wrec[i * h + i] == 0.0);
        diag_zero
            && self.win.iter().all(|v| v.is_finite())
            && self.wrec.iter().all(|v| v.is_finite())
            && self.bin.iter().all(|v| v.is_finite())
            && self.wout.iter().all(|v| v.is_finite())
            && self.bout.iter().all(|v| v.is_finite())
    }

    /// Stable FNV-1a bit-exact fingerprint of all trainable parameters (GC3 / no-test-update audit).
    pub fn parameter_fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &v in self
            .win
            .iter()
            .chain(&self.wrec)
            .chain(&self.bin)
            .chain(&self.wout)
            .chain(&self.bout)
        {
            hash ^= v.to_bits() as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }

    /// Fast-sigmoid surrogate derivative `1 / (1 + beta * |u - theta|)^2`.
    #[inline]
    pub fn surrogate(&self, u_minus_theta: f32) -> f32 {
        let d = 1.0 + self.config.surrogate_beta * u_minus_theta.abs();
        1.0 / (d * d)
    }

    /// Validate that an example matches the network's configured dimensions.
    pub fn validate_example(&self, example: &DenseTemporalExample) {
        assert_eq!(example.n_in, self.config.n_in, "example n_in mismatch");
        assert_eq!(
            example.timesteps, self.config.timesteps,
            "example timesteps mismatch"
        );
        assert_eq!(
            example.frames.len(),
            self.config.n_in * self.config.timesteps,
            "example frames length mismatch"
        );
        assert!(
            (example.label as usize) < self.config.n_classes,
            "example label out of range"
        );
    }

    /// Pure forward pass without mutating parameters.
    pub fn forward(&self, example: &DenseTemporalExample) -> RecurrentAlifForward {
        let mut ws = RecurrentAlifWorkspace::default();
        self.forward_into(example, false, &mut ws);
        let prediction = argmax(&ws.logits) as u32;
        RecurrentAlifForward {
            logits: ws.logits,
            prediction,
            features: ws.features,
            firing_rates: ws.firing_rates,
        }
    }

    /// Forward pass into reusable workspace, optionally computing online dual-timescale
    /// e-prop eligibility traces across all timesteps `0..T`.
    pub fn forward_into(
        &self,
        example: &DenseTemporalExample,
        want_elig: bool,
        ws: &mut RecurrentAlifWorkspace,
    ) {
        self.validate_example(example);
        let h = self.config.hidden;
        let n_in = self.config.n_in;
        let t_len = self.config.timesteps;
        let n_classes = self.config.n_classes;

        let alpha = self.config.alpha();
        let rho = self.config.rho();
        let beta_a = self.config.beta_a;
        let kappa_fast = self.config.kappa_fast();
        let kappa_slow = self.config.kappa_slow();
        let dual_alpha = self.config.dual_alpha;

        RecurrentAlifWorkspace::reset_zeroed(&mut ws.u, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.a, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.s_prev, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.s_now, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.surr, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.r_fast, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.r_slow, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.spike_counts, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.features, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.firing_rates, h);
        RecurrentAlifWorkspace::reset_zeroed(&mut ws.logits, n_classes);

        if want_elig {
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.eps_v_in, n_in);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.eps_v_rec, h);
            ws.eps_v_bias = 0.0;
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.eps_a_in, h * n_in);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.eps_a_rec, h * h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.eps_a_bias, h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_fast_in, h * n_in);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_slow_in, h * n_in);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_fast_rec, h * h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_slow_rec, h * h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_fast_bias, h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.f_slow_bias, h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.elig_in, h * n_in);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.elig_rec, h * h);
            RecurrentAlifWorkspace::reset_zeroed(&mut ws.elig_bias, h);
        }

        for t in 0..t_len {
            let frame = &example.frames[t * n_in..(t + 1) * n_in];
            ws.active_in.clear();
            for (j, &v) in frame.iter().enumerate() {
                if v != 0.0 {
                    ws.active_in.push((j, v));
                }
            }
            ws.active_rec.clear();
            for (k, &sp) in ws.s_prev.iter().enumerate() {
                if sp != 0.0 {
                    ws.active_rec.push(k);
                }
            }

            // 1. Update recurrent ALIF neuron states.
            for i in 0..h {
                let mut cur = self.bin[i];
                let in_row = &self.win[i * n_in..(i + 1) * n_in];
                for &(j, v) in &ws.active_in {
                    cur += in_row[j] * v;
                }
                let rec_row = &self.wrec[i * h..(i + 1) * h];
                for &k in &ws.active_rec {
                    if k != i {
                        cur += rec_row[k];
                    }
                }

                let ui = alpha * ws.u[i] + cur;
                let theta_i = THETA_REST + beta_a * ws.a[i];
                let sg = self.surrogate(ui - theta_i);
                ws.surr[i] = sg;

                let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };
                ws.u[i] = if spike > 0.5 { V_RESET } else { ui };
                ws.a[i] = rho * ws.a[i] + spike;
                ws.s_now[i] = spike;
                ws.spike_counts[i] += spike;
                ws.r_fast[i] = kappa_fast * ws.r_fast[i] + spike;
                ws.r_slow[i] = kappa_slow * ws.r_slow[i] + spike;
            }

            // 2. Online dual-timescale e-prop eligibility traces at EVERY timestep 0..T.
            if want_elig {
                for (ev, &pre) in ws.eps_v_in.iter_mut().zip(frame) {
                    *ev = alpha * *ev + pre;
                }
                for (ev, &pre) in ws.eps_v_rec.iter_mut().zip(&ws.s_prev) {
                    *ev = alpha * *ev + pre;
                }
                ws.eps_v_bias = alpha * ws.eps_v_bias + 1.0;

                for i in 0..h {
                    let sg = ws.surr[i];
                    let decay_a = rho - sg * beta_a;

                    // Input synapses (i, j)
                    let row = i * n_in;
                    let eps_a_row = &mut ws.eps_a_in[row..row + n_in];
                    let f_fast_row = &mut ws.f_fast_in[row..row + n_in];
                    let f_slow_row = &mut ws.f_slow_in[row..row + n_in];
                    for j in 0..n_in {
                        let ev = ws.eps_v_in[j];
                        let next_ea = sg * ev + decay_a * eps_a_row[j];
                        eps_a_row[j] = next_ea;
                        let e_inst = sg * (ev - beta_a * next_ea);
                        f_fast_row[j] = kappa_fast * f_fast_row[j] + e_inst;
                        f_slow_row[j] = kappa_slow * f_slow_row[j] + e_inst;
                    }

                    // Recurrent synapses (i, k); diagonal zeroed once at readout time
                    // so this inner loop stays branch-free for auto-vectorization.
                    let rrow = i * h;
                    let eps_a_rrow = &mut ws.eps_a_rec[rrow..rrow + h];
                    let f_fast_rrow = &mut ws.f_fast_rec[rrow..rrow + h];
                    let f_slow_rrow = &mut ws.f_slow_rec[rrow..rrow + h];
                    for k in 0..h {
                        let ev = ws.eps_v_rec[k];
                        let next_ea = sg * ev + decay_a * eps_a_rrow[k];
                        eps_a_rrow[k] = next_ea;
                        let e_inst = sg * (ev - beta_a * next_ea);
                        f_fast_rrow[k] = kappa_fast * f_fast_rrow[k] + e_inst;
                        f_slow_rrow[k] = kappa_slow * f_slow_rrow[k] + e_inst;
                    }

                    // Bias i
                    let next_ea_b = sg * ws.eps_v_bias + decay_a * ws.eps_a_bias[i];
                    ws.eps_a_bias[i] = next_ea_b;
                    let e_inst_b = sg * (ws.eps_v_bias - beta_a * next_ea_b);
                    ws.f_fast_bias[i] = kappa_fast * ws.f_fast_bias[i] + e_inst_b;
                    ws.f_slow_bias[i] = kappa_slow * ws.f_slow_bias[i] + e_inst_b;
                }
            }

            ws.s_prev.copy_from_slice(&ws.s_now);
        }

        // Combine dual-timescale filtered readout features and raw firing rates.
        let inv_t = 1.0 / t_len as f32;
        for i in 0..h {
            ws.firing_rates[i] = ws.spike_counts[i] * inv_t;
            ws.features[i] = dual_alpha * ws.r_fast[i] + (1.0 - dual_alpha) * ws.r_slow[i];
        }

        // Linear readout logits.
        for c in 0..n_classes {
            let mut sum = self.bout[c];
            let out_row = &self.wout[c * h..(c + 1) * h];
            for i in 0..h {
                sum += out_row[i] * ws.features[i];
            }
            ws.logits[c] = sum;
        }

        // Combine dual-timescale filtered eligibility traces F_ji(T-1).
        if want_elig {
            let w_fast = dual_alpha;
            let w_slow = 1.0 - dual_alpha;
            for idx in 0..h * n_in {
                ws.elig_in[idx] = w_fast * ws.f_fast_in[idx] + w_slow * ws.f_slow_in[idx];
            }
            for idx in 0..h * h {
                ws.elig_rec[idx] = w_fast * ws.f_fast_rec[idx] + w_slow * ws.f_slow_rec[idx];
            }
            for i in 0..h {
                ws.elig_rec[i * h + i] = 0.0;
                ws.elig_bias[i] = w_fast * ws.f_fast_bias[i] + w_slow * ws.f_slow_bias[i];
            }
        }
    }

    /// Evaluate accuracy without mutating parameters.
    pub fn accuracy(&self, examples: &[DenseTemporalExample]) -> f32 {
        assert!(!examples.is_empty(), "examples must be non-empty");
        let before = self.parameter_fingerprint();
        let mut ws = RecurrentAlifWorkspace::default();
        let mut correct = 0usize;
        for ex in examples {
            self.forward_into(ex, false, &mut ws);
            if argmax(&ws.logits) as u32 == ex.label {
                correct += 1;
            }
        }
        assert_eq!(
            before,
            self.parameter_fingerprint(),
            "evaluation mutated RecurrentAlifNet parameters"
        );
        correct as f32 / examples.len() as f32
    }

    /// Evaluate hidden population sparsity metrics without mutating parameters (GC7).
    pub fn activity_summary(&self, examples: &[DenseTemporalExample]) -> RecurrentAlifActivity {
        assert!(!examples.is_empty(), "examples must be non-empty");
        let before = self.parameter_fingerprint();
        let mut ws = RecurrentAlifWorkspace::default();
        let mut sum_rate = 0.0f64;
        let mut active = 0usize;
        let mut saturated = 0usize;
        let mut count = 0usize;
        for ex in examples {
            self.forward_into(ex, false, &mut ws);
            for &rate in &ws.firing_rates {
                sum_rate += f64::from(rate);
                if rate >= ALIF_ACTIVE_RATE_MIN {
                    active += 1;
                }
                if rate >= ALIF_SATURATED_RATE_MIN {
                    saturated += 1;
                }
                count += 1;
            }
        }
        assert_eq!(
            before,
            self.parameter_fingerprint(),
            "activity_summary mutated RecurrentAlifNet parameters"
        );
        let denom = count as f32;
        RecurrentAlifActivity {
            mean_rate: (sum_rate / count as f64) as f32,
            active_fraction: active as f32 / denom,
            saturated_fraction: saturated as f32 / denom,
        }
    }

    /// Evaluate frozen modulator RMS over `examples` without applying updates.
    pub fn modulator_rms(
        &self,
        examples: &[DenseTemporalExample],
        feedback: &FixedRandomFeedback,
    ) -> f32 {
        assert!(!examples.is_empty(), "examples must be non-empty");
        let before = self.parameter_fingerprint();
        let h = self.config.hidden;
        let mut ws = RecurrentAlifWorkspace::default();
        let mut sq_sum = 0.0f64;
        let mut count = 0usize;
        for ex in examples {
            self.forward_into(ex, false, &mut ws);
            softmax_into(&ws.logits, &mut ws.probs);
            ws.delta.clear();
            ws.delta.extend_from_slice(&ws.probs);
            ws.delta[ex.label as usize] -= 1.0;

            let credit = feedback.project(&ws.delta);
            ws.mods.clear();
            ws.mods.extend_from_slice(credit.values());
            normalize_hidden_modulator(&mut ws.mods, &ws.delta, h);
            for &m in &ws.mods {
                sq_sum += f64::from(m) * f64::from(m);
                count += 1;
            }
        }
        assert_eq!(
            before,
            self.parameter_fingerprint(),
            "modulator_rms mutated RecurrentAlifNet parameters"
        );
        (sq_sum / count as f64).sqrt() as f32
    }
}

/// Strictly synapse-local recurrent ALIF e-prop step with `FixedRandomFeedback`,
/// per-step RMS parity normalization, and local rate homeostasis.
pub fn alif_eprop_step(
    model: &mut RecurrentAlifNet,
    feedback: &FixedRandomFeedback,
    example: &DenseTemporalExample,
    lr: f32,
    ws: &mut RecurrentAlifWorkspace,
) -> Result<RecurrentAlifStepDiagnostics, String> {
    assert!(lr > 0.0 && lr.is_finite(), "lr must be finite > 0");
    let h = model.config.hidden;
    let n_in = model.config.n_in;
    let n_classes = model.config.n_classes;

    model.forward_into(example, true, ws);
    softmax_into(&ws.logits, &mut ws.probs);
    let target = example.label as usize;
    let loss = -ws.probs[target].max(1e-7).ln();
    if !loss.is_finite() {
        return Err("non-finite loss in alif_eprop_step".into());
    }

    ws.delta.clear();
    ws.delta.extend_from_slice(&ws.probs);
    ws.delta[target] -= 1.0;

    // Project error through immutable FixedRandomFeedback and apply RMS parity normalization.
    let credit = feedback.project(&ws.delta);
    ws.mods.clear();
    ws.mods.extend_from_slice(credit.values());
    normalize_hidden_modulator(&mut ws.mods, &ws.delta, h);
    let mod_rms = root_mean_square(&ws.mods, h as f32);
    if !mod_rms.is_finite() {
        return Err("non-finite hidden modulator in alif_eprop_step".into());
    }

    // 1. Local delta-rule readout update.
    for c in 0..n_classes {
        let dc = ws.delta[c];
        model.bout[c] -= lr * dc;
        let out_row = &mut model.wout[c * h..(c + 1) * h];
        for i in 0..h {
            out_row[i] -= lr * dc * ws.features[i];
        }
    }

    // 2. Strictly synapse-local three-factor update on win, wrec, and bin
    //    plus strictly local homeostatic intrinsic plasticity on bin.
    let target_active = model.config.target_active_frac;
    let target_high = model.config.target_rate_high;
    let homeo_lr = model.config.homeostasis_lr;

    let mut mean_rate_sum = 0.0f32;
    for i in 0..h {
        let m = ws.mods[i];
        let step_m = lr * m;

        let in_row = &mut model.win[i * n_in..(i + 1) * n_in];
        let elig_in_row = &ws.elig_in[i * n_in..(i + 1) * n_in];
        for j in 0..n_in {
            in_row[j] -= step_m * elig_in_row[j];
        }

        let rec_row = &mut model.wrec[i * h..(i + 1) * h];
        let elig_rec_row = &ws.elig_rec[i * h..(i + 1) * h];
        for k in 0..h {
            if k != i {
                rec_row[k] -= step_m * elig_rec_row[k];
            } else {
                rec_row[k] = 0.0;
            }
        }

        // Local credit update on membrane bias + strictly local homeostatic intrinsic plasticity:
        // E[target_active - I(rate >= active_min)] = 0 => equilibrium active_fraction ~= target_active.
        let rate_i = ws.firing_rates[i];
        mean_rate_sum += rate_i;
        let active_i = if rate_i >= ALIF_ACTIVE_RATE_MIN {
            1.0f32
        } else {
            0.0
        };
        let mut homeo_nudge = homeo_lr * (target_active - active_i);
        if rate_i > target_high {
            homeo_nudge -= homeo_lr * (rate_i - target_high);
        }
        model.bin[i] = (model.bin[i] - step_m * ws.elig_bias[i] + homeo_nudge).clamp(-1.5, 1.5);
    }

    if !model.all_parameters_finite() {
        return Err("non-finite parameter produced in alif_eprop_step".into());
    }

    Ok(RecurrentAlifStepDiagnostics {
        loss,
        modulator_rms: mod_rms,
        mean_rate: mean_rate_sum / h as f32,
    })
}

/// Train a [`RecurrentAlifNet`] with online dual-timescale e-prop and [`FixedRandomFeedback`].
pub fn train_alif_eprop(
    model: &mut RecurrentAlifNet,
    feedback: &FixedRandomFeedback,
    train: &[DenseTemporalExample],
    epochs: usize,
    lr: f32,
) -> Result<Vec<RecurrentAlifStepDiagnostics>, String> {
    assert!(!train.is_empty(), "train_alif_eprop requires training data");
    assert!(lr > 0.0 && lr.is_finite(), "lr must be finite > 0");
    let mut ws = RecurrentAlifWorkspace::default();
    let mut diagnostics = Vec::with_capacity(epochs.saturating_mul(train.len()));
    for _ in 0..epochs {
        for ex in train {
            diagnostics.push(alif_eprop_step(model, feedback, ex, lr, &mut ws)?);
        }
    }
    Ok(diagnostics)
}

/// Deterministic `sqrt(sum(v^2) / divisor)` with conditional f64 widening on overflow,
/// matching `shd_alif.rs:L305-L318`.
pub fn root_mean_square(values: &[f32], divisor: f32) -> f32 {
    let sum = values.iter().map(|v| v * v).sum::<f32>();
    if sum.is_finite() {
        return (sum / divisor).sqrt();
    }
    let wide: f64 = values
        .iter()
        .map(|v| {
            let w = f64::from(*v);
            w * w
        })
        .sum();
    (wide / f64::from(divisor)).sqrt() as f32
}

/// Per-step RMS parity normalization matching `shd_alif.rs:L348-L361`.
pub fn normalize_hidden_modulator(mods: &mut [f32], output_delta: &[f32], hidden: usize) {
    if mods.is_empty() || output_delta.is_empty() {
        return;
    }
    let delta_l2 = root_mean_square(output_delta, 1.0);
    let target_rms = shd_out_scale(hidden) * delta_l2 / 3.0f32.sqrt();
    let actual_rms = root_mean_square(mods, mods.len() as f32);
    if actual_rms > f32::EPSILON && actual_rms.is_finite() && target_rms.is_finite() {
        let scale = target_rms / actual_rms;
        for value in mods {
            *value *= scale;
        }
    }
}

/// Numerically stable softmax into a reusable output buffer.
pub fn softmax_into(logits: &[f32], out: &mut Vec<f32>) {
    out.clear();
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &x in logits {
        let e = (x - max_val).exp();
        out.push(e);
        sum += e;
    }
    let inv = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        1.0 / logits.len() as f32
    };
    for p in out.iter_mut() {
        *p *= inv;
    }
}

/// Deterministic argmax (ties break toward lower class index).
pub fn argmax(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_example(label: u32, early_only: bool) -> DenseTemporalExample {
        let n_in = 8;
        let timesteps = 32;
        let mut frames = vec![0.0f32; timesteps * n_in];
        // Inject a motif at t = 7..11 (far from terminal t = 31).
        for offset in 0..4 {
            let t = 7 + offset;
            let ch = (label as usize * 2 + offset) % n_in;
            frames[t * n_in + ch] = 1.0;
        }
        if !early_only {
            for offset in 0..4 {
                let t = 15 + offset;
                let ch = (label as usize + offset) % n_in;
                frames[t * n_in + ch] = 1.0;
            }
        }
        DenseTemporalExample {
            frames,
            timesteps,
            n_in,
            label,
        }
    }

    #[test]
    fn early_motif_eligibility_persists_to_readout_window() {
        let cfg = RecurrentAlifConfig::new(8, 32, 4, 16, 16.0, 0.2, 16.0);
        let net = RecurrentAlifNet::new(cfg, 42);
        let ex = synthetic_example(0, true);
        let mut ws = RecurrentAlifWorkspace::default();
        net.forward_into(&ex, true, &mut ws);

        let max_in_elig = ws
            .elig_in
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            max_in_elig > 1e-4,
            "early motif at t=7..10 must persist into terminal filtered eligibility F_ji(T-1), got {max_in_elig}"
        );
    }

    #[test]
    fn same_seed_replay_is_bit_exact() {
        let cfg = RecurrentAlifConfig::new(8, 32, 4, 16, 16.0, 0.2, 12.0);
        let train: Vec<_> = (0..4).map(|c| synthetic_example(c, false)).collect();
        let fb = FixedRandomFeedback::new(cfg.hidden, cfg.n_classes, 99);

        let mut net_a = RecurrentAlifNet::new(cfg, 77);
        let diag_a = train_alif_eprop(&mut net_a, &fb, &train, 5, 0.02).unwrap();

        let mut net_b = RecurrentAlifNet::new(cfg, 77);
        let diag_b = train_alif_eprop(&mut net_b, &fb, &train, 5, 0.02).unwrap();

        assert_eq!(net_a.parameter_fingerprint(), net_b.parameter_fingerprint());
        assert_eq!(diag_a, diag_b);
        assert!(net_a.all_parameters_finite());
    }

    #[test]
    fn local_homeostasis_recovers_silent_population() {
        let mut cfg = RecurrentAlifConfig::new(8, 32, 4, 16, 16.0, 0.2, 12.0);
        cfg.homeostasis_lr = 0.015;
        let mut net = RecurrentAlifNet::new(cfg, 13);
        // Force all neurons silent via strongly negative initial bias.
        for b in &mut net.bin {
            *b = -0.35;
        }
        let train: Vec<_> = (0..4).map(|c| synthetic_example(c, false)).collect();
        let before_act = net.activity_summary(&train);
        assert_eq!(before_act.active_fraction, 0.0);

        let fb = FixedRandomFeedback::new(cfg.hidden, cfg.n_classes, 13);
        train_alif_eprop(&mut net, &fb, &train, 60, 0.01).unwrap();
        let after_act = net.activity_summary(&train);
        assert!(
            after_act.active_fraction >= 0.05 && after_act.active_fraction <= 0.50,
            "homeostasis should lift silent population into [0.05, 0.50], got {}",
            after_act.active_fraction
        );
    }

    #[test]
    fn zero_diagonal_and_parameter_count_invariants_hold() {
        let cfg = RecurrentAlifConfig::new(8, 32, 4, 16, 16.0, 0.2, 12.0);
        let mut net = RecurrentAlifNet::new(cfg, 5);
        assert_eq!(
            net.trainable_parameter_count(),
            16 * 8 + 16 * 15 + 16 + 4 * 16 + 4
        );
        let train: Vec<_> = (0..4).map(|c| synthetic_example(c, false)).collect();
        let fb = FixedRandomFeedback::new(cfg.hidden, cfg.n_classes, 5);
        train_alif_eprop(&mut net, &fb, &train, 3, 0.02).unwrap();
        for i in 0..cfg.hidden {
            assert_eq!(net.wrec[i * cfg.hidden + i], 0.0);
        }
    }
}
