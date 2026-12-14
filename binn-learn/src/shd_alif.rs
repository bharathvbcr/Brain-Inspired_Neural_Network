//! Recurrent / adaptive-threshold SHD architecture with matched-scale credit arms.
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.** GC1-exempt reference module.
//!
//! # Why this module exists
//!
//! The `c1-shd-cal-*` suite reports DFA ≈ 0.234 on SHD (20 classes, chance 0.05)
//! and reads that as a statement about local credit assignment. It is not
//! necessarily one. [`crate::shd_eprop_baseline::ShdArch`] is **feed-forward with
//! no `W_rec` and a fixed threshold**, and the published local-learning
//! literature is explicit that both ingredients are required on this dataset:
//!
//! > "when using local plasticity, threshold adaptation in spiking neurons and a
//! > recurrent topology are necessary to learn spatio-temporal patterns with a
//! > rich temporal structure"
//! > — Quintana et al., *ETLP: event-based three-factor local plasticity for
//! > online learning with neuromorphic hardware*, Neuromorph. Comput. Eng. 2024
//!
//! For reference on the same dataset: ETLP (fully local, three-factor,
//! hardware-targeted) reaches **74.59%**; e-prop reaches **80.79%**; BPTT with
//! learned delays reaches **95.1%**. A 0.234 result is therefore ~3× below the
//! nearest comparable local rule, and the leading hypothesis is that the
//! *architecture*, not the locality of the rule, is the binding constraint.
//!
//! This module makes that hypothesis falsifiable by exposing the two ingredients
//! as independent ablation axes:
//!
//! | Axis | `false` | `true` |
//! |---|---|---|
//! | [`ShdAlifConfig::recurrent`] | feed-forward (reproduces the current result) | `W_rec` with zero diagonal |
//! | [`ShdAlifConfig::adaptive`] | fixed `θ = THETA_REST` | `θ_i(t) = THETA_REST + β_a · a_i(t)` |
//!
//! Running the 2×2 answers a question the existing suite cannot: **is 0.234 a
//! limit of local credit assignment, or a limit of a feed-forward fixed-threshold
//! forward model?**
//!
//! # Modulator-scale parity is enforced here by construction
//!
//! Every arm's hidden modulator is built at the same scale
//! ([`crate::shd_eprop_baseline::shd_out_scale`]) and its realised RMS is
//! recorded via [`ModulatorScale`]. This is the defect that made the original
//! e-prop ceiling score *below* its own DFA treatment (a ~56× effective
//! learning-rate deficit at `h = 128`); it must not recur here.
//!
//! # ALIF eligibility state
//!
//! Every trainable input and recurrent synapse carries the two surrogate ALIF
//! states disclosed by the protocol:
//! `ε_v ← α·ε_v + pre`,
//! `ε_a ← σ'·ε_v + (ρ − σ'·β_a)·ε_a`, and
//! `e = σ'·(ε_v − β_a·ε_a)`.
//! Fixed-threshold cells use the same implementation with `β_a = 0`, which
//! avoids changing eligibility semantics across the architecture ablation.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::credit::{
    CreditSignal, LearnedReinforceFeedback, ReinforceFeedback, RunningMeanBaseline,
};
use crate::matched_deep_gradient::ModulatorScale;
use crate::shd_attention::{attention_forward, AttentionConfig, AttentionParams};
use crate::shd_eprop_baseline::{
    shd_out_scale, ShdArmReport, ShdExample, SILENCE_FREE_INPUT_SCALE,
};

/// Stable arm labels.
pub const SHD_ALIF_DFA_LABEL: &str = "SHD_ALIF_DFA";
pub const SHD_ALIF_EPROP_LABEL: &str = "SHD_ALIF_EPROP_CEILING";
pub const SHD_ALIF_BROADCAST_LABEL: &str = "SHD_ALIF_BROADCAST_PM1";
pub const SHD_ALIF_RL_REINFORCE_FB_LABEL: &str = "SHD_ALIF_RL_REINFORCE_FB";
pub const SHD_ALIF_RL_LEARNED_FB_LABEL: &str = "SHD_ALIF_RL_LEARNED_FB";

/// Maximum permitted spectral radius (upper-bounded by spectral norm `||W_rec||_2`)
/// for recurrent weights, strictly below the `1 / 2.5 = 0.40` surrogate peak
/// stability boundary derived in `results/WEIGHT_SPACE_PROGRAMMING.md`.
pub const MAX_RECURRENT_SPECTRAL_RADIUS: f32 = 0.35;

/// Default adaptation time constant (matches `binn_engine::TAU_THETA`).
pub const DEFAULT_TAU_A: f32 = 20.0;
/// Default adaptation strength.
pub const DEFAULT_BETA_A: f32 = 0.18;

/// Which credit pathway drives the hidden layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShdAlifRule {
    /// Fixed random feedback, scale-matched to the readout.
    Dfa,
    /// Transported readout weights (the ceiling).
    EpropCeiling,
    /// Scalar ±1 reward broadcast to every hidden unit.
    BroadcastPm1,
    /// Directional REINFORCE projected through frozen per-unit feedback `B_i`.
    RlReinforceFb,
    /// Directional REINFORCE projected through online-learned per-unit feedback `B_i`.
    RlLearnedFb,
}

impl ShdAlifRule {
    pub const fn label(self) -> &'static str {
        match self {
            ShdAlifRule::Dfa => SHD_ALIF_DFA_LABEL,
            ShdAlifRule::EpropCeiling => SHD_ALIF_EPROP_LABEL,
            ShdAlifRule::BroadcastPm1 => SHD_ALIF_BROADCAST_LABEL,
            ShdAlifRule::RlReinforceFb => SHD_ALIF_RL_REINFORCE_FB_LABEL,
            ShdAlifRule::RlLearnedFb => SHD_ALIF_RL_LEARNED_FB_LABEL,
        }
    }

    /// Whether this arm is a reference rather than a hypothesis under test.
    pub const fn is_ceiling(self) -> bool {
        matches!(self, ShdAlifRule::EpropCeiling)
    }
}

/// Ablation + training configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShdAlifConfig {
    pub hidden: usize,
    pub n_classes: usize,
    pub lr: f32,
    /// Surrogate steepness `β` in `σ'(u−θ) = 1/(1 + β|u−θ|)²`.
    pub beta: f32,
    pub epochs: usize,
    /// **Ablation axis 1**: enable `W_rec`.
    pub recurrent: bool,
    /// **Ablation axis 2**: enable the adaptive threshold.
    pub adaptive: bool,
    pub tau_a: f32,
    pub beta_a: f32,
    /// **Ablation axis 3**: a *frozen* time-axis attention read-out.
    ///
    /// The block is drawn once and never updated. Nothing is backpropagated
    /// through it, and it contributes no credit to the hidden layer — it is a
    /// fixed temporal feature extractor whose pooled output is concatenated onto
    /// the rate vector the read-out already sees. The read-out remains a single
    /// layer trained by the same local rule as before, so **this arm is exactly
    /// as local as the arm it extends**.
    ///
    /// That is what makes it a G2-relevant measurement rather than another
    /// gradient reference. This module's own opening question is whether 0.234
    /// is "a limit of local credit assignment, or a limit of a feed-forward
    /// fixed-threshold forward model". Frozen temporal mixing sharpens it: if
    /// adding memory to the *forward model*, with the credit machinery untouched,
    /// moves the local arm, then the binding constraint was the forward model.
    pub attention: Option<AttentionConfig>,
}

impl ShdAlifConfig {
    /// Baseline matching the existing feed-forward fixed-threshold arch.
    pub fn feedforward_fixed(hidden: usize, n_classes: usize, lr: f32, epochs: usize) -> Self {
        Self {
            hidden,
            n_classes,
            lr,
            beta: 5.0,
            epochs,
            recurrent: false,
            adaptive: false,
            tau_a: DEFAULT_TAU_A,
            beta_a: DEFAULT_BETA_A,
            attention: None,
        }
    }

    /// Attach a frozen attention read-out. `None` restores the base arm exactly.
    pub fn with_frozen_attention(mut self, attention: Option<AttentionConfig>) -> Self {
        self.attention = attention;
        self
    }

    pub fn with_recurrent(mut self, on: bool) -> Self {
        self.recurrent = on;
        self
    }

    pub fn with_adaptive(mut self, on: bool) -> Self {
        self.adaptive = on;
        self
    }

    /// Short cell label for report rows, e.g. `rec+alif`.
    pub fn arch_label(&self) -> &'static str {
        match (self.recurrent, self.adaptive) {
            (false, false) => "ff+fixed",
            (false, true) => "ff+alif",
            (true, false) => "rec+fixed",
            (true, true) => "rec+alif",
        }
    }
}

/// Recurrent / adaptive-threshold feed-forward-or-recurrent LIF with a linear
/// multiclass rate readout.
#[derive(Clone, Debug)]
pub struct ShdAlifArch {
    pub hidden: usize,
    pub n_in: usize,
    pub t: usize,
    pub n_classes: usize,
    beta: f32,
    alpha: f32,
    rho: f32,
    beta_a: f32,
    adaptive: bool,
    recurrent: bool,
    /// `hidden × n_in`
    win: Vec<f32>,
    /// `hidden × hidden`, zero when `!recurrent`, zero diagonal always.
    wrec: Vec<f32>,
    /// `n_classes × feature_len`
    wout: Vec<f32>,
    bout: Vec<f32>,
    /// Frozen. Never appears on the left of an assignment after construction.
    attn: Option<AttentionParams>,
    /// `hidden`, or `hidden + d_model` when a frozen attention block is attached.
    feature_len: usize,
}

/// Per-example forward products needed by every update rule.
#[cfg(test)]
struct AlifForward {
    /// `hidden × n_in`
    e_in: Vec<f32>,
    /// `hidden × hidden`, empty when `!recurrent`
    e_rec: Vec<f32>,
    logits: Vec<f32>,
    /// What the read-out consumes: the per-unit hidden rates, followed by the
    /// frozen attention block's pooled output when one is attached. The first
    /// `hidden` entries are the rates; there is no separate copy of them,
    /// because two fields that must agree eventually stop agreeing.
    features: Vec<f32>,
    /// Mean spikes per neuron per timestep, for sparsity disclosure.
    activity: f32,
}

/// Reusable scratch buffers for [`ShdAlifArch::forward_into`] and [`ShdAlifArm::step`],
/// eliminating per-example heap allocations across multi-epoch training and evaluation.
#[derive(Clone, Debug, Default)]
struct AlifWorkspace {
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
    features: Vec<f32>,
    logits: Vec<f32>,
    active: Vec<(usize, f32)>,
    spike_log: Vec<f32>,
    wout_snapshot: Vec<f32>,
    probs: Vec<f32>,
    mods: Vec<f32>,
}

impl AlifWorkspace {
    #[inline]
    fn clear_zeroed(buf: &mut Vec<f32>, len: usize) {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// Advance the two-state surrogate ALIF eligibility for one synapse.
#[cfg(test)]
#[inline]
fn alif_eligibility_step(
    epsilon_v: &mut f32,
    epsilon_a: &mut f32,
    pre: f32,
    surrogate: f32,
    alpha: f32,
    rho: f32,
    beta_a: f32,
    adaptive: bool,
) -> f32 {
    *epsilon_v = alpha * *epsilon_v + pre;
    if adaptive {
        *epsilon_a = surrogate * *epsilon_v + (rho - surrogate * beta_a) * *epsilon_a;
        surrogate * (*epsilon_v - beta_a * *epsilon_a)
    } else {
        *epsilon_a = 0.0;
        surrogate * *epsilon_v
    }
}

/// Match the realised RMS of a transported output-error vector to the RMS
/// implied by the frozen initial transport scale. Direction is preserved.
///
/// Without this guard, learned readout weights can grow while DFA feedback
/// stays frozen, silently changing the effective hidden-layer learning rate.
/// Sum of squares, widened to f64 **only when the f32 sum overflows**.
///
/// The pattern and the reason are
/// `AMENDMENT_2026-08-03_L2_NORM_CONDITIONAL_WIDENING.md`, applied here on
/// 2026-08-29: `f32::MAX` is ~3.4e38, so a sum of squares overflows once
/// entries reach ~1e19, while the RMS itself — ~1e19 — stays comfortably
/// representable.
///
/// Widening unconditionally would be tidier and is deliberately not what this
/// does: a different summation order moves the result in the last ulp for every
/// call, and these values steer the DFA update. Gating on `!is_finite()` leaves
/// every representable value **bit-identical** and replaces only the ones that
/// were already wrong.
/// `sqrt(sum(v^2) / divisor)`, widened to f64 **only when the f32 sum overflows**.
///
/// The root and the division happen **before** the cast back to f32, and that
/// is the whole point rather than a detail. A first version of this returned
/// the widened *sum* and cast that: for entries around 3e19 the sum is ~2.3e39,
/// which is beyond `f32::MAX`, so it overflowed a second time and the widening
/// bought nothing. The test that caught it is
/// `a_modulator_whose_rms_overflows_is_not_zeroed`, but only after it was
/// strengthened to assert the target RMS instead of merely "not zeroed" —
/// the weaker form passed with the widening reverted entirely.
fn root_mean_square(values: &[f32], divisor: f32) -> f32 {
    let sum = values.iter().map(|v| v * v).sum::<f32>();
    if sum.is_finite() {
        return (sum / divisor).sqrt();
    }
    let wide: f64 = values
        .iter()
        .map(|v| {
            let wide = f64::from(*v);
            wide * wide
        })
        .sum();
    (wide / f64::from(divisor)).sqrt() as f32
}

/// Match the realised RMS of a transported output-error vector to the RMS
/// implied by the frozen initial transport scale. Direction is preserved.
///
/// Without this guard, learned readout weights can grow while DFA feedback
/// stays frozen, silently changing the effective hidden-layer learning rate.
///
/// # The overflow that zeroed the learning signal
///
/// `AUDIT_2026-08-03_RUST_DEFECT_REGISTER.md` §2b named this site and left it
/// unfixed for 26 days, correctly noting there was no bit-identity suite here
/// to show a change harmless. It is fixed now because the conditional-widening
/// pattern *is* that proof: it cannot move a value f32 could already represent.
///
/// `actual_rms` overflowing to `inf` passed the old guard — `inf > f32::EPSILON`
/// is true — and produced `scale = target_rms / inf = 0.0`, which multiplied
/// every entry by zero. **The whole DFA update for that example became exactly
/// zero, the step proceeded, and nothing recorded it.** That is a dynamics
/// corruption, not a reporting one, which makes it worse than the `l2_norm`
/// overflow the amendment above was written for.
///
/// Two changes, and the second matters even after the first:
///
/// 1. Both sums are conditionally widened, so an RMS f32 can represent is
///    computed rather than becoming `inf`.
/// 2. `actual_rms.is_finite()` joins the guard. A norm genuinely beyond
///    `f32::MAX` is still `inf` after widening, and the function must then
///    **leave `mods` alone** rather than scale them by zero — failing closed,
///    exactly as the existing `target_rms.is_finite()` arm already did.
fn normalize_hidden_modulator(mods: &mut [f32], output_delta: &[f32], hidden: usize) {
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

/// Deterministic spectral-norm estimate `||W_rec||_2` via power iteration on
/// `W_rec^T W_rec`. Since `rho(W_rec) <= ||W_rec||_2`, bounding this quantity
/// strictly guarantees `rho(W_rec) <= max_radius` even for non-normal recurrent
/// matrices. Fails closed (`NaN`) if any entry is non-finite.
fn spectral_norm_upper_bound(wrec: &[f32], h: usize) -> f32 {
    if h <= 1 || wrec.is_empty() {
        return 0.0;
    }
    if !wrec.iter().all(|v| v.is_finite()) {
        return f32::NAN;
    }
    let frob = root_mean_square(wrec, 1.0);
    if frob == 0.0 || !frob.is_finite() {
        return frob;
    }

    let mut v: Vec<f32> = (0..h).map(|k| 1.0 + 0.01 * ((k % 7) as f32)).collect();
    let v0_norm = root_mean_square(&v, 1.0);
    for x in &mut v {
        *x /= v0_norm;
    }
    let mut u = vec![0.0f32; h];
    let mut v_next = vec![0.0f32; h];
    let mut sigma = 0.0f32;

    for _ in 0..16 {
        for i in 0..h {
            let row = &wrec[i * h..(i + 1) * h];
            let mut acc = 0.0f32;
            for k in 0..h {
                acc += row[k] * v[k];
            }
            u[i] = acc;
        }
        sigma = root_mean_square(&u, 1.0);
        if sigma <= f32::EPSILON || !sigma.is_finite() {
            return sigma;
        }
        v_next.fill(0.0);
        for i in 0..h {
            let ui = u[i];
            let row = &wrec[i * h..(i + 1) * h];
            for k in 0..h {
                v_next[k] += row[k] * ui;
            }
        }
        let vn = root_mean_square(&v_next, 1.0);
        if vn <= f32::EPSILON || !vn.is_finite() {
            return sigma;
        }
        for k in 0..h {
            v[k] = v_next[k] / vn;
        }
    }
    sigma
}

/// Project `wrec` so its diagonal stays zero and its spectral norm (and thus
/// spectral radius `rho(W_rec)`) stays `<= max_radius`. Fails closed if any
/// entry is non-finite so divergence is reported rather than masked.
fn contract_recurrent_weights(wrec: &mut [f32], h: usize, max_radius: f32) {
    if h <= 1 || wrec.is_empty() {
        return;
    }
    if !wrec.iter().all(|v| v.is_finite()) {
        return;
    }
    for i in 0..h {
        wrec[i * h + i] = 0.0;
    }
    let frob = root_mean_square(wrec, 1.0);
    if !frob.is_finite() || frob <= max_radius {
        return;
    }
    let sigma = spectral_norm_upper_bound(wrec, h);
    if sigma.is_finite() && sigma > max_radius {
        let scale = max_radius / sigma;
        for w in wrec.iter_mut() {
            *w *= scale;
        }
    }
}

/// Per-row zero-mean RMS homeostasis on `win`.
///
/// Prevents uniform negative weight drift on 20-class 700-channel SHD while
/// preserving each hidden neuron's learned receptive-field direction. Fails
/// closed on non-finite rows so genuine divergence is still detected.
fn apply_win_row_homeostasis(win: &mut [f32], h: usize, n_in: usize) {
    if h == 0 || n_in == 0 {
        return;
    }
    let target_rms = (SILENCE_FREE_INPUT_SCALE / (n_in as f32).sqrt()) / 3.0f32.sqrt();
    for i in 0..h {
        let row = &mut win[i * n_in..(i + 1) * n_in];
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        if n_in > 1 {
            let mean = row.iter().sum::<f32>() / n_in as f32;
            if !mean.is_finite() {
                continue;
            }
            for w in row.iter_mut() {
                *w -= mean;
            }
        }
        let rms = root_mean_square(row, n_in as f32);
        if rms > f32::EPSILON && rms.is_finite() {
            let scale = target_rms / rms;
            for w in row.iter_mut() {
                *w *= scale;
            }
        }
    }
}

impl ShdAlifArch {
    pub fn new(ex: &ShdExample, cfg: &ShdAlifConfig, seed: u64) -> Self {
        assert!(ex.n_in >= 1 && ex.t >= 1);
        assert!(cfg.n_classes >= 2 && cfg.hidden >= 1);
        assert!(cfg.beta > 0.0, "surrogate beta must be positive");
        assert!(cfg.tau_a > 0.0, "adaptation tau must be positive");

        let mut rng = Rng::new(seed ^ 0x54D0_A11F_0000_00F1);
        let in_scale = SILENCE_FREE_INPUT_SCALE / (ex.n_in as f32).sqrt();
        let rec_scale = 0.3f32 / (cfg.hidden as f32).sqrt();
        let out_scale = shd_out_scale(cfg.hidden);

        let win: Vec<f32> = (0..cfg.hidden * ex.n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();

        let mut wrec = vec![0.0f32; cfg.hidden * cfg.hidden];
        if cfg.recurrent {
            for i in 0..cfg.hidden {
                for k in 0..cfg.hidden {
                    // No self-connection: a self-loop is a threshold change in
                    // disguise and would confound the adaptive axis.
                    if i != k {
                        wrec[i * cfg.hidden + k] = (rng.next_f32() * 2.0 - 1.0) * rec_scale;
                    }
                }
            }
            contract_recurrent_weights(&mut wrec, cfg.hidden, MAX_RECURRENT_SPECTRAL_RADIUS);
        }

        // Drawn once, from a stream that cannot alias the trained weights, and
        // never touched again. `out_scale` still keys off `hidden` so the
        // attention columns of `wout` start at the same scale as the rate
        // columns - a read-out that started hotter on one half would confound
        // the axis with a learning-rate difference.
        let attn = cfg.attention.map(|config| {
            AttentionParams::deterministic(
                cfg.hidden,
                cfg.n_classes,
                config,
                seed ^ 0x54D0_A11F_4154_544E,
            )
            .expect("frozen attention params")
        });
        let feature_len = cfg.hidden + attn.as_ref().map_or(0, |p| p.config.d_model);

        let wout: Vec<f32> = (0..cfg.n_classes * feature_len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();

        Self {
            hidden: cfg.hidden,
            n_in: ex.n_in,
            t: ex.t,
            n_classes: cfg.n_classes,
            beta: cfg.beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            rho: (-1.0f32 / cfg.tau_a).exp(),
            beta_a: cfg.beta_a,
            adaptive: cfg.adaptive,
            recurrent: cfg.recurrent,
            win,
            wrec,
            wout,
            attn,
            feature_len,
            bout: vec![0.0; cfg.n_classes],
        }
    }

    fn surrogate(&self, u_minus_theta: f32) -> f32 {
        let d = 1.0 + self.beta * u_minus_theta.abs();
        1.0 / (d * d)
    }

    /// Forward pass with eligibility accumulation.
    ///
    /// Input frames are scanned sparsely: SHD is a spike raster, so the active
    /// channel list per timestep is far shorter than `n_in`. Presynaptic voltage
    /// eligibility traces (`eps_v_in`, `eps_v_rec`) depend only on presynaptic
    /// activity and `alpha`, so they are factored into 1-D `[n_in]` and `[h]`
    /// state vectors rather than duplicated across `h` postsynaptic rows.
    #[cfg(test)]
    fn forward(&self, frames: &[f32], want_elig: bool) -> AlifForward {
        let mut ws = AlifWorkspace::default();
        let activity = self.forward_into(frames, want_elig, &mut ws);
        AlifForward {
            e_in: ws.e_in,
            e_rec: ws.e_rec,
            logits: ws.logits,
            features: ws.features,
            activity,
        }
    }

    fn forward_into(&self, frames: &[f32], want_elig: bool, ws: &mut AlifWorkspace) -> f32 {
        let h = self.hidden;
        let n_in = self.n_in;
        let t_len = self.t;
        // The architecture is sized from `train[0]`. If any example has a
        // shorter raster this would index out of bounds deep inside the loop;
        // assert up front so the message names the real problem.
        assert!(
            frames.len() >= t_len * n_in,
            "frame buffer too small: got {} floats, need T*n_in = {}*{} = {}. \
             All SHD examples must share the same (T, n_in) as train[0].",
            frames.len(),
            t_len,
            n_in,
            t_len * n_in
        );

        AlifWorkspace::clear_zeroed(&mut ws.u, h);
        AlifWorkspace::clear_zeroed(&mut ws.a, h);
        AlifWorkspace::clear_zeroed(&mut ws.s_prev, h);
        AlifWorkspace::clear_zeroed(&mut ws.s_now, h);
        AlifWorkspace::clear_zeroed(&mut ws.features, h);
        AlifWorkspace::clear_zeroed(&mut ws.surr, h);

        if want_elig {
            AlifWorkspace::clear_zeroed(&mut ws.e_in, h * n_in);
            AlifWorkspace::clear_zeroed(&mut ws.eps_v_in, n_in);
            if self.adaptive {
                AlifWorkspace::clear_zeroed(&mut ws.eps_a_in, h * n_in);
            } else {
                ws.eps_a_in.clear();
            }
            if self.recurrent {
                AlifWorkspace::clear_zeroed(&mut ws.e_rec, h * h);
                AlifWorkspace::clear_zeroed(&mut ws.eps_v_rec, h);
                if self.adaptive {
                    AlifWorkspace::clear_zeroed(&mut ws.eps_a_rec, h * h);
                } else {
                    ws.eps_a_rec.clear();
                }
            } else {
                ws.e_rec.clear();
                ws.eps_v_rec.clear();
                ws.eps_a_rec.clear();
            }
        } else {
            ws.e_in.clear();
            ws.e_rec.clear();
            ws.eps_v_in.clear();
            ws.eps_a_in.clear();
            ws.eps_v_rec.clear();
            ws.eps_a_rec.clear();
        }

        ws.active.clear();
        let mut total_spikes = 0.0f32;
        // Only materialised when a frozen block is attached; the base arms keep
        // their existing memory profile.
        ws.spike_log.clear();
        if self.attn.is_some() {
            ws.spike_log.reserve(t_len * h);
        }

        for t in 0..t_len {
            let base = t * n_in;
            let frame = &frames[base..base + n_in];
            ws.active.clear();
            for (j, &v) in frame.iter().enumerate() {
                if v != 0.0 {
                    ws.active.push((j, v));
                }
            }

            for i in 0..h {
                let mut cur = 0.0f32;
                let row = i * n_in;
                let win_row = &self.win[row..row + n_in];
                for &(j, v) in &ws.active {
                    cur += win_row[j] * v;
                }
                if self.recurrent {
                    let rrow = i * h;
                    let wrec_row = &self.wrec[rrow..rrow + h];
                    for k in 0..h {
                        let sp = ws.s_prev[k];
                        if sp != 0.0 {
                            cur += wrec_row[k] * sp;
                        }
                    }
                }

                let ui = self.alpha * ws.u[i] + cur;
                let theta_i = if self.adaptive {
                    THETA_REST + self.beta_a * ws.a[i]
                } else {
                    THETA_REST
                };
                let sg = self.surrogate(ui - theta_i);
                ws.surr[i] = sg;
                let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };
                ws.u[i] = if spike > 0.5 { V_RESET } else { ui };
                if self.adaptive {
                    ws.a[i] = self.rho * ws.a[i] + spike;
                }
                ws.s_now[i] = spike;
                ws.features[i] += spike;
                total_spikes += spike;
            }

            if self.attn.is_some() {
                ws.spike_log.extend_from_slice(&ws.s_now);
            }

            if want_elig {
                for (ev, &pre) in ws.eps_v_in.iter_mut().zip(frame) {
                    *ev = self.alpha * *ev + pre;
                }
                if self.recurrent {
                    for (ev, &pre) in ws.eps_v_rec.iter_mut().zip(&ws.s_prev) {
                        *ev = self.alpha * *ev + pre;
                    }
                }
                if self.adaptive {
                    for i in 0..h {
                        let sg = ws.surr[i];
                        let decay_a = self.rho - sg * self.beta_a;
                        let row = i * n_in;
                        let eps_a_row = &mut ws.eps_a_in[row..row + n_in];
                        let e_in_row = &mut ws.e_in[row..row + n_in];
                        for ((e_out, ea), &ev) in e_in_row
                            .iter_mut()
                            .zip(eps_a_row.iter_mut())
                            .zip(&ws.eps_v_in)
                        {
                            let next_ea = sg * ev + decay_a * *ea;
                            *ea = next_ea;
                            *e_out += sg * (ev - self.beta_a * next_ea);
                        }
                        if self.recurrent {
                            let rrow = i * h;
                            let eps_a_rrow = &mut ws.eps_a_rec[rrow..rrow + h];
                            let e_rec_rrow = &mut ws.e_rec[rrow..rrow + h];
                            for ((e_out, ea), &ev) in e_rec_rrow
                                .iter_mut()
                                .zip(eps_a_rrow.iter_mut())
                                .zip(&ws.eps_v_rec)
                            {
                                let next_ea = sg * ev + decay_a * *ea;
                                *ea = next_ea;
                                *e_out += sg * (ev - self.beta_a * next_ea);
                            }
                        }
                    }
                } else {
                    for i in 0..h {
                        let sg = ws.surr[i];
                        if sg == 0.0 {
                            continue;
                        }
                        let row = i * n_in;
                        for (e_out, &ev) in ws.e_in[row..row + n_in].iter_mut().zip(&ws.eps_v_in) {
                            *e_out += sg * ev;
                        }
                        if self.recurrent {
                            let rrow = i * h;
                            for (e_out, &ev) in
                                ws.e_rec[rrow..rrow + h].iter_mut().zip(&ws.eps_v_rec)
                            {
                                *e_out += sg * ev;
                            }
                        }
                    }
                }
            }

            ws.s_prev.copy_from_slice(&ws.s_now);
        }

        // `features` is `rates` alone unless a frozen block is attached, in
        // which case its pooled output is appended. The block reads the spike
        // train and returns; no gradient of any kind flows back into it.
        if let Some(params) = self.attn.as_ref() {
            let cache =
                attention_forward(params, &ws.spike_log, t_len).expect("frozen attention forward");
            ws.features.extend_from_slice(cache.pooled());
        }
        debug_assert_eq!(ws.features.len(), self.feature_len);

        let f = self.feature_len;
        ws.logits.clear();
        ws.logits.extend_from_slice(&self.bout);
        for c in 0..self.n_classes {
            let mut z = ws.logits[c];
            let wout_row = &self.wout[c * f..(c + 1) * f];
            for i in 0..f {
                z += wout_row[i] * ws.features[i];
            }
            ws.logits[c] = z;
        }

        total_spikes / (h as f32 * t_len as f32)
    }

    /// Upper bound (`||W_rec||_2`) on the recurrent spectral radius.
    pub fn recurrent_spectral_radius(&self) -> f32 {
        if self.recurrent {
            spectral_norm_upper_bound(&self.wrec, self.hidden)
        } else {
            0.0
        }
    }

    /// Fraction of input-to-hidden weights that are strictly negative.
    pub fn negative_win_fraction(&self) -> f32 {
        if self.win.is_empty() {
            return 0.0;
        }
        let neg = self.win.iter().filter(|&&w| w < 0.0).count();
        neg as f32 / self.win.len() as f32
    }

    pub fn evaluate(&self, test: &[ShdExample]) -> (f32, f32) {
        let e = self.evaluate_detailed(test);
        (e.accuracy, e.loss)
    }

    /// Per-example predictions for paired confirmatory statistics.
    pub fn predictions(&self, test: &[ShdExample]) -> Vec<u32> {
        let mut ws = AlifWorkspace::default();
        test.iter()
            .map(|ex| {
                self.forward_into(&ex.frames, false, &mut ws);
                softmax_into(&ws.logits, &mut ws.probs);
                ws.probs
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1))
                    .map(|(index, _)| index as u32)
                    .unwrap_or(0)
            })
            .collect()
    }

    /// Evaluation with the diagnostics needed to detect a degenerate arm.
    ///
    /// # Why the extra fields
    ///
    /// A recurrent net can collapse (silent) or saturate (every unit spiking
    /// every step). Both produce chance-level accuracy. Read as a bare number,
    /// that is indistinguishable from "recurrence does not help" — which would
    /// invert the conclusion of the architecture ablation. `n_distinct_predicted`
    /// and `mean_activity` make the difference visible.
    pub fn evaluate_detailed(&self, test: &[ShdExample]) -> AlifEval {
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        let mut activity_sum = 0.0f32;
        let mut pred_counts = vec![0usize; self.n_classes];
        let mut ws = AlifWorkspace::default();

        for ex in test {
            let activity = self.forward_into(&ex.frames, false, &mut ws);
            activity_sum += activity;
            softmax_into(&ws.logits, &mut ws.probs);
            let mut pred = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (i, &pi) in ws.probs.iter().enumerate() {
                if pi > best {
                    best = pi;
                    pred = i;
                }
            }
            pred_counts[pred] += 1;
            loss_sum += -ws.probs[ex.label as usize].max(1e-12).ln();
            if pred == ex.label as usize {
                correct += 1;
            }
        }

        let n = test.len().max(1) as f32;
        let n_distinct_predicted = pred_counts.iter().filter(|&&c| c > 0).count();
        let majority = pred_counts.iter().copied().max().unwrap_or(0);
        AlifEval {
            accuracy: correct as f32 / n,
            loss: loss_sum / n,
            n_distinct_predicted,
            majority_pred_frac: majority as f32 / n,
            mean_activity: activity_sum / n,
            diverged: false,
        }
    }
}

/// Evaluation result plus degeneracy diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlifEval {
    pub accuracy: f32,
    pub loss: f32,
    /// How many distinct classes the arm ever predicted. `1` means collapse.
    pub n_distinct_predicted: usize,
    /// Fraction of test samples assigned to the single most-predicted class.
    pub majority_pred_frac: f32,
    /// Mean spikes per neuron per timestep at evaluation time.
    pub mean_activity: f32,
    /// Training produced non-finite weights or activity.
    ///
    /// Reported rather than panicked so that one diverging cell of a
    /// learning-rate sweep does not destroy the rest of the sweep. A diverged
    /// arm is always degenerate, so it can never be selected or cited.
    pub diverged: bool,
}

impl AlifEval {
    /// Sentinel for a run that blew up. Accuracy is zeroed rather than left at
    /// whatever a NaN forward pass happened to argmax to.
    pub fn diverged() -> Self {
        Self {
            accuracy: 0.0,
            loss: f32::INFINITY,
            n_distinct_predicted: 0,
            majority_pred_frac: 1.0,
            mean_activity: f32::NAN,
            diverged: true,
        }
    }
}

/// Healthy spiking band. Outside this the arm is dead or saturated, and its
/// accuracy says nothing about the credit rule.
pub const ACTIVITY_MIN: f32 = 0.001;
pub const ACTIVITY_MAX: f32 = 0.500;

/// Fraction of test samples in one predicted class above which the arm counts
/// as collapsed to a constant predictor.
pub const MAJORITY_PRED_MAX: f32 = 0.95;

impl AlifEval {
    /// Reasons this arm's accuracy is not interpretable, empty when healthy.
    pub fn defects(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if self.diverged {
            v.push("DIVERGED (non-finite weights or activity during training)");
            return v;
        }
        if self.n_distinct_predicted <= 1 {
            v.push("COLLAPSED (predicts a single class)");
        } else if self.majority_pred_frac > MAJORITY_PRED_MAX {
            v.push("NEAR-COLLAPSED (>95% of predictions in one class)");
        }
        if !self.mean_activity.is_finite() {
            v.push("NON-FINITE ACTIVITY");
        } else if self.mean_activity < ACTIVITY_MIN {
            v.push("SILENT (hidden layer barely spikes)");
        } else if self.mean_activity > ACTIVITY_MAX {
            v.push("SATURATED (runaway recurrent activity)");
        }
        v
    }

    pub fn is_degenerate(&self) -> bool {
        !self.defects().is_empty()
    }
}

/// One trainable arm: architecture + credit rule + scale bookkeeping.
#[derive(Clone, Debug)]
pub struct ShdAlifArm {
    arch: ShdAlifArch,
    rule: ShdAlifRule,
    lr: f32,
    /// `hidden × n_classes`, used only by [`ShdAlifRule::Dfa`].
    feedback: Vec<f32>,
    /// Frozen per-unit RL feedback `B_i ∈ [-1, 1]`, used by [`ShdAlifRule::RlReinforceFb`].
    rl_feedback: ReinforceFeedback,
    /// Online-learned per-unit RL feedback `B_i ∈ [-1, 1]`, used by [`ShdAlifRule::RlLearnedFb`].
    learned_feedback: LearnedReinforceFeedback,
    /// Causal running-mean reward baseline for RL arms.
    reward_baseline: RunningMeanBaseline,
    modulator: ModulatorScale,
    /// Mean hidden activity over the last training epoch (sparsity disclosure).
    last_activity: f32,
    rng: Rng,
    workspace: AlifWorkspace,
}

impl ShdAlifArm {
    pub fn new(ex: &ShdExample, cfg: &ShdAlifConfig, rule: ShdAlifRule, seed: u64) -> Self {
        let arch = ShdAlifArch::new(ex, cfg, seed);
        let mut rng = Rng::new(seed ^ 0xA11F_DFA0_0000_00F1);
        // Scale-matched to `wout` by construction. See module docs.
        let fb_scale = shd_out_scale(cfg.hidden);
        let feedback: Vec<f32> = (0..cfg.hidden * cfg.n_classes)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * fb_scale)
            .collect();
        let rl_feedback = ReinforceFeedback::new(cfg.hidden, seed ^ 0xA11F_F1B0);
        let learned_feedback = LearnedReinforceFeedback::new(cfg.hidden, seed ^ 0xA11F_F1B1, 0.01);
        Self {
            arch,
            rule,
            lr: cfg.lr,
            feedback,
            rl_feedback,
            learned_feedback,
            reward_baseline: RunningMeanBaseline::new(),
            modulator: ModulatorScale::new(),
            last_activity: 0.0,
            rng: Rng::new(seed ^ 0xA11F_B10A_0000_00F1),
            workspace: AlifWorkspace::default(),
        }
    }

    pub fn modulator_scale(&self) -> ModulatorScale {
        self.modulator
    }

    pub fn mean_activity(&self) -> f32 {
        self.last_activity
    }

    pub fn arch(&self) -> &ShdAlifArch {
        &self.arch
    }

    /// Current online-learned RL feedback vector `B_i` (used by [`ShdAlifRule::RlLearnedFb`]).
    pub fn learned_feedback_weights(&self) -> &[f32] {
        self.learned_feedback.weights()
    }

    /// Fraction of input-to-hidden weights that are strictly negative.
    pub fn negative_win_fraction(&self) -> f32 {
        self.arch.negative_win_fraction()
    }

    /// Upper bound (`||W_rec||_2`) on the recurrent spectral radius.
    pub fn recurrent_spectral_radius(&self) -> f32 {
        self.arch.recurrent_spectral_radius()
    }

    /// Per-example predictions retained by the paired 0c-1 protocol.
    pub fn predictions(&self, test: &[ShdExample]) -> Vec<u32> {
        self.arch.predictions(test)
    }

    /// Train for `epochs` and evaluate on `test`.
    ///
    /// # Panics
    ///
    /// Panics if `train` or `test` is empty.
    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> ShdArmReport {
        let e = self.train_and_evaluate_detailed(epochs, train, test);
        ShdArmReport {
            label: self.rule.label(),
            accuracy: e.accuracy,
            loss: e.loss,
        }
    }

    /// Train and evaluate, returning degeneracy diagnostics alongside accuracy.
    ///
    /// Divergence is **reported, not panicked**: a learning-rate sweep must be
    /// able to include a rate that blows up without losing the rest of the
    /// sweep. A diverged arm is always degenerate, so it can never be selected
    /// as a best cell or cited as a result.
    ///
    /// # Panics
    ///
    /// Panics only if `train` or `test` is empty.
    pub fn train_and_evaluate_detailed(
        &mut self,
        epochs: usize,
        train: &[ShdExample],
        test: &[ShdExample],
    ) -> AlifEval {
        assert!(!train.is_empty(), "SHD ALIF arm needs training data");
        assert!(!test.is_empty(), "SHD ALIF arm needs test data");

        for _ in 0..epochs {
            let mut act_sum = 0.0f32;
            for ex in train {
                act_sum += self.step(ex);
            }
            self.last_activity = act_sum / train.len() as f32;

            // Bail out the moment anything goes non-finite: continuing would
            // burn the remaining epochs and then argmax a NaN logit vector into
            // a plausible-looking accuracy.
            if !self.last_activity.is_finite() || !self.weights_finite() {
                return AlifEval::diverged();
            }
        }

        self.arch.evaluate_detailed(test)
    }

    fn weights_finite(&self) -> bool {
        self.arch.win.iter().all(|w| w.is_finite())
            && self.arch.wrec.iter().all(|w| w.is_finite())
            && self.arch.wout.iter().all(|w| w.is_finite())
            && self.arch.bout.iter().all(|w| w.is_finite())
    }

    /// One example. Returns the mean hidden activity for this example.
    fn step(&mut self, ex: &ShdExample) -> f32 {
        let activity = self
            .arch
            .forward_into(&ex.frames, true, &mut self.workspace);
        let h = self.arch.hidden;
        let n_in = self.arch.n_in;
        let c = self.arch.n_classes;
        let f = self.arch.feature_len;
        let y = ex.label as usize;

        // Readout rate centering: subtract the per-example mean hidden rate when
        // updating `wout` so all-positive spike counts do not induce correlated
        // DC drift across readout rows (`bout` absorbs the class bias).
        let mean_rate = self.workspace.features[..h].iter().sum::<f32>() / h as f32;

        // Hidden modulator, per rule. All arms are built at comparable scale.
        match self.rule {
            ShdAlifRule::Dfa | ShdAlifRule::EpropCeiling => {
                softmax_into(&self.workspace.logits, &mut self.workspace.probs);
                let delta = &mut self.workspace.probs;
                delta[y] -= 1.0; // dL/dz

                // Snapshot the transport matrix BEFORE the readout update.
                if matches!(self.rule, ShdAlifRule::EpropCeiling) {
                    self.workspace.wout_snapshot.clear();
                    self.workspace
                        .wout_snapshot
                        .extend_from_slice(&self.arch.wout);
                }

                // The read-out is one layer with a local error signal, so
                // widening it changes nothing about the locality of the rule -
                // the extra columns are just more presynaptic features.
                for (k, &dk) in delta.iter().enumerate() {
                    let wout_row = &mut self.arch.wout[k * f..(k + 1) * f];
                    for (idx, (w, &feat)) in wout_row
                        .iter_mut()
                        .zip(&self.workspace.features[..f])
                        .enumerate()
                    {
                        let centered = if idx < h { feat - mean_rate } else { feat };
                        *w -= self.lr * dk * centered;
                    }
                    self.arch.bout[k] -= self.lr * dk;
                }

                self.workspace.mods.clear();
                self.workspace.mods.reserve(h);
                for i in 0..h {
                    let mut m = 0.0f32;
                    for (k, &dk) in delta.iter().enumerate() {
                        let src = match self.rule {
                            // Hidden units occupy the first `h` columns, so
                            // transport reads `k * f + i`, not `k * h + i`.
                            // The frozen block's columns are deliberately
                            // *not* transported: nothing may carry credit
                            // back through it.
                            ShdAlifRule::EpropCeiling => self.workspace.wout_snapshot[k * f + i],
                            _ => self.feedback[i * c + k],
                        };
                        m += src * (-dk);
                    }
                    self.workspace.mods.push(m);
                }
                normalize_hidden_modulator(&mut self.workspace.mods, delta, h);
            }
            ShdAlifRule::BroadcastPm1 | ShdAlifRule::RlReinforceFb | ShdAlifRule::RlLearnedFb => {
                softmax_into(&self.workspace.logits, &mut self.workspace.probs);
                let probs = &self.workspace.probs;
                let action = sample_categorical(probs, &mut self.rng);
                let raw_reward = if action == y { 1.0f32 } else { -1.0 };
                let reward = self.reward_baseline.advantage_and_observe(raw_reward);
                let adv = 1.0 - probs[action];
                for (k, &pk) in probs.iter().enumerate() {
                    let indicator = if k == action { 1.0f32 } else { 0.0 };
                    let g = reward * (indicator - pk);
                    let wout_row = &mut self.arch.wout[k * f..(k + 1) * f];
                    for (idx, (w, &feat)) in wout_row
                        .iter_mut()
                        .zip(&self.workspace.features[..f])
                        .enumerate()
                    {
                        let centered = if idx < h { feat - mean_rate } else { feat };
                        *w += self.lr * g * centered;
                    }
                    self.arch.bout[k] += self.lr * g;
                }
                // Scale the directional RL term so its magnitude is comparable
                // to the graded arms rather than arbitrarily larger.
                let directional = reward * adv * shd_out_scale(h);
                self.workspace.mods.clear();
                match self.rule {
                    ShdAlifRule::BroadcastPm1 => {
                        self.workspace.mods.resize(h, directional);
                    }
                    ShdAlifRule::RlReinforceFb => {
                        self.workspace.mods.reserve(h);
                        for &b in self.rl_feedback.weights() {
                            self.workspace.mods.push(b * directional);
                        }
                    }
                    ShdAlifRule::RlLearnedFb => {
                        let fb_sig = self.learned_feedback.credit(directional);
                        self.learned_feedback
                            .update(directional, &self.workspace.features[..h]);
                        self.workspace.mods.reserve(h);
                        for i in 0..h {
                            self.workspace.mods.push(fb_sig.for_post(i as u32));
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }

        self.modulator.observe(&self.workspace.mods);

        // Hidden plasticity: local eligibility × per-unit modulator.
        for i in 0..h {
            let m = self.workspace.mods[i];
            if m == 0.0 {
                continue;
            }
            let row = i * n_in;
            for (w, &e) in self.arch.win[row..row + n_in]
                .iter_mut()
                .zip(&self.workspace.e_in[row..row + n_in])
            {
                if e != 0.0 {
                    *w += self.lr * m * e;
                }
            }
            if self.arch.recurrent {
                let rrow = i * h;
                for k in 0..h {
                    if i == k {
                        continue; // keep the diagonal pinned at zero
                    }
                    let e = self.workspace.e_rec[rrow + k];
                    if e != 0.0 {
                        self.arch.wrec[rrow + k] += self.lr * m * e;
                    }
                }
            }
        }

        // Per-row zero-mean RMS homeostasis on `win` prevents negative weight
        // drift on 20-class 700-channel SHD.
        apply_win_row_homeostasis(&mut self.arch.win, h, n_in);
        // Project `wrec` back inside the surrogate-peak stability ball `rho <= 0.35`.
        if self.arch.recurrent {
            contract_recurrent_weights(&mut self.arch.wrec, h, MAX_RECURRENT_SPECTRAL_RADIUS);
        }

        activity
    }
}

/// Return a copy of `train` with labels permuted.
///
/// # The control this enables
///
/// If an arm scores materially above chance on shuffled labels, its accuracy is
/// not evidence of learning the task — it is leakage, an evaluation-set artifact,
/// or a class-prior effect. The `c1-shd-cal-*` suite has never run this control,
/// so the 0.234 DFA figure has no negative control behind it. Every SHD claim
/// should be accompanied by this number.
pub fn shuffle_labels(train: &[ShdExample], seed: u64) -> Vec<ShdExample> {
    let mut out = train.to_vec();
    let mut rng = Rng::new(seed ^ 0x5A1F_1AB3_0000_00F1);
    let n = out.len();
    for i in (1..n).rev() {
        let j = rng.gen_index(i + 1);
        let li = out[i].label;
        let lj = out[j].label;
        out[i].label = lj;
        out[j].label = li;
    }
    out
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

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense enough that the LIF layer reliably spikes: several channels active
    /// at every timestep. A silent network would make the forward-pass ablation
    /// assertions vacuous.
    fn toy(n: usize, n_in: usize, t: usize, n_classes: usize, seed: u64) -> Vec<ShdExample> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                let label = rng.gen_index(n_classes) as u32;
                let mut frames = vec![0.0f32; t * n_in];
                for tt in 0..t {
                    // Class-specific channel block, plus jitter.
                    for rep in 0..4 {
                        let ch = (label as usize * 3 + rep + rng.gen_index(2)) % n_in;
                        frames[tt * n_in + ch] = 3.0;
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

    /// Sum of the hidden rate block. Explicitly parameterised by `hidden`:
    /// summing the whole feature vector would silently fold in the attention
    /// block's pooled output and stop being a spike count.
    fn total_spikes(f: &AlifForward, hidden: usize) -> f32 {
        f.features.iter().take(hidden).sum()
    }

    fn cfg(hidden: usize, n_classes: usize) -> ShdAlifConfig {
        ShdAlifConfig::feedforward_fixed(hidden, n_classes, 0.05, 6)
    }

    #[test]
    fn header_forbids_production() {
        let src = include_str!("shd_alif.rs");
        assert!(src.contains("MUST NEVER BE THE PRODUCTION LEARNER"));
        assert!(src.contains("GC1"));
    }

    /// Every ablation cell must be either **interpretable or flagged** — never
    /// silently degenerate.
    ///
    /// This was `all_four_ablation_cells_run`, asserting only `is_finite()` and
    /// `(0.0..=1.0).contains(..)`. Both are satisfied by an arm that collapsed to
    /// a constant predictor, so the only coverage of the four architecture cells
    /// could not tell "ran" from "produced a result" — the same shape of blind
    /// spot that let a gradient ceiling sit at chance in `deep-snn-scaling` v134
    /// (`RESULT_2026-08-20_DEEP_SNN_V134_CEILING_IS_AT_CHANCE.md`).
    ///
    /// `AlifEval::defects()` already knew how to say all of this; nothing called
    /// it. Divergence is **not** asserted away — the recurrent arms genuinely
    /// diverge (24/24 in the wave-4 campaign) and that is a legitimate outcome.
    /// What is asserted is that a diverged arm can never look healthy.
    #[test]
    fn every_ablation_cell_is_either_interpretable_or_flagged() {
        let train = toy(40, 16, 9, 4, 1);
        let test = toy(20, 16, 9, 4, 2);
        let mut interpretable = 0usize;
        for &rec in &[false, true] {
            for &ad in &[false, true] {
                let c = cfg(24, 4).with_recurrent(rec).with_adaptive(ad);
                let label = c.arch_label();
                let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 7);
                // `train_and_evaluate` returns only (label, accuracy, loss),
                // which is why the old test could not see a collapse.
                // `train_and_evaluate_detailed` carries the defect fields and
                // already existed - nothing in the tests called it.
                let r = arm.train_and_evaluate_detailed(c.epochs, &train, &test);

                // The contract `AlifEval::diverged` documents but nothing tested:
                // "A diverged arm is always degenerate, so it can never be
                // selected or cited."
                if r.diverged {
                    assert!(
                        r.is_degenerate(),
                        "{label} diverged but reports no defect - it could be cited"
                    );
                    assert_eq!(r.accuracy, 0.0, "{label} diverged with a live accuracy");
                    continue;
                }

                assert!(r.accuracy.is_finite(), "{label} produced NaN");
                assert!((0.0..=1.0).contains(&r.accuracy));
                if r.is_degenerate() {
                    // Allowed, but it must say so rather than pass silently.
                    assert!(
                        !r.defects().is_empty(),
                        "{label} is degenerate with an empty defect list"
                    );
                } else {
                    // A healthy cell must actually use its output layer.
                    assert!(
                        r.n_distinct_predicted > 1,
                        "{label} is called healthy while predicting one class"
                    );
                    assert!(r.majority_pred_frac <= MAJORITY_PRED_MAX);
                    interpretable += 1;
                }
            }
        }
        assert!(
            interpretable > 0,
            "all four ablation cells were degenerate - the ALIF path produces no \
             interpretable result at all, which a finiteness check would have passed"
        );
    }

    /// **The locality guarantee.** Training must not move one bit of the frozen
    /// attention block.
    ///
    /// This is the whole reason the arm is admissible as a statement about local
    /// learning. If anything updated inside the block, credit would be flowing
    /// through a softmax over all pairs of timesteps, the arm would be a
    /// gradient reference wearing a local rule's name, and every G2-adjacent
    /// reading of it would be wrong. Asserted bitwise rather than approximately:
    /// "it barely moved" is not the claim.
    #[test]
    fn training_never_moves_the_frozen_attention_block() {
        let train = toy(40, 16, 12, 4, 21);
        let test = toy(20, 16, 12, 4, 22);
        let config = cfg(24, 4).with_frozen_attention(Some(AttentionConfig::new(8, 1).unwrap()));
        for rule in [
            ShdAlifRule::Dfa,
            ShdAlifRule::EpropCeiling,
            ShdAlifRule::BroadcastPm1,
            ShdAlifRule::RlReinforceFb,
            ShdAlifRule::RlLearnedFb,
        ] {
            let mut arm = ShdAlifArm::new(&train[0], &config, rule, 7);
            let before: Vec<u32> = arm
                .arch()
                .attn
                .as_ref()
                .expect("frozen block")
                .iter_all()
                .map(|v| v.to_bits())
                .collect();
            assert!(!before.is_empty());
            let report = arm.train_and_evaluate(config.epochs, &train, &test);
            assert!(report.accuracy.is_finite());
            let after: Vec<u32> = arm
                .arch()
                .attn
                .as_ref()
                .unwrap()
                .iter_all()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(before, after, "{} updated the frozen block", rule.label());
        }
    }

    /// The frozen block must widen the read-out and change what it sees, or the
    /// axis is decoration. Hidden spiking must be untouched, or the axis is
    /// confounded with a different forward model.
    #[test]
    fn frozen_attention_widens_the_read_out_without_touching_the_spiking_forward() {
        let train = toy(8, 16, 24, 4, 31);
        let plain = cfg(24, 4);
        let attentive = cfg(24, 4).with_frozen_attention(Some(AttentionConfig::new(8, 1).unwrap()));
        let a_plain = ShdAlifArch::new(&train[0], &plain, 11);
        let a_attn = ShdAlifArch::new(&train[0], &attentive, 11);

        assert_eq!(a_plain.feature_len, 24);
        assert_eq!(a_attn.feature_len, 24 + 8);
        assert_eq!(a_attn.wout.len(), 4 * (24 + 8));

        let f_plain = a_plain.forward(&train[0].frames, false);
        let f_attn = a_attn.forward(&train[0].frames, false);
        assert!(
            total_spikes(&f_plain, 24) > 0.0,
            "silent fixture proves nothing"
        );
        // Same spiking forward: `w_in` is drawn from the same stream and the
        // block reads spikes rather than producing them.
        assert_eq!(
            f_plain.features[..24],
            f_attn.features[..24],
            "the block perturbed the spiking layer"
        );
        assert_eq!(
            f_plain.features.len(),
            24,
            "with no block the feature vector is the rate vector and nothing else"
        );
        assert_eq!(f_attn.features.len(), 32);
        assert!(
            f_attn.features[24..].iter().any(|v| *v != 0.0),
            "the pooled block output is all zero; the read-out gained nothing"
        );
    }

    /// `attention: None` must leave the arm numerically where it was, so a
    /// difference between the two is the block and never the plumbing.
    #[test]
    fn absent_attention_is_the_base_arm_exactly() {
        let train = toy(8, 16, 24, 4, 41);
        let base = ShdAlifArch::new(&train[0], &cfg(24, 4), 11);
        let explicit = ShdAlifArch::new(&train[0], &cfg(24, 4).with_frozen_attention(None), 11);
        let f1 = base.forward(&train[0].frames, false);
        let f2 = explicit.forward(&train[0].frames, false);
        assert_eq!(f1.logits, f2.logits);
        assert_eq!(base.wout, explicit.wout);
        assert!(explicit.attn.is_none());
    }

    /// The recurrence axis must actually change the computation. If `W_rec` is
    /// inert the ablation is meaningless.
    #[test]
    fn recurrence_changes_the_forward_pass() {
        let train = toy(8, 16, 30, 4, 3);
        let ff = cfg(24, 4).with_recurrent(false);
        let rec = cfg(24, 4).with_recurrent(true);
        let a_ff = ShdAlifArch::new(&train[0], &ff, 11);
        let a_rec = ShdAlifArch::new(&train[0], &rec, 11);
        let f1 = a_ff.forward(&train[0].frames, false);
        let f2 = a_rec.forward(&train[0].frames, false);
        assert!(
            total_spikes(&f1, 24) > 0.0,
            "test fixture produced a silent network; raise the input drive"
        );
        assert_ne!(
            f1.features[..24],
            f2.features[..24],
            "enabling W_rec must change hidden rates"
        );
    }

    /// The adaptation axis must actually change the computation.
    #[test]
    fn adaptive_threshold_changes_the_forward_pass() {
        let train = toy(8, 16, 30, 4, 4);
        let fixed = cfg(24, 4).with_adaptive(false);
        let alif = cfg(24, 4).with_adaptive(true);
        let a_fix = ShdAlifArch::new(&train[0], &fixed, 13);
        let a_ad = ShdAlifArch::new(&train[0], &alif, 13);
        let f1 = a_fix.forward(&train[0].frames, false);
        let f2 = a_ad.forward(&train[0].frames, false);
        let s1 = total_spikes(&f1, 24);
        let s2 = total_spikes(&f2, 24);
        assert!(
            s1 > 0.0,
            "test fixture produced a silent network; raise the input drive"
        );
        assert_ne!(
            f1.features[..24],
            f2.features[..24],
            "enabling threshold adaptation must change hidden rates"
        );
        // Adaptation raises the threshold after a spike, so it cannot increase
        // the total spike count.
        assert!(
            s2 <= s1 + 1e-3,
            "adaptation must not increase firing: {s1} -> {s2}"
        );
    }

    /// Recurrent self-connections stay pinned at zero, before and after training.
    #[test]
    fn recurrent_diagonal_stays_zero() {
        let train = toy(24, 16, 9, 4, 5);
        let test = toy(12, 16, 9, 4, 6);
        let c = cfg(16, 4).with_recurrent(true);
        let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 17);
        arm.train_and_evaluate(3, &train, &test);
        let h = arm.arch.hidden;
        for i in 0..h {
            assert_eq!(
                arm.arch.wrec[i * h + i],
                0.0,
                "self-connection {i} is nonzero"
            );
        }
    }

    /// The regression that produced a ceiling below its own treatment.
    #[test]
    fn dfa_and_eprop_modulator_scales_match() {
        let train = toy(60, 16, 9, 4, 7);
        let test = toy(20, 16, 9, 4, 8);
        let c = cfg(32, 4).with_recurrent(true).with_adaptive(true);
        let mut dfa = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 19);
        dfa.train_and_evaluate(c.epochs, &train, &test);
        let mut ceil = ShdAlifArm::new(&train[0], &c, ShdAlifRule::EpropCeiling, 19);
        ceil.train_and_evaluate(c.epochs, &train, &test);
        let ratio = ModulatorScale::ratio(&dfa.modulator_scale(), &ceil.modulator_scale());
        assert!(
            ratio <= 3.5,
            "modulator RMS ratio {ratio:.2} — arms run at different effective learning rates \
             (DFA {:.3e}, e-prop {:.3e})",
            dfa.modulator_scale().rms(),
            ceil.modulator_scale().rms()
        );
    }

    #[test]
    fn alif_eligibility_carries_adaptation_cross_term() {
        let mut epsilon_v = 0.0;
        let mut epsilon_a = 0.0;
        let first = alif_eligibility_step(
            &mut epsilon_v,
            &mut epsilon_a,
            1.0,
            0.5,
            0.8,
            0.9,
            0.2,
            true,
        );
        assert!((epsilon_v - 1.0).abs() < 1e-6);
        assert!((epsilon_a - 0.5).abs() < 1e-6);
        assert!((first - 0.45).abs() < 1e-6);

        let second = alif_eligibility_step(
            &mut epsilon_v,
            &mut epsilon_a,
            0.0,
            0.5,
            0.8,
            0.9,
            0.2,
            true,
        );
        assert!((epsilon_v - 0.8).abs() < 1e-6);
        assert!((epsilon_a - 0.8).abs() < 1e-6);
        assert!((second - 0.32).abs() < 1e-6);
    }

    #[test]
    fn fixed_threshold_eligibility_is_beta_zero_limit() {
        let mut epsilon_v = 0.0;
        let mut epsilon_a = 7.0;
        let eligibility = alif_eligibility_step(
            &mut epsilon_v,
            &mut epsilon_a,
            1.0,
            0.5,
            0.8,
            0.9,
            0.2,
            false,
        );
        assert!((eligibility - 0.5).abs() < 1e-6);
        assert_eq!(epsilon_a, 0.0);
    }

    #[test]
    fn hidden_modulator_normalization_preserves_direction_and_target_rms() {
        let mut mods = vec![2.0, -4.0, 1.0, -2.0];
        let before = mods.clone();
        let delta = [0.25, -0.75, 0.5];
        let hidden = mods.len();
        normalize_hidden_modulator(&mut mods, &delta, hidden);
        let target = shd_out_scale(mods.len()) * delta.iter().map(|d| d * d).sum::<f32>().sqrt()
            / 3.0f32.sqrt();
        let rms = (mods.iter().map(|m| m * m).sum::<f32>() / mods.len() as f32).sqrt();
        assert!((rms - target).abs() < 1e-6);
        for (new, old) in mods.iter().zip(before) {
            assert_eq!(new.signum(), old.signum());
        }
    }

    /// Widening must not move a single value f32 could already represent.
    ///
    /// This is the property that made the fix safe to make at all. The register
    /// declined to touch this file because it has no bit-identity suite, so a
    /// change could not be shown harmless. Conditional widening supplies the
    /// proof in the code: below the overflow threshold the f64 branch is never
    /// entered, so the result is the same bits, and that is asserted by
    /// `to_bits()` rather than by a tolerance.
    #[test]
    fn widening_is_bit_identical_below_the_overflow_threshold() {
        let cases: [&[f32]; 5] = [
            &[2.0, -4.0, 1.0, -2.0],
            &[1e-8, -3e-9, 7e-8],
            &[1.0e18, -2.0e18],
            &[f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
            &[0.0, 0.0, 0.0],
        ];
        for values in cases {
            let naive = values.iter().map(|v| v * v).sum::<f32>();
            assert!(naive.is_finite(), "case must not overflow: {values:?}");
            for divisor in [1.0_f32, values.len() as f32] {
                assert_eq!(
                    root_mean_square(values, divisor).to_bits(),
                    (naive / divisor).sqrt().to_bits(),
                    "widening moved a representable value: {values:?} / {divisor}"
                );
            }
        }
    }

    /// After widening, the RMS of any FINITE f32 vector is representable —
    /// `rms <= max|v| <= f32::MAX` — so the only way `actual_rms` can still be
    /// non-finite is a non-finite **entry**. That is the case the
    /// `is_finite()` guard actually covers, and it must fail closed: leave the
    /// modulator alone rather than scale it by zero.
    ///
    /// The first version of this test used `f32::MAX` entries and asserted the
    /// RMS stayed infinite. Correcting the widening to take the root in f64
    /// made that false, which is the property above stated as a failure.
    #[test]
    fn a_non_finite_entry_leaves_the_modulator_untouched() {
        let mut mods = vec![1.0_f32, f32::INFINITY, -2.0, 0.5];
        let before = mods.clone();
        let hidden = mods.len();
        assert!(
            !root_mean_square(&mods, hidden as f32).is_finite(),
            "a non-finite entry must make the RMS non-finite"
        );
        normalize_hidden_modulator(&mut mods, &[0.25, -0.75, 0.5], hidden);
        assert_eq!(mods, before, "the modulator was scaled by a zero factor");
    }

    /// The RMS of a finite vector is always representable once the root is
    /// taken in f64, even at the extreme of the range. Stated as its own test
    /// because it is the reason the guard above is about entries and not about
    /// magnitudes.
    #[test]
    fn the_rms_of_any_finite_vector_is_representable() {
        let extreme = vec![f32::MAX, -f32::MAX, f32::MAX, -f32::MAX];
        let rms = root_mean_square(&extreme, extreme.len() as f32);
        assert!(rms.is_finite(), "RMS of f32::MAX entries came back {rms}");
        assert!(
            (rms - f32::MAX).abs() <= f32::MAX * 1e-6,
            "RMS {rms} != f32::MAX"
        );
    }

    /// A modulator whose RMS overflows f32 must not be silently zeroed.
    ///
    /// `AUDIT_2026-08-03_RUST_DEFECT_REGISTER.md` §2b names this site: *"If
    /// `actual_rms` overflows while `target_rms` is finite, `scale` becomes 0
    /// and `mods` is zeroed — silent, and not covered by the existing guard.
    /// The `actual_rms` sub-case is the one worth fixing first if anyone does."*
    ///
    /// It is worse than the `l2_norm` overflow that amendment fixed. That one
    /// corrupted a *reported* number; this one destroys the **learning signal**
    /// — every DFA update for the example becomes exactly zero, the step
    /// proceeds, and nothing anywhere records that it happened.
    ///
    /// The entries here are finite and their RMS, ~1.7e19, is comfortably
    /// representable. Only the intermediate sum of squares is not.
    #[test]
    fn a_modulator_whose_rms_overflows_is_not_zeroed() {
        let mut mods = vec![3.0e19_f32, -3.0e19, 1.0e19, -2.0e19];
        assert!(
            mods.iter().all(|m| m.is_finite()),
            "the entries must be finite"
        );
        assert!(
            !mods.iter().map(|m| m * m).sum::<f32>().is_finite(),
            "the fixture must overflow the SUM, or it tests nothing"
        );
        let delta = [0.25, -0.75, 0.5];
        let hidden = mods.len();
        normalize_hidden_modulator(&mut mods, &delta, hidden);
        assert!(
            mods.iter().any(|m| *m != 0.0),
            "the modulator was zeroed: every DFA update for this example is now \
             exactly zero and nothing reports it"
        );
        // Not zeroed is not enough, and asserting only that is how this test
        // first passed with the widening reverted: the fail-closed guard alone
        // satisfies it by SKIPPING normalisation, leaving the modulator
        // un-normalised — which is the one thing this function exists to
        // prevent. So the target RMS is asserted, which needs the widening.
        let target =
            shd_out_scale(hidden) * delta.iter().map(|d| d * d).sum::<f32>().sqrt() / 3.0f32.sqrt();
        let rms = (mods.iter().map(|m| m * m).sum::<f32>() / mods.len() as f32).sqrt();
        assert!(
            (rms - target).abs() <= target * 1e-4,
            "RMS {rms} was not normalised to {target}; the overflow path skipped \
             the normalisation instead of recovering it"
        );
    }

    /// A collapsed arm must be detectable. Without this, a recurrent net that
    /// predicts one class scores at chance and gets read as "recurrence does not
    /// help" — inverting the ablation's conclusion.
    #[test]
    fn collapsed_and_saturated_arms_are_flagged() {
        let collapsed = AlifEval {
            accuracy: 0.05,
            loss: 3.0,
            n_distinct_predicted: 1,
            majority_pred_frac: 1.0,
            mean_activity: 0.05,
            diverged: false,
        };
        assert!(collapsed.is_degenerate());
        assert!(collapsed.defects().iter().any(|d| d.contains("COLLAPSED")));

        let saturated = AlifEval {
            accuracy: 0.05,
            loss: 3.0,
            n_distinct_predicted: 8,
            majority_pred_frac: 0.2,
            mean_activity: 0.9,
            diverged: false,
        };
        assert!(saturated.is_degenerate());
        assert!(saturated.defects().iter().any(|d| d.contains("SATURATED")));

        let silent = AlifEval {
            accuracy: 0.05,
            loss: 3.0,
            n_distinct_predicted: 3,
            majority_pred_frac: 0.5,
            mean_activity: 0.0,
            diverged: false,
        };
        assert!(silent.defects().iter().any(|d| d.contains("SILENT")));

        let healthy = AlifEval {
            accuracy: 0.42,
            loss: 2.0,
            n_distinct_predicted: 12,
            majority_pred_frac: 0.3,
            mean_activity: 0.05,
            diverged: false,
        };
        assert!(!healthy.is_degenerate(), "{:?}", healthy.defects());
    }

    /// A diverged arm must be reported, never panicked, and never citable.
    /// A learning-rate sweep that includes a rate which blows up has to survive.
    #[test]
    fn divergence_is_reported_not_panicked() {
        let d = AlifEval::diverged();
        assert!(d.diverged);
        assert!(d.is_degenerate());
        assert!(d.defects().iter().any(|x| x.contains("DIVERGED")));
        assert_eq!(d.accuracy, 0.0, "a diverged arm must not carry an accuracy");

        // End to end: an absurd learning rate must return rather than unwind.
        let train = toy(30, 16, 9, 4, 51);
        let test = toy(15, 16, 9, 4, 52);
        let mut c = cfg(24, 4).with_recurrent(true);
        c.lr = 1.0e37;
        let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 53);
        let e = arm.train_and_evaluate_detailed(c.epochs, &train, &test);
        assert!(
            e.is_degenerate(),
            "lr=1e37 produced a non-degenerate result: {e:?}"
        );
    }

    /// Frames shorter than the architecture's (T, n_in) must fail with a message
    /// that names the cause, not an opaque slice-index panic.
    #[test]
    #[should_panic(expected = "frame buffer too small")]
    fn short_frame_buffer_is_rejected() {
        let train = toy(4, 16, 9, 4, 61);
        let c = cfg(8, 4);
        let arch = ShdAlifArch::new(&train[0], &c, 67);
        arch.forward(&[0.0f32; 8], false);
    }

    /// `evaluate_detailed` must actually populate the diagnostics from a real
    /// forward pass, not return placeholder values.
    #[test]
    fn evaluate_detailed_reports_real_diagnostics() {
        let train = toy(40, 16, 9, 4, 31);
        let test = toy(20, 16, 9, 4, 32);
        let c = cfg(24, 4);
        let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 37);
        let e = arm.train_and_evaluate_detailed(c.epochs, &train, &test);
        assert!(e.accuracy.is_finite() && (0.0..=1.0).contains(&e.accuracy));
        assert!(e.n_distinct_predicted >= 1 && e.n_distinct_predicted <= 4);
        assert!((0.0..=1.0).contains(&e.majority_pred_frac));
        assert!(
            e.mean_activity > 0.0,
            "fixture produced a silent network; raise the drive"
        );
        // Consistency with the simple wrapper.
        let mut arm2 = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 37);
        let r = arm2.train_and_evaluate(c.epochs, &train, &test);
        assert!((r.accuracy - e.accuracy).abs() < 1e-6);
    }

    /// Recurrence must not blow up at the shipped init scale. A saturated
    /// network is the most likely way the ablation silently produces a wrong
    /// architecture conclusion.
    #[test]
    fn recurrent_arm_stays_in_the_activity_band() {
        let train = toy(60, 16, 9, 4, 41);
        let test = toy(20, 16, 9, 4, 42);
        let c = cfg(32, 4).with_recurrent(true).with_adaptive(true);
        let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 43);
        let e = arm.train_and_evaluate_detailed(c.epochs, &train, &test);
        assert!(
            e.mean_activity >= ACTIVITY_MIN && e.mean_activity <= ACTIVITY_MAX,
            "recurrent activity {:.4} outside [{ACTIVITY_MIN}, {ACTIVITY_MAX}] — \
             adjust rec_scale before trusting the ablation",
            e.mean_activity
        );
    }

    #[test]
    fn shuffling_permutes_labels_but_preserves_frames() {
        let train = toy(50, 16, 9, 4, 9);
        let shuffled = shuffle_labels(&train, 21);
        assert_eq!(shuffled.len(), train.len());
        for (a, b) in train.iter().zip(shuffled.iter()) {
            assert_eq!(a.frames, b.frames, "frames must be untouched");
        }
        let mut hist_a = [0usize; 4];
        let mut hist_b = [0usize; 4];
        for e in &train {
            hist_a[e.label as usize] += 1;
        }
        for e in &shuffled {
            hist_b[e.label as usize] += 1;
        }
        assert_eq!(hist_a, hist_b, "label multiset must be preserved");
        let moved = train
            .iter()
            .zip(shuffled.iter())
            .filter(|(a, b)| a.label != b.label)
            .count();
        assert!(moved > 0, "shuffle did not move any label");
    }

    /// A shuffled-label arm must not beat chance by much. This is the control
    /// the SHD suite has never run.
    #[test]
    fn shuffled_labels_collapse_to_chance() {
        let n_classes = 4;
        let train = toy(80, 16, 9, n_classes, 11);
        let test = toy(40, 16, 9, n_classes, 12);
        let shuffled = shuffle_labels(&train, 23);
        let c = cfg(32, n_classes);
        let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 29);
        let r = arm.train_and_evaluate(c.epochs, &shuffled, &test);
        let chance = 1.0 / n_classes as f32;
        assert!(
            r.accuracy < chance + 0.30,
            "shuffled-label control reached {:.4} (chance {chance:.4}) — \
             the pipeline has a leak",
            r.accuracy
        );
    }

    fn forward_per_synapse_reference(arch: &ShdAlifArch, frames: &[f32]) -> AlifForward {
        let h = arch.hidden;
        let n_in = arch.n_in;
        let t_len = arch.t;
        let mut u = vec![0.0f32; h];
        let mut a = vec![0.0f32; h];
        let mut s_prev = vec![0.0f32; h];
        let mut s_now = vec![0.0f32; h];
        let mut rates = vec![0.0f32; h];
        let mut surr = vec![0.0f32; h];
        let mut e_in = vec![0.0f32; h * n_in];
        let mut epsilon_v_in = vec![0.0f32; h * n_in];
        let mut epsilon_a_in = vec![0.0f32; h * n_in];
        let mut e_rec = if arch.recurrent {
            vec![0.0f32; h * h]
        } else {
            Vec::new()
        };
        let mut epsilon_v_rec = if arch.recurrent {
            vec![0.0f32; h * h]
        } else {
            Vec::new()
        };
        let mut epsilon_a_rec = if arch.recurrent {
            vec![0.0f32; h * h]
        } else {
            Vec::new()
        };
        let mut active: Vec<(usize, f32)> = Vec::with_capacity(64);
        let mut total_spikes = 0.0f32;
        let mut spike_log: Option<Vec<f32>> =
            arch.attn.as_ref().map(|_| Vec::with_capacity(t_len * h));

        for t in 0..t_len {
            let base = t * n_in;
            active.clear();
            for j in 0..n_in {
                let v = frames[base + j];
                if v != 0.0 {
                    active.push((j, v));
                }
            }
            for i in 0..h {
                let mut cur = 0.0f32;
                let row = i * n_in;
                for &(j, v) in &active {
                    cur += arch.win[row + j] * v;
                }
                if arch.recurrent {
                    let rrow = i * h;
                    for k in 0..h {
                        let sp = s_prev[k];
                        if sp != 0.0 {
                            cur += arch.wrec[rrow + k] * sp;
                        }
                    }
                }
                let ui = arch.alpha * u[i] + cur;
                let theta_i = if arch.adaptive {
                    THETA_REST + arch.beta_a * a[i]
                } else {
                    THETA_REST
                };
                let sg = arch.surrogate(ui - theta_i);
                surr[i] = sg;
                let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };
                u[i] = if spike > 0.5 { V_RESET } else { ui };
                if arch.adaptive {
                    a[i] = arch.rho * a[i] + spike;
                }
                s_now[i] = spike;
                rates[i] += spike;
                total_spikes += spike;
            }
            if let Some(log) = spike_log.as_mut() {
                log.extend_from_slice(&s_now);
            }
            for i in 0..h {
                let sg = surr[i];
                let row = i * n_in;
                for j in 0..n_in {
                    let pre = frames[base + j];
                    e_in[row + j] += alif_eligibility_step(
                        &mut epsilon_v_in[row + j],
                        &mut epsilon_a_in[row + j],
                        pre,
                        sg,
                        arch.alpha,
                        arch.rho,
                        arch.beta_a,
                        arch.adaptive,
                    );
                }
                if arch.recurrent {
                    let rrow = i * h;
                    for k in 0..h {
                        e_rec[rrow + k] += alif_eligibility_step(
                            &mut epsilon_v_rec[rrow + k],
                            &mut epsilon_a_rec[rrow + k],
                            s_prev[k],
                            sg,
                            arch.alpha,
                            arch.rho,
                            arch.beta_a,
                            arch.adaptive,
                        );
                    }
                }
            }
            s_prev.copy_from_slice(&s_now);
        }
        let mut features = rates;
        if let (Some(params), Some(log)) = (arch.attn.as_ref(), spike_log.as_ref()) {
            let cache = attention_forward(params, log, t_len).expect("frozen attention forward");
            features.extend_from_slice(cache.pooled());
        }
        let f = arch.feature_len;
        let mut logits = arch.bout.clone();
        for c in 0..arch.n_classes {
            let mut z = logits[c];
            for i in 0..f {
                z += arch.wout[c * f + i] * features[i];
            }
            logits[c] = z;
        }
        AlifForward {
            e_in,
            e_rec,
            logits,
            features,
            activity: total_spikes / (h as f32 * t_len as f32),
        }
    }

    #[test]
    fn factored_eligibility_and_workspace_are_bit_identical_to_per_synapse_step() {
        let examples = toy(6, 16, 14, 4, 91);
        assert_eq!(examples.len(), 6);
        let mut runs_checked = 0usize;
        for &rec in &[false, true] {
            for &ad in &[false, true] {
                for attn in [None, Some(AttentionConfig::new(8, 1).unwrap())] {
                    let c = cfg(20, 4)
                        .with_recurrent(rec)
                        .with_adaptive(ad)
                        .with_frozen_attention(attn);
                    let arch = ShdAlifArch::new(&examples[0], &c, 77);
                    let mut ws = AlifWorkspace::default();
                    for ex in &examples {
                        runs_checked += 1;
                        let ref_fwd = forward_per_synapse_reference(&arch, &ex.frames);
                        let act = arch.forward_into(&ex.frames, true, &mut ws);
                        assert_eq!(act.to_bits(), ref_fwd.activity.to_bits());
                        assert_eq!(
                            ws.e_in.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            ref_fwd.e_in.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "e_in mismatch at rec={rec} ad={ad}"
                        );
                        assert_eq!(
                            ws.e_rec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            ref_fwd
                                .e_rec
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "e_rec mismatch at rec={rec} ad={ad}"
                        );
                        assert_eq!(
                            ws.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            ref_fwd
                                .logits
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "logits mismatch at rec={rec} ad={ad}"
                        );
                        assert_eq!(
                            ws.features.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            ref_fwd
                                .features
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "features mismatch at rec={rec} ad={ad}"
                        );
                    }
                }
            }
        }
        assert_eq!(runs_checked, 8 * 6);
    }

    /// Full-sequence factored eligibility traces must match an explicit scalar
    /// reference loop across all `T` timesteps within `1e-5` relative error,
    /// and early-timestep spikes must retain credit even when late timesteps
    /// are completely silent.
    #[test]
    fn full_sequence_factored_eligibility_matches_scalar_reference_and_keeps_early_credit() {
        let (n_in, t_len, h, n_classes) = (16usize, 20usize, 12usize, 4usize);
        let mut early_only = vec![0.0f32; t_len * n_in];
        // Active only at t = 0..2; completely silent for t = 2..20.
        for tt in 0..2 {
            for ch in 0..4 {
                early_only[tt * n_in + ch] = 2.0;
            }
        }
        let ex = ShdExample {
            frames: early_only,
            t: t_len,
            n_in,
            label: 0,
        };
        for &rec in &[false, true] {
            for &ad in &[false, true] {
                let c = cfg(h, n_classes).with_recurrent(rec).with_adaptive(ad);
                let arch = ShdAlifArch::new(&ex, &c, 101);
                let ref_fwd = forward_per_synapse_reference(&arch, &ex.frames);
                let mut ws = AlifWorkspace::default();
                arch.forward_into(&ex.frames, true, &mut ws);

                assert_eq!(ws.e_in.len(), ref_fwd.e_in.len());
                let mut max_rel_err = 0.0f32;
                let mut early_energy = 0.0f32;
                for (&got, &want) in ws.e_in.iter().zip(&ref_fwd.e_in) {
                    let denom = want.abs().max(1e-6);
                    max_rel_err = max_rel_err.max((got - want).abs() / denom);
                    early_energy += got.abs();
                }
                assert!(
                    max_rel_err <= 1e-5,
                    "e_in relative error {max_rel_err:.2e} > 1e-5 at rec={rec} ad={ad}"
                );
                assert!(
                    early_energy > 1e-3,
                    "early-timestep spikes lost eligibility credit at rec={rec} ad={ad}"
                );
                if rec {
                    let mut rec_rel_err = 0.0f32;
                    for (&got, &want) in ws.e_rec.iter().zip(&ref_fwd.e_rec) {
                        let denom = want.abs().max(1e-6);
                        rec_rel_err = rec_rel_err.max((got - want).abs() / denom);
                    }
                    assert!(
                        rec_rel_err <= 1e-5,
                        "e_rec relative error {rec_rel_err:.2e} > 1e-5 at rec={rec} ad={ad}"
                    );
                }
            }
        }
    }

    /// Recurrent spectral radius stays bounded `<= MAX_RECURRENT_SPECTRAL_RADIUS`
    /// (0.35) at initialization and after multi-epoch training across 5 seeds,
    /// eliminating the 24/24 recurrent divergence.
    #[test]
    fn recurrent_spectral_radius_stays_bounded_with_zero_diverged_seeds() {
        let train = toy(40, 24, 12, 4, 201);
        let test = toy(20, 24, 12, 4, 202);
        let c = ShdAlifConfig::feedforward_fixed(32, 4, 0.05, 5)
            .with_recurrent(true)
            .with_adaptive(true);
        for seed in 1u64..=5 {
            let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, seed * 31);
            let rho_init = arm.recurrent_spectral_radius();
            assert!(
                rho_init <= MAX_RECURRENT_SPECTRAL_RADIUS + 1e-4,
                "seed {seed}: initial spectral radius {rho_init:.4} > {MAX_RECURRENT_SPECTRAL_RADIUS}"
            );
            let eval = arm.train_and_evaluate_detailed(c.epochs, &train, &test);
            assert!(!eval.diverged, "seed {seed} diverged: {:?}", eval.defects());
            let rho_end = arm.recurrent_spectral_radius();
            assert!(
                rho_end <= MAX_RECURRENT_SPECTRAL_RADIUS + 1e-4,
                "seed {seed}: post-training spectral radius {rho_end:.4} > {MAX_RECURRENT_SPECTRAL_RADIUS}"
            );
        }
    }

    /// On a 20-class 700-channel SHD-shaped fixture, all 4 ablation cells
    /// (`ff+fixed`, `ff+alif`, `rec+fixed`, `rec+alif`) run without divergence,
    /// avoid constant-predictor collapse (`n_distinct_predicted > 1`), stay in
    /// the healthy spiking band, and keep negative input weights `< 80%`.
    #[test]
    fn four_ablation_cells_stay_healthy_on_20_class_700_channel_fixture() {
        let (n_in, t_len, n_classes) = (700usize, 12usize, 20usize);
        let mut rng = Rng::new(0x0005_4D07_0020);
        let mut make_split = |n: usize| -> Vec<ShdExample> {
            (0..n)
                .map(|idx| {
                    let label = (idx % n_classes) as u32;
                    let mut frames = vec![0.0f32; t_len * n_in];
                    for tt in 0..t_len {
                        for rep in 0..6 {
                            let ch = (label as usize * 35 + rep * 4 + rng.gen_index(3)) % n_in;
                            frames[tt * n_in + ch] = 1.0;
                        }
                    }
                    ShdExample {
                        frames,
                        t: t_len,
                        n_in,
                        label,
                    }
                })
                .collect()
        };
        let train = make_split(60);
        let test = make_split(40);

        for &rec in &[false, true] {
            for &ad in &[false, true] {
                let c = ShdAlifConfig::feedforward_fixed(32, n_classes, 0.02, 3)
                    .with_recurrent(rec)
                    .with_adaptive(ad);
                let label = c.arch_label();
                let mut arm = ShdAlifArm::new(&train[0], &c, ShdAlifRule::Dfa, 77);
                let eval = arm.train_and_evaluate_detailed(c.epochs, &train, &test);
                assert!(
                    !eval.diverged,
                    "{label} diverged on 20-class 700ch fixture: {:?}",
                    eval.defects()
                );
                assert!(
                    eval.n_distinct_predicted > 1,
                    "{label} collapsed to {} distinct class (defects: {:?})",
                    eval.n_distinct_predicted,
                    eval.defects()
                );
                assert!(
                    eval.mean_activity >= ACTIVITY_MIN && eval.mean_activity <= ACTIVITY_MAX,
                    "{label} mean_activity {:.4} outside [{ACTIVITY_MIN}, {ACTIVITY_MAX}]",
                    eval.mean_activity
                );
                let neg_frac = arm.negative_win_fraction();
                assert!(
                    neg_frac < 0.80,
                    "{label} negative win fraction {neg_frac:.3} >= 0.80"
                );
            }
        }
    }

    /// Comprehensive unit test for `ShdAlifRule::RlLearnedFb`: verifies
    /// non-collapse, `< 80%` negative input weights on a 20-class fixture,
    /// feedback weight updates, spectral stability, and GC3 bit-determinism.
    #[test]
    fn alif_rl_learned_fb_non_collapse_updates_feedback_and_is_gc3_deterministic() {
        let (n_in, t_len, n_classes) = (40usize, 10usize, 20usize);
        let train = toy(80, n_in, t_len, n_classes, 301);
        let test = toy(40, n_in, t_len, n_classes, 302);
        let c = ShdAlifConfig::feedforward_fixed(32, n_classes, 0.02, 4)
            .with_recurrent(true)
            .with_adaptive(true);

        let mut a = ShdAlifArm::new(&train[0], &c, ShdAlifRule::RlLearnedFb, 0xA11F_0030);
        let before_fb = a.learned_feedback_weights().to_vec();
        let eval_a = a.train_and_evaluate_detailed(c.epochs, &train, &test);

        assert_eq!(
            ShdAlifRule::RlLearnedFb.label(),
            SHD_ALIF_RL_LEARNED_FB_LABEL
        );
        assert!(
            !eval_a.diverged,
            "RlLearnedFb diverged: {:?}",
            eval_a.defects()
        );
        assert!(
            eval_a.n_distinct_predicted > 1,
            "RlLearnedFb collapsed to {} predicted class",
            eval_a.n_distinct_predicted
        );
        assert!(
            a.negative_win_fraction() < 0.80,
            "RlLearnedFb negative win fraction {:.3} >= 0.80",
            a.negative_win_fraction()
        );
        assert!(
            a.recurrent_spectral_radius() <= MAX_RECURRENT_SPECTRAL_RADIUS + 1e-4,
            "RlLearnedFb spectral radius {:.4} > {MAX_RECURRENT_SPECTRAL_RADIUS}",
            a.recurrent_spectral_radius()
        );
        assert_ne!(
            a.learned_feedback_weights(),
            before_fb.as_slice(),
            "RlLearnedFb did not update its learned feedback weights"
        );

        // GC3 bit-determinism: identical seed produces bit-identical eval and weights.
        let mut b = ShdAlifArm::new(&train[0], &c, ShdAlifRule::RlLearnedFb, 0xA11F_0030);
        let eval_b = b.train_and_evaluate_detailed(c.epochs, &train, &test);
        assert_eq!(eval_a.accuracy.to_bits(), eval_b.accuracy.to_bits());
        assert_eq!(eval_a.loss.to_bits(), eval_b.loss.to_bits());
        assert_eq!(
            eval_a.mean_activity.to_bits(),
            eval_b.mean_activity.to_bits()
        );
        assert_eq!(
            a.learned_feedback_weights()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            b.learned_feedback_weights()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            a.arch.win.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.arch.win.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }
}
