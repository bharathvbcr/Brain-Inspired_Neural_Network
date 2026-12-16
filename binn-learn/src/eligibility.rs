//! Eligibility traces (U09).
//!
//! Continuous-time rule on each synapse:
//!
//! ```text
//! de/dt = −e/τ_e + STDP(pre, post)
//! ```
//!
//! Discrete closed-form decay between events: `e ← e · exp(−Δt/τ_e)`.
//! STDP is the classic exponential nearest-neighbor kernel: pre-before-post
//! (Δt = t_post − t_pre > 0) raises the trace; post-before-pre lowers it.

use binn_core::Tick;
use binn_engine::{Cell, Synapse, K, THETA_REST};

/// Postsynaptic dendritic and somatic context supplied to an [`EligibilityRule`]
/// at the moment of an STDP event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EligibilityContext {
    /// Postsynaptic somatic membrane potential (pre-reset when the cell fired).
    pub v_post: f32,
    /// Postsynaptic adaptive threshold (pre-reset when the cell fired).
    pub theta_post: f32,
    /// Whether the synapse's target dendritic branch crossed its plateau threshold
    /// (`Cell::branch_plateau((edge % K) as u8)`).
    pub branch_plateau: bool,
}

impl EligibilityContext {
    /// Construct an explicit eligibility context.
    #[inline]
    pub const fn new(v_post: f32, theta_post: f32, branch_plateau: bool) -> Self {
        Self {
            v_post,
            theta_post,
            branch_plateau,
        }
    }

    /// Build context from a postsynaptic [`Cell`] and CSR `edge` index.
    ///
    /// When `use_pre_reset` is `true`, somatic `(v_post, theta_post)` are read
    /// from the cell's pre-reset spike snapshot (`pre_reset_v`, `pre_reset_theta`);
    /// otherwise they are read from the cell's current `(v, theta)` (e.g. for
    /// non-firing [`crate::CandidateSpike`] losers).
    #[inline]
    pub fn from_cell_edge(cell: &Cell, edge: usize, use_pre_reset: bool) -> Self {
        let branch = (edge % K) as u8;
        let (v_post, theta_post) = if use_pre_reset {
            (cell.pre_reset_v, cell.pre_reset_theta)
        } else {
            (cell.v, cell.theta)
        };
        Self {
            v_post,
            theta_post,
            branch_plateau: cell.branch_plateau(branch),
        }
    }
}

impl Default for EligibilityContext {
    #[inline]
    fn default() -> Self {
        Self {
            v_post: 0.0,
            theta_post: THETA_REST,
            branch_plateau: false,
        }
    }
}

/// Zero-cost, statically dispatched synaptic eligibility trace rule.
///
/// Implemented by standalone traces ([`Eligibility`], [`DualEligibility`],
/// [`SurrogateEligibility`], [`PlateauGatedEligibility`]) and composable
/// combinators such as [`PlateauGated`].
pub trait EligibilityRule {
    /// Lazy-decay `syn` from `syn.last_elig_update` to `t`, updating
    /// `syn.last_elig_update = t`.
    fn decay_to(&self, syn: &mut Synapse, t: Tick);

    /// Deposit an STDP contribution for a `(t_pre, t_post)` pair onto `syn`
    /// without decaying first.
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, ctx: EligibilityContext);

    /// Deposit a `scale`-weighted STDP contribution (used by counterfactual
    /// [`crate::CandidateSpike`] updates).
    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        ctx: EligibilityContext,
    ) {
        let e0 = syn.eligibility;
        let s0 = syn.elig_slow;
        self.add_stdp(syn, t_pre, t_post, ctx);
        let de = syn.eligibility - e0;
        let ds = syn.elig_slow - s0;
        syn.eligibility = e0 + scale * de;
        syn.elig_slow = s0 + scale * ds;
    }

    /// True iff every trace component managed by this rule is exact `+0.0`
    /// (IEEE-754 zero bits), allowing the weight-apply fast path to skip decay.
    fn is_zero_trace(&self, syn: &Synapse) -> bool;
}

/// LTP amplitude (pre-before-post).
pub const A_PLUS: f32 = 1.0;
/// LTD amplitude (post-before-pre).
pub const A_MINUS: f32 = 1.0;
/// LTP time constant (ticks).
pub const TAU_PLUS: f32 = 20.0;
/// LTD time constant (ticks).
pub const TAU_MINUS: f32 = 20.0;

/// Classic exponential STDP kernel on `dt = t_post − t_pre` (ticks as `f32`).
///
/// - `dt > 0` (pre before post): `+A₊ · exp(−dt/τ₊)`
/// - `dt < 0` (post before pre): `−A₋ · exp(−|dt|/τ₋)`
/// - `dt == 0`: `0`
#[inline]
pub fn stdp(dt: f32) -> f32 {
    if dt > 0.0 {
        A_PLUS * (-dt / TAU_PLUS).exp()
    } else if dt < 0.0 {
        // dt is negative ⇒ exp(dt/τ) = exp(−|dt|/τ)
        -A_MINUS * (dt / TAU_MINUS).exp()
    } else {
        0.0
    }
}

/// Closed-form eligibility decay over `dt` ticks: `e · exp(−dt/τ_e)`.
#[inline]
pub fn decay(e: f32, dt: f32, tau_e: f32) -> f32 {
    debug_assert!(tau_e > 0.0, "tau_e must be positive");
    if dt <= 0.0 || (e == 0.0 && dt.is_finite() && tau_e > 0.0 && tau_e.is_finite()) {
        return e;
    }
    e * (-dt / tau_e).exp()
}

/// One Euler / event step: decay then add an STDP contribution.
#[inline]
pub fn step(e: f32, dt: f32, tau_e: f32, stdp_contrib: f32) -> f32 {
    decay(e, dt, tau_e) + stdp_contrib
}

/// Eligibility-trace helper bound to a decay time constant.
#[derive(Clone, Debug)]
pub struct Eligibility {
    /// Trace decay time constant `τ_e` (ticks).
    pub tau_e: f32,
}

impl Eligibility {
    /// Construct with decay constant `τ_e`.
    #[inline]
    pub fn new(tau_e: f32) -> Self {
        assert!(tau_e > 0.0, "tau_e must be positive");
        Self { tau_e }
    }

    /// Lazy-decay one synapse from `last_elig_update` to event/now time `t`.
    ///
    /// Updates `eligibility` and advances `last_elig_update` to `t`.
    #[inline]
    pub fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        let dt = if t >= syn.last_elig_update {
            (t - syn.last_elig_update) as f32
        } else {
            0.0
        };
        syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        syn.last_elig_update = t;
    }

    /// Decay every synapse eligibility by `dt` ticks (optional hygiene).
    ///
    /// Prefer [`Self::decay_to`] for event-time STDP; this does not advance
    /// `last_elig_update`.
    pub fn decay_all(&self, synapses: &mut [Synapse], dt: f32) {
        for syn in synapses {
            syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        }
    }

    /// Lazy-decay every synapse to absolute time `t` (optional hygiene).
    pub fn decay_all_to(&self, synapses: &mut [Synapse], t: Tick) {
        for syn in synapses {
            self.decay_to(syn, t);
        }
    }

    /// Add STDP(`t_post − t_pre`) onto one synapse (no decay).
    #[inline]
    pub fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick) {
        let dt = t_post as f32 - t_pre as f32;
        syn.eligibility += stdp(dt);
    }

    /// Decay by `dt` then add STDP for a single pre/post pair.
    pub fn update_pair(&self, syn: &mut Synapse, dt: f32, t_pre: Tick, t_post: Tick) {
        let contrib = stdp(t_post as f32 - t_pre as f32);
        syn.eligibility = step(syn.eligibility, dt, self.tau_e, contrib);
    }
}

/// STDP kernel weighted by somatic membrane proximity to threshold.
///
/// `contrib = STDP(t_post - t_pre) / (1 + beta * |v_post - theta_post|)^2`
#[inline]
pub fn stdp_surrogate(dt: f32, v_post: f32, theta_post: f32, beta: f32) -> f32 {
    let base = stdp(dt);
    if base == 0.0 {
        return 0.0;
    }
    let dist = if v_post == theta_post {
        0.0
    } else if !v_post.is_finite() || !theta_post.is_finite() {
        return 0.0;
    } else {
        (v_post - theta_post).abs()
    };
    let prox = 1.0 / (1.0 + beta * dist).powi(2);
    base * prox
}

/// Surrogate-weighted eligibility trace helper.
#[derive(Clone, Debug)]
pub struct SurrogateEligibility {
    pub tau_e: f32,
    pub beta: f32,
}

impl SurrogateEligibility {
    pub fn new(tau_e: f32, beta: f32) -> Self {
        assert!(tau_e > 0.0, "tau_e must be positive");
        assert!(beta >= 0.0, "beta must be non-negative");
        Self { tau_e, beta }
    }

    #[inline]
    pub fn add_stdp(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        v_post: f32,
        theta_post: f32,
    ) {
        let dt = t_post as f32 - t_pre as f32;
        syn.eligibility += stdp_surrogate(dt, v_post, theta_post, self.beta);
    }
}

/// Dual-timescale eligibility trace: fast (spike timing) + slow (temporal context).
///
/// Combined trace: `e = α · e_fast + (1−α) · e_slow`
/// where `e_fast` decays with `tau_fast` and `e_slow` with `tau_slow`.
///
/// The fast trace captures precise spike-timing correlations.
/// The slow trace maintains longer temporal context for delayed credit.
#[derive(Clone, Debug)]
pub struct DualEligibility {
    pub tau_fast: f32,
    pub tau_slow: f32,
    pub alpha: f32,
}

impl DualEligibility {
    pub fn new(tau_fast: f32, tau_slow: f32, alpha: f32) -> Self {
        assert!(tau_fast > 0.0, "tau_fast must be positive");
        assert!(tau_slow > 0.0, "tau_slow must be positive");
        assert!((0.0..=1.0).contains(&alpha), "alpha must be in [0, 1]");
        Self {
            tau_fast,
            tau_slow,
            alpha,
        }
    }

    #[inline]
    pub fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        let dt = if t >= syn.last_elig_update {
            (t - syn.last_elig_update) as f32
        } else {
            0.0
        };
        let fast_decayed = decay(syn.eligibility, dt, self.tau_fast);
        let slow_decayed = decay(syn.elig_slow, dt, self.tau_slow);
        syn.elig_slow = slow_decayed;
        syn.eligibility = self.alpha * fast_decayed + (1.0 - self.alpha) * slow_decayed;
        syn.last_elig_update = t;
    }

    pub fn decay_all_to(&self, synapses: &mut [Synapse], t: Tick) {
        for syn in synapses {
            self.decay_to(syn, t);
        }
    }

    #[inline]
    pub fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick) {
        let dt = t_post as f32 - t_pre as f32;
        let stdp_val = stdp(dt);
        syn.eligibility += stdp_val;
        syn.elig_slow += stdp_val;
    }
}

/// Dendritic plateau-gated eligibility trace helper.
///
/// Eligibility traces are updated ONLY when the synapse's target dendritic branch
/// generates a local plateau potential (v_dend >= threshold).
#[derive(Clone, Debug)]
pub struct PlateauGatedEligibility {
    pub tau_e: f32,
    pub plateau_threshold: f32,
}

impl PlateauGatedEligibility {
    pub fn new(tau_e: f32, plateau_threshold: f32) -> Self {
        assert!(tau_e > 0.0);
        assert!(plateau_threshold > 0.0);
        Self {
            tau_e,
            plateau_threshold,
        }
    }

    #[inline]
    pub fn add_stdp_gated(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, branch_v: f32) {
        if branch_v >= self.plateau_threshold {
            let dt = t_post as f32 - t_pre as f32;
            syn.eligibility += stdp(dt);
        }
    }
}

/// Generic combinator that gates any inner [`EligibilityRule`] on dendritic
/// branch plateau state (`EligibilityContext::branch_plateau`).
#[derive(Clone, Debug)]
pub struct PlateauGated<R> {
    pub inner: R,
}

impl<R> PlateauGated<R> {
    /// Wrap an inner [`EligibilityRule`] with dendritic plateau gating.
    #[inline]
    pub fn new(inner: R) -> Self {
        Self { inner }
    }
}

impl EligibilityRule for Eligibility {
    #[inline]
    fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        Eligibility::decay_to(self, syn, t);
    }

    #[inline]
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, _ctx: EligibilityContext) {
        Eligibility::add_stdp(self, syn, t_pre, t_post);
    }

    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        _ctx: EligibilityContext,
    ) {
        let dt = t_post as f32 - t_pre as f32;
        syn.eligibility += scale * stdp(dt);
    }

    #[inline]
    fn is_zero_trace(&self, syn: &Synapse) -> bool {
        syn.eligibility.to_bits() == 0
    }
}

impl EligibilityRule for DualEligibility {
    #[inline]
    fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        DualEligibility::decay_to(self, syn, t);
    }

    #[inline]
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, _ctx: EligibilityContext) {
        DualEligibility::add_stdp(self, syn, t_pre, t_post);
    }

    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        _ctx: EligibilityContext,
    ) {
        let dt = t_post as f32 - t_pre as f32;
        let stdp_val = scale * stdp(dt);
        syn.eligibility += stdp_val;
        syn.elig_slow += stdp_val;
    }

    #[inline]
    fn is_zero_trace(&self, syn: &Synapse) -> bool {
        syn.eligibility.to_bits() == 0 && syn.elig_slow.to_bits() == 0
    }
}

impl EligibilityRule for SurrogateEligibility {
    #[inline]
    fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        let dt = if t >= syn.last_elig_update {
            (t - syn.last_elig_update) as f32
        } else {
            0.0
        };
        syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        syn.last_elig_update = t;
    }

    #[inline]
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, ctx: EligibilityContext) {
        SurrogateEligibility::add_stdp(self, syn, t_pre, t_post, ctx.v_post, ctx.theta_post);
    }

    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        ctx: EligibilityContext,
    ) {
        let dt = t_post as f32 - t_pre as f32;
        syn.eligibility += scale * stdp_surrogate(dt, ctx.v_post, ctx.theta_post, self.beta);
    }

    #[inline]
    fn is_zero_trace(&self, syn: &Synapse) -> bool {
        syn.eligibility.to_bits() == 0
    }
}

impl EligibilityRule for PlateauGatedEligibility {
    #[inline]
    fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        let dt = if t >= syn.last_elig_update {
            (t - syn.last_elig_update) as f32
        } else {
            0.0
        };
        syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        syn.last_elig_update = t;
    }

    #[inline]
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, ctx: EligibilityContext) {
        if ctx.branch_plateau {
            let dt = t_post as f32 - t_pre as f32;
            syn.eligibility += stdp(dt);
        }
    }

    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        ctx: EligibilityContext,
    ) {
        if ctx.branch_plateau {
            let dt = t_post as f32 - t_pre as f32;
            syn.eligibility += scale * stdp(dt);
        }
    }

    #[inline]
    fn is_zero_trace(&self, syn: &Synapse) -> bool {
        syn.eligibility.to_bits() == 0
    }
}

impl<R: EligibilityRule> EligibilityRule for PlateauGated<R> {
    #[inline]
    fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        self.inner.decay_to(syn, t);
    }

    #[inline]
    fn add_stdp(&self, syn: &mut Synapse, t_pre: Tick, t_post: Tick, ctx: EligibilityContext) {
        if ctx.branch_plateau {
            self.inner.add_stdp(syn, t_pre, t_post, ctx);
        }
    }

    #[inline]
    fn add_stdp_scaled(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        scale: f32,
        ctx: EligibilityContext,
    ) {
        if ctx.branch_plateau {
            self.inner.add_stdp_scaled(syn, t_pre, t_post, scale, ctx);
        }
    }

    #[inline]
    fn is_zero_trace(&self, syn: &Synapse) -> bool {
        self.inner.is_zero_trace(syn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_engine::Synapse;

    #[test]
    fn pre_before_post_raises_trace() {
        let e = Eligibility::new(50.0);
        let mut syn = Synapse::new(0.5, 1);
        // pre at 10, post at 15 ⇒ Δt = +5 > 0 ⇒ LTP
        e.add_stdp(&mut syn, 10, 15);
        assert!(
            syn.eligibility > 0.0,
            "pre-before-post must raise eligibility, got {}",
            syn.eligibility
        );
        let expected = stdp(5.0);
        assert!((syn.eligibility - expected).abs() < 1e-6);
    }

    #[test]
    fn post_before_pre_lowers_trace() {
        let e = Eligibility::new(50.0);
        let mut syn = Synapse::new(0.5, 1);
        // post at 10, pre at 15 ⇒ Δt = −5 < 0 ⇒ LTD
        e.add_stdp(&mut syn, 15, 10);
        assert!(
            syn.eligibility < 0.0,
            "post-before-pre must lower eligibility, got {}",
            syn.eligibility
        );
        let expected = stdp(-5.0);
        assert!((syn.eligibility - expected).abs() < 1e-6);
    }

    #[test]
    fn decay_matches_closed_form() {
        let tau = 10.0f32;
        let e0 = 1.0f32;
        for &t in &[0.0f32, 1.0, 2.5, 5.0, 10.0, 20.0] {
            let got = decay(e0, t, tau);
            let expected = e0 * (-t / tau).exp();
            assert!(
                (got - expected).abs() < 1e-6,
                "decay mismatch at t={t}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn step_decay_then_stdp() {
        let tau = 20.0f32;
        let e0 = 0.5f32;
        let dt = 4.0f32;
        let contrib = stdp(3.0);
        let got = step(e0, dt, tau, contrib);
        let expected = e0 * (-dt / tau).exp() + contrib;
        assert!((got - expected).abs() < 1e-6);
    }

    #[test]
    fn decay_to_uses_last_elig_update() {
        let e = Eligibility::new(10.0);
        let mut syn = Synapse::new(0.5, 1);
        syn.eligibility = 1.0;
        syn.last_elig_update = 0;
        e.decay_to(&mut syn, 5);
        let expected = decay(1.0, 5.0, 10.0);
        assert!((syn.eligibility - expected).abs() < 1e-6);
        assert_eq!(syn.last_elig_update, 5);
        // Second call at same t is a no-op.
        e.decay_to(&mut syn, 5);
        assert!((syn.eligibility - expected).abs() < 1e-6);
    }

    #[test]
    fn stdp_surrogate_weights_by_membrane_proximity() {
        let base_stdp = stdp(5.0);
        let near = stdp_surrogate(5.0, 0.9, 1.0, 1.0); // dist = 0.1
        let far = stdp_surrogate(5.0, 0.0, 1.0, 1.0); // dist = 1.0
        assert!(
            near > far,
            "near threshold should have higher surrogate eligibility"
        );
        assert!(
            near < base_stdp,
            "surrogate proximity should attenuate STDP when dist > 0"
        );
        // Forced spike on a k-WTA muted cell sets v_post == theta_post == +inf:
        // distance is 0 so proximity is 1.0 (never NaN).
        let forced_muted = stdp_surrogate(5.0, f32::INFINITY, f32::INFINITY, 2.0);
        assert_eq!(forced_muted.to_bits(), base_stdp.to_bits());
        // Subthreshold muted cell (finite v, +inf theta): zero surrogate weight, never NaN.
        let sub_muted = stdp_surrogate(5.0, 0.5, f32::INFINITY, 0.0);
        assert_eq!(sub_muted.to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn dual_eligibility_combines_traces() {
        let de = DualEligibility::new(10.0, 100.0, 0.5);
        let mut syn = Synapse::new(0.5, 1);
        syn.eligibility = 1.0;
        syn.elig_slow = 1.0;
        syn.last_elig_update = 0;

        de.decay_to(&mut syn, 10);

        let expected_fast = decay(1.0, 10.0, 10.0);
        let expected_slow = decay(1.0, 10.0, 100.0);
        let expected_combined = 0.5 * expected_fast + 0.5 * expected_slow;

        assert!((syn.elig_slow - expected_slow).abs() < 1e-6);
        assert!((syn.eligibility - expected_combined).abs() < 1e-6);
    }

    #[test]
    fn dual_eligibility_adds_stdp_to_both() {
        let de = DualEligibility::new(10.0, 100.0, 0.5);
        let mut syn = Synapse::new(0.5, 1);
        syn.eligibility = 0.0;
        syn.elig_slow = 0.0;

        de.add_stdp(&mut syn, 10, 15); // pre before post -> dt = 5

        let expected = stdp(5.0);
        assert!((syn.eligibility - expected).abs() < 1e-6);
        assert!((syn.elig_slow - expected).abs() < 1e-6);
    }

    #[test]
    fn test_plateau_gated_eligibility() {
        let e = PlateauGatedEligibility::new(20.0, 0.8);
        let mut syn = Synapse::new(0.5, 1);
        syn.eligibility = 0.0;

        // Under threshold: no STDP added
        e.add_stdp_gated(&mut syn, 10, 15, 0.7);
        assert_eq!(syn.eligibility, 0.0);

        // Above threshold: STDP added
        e.add_stdp_gated(&mut syn, 10, 15, 0.9);
        assert!(syn.eligibility > 0.0);
    }

    #[test]
    fn zero_eligibility_fast_path_is_ieee754_bit_exact() {
        let e_vals = [
            0.0f32,
            -0.0f32,
            1e-38,
            -1e-38,
            0.5,
            -0.5,
            f32::NAN,
            f32::INFINITY,
        ];
        let dts = [
            -1.0f32,
            -0.0,
            0.0,
            1e-6,
            1.0,
            50.0,
            1e6,
            1e38,
            f32::INFINITY,
            f32::NAN,
        ];
        let taus = [1e-6f32, 10.0, 1e6, f32::INFINITY, f32::NAN];

        for &e in &e_vals {
            for &dt in &dts {
                for &tau in &taus {
                    // `debug_assert!(tau_e > 0.0)` holds for positive/infinite taus; skip NaN
                    // under debug assertions while still checking positive + infinite bounds.
                    if cfg!(debug_assertions) && (tau.is_nan() || tau <= 0.0) {
                        continue;
                    }
                    let reference = if dt <= 0.0 { e } else { e * (-dt / tau).exp() };
                    let got = decay(e, dt, tau);
                    if reference.is_nan() {
                        assert!(
                            got.is_nan(),
                            "expected NaN for e={e:?} dt={dt:?} tau={tau:?}"
                        );
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            reference.to_bits(),
                            "bit mismatch for e={e:?} dt={dt:?} tau={tau:?}"
                        );
                    }
                }
            }
        }

        // Verify `decay_to` still advances `last_elig_update` when `eligibility == 0.0`
        // (required by `PruningStrategy::Age`).
        let elig = Eligibility::new(25.0);
        let mut syn = Synapse::new(0.4, 1);
        syn.eligibility = -0.0;
        syn.last_elig_update = 3;
        elig.decay_to(&mut syn, 42);
        assert_eq!(syn.eligibility.to_bits(), (-0.0f32).to_bits());
        assert_eq!(syn.last_elig_update, 42);

        let dual = DualEligibility::new(10.0, 100.0, 0.5);
        let mut dsyn = Synapse::new(0.4, 1);
        dsyn.last_elig_update = 5;
        dual.decay_to(&mut dsyn, 99);
        assert_eq!(dsyn.eligibility.to_bits(), 0.0f32.to_bits());
        assert_eq!(dsyn.elig_slow.to_bits(), 0.0f32.to_bits());
        assert_eq!(dsyn.last_elig_update, 99);
    }

    #[test]
    fn eligibility_rule_trait_covers_all_implementations_and_composition() {
        let ctx_plateau = EligibilityContext::new(0.95, 1.0, true);
        let ctx_no_plateau = EligibilityContext::new(0.1, 1.0, false);

        // 1. Eligibility
        let base = Eligibility::new(20.0);
        let mut s_base = Synapse::new(0.5, 1);
        assert!(base.is_zero_trace(&s_base));
        EligibilityRule::add_stdp(&base, &mut s_base, 10, 15, ctx_no_plateau);
        assert!(!base.is_zero_trace(&s_base));
        assert!((s_base.eligibility - stdp(5.0)).abs() < 1e-6);
        EligibilityRule::decay_to(&base, &mut s_base, 25);
        assert!((s_base.eligibility - decay(stdp(5.0), 25.0, 20.0)).abs() < 1e-6);

        // 2. DualEligibility
        let dual = DualEligibility::new(10.0, 100.0, 0.5);
        let mut s_dual = Synapse::new(0.5, 1);
        assert!(dual.is_zero_trace(&s_dual));
        EligibilityRule::add_stdp(&dual, &mut s_dual, 10, 15, ctx_no_plateau);
        assert!(!dual.is_zero_trace(&s_dual));
        assert!((s_dual.eligibility - stdp(5.0)).abs() < 1e-6);
        assert!((s_dual.elig_slow - stdp(5.0)).abs() < 1e-6);
        // Even if fast trace is zeroed, non-zero slow trace means not zero trace.
        s_dual.eligibility = 0.0;
        assert!(!dual.is_zero_trace(&s_dual));
        EligibilityRule::decay_to(&dual, &mut s_dual, 20);
        assert!(s_dual.eligibility > 0.0);

        // 3. SurrogateEligibility
        let surr = SurrogateEligibility::new(20.0, 2.0);
        let mut s_near = Synapse::new(0.5, 1);
        let mut s_far = Synapse::new(0.5, 1);
        EligibilityRule::add_stdp(&surr, &mut s_near, 10, 15, ctx_plateau);
        EligibilityRule::add_stdp(&surr, &mut s_far, 10, 15, ctx_no_plateau);
        assert!(s_near.eligibility > s_far.eligibility);
        assert!(!surr.is_zero_trace(&s_near));
        EligibilityRule::decay_to(&surr, &mut s_near, 10);
        assert_eq!(s_near.last_elig_update, 10);

        // 4. PlateauGatedEligibility
        let pge = PlateauGatedEligibility::new(20.0, 0.8);
        let mut s_pge = Synapse::new(0.5, 1);
        EligibilityRule::add_stdp(&pge, &mut s_pge, 10, 15, ctx_no_plateau);
        assert!(pge.is_zero_trace(&s_pge));
        EligibilityRule::add_stdp(&pge, &mut s_pge, 10, 15, ctx_plateau);
        assert!(!pge.is_zero_trace(&s_pge));
        assert!((s_pge.eligibility - stdp(5.0)).abs() < 1e-6);

        // 5. PlateauGated<DualEligibility>
        let pg_dual = PlateauGated::new(DualEligibility::new(10.0, 100.0, 0.4));
        let mut s_pgd = Synapse::new(0.5, 1);
        EligibilityRule::add_stdp(&pg_dual, &mut s_pgd, 10, 15, ctx_no_plateau);
        assert!(pg_dual.is_zero_trace(&s_pgd));
        assert_eq!(s_pgd.elig_slow, 0.0);
        EligibilityRule::add_stdp(&pg_dual, &mut s_pgd, 10, 15, ctx_plateau);
        assert!(!pg_dual.is_zero_trace(&s_pgd));
        assert!((s_pgd.eligibility - stdp(5.0)).abs() < 1e-6);
        assert!((s_pgd.elig_slow - stdp(5.0)).abs() < 1e-6);
        EligibilityRule::decay_to(&pg_dual, &mut s_pgd, 20);
        let exp_fast = decay(stdp(5.0), 20.0, 10.0);
        let exp_slow = decay(stdp(5.0), 20.0, 100.0);
        assert!((s_pgd.elig_slow - exp_slow).abs() < 1e-6);
        assert!((s_pgd.eligibility - (0.4 * exp_fast + 0.6 * exp_slow)).abs() < 1e-6);
    }
}
