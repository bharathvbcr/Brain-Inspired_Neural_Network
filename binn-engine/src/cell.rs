//! Multi-compartment dendritic LIF cell (U05).
//!
//! Lazy state update: sub-threshold dynamics are integrated exactly only when
//! the cell is touched (`advance_to`). Silent cells cost nothing.
//!
//! Each of [`K`] dendritic compartments holds its own voltage `v_dend` with
//! leak toward its tonic branch current. The soma couples to compartments via
//! conductance [`Cell::g_c`] and alone owns spike threshold / reset.

use binn_core::time::Tick;

/// Cell index into the engine's cell table.
pub type CellId = u32;

/// Number of dendritic compartments per cell.
pub const K: usize = 4;

/// Resting / asymptotic adaptive threshold.
pub const THETA_REST: f32 = 1.0;
/// Adaptive-threshold time constant (ticks).
pub const TAU_THETA: f32 = 20.0;
/// Threshold increment applied on each spike.
pub const DELTA_THETA: f32 = 0.2;
/// Post-spike membrane reset (soma only).
pub const V_RESET: f32 = 0.0;
/// Default membrane (soma) time constant (ticks).
pub const DEFAULT_TAU_M: f32 = 10.0;
/// Default dendritic compartment time constant (ticks).
pub const DEFAULT_TAU_D: f32 = 10.0;
/// Default dendrite→soma coupling conductance.
///
/// With the instantaneous deposit coupling `v += g_c · amount`, `g_c = 1`
/// preserves unit-weight inject → spike at rest threshold.
pub const DEFAULT_G_C: f32 = 1.0;
/// Default voltage impulse for external inject events.
pub const INJECT_WEIGHT: f32 = 1.0;
/// Voltage threshold for dendritic plateau detection.
pub const PLATEAU_THRESHOLD: f32 = 0.8;
/// Lower bound on slow homeostatic threshold offset (`theta + theta_homeo >= 0.15`).
pub const THETA_HOMEO_MIN: f32 = -0.85;
/// Upper bound on slow homeostatic threshold offset.
pub const THETA_HOMEO_MAX: f32 = 4.0;
/// Minimum effective spike threshold when slow homeostasis is active.
pub const MIN_EFFECTIVE_THETA: f32 = 0.05;

/// Dale's-law cell polarity (excitatory or inhibitory presynaptic sign).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CellSign {
    /// Excitatory neuron: all outgoing synaptic weights stay non-negative (`w >= 0`).
    #[default]
    Excitatory,
    /// Inhibitory neuron: all outgoing synaptic weights stay non-positive (`w <= 0`).
    Inhibitory,
}

impl CellSign {
    /// Clamp a synaptic weight to respect Dale's law for this presynaptic sign.
    ///
    /// Normalizes `-0.0` to `+0.0` so sparse eligibility clean-weight invariants
    /// stay intact.
    #[inline]
    pub fn clamp_weight(self, w: f32) -> f32 {
        match self {
            CellSign::Excitatory => {
                if w <= 0.0 {
                    0.0
                } else {
                    w
                }
            }
            CellSign::Inhibitory => {
                if w >= 0.0 {
                    0.0
                } else {
                    w
                }
            }
        }
    }
}

/// Multi-compartment dendritic LIF cell with adaptive somatic threshold.
///
/// Sub-threshold dynamics (piecewise-constant branch currents `I[i]`):
///
/// ```text
/// τ_d  dv_dend[i]/dt = −v_dend[i] + I[i]
/// τ_m  dv/dt          = −v + Σ_i g_c · (v_dend[i] − v)
/// ```
///
/// Synaptic events are voltage impulses into a dendritic compartment via
/// [`Cell::deposit`] (not a routing tag onto the soma). Tonic drive is set with
/// [`Cell::set_branch_current`]. Adaptive threshold relaxes toward
/// [`THETA_REST`] with time constant [`TAU_THETA`]. When slow rate homeostasis
/// is enabled (`tau_homeo > 0.0`), `theta_homeo` tracks firing-rate deviation
/// from `target_rate` on the slow timescale `tau_homeo >> TAU_THETA`.
#[derive(Clone, Debug)]
pub struct Cell {
    /// Somatic membrane potential.
    pub v: f32,
    /// Per-compartment dendritic voltages.
    pub v_dend: [f32; K],
    /// Adaptive spike threshold (soma).
    pub theta: f32,
    /// Soma membrane time constant (ticks).
    pub tau_m: f32,
    /// Dendritic compartment time constant (ticks).
    pub tau_d: f32,
    /// Dendrite→soma coupling conductance.
    pub g_c: f32,
    /// Tonic current into each dendritic compartment (piecewise constant).
    pub branches: [f32; K],
    /// Tick of the last state update.
    pub last: Tick,
    /// Dale's-law cell polarity (excitatory or inhibitory).
    pub sign: CellSign,
    /// Slow exponential moving average of firing rate (spikes/tick).
    pub rate_ema: f32,
    /// Slow homeostatic threshold offset added to `theta` when `tau_homeo > 0.0`.
    pub theta_homeo: f32,
    /// Target firing rate (spikes/tick) for slow homeostatic regulation.
    pub target_rate: f32,
    /// Slow homeostatic time constant (ticks; `0.0` disables homeostasis).
    pub tau_homeo: f32,
}

impl Cell {
    /// Resting cell at tick 0 with the given soma membrane time constant.
    ///
    /// Dendritic `τ_d` defaults to [`DEFAULT_TAU_D`]; coupling to [`DEFAULT_G_C`].
    /// Dale's-law sign defaults to [`CellSign::Excitatory`] and slow homeostasis
    /// is disabled (`tau_homeo = 0.0`) so existing fast paths stay bit-identical.
    #[inline]
    pub fn new(tau_m: f32) -> Self {
        Self {
            v: 0.0,
            v_dend: [0.0; K],
            theta: THETA_REST,
            tau_m,
            tau_d: DEFAULT_TAU_D,
            g_c: DEFAULT_G_C,
            branches: [0.0; K],
            last: 0,
            sign: CellSign::Excitatory,
            rate_ema: 0.0,
            theta_homeo: 0.0,
            target_rate: 0.0,
            tau_homeo: 0.0,
        }
    }

    /// Resting cell with [`DEFAULT_TAU_M`].
    #[inline]
    pub fn default_params() -> Self {
        Self::new(DEFAULT_TAU_M)
    }

    /// Builder: set Dale's-law polarity for this cell.
    #[inline]
    pub fn with_sign(mut self, sign: CellSign) -> Self {
        self.sign = sign;
        self
    }

    /// Builder: enable slow homeostatic threshold regulation toward `target_rate`
    /// with timescale `tau_homeo` (`tau_homeo >> TAU_THETA`).
    #[inline]
    pub fn with_homeostasis(mut self, target_rate: f32, tau_homeo: f32) -> Self {
        self.enable_homeostasis(target_rate, tau_homeo);
        self
    }

    /// Enable slow homeostatic threshold regulation on an existing cell.
    #[inline]
    pub fn enable_homeostasis(&mut self, target_rate: f32, tau_homeo: f32) {
        assert!(
            target_rate.is_finite() && target_rate >= 0.0,
            "target_rate must be finite and non-negative (got {target_rate})"
        );
        assert!(
            tau_homeo.is_finite() && tau_homeo > 0.0,
            "tau_homeo must be finite and positive (got {tau_homeo})"
        );
        self.target_rate = target_rate;
        self.tau_homeo = tau_homeo;
    }

    /// True when slow homeostatic rate regulation is enabled.
    #[inline]
    pub fn homeostasis_enabled(&self) -> bool {
        self.tau_homeo > 0.0
    }

    /// Effective somatic firing threshold (`theta` when homeostasis is disabled;
    /// `(theta + theta_homeo).max(MIN_EFFECTIVE_THETA)` when enabled, preserving `+INF`).
    #[inline]
    pub fn effective_threshold(&self) -> f32 {
        if self.tau_homeo <= 0.0 || self.theta.is_infinite() {
            self.theta
        } else {
            (self.theta + self.theta_homeo).max(MIN_EFFECTIVE_THETA)
        }
    }

    /// Instantaneous somatic coupling drive `Σ g_c · (v_dend[i] − v)`.
    #[inline]
    pub fn coupling_current(&self) -> f32 {
        let mut s = 0.0f32;
        for &vd in &self.v_dend {
            s += self.g_c * (vd - self.v);
        }
        s
    }

    /// Sum of tonic branch currents (dendritic drive targets).
    #[inline]
    pub fn input(&self) -> f32 {
        let mut s = 0.0f32;
        for &b in &self.branches {
            s += b;
        }
        s
    }

    /// Set the piecewise-constant tonic current into one dendritic compartment.
    pub fn set_branch_current(&mut self, branch: u8, current: f32) {
        let b = branch as usize;
        assert!(b < K, "branch index {branch} out of range (K={K})");
        assert!(current.is_finite(), "branch current must be finite");
        self.branches[b] = current;
    }

    /// Exact lazy integrate of dendrites, soma coupling, and adaptive threshold
    /// from `last` to `t`.
    ///
    /// No-op when `t == last`. Panics if `t < last` (time must be monotone).
    ///
    /// When `g_c = 0`, dendrites and soma decouple: each dendrite is an
    /// independent LIF toward its branch current, and the soma is pure leak.
    pub fn advance_to(&mut self, t: Tick) {
        assert!(
            t >= self.last,
            "Cell::advance_to requires t >= last (t={t}, last={})",
            self.last
        );
        let dt = t - self.last;
        if dt == 0 {
            return;
        }
        let dtf = dt as f32;

        // Dendrites: exact independent LIF toward tonic branch current.
        // When all four branches and dendritic voltages hold exact `+0.0` (with
        // finite positive `tau_d`), every compartment stays at `+0.0` and
        // `decay_d` is unused downstream as well (`sum_dev0 == 0.0`).
        let dend_all_pos_zero = (self.v_dend[0].to_bits()
            | self.v_dend[1].to_bits()
            | self.v_dend[2].to_bits()
            | self.v_dend[3].to_bits()
            | self.branches[0].to_bits()
            | self.branches[1].to_bits()
            | self.branches[2].to_bits()
            | self.branches[3].to_bits())
            == 0
            && self.tau_d.is_finite()
            && self.tau_d > 0.0;

        let (decay_d, sum_i, sum_dev0) = if dend_all_pos_zero {
            (0.0f32, 0.0f32, 0.0f32)
        } else {
            let decay_d = (-dtf / self.tau_d).exp();
            let mut sum_i = 0.0f32;
            let mut sum_dev0 = 0.0f32;
            for i in 0..K {
                let i_branch = self.branches[i];
                let vd0 = self.v_dend[i];
                sum_i += i_branch;
                sum_dev0 += vd0 - i_branch;
                self.v_dend[i] = i_branch + (vd0 - i_branch) * decay_d;
            }
            (decay_d, sum_i, sum_dev0)
        };

        // Soma: τ_m v' = −v + Σ g_c (v_d − v) = −(1 + K g_c) v + g_c Σ v_d(t)
        let g = self.g_c;
        if g == 0.0 {
            if !(self.v.to_bits() == 0 && self.tau_m.is_finite() && self.tau_m > 0.0) {
                let decay_s = (-dtf / self.tau_m).exp();
                self.v *= decay_s;
            }
        } else {
            let k_g = (K as f32) * g;
            let alpha = (1.0 + k_g) / self.tau_m;
            let scale = g / self.tau_m;
            if !(dend_all_pos_zero
                && self.v.to_bits() == 0
                && self.tau_m.is_finite()
                && self.tau_m > 0.0
                && g.is_finite()
                && g >= 0.0
                && alpha.is_finite()
                && scale.is_finite())
            {
                // v_d[i](s) = I[i] + (vd0[i]−I[i]) e^{−s/τ_d}
                // v' = −α v + scale · (Σ I + Σ(vd0−I) e^{−s/τ_d})
                let v0 = self.v;
                let e_a = (-alpha * dtf).exp();
                let particular_const = if alpha.abs() < 1e-12 {
                    scale * sum_i * dtf
                } else {
                    scale * sum_i * (1.0 - e_a) / alpha
                };
                let particular_exp = if sum_dev0.abs() < 1e-20 {
                    0.0
                } else {
                    let inv_td = 1.0 / self.tau_d;
                    let diff = alpha - inv_td;
                    let integral = if diff.abs() < 1e-7 {
                        // α ≈ 1/τ_d: ∫_0^dt e^{−α(dt−s)} e^{−s/τ_d} ds = dt · e^{−α dt}
                        dtf * e_a
                    } else {
                        // (e^{−dt/τ_d} − e^{−α dt}) / (α − 1/τ_d)
                        (decay_d - e_a) / diff
                    };
                    scale * sum_dev0 * integral
                };
                self.v = e_a * v0 + particular_const + particular_exp;
            }
        }

        // Adaptive threshold relaxes toward rest (`THETA_REST + 0.0 * decay_th == THETA_REST`
        // bit-identically for every `dt >= 1` because `dtf` is finite positive).
        if self.theta != THETA_REST {
            if self.theta.to_bits() == f32::INFINITY.to_bits() && dtf <= 2000.0 {
                // For 0 < dtf <= 2000.0, (-dtf / TAU_THETA).exp() >= exp(-100) > 0.0 is
                // strictly positive and finite, so THETA_REST + (+INF - THETA_REST) * decay_th
                // evaluates to +INF bit-identically without calling expf on muted silent cells.
            } else {
                let decay_th = (-dtf / TAU_THETA).exp();
                self.theta = THETA_REST + (self.theta - THETA_REST) * decay_th;
            }
        }

        // Slow homeostatic rate EMA and threshold offset (zero-cost skip when disabled).
        if self.tau_homeo > 0.0 {
            let decay_h = (-dtf / self.tau_homeo).exp();
            let r0 = self.rate_ema;
            self.rate_ema = r0 * decay_h;
            // Exact integral of (r0 * exp(-s/tau_homeo) - target_rate) / tau_homeo over [0, dt].
            let delta_homeo = r0 * (1.0 - decay_h) - self.target_rate * (dtf / self.tau_homeo);
            self.theta_homeo =
                (self.theta_homeo + delta_homeo).clamp(THETA_HOMEO_MIN, THETA_HOMEO_MAX);
        }

        self.last = t;
    }

    /// Apply an instantaneous voltage impulse into dendritic compartment `branch`.
    ///
    /// Updates `v_dend[branch]` (not soma voltage as a routing tag). A fraction
    /// `g_c` of the impulse is coupled onto the soma instantly so same-tick
    /// threshold checks remain meaningful under event delivery. Returns `true`
    /// when the soma crosses threshold.
    ///
    /// Caller must have already advanced the cell to the event tick.
    pub fn deposit(&mut self, branch: u8, amount: f32) -> bool {
        let b = branch as usize;
        assert!(b < K, "branch index {branch} out of range (K={K})");
        assert!(amount.is_finite(), "deposit amount must be finite");
        self.v_dend[b] += amount;
        // Instantaneous dendrite→soma coupling of the impulse.
        self.v += self.g_c * amount;
        self.try_fire()
    }

    /// Spike if soma `v >= effective_threshold`: reset soma membrane, raise threshold.
    /// Dendritic voltages are left unchanged. Returns whether a spike was emitted.
    #[inline]
    pub fn try_fire(&mut self) -> bool {
        if self.tau_homeo <= 0.0 {
            if self.v < self.theta {
                return false;
            }
            self.v = V_RESET;
            self.theta += DELTA_THETA;
            return true;
        }
        let eff_theta = self.effective_threshold();
        if self.v < eff_theta {
            return false;
        }
        self.v = V_RESET;
        self.theta += DELTA_THETA;
        self.rate_ema += 1.0 / self.tau_homeo;
        true
    }

    /// Complete reset of cell state to resting parameters at tick 0.
    ///
    /// Preserves structural configuration (`tau_m`, `tau_d`, `g_c`, `sign`,
    /// `target_rate`, `tau_homeo`).
    pub fn reset(&mut self) {
        self.v = V_RESET;
        self.v_dend = [0.0; K];
        self.theta = THETA_REST;
        self.branches = [0.0; K];
        self.last = 0;
        self.rate_ema = 0.0;
        self.theta_homeo = 0.0;
    }

    /// True iff every dynamic state field already holds the exact IEEE-754 bit
    /// pattern written by [`Self::reset`].
    #[inline]
    pub fn is_at_rest(&self) -> bool {
        self.v.to_bits() == V_RESET.to_bits()
            && (self.v_dend[0].to_bits()
                | self.v_dend[1].to_bits()
                | self.v_dend[2].to_bits()
                | self.v_dend[3].to_bits()
                | self.branches[0].to_bits()
                | self.branches[1].to_bits()
                | self.branches[2].to_bits()
                | self.branches[3].to_bits())
                == 0
            && self.theta.to_bits() == THETA_REST.to_bits()
            && self.last == 0
            && self.rate_ema.to_bits() == 0
            && self.theta_homeo.to_bits() == 0
    }

    /// Nonlinear sub-compartment dendritic coincidence score.
    #[inline]
    pub fn dendritic_coincidence_score(&self) -> f32 {
        let mut s = 0.0f32;
        for &vd in &self.v_dend {
            if vd > 0.0 {
                s += vd * vd;
            }
        }
        s
    }

    /// True when dendritic branch `branch` voltage crosses the plateau threshold.
    #[inline]
    pub fn branch_plateau(&self, branch: u8) -> bool {
        let b = branch as usize;
        if b < K {
            self.v_dend[b] >= PLATEAU_THRESHOLD
        } else {
            false
        }
    }
}

/// Analytic single-compartment LIF membrane under constant input `i`:
/// `v(t) = i + (v0 − i) · exp(−t / τ)`.
///
/// Holds for a dendritic compartment, and for the soma when `g_c = 0` (pure leak
/// is the `i = 0` case).
#[inline]
pub fn analytic_lif(v0: f32, i: f32, tau_m: f32, dt: f32) -> f32 {
    i + (v0 - i) * (-dt / tau_m).exp()
}

/// Batch Euler advance for cells that share a common `last` and the same `dt`.
///
/// One forward-Euler step of the multi-compartment system. The event-driven
/// single-cell path uses exact integration ([`Cell::advance_to`]).
///
/// # Panics
///
/// Panics if cells do not all share the same `last` tick.
pub fn batch_advance_euler(cells: &mut [Cell], dt: Tick) {
    if cells.is_empty() || dt == 0 {
        return;
    }
    let last0 = cells[0].last;
    assert!(
        cells.iter().all(|c| c.last == last0),
        "batch_advance_euler requires a shared last tick"
    );

    let dtf = dt as f32;
    let decay_th = (-dtf / TAU_THETA).exp();
    for c in cells.iter_mut() {
        let mut vd_new = [0.0f32; K];
        for (i, vd_slot) in vd_new.iter_mut().enumerate() {
            let vd = c.v_dend[i];
            let i_b = c.branches[i];
            *vd_slot = vd + (dtf / c.tau_d) * (-vd + i_b);
        }
        let mut couple = 0.0f32;
        for &vd in &c.v_dend {
            couple += c.g_c * (vd - c.v);
        }
        c.v += (dtf / c.tau_m) * (-c.v + couple);
        c.v_dend = vd_new;
        c.theta = THETA_REST + (c.theta - THETA_REST) * decay_th;
        c.last = last0 + dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATOL: f32 = 1e-5;

    #[test]
    fn dendrite_analytic_when_uncoupled() {
        // g_c = 0: compartment is an independent LIF; soma is pure leak.
        let tau = 10.0f32;
        let i = 0.5f32;
        let v0 = 0.0f32;

        for &t in &[1u64, 5, 10, 25, 50, 100, 250] {
            let mut cell = Cell::new(tau);
            cell.g_c = 0.0;
            cell.branches[0] = i;
            cell.advance_to(t);

            let expected_d = analytic_lif(v0, i, cell.tau_d, t as f32);
            let err_d = (cell.v_dend[0] - expected_d).abs();
            assert!(
                err_d <= ATOL,
                "t={t}: v_dend={vd} expected={expected_d} err={err_d}",
                vd = cell.v_dend[0]
            );
            assert!(
                cell.v.abs() <= ATOL,
                "t={t}: uncoupled soma must stay at 0, got {}",
                cell.v
            );
        }
    }

    #[test]
    fn soma_pure_leak_when_g_c_zero() {
        let tau = 8.0f32;
        let v0 = 0.75f32;
        let mut cell = Cell::new(tau);
        cell.g_c = 0.0;
        cell.v = v0;
        cell.branches[1] = 0.25; // must not reach soma
        cell.advance_to(40);
        let expected = analytic_lif(v0, 0.0, tau, 40.0);
        assert!((cell.v - expected).abs() <= ATOL);
    }

    #[test]
    fn lazy_update_matches_single_jump() {
        let tau = 12.0f32;
        let i = 0.4f32;

        let mut a = Cell::new(tau);
        a.branches[0] = i;
        a.advance_to(30);
        a.advance_to(70);

        let mut b = Cell::new(tau);
        b.branches[0] = i;
        b.advance_to(70);

        assert!((a.v - b.v).abs() <= ATOL);
        assert!((a.v_dend[0] - b.v_dend[0]).abs() <= ATOL);
        assert!((a.theta - b.theta).abs() <= ATOL);
        assert_eq!(a.last, b.last);
    }

    #[test]
    fn compartment_coupling_drives_soma() {
        // Clamp one dendrite high with tonic current; soma must rise via g_c.
        let mut cell = Cell::new(DEFAULT_TAU_M);
        cell.g_c = 0.5;
        cell.set_branch_current(0, 1.0);
        cell.advance_to(200);

        // Dendrite → ~1.0; soma asymptote: 0 = −v + g_c (1 − v) + (K−1)·g_c(0−v)
        // ⇒ 0 = −v + g_c − K g_c v  ⇒ v = g_c / (1 + K g_c)
        let expected = cell.g_c / (1.0 + (K as f32) * cell.g_c);
        assert!(
            (cell.v_dend[0] - 1.0).abs() < 1e-3,
            "dendrite should track tonic current, got {}",
            cell.v_dend[0]
        );
        assert!(
            (cell.v - expected).abs() < 1e-3,
            "soma asymptote: got {} expected {expected}",
            cell.v
        );
        assert!(cell.v > 0.1, "coupling must raise soma above rest");
    }

    #[test]
    fn deposit_updates_compartment_not_soma_when_uncoupled() {
        let mut cell = Cell::new(DEFAULT_TAU_M);
        cell.g_c = 0.0;
        assert!(!cell.deposit(2, 0.4));
        assert!((cell.v_dend[2] - 0.4).abs() < 1e-6);
        assert!(cell.v.abs() < 1e-6, "g_c=0 deposit must not move soma");
        assert_eq!(cell.branches, [0.0; K]);
    }

    #[test]
    fn adaptive_threshold_rises_on_spike_and_relaxes() {
        let mut cell = Cell::new(DEFAULT_TAU_M);
        let theta0 = cell.theta;
        assert!(
            cell.deposit(0, 2.0),
            "large deposit must spike (g_c={}, v would be {})",
            cell.g_c,
            2.0 * cell.g_c
        );
        assert!(cell.theta > theta0, "threshold must rise on spike");
        let theta_spike = cell.theta;
        // Soma reset; dendrite keeps the deposit.
        assert!((cell.v - V_RESET).abs() < 1e-6);
        assert!((cell.v_dend[0] - 2.0).abs() < 1e-6);

        cell.advance_to(1_000);
        assert!(cell.theta < theta_spike, "threshold must relax after spike");
        assert!(
            (cell.theta - THETA_REST).abs() < 1e-3,
            "threshold should approach rest, got {}",
            cell.theta
        );
    }

    #[test]
    fn no_spike_when_below_threshold() {
        let mut cell = Cell::new(DEFAULT_TAU_M);
        assert!(!cell.deposit(0, 0.5));
        assert!((cell.v - 0.5 * cell.g_c).abs() < 1e-6);
        assert!((cell.v_dend[0] - 0.5).abs() < 1e-6);
        assert!((cell.theta - THETA_REST).abs() < 1e-6);
    }

    #[test]
    fn impulse_does_not_create_permanent_branch_drive() {
        let mut cell = Cell::new(10.0);
        assert!(!cell.deposit(2, 0.25));
        assert_eq!(cell.branches, [0.0; K]);
        cell.advance_to(100);
        assert!(
            cell.v.abs() < 1e-3,
            "soma impulse coupling must decay, got {}",
            cell.v
        );
        assert!(
            cell.v_dend[2].abs() < 1e-3,
            "dendritic impulse must decay, got {}",
            cell.v_dend[2]
        );
    }

    #[test]
    fn batch_euler_advances_shared_last() {
        let mut cells: Vec<Cell> = (0..16)
            .map(|i| {
                let mut c = Cell::new(DEFAULT_TAU_M);
                c.g_c = 0.0; // decouple: dendrite Euler only
                c.branches[0] = 0.1 * (i as f32);
                c
            })
            .collect();
        batch_advance_euler(&mut cells, 1);
        for c in &cells {
            assert_eq!(c.last, 1);
        }
        // Euler one step on dendrite: vd ← vd + (I − vd)·(dt/τ) with vd0=0 ⇒ vd = I/τ
        assert!(cells[0].v_dend[0].abs() < 1e-6);
        assert!((cells[5].v_dend[0] - (0.5 / DEFAULT_TAU_D)).abs() < 1e-5);
        assert!(cells[5].v.abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "shared last tick")]
    fn batch_euler_rejects_mixed_last() {
        let mut cells = vec![Cell::new(DEFAULT_TAU_M), Cell::new(DEFAULT_TAU_M)];
        cells[1].last = 3;
        batch_advance_euler(&mut cells, 1);
    }

    #[test]
    fn test_branch_plateau() {
        let mut c = Cell::new(DEFAULT_TAU_M);
        c.v_dend[0] = 0.79;
        c.v_dend[1] = 0.81;
        assert!(!c.branch_plateau(0));
        assert!(c.branch_plateau(1));
        assert!(!c.branch_plateau(99)); // out of bounds check
    }

    fn advance_to_unshortcircuited_reference(cell: &mut Cell, t: Tick) {
        let dt = t - cell.last;
        if dt == 0 {
            return;
        }
        let dtf = dt as f32;
        let decay_d = (-dtf / cell.tau_d).exp();
        let mut sum_i = 0.0f32;
        let mut sum_dev0 = 0.0f32;
        for i in 0..K {
            let i_branch = cell.branches[i];
            let vd0 = cell.v_dend[i];
            sum_i += i_branch;
            sum_dev0 += vd0 - i_branch;
            cell.v_dend[i] = i_branch + (vd0 - i_branch) * decay_d;
        }
        let g = cell.g_c;
        if g == 0.0 {
            let decay_s = (-dtf / cell.tau_m).exp();
            cell.v *= decay_s;
        } else {
            let k_g = (K as f32) * g;
            let alpha = (1.0 + k_g) / cell.tau_m;
            let scale = g / cell.tau_m;
            let v0 = cell.v;
            let e_a = (-alpha * dtf).exp();
            let particular_const = if alpha.abs() < 1e-12 {
                scale * sum_i * dtf
            } else {
                scale * sum_i * (1.0 - e_a) / alpha
            };
            let particular_exp = if sum_dev0.abs() < 1e-20 {
                0.0
            } else {
                let inv_td = 1.0 / cell.tau_d;
                let diff = alpha - inv_td;
                let integral = if diff.abs() < 1e-7 {
                    dtf * e_a
                } else {
                    (decay_d - e_a) / diff
                };
                scale * sum_dev0 * integral
            };
            cell.v = e_a * v0 + particular_const + particular_exp;
        }
        let decay_th = (-dtf / TAU_THETA).exp();
        cell.theta = THETA_REST + (cell.theta - THETA_REST) * decay_th;
        cell.last = t;
    }

    #[test]
    fn advance_to_fast_paths_are_ieee754_bit_identical() {
        let mut templates = Vec::new();
        // 1. Full resting cell.
        templates.push(Cell::new(DEFAULT_TAU_M));
        // 2. Negative-zero edge cases on v, v_dend, and branches.
        let mut neg_zero = Cell::new(DEFAULT_TAU_M);
        neg_zero.v = -0.0;
        neg_zero.v_dend[2] = -0.0;
        neg_zero.branches[1] = -0.0;
        templates.push(neg_zero);
        // 3. Sub-threshold active cell with theta == THETA_REST.
        let mut sub_th = Cell::new(DEFAULT_TAU_M);
        sub_th.v = 0.42;
        sub_th.v_dend = [0.2, 0.0, 0.5, 0.1];
        templates.push(sub_th);
        // 4. Post-spike refractory cell (v == 0, theta > THETA_REST, active dendrites).
        let mut post_spk = Cell::new(DEFAULT_TAU_M);
        post_spk.theta = THETA_REST + DELTA_THETA;
        post_spk.v_dend[0] = 0.65;
        templates.push(post_spk);
        // 5. Uncoupled resting & active cells (g_c == 0.0).
        let mut uncoupled = Cell::new(DEFAULT_TAU_M);
        uncoupled.g_c = 0.0;
        templates.push(uncoupled);

        let dts = [1u64, 2, 17, 500, 100_000];
        let mut checked = 0usize;
        for base in &templates {
            for &dt in &dts {
                let mut got = base.clone();
                let mut exp = base.clone();
                got.advance_to(dt);
                advance_to_unshortcircuited_reference(&mut exp, dt);
                assert_eq!(got.v.to_bits(), exp.v.to_bits(), "v mismatch at dt={dt}");
                assert_eq!(
                    got.theta.to_bits(),
                    exp.theta.to_bits(),
                    "theta mismatch at dt={dt}"
                );
                for b in 0..K {
                    assert_eq!(
                        got.v_dend[b].to_bits(),
                        exp.v_dend[b].to_bits(),
                        "v_dend[{b}] mismatch at dt={dt}"
                    );
                }
                assert_eq!(got.last, exp.last);
                checked += 1;
            }
        }
        assert_eq!(checked, templates.len() * dts.len());
    }

    #[test]
    fn cell_sign_clamps_dales_law_and_normalizes_neg_zero() {
        assert_eq!(CellSign::Excitatory.clamp_weight(0.5), 0.5);
        assert_eq!(
            CellSign::Excitatory.clamp_weight(-0.3).to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            CellSign::Excitatory.clamp_weight(-0.0).to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(CellSign::Inhibitory.clamp_weight(-0.5), -0.5);
        assert_eq!(
            CellSign::Inhibitory.clamp_weight(0.3).to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            CellSign::Inhibitory.clamp_weight(-0.0).to_bits(),
            0.0f32.to_bits()
        );
    }

    #[test]
    fn slow_homeostasis_rescues_silent_cells_and_curbs_saturation() {
        // Silent sub-threshold cell: theta_homeo drops so effective threshold lowers.
        let mut silent = Cell::default_params().with_homeostasis(0.05, 200.0);
        silent.advance_to(200);
        assert!(
            silent.theta_homeo < 0.0,
            "silent cell should lower theta_homeo, got {}",
            silent.theta_homeo
        );
        assert!(silent.effective_threshold() < THETA_REST);
        // Sub-threshold impulse (0.97 < 1.0) now fires once homeostasis lowers threshold.
        silent.advance_to(2000);
        assert!(
            silent.deposit(0, 0.97),
            "homeostasis must rescue sub-threshold 0.97 impulse"
        );

        // Over-driven cell: repeated spiking raises rate_ema > target_rate and increases theta_homeo.
        let mut hyper = Cell::default_params().with_homeostasis(0.05, 200.0);
        for t in 1..=400u64 {
            hyper.advance_to(t);
            let _ = hyper.deposit(0, 3.0);
        }
        assert!(
            hyper.rate_ema > hyper.target_rate,
            "hyperactive cell rate_ema {} should exceed target {}",
            hyper.rate_ema,
            hyper.target_rate
        );
        assert!(
            hyper.theta_homeo > 0.0,
            "hyperactive cell should raise theta_homeo, got {}",
            hyper.theta_homeo
        );
        assert!(hyper.effective_threshold() > THETA_REST);
    }
}
