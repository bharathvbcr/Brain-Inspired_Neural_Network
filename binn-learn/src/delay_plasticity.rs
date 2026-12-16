//! Continuous latent per-synapse delay plasticity with STDP shifts.
//!
//! Maintains `O(edges)` continuous latent delays (`latent_delay: Vec<f32>`),
//! signed delay-shift eligibility traces (`delay_elig: Vec<f32>`), and lazy
//! decay timestamps (`last_delay_update: Vec<Tick>`) aligned with CSR `nnz`
//! order without increasing `binn_engine::Synapse` beyond 32 bytes.
//!
//! # Local rule (GC1)
//!
//! When a presynaptic spike at `t_pre` with axonal delay `d = syn.delay` pairs
//! with a postsynaptic spike at `t_post`, the arrival timing mismatch is:
//!
//! ```text
//! dt_arrival = t_post - (t_pre + d)
//! ```
//!
//! - `dt_arrival > 0`: presynaptic spike arrived too early -> positive shift
//!   (`stdp(dt_arrival) > 0`), pushing `latent_delay` upward toward `t_post - t_pre`.
//! - `dt_arrival < 0`: presynaptic spike arrived too late -> negative shift
//!   (`stdp(dt_arrival) < 0`), pushing `latent_delay` downward.
//! - `dt_arrival == 0`: exact arrival alignment -> zero shift (fixed point).
//!
//! On plasticity application:
//!
//! ```text
//! latent_delay[i] = clamp(latent_delay[i] + eta_d * delay_elig[i] * gate, 1.0, max_delay)
//! syn.delay       = quantize_delay(latent_delay[i], max_delay) // deterministic round_ties_even >= 1
//! ```

#![deny(unsafe_code)]

use binn_core::{Rng, Tick};
use binn_engine::{Engine, Synapses};

use crate::credit::CreditSignal;
use crate::eligibility;

/// Deterministic quantization of a continuous latent delay into `[1, max_delay]`.
///
/// Uses IEEE-754 `round_ties_even` (GC3) and guarantees the termination
/// invariant `delay >= 1` required by [`Synapses::set_delay`].
#[inline]
pub fn quantize_delay(latent: f32, max_delay: Tick) -> Tick {
    debug_assert!(max_delay >= 1, "max_delay must be >= 1");
    let clamped = if latent.is_finite() {
        latent.clamp(1.0, max_delay as f32)
    } else {
        1.0
    };
    let rounded = clamped.round_ties_even() as Tick;
    rounded.clamp(1, max_delay)
}

/// Summary statistics over synaptic delays for experiment logging (GC7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayStats {
    /// Total number of synapses measured.
    pub count: usize,
    /// Minimum installed integer delay (`0` when `count == 0`).
    pub min_delay: Tick,
    /// Maximum installed integer delay (`0` when `count == 0`).
    pub max_delay: Tick,
    /// Mean installed integer delay (`0.0` when `count == 0`).
    pub mean_delay: f32,
    /// Population standard deviation of installed integer delays.
    pub std_delay: f32,
    /// Mean continuous latent delay (falls back to `mean_delay` if unattached).
    pub mean_latent_delay: f32,
    /// Uniform delay fast-path status from [`Synapses::uniform_delay`].
    pub uniform_delay: Option<Tick>,
}

impl DelayStats {
    /// Compute delay-distribution statistics over `synapses` and optional
    /// aligned `latent_delays`.
    pub fn from_synapses(synapses: &Synapses, latent_delays: Option<&[f32]>) -> Self {
        let items = synapses.as_slice();
        let count = items.len();
        if count == 0 {
            return Self {
                count: 0,
                min_delay: 0,
                max_delay: 0,
                mean_delay: 0.0,
                std_delay: 0.0,
                mean_latent_delay: 0.0,
                uniform_delay: synapses.uniform_delay(),
            };
        }
        let mut min_delay = Tick::MAX;
        let mut max_delay: Tick = 0;
        let mut sum: f64 = 0.0;
        for syn in items {
            let d = syn.delay;
            if d < min_delay {
                min_delay = d;
            }
            if d > max_delay {
                max_delay = d;
            }
            sum += d as f64;
        }
        let mean = sum / (count as f64);
        let mut var_sum: f64 = 0.0;
        for syn in items {
            let diff = (syn.delay as f64) - mean;
            var_sum += diff * diff;
        }
        let std_delay = (var_sum / (count as f64)).sqrt() as f32;
        let mean_latent_delay = match latent_delays {
            Some(lat) if lat.len() == count => {
                let lat_sum: f64 = lat.iter().map(|&x| f64::from(x)).sum();
                (lat_sum / (count as f64)) as f32
            }
            _ => mean as f32,
        };
        Self {
            count,
            min_delay,
            max_delay,
            mean_delay: mean as f32,
            std_delay,
            mean_latent_delay,
            uniform_delay: synapses.uniform_delay(),
        }
    }
}

/// Per-synapse continuous latent delay state aligned with CSR `nnz` order.
#[derive(Clone, Debug)]
pub struct DelayPlasticity {
    /// Delay learning rate `η_d`. Setting `eta_d == 0.0` disables delay updates
    /// and preserves uniform-delay fast-path parity.
    pub eta_d: f32,
    /// Delay eligibility decay time constant `τ_d` (ticks).
    pub tau_d: f32,
    /// Upper bound on quantized and latent synaptic delays (`>= 1`).
    pub max_delay: Tick,
    /// Continuous latent delay per synapse (aligned with CSR `nnz`).
    latent_delay: Vec<f32>,
    /// Signed delay-shift eligibility trace per synapse (aligned with CSR `nnz`).
    delay_elig: Vec<f32>,
    /// Last tick at which `delay_elig[edge]` was decayed/updated.
    last_delay_update: Vec<Tick>,
}

impl DelayPlasticity {
    /// Construct a new delay-plasticity state that lazily aligns to `Engine::syn`.
    ///
    /// # Panics
    ///
    /// Panics if `eta_d` is negative or non-finite, `tau_d` is not strictly
    /// positive and finite, or `max_delay < 1`.
    pub fn new(eta_d: f32, tau_d: f32, max_delay: Tick) -> Self {
        assert!(
            eta_d.is_finite() && eta_d >= 0.0,
            "eta_d must be finite and >= 0.0 (got {eta_d})"
        );
        assert!(
            tau_d.is_finite() && tau_d > 0.0,
            "tau_d must be finite and positive (got {tau_d})"
        );
        assert!(max_delay >= 1, "max_delay must be >= 1 (got {max_delay})");
        Self {
            eta_d,
            tau_d,
            max_delay,
            latent_delay: Vec::new(),
            delay_elig: Vec::new(),
            last_delay_update: Vec::new(),
        }
    }

    /// Construct and immediately initialize `latent_delay` from an existing
    /// [`Synapses`] table.
    pub fn from_synapses(synapses: &Synapses, eta_d: f32, tau_d: f32, max_delay: Tick) -> Self {
        let mut dp = Self::new(eta_d, tau_d, max_delay);
        dp.sync_len(synapses);
        dp
    }

    /// Sample deterministic ChaCha12 initial integer delays uniformly in
    /// `[1, max_delay]` (GC3).
    ///
    /// # Panics
    ///
    /// Panics if `max_delay < 1`.
    pub fn sample_initial_delays(nnz: usize, max_delay: Tick, rng: &mut Rng) -> Vec<Tick> {
        assert!(max_delay >= 1, "max_delay must be >= 1 (got {max_delay})");
        let span = usize::try_from(max_delay).expect("max_delay fits in usize");
        (0..nnz)
            .map(|_| (rng.gen_index(span) as Tick) + 1)
            .collect()
    }

    /// Align internal `O(edges)` buffers to `synapses.len()` if uninitialized
    /// or after a topology rebuild.
    pub fn sync_len(&mut self, synapses: &Synapses) {
        let nnz = synapses.len();
        if self.latent_delay.len() == nnz
            && self.delay_elig.len() == nnz
            && self.last_delay_update.len() == nnz
        {
            return;
        }
        let max_f = self.max_delay as f32;
        self.latent_delay = synapses
            .as_slice()
            .iter()
            .map(|s| (s.delay as f32).clamp(1.0, max_f))
            .collect();
        self.delay_elig = vec![0.0; nnz];
        self.last_delay_update = vec![0; nnz];
    }

    /// Resident heap and struct bytes owned by this module (`O(edges)`).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.latent_delay.capacity() * std::mem::size_of::<f32>()
            + self.delay_elig.capacity() * std::mem::size_of::<f32>()
            + self.last_delay_update.capacity() * std::mem::size_of::<Tick>()
    }

    /// Borrow continuous latent delays (aligned with CSR `nnz`).
    #[inline]
    pub fn latent_delays(&self) -> &[f32] {
        &self.latent_delay
    }

    /// Borrow delay-shift eligibility traces (aligned with CSR `nnz`).
    #[inline]
    pub fn delay_eligibilities(&self) -> &[f32] {
        &self.delay_elig
    }

    /// Borrow per-edge lazy-decay timestamps (aligned with CSR `nnz`).
    #[inline]
    pub fn last_delay_updates(&self) -> &[Tick] {
        &self.last_delay_update
    }

    /// Clear all delay-shift eligibility traces to `0.0` (preserves `latent_delay`).
    pub fn zero_eligibilities(&mut self) {
        self.delay_elig.fill(0.0);
    }

    /// Reset lazy-decay timestamps to tick `0` (pair with `Engine::reset_state`).
    pub fn reset_timestamps(&mut self) {
        self.last_delay_update.fill(0);
    }

    /// Lazy-decay `delay_elig[edge]` from `last_delay_update[edge]` to `t`.
    #[inline]
    pub fn decay_edge_to(&mut self, edge: usize, t: Tick) {
        let last = self.last_delay_update[edge];
        let dt = if t >= last { (t - last) as f32 } else { 0.0 };
        self.delay_elig[edge] = eligibility::decay(self.delay_elig[edge], dt, self.tau_d);
        self.last_delay_update[edge] = t;
    }

    /// Deposit signed arrival-aligned delay-shift eligibility for a pre/post pair.
    ///
    /// Uses `dt_arrival = t_post - (t_pre + syn_delay)` so that arrivals before
    /// `t_post` deposit positive shift eligibility (lengthening the delay) and
    /// arrivals after `t_post` deposit negative shift eligibility (shortening
    /// the delay), with exact arrival alignment (`t_pre + syn_delay == t_post`)
    /// at zero shift.
    #[inline]
    pub fn deposit_arrival_stdp(
        &mut self,
        edge: usize,
        t_pre: Tick,
        t_post: Tick,
        syn_delay: Tick,
        now: Tick,
        scale: f32,
    ) {
        self.decay_edge_to(edge, now);
        let dt_arrival = t_post as f32 - t_pre.saturating_add(syn_delay) as f32;
        self.delay_elig[edge] += scale * eligibility::stdp(dt_arrival);
    }

    /// Apply modulated delay plasticity updates to `latent_delay` and write
    /// changed quantized integer delays through [`Synapses::set_delay`].
    ///
    /// Returns the number of synapses whose integer [`binn_engine::Synapse::delay`]
    /// changed. When `self.eta_d == 0.0`, returns `0` immediately without
    /// mutating `engine.syn`, preserving `uniform_delay() == Some(1)`.
    pub fn apply<S: CreditSignal>(
        &mut self,
        engine: &mut Engine,
        signal: &S,
        use_modulator: bool,
        now: Tick,
    ) -> usize {
        if self.eta_d == 0.0 {
            return 0;
        }
        self.sync_len(&engine.syn);
        let nnz = engine.syn.len();
        assert_eq!(
            engine.conn.col.len(),
            nnz,
            "CSR columns must align with synapses"
        );
        let max_f = self.max_delay as f32;
        let mut changed = 0usize;
        for i in 0..nnz {
            self.decay_edge_to(i, now);
            let e = self.delay_elig[i];
            if e.to_bits() == 0 {
                continue;
            }
            let gate = if use_modulator {
                signal.for_post(engine.conn.col[i])
            } else {
                0.0
            };
            let delta = self.eta_d * e * gate;
            if delta == 0.0 || !delta.is_finite() {
                continue;
            }
            let next_latent = (self.latent_delay[i] + delta).clamp(1.0, max_f);
            self.latent_delay[i] = next_latent;
            let next_delay = quantize_delay(next_latent, self.max_delay);
            if next_delay != engine.syn.as_slice()[i].delay {
                engine.syn.set_delay(i, next_delay);
                changed += 1;
            }
        }
        changed
    }

    /// Summary delay-distribution statistics for GC7 experiment logging.
    pub fn stats(&self, synapses: &Synapses) -> DelayStats {
        let lat = if self.latent_delay.len() == synapses.len() {
            Some(self.latent_delay.as_slice())
        } else {
            None
        };
        DelayStats::from_synapses(synapses, lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_delay_clamps_and_breaks_ties_to_even() {
        assert_eq!(quantize_delay(0.0, 16), 1);
        assert_eq!(quantize_delay(-5.0, 16), 1);
        assert_eq!(quantize_delay(f32::NAN, 16), 1);
        assert_eq!(quantize_delay(f32::INFINITY, 16), 1);
        assert_eq!(quantize_delay(20.0, 16), 16);
        assert_eq!(quantize_delay(1.5, 16), 2);
        assert_eq!(quantize_delay(2.5, 16), 2);
        assert_eq!(quantize_delay(3.5, 16), 4);
        assert_eq!(quantize_delay(4.5, 16), 4);
    }

    #[test]
    fn sample_initial_delays_is_deterministic_and_in_bounds() {
        let mut r1 = Rng::new(0xDE1A_5EED);
        let mut r2 = Rng::new(0xDE1A_5EED);
        let d1 = DelayPlasticity::sample_initial_delays(128, 12, &mut r1);
        let d2 = DelayPlasticity::sample_initial_delays(128, 12, &mut r2);
        assert_eq!(d1, d2);
        assert!(d1.iter().all(|&d| (1..=12).contains(&d)));
    }

    #[test]
    fn delay_stats_reports_distribution_accurately() {
        let mut syns = Synapses::new();
        syns.rebuild_from_weights_and_delays(&[0.5, 0.5, 0.5, 0.5], &[1, 3, 5, 7]);
        let dp = DelayPlasticity::from_synapses(&syns, 0.1, 20.0, 10);
        let stats = dp.stats(&syns);
        assert_eq!(stats.count, 4);
        assert_eq!(stats.min_delay, 1);
        assert_eq!(stats.max_delay, 7);
        assert!((stats.mean_delay - 4.0).abs() < 1e-6);
        assert!((stats.mean_latent_delay - 4.0).abs() < 1e-6);
        assert!((stats.std_delay - 5.0_f32.sqrt()).abs() < 1e-5);
        assert_eq!(stats.uniform_delay, None);
    }
}
