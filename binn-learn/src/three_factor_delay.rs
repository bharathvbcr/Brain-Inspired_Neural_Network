//! Forward-only three-factor discrete delay plasticity on [`binn_engine::Synapse::delay`].
//!
//! Tracks per-edge continuous latent delay accumulators and local delay-STDP
//! eligibility traces in learner-owned sidecar vectors (`O(cells + synapses)`,
//! `O(1)` in sequence length) without expanding [`binn_engine::Synapse`] beyond
//! its 32-byte layout.
//!
//! For a presynaptic spike at `t_pre` traversing a synapse with current discrete
//! delay `d = syn.delay` (`d >= 1`), the synaptic event arrives at
//! `t_arrival = t_pre + d`. Relative to a postsynaptic spike at `t_post`:
//!
//! ```text
//! dt_arrival = t_post - (t_pre + d)
//! e_d       <- e_d * exp(-dt / tau_e_d) + delay_stdp(dt_arrival, tau_d)
//! d_latent  <- clamp(d_latent + eta_d * e_d * M_post, 1.0, max_delay)
//! syn.delay <- clamp(round(d_latent), 1, max_delay)
//! ```
//!
//! When `t_arrival < t_post` (`dt_arrival > 0`), the presynaptic spike arrived
//! too early; under positive credit (`M_post > 0`) the latent delay increases
//! toward coincidence. When `t_arrival > t_post` (`dt_arrival < 0`), it arrived
//! too late and the latent delay decreases toward coincidence.

use binn_core::{Csc, Csr, Tick};
use binn_engine::{CellId, Engine, Synapses};

use crate::eligibility;
use crate::modulators::Modulators;
use crate::three_factor::{CandidateSpike, Learner, ThreeFactor};
use crate::CreditSignal;

/// Odd-symmetric arrival-time delay-STDP kernel normalized to `[-1, 1]`.
///
/// `dt_arrival = t_post - (t_pre + delay)`:
/// - `dt_arrival > 0` (arrived before post): positive push (increase delay).
/// - `dt_arrival < 0` (arrived after post): negative push (decrease delay).
/// - `dt_arrival == 0` (exact coincidence): `0.0`.
///
/// Peaks at `|dt_arrival| == tau_d` with magnitude `1.0`.
#[inline]
pub fn delay_stdp(dt_arrival: f32, tau_d: f32) -> f32 {
    debug_assert!(tau_d > 0.0, "tau_d must be positive");
    if dt_arrival == 0.0 || !dt_arrival.is_finite() {
        return 0.0;
    }
    let x = dt_arrival / tau_d;
    std::f32::consts::E * x * (-x.abs()).exp()
}

/// Forward-only three-factor weight and discrete synaptic delay learner.
///
/// Composes [`ThreeFactor`] for weight plasticity with learner-owned sidecar
/// vectors for continuous latent delays and arrival-time delay eligibility
/// traces. When delay plasticity is disabled (`without_delay_plasticity()` or
/// `eta_d == 0.0`), weight updates are bit-identical to [`ThreeFactor`].
#[derive(Clone, Debug)]
pub struct ThreeFactorDelay {
    /// Underlying weight learner (untouched when delay plasticity is disabled).
    pub weights: ThreeFactor,
    /// Delay learning rate `η_d`.
    pub eta_d: f32,
    /// Delay-STDP arrival-time kernel constant `τ_d` (ticks).
    pub tau_d: f32,
    /// Delay eligibility decay time constant `τ_{e,d}` (ticks).
    pub tau_e_d: f32,
    /// Upper bound on quantized integer delays (`>= 1`).
    pub max_delay: Tick,
    use_delay_plasticity: bool,
    use_modulator: bool,
    last_update: Tick,
    spike_cursor: usize,
    last_spike: Vec<Option<Tick>>,
    latent_delay: Vec<f32>,
    delay_elig: Vec<f32>,
    last_delay_elig_update: Vec<Tick>,
}

impl ThreeFactorDelay {
    /// Construct a joint weight + delay three-factor learner.
    ///
    /// # Panics
    ///
    /// Panics if `tau_e <= 0.0`, `tau_d <= 0.0`, `max_delay == 0`, or `eta_d`
    /// is not finite.
    pub fn new(
        eta_w: f32,
        lambda: f32,
        tau_e: f32,
        eta_d: f32,
        tau_d: f32,
        max_delay: Tick,
    ) -> Self {
        assert!(tau_d > 0.0 && tau_d.is_finite(), "tau_d must be positive");
        assert!(eta_d.is_finite(), "eta_d must be finite");
        assert!(max_delay >= 1, "max_delay must be >= 1 (got {max_delay})");
        Self {
            weights: ThreeFactor::new(eta_w, lambda, tau_e),
            eta_d,
            tau_d,
            tau_e_d: tau_e,
            max_delay,
            use_delay_plasticity: true,
            use_modulator: true,
            last_update: 0,
            spike_cursor: 0,
            last_spike: Vec::new(),
            latent_delay: Vec::new(),
            delay_elig: Vec::new(),
            last_delay_elig_update: Vec::new(),
        }
    }

    /// Override the delay eligibility trace decay constant `τ_{e,d}`.
    #[inline]
    pub fn with_delay_elig_tau(mut self, tau_e_d: f32) -> Self {
        assert!(
            tau_e_d > 0.0 && tau_e_d.is_finite(),
            "tau_e_d must be positive"
        );
        self.tau_e_d = tau_e_d;
        self
    }

    /// Disable delay plasticity so only [`ThreeFactor`] weight updates run.
    #[inline]
    pub fn without_delay_plasticity(mut self) -> Self {
        self.use_delay_plasticity = false;
        self
    }

    /// Ablation: ignore modulators (`M ≡ 0`) on both weights and delays.
    #[inline]
    pub fn without_modulator(mut self) -> Self {
        self.use_modulator = false;
        self.weights = self.weights.without_modulator();
        self
    }

    /// Delegate near-miss candidate spikes to the underlying weight learner.
    pub fn queue_candidate_spikes(
        &mut self,
        candidates: impl IntoIterator<Item = CandidateSpike>,
    ) -> usize {
        self.weights.queue_candidate_spikes(candidates)
    }

    /// Resident bytes attributable to this learner (`O(cells + synapses)`).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>() - std::mem::size_of::<ThreeFactor>()
            + self.weights.resident_bytes()
            + self.last_spike.capacity() * std::mem::size_of::<Option<Tick>>()
            + self.latent_delay.capacity() * std::mem::size_of::<f32>()
            + self.delay_elig.capacity() * std::mem::size_of::<f32>()
            + self.last_delay_elig_update.capacity() * std::mem::size_of::<Tick>()
    }

    /// Read-only view of continuous latent delay accumulators.
    #[inline]
    pub fn latent_delays(&self) -> &[f32] {
        &self.latent_delay
    }

    /// Read-only view of per-synapse delay eligibility traces.
    #[inline]
    pub fn delay_eligibilities(&self) -> &[f32] {
        &self.delay_elig
    }

    /// Clear nearest-neighbor spike pairing times at trial boundaries.
    pub fn reset_pairing_state(&mut self) {
        self.weights.reset_pairing_state();
        self.last_spike.fill(None);
    }

    /// Zero all delay eligibility traces without resetting latent delays.
    pub fn reset_delay_eligibilities(&mut self) {
        self.delay_elig.fill(0.0);
        self.last_delay_elig_update.fill(0);
    }

    /// Fully reset pairing state, spike cursors, and delay eligibilities for a
    /// fresh trial after `Engine::reset_state`.
    pub fn reset_full_trial_state(&mut self) {
        self.weights.reset_full_trial_state();
        self.last_spike.fill(None);
        self.delay_elig.fill(0.0);
        self.last_delay_elig_update.fill(0);
        self.spike_cursor = 0;
        self.last_update = 0;
    }

    #[inline]
    fn delay_enabled(&self) -> bool {
        self.use_delay_plasticity && self.eta_d != 0.0
    }

    fn ensure_state(&mut self, n_cells: usize, syn: &Synapses) {
        if self.last_spike.len() < n_cells {
            self.last_spike.resize(n_cells, None);
        }
        let nnz = syn.len();
        if self.latent_delay.len() != nnz {
            self.latent_delay.clear();
            self.latent_delay.reserve(nnz);
            let max_f = self.max_delay as f32;
            for s in syn.as_slice() {
                self.latent_delay.push((s.delay as f32).clamp(1.0, max_f));
            }
            self.delay_elig.clear();
            self.delay_elig.resize(nnz, 0.0);
            self.last_delay_elig_update.clear();
            self.last_delay_elig_update.resize(nnz, 0);
        }
    }

    fn absorb_delay_spikes(&mut self, engine: &Engine) {
        self.ensure_state(engine.num_cells(), &engine.syn);
        let spikes = engine.spikes().as_slice();
        if self.spike_cursor > spikes.len() {
            self.spike_cursor = 0;
        }
        let tail = &spikes[self.spike_cursor..];
        self.spike_cursor = spikes.len();
        if tail.is_empty() {
            return;
        }

        let conn = &engine.conn;
        let conn_rev = &engine.conn_rev;
        let syns = engine.syn.as_slice();
        let tau_d = self.tau_d;
        let tau_e_d = self.tau_e_d;

        if tail.windows(2).all(|w| w[0].t <= w[1].t) {
            for sp in tail {
                apply_spike_delay_stdp(
                    syns,
                    conn,
                    conn_rev,
                    &mut self.last_spike,
                    &mut self.delay_elig,
                    &mut self.last_delay_elig_update,
                    tau_d,
                    tau_e_d,
                    sp.cell,
                    sp.t,
                );
            }
        } else {
            let mut ordered: Vec<(CellId, Tick)> = tail.iter().map(|sp| (sp.cell, sp.t)).collect();
            ordered.sort_by_key(|&(_, t)| t);
            for (cell, t) in ordered {
                apply_spike_delay_stdp(
                    syns,
                    conn,
                    conn_rev,
                    &mut self.last_spike,
                    &mut self.delay_elig,
                    &mut self.last_delay_elig_update,
                    tau_d,
                    tau_e_d,
                    cell,
                    t,
                );
            }
        }
    }

    fn apply_delays<S: CreditSignal>(&mut self, engine: &mut Engine, signal: &S, now: Tick) {
        let nnz = engine.syn.len();
        debug_assert_eq!(self.latent_delay.len(), nnz);
        debug_assert_eq!(engine.conn.col.len(), nnz);
        let max_d = self.max_delay;
        let max_f = max_d as f32;

        for i in 0..nnz {
            let raw_e = self.delay_elig[i];
            if raw_e.to_bits() == 0 {
                continue;
            }
            let dt = now.saturating_sub(self.last_delay_elig_update[i]) as f32;
            let e_d = eligibility::decay(raw_e, dt, self.tau_e_d);
            self.last_delay_elig_update[i] = now;
            if e_d.abs() < 1e-12 {
                self.delay_elig[i] = 0.0;
                continue;
            }
            self.delay_elig[i] = e_d;

            let gate = if self.use_modulator {
                signal.for_post(engine.conn.col[i])
            } else {
                0.0
            };
            if gate == 0.0 {
                continue;
            }
            let dd = self.eta_d * e_d * gate;
            if !dd.is_finite() || dd == 0.0 {
                continue;
            }
            let next_latent = (self.latent_delay[i] + dd).clamp(1.0, max_f);
            self.latent_delay[i] = next_latent;
            let next_tick = (next_latent.round() as Tick).clamp(1, max_d);
            if next_tick != engine.syn.as_slice()[i].delay {
                engine.syn.set_delay(i, next_tick);
            }
        }
    }

    /// Absorb spikes, update weights and discrete delays, and return synapse
    /// applications (`~nnz`).
    pub fn update_counted(&mut self, engine: &mut Engine, m: Modulators) -> u64 {
        self.update_with_credit_counted(engine, &m)
    }

    /// Absorb spikes and apply an explicit postsynaptic [`CreditSignal`] to
    /// both synaptic weights and discrete synaptic delays.
    pub fn update_with_credit_counted<S: CreditSignal>(
        &mut self,
        engine: &mut Engine,
        signal: &S,
    ) -> u64 {
        let now = engine.time();
        let delay_on = self.delay_enabled();
        if delay_on {
            // Absorb spikes before any delay mutation so arrival times use the
            // delays that actually generated the observed spike log.
            self.absorb_delay_spikes(engine);
        }
        let n = self.weights.update_with_credit_counted(engine, signal);
        if delay_on {
            self.apply_delays(engine, signal, now);
        }
        self.last_update = now;
        n
    }

    /// Observe newly emitted spikes into both weight and delay eligibility
    /// traces without applying parameter updates.
    pub fn observe_spikes(&mut self, engine: &mut Engine) {
        if self.delay_enabled() {
            self.absorb_delay_spikes(engine);
        }
        self.weights.observe_spikes(engine);
        self.last_update = engine.time();
    }
}

impl Learner for ThreeFactorDelay {
    fn update(&mut self, engine: &mut Engine, m: Modulators) {
        let _ = self.update_counted(engine, m);
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn apply_spike_delay_stdp(
    syns: &[binn_engine::Synapse],
    conn: &Csr,
    conn_rev: &Csc,
    last_spike: &mut [Option<Tick>],
    delay_elig: &mut [f32],
    last_delay_elig_update: &mut [Tick],
    tau_d: f32,
    tau_e_d: f32,
    cell: CellId,
    t: Tick,
) {
    let c = cell as usize;
    assert!(c < last_spike.len());

    // Presynaptic spike on outgoing CSR edges (c -> post):
    // arrival time is `t + syn.delay`.
    if c < conn.nrows() {
        let start = conn.row_ptr[c] as usize;
        let end = conn.row_ptr[c + 1] as usize;
        for e in start..end {
            let post = conn.col[e] as usize;
            if let Some(t_post) = last_spike[post] {
                let dt_decay = t.saturating_sub(last_delay_elig_update[e]) as f32;
                let decayed = eligibility::decay(delay_elig[e], dt_decay, tau_e_d);
                let t_arrival = t.saturating_add(syns[e].delay);
                let dt_arrival = t_post as f32 - t_arrival as f32;
                delay_elig[e] = decayed + delay_stdp(dt_arrival, tau_d);
                last_delay_elig_update[e] = t;
            }
        }
    }

    // Postsynaptic spike on incoming CSC edges (pre -> c):
    // arrival time of `pre`'s last spike is `t_pre + syn.delay`.
    if c < conn_rev.ncols() {
        for (pre, edge) in conn_rev.incoming(c) {
            let e = edge as usize;
            if let Some(t_pre) = last_spike[pre as usize] {
                let dt_decay = t.saturating_sub(last_delay_elig_update[e]) as f32;
                let decayed = eligibility::decay(delay_elig[e], dt_decay, tau_e_d);
                let t_arrival = t_pre.saturating_add(syns[e].delay);
                let dt_arrival = t as f32 - t_arrival as f32;
                delay_elig[e] = decayed + delay_stdp(dt_arrival, tau_d);
                last_delay_elig_update[e] = t;
            }
        }
    }

    last_spike[c] = Some(t);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credit::PostSynapticCredit;
    use binn_core::Rng;

    fn two_motif_engine(init_delays: [Tick; 2]) -> Engine {
        // Cell 0 = early motif pre, Cell 1 = late motif pre, Cell 2 = post target.
        let mut eng = Engine::with_cells(3);
        let conn = Csr::from_adjacency(&[vec![2], vec![2], vec![]]);
        eng.set_connectivity_with_delays(conn, vec![0.4, 0.4], &init_delays);
        eng
    }

    #[test]
    fn delay_stdp_has_coincidence_sign_and_zero_fixed_point() {
        assert_eq!(delay_stdp(0.0, 12.0), 0.0);
        // Arrived early (t_pre + d < t_post => dt_arrival > 0) => positive push (grow delay).
        assert!(delay_stdp(6.0, 12.0) > 0.0);
        // Arrived late (t_pre + d > t_post => dt_arrival < 0) => negative push (shrink delay).
        assert!(delay_stdp(-6.0, 12.0) < 0.0);
        // Peak magnitude 1.0 at |dt_arrival| == tau_d.
        assert!((delay_stdp(12.0, 12.0) - 1.0).abs() < 1e-6);
        assert!((delay_stdp(-12.0, 12.0) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn shifts_synapse_delays_toward_coincidence_on_two_motif_timing_task() {
        // Early motif fires at t=5, late motif fires at t=15, target post fires at t=17.
        // Edge 0 starts at delay 2 (arrives at 7, 10 ticks early -> should increase toward 12).
        // Edge 1 starts at delay 10 (arrives at 25, 8 ticks late -> should decrease toward 2).
        let mut eng = two_motif_engine([2, 10]);
        let mut learner = ThreeFactorDelay::new(0.0, 0.0, 30.0, 1.5, 12.0, 20);

        for _trial in 0..30 {
            eng.reset_state();
            learner.reset_full_trial_state();
            eng.force_spike(0, 5);
            eng.force_spike(1, 15);
            eng.force_spike(2, 17);
            eng.step_until(30);
            learner.update(&mut eng, Modulators::reward(1.0));
        }

        let d0 = eng.syn.get(0).expect("edge 0").delay;
        let d1 = eng.syn.get(1).expect("edge 1").delay;
        assert!(
            (10..=14).contains(&d0),
            "early-motif edge delay should converge near 12 (got {d0})"
        );
        assert!(
            (1..=4).contains(&d1),
            "late-motif edge delay should converge near 2 (got {d1})"
        );
        assert!(eng.syn.is_edge_w_synced());
    }

    #[test]
    fn zero_modulation_leaves_delays_unchanged() {
        let mut eng = two_motif_engine([2, 10]);
        let mut learner = ThreeFactorDelay::new(0.1, 0.0, 30.0, 2.0, 12.0, 20);

        for _trial in 0..10 {
            eng.reset_state();
            learner.reset_full_trial_state();
            eng.force_spike(0, 5);
            eng.force_spike(1, 15);
            eng.force_spike(2, 17);
            eng.step_until(30);
            learner.update(&mut eng, Modulators::zero());
        }

        assert_eq!(eng.syn.get(0).expect("edge 0").delay, 2);
        assert_eq!(eng.syn.get(1).expect("edge 1").delay, 10);
        assert_eq!(learner.latent_delays()[0].to_bits(), 2.0f32.to_bits());
        assert_eq!(learner.latent_delays()[1].to_bits(), 10.0f32.to_bits());
    }

    #[test]
    fn disabled_delay_plasticity_is_bit_identical_to_three_factor() {
        let build = || {
            let mut eng = Engine::with_cells(4);
            let conn = Csr::from_adjacency(&[vec![2, 3], vec![2, 3], vec![], vec![]]);
            eng.set_connectivity(conn, vec![0.3, 0.2, 0.4, 0.1]);
            eng
        };

        let mut eng_tf = build();
        let mut eng_tfd = build();
        let mut tf = ThreeFactor::new(0.15, 0.01, 25.0);
        let mut tfd =
            ThreeFactorDelay::new(0.15, 0.01, 25.0, 0.8, 12.0, 16).without_delay_plasticity();

        let mut psc = PostSynapticCredit::zeros(4);
        psc.set(2, 0.75);
        psc.set(3, -0.5);

        for step in 0..8u64 {
            let t0 = step * 20 + 2;
            for eng in [&mut eng_tf, &mut eng_tfd] {
                eng.force_spike(0, t0);
                eng.force_spike(1, t0 + 3);
                eng.force_spike(2, t0 + 6);
                eng.force_spike(3, t0 + 8);
                eng.step_until(t0 + 15);
            }
            tf.update_with_credit_counted(&mut eng_tf, &psc);
            tfd.update_with_credit_counted(&mut eng_tfd, &psc);
        }

        let w_tf: Vec<u32> = eng_tf.edge_w.iter().map(|w| w.to_bits()).collect();
        let w_tfd: Vec<u32> = eng_tfd.edge_w.iter().map(|w| w.to_bits()).collect();
        assert_eq!(w_tf, w_tfd);
        assert_eq!(eng_tf.spikes(), eng_tfd.spikes());
        assert_eq!(eng_tfd.syn.uniform_delay(), Some(1));
    }

    #[test]
    fn gc3_same_seed_delay_plasticity_is_bit_identical() {
        let run_once = |seed: u64| {
            let mut rng = Rng::new(seed);
            let n = 16usize;
            let mut rows = Vec::with_capacity(n);
            for pre in 0..n {
                let mut r: Vec<u32> = (0..4)
                    .map(|_| rng.gen_index(n) as u32)
                    .filter(|&c| c as usize != pre)
                    .collect();
                r.sort_unstable();
                r.dedup();
                rows.push(r);
            }
            let conn = Csr::from_adjacency(&rows);
            let nnz = conn.nnz();
            let weights: Vec<f32> = (0..nnz).map(|_| 0.1 + 0.4 * rng.next_f32()).collect();
            let delays: Vec<Tick> = (0..nnz).map(|_| 1 + rng.gen_index(12) as Tick).collect();
            let mut eng = Engine::with_cells(n);
            eng.set_connectivity_with_delays(conn, weights, &delays);

            let mut learner = ThreeFactorDelay::new(0.08, 1e-3, 25.0, 1.2, 10.0, 16);
            for trial in 0..12u64 {
                let base = trial * 30 + 1;
                for _ in 0..5 {
                    let cell = rng.gen_index(n) as CellId;
                    let dt = rng.gen_index(15) as Tick;
                    eng.inject_weighted(cell, 0, base + dt, 1.4);
                }
                eng.step_until(base + 24);
                let reward = if trial % 2 == 0 { 1.0 } else { -0.5 };
                learner.update(&mut eng, Modulators::reward(reward));
            }
            let spike_pairs: Vec<(Tick, CellId)> = eng
                .spikes()
                .as_slice()
                .iter()
                .map(|s| (s.t, s.cell))
                .collect();
            let weight_bits: Vec<u32> = eng.edge_w.iter().map(|w| w.to_bits()).collect();
            let final_delays: Vec<Tick> = eng.syn.as_slice().iter().map(|s| s.delay).collect();
            (spike_pairs, weight_bits, final_delays)
        };

        let a = run_once(0xDE1A_7C33);
        let b = run_once(0xDE1A_7C33);
        assert_eq!(a, b);
    }

    #[test]
    fn memory_is_flat_in_sequence_length() {
        let run_len = |steps: u64| -> usize {
            let mut eng = Engine::with_cells(8);
            let conn = Csr::from_adjacency(&[
                vec![4, 5],
                vec![4, 6],
                vec![5, 7],
                vec![6, 7],
                vec![],
                vec![],
                vec![],
                vec![],
            ]);
            eng.set_connectivity_with_delays(conn, vec![0.4; 8], &[1, 2, 3, 4, 2, 3, 4, 5]);
            let mut learner = ThreeFactorDelay::new(0.05, 1e-3, 20.0, 0.5, 10.0, 16);
            for s in 0..steps {
                let t = s * 10 + 1;
                eng.force_spike((s % 4) as CellId, t);
                eng.force_spike((4 + (s % 4)) as CellId, t + 5);
                eng.step_until(t + 9);
                learner.update(&mut eng, Modulators::reward(1.0));
            }
            learner.resident_bytes()
        };

        let short_bytes = run_len(20);
        let long_bytes = run_len(200);
        assert_eq!(
            short_bytes, long_bytes,
            "ThreeFactorDelay resident memory must stay O(cells + synapses), flat in sequence length"
        );
    }

    #[test]
    fn quantized_delays_always_stay_within_bounds() {
        let mut eng = two_motif_engine([1, 8]);
        let mut learner = ThreeFactorDelay::new(0.0, 0.0, 30.0, 25.0, 10.0, 8);

        for _ in 0..10 {
            eng.reset_state();
            learner.reset_full_trial_state();
            eng.force_spike(0, 2);
            eng.force_spike(1, 20);
            eng.force_spike(2, 12);
            eng.step_until(30);
            learner.update(&mut eng, Modulators::reward(10.0));
            for syn in eng.syn.as_slice() {
                assert!(
                    (1..=8).contains(&syn.delay),
                    "delay {} escaped [1, 8]",
                    syn.delay
                );
            }
        }
    }
}
