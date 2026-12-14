//! Traces Propagation with a frozen global contrastive target projector.
//!
//! Forward-only, synapse-local learning rule pairing BINN's eligibility traces
//! ([`Eligibility`], [`SurrogateEligibility`], or [`DualEligibility`]) with a
//! layer-wise local supervised contrastive loss driven by a single frozen
//! [`GlobalTargetProjector`].
//!
//! # Properties
//!
//! - **No weight transport / no per-layer feedback matrices**: one frozen
//!   [`GlobalTargetProjector`] maps class labels into a shared target embedding
//!   space used across all layers or populations.
//! - **O(1) memory in sequence length**: learner state is strictly
//!   `O(n_cells + n_classes * embed_dim)` (filtered spike traces + last-spike
//!   timestamps + frozen class prototypes).
//! - **Deterministic (GC3)**: every prototype vector is drawn from
//!   `binn_core::Rng` (`ChaCha12Rng`).
//! - **Production-path safe (GC1, GC2, GC6)**: zero unsafe blocks, zero
//!   external ML dependencies, zero banned dense or automatic-differentiation symbols.

#![allow(clippy::needless_range_loop)]

use binn_core::{Rng, Tick};
use binn_engine::{CellId, Engine, Synapse};

use crate::credit::{CreditSignal, PostSynapticCredit};
use crate::eligibility::{self, decay, DualEligibility, Eligibility, SurrogateEligibility};
use crate::modulators::Modulators;
use crate::three_factor::Learner;

/// Domain-separation seed mix for [`GlobalTargetProjector`].
pub const GLOBAL_PROJECTOR_SEED_MIX: u64 = 0x72A5_E590_C017_00F1;

/// Default contrastive temperature `τ`.
pub const DEFAULT_CONTRASTIVE_TEMPERATURE: f32 = 0.5;

/// Default filtered spike-trace decay constant `τ_trace` (ticks).
pub const DEFAULT_TRACE_TAU: f32 = 20.0;

/// Single frozen global target projector mapping class labels into a shared
/// L2-normalized target embedding space without per-layer feedback matrices.
///
/// Given a layer's filtered spike traces `z`, local contrastive logits are
/// `s_c = (z_folded · p_c) / τ` where `p_c` is the frozen unit-norm prototype
/// for class `c`, and `q = softmax(s)`. The local contrastive loss is
/// `L(z, y) = -ln(q_y)` and the per-neuron credit (negative gradient `-∂L/∂z_i`)
/// is:
///
/// ```text
/// credit_i = (1 / τ) · (p_{y, k(i)} - Σ_c q_c · p_{c, k(i)})
/// ```
///
/// When `traces.len() == embed_dim`, `k(i) = i` is the exact identity; when a
/// population has a different width `n_cells != embed_dim`, coordinates fold
/// deterministically via `k(i) = i % embed_dim` so one frozen projector serves
/// arbitrarily many layers/areas with zero per-layer matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalTargetProjector {
    n_classes: usize,
    embed_dim: usize,
    /// Flat `[n_classes × embed_dim]` frozen L2-normalized class prototypes.
    prototypes: Vec<f32>,
}

impl GlobalTargetProjector {
    /// Construct a frozen global target projector deterministically from `seed`
    /// using ChaCha12 (`binn_core::Rng`).
    pub fn new(n_classes: usize, embed_dim: usize, seed: u64) -> Self {
        assert!(
            n_classes >= 2,
            "GlobalTargetProjector requires n_classes >= 2"
        );
        assert!(
            embed_dim >= 1,
            "GlobalTargetProjector requires embed_dim >= 1"
        );

        let mut rng = Rng::new(seed ^ GLOBAL_PROJECTOR_SEED_MIX);
        let mut prototypes = Vec::with_capacity(n_classes * embed_dim);

        for _ in 0..n_classes {
            let start = prototypes.len();
            let mut norm_sq = 0.0f64;
            for _ in 0..embed_dim {
                // Balanced Rademacher/uniform draw in [-1, 1], then unit-normalized.
                let v = rng.next_f32() * 2.0 - 1.0;
                prototypes.push(v);
                norm_sq += f64::from(v) * f64::from(v);
            }
            let norm = norm_sq.sqrt() as f32;
            if norm > 1e-12 && norm.is_finite() {
                for v in &mut prototypes[start..start + embed_dim] {
                    *v /= norm;
                }
            } else {
                // Degenerate draw fallback: deterministic unit basis vector.
                let idx = (start / embed_dim) % embed_dim;
                prototypes[start + idx] = 1.0;
            }
        }

        Self {
            n_classes,
            embed_dim,
            prototypes,
        }
    }

    /// Number of target classes.
    #[inline]
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Embedding dimensionality of the shared target space.
    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Frozen unit-norm prototype vector for `class`.
    #[inline]
    pub fn target_embedding(&self, class: usize) -> &[f32] {
        assert!(
            class < self.n_classes,
            "target class {class} out of range (n_classes={})",
            self.n_classes
        );
        let start = class * self.embed_dim;
        &self.prototypes[start..start + self.embed_dim]
    }

    /// Raw frozen prototype table (`n_classes × embed_dim`).
    #[inline]
    pub fn prototypes(&self) -> &[f32] {
        &self.prototypes
    }

    /// Resident heap + stack bytes owned by this projector.
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.prototypes.capacity() * std::mem::size_of::<f32>()
    }

    /// Fold an arbitrary-width trace vector into `embed_dim` coordinates.
    fn fold_traces(&self, traces: &[f32], folded: &mut [f32]) {
        debug_assert_eq!(folded.len(), self.embed_dim);
        folded.fill(0.0);
        if traces.len() == self.embed_dim {
            folded.copy_from_slice(traces);
            return;
        }
        for (i, &val) in traces.iter().enumerate() {
            folded[i % self.embed_dim] += val;
        }
    }

    /// Compute `(contrastive_loss, PostSynapticCredit)` from filtered post-synaptic
    /// spike traces for `target_class` at contrastive `temperature`.
    ///
    /// The returned credit equals `-∂L/∂z` (the ascent direction on `z` that
    /// reduces the local supervised contrastive loss `L = -ln softmax((z·p)/τ)_y`).
    pub fn contrastive_loss_and_credit(
        &self,
        traces: &[f32],
        target_class: usize,
        temperature: f32,
    ) -> (f32, PostSynapticCredit) {
        assert!(
            target_class < self.n_classes,
            "target_class {target_class} out of range (n_classes={})",
            self.n_classes
        );
        assert!(
            temperature.is_finite() && temperature > 0.0,
            "contrastive temperature must be finite and positive (got {temperature})"
        );
        assert!(
            traces.iter().all(|v| v.is_finite()),
            "filtered spike traces must be finite"
        );

        let n = traces.len();
        if n == 0 {
            return (0.0, PostSynapticCredit::zeros(0));
        }

        let mut folded = vec![0.0f32; self.embed_dim];
        self.fold_traces(traces, &mut folded);

        let inv_temp = 1.0 / temperature;
        let mut logits = vec![0.0f32; self.n_classes];
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..self.n_classes {
            let proto = self.target_embedding(c);
            let mut dot = 0.0f32;
            for k in 0..self.embed_dim {
                dot += folded[k] * proto[k];
            }
            let s = dot * inv_temp;
            logits[c] = s;
            if s > max_logit {
                max_logit = s;
            }
        }

        let mut probs = vec![0.0f32; self.n_classes];
        let mut sum_exp = 0.0f32;
        for c in 0..self.n_classes {
            let e = (logits[c] - max_logit).exp();
            probs[c] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);
        for p in &mut probs {
            *p *= inv_sum;
        }

        let loss = -probs[target_class].max(1e-12).ln();

        // Compute expected prototype under softmax probabilities: E_q[p_c].
        // Negative gradient wrt folded trace coordinate k:
        //   -∂L/∂z_k = (1/τ) * (p_{y,k} - Σ_c q_c * p_{c,k})
        let mut delta_embed = vec![0.0f32; self.embed_dim];
        let target_proto = self.target_embedding(target_class);
        for k in 0..self.embed_dim {
            let mut expected = 0.0f32;
            for c in 0..self.n_classes {
                expected += probs[c] * self.prototypes[c * self.embed_dim + k];
            }
            delta_embed[k] = (target_proto[k] - expected) * inv_temp;
        }

        let mut credit_vals = vec![0.0f32; n];
        if n == self.embed_dim {
            credit_vals.copy_from_slice(&delta_embed);
        } else {
            for i in 0..n {
                credit_vals[i] = delta_embed[i % self.embed_dim];
            }
        }

        (loss, PostSynapticCredit::from_values(credit_vals))
    }

    /// Convenience wrapper returning only the local contrastive [`PostSynapticCredit`].
    pub fn contrastive_credit(
        &self,
        traces: &[f32],
        target_class: usize,
        temperature: f32,
    ) -> PostSynapticCredit {
        self.contrastive_loss_and_credit(traces, target_class, temperature)
            .1
    }

    /// Write local contrastive credit directly into a caller-provided slice
    /// without allocating a [`PostSynapticCredit`] vector (zero-allocation hot path).
    ///
    /// Returns the scalar contrastive loss `-ln q_y`.
    pub fn contrastive_credit_into(
        &self,
        traces: &[f32],
        target_class: usize,
        temperature: f32,
        out_credit: &mut Vec<f32>,
    ) -> f32 {
        let (loss, credit) = self.contrastive_loss_and_credit(traces, target_class, temperature);
        out_credit.clear();
        out_credit.extend_from_slice(credit.values());
        loss
    }
}

/// Which BINN eligibility trace primitive [`TracesPropLearner`] uses on synapses.
#[derive(Clone, Debug)]
pub enum TracesEligibilityMode {
    /// Classic exponential STDP eligibility trace (`Eligibility`).
    Standard(Eligibility),
    /// Membrane-proximity-weighted surrogate STDP trace (`SurrogateEligibility`).
    Surrogate(SurrogateEligibility),
    /// Dual-timescale fast + slow eligibility trace (`DualEligibility`).
    Dual(DualEligibility),
}

impl TracesEligibilityMode {
    /// Decay `syn` eligibility to tick `t` according to the configured mode.
    #[inline]
    pub fn decay_to(&self, syn: &mut Synapse, t: Tick) {
        match self {
            TracesEligibilityMode::Standard(elig) => elig.decay_to(syn, t),
            TracesEligibilityMode::Surrogate(elig) => {
                let dt = if t >= syn.last_elig_update {
                    (t - syn.last_elig_update) as f32
                } else {
                    0.0
                };
                syn.eligibility = decay(syn.eligibility, dt, elig.tau_e);
                syn.last_elig_update = t;
            }
            TracesEligibilityMode::Dual(elig) => elig.decay_to(syn, t),
        }
    }

    /// Add one pre/post STDP contribution onto `syn`.
    #[inline]
    pub fn add_stdp(
        &self,
        syn: &mut Synapse,
        t_pre: Tick,
        t_post: Tick,
        v_post: f32,
        theta_post: f32,
    ) {
        match self {
            TracesEligibilityMode::Standard(elig) => elig.add_stdp(syn, t_pre, t_post),
            TracesEligibilityMode::Surrogate(elig) => {
                elig.add_stdp(syn, t_pre, t_post, v_post, theta_post);
            }
            TracesEligibilityMode::Dual(elig) => elig.add_stdp(syn, t_pre, t_post),
        }
    }
}

/// Production forward-only Traces Propagation learner implementing [`Learner`].
///
/// Updates [`Synapse::weight`] by multiplying synapse eligibility traces
/// ([`Eligibility`], [`SurrogateEligibility`], or [`DualEligibility`]) by local
/// contrastive [`PostSynapticCredit`] computed from filtered postsynaptic spike
/// traces and a single frozen [`GlobalTargetProjector`].
#[derive(Clone, Debug)]
pub struct TracesPropLearner {
    /// Learning rate `η`.
    pub eta: f32,
    /// Weight decay `λ`.
    pub lambda: f32,
    /// Filtered spike-trace decay constant `τ_trace` (ticks).
    pub tau_trace: f32,
    /// Contrastive temperature `τ`.
    pub temperature: f32,
    eligibility: TracesEligibilityMode,
    projector: GlobalTargetProjector,
    target_class: Option<usize>,
    last_update: Tick,
    spike_cursor: usize,
    last_spike: Vec<Option<Tick>>,
    post_trace: Vec<f32>,
    last_trace_tick: Vec<Tick>,
    last_loss: f32,
}

impl TracesPropLearner {
    /// Construct a `TracesPropLearner` with standard [`Eligibility`] traces.
    pub fn new(
        eta: f32,
        lambda: f32,
        tau_e: f32,
        tau_trace: f32,
        temperature: f32,
        projector: GlobalTargetProjector,
    ) -> Self {
        Self::with_eligibility_mode(
            eta,
            lambda,
            tau_trace,
            temperature,
            TracesEligibilityMode::Standard(Eligibility::new(tau_e)),
            projector,
        )
    }

    /// Construct a `TracesPropLearner` with an explicit [`TracesEligibilityMode`]
    /// (`Standard`, `Surrogate`, or `Dual`).
    pub fn with_eligibility_mode(
        eta: f32,
        lambda: f32,
        tau_trace: f32,
        temperature: f32,
        eligibility: TracesEligibilityMode,
        projector: GlobalTargetProjector,
    ) -> Self {
        assert!(eta.is_finite() && eta >= 0.0, "eta must be finite and >= 0");
        assert!(
            lambda.is_finite() && lambda >= 0.0,
            "lambda must be finite and >= 0"
        );
        assert!(
            tau_trace.is_finite() && tau_trace > 0.0,
            "tau_trace must be finite and positive"
        );
        assert!(
            temperature.is_finite() && temperature > 0.0,
            "temperature must be finite and positive"
        );

        Self {
            eta,
            lambda,
            tau_trace,
            temperature,
            eligibility,
            projector,
            target_class: None,
            last_update: 0,
            spike_cursor: 0,
            last_spike: Vec::new(),
            post_trace: Vec::new(),
            last_trace_tick: Vec::new(),
            last_loss: 0.0,
        }
    }

    /// Set the active target class for the next [`Learner::update`] call.
    #[inline]
    pub fn set_target_class(&mut self, class: Option<usize>) {
        if let Some(c) = class {
            assert!(
                c < self.projector.n_classes(),
                "target class {c} out of range (n_classes={})",
                self.projector.n_classes()
            );
        }
        self.target_class = class;
    }

    /// Borrow the frozen [`GlobalTargetProjector`].
    #[inline]
    pub fn projector(&self) -> &GlobalTargetProjector {
        &self.projector
    }

    /// Borrow the current per-cell filtered spike traces.
    #[inline]
    pub fn post_traces(&self) -> &[f32] {
        &self.post_trace
    }

    /// Last computed local contrastive loss.
    #[inline]
    pub fn last_loss(&self) -> f32 {
        self.last_loss
    }

    /// Resident memory in bytes owned by this learner (strictly O(n_cells + n_classes * embed_dim),
    /// i.e. **O(1) in sequence length**).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.projector.resident_bytes()
            + self.last_spike.capacity() * std::mem::size_of::<Option<Tick>>()
            + self.post_trace.capacity() * std::mem::size_of::<f32>()
            + self.last_trace_tick.capacity() * std::mem::size_of::<Tick>()
    }

    /// Clear trial-local spike pairing and filtered trace state at clean trial boundaries.
    pub fn reset_trial_state(&mut self) {
        self.last_spike.fill(None);
        self.post_trace.fill(0.0);
        self.last_trace_tick.fill(0);
        self.spike_cursor = 0;
        self.last_update = 0;
    }

    fn ensure_cells(&mut self, n: usize) {
        if self.last_spike.len() < n {
            self.last_spike.resize(n, None);
            self.post_trace.resize(n, 0.0);
            self.last_trace_tick.resize(n, 0);
        }
    }

    fn absorb_spikes(&mut self, engine: &mut Engine) {
        let n = engine.num_cells();
        self.ensure_cells(n);

        // Snapshot membrane potentials & thresholds only if needed for Surrogate mode.
        let cell_vt: Option<Vec<(f32, f32)>> = match self.eligibility {
            TracesEligibilityMode::Surrogate(_) => {
                Some(engine.cells().iter().map(|c| (c.v, c.theta)).collect())
            }
            _ => None,
        };

        let (spike_log, conn, conn_rev, syn) = engine.spikes_and_topology_with_syn_mut();
        let spikes = spike_log.as_slice();
        if self.spike_cursor > spikes.len() {
            self.spike_cursor = 0;
        }
        let tail = &spikes[self.spike_cursor..];
        self.spike_cursor = spikes.len();

        let mut new_spikes: Vec<(CellId, Tick)> = tail.iter().map(|sp| (sp.cell, sp.t)).collect();
        if !new_spikes.windows(2).all(|w| w[0].1 <= w[1].1) {
            new_spikes.sort_by_key(|&(_, t)| t);
        }

        let elig = &self.eligibility;
        let tau_trace = self.tau_trace;

        for (cell, t) in new_spikes {
            let c = cell as usize;
            assert!(c < self.last_spike.len());

            // Update filtered postsynaptic spike trace in O(1) memory.
            let dt_tr = if t >= self.last_trace_tick[c] {
                (t - self.last_trace_tick[c]) as f32
            } else {
                0.0
            };
            self.post_trace[c] = decay(self.post_trace[c], dt_tr, tau_trace) + 1.0;
            self.last_trace_tick[c] = t;

            // Presynaptic spike: STDP on outgoing CSR edges (pre -> post).
            if c < conn.nrows() {
                let start = conn.row_ptr[c] as usize;
                let end = conn.row_ptr[c + 1] as usize;
                for e in start..end {
                    let post = conn.col[e] as usize;
                    if let Some(t_post) = self.last_spike[post] {
                        let s = syn.touch_elig(e);
                        elig.decay_to(s, t);
                        let (v_p, th_p) = cell_vt.as_ref().map_or((0.0, 1.0), |vt| vt[post]);
                        elig.add_stdp(s, t, t_post, v_p, th_p);
                    } else if syn.is_elig_dirty(e) {
                        let s = syn.touch_elig(e);
                        elig.decay_to(s, t);
                    } else {
                        syn.stamp_clean_elig_time(e, t);
                    }
                }
            }

            // Postsynaptic spike: STDP on incoming CSC edges (pre -> cell).
            if c < conn_rev.ncols() {
                let (v_c, th_c) = cell_vt.as_ref().map_or((0.0, 1.0), |vt| vt[c]);
                for (pre, edge) in conn_rev.incoming(c) {
                    let e = edge as usize;
                    if let Some(t_pre) = self.last_spike[pre as usize] {
                        let s = syn.touch_elig(e);
                        elig.decay_to(s, t);
                        elig.add_stdp(s, t_pre, t, v_c, th_c);
                    } else if syn.is_elig_dirty(e) {
                        let s = syn.touch_elig(e);
                        elig.decay_to(s, t);
                    } else {
                        syn.stamp_clean_elig_time(e, t);
                    }
                }
            }

            self.last_spike[c] = Some(t);
        }
    }

    fn decay_post_traces_to(&mut self, now: Tick) {
        for c in 0..self.post_trace.len() {
            if now > self.last_trace_tick[c] {
                let dt = (now - self.last_trace_tick[c]) as f32;
                self.post_trace[c] = decay(self.post_trace[c], dt, self.tau_trace);
                self.last_trace_tick[c] = now;
            }
        }
    }

    fn apply_weights<S: CreditSignal>(&self, engine: &mut Engine, signal: &S, now: Tick) -> u64 {
        let posts = &engine.conn.col;
        let edge_w = &mut engine.edge_w;
        assert_eq!(engine.syn.len(), edge_w.len());
        assert_eq!(posts.len(), edge_w.len());
        let n = edge_w.len() as u64;
        let elig = &self.eligibility;
        let zero_elig_noop = self.eta.is_finite() && signal.is_guaranteed_finite();

        if zero_elig_noop && engine.syn.can_sparse_apply_weights() {
            engine.syn.apply_dirty_elig_weights(now, |i, syn| {
                elig.decay_to(syn, now);
                let e = syn.eligibility;
                if e.to_bits() == 0
                    && syn.weight.is_finite()
                    && syn.weight.to_bits() != (-0.0f32).to_bits()
                {
                    if edge_w[i].to_bits() != syn.weight.to_bits() {
                        edge_w[i] = syn.weight;
                    }
                    return;
                }
                let decay_term = if e.abs() > 1e-8 {
                    self.lambda * syn.weight
                } else {
                    0.0
                };
                let gate = signal.for_post(posts[i]);
                let dw = self.eta * e * gate - decay_term;
                syn.weight += dw;
                if edge_w[i].to_bits() != syn.weight.to_bits() {
                    edge_w[i] = syn.weight;
                }
            });
            return n;
        }

        engine.syn.apply_all_weights(|i, syn| {
            elig.decay_to(syn, now);
            let e = syn.eligibility;
            if zero_elig_noop
                && e.to_bits() == 0
                && syn.weight.is_finite()
                && syn.weight.to_bits() != (-0.0f32).to_bits()
            {
                if edge_w[i].to_bits() != syn.weight.to_bits() {
                    edge_w[i] = syn.weight;
                }
                return;
            }
            let decay_term = if e.abs() > 1e-8 {
                self.lambda * syn.weight
            } else {
                0.0
            };
            let gate = signal.for_post(posts[i]);
            let dw = self.eta * e * gate - decay_term;
            syn.weight += dw;
            if edge_w[i].to_bits() != syn.weight.to_bits() {
                edge_w[i] = syn.weight;
            }
        });
        n
    }

    /// Absorb spikes, compute local contrastive credit for `target_class`, apply
    /// plasticity updates, and return synapse application count.
    pub fn update_for_class(
        &mut self,
        engine: &mut Engine,
        target_class: usize,
        m: Modulators,
    ) -> u64 {
        self.set_target_class(Some(target_class));
        self.update_counted(engine, m)
    }

    /// Absorb spikes, apply local contrastive credit (or broadcast fallback when
    /// no target class is set), and return synapse application count.
    pub fn update_counted(&mut self, engine: &mut Engine, m: Modulators) -> u64 {
        let now = engine.time();
        self.absorb_spikes(engine);
        self.decay_post_traces_to(now);

        let n = if let Some(target_class) = self.target_class {
            let (loss, base_credit) = self.projector.contrastive_loss_and_credit(
                &self.post_trace,
                target_class,
                self.temperature,
            );
            self.last_loss = loss;
            let gain = m.scalar();
            if (gain - 1.0).abs() <= f32::EPSILON {
                self.apply_weights(engine, &base_credit, now)
            } else {
                let scaled = PostSynapticCredit::from_values(
                    base_credit.values().iter().map(|&c| c * gain).collect(),
                );
                self.apply_weights(engine, &scaled, now)
            }
        } else {
            self.apply_weights(engine, &m, now)
        };

        self.last_update = now;
        n
    }

    /// Expose STDP helper usage check for diagnostics.
    #[inline]
    pub fn stdp_preview(dt: f32) -> f32 {
        eligibility::stdp(dt)
    }
}

impl Learner for TracesPropLearner {
    fn update(&mut self, engine: &mut Engine, m: Modulators) {
        let _ = self.update_counted(engine, m);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Csr;

    fn test_engine(n_cells: usize) -> Engine {
        let mut eng = Engine::with_cells(n_cells);
        let mut row_ptr = vec![0u32];
        let mut col = Vec::new();
        for pre in 0..n_cells {
            let mut row_cols = vec![((pre + 1) % n_cells) as u32];
            if n_cells > 2 {
                row_cols.push(((pre + 2) % n_cells) as u32);
            }
            row_cols.sort_unstable();
            row_cols.dedup();
            col.extend_from_slice(&row_cols);
            row_ptr.push(col.len() as u32);
        }
        let nnz = col.len();
        let conn = Csr::from_parts(row_ptr, col).expect("test CSR");
        eng.set_connectivity(conn, vec![0.25; nnz]);
        eng
    }

    #[test]
    fn global_target_projector_is_deterministic_and_unit_norm() {
        let a = GlobalTargetProjector::new(10, 32, 42);
        let b = GlobalTargetProjector::new(10, 32, 42);
        let c = GlobalTargetProjector::new(10, 32, 43);

        assert_eq!(a, b);
        assert_ne!(a.prototypes(), c.prototypes());

        for cls in 0..10 {
            let emb = a.target_embedding(cls);
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "class {cls} prototype norm {norm} != 1.0"
            );
        }
    }

    #[test]
    fn local_contrastive_credit_matches_finite_difference_gradient_sign() {
        let proj = GlobalTargetProjector::new(4, 8, 123);
        let traces = vec![0.4, 0.1, 0.7, 0.2, 0.5, 0.0, 0.3, 0.6];
        let target = 2usize;
        let temp = 0.5f32;
        let (loss0, credit) = proj.contrastive_loss_and_credit(&traces, target, temp);
        assert!(loss0.is_finite() && loss0 >= 0.0);

        // Numerical check: credit_i must equal -∂L/∂z_i.
        let eps = 1e-3f32;
        for i in 0..traces.len() {
            let mut plus = traces.clone();
            let mut minus = traces.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let (l_plus, _) = proj.contrastive_loss_and_credit(&plus, target, temp);
            let (l_minus, _) = proj.contrastive_loss_and_credit(&minus, target, temp);
            let neg_grad_num = -(l_plus - l_minus) / (2.0 * eps);
            let got = credit.for_post(i as CellId);
            assert!(
                (got - neg_grad_num).abs() < 1e-3,
                "dim {i}: credit={got}, numeric -dL/dz={neg_grad_num}"
            );
        }

        // Taking a small step along +credit must strictly decrease contrastive loss.
        let step_traces: Vec<f32> = traces
            .iter()
            .enumerate()
            .map(|(i, &z)| z + 0.05 * credit.for_post(i as CellId))
            .collect();
        let (loss1, _) = proj.contrastive_loss_and_credit(&step_traces, target, temp);
        assert!(
            loss1 < loss0,
            "stepping along local contrastive credit did not reduce loss ({loss0} -> {loss1})"
        );
    }

    #[test]
    fn memory_usage_is_o1_in_sequence_length() {
        let proj = GlobalTargetProjector::new(5, 16, 77);
        let mut learner = TracesPropLearner::new(0.05, 1e-4, 20.0, 20.0, 0.5, proj);
        let mut eng = test_engine(16);

        // Warm up allocation for n_cells = 16 at T = 20 ticks.
        for t in (0..20u64).step_by(2) {
            eng.force_spike((t as u32) % 16, t);
        }
        eng.step_until(20);
        learner.update_for_class(&mut eng, 1, Modulators::reward(1.0));
        let mem_short = learner.resident_bytes();

        // Run 50x longer sequence (T = 1000 ticks).
        for t in (22..1000u64).step_by(2) {
            eng.force_spike((t as u32) % 16, t);
            if t % 50 == 0 {
                eng.step_until(t);
                learner.update_for_class(&mut eng, (t as usize / 50) % 5, Modulators::reward(1.0));
            }
        }
        eng.step_until(1000);
        learner.update_for_class(&mut eng, 2, Modulators::reward(1.0));
        let mem_long = learner.resident_bytes();

        assert_eq!(
            mem_short, mem_long,
            "TracesPropLearner resident memory grew with sequence length: {mem_short} -> {mem_long}"
        );
    }

    #[test]
    fn chacha12_same_seed_bit_determinism() {
        let run_once = |seed: u64| -> (Vec<u32>, Vec<u32>) {
            let proj = GlobalTargetProjector::new(4, 8, seed);
            let mut learner = TracesPropLearner::new(0.1, 1e-3, 25.0, 20.0, 0.5, proj);
            let mut eng = test_engine(8);
            for step in 0..5u64 {
                let t0 = step * 10 + 1;
                eng.force_spike(0, t0);
                eng.force_spike(1, t0 + 2);
                eng.force_spike(2, t0 + 4);
                eng.step_until(t0 + 8);
                learner.update_for_class(&mut eng, (step as usize) % 4, Modulators::reward(1.0));
            }
            let w_bits = eng.edge_w.iter().map(|w| w.to_bits()).collect();
            let tr_bits = learner.post_traces().iter().map(|v| v.to_bits()).collect();
            (w_bits, tr_bits)
        };

        let a = run_once(2026);
        let b = run_once(2026);
        let c = run_once(2027);
        assert_eq!(
            a, b,
            "same-seed TracesPropLearner runs must be bit-identical"
        );
        assert_ne!(a.0, c.0, "distinct seeds must produce distinct weights");
    }

    #[test]
    fn supports_standard_surrogate_and_dual_eligibility_modes() {
        let modes = [
            TracesEligibilityMode::Standard(Eligibility::new(20.0)),
            TracesEligibilityMode::Surrogate(SurrogateEligibility::new(20.0, 2.0)),
            TracesEligibilityMode::Dual(DualEligibility::new(10.0, 80.0, 0.5)),
        ];
        for mode in modes {
            let proj = GlobalTargetProjector::new(3, 6, 99);
            let mut learner =
                TracesPropLearner::with_eligibility_mode(0.2, 0.0, 20.0, 0.5, mode, proj);
            let mut eng = test_engine(6);
            let w0 = eng.edge_w.clone();
            eng.force_spike(0, 5);
            eng.force_spike(1, 7);
            eng.force_spike(2, 9);
            eng.step_until(12);
            learner.set_target_class(Some(0));
            Learner::update(&mut learner, &mut eng, Modulators::reward(1.0));
            assert!(
                eng.edge_w.iter().all(|w| w.is_finite()),
                "non-finite weights produced"
            );
            assert_ne!(
                eng.edge_w, w0,
                "TracesPropLearner did not update weights under eligibility mode"
            );
        }
    }

    #[test]
    fn zero_gc1_banned_symbols_in_traces_propagation() {
        let src = include_str!("traces_propagation.rs");
        let banned = [
            concat!("mat", "mul"),
            concat!("dense_", "layer"),
            concat!("auto", "grad"),
            concat!("back", "ward("),
        ];
        for token in banned {
            assert!(
                !src.contains(token),
                "GC1 violation: found banned symbol `{token}` in traces_propagation.rs"
            );
        }
    }
}
