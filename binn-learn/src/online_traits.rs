//! Production online and episodic learning traits (GC1-compliant, zero reverse-mode).
//!
//! Defines:
//! - [`OnlineStepLearner`] and [`EpisodicLearner`] for production local-plasticity
//!   learners ([`ThreeFactorOnlineLearner`] wrapping [`ThreeFactor`], and
//!   [`MultiAreaOnlineLearner`] wrapping [`MultiAreaLearner`]).
//! - [`OnlineBaselineLearner`] as the isolated trait implemented only by
//!   `*_baseline.rs` reference modules.
//!
//! All production learners in this module maintain **O(1) temporal memory** in
//! sequence length `T` and perform zero reverse-mode passes.

use binn_core::sparse::Csr;
use binn_core::Rng;

use crate::multi_area_learn::MultiAreaLearner;
use crate::three_factor::ThreeFactor;

/// Declared asymptotic temporal memory scaling in sequence length `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalMemoryOrder {
    /// Constant O(1) memory in sequence length `T` (local traces / OTTT / SLTT).
    ConstantO1,
    /// Linear O(T) memory in sequence length `T` (full-trajectory unrolls).
    LinearOT,
}

impl TemporalMemoryOrder {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstantO1 => "O(1)",
            Self::LinearOT => "O(T)",
        }
    }
}

/// Outcome of a single streaming item (`batch_size = 1`).
#[derive(Clone, Debug)]
pub struct OnlineStepOutcome {
    pub predicted: u32,
    pub logits: Vec<f32>,
    pub loss: f32,
    /// Fraction of active hidden spikes in `[0, 1]` (GC7).
    pub activity_sparsity: f32,
    /// Pre-readout state vector for `StimulusProbe` anti-degeneracy checks.
    pub state_fingerprint: Vec<f32>,
    pub step_state_bytes: usize,
    pub peak_temporal_bytes: usize,
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

/// Outcome of a single N-way K-shot episode.
#[derive(Clone, Debug)]
pub struct EpisodeOutcome {
    pub query_predictions: Vec<u32>,
    pub query_truths: Vec<u32>,
    pub query_states: Vec<Vec<f32>>,
    pub mean_loss: f32,
    /// Mean hidden firing sparsity across episode steps in `[0, 1]` (GC7).
    pub activity_sparsity: f32,
    pub step_state_bytes: usize,
    pub peak_temporal_bytes: usize,
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

/// Canonical parameter count for matched 2-layer `(n_in -> n_hidden -> n_classes)` arms.
#[inline]
pub const fn matched_param_count(n_in: usize, n_hidden: usize, n_classes: usize) -> usize {
    n_in * n_hidden + n_hidden * n_classes
}

/// Canonical per-timestep operation count for matched `(n_in -> n_hidden -> n_classes)` arms.
#[inline]
pub const fn matched_ops_per_step(n_in: usize, n_hidden: usize, n_classes: usize) -> usize {
    2 * (n_in * n_hidden + n_hidden * n_classes)
}

/// Numerically stable softmax probabilities, cross-entropy loss, and argmax.
pub fn softmax_cross_entropy(logits: &[f32], target: usize) -> (Vec<f32>, f32, u32) {
    assert!(!logits.is_empty(), "logits must be non-empty");
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l - max_l).exp();
        probs.push(e);
        sum += e;
    }
    let inv = if sum > 0.0 {
        1.0 / sum
    } else {
        1.0 / logits.len() as f32
    };
    for p in &mut probs {
        *p *= inv;
    }
    let pred = argmax_u32(logits);
    let p_t = probs
        .get(target)
        .copied()
        .unwrap_or(1.0 / logits.len() as f32)
        .max(1e-7);
    let loss = -p_t.ln();
    (probs, loss, pred)
}

/// Deterministic argmax with lowest-index tie-breaking.
pub fn argmax_u32(values: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Production single-pass online learner trait (GC1: zero reverse-mode passes).
pub trait OnlineStepLearner {
    fn name(&self) -> &'static str;
    fn param_count(&self) -> usize;
    fn ops_per_step(&self) -> usize;
    fn step_state_bytes(&self) -> usize;
    fn peak_temporal_bytes(&self) -> usize;
    fn temporal_memory_order(&self) -> TemporalMemoryOrder;

    /// Predict on one streaming sample, then apply local online plasticity.
    fn predict_and_observe(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome;

    /// Evaluate one sample without modifying plastic weights.
    fn predict_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome;
}

/// Production few-shot episodic learner trait (GC1: zero reverse-mode passes).
pub trait EpisodicLearner: OnlineStepLearner {
    /// Adapt locally on `support` and evaluate on `query` in one N-way K-shot episode.
    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome;
}

/// Isolated trait for GC1-exempt online and meta-learning baselines (`*_baseline.rs`).
pub trait OnlineBaselineLearner {
    fn name(&self) -> &'static str;
    fn param_count(&self) -> usize;
    fn ops_per_step(&self) -> usize;
    fn step_state_bytes(&self) -> usize;
    fn peak_temporal_bytes(&self) -> usize;
    fn temporal_memory_order(&self) -> TemporalMemoryOrder;

    /// Single-pass online prediction + update (`batch_size = 1`).
    fn step_online(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome;

    /// Evaluation without weight updates.
    fn eval_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome;

    /// N-way K-shot episode adaptation and evaluation.
    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome;
}

/// Build a full bipartite CSR connectivity graph from `n_pre` to `n_post`.
fn build_bipartite_csr(n_pre: usize, n_post: usize) -> Csr {
    let mut row_ptr = Vec::with_capacity(n_pre + 1);
    let mut col = Vec::with_capacity(n_pre * n_post);
    row_ptr.push(0u32);
    for _ in 0..n_pre {
        for dst in 0..n_post {
            col.push(dst as u32);
        }
        row_ptr.push(col.len() as u32);
    }
    Csr::from_parts_with_ncols(row_ptr, col, n_post).expect("valid bipartite CSR")
}

/// Production online learner driven by [`ThreeFactor`] eligibility-modulated plasticity.
///
/// Uses forward-only LIF dynamics and synaptic eligibility traces
/// `Δw = η · e · M - λ · w` with **O(1) temporal memory** in sequence length `T`.
#[derive(Clone, Debug)]
pub struct ThreeFactorOnlineLearner {
    pub three_factor: ThreeFactor,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    leak: f32,
    threshold: f32,
    /// Input -> hidden synaptic weights `[n_in * n_hidden]`.
    w_ih: Vec<f32>,
    /// Hidden -> readout synaptic weights `[n_hidden * n_classes]`.
    w_ho: Vec<f32>,
    /// Fixed random feedback projection for local credit broadcast `[n_classes * n_hidden]`.
    feedback_b: Vec<f32>,
    /// Resident single-step membrane potentials `[n_hidden]`.
    v_hid: Vec<f32>,
    /// Resident single-step presynaptic trace `[n_in]`.
    trace_in: Vec<f32>,
    /// Resident single-step hidden activity trace `[n_hidden]`.
    trace_hid: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl ThreeFactorOnlineLearner {
    /// Construct a deterministic [`ThreeFactorOnlineLearner`] seeded with ChaCha12.
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        eta: f32,
        lambda: f32,
        tau_e: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x3F4C_7001);
        let scale_ih = (1.0 / n_in as f32).sqrt();
        let scale_ho = (1.0 / n_hidden as f32).sqrt();
        let w_ih = (0..n_in * n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ih)
            .collect();
        let w_ho = (0..n_hidden * n_classes)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ho)
            .collect();
        let feedback_b = (0..n_classes * n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ho)
            .collect();
        let mut learner = Self {
            three_factor: ThreeFactor::new(eta, lambda, tau_e),
            n_in,
            n_hidden,
            n_classes,
            leak: 0.85,
            threshold: 0.35,
            w_ih,
            w_ho,
            feedback_b,
            v_hid: vec![0.0; n_hidden],
            trace_in: vec![0.0; n_in],
            trace_hid: vec![0.0; n_hidden],
            peak_temporal_bytes: 0,
        };
        learner.peak_temporal_bytes = learner.step_state_bytes();
        learner
    }

    /// Forward-only pass with O(1) temporal state; returns `(logits, hid_rate, sparsity, spikes, deliveries, cells)`.
    fn forward_pass(&mut self, frames: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>, f32, u64, u64, u64) {
        self.v_hid.fill(0.0);
        self.trace_in.fill(0.0);
        self.trace_hid.fill(0.0);
        let elig_decay = (-1.0 / self.three_factor.tau_e).exp();
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut logits = vec![0.0f32; self.n_classes];
        let mut total_spikes = 0u64;
        let mut total_deliveries = 0u64;
        let mut total_cells = 0u64;

        let t_steps = frames.len().max(1);
        for frame in frames {
            let mut active_in = 0usize;
            for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                self.trace_in[i] = self.trace_in[i] * elig_decay + x;
                if x > 0.0 {
                    active_in += 1;
                }
            }
            total_spikes += active_in as u64;
            total_deliveries += (active_in * self.n_hidden) as u64;

            for h in 0..self.n_hidden {
                let mut drive = 0.0f32;
                for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                    if x != 0.0 {
                        drive += x * self.w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * self.v_hid[h] + drive;
                let spike = if v >= self.threshold { 1.0 } else { 0.0 };
                self.v_hid[h] = if spike > 0.0 { v - self.threshold } else { v };
                self.trace_hid[h] = self.trace_hid[h] * elig_decay + spike;
                hid_rate[h] += spike / t_steps as f32;
                if spike > 0.0 {
                    total_spikes += 1;
                    total_deliveries += self.n_classes as u64;
                }
                total_cells += 1;
            }
            // Record O(1) temporal state peak (never grows with T).
            let step_bytes = self.step_state_bytes();
            if step_bytes > self.peak_temporal_bytes {
                self.peak_temporal_bytes = step_bytes;
            }
        }

        // Accumulate class logits from temporal mean hidden rates (plus membrane tie-break).
        for h in 0..self.n_hidden {
            let act = hid_rate[h] + 0.05 * self.v_hid[h].tanh();
            let base = h * self.n_classes;
            for c in 0..self.n_classes {
                logits[c] += act * self.w_ho[base + c];
            }
        }

        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        (
            logits,
            hid_rate,
            sparsity,
            total_spikes,
            total_deliveries,
            total_cells,
        )
    }

    /// Apply local three-factor plasticity update `Δw = η · e · M - λ · w`.
    fn apply_local_update(&mut self, probs: &[f32], target: usize, hid_rate: &[f32]) -> u64 {
        let eta = self.three_factor.eta;
        let lambda = self.three_factor.lambda;
        let mut updates = 0u64;

        // Readout three-factor update: e_ho = hid_rate[h], M_c = (1_{c==target} - probs[c]).
        for h in 0..self.n_hidden {
            let e_h = hid_rate[h] + 0.05 * self.trace_hid[h];
            let base = h * self.n_classes;
            for c in 0..self.n_classes {
                let target_ind = if c == target { 1.0 } else { 0.0 };
                let mod_c = target_ind - probs[c];
                let w = self.w_ho[base + c];
                self.w_ho[base + c] = (w + eta * e_h * mod_c - lambda * w).clamp(-4.0, 4.0);
                updates += 1;
            }
        }

        // Hidden three-factor update using local broadcast modulator M_h = sum_c B_{c,h} * (y_c - p_c).
        for h in 0..self.n_hidden {
            let mut mod_h = 0.0f32;
            for (c, &p_c) in probs.iter().enumerate().take(self.n_classes) {
                let err_c = if c == target { 1.0 - p_c } else { -p_c };
                mod_h += self.feedback_b[c * self.n_hidden + h] * err_c;
            }
            let post_gate = if self.trace_hid[h] > 0.0 {
                self.trace_hid[h]
            } else {
                0.1
            };
            let scaled_m = eta * 0.25 * mod_h * post_gate;
            for i in 0..self.n_in {
                let e_ih = self.trace_in[i];
                if e_ih != 0.0 {
                    let idx = i * self.n_hidden + h;
                    let w = self.w_ih[idx];
                    self.w_ih[idx] = (w + scaled_m * e_ih - lambda * w).clamp(-4.0, 4.0);
                    updates += 1;
                }
            }
        }
        updates
    }
}

impl OnlineStepLearner for ThreeFactorOnlineLearner {
    fn name(&self) -> &'static str {
        "binn-three-factor"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        (self.v_hid.len() + self.trace_in.len() + self.trace_hid.len()) * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
    }

    fn predict_and_observe(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome {
        let (logits, hid_rate, sparsity, spikes, deliveries, cells) = self.forward_pass(frames);
        let target = (label as usize).min(self.n_classes - 1);
        let (probs, loss, predicted) = softmax_cross_entropy(&logits, target);
        let plasticity_updates = self.apply_local_update(&probs, target, &hid_rate);
        let mut state_fingerprint = hid_rate;
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates,
        }
    }

    fn predict_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome {
        let (logits, hid_rate, sparsity, spikes, deliveries, cells) = self.forward_pass(frames);
        let predicted = argmax_u32(&logits);
        let mut state_fingerprint = hid_rate;
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss: 0.0,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates: 0,
        }
    }
}

impl EpisodicLearner for ThreeFactorOnlineLearner {
    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome {
        assert!(n_way <= self.n_classes && n_way >= 2);
        // Save base slow weights; adapt fast weights locally on the episode support set.
        let saved_w_ih = self.w_ih.clone();
        let saved_w_ho = self.w_ho.clone();
        // Zero fast readout slice for clean episodic binding.
        self.w_ho.fill(0.0);

        let mut source_spikes = 0u64;
        let mut synaptic_deliveries = 0u64;
        let mut cell_updates = 0u64;
        let mut plasticity_updates = 0u64;
        let mut sparsity_sum = 0.0f32;
        let mut sparsity_count = 0usize;

        for &(frames, label) in support {
            let out = self.predict_and_observe(frames, label);
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            plasticity_updates += out.plasticity_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_count += 1;
        }

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_truths = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        let mut loss_sum = 0.0f32;

        for &(frames, label) in query {
            let out = self.predict_only(frames);
            let slice = &out.logits[..n_way];
            let target = (label as usize).min(n_way - 1);
            let (_, loss, pred) = softmax_cross_entropy(slice, target);
            query_predictions.push(pred);
            query_truths.push(label);
            query_states.push(out.state_fingerprint);
            loss_sum += loss;
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_count += 1;
        }

        // Restore slow weights so episodes remain isolated.
        self.w_ih = saved_w_ih;
        self.w_ho = saved_w_ho;

        EpisodeOutcome {
            query_predictions,
            query_truths,
            query_states,
            mean_loss: if query.is_empty() {
                0.0
            } else {
                loss_sum / query.len() as f32
            },
            activity_sparsity: if sparsity_count == 0 {
                0.0
            } else {
                sparsity_sum / sparsity_count as f32
            },
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes,
            synaptic_deliveries,
            cell_updates,
            plasticity_updates,
        }
    }
}

/// Production multi-area learner driven by [`MultiAreaLearner`] over CSR projections.
///
/// Uses [`MultiAreaLearner::update_inter_area_feedback`] and
/// [`MultiAreaLearner::update_inter_area_weights`] with **O(1) temporal memory**.
#[derive(Clone, Debug)]
pub struct MultiAreaOnlineLearner {
    pub learner: MultiAreaLearner,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    leak: f32,
    threshold: f32,
    conn_ih: Csr,
    w_ih: Vec<f32>,
    feedback_ih: Vec<f32>,
    conn_ho: Csr,
    w_ho: Vec<f32>,
    feedback_ho: Vec<f32>,
    v_hid: Vec<f32>,
    rate_in: Vec<f32>,
    rate_hid: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl MultiAreaOnlineLearner {
    /// Construct a deterministic [`MultiAreaOnlineLearner`] seeded with ChaCha12.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        eta: f32,
        eta_b: f32,
        lambda: f32,
        tau_e: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x4A17_A4EA);
        let conn_ih = build_bipartite_csr(n_in, n_hidden);
        let conn_ho = build_bipartite_csr(n_hidden, n_classes);
        let scale_ih = (1.0 / n_in as f32).sqrt();
        let scale_ho = (1.0 / n_hidden as f32).sqrt();

        let w_ih = (0..conn_ih.nnz())
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ih)
            .collect();
        let feedback_ih = (0..conn_ih.nnz())
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ih)
            .collect();
        let w_ho = (0..conn_ho.nnz())
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale_ho)
            .collect();
        let feedback_ho = vec![1.0f32; conn_ho.nnz()];

        let mut out = Self {
            learner: MultiAreaLearner::new(eta, eta_b, lambda, tau_e, seed),
            n_in,
            n_hidden,
            n_classes,
            leak: 0.85,
            threshold: 0.35,
            conn_ih,
            w_ih,
            feedback_ih,
            conn_ho,
            w_ho,
            feedback_ho,
            v_hid: vec![0.0; n_hidden],
            rate_in: vec![0.0; n_in],
            rate_hid: vec![0.0; n_hidden],
            peak_temporal_bytes: 0,
        };
        out.peak_temporal_bytes = out.step_state_bytes();
        out
    }

    fn forward_pass(&mut self, frames: &[Vec<f32>]) -> (Vec<f32>, f32, u64, u64, u64) {
        self.v_hid.fill(0.0);
        self.rate_in.fill(0.0);
        self.rate_hid.fill(0.0);
        let mut logits = vec![0.0f32; self.n_classes];
        let mut spikes = 0u64;
        let mut deliveries = 0u64;
        let mut cells = 0u64;
        let t_steps = frames.len().max(1) as f32;

        for frame in frames {
            let mut drive = vec![0.0f32; self.n_hidden];
            for (row, &x) in frame.iter().take(self.n_in).enumerate() {
                self.rate_in[row] += x / t_steps;
                if x == 0.0 {
                    continue;
                }
                spikes += 1;
                let start = self.conn_ih.row_ptr[row] as usize;
                let end = self.conn_ih.row_ptr[row + 1] as usize;
                deliveries += (end - start) as u64;
                for edge in start..end {
                    let col = self.conn_ih.col[edge] as usize;
                    drive[col] += x * self.w_ih[edge];
                }
            }
            for h in 0..self.n_hidden {
                let v = self.leak * self.v_hid[h] + drive[h];
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                self.v_hid[h] = if s > 0.0 { v - self.threshold } else { v };
                self.rate_hid[h] += s / t_steps;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += self.n_classes as u64;
                }
                cells += 1;
            }
            let step_bytes = self.step_state_bytes();
            if step_bytes > self.peak_temporal_bytes {
                self.peak_temporal_bytes = step_bytes;
            }
        }

        for h in 0..self.n_hidden {
            let act = self.rate_hid[h] + 0.05 * self.v_hid[h].tanh();
            let start = self.conn_ho.row_ptr[h] as usize;
            let end = self.conn_ho.row_ptr[h + 1] as usize;
            for edge in start..end {
                let c = self.conn_ho.col[edge] as usize;
                logits[c] += act * self.w_ho[edge];
            }
        }
        let sparsity = (self.rate_hid.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        (logits, sparsity, spikes, deliveries, cells)
    }
}

impl OnlineStepLearner for MultiAreaOnlineLearner {
    fn name(&self) -> &'static str {
        "binn-multi-area"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        (self.v_hid.len() + self.rate_in.len() + self.rate_hid.len()) * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
    }

    fn predict_and_observe(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome {
        let (logits, sparsity, spikes, deliveries, cells) = self.forward_pass(frames);
        let target = (label as usize).min(self.n_classes - 1);
        let (probs, loss, predicted) = softmax_cross_entropy(&logits, target);

        // Class-level signed credit signal for readout CSR update via MultiAreaLearner.
        let mut post_err = vec![0.0f32; self.n_classes];
        for (c, &p) in probs.iter().enumerate().take(self.n_classes) {
            post_err[c] = if c == target { 1.0 - p } else { -p };
        }
        self.learner.update_inter_area_weights(
            &self.conn_ho,
            &mut self.w_ho,
            &self.feedback_ho,
            1.0,
            &self.rate_hid,
            &post_err,
        );
        // Scalar reward prediction error for inter-area hidden feedback alignment.
        let rpe = if predicted == target as u32 {
            1.0 - probs[target]
        } else {
            -(1.0 - probs[target])
        };
        self.learner.update_inter_area_feedback(
            &self.conn_ih,
            &mut self.feedback_ih,
            rpe,
            &self.rate_in,
            &self.rate_hid,
        );
        self.learner.update_inter_area_weights(
            &self.conn_ih,
            &mut self.w_ih,
            &self.feedback_ih,
            rpe,
            &self.rate_in,
            &self.rate_hid,
        );
        for w in self.w_ih.iter_mut().chain(self.w_ho.iter_mut()) {
            *w = w.clamp(-4.0, 4.0);
        }

        let mut state_fingerprint = self.rate_hid.clone();
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates: (self.conn_ih.nnz() + self.conn_ho.nnz()) as u64,
        }
    }

    fn predict_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome {
        let (logits, sparsity, spikes, deliveries, cells) = self.forward_pass(frames);
        let predicted = argmax_u32(&logits);
        let mut state_fingerprint = self.rate_hid.clone();
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss: 0.0,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates: 0,
        }
    }
}

impl EpisodicLearner for MultiAreaOnlineLearner {
    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome {
        assert!(n_way <= self.n_classes && n_way >= 2);
        let saved_w_ih = self.w_ih.clone();
        let saved_fb_ih = self.feedback_ih.clone();
        let saved_w_ho = self.w_ho.clone();
        self.w_ho.fill(0.0);

        let mut source_spikes = 0u64;
        let mut synaptic_deliveries = 0u64;
        let mut cell_updates = 0u64;
        let mut plasticity_updates = 0u64;
        let mut sparsity_sum = 0.0f32;
        let mut sparsity_count = 0usize;

        for &(frames, label) in support {
            let out = self.predict_and_observe(frames, label);
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            plasticity_updates += out.plasticity_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_count += 1;
        }

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_truths = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        let mut loss_sum = 0.0f32;

        for &(frames, label) in query {
            let out = self.predict_only(frames);
            let slice = &out.logits[..n_way];
            let target = (label as usize).min(n_way - 1);
            let (_, loss, pred) = softmax_cross_entropy(slice, target);
            query_predictions.push(pred);
            query_truths.push(label);
            query_states.push(out.state_fingerprint);
            loss_sum += loss;
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_count += 1;
        }

        self.w_ih = saved_w_ih;
        self.feedback_ih = saved_fb_ih;
        self.w_ho = saved_w_ho;

        EpisodeOutcome {
            query_predictions,
            query_truths,
            query_states,
            mean_loss: if query.is_empty() {
                0.0
            } else {
                loss_sum / query.len() as f32
            },
            activity_sparsity: if sparsity_count == 0 {
                0.0
            } else {
                sparsity_sum / sparsity_count as f32
            },
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes,
            synaptic_deliveries,
            cell_updates,
            plasticity_updates,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_frames(n_in: usize, t_steps: usize, class: u32) -> Vec<Vec<f32>> {
        (0..t_steps)
            .map(|_| {
                let mut row = vec![0.05f32; n_in];
                row[(class as usize) % n_in] = 0.95;
                row
            })
            .collect()
    }

    #[test]
    fn three_factor_and_multi_area_maintain_constant_o1_temporal_memory() {
        let mut tf = ThreeFactorOnlineLearner::new(8, 16, 4, 0.05, 1e-4, 8.0, 42);
        let mut ma = MultiAreaOnlineLearner::new(8, 16, 4, 0.05, 0.01, 1e-4, 8.0, 42);

        let short_frames = synthetic_frames(8, 4, 0);
        let long_frames = synthetic_frames(8, 128, 1);

        let tf_short = tf.predict_and_observe(&short_frames, 0);
        let tf_long = tf.predict_and_observe(&long_frames, 1);
        assert_eq!(tf_short.peak_temporal_bytes, tf_long.peak_temporal_bytes);
        assert_eq!(tf_long.peak_temporal_bytes, tf.step_state_bytes());

        let ma_short = ma.predict_and_observe(&short_frames, 0);
        let ma_long = ma.predict_and_observe(&long_frames, 1);
        assert_eq!(ma_short.peak_temporal_bytes, ma_long.peak_temporal_bytes);
        assert_eq!(ma_long.peak_temporal_bytes, ma.step_state_bytes());
    }
}
