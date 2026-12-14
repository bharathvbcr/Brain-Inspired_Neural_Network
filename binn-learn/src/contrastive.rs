//! Spiking contrastive wake-sleep and Traces Propagation learning rules.
//!
//! Strictly local event-driven synapse updates:
//! - Positive (wake) phase: `+eta * e * M_pos - lambda * w`
//! - Negative (sleep / corrupted) phase: `-eta * e * M_neg - lambda * w`
//!
//! Zero autograd graphs, zero dense matmuls (GC1), zero unsafe (GC6).

use crate::eligibility::{self, decay, Eligibility};
use binn_core::time::Tick;
use binn_core::{Csc, Csr, Rng};
use binn_engine::{CellId, Engine, Synapse, Synapses};

/// Contrastive wake-sleep learner:
/// - Wake phase: Hebbian update (+eta * e * M)
/// - Sleep phase: Anti-Hebbian update (-eta * e * M)
#[derive(Clone, Debug)]
pub struct ContrastiveWakeSleepLearner {
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
}

impl ContrastiveWakeSleepLearner {
    pub fn new(eta: f32, lambda: f32, tau_e: f32) -> Self {
        assert!(eta > 0.0);
        assert!(tau_e > 0.0);
        Self { eta, lambda, tau_e }
    }

    pub fn update_wake(&self, syn: &mut Synapse, modulator: f32, t: Tick) {
        let dt = (t - syn.last_elig_update) as f32;
        syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        syn.last_elig_update = t;
        let dw = self.eta * syn.eligibility * modulator - self.lambda * syn.weight;
        syn.weight += dw;
    }

    pub fn update_sleep(&self, syn: &mut Synapse, modulator: f32, t: Tick) {
        let dt = (t - syn.last_elig_update) as f32;
        syn.eligibility = decay(syn.eligibility, dt, self.tau_e);
        syn.last_elig_update = t;
        // Anti-Hebbian update during sleep phase
        let dw = -self.eta * syn.eligibility * modulator - self.lambda * syn.weight;
        syn.weight += dw;
    }
}

/// Phase of a two-phase contrastive trace update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContrastivePhase {
    Positive,
    Negative,
}

/// Strategy used to construct deterministic negative traces without privileged labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NegativeSampleStrategy {
    /// Corrupt one deterministically chosen operation in the sequence.
    CorruptedOperation,
    /// Pair the sequence with a deterministically mismatched terminal label.
    MismatchedTerminalLabel,
}

/// Diagnostics returned by a single contrastive trace phase update.
#[derive(Clone, Debug, PartialEq)]
pub struct ContrastiveStepStats {
    pub phase: ContrastivePhase,
    pub updated_edges: usize,
    pub eligible_edges: usize,
    pub total_edges: usize,
    pub layer_error_norms: Vec<f32>,
}

impl ContrastiveStepStats {
    pub fn eligible_edge_fraction(&self) -> f32 {
        if self.total_edges == 0 {
            0.0
        } else {
            self.eligible_edges as f32 / self.total_edges as f32
        }
    }
}

/// Event-driven contrastive Traces Propagation learner extending
/// [`ContrastiveWakeSleepLearner`].
///
/// Consumes spikes emitted by [`Engine`] to accumulate STDP eligibility traces
/// on CSR synapses, then applies local wake (`+eta * e * M_pos`) and sleep
/// (`-eta * e * M_neg`) updates per layer without backpropagation or privileged
/// intermediate state labels.
#[derive(Clone, Debug)]
pub struct ContrastiveTracesLearner {
    pub base: ContrastiveWakeSleepLearner,
    pub weight_limit: f32,
    spike_cursor: usize,
    last_spike: Vec<Option<Tick>>,
}

impl ContrastiveTracesLearner {
    pub fn new(eta: f32, lambda: f32, tau_e: f32, weight_limit: f32) -> Self {
        assert!(
            weight_limit > 0.0 && weight_limit.is_finite(),
            "weight_limit must be finite and positive"
        );
        Self {
            base: ContrastiveWakeSleepLearner::new(eta, lambda, tau_e),
            weight_limit,
            spike_cursor: 0,
            last_spike: Vec::new(),
        }
    }

    /// Clear trial-local nearest-neighbor STDP pairing state.
    pub fn reset_pairing_state(&mut self) {
        self.last_spike.fill(None);
    }

    /// Consume any engine spikes since the last observation and accumulate STDP
    /// eligibility traces on CSR synapses.
    pub fn observe_spikes(&mut self, engine: &mut Engine) {
        let n_cells = engine.num_cells();
        if self.last_spike.len() < n_cells {
            self.last_spike.resize(n_cells, None);
        }
        let elig = Eligibility::new(self.base.tau_e);
        let (spike_log, conn, conn_rev, syn) = engine.spikes_and_topology_with_syn_mut();
        let spikes = spike_log.as_slice();
        if self.spike_cursor > spikes.len() {
            self.spike_cursor = 0;
        }
        let tail = &spikes[self.spike_cursor..];
        self.spike_cursor = spikes.len();
        if tail.windows(2).all(|w| w[0].t <= w[1].t) {
            for sp in tail {
                accumulate_spike_stdp(
                    syn,
                    conn,
                    conn_rev,
                    &mut self.last_spike,
                    &elig,
                    sp.cell,
                    sp.t,
                );
            }
            return;
        }
        let mut sorted: Vec<(CellId, Tick)> = tail.iter().map(|sp| (sp.cell, sp.t)).collect();
        sorted.sort_by_key(|&(_, t)| t);
        for (cell, t) in sorted {
            accumulate_spike_stdp(syn, conn, conn_rev, &mut self.last_spike, &elig, cell, t);
        }
    }

    /// Apply positive (wake) phase update `+eta * e * M_pos - lambda * w`
    /// locally to every eligible synapse.
    pub fn apply_positive_phase(
        &mut self,
        engine: &mut Engine,
        layer_modulators: &[f32],
        post_cell_to_layer: &[usize],
    ) -> ContrastiveStepStats {
        self.apply_phase(
            engine,
            ContrastivePhase::Positive,
            layer_modulators,
            post_cell_to_layer,
        )
    }

    /// Apply negative (sleep) phase update `-eta * e * M_neg - lambda * w`
    /// locally to every eligible synapse.
    pub fn apply_negative_phase(
        &mut self,
        engine: &mut Engine,
        layer_modulators: &[f32],
        post_cell_to_layer: &[usize],
    ) -> ContrastiveStepStats {
        self.apply_phase(
            engine,
            ContrastivePhase::Negative,
            layer_modulators,
            post_cell_to_layer,
        )
    }

    fn apply_phase(
        &mut self,
        engine: &mut Engine,
        phase: ContrastivePhase,
        layer_modulators: &[f32],
        post_cell_to_layer: &[usize],
    ) -> ContrastiveStepStats {
        self.observe_spikes(engine);
        let now = engine.time();
        let posts = &engine.conn.col;
        let edge_w = &mut engine.edge_w;
        let total_edges = edge_w.len();
        let n_layers = layer_modulators.len().max(1);
        let mut layer_sq_norm = vec![0.0f64; n_layers];
        let mut eligible_edges = 0usize;
        let mut updated_edges = 0usize;
        let weight_limit = self.weight_limit;
        let base = &self.base;

        engine.syn.apply_all_weights(|edge_idx, syn| {
            let post = posts[edge_idx] as usize;
            let layer = post_cell_to_layer.get(post).copied().unwrap_or(0);
            let modulator = layer_modulators.get(layer).copied().unwrap_or(0.0);
            if syn.eligibility.abs() <= 1e-8 {
                if edge_w[edge_idx].to_bits() != syn.weight.to_bits() {
                    edge_w[edge_idx] = syn.weight;
                }
                return;
            }
            eligible_edges += 1;
            let before = syn.weight;
            match phase {
                ContrastivePhase::Positive => base.update_wake(syn, modulator, now),
                ContrastivePhase::Negative => base.update_sleep(syn, modulator, now),
            }
            syn.weight = syn.weight.clamp(-weight_limit, weight_limit);
            let delta = syn.weight - before;
            if delta.abs() > 0.0 {
                updated_edges += 1;
                if layer < layer_sq_norm.len() {
                    let local_err = f64::from(syn.eligibility * modulator);
                    layer_sq_norm[layer] += local_err * local_err;
                }
            }
            edge_w[edge_idx] = syn.weight;
        });

        let layer_error_norms = layer_sq_norm
            .into_iter()
            .map(|sq| sq.sqrt() as f32)
            .collect();

        ContrastiveStepStats {
            phase,
            updated_edges,
            eligible_edges,
            total_edges,
            layer_error_norms,
        }
    }

    /// Deterministically construct a negative sample by corrupting one operation
    /// or selecting a mismatched terminal label.
    pub fn corrupt_example(
        operations: &[usize],
        target: usize,
        n_states: usize,
        n_operations: usize,
        strategy: NegativeSampleStrategy,
        rng: &mut Rng,
    ) -> (Vec<usize>, usize) {
        let mut neg_ops = operations.to_vec();
        let mut neg_target = target;
        match strategy {
            NegativeSampleStrategy::CorruptedOperation => {
                if !neg_ops.is_empty() && n_operations > 1 {
                    let pos = (rng.next_u64() as usize) % neg_ops.len();
                    let shift = 1 + ((rng.next_u64() as usize) % (n_operations - 1));
                    neg_ops[pos] = (neg_ops[pos] + shift) % n_operations;
                }
            }
            NegativeSampleStrategy::MismatchedTerminalLabel => {
                if n_states > 1 {
                    let shift = 1 + ((rng.next_u64() as usize) % (n_states - 1));
                    neg_target = (target + shift) % n_states;
                }
            }
        }
        (neg_ops, neg_target)
    }
}

fn accumulate_spike_stdp(
    syn: &mut Synapses,
    conn: &Csr,
    conn_rev: &Csc,
    last_spike: &mut [Option<Tick>],
    elig: &Eligibility,
    cell: CellId,
    t: Tick,
) {
    let c = cell as usize;
    // Presynaptic spike: STDP on outgoing CSR edges (pre -> post).
    if c < conn.nrows() {
        let start = conn.row_ptr[c] as usize;
        let end = conn.row_ptr[c + 1] as usize;
        for (edge_idx, &post_id) in conn.col.iter().enumerate().take(end).skip(start) {
            let post = post_id as usize;
            if let Some(t_post) = last_spike[post] {
                let s = syn.touch_elig(edge_idx);
                elig.decay_to(s, t);
                s.eligibility += eligibility::stdp(t_post as f32 - t as f32);
            } else if syn.is_elig_dirty(edge_idx) {
                let s = syn.touch_elig(edge_idx);
                elig.decay_to(s, t);
            } else {
                syn.stamp_clean_elig_time(edge_idx, t);
            }
        }
    }
    // Postsynaptic spike: STDP on incoming CSC edges (pre -> cell).
    if c < conn_rev.ncols() {
        for (pre, edge) in conn_rev.incoming(c) {
            let edge_idx = edge as usize;
            if let Some(t_pre) = last_spike[pre as usize] {
                let s = syn.touch_elig(edge_idx);
                elig.decay_to(s, t);
                s.eligibility += eligibility::stdp(t as f32 - t_pre as f32);
            } else if syn.is_elig_dirty(edge_idx) {
                let s = syn.touch_elig(edge_idx);
                elig.decay_to(s, t);
            } else {
                syn.stamp_clean_elig_time(edge_idx, t);
            }
        }
    }
    last_spike[c] = Some(t);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_contrastive_wake_sleep() {
        let learner = ContrastiveWakeSleepLearner::new(0.1, 0.0, 20.0);
        let mut syn = Synapse::new(1.0, 1);
        syn.eligibility = 0.5;
        syn.last_elig_update = 0;
        learner.update_wake(&mut syn, 1.0, 0);
        assert!((syn.weight - 1.05).abs() < 1e-5);
        learner.update_sleep(&mut syn, 1.0, 0);
        assert!((syn.weight - 1.00).abs() < 1e-5);
    }

    #[test]
    fn contrastive_traces_wake_and_sleep_cancel_when_modulators_equal() {
        let conn = Csr::from_adjacency(&[vec![1], vec![]]);
        let mut engine = Engine::with_cells(2);
        engine.set_connectivity(conn, vec![0.5]);
        let mut learner = ContrastiveTracesLearner::new(0.1, 0.0, 40.0, 4.0);
        engine.force_spike(0, 1);
        engine.force_spike(1, 2);
        let _ = engine.step_until(3);
        let pos = learner.apply_positive_phase(&mut engine, &[1.0], &[0, 0]);
        assert_eq!(pos.phase, ContrastivePhase::Positive);
        assert_eq!(pos.eligible_edges, 1);
        assert_eq!(pos.updated_edges, 1);
        assert!(engine.edge_w[0] > 0.5);

        let neg = learner.apply_negative_phase(&mut engine, &[1.0], &[0, 0]);
        assert_eq!(neg.phase, ContrastivePhase::Negative);
        assert!((engine.edge_w[0] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn negative_sample_corruption_is_deterministic_and_distinct() {
        let ops = vec![0, 1, 0, 1];
        let mut rng_a = Rng::new(12345);
        let mut rng_b = Rng::new(12345);
        let (neg_ops_a, tgt_a) = ContrastiveTracesLearner::corrupt_example(
            &ops,
            2,
            4,
            2,
            NegativeSampleStrategy::CorruptedOperation,
            &mut rng_a,
        );
        let (neg_ops_b, tgt_b) = ContrastiveTracesLearner::corrupt_example(
            &ops,
            2,
            4,
            2,
            NegativeSampleStrategy::CorruptedOperation,
            &mut rng_b,
        );
        assert_eq!(neg_ops_a, neg_ops_b);
        assert_eq!(tgt_a, tgt_b);
        assert_ne!(neg_ops_a, ops);

        let (_, mis_tgt) = ContrastiveTracesLearner::corrupt_example(
            &ops,
            2,
            4,
            2,
            NegativeSampleStrategy::MismatchedTerminalLabel,
            &mut rng_a,
        );
        assert_ne!(mis_tgt, 2);
    }
}
