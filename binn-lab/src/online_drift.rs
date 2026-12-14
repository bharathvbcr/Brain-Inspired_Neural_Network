//! Production online local drift learner (`ThreeFactor` + `binn-areas` k-WTA).
//!
//! Strictly GC1 compliant: uses only [`binn_engine::Engine`], [`binn_areas::k_wta`],
//! and [`binn_learn::ThreeFactor`] with zero backpropagation or dense autograd.

use binn_areas::k_wta;
use binn_core::{Csr, Rng};
use binn_data::{Metrics, WorkCounters};
use binn_engine::Engine;
use binn_learn::{BaselineWorkCounters, MatchedShdSample, Modulators, ThreeFactor};

const LOCAL_DRIFT_INIT_SALT: u64 = 0x10CA_1D12_F700_0001;

/// Convert a baseline's [`BaselineWorkCounters`] into [`WorkCounters`] for
/// unified F5 work-vs-accuracy reporting in `binn-lab`.
#[inline]
pub fn baseline_to_work_counters(c: BaselineWorkCounters) -> WorkCounters {
    WorkCounters {
        source_spikes: c.source_spikes,
        synaptic_deliveries: c.synaptic_deliveries,
        cell_updates: c.cell_updates,
        plasticity_updates: c.plasticity_updates,
    }
}

/// Production event-driven k-WTA + ThreeFactor online learner for drift benchmarks.
pub struct OnlineLocalDriftLearner {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    k_winners: usize,
    n_params: usize,
    engine: Engine,
    learner: ThreeFactor,
    work: WorkCounters,
}

impl OnlineLocalDriftLearner {
    /// Build a sparse event-driven 3-population network (`input -> k-WTA hidden -> readout`).
    ///
    /// # Panics
    ///
    /// Panics if `n_in == 0`, `n_hidden == 0`, `n_classes < 2`, or `k_winners == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        k_winners: usize,
        eta: f32,
        lambda: f32,
        tau_e: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let k_winners = k_winners.clamp(1, n_hidden);
        let total_cells = n_in + n_hidden + n_classes;
        let mut engine = Engine::with_cells(total_cells);

        let mut rng = Rng::new(seed ^ LOCAL_DRIFT_INIT_SALT);
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); total_cells];
        let mut weights: Vec<f32> = Vec::new();

        // Input -> Hidden sparse projection (fan-out capped for O(1) sparse routing).
        let fan_out = n_hidden.min(8);
        for (i, row) in adj.iter_mut().enumerate().take(n_in) {
            let mut targets = Vec::with_capacity(fan_out);
            for offset in 0..fan_out {
                let h = (i.wrapping_mul(3) + offset + rng.gen_index(n_hidden)) % n_hidden;
                let dst = (n_in + h) as u32;
                if !targets.contains(&dst) {
                    targets.push(dst);
                }
            }
            targets.sort_unstable();
            for &dst in &targets {
                weights.push(0.4 + 0.4 * rng.next_f32());
                row.push(dst);
            }
        }

        // Hidden -> Readout projection.
        for h in 0..n_hidden {
            let src = n_in + h;
            for c in 0..n_classes {
                let dst = (n_in + n_hidden + c) as u32;
                adj[src].push(dst);
                weights.push(0.25 + 0.35 * rng.next_f32());
            }
        }

        let csr = Csr::from_adjacency(&adj);
        let n_params = csr.nnz();
        engine.set_connectivity(csr, weights);

        Self {
            n_in,
            n_hidden,
            n_classes,
            k_winners,
            n_params,
            engine,
            learner: ThreeFactor::new(eta, lambda, tau_e),
            work: WorkCounters::default(),
        }
    }

    /// Number of plastic synapses (`Csr::nnz`).
    #[inline]
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// Cumulative disjoint work counters.
    #[inline]
    pub fn work_counters(&self) -> WorkCounters {
        self.work
    }

    /// Prequential predict-then-update on a dense feature vector.
    ///
    /// Returns `(predicted_class, readout_scores, activity_sparsity)`.
    pub fn observe_dense(&mut self, features: &[f32], label: u32) -> (u32, Vec<f32>, f32) {
        assert_eq!(features.len(), self.n_in);
        assert!((label as usize) < self.n_classes);

        self.engine.reset_state();
        self.engine.reset_work();
        self.learner.reset_full_trial_state();

        for (i, &val) in features.iter().enumerate() {
            if val > 0.0 {
                self.engine.inject_weighted(i as u32, 0, 1, val * 2.5);
            }
        }
        self.engine.step_until(4);

        let (pred, scores, sparsity) = self.select_and_readout(5, 8);
        self.apply_local_three_factor(pred, label, 9);
        (pred, scores, sparsity)
    }

    /// Prequential predict-then-update on a sparse [`MatchedShdSample`].
    ///
    /// Returns `(predicted_class, readout_scores, activity_sparsity)`.
    pub fn observe_shd(&mut self, sample: &MatchedShdSample) -> (u32, Vec<f32>, f32) {
        assert!((sample.label as usize) < self.n_classes);

        self.engine.reset_state();
        self.engine.reset_work();
        self.learner.reset_full_trial_state();

        let max_frames = sample.frames.len().min(64);
        for (t, frame) in sample.frames.iter().take(max_frames).enumerate() {
            let tick = (t as u64) + 1;
            for &(ch, count) in frame {
                if count > 0.0 {
                    let mapped = ch % self.n_in;
                    self.engine
                        .inject_weighted(mapped as u32, 0, tick, (count * 1.5).min(6.0));
                }
            }
        }
        let hidden_tick = (max_frames as u64) + 2;
        self.engine.step_until(hidden_tick);

        let (pred, scores, sparsity) = self.select_and_readout(hidden_tick + 1, hidden_tick + 4);
        self.apply_local_three_factor(pred, sample.label, hidden_tick + 5);
        (pred, scores, sparsity)
    }

    fn select_and_readout(&mut self, inject_tick: u64, until_tick: u64) -> (u32, Vec<f32>, f32) {
        let mut hidden_scores: Vec<(u32, f32)> = Vec::with_capacity(self.n_hidden);
        for h in 0..self.n_hidden {
            let id = (self.n_in + h) as u32;
            hidden_scores.push((id, self.engine.cell(id).v));
        }
        let winners = k_wta(&hidden_scores, self.k_winners);
        let sparsity = Metrics::sparsity(winners.len(), self.n_hidden);

        for &w in &winners {
            self.engine.inject_weighted(w, 0, inject_tick, 2.5);
        }
        self.engine.step_until(until_tick);

        let mut scores = Vec::with_capacity(self.n_classes);
        for c in 0..self.n_classes {
            let id = (self.n_in + self.n_hidden + c) as u32;
            scores.push(self.engine.cell(id).v);
        }
        let pred = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        (pred, scores, sparsity)
    }

    fn apply_local_three_factor(&mut self, pred: u32, label: u32, cue_tick: u64) {
        let reward = if pred == label { 1.0_f32 } else { -1.0_f32 };
        let mut plast = self
            .learner
            .update_counted(&mut self.engine, Modulators::reward(reward));
        if pred != label {
            let target_id = (self.n_in + self.n_hidden + label as usize) as u32;
            self.engine.inject_weighted(target_id, 0, cue_tick, 3.0);
            self.engine.step_until(cue_tick + 1);
            plast = plast.saturating_add(
                self.learner
                    .update_counted(&mut self.engine, Modulators::reward(1.0)),
            );
        }
        let ew = self.engine.work();
        self.work.source_spikes += ew.source_spikes;
        self.work.synaptic_deliveries += ew.synaptic_deliveries;
        self.work.cell_updates += ew.cell_updates;
        self.work.plasticity_updates += plast;
    }
}
