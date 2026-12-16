//! Local, budgeted synaptic pruning (U22).
//!
//! Strategies use only synapse-local state: weight magnitude, last eligibility
//! touch, eligibility magnitude, or a seeded random control. Pruning preserves
//! topology/index stability by zeroing weights in both engine views; this keeps
//! CSR/CSC edge identities reproducible for matched-sparsity ablations.

use binn_core::{Rng, Tick};
use binn_engine::Engine;

/// Preregistered local pruning rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruningStrategy {
    /// Remove the smallest absolute weights first.
    Magnitude,
    /// Remove the least recently eligibility-touched synapses first.
    Age,
    /// Remove the smallest absolute eligibility traces first.
    Eligibility,
    /// Seeded matched-sparsity negative control.
    Random,
}

impl PruningStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Magnitude => "magnitude",
            Self::Age => "age",
            Self::Eligibility => "eligibility",
            Self::Random => "random",
        }
    }
}

/// Result of one exact-budget pruning operation.
#[derive(Clone, Debug, PartialEq)]
pub struct PruneReport {
    pub strategy: PruningStrategy,
    pub requested_sparsity: f32,
    pub active_before: usize,
    pub pruned: usize,
    pub active_after: usize,
    pub realized_sparsity: f32,
}

/// Zero exactly the requested fraction of currently active synapses.
pub fn prune(
    engine: &mut Engine,
    strategy: PruningStrategy,
    target_sparsity: f32,
    seed: u64,
) -> PruneReport {
    let (candidates, active_before, requested) =
        select_prune_candidates(engine, strategy, target_sparsity, seed);

    for &index in candidates.iter().take(requested) {
        engine.edge_w[index] = 0.0;
        engine.syn.set_weight_keeping_delay(index, 0.0);
        engine.syn.touch_elig(index).eligibility = 0.0;
    }
    let active_after = active_before - requested;
    PruneReport {
        strategy,
        requested_sparsity: target_sparsity,
        active_before,
        pruned: requested,
        active_after,
        realized_sparsity: if active_before == 0 {
            0.0
        } else {
            requested as f32 / active_before as f32
        },
    }
}

fn select_prune_candidates(
    engine: &mut Engine,
    strategy: PruningStrategy,
    target_sparsity: f32,
    seed: u64,
) -> (Vec<usize>, usize, usize) {
    assert!(
        target_sparsity.is_finite() && (0.0..=1.0).contains(&target_sparsity),
        "target_sparsity must be in [0, 1]"
    );
    assert_eq!(engine.edge_w.len(), engine.syn.len());
    let mut candidates: Vec<usize> = engine
        .edge_w
        .iter()
        .enumerate()
        .filter_map(|(i, &weight)| (weight != 0.0).then_some(i))
        .collect();
    let active_before = candidates.len();
    let requested = ((active_before as f64) * target_sparsity as f64).round() as usize;
    let requested = requested.min(active_before);

    match strategy {
        PruningStrategy::Magnitude => candidates.sort_by(|&a, &b| {
            engine.edge_w[a]
                .abs()
                .partial_cmp(&engine.edge_w[b].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        }),
        PruningStrategy::Age => {
            engine.syn.flush_elig_floor_tick();
            candidates.sort_by_key(|&i| {
                (
                    engine.syn.get(i).expect("aligned synapse").last_elig_update,
                    i,
                )
            });
        }
        PruningStrategy::Eligibility => candidates.sort_by(|&a, &b| {
            let ea = engine
                .syn
                .get(a)
                .expect("aligned synapse")
                .eligibility
                .abs();
            let eb = engine
                .syn
                .get(b)
                .expect("aligned synapse")
                .eligibility
                .abs();
            ea.partial_cmp(&eb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        }),
        PruningStrategy::Random => {
            let mut rng = Rng::new(seed ^ 0xA11C_E5E0_0000_0001);
            for i in 0..candidates.len() {
                let j = i + rng.gen_index(candidates.len() - i);
                candidates.swap(i, j);
            }
        }
    }
    (candidates, active_before, requested)
}

/// Synapse-local pre-post causal arrival-time statistics for budgeted structural
/// delay rewiring (GC1: uses only local spike timing and broadcast modulator).
#[derive(Clone, Debug)]
pub struct LocalDelayStats {
    mean_lag: Vec<f32>,
    observations: Vec<u32>,
    last_pre_spike: Vec<Option<Tick>>,
    spike_cursor: usize,
    max_delay: Tick,
    ema_alpha: f32,
}

impl LocalDelayStats {
    /// Allocate zeroed statistics aligned to `n_cells` and `nnz` CSR edges.
    pub fn new(n_cells: usize, nnz: usize, max_delay: Tick) -> Self {
        assert!(max_delay >= 1, "max_delay must be >= 1");
        Self {
            mean_lag: vec![0.0; nnz],
            observations: vec![0; nnz],
            last_pre_spike: vec![None; n_cells],
            spike_cursor: 0,
            max_delay,
            ema_alpha: 0.25,
        }
    }

    /// Maximum causal lag tracked (ticks, `>= 1`).
    #[inline]
    pub fn max_delay(&self) -> Tick {
        self.max_delay
    }

    /// Number of local causal pre-post lag observations recorded for `edge`.
    #[inline]
    pub fn observations(&self, edge: usize) -> u32 {
        self.observations[edge]
    }

    /// Estimated causal pre-post lag for `edge`, or `None` if unobserved.
    #[inline]
    pub fn estimated_delay(&self, edge: usize) -> Option<f32> {
        (self.observations[edge] > 0).then_some(self.mean_lag[edge])
    }

    /// Reset per-trial spike cursor and last-spike timestamps while retaining
    /// accumulated per-edge arrival-time statistics across trials.
    pub fn reset_trial_cursor(&mut self) {
        self.last_pre_spike.fill(None);
        self.spike_cursor = 0;
    }

    /// Observe new spikes in `engine.spikes()` and update per-edge causal lag
    /// statistics for edges whose presynaptic cell spiked `1..=max_delay` ticks
    /// before the postsynaptic cell.
    ///
    /// Uses only local spike timing and a scalar broadcast `modulator` (`GC1`).
    /// When `modulator <= 0.0`, spike cursors advance without reinforcing lags.
    pub fn observe_spikes(&mut self, engine: &Engine, modulator: f32) {
        self.observe_spikes_for_post_range(engine, modulator, 0, engine.num_cells());
    }

    /// Like [`Self::observe_spikes`], restricting reinforcement to postsynaptic
    /// cells in `post_start..post_end` (local postsynaptic modulator gating).
    pub fn observe_spikes_for_post_range(
        &mut self,
        engine: &Engine,
        modulator: f32,
        post_start: usize,
        post_end: usize,
    ) {
        assert!(modulator.is_finite(), "modulator must be finite");
        let n_cells = engine.num_cells();
        let nnz = engine.conn.nnz();
        if self.last_pre_spike.len() < n_cells {
            self.last_pre_spike.resize(n_cells, None);
        }
        if self.mean_lag.len() != nnz {
            self.mean_lag.resize(nnz, 0.0);
            self.observations.resize(nnz, 0);
        }

        let spikes = engine.spikes().as_slice();
        if self.spike_cursor > spikes.len() {
            self.spike_cursor = 0;
            self.last_pre_spike.fill(None);
        }
        let tail = &spikes[self.spike_cursor..];
        self.spike_cursor = spikes.len();

        let reinforce = modulator > 0.0;
        let alpha = (self.ema_alpha * modulator.clamp(0.1, 2.0)).clamp(0.05, 0.9);
        for sp in tail {
            let cell = sp.cell as usize;
            if reinforce && cell >= post_start && cell < post_end && cell < engine.conn_rev.ncols()
            {
                for (pre, edge_u32) in engine.conn_rev.incoming(cell) {
                    if let Some(t_pre) = self.last_pre_spike[pre as usize] {
                        if sp.t > t_pre {
                            let lag = sp.t - t_pre;
                            if lag >= 1 && lag <= self.max_delay {
                                let edge = edge_u32 as usize;
                                let lag_f = lag as f32;
                                if self.observations[edge] == 0 {
                                    self.mean_lag[edge] = lag_f;
                                } else {
                                    self.mean_lag[edge] += alpha * (lag_f - self.mean_lag[edge]);
                                }
                                self.observations[edge] = self.observations[edge].saturating_add(1);
                            }
                        }
                    }
                }
            }
            self.last_pre_spike[cell] = Some(sp.t);
        }
    }
}

/// Configuration for budgeted local structural delay rewiring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayRewireConfig {
    /// Pruning strategy used to identify weak edges to rewire.
    pub strategy: PruningStrategy,
    /// Fraction of currently active edges to prune and rewire in `[0, 1]`.
    pub prune_fraction: f32,
    /// Upper bound on sampled axonal delays (ticks, `>= 1`).
    pub max_delay: Tick,
    /// Initial weight assigned to rewired edges (must be finite).
    pub reinit_weight: f32,
    /// Deterministic exploration jitter radius around estimated lag (ticks).
    pub jitter_radius: Tick,
    /// Minimum causal lag observations required before using `LocalDelayStats`.
    pub min_observations: u32,
}

impl DelayRewireConfig {
    /// Construct a validated structural delay-rewiring configuration.
    pub fn new(prune_fraction: f32, max_delay: Tick, reinit_weight: f32) -> Self {
        assert!(
            prune_fraction.is_finite() && (0.0..=1.0).contains(&prune_fraction),
            "prune_fraction must be in [0, 1]"
        );
        assert!(max_delay >= 1, "max_delay must be >= 1");
        assert!(reinit_weight.is_finite(), "reinit_weight must be finite");
        Self {
            strategy: PruningStrategy::Magnitude,
            prune_fraction,
            max_delay,
            reinit_weight,
            jitter_radius: 1,
            min_observations: 1,
        }
    }
}

/// Summary of one budgeted structural delay-rewiring cycle.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayRewireReport {
    pub prune_report: PruneReport,
    pub rewired: usize,
    pub guided_by_stats: usize,
    pub nnz_before: usize,
    pub nnz_after: usize,
    pub mean_delay_before: f32,
    pub mean_delay_after: f32,
}

fn mean_edge_delay(delays: &[Tick]) -> f32 {
    if delays.is_empty() {
        return 0.0;
    }
    let sum: u64 = delays.iter().copied().sum();
    sum as f32 / delays.len() as f32
}

/// Prune weak edges under a fixed budget and replace their delays in-place from
/// local pre-post arrival-time statistics in `[1, config.max_delay]`.
///
/// Strictly preserves `engine.conn.nnz()` and `engine.conn_rev` alignment,
/// enforces `delay >= 1` on every edge, and keeps `Engine::edge_delay` and
/// `Synapses` synchronized.
pub fn rewire_pruned_delays(
    engine: &mut Engine,
    stats: &LocalDelayStats,
    config: &DelayRewireConfig,
    seed: u64,
) -> DelayRewireReport {
    assert!(config.max_delay >= 1, "max_delay must be >= 1");
    assert!(
        config.reinit_weight.is_finite(),
        "reinit_weight must be finite"
    );
    let nnz_before = engine.conn.nnz();
    assert_eq!(engine.edge_w.len(), nnz_before);
    assert_eq!(engine.edge_delay.len(), nnz_before);
    assert_eq!(engine.syn.len(), nnz_before);
    assert_eq!(engine.conn_rev.nnz(), nnz_before);

    let mean_delay_before = mean_edge_delay(&engine.edge_delay);
    let (candidates, active_before, requested) =
        select_prune_candidates(engine, config.strategy, config.prune_fraction, seed);

    let mut rng = Rng::new(seed ^ 0xD31A_7E01_0000_0001);
    let mut guided_by_stats = 0usize;
    let max_d = config.max_delay;
    let span = usize::try_from(max_d).expect("max_delay fits in usize");

    for &index in candidates.iter().take(requested) {
        let new_delay = if index < stats.observations.len()
            && stats.observations[index] >= config.min_observations
        {
            guided_by_stats += 1;
            let base = (stats.mean_lag[index].round() as i64).clamp(1, max_d as i64);
            let jitter = if config.jitter_radius > 0 {
                let r = config.jitter_radius as i64;
                let width = usize::try_from(2 * r + 1).expect("jitter span fits in usize");
                rng.gen_index(width) as i64 - r
            } else {
                0
            };
            (base + jitter).clamp(1, max_d as i64) as Tick
        } else {
            1 + rng.gen_index(span) as Tick
        };

        engine.set_delay(index, new_delay);
        engine.edge_w[index] = config.reinit_weight;
        engine
            .syn
            .set_weight_keeping_delay(index, config.reinit_weight);
        engine.syn.touch_elig(index).eligibility = 0.0;
    }

    let nnz_after = engine.conn.nnz();
    assert_eq!(
        nnz_after, nnz_before,
        "structural rewiring must preserve CSR nnz"
    );
    assert_eq!(
        engine.conn_rev.nnz(),
        nnz_before,
        "structural rewiring must keep conn_rev synchronized"
    );
    engine.debug_assert_delay_sync();

    let mean_delay_after = mean_edge_delay(&engine.edge_delay);
    let active_after = engine.edge_w.iter().filter(|&&w| w != 0.0).count();
    let prune_report = PruneReport {
        strategy: config.strategy,
        requested_sparsity: config.prune_fraction,
        active_before,
        pruned: requested,
        active_after,
        realized_sparsity: if active_before == 0 {
            0.0
        } else {
            requested as f32 / active_before as f32
        },
    };

    DelayRewireReport {
        prune_report,
        rewired: requested,
        guided_by_stats,
        nnz_before,
        nnz_after,
        mean_delay_before,
        mean_delay_after,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Csr;

    fn engine() -> Engine {
        let conn = Csr::from_adjacency(&[vec![1, 2, 3], vec![0, 2], vec![0, 1], vec![0]]);
        let weights = vec![0.8, 0.1, 0.4, 0.7, 0.2, 0.6, 0.3, 0.9];
        let mut engine = Engine::with_cells(4);
        engine.set_connectivity(conn, weights);
        for (i, synapse) in engine.syn.as_mut_slice().iter_mut().enumerate() {
            synapse.eligibility = i as f32 / 10.0;
            synapse.last_elig_update = i as u64;
        }
        engine
    }

    #[test]
    fn every_strategy_hits_the_same_exact_budget() {
        for strategy in [
            PruningStrategy::Magnitude,
            PruningStrategy::Age,
            PruningStrategy::Eligibility,
            PruningStrategy::Random,
        ] {
            let mut engine = engine();
            let report = prune(&mut engine, strategy, 0.5, 7);
            assert_eq!(report.active_before, 8);
            assert_eq!(report.pruned, 4);
            assert_eq!(report.active_after, 4);
            assert_eq!(
                engine
                    .edge_w
                    .iter()
                    .filter(|&&weight| weight != 0.0)
                    .count(),
                4
            );
            assert!(engine
                .edge_w
                .iter()
                .zip(engine.syn.as_slice())
                .all(|(edge, synapse)| *edge == synapse.weight));
        }
    }

    #[test]
    fn magnitude_removes_smallest_weights() {
        let mut engine = engine();
        prune(&mut engine, PruningStrategy::Magnitude, 0.25, 0);
        assert_eq!(engine.edge_w[1], 0.0);
        assert_eq!(engine.edge_w[4], 0.0);
    }

    #[test]
    fn random_control_is_seeded() {
        let mut a = engine();
        let mut b = engine();
        prune(&mut a, PruningStrategy::Random, 0.5, 99);
        prune(&mut b, PruningStrategy::Random, 0.5, 99);
        assert_eq!(a.edge_w, b.edge_w);
    }

    #[test]
    fn structural_delay_rewiring_preserves_nnz_sync_and_determinism() {
        let mut a = engine();
        let mut b = engine();
        let stats = LocalDelayStats::new(4, a.conn.nnz(), 12);
        let cfg = DelayRewireConfig::new(0.5, 12, 0.25);

        let ra = rewire_pruned_delays(&mut a, &stats, &cfg, 42);
        let rb = rewire_pruned_delays(&mut b, &stats, &cfg, 42);

        assert_eq!(ra, rb);
        assert_eq!(ra.nnz_before, 8);
        assert_eq!(ra.nnz_after, 8);
        assert_eq!(a.conn.nnz(), 8);
        assert_eq!(a.conn_rev.nnz(), 8);
        assert_eq!(a.edge_delay, b.edge_delay);
        assert_eq!(a.edge_w, b.edge_w);
        assert!(a.edge_delay.iter().all(|&d| (1..=12).contains(&d)));
        assert!(a
            .edge_delay
            .iter()
            .zip(a.syn.as_slice())
            .all(|(&d, s)| d == s.delay));
    }

    #[test]
    fn structural_delay_rewiring_improves_coincidence_detection_over_static_random_delays() {
        // Synthetic coincidence task:
        // 8 presynaptic sources fire with staggered offsets [0, 2, 4, 6, 8, 10, 12, 14]
        // so that only an aligned delay vector [16, 14, 12, 10, 8, 6, 4, 2] makes all
        // 8 spikes arrive simultaneously at post cell 8 at t = t0 + 16.
        let n_pre = 8usize;
        let post = n_pre as u32;
        let mut adj: Vec<Vec<u32>> = (0..n_pre).map(|_| vec![post]).collect();
        adj.push(Vec::new());
        let conn = Csr::from_adjacency(&adj);
        let nnz = conn.nnz();
        assert_eq!(nnz, n_pre);

        // Start both arms with identical misaligned random delays and sub-threshold weights.
        let mut init_rng = Rng::new(0xC01C_1DE0_0001);
        let init_delays: Vec<Tick> = (0..nnz)
            .map(|_| 1 + init_rng.gen_index(16) as Tick)
            .collect();
        let init_weights = vec![0.18f32; nnz];

        let mut static_eng = Engine::with_cells(n_pre + 1);
        static_eng.set_connectivity_with_delays(
            conn.clone(),
            init_weights.clone(),
            init_delays.clone(),
        );

        let mut rewired_eng = Engine::with_cells(n_pre + 1);
        rewired_eng.set_connectivity_with_delays(conn, init_weights, init_delays);

        let mut stats = LocalDelayStats::new(n_pre + 1, nnz, 20);
        let mut cfg = DelayRewireConfig::new(1.0, 20, 0.18);
        cfg.jitter_radius = 0;

        // Training trials: teacher forces post coincidence at t_base + 16 so local
        // pre-post arrival-time statistics observe the exact causal lags.
        for trial in 0..4u64 {
            rewired_eng.reset_state();
            stats.reset_trial_cursor();
            let t_base = 5;
            for pre in 0..n_pre {
                rewired_eng.force_spike(pre as u32, t_base + (pre as Tick) * 2);
            }
            rewired_eng.force_spike(post, t_base + 16);
            let _ = rewired_eng.step_until(t_base + 24);
            stats.observe_spikes(&rewired_eng, 1.0);
            if trial == 3 {
                let rep = rewire_pruned_delays(&mut rewired_eng, &stats, &cfg, 77);
                assert_eq!(rep.nnz_before, nnz);
                assert_eq!(rep.nnz_after, nnz);
                assert_eq!(rep.guided_by_stats, nnz);
            }
        }

        // Probe without teacher forcing: compare peak postsynaptic charge & firing.
        let probe = |eng: &mut Engine| -> (usize, f32) {
            eng.reset_state();
            let t_base = 5;
            for pre in 0..n_pre {
                eng.force_spike(pre as u32, t_base + (pre as Tick) * 2);
            }
            let log = eng.step_until(t_base + 30);
            let post_spikes = log.iter().filter(|s| s.cell == post).count();
            (post_spikes, eng.cell(post).v)
        };

        let (static_spikes, _) = probe(&mut static_eng);
        let (rewired_spikes, _) = probe(&mut rewired_eng);
        assert!(
            rewired_spikes > static_spikes,
            "rewired delays should drive coincidence firing (rewired={rewired_spikes}, static={static_spikes})"
        );
    }
}
