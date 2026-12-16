//! Local, budgeted synaptic pruning (U22).
//!
//! Strategies use only synapse-local state: weight magnitude, last eligibility
//! touch, decayed eligibility magnitude at `engine.time()`, or a seeded random
//! control. Pruning physically removes selected edges by compacting CSR, CSC,
//! `edge_w`, and `syn` in lockstep so pruned synapses never receive STDP or
//! regrow under subsequent plasticity updates.

use binn_core::Rng;
use binn_engine::Engine;

use crate::eligibility;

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

/// Physically prune and compact exactly the requested fraction of currently
/// active synapses.
///
/// When `strategy == PruningStrategy::Eligibility` and `tau_e` is `Some(tau)`,
/// each candidate's lazy eligibility trace is decayed to `engine.time()` before
/// ranking so stale traces are not over-valued relative to fresh traces.
pub fn prune(
    engine: &mut Engine,
    strategy: PruningStrategy,
    target_sparsity: f32,
    seed: u64,
    tau_e: Option<f32>,
) -> PruneReport {
    assert!(
        target_sparsity.is_finite() && (0.0..=1.0).contains(&target_sparsity),
        "target_sparsity must be in [0, 1]"
    );
    if let Some(tau) = tau_e {
        assert!(
            tau.is_finite() && tau > 0.0,
            "tau_e must be finite and positive (got {tau})"
        );
    }
    assert_eq!(engine.edge_w.len(), engine.syn.len());
    assert_eq!(engine.conn.nnz(), engine.edge_w.len());

    engine.syn.flush_elig_floor_tick();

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
            candidates.sort_by_key(|&i| {
                (
                    engine.syn.get(i).expect("aligned synapse").last_elig_update,
                    i,
                )
            });
        }
        PruningStrategy::Eligibility => {
            let now = engine.time();
            let mut scored: Vec<(usize, f32)> = candidates
                .iter()
                .map(|&i| {
                    let syn = engine.syn.get(i).expect("aligned synapse");
                    let score = match tau_e {
                        Some(tau) => {
                            let dt = now.saturating_sub(syn.last_elig_update) as f32;
                            eligibility::decay(syn.eligibility, dt, tau).abs()
                        }
                        None => syn.eligibility.abs(),
                    };
                    (i, score)
                })
                .collect();
            scored.sort_by(|&(ia, sa), &(ib, sb)| {
                sa.partial_cmp(&sb)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| ia.cmp(&ib))
            });
            candidates = scored.into_iter().map(|(i, _)| i).collect();
        }
        PruningStrategy::Random => {
            let mut rng = Rng::new(seed ^ 0xA11C_E5E0_0000_0001);
            for i in 0..candidates.len() {
                let j = i + rng.gen_index(candidates.len() - i);
                candidates.swap(i, j);
            }
        }
    }

    let mut keep = vec![true; engine.edge_w.len()];
    for &index in candidates.iter().take(requested) {
        keep[index] = false;
    }
    engine.compact_edges(&keep);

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
            let report = prune(&mut engine, strategy, 0.5, 7, Some(30.0));
            assert_eq!(report.active_before, 8);
            assert_eq!(report.pruned, 4);
            assert_eq!(report.active_after, 4);
            assert_eq!(engine.conn.nnz(), 4);
            assert_eq!(engine.conn_rev.nnz(), 4);
            assert_eq!(engine.edge_w.len(), 4);
            assert_eq!(engine.syn.len(), 4);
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
        prune(&mut engine, PruningStrategy::Magnitude, 0.25, 0, None);
        assert_eq!(engine.conn.nnz(), 6);
        assert_eq!(engine.conn_rev.nnz(), 6);
        assert_eq!(engine.edge_w, vec![0.8, 0.4, 0.7, 0.6, 0.3, 0.9]);
    }

    #[test]
    fn random_control_is_seeded() {
        let mut a = engine();
        let mut b = engine();
        prune(&mut a, PruningStrategy::Random, 0.5, 99, None);
        prune(&mut b, PruningStrategy::Random, 0.5, 99, None);
        assert_eq!(a.edge_w, b.edge_w);
        assert_eq!(a.conn, b.conn);
        assert_eq!(a.conn_rev, b.conn_rev);
    }

    #[test]
    fn eligibility_pruning_decays_stale_traces_to_engine_time() {
        let conn = Csr::from_adjacency(&[vec![1, 2], vec![], vec![]]);
        let mut eng = Engine::with_cells(3);
        eng.set_connectivity(conn, vec![0.5, 0.9]);
        // Edge 0 has a larger raw eligibility (1.0), but it is stale (t=0).
        // Edge 1 has a smaller raw eligibility (0.2), but it is fresh (t=100).
        // At engine.time() == 100 with tau_e = 10.0:
        //   edge 0 decayed = 1.0 * exp(-10) ≈ 4.5e-5
        //   edge 1 decayed = 0.2 * exp(0)   = 0.2
        // So edge 0 must be pruned and edge 1 (weight 0.9) must survive.
        {
            let syns = eng.syn.as_mut_slice();
            syns[0].eligibility = 1.0;
            syns[0].last_elig_update = 0;
            syns[1].eligibility = 0.2;
            syns[1].last_elig_update = 100;
        }
        eng.step_until(100);

        let report = prune(&mut eng, PruningStrategy::Eligibility, 0.5, 0, Some(10.0));
        assert_eq!(report.pruned, 1);
        assert_eq!(report.active_after, 1);
        assert_eq!(eng.conn.nnz(), 1);
        assert_eq!(eng.conn_rev.nnz(), 1);
        assert_eq!(eng.conn.row_cols(0), &[2]);
        assert_eq!(eng.edge_w, vec![0.9]);
    }

    #[test]
    fn full_sparsity_prune_produces_empty_compacted_topology() {
        let mut eng = engine();
        let report = prune(&mut eng, PruningStrategy::Magnitude, 1.0, 0, Some(20.0));
        assert_eq!(report.active_before, 8);
        assert_eq!(report.pruned, 8);
        assert_eq!(report.active_after, 0);
        assert_eq!(report.realized_sparsity, 1.0);
        assert_eq!(eng.conn.nrows(), eng.num_cells());
        assert_eq!(eng.conn.nnz(), 0);
        assert_eq!(eng.conn_rev.nnz(), 0);
        assert!(eng.edge_w.is_empty());
        assert!(eng.syn.is_empty());
        assert_eq!(eng.syn.uniform_delay(), None);
        assert_eq!(eng.syn.max_delay(), 0);
    }
}
