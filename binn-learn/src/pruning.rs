//! Local, budgeted synaptic pruning (U22).
//!
//! Strategies use only synapse-local state: weight magnitude, last eligibility
//! touch, eligibility magnitude, or a seeded random control. Pruning preserves
//! topology/index stability by zeroing weights in both engine views; this keeps
//! CSR/CSC edge identities reproducible for matched-sparsity ablations.

use binn_core::Rng;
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

/// Zero and structurally prune exactly the requested fraction of currently
/// active synapses.
///
/// For [`PruningStrategy::Eligibility`], `tau_e` must be `Some(t)` with a
/// positive finite decay constant so lazy eligibility traces are evaluated at
/// `engine.time()` without mutating surviving synapses.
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
    assert_eq!(engine.edge_w.len(), engine.syn.len());
    let tau_e_for_elig = if strategy == PruningStrategy::Eligibility {
        match tau_e {
            Some(t) if t.is_finite() && t > 0.0 => Some(t),
            _ => panic!("PruningStrategy::Eligibility requires a positive finite tau_e"),
        }
    } else {
        None
    };

    let mut candidates: Vec<usize> = engine
        .edge_w
        .iter()
        .enumerate()
        .filter_map(|(i, &weight)| (!engine.syn.is_pruned(i) && weight != 0.0).then_some(i))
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
        PruningStrategy::Eligibility => {
            let tau = tau_e_for_elig.expect("validated positive finite tau_e");
            engine.syn.flush_elig_floor_tick();
            let now = engine.time();
            let mut scored: Vec<(usize, f32)> = candidates
                .iter()
                .map(|&i| {
                    let syn = engine.syn.get(i).expect("aligned synapse");
                    let dt = if now >= syn.last_elig_update {
                        (now - syn.last_elig_update) as f32
                    } else {
                        0.0
                    };
                    (i, crate::eligibility::decay(syn.eligibility, dt, tau).abs())
                })
                .collect();
            scored.sort_by(|&(a, ea), &(b, eb)| {
                ea.partial_cmp(&eb)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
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

    for &index in candidates.iter().take(requested) {
        engine.edge_w[index] = 0.0;
        engine.syn.mark_pruned(index);
        engine.syn.zero_pruned_synapse(index);
    }
    if requested > 0 {
        engine.syn.prune_dirty_elig_edges();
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
            let report = prune(&mut engine, strategy, 0.5, 7, Some(20.0));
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
            assert_eq!(
                (0..engine.syn.len())
                    .filter(|&i| engine.syn.is_pruned(i))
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
        assert_eq!(engine.edge_w[1], 0.0);
        assert_eq!(engine.edge_w[4], 0.0);
        assert!(engine.syn.is_pruned(1));
        assert!(engine.syn.is_pruned(4));
    }

    #[test]
    fn random_control_is_seeded() {
        let mut a = engine();
        let mut b = engine();
        prune(&mut a, PruningStrategy::Random, 0.5, 99, None);
        prune(&mut b, PruningStrategy::Random, 0.5, 99, None);
        assert_eq!(a.edge_w, b.edge_w);
    }

    #[test]
    fn eligibility_pruning_decays_stale_traces_without_mutating_survivors() {
        let conn = Csr::from_adjacency(&[vec![1, 2, 3], vec![0, 2], vec![0, 1], vec![0]]);
        let mut eng = Engine::with_cells(4);
        eng.set_connectivity(conn, vec![0.5; 8]);

        // Only 3 of 8 edges are dirty (<= 8 / 2) so sparse apply is active.
        // Edge 0: large raw eligibility (0.9) but very stale (tick 0).
        // Edge 1: smaller raw eligibility (0.3) but fresh (tick 95).
        // Edge 2: medium raw eligibility (0.5) and fresh (tick 95).
        // Edges 3..8 have 0.0 eligibility (will be pruned first at 0.0).
        // Prune 6 of 8 (0.75): edges 3..8 (five zeros) + edge 0 (stale 0.9 -> ~4e-5)
        // must be pruned, while fresh edges 1 and 2 survive.
        {
            let s0 = eng.syn.touch_elig(0);
            s0.eligibility = 0.9;
            s0.elig_fast = 0.9;
            s0.elig_slow = 0.9;
            s0.last_elig_update = 0;

            let s1 = eng.syn.touch_elig(1);
            s1.eligibility = 0.3;
            s1.last_elig_update = 95;

            let s2 = eng.syn.touch_elig(2);
            s2.eligibility = 0.5;
            s2.last_elig_update = 95;
        }
        eng.step_until(100);
        assert!(eng.syn.can_sparse_apply_weights());

        // With tau_e = 10.0 at t = 100:
        // edge 0 decayed = 0.9 * exp(-100/10) ~= 4.09e-5 (below fresh edge 1)
        // edge 1 decayed = 0.3 * exp(-5/10) ~= 0.182
        let report = prune(&mut eng, PruningStrategy::Eligibility, 0.75, 0, Some(10.0));
        assert_eq!(report.pruned, 6);
        assert!(
            eng.syn.is_pruned(0),
            "stale edge 0 must be pruned before fresh edges"
        );
        assert!(!eng.syn.is_pruned(1));
        assert!(!eng.syn.is_pruned(2));
        assert_eq!(eng.edge_w[0], 0.0);
        let pruned_syn = eng.syn.get(0).expect("edge 0");
        assert_eq!(pruned_syn.weight, 0.0);
        assert_eq!(pruned_syn.eligibility, 0.0);
        assert_eq!(pruned_syn.elig_fast, 0.0);
        assert_eq!(pruned_syn.elig_slow, 0.0);

        // Surviving synapses must not be mutated during scoring.
        let survivor = eng.syn.get(1).expect("edge 1");
        assert_eq!(survivor.eligibility, 0.3);
        assert_eq!(survivor.last_elig_update, 95);
        assert!(
            eng.syn.can_sparse_apply_weights(),
            "pruning must preserve sparse weight application"
        );
    }

    #[test]
    fn repeated_prune_excludes_already_pruned_edges_and_clamps_future_timestamps() {
        let mut eng = engine();
        // Set a future last_elig_update (> engine.time() == 0) to verify dt clamps to 0.
        eng.syn.as_mut_slice_keeping_delays()[7].last_elig_update = 500;
        eng.syn.mark_edge_w_synced();

        let first = prune(&mut eng, PruningStrategy::Eligibility, 0.5, 1, Some(20.0));
        assert_eq!(first.active_before, 8);
        assert_eq!(first.pruned, 4);
        assert_eq!(first.active_after, 4);
        // Edge 7 has highest eligibility (0.7) with clamped dt=0, so it survives.
        assert!(!eng.syn.is_pruned(7));

        let second = prune(&mut eng, PruningStrategy::Eligibility, 0.5, 2, Some(20.0));
        assert_eq!(second.active_before, 4);
        assert_eq!(second.pruned, 2);
        assert_eq!(second.active_after, 2);
        assert_eq!(
            (0..eng.syn.len()).filter(|&i| eng.syn.is_pruned(i)).count(),
            6
        );
    }

    #[test]
    #[should_panic(expected = "PruningStrategy::Eligibility requires a positive finite tau_e")]
    fn eligibility_pruning_requires_positive_finite_tau_e() {
        let mut eng = engine();
        prune(&mut eng, PruningStrategy::Eligibility, 0.5, 0, None);
    }
}
