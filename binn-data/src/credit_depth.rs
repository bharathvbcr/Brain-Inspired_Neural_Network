//! Compositional credit-depth tasks (U15 / C3).
//!
//! A sequence of hidden-state transforms of tunable length (`depth`) maps a
//! start state to a terminal target. Local learners see only the terminal
//! reward; a disclosed gradient / supervised reference may use per-step
//! targets (GC1-exempt when labeled as such in the harness).

use std::collections::BTreeSet;

use binn_core::Rng;

/// Threshold below which we materialize and shuffle the full finite universe
/// for exact deterministic disjoint partitioning.
const MATERIALIZE_UNIVERSE_LIMIT: usize = 100_000;

/// Public knobs for a credit-depth stream.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditDepthConfig {
    /// RNG seed (GC3).
    pub seed: u64,
    /// Number of discrete hidden states.
    pub n_states: usize,
    /// Number of operations available at each layer (≥ 2).
    pub n_operations: usize,
    /// Compositional depth (≥ 1).
    pub depth: usize,
}

impl CreditDepthConfig {
    /// Default scientific-sized state space.
    pub fn new(seed: u64, depth: usize) -> Self {
        Self {
            seed,
            n_states: 4,
            n_operations: 2,
            depth: depth.max(1),
        }
    }

    /// Compact quick/PILOT knobs.
    pub fn quick(seed: u64, depth: usize) -> Self {
        Self {
            seed,
            n_states: 4,
            n_operations: 2,
            depth: depth.max(1),
        }
    }

    /// Parameterized credit-depth configuration supporting `n_operations >= 2`
    /// and larger `n_states` so the finite universe `n_states * n_operations^depth`
    /// supports disjoint train/test splits at every depth.
    pub fn with_params(seed: u64, n_states: usize, n_operations: usize, depth: usize) -> Self {
        assert!(n_states >= 2, "credit-depth requires n_states >= 2");
        assert!(n_operations >= 2, "credit-depth requires n_operations >= 2");
        Self {
            seed,
            n_states,
            n_operations,
            depth: depth.max(1),
        }
    }

    /// Cardinality of the finite universe `n_states * n_operations^depth`,
    /// or `None` if it overflows `usize`.
    #[inline]
    pub fn universe_size(&self) -> Option<usize> {
        credit_depth_universe_size(self.n_states, self.n_operations, self.depth)
    }

    /// Stable fingerprint of the public config (not drawn samples).
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for word in [
            self.seed,
            self.n_states as u64,
            self.n_operations as u64,
            self.depth as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
}

/// Cardinality of the finite `(start, operations)` universe `n_states * n_operations^depth`.
/// Returns `None` on overflow.
#[inline]
pub fn credit_depth_universe_size(
    n_states: usize,
    n_operations: usize,
    depth: usize,
) -> Option<usize> {
    let n = n_states.max(1);
    let ops = n_operations.max(1);
    let d = depth.max(1);
    let mut total = n;
    for _ in 0..d {
        total = total.checked_mul(ops)?;
    }
    Some(total)
}

/// One compositional example: start → ops → terminal target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreditDepthExample {
    /// Initial hidden state.
    pub start: usize,
    /// Per-layer operation indices (length = depth).
    pub operations: Vec<usize>,
    /// Terminal target after composing `operations`.
    pub target: usize,
}

/// Deterministic oracle transition used by the task generator.
///
/// Forms dihedral-group bijections on `0..n_states`:
/// - `op = 0`: `(state + 1) % n`
/// - `op = 1`: `(state * (n - 1) + 1) % n`
/// - `op >= 2`: shift/reflection with `step = (op / 2) + 1`, yielding
///   `2 * n_states` distinct non-commuting bijections while preserving exact
///   legacy behavior for `op ∈ {0, 1}`.
#[inline]
pub fn true_transition(state: usize, operation: usize, n_states: usize) -> usize {
    let n = n_states.max(1);
    let step = (operation / 2).wrapping_add(1);
    match operation % 2 {
        0 => state.wrapping_add(step) % n,
        _ => state.wrapping_mul(n.saturating_sub(1)).wrapping_add(step) % n,
    }
}

/// Compose `operations` from `start` under the oracle.
#[inline]
pub fn compose_target(start: usize, operations: &[usize], n_states: usize) -> usize {
    operations
        .iter()
        .fold(start, |s, &op| true_transition(s, op, n_states))
}

/// Seeded credit-depth task stream.
#[derive(Clone, Debug)]
pub struct CreditDepthTask {
    config: CreditDepthConfig,
    rng: Rng,
}

impl CreditDepthTask {
    /// Open a stream from config.
    pub fn new(config: CreditDepthConfig) -> Self {
        let seed = config.seed;
        Self {
            config,
            rng: Rng::new(seed),
        }
    }

    /// Borrow config.
    #[inline]
    pub fn config(&self) -> &CreditDepthConfig {
        &self.config
    }

    /// Config fingerprint for harness logs.
    #[inline]
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }

    /// Draw one compositional example at the configured depth and operation count.
    pub fn next_example(&mut self) -> CreditDepthExample {
        draw_example_with_ops(
            &mut self.rng,
            self.config.depth,
            self.config.n_states,
            self.config.n_operations,
        )
    }
}

/// Draw a single example with 2 operations (legacy signature preserved for compatibility).
pub fn draw_example(rng: &mut Rng, depth: usize, n_states: usize) -> CreditDepthExample {
    draw_example_with_ops(rng, depth, n_states, 2)
}

/// Draw a single example with parameterized `n_operations >= 2`.
pub fn draw_example_with_ops(
    rng: &mut Rng,
    depth: usize,
    n_states: usize,
    n_operations: usize,
) -> CreditDepthExample {
    let depth = depth.max(1);
    let n_states = n_states.max(1);
    let n_operations = n_operations.max(2);
    let start = rng.gen_index(n_states);
    let operations: Vec<usize> = (0..depth).map(|_| rng.gen_index(n_operations)).collect();
    let target = compose_target(start, &operations, n_states);
    CreditDepthExample {
        start,
        operations,
        target,
    }
}

/// Decode a flat universe index `id ∈ 0..n_states * n_operations^depth` into a
/// unique [`CreditDepthExample`].
fn decode_universe_example(
    mut id: usize,
    depth: usize,
    n_states: usize,
    n_operations: usize,
) -> CreditDepthExample {
    let start = id % n_states;
    id /= n_states;
    let mut operations = Vec::with_capacity(depth);
    for _ in 0..depth {
        operations.push(id % n_operations);
        id /= n_operations;
    }
    let target = compose_target(start, &operations, n_states);
    CreditDepthExample {
        start,
        operations,
        target,
    }
}

/// Deterministically partitioned train/test split with 0.00% exact
/// `(start, operations)` overlap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisjointCreditDepthSplit {
    pub train: Vec<CreditDepthExample>,
    pub test: Vec<CreditDepthExample>,
    pub universe_size: Option<usize>,
}

impl DisjointCreditDepthSplit {
    /// Count exact `(start, operations)` overlaps between `train` and `test`.
    pub fn overlap_count(&self) -> usize {
        exact_overlap_count(&self.train, &self.test)
    }

    /// Panics if `train` and `test` share any exact `(start, operations)` key.
    pub fn assert_zero_overlap(&self) {
        let overlap = self.overlap_count();
        assert_eq!(
            overlap, 0,
            "train/test split violated 0% overlap invariant ({overlap} shared keys)"
        );
    }
}

/// Count how many `test` examples share an exact `(start, operations)` key with `train`.
pub fn exact_overlap_count(train: &[CreditDepthExample], test: &[CreditDepthExample]) -> usize {
    let train_keys: BTreeSet<(usize, &[usize])> = train
        .iter()
        .map(|e| (e.start, e.operations.as_slice()))
        .collect();
    test.iter()
        .filter(|e| train_keys.contains(&(e.start, e.operations.as_slice())))
        .count()
}

/// Deterministically partition the `(start, operations)` universe into strictly
/// disjoint train and test sets (`0.00%` exact overlap).
///
/// - When the universe `U = n_states * n_operations^depth <= 100_000`:
///   enumerates `0..U`, applies a deterministic Fisher-Yates shuffle, and
///   partitions into disjoint `train_pool` and `test_pool`.
///   - If `U >= n_train + n_test`, `test` has `n_test` unique examples and
///     `train` has `n_train` unique examples.
///   - Otherwise, `test` has `n_test.min(U / 2).max(1)` unique held-out
///     examples (never duplicated), and `train` draws `n_train` examples by
///     shuffled epoch-cycling strictly within the disjoint `train_pool`.
/// - When `U > 100_000` (or overflows `usize`):
///   samples `n_test` unique held-out keys into `test`, then samples `n_train`
///   training examples while rejecting any key present in `test`.
pub fn partition_disjoint_split(
    seed: u64,
    depth: usize,
    n_states: usize,
    n_operations: usize,
    n_train: usize,
    n_test: usize,
) -> DisjointCreditDepthSplit {
    let depth = depth.max(1);
    let n_states = n_states.max(2);
    let n_operations = n_operations.max(2);
    let universe = credit_depth_universe_size(n_states, n_operations, depth);
    let mut rng = Rng::new(
        seed ^ (depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (n_states as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (n_operations as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
    );

    let (train, test) = match universe {
        Some(u) if u <= MATERIALIZE_UNIVERSE_LIMIT => {
            assert!(
                u >= 2,
                "universe size {u} is too small for a disjoint train/test split"
            );
            let mut ids: Vec<usize> = (0..u).collect();
            for i in (1..ids.len()).rev() {
                let j = rng.gen_index(i + 1);
                ids.swap(i, j);
            }
            let test_len = if n_train.saturating_add(n_test) <= u {
                n_test
            } else {
                n_test.min(u / 2).max(1)
            };
            let test_ids = &ids[..test_len];
            let train_pool = &ids[test_len..];
            assert!(
                !train_pool.is_empty(),
                "disjoint partition left an empty train pool"
            );

            let test: Vec<CreditDepthExample> = test_ids
                .iter()
                .map(|&id| decode_universe_example(id, depth, n_states, n_operations))
                .collect();

            let mut train = Vec::with_capacity(n_train);
            if n_train <= train_pool.len() {
                for &id in &train_pool[..n_train] {
                    train.push(decode_universe_example(id, depth, n_states, n_operations));
                }
            } else {
                let mut epoch_ids = train_pool.to_vec();
                while train.len() < n_train {
                    for i in (1..epoch_ids.len()).rev() {
                        let j = rng.gen_index(i + 1);
                        epoch_ids.swap(i, j);
                    }
                    let take = (n_train - train.len()).min(epoch_ids.len());
                    for &id in &epoch_ids[..take] {
                        train.push(decode_universe_example(id, depth, n_states, n_operations));
                    }
                }
            }
            (train, test)
        }
        _ => {
            let mut test_keys: BTreeSet<(usize, Vec<usize>)> = BTreeSet::new();
            let mut test = Vec::with_capacity(n_test);
            while test.len() < n_test {
                let ex = draw_example_with_ops(&mut rng, depth, n_states, n_operations);
                if test_keys.insert((ex.start, ex.operations.clone())) {
                    test.push(ex);
                }
            }
            let mut train = Vec::with_capacity(n_train);
            while train.len() < n_train {
                let ex = draw_example_with_ops(&mut rng, depth, n_states, n_operations);
                if !test_keys.contains(&(ex.start, ex.operations.clone())) {
                    train.push(ex);
                }
            }
            (train, test)
        }
    };

    let split = DisjointCreditDepthSplit {
        train,
        test,
        universe_size: universe,
    };
    split.assert_zero_overlap();
    split
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_matches_composed_transitions() {
        let mut rng = Rng::new(7);
        for depth in 1..=8 {
            for _ in 0..32 {
                let ex = draw_example(&mut rng, depth, 4);
                let expected = compose_target(ex.start, &ex.operations, 4);
                assert_eq!(ex.target, expected);
                assert_eq!(ex.operations.len(), depth);
            }
        }
    }

    #[test]
    fn same_seed_reproduces_examples() {
        let mut a = CreditDepthTask::new(CreditDepthConfig::quick(42, 3));
        let mut b = CreditDepthTask::new(CreditDepthConfig::quick(42, 3));
        for _ in 0..16 {
            assert_eq!(a.next_example(), b.next_example());
        }
        assert_eq!(a.config_fingerprint(), b.config_fingerprint());
    }

    #[test]
    fn fingerprint_sensitive_to_depth() {
        let a = CreditDepthConfig::new(1, 2);
        let b = CreditDepthConfig::new(1, 3);
        assert_ne!(a.fingerprint(), b.fingerprint());
    }

    #[test]
    fn parameterized_operations_are_distinct_bijections() {
        let n = 8usize;
        let n_ops = 16usize;
        let mut maps: Vec<Vec<usize>> = Vec::with_capacity(n_ops);
        for op in 0..n_ops {
            let map: Vec<usize> = (0..n).map(|s| true_transition(s, op, n)).collect();
            let unique: BTreeSet<usize> = map.iter().copied().collect();
            assert_eq!(unique.len(), n, "op {op} is not a bijection on 0..{n}");
            maps.push(map);
        }
        // All 2*n dihedral operations are pairwise distinct.
        let unique_maps: BTreeSet<Vec<usize>> = maps.into_iter().collect();
        assert_eq!(unique_maps.len(), n_ops);
        // Legacy ops 0 and 1 match original definitions exactly.
        for s in 0..n {
            assert_eq!(true_transition(s, 0, n), (s + 1) % n);
            assert_eq!(true_transition(s, 1, n), (s * (n - 1) + 1) % n);
        }
        // Non-commutative: op 0 followed by op 1 != op 1 followed by op 0.
        assert_ne!(compose_target(0, &[0, 1], n), compose_target(0, &[1, 0], n));
    }

    #[test]
    fn disjoint_partition_has_zero_overlap_for_small_and_large_universes() {
        // Small universe (materialized path): n_states=8, n_operations=16, depth=1 => U=128
        let small = partition_disjoint_split(42, 1, 8, 16, 200, 60);
        assert_eq!(small.universe_size, Some(128));
        assert_eq!(small.overlap_count(), 0);
        assert_eq!(small.train.len(), 200);
        assert_eq!(small.test.len(), 60);

        // Medium universe (materialized path, U >= n_train + n_test): U=2048
        let medium = partition_disjoint_split(42, 2, 8, 16, 400, 100);
        assert_eq!(medium.universe_size, Some(2048));
        assert_eq!(medium.overlap_count(), 0);
        assert_eq!(medium.train.len(), 400);
        assert_eq!(medium.test.len(), 100);

        // Large universe (rejection path, U > 100_000): 8 * 16^4 = 524_288
        let large = partition_disjoint_split(42, 4, 8, 16, 300, 100);
        assert_eq!(large.universe_size, Some(524_288));
        assert_eq!(large.overlap_count(), 0);
        assert_eq!(large.train.len(), 300);
        assert_eq!(large.test.len(), 100);

        // Deterministic replay (GC3).
        let replay = partition_disjoint_split(42, 2, 8, 16, 400, 100);
        assert_eq!(medium, replay);
    }
}
