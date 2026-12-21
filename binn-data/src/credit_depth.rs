//! Compositional credit-depth tasks (U15 / C3).
//!
//! A sequence of hidden-state transforms of tunable length (`depth`) maps a
//! start state to a terminal target. Local learners see only the terminal
//! reward; a disclosed gradient / supervised reference may use per-step
//! targets (GC1-exempt when labeled as such in the harness).

use binn_core::Rng;

/// Public knobs for a credit-depth stream.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditDepthConfig {
    /// RNG seed (GC3).
    pub seed: u64,
    /// Number of discrete hidden states.
    pub n_states: usize,
    /// Number of operations available at each layer (currently 2 in the oracle).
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
#[inline]
pub fn true_transition(state: usize, operation: usize, n_states: usize) -> usize {
    let n = n_states.max(1);
    match operation % 2 {
        0 => (state + 1) % n,
        _ => (state.wrapping_mul(n.saturating_sub(1)) + 1) % n,
    }
}

/// Compose `operations` from `start` under the oracle.
#[inline]
pub fn compose_target(start: usize, operations: &[usize], n_states: usize) -> usize {
    operations
        .iter()
        .fold(start, |s, &op| true_transition(s, op, n_states))
}

/// Parameterized transition table and optional readout-state permutation for C3.
///
/// Allows constructing alternative group mappings (such as D4 transition-table
/// remappings or readout-state permutations) while preserving the exact input
/// space `(start, operations)` so sequential continual-learning blocks share
/// all layer-0 and upper-layer parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreditDepthMapping {
    /// Transition table indexed as `table[operation][state] -> next_state`.
    table: Vec<Vec<usize>>,
    /// Bijection applied to the final composed state at readout.
    readout_perm: Vec<usize>,
}

impl CreditDepthMapping {
    /// Canonical C3 mapping matching [`true_transition`] with identity readout.
    pub fn canonical(n_states: usize, n_operations: usize) -> Self {
        let n = n_states.max(1);
        let ops = n_operations.max(1);
        let table = (0..ops)
            .map(|op| (0..n).map(|s| true_transition(s, op, n)).collect())
            .collect();
        let readout_perm = (0..n).collect();
        Self {
            table,
            readout_perm,
        }
    }

    /// Construct a custom transition table with identity readout permutation.
    ///
    /// # Panics
    ///
    /// Panics if `table` is empty, has zero states, has ragged rows, or
    /// contains an out-of-range next state.
    pub fn from_table(table: Vec<Vec<usize>>) -> Self {
        assert!(
            !table.is_empty(),
            "transition table must have >= 1 operation"
        );
        let n_states = table[0].len();
        assert!(n_states >= 1, "transition table must have >= 1 state");
        for row in &table {
            assert_eq!(
                row.len(),
                n_states,
                "all operation rows must match n_states"
            );
            assert!(
                row.iter().all(|&next| next < n_states),
                "transition targets must be < n_states"
            );
        }
        Self {
            table,
            readout_perm: (0..n_states).collect(),
        }
    }

    /// Attach a readout-state permutation (bijection over `0..n_states`).
    ///
    /// # Panics
    ///
    /// Panics if `perm` is not a valid bijection of length `self.n_states()`.
    pub fn with_readout_permutation(mut self, perm: Vec<usize>) -> Self {
        let n = self.n_states();
        assert_eq!(
            perm.len(),
            n,
            "readout permutation length must equal n_states"
        );
        let mut seen = vec![false; n];
        for &target in &perm {
            assert!(target < n, "readout permutation entry out of range");
            assert!(!seen[target], "readout permutation must be a bijection");
            seen[target] = true;
        }
        self.readout_perm = perm;
        self
    }

    /// Non-abelian D4 transition-table remapping for `n_states = 4, n_operations = 2`.
    ///
    /// Replaces the canonical D4 generators (`op 0`: +1 rotation `[1,2,3,0]`,
    /// `op 1`: reflection `[1,0,3,2]`) with a swapped/inverted non-abelian D4
    /// generator pair (`op 0`: reflection `[2,1,0,3]`, `op 1`: -1 rotation
    /// `[3,0,1,2]`) so that Block B actively shares all layer-0 and upper-layer
    /// operation-gated weights while strongly remapping the composed target.
    pub fn d4_table_remap() -> Self {
        Self::from_table(vec![
            vec![2, 1, 0, 3], // reflection fixing 1 and 3
            vec![3, 0, 1, 2], // r^{-1}
        ])
    }

    /// Canonical D4 transitions with a readout-state permutation.
    pub fn d4_readout_permutation(perm: [usize; 4]) -> Self {
        Self::canonical(4, 2).with_readout_permutation(perm.to_vec())
    }

    /// Number of discrete hidden states.
    #[inline]
    pub fn n_states(&self) -> usize {
        self.readout_perm.len()
    }

    /// Number of discrete operations.
    #[inline]
    pub fn n_operations(&self) -> usize {
        self.table.len()
    }

    /// Readout permutation slice.
    #[inline]
    pub fn readout_perm(&self) -> &[usize] {
        &self.readout_perm
    }

    /// Transition table rows (`table[op][state]`).
    #[inline]
    pub fn table(&self) -> &[Vec<usize>] {
        &self.table
    }

    /// Single-step transition under this mapping.
    #[inline]
    pub fn transition(&self, state: usize, operation: usize) -> usize {
        let op = operation % self.table.len();
        let s = state % self.n_states();
        self.table[op][s]
    }

    /// Compose `operations` from `start` and apply the readout permutation.
    #[inline]
    pub fn compose_target(&self, start: usize, operations: &[usize]) -> usize {
        let final_state = operations
            .iter()
            .fold(start % self.n_states(), |s, &op| self.transition(s, op));
        self.readout_perm[final_state]
    }

    /// Stable FNV-1a fingerprint of the transition table and readout permutation.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, word: u64| {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        };
        mix(&mut h, self.n_states() as u64);
        mix(&mut h, self.n_operations() as u64);
        for row in &self.table {
            for &v in row {
                mix(&mut h, v as u64);
            }
        }
        for &v in &self.readout_perm {
            mix(&mut h, v as u64);
        }
        h
    }
}

/// Draw a single example using a parameterized [`CreditDepthMapping`].
pub fn draw_example_with_mapping(
    rng: &mut Rng,
    depth: usize,
    mapping: &CreditDepthMapping,
) -> CreditDepthExample {
    let depth = depth.max(1);
    let start = rng.gen_index(mapping.n_states());
    let operations: Vec<usize> = (0..depth)
        .map(|_| rng.gen_index(mapping.n_operations()))
        .collect();
    let target = mapping.compose_target(start, &operations);
    CreditDepthExample {
        start,
        operations,
        target,
    }
}

/// Enumerate all `n_states * n_operations^depth` unique examples for a mapping.
pub fn enumerate_examples_with_mapping(
    depth: usize,
    mapping: &CreditDepthMapping,
) -> Vec<CreditDepthExample> {
    let depth = depth.max(1);
    let n_states = mapping.n_states();
    let n_ops = mapping.n_operations();
    let n_op_seqs = n_ops.pow(depth as u32);
    let mut out = Vec::with_capacity(n_states * n_op_seqs);
    for start in 0..n_states {
        for seq_idx in 0..n_op_seqs {
            let mut ops = Vec::with_capacity(depth);
            let mut rem = seq_idx;
            for _ in 0..depth {
                ops.push(rem % n_ops);
                rem /= n_ops;
            }
            let target = mapping.compose_target(start, &ops);
            out.push(CreditDepthExample {
                start,
                operations: ops,
                target,
            });
        }
    }
    out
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

    /// Draw one compositional example at the configured depth.
    pub fn next_example(&mut self) -> CreditDepthExample {
        draw_example(&mut self.rng, self.config.depth, self.config.n_states)
    }
}

/// Draw a single example (shared by harnesses that own their own RNG).
pub fn draw_example(rng: &mut Rng, depth: usize, n_states: usize) -> CreditDepthExample {
    let depth = depth.max(1);
    let n_states = n_states.max(1);
    let start = rng.gen_index(n_states);
    let operations: Vec<usize> = (0..depth).map(|_| rng.gen_index(2)).collect();
    let target = compose_target(start, &operations, n_states);
    CreditDepthExample {
        start,
        operations,
        target,
    }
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
    fn canonical_mapping_matches_true_transition_bit_identically() {
        let canonical = CreditDepthMapping::canonical(4, 2);
        for s in 0..4 {
            for op in 0..2 {
                assert_eq!(canonical.transition(s, op), true_transition(s, op, 4));
            }
        }
        let mut rng = Rng::new(99);
        for depth in 1..=6 {
            for _ in 0..32 {
                let ex = draw_example(&mut rng, depth, 4);
                assert_eq!(
                    canonical.compose_target(ex.start, &ex.operations),
                    ex.target
                );
            }
        }
    }

    #[test]
    fn d4_table_remap_is_non_abelian_bijective_and_distinct_from_canonical() {
        let canonical = CreditDepthMapping::canonical(4, 2);
        let remap = CreditDepthMapping::d4_table_remap();
        assert_ne!(canonical.fingerprint(), remap.fingerprint());
        // Each operation must be a bijection on 0..4.
        for op in 0..2 {
            let mut seen = [false; 4];
            for s in 0..4 {
                let next = remap.transition(s, op);
                assert!(!seen[next], "op {op} is not a bijection");
                seen[next] = true;
            }
        }
        // Non-abelian check: r' * s' != s' * r'.
        let rs: Vec<usize> = (0..4).map(|s| remap.compose_target(s, &[0, 1])).collect();
        let sr: Vec<usize> = (0..4).map(|s| remap.compose_target(s, &[1, 0])).collect();
        assert_ne!(rs, sr, "remapped D4 generators must be non-abelian");

        // Targets must disagree substantially with canonical at depth 6.
        let canon_ex = enumerate_examples_with_mapping(6, &canonical);
        let remap_ex = enumerate_examples_with_mapping(6, &remap);
        assert_eq!(canon_ex.len(), 256);
        assert_eq!(remap_ex.len(), 256);
        let disagreements = canon_ex
            .iter()
            .zip(remap_ex.iter())
            .filter(|(a, b)| a.target != b.target)
            .count();
        assert!(
            disagreements > 150,
            "expected strong target shift between canonical and remapped D4, got {disagreements}/256"
        );
    }

    #[test]
    fn readout_permutation_changes_every_target_deterministically() {
        let canonical = CreditDepthMapping::canonical(4, 2);
        let perm = [2, 3, 0, 1];
        let permuted = CreditDepthMapping::d4_readout_permutation(perm);
        assert_ne!(canonical.fingerprint(), permuted.fingerprint());
        let canon_ex = enumerate_examples_with_mapping(6, &canonical);
        let perm_ex = enumerate_examples_with_mapping(6, &permuted);
        for (a, b) in canon_ex.iter().zip(perm_ex.iter()) {
            assert_eq!(a.start, b.start);
            assert_eq!(a.operations, b.operations);
            assert_eq!(b.target, perm[a.target]);
            assert_ne!(a.target, b.target);
        }
    }
}
