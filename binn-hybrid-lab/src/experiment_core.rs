//! Shared experiment primitives for BINN-Hybrid training and diagnostic harnesses.
//!
//! Centralizes canonical C3 task transitions, deterministic seed-keyed
//! Fisher-Yates label permutation for `ShuffledLabel` negative controls,
//! exact two-sided 95% Student's `t` confidence bounds (`df = n - 1`),
//! contiguous `D*` depth selection from `min_depth`, bounded `[-2.0, 2.0]`
//! weight delta application, and control-arm markdown table rendering.
//!
//! This module lives strictly inside training-only `binn-hybrid-lab` and
//! introduces no dependencies from `binn-hybrid-learn` or deployment crates.

use crate::teacher::LocalRng;

/// Canonical weight clamp magnitude shared by C3 composition and residual models.
pub const WEIGHT_CLAMP_LIMIT: f32 = 2.0;

const SHUFFLED_LABEL_SEED_XOR: u64 = 0x5348_5546_464c_4544;

/// Exact two-sided 95% Student's `t` critical values `t_{0.975, df}` for `df = 1..=30`.
const STUDENT_T_95_TABLE: [f64; 30] = [
    12.706_204_7, // df = 1
    4.302_652_7,  // df = 2
    3.182_446_3,  // df = 3
    2.776_445_1,  // df = 4
    2.570_581_8,  // df = 5
    2.446_911_9,  // df = 6
    2.364_624_3,  // df = 7  (n = 8)
    2.306_004_1,  // df = 8
    2.262_157_2,  // df = 9
    2.228_138_9,  // df = 10
    2.200_985_2,  // df = 11
    2.178_812_8,  // df = 12
    2.160_368_7,  // df = 13
    2.144_786_7,  // df = 14
    2.131_449_5,  // df = 15
    2.119_905_3,  // df = 16
    2.109_815_6,  // df = 17
    2.100_922_0,  // df = 18
    2.093_024_1,  // df = 19 (n = 20)
    2.085_963_4,  // df = 20
    2.079_613_8,  // df = 21
    2.073_873_1,  // df = 22
    2.068_657_6,  // df = 23
    2.063_898_6,  // df = 24
    2.059_538_6,  // df = 25
    2.055_529_4,  // df = 26
    2.051_830_5,  // df = 27
    2.048_407_1,  // df = 28
    2.045_229_6,  // df = 29
    2.042_272_5,  // df = 30
];

/// Canonical C3 transition algebra.
///
/// - `operation % 2 == 0`: cyclic increment `(state + 1) % n_states`.
/// - `operation % 2 == 1`:
///   - `n_states == 4`: canonical C3 permutation `[1, 3, 0, 2]`, i.e. the
///     single 4-cycle `(0 1 3 2)` (non-involution, non-commuting with op 0,
///     zero fixed points).
///   - `n_states > 4`: documented single-`n_states`-cycle derangement
///     generalizing `[1, 3, 0, 2]`:
///     `0 -> 1`, `1 -> 3`, `2 -> 0`, `s -> s + 1` for `3 <= s < n_states - 1`,
///     and `n_states - 1 -> 2`. This is a bijection of order `n_states`
///     (non-involution), has zero fixed points, and does not commute with op 0.
///   - `n_states == 3`: `(state + 2) % 3` (order-3 derangement).
///   - `n_states == 2`: `(state + 1) % 2`.
///   - `n_states <= 1`: `0`.
#[inline]
pub fn c3_transition(state: usize, operation: usize, n_states: usize) -> usize {
    if n_states <= 1 {
        return 0;
    }
    let s = state % n_states;
    if (operation & 1) == 0 {
        (s + 1) % n_states
    } else if n_states == 4 {
        [1, 3, 0, 2][s]
    } else if n_states > 4 {
        match s {
            0 => 1,
            1 => 3,
            2 => 0,
            x if x == n_states - 1 => 2,
            x => x + 1,
        }
    } else if n_states == 3 {
        (s + 2) % 3
    } else {
        // n_states == 2
        (s + 1) % 2
    }
}

/// Compose a sequence of C3 operations from `initial_state`.
#[inline]
pub fn c3_compose(initial_state: usize, operations: &[usize], n_states: usize) -> usize {
    operations.iter().fold(initial_state, |state, &op| {
        c3_transition(state, op, n_states)
    })
}

/// Deterministic, seed-keyed Fisher-Yates permutation of a label vector.
///
/// Preserves the exact marginal label multiset while breaking input-label
/// alignment for `ShuffledLabel` negative controls.
pub fn permute_labels(labels: &[usize], seed: u64) -> Vec<usize> {
    let mut permuted = labels.to_vec();
    if permuted.len() <= 1 {
        return permuted;
    }
    let mut rng = LocalRng::new(seed ^ SHUFFLED_LABEL_SEED_XOR);
    for i in (1..permuted.len()).rev() {
        let j = rng.index(i + 1);
        permuted.swap(i, j);
    }
    permuted
}

/// Exact two-sided 95% Student's `t` critical value `t_{0.975, df}` for `df >= 1`.
///
/// Uses an exact lookup table for `df = 1..=30` and a 4-term Cornish-Fisher
/// expansion for `df > 30` (accurate to `< 3e-8`, below `f32` epsilon).
pub fn student_t_crit_95(df: usize) -> f32 {
    assert!(df >= 1, "Student's t degrees of freedom must be >= 1");
    if df <= STUDENT_T_95_TABLE.len() {
        return STUDENT_T_95_TABLE[df - 1] as f32;
    }
    let z = 1.959_963_984_540_054_f64;
    let d = df as f64;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92_160.0;
    let t = z + g1 / d + g2 / (d * d) + g3 / (d * d * d) + g4 / (d * d * d * d);
    t as f32
}

/// Arithmetic mean of a slice (0.0 for empty slices).
pub fn mean(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

/// Unbiased sample variance with `n - 1` denominator (0.0 for `n < 2`).
pub fn variance(values: &[f32], values_mean: f32) -> f32 {
    if values.len() < 2 {
        return 0.0;
    }
    values
        .iter()
        .map(|value| {
            let delta = value - values_mean;
            delta * delta
        })
        .sum::<f32>()
        / (values.len() - 1) as f32
}

/// Summary statistics for a sample using a two-sided 95% Student's `t` bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleSummary {
    pub mean: f32,
    pub variance: f32,
    pub lower_95: f32,
}

/// Compute mean, unbiased sample variance, and Student's `t` lower 95% bound
/// (`df = n - 1`). For `n <= 1`, `lower_95` equals `mean`.
pub fn summarize_sample(values: &[f32]) -> SampleSummary {
    let m = mean(values);
    let v = variance(values, m);
    let lower_95 = if values.len() > 1 {
        let t = student_t_crit_95(values.len() - 1);
        m - t * (v / values.len() as f32).sqrt()
    } else {
        m
    };
    SampleSummary {
        mean: m,
        variance: v,
        lower_95,
    }
}

/// Compute contiguous `D*` starting from `min_depth`.
///
/// Returns the largest depth `d` in `min_depth..=max_depth` such that every
/// depth in `min_depth..=d` satisfies `passes(depth)`. Returns `None` if
/// `min_depth` fails or if `min_depth > max_depth`.
pub fn contiguous_d_star<F>(min_depth: usize, max_depth: usize, mut passes: F) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    if min_depth > max_depth {
        return None;
    }
    let mut best = None;
    for depth in min_depth..=max_depth {
        if passes(depth) {
            best = Some(depth);
        } else {
            break;
        }
    }
    best
}

/// Apply weight deltas with canonical `[-WEIGHT_CLAMP_LIMIT, WEIGHT_CLAMP_LIMIT]`
/// (`[-2.0, 2.0]`) clamping. When `active` is provided, inactive weights are
/// left unchanged.
pub fn apply_clamped_deltas(weights: &mut [f32], deltas: &[f32], active: Option<&[bool]>) {
    assert_eq!(weights.len(), deltas.len());
    if let Some(mask) = active {
        assert_eq!(weights.len(), mask.len());
        for ((weight, &delta), &is_active) in weights.iter_mut().zip(deltas).zip(mask) {
            if is_active {
                *weight = (*weight + delta).clamp(-WEIGHT_CLAMP_LIMIT, WEIGHT_CLAMP_LIMIT);
            }
        }
    } else {
        for (weight, &delta) in weights.iter_mut().zip(deltas) {
            *weight = (*weight + delta).clamp(-WEIGHT_CLAMP_LIMIT, WEIGHT_CLAMP_LIMIT);
        }
    }
}

/// One row in a shared control-arm markdown summary table.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlArmRow {
    pub group: String,
    pub temperature: String,
    pub arm: String,
    pub min_depth: usize,
    pub d_star: Option<usize>,
    pub min_depth_mean: Option<f32>,
    pub min_depth_lower_95: Option<f32>,
    pub best_mean: Option<f32>,
    pub best_lower_95: Option<f32>,
}

/// Render a markdown table summarizing positive and negative control arms
/// (`PrivilegedIntermediate`, `ShuffledLabel`, etc.).
pub fn render_control_arms_markdown(heading: &str, rows: &[ControlArmRow]) -> String {
    let mut output = format!(
        "\n## {heading}\n\n\
         | variant / group | temperature | arm | min_depth | D* | mean@min_depth | L95@min_depth | best mean | best L95 |\n\
         |---|---|---|---:|---:|---:|---:|---:|---:|\n"
    );
    for row in rows {
        let d_star = row
            .d_star
            .map(|d| d.to_string())
            .unwrap_or_else(|| "none".to_string());
        let min_mean = row
            .min_depth_mean
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".to_string());
        let min_l95 = row
            .min_depth_lower_95
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".to_string());
        let best_mean = row
            .best_mean
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".to_string());
        let best_l95 = row
            .best_lower_95
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".to_string());
        output.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            row.group,
            row.temperature,
            row.arm,
            row.min_depth,
            d_star,
            min_mean,
            min_l95,
            best_mean,
            best_l95,
        ));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_c3_n4_uses_expected_permutation_and_wider_spaces_are_non_involutions() {
        let n4_op1: Vec<usize> = (0..4).map(|s| c3_transition(s, 1, 4)).collect();
        assert_eq!(n4_op1, vec![1, 3, 0, 2]);

        for n in [4usize, 5, 6, 8, 12] {
            let op0: Vec<usize> = (0..n).map(|s| c3_transition(s, 0, n)).collect();
            let op1: Vec<usize> = (0..n).map(|s| c3_transition(s, 1, n)).collect();

            // Bijection and derangement (no fixed points).
            let mut sorted = op1.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..n).collect::<Vec<_>>(),
                "op1 bijection for n={n}"
            );
            for s in 0..n {
                assert_ne!(op0[s], s, "op0 fixed point at n={n}, s={s}");
                assert_ne!(op1[s], s, "op1 fixed point at n={n}, s={s}");
            }

            // Non-involution: op1(op1(s)) != s for at least one (in fact all) s.
            assert!(
                (0..n).any(|s| op1[op1[s]] != s),
                "op1 must not be an involution for n={n}"
            );

            // Non-commuting with op0.
            assert!(
                (0..n).any(|s| op0[op1[s]] != op1[op0[s]]),
                "op0 and op1 must not commute for n={n}"
            );
        }
    }

    #[test]
    fn permute_labels_is_deterministic_preserves_multiset_and_breaks_cyclic_shift() {
        let labels: Vec<usize> = (0..200).map(|i| i % 4).collect();
        let a = permute_labels(&labels, 42);
        let b = permute_labels(&labels, 42);
        let c = permute_labels(&labels, 43);
        assert_eq!(a, b);
        assert_ne!(a, c);

        let mut sorted_orig = labels.clone();
        let mut sorted_perm = a.clone();
        sorted_orig.sort_unstable();
        sorted_perm.sort_unstable();
        assert_eq!(sorted_orig, sorted_perm);

        // Must have roughly 1/4 exact matches with original labels (never 0 like cyclic shift).
        let matches = labels.iter().zip(&a).filter(|(x, y)| x == y).count();
        assert!(
            matches > 25 && matches < 75,
            "expected ~50 matches out of 200, got {matches}"
        );
    }

    #[test]
    fn student_t_critical_values_match_exact_quantiles_and_sparse_depth2_bound() {
        assert!((student_t_crit_95(7) - 2.3646).abs() < 1e-4);
        assert!((student_t_crit_95(19) - 2.0930).abs() < 1e-4);
        assert!((student_t_crit_95(30) - 2.0423).abs() < 1e-4);
        assert!((student_t_crit_95(100) - 1.9840).abs() < 1e-4);

        // Exact v1 sparse-p0.50-d1-8-s4 depth 2 soft accuracies (n = 8, df = 7).
        // Under normal z = 1.96 this gave lower_95 = 0.6553 (spurious pass >= 0.65).
        // Under Student's t_{0.975, 7} = 2.3646 it yields lower_95 = 0.6308 (< 0.65).
        let sparse_d2 = [
            0.685_f32, 0.4825, 0.8575, 0.6375, 0.945, 1.0, 0.8475, 0.7375,
        ];
        let summary = summarize_sample(&sparse_d2);
        assert!(
            (summary.lower_95 - 0.6308).abs() < 5e-4,
            "expected lower_95 ~ 0.6308, got {:.6}",
            summary.lower_95
        );
        assert!(summary.lower_95 < 0.65);
    }

    #[test]
    fn contiguous_d_star_stops_at_first_failing_depth() {
        // Depth 1 fails, depth 2 passes -> must return None.
        let none_when_d1_fails = contiguous_d_star(1, 8, |depth| depth == 2);
        assert_eq!(none_when_d1_fails, None);

        // Depths 1, 2 pass, depth 3 fails, depth 4 passes -> must return Some(2).
        let stops_at_gap = contiguous_d_star(1, 8, |depth| matches!(depth, 1 | 2 | 4));
        assert_eq!(stops_at_gap, Some(2));

        // Window starting at min_depth = 5.
        let deep_window = contiguous_d_star(5, 8, |depth| matches!(depth, 5 | 6 | 8));
        assert_eq!(deep_window, Some(6));
    }

    #[test]
    fn apply_clamped_deltas_clamps_active_weights_and_preserves_inactive() {
        let mut weights = vec![1.5, -1.8, 0.0, 0.5];
        let deltas = vec![1.0, -1.0, 5.0, -0.25];
        let active = vec![true, true, false, true];
        apply_clamped_deltas(&mut weights, &deltas, Some(&active));
        assert_eq!(weights, vec![2.0, -2.0, 0.0, 0.25]);
    }

    #[test]
    fn render_control_arms_markdown_emits_expected_table() {
        let md = render_control_arms_markdown(
            "Control arms",
            &[ControlArmRow {
                group: "baseline-dense-d1-8-s4".to_string(),
                temperature: "soft".to_string(),
                arm: "shuffled-label".to_string(),
                min_depth: 1,
                d_star: None,
                min_depth_mean: Some(0.2512),
                min_depth_lower_95: Some(0.2210),
                best_mean: Some(0.2600),
                best_lower_95: Some(0.2300),
            }],
        );
        assert!(md.contains("## Control arms"));
        assert!(md.contains("shuffled-label"));
        assert!(md.contains("0.2512"));
        assert!(md.contains("| none |"));
    }
}
