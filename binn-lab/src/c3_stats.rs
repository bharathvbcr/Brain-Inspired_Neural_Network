//! Shared CI-gated contiguous `D*` statistics for C3 credit-depth harnesses.
//!
//! Replaces un-gated point-mean `D*` selection with two-sided 95% Student-t
//! confidence intervals across seeds and enforces shallower-depth monotonicity:
//! a reported `D*` requires EVERY depth `1..=D*` to satisfy
//! `ci_lower >= accuracy_floor` with at least two seeds.

use std::collections::BTreeMap;

use crate::runner::mean_var;

/// Two-sided 95% Student-t critical value `t_{0.975, df}` for `df >= 1`.
///
/// Uses exact tabulated values for `df = 1..=30` and the Cornish-Fisher
/// asymptotic expansion for `df > 30` (max error < 1e-4).
pub fn t_critical_95(df: usize) -> f32 {
    const TABLE: [f32; 30] = [
        12.706_205, // df = 1
        4.302_653,  // df = 2
        3.182_446,  // df = 3
        2.776_445,  // df = 4
        2.570_582,  // df = 5
        2.446_912,  // df = 6
        2.364_624,  // df = 7
        2.306_004,  // df = 8
        2.262_157,  // df = 9
        2.228_139,  // df = 10
        2.200_985,  // df = 11
        2.178_813,  // df = 12
        2.160_369,  // df = 13
        2.144_787,  // df = 14
        2.131_45,   // df = 15
        2.119_905,  // df = 16
        2.109_816,  // df = 17
        2.100_922,  // df = 18
        2.093_024,  // df = 19
        2.085_963,  // df = 20
        2.079_614,  // df = 21
        2.073_873,  // df = 22
        2.068_658,  // df = 23
        2.063_899,  // df = 24
        2.059_539,  // df = 25
        2.055_529,  // df = 26
        2.051_831,  // df = 27
        2.048_407,  // df = 28
        2.045_23,   // df = 29
        2.042_272,  // df = 30
    ];
    if df == 0 {
        return f32::INFINITY;
    }
    if df <= TABLE.len() {
        TABLE[df - 1]
    } else {
        let d = df as f32;
        1.959_964 + 2.372_27 / d + 2.822_5 / (d * d)
    }
}

/// Summary of seed-level accuracies at a single compositional depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthCiSummary {
    pub depth: usize,
    pub n_seeds: usize,
    pub mean: f32,
    pub variance: f32,
    /// Two-sided 95% Student-t CI lower bound (0.0 when `n_seeds < 2`).
    pub ci_lower: f32,
    /// Two-sided 95% Student-t CI upper bound (1.0 when `n_seeds == 1`, 0.0 when empty).
    pub ci_upper: f32,
}

/// Compute mean, sample variance, and two-sided 95% Student-t CI across seeds.
pub fn summarize_seed_accuracies(depth: usize, seed_accuracies: &[f32]) -> DepthCiSummary {
    let n = seed_accuracies.len();
    if n == 0 {
        return DepthCiSummary {
            depth,
            n_seeds: 0,
            mean: 0.0,
            variance: 0.0,
            ci_lower: 0.0,
            ci_upper: 0.0,
        };
    }
    let (mean, variance) = mean_var(seed_accuracies);
    if n < 2 {
        return DepthCiSummary {
            depth,
            n_seeds: n,
            mean,
            variance: 0.0,
            ci_lower: 0.0,
            ci_upper: 1.0,
        };
    }
    let se = (variance.max(0.0) / n as f32).sqrt();
    let half_width = t_critical_95(n - 1) * se;
    DepthCiSummary {
        depth,
        n_seeds: n,
        mean,
        variance,
        ci_lower: (mean - half_width).clamp(0.0, 1.0),
        ci_upper: (mean + half_width).clamp(0.0, 1.0),
    }
}

/// Contiguous CI-gated `D*` evaluator.
///
/// Returns `Some(d_star)` iff EVERY depth `1..=d_star` is present in `summaries`,
/// has `n_seeds >= 2`, and satisfies `ci_lower >= accuracy_floor`.
/// Returns `None` if depth 1 is missing or fails the 95% t-CI lower bound.
pub fn compute_ci_gated_d_star(summaries: &[DepthCiSummary], accuracy_floor: f32) -> Option<usize> {
    let by_depth: BTreeMap<usize, DepthCiSummary> =
        summaries.iter().copied().map(|s| (s.depth, s)).collect();
    let mut expected = 1usize;
    let mut d_star = None;
    while let Some(s) = by_depth.get(&expected) {
        if s.n_seeds >= 2 && s.ci_lower.is_finite() && s.ci_lower >= accuracy_floor {
            d_star = Some(expected);
            expected += 1;
        } else {
            break;
        }
    }
    d_star
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_critical_matches_standard_values() {
        assert!((t_critical_95(1) - 12.706_205).abs() < 1e-4);
        assert!((t_critical_95(19) - 2.093_024).abs() < 1e-4);
        assert!((t_critical_95(30) - 2.042_272).abs() < 1e-4);
        assert!((t_critical_95(100) - 1.984).abs() < 2e-3);
    }

    #[test]
    fn ci_lower_gates_out_high_variance_point_mean() {
        // Mean is 0.72 >= 0.65, but variance across 5 seeds pulls 95% t-CI lower bound below 0.65.
        let d1 = summarize_seed_accuracies(1, &[0.95, 0.96, 0.94, 0.95, 0.97]);
        let d2 = summarize_seed_accuracies(2, &[0.50, 0.90, 0.55, 0.85, 0.80]);
        assert!(d2.mean >= 0.65);
        assert!(d2.ci_lower < 0.65, "ci_lower={}", d2.ci_lower);
        assert_eq!(compute_ci_gated_d_star(&[d1, d2], 0.65), Some(1));
    }

    #[test]
    fn enforces_shallower_depth_monotonicity() {
        // Depth 1 fails CI lower bound while depths 2 and 3 pass: D* must be None.
        let d1 = summarize_seed_accuracies(1, &[0.55, 0.60, 0.58, 0.62, 0.59]);
        let d2 = summarize_seed_accuracies(2, &[0.95, 0.96, 0.97, 0.94, 0.96]);
        let d3 = summarize_seed_accuracies(3, &[0.90, 0.92, 0.91, 0.93, 0.90]);
        assert_eq!(compute_ci_gated_d_star(&[d1, d2, d3], 0.65), None);

        // Depth 1 passes, depth 2 fails, depth 3 passes: D* must stop at 1.
        let d1_ok = summarize_seed_accuracies(1, &[0.95, 0.96, 0.94, 0.95, 0.97]);
        let d2_fail = summarize_seed_accuracies(2, &[0.55, 0.60, 0.58, 0.62, 0.59]);
        assert_eq!(
            compute_ci_gated_d_star(&[d1_ok, d2_fail, d3], 0.65),
            Some(1)
        );
    }

    #[test]
    fn single_seed_cannot_claim_ci_gated_d_star() {
        let d1 = summarize_seed_accuracies(1, &[1.0]);
        assert_eq!(d1.ci_lower, 0.0);
        assert_eq!(compute_ci_gated_d_star(&[d1], 0.65), None);
    }

    #[test]
    fn published_c3v2_depth3_broadcast_fails_95pct_t_ci() {
        // Published c3v2 broadcast-three-factor depth 3: mean=0.7371, var=0.052049, n=20.
        // SE = sqrt(0.052049/20) = 0.05101, t_19 = 2.093024 => ci_lower = 0.6303 < 0.65.
        let se = (0.052_049f32 / 20.0).sqrt();
        let ci_lower = 0.7371 - t_critical_95(19) * se;
        assert!(ci_lower < 0.65, "expected ci_lower < 0.65, got {ci_lower}");
    }
}
