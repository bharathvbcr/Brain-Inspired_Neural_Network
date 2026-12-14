//! Capacity-matching helpers for continual learning baselines.
//!
//! Computes exact hidden-layer widths so that 1-hidden-layer gradient baselines
//! (EWC, SI, reservoir ER, DER++) match the local spiking network's disclosed
//! parameter count (`n_params_local = conn.nnz()`) within a preregistered
//! tolerance (default 5%).

/// Default preregistered parameter-matching tolerance (5%).
pub const DEFAULT_PARAM_MATCH_TOLERANCE: f64 = 0.05;

/// Result of sizing a 1-hidden-layer MLP (`n_in -> n_hidden -> n_classes`)
/// to match a target local parameter count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapacityMatch {
    /// Input dimension.
    pub n_in: usize,
    /// Selected hidden width (`>= 1`).
    pub n_hidden: usize,
    /// Output class count.
    pub n_classes: usize,
    /// Target parameter count (`n_params_local`).
    pub target_params: usize,
    /// Actual baseline parameter count (`mlp_param_count(n_in, n_hidden, n_classes)`).
    pub matched_params: usize,
    /// Relative discrepancy `|matched_params - target_params| / target_params`.
    pub relative_error: f64,
}

impl CapacityMatch {
    /// True when `relative_error <= tolerance`.
    #[inline]
    pub fn within_tolerance(&self, tolerance: f64) -> bool {
        self.relative_error <= tolerance
    }
}

/// Exact parameter count of a 1-hidden-layer MLP (`n_in -> n_hidden -> n_classes`):
/// `W1 (n_hidden * n_in) + b1 (n_hidden) + W2 (n_classes * n_hidden) + b2 (n_classes)`.
#[inline]
pub fn mlp_param_count(n_in: usize, n_hidden: usize, n_classes: usize) -> usize {
    n_hidden * (n_in + n_classes + 1) + n_classes
}

/// Choose `n_hidden >= 1` minimizing `|mlp_param_count(n_in, n_hidden, n_classes) - target_params|`.
pub fn match_mlp_hidden_width(
    target_params: usize,
    n_in: usize,
    n_classes: usize,
) -> CapacityMatch {
    assert!(
        n_in > 0 && n_classes >= 2,
        "need n_in > 0 and n_classes >= 2"
    );
    assert!(target_params > 0, "target_params must be > 0");
    let stride = n_in + n_classes + 1;
    let numer = target_params.saturating_sub(n_classes);
    let h_floor = (numer / stride).max(1);
    let h_ceil = h_floor + 1;

    let p_floor = mlp_param_count(n_in, h_floor, n_classes);
    let p_ceil = mlp_param_count(n_in, h_ceil, n_classes);
    let err_floor = p_floor.abs_diff(target_params);
    let err_ceil = p_ceil.abs_diff(target_params);

    let (n_hidden, matched_params) = if err_ceil < err_floor {
        (h_ceil, p_ceil)
    } else {
        (h_floor, p_floor)
    };
    let relative_error = matched_params.abs_diff(target_params) as f64 / target_params as f64;
    CapacityMatch {
        n_in,
        n_hidden,
        n_classes,
        target_params,
        matched_params,
        relative_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_synthetic_c2_within_five_percent() {
        // Synthetic C2: n_in=5, n_classes=5, n_params_local ~ 1800.
        let m = match_mlp_hidden_width(1800, 5, 5);
        assert!(m.within_tolerance(DEFAULT_PARAM_MATCH_TOLERANCE));
        assert_eq!(m.matched_params, mlp_param_count(5, m.n_hidden, 5));
    }

    #[test]
    fn matches_shd_fixture_and_full_within_five_percent() {
        // SHD fixture: n_in=32, n_classes=20, n_params_local ~ 2500.
        let fix = match_mlp_hidden_width(2500, 32, 20);
        assert!(
            fix.within_tolerance(DEFAULT_PARAM_MATCH_TOLERANCE),
            "fixture rel_err={}",
            fix.relative_error
        );
        // Full SHD: n_in=700, n_classes=20, n_params_local ~ 20000.
        let full = match_mlp_hidden_width(20_000, 700, 20);
        assert!(
            full.within_tolerance(DEFAULT_PARAM_MATCH_TOLERANCE),
            "full rel_err={}",
            full.relative_error
        );
    }
}
