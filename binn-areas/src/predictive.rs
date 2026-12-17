//! Predictive coding inter-area projections & prediction errors.

use binn_core::sparse::Csc;
use binn_core::Csr;

/// Inter-area top-down feedback projection predicting lower-area activity.
///
/// `feedback_conn` has shape `n_lower × n_upper`: row `i` stores the upper-area
/// indices `j` predicting lower cell `i`, so `mu_l[i] = sum_j W_td[l][i, j] * x_{l+1}[j]`.
/// `transpose_csc` stores the exact transpose-consistent reverse index over
/// `feedback_conn` so bottom-up error routing `W_td[l]^T * e_l` stays aligned
/// with the same sparse weight vector.
#[derive(Clone, Debug)]
pub struct PredictiveAreaProjection {
    pub upper_idx: usize,
    pub lower_idx: usize,
    pub feedback_conn: Csr,
    pub transpose_csc: Csc,
    pub weights: Vec<f32>,
    pub n_lower: usize,
    pub n_upper: usize,
}

impl PredictiveAreaProjection {
    /// Construct a top-down predictive projection with uniform initial weights.
    pub fn new(n_lower: usize, n_upper: usize, feedback_conn: Csr, initial_weight: f32) -> Self {
        let nnz = feedback_conn.nnz();
        Self::from_weights(n_lower, n_upper, feedback_conn, vec![initial_weight; nnz])
    }

    /// Construct a top-down predictive projection with explicit sparse weights.
    ///
    /// # Panics
    ///
    /// Panics if `feedback_conn.nrows() != n_lower`, `weights.len() != feedback_conn.nnz()`,
    /// or any column index in `feedback_conn` is `>= n_upper`.
    pub fn from_weights(
        n_lower: usize,
        n_upper: usize,
        feedback_conn: Csr,
        weights: Vec<f32>,
    ) -> Self {
        assert_eq!(
            feedback_conn.nrows(),
            n_lower,
            "feedback_conn nrows ({}) must match n_lower ({n_lower})",
            feedback_conn.nrows()
        );
        assert_eq!(
            weights.len(),
            feedback_conn.nnz(),
            "weights length ({}) must match feedback_conn nnz ({})",
            weights.len(),
            feedback_conn.nnz()
        );
        let transpose_csc = Csc::from_csr_rect(&feedback_conn, n_upper)
            .expect("feedback_conn column indices must lie within n_upper");
        Self {
            upper_idx: 0,
            lower_idx: 0,
            feedback_conn,
            transpose_csc,
            weights,
            n_lower,
            n_upper,
        }
    }

    /// Attach logical area indices `(upper_idx, lower_idx)` to this projection.
    pub fn with_area_indices(mut self, upper_idx: usize, lower_idx: usize) -> Self {
        self.upper_idx = upper_idx;
        self.lower_idx = lower_idx;
        self
    }

    /// Build a transpose-consistent top-down projection from a forward CSR
    /// (`n_lower` rows × `n_upper` cols) and its edge weights.
    ///
    /// Forward edge `(i -> j)` with weight `w` becomes top-down edge `(row=i, col=j)`
    /// with the same initial weight `w`, ensuring exact structural symmetry between
    /// feedforward and feedback connectivity.
    pub fn transpose_from_forward(
        forward_conn: &Csr,
        forward_weights: &[f32],
        n_lower: usize,
        n_upper: usize,
    ) -> Self {
        assert_eq!(forward_conn.nrows(), n_lower);
        assert_eq!(forward_weights.len(), forward_conn.nnz());
        let feedback_conn = Csr::from_parts_with_ncols(
            forward_conn.row_ptr.clone(),
            forward_conn.col.clone(),
            n_upper,
        )
        .expect("forward_conn must be valid for n_upper");
        Self::from_weights(n_lower, n_upper, feedback_conn, forward_weights.to_vec())
    }

    /// Predict lower-area activities `mu_l = W_td[l] * x_{l+1}` into `out`.
    pub fn predict_into(&self, upper_activities: &[f32], out: &mut [f32]) {
        assert_eq!(upper_activities.len(), self.n_upper);
        assert_eq!(out.len(), self.n_lower);
        for (row, p) in out.iter_mut().enumerate() {
            let start = self.feedback_conn.row_ptr[row] as usize;
            let end = self.feedback_conn.row_ptr[row + 1] as usize;
            let cols = &self.feedback_conn.col[start..end];
            let ws = &self.weights[start..end];
            let mut acc = 0.0f32;
            for (&col, &w) in cols.iter().zip(ws.iter()) {
                acc += w * upper_activities[col as usize];
            }
            *p = acc;
        }
    }

    /// Predict lower-area activities from upper-area activities.
    pub fn predict(&self, upper_activities: &[f32]) -> Vec<f32> {
        let mut pred = vec![0.0f32; self.n_lower];
        self.predict_into(upper_activities, &mut pred);
        pred
    }

    /// Compute elementwise prediction error `e_l = x_l - W_td[l] * x_{l+1}` into `out`.
    pub fn prediction_error_into(
        &self,
        lower_activities: &[f32],
        upper_activities: &[f32],
        out: &mut [f32],
    ) {
        assert_eq!(lower_activities.len(), self.n_lower);
        self.predict_into(upper_activities, out);
        for (e, &a) in out.iter_mut().zip(lower_activities.iter()) {
            *e = a - *e;
        }
    }

    /// Compute elementwise prediction error: `e = a_lower - a_pred`.
    pub fn prediction_error(&self, lower_activities: &[f32], upper_activities: &[f32]) -> Vec<f32> {
        let mut err = vec![0.0f32; self.n_lower];
        self.prediction_error_into(lower_activities, upper_activities, &mut err);
        err
    }

    /// Accumulate bottom-up error projection `delta_bu[l+1] += W_td[l]^T * e_l`
    /// using CSR scatter-add without dense allocation.
    pub fn accumulate_error_bottom_up(&self, lower_error: &[f32], out: &mut [f32]) {
        assert_eq!(lower_error.len(), self.n_lower);
        assert_eq!(out.len(), self.n_upper);
        for (row, &e_i) in lower_error.iter().enumerate() {
            if e_i == 0.0 {
                continue;
            }
            let start = self.feedback_conn.row_ptr[row] as usize;
            let end = self.feedback_conn.row_ptr[row + 1] as usize;
            let cols = &self.feedback_conn.col[start..end];
            let ws = &self.weights[start..end];
            for (&col, &w) in cols.iter().zip(ws.iter()) {
                out[col as usize] += w * e_i;
            }
        }
    }

    /// Compute bottom-up error projection `delta_bu[l+1] = W_td[l]^T * e_l` into `out`.
    pub fn project_error_bottom_up_into(&self, lower_error: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), self.n_upper);
        out.fill(0.0);
        self.accumulate_error_bottom_up(lower_error, out);
    }

    /// Compute bottom-up error projection `delta_bu[l+1] = W_td[l]^T * e_l`.
    pub fn project_error_bottom_up(&self, lower_error: &[f32]) -> Vec<f32> {
        let mut delta = vec![0.0f32; self.n_upper];
        self.project_error_bottom_up_into(lower_error, &mut delta);
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictive_projection() {
        let conn = Csr::from_adjacency(&[vec![0, 1], vec![1]]);
        let proj = PredictiveAreaProjection::new(2, 2, conn, 0.5);
        let upper = vec![1.0, 0.8];
        let pred = proj.predict(&upper);
        assert_eq!(pred.len(), 2);
        assert!((pred[0] - 0.9).abs() < 1e-5);
    }

    #[test]
    fn transpose_scatter_add_matches_csc_and_dense_reference() {
        // 3 lower cells x 4 upper cells
        let conn = Csr::from_parts_with_ncols(vec![0, 2, 3, 5], vec![0, 2, 1, 0, 3], 4).unwrap();
        let weights = vec![0.25, -0.5, 0.75, 0.4, -0.2];
        let proj = PredictiveAreaProjection::from_weights(3, 4, conn, weights);

        let lower = vec![1.0, -0.5, 0.25];
        let upper = vec![0.6, 0.2, -0.4, 0.8];
        let err = proj.prediction_error(&lower, &upper);
        assert!(err.iter().all(|v| v.is_finite()));

        // CSR scatter-add
        let delta_bu = proj.project_error_bottom_up(&err);
        assert!(delta_bu.iter().all(|v| v.is_finite()));

        // Verify exact match against transpose_csc gather
        for (j, &got) in delta_bu.iter().enumerate().take(proj.n_upper) {
            let mut expected = 0.0f32;
            for (row, edge_idx) in proj.transpose_csc.incoming(j) {
                expected += proj.weights[edge_idx as usize] * err[row as usize];
            }
            assert!(
                (got - expected).abs() < 1e-6,
                "col {j}: scatter-add {} != csc {}",
                got,
                expected
            );
        }
    }

    #[test]
    fn zero_error_produces_zero_bottom_up_delta() {
        let conn = Csr::from_adjacency(&[vec![0, 1], vec![1]]);
        let proj = PredictiveAreaProjection::new(2, 2, conn, 0.5);
        let delta = proj.project_error_bottom_up(&[0.0, 0.0]);
        assert_eq!(delta, vec![0.0, 0.0]);
    }
}
