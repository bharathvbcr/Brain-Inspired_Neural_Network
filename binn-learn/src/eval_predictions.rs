//! Shared per-sample evaluation carrier for readout degeneracy audits.
//!
//! Every binary and multiclass trainer in `binn-learn` returns an
//! [`EvalPredictions`] alongside its scalar summary so `binn-lab` can build a
//! sealed `AuditedAccuracy` without trusting a bare `f32`.

/// Uniform per-sample predictions, ground-truth labels, and pre-readout state
/// digests produced by an evaluation pass.
///
/// Binary tasks encode `false` as `0` and `true` as `1`; multiclass tasks
/// encode class indices `0..n_classes`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvalPredictions {
    /// Predicted class index per evaluated sample.
    pub predictions: Vec<u32>,
    /// Ground-truth class index per evaluated sample.
    pub truths: Vec<u32>,
    /// Pre-readout network state FNV-1a digest per evaluated sample.
    pub state_digests: Vec<u64>,
}

impl EvalPredictions {
    /// Construct from aligned per-sample vectors.
    ///
    /// # Panics
    ///
    /// Panics if `predictions.len() != truths.len()` or
    /// `state_digests.len() != predictions.len()`.
    pub fn new(predictions: Vec<u32>, truths: Vec<u32>, state_digests: Vec<u64>) -> Self {
        assert_eq!(
            predictions.len(),
            truths.len(),
            "predictions and truths must have the same length"
        );
        assert_eq!(
            state_digests.len(),
            predictions.len(),
            "state_digests and predictions must have the same length"
        );
        Self {
            predictions,
            truths,
            state_digests,
        }
    }

    /// Empty carrier for diverged runs that produced no valid evaluation pass.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Construct from binary predictions and ground truths.
    pub fn from_binary(predictions: &[bool], truths: &[bool], state_digests: Vec<u64>) -> Self {
        Self::new(
            predictions.iter().map(|&p| u32::from(p)).collect(),
            truths.iter().map(|&t| u32::from(t)).collect(),
            state_digests,
        )
    }

    /// Number of evaluated samples.
    pub fn len(&self) -> usize {
        self.predictions.len()
    }

    /// Whether zero samples were evaluated.
    pub fn is_empty(&self) -> bool {
        self.predictions.is_empty()
    }

    /// Raw accuracy computed directly from the stored predictions and truths.
    pub fn accuracy(&self) -> f32 {
        if self.predictions.is_empty() {
            return 0.0;
        }
        let correct = self
            .predictions
            .iter()
            .zip(self.truths.iter())
            .filter(|(p, t)| p == t)
            .count();
        correct as f32 / self.predictions.len() as f32
    }

    /// FNV-1a fingerprint over a slice of `f32` pre-readout state values.
    ///
    /// Canonicalises NaNs to `0` so bit patterns remain deterministic.
    pub fn digest_f32(state: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &v in state {
            let bits = if v.is_nan() { 0 } else { v.to_bits() } as u64;
            hash ^= bits;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }

    /// FNV-1a fingerprint over a slice of `u32` winner/index values.
    pub fn digest_indices(indices: &[u32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &i in indices {
            hash ^= i as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_predictions_accuracy_and_digests() {
        let d0 = EvalPredictions::digest_f32(&[0.1, 0.2]);
        let d1 = EvalPredictions::digest_f32(&[0.3, 0.4]);
        assert_ne!(d0, d1);
        let eval = EvalPredictions::new(vec![0, 1, 1, 0], vec![0, 1, 0, 0], vec![d0, d1, d0, d1]);
        assert_eq!(eval.len(), 4);
        assert!((eval.accuracy() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn nan_canonicalisation_is_deterministic() {
        let a = EvalPredictions::digest_f32(&[f32::NAN, 1.0]);
        let b = EvalPredictions::digest_f32(&[0.0, 1.0]);
        assert_eq!(a, b);
    }
}
