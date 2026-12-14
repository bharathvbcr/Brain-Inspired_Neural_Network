//! Diagonal Fisher Elastic Weight Consolidation (EWC) baseline.
//!
//! **GC1 exempt** (`*_baseline.rs`). Never referenced from `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` learning code.
//!
//! Runs on [`ContinualLifNet`] (parameter-matched recurrent/feedforward
//! surrogate-LIF network) with online diagonal Fisher accumulation across tasks.

use crate::continual_lif_baseline::{ContinualLifConfig, ContinualLifNet};

/// Stable label for diagonal-Fisher EWC continual baseline.
pub const CONTINUAL_EWC_BASELINE_LABEL: &str = "CONTINUAL_EWC_DIAGONAL_FISHER_BASELINE";

/// Pure-Rust diagonal Fisher EWC baseline on a parameter-matched surrogate-LIF network.
#[derive(Clone, Debug)]
pub struct ContinualEwcBaseline {
    net: ContinualLifNet,
    lr: f32,
    ewc_lambda: f32,
    fisher: Vec<f32>,
    theta_star: Vec<f32>,
    consolidated: bool,
    sparsity_sum: f64,
    sparsity_steps: u64,
}

impl ContinualEwcBaseline {
    pub fn new(cfg: ContinualLifConfig, ewc_lambda: f32) -> Self {
        assert!(cfg.lr > 0.0 && ewc_lambda >= 0.0);
        let net = ContinualLifNet::new(cfg);
        let n = net.n_params();
        let theta_star = net.theta.clone();
        Self {
            net,
            lr: cfg.lr,
            ewc_lambda,
            fisher: vec![0.0; n],
            theta_star,
            consolidated: false,
            sparsity_sum: 0.0,
            sparsity_steps: 0,
        }
    }

    #[inline]
    pub fn n_params(&self) -> usize {
        self.net.n_params()
    }

    /// Total memory footprint in bytes (weights + diagonal Fisher + anchor weights).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.net.param_memory_bytes()
            + (self.fisher.len() + self.theta_star.len()) * std::mem::size_of::<f32>()
    }

    /// Mean observed `activity_sparsity` across training steps (GC7).
    pub fn mean_activity_sparsity(&self) -> f32 {
        if self.sparsity_steps == 0 {
            0.0
        } else {
            (self.sparsity_sum / self.sparsity_steps as f64) as f32
        }
    }

    /// Observe one spatiotemporal example `[t × n_in]` with target `label`.
    pub fn observe(&mut self, frames: &[f32], t: usize, label: u32) {
        let cache = self.net.forward(frames, t);
        self.sparsity_sum += f64::from(cache.activity_sparsity);
        self.sparsity_steps += 1;
        let dlogits = ContinualLifNet::ce_dlogits(&cache.logits, label);
        let mut grad = self.net.backward_from_dlogits(frames, &cache, &dlogits);
        if self.consolidated && self.ewc_lambda > 0.0 {
            for i in 0..grad.len() {
                grad[i] +=
                    self.ewc_lambda * self.fisher[i] * (self.net.theta[i] - self.theta_star[i]);
            }
        }
        self.net.apply_grad_step(&grad, self.lr);
    }

    /// Accumulate empirical diagonal Fisher information on the completed task and snapshot weights.
    pub fn consolidate_task(&mut self, task_samples: &[(&[f32], usize, u32)]) {
        if task_samples.is_empty() {
            return;
        }
        let n = self.net.n_params();
        let mut task_fisher = vec![0.0f32; n];
        for &(frames, t, label) in task_samples {
            let cache = self.net.forward(frames, t);
            let dlogits = ContinualLifNet::ce_dlogits(&cache.logits, label);
            let grad = self.net.backward_from_dlogits(frames, &cache, &dlogits);
            for i in 0..n {
                task_fisher[i] += grad[i] * grad[i];
            }
        }
        let inv_n = 1.0 / task_samples.len() as f32;
        for i in 0..n {
            // Online EWC accumulation with gentle damping for numerical stability.
            self.fisher[i] = 0.9 * self.fisher[i] + task_fisher[i] * inv_n;
        }
        self.theta_star.clone_from(&self.net.theta);
        self.consolidated = true;
    }

    pub fn predict(&self, frames: &[f32], t: usize) -> u32 {
        self.net.predict_with_sparsity(frames, t).0
    }

    pub fn evaluate_with_sparsity(&self, probe: &[(&[f32], usize, u32)]) -> (f32, f32) {
        self.net.evaluate_with_sparsity(probe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pattern(n_in: usize, t: usize, label: u32) -> Vec<f32> {
        let mut f = vec![0.05f32; t * n_in];
        for tt in 0..t {
            f[tt * n_in + (label as usize % n_in)] = 0.95;
        }
        f
    }

    #[test]
    fn ewc_accumulates_fisher_and_preserves_determinism() {
        let cfg = ContinualLifConfig::new(4, 12, 4, 42);
        let mut a = ContinualEwcBaseline::new(cfg, 10.0);
        let mut b = ContinualEwcBaseline::new(cfg, 10.0);
        let p0 = make_pattern(4, 4, 0);
        let p1 = make_pattern(4, 4, 1);
        for _ in 0..10 {
            a.observe(&p0, 4, 0);
            b.observe(&p0, 4, 0);
            a.observe(&p1, 4, 1);
            b.observe(&p1, 4, 1);
        }
        let refs = vec![(p0.as_slice(), 4, 0u32), (p1.as_slice(), 4, 1u32)];
        a.consolidate_task(&refs);
        b.consolidate_task(&refs);
        assert!(a.fisher.iter().any(|&v| v > 0.0));
        assert_eq!(a.net.theta, b.net.theta);
        assert_eq!(a.fisher, b.fisher);
        assert!(a.memory_bytes() > a.net.param_memory_bytes());
    }
}
