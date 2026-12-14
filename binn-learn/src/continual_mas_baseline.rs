//! Memory Aware Synapses (MAS) continual learning baseline.
//!
//! **GC1 exempt** (`*_baseline.rs`). Never referenced from `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` learning code.
//!
//! Estimates parameter importance via unsupervised output-norm sensitivity
//! `Omega_k += (1/N) sum |d(0.5 * ||f(x)||_2^2) / dtheta_k|` on [`ContinualLifNet`].

use crate::continual_lif_baseline::{ContinualLifConfig, ContinualLifNet};

/// Stable label for Memory Aware Synapses continual baseline.
pub const CONTINUAL_MAS_BASELINE_LABEL: &str = "CONTINUAL_MAS_OUTPUT_NORM_BASELINE";

/// Pure-Rust MAS baseline on a parameter-matched surrogate-LIF network.
#[derive(Clone, Debug)]
pub struct ContinualMasBaseline {
    net: ContinualLifNet,
    lr: f32,
    mas_lambda: f32,
    omega: Vec<f32>,
    theta_star: Vec<f32>,
    consolidated: bool,
    sparsity_sum: f64,
    sparsity_steps: u64,
}

impl ContinualMasBaseline {
    pub fn new(cfg: ContinualLifConfig, mas_lambda: f32) -> Self {
        assert!(cfg.lr > 0.0 && mas_lambda >= 0.0);
        let net = ContinualLifNet::new(cfg);
        let n = net.n_params();
        let theta_star = net.theta.clone();
        Self {
            net,
            lr: cfg.lr,
            mas_lambda,
            omega: vec![0.0; n],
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

    /// Total memory footprint in bytes (weights + omega + theta_star).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.net.param_memory_bytes()
            + (self.omega.len() + self.theta_star.len()) * std::mem::size_of::<f32>()
    }

    /// Mean observed `activity_sparsity` across training steps (GC7).
    pub fn mean_activity_sparsity(&self) -> f32 {
        if self.sparsity_steps == 0 {
            0.0
        } else {
            (self.sparsity_sum / self.sparsity_steps as f64) as f32
        }
    }

    /// Observe one labeled spatiotemporal example `[t × n_in]`.
    pub fn observe(&mut self, frames: &[f32], t: usize, label: u32) {
        let cache = self.net.forward(frames, t);
        self.sparsity_sum += f64::from(cache.activity_sparsity);
        self.sparsity_steps += 1;
        let dlogits = ContinualLifNet::ce_dlogits(&cache.logits, label);
        let mut grad = self.net.backward_from_dlogits(frames, &cache, &dlogits);
        if self.consolidated && self.mas_lambda > 0.0 {
            for i in 0..grad.len() {
                grad[i] +=
                    self.mas_lambda * self.omega[i] * (self.net.theta[i] - self.theta_star[i]);
            }
        }
        self.net.apply_grad_step(&grad, self.lr);
    }

    /// Unsupervised consolidation: accumulate `|d(0.5 * ||f(x)||_2^2) / dtheta|` over unlabeled inputs.
    pub fn consolidate_task(&mut self, unlabeled_samples: &[(&[f32], usize)]) {
        if unlabeled_samples.is_empty() {
            return;
        }
        let n = self.net.n_params();
        let mut task_omega = vec![0.0f32; n];
        for &(frames, t) in unlabeled_samples {
            let cache = self.net.forward(frames, t);
            // d(0.5 * sum_c logit_c^2) / d logit_c = logit_c (label-free).
            let grad = self
                .net
                .backward_from_dlogits(frames, &cache, &cache.logits);
            for i in 0..n {
                task_omega[i] += grad[i].abs();
            }
        }
        let inv_n = 1.0 / unlabeled_samples.len() as f32;
        for i in 0..n {
            self.omega[i] += task_omega[i] * inv_n;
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

    #[test]
    fn mas_computes_unsupervised_sensitivity_deterministically() {
        let cfg = ContinualLifConfig::new(4, 12, 4, 23);
        let mut a = ContinualMasBaseline::new(cfg, 1.0);
        let mut b = ContinualMasBaseline::new(cfg, 1.0);
        let mut f = vec![0.1f32; 16];
        for tt in 0..4 {
            f[tt * 4 + 2] = 0.9;
        }
        for _ in 0..8 {
            a.observe(&f, 4, 2);
            b.observe(&f, 4, 2);
        }
        let unlabeled = vec![(f.as_slice(), 4)];
        a.consolidate_task(&unlabeled);
        b.consolidate_task(&unlabeled);
        assert!(a.omega.iter().any(|&v| v > 0.0));
        assert_eq!(a.omega, b.omega);
        assert_eq!(a.net.theta, b.net.theta);
    }
}
