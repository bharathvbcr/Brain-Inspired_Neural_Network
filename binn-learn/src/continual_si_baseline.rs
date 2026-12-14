//! Online Synaptic Intelligence (SI) continual learning baseline.
//!
//! **GC1 exempt** (`*_baseline.rs`). Never referenced from `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` learning code.
//!
//! Tracks the online path integral `w_k += -g_k * delta_theta_k` during each
//! task and consolidates importance `Omega_k += max(0, w_k) / ((theta_k - theta*_k)^2 + xi)`
//! at task boundaries on [`ContinualLifNet`].

use crate::continual_lif_baseline::{ContinualLifConfig, ContinualLifNet};

/// Stable label for online Synaptic Intelligence continual baseline.
pub const CONTINUAL_SI_BASELINE_LABEL: &str = "CONTINUAL_SI_ONLINE_BASELINE";

/// Pure-Rust Synaptic Intelligence baseline on a parameter-matched surrogate-LIF network.
#[derive(Clone, Debug)]
pub struct ContinualSiBaseline {
    net: ContinualLifNet,
    lr: f32,
    si_c: f32,
    xi: f32,
    omega: Vec<f32>,
    small_omega: Vec<f32>,
    theta_star: Vec<f32>,
    consolidated: bool,
    sparsity_sum: f64,
    sparsity_steps: u64,
}

impl ContinualSiBaseline {
    pub fn new(cfg: ContinualLifConfig, si_c: f32, xi: f32) -> Self {
        assert!(cfg.lr > 0.0 && si_c >= 0.0 && xi > 0.0);
        let net = ContinualLifNet::new(cfg);
        let n = net.n_params();
        let theta_star = net.theta.clone();
        Self {
            net,
            lr: cfg.lr,
            si_c,
            xi,
            omega: vec![0.0; n],
            small_omega: vec![0.0; n],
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

    /// Total memory footprint in bytes (weights + omega + small_omega + theta_star).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.net.param_memory_bytes()
            + (self.omega.len() + self.small_omega.len() + self.theta_star.len())
                * std::mem::size_of::<f32>()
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
        let grad_ce = self.net.backward_from_dlogits(frames, &cache, &dlogits);
        let mut total_grad = grad_ce.clone();
        if self.consolidated && self.si_c > 0.0 {
            for i in 0..total_grad.len() {
                total_grad[i] +=
                    self.si_c * self.omega[i] * (self.net.theta[i] - self.theta_star[i]);
            }
        }
        let prev_theta = self.net.theta.clone();
        self.net.apply_grad_step(&total_grad, self.lr);
        for i in 0..self.small_omega.len() {
            let delta = self.net.theta[i] - prev_theta[i];
            self.small_omega[i] += -grad_ce[i] * delta;
        }
    }

    /// Consolidate path integral `small_omega` into importance `omega` and snapshot weights.
    pub fn consolidate_task(&mut self) {
        for i in 0..self.omega.len() {
            let delta = self.net.theta[i] - self.theta_star[i];
            let contrib = self.small_omega[i].max(0.0) / (delta * delta + self.xi);
            self.omega[i] += contrib;
            self.small_omega[i] = 0.0;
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
    fn si_updates_omega_and_is_deterministic() {
        let cfg = ContinualLifConfig::new(4, 12, 4, 19);
        let mut a = ContinualSiBaseline::new(cfg, 1.0, 0.1);
        let mut b = ContinualSiBaseline::new(cfg, 1.0, 0.1);
        let mut f = vec![0.1f32; 16];
        for tt in 0..4 {
            f[tt * 4] = 0.9;
        }
        for _ in 0..8 {
            a.observe(&f, 4, 0);
            b.observe(&f, 4, 0);
        }
        a.consolidate_task();
        b.consolidate_task();
        assert!(a.omega.iter().any(|&v| v > 0.0));
        assert_eq!(a.omega, b.omega);
        assert_eq!(a.net.theta, b.net.theta);
    }
}
