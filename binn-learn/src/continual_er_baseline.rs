//! Algorithm-R Reservoir Experience Replay (ER) and Dark Experience Replay++ (DER++) baselines.
//!
//! **GC1 exempt** (`*_baseline.rs`). Never referenced from `binn-engine`,
//! `binn-areas`, or production `ThreeFactor` learning code.
//!
//! Uses deterministic Vitter Algorithm-R reservoir sampling seeded from
//! `binn_core::Rng` (ChaCha12) on [`ContinualLifNet`]. DER++ additionally
//! stores pre-update teacher logits `z` and minimizes MSE logit distillation
//! alongside cross-entropy replay.

use binn_core::Rng;

use crate::continual_lif_baseline::{ContinualLifConfig, ContinualLifNet};

/// Stable label for Algorithm-R reservoir Experience Replay baseline.
pub const CONTINUAL_ER_BASELINE_LABEL: &str = "CONTINUAL_ER_RESERVOIR_BASELINE";
/// Stable label for Dark Experience Replay++ (ER + logit distillation) baseline.
pub const CONTINUAL_DERPP_BASELINE_LABEL: &str = "CONTINUAL_DERPP_RESERVOIR_BASELINE";

/// Deterministic Vitter Algorithm-R reservoir buffer seeded from `binn_core::Rng`.
#[derive(Clone, Debug)]
pub struct ReservoirBuffer<T> {
    capacity: usize,
    seen: usize,
    rng: Rng,
    items: Vec<T>,
}

impl<T> ReservoirBuffer<T> {
    pub fn new(capacity: usize, seed: u64) -> Self {
        Self {
            capacity,
            seen: 0,
            rng: Rng::new(seed ^ 0x5E5E_0001),
            items: Vec::with_capacity(capacity),
        }
    }

    pub fn insert(&mut self, item: T) {
        if self.capacity == 0 {
            return;
        }
        self.seen = self.seen.saturating_add(1);
        if self.items.len() < self.capacity {
            self.items.push(item);
        } else {
            let slot = self.rng.gen_index(self.seen);
            if slot < self.capacity {
                self.items[slot] = item;
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn seen(&self) -> usize {
        self.seen
    }

    pub fn items(&self) -> &[T] {
        &self.items
    }

    /// Sample up to `k` indices with replacement deterministically.
    pub fn sample_indices(&mut self, k: usize) -> Vec<usize> {
        if self.items.is_empty() || k == 0 {
            return Vec::new();
        }
        (0..k)
            .map(|_| self.rng.gen_index(self.items.len()))
            .collect()
    }
}

#[derive(Clone, Debug)]
struct ErSample {
    frames: Vec<f32>,
    t: usize,
    label: u32,
    logits: Vec<f32>,
}

/// Pure-Rust ER / DER++ baseline on a parameter-matched surrogate-LIF network.
#[derive(Clone, Debug)]
pub struct ContinualErBaseline {
    net: ContinualLifNet,
    lr: f32,
    replay_batch: usize,
    alpha_distill: f32,
    beta_replay: f32,
    reservoir: ReservoirBuffer<ErSample>,
    sparsity_sum: f64,
    sparsity_steps: u64,
}

/// Type alias for DER++ (configured with `alpha_distill > 0.0`).
pub type ContinualDerPpBaseline = ContinualErBaseline;

impl ContinualErBaseline {
    /// Construct a pure Experience Replay (ER) baseline (`alpha_distill = 0.0`).
    pub fn new_er(cfg: ContinualLifConfig, replay_capacity: usize, replay_batch: usize) -> Self {
        Self::new_with_weights(cfg, replay_capacity, replay_batch, 0.0, 1.0)
    }

    /// Construct a Dark Experience Replay++ (DER++) baseline with logit distillation.
    pub fn new_der_pp(
        cfg: ContinualLifConfig,
        replay_capacity: usize,
        replay_batch: usize,
        alpha_distill: f32,
        beta_replay: f32,
    ) -> Self {
        Self::new_with_weights(
            cfg,
            replay_capacity,
            replay_batch,
            alpha_distill,
            beta_replay,
        )
    }

    fn new_with_weights(
        cfg: ContinualLifConfig,
        replay_capacity: usize,
        replay_batch: usize,
        alpha_distill: f32,
        beta_replay: f32,
    ) -> Self {
        assert!(cfg.lr > 0.0 && alpha_distill >= 0.0 && beta_replay >= 0.0);
        let net = ContinualLifNet::new(cfg);
        let seed = cfg.seed
            ^ if alpha_distill > 0.0 {
                0xDE80_1100
            } else {
                0xE800_1100
            };
        Self {
            net,
            lr: cfg.lr,
            replay_batch: replay_batch.max(1),
            alpha_distill,
            beta_replay,
            reservoir: ReservoirBuffer::new(replay_capacity, seed),
            sparsity_sum: 0.0,
            sparsity_steps: 0,
        }
    }

    #[inline]
    pub fn is_der_pp(&self) -> bool {
        self.alpha_distill > 0.0
    }

    #[inline]
    pub fn label(&self) -> &'static str {
        if self.is_der_pp() {
            CONTINUAL_DERPP_BASELINE_LABEL
        } else {
            CONTINUAL_ER_BASELINE_LABEL
        }
    }

    #[inline]
    pub fn n_params(&self) -> usize {
        self.net.n_params()
    }

    #[inline]
    pub fn replay_len(&self) -> usize {
        self.reservoir.len()
    }

    #[inline]
    pub fn replay_capacity(&self) -> usize {
        self.reservoir.capacity()
    }

    /// Total memory footprint in bytes (weights + stored reservoir frames & logits).
    pub fn memory_bytes(&self) -> usize {
        let buf_bytes: usize = self
            .reservoir
            .items()
            .iter()
            .map(|s| {
                (s.frames.len() + s.logits.len()) * std::mem::size_of::<f32>()
                    + std::mem::size_of::<u32>()
                    + std::mem::size_of::<usize>()
            })
            .sum();
        self.net.param_memory_bytes() + buf_bytes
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
        let saved_logits = cache.logits.clone();
        let dlogits = ContinualLifNet::ce_dlogits(&cache.logits, label);
        let mut grad = self.net.backward_from_dlogits(frames, &cache, &dlogits);

        // Sample from deterministic reservoir for ER / DER++ rehearsal.
        if !self.reservoir.is_empty() {
            let k = self.replay_batch.min(self.reservoir.len());
            let indices = self.reservoir.sample_indices(k);
            let inv_k = 1.0 / k as f32;
            for idx in indices {
                let sample = &self.reservoir.items()[idx];
                let r_cache = self.net.forward(&sample.frames, sample.t);
                let mut r_dlogits = vec![0.0f32; self.net.n_classes];
                if self.beta_replay > 0.0 {
                    let ce = ContinualLifNet::ce_dlogits(&r_cache.logits, sample.label);
                    for c in 0..self.net.n_classes {
                        r_dlogits[c] += self.beta_replay * inv_k * ce[c];
                    }
                }
                if self.alpha_distill > 0.0 {
                    for c in 0..self.net.n_classes {
                        // d(0.5 * (z_now - z_old)^2) / dz_now = z_now - z_old
                        r_dlogits[c] +=
                            self.alpha_distill * inv_k * (r_cache.logits[c] - sample.logits[c]);
                    }
                }
                let r_grad = self
                    .net
                    .backward_from_dlogits(&sample.frames, &r_cache, &r_dlogits);
                for (dst, &rg) in grad.iter_mut().zip(r_grad.iter()) {
                    *dst += rg;
                }
            }
        }

        self.net.apply_grad_step(&grad, self.lr);
        self.reservoir.insert(ErSample {
            frames: frames.to_vec(),
            t,
            label,
            logits: saved_logits,
        });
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
    fn reservoir_retains_early_classes_unlike_fifo() {
        let mut buf = ReservoirBuffer::new(32, 7);
        for class in 0..5u32 {
            for _ in 0..80 {
                buf.insert(class);
            }
        }
        assert_eq!(buf.len(), 32);
        // Under FIFO, classes 0..3 would be completely evicted (0 items).
        // Under Algorithm R, early classes remain represented.
        let early_count = buf.items().iter().filter(|&&c| c < 4).count();
        assert!(
            early_count >= 15,
            "expected reservoir to retain early classes, got only {early_count}/32"
        );
    }

    #[test]
    fn er_and_derpp_are_deterministic_and_bounded() {
        let cfg = ContinualLifConfig::new(4, 10, 4, 31);
        let mut er_a = ContinualErBaseline::new_er(cfg, 16, 2);
        let mut er_b = ContinualErBaseline::new_er(cfg, 16, 2);
        let mut der_a = ContinualDerPpBaseline::new_der_pp(cfg, 16, 2, 0.5, 0.5);
        let mut der_b = ContinualDerPpBaseline::new_der_pp(cfg, 16, 2, 0.5, 0.5);

        for c in 0..4u32 {
            let mut f = vec![0.05f32; 16];
            for tt in 0..4 {
                f[tt * 4 + c as usize] = 0.95;
            }
            for _ in 0..6 {
                er_a.observe(&f, 4, c);
                er_b.observe(&f, 4, c);
                der_a.observe(&f, 4, c);
                der_b.observe(&f, 4, c);
            }
        }
        assert_eq!(er_a.replay_len(), 16);
        assert_eq!(der_a.replay_len(), 16);
        assert_eq!(er_a.net.theta, er_b.net.theta);
        assert_eq!(der_a.net.theta, der_b.net.theta);
        assert_eq!(er_a.label(), CONTINUAL_ER_BASELINE_LABEL);
        assert_eq!(der_a.label(), CONTINUAL_DERPP_BASELINE_LABEL);
    }
}
