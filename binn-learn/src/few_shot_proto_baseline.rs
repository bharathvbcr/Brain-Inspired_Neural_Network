//! Parameter-matched few-shot ProtoNet and K-shot online-BPTT baselines
//! (GC1-exempt).
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.**
//!
//! - [`FewShotProtoNetBaseline`]: nearest-centroid Prototypical Network over
//!   spiking LIF rate embeddings. Class prototypes `μ_c ∈ R^H` are written into
//!   the linear readout `(wout[c] = 2 μ_c, bout[c] = -||μ_c||^2)` so query
//!   classification is exact nearest squared Euclidean distance AND trainable
//!   parameter count equals `H * N_IN + N_WAY * H + N_WAY` (exact parity).
//! - [`FewShotOnlineBpttBaseline`]: K-shot online surrogate-BPTT fine-tuning
//!   baseline on the exact same LIF substrate, with episodic weight
//!   snapshot/restore and explicit O(T) memory reporting.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::online_sgd_bptt_baseline::OnlineSurrogateBpttBaseline;
use crate::three_factor::OnlineWorkStats;

pub const FEW_SHOT_PROTONET_LABEL: &str = "FEW_SHOT_PROTONET";
pub const FEW_SHOT_KSHOT_BPTT_LABEL: &str = "FEW_SHOT_KSHOT_ONLINE_BPTT";

const SILENCE_FREE_INPUT_SCALE: f32 = 2.8;

/// Per-episode evaluation output shared across few-shot arms.
#[derive(Clone, Debug, PartialEq)]
pub struct FewShotEpisodeOutcome {
    /// Predicted episodic class (`0..n_way`) for each query sample.
    pub query_predictions: Vec<u32>,
    /// Pre-readout hidden rate embeddings for each query sample (`StimulusProbe`).
    pub query_states: Vec<Vec<f32>>,
    /// Mean spike activity fraction across support + query (`activity_sparsity`).
    pub activity_sparsity: f32,
    /// Disjoint operation counts across support + query.
    pub work: OnlineWorkStats,
    /// Peak resident bytes during the episode.
    pub peak_memory_bytes: usize,
}

/// Parameter-matched nearest-centroid ProtoNet over spiking LIF rate embeddings.
#[derive(Clone, Debug)]
pub struct FewShotProtoNetBaseline {
    n_in: usize,
    hidden: usize,
    n_way: usize,
    alpha: f32,
    win: Vec<f32>,  // hidden × n_in
    wout: Vec<f32>, // n_way × hidden (stores 2 * prototype_c)
    bout: Vec<f32>, // n_way (stores -||prototype_c||^2)
}

impl FewShotProtoNetBaseline {
    pub fn new(n_in: usize, hidden: usize, n_way: usize, seed: u64) -> Self {
        assert!(n_in >= 1 && hidden >= 1 && n_way >= 2);
        let mut rng = Rng::new(seed ^ 0x54D0_A4C4_0000_00F1);
        let in_scale = SILENCE_FREE_INPUT_SCALE / (n_in as f32).sqrt();
        let win: Vec<f32> = (0..hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        Self {
            n_in,
            hidden,
            n_way,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            win,
            wout: vec![0.0; n_way * hidden],
            bout: vec![0.0; n_way],
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.win.len() + self.wout.len() + self.bout.len()
    }

    /// Resident bytes (O(1) in sequence length `T`).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.win.capacity() + self.wout.capacity() + self.bout.capacity())
                * std::mem::size_of::<f32>()
    }

    fn encode_rates(&self, frames: &[f32], t_len: usize) -> (Vec<f32>, f32, OnlineWorkStats) {
        let h = self.hidden;
        let n_in = self.n_in;
        assert!(t_len >= 1 && frames.len() >= t_len * n_in);
        let theta = THETA_REST;
        let mut u = vec![0.0f32; h];
        let mut rates = vec![0.0f32; h];
        let mut work = OnlineWorkStats::default();
        let mut total_spikes = 0.0f32;

        for step in 0..t_len {
            let frame = &frames[step * n_in..(step + 1) * n_in];
            let mut active_in = 0u64;
            for &x in frame {
                if x != 0.0 {
                    active_in += 1;
                }
            }
            work.source_spikes += active_in;
            work.synaptic_deliveries += active_in * h as u64;
            work.cell_updates += h as u64;

            for i in 0..h {
                let row = &self.win[i * n_in..(i + 1) * n_in];
                let mut cur = 0.0f32;
                for (j, &x) in frame.iter().enumerate() {
                    if x != 0.0 {
                        cur += row[j] * x;
                    }
                }
                let ui = self.alpha * u[i] + cur;
                let spike = if ui >= theta { 1.0f32 } else { 0.0 };
                u[i] = if spike > 0.5 { V_RESET } else { ui };
                rates[i] += spike;
                total_spikes += spike;
            }
        }
        let inv_t = 1.0 / t_len as f32;
        for r in &mut rates {
            *r *= inv_t;
        }
        let sparsity = (total_spikes / (t_len * h) as f32).clamp(0.0, 1.0);
        (rates, sparsity, work)
    }

    /// Adapt prototypes from `support` and classify `query`.
    pub fn evaluate_episode(
        &mut self,
        support: &[(&[f32], usize, u32)],
        query: &[(&[f32], usize)],
    ) -> FewShotEpisodeOutcome {
        let h = self.hidden;
        let mut centroids = vec![0.0f32; self.n_way * h];
        let mut counts = vec![0usize; self.n_way];
        let mut work = OnlineWorkStats::default();
        let mut sparsity_sum = 0.0f32;
        let mut n_samples = 0usize;

        for &(frames, t_len, label) in support {
            let c = label as usize;
            assert!(c < self.n_way);
            let (emb, sp, w) = self.encode_rates(frames, t_len);
            work.accumulate(w);
            sparsity_sum += sp;
            n_samples += 1;
            counts[c] += 1;
            for i in 0..h {
                centroids[c * h + i] += emb[i];
            }
        }

        // Write nearest-centroid decision hyperplanes into (wout, bout).
        for c in 0..self.n_way {
            let inv_k = if counts[c] > 0 {
                1.0 / counts[c] as f32
            } else {
                0.0
            };
            let mut norm_sq = 0.0f32;
            for i in 0..h {
                let mu = centroids[c * h + i] * inv_k;
                self.wout[c * h + i] = 2.0 * mu;
                norm_sq += mu * mu;
            }
            self.bout[c] = -norm_sq;
        }
        work.plasticity_updates += (self.n_way * h + self.n_way) as u64;

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        for &(frames, t_len) in query {
            let (emb, sp, w) = self.encode_rates(frames, t_len);
            work.accumulate(w);
            sparsity_sum += sp;
            n_samples += 1;

            let mut best_c = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..self.n_way {
                let mut score = self.bout[c];
                for i in 0..h {
                    score += self.wout[c * h + i] * emb[i];
                }
                if score > best_score {
                    best_score = score;
                    best_c = c;
                }
            }
            query_predictions.push(best_c as u32);
            query_states.push(emb);
        }

        FewShotEpisodeOutcome {
            query_predictions,
            query_states,
            activity_sparsity: (sparsity_sum / n_samples.max(1) as f32).clamp(0.0, 1.0),
            work,
            peak_memory_bytes: self.resident_bytes(),
        }
    }
}

/// Parameter-matched K-shot online surrogate-BPTT fine-tuning baseline.
///
/// Snapshots base weights before each episode, fine-tunes on the `N * K`
/// support examples via single-pass online surrogate-BPTT (`batch_size = 1`),
/// evaluates on the `N * Q` queries, and restores base weights afterwards.
#[derive(Clone, Debug)]
pub struct FewShotOnlineBpttBaseline {
    base: OnlineSurrogateBpttBaseline,
}

impl FewShotOnlineBpttBaseline {
    pub fn new(n_in: usize, hidden: usize, n_way: usize, lr: f32, beta: f32, seed: u64) -> Self {
        Self {
            base: OnlineSurrogateBpttBaseline::new(n_in, hidden, n_way, lr, beta, seed),
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.base.param_count()
    }

    #[inline]
    pub fn peak_memory_bytes(&self, t_len: usize) -> usize {
        self.base.peak_resident_bytes(t_len)
    }

    pub fn evaluate_episode(
        &self,
        support: &[(&[f32], usize, u32)],
        query: &[(&[f32], usize)],
    ) -> FewShotEpisodeOutcome {
        let mut adapted = self.base.clone();
        let mut work = OnlineWorkStats::default();
        let mut sparsity_sum = 0.0f32;
        let mut n_samples = 0usize;
        let mut max_t = 1usize;

        for &(frames, t_len, label) in support {
            max_t = max_t.max(t_len);
            let out = adapted.step_online(frames, t_len, label);
            work.accumulate(out.work);
            sparsity_sum += out.activity_sparsity;
            n_samples += 1;
        }

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        for &(frames, t_len) in query {
            max_t = max_t.max(t_len);
            let out = adapted.predict(frames, t_len);
            work.accumulate(out.work);
            sparsity_sum += out.activity_sparsity;
            n_samples += 1;
            query_predictions.push(out.predicted);
            query_states.push(out.hidden_rates);
        }

        FewShotEpisodeOutcome {
            query_predictions,
            query_states,
            activity_sparsity: (sparsity_sum / n_samples.max(1) as f32).clamp(0.0, 1.0),
            work,
            peak_memory_bytes: adapted.peak_resident_bytes(max_t),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::three_factor::OnlineThreeFactorLif;

    #[test]
    fn protonet_and_kshot_bptt_are_deterministic_and_param_matched() {
        let mut proto_a = FewShotProtoNetBaseline::new(16, 24, 5, 123);
        let mut proto_b = FewShotProtoNetBaseline::new(16, 24, 5, 123);
        let bptt_a = FewShotOnlineBpttBaseline::new(16, 24, 5, 0.02, 2.0, 123);
        let bptt_b = FewShotOnlineBpttBaseline::new(16, 24, 5, 0.02, 2.0, 123);
        let tf = OnlineThreeFactorLif::new(16, 24, 5, 0.02, 1e-4, 2.0, 123);

        assert_eq!(proto_a.param_count(), tf.param_count());
        assert_eq!(bptt_a.param_count(), tf.param_count());

        let mut s_bufs = Vec::new();
        for c in 0..5 {
            let mut f = vec![0.0f32; 8 * 16];
            for t in 0..8 {
                f[t * 16 + c * 3] = 1.0;
                f[t * 16 + c * 3 + 1] = 1.0;
            }
            s_bufs.push((f, c as u32));
        }
        let support: Vec<(&[f32], usize, u32)> =
            s_bufs.iter().map(|(f, l)| (f.as_slice(), 8, *l)).collect();
        let query: Vec<(&[f32], usize)> = s_bufs.iter().map(|(f, _)| (f.as_slice(), 8)).collect();

        let p1 = proto_a.evaluate_episode(&support, &query);
        let p2 = proto_b.evaluate_episode(&support, &query);
        assert_eq!(p1, p2);
        // On clean orthogonal class patterns, nearest-centroid should recover all 5 classes.
        assert_eq!(p1.query_predictions, vec![0, 1, 2, 3, 4]);

        let b1 = bptt_a.evaluate_episode(&support, &query);
        let b2 = bptt_b.evaluate_episode(&support, &query);
        assert_eq!(b1, b2);
    }
}
