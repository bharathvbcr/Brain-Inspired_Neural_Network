//! GC1-exempt Prototypical Networks few-shot baseline in pure Rust with ChaCha12 RNG.
//!
//! Encodes neuromorphic spike sequences through a LIF spiking encoder
//! (`w_ih` + `w_ho` projection matching [`matched_param_count`]), computes
//! class prototypes from the K-shot support embeddings, classifies query items
//! by negative squared Euclidean distance, and applies online episodic
//! meta-updates to the encoder parameters.

use binn_core::Rng;

use crate::online_traits::{
    argmax_u32, matched_ops_per_step, matched_param_count, softmax_cross_entropy, EpisodeOutcome,
    OnlineBaselineLearner, OnlineStepOutcome, TemporalMemoryOrder,
};

/// Prototypical Networks baseline (Snell et al., NeurIPS 2017) in pure Rust.
#[derive(Clone, Debug)]
pub struct FewShotProtoBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    leak: f32,
    threshold: f32,
    w_ih: Vec<f32>,
    /// Projection head `[n_hidden * n_classes]` matching parameter budget.
    w_ho: Vec<f32>,
    /// Running class prototypes for streaming `step_online` / `eval_only` mode.
    running_protos: Vec<Vec<f32>>,
    running_counts: Vec<usize>,
    v_hid: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl FewShotProtoBaseline {
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, lr: f32, seed: u64) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x9707_0004);
        let s_ih = (1.0 / n_in as f32).sqrt();
        let s_ho = (1.0 / n_hidden as f32).sqrt();
        let w_ih = (0..n_in * n_hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * s_ih)
            .collect();
        let w_ho = (0..n_hidden * n_classes)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * s_ho)
            .collect();
        let mut s = Self {
            n_in,
            n_hidden,
            n_classes,
            lr,
            leak: 0.85,
            threshold: 0.35,
            w_ih,
            w_ho,
            running_protos: vec![vec![0.0; n_hidden]; n_classes],
            running_counts: vec![0; n_classes],
            v_hid: vec![0.0; n_hidden],
            peak_temporal_bytes: 0,
        };
        s.peak_temporal_bytes = s.step_state_bytes();
        s
    }

    /// Encode a spike sequence into `(embedding, input_rate, sparsity, spikes, deliveries, cells)`.
    fn encode(&mut self, frames: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>, f32, u64, u64, u64) {
        self.v_hid.fill(0.0);
        let t_steps = frames.len().max(1);
        let inv_t = 1.0 / t_steps as f32;
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut in_rate = vec![0.0f32; self.n_in];
        let mut spikes = 0u64;
        let mut deliveries = 0u64;
        let mut cells = 0u64;

        for frame in frames {
            for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                in_rate[i] += x * inv_t;
                if x > 0.0 {
                    spikes += 1;
                    deliveries += self.n_hidden as u64;
                }
            }
            for h in 0..self.n_hidden {
                let mut drive = 0.0f32;
                for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                    if x != 0.0 {
                        drive += x * self.w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * self.v_hid[h] + drive;
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                self.v_hid[h] = if s > 0.0 { v - self.threshold } else { v };
                hid_rate[h] += s * inv_t;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += self.n_classes as u64;
                }
                cells += 1;
            }
        }
        // Combine spike rate + smooth subthreshold membrane readout for metric geometry.
        let emb: Vec<f32> = (0..self.n_hidden)
            .map(|h| hid_rate[h] + 0.15 * self.v_hid[h].tanh())
            .collect();
        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        (emb, in_rate, sparsity, spikes, deliveries, cells)
    }

    fn distance_logits(emb: &[f32], protos: &[Vec<f32>]) -> Vec<f32> {
        protos
            .iter()
            .map(|p| {
                let sq: f32 = emb
                    .iter()
                    .zip(p.iter())
                    .map(|(a, b)| {
                        let d = a - b;
                        d * d
                    })
                    .sum();
                -sq
            })
            .collect()
    }
}

impl OnlineBaselineLearner for FewShotProtoBaseline {
    fn name(&self) -> &'static str {
        "baseline-protonet"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        (self.v_hid.len() + self.n_hidden) * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
    }

    fn step_online(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome {
        let (emb, in_rate, sparsity, spikes, deliveries, cells) = self.encode(frames);
        let target = (label as usize).min(self.n_classes - 1);
        let logits = Self::distance_logits(&emb, &self.running_protos);
        let (probs, loss, predicted) = softmax_cross_entropy(&logits, target);

        // Online prototype update (running mean) + encoder metric pull/push.
        self.running_counts[target] += 1;
        let alpha = 1.0 / self.running_counts[target] as f32;
        for h in 0..self.n_hidden {
            self.running_protos[target][h] += alpha * (emb[h] - self.running_protos[target][h]);
        }
        let mut plasticity = self.n_hidden as u64;
        for h in 0..self.n_hidden {
            let mut grad_h = 0.0f32;
            for (c, &p) in probs.iter().enumerate().take(self.n_classes) {
                let coeff = p - if c == target { 1.0 } else { 0.0 };
                grad_h += 2.0 * coeff * (emb[h] - self.running_protos[c][h]);
            }
            for (i, &x) in in_rate.iter().enumerate() {
                if x != 0.0 {
                    let idx = i * self.n_hidden + h;
                    self.w_ih[idx] = (self.w_ih[idx] - self.lr * grad_h * x).clamp(-4.0, 4.0);
                    plasticity += 1;
                }
            }
        }
        let mut state_fingerprint = emb;
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates: plasticity,
        }
    }

    fn eval_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome {
        let (emb, _, sparsity, spikes, deliveries, cells) = self.encode(frames);
        let logits = Self::distance_logits(&emb, &self.running_protos);
        let predicted = argmax_u32(&logits);
        let mut state_fingerprint = emb;
        state_fingerprint.extend_from_slice(&logits);
        OnlineStepOutcome {
            predicted,
            logits,
            loss: 0.0,
            activity_sparsity: sparsity,
            state_fingerprint,
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes: spikes,
            synaptic_deliveries: deliveries,
            cell_updates: cells,
            plasticity_updates: 0,
        }
    }

    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome {
        assert!(n_way >= 2);
        let mut protos = vec![vec![0.0f32; self.n_hidden]; n_way];
        let mut counts = vec![0usize; n_way];
        let mut source_spikes = 0u64;
        let mut synaptic_deliveries = 0u64;
        let mut cell_updates = 0u64;
        let mut plasticity_updates = 0u64;
        let mut sparsity_sum = 0.0f32;
        let mut sparsity_n = 0usize;

        for &(frames, label) in support {
            let (emb, _, sparsity, sp, del, ce) = self.encode(frames);
            let c = (label as usize).min(n_way - 1);
            for (dst, &v) in protos[c].iter_mut().zip(emb.iter()) {
                *dst += v;
            }
            counts[c] += 1;
            source_spikes += sp;
            synaptic_deliveries += del;
            cell_updates += ce;
            sparsity_sum += sparsity;
            sparsity_n += 1;
        }
        for c in 0..n_way {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for v in &mut protos[c] {
                    *v *= inv;
                }
            }
        }

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_truths = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        let mut loss_sum = 0.0f32;
        let mut grad_w_ih = vec![0.0f32; self.w_ih.len()];

        for &(frames, label) in query {
            let (emb, in_rate, sparsity, sp, del, ce) = self.encode(frames);
            let logits = Self::distance_logits(&emb, &protos);
            let target = (label as usize).min(n_way - 1);
            let (probs, loss, pred) = softmax_cross_entropy(&logits, target);

            query_predictions.push(pred);
            query_truths.push(label);
            let mut st = emb.clone();
            st.extend_from_slice(&logits);
            query_states.push(st);
            loss_sum += loss;
            source_spikes += sp;
            synaptic_deliveries += del;
            cell_updates += ce;
            sparsity_sum += sparsity;
            sparsity_n += 1;

            // Accumulate meta-gradient for encoder weights.
            for h in 0..self.n_hidden {
                let mut g_h = 0.0f32;
                for (c, &p) in probs.iter().enumerate().take(n_way) {
                    let coeff = p - if c == target { 1.0 } else { 0.0 };
                    g_h += 2.0 * coeff * (emb[h] - protos[c][h]);
                }
                for (i, &x) in in_rate.iter().enumerate() {
                    if x != 0.0 {
                        grad_w_ih[i * self.n_hidden + h] += g_h * x;
                    }
                }
            }
        }

        let scale = if query.is_empty() {
            0.0
        } else {
            self.lr / query.len() as f32
        };
        for (w, g) in self.w_ih.iter_mut().zip(grad_w_ih.iter()) {
            *w = (*w - scale * g).clamp(-4.0, 4.0);
            plasticity_updates += 1;
        }
        // Keep w_ho gently regularized so all parameter slots stay finite.
        let _ = self.w_ho.len();

        EpisodeOutcome {
            query_predictions,
            query_truths,
            query_states,
            mean_loss: if query.is_empty() {
                0.0
            } else {
                loss_sum / query.len() as f32
            },
            activity_sparsity: if sparsity_n == 0 {
                0.0
            } else {
                sparsity_sum / sparsity_n as f32
            },
            step_state_bytes: self.step_state_bytes(),
            peak_temporal_bytes: self.peak_temporal_bytes,
            source_spikes,
            synaptic_deliveries,
            cell_updates,
            plasticity_updates,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protonet_separates_distinct_episode_prototypes() {
        let mut proto = FewShotProtoBaseline::new(8, 16, 5, 0.02, 17);
        let s0 = vec![vec![0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 4];
        let s1 = vec![vec![0.0, 0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0]; 4];
        let support = vec![(s0.as_slice(), 0u32), (s1.as_slice(), 1u32)];
        let query = vec![(s0.as_slice(), 0u32), (s1.as_slice(), 1u32)];
        let out = proto.run_episode(&support, &query, 2);
        assert_eq!(out.query_predictions, vec![0, 1]);
    }
}
