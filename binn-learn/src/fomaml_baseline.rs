//! GC1-exempt First-Order MAML (FOMAML) baseline in pure Rust with ChaCha12 RNG.
//!
//! Implements Finn et al. (ICML 2017) first-order meta-learning over a LIF
//! spiking network: for each episode, clones meta-parameters `θ -> θ'`, runs
//! `inner_steps` support-set gradient updates on `θ'`, evaluates query loss
//! and first-order gradients `∇_{θ'} L_query(θ')`, and applies the outer
//! meta-update `θ <- θ - β ∇_{θ'} L_query(θ')`.

use binn_core::Rng;

use crate::online_traits::{
    argmax_u32, matched_ops_per_step, matched_param_count, softmax_cross_entropy, EpisodeOutcome,
    OnlineBaselineLearner, OnlineStepOutcome, TemporalMemoryOrder,
};

/// First-Order MAML baseline in pure Rust.
#[derive(Clone, Debug)]
pub struct FomamlBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    inner_lr: f32,
    outer_lr: f32,
    inner_steps: usize,
    leak: f32,
    threshold: f32,
    w_ih: Vec<f32>,
    w_ho: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl FomamlBaseline {
    pub fn new(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        inner_lr: f32,
        outer_lr: f32,
        inner_steps: usize,
        seed: u64,
    ) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2 && inner_steps > 0);
        let mut rng = Rng::new(seed ^ 0xF0A4_0005);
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
            inner_lr,
            outer_lr,
            inner_steps,
            leak: 0.85,
            threshold: 0.35,
            w_ih,
            w_ho,
            peak_temporal_bytes: 0,
        };
        s.peak_temporal_bytes = s.step_state_bytes();
        s
    }

    fn forward_with_weights(
        &self,
        w_ih: &[f32],
        w_ho: &[f32],
        frames: &[Vec<f32>],
        n_way: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32, u64, u64, u64) {
        let mut v_hid = vec![0.0f32; self.n_hidden];
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut in_rate = vec![0.0f32; self.n_in];
        let t_steps = frames.len().max(1);
        let inv_t = 1.0 / t_steps as f32;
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
                        drive += x * w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * v_hid[h] + drive;
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                v_hid[h] = if s > 0.0 { v - self.threshold } else { v };
                hid_rate[h] += s * inv_t;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += n_way as u64;
                }
                cells += 1;
            }
        }

        let mut logits = vec![0.0f32; n_way];
        let act: Vec<f32> = (0..self.n_hidden)
            .map(|h| hid_rate[h] + 0.1 * v_hid[h].tanh())
            .collect();
        for (h, &a_h) in act.iter().enumerate().take(self.n_hidden) {
            let base = h * self.n_classes;
            for c in 0..n_way {
                logits[c] += a_h * w_ho[base + c];
            }
        }
        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        (logits, act, in_rate, sparsity, spikes, deliveries, cells)
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_gradients(
        &self,
        w_ho: &[f32],
        probs: &[f32],
        target: usize,
        act: &[f32],
        in_rate: &[f32],
        n_way: usize,
        grad_ih: &mut [f32],
        grad_ho: &mut [f32],
    ) {
        for h in 0..self.n_hidden {
            let base = h * self.n_classes;
            let mut d_h = 0.0f32;
            for (c, &p) in probs.iter().enumerate().take(n_way) {
                let g_c = p - if c == target { 1.0 } else { 0.0 };
                grad_ho[base + c] += g_c * act[h];
                d_h += g_c * w_ho[base + c];
            }
            if d_h != 0.0 {
                for (i, &x) in in_rate.iter().enumerate() {
                    if x != 0.0 {
                        grad_ih[i * self.n_hidden + h] += d_h * x;
                    }
                }
            }
        }
    }
}

impl OnlineBaselineLearner for FomamlBaseline {
    fn name(&self) -> &'static str {
        "baseline-fomaml"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        (self.n_in + 2 * self.n_hidden) * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
    }

    fn step_online(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome {
        let (logits, act, in_rate, sparsity, spikes, deliveries, cells) =
            self.forward_with_weights(&self.w_ih, &self.w_ho, frames, self.n_classes);
        let target = (label as usize).min(self.n_classes - 1);
        let (probs, loss, predicted) = softmax_cross_entropy(&logits, target);
        let mut g_ih = vec![0.0f32; self.w_ih.len()];
        let mut g_ho = vec![0.0f32; self.w_ho.len()];
        self.accumulate_gradients(
            &self.w_ho,
            &probs,
            target,
            &act,
            &in_rate,
            self.n_classes,
            &mut g_ih,
            &mut g_ho,
        );
        for (w, g) in self.w_ih.iter_mut().zip(g_ih.iter()) {
            *w = (*w - self.outer_lr * g).clamp(-4.0, 4.0);
        }
        for (w, g) in self.w_ho.iter_mut().zip(g_ho.iter()) {
            *w = (*w - self.outer_lr * g).clamp(-4.0, 4.0);
        }
        let mut state_fingerprint = act;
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
            plasticity_updates: (self.w_ih.len() + self.w_ho.len()) as u64,
        }
    }

    fn eval_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome {
        let (logits, act, _, sparsity, spikes, deliveries, cells) =
            self.forward_with_weights(&self.w_ih, &self.w_ho, frames, self.n_classes);
        let predicted = argmax_u32(&logits);
        let mut state_fingerprint = act;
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
        assert!(n_way <= self.n_classes && n_way >= 2);
        let mut fast_ih = self.w_ih.clone();
        let mut fast_ho = self.w_ho.clone();
        let mut source_spikes = 0u64;
        let mut synaptic_deliveries = 0u64;
        let mut cell_updates = 0u64;
        let mut plasticity_updates = 0u64;
        let mut sparsity_sum = 0.0f32;
        let mut sparsity_n = 0usize;

        // Inner-loop adaptation on K-shot support set.
        let sup_scale = if support.is_empty() {
            0.0
        } else {
            self.inner_lr / support.len() as f32
        };
        for _ in 0..self.inner_steps {
            let mut g_ih = vec![0.0f32; fast_ih.len()];
            let mut g_ho = vec![0.0f32; fast_ho.len()];
            for &(frames, label) in support {
                let (logits, act, in_rate, sparsity, sp, del, ce) =
                    self.forward_with_weights(&fast_ih, &fast_ho, frames, n_way);
                let target = (label as usize).min(n_way - 1);
                let (probs, _, _) = softmax_cross_entropy(&logits, target);
                self.accumulate_gradients(
                    &fast_ho, &probs, target, &act, &in_rate, n_way, &mut g_ih, &mut g_ho,
                );
                source_spikes += sp;
                synaptic_deliveries += del;
                cell_updates += ce;
                sparsity_sum += sparsity;
                sparsity_n += 1;
            }
            for (w, g) in fast_ih.iter_mut().zip(g_ih.iter()) {
                *w = (*w - sup_scale * g).clamp(-4.0, 4.0);
            }
            for (w, g) in fast_ho.iter_mut().zip(g_ho.iter()) {
                *w = (*w - sup_scale * g).clamp(-4.0, 4.0);
            }
            plasticity_updates += (fast_ih.len() + fast_ho.len()) as u64;
        }

        // Outer-loop query evaluation and first-order meta-gradient accumulation.
        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_truths = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        let mut loss_sum = 0.0f32;
        let mut meta_g_ih = vec![0.0f32; self.w_ih.len()];
        let mut meta_g_ho = vec![0.0f32; self.w_ho.len()];

        for &(frames, label) in query {
            let (logits, act, in_rate, sparsity, sp, del, ce) =
                self.forward_with_weights(&fast_ih, &fast_ho, frames, n_way);
            let target = (label as usize).min(n_way - 1);
            let (probs, loss, pred) = softmax_cross_entropy(&logits, target);
            self.accumulate_gradients(
                &fast_ho,
                &probs,
                target,
                &act,
                &in_rate,
                n_way,
                &mut meta_g_ih,
                &mut meta_g_ho,
            );
            query_predictions.push(pred);
            query_truths.push(label);
            let mut st = act;
            st.extend_from_slice(&logits);
            query_states.push(st);
            loss_sum += loss;
            source_spikes += sp;
            synaptic_deliveries += del;
            cell_updates += ce;
            sparsity_sum += sparsity;
            sparsity_n += 1;
        }

        let meta_scale = if query.is_empty() {
            0.0
        } else {
            self.outer_lr / query.len() as f32
        };
        for (w, g) in self.w_ih.iter_mut().zip(meta_g_ih.iter()) {
            *w = (*w - meta_scale * g).clamp(-4.0, 4.0);
        }
        for (w, g) in self.w_ho.iter_mut().zip(meta_g_ho.iter()) {
            *w = (*w - meta_scale * g).clamp(-4.0, 4.0);
        }
        plasticity_updates += (self.w_ih.len() + self.w_ho.len()) as u64;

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
    fn fomaml_is_deterministic_per_seed() {
        let mut a = FomamlBaseline::new(8, 16, 5, 0.1, 0.02, 3, 55);
        let mut b = FomamlBaseline::new(8, 16, 5, 0.1, 0.02, 3, 55);
        let s0 = vec![vec![0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 4];
        let s1 = vec![vec![0.0, 0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0]; 4];
        let sup = vec![(s0.as_slice(), 0u32), (s1.as_slice(), 1u32)];
        let qry = vec![(s0.as_slice(), 0u32), (s1.as_slice(), 1u32)];
        let oa = a.run_episode(&sup, &qry, 2);
        let ob = b.run_episode(&sup, &qry, 2);
        assert_eq!(oa.query_predictions, ob.query_predictions);
        assert_eq!(oa.mean_loss.to_bits(), ob.mean_loss.to_bits());
    }
}
