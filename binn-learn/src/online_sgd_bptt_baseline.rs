//! GC1-exempt Online SGD + BPTT reference baseline in pure Rust with ChaCha12 RNG.
//!
//! Processes single-pass (`batch_size = 1`) samples while buffering the full
//! `T`-step forward trajectory (`u_hist`, `s_hist`, `x_hist`) to execute exact
//! surrogate-gradient backpropagation through time. Consequently, its measured
//! `peak_temporal_bytes` scales linearly as **O(T)**, providing a direct memory
//! contrast against O(1) local plasticity, OTTT, and SLTT.

use binn_core::Rng;

use crate::online_traits::{
    argmax_u32, matched_ops_per_step, matched_param_count, softmax_cross_entropy, EpisodeOutcome,
    OnlineBaselineLearner, OnlineStepOutcome, TemporalMemoryOrder,
};

#[inline]
fn surrogate_grad(v: f32, threshold: f32, beta: f32) -> f32 {
    let d = 1.0 + beta * (v - threshold).abs();
    1.0 / (d * d)
}

/// Single-pass online SGD with full BPTT over each sequence (O(T) temporal memory).
#[derive(Clone, Debug)]
pub struct OnlineSgdBpttBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    leak: f32,
    threshold: f32,
    surrogate_beta: f32,
    w_ih: Vec<f32>,
    w_ho: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl OnlineSgdBpttBaseline {
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, lr: f32, seed: u64) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0xB977_0003);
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
            surrogate_beta: 4.0,
            w_ih,
            w_ho,
            peak_temporal_bytes: 0,
        };
        s.peak_temporal_bytes = s.step_state_bytes();
        s
    }

    fn run_sample(&mut self, frames: &[Vec<f32>], target: Option<usize>) -> OnlineStepOutcome {
        let t_steps = frames.len().max(1);
        let inv_t = 1.0 / t_steps as f32;

        // O(T) trajectory buffers required for reverse-mode BPTT.
        let mut v_pre_hist: Vec<Vec<f32>> = Vec::with_capacity(t_steps);
        let mut s_hist: Vec<Vec<f32>> = Vec::with_capacity(t_steps);
        let mut v_cur = vec![0.0f32; self.n_hidden];
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut spikes = 0u64;
        let mut deliveries = 0u64;
        let mut cells = 0u64;

        for frame in frames {
            for &x in frame.iter().take(self.n_in) {
                if x > 0.0 {
                    spikes += 1;
                    deliveries += self.n_hidden as u64;
                }
            }
            let mut v_pre = vec![0.0f32; self.n_hidden];
            let mut s_step = vec![0.0f32; self.n_hidden];
            for h in 0..self.n_hidden {
                let mut drive = 0.0f32;
                for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                    if x != 0.0 {
                        drive += x * self.w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * v_cur[h] + drive;
                v_pre[h] = v;
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                v_cur[h] = if s > 0.0 { v - self.threshold } else { v };
                s_step[h] = s;
                hid_rate[h] += s * inv_t;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += self.n_classes as u64;
                }
                cells += 1;
            }
            v_pre_hist.push(v_pre);
            s_hist.push(s_step);
        }

        // Measure O(T) trajectory buffer footprint explicitly.
        let trajectory_bytes = (v_pre_hist.len() * self.n_hidden
            + s_hist.len() * self.n_hidden
            + frames.len() * self.n_in)
            * std::mem::size_of::<f32>();
        if trajectory_bytes > self.peak_temporal_bytes {
            self.peak_temporal_bytes = trajectory_bytes;
        }

        let mut logits = vec![0.0f32; self.n_classes];
        for h in 0..self.n_hidden {
            let act = hid_rate[h] + 0.05 * v_cur[h].tanh();
            let base = h * self.n_classes;
            for c in 0..self.n_classes {
                logits[c] += act * self.w_ho[base + c];
            }
        }

        let mut plasticity = 0u64;
        let (loss, predicted) = if let Some(y) = target {
            let (probs, loss, pred) = softmax_cross_entropy(&logits, y);
            let mut grad_logits = vec![0.0f32; self.n_classes];
            for c in 0..self.n_classes {
                grad_logits[c] = probs[c] - if c == y { 1.0 } else { 0.0 };
            }

            // Readout gradient and hidden rate gradient.
            let mut d_hid_rate = vec![0.0f32; self.n_hidden];
            for h in 0..self.n_hidden {
                let base = h * self.n_classes;
                let mut acc = 0.0f32;
                for c in 0..self.n_classes {
                    acc += grad_logits[c] * self.w_ho[base + c];
                    let g = grad_logits[c] * hid_rate[h];
                    self.w_ho[base + c] = (self.w_ho[base + c] - self.lr * g).clamp(-4.0, 4.0);
                    plasticity += 1;
                }
                d_hid_rate[h] = acc * inv_t;
            }

            // Reverse-mode BPTT unroll over stored T-step trajectory.
            let mut grad_w_ih = vec![0.0f32; self.w_ih.len()];
            let mut d_v_next = vec![0.0f32; self.n_hidden];
            for t in (0..v_pre_hist.len()).rev() {
                let frame = &frames[t];
                for h in 0..self.n_hidden {
                    let psi = surrogate_grad(v_pre_hist[t][h], self.threshold, self.surrogate_beta);
                    let d_u = d_hid_rate[h] * psi + self.leak * d_v_next[h];
                    d_v_next[h] = d_u;
                    if d_u != 0.0 {
                        for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                            if x != 0.0 {
                                grad_w_ih[i * self.n_hidden + h] += d_u * x;
                            }
                        }
                    }
                }
            }
            for (w, g) in self.w_ih.iter_mut().zip(grad_w_ih.iter()) {
                *w = (*w - self.lr * g).clamp(-4.0, 4.0);
                plasticity += 1;
            }
            (loss, pred)
        } else {
            (0.0, argmax_u32(&logits))
        };

        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        let mut state_fingerprint = hid_rate;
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
}

impl OnlineBaselineLearner for OnlineSgdBpttBaseline {
    fn name(&self) -> &'static str {
        "baseline-online-sgd-bptt"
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
        TemporalMemoryOrder::LinearOT
    }

    fn step_online(&mut self, frames: &[Vec<f32>], label: u32) -> OnlineStepOutcome {
        let target = (label as usize).min(self.n_classes - 1);
        self.run_sample(frames, Some(target))
    }

    fn eval_only(&mut self, frames: &[Vec<f32>]) -> OnlineStepOutcome {
        self.run_sample(frames, None)
    }

    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> EpisodeOutcome {
        let saved_ih = self.w_ih.clone();
        let saved_ho = self.w_ho.clone();
        self.w_ho.fill(0.0);

        let mut source_spikes = 0u64;
        let mut synaptic_deliveries = 0u64;
        let mut cell_updates = 0u64;
        let mut plasticity_updates = 0u64;
        let mut sparsity_sum = 0.0f32;
        let mut sparsity_n = 0usize;

        for &(frames, label) in support {
            let out = self.step_online(frames, label);
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            plasticity_updates += out.plasticity_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_n += 1;
        }

        let mut query_predictions = Vec::with_capacity(query.len());
        let mut query_truths = Vec::with_capacity(query.len());
        let mut query_states = Vec::with_capacity(query.len());
        let mut loss_sum = 0.0f32;

        for &(frames, label) in query {
            let out = self.eval_only(frames);
            let target = (label as usize).min(n_way - 1);
            let (_, loss, pred) = softmax_cross_entropy(&out.logits[..n_way], target);
            query_predictions.push(pred);
            query_truths.push(label);
            query_states.push(out.state_fingerprint);
            loss_sum += loss;
            source_spikes += out.source_spikes;
            synaptic_deliveries += out.synaptic_deliveries;
            cell_updates += out.cell_updates;
            sparsity_sum += out.activity_sparsity;
            sparsity_n += 1;
        }

        self.w_ih = saved_ih;
        self.w_ho = saved_ho;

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
    fn online_sgd_bptt_memory_scales_linearly_with_t() {
        let short = vec![vec![0.8, 0.1, 0.0, 0.0]; 4];
        let long = vec![vec![0.0, 0.0, 0.8, 0.1]; 64];

        let mut bptt = OnlineSgdBpttBaseline::new(4, 16, 4, 0.05, 99);
        let r_short = bptt.step_online(&short, 0);
        let r_long = bptt.step_online(&long, 2);
        assert!(
            r_long.peak_temporal_bytes >= 8 * r_short.peak_temporal_bytes,
            "BPTT peak temporal bytes must grow with T: short={} long={}",
            r_short.peak_temporal_bytes,
            r_long.peak_temporal_bytes
        );
    }
}
