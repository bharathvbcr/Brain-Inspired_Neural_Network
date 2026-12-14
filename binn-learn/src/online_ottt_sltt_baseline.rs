//! GC1-exempt online SNN baselines: OTTT and SLTT in pure Rust with ChaCha12 RNG.
//!
//! - [`OtttBaseline`]: Online Training Through Time (Xiao et al., NeurIPS 2022).
//!   Maintains presynaptic eligibility trace `a[t] = λ a[t-1] + x[t]` and applies
//!   instantaneous surrogate-gradient updates at every timestep with **O(1)
//!   temporal memory** (no T-step unroll buffer).
//! - [`SlttBaseline`]: Spatial Learning Through Time (Meng et al., ICCV 2023).
//!   Drops temporal gradient terms and computes purely spatial instantaneous
//!   surrogate gradients at each timestep with **O(1) temporal memory**.

use binn_core::Rng;

use crate::online_traits::{
    argmax_u32, matched_ops_per_step, matched_param_count, softmax_cross_entropy, EpisodeOutcome,
    OnlineBaselineLearner, OnlineStepOutcome, TemporalMemoryOrder,
};

#[inline]
fn fast_sigmoid_surrogate(v: f32, threshold: f32, beta: f32) -> f32 {
    let d = 1.0 + beta * (v - threshold).abs();
    1.0 / (d * d)
}

/// Online Training Through Time (OTTT) baseline with O(1) temporal memory.
#[derive(Clone, Debug)]
pub struct OtttBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    leak: f32,
    threshold: f32,
    surrogate_beta: f32,
    w_ih: Vec<f32>,
    w_ho: Vec<f32>,
    // O(1) resident per-step state (never scales with T).
    v_hid: Vec<f32>,
    trace_in: Vec<f32>,
    trace_hid: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl OtttBaseline {
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, lr: f32, seed: u64) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x0777_0001);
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
            v_hid: vec![0.0; n_hidden],
            trace_in: vec![0.0; n_in],
            trace_hid: vec![0.0; n_hidden],
            peak_temporal_bytes: 0,
        };
        s.peak_temporal_bytes = s.step_state_bytes();
        s
    }

    fn run_sample(&mut self, frames: &[Vec<f32>], target: Option<usize>) -> OnlineStepOutcome {
        self.v_hid.fill(0.0);
        self.trace_in.fill(0.0);
        self.trace_hid.fill(0.0);

        let t_steps = frames.len().max(1);
        let inv_t = 1.0 / t_steps as f32;
        let mut logits_acc = vec![0.0f32; self.n_classes];
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut spikes = 0u64;
        let mut deliveries = 0u64;
        let mut cells = 0u64;
        let mut plasticity = 0u64;
        let mut step_logits = vec![0.0f32; self.n_classes];
        let mut psi = vec![0.0f32; self.n_hidden];

        for frame in frames {
            for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                self.trace_in[i] = self.leak * self.trace_in[i] + x;
                if x > 0.0 {
                    spikes += 1;
                    deliveries += self.n_hidden as u64;
                }
            }
            step_logits.fill(0.0);
            for h in 0..self.n_hidden {
                let mut drive = 0.0f32;
                for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                    if x != 0.0 {
                        drive += x * self.w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * self.v_hid[h] + drive;
                psi[h] = fast_sigmoid_surrogate(v, self.threshold, self.surrogate_beta);
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                self.v_hid[h] = if s > 0.0 { v - self.threshold } else { v };
                self.trace_hid[h] = self.leak * self.trace_hid[h] + s;
                hid_rate[h] += s * inv_t;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += self.n_classes as u64;
                }
                cells += 1;

                let act = s + 0.05 * self.v_hid[h].tanh();
                let base = h * self.n_classes;
                for c in 0..self.n_classes {
                    step_logits[c] += act * self.w_ho[base + c];
                }
            }

            for c in 0..self.n_classes {
                logits_acc[c] += step_logits[c] * inv_t;
            }

            // OTTT instantaneous online update using presynaptic traces `trace_in` and `trace_hid`.
            if let Some(y) = target {
                let (probs, _, _) = softmax_cross_entropy(&step_logits, y);
                let step_lr = self.lr * inv_t;
                for h in 0..self.n_hidden {
                    let base = h * self.n_classes;
                    let mut d_h = 0.0f32;
                    for (c, &p) in probs.iter().enumerate().take(self.n_classes) {
                        let grad_c = p - if c == y { 1.0 } else { 0.0 };
                        d_h += grad_c * self.w_ho[base + c];
                        self.w_ho[base + c] = (self.w_ho[base + c]
                            - step_lr * grad_c * self.trace_hid[h])
                            .clamp(-4.0, 4.0);
                        plasticity += 1;
                    }
                    let delta_u = d_h * psi[h];
                    if delta_u != 0.0 {
                        for i in 0..self.n_in {
                            let a_i = self.trace_in[i];
                            if a_i != 0.0 {
                                let idx = i * self.n_hidden + h;
                                self.w_ih[idx] =
                                    (self.w_ih[idx] - step_lr * delta_u * a_i).clamp(-4.0, 4.0);
                                plasticity += 1;
                            }
                        }
                    }
                }
            }

            let cur_bytes = self.step_state_bytes();
            if cur_bytes > self.peak_temporal_bytes {
                self.peak_temporal_bytes = cur_bytes;
            }
        }

        let (loss, predicted) = if let Some(y) = target {
            let (_, l, pred) = softmax_cross_entropy(&logits_acc, y);
            (l, pred)
        } else {
            (0.0, argmax_u32(&logits_acc))
        };
        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        let mut state_fingerprint = hid_rate;
        state_fingerprint.extend_from_slice(&logits_acc);
        OnlineStepOutcome {
            predicted,
            logits: logits_acc,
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

impl OnlineBaselineLearner for OtttBaseline {
    fn name(&self) -> &'static str {
        "baseline-ottt"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        (self.v_hid.len() + self.trace_in.len() + self.trace_hid.len()) * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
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

/// Spatial Learning Through Time (SLTT) baseline with O(1) temporal memory.
///
/// Drops temporal gradient unrolls and applies purely spatial instantaneous
/// surrogate gradients at each timestep.
#[derive(Clone, Debug)]
pub struct SlttBaseline {
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    lr: f32,
    leak: f32,
    threshold: f32,
    surrogate_beta: f32,
    w_ih: Vec<f32>,
    w_ho: Vec<f32>,
    v_hid: Vec<f32>,
    peak_temporal_bytes: usize,
}

impl SlttBaseline {
    pub fn new(n_in: usize, n_hidden: usize, n_classes: usize, lr: f32, seed: u64) -> Self {
        assert!(n_in > 0 && n_hidden > 0 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x5177_0002);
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
            v_hid: vec![0.0; n_hidden],
            peak_temporal_bytes: 0,
        };
        s.peak_temporal_bytes = s.step_state_bytes();
        s
    }

    fn run_sample(&mut self, frames: &[Vec<f32>], target: Option<usize>) -> OnlineStepOutcome {
        self.v_hid.fill(0.0);
        let t_steps = frames.len().max(1);
        let inv_t = 1.0 / t_steps as f32;
        let mut logits_acc = vec![0.0f32; self.n_classes];
        let mut hid_rate = vec![0.0f32; self.n_hidden];
        let mut spikes = 0u64;
        let mut deliveries = 0u64;
        let mut cells = 0u64;
        let mut plasticity = 0u64;
        let mut step_logits = vec![0.0f32; self.n_classes];
        let mut s_cur = vec![0.0f32; self.n_hidden];
        let mut psi = vec![0.0f32; self.n_hidden];

        for frame in frames {
            for &x in frame.iter().take(self.n_in) {
                if x > 0.0 {
                    spikes += 1;
                    deliveries += self.n_hidden as u64;
                }
            }
            step_logits.fill(0.0);
            for h in 0..self.n_hidden {
                let mut drive = 0.0f32;
                for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                    if x != 0.0 {
                        drive += x * self.w_ih[i * self.n_hidden + h];
                    }
                }
                let v = self.leak * self.v_hid[h] + drive;
                psi[h] = fast_sigmoid_surrogate(v, self.threshold, self.surrogate_beta);
                let s = if v >= self.threshold { 1.0 } else { 0.0 };
                self.v_hid[h] = if s > 0.0 { v - self.threshold } else { v };
                s_cur[h] = s;
                hid_rate[h] += s * inv_t;
                if s > 0.0 {
                    spikes += 1;
                    deliveries += self.n_classes as u64;
                }
                cells += 1;

                let act = s + 0.05 * self.v_hid[h].tanh();
                let base = h * self.n_classes;
                for c in 0..self.n_classes {
                    step_logits[c] += act * self.w_ho[base + c];
                }
            }
            for c in 0..self.n_classes {
                logits_acc[c] += step_logits[c] * inv_t;
            }

            // SLTT purely spatial online update (uses instantaneous x[t] and s[t], no temporal trace).
            if let Some(y) = target {
                let (probs, _, _) = softmax_cross_entropy(&step_logits, y);
                let step_lr = self.lr * inv_t;
                for h in 0..self.n_hidden {
                    let base = h * self.n_classes;
                    let mut d_h = 0.0f32;
                    for (c, &p) in probs.iter().enumerate().take(self.n_classes) {
                        let grad_c = p - if c == y { 1.0 } else { 0.0 };
                        d_h += grad_c * self.w_ho[base + c];
                        self.w_ho[base + c] =
                            (self.w_ho[base + c] - step_lr * grad_c * s_cur[h]).clamp(-4.0, 4.0);
                        plasticity += 1;
                    }
                    let delta_u = d_h * psi[h];
                    if delta_u != 0.0 {
                        for (i, &x) in frame.iter().take(self.n_in).enumerate() {
                            if x != 0.0 {
                                let idx = i * self.n_hidden + h;
                                self.w_ih[idx] =
                                    (self.w_ih[idx] - step_lr * delta_u * x).clamp(-4.0, 4.0);
                                plasticity += 1;
                            }
                        }
                    }
                }
            }

            let cur_bytes = self.step_state_bytes();
            if cur_bytes > self.peak_temporal_bytes {
                self.peak_temporal_bytes = cur_bytes;
            }
        }

        let (loss, predicted) = if let Some(y) = target {
            let (_, l, pred) = softmax_cross_entropy(&logits_acc, y);
            (l, pred)
        } else {
            (0.0, argmax_u32(&logits_acc))
        };
        let sparsity = (hid_rate.iter().sum::<f32>() / self.n_hidden as f32).clamp(0.0, 1.0);
        let mut state_fingerprint = hid_rate;
        state_fingerprint.extend_from_slice(&logits_acc);
        OnlineStepOutcome {
            predicted,
            logits: logits_acc,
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

impl OnlineBaselineLearner for SlttBaseline {
    fn name(&self) -> &'static str {
        "baseline-sltt"
    }

    fn param_count(&self) -> usize {
        matched_param_count(self.n_in, self.n_hidden, self.n_classes)
    }

    fn ops_per_step(&self) -> usize {
        matched_ops_per_step(self.n_in, self.n_hidden, self.n_classes)
    }

    fn step_state_bytes(&self) -> usize {
        self.v_hid.len() * std::mem::size_of::<f32>()
    }

    fn peak_temporal_bytes(&self) -> usize {
        self.peak_temporal_bytes
    }

    fn temporal_memory_order(&self) -> TemporalMemoryOrder {
        TemporalMemoryOrder::ConstantO1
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
    fn ottt_and_sltt_have_constant_temporal_memory_and_determinism() {
        let short = vec![vec![0.9, 0.1, 0.0, 0.0]; 4];
        let long = vec![vec![0.0, 0.0, 0.9, 0.1]; 64];

        let mut o1 = OtttBaseline::new(4, 16, 4, 0.05, 77);
        let mut o2 = OtttBaseline::new(4, 16, 4, 0.05, 77);
        let r1 = o1.step_online(&short, 0);
        let r2 = o2.step_online(&short, 0);
        assert_eq!(r1.logits, r2.logits);
        let r_long = o1.step_online(&long, 2);
        assert_eq!(r1.peak_temporal_bytes, r_long.peak_temporal_bytes);

        let mut s1 = SlttBaseline::new(4, 16, 4, 0.05, 77);
        let rs1 = s1.step_online(&short, 0);
        let rs_long = s1.step_online(&long, 2);
        assert_eq!(rs1.peak_temporal_bytes, rs_long.peak_temporal_bytes);
    }
}
