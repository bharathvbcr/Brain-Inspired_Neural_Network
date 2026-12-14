//! Parameter-matched OTTT and SLTT online spiking baselines (GC1-exempt).
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.**
//!
//! Built on the exact feed-forward LIF substrate from `shd_eprop_baseline.rs:L76-L87`
//! (`win[H × N_IN]`, `wout[C × H]`, `bout[C]`, silence-free init `2.8 / sqrt(N_IN)`,
//! readout init `shd_out_scale(H)`):
//! - [`OnlineOtttBaseline`]: Online Training Through Time (Xiao et al.), tracking
//!   presynaptic firing traces `a_in[N_IN]` and accumulating instantaneous
//!   surrogate gradients online at each timestep without storing any `T`-length
//!   history (**O(1) memory in sequence length `T`**).
//! - [`OnlineSlttBaseline`]: Spatial Learning Through Time (Meng et al. /
//!   NeuroTrain 2026), dropping temporal trace propagation in favor of purely
//!   spatial instantaneous surrogate updates (**O(1) memory in `T`**).

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::shd_eprop_baseline::shd_out_scale;
use crate::three_factor::{OnlineStepOutcome, OnlineWorkStats};

/// Stable labels for OTTT and SLTT baselines.
pub const ONLINE_OTTT_LABEL: &str = "ONLINE_OTTT";
pub const ONLINE_SLTT_LABEL: &str = "ONLINE_SLTT";

const SILENCE_FREE_INPUT_SCALE: f32 = 2.8;

#[derive(Clone, Debug)]
struct OnlineLifSubstrate {
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    alpha: f32,
    beta: f32,
    win: Vec<f32>,  // hidden × n_in
    wout: Vec<f32>, // n_classes × hidden
    bout: Vec<f32>, // n_classes
}

impl OnlineLifSubstrate {
    fn new(n_in: usize, hidden: usize, n_classes: usize, beta: f32, seed: u64) -> Self {
        assert!(n_in >= 1 && hidden >= 1 && n_classes >= 2);
        let mut rng = Rng::new(seed ^ 0x54D0_A4C4_0000_00F1);
        let in_scale = SILENCE_FREE_INPUT_SCALE / (n_in as f32).sqrt();
        let out_scale = shd_out_scale(hidden);
        let win: Vec<f32> = (0..hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let wout: Vec<f32> = (0..n_classes * hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        Self {
            n_in,
            hidden,
            n_classes,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            beta,
            win,
            wout,
            bout: vec![0.0; n_classes],
        }
    }

    #[inline]
    fn param_count(&self) -> usize {
        self.win.len() + self.wout.len() + self.bout.len()
    }

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.win.capacity() + self.wout.capacity() + self.bout.capacity())
                * std::mem::size_of::<f32>()
    }
}

/// Online Training Through Time (OTTT) baseline with strictly O(1) memory in `T`.
#[derive(Clone, Debug)]
pub struct OnlineOtttBaseline {
    sub: OnlineLifSubstrate,
    lr: f32,
    /// O(1)-in-T reusable state buffers.
    u: Vec<f32>,
    rates: Vec<f32>,
    a_in: Vec<f32>,
    dwin: Vec<f32>,
    dwout: Vec<f32>,
    dbout: Vec<f32>,
    g_h: Vec<f32>,
    logits: Vec<f32>,
}

impl OnlineOtttBaseline {
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        beta: f32,
        seed: u64,
    ) -> Self {
        let sub = OnlineLifSubstrate::new(n_in, hidden, n_classes, beta, seed);
        Self {
            u: vec![0.0; hidden],
            rates: vec![0.0; hidden],
            a_in: vec![0.0; n_in],
            dwin: vec![0.0; hidden * n_in],
            dwout: vec![0.0; n_classes * hidden],
            dbout: vec![0.0; n_classes],
            g_h: vec![0.0; hidden],
            logits: vec![0.0; n_classes],
            sub,
            lr,
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.sub.param_count()
    }

    /// Resident bytes (struct + heap). Strictly O(1) in sequence length `T`.
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.sub.resident_bytes()
            + (self.u.capacity()
                + self.rates.capacity()
                + self.a_in.capacity()
                + self.dwin.capacity()
                + self.dwout.capacity()
                + self.dbout.capacity()
                + self.g_h.capacity()
                + self.logits.capacity())
                * std::mem::size_of::<f32>()
    }

    /// Forward-only prediction without updating weights.
    pub fn predict(&mut self, frames: &[f32], t_len: usize) -> OnlineStepOutcome {
        predict_substrate(
            &self.sub,
            &mut self.u,
            &mut self.rates,
            &mut self.logits,
            frames,
            t_len,
        )
    }

    /// Single-pass online OTTT step: predicts BEFORE updating, accumulates
    /// presynaptic trace `a_in` and instantaneous online gradients in O(1)
    /// temporal memory, and updates parameters once (`batch_size = 1`).
    pub fn step_online(&mut self, frames: &[f32], t_len: usize, label: u32) -> OnlineStepOutcome {
        let h = self.sub.hidden;
        let n_in = self.sub.n_in;
        let c_n = self.sub.n_classes;
        let y = label as usize;
        assert!(t_len >= 1 && frames.len() >= t_len * n_in && y < c_n);

        // Predict BEFORE update (prequential protocol).
        let mut pred_out = self.predict(frames, t_len);
        let (_, prequential_loss) = argmax_and_nll(&self.logits, y);
        pred_out.loss = prequential_loss;

        // Online OTTT pass in O(1) temporal memory (no T-length spike/membrane cache).
        self.u.fill(0.0);
        self.rates.fill(0.0);
        self.a_in.fill(0.0);
        self.dwin.fill(0.0);
        self.dwout.fill(0.0);
        self.dbout.fill(0.0);

        let theta = THETA_REST;
        let alpha = self.sub.alpha;
        let beta = self.sub.beta;
        let inv_t = 1.0 / t_len as f32;

        for step in 0..t_len {
            let base = step * n_in;
            let frame = &frames[base..base + n_in];
            for j in 0..n_in {
                self.a_in[j] = alpha * self.a_in[j] + frame[j];
            }

            // Forward LIF step + instantaneous spikes.
            self.logits.copy_from_slice(&self.sub.bout);
            let mut step_spikes = [0.0f32; 1];
            let _ = &mut step_spikes;
            for i in 0..h {
                let row = &self.sub.win[i * n_in..(i + 1) * n_in];
                let mut cur = 0.0f32;
                for (j, &x) in frame.iter().enumerate() {
                    if x != 0.0 {
                        cur += row[j] * x;
                    }
                }
                let ui = alpha * self.u[i] + cur;
                let spike = if ui >= theta { 1.0f32 } else { 0.0 };
                // Store surrogate in g_h temporarily.
                self.g_h[i] = surrogate(ui - theta, beta);
                self.u[i] = if spike > 0.5 { V_RESET } else { ui };
                self.rates[i] += spike;
                if spike > 0.5 {
                    for c in 0..c_n {
                        self.logits[c] += self.sub.wout[c * h + i];
                    }
                }
            }

            // Instantaneous readout gradient delta_t = softmax(logits_t) - one_hot(y).
            let mut delta = softmax(&self.logits);
            delta[y] -= 1.0;

            for c in 0..c_n {
                let dc = delta[c] * inv_t;
                self.dbout[c] += dc;
                let wout_row = &self.sub.wout[c * h..(c + 1) * h];
                let dwout_row = &mut self.dwout[c * h..(c + 1) * h];
                for i in 0..h {
                    dwout_row[i] += dc * self.rates[i] * inv_t;
                    let _ = wout_row[i];
                }
            }

            // Instantaneous hidden credit g_i * sg_i * a_in[j] (OTTT presynaptic trace).
            for i in 0..h {
                let sg = self.g_h[i];
                let mut gi = 0.0f32;
                for c in 0..c_n {
                    gi += self.sub.wout[c * h + i] * delta[c];
                }
                let factor = gi * sg * inv_t;
                if factor != 0.0 {
                    let drow = &mut self.dwin[i * n_in..(i + 1) * n_in];
                    for j in 0..n_in {
                        drow[j] += factor * self.a_in[j];
                    }
                }
            }
        }

        for (w, dw) in self.sub.win.iter_mut().zip(self.dwin.iter()) {
            *w -= self.lr * *dw;
        }
        for (w, dw) in self.sub.wout.iter_mut().zip(self.dwout.iter()) {
            *w -= self.lr * *dw;
        }
        for (b, db) in self.sub.bout.iter_mut().zip(self.dbout.iter()) {
            *b -= self.lr * *db;
        }
        pred_out.work.plasticity_updates += self.param_count() as u64;
        pred_out
    }
}

/// Spatial Learning Through Time (SLTT) baseline with strictly O(1) memory in `T`.
///
/// Drops temporal presynaptic trace accumulation (`a_in`) and applies purely
/// spatial instantaneous surrogate updates `g_i(t) * σ'(u_i(t) - θ) * x_j(t)`.
#[derive(Clone, Debug)]
pub struct OnlineSlttBaseline {
    sub: OnlineLifSubstrate,
    lr: f32,
    u: Vec<f32>,
    rates: Vec<f32>,
    dwin: Vec<f32>,
    dwout: Vec<f32>,
    dbout: Vec<f32>,
    surr: Vec<f32>,
    logits: Vec<f32>,
}

impl OnlineSlttBaseline {
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        beta: f32,
        seed: u64,
    ) -> Self {
        let sub = OnlineLifSubstrate::new(n_in, hidden, n_classes, beta, seed);
        Self {
            u: vec![0.0; hidden],
            rates: vec![0.0; hidden],
            dwin: vec![0.0; hidden * n_in],
            dwout: vec![0.0; n_classes * hidden],
            dbout: vec![0.0; n_classes],
            surr: vec![0.0; hidden],
            logits: vec![0.0; n_classes],
            sub,
            lr,
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.sub.param_count()
    }

    /// Resident bytes (struct + heap). Strictly O(1) in sequence length `T`.
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.sub.resident_bytes()
            + (self.u.capacity()
                + self.rates.capacity()
                + self.dwin.capacity()
                + self.dwout.capacity()
                + self.dbout.capacity()
                + self.surr.capacity()
                + self.logits.capacity())
                * std::mem::size_of::<f32>()
    }

    /// Forward-only prediction without updating weights.
    pub fn predict(&mut self, frames: &[f32], t_len: usize) -> OnlineStepOutcome {
        predict_substrate(
            &self.sub,
            &mut self.u,
            &mut self.rates,
            &mut self.logits,
            frames,
            t_len,
        )
    }

    /// Single-pass online SLTT step: predicts BEFORE updating, then accumulates
    /// purely spatial instantaneous gradients in O(1) temporal memory.
    pub fn step_online(&mut self, frames: &[f32], t_len: usize, label: u32) -> OnlineStepOutcome {
        let h = self.sub.hidden;
        let n_in = self.sub.n_in;
        let c_n = self.sub.n_classes;
        let y = label as usize;
        assert!(t_len >= 1 && frames.len() >= t_len * n_in && y < c_n);

        // Predict BEFORE update.
        let mut pred_out = self.predict(frames, t_len);
        let (_, prequential_loss) = argmax_and_nll(&self.logits, y);
        pred_out.loss = prequential_loss;

        self.u.fill(0.0);
        self.rates.fill(0.0);
        self.dwin.fill(0.0);
        self.dwout.fill(0.0);
        self.dbout.fill(0.0);

        let theta = THETA_REST;
        let alpha = self.sub.alpha;
        let beta = self.sub.beta;
        let inv_t = 1.0 / t_len as f32;

        for step in 0..t_len {
            let base = step * n_in;
            let frame = &frames[base..base + n_in];

            self.logits.copy_from_slice(&self.sub.bout);
            for i in 0..h {
                let row = &self.sub.win[i * n_in..(i + 1) * n_in];
                let mut cur = 0.0f32;
                for (j, &x) in frame.iter().enumerate() {
                    if x != 0.0 {
                        cur += row[j] * x;
                    }
                }
                let ui = alpha * self.u[i] + cur;
                let spike = if ui >= theta { 1.0f32 } else { 0.0 };
                self.surr[i] = surrogate(ui - theta, beta);
                self.u[i] = if spike > 0.5 { V_RESET } else { ui };
                self.rates[i] += spike;
                if spike > 0.5 {
                    for c in 0..c_n {
                        self.logits[c] += self.sub.wout[c * h + i];
                    }
                }
            }

            let mut delta = softmax(&self.logits);
            delta[y] -= 1.0;

            for c in 0..c_n {
                let dc = delta[c] * inv_t;
                self.dbout[c] += dc;
                let dwout_row = &mut self.dwout[c * h..(c + 1) * h];
                for i in 0..h {
                    dwout_row[i] += dc * self.rates[i] * inv_t;
                }
            }

            // Purely spatial SLTT update: instantaneous frame[j], no temporal trace.
            for i in 0..h {
                let sg = self.surr[i];
                let mut gi = 0.0f32;
                for c in 0..c_n {
                    gi += self.sub.wout[c * h + i] * delta[c];
                }
                let factor = gi * sg * inv_t;
                if factor != 0.0 {
                    let drow = &mut self.dwin[i * n_in..(i + 1) * n_in];
                    for (j, &x) in frame.iter().enumerate() {
                        if x != 0.0 {
                            drow[j] += factor * x;
                        }
                    }
                }
            }
        }

        for (w, dw) in self.sub.win.iter_mut().zip(self.dwin.iter()) {
            *w -= self.lr * *dw;
        }
        for (w, dw) in self.sub.wout.iter_mut().zip(self.dwout.iter()) {
            *w -= self.lr * *dw;
        }
        for (b, db) in self.sub.bout.iter_mut().zip(self.dbout.iter()) {
            *b -= self.lr * *db;
        }
        pred_out.work.plasticity_updates += self.param_count() as u64;
        pred_out
    }
}

fn predict_substrate(
    sub: &OnlineLifSubstrate,
    u: &mut [f32],
    rates: &mut [f32],
    logits: &mut [f32],
    frames: &[f32],
    t_len: usize,
) -> OnlineStepOutcome {
    let h = sub.hidden;
    let n_in = sub.n_in;
    let c_n = sub.n_classes;
    assert!(t_len >= 1 && frames.len() >= t_len * n_in);
    u.fill(0.0);
    rates.fill(0.0);
    let theta = THETA_REST;
    let mut work = OnlineWorkStats::default();
    let mut total_spikes = 0.0f32;

    for step in 0..t_len {
        let base = step * n_in;
        let frame = &frames[base..base + n_in];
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
            let row = &sub.win[i * n_in..(i + 1) * n_in];
            let mut cur = 0.0f32;
            for (j, &x) in frame.iter().enumerate() {
                if x != 0.0 {
                    cur += row[j] * x;
                }
            }
            let ui = sub.alpha * u[i] + cur;
            let spike = if ui >= theta { 1.0f32 } else { 0.0 };
            u[i] = if spike > 0.5 { V_RESET } else { ui };
            rates[i] += spike;
            total_spikes += spike;
        }
    }

    logits.copy_from_slice(&sub.bout);
    for c in 0..c_n {
        let row = &sub.wout[c * h..(c + 1) * h];
        let mut z = logits[c];
        for i in 0..h {
            z += row[i] * rates[i];
        }
        logits[c] = z;
    }
    let (pred, _) = argmax_and_nll(logits, 0);
    let activity_sparsity = (total_spikes / (t_len * h) as f32).clamp(0.0, 1.0);
    OnlineStepOutcome {
        predicted: pred as u32,
        loss: 0.0,
        hidden_rates: rates.to_vec(),
        activity_sparsity,
        work,
    }
}

#[inline]
fn surrogate(v_minus_theta: f32, beta: f32) -> f32 {
    let d = 1.0 + beta * v_minus_theta.abs();
    1.0 / (d * d)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&z| (z - max).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax_and_nll(logits: &[f32], target: usize) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    let probs = softmax(logits);
    let loss = -probs[target].max(1e-12).ln();
    (best, loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ottt_and_sltt_are_o1_memory_in_t_and_deterministic() {
        let mut ottt_a = OnlineOtttBaseline::new(16, 24, 5, 0.02, 2.0, 42);
        let mut ottt_b = OnlineOtttBaseline::new(16, 24, 5, 0.02, 2.0, 42);
        let mut sltt_a = OnlineSlttBaseline::new(16, 24, 5, 0.02, 2.0, 42);
        let mut sltt_b = OnlineSlttBaseline::new(16, 24, 5, 0.02, 2.0, 42);

        assert_eq!(ottt_a.param_count(), 24 * 16 + 5 * 24 + 5);
        assert_eq!(ottt_a.param_count(), sltt_a.param_count());

        let short = vec![1.0f32; 10 * 16];
        let long = vec![1.0f32; 250 * 16];

        let ottt_mem0 = ottt_a.resident_bytes();
        let o1 = ottt_a.step_online(&short, 10, 1);
        let ottt_mem1 = ottt_a.resident_bytes();
        let o2 = ottt_a.step_online(&long, 250, 2);
        let ottt_mem2 = ottt_a.resident_bytes();
        assert_eq!(ottt_mem0, ottt_mem1);
        assert_eq!(ottt_mem1, ottt_mem2);

        let sltt_mem0 = sltt_a.resident_bytes();
        let s1 = sltt_a.step_online(&short, 10, 1);
        let sltt_mem1 = sltt_a.resident_bytes();
        let s2 = sltt_a.step_online(&long, 250, 2);
        let sltt_mem2 = sltt_a.resident_bytes();
        assert_eq!(sltt_mem0, sltt_mem1);
        assert_eq!(sltt_mem1, sltt_mem2);

        assert_eq!(o1, ottt_b.step_online(&short, 10, 1));
        assert_eq!(o2, ottt_b.step_online(&long, 250, 2));
        assert_eq!(s1, sltt_b.step_online(&short, 10, 1));
        assert_eq!(s2, sltt_b.step_online(&long, 250, 2));
    }

    #[test]
    fn parameter_count_parity_across_three_factor_and_all_online_baselines() {
        use crate::few_shot_proto_baseline::{FewShotOnlineBpttBaseline, FewShotProtoNetBaseline};
        use crate::online_sgd_bptt_baseline::{OnlineSgdBaseline, OnlineSurrogateBpttBaseline};
        use crate::three_factor::OnlineThreeFactorLif;

        for &(n_in, h, c) in &[(16, 32, 4), (32, 64, 5), (140, 128, 20)] {
            let expected = h * n_in + c * h + c;
            let tf = OnlineThreeFactorLif::new(n_in, h, c, 0.02, 1e-4, 2.0, 1);
            let ottt = OnlineOtttBaseline::new(n_in, h, c, 0.02, 2.0, 1);
            let sltt = OnlineSlttBaseline::new(n_in, h, c, 0.02, 2.0, 1);
            let sgd = OnlineSgdBaseline::new(n_in, h, c, 0.02, 2.0, 1);
            let bptt = OnlineSurrogateBpttBaseline::new(n_in, h, c, 0.02, 2.0, 1);
            let proto = FewShotProtoNetBaseline::new(n_in, h, c, 1);
            let kshot_bptt = FewShotOnlineBpttBaseline::new(n_in, h, c, 0.02, 2.0, 1);

            assert_eq!(tf.param_count(), expected);
            assert_eq!(ottt.param_count(), expected);
            assert_eq!(sltt.param_count(), expected);
            assert_eq!(sgd.param_count(), expected);
            assert_eq!(bptt.param_count(), expected);
            assert_eq!(proto.param_count(), expected);
            assert_eq!(kshot_bptt.param_count(), expected);
        }
    }
}
