//! Single-pass (`batch_size = 1`, `epochs = 1`) online SGD and online
//! surrogate-BPTT baselines (GC1-exempt).
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.**
//!
//! - [`OnlineSgdBaseline`]: parameter-matched single-pass SGD over rate
//!   representations from the shared LIF substrate (`H * N_IN + C * H + C`).
//! - [`OnlineSurrogateBpttBaseline`]: parameter-matched single-pass reverse-mode
//!   surrogate-BPTT storing full `[H × T]` membrane and spike histories, with
//!   explicit `temporal_memory_bytes(t)` and `peak_resident_bytes(t)` reporting
//!   to contrast O(T) memory against O(1) online learners.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::shd_eprop_baseline::shd_out_scale;
use crate::three_factor::{OnlineStepOutcome, OnlineWorkStats};

pub const ONLINE_SGD_LABEL: &str = "ONLINE_SGD";
pub const ONLINE_BPTT_LABEL: &str = "ONLINE_SURROGATE_BPTT";

const SILENCE_FREE_INPUT_SCALE: f32 = 2.8;

#[derive(Clone, Debug)]
struct SharedOnlineArch {
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    alpha: f32,
    beta: f32,
    win: Vec<f32>,
    wout: Vec<f32>,
    bout: Vec<f32>,
}

impl SharedOnlineArch {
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

/// Single-pass (`batch_size = 1`, `epochs = 1`) online SGD baseline over LIF
/// rate features.
#[derive(Clone, Debug)]
pub struct OnlineSgdBaseline {
    arch: SharedOnlineArch,
    lr: f32,
}

impl OnlineSgdBaseline {
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        beta: f32,
        seed: u64,
    ) -> Self {
        Self {
            arch: SharedOnlineArch::new(n_in, hidden, n_classes, beta, seed),
            lr,
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.arch.param_count()
    }

    /// Resident bytes for parameter storage (constant in `T`).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.arch.resident_bytes()
    }

    /// Forward-only prediction without updating weights.
    pub fn predict(&self, frames: &[f32], t_len: usize) -> OnlineStepOutcome {
        let (rates, logits, activity_sparsity, work) = forward_rate(&self.arch, frames, t_len);
        let (pred, _) = argmax_and_nll(&logits, 0);
        OnlineStepOutcome {
            predicted: pred as u32,
            loss: 0.0,
            hidden_rates: rates,
            activity_sparsity,
            work,
        }
    }

    /// Single-pass online SGD step (`batch_size = 1`, `epochs = 1`): predicts
    /// BEFORE updating weights, then applies rate-level SGD to `wout`, `bout`,
    /// and `win`.
    pub fn step_online(&mut self, frames: &[f32], t_len: usize, label: u32) -> OnlineStepOutcome {
        let h = self.arch.hidden;
        let n_in = self.arch.n_in;
        let c_n = self.arch.n_classes;
        let y = label as usize;
        assert!(t_len >= 1 && frames.len() >= t_len * n_in && y < c_n);

        let (rates, logits, activity_sparsity, mut work) = forward_rate(&self.arch, frames, t_len);
        let (pred, loss) = argmax_and_nll(&logits, y);
        let mut delta = softmax(&logits);
        delta[y] -= 1.0;

        // Mean input rate across the sequence for single-pass hidden SGD.
        let inv_t = 1.0 / t_len as f32;
        let mut mean_x = vec![0.0f32; n_in];
        for step in 0..t_len {
            let frame = &frames[step * n_in..(step + 1) * n_in];
            for j in 0..n_in {
                mean_x[j] += frame[j] * inv_t;
            }
        }

        let wout_snap = self.arch.wout.clone();
        for c in 0..c_n {
            let dc = delta[c];
            for i in 0..h {
                self.arch.wout[c * h + i] -= self.lr * dc * (rates[i] * inv_t);
            }
            self.arch.bout[c] -= self.lr * dc;
        }
        for i in 0..h {
            let mut gi = 0.0f32;
            for c in 0..c_n {
                gi += wout_snap[c * h + i] * delta[c];
            }
            let active_gate = if rates[i] > 0.0 { 1.0 } else { 0.1 };
            let row = &mut self.arch.win[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                if mean_x[j] != 0.0 {
                    row[j] -= self.lr * gi * active_gate * mean_x[j];
                }
            }
        }
        work.plasticity_updates += self.param_count() as u64;
        OnlineStepOutcome {
            predicted: pred as u32,
            loss,
            hidden_rates: rates,
            activity_sparsity,
            work,
        }
    }
}

/// Single-pass (`batch_size = 1`, `epochs = 1`) online surrogate-BPTT baseline
/// with explicit O(T) temporal memory accounting.
#[derive(Clone, Debug)]
pub struct OnlineSurrogateBpttBaseline {
    arch: SharedOnlineArch,
    lr: f32,
    last_temporal_bytes: usize,
}

impl OnlineSurrogateBpttBaseline {
    pub fn new(
        n_in: usize,
        hidden: usize,
        n_classes: usize,
        lr: f32,
        beta: f32,
        seed: u64,
    ) -> Self {
        Self {
            arch: SharedOnlineArch::new(n_in, hidden, n_classes, beta, seed),
            lr,
            last_temporal_bytes: 0,
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.arch.param_count()
    }

    /// Explicit O(T) temporal history memory required for reverse-mode BPTT on
    /// a sequence of length `t_len` (`u[H × T]` + `s[H × T]`).
    #[inline]
    pub fn temporal_memory_bytes(&self, t_len: usize) -> usize {
        2 * self.arch.hidden * t_len * std::mem::size_of::<f32>()
    }

    /// Peak resident memory during a BPTT step of length `t_len` (parameters + O(T) cache).
    #[inline]
    pub fn peak_resident_bytes(&self, t_len: usize) -> usize {
        std::mem::size_of::<Self>() + self.arch.resident_bytes() + self.temporal_memory_bytes(t_len)
    }

    /// Temporal cache bytes allocated during the most recent `step_online` call.
    #[inline]
    pub fn last_temporal_bytes(&self) -> usize {
        self.last_temporal_bytes
    }

    /// Forward-only prediction without updating weights.
    pub fn predict(&self, frames: &[f32], t_len: usize) -> OnlineStepOutcome {
        let (rates, logits, activity_sparsity, work) = forward_rate(&self.arch, frames, t_len);
        let (pred, _) = argmax_and_nll(&logits, 0);
        OnlineStepOutcome {
            predicted: pred as u32,
            loss: 0.0,
            hidden_rates: rates,
            activity_sparsity,
            work,
        }
    }

    /// Single-pass online surrogate-BPTT step (`batch_size = 1`, `epochs = 1`):
    /// predicts BEFORE updating, stores `[H × T]` membrane/spike trajectories
    /// (O(T) memory), and backpropagates through time.
    pub fn step_online(&mut self, frames: &[f32], t_len: usize, label: u32) -> OnlineStepOutcome {
        let h = self.arch.hidden;
        let n_in = self.arch.n_in;
        let c_n = self.arch.n_classes;
        let y = label as usize;
        assert!(t_len >= 1 && frames.len() >= t_len * n_in && y < c_n);

        let theta = THETA_REST;
        let alpha = self.arch.alpha;
        let beta = self.arch.beta;

        let mut u_mem = vec![0.0f32; h];
        let mut u_hist = vec![0.0f32; h * t_len];
        let mut s_hist = vec![0.0f32; h * t_len];
        let mut rates = vec![0.0f32; h];
        let mut work = OnlineWorkStats::default();
        let mut total_spikes = 0.0f32;

        self.last_temporal_bytes =
            (u_hist.capacity() + s_hist.capacity()) * std::mem::size_of::<f32>();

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
                let row = &self.arch.win[i * n_in..(i + 1) * n_in];
                let mut cur = 0.0f32;
                for (j, &x) in frame.iter().enumerate() {
                    if x != 0.0 {
                        cur += row[j] * x;
                    }
                }
                let ui = alpha * u_mem[i] + cur;
                let spike = if ui >= theta { 1.0f32 } else { 0.0 };
                u_hist[i * t_len + step] = ui;
                s_hist[i * t_len + step] = spike;
                u_mem[i] = if spike > 0.5 { V_RESET } else { ui };
                rates[i] += spike;
                total_spikes += spike;
            }
        }

        let mut logits = self.arch.bout.clone();
        for c in 0..c_n {
            let mut z = logits[c];
            for i in 0..h {
                z += self.arch.wout[c * h + i] * rates[i];
            }
            logits[c] = z;
        }
        let (pred, loss) = argmax_and_nll(&logits, y);

        // Reverse-mode surrogate BPTT over the O(T) history cache.
        let mut delta = softmax(&logits);
        delta[y] -= 1.0;

        let mut dwin = vec![0.0f32; h * n_in];
        let mut dwout = vec![0.0f32; c_n * h];
        let mut dbout = vec![0.0f32; c_n];
        let mut g_r = vec![0.0f32; h];
        let inv_t = 1.0 / t_len as f32;

        for c in 0..c_n {
            dbout[c] = delta[c];
            for i in 0..h {
                dwout[c * h + i] = delta[c] * rates[i] * inv_t;
                g_r[i] += self.arch.wout[c * h + i] * delta[c] * inv_t;
            }
        }

        let mut du_next = vec![0.0f32; h];
        let mut du = vec![0.0f32; h];
        for step in (0..t_len).rev() {
            let frame = &frames[step * n_in..(step + 1) * n_in];
            for i in 0..h {
                let s_t = s_hist[i * t_len + step];
                let u_t = u_hist[i * t_len + step];
                let sg = surrogate(u_t - theta, beta);
                du[i] = g_r[i] * sg + alpha * du_next[i] * (1.0 - s_t);
            }
            for i in 0..h {
                let dui = du[i];
                let row = &mut dwin[i * n_in..(i + 1) * n_in];
                for (j, &x) in frame.iter().enumerate() {
                    if x != 0.0 {
                        row[j] += dui * x;
                    }
                }
            }
            std::mem::swap(&mut du_next, &mut du);
        }

        for (w, dw) in self.arch.win.iter_mut().zip(dwin.iter()) {
            *w -= self.lr * *dw;
        }
        for (w, dw) in self.arch.wout.iter_mut().zip(dwout.iter()) {
            *w -= self.lr * *dw;
        }
        for (b, db) in self.arch.bout.iter_mut().zip(dbout.iter()) {
            *b -= self.lr * *db;
        }
        work.plasticity_updates += self.param_count() as u64;

        let activity_sparsity = (total_spikes / (t_len * h) as f32).clamp(0.0, 1.0);
        OnlineStepOutcome {
            predicted: pred as u32,
            loss,
            hidden_rates: rates,
            activity_sparsity,
            work,
        }
    }
}

fn forward_rate(
    arch: &SharedOnlineArch,
    frames: &[f32],
    t_len: usize,
) -> (Vec<f32>, Vec<f32>, f32, OnlineWorkStats) {
    let h = arch.hidden;
    let n_in = arch.n_in;
    let c_n = arch.n_classes;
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
            let row = &arch.win[i * n_in..(i + 1) * n_in];
            let mut cur = 0.0f32;
            for (j, &x) in frame.iter().enumerate() {
                if x != 0.0 {
                    cur += row[j] * x;
                }
            }
            let ui = arch.alpha * u[i] + cur;
            let spike = if ui >= theta { 1.0f32 } else { 0.0 };
            u[i] = if spike > 0.5 { V_RESET } else { ui };
            rates[i] += spike;
            total_spikes += spike;
        }
    }

    let mut logits = arch.bout.clone();
    for c in 0..c_n {
        let mut z = logits[c];
        for i in 0..h {
            z += arch.wout[c * h + i] * rates[i];
        }
        logits[c] = z;
    }
    let activity_sparsity = (total_spikes / (t_len * h) as f32).clamp(0.0, 1.0);
    (rates, logits, activity_sparsity, work)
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
    fn online_sgd_and_bptt_determinism_and_ot_memory_reporting() {
        let mut sgd_a = OnlineSgdBaseline::new(16, 24, 5, 0.02, 2.0, 99);
        let mut sgd_b = OnlineSgdBaseline::new(16, 24, 5, 0.02, 2.0, 99);
        let mut bptt_a = OnlineSurrogateBpttBaseline::new(16, 24, 5, 0.02, 2.0, 99);
        let mut bptt_b = OnlineSurrogateBpttBaseline::new(16, 24, 5, 0.02, 2.0, 99);

        assert_eq!(sgd_a.param_count(), bptt_a.param_count());
        assert_eq!(sgd_a.param_count(), 24 * 16 + 5 * 24 + 5);

        let short = vec![1.0f32; 10 * 16];
        let long = vec![1.0f32; 200 * 16];

        assert_eq!(
            sgd_a.step_online(&short, 10, 0),
            sgd_b.step_online(&short, 10, 0)
        );
        assert_eq!(
            bptt_a.step_online(&short, 10, 0),
            bptt_b.step_online(&short, 10, 0)
        );
        let mem_short = bptt_a.last_temporal_bytes();
        let _ = bptt_a.step_online(&long, 200, 1);
        let mem_long = bptt_a.last_temporal_bytes();

        // Explicit O(T) memory growth: 20x longer T => 20x larger temporal cache.
        assert_eq!(mem_long, mem_short * 20);
        assert!(bptt_a.peak_resident_bytes(200) > bptt_a.peak_resident_bytes(10));
    }
}
