//! Parameter-matched BPTT comparator on the identical [`RecurrentAlifNet`] forward graph.
//!
//! **GC1-exempt reference baseline ONLY (`*_baseline.rs`).**
//!
//! Provides exact surrogate-gradient BPTT through the exact same recurrent ALIF forward
//! dynamics, dual-timescale filtered readout, and trainable parameter set as
//! [`crate::recurrent_alif_eprop`], with both optimizer-matched SGD (`train_alif_bptt_sgd`)
//! and Adam (`train_alif_bptt_adam`).

#![allow(clippy::needless_range_loop)]

use binn_engine::{THETA_REST, V_RESET};

use crate::recurrent_alif_eprop::{softmax_into, RecurrentAlifNet};
use crate::shared_bptt::{
    DenseTemporalExample, NonFiniteGradient, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, GRADIENT_CLIP_NORM,
};

/// Gradients matching every trainable parameter of [`RecurrentAlifNet`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentAlifGradients {
    pub win: Vec<f32>,
    pub wrec: Vec<f32>,
    pub bin: Vec<f32>,
    pub wout: Vec<f32>,
    pub bout: Vec<f32>,
}

impl RecurrentAlifGradients {
    pub fn zeros(model: &RecurrentAlifNet) -> Self {
        Self {
            win: vec![0.0; model.win.len()],
            wrec: vec![0.0; model.wrec.len()],
            bin: vec![0.0; model.bin.len()],
            wout: vec![0.0; model.wout.len()],
            bout: vec![0.0; model.bout.len()],
        }
    }

    pub fn all_finite(&self) -> bool {
        self.win.iter().all(|v| v.is_finite())
            && self.wrec.iter().all(|v| v.is_finite())
            && self.bin.iter().all(|v| v.is_finite())
            && self.wout.iter().all(|v| v.is_finite())
            && self.bout.iter().all(|v| v.is_finite())
    }

    pub fn global_norm(&self) -> f32 {
        let mut sum = 0.0f64;
        for &v in self
            .win
            .iter()
            .chain(&self.wrec)
            .chain(&self.bin)
            .chain(&self.wout)
            .chain(&self.bout)
        {
            let w = f64::from(v);
            sum += w * w;
        }
        sum.sqrt() as f32
    }

    pub fn scale(&mut self, factor: f32) {
        for v in self
            .win
            .iter_mut()
            .chain(&mut self.wrec)
            .chain(&mut self.bin)
            .chain(&mut self.wout)
            .chain(&mut self.bout)
        {
            *v *= factor;
        }
    }
}

/// Step diagnostics for BPTT training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlifBpttStepDiagnostics {
    pub loss: f32,
    pub unclipped_global_norm: f32,
    pub clipped_global_norm: f32,
}

/// Exact surrogate BPTT loss and gradients on [`RecurrentAlifNet`].
pub fn alif_bptt_loss_and_gradients(
    model: &RecurrentAlifNet,
    example: &DenseTemporalExample,
) -> (f32, RecurrentAlifGradients) {
    model.validate_example(example);
    let cfg = model.config;
    let h = cfg.hidden;
    let n_in = cfg.n_in;
    let t_len = cfg.timesteps;
    let n_classes = cfg.n_classes;

    let alpha = cfg.alpha();
    let rho = cfg.rho();
    let beta_a = cfg.beta_a;
    let kappa_fast = cfg.kappa_fast();
    let kappa_slow = cfg.kappa_slow();
    let dual_alpha = cfg.dual_alpha;

    // Forward pass caching trajectories needed for exact BPTT.
    let mut z_hist = vec![0.0f32; t_len * h];
    let mut surr_hist = vec![0.0f32; t_len * h];
    let mut s_prev_hist = vec![0.0f32; t_len * h];
    let mut u = vec![0.0f32; h];
    let mut a = vec![0.0f32; h];
    let mut s_prev = vec![0.0f32; h];
    let mut r_fast = vec![0.0f32; h];
    let mut r_slow = vec![0.0f32; h];

    for t in 0..t_len {
        let frame = &example.frames[t * n_in..(t + 1) * n_in];
        s_prev_hist[t * h..(t + 1) * h].copy_from_slice(&s_prev);
        for i in 0..h {
            let mut cur = model.bin[i];
            let in_row = &model.win[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                let x = frame[j];
                if x != 0.0 {
                    cur += in_row[j] * x;
                }
            }
            let rec_row = &model.wrec[i * h..(i + 1) * h];
            for k in 0..h {
                if k != i && s_prev[k] != 0.0 {
                    cur += rec_row[k] * s_prev[k];
                }
            }

            let ui = alpha * u[i] + cur;
            let theta_i = THETA_REST + beta_a * a[i];
            let sg = model.surrogate(ui - theta_i);
            let spike = if ui >= theta_i { 1.0f32 } else { 0.0 };

            u[i] = if spike > 0.5 { V_RESET } else { ui };
            a[i] = rho * a[i] + spike;
            z_hist[t * h + i] = spike;
            surr_hist[t * h + i] = sg;
            r_fast[i] = kappa_fast * r_fast[i] + spike;
            r_slow[i] = kappa_slow * r_slow[i] + spike;
        }
        s_prev.copy_from_slice(&z_hist[t * h..(t + 1) * h]);
    }

    let mut features = vec![0.0f32; h];
    for i in 0..h {
        features[i] = dual_alpha * r_fast[i] + (1.0 - dual_alpha) * r_slow[i];
    }

    let mut logits = vec![0.0f32; n_classes];
    for c in 0..n_classes {
        let mut sum = model.bout[c];
        let out_row = &model.wout[c * h..(c + 1) * h];
        for i in 0..h {
            sum += out_row[i] * features[i];
        }
        logits[c] = sum;
    }

    let mut probs = Vec::with_capacity(n_classes);
    softmax_into(&logits, &mut probs);
    let target = example.label as usize;
    let loss = -probs[target].max(1e-7).ln();

    let mut delta = probs;
    delta[target] -= 1.0;

    let mut grads = RecurrentAlifGradients::zeros(model);
    let mut d_feat = vec![0.0f32; h];
    for c in 0..n_classes {
        let dc = delta[c];
        grads.bout[c] = dc;
        let out_row = &model.wout[c * h..(c + 1) * h];
        let grad_out_row = &mut grads.wout[c * h..(c + 1) * h];
        for i in 0..h {
            grad_out_row[i] = dc * features[i];
            d_feat[i] += out_row[i] * dc;
        }
    }

    // Reverse-time propagation through recurrent ALIF dynamics.
    let mut du_next = vec![0.0f32; h];
    let mut da_next = vec![0.0f32; h];
    let mut du_curr = vec![0.0f32; h];
    let mut da_curr = vec![0.0f32; h];

    let mut pow_fast = 1.0f32;
    let mut pow_slow = 1.0f32;
    let w_fast = dual_alpha;
    let w_slow = 1.0 - dual_alpha;

    for t in (0..t_len).rev() {
        let readout_w = pow_fast * w_fast + pow_slow * w_slow;
        let frame = &example.frames[t * n_in..(t + 1) * n_in];
        let z_t = &z_hist[t * h..(t + 1) * h];
        let sg_t = &surr_hist[t * h..(t + 1) * h];
        let sp_t = &s_prev_hist[t * h..(t + 1) * h];

        for i in 0..h {
            // Credit into z_i(t) from readout, adaptation state a_i(t), and recurrent fan-out at t+1.
            let mut dz = readout_w * d_feat[i] + da_next[i];
            if t + 1 < t_len {
                for m in 0..h {
                    if m != i {
                        dz += model.wrec[m * h + i] * du_next[m];
                    }
                }
            }

            let sg = sg_t[i];
            // Hard-reset detached surrogate derivative: u_post(t) = (1 - z(t)) * u_pre(t).
            let du = du_next[i] * alpha * (1.0 - z_t[i]) + dz * sg;
            du_curr[i] = du;
            da_curr[i] = rho * da_next[i] - beta_a * dz * sg;

            grads.bin[i] += du;
            let grad_in_row = &mut grads.win[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                let x = frame[j];
                if x != 0.0 {
                    grad_in_row[j] += du * x;
                }
            }
            let grad_rec_row = &mut grads.wrec[i * h..(i + 1) * h];
            for k in 0..h {
                if k != i && sp_t[k] != 0.0 {
                    grad_rec_row[k] += du * sp_t[k];
                }
            }
        }

        std::mem::swap(&mut du_next, &mut du_curr);
        std::mem::swap(&mut da_next, &mut da_curr);
        pow_fast *= kappa_fast;
        pow_slow *= kappa_slow;
    }

    (loss, grads)
}

fn clip_alif_gradients(
    gradients: &RecurrentAlifGradients,
) -> Result<(RecurrentAlifGradients, f32, f32), NonFiniteGradient> {
    if !gradients.all_finite() {
        return Err(NonFiniteGradient);
    }
    let mut clipped = gradients.clone();
    let unclipped = clipped.global_norm();
    if !unclipped.is_finite() {
        return Err(NonFiniteGradient);
    }
    if unclipped > GRADIENT_CLIP_NORM {
        let factor = GRADIENT_CLIP_NORM / unclipped;
        if !factor.is_finite() {
            return Err(NonFiniteGradient);
        }
        clipped.scale(factor);
        if !clipped.all_finite() {
            return Err(NonFiniteGradient);
        }
    }
    let clipped_norm = clipped.global_norm();
    if !clipped_norm.is_finite() {
        return Err(NonFiniteGradient);
    }
    Ok((clipped, unclipped, clipped_norm))
}

/// Optimizer-matched plain SGD BPTT comparator on [`RecurrentAlifNet`].
pub fn train_alif_bptt_sgd(
    model: &mut RecurrentAlifNet,
    train: &[DenseTemporalExample],
    epochs: usize,
    lr: f32,
) -> Result<Vec<AlifBpttStepDiagnostics>, NonFiniteGradient> {
    assert!(!train.is_empty(), "train_alif_bptt_sgd requires data");
    assert!(lr > 0.0 && lr.is_finite(), "lr must be finite > 0");
    let h = model.config.hidden;
    let mut diagnostics = Vec::with_capacity(epochs.saturating_mul(train.len()));
    for _ in 0..epochs {
        for ex in train {
            let (loss, grads) = alif_bptt_loss_and_gradients(model, ex);
            if !loss.is_finite() {
                return Err(NonFiniteGradient);
            }
            let (clipped, unclipped_global_norm, clipped_global_norm) =
                clip_alif_gradients(&grads)?;
            for (p, &g) in model.win.iter_mut().zip(&clipped.win) {
                *p -= lr * g;
            }
            for i in 0..h {
                for k in 0..h {
                    let idx = i * h + k;
                    if i != k {
                        model.wrec[idx] -= lr * clipped.wrec[idx];
                    } else {
                        model.wrec[idx] = 0.0;
                    }
                }
            }
            for (p, &g) in model.bin.iter_mut().zip(&clipped.bin) {
                *p -= lr * g;
            }
            for (p, &g) in model.wout.iter_mut().zip(&clipped.wout) {
                *p -= lr * g;
            }
            for (p, &g) in model.bout.iter_mut().zip(&clipped.bout) {
                *p -= lr * g;
            }
            diagnostics.push(AlifBpttStepDiagnostics {
                loss,
                unclipped_global_norm,
                clipped_global_norm,
            });
        }
    }
    Ok(diagnostics)
}

/// Adam BPTT comparator on [`RecurrentAlifNet`] with configurable `lr`.
pub fn train_alif_bptt_adam(
    model: &mut RecurrentAlifNet,
    train: &[DenseTemporalExample],
    epochs: usize,
    lr: f32,
) -> Result<Vec<AlifBpttStepDiagnostics>, NonFiniteGradient> {
    assert!(!train.is_empty(), "train_alif_bptt_adam requires data");
    assert!(lr > 0.0 && lr.is_finite(), "lr must be finite > 0");
    let h = model.config.hidden;
    let total_slots =
        model.win.len() + model.wrec.len() + model.bin.len() + model.wout.len() + model.bout.len();
    let mut m1 = vec![0.0f32; total_slots];
    let mut m2 = vec![0.0f32; total_slots];
    let mut step = 0u64;
    let mut diagnostics = Vec::with_capacity(epochs.saturating_mul(train.len()));

    for _ in 0..epochs {
        for ex in train {
            let (loss, grads) = alif_bptt_loss_and_gradients(model, ex);
            if !loss.is_finite() {
                return Err(NonFiniteGradient);
            }
            let (clipped, unclipped_global_norm, clipped_global_norm) =
                clip_alif_gradients(&grads)?;
            step += 1;
            let bias1 = 1.0 - ADAM_BETA1.powi(step as i32);
            let bias2 = 1.0 - ADAM_BETA2.powi(step as i32);

            for (idx, (p, &g)) in model
                .win
                .iter_mut()
                .chain(&mut model.wrec)
                .chain(&mut model.bin)
                .chain(&mut model.wout)
                .chain(&mut model.bout)
                .zip(
                    clipped
                        .win
                        .iter()
                        .chain(&clipped.wrec)
                        .chain(&clipped.bin)
                        .chain(&clipped.wout)
                        .chain(&clipped.bout),
                )
                .enumerate()
            {
                m1[idx] = ADAM_BETA1 * m1[idx] + (1.0 - ADAM_BETA1) * g;
                m2[idx] = ADAM_BETA2 * m2[idx] + (1.0 - ADAM_BETA2) * g * g;
                let m_hat = m1[idx] / bias1;
                let v_hat = m2[idx] / bias2;
                *p -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
            }
            // Enforce zero diagonal invariant on wrec.
            for i in 0..h {
                model.wrec[i * h + i] = 0.0;
            }

            diagnostics.push(AlifBpttStepDiagnostics {
                loss,
                unclipped_global_norm,
                clipped_global_norm,
            });
        }
    }
    Ok(diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recurrent_alif_eprop::RecurrentAlifConfig;

    fn sample_dataset() -> Vec<DenseTemporalExample> {
        let n_in = 8;
        let timesteps = 16;
        (0..4)
            .map(|label| {
                let mut frames = vec![0.0f32; timesteps * n_in];
                for offset in 0..4 {
                    let t = if label < 2 { 2 + offset } else { 8 + offset };
                    frames[t * n_in + offset] = 1.0;
                    let t2 = if label < 2 { 8 + offset } else { 2 + offset };
                    frames[t2 * n_in + 4 + offset] = 1.0;
                }
                DenseTemporalExample {
                    frames,
                    timesteps,
                    n_in,
                    label: label as u32,
                }
            })
            .collect()
    }

    #[test]
    fn readout_gradients_match_finite_differences() {
        let cfg = RecurrentAlifConfig::new(8, 16, 4, 8, 12.0, 0.2, 10.0);
        let net = RecurrentAlifNet::new(cfg, 19);
        let ex = &sample_dataset()[1];
        let (_loss, grads) = alif_bptt_loss_and_gradients(&net, ex);

        let eps = 1e-3f32;
        for c in 0..cfg.n_classes {
            for i in 0..cfg.hidden {
                let idx = c * cfg.hidden + i;
                let mut plus = net.clone();
                plus.wout[idx] += eps;
                let (lp, _) = alif_bptt_loss_and_gradients(&plus, ex);
                let mut minus = net.clone();
                minus.wout[idx] -= eps;
                let (lm, _) = alif_bptt_loss_and_gradients(&minus, ex);
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (grads.wout[idx] - fd).abs() < 5e-3,
                    "wout[{c},{i}] mismatch: analytical={} fd={fd}",
                    grads.wout[idx]
                );
            }
        }
    }

    #[test]
    fn bptt_sgd_and_adam_replay_bit_identically() {
        let cfg = RecurrentAlifConfig::new(8, 16, 4, 12, 12.0, 0.2, 10.0);
        let data = sample_dataset();

        let mut sgd_a = RecurrentAlifNet::new(cfg, 31);
        let d_sgd_a = train_alif_bptt_sgd(&mut sgd_a, &data, 4, 0.01).unwrap();
        let mut sgd_b = RecurrentAlifNet::new(cfg, 31);
        let d_sgd_b = train_alif_bptt_sgd(&mut sgd_b, &data, 4, 0.01).unwrap();
        assert_eq!(sgd_a.parameter_fingerprint(), sgd_b.parameter_fingerprint());
        assert_eq!(d_sgd_a, d_sgd_b);

        let mut adam_a = RecurrentAlifNet::new(cfg, 31);
        let d_adam_a = train_alif_bptt_adam(&mut adam_a, &data, 4, 0.003).unwrap();
        let mut adam_b = RecurrentAlifNet::new(cfg, 31);
        let d_adam_b = train_alif_bptt_adam(&mut adam_b, &data, 4, 0.003).unwrap();
        assert_eq!(
            adam_a.parameter_fingerprint(),
            adam_b.parameter_fingerprint()
        );
        assert_eq!(d_adam_a, d_adam_b);
    }
}
