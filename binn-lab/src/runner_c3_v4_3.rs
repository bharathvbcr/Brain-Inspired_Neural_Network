//! Protocol v4.3 wake-sleep local credit replay and shared-parameter D4
//! continual-shift runner.
//!
//! Implements the four preregistered Protocol v4.3A arms:
//! - `bptt-terminal`: exact terminal-loss BPTT ceiling (disclosed reference)
//! - `rpe-three-factor-replay`: scalar RPE three-factor rule + episodic replay
//! - `dkp-uncond-replay`: unconditioned Kolen-Pollack feedback + episodic replay
//! - `dkp-wake-sleep-replay`: operation-conditioned local wake-sleep feedback +
//!   episodic replay (strictly zero weight copy, feedback frozen during wake)
//!
//! Also implements the shared-parameter D4 continual-shift benchmark at `D = 6`
//! comparing no-replay vs episodic-replay learners under D4 transition-table
//! remapping or readout-state permutation.

use std::collections::BTreeSet;

use rayon::prelude::*;

use binn_core::Rng;
use binn_data::{enumerate_examples_with_mapping, CreditDepthExample, CreditDepthMapping};

use crate::c3_v4_3_config::{C3V43Arm, C3V43Config, ContinualShiftKind, C3_V4_3_PROTOCOL_VERSION};
use crate::guards::{gap_closed_clamped, Degeneracy, ReadoutAudit, StimulusProbe};
use crate::logging::json_escape;
use crate::runner::{mean_var, std_error};

/// Two-sided 95% z-critical value used for lower confidence bounds.
const Z_95: f32 = 1.96;

/// Verdict for a Protocol v4.3A arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V43ArmVerdict {
    Ceiling,
    Pass,
    Kill,
}

impl C3V43ArmVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ceiling => "CEILING",
            Self::Pass => "PASS",
            Self::Kill => "KILL",
        }
    }
}

/// Schedule classification (pilot vs locked scientific).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C3V43Schedule {
    Pilot,
    Scientific,
}

impl C3V43Schedule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Scientific => "SCIENTIFIC",
        }
    }
}

/// Per-(arm, depth) summary across seeds.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V43DepthResult {
    pub arm: C3V43Arm,
    pub depth: usize,
    pub mean_accuracy: f32,
    pub std_accuracy: f32,
    pub lcb95_accuracy: f32,
    pub seed_accuracies: Vec<f32>,
    pub selected_lr: f32,
    pub readout_degenerate: bool,
}

/// Per-arm aggregate verdict and D* summary.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V43ArmSummary {
    pub arm: C3V43Arm,
    pub config_hash: String,
    pub d_star: usize,
    pub max_depth_mean: f32,
    pub max_depth_std: f32,
    pub max_depth_lcb95: f32,
    pub max_depth_gap_closed: f32,
    pub verdict: C3V43ArmVerdict,
}

/// Continual-shift summary for one condition (no-replay vs episodic-replay).
#[derive(Clone, Debug, PartialEq)]
pub struct ContinualShiftConditionResult {
    pub replay_enabled: bool,
    pub a_pre_mean: f32,
    pub a_pre_std: f32,
    pub a_post_mean: f32,
    pub a_post_std: f32,
    pub forgetting_mean: f32,
    pub forgetting_std: f32,
    pub b_acc_mean: f32,
    pub b_acc_std: f32,
    pub seed_a_pre: Vec<f32>,
    pub seed_a_post: Vec<f32>,
    pub seed_forgetting: Vec<f32>,
    pub seed_b_acc: Vec<f32>,
}

/// Full continual-shift report comparing no-replay vs episodic-replay.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinualShiftReport {
    pub shift_kind: ContinualShiftKind,
    pub depth: usize,
    pub n_seeds: usize,
    pub no_replay: ContinualShiftConditionResult,
    pub with_replay: ContinualShiftConditionResult,
    pub forgetting_reduction: f32,
    pub shift_valid: bool,
}

/// Complete Protocol v4.3 report (depth suite + continual shift).
#[derive(Clone, Debug, PartialEq)]
pub struct C3V43Report {
    pub protocol_version: u64,
    pub schedule: C3V43Schedule,
    pub suite_hash: String,
    pub depth_results: Vec<C3V43DepthResult>,
    pub arm_summaries: Vec<C3V43ArmSummary>,
    pub continual_shift: Option<ContinualShiftReport>,
}

impl C3V43Report {
    pub fn arm_summary(&self, arm: C3V43Arm) -> &C3V43ArmSummary {
        self.arm_summaries
            .iter()
            .find(|s| s.arm == arm)
            .expect("C3V43 arm summary missing")
    }
}

/// Train/test split for a compositional depth task.
#[derive(Clone, Debug)]
pub struct DepthSplit {
    pub train: Vec<CreditDepthExample>,
    pub test: Vec<CreditDepthExample>,
}

/// Build a deterministic train/test split for a mapping and depth.
///
/// For `depth >= 4`, `train` and `test` are strictly disjoint subsets of the
/// enumerated `(start, operations)` universe (75% train / 25% held-out test).
/// For `depth < 4`, where the total universe is at most 32 examples, all unique
/// examples are used for both training and evaluation.
pub fn build_depth_split(
    mapping: &CreditDepthMapping,
    depth: usize,
    seed: u64,
    allowed_starts: Option<&[usize]>,
) -> DepthSplit {
    let mut all: Vec<CreditDepthExample> = enumerate_examples_with_mapping(depth, mapping)
        .into_iter()
        .filter(|ex| {
            allowed_starts
                .map(|starts| starts.contains(&ex.start))
                .unwrap_or(true)
        })
        .collect();
    let mut rng = Rng::new(seed ^ 0x5F17_D400_u64.wrapping_add(depth as u64));
    shuffle_slice(&mut all, &mut rng);

    if depth >= 4 {
        let n_test = (all.len() / 4).max(1);
        let split_at = all.len() - n_test;
        let test = all.split_off(split_at);
        DepthSplit { train: all, test }
    } else {
        let test = all.clone();
        DepthSplit { train: all, test }
    }
}

fn shuffle_slice<T>(slice: &mut [T], rng: &mut Rng) {
    let n = slice.len();
    for i in (1..n).rev() {
        let j = rng.gen_index(i + 1);
        slice.swap(i, j);
    }
}

fn sample_standard_normal(rng: &mut Rng) -> f32 {
    // Box-Muller transform using Rng::next_f32 in [0, 1).
    let u1 = rng.next_f32().clamp(1e-7, 1.0 - 1e-7);
    let u2 = rng.next_f32();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Operation-gated compositional network for C3 (D4 group composition).
#[derive(Clone, Debug)]
struct CompositionalNet {
    depth: usize,
    n_states: usize,
    n_ops: usize,
    dims: Vec<usize>,
    /// Forward weights: `w[layer][op]` of shape `(dims[l+1], dims[l])`.
    w: Vec<Vec<Vec<f32>>>,
    /// Forward biases: `b[layer][op]` of shape `(dims[l+1],)`.
    b: Vec<Vec<Vec<f32>>>,
    /// Readout weights: shape `(n_states, dims[depth])`.
    w_out: Vec<f32>,
    /// Readout biases: shape `(n_states,)`.
    b_out: Vec<f32>,
    /// Operation-conditioned feedback weights: `fb_w[layer][op]` of shape `(dims[l], dims[l+1])`.
    fb_w: Vec<Vec<Vec<f32>>>,
    /// Unconditioned feedback weights: `fb_w_shared[layer]` of shape `(dims[l], dims[l+1])`.
    fb_w_shared: Vec<Vec<f32>>,
    /// Readout feedback weights: shape `(dims[depth], n_states)`.
    fb_out: Vec<f32>,
}

/// Forward pass activations cached for local or BPTT updates.
struct ForwardCache {
    h: Vec<Vec<f32>>,
    probs: Vec<f32>,
    prediction: usize,
    #[cfg(test)]
    loss: f32,
}

impl CompositionalNet {
    fn new(depth: usize, n_states: usize, n_ops: usize, hidden: usize, seed: u64) -> Self {
        let mut dims = Vec::with_capacity(depth + 1);
        dims.push(n_states);
        for _ in 0..depth {
            dims.push(hidden);
        }

        let mut fwd_rng = Rng::new(seed ^ 0xF0F0_1234_u64);
        let mut fb_rng = Rng::new(seed ^ 0xBABA_5678_u64);

        let mut w = Vec::with_capacity(depth);
        let mut b = Vec::with_capacity(depth);
        let mut fb_w = Vec::with_capacity(depth);
        let mut fb_w_shared = Vec::with_capacity(depth);

        for l in 0..depth {
            let in_dim = dims[l];
            let out_dim = dims[l + 1];
            let fwd_scale = (2.0 / (in_dim + out_dim) as f32).sqrt();
            let fb_scale = (2.0 / (in_dim + out_dim) as f32).sqrt();

            let mut layer_w = Vec::with_capacity(n_ops);
            let mut layer_b = Vec::with_capacity(n_ops);
            let mut layer_fb = Vec::with_capacity(n_ops);

            for _op in 0..n_ops {
                let mat: Vec<f32> = (0..out_dim * in_dim)
                    .map(|_| sample_standard_normal(&mut fwd_rng) * fwd_scale)
                    .collect();
                layer_w.push(mat);
                layer_b.push(vec![0.0; out_dim]);

                let fb_mat: Vec<f32> = (0..in_dim * out_dim)
                    .map(|_| sample_standard_normal(&mut fb_rng) * fb_scale)
                    .collect();
                layer_fb.push(fb_mat);
            }
            let shared_fb: Vec<f32> = (0..in_dim * out_dim)
                .map(|_| sample_standard_normal(&mut fb_rng) * fb_scale)
                .collect();

            w.push(layer_w);
            b.push(layer_b);
            fb_w.push(layer_fb);
            fb_w_shared.push(shared_fb);
        }

        let out_scale = (2.0 / (dims[depth] + n_states) as f32).sqrt();
        let w_out: Vec<f32> = (0..n_states * dims[depth])
            .map(|_| sample_standard_normal(&mut fwd_rng) * out_scale)
            .collect();
        let b_out = vec![0.0; n_states];
        let fb_out: Vec<f32> = (0..dims[depth] * n_states)
            .map(|_| sample_standard_normal(&mut fb_rng) * out_scale)
            .collect();

        Self {
            depth,
            n_states,
            n_ops,
            dims,
            w,
            b,
            w_out,
            b_out,
            fb_w,
            fb_w_shared,
            fb_out,
        }
    }

    fn forward(&self, ex: &CreditDepthExample) -> ForwardCache {
        let mut h = Vec::with_capacity(self.depth + 1);
        let mut h0 = vec![0.0f32; self.n_states];
        h0[ex.start] = 1.0;
        h.push(h0);

        for l in 0..self.depth {
            let op = ex.operations[l] % self.n_ops;
            let in_dim = self.dims[l];
            let out_dim = self.dims[l + 1];
            let prev = &h[l];
            let weights = &self.w[l][op];
            let biases = &self.b[l][op];
            let mut next = vec![0.0f32; out_dim];
            for r in 0..out_dim {
                let row = &weights[r * in_dim..(r + 1) * in_dim];
                let mut acc = biases[r];
                for c in 0..in_dim {
                    acc += row[c] * prev[c];
                }
                next[r] = acc.tanh();
            }
            h.push(next);
        }

        let last_dim = self.dims[self.depth];
        let last_h = &h[self.depth];
        let mut logits = vec![0.0f32; self.n_states];
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..self.n_states {
            let row = &self.w_out[c * last_dim..(c + 1) * last_dim];
            let mut acc = self.b_out[c];
            for j in 0..last_dim {
                acc += row[j] * last_h[j];
            }
            logits[c] = acc;
            if acc > max_logit {
                max_logit = acc;
            }
        }

        let mut probs = vec![0.0f32; self.n_states];
        let mut sum_exp = 0.0f32;
        for c in 0..self.n_states {
            let e = (logits[c] - max_logit).exp();
            probs[c] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);
        let mut best_c = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for (c, p) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            if *p > best_p {
                best_p = *p;
                best_c = c;
            }
        }
        #[cfg(test)]
        let loss = -probs[ex.target].max(1e-12).ln();
        ForwardCache {
            h,
            probs,
            prediction: best_c,
            #[cfg(test)]
            loss,
        }
    }

    fn evaluate_accuracy(&self, examples: &[CreditDepthExample]) -> f32 {
        self.evaluate_with_audit(examples).0
    }

    /// Evaluate accuracy alongside a [`ReadoutAudit`] and [`StimulusProbe`] to
    /// guard against constant predictors and undelivered stimuli.
    fn evaluate_with_audit(&self, examples: &[CreditDepthExample]) -> (f32, ReadoutAudit) {
        if examples.is_empty() {
            return (0.0, ReadoutAudit::new(&[], &[], None));
        }
        let mut probe = StimulusProbe::new();
        let mut preds_parity = Vec::with_capacity(examples.len());
        let mut truths_parity = Vec::with_capacity(examples.len());
        let mut correct = 0usize;
        for ex in examples {
            let cache = self.forward(ex);
            probe.observe_f32(&cache.h[self.depth]);
            if cache.prediction == ex.target {
                correct += 1;
            }
            preds_parity.push((cache.prediction & 1) == 0);
            truths_parity.push((ex.target & 1) == 0);
        }
        let acc = correct as f32 / examples.len() as f32;
        let audit = ReadoutAudit::new(&preds_parity, &truths_parity, Some(&probe));
        (acc, audit)
    }

    /// Exact BPTT gradients for terminal cross-entropy loss.
    fn compute_bptt_grads(&self, ex: &CreditDepthExample) -> BpttGrads {
        let cache = self.forward(ex);
        let mut delta_out = cache.probs.clone();
        delta_out[ex.target] -= 1.0;

        let last_dim = self.dims[self.depth];
        let mut grad_w_out = vec![0.0f32; self.n_states * last_dim];
        for c in 0..self.n_states {
            let d = delta_out[c];
            for j in 0..last_dim {
                grad_w_out[c * last_dim + j] = d * cache.h[self.depth][j];
            }
        }
        let grad_b_out = delta_out.clone();

        // Propagate into top hidden layer using w_out^T.
        let mut delta_h = vec![0.0f32; last_dim];
        for j in 0..last_dim {
            let mut acc = 0.0f32;
            for c in 0..self.n_states {
                acc += self.w_out[c * last_dim + j] * delta_out[c];
            }
            let act = cache.h[self.depth][j];
            delta_h[j] = acc * (1.0 - act * act);
        }

        let mut grad_w = vec![Vec::new(); self.depth];
        let mut grad_b = vec![Vec::new(); self.depth];
        for l in (0..self.depth).rev() {
            let op = ex.operations[l] % self.n_ops;
            let in_dim = self.dims[l];
            let out_dim = self.dims[l + 1];
            let mut gw = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                let d = delta_h[r];
                for c in 0..in_dim {
                    gw[r * in_dim + c] = d * cache.h[l][c];
                }
            }
            grad_w[l] = gw;
            grad_b[l] = delta_h.clone();

            if l > 0 {
                let weights = &self.w[l][op];
                let mut delta_prev = vec![0.0f32; in_dim];
                for c in 0..in_dim {
                    let mut acc = 0.0f32;
                    for r in 0..out_dim {
                        acc += weights[r * in_dim + c] * delta_h[r];
                    }
                    let act = cache.h[l][c];
                    delta_prev[c] = acc * (1.0 - act * act);
                }
                delta_h = delta_prev;
            }
        }

        BpttGrads {
            grad_w,
            grad_b,
            grad_w_out,
            grad_b_out,
        }
    }

    fn step_bptt(&mut self, ex: &CreditDepthExample, lr: f32, wd: f32) {
        let grads = self.compute_bptt_grads(ex);
        for (w_val, &g) in self.w_out.iter_mut().zip(grads.grad_w_out.iter()) {
            *w_val -= lr * (g.clamp(-5.0, 5.0) + wd * *w_val);
        }
        for (b_val, &g) in self.b_out.iter_mut().zip(grads.grad_b_out.iter()) {
            *b_val -= lr * g.clamp(-5.0, 5.0);
        }
        for l in 0..self.depth {
            let op = ex.operations[l] % self.n_ops;
            for (w_val, &g) in self.w[l][op].iter_mut().zip(grads.grad_w[l].iter()) {
                *w_val -= lr * (g.clamp(-5.0, 5.0) + wd * *w_val);
            }
            for (b_val, &g) in self.b[l][op].iter_mut().zip(grads.grad_b[l].iter()) {
                *b_val -= lr * g.clamp(-5.0, 5.0);
            }
        }
    }

    /// Scalar RPE three-factor update (no vector error propagation).
    fn step_rpe_three_factor(
        &mut self,
        ex: &CreditDepthExample,
        lr: f32,
        wd: f32,
        baseline: &mut f32,
        rng: &mut Rng,
    ) {
        let cache = self.forward(ex);
        // Sample action from policy probabilities.
        let u = rng.next_f32();
        let mut cdf = 0.0f32;
        let mut action = self.n_states - 1;
        for (c, &p) in cache.probs.iter().enumerate() {
            cdf += p;
            if u <= cdf {
                action = c;
                break;
            }
        }
        let reward = if action == ex.target { 1.0f32 } else { 0.0f32 };
        let rpe = reward - *baseline;
        *baseline = 0.99 * *baseline + 0.01 * reward;

        // Readout policy-gradient / three-factor step.
        let last_dim = self.dims[self.depth];
        for c in 0..self.n_states {
            let score = (if c == action { 1.0 } else { 0.0 }) - cache.probs[c];
            let delta = (rpe * score).clamp(-2.0, 2.0);
            self.b_out[c] += lr * delta;
            let row = &mut self.w_out[c * last_dim..(c + 1) * last_dim];
            for j in 0..last_dim {
                row[j] += lr * (delta * cache.h[self.depth][j] - wd * row[j]);
            }
        }

        // Hidden layers receive scalar RPE * Hebbian eligibility trace (pre * post).
        for l in 0..self.depth {
            let op = ex.operations[l] % self.n_ops;
            let in_dim = self.dims[l];
            let out_dim = self.dims[l + 1];
            let pre = &cache.h[l];
            let post = &cache.h[l + 1];
            let weights = &mut self.w[l][op];
            let biases = &mut self.b[l][op];
            for r in 0..out_dim {
                let d_post = (rpe * post[r]).clamp(-2.0, 2.0);
                biases[r] += lr * 0.25 * d_post;
                let row = &mut weights[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    row[c] += lr * (0.25 * d_post * pre[c] - wd * row[c]);
                }
            }
        }
    }

    /// Wake forward-weight update using local feedback matrices.
    ///
    /// Strictly local: feedback matrices (`fb_w`, `fb_w_shared`, `fb_out`) are
    /// read-only during wake steps and NEVER updated online or copied from `w`.
    fn step_local_wake(&mut self, ex: &CreditDepthExample, lr: f32, wd: f32, op_conditioned: bool) {
        let cache = self.forward(ex);
        let mut delta_out = cache.probs.clone();
        delta_out[ex.target] -= 1.0;

        let last_dim = self.dims[self.depth];
        // Propagate readout error locally via fb_out (shape: last_dim x n_states).
        let mut delta_h = vec![0.0f32; last_dim];
        for j in 0..last_dim {
            let row = &self.fb_out[j * self.n_states..(j + 1) * self.n_states];
            let mut acc = 0.0f32;
            for c in 0..self.n_states {
                acc += row[c] * delta_out[c];
            }
            let act = cache.h[self.depth][j];
            delta_h[j] = acc * (1.0 - act * act);
        }

        // Update readout weights.
        for c in 0..self.n_states {
            let d = delta_out[c].clamp(-5.0, 5.0);
            self.b_out[c] -= lr * d;
            let row = &mut self.w_out[c * last_dim..(c + 1) * last_dim];
            for j in 0..last_dim {
                let g = (d * cache.h[self.depth][j]).clamp(-5.0, 5.0);
                row[j] -= lr * (g + wd * row[j]);
            }
        }

        // Propagate locally through hidden layers and update forward weights.
        for l in (0..self.depth).rev() {
            let op = ex.operations[l] % self.n_ops;
            let in_dim = self.dims[l];
            let out_dim = self.dims[l + 1];

            // Compute previous layer's local error BEFORE modifying weights.
            let next_delta = if l > 0 {
                let fb_mat = if op_conditioned {
                    &self.fb_w[l][op]
                } else {
                    &self.fb_w_shared[l]
                };
                let mut delta_prev = vec![0.0f32; in_dim];
                for c in 0..in_dim {
                    let row = &fb_mat[c * out_dim..(c + 1) * out_dim];
                    let mut acc = 0.0f32;
                    for r in 0..out_dim {
                        acc += row[r] * delta_h[r];
                    }
                    let act = cache.h[l][c];
                    delta_prev[c] = acc * (1.0 - act * act);
                }
                Some(delta_prev)
            } else {
                None
            };

            // Update forward weights at layer l for active operation `op`.
            let pre = &cache.h[l];
            let weights = &mut self.w[l][op];
            let biases = &mut self.b[l][op];
            for r in 0..out_dim {
                let d = delta_h[r].clamp(-5.0, 5.0);
                biases[r] -= lr * d;
                let row = &mut weights[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    let g = (d * pre[c]).clamp(-5.0, 5.0);
                    row[c] -= lr * (g + wd * row[c]);
                }
            }

            if let Some(dp) = next_delta {
                delta_h = dp;
            }
        }
    }

    /// Sleep-phase local noise-driven feedback alignment (zero weight copy).
    ///
    /// Presynaptic spontaneous noise `xi ~ N(0, I)` is driven forward through
    /// the forward synapse (`y = W * xi`), and the feedback synapse updates via
    /// purely local Hebbian correlation `dB = eta_fb * (xi * y^T - B)`.
    /// Forward weights `W` are never copied into `B`.
    fn sleep_align_feedback(
        &mut self,
        steps: usize,
        fb_lr: f32,
        op_conditioned: bool,
        rng: &mut Rng,
    ) {
        let last_dim = self.dims[self.depth];
        let mut xi_buf = vec![0.0f32; last_dim.max(self.n_states)];
        let mut y_buf = vec![0.0f32; last_dim.max(self.n_states)];

        for _ in 0..steps {
            // 1. Align readout feedback fb_out (shape: last_dim x n_states) via y = w_out * xi.
            for x in xi_buf.iter_mut().take(last_dim) {
                *x = sample_standard_normal(rng);
            }
            for c in 0..self.n_states {
                let row = &self.w_out[c * last_dim..(c + 1) * last_dim];
                let mut acc = 0.0f32;
                for j in 0..last_dim {
                    acc += row[j] * xi_buf[j];
                }
                y_buf[c] = acc;
            }
            for j in 0..last_dim {
                let x = xi_buf[j];
                let fb_row = &mut self.fb_out[j * self.n_states..(j + 1) * self.n_states];
                for c in 0..self.n_states {
                    fb_row[c] += fb_lr * (x * y_buf[c] - fb_row[c]);
                }
            }

            // 2. Align hidden layer feedback (layers 1..depth).
            for l in 1..self.depth {
                let in_dim = self.dims[l];
                let out_dim = self.dims[l + 1];
                if op_conditioned {
                    for op in 0..self.n_ops {
                        for x in xi_buf.iter_mut().take(in_dim) {
                            *x = sample_standard_normal(rng);
                        }
                        let weights = &self.w[l][op];
                        for r in 0..out_dim {
                            let row = &weights[r * in_dim..(r + 1) * in_dim];
                            let mut acc = 0.0f32;
                            for c in 0..in_dim {
                                acc += row[c] * xi_buf[c];
                            }
                            y_buf[r] = acc;
                        }
                        let fb = &mut self.fb_w[l][op];
                        for c in 0..in_dim {
                            let x = xi_buf[c];
                            let fb_row = &mut fb[c * out_dim..(c + 1) * out_dim];
                            for r in 0..out_dim {
                                fb_row[r] += fb_lr * (x * y_buf[r] - fb_row[r]);
                            }
                        }
                    }
                } else {
                    // Unconditioned: one shared feedback matrix receives spontaneous
                    // sleep activity from a random operation, converging to the mean
                    // transpose across operations.
                    let op = rng.gen_index(self.n_ops);
                    for x in xi_buf.iter_mut().take(in_dim) {
                        *x = sample_standard_normal(rng);
                    }
                    let weights = &self.w[l][op];
                    for r in 0..out_dim {
                        let row = &weights[r * in_dim..(r + 1) * in_dim];
                        let mut acc = 0.0f32;
                        for c in 0..in_dim {
                            acc += row[c] * xi_buf[c];
                        }
                        y_buf[r] = acc;
                    }
                    let fb = &mut self.fb_w_shared[l];
                    for c in 0..in_dim {
                        let x = xi_buf[c];
                        let fb_row = &mut fb[c * out_dim..(c + 1) * out_dim];
                        for r in 0..out_dim {
                            fb_row[r] += fb_lr * (x * y_buf[r] - fb_row[r]);
                        }
                    }
                }
            }
        }
    }

    /// Mean cosine similarity between operation-conditioned feedback matrices
    /// and the true transposes of forward weights (diagnostic for tests).
    #[cfg(test)]
    fn feedback_alignment_cosine(&self) -> f32 {
        let mut dot = 0.0f64;
        let mut norm_w = 0.0f64;
        let mut norm_b = 0.0f64;
        let last_dim = self.dims[self.depth];
        for c in 0..self.n_states {
            for j in 0..last_dim {
                let wv = f64::from(self.w_out[c * last_dim + j]);
                let bv = f64::from(self.fb_out[j * self.n_states + c]);
                dot += wv * bv;
                norm_w += wv * wv;
                norm_b += bv * bv;
            }
        }
        for l in 1..self.depth {
            let in_dim = self.dims[l];
            let out_dim = self.dims[l + 1];
            for op in 0..self.n_ops {
                for r in 0..out_dim {
                    for c in 0..in_dim {
                        let wv = f64::from(self.w[l][op][r * in_dim + c]);
                        let bv = f64::from(self.fb_w[l][op][c * out_dim + r]);
                        dot += wv * bv;
                        norm_w += wv * wv;
                        norm_b += bv * bv;
                    }
                }
            }
        }
        if norm_w == 0.0 || norm_b == 0.0 {
            0.0
        } else {
            (dot / (norm_w.sqrt() * norm_b.sqrt())) as f32
        }
    }
}

struct BpttGrads {
    grad_w: Vec<Vec<f32>>,
    grad_b: Vec<Vec<f32>>,
    grad_w_out: Vec<f32>,
    grad_b_out: Vec<f32>,
}

/// Fixed-capacity episodic replay buffer storing ONLY training examples.
#[derive(Clone, Debug)]
struct EpisodicBuffer {
    capacity: usize,
    items: Vec<CreditDepthExample>,
    cursor: usize,
}

impl EpisodicBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            items: Vec::with_capacity(capacity.max(1)),
            cursor: 0,
        }
    }

    fn push(&mut self, example: CreditDepthExample) {
        if self.items.len() < self.capacity {
            self.items.push(example);
        } else {
            self.items[self.cursor] = example;
            self.cursor = (self.cursor + 1) % self.capacity;
        }
    }

    fn sample<'a>(&'a self, rng: &mut Rng) -> Option<&'a CreditDepthExample> {
        if self.items.is_empty() {
            None
        } else {
            let idx = rng.gen_index(self.items.len());
            Some(&self.items[idx])
        }
    }

    #[cfg(test)]
    fn items(&self) -> &[CreditDepthExample] {
        &self.items
    }
}

/// Train one arm on a train split and return the trained network and buffer.
fn train_arm_on_split(
    config: &C3V43Config,
    arm: C3V43Arm,
    depth: usize,
    train: &[CreditDepthExample],
    n_steps: usize,
    lr: f32,
    seed: u64,
) -> (CompositionalNet, EpisodicBuffer) {
    let mut net = CompositionalNet::new(
        depth,
        config.n_states,
        config.n_operations,
        config.hidden_width,
        seed,
    );
    let mut rng = Rng::new(seed ^ 0x7A1E_5EED_u64);
    let mut buffer = EpisodicBuffer::new(config.replay_buffer_size);
    let mut rpe_baseline = 1.0 / config.n_states as f32;

    // Initial pre-wake spontaneous sleep alignment for local feedback arms
    // (purely noise-driven, zero weight copy).
    match arm {
        C3V43Arm::DkpWakeSleepReplay => {
            net.sleep_align_feedback(
                config.sleep_align_steps * 4,
                config.feedback_lr,
                true,
                &mut rng,
            );
        }
        C3V43Arm::DkpUncondReplay => {
            net.sleep_align_feedback(
                config.sleep_align_steps * 4,
                config.feedback_lr,
                false,
                &mut rng,
            );
        }
        C3V43Arm::BpttTerminal | C3V43Arm::RpeThreeFactorReplay => {}
    }

    let cadence = config.replay_cadence.max(1);
    for step in 1..=n_steps {
        let ex = &train[rng.gen_index(train.len())];
        match arm {
            C3V43Arm::BpttTerminal => {
                net.step_bptt(ex, lr, config.weight_decay);
            }
            C3V43Arm::RpeThreeFactorReplay => {
                net.step_rpe_three_factor(ex, lr, config.weight_decay, &mut rpe_baseline, &mut rng);
                buffer.push(ex.clone());
                if step % cadence == 0 {
                    for _ in 0..config.replay_steps_per_sleep {
                        if let Some(replayed) = buffer.sample(&mut rng).cloned() {
                            net.step_rpe_three_factor(
                                &replayed,
                                lr,
                                config.weight_decay,
                                &mut rpe_baseline,
                                &mut rng,
                            );
                        }
                    }
                }
            }
            C3V43Arm::DkpUncondReplay => {
                net.step_local_wake(ex, lr, config.weight_decay, false);
                buffer.push(ex.clone());
                if step % cadence == 0 {
                    net.sleep_align_feedback(
                        config.sleep_align_steps,
                        config.feedback_lr,
                        false,
                        &mut rng,
                    );
                    for _ in 0..config.replay_steps_per_sleep {
                        if let Some(replayed) = buffer.sample(&mut rng).cloned() {
                            net.step_local_wake(&replayed, lr, config.weight_decay, false);
                        }
                    }
                }
            }
            C3V43Arm::DkpWakeSleepReplay => {
                net.step_local_wake(ex, lr, config.weight_decay, true);
                buffer.push(ex.clone());
                if step % cadence == 0 {
                    net.sleep_align_feedback(
                        config.sleep_align_steps,
                        config.feedback_lr,
                        true,
                        &mut rng,
                    );
                    for _ in 0..config.replay_steps_per_sleep {
                        if let Some(replayed) = buffer.sample(&mut rng).cloned() {
                            net.step_local_wake(&replayed, lr, config.weight_decay, true);
                        }
                    }
                }
            }
        }
    }
    (net, buffer)
}

/// Select the best learning rate from `config.lr_grid` using a train-only
/// validation split (never touching the held-out test split).
fn select_lr_from_grid(
    config: &C3V43Config,
    arm: C3V43Arm,
    depth: usize,
    mapping: &CreditDepthMapping,
) -> f32 {
    if config.lr_grid.len() <= 1 {
        return config.lr_grid.first().copied().unwrap_or(0.05);
    }
    let val_seed = config.master_seed ^ 0xA110_C47E_u64 ^ (depth as u64);
    let split = build_depth_split(mapping, depth, val_seed, None);
    // Carve validation subset strictly from split.train (never split.test).
    let (inner_train, inner_val): (&[CreditDepthExample], &[CreditDepthExample]) =
        if split.train.len() >= 12 {
            let cut = split.train.len() - (split.train.len() / 5).max(2);
            (&split.train[..cut], &split.train[cut..])
        } else {
            (&split.train, &split.train)
        };
    let probe_steps = (config.n_train_steps / 3).max(800);
    let mut best_lr = config.lr_grid[0];
    let mut best_acc = -1.0f32;
    for &lr in &config.lr_grid {
        let (net, _buf) =
            train_arm_on_split(config, arm, depth, inner_train, probe_steps, lr, val_seed);
        let acc = net.evaluate_accuracy(inner_val);
        if acc > best_acc {
            best_acc = acc;
            best_lr = lr;
        }
    }
    best_lr
}

/// Run the Protocol v4.3A credit-depth suite and optional continual-shift benchmark.
#[derive(Default)]
pub struct C3V43Runner;

impl C3V43Runner {
    pub fn new() -> Self {
        Self
    }

    /// Run only the Protocol v4.3A credit-depth suite across all four arms.
    pub fn run_depth_suite(&self, config: &C3V43Config) -> C3V43Report {
        self.run_internal(config, true, false)
    }

    /// Run only the shared-parameter D4 continual-shift benchmark.
    pub fn run_continual_shift(&self, config: &C3V43Config) -> ContinualShiftReport {
        let depth = config.shift_depth;
        let block_a_map = CreditDepthMapping::canonical(config.n_states, config.n_operations);
        let block_b_map = match config.shift_kind {
            ContinualShiftKind::D4TableRemap => CreditDepthMapping::d4_table_remap(),
            ContinualShiftKind::ReadoutPermutation => {
                // Non-central transposition (0 <-> 1) that does not commute with D4,
                // forcing shared upper layers and readout weights to adapt.
                CreditDepthMapping::d4_readout_permutation([1, 0, 2, 3])
            }
        };
        let lr = config.lr_grid.get(1).copied().unwrap_or(0.05);
        let seeds = config.seeds();

        // Each seed runs independently in parallel; `.collect()` preserves seed order.
        let per_seed: Vec<(ShiftSeedMetrics, ShiftSeedMetrics)> = seeds
            .par_iter()
            .map(|&seed| {
                run_continual_shift_seed(config, depth, &block_a_map, &block_b_map, lr, seed)
            })
            .collect();

        let no_replay =
            summarize_shift_condition(false, per_seed.iter().map(|(nr, _)| *nr).collect());
        let with_replay =
            summarize_shift_condition(true, per_seed.iter().map(|(_, wr)| *wr).collect());
        let forgetting_reduction = no_replay.forgetting_mean - with_replay.forgetting_mean;
        let shift_valid = no_replay.forgetting_mean > 0.15;

        ContinualShiftReport {
            shift_kind: config.shift_kind,
            depth,
            n_seeds: config.n_seeds,
            no_replay,
            with_replay,
            forgetting_reduction,
            shift_valid,
        }
    }

    /// Run both the Protocol v4.3A credit-depth suite and the continual-shift benchmark.
    pub fn run_all(&self, config: &C3V43Config) -> C3V43Report {
        self.run_internal(config, true, true)
    }

    fn run_internal(
        &self,
        config: &C3V43Config,
        include_depth: bool,
        include_shift: bool,
    ) -> C3V43Report {
        let mapping = CreditDepthMapping::canonical(config.n_states, config.n_operations);
        let seeds = config.seeds();
        let mut depth_results = Vec::new();

        if include_depth {
            for &depth in &config.depths {
                for arm in C3V43Arm::ALL {
                    let lr = select_lr_from_grid(config, arm, depth, &mapping);
                    let seed_outcomes: Vec<(f32, bool)> = seeds
                        .par_iter()
                        .map(|&seed| {
                            let split = build_depth_split(&mapping, depth, seed, None);
                            let (net, _buf) = train_arm_on_split(
                                config,
                                arm,
                                depth,
                                &split.train,
                                config.n_train_steps,
                                lr,
                                seed ^ (depth as u64 * 0x9E37_u64),
                            );
                            let (acc, audit) = net.evaluate_with_audit(&split.test);
                            let fatal = audit.fatal_defects().iter().any(|d| {
                                matches!(
                                    d,
                                    Degeneracy::ConstantPrediction
                                        | Degeneracy::StimulusNotDelivered
                                )
                            });
                            (acc, fatal)
                        })
                        .collect();

                    let seed_accuracies: Vec<f32> =
                        seed_outcomes.iter().map(|(acc, _)| *acc).collect();
                    let readout_degenerate = seed_outcomes.iter().any(|(_, fatal)| *fatal);
                    let (mean_acc, var_acc) = mean_var(&seed_accuracies);
                    let std_acc = var_acc.sqrt();
                    let se = std_error(&seed_accuracies);
                    let lcb95 = (mean_acc - Z_95 * se).clamp(0.0, 1.0);
                    depth_results.push(C3V43DepthResult {
                        arm,
                        depth,
                        mean_accuracy: mean_acc,
                        std_accuracy: std_acc,
                        lcb95_accuracy: lcb95,
                        seed_accuracies,
                        selected_lr: lr,
                        readout_degenerate,
                    });
                }
            }
        }

        let max_depth = config.depths.iter().copied().max().unwrap_or(6);
        let chance = 1.0 / config.n_states as f32;
        let bptt_max_mean = depth_results
            .iter()
            .find(|r| r.arm == C3V43Arm::BpttTerminal && r.depth == max_depth)
            .map(|r| r.mean_accuracy)
            .unwrap_or(1.0);

        let mut arm_summaries = Vec::with_capacity(C3V43Arm::ALL.len());
        for arm in C3V43Arm::ALL {
            let mut d_star = 0usize;
            let mut sorted_depths = config.depths.clone();
            sorted_depths.sort_unstable();
            for d in sorted_depths {
                if let Some(res) = depth_results.iter().find(|r| r.arm == arm && r.depth == d) {
                    if res.lcb95_accuracy >= config.accuracy_floor {
                        d_star = d;
                    } else {
                        break;
                    }
                }
            }

            let max_res = depth_results
                .iter()
                .find(|r| r.arm == arm && r.depth == max_depth);
            let (max_mean, max_std, max_lcb, max_degen) = max_res
                .map(|r| {
                    (
                        r.mean_accuracy,
                        r.std_accuracy,
                        r.lcb95_accuracy,
                        r.readout_degenerate,
                    )
                })
                .unwrap_or((0.0, 0.0, 0.0, true));
            let gap_closed = if arm.is_reference() {
                1.0
            } else {
                gap_closed_clamped(max_mean, chance, bptt_max_mean, 0.05).unwrap_or(0.0)
            };
            let verdict = if arm.is_reference() {
                C3V43ArmVerdict::Ceiling
            } else if !max_degen
                && d_star >= max_depth
                && max_lcb >= config.accuracy_floor
                && gap_closed >= config.gap_closed_floor
            {
                C3V43ArmVerdict::Pass
            } else {
                C3V43ArmVerdict::Kill
            };

            arm_summaries.push(C3V43ArmSummary {
                arm,
                config_hash: config.hash_string_for_arm(arm),
                d_star,
                max_depth_mean: max_mean,
                max_depth_std: max_std,
                max_depth_lcb95: max_lcb,
                max_depth_gap_closed: gap_closed,
                verdict,
            });
        }

        let continual_shift = if include_shift {
            Some(self.run_continual_shift(config))
        } else {
            None
        };

        let schedule = if config.quick || config.n_seeds < config.scientific_n_seeds {
            C3V43Schedule::Pilot
        } else {
            C3V43Schedule::Scientific
        };

        C3V43Report {
            protocol_version: C3_V4_3_PROTOCOL_VERSION,
            schedule,
            suite_hash: config.suite_hash_string(),
            depth_results,
            arm_summaries,
            continual_shift,
        }
    }

    /// Render deterministic CSV of per-depth and continual-shift results.
    pub fn render_csv(report: &C3V43Report) -> String {
        let mut out = String::from(
            "section,arm_or_condition,depth,mean_accuracy,std_accuracy,lcb95_accuracy,gap_closed,d_star,verdict,selected_lr,config_hash\n",
        );
        for res in &report.depth_results {
            let summary = report.arm_summary(res.arm);
            out.push_str(&format!(
                "depth,{},{},{:.6},{:.6},{:.6},{:.6},{},{},{:.4},{}\n",
                res.arm.as_str(),
                res.depth,
                res.mean_accuracy,
                res.std_accuracy,
                res.lcb95_accuracy,
                summary.max_depth_gap_closed,
                summary.d_star,
                summary.verdict.as_str(),
                res.selected_lr,
                summary.config_hash,
            ));
        }
        if let Some(shift) = &report.continual_shift {
            for (label, cond) in [
                ("no-replay", &shift.no_replay),
                ("episodic-replay", &shift.with_replay),
            ] {
                out.push_str(&format!(
                    "shift-{},{},{},{:.6},{:.6},{:.6},{:.6},0,{},0.0000,{}\n",
                    shift.shift_kind.as_str(),
                    label,
                    shift.depth,
                    cond.a_post_mean,
                    cond.forgetting_mean,
                    cond.a_pre_mean,
                    cond.b_acc_mean,
                    if shift.shift_valid {
                        "VALID"
                    } else {
                        "INVALID"
                    },
                    report.suite_hash,
                ));
            }
        }
        out
    }

    /// Render deterministic JSON summary.
    pub fn render_json(report: &C3V43Report, config: &C3V43Config) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!(
            "  \"protocol_version\": {},\n",
            report.protocol_version
        ));
        s.push_str(&format!(
            "  \"schedule\": \"{}\",\n",
            json_escape(report.schedule.as_str())
        ));
        s.push_str(&format!(
            "  \"suite_hash\": \"{}\",\n",
            json_escape(&report.suite_hash)
        ));
        s.push_str(&format!("  \"n_seeds\": {},\n", config.n_seeds));
        s.push_str(&format!(
            "  \"replay_cadence\": {},\n",
            config.replay_cadence
        ));
        s.push_str(&format!(
            "  \"replay_buffer_size\": {},\n",
            config.replay_buffer_size
        ));
        s.push_str("  \"arms\": [\n");
        for (idx, arm) in report.arm_summaries.iter().enumerate() {
            let comma = if idx + 1 < report.arm_summaries.len() {
                ","
            } else {
                ""
            };
            s.push_str(&format!(
                "    {{\"arm\": \"{}\", \"config_hash\": \"{}\", \"d_star\": {}, \"max_depth_mean\": {:.6}, \"max_depth_std\": {:.6}, \"max_depth_lcb95\": {:.6}, \"max_depth_gap_closed\": {:.6}, \"verdict\": \"{}\"}}{comma}\n",
                json_escape(arm.arm.as_str()),
                json_escape(&arm.config_hash),
                arm.d_star,
                arm.max_depth_mean,
                arm.max_depth_std,
                arm.max_depth_lcb95,
                arm.max_depth_gap_closed,
                arm.verdict.as_str(),
            ));
        }
        s.push_str("  ],\n");
        if let Some(shift) = &report.continual_shift {
            s.push_str("  \"continual_shift\": {\n");
            s.push_str(&format!(
                "    \"shift_kind\": \"{}\",\n",
                json_escape(shift.shift_kind.as_str())
            ));
            s.push_str(&format!("    \"depth\": {},\n", shift.depth));
            s.push_str(&format!("    \"n_seeds\": {},\n", shift.n_seeds));
            s.push_str(&format!("    \"shift_valid\": {},\n", shift.shift_valid));
            s.push_str(&format!(
                "    \"forgetting_reduction\": {:.6},\n",
                shift.forgetting_reduction
            ));
            s.push_str(&format!(
                "    \"no_replay\": {{\"a_pre\": {:.6}, \"a_post\": {:.6}, \"forgetting\": {:.6}, \"b_acc\": {:.6}}},\n",
                shift.no_replay.a_pre_mean,
                shift.no_replay.a_post_mean,
                shift.no_replay.forgetting_mean,
                shift.no_replay.b_acc_mean,
            ));
            s.push_str(&format!(
                "    \"with_replay\": {{\"a_pre\": {:.6}, \"a_post\": {:.6}, \"forgetting\": {:.6}, \"b_acc\": {:.6}}}\n",
                shift.with_replay.a_pre_mean,
                shift.with_replay.a_post_mean,
                shift.with_replay.forgetting_mean,
                shift.with_replay.b_acc_mean,
            ));
            s.push_str("  }\n");
        } else {
            s.push_str("  \"continual_shift\": null\n");
        }
        s.push_str("}\n");
        s
    }

    /// Render deterministic Markdown summary with computed verdicts.
    pub fn render_markdown(report: &C3V43Report, config: &C3V43Config) -> String {
        let mut md = String::new();
        md.push_str(
            "# Protocol v4.3 — Wake-Sleep Replay & D4 Shared-Parameter Continual Shift\n\n",
        );
        md.push_str(&format!(
            "- Protocol version: `{}`\n- Schedule: **{}** (`n_seeds={}`)\n\
             - Suite hash: `{}`\n- Depths: `{:?}`\n\
             - Replay cadence: `{}` | Buffer size: `{}` | LR grid: `{:?}`\n\
             - Pass criteria: `D* = 6`, `95% LCB >= {:.3}`, `gap closed >= {:.1}%`\n\n",
            report.protocol_version,
            report.schedule.as_str(),
            config.n_seeds,
            report.suite_hash,
            config.depths,
            config.replay_cadence,
            config.replay_buffer_size,
            config.lr_grid,
            config.accuracy_floor,
            config.gap_closed_floor * 100.0,
        ));

        if !report.depth_results.is_empty() {
            md.push_str("## Protocol v4.3A — Arm Verdicts\n\n");
            md.push_str("| Arm | Config Hash | D* | D=6 Mean +/- SD | D=6 95% LCB | Gap Closed | Verdict |\n");
            md.push_str("|---|---|---:|---:|---:|---:|---|\n");
            for arm in &report.arm_summaries {
                md.push_str(&format!(
                    "| `{}` | `{}` | {} | {:.4} +/- {:.4} | {:.4} | {:.1}% | **{}** |\n",
                    arm.arm.as_str(),
                    arm.config_hash,
                    arm.d_star,
                    arm.max_depth_mean,
                    arm.max_depth_std,
                    arm.max_depth_lcb95,
                    arm.max_depth_gap_closed * 100.0,
                    arm.verdict.as_str(),
                ));
            }

            md.push_str("\n## Accuracy by Depth\n\n");
            md.push_str("| Depth | Arm | Mean | SD | 95% LCB | Selected LR |\n");
            md.push_str("|---:|---|---:|---:|---:|---:|\n");
            for res in &report.depth_results {
                md.push_str(&format!(
                    "| {} | `{}` | {:.4} | {:.4} | {:.4} | {:.3} |\n",
                    res.depth,
                    res.arm.as_str(),
                    res.mean_accuracy,
                    res.std_accuracy,
                    res.lcb95_accuracy,
                    res.selected_lr,
                ));
            }
        }

        if let Some(shift) = &report.continual_shift {
            md.push_str(&format!(
                "\n## Shared-Parameter Continual Shift (`{}` at D={})\n\n",
                shift.shift_kind.as_str(),
                shift.depth
            ));
            md.push_str(
                "Block A (`start in {0, 1}`, canonical D4) and Block B (`start in {2, 3}`, remapped D4) \
                 share all layer-0 (`op=0,1`), upper-layer (`l=1..5`), and readout parameters.\n\n",
            );
            md.push_str("| Condition | A_pre | A_post | Forgetting (A_pre - A_post) | B_acc |\n");
            md.push_str("|---|---:|---:|---:|---:|\n");
            md.push_str(&format!(
                "| `no-replay` | {:.4} +/- {:.4} | {:.4} +/- {:.4} | {:.4} +/- {:.4} | {:.4} +/- {:.4} |\n",
                shift.no_replay.a_pre_mean,
                shift.no_replay.a_pre_std,
                shift.no_replay.a_post_mean,
                shift.no_replay.a_post_std,
                shift.no_replay.forgetting_mean,
                shift.no_replay.forgetting_std,
                shift.no_replay.b_acc_mean,
                shift.no_replay.b_acc_std,
            ));
            md.push_str(&format!(
                "| `episodic-replay` | {:.4} +/- {:.4} | {:.4} +/- {:.4} | {:.4} +/- {:.4} | {:.4} +/- {:.4} |\n",
                shift.with_replay.a_pre_mean,
                shift.with_replay.a_pre_std,
                shift.with_replay.a_post_mean,
                shift.with_replay.a_post_std,
                shift.with_replay.forgetting_mean,
                shift.with_replay.forgetting_std,
                shift.with_replay.b_acc_mean,
                shift.with_replay.b_acc_std,
            ));
            md.push_str(&format!(
                "\n- Forgetting reduction (no-replay minus replay): `{:+.4}`\n\
                 - Positive-forgetting control check (`A_pre - A_post > 0.15`): **{}**\n",
                shift.forgetting_reduction,
                if shift.shift_valid {
                    "VALID"
                } else {
                    "INVALID"
                },
            ));
        }

        md
    }
}

#[derive(Clone, Copy, Debug)]
struct ShiftSeedMetrics {
    a_pre: f32,
    a_post: f32,
    forgetting: f32,
    b_acc: f32,
}

/// Run one seed of the shared-parameter continual shift at depth `depth`.
fn run_continual_shift_seed(
    config: &C3V43Config,
    depth: usize,
    block_a_map: &CreditDepthMapping,
    block_b_map: &CreditDepthMapping,
    lr: f32,
    seed: u64,
) -> (ShiftSeedMetrics, ShiftSeedMetrics) {
    let split_a = build_depth_split(block_a_map, depth, seed ^ 0xA000_0001, Some(&[0, 1]));
    let split_b = build_depth_split(block_b_map, depth, seed ^ 0xB000_0002, Some(&[2, 3]));

    // Phase 1: Train wake-sleep learner on Block A.
    let (base_net, buffer_a) = train_arm_on_split(
        config,
        C3V43Arm::DkpWakeSleepReplay,
        depth,
        &split_a.train,
        config.shift_block_steps,
        lr,
        seed ^ 0x1111_0001,
    );
    let a_pre = base_net.evaluate_accuracy(&split_a.test);

    let cadence = config.replay_cadence.max(1);

    // Phase 2a: No-replay control on Block B (local sleep alignment remains active,
    // but no Block A examples are replayed).
    let mut net_no_replay = base_net.clone();
    let mut rng_nr = Rng::new(seed ^ 0x2222_0002);
    for step in 1..=config.shift_block_steps {
        let ex = &split_b.train[rng_nr.gen_index(split_b.train.len())];
        net_no_replay.step_local_wake(ex, lr, config.weight_decay, true);
        if step % cadence == 0 {
            net_no_replay.sleep_align_feedback(
                config.sleep_align_steps,
                config.feedback_lr,
                true,
                &mut rng_nr,
            );
        }
    }
    let nr_a_post = net_no_replay.evaluate_accuracy(&split_a.test);
    let nr_b_acc = net_no_replay.evaluate_accuracy(&split_b.test);
    let nr_forgetting = a_pre - nr_a_post;

    // Phase 2b: Episodic-replay treatment on Block B (interleaves Block A
    // training examples from `buffer_a` with Block B training examples during sleep).
    let mut net_replay = base_net;
    let mut rng_wr = Rng::new(seed ^ 0x3333_0003);
    let mut buffer_b = EpisodicBuffer::new(config.replay_buffer_size);
    for step in 1..=config.shift_block_steps {
        let ex = &split_b.train[rng_wr.gen_index(split_b.train.len())];
        net_replay.step_local_wake(ex, lr, config.weight_decay, true);
        buffer_b.push(ex.clone());
        if step % cadence == 0 {
            net_replay.sleep_align_feedback(
                config.sleep_align_steps,
                config.feedback_lr,
                true,
                &mut rng_wr,
            );
            // Replay a balanced mix of Block A (old) and Block B (new) training episodes.
            let n_replay = config.replay_steps_per_sleep.max(2);
            for r_idx in 0..n_replay {
                let sample = if r_idx % 2 == 0 {
                    buffer_a.sample(&mut rng_wr).cloned()
                } else {
                    buffer_b.sample(&mut rng_wr).cloned()
                };
                if let Some(replayed) = sample {
                    net_replay.step_local_wake(&replayed, lr, config.weight_decay, true);
                }
            }
        }
    }
    let wr_a_post = net_replay.evaluate_accuracy(&split_a.test);
    let wr_b_acc = net_replay.evaluate_accuracy(&split_b.test);
    let wr_forgetting = a_pre - wr_a_post;

    (
        ShiftSeedMetrics {
            a_pre,
            a_post: nr_a_post,
            forgetting: nr_forgetting,
            b_acc: nr_b_acc,
        },
        ShiftSeedMetrics {
            a_pre,
            a_post: wr_a_post,
            forgetting: wr_forgetting,
            b_acc: wr_b_acc,
        },
    )
}

fn summarize_shift_condition(
    replay_enabled: bool,
    rows: Vec<ShiftSeedMetrics>,
) -> ContinualShiftConditionResult {
    let seed_a_pre: Vec<f32> = rows.iter().map(|r| r.a_pre).collect();
    let seed_a_post: Vec<f32> = rows.iter().map(|r| r.a_post).collect();
    let seed_forgetting: Vec<f32> = rows.iter().map(|r| r.forgetting).collect();
    let seed_b_acc: Vec<f32> = rows.iter().map(|r| r.b_acc).collect();

    let (a_pre_mean, a_pre_var) = mean_var(&seed_a_pre);
    let (a_post_mean, a_post_var) = mean_var(&seed_a_post);
    let (forgetting_mean, forgetting_var) = mean_var(&seed_forgetting);
    let (b_acc_mean, b_acc_var) = mean_var(&seed_b_acc);

    ContinualShiftConditionResult {
        replay_enabled,
        a_pre_mean,
        a_pre_std: a_pre_var.sqrt(),
        a_post_mean,
        a_post_std: a_post_var.sqrt(),
        forgetting_mean,
        forgetting_std: forgetting_var.sqrt(),
        b_acc_mean,
        b_acc_std: b_acc_var.sqrt(),
        seed_a_pre,
        seed_a_post,
        seed_forgetting,
        seed_b_acc,
    }
}

/// Check whether two example slices have strictly disjoint `(start, operations)` keys.
pub fn splits_are_disjoint(train: &[CreditDepthExample], test: &[CreditDepthExample]) -> bool {
    let train_keys: BTreeSet<(usize, Vec<usize>)> = train
        .iter()
        .map(|ex| (ex.start, ex.operations.clone()))
        .collect();
    test.iter()
        .all(|ex| !train_keys.contains(&(ex.start, ex.operations.clone())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bptt_gradients_match_central_finite_differences() {
        let mut net = CompositionalNet::new(4, 4, 2, 6, 0x1234_5678);
        let ex = CreditDepthExample {
            start: 2,
            operations: vec![0, 1, 1, 0],
            target: 3,
        };
        let analytic = net.compute_bptt_grads(&ex);
        let eps = 1e-3f32;

        // Check readout weights.
        for idx in 0..net.w_out.len() {
            let orig = net.w_out[idx];
            net.w_out[idx] = orig + eps;
            let lp = net.forward(&ex).loss;
            net.w_out[idx] = orig - eps;
            let lm = net.forward(&ex).loss;
            net.w_out[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let diff = (fd - analytic.grad_w_out[idx]).abs();
            assert!(
                diff < 2e-3,
                "w_out[{idx}] mismatch: analytic={} fd={} diff={diff}",
                analytic.grad_w_out[idx],
                fd
            );
        }

        // Check every layer's active operation weights and biases.
        for l in 0..net.depth {
            let op = ex.operations[l];
            for idx in 0..net.w[l][op].len() {
                let orig = net.w[l][op][idx];
                net.w[l][op][idx] = orig + eps;
                let lp = net.forward(&ex).loss;
                net.w[l][op][idx] = orig - eps;
                let lm = net.forward(&ex).loss;
                net.w[l][op][idx] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let diff = (fd - analytic.grad_w[l][idx]).abs();
                assert!(
                    diff < 2e-3,
                    "w[{l}][{op}][{idx}] mismatch: analytic={} fd={} diff={diff}",
                    analytic.grad_w[l][idx],
                    fd
                );
            }
            for idx in 0..net.b[l][op].len() {
                let orig = net.b[l][op][idx];
                net.b[l][op][idx] = orig + eps;
                let lp = net.forward(&ex).loss;
                net.b[l][op][idx] = orig - eps;
                let lm = net.forward(&ex).loss;
                net.b[l][op][idx] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let diff = (fd - analytic.grad_b[l][idx]).abs();
                assert!(
                    diff < 2e-3,
                    "b[{l}][{op}][{idx}] mismatch: analytic={} fd={} diff={diff}",
                    analytic.grad_b[l][idx],
                    fd
                );
            }
        }
    }

    #[test]
    fn train_and_test_splits_are_strictly_disjoint_for_d_ge_4_and_no_test_in_replay_buffer() {
        let canonical = CreditDepthMapping::canonical(4, 2);
        let cfg = C3V43Config::quick();
        for depth in [4usize, 5, 6] {
            let split = build_depth_split(&canonical, depth, 42, None);
            assert!(
                !split.train.is_empty() && !split.test.is_empty(),
                "splits must be non-empty at D={depth}"
            );
            assert!(
                splits_are_disjoint(&split.train, &split.test),
                "train and test splits must be disjoint at D={depth}"
            );
            let (_net, buffer) = train_arm_on_split(
                &cfg,
                C3V43Arm::DkpWakeSleepReplay,
                depth,
                &split.train,
                200,
                0.05,
                42,
            );
            assert!(
                splits_are_disjoint(buffer.items(), &split.test),
                "episodic replay buffer must never contain test examples at D={depth}"
            );
        }
    }

    #[test]
    fn wake_sleep_has_zero_weight_copy_and_frozen_feedback_during_wake() {
        let mut net = CompositionalNet::new(4, 4, 2, 12, 777);
        let ex = CreditDepthExample {
            start: 1,
            operations: vec![0, 1, 0, 1],
            target: 2,
        };
        let fb_w_before = net.fb_w.clone();
        let fb_out_before = net.fb_out.clone();

        // Feedback must be bit-identically frozen across wake steps.
        for _ in 0..20 {
            net.step_local_wake(&ex, 0.05, 1e-4, true);
        }
        assert_eq!(
            net.fb_w, fb_w_before,
            "feedback weights must not update online during wake steps"
        );
        assert_eq!(
            net.fb_out, fb_out_before,
            "readout feedback must not update online during wake steps"
        );

        // Sleep alignment improves cosine similarity with W^T without copying W.
        let cos_before = net.feedback_alignment_cosine();
        let mut rng = Rng::new(888);
        net.sleep_align_feedback(1, 0.05, true, &mut rng);
        // After 1 noise-driven sleep step, B != W^T (proving no direct weight copy).
        let last_dim = net.dims[net.depth];
        let mut exact_copy = true;
        for c in 0..net.n_states {
            for j in 0..last_dim {
                if (net.fb_out[j * net.n_states + c] - net.w_out[c * last_dim + j]).abs() > 1e-5 {
                    exact_copy = false;
                }
            }
        }
        assert!(
            !exact_copy,
            "sleep alignment must not directly copy forward weights into feedback weights"
        );

        net.sleep_align_feedback(80, 0.08, true, &mut rng);
        let cos_after = net.feedback_alignment_cosine();
        assert!(
            cos_after > cos_before + 0.5 && cos_after > 0.75,
            "local sleep alignment should increase cosine similarity: before={cos_before:.4} after={cos_after:.4}"
        );
    }

    #[test]
    fn shared_parameter_d4_remap_induces_positive_forgetting_without_replay() {
        let mut cfg = C3V43Config::quick();
        cfg.n_seeds = 2;
        cfg.shift_block_steps = 2_500;
        let runner = C3V43Runner::new();
        let report = runner.run_continual_shift(&cfg);
        assert!(
            report.no_replay.a_pre_mean > 0.70,
            "Block A pre-shift accuracy should be high, got {:.4}",
            report.no_replay.a_pre_mean
        );
        assert!(
            report.no_replay.forgetting_mean > 0.15,
            "no-replay control must show positive forgetting > 0.15, got {:.4} (A_pre={:.4}, A_post={:.4})",
            report.no_replay.forgetting_mean,
            report.no_replay.a_pre_mean,
            report.no_replay.a_post_mean
        );
        assert!(
            report.with_replay.forgetting_mean < report.no_replay.forgetting_mean,
            "episodic replay should reduce forgetting: replay={:.4} vs no_replay={:.4}",
            report.with_replay.forgetting_mean,
            report.no_replay.forgetting_mean
        );
    }
}
