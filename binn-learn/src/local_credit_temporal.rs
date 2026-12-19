//! Preregistered `local-credit-temporal-v4` benchmark and online local three-factor
//! DFA learner with learnable per-synapse delays (`arXiv:2601.00668`) and adaptive
//! per-synapse step normalization.
//!
//! Protocol ID: `local-credit-temporal-v4`
//! Preregistration SHA-256: `da88c7fbcb0bde429fff32c1eafe7593015cee207e65e98f1c10e42ff79372eb`
//!
//! ## Arms
//! - `bptt-ref`: Exact analytical reverse-mode gradient ceiling on the shared RSNN
//!   (`w_in`, `w_rec`, `b_hid`, `w_out`, `b_out`) with online leaky readout (`tau_out = 10.0`,
//!   active `t in [20, 40)`).
//! - `binn-broken-eprop`: Reproduces the pre-fix BINN baseline defects (omitted Bellec
//!   presynaptic trace `eps_j`, erroneous post-surrogate `alpha` decay on `e_in`, and
//!   time-invariant rate-error broadcast).
//! - `three-factor-delay-2026`: Online local three-factor DFA (`L_i(t) = (B * delta(t))_i`)
//!   with Bellec filtered presynaptic traces `eps_j`, learnable per-synapse delays
//!   `D_ij in [0, 16]` via a Gaussian temporal surrogate kernel (`sigma = 2.0` ms) over a
//!   local ring buffer of size `D_max + 1 = 17` (Vassallo & Taherinejad 2026), and local
//!   per-synapse adaptive step normalization (matched Adam or local eligibility RMS scaling).
//!   Preserves zero weight transport and O(1) temporal memory in sequence length.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;

/// Preregistered protocol identifier.
pub const LOCAL_CREDIT_TEMPORAL_V4_ID: &str = "local-credit-temporal-v4";
/// Preregistered protocol SHA-256 digest.
pub const LOCAL_CREDIT_TEMPORAL_V4_SHA256: &str =
    "da88c7fbcb0bde429fff32c1eafe7593015cee207e65e98f1c10e42ff79372eb";

/// Total timesteps per example (`dt = 1.0` ms).
pub const SEQ_LEN: usize = 40;
/// Active online readout window start (inclusive).
pub const READOUT_START: usize = 20;
/// Active online readout window end (exclusive).
pub const READOUT_END: usize = 40;
/// Number of input channels in the rate-immune temporal-order task.
pub const N_IN: usize = 16;
/// Number of balanced classes (one per quartet member).
pub const N_CLASSES: usize = 4;
/// Chance accuracy for the balanced 4-class task.
pub const CHANCE_ACCURACY: f32 = 0.25;
/// Default hidden layer width.
pub const DEFAULT_HIDDEN: usize = 32;
/// Membrane time constant (ms).
pub const TAU_MEM: f32 = 10.0;
/// Leaky readout time constant (ms).
pub const TAU_OUT: f32 = 10.0;
/// Firing threshold.
pub const THRESHOLD: f32 = 1.0;
/// Smooth surrogate slope.
pub const SURROGATE_BETA: f32 = 3.0;
/// Maximum learnable synaptic delay (ms).
pub const D_MAX: usize = 16;
/// Local ring buffer length (`D_MAX + 1`).
pub const RING_BUFFER_LEN: usize = D_MAX + 1;
/// Gaussian temporal surrogate kernel width (ms) from Vassallo & Taherinejad (2026).
pub const DELAY_SIGMA: f32 = 2.0;

/// Frozen learning-rate tuning grid (tuned strictly on `VAL_SEEDS`).
pub const LR_GRID: [f32; 4] = [0.002, 0.005, 0.015, 0.05];
/// Isolated validation seeds for LR selection.
pub const VAL_SEEDS: [u64; 3] = [1001, 1002, 1003];
/// Held-out fresh test seeds for final evaluation.
pub const TEST_SEEDS: [u64; 12] = [
    2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012,
];

const ADAM_B1: f32 = 0.9;
const ADAM_B2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const DELAY_LR_MULT: f32 = 8.0;

/// One 4-class rate-immune temporal-order example (`[SEQ_LEN * N_IN]` row-major).
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalSequenceExample {
    pub frames: Vec<f32>,
    pub label: usize,
}

impl TemporalSequenceExample {
    /// Per-channel spike counts across the full sequence.
    pub fn channel_counts(&self) -> [f32; N_IN] {
        let mut counts = [0.0f32; N_IN];
        for t in 0..SEQ_LEN {
            let base = t * N_IN;
            for c in 0..N_IN {
                counts[c] += self.frames[base + c];
            }
        }
        counts
    }
}

/// Generates `n_quartets * 4` balanced rate-immune temporal-order examples.
///
/// Every quartet contains all 4 classes (`0..4`) with **byte-identical** per-channel
/// spike counts across all 4 members. Class identity is encoded strictly by:
/// - Motif order: A (`ch 0..4`) before B (`ch 4..8`) vs B before A
/// - Inter-motif lag: short (`4` ms) vs long (`10` ms)
///
/// All stimulus spikes fall in `t in [0, 20)` before the active readout window `[20, 40)`.
pub fn generate_rate_immune_dataset(n_quartets: usize, seed: u64) -> Vec<TemporalSequenceExample> {
    let mut rng = Rng::new(seed ^ 0x4C43_5456_0000_0004);
    let mut out = Vec::with_capacity(n_quartets * N_CLASSES);
    for _ in 0..n_quartets {
        let t_base = 2 + rng.gen_index(4); // 2..=5
        let mut distractors = [(0usize, 0usize); 4];
        for slot in &mut distractors {
            let t_d = rng.gen_index(READOUT_START);
            let ch_d = 8 + rng.gen_index(N_IN - 8);
            *slot = (t_d, ch_d);
        }

        // Class 0: A then B, short lag (4 ms)
        // Class 1: A then B, long lag (10 ms)
        // Class 2: B then A, short lag (4 ms)
        // Class 3: B then A, long lag (10 ms)
        for label in 0..N_CLASSES {
            let mut frames = vec![0.0f32; SEQ_LEN * N_IN];
            let a_first = label < 2;
            let lag = if label % 2 == 0 { 4usize } else { 10usize };
            let t_first = t_base;
            let t_second = (t_base + lag).min(READOUT_START - 2);
            let (t_a, t_b) = if a_first {
                (t_first, t_second)
            } else {
                (t_second, t_first)
            };

            // 2-tick motif bursts on channels 0..4 (Motif A) and 4..8 (Motif B).
            for dt in 0..2 {
                let ta = t_a + dt;
                let tb = t_b + dt;
                for c in 0..4 {
                    frames[ta * N_IN + c] += 1.0;
                    frames[tb * N_IN + 4 + c] += 1.0;
                }
            }
            // Identical distractor events across all 4 quartet members.
            for &(t_d, ch_d) in &distractors {
                frames[t_d * N_IN + ch_d] += 1.0;
            }
            out.push(TemporalSequenceExample { frames, label });
        }
    }
    out
}

/// Evaluates a linear softmax rate-only classifier trained purely on per-channel
/// spike counts. Because every quartet has byte-identical per-channel counts,
/// any deterministic rate-only classifier must score exact `0.2500`.
pub fn evaluate_rate_only_classifier(
    train: &[TemporalSequenceExample],
    test: &[TemporalSequenceExample],
    seed: u64,
) -> f32 {
    let mut rng = Rng::new(seed ^ 0x5241_5445_0000_0001);
    let mut w = vec![0.0f32; N_CLASSES * N_IN];
    for v in &mut w {
        *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
    }
    let mut b = [0.0f32; N_CLASSES];
    let lr = 0.01f32;

    for _epoch in 0..20 {
        for ex in train {
            let counts = ex.channel_counts();
            let mut logits = b;
            for c in 0..N_CLASSES {
                for j in 0..N_IN {
                    logits[c] += w[c * N_IN + j] * counts[j];
                }
            }
            let probs = softmax_4(&logits);
            for c in 0..N_CLASSES {
                let d = probs[c] - if c == ex.label { 1.0 } else { 0.0 };
                b[c] -= lr * d;
                for j in 0..N_IN {
                    w[c * N_IN + j] -= lr * d * counts[j];
                }
            }
        }
    }

    let mut correct = 0usize;
    for ex in test {
        let counts = ex.channel_counts();
        let mut logits = b;
        for c in 0..N_CLASSES {
            for j in 0..N_IN {
                logits[c] += w[c * N_IN + j] * counts[j];
            }
        }
        if argmax_4(&logits) == ex.label {
            correct += 1;
        }
    }
    correct as f32 / test.len() as f32
}

/// Connectivity regime (dense or 80%-sparse).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Connectivity {
    Dense,
    Sparse80,
}

impl Connectivity {
    pub const fn sparsity(self) -> f32 {
        match self {
            Self::Dense => 0.0,
            Self::Sparse80 => 0.8,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse80 => "sparse-80",
        }
    }
}

/// Local per-synapse adaptive step normalization rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveStepRule {
    /// Matched per-synapse Adam (`beta1 = 0.9, beta2 = 0.999, eps = 1e-8`).
    MatchedAdam,
    /// Purely local per-synapse eligibility RMS scaling.
    LocalRms,
    /// Unnormalized SGD (control showing failure without adaptive scaling).
    Sgd,
}

/// Connectivity masks for `w_in` and `w_rec`, with precomputed active index lists.
#[derive(Clone, Debug)]
pub struct ConnectivityMasks {
    pub mask_in: Vec<f32>,
    pub mask_rec: Vec<f32>,
    pub in_adj: Vec<Vec<usize>>,
    pub rec_adj: Vec<Vec<usize>>,
}

impl ConnectivityMasks {
    /// Builds deterministic dense or sparse masks. Guarantees at least 1 active
    /// afferent per hidden unit so no unit is disconnected at 80% sparsity.
    pub fn build(hidden: usize, sparsity: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x4D41_534B_0000_0004);
        let keep_prob = (1.0 - sparsity).clamp(0.0, 1.0);
        let mut mask_in = vec![0.0f32; hidden * N_IN];
        let mut mask_rec = vec![0.0f32; hidden * hidden];
        let mut in_adj = vec![Vec::new(); hidden];
        let mut rec_adj = vec![Vec::new(); hidden];

        for i in 0..hidden {
            let mut count = 0usize;
            for j in 0..N_IN {
                if sparsity == 0.0 || rng.next_f32() < keep_prob {
                    mask_in[i * N_IN + j] = 1.0;
                    in_adj[i].push(j);
                    count += 1;
                }
            }
            if count == 0 {
                let j = rng.gen_index(N_IN);
                mask_in[i * N_IN + j] = 1.0;
                in_adj[i].push(j);
            }
        }

        for i in 0..hidden {
            for j in 0..hidden {
                if i == j {
                    continue;
                }
                if sparsity == 0.0 || rng.next_f32() < keep_prob {
                    mask_rec[i * hidden + j] = 1.0;
                    rec_adj[i].push(j);
                }
            }
        }

        Self {
            mask_in,
            mask_rec,
            in_adj,
            rec_adj,
        }
    }
}

/// Analytical gradients for `BpttRefNet`.
#[derive(Clone, Debug)]
pub struct BpttGradients {
    pub w_in: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub b_hid: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

impl BpttGradients {
    fn zeros(hidden: usize) -> Self {
        Self {
            w_in: vec![0.0; hidden * N_IN],
            w_rec: vec![0.0; hidden * hidden],
            b_hid: vec![0.0; hidden],
            w_out: vec![0.0; N_CLASSES * hidden],
            b_out: vec![0.0; N_CLASSES],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.w_in, &other.w_in);
        add_slice(&mut self.w_rec, &other.w_rec);
        add_slice(&mut self.b_hid, &other.b_hid);
        add_slice(&mut self.w_out, &other.w_out);
        add_slice(&mut self.b_out, &other.b_out);
    }

    fn scale(&mut self, factor: f32) {
        scale_slice(&mut self.w_in, factor);
        scale_slice(&mut self.w_rec, factor);
        scale_slice(&mut self.b_hid, factor);
        scale_slice(&mut self.w_out, factor);
        scale_slice(&mut self.b_out, factor);
    }
}

/// Exact analytical BPTT reference RSNN (`bptt-ref`).
#[derive(Clone, Debug)]
pub struct BpttRefNet {
    pub hidden: usize,
    pub alpha: f32,
    pub kappa: f32,
    pub threshold: f32,
    pub beta: f32,
    pub w_in: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub b_hid: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    pub masks: ConnectivityMasks,
}

impl BpttRefNet {
    pub fn new(hidden: usize, connectivity: Connectivity, seed: u64) -> Self {
        let masks = ConnectivityMasks::build(hidden, connectivity.sparsity(), seed);
        let mut rng = Rng::new(seed ^ 0x4250_5454_0000_0004);
        let keep_scale = (1.0 - connectivity.sparsity()).max(0.1).sqrt();
        let in_scale = (1.0 / (N_IN as f32).sqrt()) / keep_scale;
        let rec_scale = (0.4 / (hidden as f32).sqrt()) / keep_scale;
        let out_scale = 0.5 / (hidden as f32).sqrt();

        let w_in: Vec<f32> = (0..hidden * N_IN)
            .map(|idx| (rng.next_f32() * 2.0 - 1.0) * in_scale * masks.mask_in[idx])
            .collect();
        let w_rec: Vec<f32> = (0..hidden * hidden)
            .map(|idx| (rng.next_f32() * 2.0 - 1.0) * rec_scale * masks.mask_rec[idx])
            .collect();
        let b_hid = vec![0.0f32; hidden];
        let w_out: Vec<f32> = (0..N_CLASSES * hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        let b_out = vec![0.0f32; N_CLASSES];

        Self {
            hidden,
            alpha: (-1.0 / TAU_MEM).exp(),
            kappa: (-1.0 / TAU_OUT).exp(),
            threshold: THRESHOLD,
            beta: SURROGATE_BETA,
            w_in,
            w_rec,
            b_hid,
            w_out,
            b_out,
            masks,
        }
    }

    /// Evaluates loss and returns mean active-window logits and predicted class.
    pub fn forward_eval(&self, ex: &TemporalSequenceExample) -> (f32, [f32; N_CLASSES], usize) {
        let h = self.hidden;
        let mut v = vec![0.0f32; h];
        let mut z = vec![0.0f32; h];
        let mut z_next = vec![0.0f32; h];
        let mut y = [0.0f32; N_CLASSES];
        let mut mean_logits = [0.0f32; N_CLASSES];
        let active_len = (READOUT_END - READOUT_START) as f32;
        let mut loss = 0.0f32;

        for t in 0..SEQ_LEN {
            let x_base = t * N_IN;
            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for j in 0..N_IN {
                    let xj = ex.frames[x_base + j];
                    if xj != 0.0 {
                        q += self.w_in[in_row + j] * self.masks.mask_in[in_row + j] * xj;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let m = self.masks.mask_rec[rec_row + j];
                        if m != 0.0 {
                            q += self.w_rec[rec_row + j] * m * z[j];
                        }
                    }
                }
                let zi = sigmoid(self.beta * (q - self.threshold));
                v[i] = q - self.threshold * zi;
                z_next[i] = zi;
            }
            z.copy_from_slice(&z_next);

            let mut logits = [0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut cur = 0.0f32;
                let row = c * h;
                for i in 0..h {
                    cur += self.w_out[row + i] * z[i];
                }
                y[c] = self.kappa * y[c] + cur;
                logits[c] = y[c] + self.b_out[c];
            }

            if (READOUT_START..READOUT_END).contains(&t) {
                loss += cross_entropy_4(&logits, ex.label) / active_len;
                for c in 0..N_CLASSES {
                    mean_logits[c] += logits[c] / active_len;
                }
            }
        }
        let pred = argmax_4(&mean_logits);
        (loss, mean_logits, pred)
    }

    /// Double-precision forward loss for finite-difference gradient verification
    /// without f32 catastrophic cancellation.
    #[cfg(test)]
    fn forward_loss_f64(&self, ex: &TemporalSequenceExample) -> f64 {
        let h = self.hidden;
        let alpha = f64::from(self.alpha);
        let kappa = f64::from(self.kappa);
        let threshold = f64::from(self.threshold);
        let beta = f64::from(self.beta);
        let mut v = vec![0.0f64; h];
        let mut z = vec![0.0f64; h];
        let mut z_next = vec![0.0f64; h];
        let mut y = [0.0f64; N_CLASSES];
        let active_len = (READOUT_END - READOUT_START) as f64;
        let mut loss = 0.0f64;

        for t in 0..SEQ_LEN {
            let x_base = t * N_IN;
            for i in 0..h {
                let mut q = alpha * v[i] + f64::from(self.b_hid[i]);
                let in_row = i * N_IN;
                for j in 0..N_IN {
                    let xj = f64::from(ex.frames[x_base + j]);
                    if xj != 0.0 {
                        q += f64::from(self.w_in[in_row + j])
                            * f64::from(self.masks.mask_in[in_row + j])
                            * xj;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let m = f64::from(self.masks.mask_rec[rec_row + j]);
                        if m != 0.0 {
                            q += f64::from(self.w_rec[rec_row + j]) * m * z[j];
                        }
                    }
                }
                let zi = 1.0 / (1.0 + (-beta * (q - threshold)).exp());
                v[i] = q - threshold * zi;
                z_next[i] = zi;
            }
            z.copy_from_slice(&z_next);

            let mut logits = [0.0f64; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut cur = 0.0f64;
                let row = c * h;
                for i in 0..h {
                    cur += f64::from(self.w_out[row + i]) * z[i];
                }
                y[c] = kappa * y[c] + cur;
                logits[c] = y[c] + f64::from(self.b_out[c]);
            }

            if (READOUT_START..READOUT_END).contains(&t) {
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0f64;
                let mut ex_v = [0.0f64; N_CLASSES];
                for c in 0..N_CLASSES {
                    ex_v[c] = (logits[c] - max).exp();
                    sum += ex_v[c];
                }
                let p = (ex_v[ex.label] / sum).max(1e-15);
                loss += -p.ln() / active_len;
            }
        }
        loss
    }

    /// Exact analytical reverse-mode gradients through the full unrolled RSNN.
    pub fn loss_and_gradients(&self, ex: &TemporalSequenceExample) -> (f32, BpttGradients) {
        let h = self.hidden;
        let mut z_hist = vec![0.0f32; SEQ_LEN * h];
        let mut logits_hist = vec![[0.0f32; N_CLASSES]; SEQ_LEN];
        let mut v = vec![0.0f32; h];
        let mut y = [0.0f32; N_CLASSES];
        let active_len = (READOUT_END - READOUT_START) as f32;
        let mut loss = 0.0f32;

        for t in 0..SEQ_LEN {
            let x_base = t * N_IN;
            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for &j in &self.masks.in_adj[i] {
                    let xj = ex.frames[x_base + j];
                    if xj != 0.0 {
                        q += self.w_in[in_row + j] * xj;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    let prev_base = (t - 1) * h;
                    for &j in &self.masks.rec_adj[i] {
                        q += self.w_rec[rec_row + j] * z_hist[prev_base + j];
                    }
                }
                let zi = sigmoid(self.beta * (q - self.threshold));
                v[i] = q - self.threshold * zi;
                z_hist[t * h + i] = zi;
            }
            for c in 0..N_CLASSES {
                let mut cur = 0.0f32;
                let row = c * h;
                for i in 0..h {
                    cur += self.w_out[row + i] * z_hist[t * h + i];
                }
                y[c] = self.kappa * y[c] + cur;
                logits_hist[t][c] = y[c] + self.b_out[c];
            }
            if (READOUT_START..READOUT_END).contains(&t) {
                loss += cross_entropy_4(&logits_hist[t], ex.label) / active_len;
            }
        }

        let mut grads = BpttGradients::zeros(h);
        let mut dy = [0.0f32; N_CLASSES];
        let mut dv = vec![0.0f32; h];
        let mut dz = vec![0.0f32; h];
        let mut dv_prev = vec![0.0f32; h];
        let mut dz_prev = vec![0.0f32; h];

        for t in (0..SEQ_LEN).rev() {
            if (READOUT_START..READOUT_END).contains(&t) {
                let probs = softmax_4(&logits_hist[t]);
                for c in 0..N_CLASSES {
                    let d = (probs[c] - if c == ex.label { 1.0 } else { 0.0 }) / active_len;
                    grads.b_out[c] += d;
                    dy[c] += d;
                }
            }
            let z_t = &z_hist[t * h..(t + 1) * h];
            for c in 0..N_CLASSES {
                let dyc = dy[c];
                let row = c * h;
                for i in 0..h {
                    grads.w_out[row + i] += dyc * z_t[i];
                    dz[i] += self.w_out[row + i] * dyc;
                }
                dy[c] *= self.kappa;
            }

            dv_prev.fill(0.0);
            dz_prev.fill(0.0);
            let x_base = t * N_IN;
            for i in 0..h {
                let zi = z_t[i];
                let surr = self.beta * zi * (1.0 - zi);
                let dz_total = dz[i] - self.threshold * dv[i];
                let dq = dv[i] + dz_total * surr;
                grads.b_hid[i] += dq;
                let in_row = i * N_IN;
                for &j in &self.masks.in_adj[i] {
                    let xj = ex.frames[x_base + j];
                    if xj != 0.0 {
                        grads.w_in[in_row + j] += dq * xj;
                    }
                }
                if t > 0 {
                    dv_prev[i] = self.alpha * dq;
                    let rec_row = i * h;
                    let z_prev = &z_hist[(t - 1) * h..t * h];
                    for &j in &self.masks.rec_adj[i] {
                        grads.w_rec[rec_row + j] += dq * z_prev[j];
                        dz_prev[j] += self.w_rec[rec_row + j] * dq;
                    }
                }
            }
            dv.copy_from_slice(&dv_prev);
            dz.copy_from_slice(&dz_prev);
        }

        (loss, grads)
    }

    /// Trains `bptt-ref` with matched Adam over mini-batches.
    pub fn train(&mut self, train: &[TemporalSequenceExample], epochs: usize, lr: f32, seed: u64) {
        let mut opt_in = LocalAdamState::new(self.w_in.len());
        let mut opt_rec = LocalAdamState::new(self.w_rec.len());
        let mut opt_bh = LocalAdamState::new(self.b_hid.len());
        let mut opt_out = LocalAdamState::new(self.w_out.len());
        let mut opt_bo = LocalAdamState::new(self.b_out.len());
        let mut rng = Rng::new(seed ^ 0x5452_4149_4E00_0001);
        let n = train.len();
        let batch_size = 16usize;
        let mut order: Vec<usize> = (0..n).collect();

        for _epoch in 0..epochs {
            shuffle(&mut order, &mut rng);
            let mut start = 0;
            while start < n {
                let end = (start + batch_size).min(n);
                let mut acc = BpttGradients::zeros(self.hidden);
                for &idx in &order[start..end] {
                    let (_, g) = self.loss_and_gradients(&train[idx]);
                    acc.add_assign(&g);
                }
                acc.scale(1.0 / (end - start) as f32);
                opt_in.step_masked(&mut self.w_in, &acc.w_in, &self.masks.mask_in, lr);
                opt_rec.step_masked(&mut self.w_rec, &acc.w_rec, &self.masks.mask_rec, lr);
                opt_bh.step(&mut self.b_hid, &acc.b_hid, lr);
                opt_out.step(&mut self.w_out, &acc.w_out, lr);
                opt_bo.step(&mut self.b_out, &acc.b_out, lr);
                start = end;
            }
        }
    }

    pub fn accuracy(&self, examples: &[TemporalSequenceExample]) -> f32 {
        let correct = examples
            .iter()
            .filter(|ex| self.forward_eval(ex).2 == ex.label)
            .count();
        correct as f32 / examples.len() as f32
    }

    pub fn predictions_and_states(
        &self,
        examples: &[TemporalSequenceExample],
    ) -> (Vec<usize>, Vec<[f32; N_CLASSES]>) {
        let mut preds = Vec::with_capacity(examples.len());
        let mut states = Vec::with_capacity(examples.len());
        for ex in examples {
            let (_, logits, pred) = self.forward_eval(ex);
            preds.push(pred);
            states.push(logits);
        }
        (preds, states)
    }
}

/// Historical pre-fix BINN e-prop baseline (`binn-broken-eprop`).
///
/// Reproduces the three pre-fix defects:
/// 1. Omitted Bellec presynaptic trace `eps_j`.
/// 2. Erroneous post-surrogate `alpha` decay `e_in = alpha * e_in + surr * x_j`.
/// 3. Time-invariant rate-error broadcast `L_i = (B * delta_rate)_i`.
#[derive(Clone, Debug)]
pub struct BinnBrokenEpropNet {
    pub hidden: usize,
    pub alpha: f32,
    pub threshold: f32,
    pub beta: f32,
    pub w_in: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub b_hid: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    pub feedback: Vec<f32>,
    pub masks: ConnectivityMasks,
}

impl BinnBrokenEpropNet {
    pub fn new(hidden: usize, connectivity: Connectivity, seed: u64) -> Self {
        let base = BpttRefNet::new(hidden, connectivity, seed);
        let feedback = build_fixed_random_feedback(hidden, seed);
        Self {
            hidden,
            alpha: base.alpha,
            threshold: base.threshold,
            beta: base.beta,
            w_in: base.w_in,
            w_rec: base.w_rec,
            b_hid: base.b_hid,
            w_out: base.w_out,
            b_out: base.b_out,
            feedback,
            masks: base.masks,
        }
    }

    fn forward_rate(&self, ex: &TemporalSequenceExample) -> ([f32; N_CLASSES], Vec<f32>) {
        let h = self.hidden;
        let mut v = vec![0.0f32; h];
        let mut z = vec![0.0f32; h];
        let mut z_next = vec![0.0f32; h];
        let mut rates = vec![0.0f32; h];

        for t in 0..SEQ_LEN {
            let x_base = t * N_IN;
            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for j in 0..N_IN {
                    let xj = ex.frames[x_base + j];
                    if xj != 0.0 {
                        q += self.w_in[in_row + j] * self.masks.mask_in[in_row + j] * xj;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let m = self.masks.mask_rec[rec_row + j];
                        if m != 0.0 {
                            q += self.w_rec[rec_row + j] * m * z[j];
                        }
                    }
                }
                let spike = if q >= self.threshold { 1.0f32 } else { 0.0 };
                v[i] = if spike > 0.5 { 0.0 } else { q };
                z_next[i] = spike;
                if (READOUT_START..READOUT_END).contains(&t) {
                    rates[i] += spike / (READOUT_END - READOUT_START) as f32;
                }
            }
            z.copy_from_slice(&z_next);
        }

        let mut logits = [0.0f32; N_CLASSES];
        for c in 0..N_CLASSES {
            let mut s = self.b_out[c];
            let row = c * h;
            for i in 0..h {
                s += self.w_out[row + i] * rates[i];
            }
            logits[c] = s;
        }
        (logits, rates)
    }

    fn broken_gradients(&self, ex: &TemporalSequenceExample) -> BpttGradients {
        let h = self.hidden;
        let mut v = vec![0.0f32; h];
        let mut z = vec![0.0f32; h];
        let mut z_next = vec![0.0f32; h];
        let mut rates = vec![0.0f32; h];
        let mut e_in = vec![0.0f32; h * N_IN];
        let mut e_rec = vec![0.0f32; h * h];
        let mut e_b = vec![0.0f32; h];

        for t in 0..SEQ_LEN {
            let x_base = t * N_IN;
            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for j in 0..N_IN {
                    let xj = ex.frames[x_base + j];
                    if xj != 0.0 {
                        q += self.w_in[in_row + j] * self.masks.mask_in[in_row + j] * xj;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let m = self.masks.mask_rec[rec_row + j];
                        if m != 0.0 {
                            q += self.w_rec[rec_row + j] * m * z[j];
                        }
                    }
                }
                let spike = if q >= self.threshold { 1.0f32 } else { 0.0 };
                let d_surr = 1.0 + self.beta * (q - self.threshold).abs();
                let surr = 1.0 / (d_surr * d_surr);
                v[i] = if spike > 0.5 { 0.0 } else { q };
                z_next[i] = spike;
                if (READOUT_START..READOUT_END).contains(&t) {
                    rates[i] += spike / (READOUT_END - READOUT_START) as f32;
                }

                // Broken pre-fix update: omits eps_j and applies post-surrogate alpha decay.
                e_b[i] = self.alpha * e_b[i] + surr;
                for j in 0..N_IN {
                    let idx = in_row + j;
                    e_in[idx] = self.alpha * e_in[idx] + surr * ex.frames[x_base + j];
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let idx = rec_row + j;
                        if self.masks.mask_rec[idx] != 0.0 {
                            e_rec[idx] = self.alpha * e_rec[idx] + surr * z[j];
                        }
                    }
                }
            }
            z.copy_from_slice(&z_next);
        }

        let mut logits = [0.0f32; N_CLASSES];
        for c in 0..N_CLASSES {
            let mut s = self.b_out[c];
            let row = c * h;
            for i in 0..h {
                s += self.w_out[row + i] * rates[i];
            }
            logits[c] = s;
        }
        let probs = softmax_4(&logits);
        let mut delta = [0.0f32; N_CLASSES];
        for c in 0..N_CLASSES {
            delta[c] = probs[c] - if c == ex.label { 1.0 } else { 0.0 };
        }

        let mut grads = BpttGradients::zeros(h);
        for c in 0..N_CLASSES {
            grads.b_out[c] = delta[c];
            let row = c * h;
            for i in 0..h {
                grads.w_out[row + i] = delta[c] * rates[i];
            }
        }
        for i in 0..h {
            let mut mod_i = 0.0f32;
            for c in 0..N_CLASSES {
                mod_i += self.feedback[i * N_CLASSES + c] * delta[c];
            }
            grads.b_hid[i] = mod_i * e_b[i];
            let in_row = i * N_IN;
            for j in 0..N_IN {
                grads.w_in[in_row + j] = mod_i * e_in[in_row + j] * self.masks.mask_in[in_row + j];
            }
            let rec_row = i * h;
            for j in 0..h {
                grads.w_rec[rec_row + j] =
                    mod_i * e_rec[rec_row + j] * self.masks.mask_rec[rec_row + j];
            }
        }
        grads
    }

    pub fn train(&mut self, train: &[TemporalSequenceExample], epochs: usize, lr: f32, seed: u64) {
        let mut rng = Rng::new(seed ^ 0x4252_4F4B_0000_0001);
        let n = train.len();
        let batch_size = 16usize;
        let mut order: Vec<usize> = (0..n).collect();

        for _epoch in 0..epochs {
            shuffle(&mut order, &mut rng);
            let mut start = 0;
            while start < n {
                let end = (start + batch_size).min(n);
                let mut acc = BpttGradients::zeros(self.hidden);
                for &idx in &order[start..end] {
                    let g = self.broken_gradients(&train[idx]);
                    acc.add_assign(&g);
                }
                acc.scale(1.0 / (end - start) as f32);
                for i in 0..self.w_in.len() {
                    if self.masks.mask_in[i] != 0.0 {
                        self.w_in[i] -= lr * acc.w_in[i];
                    }
                }
                for i in 0..self.w_rec.len() {
                    if self.masks.mask_rec[i] != 0.0 {
                        self.w_rec[i] -= lr * acc.w_rec[i];
                    }
                }
                for i in 0..self.b_hid.len() {
                    self.b_hid[i] -= lr * acc.b_hid[i];
                }
                for i in 0..self.w_out.len() {
                    self.w_out[i] -= lr * acc.w_out[i];
                }
                for i in 0..self.b_out.len() {
                    self.b_out[i] -= lr * acc.b_out[i];
                }
                start = end;
            }
        }
    }

    pub fn accuracy(&self, examples: &[TemporalSequenceExample]) -> f32 {
        let correct = examples
            .iter()
            .filter(|ex| argmax_4(&self.forward_rate(ex).0) == ex.label)
            .count();
        correct as f32 / examples.len() as f32
    }
}

/// Online local three-factor DFA gradients including per-synapse delay gradients.
#[derive(Clone, Debug)]
struct LocalDelayGradients {
    w_in: Vec<f32>,
    d_in: Vec<f32>,
    w_rec: Vec<f32>,
    b_hid: Vec<f32>,
    w_out: Vec<f32>,
    b_out: Vec<f32>,
}

impl LocalDelayGradients {
    fn zeros(hidden: usize) -> Self {
        Self {
            w_in: vec![0.0; hidden * N_IN],
            d_in: vec![0.0; hidden * N_IN],
            w_rec: vec![0.0; hidden * hidden],
            b_hid: vec![0.0; hidden],
            w_out: vec![0.0; N_CLASSES * hidden],
            b_out: vec![0.0; N_CLASSES],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.w_in, &other.w_in);
        add_slice(&mut self.d_in, &other.d_in);
        add_slice(&mut self.w_rec, &other.w_rec);
        add_slice(&mut self.b_hid, &other.b_hid);
        add_slice(&mut self.w_out, &other.w_out);
        add_slice(&mut self.b_out, &other.b_out);
    }

    fn scale(&mut self, factor: f32) {
        scale_slice(&mut self.w_in, factor);
        scale_slice(&mut self.d_in, factor);
        scale_slice(&mut self.w_rec, factor);
        scale_slice(&mut self.b_hid, factor);
        scale_slice(&mut self.w_out, factor);
        scale_slice(&mut self.b_out, factor);
    }
}

/// Online local three-factor DFA RSNN with learnable per-synapse delays
/// (`three-factor-delay-2026`, Vassallo & Taherinejad 2026, `arXiv:2601.00668`).
///
/// Guarantees:
/// - **Zero weight transport**: uses immutable random feedback `feedback` (`B`), never
///   transposes `w_out` or `w_rec`.
/// - **O(1) temporal memory**: processes sequences online using a fixed-size local ring
///   buffer of length `RING_BUFFER_LEN = D_MAX + 1 = 17` and streaming eligibility traces.
#[derive(Clone, Debug)]
pub struct ThreeFactorDelayNet {
    pub hidden: usize,
    pub alpha: f32,
    pub kappa: f32,
    pub threshold: f32,
    pub beta: f32,
    pub w_in: Vec<f32>,
    /// Learnable per-synapse delays `D_ij in [0.0, 16.0]`.
    pub d_in: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub b_hid: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    /// Immutable fixed random DFA feedback matrix `B` (`[hidden * N_CLASSES]`).
    pub feedback: Vec<f32>,
    pub masks: ConnectivityMasks,
}

impl ThreeFactorDelayNet {
    pub fn new(hidden: usize, connectivity: Connectivity, seed: u64) -> Self {
        let base = BpttRefNet::new(hidden, connectivity, seed);
        let feedback = build_fixed_random_feedback(hidden, seed);
        let mut rng = Rng::new(seed ^ 0x4445_4C41_5900_0004);
        // Diverse initial delays spanning [0, D_MAX] so delay surrogate kernels cover
        // both early and late motifs from epoch 0.
        let d_in: Vec<f32> = (0..hidden * N_IN)
            .map(|_| rng.next_f32() * D_MAX as f32)
            .collect();

        Self {
            hidden,
            alpha: base.alpha,
            kappa: base.kappa,
            threshold: base.threshold,
            beta: base.beta,
            w_in: base.w_in,
            d_in,
            w_rec: base.w_rec,
            b_hid: base.b_hid,
            w_out: base.w_out,
            b_out: base.b_out,
            feedback,
            masks: base.masks,
        }
    }

    /// Ring buffer length is strictly `D_MAX + 1 = 17`, independent of sequence length `T`.
    pub const fn ring_buffer_len(&self) -> usize {
        RING_BUFFER_LEN
    }

    /// Forward evaluation using only the fixed-size local ring buffer (O(1) in `T`).
    pub fn forward_eval(&self, ex: &TemporalSequenceExample) -> ([f32; N_CLASSES], usize) {
        let h = self.hidden;
        let mut x_ring = vec![0.0f32; RING_BUFFER_LEN * N_IN];
        let mut v = vec![0.0f32; h];
        let mut z = vec![0.0f32; h];
        let mut z_next = vec![0.0f32; h];
        let mut y = [0.0f32; N_CLASSES];
        let mut mean_logits = [0.0f32; N_CLASSES];
        let active_len = (READOUT_END - READOUT_START) as f32;

        for t in 0..SEQ_LEN {
            let slot = t % RING_BUFFER_LEN;
            let x_base = t * N_IN;
            x_ring[slot * N_IN..(slot + 1) * N_IN]
                .copy_from_slice(&ex.frames[x_base..x_base + N_IN]);

            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for j in 0..N_IN {
                    let m = self.masks.mask_in[in_row + j];
                    if m != 0.0 {
                        let x_del = delayed_input_linear(&x_ring, t, j, self.d_in[in_row + j]);
                        q += self.w_in[in_row + j] * m * x_del;
                    }
                }
                if t > 0 {
                    let rec_row = i * h;
                    for j in 0..h {
                        let m = self.masks.mask_rec[rec_row + j];
                        if m != 0.0 {
                            q += self.w_rec[rec_row + j] * m * z[j];
                        }
                    }
                }
                let zi = sigmoid(self.beta * (q - self.threshold));
                v[i] = q - self.threshold * zi;
                z_next[i] = zi;
            }
            z.copy_from_slice(&z_next);

            let mut logits = [0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut cur = 0.0f32;
                let row = c * h;
                for i in 0..h {
                    cur += self.w_out[row + i] * z[i];
                }
                y[c] = self.kappa * y[c] + cur;
                logits[c] = y[c] + self.b_out[c];
            }

            if (READOUT_START..READOUT_END).contains(&t) {
                for c in 0..N_CLASSES {
                    mean_logits[c] += logits[c] / active_len;
                }
            }
        }
        let pred = argmax_4(&mean_logits);
        (mean_logits, pred)
    }

    /// Single-pass online local three-factor DFA + Gaussian delay eligibility update.
    ///
    /// Uses O(1) temporal memory (no trajectory cache over `T`) and zero weight
    /// transport (never reads `w_out^T` or `w_rec^T` for credit assignment).
    fn online_local_gradients(&self, ex: &TemporalSequenceExample) -> LocalDelayGradients {
        let h = self.hidden;
        let mut grads = LocalDelayGradients::zeros(h);
        let mut x_ring = vec![0.0f32; RING_BUFFER_LEN * N_IN];
        let mut v = vec![0.0f32; h];
        let mut z = vec![0.0f32; h];
        let mut z_next = vec![0.0f32; h];
        let mut z_filt = vec![0.0f32; h];
        let mut y = [0.0f32; N_CLASSES];

        // Bellec filtered presynaptic traces and kappa-filtered eligibilities.
        let mut eps_in = vec![0.0f32; h * N_IN];
        let mut eps_d = vec![0.0f32; h * N_IN];
        let mut eps_rec = vec![0.0f32; h];
        let mut eps_b = 0.0f32;
        let mut e_in = vec![0.0f32; h * N_IN];
        let mut e_d = vec![0.0f32; h * N_IN];
        let mut e_rec = vec![0.0f32; h * h];
        let mut e_b = vec![0.0f32; h];

        let active_len = (READOUT_END - READOUT_START) as f32;
        let inv_sigma2 = 1.0 / (DELAY_SIGMA * DELAY_SIGMA);
        let inv_2sigma2 = 0.5 * inv_sigma2;

        let mut active_lags: [Vec<(usize, f32)>; N_IN] =
            std::array::from_fn(|_| Vec::with_capacity(RING_BUFFER_LEN));

        for t in 0..SEQ_LEN {
            let slot = t % RING_BUFFER_LEN;
            let x_base = t * N_IN;
            x_ring[slot * N_IN..(slot + 1) * N_IN]
                .copy_from_slice(&ex.frames[x_base..x_base + N_IN]);

            if t > 0 {
                for j in 0..h {
                    eps_rec[j] = self.alpha * eps_rec[j] + z[j];
                }
            }
            eps_b = self.alpha * eps_b + 1.0;

            let max_lag = t.min(D_MAX);
            for j in 0..N_IN {
                active_lags[j].clear();
                for k in 0..=max_lag {
                    let r_slot = (t - k) % RING_BUFFER_LEN;
                    let xk = x_ring[r_slot * N_IN + j];
                    if xk != 0.0 {
                        active_lags[j].push((k, xk));
                    }
                }
            }

            for i in 0..h {
                let mut q = self.alpha * v[i] + self.b_hid[i];
                let in_row = i * N_IN;
                for &j in &self.masks.in_adj[i] {
                    let idx = in_row + j;
                    let d = self.d_in[idx];
                    let x_del = delayed_input_linear(&x_ring, t, j, d);
                    q += self.w_in[idx] * x_del;
                    eps_in[idx] = self.alpha * eps_in[idx] + x_del;

                    // Vassallo & Taherinejad (2026) Gaussian temporal surrogate kernel
                    // derivative over the local ring buffer of size D_MAX + 1 = 17.
                    let mut dx_dd = 0.0f32;
                    for &(k, xk) in &active_lags[j] {
                        let diff = k as f32 - d;
                        dx_dd += xk * (diff * inv_sigma2) * (-diff * diff * inv_2sigma2).exp();
                    }
                    eps_d[idx] = self.alpha * eps_d[idx] + dx_dd;
                }
                if t > 0 {
                    let rec_row = i * h;
                    for &j in &self.masks.rec_adj[i] {
                        q += self.w_rec[rec_row + j] * z[j];
                    }
                }
                let zi = sigmoid(self.beta * (q - self.threshold));
                let surr = self.beta * zi * (1.0 - zi);
                v[i] = q - self.threshold * zi;
                z_next[i] = zi;

                e_b[i] = self.kappa * e_b[i] + surr * eps_b;
                for &j in &self.masks.in_adj[i] {
                    let idx = in_row + j;
                    e_in[idx] = self.kappa * e_in[idx] + surr * eps_in[idx];
                    e_d[idx] = self.kappa * e_d[idx] + surr * self.w_in[idx] * eps_d[idx];
                }
                let rec_row = i * h;
                for &j in &self.masks.rec_adj[i] {
                    let idx = rec_row + j;
                    e_rec[idx] = self.kappa * e_rec[idx] + surr * eps_rec[j];
                }
            }
            z.copy_from_slice(&z_next);

            let mut logits = [0.0f32; N_CLASSES];
            for i in 0..h {
                z_filt[i] = self.kappa * z_filt[i] + z[i];
            }
            for c in 0..N_CLASSES {
                let mut cur = 0.0f32;
                let row = c * h;
                for i in 0..h {
                    cur += self.w_out[row + i] * z[i];
                }
                y[c] = self.kappa * y[c] + cur;
                logits[c] = y[c] + self.b_out[c];
            }

            if (READOUT_START..READOUT_END).contains(&t) {
                let probs = softmax_4(&logits);
                let mut delta_t = [0.0f32; N_CLASSES];
                for c in 0..N_CLASSES {
                    delta_t[c] = (probs[c] - if c == ex.label { 1.0 } else { 0.0 }) / active_len;
                    grads.b_out[c] += delta_t[c];
                    let row = c * h;
                    for i in 0..h {
                        grads.w_out[row + i] += delta_t[c] * z_filt[i];
                    }
                }
                // Per-timestep fixed random DFA broadcast L_i(t) = (B * delta(t))_i.
                for i in 0..h {
                    let mut l_it = 0.0f32;
                    for c in 0..N_CLASSES {
                        l_it += self.feedback[i * N_CLASSES + c] * delta_t[c];
                    }
                    grads.b_hid[i] += l_it * e_b[i];
                    let in_row = i * N_IN;
                    for &j in &self.masks.in_adj[i] {
                        let idx = in_row + j;
                        grads.w_in[idx] += l_it * e_in[idx];
                        grads.d_in[idx] += l_it * e_d[idx];
                    }
                    let rec_row = i * h;
                    for &j in &self.masks.rec_adj[i] {
                        let idx = rec_row + j;
                        grads.w_rec[idx] += l_it * e_rec[idx];
                    }
                }
            }
        }
        grads
    }

    /// Trains `three-factor-delay-2026` using the requested local step normalization rule.
    pub fn train(
        &mut self,
        train: &[TemporalSequenceExample],
        epochs: usize,
        lr: f32,
        rule: AdaptiveStepRule,
        seed: u64,
    ) {
        let mut opt_in = LocalStepState::new(self.w_in.len(), rule);
        let mut opt_d = LocalStepState::new(self.d_in.len(), rule);
        let mut opt_rec = LocalStepState::new(self.w_rec.len(), rule);
        let mut opt_bh = LocalStepState::new(self.b_hid.len(), rule);
        let mut opt_out = LocalStepState::new(self.w_out.len(), rule);
        let mut opt_bo = LocalStepState::new(self.b_out.len(), rule);

        let mut rng = Rng::new(seed ^ 0x3346_4445_4C00_0001);
        let n = train.len();
        let batch_size = 16usize;
        let mut order: Vec<usize> = (0..n).collect();

        for _epoch in 0..epochs {
            shuffle(&mut order, &mut rng);
            let mut start = 0;
            while start < n {
                let end = (start + batch_size).min(n);
                let mut acc = LocalDelayGradients::zeros(self.hidden);
                for &idx in &order[start..end] {
                    let g = self.online_local_gradients(&train[idx]);
                    acc.add_assign(&g);
                }
                acc.scale(1.0 / (end - start) as f32);

                opt_in.step_masked(&mut self.w_in, &acc.w_in, &self.masks.mask_in, lr);
                opt_d.step_masked(
                    &mut self.d_in,
                    &acc.d_in,
                    &self.masks.mask_in,
                    lr * DELAY_LR_MULT,
                );
                for d in &mut self.d_in {
                    *d = d.clamp(0.0, D_MAX as f32);
                }
                opt_rec.step_masked(&mut self.w_rec, &acc.w_rec, &self.masks.mask_rec, lr);
                opt_bh.step(&mut self.b_hid, &acc.b_hid, lr);
                opt_out.step(&mut self.w_out, &acc.w_out, lr);
                opt_bo.step(&mut self.b_out, &acc.b_out, lr);
                start = end;
            }
        }
    }

    pub fn accuracy(&self, examples: &[TemporalSequenceExample]) -> f32 {
        let correct = examples
            .iter()
            .filter(|ex| self.forward_eval(ex).1 == ex.label)
            .count();
        correct as f32 / examples.len() as f32
    }

    pub fn predictions_and_states(
        &self,
        examples: &[TemporalSequenceExample],
    ) -> (Vec<usize>, Vec<[f32; N_CLASSES]>) {
        let mut preds = Vec::with_capacity(examples.len());
        let mut states = Vec::with_capacity(examples.len());
        for ex in examples {
            let (logits, pred) = self.forward_eval(ex);
            preds.push(pred);
            states.push(logits);
        }
        (preds, states)
    }
}

/// Summary statistics for one arm across held-out test seeds.
#[derive(Clone, Debug)]
pub struct ArmSummary {
    pub selected_lr: f32,
    pub seed_accuracies: Vec<f32>,
    pub mean_accuracy: f32,
    pub std_error: f32,
    /// One-sided 95% lower confidence bound (`mean - 1.796 * se` for `df = 11`,
    /// or `mean - 1.96 * se` conservatively).
    pub lcb_95: f32,
    pub gap_closed: f32,
}

/// Selects the best LR strictly on `VAL_SEEDS` (`1001..=1003`) for `bptt-ref`.
pub fn tune_bptt_lr(
    connectivity: Connectivity,
    hidden: usize,
    n_train_quartets: usize,
    n_val_quartets: usize,
    epochs: usize,
) -> f32 {
    let mut best_lr = LR_GRID[0];
    let mut best_acc = -1.0f32;
    for &lr in &LR_GRID {
        let mut sum = 0.0f32;
        for &seed in &VAL_SEEDS {
            let train = generate_rate_immune_dataset(n_train_quartets, seed);
            let val = generate_rate_immune_dataset(n_val_quartets, seed ^ 0x5641_4C00);
            let mut net = BpttRefNet::new(hidden, connectivity, seed);
            net.train(&train, epochs, lr, seed);
            sum += net.accuracy(&val);
        }
        let mean = sum / VAL_SEEDS.len() as f32;
        if mean > best_acc {
            best_acc = mean;
            best_lr = lr;
        }
    }
    best_lr
}

/// Selects the best LR strictly on `VAL_SEEDS` (`1001..=1003`) for `three-factor-delay-2026`.
pub fn tune_three_factor_delay_lr(
    connectivity: Connectivity,
    rule: AdaptiveStepRule,
    hidden: usize,
    n_train_quartets: usize,
    n_val_quartets: usize,
    epochs: usize,
) -> f32 {
    let mut best_lr = LR_GRID[0];
    let mut best_acc = -1.0f32;
    for &lr in &LR_GRID {
        let mut sum = 0.0f32;
        for &seed in &VAL_SEEDS {
            let train = generate_rate_immune_dataset(n_train_quartets, seed);
            let val = generate_rate_immune_dataset(n_val_quartets, seed ^ 0x5641_4C00);
            let mut net = ThreeFactorDelayNet::new(hidden, connectivity, seed);
            net.train(&train, epochs, lr, rule, seed);
            sum += net.accuracy(&val);
        }
        let mean = sum / VAL_SEEDS.len() as f32;
        if mean > best_acc {
            best_acc = mean;
            best_lr = lr;
        }
    }
    best_lr
}

/// Computes mean, standard error, 95% LCB (using `Z_95 = 1.96`), and gap closed vs `bptt_mean`.
pub fn summarize_arm(selected_lr: f32, accuracies: Vec<f32>, bptt_mean: f32) -> ArmSummary {
    let n = accuracies.len().max(1) as f32;
    let mean_accuracy = accuracies.iter().sum::<f32>() / n;
    let var = if accuracies.len() > 1 {
        accuracies
            .iter()
            .map(|&a| {
                let d = a - mean_accuracy;
                d * d
            })
            .sum::<f32>()
            / (accuracies.len() - 1) as f32
    } else {
        0.0
    };
    let std_error = (var / n).sqrt();
    let lcb_95 = mean_accuracy - 1.96 * std_error;
    let denom = (bptt_mean - CHANCE_ACCURACY).max(1e-6);
    let gap_closed = (mean_accuracy - CHANCE_ACCURACY) / denom;
    ArmSummary {
        selected_lr,
        seed_accuracies: accuracies,
        mean_accuracy,
        std_error,
        lcb_95,
        gap_closed,
    }
}

#[inline]
fn delayed_input_linear(x_ring: &[f32], t: usize, channel: usize, delay: f32) -> f32 {
    let d = delay.clamp(0.0, D_MAX as f32);
    let d0 = d.floor() as usize;
    let d1 = (d0 + 1).min(D_MAX);
    let frac = d - d0 as f32;
    let v0 = if t >= d0 {
        let s0 = (t - d0) % RING_BUFFER_LEN;
        x_ring[s0 * N_IN + channel]
    } else {
        0.0
    };
    let v1 = if t >= d1 {
        let s1 = (t - d1) % RING_BUFFER_LEN;
        x_ring[s1 * N_IN + channel]
    } else {
        0.0
    };
    (1.0 - frac) * v0 + frac * v1
}

fn build_fixed_random_feedback(hidden: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed ^ 0x4446_4142_0000_0004);
    let scale = 1.0 / (N_CLASSES as f32).sqrt();
    (0..hidden * N_CLASSES)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

struct LocalAdamState {
    step: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl LocalAdamState {
    fn new(len: usize) -> Self {
        Self {
            step: 0,
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32) {
        self.step += 1;
        let b1_corr = 1.0 - ADAM_B1.powi(self.step as i32);
        let b2_corr = 1.0 - ADAM_B2.powi(self.step as i32);
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = ADAM_B1 * self.m[i] + (1.0 - ADAM_B1) * g;
            self.v[i] = ADAM_B2 * self.v[i] + (1.0 - ADAM_B2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            params[i] -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
        }
    }

    fn step_masked(&mut self, params: &mut [f32], grads: &[f32], mask: &[f32], lr: f32) {
        self.step += 1;
        let b1_corr = 1.0 - ADAM_B1.powi(self.step as i32);
        let b2_corr = 1.0 - ADAM_B2.powi(self.step as i32);
        for i in 0..params.len() {
            if mask[i] == 0.0 {
                params[i] = 0.0;
                continue;
            }
            let g = grads[i];
            self.m[i] = ADAM_B1 * self.m[i] + (1.0 - ADAM_B1) * g;
            self.v[i] = ADAM_B2 * self.v[i] + (1.0 - ADAM_B2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            params[i] -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
        }
    }
}

struct LocalStepState {
    rule: AdaptiveStepRule,
    adam: LocalAdamState,
}

impl LocalStepState {
    fn new(len: usize, rule: AdaptiveStepRule) -> Self {
        Self {
            rule,
            adam: LocalAdamState::new(len),
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32) {
        match self.rule {
            AdaptiveStepRule::MatchedAdam => self.adam.step(params, grads, lr),
            AdaptiveStepRule::LocalRms => {
                self.adam.step += 1;
                let b2_corr = 1.0 - ADAM_B2.powi(self.adam.step as i32);
                for i in 0..params.len() {
                    let g = grads[i];
                    self.adam.v[i] = ADAM_B2 * self.adam.v[i] + (1.0 - ADAM_B2) * g * g;
                    let v_hat = self.adam.v[i] / b2_corr;
                    params[i] -= lr * g / (v_hat.sqrt() + ADAM_EPS);
                }
            }
            AdaptiveStepRule::Sgd => {
                for i in 0..params.len() {
                    params[i] -= lr * grads[i];
                }
            }
        }
    }

    fn step_masked(&mut self, params: &mut [f32], grads: &[f32], mask: &[f32], lr: f32) {
        match self.rule {
            AdaptiveStepRule::MatchedAdam => self.adam.step_masked(params, grads, mask, lr),
            AdaptiveStepRule::LocalRms => {
                self.adam.step += 1;
                let b2_corr = 1.0 - ADAM_B2.powi(self.adam.step as i32);
                for i in 0..params.len() {
                    if mask[i] == 0.0 {
                        params[i] = 0.0;
                        continue;
                    }
                    let g = grads[i];
                    self.adam.v[i] = ADAM_B2 * self.adam.v[i] + (1.0 - ADAM_B2) * g * g;
                    let v_hat = self.adam.v[i] / b2_corr;
                    params[i] -= lr * g / (v_hat.sqrt() + ADAM_EPS);
                }
            }
            AdaptiveStepRule::Sgd => {
                for i in 0..params.len() {
                    if mask[i] == 0.0 {
                        params[i] = 0.0;
                        continue;
                    }
                    params[i] -= lr * grads[i];
                }
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softmax_4(logits: &[f32; N_CLASSES]) -> [f32; N_CLASSES] {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ex = [0.0f32; N_CLASSES];
    let mut sum = 0.0f32;
    for c in 0..N_CLASSES {
        ex[c] = (logits[c] - max).exp();
        sum += ex[c];
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in &mut ex {
        *v *= inv;
    }
    ex
}

#[inline]
fn cross_entropy_4(logits: &[f32; N_CLASSES], label: usize) -> f32 {
    let probs = softmax_4(logits);
    -probs[label].max(1e-12).ln()
}

#[inline]
fn argmax_4(logits: &[f32; N_CLASSES]) -> usize {
    let mut best_c = 0usize;
    let mut best_v = logits[0];
    for c in 1..N_CLASSES {
        if logits[c] > best_v {
            best_v = logits[c];
            best_c = c;
        }
    }
    best_c
}

fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn scale_slice(dst: &mut [f32], factor: f32) {
    for d in dst {
        *d *= factor;
    }
}

fn shuffle(indices: &mut [usize], rng: &mut Rng) {
    for i in (1..indices.len()).rev() {
        let j = rng.gen_index(i + 1);
        indices.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mandatory unit test 1:
    /// Confirms byte-identical per-channel spike counts across every quartet and
    /// exact `0.2500` accuracy for a rate-only classifier.
    #[test]
    fn test_rate_only_classifier_at_chance() {
        let train = generate_rate_immune_dataset(64, 2001);
        let test = generate_rate_immune_dataset(64, 2002);

        for dataset in [&train, &test] {
            for quartet in dataset.as_chunks::<N_CLASSES>().0 {
                let ref_counts = quartet[0].channel_counts();
                let ref_bits: [u32; N_IN] = ref_counts.map(f32::to_bits);
                for (member_idx, ex) in quartet.iter().enumerate() {
                    assert_eq!(ex.label, member_idx);
                    let bits: [u32; N_IN] = ex.channel_counts().map(f32::to_bits);
                    assert_eq!(
                        bits, ref_bits,
                        "quartet member {member_idx} per-channel counts are not byte-identical"
                    );
                }
            }
        }

        let acc = evaluate_rate_only_classifier(&train, &test, 2001);
        assert!(
            (acc - 0.25).abs() < 1e-6,
            "rate-only classifier must score exact 0.2500, got {acc:.6}"
        );
    }

    /// Mandatory unit test 2:
    /// Confirms analytical `bptt-ref` gradients match central finite differences
    /// within `< 1%` relative error across `w_in`, `w_rec`, `b_hid`, `w_out`, and `b_out`.
    #[test]
    fn test_bptt_finite_difference_gradient() {
        let dataset = generate_rate_immune_dataset(2, 1001);
        let ex = &dataset[1];
        let net = BpttRefNet::new(8, Connectivity::Dense, 1001);
        let (_, analytic) = net.loss_and_gradients(ex);
        let eps = 1e-3f32;

        // Check w_in
        for idx in [0usize, 1, 5, 17, net.w_in.len() / 2, net.w_in.len() - 1] {
            let mut plus = net.clone();
            plus.w_in[idx] += eps;
            let mut minus = net.clone();
            minus.w_in[idx] -= eps;
            let num = ((plus.forward_loss_f64(ex) - minus.forward_loss_f64(ex))
                / (2.0 * f64::from(eps))) as f32;
            assert_rel_close("w_in", idx, num, analytic.w_in[idx]);
        }

        // Check w_rec (off-diagonal active entries)
        let mut checked_rec = 0usize;
        for i in 0..net.hidden {
            for j in 0..net.hidden {
                if i == j {
                    continue;
                }
                let idx = i * net.hidden + j;
                let mut plus = net.clone();
                plus.w_rec[idx] += eps;
                let mut minus = net.clone();
                minus.w_rec[idx] -= eps;
                let num = ((plus.forward_loss_f64(ex) - minus.forward_loss_f64(ex))
                    / (2.0 * f64::from(eps))) as f32;
                assert_rel_close("w_rec", idx, num, analytic.w_rec[idx]);
                checked_rec += 1;
                if checked_rec >= 12 {
                    break;
                }
            }
            if checked_rec >= 12 {
                break;
            }
        }
        assert!(checked_rec >= 8);

        // Check b_hid
        for idx in 0..net.b_hid.len() {
            let mut plus = net.clone();
            plus.b_hid[idx] += eps;
            let mut minus = net.clone();
            minus.b_hid[idx] -= eps;
            let num = ((plus.forward_loss_f64(ex) - minus.forward_loss_f64(ex))
                / (2.0 * f64::from(eps))) as f32;
            assert_rel_close("b_hid", idx, num, analytic.b_hid[idx]);
        }

        // Check w_out
        for idx in [0usize, 3, 7, net.w_out.len() / 2, net.w_out.len() - 1] {
            let mut plus = net.clone();
            plus.w_out[idx] += eps;
            let mut minus = net.clone();
            minus.w_out[idx] -= eps;
            let num = ((plus.forward_loss_f64(ex) - minus.forward_loss_f64(ex))
                / (2.0 * f64::from(eps))) as f32;
            assert_rel_close("w_out", idx, num, analytic.w_out[idx]);
        }

        // Check b_out
        for idx in 0..net.b_out.len() {
            let mut plus = net.clone();
            plus.b_out[idx] += eps;
            let mut minus = net.clone();
            minus.b_out[idx] -= eps;
            let num = ((plus.forward_loss_f64(ex) - minus.forward_loss_f64(ex))
                / (2.0 * f64::from(eps))) as f32;
            assert_rel_close("b_out", idx, num, analytic.b_out[idx]);
        }
    }

    fn assert_rel_close(name: &str, idx: usize, numerical: f32, analytical: f32) {
        let abs_err = (numerical - analytical).abs();
        let denom = numerical.abs().max(analytical.abs()).max(1e-4);
        let rel_err = abs_err / denom;
        assert!(
            rel_err < 0.01,
            "{name}[{idx}] finite-difference mismatch: numerical={numerical:.6}, analytical={analytical:.6}, rel_err={rel_err:.6}"
        );
    }

    /// Mandatory unit test 3:
    /// Confirms `binn-broken-eprop` scores `<= 0.45` while `bptt-ref` scores `>= 0.90`.
    #[test]
    fn test_binn_broken_eprop_fails_rate_immune_task() {
        let train = generate_rate_immune_dataset(64, 1001);
        let test = generate_rate_immune_dataset(48, 1001 ^ 0x7E57);

        let mut broken = BinnBrokenEpropNet::new(DEFAULT_HIDDEN, Connectivity::Dense, 1001);
        broken.train(&train, 35, 0.015, 1001);
        let broken_acc = broken.accuracy(&test);

        let mut bptt = BpttRefNet::new(DEFAULT_HIDDEN, Connectivity::Dense, 1001);
        bptt.train(&train, 35, 0.015, 1001);
        let bptt_acc = bptt.accuracy(&test);

        assert!(
            broken_acc <= 0.45,
            "binn-broken-eprop should fail rate-immune task (<= 0.45), got {broken_acc:.4}"
        );
        assert!(
            bptt_acc >= 0.90,
            "bptt-ref should solve rate-immune task (>= 0.90), got {bptt_acc:.4}"
        );
    }

    #[test]
    fn three_factor_delay_preserves_zero_weight_transport_o1_memory_and_delays_move() {
        let train = generate_rate_immune_dataset(48, 2001);
        let mut net = ThreeFactorDelayNet::new(32, Connectivity::Sparse80, 2001);
        assert_eq!(net.ring_buffer_len(), D_MAX + 1);
        let fb_before = net.feedback.clone();
        let delays_before = net.d_in.clone();

        net.train(&train, 5, 0.015, AdaptiveStepRule::MatchedAdam, 2001);

        // Feedback matrix B is strictly immutable (zero weight transport).
        assert_eq!(net.feedback, fb_before);
        // Active delays stay within [0, D_MAX] and actually update.
        assert!(net.d_in.iter().all(|&d| (0.0..=D_MAX as f32).contains(&d)));
        let max_delay_shift = net
            .d_in
            .iter()
            .zip(&delays_before)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delay_shift > 1e-3,
            "learnable delays did not move: max_shift={max_delay_shift}"
        );
        // Sparse mask zeros remain strictly zero.
        for (idx, &m) in net.masks.mask_in.iter().enumerate() {
            if m == 0.0 {
                assert_eq!(net.w_in[idx], 0.0);
            }
        }
        for (idx, &m) in net.masks.mask_rec.iter().enumerate() {
            if m == 0.0 {
                assert_eq!(net.w_rec[idx], 0.0);
            }
        }
    }
}
