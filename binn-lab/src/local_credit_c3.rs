//! Protocol v4 (`local-credit-c3-v4`), Protocol v4.1 (`local-credit-c3-v4.1`),
//! and Protocol v4.2 (`local-credit-c3-v4.2`) matched-forward C3 non-abelian D4
//! local credit benchmark harness.
//!
//! All arms share an identical forward architecture:
//! - Hidden width `H = 32`, residual skip `beta = 0.5`, `N_STATES = 4`, `N_OPS = 2`.
//! - Per-layer operation-indexed transition weights `W_l^{(op)} in R^{32x32}`,
//!   biases `b_l^{(op)} in R^{32}` for `op in {0, 1}` -> `2112` params per layer.
//! - Readout head `W_out in R^{4x32}`, `b_out in R^{4}` -> `132` params.
//! - Total trainable forward parameters: `P(D) = 2112 * D + 132`.
//! - Task oracle: `binn_data::credit_depth::{true_transition, compose_target}`.

use std::collections::BTreeSet;

use binn_core::Rng;
use binn_data::credit_depth::{compose_target, true_transition, CreditDepthExample};

use crate::guards::{ReadoutAudit, StimulusProbe};

pub const N_STATES: usize = 4;
pub const N_OPS: usize = 2;
pub const HIDDEN_WIDTH: usize = 32;
pub const RESIDUAL_BETA: f32 = 0.5;
pub const HARD_WTA_K: usize = 8;
pub const CHANCE_ACC: f32 = 0.25;
pub const D_STAR_FLOOR: f32 = 0.650;
pub const GAP_CLOSED_KILL_GATE: f32 = 80.0;
/// Conservative 95% two-sided t critical value for n = 12 (df = 11).
pub const T_CRIT_N12: f32 = 2.200_985;

pub const LR_GRID: [f32; 4] = [0.005, 0.015, 0.05, 0.15];
pub const VAL_SEEDS: [u64; 3] = [9001, 9002, 9003];
pub const TEST_SEEDS: [u64; 12] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112];

/// Reference SHA-256 from the original Protocol v4 preregistration.
pub const V4_REFERENCE_SHA256: &str =
    "5727f8354b5ee3b1a47ee76ce6efc5078d26deb9f710780e960c073c7dd4c1e5";

/// Exact forward trainable parameter count `P(D) = 2112 * D + 132`.
pub const fn forward_param_count(depth: usize) -> usize {
    let per_layer = N_OPS * (HIDDEN_WIDTH * HIDDEN_WIDTH + HIDDEN_WIDTH);
    let readout = N_STATES * HIDDEN_WIDTH + N_STATES;
    per_layer * depth + readout
}

/// Forward dynamics mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dynamics {
    Smooth,
    HardWtaSte,
    HardWtaK8Ste,
    HardWtaK4Ste,
    HardWtaK2Ste,
    HardWtaK1Ste,
    BinarySpikeSte,
}

impl Dynamics {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::HardWtaSte => "hard-wta-ste",
            Self::HardWtaK8Ste => "hard-wta-k8-ste",
            Self::HardWtaK4Ste => "hard-wta-k4-ste",
            Self::HardWtaK2Ste => "hard-wta-k2-ste",
            Self::HardWtaK1Ste => "hard-wta-k1-ste",
            Self::BinarySpikeSte => "binary-spike-ste",
        }
    }

    pub const fn max_depth(self) -> usize {
        match self {
            Self::Smooth => 8,
            Self::HardWtaSte
            | Self::HardWtaK8Ste
            | Self::HardWtaK4Ste
            | Self::HardWtaK2Ste
            | Self::HardWtaK1Ste
            | Self::BinarySpikeSte => 6,
        }
    }

    pub const fn hard_wta_k(self) -> Option<usize> {
        match self {
            Self::HardWtaSte | Self::HardWtaK8Ste => Some(HARD_WTA_K),
            Self::HardWtaK4Ste => Some(4),
            Self::HardWtaK2Ste => Some(2),
            Self::HardWtaK1Ste => Some(1),
            Self::Smooth | Self::BinarySpikeSte => None,
        }
    }
}

pub const V4_2_DYNAMICS: [Dynamics; 6] = [
    Dynamics::Smooth,
    Dynamics::HardWtaK8Ste,
    Dynamics::HardWtaK4Ste,
    Dynamics::HardWtaK2Ste,
    Dynamics::HardWtaK1Ste,
    Dynamics::BinarySpikeSte,
];

/// Credit-assignment arm identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditArm {
    BpttTerminal,
    Ftp2026,
    Dfp2026,
    DkpPc2026,
    DfaFixed,
    MonoForward2026,
    RpeThreeFactor,
    DfaOpcond,
    DkpPcOpcond,
    DendriticOpcond,
    DkpPcOpcondStrictLocal,
}

impl CreditArm {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BpttTerminal => "bptt-terminal",
            Self::Ftp2026 => "ftp-2026",
            Self::Dfp2026 => "dfp-2026",
            Self::DkpPc2026 => "dkp-pc-2026",
            Self::DfaFixed => "dfa-fixed",
            Self::MonoForward2026 => "mono-forward-2026",
            Self::RpeThreeFactor => "rpe-three-factor",
            Self::DfaOpcond => "dfa-opcond",
            Self::DkpPcOpcond => "dkp-pc-opcond",
            Self::DendriticOpcond => "dendritic-opcond",
            Self::DkpPcOpcondStrictLocal => "dkp-pc-opcond-strict-local",
        }
    }

    pub const fn is_reference(self) -> bool {
        matches!(self, Self::BpttTerminal)
    }

    /// Extra non-forward feedback/auxiliary parameters (reported separately from `P(D)`).
    pub const fn extra_feedback_params(self, depth: usize) -> usize {
        match self {
            Self::BpttTerminal | Self::RpeThreeFactor => 0,
            Self::DfaFixed | Self::Dfp2026 | Self::MonoForward2026 => {
                depth * N_STATES * HIDDEN_WIDTH
            }
            Self::Ftp2026 | Self::DkpPc2026 => {
                depth * HIDDEN_WIDTH * HIDDEN_WIDTH + N_STATES * HIDDEN_WIDTH
            }
            Self::DfaOpcond => depth * N_OPS * N_STATES * HIDDEN_WIDTH,
            Self::DkpPcOpcond | Self::DendriticOpcond | Self::DkpPcOpcondStrictLocal => {
                depth * N_OPS * HIDDEN_WIDTH * HIDDEN_WIDTH + N_STATES * HIDDEN_WIDTH
            }
        }
    }
}

pub const V4_ARMS: [CreditArm; 7] = [
    CreditArm::BpttTerminal,
    CreditArm::Ftp2026,
    CreditArm::Dfp2026,
    CreditArm::DkpPc2026,
    CreditArm::DfaFixed,
    CreditArm::MonoForward2026,
    CreditArm::RpeThreeFactor,
];

pub const V4_1_ARMS: [CreditArm; 5] = [
    CreditArm::BpttTerminal,
    CreditArm::Dfp2026,
    CreditArm::DfaOpcond,
    CreditArm::DkpPcOpcond,
    CreditArm::DendriticOpcond,
];

pub const V4_2_ARMS: [CreditArm; 3] = [
    CreditArm::BpttTerminal,
    CreditArm::Dfp2026,
    CreditArm::DkpPcOpcondStrictLocal,
];

/// Training hyperparameters fixed by protocol.
#[derive(Clone, Copy, Debug)]
pub struct TrainBudget {
    pub steps: usize,
    pub batch_size: usize,
    pub momentum: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
}

impl TrainBudget {
    pub const fn protocol_default() -> Self {
        Self {
            steps: 3_000,
            batch_size: 16,
            momentum: 0.85,
            weight_decay: 1e-3,
            grad_clip: 5.0,
        }
    }
}

/// Deterministic zero-overlap dataset split for a given depth and seed.
#[derive(Clone, Debug)]
pub struct DisjointSplit {
    pub depth: usize,
    pub train: Vec<CreditDepthExample>,
    pub held_out: Vec<CreditDepthExample>,
    pub full_space: Vec<CreditDepthExample>,
}

/// Enumerate all `4 * 2^depth` unique `(start, operations)` trajectories.
pub fn enumerate_all_trajectories(depth: usize) -> Vec<CreditDepthExample> {
    let n_ops_seqs = 1usize << depth;
    let mut all = Vec::with_capacity(N_STATES * n_ops_seqs);
    for start in 0..N_STATES {
        for mask in 0..n_ops_seqs {
            let mut operations = Vec::with_capacity(depth);
            for l in 0..depth {
                operations.push((mask >> l) & 1);
            }
            let target = compose_target(start, &operations, N_STATES);
            all.push(CreditDepthExample {
                start,
                operations,
                target,
            });
        }
    }
    all
}

/// Canonical trajectory key `(start, ops_bitmask)` for disjointness checks.
pub fn trajectory_key(ex: &CreditDepthExample) -> (usize, usize) {
    let mut mask = 0usize;
    for (l, &op) in ex.operations.iter().enumerate() {
        mask |= (op & 1) << l;
    }
    (ex.start, mask)
}

/// Build deterministic 75%/25% disjoint split for `D >= 4` (full-space for `D < 4`).
pub fn build_disjoint_split(depth: usize, seed: u64) -> DisjointSplit {
    let full_space = enumerate_all_trajectories(depth);
    let mut perm = full_space.clone();
    let split_seed = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((depth as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut rng = Rng::new(split_seed);
    // Fisher-Yates shuffle
    for i in (1..perm.len()).rev() {
        let j = rng.gen_index(i + 1);
        perm.swap(i, j);
    }

    if depth < 4 {
        DisjointSplit {
            depth,
            train: perm.clone(),
            held_out: perm,
            full_space,
        }
    } else {
        let n_train = (perm.len() * 3) / 4;
        let held_out = perm.split_off(n_train);
        DisjointSplit {
            depth,
            train: perm,
            held_out,
            full_space,
        }
    }
}

/// Fixed unit-norm block one-hot encoding of initial state `s in 0..4`.
#[inline]
pub fn encode_state(state: usize) -> [f32; HIDDEN_WIDTH] {
    let mut h = [0.0f32; HIDDEN_WIDTH];
    let block = HIDDEN_WIDTH / N_STATES;
    let val = 1.0 / (block as f32).sqrt();
    let start = (state % N_STATES) * block;
    for slot in &mut h[start..start + block] {
        *slot = val;
    }
    h
}

#[inline]
fn next_gaussian(rng: &mut Rng) -> f32 {
    let u1 = rng.next_f32().max(1e-7);
    let u2 = rng.next_f32();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Matched-forward residual model (`P(D) = 2112*D + 132`).
#[derive(Clone, Debug)]
pub struct ForwardNet {
    pub depth: usize,
    /// `w[layer][op]` has length `H * H` (row-major: `row * H + col`).
    pub w: Vec<[[f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]>,
    /// `b[layer][op]` has length `H`.
    pub b: Vec<[[f32; HIDDEN_WIDTH]; N_OPS]>,
    /// Readout weights `N_STATES * H`.
    pub w_out: [f32; N_STATES * HIDDEN_WIDTH],
    /// Readout biases `N_STATES`.
    pub b_out: [f32; N_STATES],
}

/// Forward pass activation cache.
#[derive(Clone, Debug)]
pub struct ForwardTrace {
    pub h: Vec<[f32; HIDDEN_WIDTH]>,
    pub z: Vec<[f32; HIDDEN_WIDTH]>,
    pub u: Vec<[f32; HIDDEN_WIDTH]>,
    pub du: Vec<[f32; HIDDEN_WIDTH]>,
    pub logits: [f32; N_STATES],
    pub probs: [f32; N_STATES],
}

impl ForwardNet {
    pub fn new(depth: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let scale = 1.0 / (HIDDEN_WIDTH as f32).sqrt();
        let mut w = Vec::with_capacity(depth);
        let mut b = Vec::with_capacity(depth);
        for _ in 0..depth {
            let mut layer_w = [[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS];
            for op_w in &mut layer_w {
                for slot in op_w.iter_mut() {
                    *slot = next_gaussian(&mut rng) * scale;
                }
            }
            w.push(layer_w);
            b.push([[0.0f32; HIDDEN_WIDTH]; N_OPS]);
        }
        let mut w_out = [0.0f32; N_STATES * HIDDEN_WIDTH];
        for slot in &mut w_out {
            *slot = next_gaussian(&mut rng) * scale;
        }
        Self {
            depth,
            w,
            b,
            w_out,
            b_out: [0.0f32; N_STATES],
        }
    }

    pub fn param_count(&self) -> usize {
        let layer_params: usize = self
            .w
            .iter()
            .zip(self.b.iter())
            .map(|(lw, lb)| {
                lw.iter().map(|m| m.len()).sum::<usize>()
                    + lb.iter().map(|v| v.len()).sum::<usize>()
            })
            .sum();
        layer_params + self.w_out.len() + self.b_out.len()
    }

    pub fn forward(&self, ex: &CreditDepthExample, dynamics: Dynamics) -> ForwardTrace {
        let mut h = Vec::with_capacity(self.depth + 1);
        let mut z = Vec::with_capacity(self.depth);
        let mut u = Vec::with_capacity(self.depth);
        let mut du = Vec::with_capacity(self.depth);

        h.push(encode_state(ex.start));
        for l in 0..self.depth {
            let op = ex.operations[l] % N_OPS;
            let h_in = &h[l];
            let wl = &self.w[l][op];
            let bl = &self.b[l][op];
            let mut zl = [0.0f32; HIDDEN_WIDTH];
            for i in 0..HIDDEN_WIDTH {
                let row = i * HIDDEN_WIDTH;
                let mut acc = bl[i];
                for j in 0..HIDDEN_WIDTH {
                    acc += wl[row + j] * h_in[j];
                }
                zl[i] = acc;
            }
            let (ul, dul) = apply_activation(&zl, dynamics);
            let mut h_next = [0.0f32; HIDDEN_WIDTH];
            for i in 0..HIDDEN_WIDTH {
                h_next[i] = (1.0 - RESIDUAL_BETA) * h_in[i] + RESIDUAL_BETA * ul[i];
            }
            z.push(zl);
            u.push(ul);
            du.push(dul);
            h.push(h_next);
        }

        let h_last = &h[self.depth];
        let mut logits = self.b_out;
        for (c, logit) in logits.iter_mut().enumerate() {
            let row = c * HIDDEN_WIDTH;
            let mut acc = *logit;
            for j in 0..HIDDEN_WIDTH {
                acc += self.w_out[row + j] * h_last[j];
            }
            *logit = acc;
        }
        let probs = softmax4(&logits);
        ForwardTrace {
            h,
            z,
            u,
            du,
            logits,
            probs,
        }
    }

    pub fn predict(&self, ex: &CreditDepthExample, dynamics: Dynamics) -> (usize, [f32; N_STATES]) {
        let tr = self.forward(ex, dynamics);
        (argmax4(&tr.logits), tr.logits)
    }

    pub fn cross_entropy_loss(&self, ex: &CreditDepthExample, dynamics: Dynamics) -> f32 {
        let tr = self.forward(ex, dynamics);
        -tr.probs[ex.target].max(1e-12).ln()
    }
}

#[inline]
pub fn apply_activation(
    z: &[f32; HIDDEN_WIDTH],
    dynamics: Dynamics,
) -> ([f32; HIDDEN_WIDTH], [f32; HIDDEN_WIDTH]) {
    let mut u = [0.0f32; HIDDEN_WIDTH];
    let mut du = [0.0f32; HIDDEN_WIDTH];
    match dynamics {
        Dynamics::Smooth => {
            for i in 0..HIDDEN_WIDTH {
                let t = z[i].tanh();
                u[i] = t;
                du[i] = 1.0 - t * t;
            }
        }
        Dynamics::HardWtaSte
        | Dynamics::HardWtaK8Ste
        | Dynamics::HardWtaK4Ste
        | Dynamics::HardWtaK2Ste
        | Dynamics::HardWtaK1Ste => {
            let k = dynamics.hard_wta_k().unwrap_or(HARD_WTA_K);
            // Hard top-K winner-take-all on |z| with signed tanh output on winners,
            // paired with smooth tanh straight-through surrogate derivative.
            let mut idx: [usize; HIDDEN_WIDTH] = std::array::from_fn(|i| i);
            idx.sort_by(|&a, &b| z[b].abs().total_cmp(&z[a].abs()).then_with(|| a.cmp(&b)));
            let mut mask = [false; HIDDEN_WIDTH];
            for &winner in &idx[..k] {
                mask[winner] = true;
            }
            for i in 0..HIDDEN_WIDTH {
                let t = z[i].tanh();
                u[i] = if mask[i] { t } else { 0.0 };
                du[i] = 1.0 - t * t;
            }
        }
        Dynamics::BinarySpikeSte => {
            // Event-driven binary spike forward pass `{0.0, 1.0}` with SuperSpike
            // fast-sigmoid straight-through surrogate derivative `1 / (1 + |z|)^2`.
            for i in 0..HIDDEN_WIDTH {
                u[i] = if z[i] > 0.0 { 1.0 } else { 0.0 };
                let denom = 1.0 + z[i].abs();
                du[i] = 1.0 / (denom * denom);
            }
        }
    }
    (u, du)
}

#[inline]
fn softmax4(logits: &[f32; N_STATES]) -> [f32; N_STATES] {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; N_STATES];
    let mut sum = 0.0f32;
    for c in 0..N_STATES {
        let e = (logits[c] - max_l).exp();
        exps[c] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

#[inline]
fn argmax4(v: &[f32; N_STATES]) -> usize {
    let mut best = 0usize;
    let mut best_val = v[0];
    for (i, &val) in v.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best = i;
        }
    }
    best
}

/// Forward parameter gradient accumulator matching `ForwardNet`.
#[derive(Clone, Debug)]
pub struct ForwardGrad {
    pub w: Vec<[[f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]>,
    pub b: Vec<[[f32; HIDDEN_WIDTH]; N_OPS]>,
    pub w_out: [f32; N_STATES * HIDDEN_WIDTH],
    pub b_out: [f32; N_STATES],
}

impl ForwardGrad {
    pub fn zeros(depth: usize) -> Self {
        Self {
            w: vec![[[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]; depth],
            b: vec![[[0.0f32; HIDDEN_WIDTH]; N_OPS]; depth],
            w_out: [0.0f32; N_STATES * HIDDEN_WIDTH],
            b_out: [0.0f32; N_STATES],
        }
    }

    pub fn zero_out(&mut self) {
        for lw in &mut self.w {
            for op_w in lw {
                op_w.fill(0.0);
            }
        }
        for lb in &mut self.b {
            for op_b in lb {
                op_b.fill(0.0);
            }
        }
        self.w_out.fill(0.0);
        self.b_out.fill(0.0);
    }

    pub fn global_norm(&self) -> f32 {
        let mut s = 0.0f32;
        for lw in &self.w {
            for op_w in lw {
                for &v in op_w {
                    s += v * v;
                }
            }
        }
        for lb in &self.b {
            for op_b in lb {
                for &v in op_b {
                    s += v * v;
                }
            }
        }
        for &v in &self.w_out {
            s += v * v;
        }
        for &v in &self.b_out {
            s += v * v;
        }
        s.sqrt()
    }

    pub fn apply_sgd(
        &self,
        net: &mut ForwardNet,
        vel: &mut ForwardGrad,
        lr: f32,
        inv_batch: f32,
        budget: TrainBudget,
    ) {
        let norm = self.global_norm() * inv_batch;
        let scale = if norm > budget.grad_clip && norm > 0.0 {
            inv_batch * (budget.grad_clip / norm)
        } else {
            inv_batch
        };
        for l in 0..net.depth {
            for op in 0..N_OPS {
                for k in 0..HIDDEN_WIDTH * HIDDEN_WIDTH {
                    let g = self.w[l][op][k] * scale + budget.weight_decay * net.w[l][op][k];
                    vel.w[l][op][k] = budget.momentum * vel.w[l][op][k] + g;
                    net.w[l][op][k] -= lr * vel.w[l][op][k];
                }
                for i in 0..HIDDEN_WIDTH {
                    let g = self.b[l][op][i] * scale;
                    vel.b[l][op][i] = budget.momentum * vel.b[l][op][i] + g;
                    net.b[l][op][i] -= lr * vel.b[l][op][i];
                }
            }
        }
        for k in 0..N_STATES * HIDDEN_WIDTH {
            let g = self.w_out[k] * scale + budget.weight_decay * net.w_out[k];
            vel.w_out[k] = budget.momentum * vel.w_out[k] + g;
            net.w_out[k] -= lr * vel.w_out[k];
        }
        for c in 0..N_STATES {
            let g = self.b_out[c] * scale;
            vel.b_out[c] = budget.momentum * vel.b_out[c] + g;
            net.b_out[c] -= lr * vel.b_out[c];
        }
    }

    /// Strictly per-synapse SGD update with independent `[-grad_clip, grad_clip]`
    /// clamping on every weight and bias gradient and zero cross-layer `global_norm()`
    /// coupling (Protocol v4.2).
    pub fn apply_sgd_strict_local(
        &self,
        net: &mut ForwardNet,
        vel: &mut ForwardGrad,
        lr: f32,
        inv_batch: f32,
        budget: TrainBudget,
    ) {
        let clip = budget.grad_clip;
        for l in 0..net.depth {
            for op in 0..N_OPS {
                for k in 0..HIDDEN_WIDTH * HIDDEN_WIDTH {
                    let g = (self.w[l][op][k] * inv_batch).clamp(-clip, clip)
                        + budget.weight_decay * net.w[l][op][k];
                    vel.w[l][op][k] = budget.momentum * vel.w[l][op][k] + g;
                    net.w[l][op][k] -= lr * vel.w[l][op][k];
                }
                for i in 0..HIDDEN_WIDTH {
                    let g = (self.b[l][op][i] * inv_batch).clamp(-clip, clip);
                    vel.b[l][op][i] = budget.momentum * vel.b[l][op][i] + g;
                    net.b[l][op][i] -= lr * vel.b[l][op][i];
                }
            }
        }
        for k in 0..N_STATES * HIDDEN_WIDTH {
            let g =
                (self.w_out[k] * inv_batch).clamp(-clip, clip) + budget.weight_decay * net.w_out[k];
            vel.w_out[k] = budget.momentum * vel.w_out[k] + g;
            net.w_out[k] -= lr * vel.w_out[k];
        }
        for c in 0..N_STATES {
            let g = (self.b_out[c] * inv_batch).clamp(-clip, clip);
            vel.b_out[c] = budget.momentum * vel.b_out[c] + g;
            net.b_out[c] -= lr * vel.b_out[c];
        }
    }
}

/// Exact analytical terminal BPTT gradient accumulation (verified by central finite differences).
pub fn accumulate_bptt_grad(
    net: &ForwardNet,
    ex: &CreditDepthExample,
    tr: &ForwardTrace,
    grad: &mut ForwardGrad,
) {
    let mut e_out = tr.probs;
    e_out[ex.target] -= 1.0;

    let h_last = &tr.h[net.depth];
    for c in 0..N_STATES {
        grad.b_out[c] += e_out[c];
        let row = c * HIDDEN_WIDTH;
        for j in 0..HIDDEN_WIDTH {
            grad.w_out[row + j] += e_out[c] * h_last[j];
        }
    }

    let mut e_h = [0.0f32; HIDDEN_WIDTH];
    for j in 0..HIDDEN_WIDTH {
        let mut acc = 0.0f32;
        for c in 0..N_STATES {
            acc += net.w_out[c * HIDDEN_WIDTH + j] * e_out[c];
        }
        e_h[j] = acc;
    }

    for l in (0..net.depth).rev() {
        let op = ex.operations[l] % N_OPS;
        let h_in = &tr.h[l];
        let du = &tr.du[l];
        let mut delta = [0.0f32; HIDDEN_WIDTH];
        for i in 0..HIDDEN_WIDTH {
            delta[i] = RESIDUAL_BETA * e_h[i] * du[i];
            grad.b[l][op][i] += delta[i];
            let row = i * HIDDEN_WIDTH;
            for j in 0..HIDDEN_WIDTH {
                grad.w[l][op][row + j] += delta[i] * h_in[j];
            }
        }
        let wl = &net.w[l][op];
        let mut e_prev = [0.0f32; HIDDEN_WIDTH];
        for j in 0..HIDDEN_WIDTH {
            let mut acc = (1.0 - RESIDUAL_BETA) * e_h[j];
            for i in 0..HIDDEN_WIDTH {
                acc += wl[i * HIDDEN_WIDTH + j] * delta[i];
            }
            e_prev[j] = acc;
        }
        e_h = e_prev;
    }
}

/// Auxiliary local feedback state per arm (never alters forward pass).
struct LocalFeedbackState {
    /// Unconditioned direct feedback `B_l in R^{H x 4}` (DFA / DFP).
    b_direct: Vec<[f32; HIDDEN_WIDTH * N_STATES]>,
    /// Operation-conditioned direct feedback `B_l^{(op)} in R^{H x 4}` (DFA-opcond).
    b_direct_op: Vec<[[f32; HIDDEN_WIDTH * N_STATES]; N_OPS]>,
    /// Unconditioned layer-to-layer feedback `B_l in R^{H x H}` (DKP-PC / FTP).
    b_layer: Vec<[f32; HIDDEN_WIDTH * HIDDEN_WIDTH]>,
    /// Operation-conditioned layer-to-layer feedback `B_l^{(op)} in R^{H x H}` (DKP-PC-opcond / Dendritic-opcond).
    b_layer_op: Vec<[[f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]>,
    /// Local readout feedback `B_out in R^{H x 4}` (row-major: `j * 4 + c`).
    b_out_fb: [f32; HIDDEN_WIDTH * N_STATES],
    /// Local layer classifier heads for Mono-Forward `M_l in R^{4 x H}`.
    mono_w: Vec<[f32; N_STATES * HIDDEN_WIDTH]>,
    mono_b: Vec<[f32; N_STATES]>,
    /// Running reward baseline for RPE three-factor.
    rpe_baseline: f32,
}

impl LocalFeedbackState {
    fn new(depth: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1357_9BDF);
        let scale_h = 1.0 / (HIDDEN_WIDTH as f32).sqrt();
        let scale_c = 1.0 / (N_STATES as f32).sqrt();

        let mut b_direct = Vec::with_capacity(depth);
        let mut b_direct_op = Vec::with_capacity(depth);
        let mut b_layer = Vec::with_capacity(depth);
        let mut b_layer_op = Vec::with_capacity(depth);
        let mut mono_w = Vec::with_capacity(depth);

        for _ in 0..depth {
            let mut bd = [0.0f32; HIDDEN_WIDTH * N_STATES];
            for s in &mut bd {
                *s = next_gaussian(&mut rng) * scale_c;
            }
            b_direct.push(bd);

            let mut bdo = [[0.0f32; HIDDEN_WIDTH * N_STATES]; N_OPS];
            for op_m in &mut bdo {
                for s in op_m.iter_mut() {
                    *s = next_gaussian(&mut rng) * scale_c;
                }
            }
            b_direct_op.push(bdo);

            let mut bl = [0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH];
            for s in &mut bl {
                *s = next_gaussian(&mut rng) * scale_h;
            }
            b_layer.push(bl);

            let mut blo = [[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS];
            for op_m in &mut blo {
                for s in op_m.iter_mut() {
                    *s = next_gaussian(&mut rng) * scale_h;
                }
            }
            b_layer_op.push(blo);

            let mut mw = [0.0f32; N_STATES * HIDDEN_WIDTH];
            for s in &mut mw {
                *s = next_gaussian(&mut rng) * scale_h;
            }
            mono_w.push(mw);
        }

        let mut b_out_fb = [0.0f32; HIDDEN_WIDTH * N_STATES];
        for s in &mut b_out_fb {
            *s = next_gaussian(&mut rng) * scale_h;
        }

        Self {
            b_direct,
            b_direct_op,
            b_layer,
            b_layer_op,
            b_out_fb,
            mono_w,
            mono_b: vec![[0.0f32; N_STATES]; depth],
            rpe_baseline: CHANCE_ACC,
        }
    }
}

/// Evaluation outcome for one trained model.
#[derive(Clone, Debug)]
pub struct EvalOutcome {
    pub disjoint_acc: f32,
    pub full_space_acc: f32,
    pub n_distinct_states: usize,
    pub readout_audit_ok: bool,
}

/// Evaluate a trained model without mutating any weights, running `ReadoutAudit`.
pub fn evaluate_model(net: &ForwardNet, split: &DisjointSplit, dynamics: Dynamics) -> EvalOutcome {
    let mut probe = StimulusProbe::new();
    let mut disj_correct = 0usize;
    let mut pred_parity = Vec::with_capacity(split.held_out.len());
    let mut true_parity = Vec::with_capacity(split.held_out.len());

    for ex in &split.held_out {
        let (pred, logits) = net.predict(ex, dynamics);
        probe.observe_f32(&logits);
        if pred == ex.target {
            disj_correct += 1;
        }
        pred_parity.push((pred & 1) == 1);
        true_parity.push((ex.target & 1) == 1);
    }

    let mut full_correct = 0usize;
    for ex in &split.full_space {
        let (pred, _) = net.predict(ex, dynamics);
        if pred == ex.target {
            full_correct += 1;
        }
    }

    let audit = ReadoutAudit::new(&pred_parity, &true_parity, Some(&probe));
    let fatal = audit.defects.iter().any(|d| d.is_fatal());

    EvalOutcome {
        disjoint_acc: disj_correct as f32 / split.held_out.len().max(1) as f32,
        full_space_acc: full_correct as f32 / split.full_space.len().max(1) as f32,
        n_distinct_states: probe.n_distinct_states(),
        readout_audit_ok: !fatal,
    }
}

/// Train one `(arm, depth, seed, lr, dynamics)` cell and return its evaluation outcome.
pub fn train_and_eval_cell(
    arm: CreditArm,
    depth: usize,
    seed: u64,
    lr: f32,
    dynamics: Dynamics,
    budget: TrainBudget,
) -> (ForwardNet, EvalOutcome) {
    let split = build_disjoint_split(depth, seed);
    let mut net = ForwardNet::new(depth, seed);
    let mut fb = LocalFeedbackState::new(depth, seed);
    let mut grad = ForwardGrad::zeros(depth);
    let mut vel = ForwardGrad::zeros(depth);
    let mut batch_rng = Rng::new(seed ^ 0x517C_C1B7_2722_0A95);
    let inv_batch = 1.0 / budget.batch_size.max(1) as f32;

    // Feedback gradient & momentum buffers for Kolen-Pollack / FTP / DFP / Mono-Forward.
    let mut d_b_layer = vec![[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; depth];
    let mut d_b_layer_op = vec![[[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]; depth];
    let mut v_b_layer_op = vec![[[0.0f32; HIDDEN_WIDTH * HIDDEN_WIDTH]; N_OPS]; depth];
    let mut d_b_out_fb = [0.0f32; HIDDEN_WIDTH * N_STATES];
    let mut v_b_out_fb = [0.0f32; HIDDEN_WIDTH * N_STATES];
    let mut d_b_direct = vec![[0.0f32; HIDDEN_WIDTH * N_STATES]; depth];
    let mut d_mono_w = vec![[0.0f32; N_STATES * HIDDEN_WIDTH]; depth];
    let mut d_mono_b = vec![[0.0f32; N_STATES]; depth];

    for _step in 0..budget.steps {
        grad.zero_out();
        for m in &mut d_b_layer {
            m.fill(0.0);
        }
        for pair in &mut d_b_layer_op {
            for m in pair {
                m.fill(0.0);
            }
        }
        d_b_out_fb.fill(0.0);
        for m in &mut d_b_direct {
            m.fill(0.0);
        }
        for m in &mut d_mono_w {
            m.fill(0.0);
        }
        for v in &mut d_mono_b {
            v.fill(0.0);
        }

        for _ in 0..budget.batch_size {
            let ex = &split.train[batch_rng.gen_index(split.train.len())];
            let tr = net.forward(ex, dynamics);

            match arm {
                CreditArm::BpttTerminal => {
                    accumulate_bptt_grad(&net, ex, &tr, &mut grad);
                }
                CreditArm::DfaFixed => {
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    for l in 0..depth {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let du = &tr.du[l];
                        let bd = &fb.b_direct[l];
                        for i in 0..HIDDEN_WIDTH {
                            let mut fb_sig = 0.0f32;
                            for c in 0..N_STATES {
                                fb_sig += bd[i * N_STATES + c] * e_out[c];
                            }
                            let delta = RESIDUAL_BETA * fb_sig * du[i];
                            grad.b[l][op][i] += delta;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta * h_in[j];
                            }
                        }
                    }
                }
                CreditArm::Dfp2026 => {
                    // Direct Feedback Propagation (unconditioned single B_l per layer,
                    // locally aligned via Hebbian outer product + decay).
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    for l in 0..depth {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let h_next = &tr.h[l + 1];
                        let du = &tr.du[l];
                        let bd = &fb.b_direct[l];
                        for i in 0..HIDDEN_WIDTH {
                            let mut fb_sig = 0.0f32;
                            for c in 0..N_STATES {
                                fb_sig += bd[i * N_STATES + c] * e_out[c];
                            }
                            let delta = RESIDUAL_BETA * fb_sig * du[i];
                            grad.b[l][op][i] += delta;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta * h_in[j];
                            }
                            for c in 0..N_STATES {
                                d_b_direct[l][i * N_STATES + c] += h_next[i] * e_out[c];
                            }
                        }
                    }
                }
                CreditArm::DkpPc2026 => {
                    // Unconditioned Direct Kolen-Pollack Predictive Coding:
                    // single B_l shared across both operations -> averages Jacobians.
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    let h_last = &tr.h[depth];
                    for j in 0..HIDDEN_WIDTH {
                        for c in 0..N_STATES {
                            d_b_out_fb[j * N_STATES + c] += h_last[j] * e_out[c];
                        }
                    }
                    let mut e_h = [0.0f32; HIDDEN_WIDTH];
                    for j in 0..HIDDEN_WIDTH {
                        let mut acc = 0.0f32;
                        for c in 0..N_STATES {
                            acc += fb.b_out_fb[j * N_STATES + c] * e_out[c];
                        }
                        e_h[j] = acc;
                    }
                    for l in (0..depth).rev() {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let du = &tr.du[l];
                        let mut delta = [0.0f32; HIDDEN_WIDTH];
                        for i in 0..HIDDEN_WIDTH {
                            delta[i] = RESIDUAL_BETA * e_h[i] * du[i];
                            grad.b[l][op][i] += delta[i];
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta[i] * h_in[j];
                                d_b_layer[l][j * HIDDEN_WIDTH + i] += h_in[j] * delta[i];
                            }
                        }
                        let bl = &fb.b_layer[l];
                        let mut e_prev = [0.0f32; HIDDEN_WIDTH];
                        for j in 0..HIDDEN_WIDTH {
                            let mut acc = (1.0 - RESIDUAL_BETA) * e_h[j];
                            let row = j * HIDDEN_WIDTH;
                            for i in 0..HIDDEN_WIDTH {
                                acc += bl[row + i] * delta[i];
                            }
                            e_prev[j] = acc;
                        }
                        e_h = e_prev;
                    }
                }
                CreditArm::Ftp2026 => {
                    // Forward Target Propagation (unconditioned inverse map G_l trained by
                    // local reconstruction, propagating difference targets).
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    let h_last = &tr.h[depth];
                    for j in 0..HIDDEN_WIDTH {
                        for c in 0..N_STATES {
                            d_b_out_fb[j * N_STATES + c] += h_last[j] * e_out[c];
                        }
                    }
                    let mut target_delta = [0.0f32; HIDDEN_WIDTH];
                    for j in 0..HIDDEN_WIDTH {
                        let mut acc = 0.0f32;
                        for c in 0..N_STATES {
                            acc += fb.b_out_fb[j * N_STATES + c] * e_out[c];
                        }
                        target_delta[j] = acc;
                    }
                    for l in (0..depth).rev() {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let h_out = &tr.h[l + 1];
                        let du = &tr.du[l];
                        for i in 0..HIDDEN_WIDTH {
                            let delta = RESIDUAL_BETA * target_delta[i] * du[i];
                            grad.b[l][op][i] += delta;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta * h_in[j];
                            }
                        }
                        // Local reconstruction loss for unconditioned inverse G_l: ||G_l h_{l+1} - h_l||^2
                        let gl = &fb.b_layer[l];
                        let mut recon = [0.0f32; HIDDEN_WIDTH];
                        for j in 0..HIDDEN_WIDTH {
                            let row = j * HIDDEN_WIDTH;
                            let mut acc = 0.0f32;
                            for i in 0..HIDDEN_WIDTH {
                                acc += gl[row + i] * h_out[i];
                            }
                            recon[j] = acc;
                            let r_err = recon[j] - h_in[j];
                            for i in 0..HIDDEN_WIDTH {
                                d_b_layer[l][row + i] += r_err * h_out[i];
                            }
                        }
                        // Difference target propagation: next_delta = G_l * target_delta
                        let mut next_delta = [0.0f32; HIDDEN_WIDTH];
                        for (j, slot) in next_delta.iter_mut().enumerate() {
                            let row = j * HIDDEN_WIDTH;
                            let mut acc = 0.0f32;
                            for i in 0..HIDDEN_WIDTH {
                                acc += gl[row + i] * target_delta[i];
                            }
                            *slot = acc;
                        }
                        target_delta = next_delta;
                    }
                }
                CreditArm::MonoForward2026 => {
                    // Strictly layer-local forward classifier head M_l predicting target from h_{l+1}.
                    let _ = accumulate_readout_grad(ex, &tr, &mut grad);
                    for l in 0..depth {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let h_out = &tr.h[l + 1];
                        let du = &tr.du[l];
                        let mw = &fb.mono_w[l];
                        let mb = &fb.mono_b[l];
                        let mut loc_logits = *mb;
                        for (c, logit) in loc_logits.iter_mut().enumerate() {
                            let row = c * HIDDEN_WIDTH;
                            let mut acc = *logit;
                            for i in 0..HIDDEN_WIDTH {
                                acc += mw[row + i] * h_out[i];
                            }
                            *logit = acc;
                        }
                        let mut loc_err = softmax4(&loc_logits);
                        loc_err[ex.target] -= 1.0;
                        for c in 0..N_STATES {
                            d_mono_b[l][c] += loc_err[c];
                            let row = c * HIDDEN_WIDTH;
                            for i in 0..HIDDEN_WIDTH {
                                d_mono_w[l][row + i] += loc_err[c] * h_out[i];
                            }
                        }
                        for i in 0..HIDDEN_WIDTH {
                            let mut eh = 0.0f32;
                            for c in 0..N_STATES {
                                eh += mw[c * HIDDEN_WIDTH + i] * loc_err[c];
                            }
                            let delta = RESIDUAL_BETA * eh * du[i];
                            grad.b[l][op][i] += delta;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta * h_in[j];
                            }
                        }
                    }
                }
                CreditArm::RpeThreeFactor => {
                    // Scalar terminal RPE modulating local eligibility traces.
                    let pred = argmax4(&tr.logits);
                    let reward = if pred == ex.target { 1.0f32 } else { 0.0f32 };
                    let rpe = reward - fb.rpe_baseline;
                    fb.rpe_baseline = 0.99 * fb.rpe_baseline + 0.01 * reward;

                    let h_last = &tr.h[depth];
                    for c in 0..N_STATES {
                        let pi_grad = tr.probs[c] - if c == pred { 1.0 } else { 0.0 };
                        let eff = rpe * pi_grad;
                        grad.b_out[c] += eff;
                        let row = c * HIDDEN_WIDTH;
                        for j in 0..HIDDEN_WIDTH {
                            grad.w_out[row + j] += eff * h_last[j];
                        }
                    }
                    for l in 0..depth {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let u_l = &tr.u[l];
                        for i in 0..HIDDEN_WIDTH {
                            let post = -rpe * u_l[i] * 0.1;
                            grad.b[l][op][i] += post;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += post * h_in[j];
                            }
                        }
                    }
                }
                CreditArm::DfaOpcond => {
                    // Operation-conditioned Direct Feedback Alignment: B_l^{(op_l)} in R^{H x 4}.
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    for l in 0..depth {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let du = &tr.du[l];
                        let bd = &fb.b_direct_op[l][op];
                        for i in 0..HIDDEN_WIDTH {
                            let mut fb_sig = 0.0f32;
                            for c in 0..N_STATES {
                                fb_sig += bd[i * N_STATES + c] * e_out[c];
                            }
                            let delta = RESIDUAL_BETA * fb_sig * du[i];
                            grad.b[l][op][i] += delta;
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta * h_in[j];
                            }
                        }
                    }
                }
                CreditArm::DkpPcOpcond | CreditArm::DkpPcOpcondStrictLocal => {
                    // Operation-conditioned Direct Kolen-Pollack Predictive Coding:
                    // local B_l^{(op)} updated via purely local Kolen-Pollack rule (no weight copy).
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    let h_last = &tr.h[depth];
                    for j in 0..HIDDEN_WIDTH {
                        for c in 0..N_STATES {
                            d_b_out_fb[j * N_STATES + c] += h_last[j] * e_out[c];
                        }
                    }
                    let mut e_h = [0.0f32; HIDDEN_WIDTH];
                    for j in 0..HIDDEN_WIDTH {
                        let mut acc = 0.0f32;
                        for c in 0..N_STATES {
                            acc += fb.b_out_fb[j * N_STATES + c] * e_out[c];
                        }
                        e_h[j] = acc;
                    }
                    for l in (0..depth).rev() {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let du = &tr.du[l];
                        let mut delta = [0.0f32; HIDDEN_WIDTH];
                        for i in 0..HIDDEN_WIDTH {
                            delta[i] = RESIDUAL_BETA * e_h[i] * du[i];
                            grad.b[l][op][i] += delta[i];
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta[i] * h_in[j];
                                d_b_layer_op[l][op][j * HIDDEN_WIDTH + i] += h_in[j] * delta[i];
                            }
                        }
                        let bl = &fb.b_layer_op[l][op];
                        let mut e_prev = [0.0f32; HIDDEN_WIDTH];
                        for j in 0..HIDDEN_WIDTH {
                            let mut acc = (1.0 - RESIDUAL_BETA) * e_h[j];
                            let row = j * HIDDEN_WIDTH;
                            for i in 0..HIDDEN_WIDTH {
                                acc += bl[row + i] * delta[i];
                            }
                            e_prev[j] = acc;
                        }
                        e_h = e_prev;
                    }
                }
                CreditArm::DendriticOpcond => {
                    // Two-compartment dendritic gating inspired by Dendritic Localized Learning
                    // (arXiv:2501.09976): op-gated apical compartments nudge somatic voltage;
                    // local somatic-basal difference drives basal W_l^{(op)} and apical B_l^{(op)}.
                    const ALPHA_NUDGE: f32 = 0.05;
                    let e_out = accumulate_readout_grad(ex, &tr, &mut grad);
                    let h_last = &tr.h[depth];
                    for j in 0..HIDDEN_WIDTH {
                        for c in 0..N_STATES {
                            d_b_out_fb[j * N_STATES + c] += h_last[j] * e_out[c];
                        }
                    }
                    let mut v_apical = [0.0f32; HIDDEN_WIDTH];
                    for j in 0..HIDDEN_WIDTH {
                        let mut acc = 0.0f32;
                        for c in 0..N_STATES {
                            acc += fb.b_out_fb[j * N_STATES + c] * e_out[c];
                        }
                        v_apical[j] = acc;
                    }
                    for l in (0..depth).rev() {
                        let op = ex.operations[l] % N_OPS;
                        let h_in = &tr.h[l];
                        let z_l = &tr.z[l];
                        let du = &tr.du[l];
                        let mut delta = [0.0f32; HIDDEN_WIDTH];
                        for i in 0..HIDDEN_WIDTH {
                            delta[i] = match dynamics {
                                Dynamics::Smooth => {
                                    // Local two-compartment somatic-basal finite nudge difference
                                    let s_basal = z_l[i].tanh();
                                    let s_nudged =
                                        (z_l[i] - ALPHA_NUDGE * RESIDUAL_BETA * v_apical[i]).tanh();
                                    (s_basal - s_nudged) / ALPHA_NUDGE
                                }
                                Dynamics::HardWtaSte
                                | Dynamics::HardWtaK8Ste
                                | Dynamics::HardWtaK4Ste
                                | Dynamics::HardWtaK2Ste
                                | Dynamics::HardWtaK1Ste
                                | Dynamics::BinarySpikeSte => RESIDUAL_BETA * v_apical[i] * du[i],
                            };
                            grad.b[l][op][i] += delta[i];
                            let row = i * HIDDEN_WIDTH;
                            for j in 0..HIDDEN_WIDTH {
                                grad.w[l][op][row + j] += delta[i] * h_in[j];
                                d_b_layer_op[l][op][j * HIDDEN_WIDTH + i] += h_in[j] * delta[i];
                            }
                        }
                        let bl = &fb.b_layer_op[l][op];
                        let mut v_prev = [0.0f32; HIDDEN_WIDTH];
                        for j in 0..HIDDEN_WIDTH {
                            let mut acc = (1.0 - RESIDUAL_BETA) * v_apical[j];
                            let row = j * HIDDEN_WIDTH;
                            for i in 0..HIDDEN_WIDTH {
                                acc += bl[row + i] * delta[i];
                            }
                            v_prev[j] = acc;
                        }
                        v_apical = v_prev;
                    }
                }
            }
        }

        // Apply forward parameter update.
        if arm == CreditArm::DkpPcOpcondStrictLocal {
            grad.apply_sgd_strict_local(&mut net, &mut vel, lr, inv_batch, budget);
        } else {
            grad.apply_sgd(&mut net, &mut vel, lr, inv_batch, budget);
        }

        // Apply auxiliary local feedback updates (matched lr, momentum & weight decay for Kolen-Pollack).
        match arm {
            CreditArm::Dfp2026 => {
                let fb_lr = lr * 0.25;
                for l in 0..depth {
                    for k in 0..HIDDEN_WIDTH * N_STATES {
                        let g = (d_b_direct[l][k] * inv_batch)
                            .clamp(-budget.grad_clip, budget.grad_clip);
                        fb.b_direct[l][k] -= fb_lr * (g + budget.weight_decay * fb.b_direct[l][k]);
                    }
                }
            }
            CreditArm::DkpPc2026 | CreditArm::Ftp2026 => {
                for k in 0..HIDDEN_WIDTH * N_STATES {
                    let g = (d_b_out_fb[k] * inv_batch).clamp(-budget.grad_clip, budget.grad_clip);
                    fb.b_out_fb[k] -= lr * (g + budget.weight_decay * fb.b_out_fb[k]);
                }
                for l in 0..depth {
                    for k in 0..HIDDEN_WIDTH * HIDDEN_WIDTH {
                        let g = (d_b_layer[l][k] * inv_batch)
                            .clamp(-budget.grad_clip, budget.grad_clip);
                        fb.b_layer[l][k] -= lr * (g + budget.weight_decay * fb.b_layer[l][k]);
                    }
                }
            }
            CreditArm::DkpPcOpcond | CreditArm::DendriticOpcond => {
                // Matched-decay + matched-momentum Kolen-Pollack feedback update (purely local, no weight copy).
                let norm = grad.global_norm() * inv_batch;
                let scale = if norm > budget.grad_clip && norm > 0.0 {
                    inv_batch * (budget.grad_clip / norm)
                } else {
                    inv_batch
                };
                for k in 0..HIDDEN_WIDTH * N_STATES {
                    let g = d_b_out_fb[k] * scale + budget.weight_decay * fb.b_out_fb[k];
                    v_b_out_fb[k] = budget.momentum * v_b_out_fb[k] + g;
                    fb.b_out_fb[k] -= lr * v_b_out_fb[k];
                }
                for l in 0..depth {
                    for op in 0..N_OPS {
                        for k in 0..HIDDEN_WIDTH * HIDDEN_WIDTH {
                            let g = d_b_layer_op[l][op][k] * scale
                                + budget.weight_decay * fb.b_layer_op[l][op][k];
                            v_b_layer_op[l][op][k] = budget.momentum * v_b_layer_op[l][op][k] + g;
                            fb.b_layer_op[l][op][k] -= lr * v_b_layer_op[l][op][k];
                        }
                    }
                }
            }
            CreditArm::DkpPcOpcondStrictLocal => {
                // Strictly per-synapse Kolen-Pollack feedback update: every feedback synapse
                // clamps its own gradient independently to `[-grad_clip, grad_clip]` with zero
                // cross-layer `global_norm()` reduction.
                let clip = budget.grad_clip;
                for k in 0..HIDDEN_WIDTH * N_STATES {
                    let g = (d_b_out_fb[k] * inv_batch).clamp(-clip, clip)
                        + budget.weight_decay * fb.b_out_fb[k];
                    v_b_out_fb[k] = budget.momentum * v_b_out_fb[k] + g;
                    fb.b_out_fb[k] -= lr * v_b_out_fb[k];
                }
                for l in 0..depth {
                    for op in 0..N_OPS {
                        for k in 0..HIDDEN_WIDTH * HIDDEN_WIDTH {
                            let g = (d_b_layer_op[l][op][k] * inv_batch).clamp(-clip, clip)
                                + budget.weight_decay * fb.b_layer_op[l][op][k];
                            v_b_layer_op[l][op][k] = budget.momentum * v_b_layer_op[l][op][k] + g;
                            fb.b_layer_op[l][op][k] -= lr * v_b_layer_op[l][op][k];
                        }
                    }
                }
            }
            CreditArm::MonoForward2026 => {
                for l in 0..depth {
                    for k in 0..N_STATES * HIDDEN_WIDTH {
                        let g =
                            (d_mono_w[l][k] * inv_batch).clamp(-budget.grad_clip, budget.grad_clip);
                        fb.mono_w[l][k] -= lr * (g + budget.weight_decay * fb.mono_w[l][k]);
                    }
                    for c in 0..N_STATES {
                        fb.mono_b[l][c] -= lr * (d_mono_b[l][c] * inv_batch);
                    }
                }
            }
            CreditArm::BpttTerminal
            | CreditArm::DfaFixed
            | CreditArm::RpeThreeFactor
            | CreditArm::DfaOpcond => {}
        }
    }

    let eval = evaluate_model(&net, &split, dynamics);
    (net, eval)
}

#[inline]
fn accumulate_readout_grad(
    ex: &CreditDepthExample,
    tr: &ForwardTrace,
    grad: &mut ForwardGrad,
) -> [f32; N_STATES] {
    let mut e_out = tr.probs;
    e_out[ex.target] -= 1.0;
    let h_last = &tr.h[tr.h.len() - 1];
    for c in 0..N_STATES {
        grad.b_out[c] += e_out[c];
        let row = c * HIDDEN_WIDTH;
        for j in 0..HIDDEN_WIDTH {
            grad.w_out[row + j] += e_out[c] * h_last[j];
        }
    }
    e_out
}

/// Summary statistics for `n` seeds.
#[derive(Clone, Copy, Debug)]
pub struct DepthSummary {
    pub mean: f32,
    pub sd: f32,
    pub lcb_95: f32,
    pub full_space_mean: f32,
}

pub fn summarize_seeds(disjoint_accs: &[f32], full_accs: &[f32]) -> DepthSummary {
    let n = disjoint_accs.len();
    assert!(n > 0, "cannot summarize empty seed slice");
    let mean = disjoint_accs.iter().sum::<f32>() / n as f32;
    let sd = if n > 1 {
        let var = disjoint_accs
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f32>()
            / (n - 1) as f32;
        var.sqrt()
    } else {
        0.0
    };
    let t_crit = if n == 12 { T_CRIT_N12 } else { 1.96 };
    let lcb_95 = mean - t_crit * sd / (n as f32).sqrt();
    let full_space_mean = full_accs.iter().sum::<f32>() / full_accs.len().max(1) as f32;
    DepthSummary {
        mean,
        sd,
        lcb_95,
        full_space_mean,
    }
}

/// Compute contiguous compositional depth `D*`: largest `D` with `lcb_95(d) >= 0.650` for all `d = 1..=D`.
pub fn compute_d_star(summaries_by_depth: &[(usize, DepthSummary)]) -> usize {
    let mut d_star = 0usize;
    for &(depth, s) in summaries_by_depth {
        if depth == d_star + 1 && s.lcb_95 >= D_STAR_FLOOR {
            d_star = depth;
        } else {
            break;
        }
    }
    d_star
}

/// Chance-to-BPTT gap closed (%) at depth 6.
pub fn chance_to_bptt_gap_closed_pct(arm_mean_d6: f32, bptt_mean_d6: f32) -> f32 {
    let denom = (bptt_mean_d6 - CHANCE_ACC).max(1e-6);
    ((arm_mean_d6 - CHANCE_ACC) / denom) * 100.0
}

/// Dynamic verdict for a local arm under the preregistered kill gate.
pub fn evaluate_kill_gate_verdict(
    arm: CreditArm,
    d_star: usize,
    gap_closed_d6: f32,
) -> &'static str {
    if arm.is_reference() {
        "REFERENCE"
    } else if d_star >= 6 || gap_closed_d6 >= GAP_CLOSED_KILL_GATE {
        "PASS"
    } else {
        "KILL"
    }
}

/// Dynamic verdict for Protocol v4.2 guarding against degenerate gap-closed ratios
/// when the BPTT reference itself collapses below `D_STAR_FLOOR` at depth 6.
pub fn evaluate_kill_gate_verdict_v4_2(
    arm: CreditArm,
    d_star: usize,
    gap_closed_d6: f32,
    bptt_d6_mean: f32,
) -> &'static str {
    if arm.is_reference() {
        if d_star >= 6 {
            "REFERENCE"
        } else {
            "REFERENCE (COLLAPSED)"
        }
    } else if d_star >= 6 || (bptt_d6_mean >= D_STAR_FLOOR && gap_closed_d6 >= GAP_CLOSED_KILL_GATE)
    {
        "PASS"
    } else {
        "KILL"
    }
}

/// Pure safe Rust SHA-256 (FIPS 180-4) so frozen config hashes require zero external crates.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// Check that every `true_transition` flips state parity (`s mod 2`).
pub fn verify_d4_parity_invariant() -> bool {
    for s in 0..N_STATES {
        for op in 0..N_OPS {
            let next = true_transition(s, op, N_STATES);
            if (next & 1) == (s & 1) {
                return false;
            }
        }
    }
    true
}

/// Verify disjointness of train and held-out splits for `D >= 4`.
pub fn split_overlap_count(split: &DisjointSplit) -> usize {
    let train_keys: BTreeSet<(usize, usize)> = split.train.iter().map(trajectory_key).collect();
    split
        .held_out
        .iter()
        .filter(|ex| train_keys.contains(&trajectory_key(ex)))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit test 1 (v4): Matched forward parameter count `P(D) = 2112*D + 132`.
    #[test]
    fn v4_param_count_matched_across_all_arms() {
        for d in 1..=8 {
            let expected = 2112 * d + 132;
            assert_eq!(forward_param_count(d), expected);
            let net = ForwardNet::new(d, 42);
            assert_eq!(net.param_count(), expected);
        }
    }

    /// Unit test 2 (v4): Exact BPTT central finite-difference gradient check (`max |Delta| < 1e-5`).
    #[test]
    fn v4_bptt_central_finite_difference_check() {
        let depth = 4;
        let mut net = ForwardNet::new(depth, 777);
        let ex = CreditDepthExample {
            start: 2,
            operations: vec![0, 1, 1, 0],
            target: compose_target(2, &[0, 1, 1, 0], N_STATES),
        };
        let tr = net.forward(&ex, Dynamics::Smooth);
        let mut grad = ForwardGrad::zeros(depth);
        accumulate_bptt_grad(&net, &ex, &tr, &mut grad);

        // Compute f64 loss helper to avoid f32 cancellation in central differences.
        fn loss_f64(net: &ForwardNet, ex: &CreditDepthExample) -> f64 {
            let mut h = [0.0f64; HIDDEN_WIDTH];
            for (i, &v) in encode_state(ex.start).iter().enumerate() {
                h[i] = v as f64;
            }
            for l in 0..net.depth {
                let op = ex.operations[l] % N_OPS;
                let mut h_next = [0.0f64; HIDDEN_WIDTH];
                for i in 0..HIDDEN_WIDTH {
                    let row = i * HIDDEN_WIDTH;
                    let mut acc = net.b[l][op][i] as f64;
                    for j in 0..HIDDEN_WIDTH {
                        acc += (net.w[l][op][row + j] as f64) * h[j];
                    }
                    h_next[i] =
                        (1.0 - RESIDUAL_BETA as f64) * h[i] + (RESIDUAL_BETA as f64) * acc.tanh();
                }
                h = h_next;
            }
            let mut logits = [0.0f64; N_STATES];
            for c in 0..N_STATES {
                let row = c * HIDDEN_WIDTH;
                let mut acc = net.b_out[c] as f64;
                for j in 0..HIDDEN_WIDTH {
                    acc += (net.w_out[row + j] as f64) * h[j];
                }
                logits[c] = acc;
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum_e: f64 = logits.iter().map(|&x| (x - max_l).exp()).sum();
            -(logits[ex.target] - max_l - sum_e.ln())
        }

        let eps = 1e-3_f32;
        let mut max_diff = 0.0f64;

        // Check readout weights and biases
        for c in 0..N_STATES {
            let orig = net.b_out[c];
            net.b_out[c] = orig + eps;
            let lp = loss_f64(&net, &ex);
            net.b_out[c] = orig - eps;
            let lm = loss_f64(&net, &ex);
            net.b_out[c] = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            max_diff = max_diff.max((fd - grad.b_out[c] as f64).abs());
        }
        for k in (0..N_STATES * HIDDEN_WIDTH).step_by(7) {
            let orig = net.w_out[k];
            net.w_out[k] = orig + eps;
            let lp = loss_f64(&net, &ex);
            net.w_out[k] = orig - eps;
            let lm = loss_f64(&net, &ex);
            net.w_out[k] = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            max_diff = max_diff.max((fd - grad.w_out[k] as f64).abs());
        }

        // Check every layer's active operation weights and biases
        for l in 0..depth {
            let op = ex.operations[l];
            for i in (0..HIDDEN_WIDTH).step_by(5) {
                let orig = net.b[l][op][i];
                net.b[l][op][i] = orig + eps;
                let lp = loss_f64(&net, &ex);
                net.b[l][op][i] = orig - eps;
                let lm = loss_f64(&net, &ex);
                net.b[l][op][i] = orig;
                let fd = (lp - lm) / (2.0 * eps as f64);
                max_diff = max_diff.max((fd - grad.b[l][op][i] as f64).abs());
            }
            for k in (0..HIDDEN_WIDTH * HIDDEN_WIDTH).step_by(67) {
                let orig = net.w[l][op][k];
                net.w[l][op][k] = orig + eps;
                let lp = loss_f64(&net, &ex);
                net.w[l][op][k] = orig - eps;
                let lm = loss_f64(&net, &ex);
                net.w[l][op][k] = orig;
                let fd = (lp - lm) / (2.0 * eps as f64);
                max_diff = max_diff.max((fd - grad.w[l][op][k] as f64).abs());
            }
        }

        assert!(
            max_diff < 1e-5,
            "BPTT central finite-difference max |Delta| = {max_diff:.3e} >= 1e-5"
        );
    }

    /// Unit test 3 (v4): Strict 75%/25% zero-overlap disjoint splits for `D = 4..=8`.
    #[test]
    fn v4_disjoint_split_zero_overlap() {
        for d in 4..=8 {
            let split = build_disjoint_split(d, 101);
            let total = N_STATES * (1usize << d);
            assert_eq!(split.full_space.len(), total);
            assert_eq!(split.train.len(), (total * 3) / 4);
            assert_eq!(split.held_out.len(), total / 4);
            assert_eq!(
                split_overlap_count(&split),
                0,
                "depth {d} split must have zero overlap"
            );
        }
    }

    /// Unit test 4 (v4): Same-seed bit-identical determinism across arms.
    #[test]
    fn v4_same_seed_determinism() {
        let budget = TrainBudget {
            steps: 40,
            batch_size: 4,
            momentum: 0.85,
            weight_decay: 1e-3,
            grad_clip: 5.0,
        };
        for arm in [
            CreditArm::BpttTerminal,
            CreditArm::Dfp2026,
            CreditArm::DkpPcOpcond,
            CreditArm::DendriticOpcond,
        ] {
            let (net_a, eval_a) = train_and_eval_cell(arm, 4, 101, 0.05, Dynamics::Smooth, budget);
            let (net_b, eval_b) = train_and_eval_cell(arm, 4, 101, 0.05, Dynamics::Smooth, budget);
            assert_eq!(eval_a.disjoint_acc.to_bits(), eval_b.disjoint_acc.to_bits());
            assert_eq!(net_a.w_out, net_b.w_out);
        }
    }

    /// Unit test 5 (v4): D4 parity invariant + no weight mutation during evaluation + SHA-256 vector.
    #[test]
    fn v4_d4_parity_invariant_and_no_test_updates() {
        assert!(verify_d4_parity_invariant());
        // Standard NIST SHA-256 test vector ("abc")
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let net = ForwardNet::new(4, 123);
        let before_w = net.w.clone();
        let before_out = net.w_out;
        let split = build_disjoint_split(4, 123);
        let _ = evaluate_model(&net, &split, Dynamics::Smooth);
        assert_eq!(net.w, before_w);
        assert_eq!(net.w_out, before_out);
    }

    /// Regression test (v4.1 Requirement 5): Unconditioned single-matrix feedback stalls
    /// below 0.650 at depth 6 while `bptt-terminal` passes (`>= 0.650`).
    #[test]
    fn v4_1_unconditioned_control_stalls_below_0650_at_d6_while_bptt_passes() {
        let budget = TrainBudget::protocol_default();
        let (_, bptt_eval) = train_and_eval_cell(
            CreditArm::BpttTerminal,
            6,
            101,
            0.05,
            Dynamics::Smooth,
            budget,
        );
        let (_, uncond_eval) =
            train_and_eval_cell(CreditArm::Dfp2026, 6, 101, 0.05, Dynamics::Smooth, budget);
        assert!(
            bptt_eval.disjoint_acc >= D_STAR_FLOOR,
            "expected bptt-terminal to pass >= 0.650 at D=6, got {:.4}",
            bptt_eval.disjoint_acc
        );
        assert!(
            uncond_eval.disjoint_acc < D_STAR_FLOOR,
            "expected unconditioned dfp-2026 control to stall < 0.650 at D=6, got {:.4}",
            uncond_eval.disjoint_acc
        );
    }

    /// Unit test (v4.2 Requirement 1): Strictly per-synapse clipping has zero cross-layer coupling.
    #[test]
    fn v4_2_strict_local_clipping_is_independent_per_synapse() {
        let budget = TrainBudget::protocol_default();
        let mut net_a = ForwardNet::new(2, 42);
        let mut net_b = net_a.clone();
        let mut vel_a = ForwardGrad::zeros(2);
        let mut vel_b = ForwardGrad::zeros(2);

        let mut grad_a = ForwardGrad::zeros(2);
        grad_a.w[0][0][0] = 12.0; // Exceeds grad_clip=5.0 -> clamped to 5.0
        grad_a.w[0][0][1] = -8.0; // Exceeds -5.0 -> clamped to -5.0
        grad_a.b[0][0][0] = 0.5;
        grad_a.w[1][1][0] = 1.0;

        let mut grad_b = grad_a.clone();
        // Inject a huge gradient in layer 1; under strict-local clipping layer 0 must be bit-identical.
        grad_b.w[1][1][0] = 10_000.0;

        grad_a.apply_sgd_strict_local(&mut net_a, &mut vel_a, 0.1, 1.0, budget);
        grad_b.apply_sgd_strict_local(&mut net_b, &mut vel_b, 0.1, 1.0, budget);

        assert_eq!(net_a.w[0], net_b.w[0]);
        assert_eq!(net_a.b[0], net_b.b[0]);
        assert_eq!(net_a.w_out, net_b.w_out);
        assert_eq!(net_a.b_out, net_b.b_out);
        assert_ne!(net_a.w[1][1][0].to_bits(), net_b.w[1][1][0].to_bits());
    }

    /// Unit test (v4.2 Requirement 2): Hard k-WTA sparsity counts and binary-spike `{0, 1}` outputs.
    #[test]
    fn v4_2_hard_wta_k_sparsity_and_binary_spike_outputs() {
        let mut z = [0.0f32; HIDDEN_WIDTH];
        for (i, slot) in z.iter_mut().enumerate() {
            *slot = if i % 2 == 0 {
                (i as f32 + 1.0) * 0.1
            } else {
                -(i as f32 + 1.0) * 0.1
            };
        }

        for (dyn_mode, expected_k) in [
            (Dynamics::HardWtaK8Ste, 8usize),
            (Dynamics::HardWtaK4Ste, 4usize),
            (Dynamics::HardWtaK2Ste, 2usize),
            (Dynamics::HardWtaK1Ste, 1usize),
        ] {
            let (u, du) = apply_activation(&z, dyn_mode);
            let active = u.iter().filter(|&&v| v != 0.0).count();
            assert_eq!(active, expected_k, "wrong active count for {dyn_mode:?}");
            assert!(du.iter().all(|&d| d.is_finite() && d > 0.0 && d <= 1.0));
        }

        let (u_bin, du_bin) = apply_activation(&z, Dynamics::BinarySpikeSte);
        for (i, &val) in u_bin.iter().enumerate() {
            let expected = if z[i] > 0.0 { 1.0 } else { 0.0 };
            assert_eq!(val, expected);
        }
        assert!(du_bin.iter().all(|&d| d.is_finite() && d > 0.0 && d <= 1.0));
    }

    /// Unit test (v4.2): `dkp-pc-opcond-strict-local` passes D=6 on `smooth` and `binary-spike-ste`.
    #[test]
    fn v4_2_strict_local_and_binary_spike_pass_d6() {
        let budget = TrainBudget::protocol_default();
        for dynamics in [Dynamics::Smooth, Dynamics::BinarySpikeSte] {
            let (_, eval) = train_and_eval_cell(
                CreditArm::DkpPcOpcondStrictLocal,
                6,
                101,
                0.15,
                dynamics,
                budget,
            );
            assert!(
                eval.disjoint_acc >= D_STAR_FLOOR,
                "expected dkp-pc-opcond-strict-local to pass >= 0.650 at D=6 on {:?}, got {:.4}",
                dynamics,
                eval.disjoint_acc
            );
            assert!(eval.readout_audit_ok);
        }
    }
}
