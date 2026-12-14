//! Shared forward-mode eligibility kernel for rate-readout baseline modules.
//!
//! **GC1-exempt** (`*_baseline.rs`). Do not call from production learning paths.
//! Production code must use the online three-factor rule in `three_factor`.
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.**
//!
//! ## Reset Modes
//!
//! Rate-readout LIF models differ in whether a spike multiplicatively cuts the
//! membrane potential chain:
//!
//! - [`ResetMode::Hard`]: hard reset (`u <- V_RESET` on spike, as in `ShdArch`).
//!   The exact forward-mode derivative of the pre-reset membrane `u_i[t]` with
//!   respect to `Win[i, j]` is the reset-gated filtered presynaptic trace:
//!   ```text
//!   eps[i, j][t] = alpha * (1 - s[i][t - 1]) * eps[i, j][t - 1] + x[j][t]
//!   E[i, j]     += surr[i][t] * eps[i, j][t]
//!   ```
//!   For feed-forward hard-reset LIF with a rate readout `r_i = sum_t s_i[t]`,
//!   `g_r[i] * E[i, j]` is algebraically identical to reverse-mode SuperSpike
//!   BPTT (`ShdSuperSpikeCeiling`) without storing `[H * T]` membrane history.
//!
//! - [`ResetMode::SubtractiveOrSoft`]: subtractive reset (`u <- alpha * u + I - theta * s`,
//!   as in `MatchedArch`) or soft-spike leaky integration (`EpropReference`).
//!   Because the membrane leak is not multiplicatively zeroed by `s[i][t - 1]`,
//!   the presynaptic filter factors across postsynaptic units:
//!   ```text
//!   x_bar[j][t] = alpha * x_bar[j][t - 1] + x[j][t]
//!   E_in[i, j] += surr[i][t] * x_bar[j][t]
//!   ```
//!   and for recurrent connections (`MatchedLocal`):
//!   ```text
//!   s_bar[k][t] = alpha * s_bar[k][t - 1] + s[k][t - 1]   (t > 0)
//!   E_rec[i, k] += surr[i][t] * s_bar[k][t]
//!   ```

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

/// Membrane reset regime governing forward-mode eligibility accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetMode {
    /// Hard reset (`u <- V_RESET` on spike): per-synapse reset-gated trace
    /// `eps[i, j] = alpha * (1 - s_prev[i]) * eps[i, j] + x[j]`.
    Hard,
    /// Subtractive or soft reset: factored presynaptic trace
    /// `x_bar[j] = alpha * x_bar[j] + x[j]` (plus `s_bar[k]` when recurrent).
    SubtractiveOrSoft,
}

/// Reusable workspace for forward-mode rate-readout eligibility traces.
///
/// Pre-allocates `eps` (`H * N_in` in [`ResetMode::Hard`]) and `e_in` (`H * N_in`)
/// once so training loops do not perform per-example heap allocations of size
/// `H * N_in`.
#[derive(Clone, Debug)]
pub struct RateEligibilityWorkspace {
    mode: ResetMode,
    hidden: usize,
    n_in: usize,
    /// Per-synapse reset-gated filtered input `[H * N_in]` (used in `ResetMode::Hard`).
    eps: Vec<f32>,
    /// Factored filtered input `[N_in]` (used in `ResetMode::SubtractiveOrSoft`).
    x_bar: Vec<f32>,
    /// Accumulated input eligibility `E_in[H * N_in]`.
    e_in: Vec<f32>,
    /// Factored filtered recurrent spikes `[H]` (optional, `ResetMode::SubtractiveOrSoft`).
    s_bar: Vec<f32>,
    /// Accumulated recurrent eligibility `E_rec[H * H]` (optional).
    e_rec: Vec<f32>,
}

impl Default for RateEligibilityWorkspace {
    fn default() -> Self {
        Self {
            mode: ResetMode::Hard,
            hidden: 0,
            n_in: 0,
            eps: Vec::new(),
            x_bar: Vec::new(),
            e_in: Vec::new(),
            s_bar: Vec::new(),
            e_rec: Vec::new(),
        }
    }
}

impl RateEligibilityWorkspace {
    /// Allocate a workspace sized for `(hidden, n_in)` in the given [`ResetMode`].
    pub fn new(mode: ResetMode, hidden: usize, n_in: usize) -> Self {
        let mut ws = Self::default();
        ws.reset(mode, hidden, n_in);
        ws
    }

    /// Allocate a workspace sized for `(hidden, n_in)` with recurrent traces
    /// in [`ResetMode::SubtractiveOrSoft`].
    pub fn new_recurrent(hidden: usize, n_in: usize) -> Self {
        let mut ws = Self::default();
        ws.reset_recurrent(hidden, n_in);
        ws
    }

    /// Zero and (only if dimensions changed) resize buffers for a new example.
    pub fn reset(&mut self, mode: ResetMode, hidden: usize, n_in: usize) {
        self.mode = mode;
        self.hidden = hidden;
        self.n_in = n_in;
        let hw = hidden * n_in;
        resize_and_zero(&mut self.e_in, hw);
        match mode {
            ResetMode::Hard => {
                resize_and_zero(&mut self.eps, hw);
                self.x_bar.clear();
            }
            ResetMode::SubtractiveOrSoft => {
                resize_and_zero(&mut self.x_bar, n_in);
                self.eps.clear();
            }
        }
        self.s_bar.clear();
        self.e_rec.clear();
    }

    /// Zero and (only if dimensions changed) resize buffers for a recurrent
    /// [`ResetMode::SubtractiveOrSoft`] example.
    pub fn reset_recurrent(&mut self, hidden: usize, n_in: usize) {
        self.mode = ResetMode::SubtractiveOrSoft;
        self.hidden = hidden;
        self.n_in = n_in;
        let hw = hidden * n_in;
        let hh = hidden * hidden;
        resize_and_zero(&mut self.e_in, hw);
        resize_and_zero(&mut self.x_bar, n_in);
        resize_and_zero(&mut self.s_bar, hidden);
        resize_and_zero(&mut self.e_rec, hh);
        self.eps.clear();
    }

    /// Advance eligibility by one timestep `t`.
    ///
    /// - In [`ResetMode::Hard`], `s_prev` must be `Some(&[f32])` of length `hidden`
    ///   containing `s[i][t - 1]` (all `0.0` at `t = 0`).
    /// - In [`ResetMode::SubtractiveOrSoft`], `s_prev` is ignored.
    pub fn step(&mut self, alpha: f32, x: &[f32], surr: &[f32], s_prev: Option<&[f32]>) {
        debug_assert_eq!(x.len(), self.n_in);
        debug_assert_eq!(surr.len(), self.hidden);
        let h = self.hidden;
        let n_in = self.n_in;
        match self.mode {
            ResetMode::Hard => {
                let s_prev = s_prev.expect("ResetMode::Hard requires s_prev spikes");
                debug_assert_eq!(s_prev.len(), h);
                for i in 0..h {
                    let gate = alpha * (1.0 - s_prev[i]);
                    let surr_i = surr[i];
                    let row_start = i * n_in;
                    let row_eps = &mut self.eps[row_start..row_start + n_in];
                    let row_e = &mut self.e_in[row_start..row_start + n_in];
                    for j in 0..n_in {
                        let eps_val = gate * row_eps[j] + x[j];
                        row_eps[j] = eps_val;
                        row_e[j] += surr_i * eps_val;
                    }
                }
            }
            ResetMode::SubtractiveOrSoft => {
                for j in 0..n_in {
                    self.x_bar[j] = alpha * self.x_bar[j] + x[j];
                }
                for i in 0..h {
                    let surr_i = surr[i];
                    let row_start = i * n_in;
                    let row_e = &mut self.e_in[row_start..row_start + n_in];
                    for j in 0..n_in {
                        row_e[j] += surr_i * self.x_bar[j];
                    }
                }
            }
        }
    }

    /// Advance input and recurrent eligibility by one timestep `t` in
    /// [`ResetMode::SubtractiveOrSoft`].
    ///
    /// Pass `s_prev_rec = None` at `t = 0` and `Some(s[t - 1])` for `t > 0`.
    pub fn step_recurrent(
        &mut self,
        alpha: f32,
        x: &[f32],
        s_prev_rec: Option<&[f32]>,
        surr: &[f32],
    ) {
        debug_assert_eq!(self.mode, ResetMode::SubtractiveOrSoft);
        debug_assert_eq!(x.len(), self.n_in);
        debug_assert_eq!(surr.len(), self.hidden);
        let h = self.hidden;
        let n_in = self.n_in;

        for j in 0..n_in {
            self.x_bar[j] = alpha * self.x_bar[j] + x[j];
        }
        if let Some(s_prev) = s_prev_rec {
            debug_assert_eq!(s_prev.len(), h);
            for k in 0..h {
                self.s_bar[k] = alpha * self.s_bar[k] + s_prev[k];
            }
        } else {
            for k in 0..h {
                self.s_bar[k] *= alpha;
            }
        }

        for i in 0..h {
            let surr_i = surr[i];
            let in_row = &mut self.e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                in_row[j] += surr_i * self.x_bar[j];
            }
            let rec_row = &mut self.e_rec[i * h..(i + 1) * h];
            for k in 0..h {
                rec_row[k] += surr_i * self.s_bar[k];
            }
        }
    }

    /// Active reset mode.
    pub fn mode(&self) -> ResetMode {
        self.mode
    }

    /// Accumulated input eligibility `E_in[H * N_in]`.
    pub fn e_in(&self) -> &[f32] {
        &self.e_in
    }

    /// Accumulated recurrent eligibility `E_rec[H * H]`.
    pub fn e_rec(&self) -> &[f32] {
        &self.e_rec
    }

    /// Current per-synapse reset-gated trace `eps[H * N_in]` (`ResetMode::Hard`).
    pub fn eps(&self) -> &[f32] {
        &self.eps
    }

    /// Current factored presynaptic trace `x_bar[N_in]` (`ResetMode::SubtractiveOrSoft`).
    pub fn x_bar(&self) -> &[f32] {
        &self.x_bar
    }

    /// Exact byte size of the `eps` buffer (`H * N_in * 4` in `ResetMode::Hard`).
    pub fn eps_bytes(&self) -> usize {
        self.eps.len() * std::mem::size_of::<f32>()
    }

    /// Total resident byte size across all active buffers in this workspace.
    pub fn workspace_bytes(&self) -> usize {
        (self.eps.len() + self.x_bar.len() + self.e_in.len() + self.s_bar.len() + self.e_rec.len())
            * std::mem::size_of::<f32>()
    }
}

#[inline]
fn resize_and_zero(buf: &mut Vec<f32>, len: usize) {
    if buf.len() != len {
        buf.resize(len, 0.0);
    }
    buf.fill(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_forbids_production_use() {
        let src = include_str!("rate_eligibility_baseline.rs");
        assert!(src.contains("MUST NEVER BE THE PRODUCTION LEARNER"));
        assert!(src.contains("GC1-exempt") || src.contains("GC1 exempt"));
    }

    #[test]
    fn hard_reset_cuts_presynaptic_trace_on_spike() {
        let alpha = 0.8f32;
        let mut ws = RateEligibilityWorkspace::new(ResetMode::Hard, 2, 2);

        // t = 0: x = [1, 0], s_prev = [0, 0], surr = [0.5, 0.25]
        ws.step(alpha, &[1.0, 0.0], &[0.5, 0.25], Some(&[0.0, 0.0]));
        assert_eq!(ws.eps(), &[1.0, 0.0, 1.0, 0.0]);

        // t = 1: neuron 0 spiked at t=0 (s_prev = [1, 0]), x = [0, 1], surr = [0.4, 0.6]
        // Neuron 0's eps[0, 0] is cut to 0; neuron 1's eps[1, 0] decays to alpha * 1.0 = 0.8.
        ws.step(alpha, &[0.0, 1.0], &[0.4, 0.6], Some(&[1.0, 0.0]));
        assert!((ws.eps()[0] - 0.0).abs() < 1e-6);
        assert!((ws.eps()[1] - 1.0).abs() < 1e-6);
        assert!((ws.eps()[2] - 0.8).abs() < 1e-6);
        assert!((ws.eps()[3] - 1.0).abs() < 1e-6);

        // E[0, 0] = 0.5 * 1.0 + 0.4 * 0.0 = 0.5
        // E[0, 1] = 0.5 * 0.0 + 0.4 * 1.0 = 0.4
        // E[1, 0] = 0.25 * 1.0 + 0.6 * 0.8 = 0.73
        // E[1, 1] = 0.25 * 0.0 + 0.6 * 1.0 = 0.6
        assert!((ws.e_in()[0] - 0.5).abs() < 1e-6);
        assert!((ws.e_in()[1] - 0.4).abs() < 1e-6);
        assert!((ws.e_in()[2] - 0.73).abs() < 1e-6);
        assert!((ws.e_in()[3] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn subtractive_or_soft_preserves_early_spike_credit_across_t100() {
        let alpha = (-1.0f32 / 10.0).exp();
        let mut ws = RateEligibilityWorkspace::new(ResetMode::SubtractiveOrSoft, 1, 1);
        // Single input spike at t = 0, constant surrogate = 1.0 across T = 100.
        for t in 0..100 {
            let x = if t == 0 { [1.0f32] } else { [0.0f32] };
            ws.step(alpha, &x, &[1.0], None);
        }
        // Exact geometric sum: sum_{t=0}^{99} alpha^t = (1 - alpha^100) / (1 - alpha)
        let expected = (1.0 - alpha.powi(100)) / (1.0 - alpha);
        assert!(
            (ws.e_in()[0] - expected).abs() < 1e-4,
            "got {}, expected {expected}",
            ws.e_in()[0]
        );
        // Compare against legacy decaying trace `e = alpha * e + surr * x`:
        // at t=99 it would have decayed to alpha^99 (~5e-5), losing >18,000x credit!
        let legacy = alpha.powi(99);
        assert!(ws.e_in()[0] / legacy > 18_000.0);
    }

    #[test]
    fn workspace_reuse_is_bit_identical_and_avoids_reallocation() {
        let mut ws = RateEligibilityWorkspace::new(ResetMode::Hard, 128, 700);
        assert_eq!(ws.eps_bytes(), 128 * 700 * 4);
        assert_eq!(ws.eps_bytes(), 358_400);
        let eps_ptr = ws.eps.as_ptr();
        let e_in_ptr = ws.e_in.as_ptr();

        let x = vec![0.25f32; 700];
        let surr = vec![0.5f32; 128];
        let s_prev = vec![0.0f32; 128];

        ws.step(0.9, &x, &surr, Some(&s_prev));
        let first_bits: Vec<u32> = ws.e_in().iter().map(|v| v.to_bits()).collect();

        ws.reset(ResetMode::Hard, 128, 700);
        assert_eq!(ws.eps.as_ptr(), eps_ptr, "eps buffer must be reused");
        assert_eq!(ws.e_in.as_ptr(), e_in_ptr, "e_in buffer must be reused");

        ws.step(0.9, &x, &surr, Some(&s_prev));
        let second_bits: Vec<u32> = ws.e_in().iter().map(|v| v.to_bits()).collect();
        assert_eq!(first_bits, second_bits);
    }
}
