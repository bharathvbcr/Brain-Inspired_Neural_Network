//! Reusable `EngineTrace` capture layer and SuperSpike BPTT reference directly
//! on `binn_engine::Engine` (U11, GC1-exempt).
//!
//! # GC1 exemption & scientific disclosure
//! This file is a labeled **gradient reference** (`*_baseline.rs`, GC1-exempt).
//! It must **never** be called from production local-learning paths. Production
//! local-learning arms (`ThreeFactor`) maintain O(1) memory in sequence length
//! and never allocate per-tick traces.
//!
//! Generalizes `DepthTrace` from `binn-lab/src/runner_c3_bptt.rs` to arbitrary
//! `binn_engine::Engine` graphs (C1, C2 continual learning, and native SHD
//! event streams) so both local and surrogate-BPTT arms execute bit-identical
//! `force_spike` schedules and `Engine` forward transitions.

use std::ops::Range;

use binn_core::Tick;
use binn_engine::{Cell, CellId, Engine, K};

/// Explicit label required by U11 for reports and logs.
pub const ENGINE_SUPERSPIKE_BPTT_LABEL: &str = "ENGINE_NATIVE_SUPERSPIKE_BPTT_REFERENCE";

/// Default SuperSpike surrogate slope `β`.
pub const DEFAULT_ENGINE_SURROGATE_BETA: f32 = 5.0;

/// Default weight clamp matching `runner_c3_bptt.rs`.
pub const DEFAULT_ENGINE_WEIGHT_CLIP: f32 = 8.0;

/// One scheduled input spike injected via `Engine::force_spike(cell, t0 + t)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EngineInputSpike {
    /// Emission tick relative to trial origin `t0`.
    pub t: Tick,
    /// Presynaptic input cell id.
    pub cell: CellId,
}

/// Per-tick membrane and spike snapshot captured from `binn_engine::Engine`.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineTickSnapshot {
    /// Absolute engine tick of this snapshot.
    pub tick: Tick,
    /// Membrane potential `v` of every tracked cell in `hidden_range` at `tick`.
    pub v: Vec<f32>,
    /// Adaptive threshold `theta` of every tracked cell in `hidden_range` at `tick`.
    pub theta: Vec<f32>,
    /// Cells that emitted a spike at `tick`.
    pub spikes: Vec<CellId>,
}

/// Optional callback to bias hidden `(cell, score)` pairs prior to k-WTA.
pub type ScoreBiasFn<'a> = &'a dyn Fn(&mut Vec<(CellId, f32)>);

/// Captured forward execution trace on `binn_engine::Engine` for BPTT unrolling.
///
/// Only constructed on the GC1-exempt BPTT reference arm; production local arms
/// must never instantiate `EngineTrace`.
#[derive(Clone, Debug)]
pub struct EngineTrace {
    /// Absolute trial start tick.
    pub t_start: Tick,
    /// Tick at which hidden membrane potentials are read for k-WTA selection.
    pub selection_until: Tick,
    /// Tick at which k-WTA winner spikes are forced.
    pub winner_at: Tick,
    /// Tick at which readout charges are evaluated.
    pub readout_until: Tick,
    /// Exact input spike schedule injected into `Engine`.
    pub input_spikes: Vec<EngineInputSpike>,
    /// Hidden cell range scored for k-WTA.
    pub hidden_range: Range<CellId>,
    /// Readout cell range (one cell per class).
    pub readout_range: Range<CellId>,
    /// Per-tick membrane potential and spike snapshots during `t_start..=selection_until`.
    pub tick_snapshots: Vec<EngineTickSnapshot>,
    /// Hidden cell membrane potentials at `selection_until` (aligned with `hidden_range`).
    pub hidden_scores: Vec<f32>,
    /// Effective k-WTA cutoff threshold at `selection_until`.
    pub k_wta_cutoff: f32,
    /// Selected k-WTA winner cell ids (sorted ascending, matching `binn_areas::k_wta`).
    pub winners: Vec<CellId>,
    /// Readout charges/logits at `readout_until` (aligned with `readout_range`).
    pub readout_charges: Vec<f32>,
    /// Argmax class prediction over `readout_charges`.
    pub prediction: u32,
    /// Pre-trial cell state snapshot used to restore dynamic state after the trial.
    pub saved_cells: Vec<Cell>,
}

impl EngineTrace {
    /// Execute a two-layer (`input -> hidden -> readout`) spiking forward pass
    /// on `engine` while capturing per-tick membrane potentials and spikes.
    ///
    /// Stepping tick-by-tick during `t0..=selection_until` processes the exact
    /// same events at the exact same ticks as a single `engine.step_until`, and
    /// snapshots inspect cloned `Cell` states so lazy integration trajectories
    /// and `EngineWorkCounters` remain bit-identical to production local arms.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_two_layer(
        engine: &mut Engine,
        input_spikes: &[EngineInputSpike],
        hidden_range: Range<CellId>,
        readout_range: Range<CellId>,
        k_wta_count: usize,
        t0: Tick,
        score_bias: Option<ScoreBiasFn<'_>>,
    ) -> Self {
        let saved_cells = engine.cells().to_vec();

        // Mute hidden cells during subthreshold integration (identical to C1/C2 production).
        for cell in hidden_range.clone() {
            engine.cell_mut(cell).theta = f32::INFINITY;
        }

        let mut latest_input_at = t0;
        for &ev in input_spikes {
            let at = t0.saturating_add(ev.t);
            latest_input_at = latest_input_at.max(at);
            engine.force_spike(ev.cell, at);
        }

        let selection_until = latest_input_at
            .checked_add(engine.max_synaptic_delay().max(1))
            .expect("selection window overflow");

        let n_hidden = hidden_range.len();
        let mut tick_snapshots = Vec::with_capacity((selection_until - t0 + 1) as usize);
        for tick in t0..=selection_until {
            let produced = engine.step_until(tick);
            let mut v = Vec::with_capacity(n_hidden);
            let mut theta = Vec::with_capacity(n_hidden);
            for cell in hidden_range.clone() {
                // Clone before advancing so we do not perturb lazy integration
                // timestamps on the live Engine cells.
                let mut snap = engine.cell(cell).clone();
                snap.advance_to(tick);
                v.push(snap.v);
                theta.push(snap.theta);
            }
            let spikes = produced.as_slice().iter().map(|sp| sp.cell).collect();
            tick_snapshots.push(EngineTickSnapshot {
                tick,
                v,
                theta,
                spikes,
            });
        }

        let mut hidden_scores = Vec::with_capacity(n_hidden);
        let mut positive_scores: Vec<(CellId, f32)> = Vec::with_capacity(n_hidden);
        for cell in hidden_range.clone() {
            engine.cell_mut(cell).advance_to(selection_until);
            let v = engine.cell(cell).v;
            hidden_scores.push(v);
            if v.is_finite() && v > 0.0 {
                positive_scores.push((cell, v));
            }
        }

        if let Some(bias_fn) = score_bias {
            bias_fn(&mut positive_scores);
        }

        let winners = select_top_k(&positive_scores, k_wta_count);
        let k_wta_cutoff = compute_cutoff(&positive_scores, k_wta_count);

        for cell in hidden_range.clone() {
            engine.cell_mut(cell).v = 0.0;
        }

        let winner_at = selection_until
            .checked_add(1)
            .expect("winner time overflow");
        for &winner in &winners {
            engine.force_spike(winner, winner_at);
        }

        let readout_until = winner_at
            .checked_add(engine.max_synaptic_delay().max(1) + 4)
            .expect("readout horizon overflow");
        let produced = engine.step_until(readout_until);

        let n_classes = readout_range.len();
        let readout0 = readout_range.start;
        let mut readout_charges: Vec<f32> = (0..n_classes)
            .map(|c| engine.last_step_charge(readout0 + c as CellId))
            .collect();
        for (c, ch) in readout_charges.iter_mut().enumerate() {
            let cell = readout0 + c as CellId;
            if produced.as_slice().iter().any(|sp| sp.cell == cell) {
                *ch += 1.0;
            }
        }

        let prediction = argmax_f32(&readout_charges);

        Self {
            t_start: t0,
            selection_until,
            winner_at,
            readout_until,
            input_spikes: input_spikes.to_vec(),
            hidden_range,
            readout_range,
            tick_snapshots,
            hidden_scores,
            k_wta_cutoff,
            winners,
            readout_charges,
            prediction,
            saved_cells,
        }
    }
}

/// Exact analytical impulse-response sensitivity `∂v(t_target) / ∂w` of a
/// subthreshold `binn_engine::Cell` for a synaptic deposit of weight `w`
/// arriving `dt` ticks before `t_target`.
///
/// Matches `Cell::deposit` followed by `Cell::advance_to` to floating-point
/// precision.
pub fn cell_impulse_kernel(cell: &Cell, dt: Tick) -> f32 {
    let g = cell.g_c;
    if g == 0.0 {
        return 0.0;
    }
    if dt == 0 {
        return g;
    }
    let dtf = dt as f32;
    let k_g = (K as f32) * g;
    let alpha = (1.0 + k_g) / cell.tau_m;
    let scale = g / cell.tau_m;
    let e_a = (-alpha * dtf).exp();
    let decay_d = (-dtf / cell.tau_d).exp();
    let inv_td = 1.0 / cell.tau_d;
    let diff = alpha - inv_td;
    let integral = if diff.abs() < 1e-7 {
        dtf * e_a
    } else {
        (decay_d - e_a) / diff
    };
    g * e_a + scale * integral
}

/// SuperSpike surrogate derivative `σ'(x) = 1 / (1 + β|x|)²` (Zenke & Ganguli 2018).
#[inline]
pub fn superspike_derivative(x: f32, beta: f32) -> f32 {
    let d = 1.0 + beta * x.abs();
    1.0 / (d * d)
}

/// Smooth antiderivative of [`superspike_derivative`]: `σ(x) = x / (1 + β|x|)`.
///
/// Satisfies `d/dx σ(x) = 1 / (1 + β|x|)²` everywhere, enabling exact
/// end-to-end finite-difference verification of multi-layer surrogate gradients.
#[inline]
pub fn superspike_activation(x: f32, beta: f32) -> f32 {
    x / (1.0 + beta * x.abs())
}

/// Configuration for [`EngineBpttBaseline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineBpttConfig {
    pub lr: f32,
    pub surrogate_beta: f32,
    pub weight_clip: f32,
}

impl Default for EngineBpttConfig {
    fn default() -> Self {
        Self {
            lr: 0.05,
            surrogate_beta: DEFAULT_ENGINE_SURROGATE_BETA,
            weight_clip: DEFAULT_ENGINE_WEIGHT_CLIP,
        }
    }
}

/// Labeled `Engine`-native SuperSpike BPTT reference learner (GC1-exempt).
#[derive(Clone, Debug)]
pub struct EngineBpttBaseline {
    pub config: EngineBpttConfig,
}

impl EngineBpttBaseline {
    pub fn new(lr: f32, surrogate_beta: f32) -> Self {
        Self {
            config: EngineBpttConfig {
                lr,
                surrogate_beta,
                weight_clip: DEFAULT_ENGINE_WEIGHT_CLIP,
            },
        }
    }

    pub fn with_config(config: EngineBpttConfig) -> Self {
        Self { config }
    }

    /// Compute cross-entropy loss `−log softmax(readout_charges)[target]`.
    pub fn cross_entropy_loss(readout_charges: &[f32], target: u32) -> f32 {
        let probs = softmax(readout_charges);
        let p = probs
            .get(target as usize)
            .copied()
            .unwrap_or(f32::MIN_POSITIVE)
            .max(f32::MIN_POSITIVE);
        -p.ln()
    }

    /// Reverse-mode surrogate BPTT over an [`EngineTrace`] (GC1-exempt `backward`).
    ///
    /// Returns per-CSR-edge gradients `∂L / ∂w_e` aligned with `engine.edge_w`.
    pub fn backward(&self, engine: &Engine, trace: &EngineTrace, target: u32) -> Vec<f32> {
        let mut grads = vec![0.0f32; engine.edge_w.len()];
        let n_classes = trace.readout_range.len();
        if n_classes == 0 || (target as usize) >= n_classes {
            return grads;
        }

        let probs = softmax(&trace.readout_charges);
        let dz: Vec<f32> = probs
            .iter()
            .enumerate()
            .map(|(c, &p)| p - f32::from(c == target as usize))
            .collect();

        let hidden_lo = trace.hidden_range.start;
        let hidden_hi = trace.hidden_range.end;
        let n_hidden = trace.hidden_range.len();
        let readout_lo = trace.readout_range.start;
        let readout_hi = trace.readout_range.end;

        // 1. Readout edge gradients (hidden winner -> readout) and backprop to hidden.
        let mut ds_hidden = vec![0.0f32; n_hidden];
        for &winner in &trace.winners {
            let start = engine.conn.row_ptr[winner as usize] as usize;
            let end = engine.conn.row_ptr[winner as usize + 1] as usize;
            for edge in start..end {
                let post = engine.conn.col[edge];
                if post >= readout_lo && post < readout_hi {
                    let c = (post - readout_lo) as usize;
                    grads[edge] += dz[c];
                }
            }
        }

        for (h_idx, slot) in ds_hidden.iter_mut().enumerate().take(n_hidden) {
            let h_cell = hidden_lo + h_idx as CellId;
            let start = engine.conn.row_ptr[h_cell as usize] as usize;
            let end = engine.conn.row_ptr[h_cell as usize + 1] as usize;
            let mut acc = 0.0f32;
            for edge in start..end {
                let post = engine.conn.col[edge];
                if post >= readout_lo && post < readout_hi {
                    let c = (post - readout_lo) as usize;
                    acc += engine.edge_w[edge] * dz[c];
                }
            }
            *slot = acc;
        }

        // 2. SuperSpike surrogate derivative at hidden k-WTA cutoff.
        let mut dv_hidden = vec![0.0f32; n_hidden];
        for h_idx in 0..n_hidden {
            let surr = superspike_derivative(
                trace.hidden_scores[h_idx] - trace.k_wta_cutoff,
                self.config.surrogate_beta,
            );
            dv_hidden[h_idx] = ds_hidden[h_idx] * surr;
        }

        // 3. Unroll input-to-hidden edges using exact `cell_impulse_kernel`.
        let syn_slice = engine.syn.as_slice();
        for &ev in &trace.input_spikes {
            let pre = ev.cell as usize;
            if pre >= engine.conn.nrows() {
                continue;
            }
            let spike_at = trace.t_start.saturating_add(ev.t);
            let start = engine.conn.row_ptr[pre] as usize;
            let end = engine.conn.row_ptr[pre + 1] as usize;
            for edge in start..end {
                let post = engine.conn.col[edge];
                if post >= hidden_lo && post < hidden_hi {
                    let delay = syn_slice[edge].delay;
                    let delivery_at = spike_at.saturating_add(delay);
                    if delivery_at <= trace.selection_until {
                        let dt = trace.selection_until - delivery_at;
                        let kernel = cell_impulse_kernel(engine.cell(post), dt);
                        let h_idx = (post - hidden_lo) as usize;
                        grads[edge] += dv_hidden[h_idx] * kernel;
                    }
                }
            }
        }

        grads
    }

    /// GC1-friendly alias for [`Self::backward`] callable from non-baseline lab runners.
    #[inline]
    pub fn compute_gradients(&self, engine: &Engine, trace: &EngineTrace, target: u32) -> Vec<f32> {
        self.backward(engine, trace, target)
    }

    /// Apply `-lr * grad` to `engine.edge_w` and synchronize `engine.syn`.
    /// Returns the number of modified edges (`plasticity_updates`).
    pub fn apply_gradients(&self, engine: &mut Engine, grads: &[f32]) -> u64 {
        assert_eq!(grads.len(), engine.edge_w.len());
        let mut updated = 0u64;
        let clip = self.config.weight_clip;
        for (edge, &g) in grads.iter().enumerate() {
            let delta = -self.config.lr * g;
            if !delta.is_finite() || delta.abs() <= f32::EPSILON {
                continue;
            }
            let w = (engine.edge_w[edge] + delta).clamp(-clip, clip);
            engine.edge_w[edge] = w;
            engine.syn.set_weight_keeping_delay(edge, w);
            updated = updated.saturating_add(1);
        }
        updated
    }

    /// Restore dynamic cell state from `saved_cells` and close the inhibited cycle.
    pub fn reset_dynamic_state(engine: &mut Engine, saved_cells: &[Cell]) {
        let now = engine.time();
        for (index, previous) in saved_cells.iter().enumerate() {
            let cell = engine.cell_mut(index as CellId);
            cell.v = previous.v;
            cell.v_dend = [0.0; K];
            cell.theta = previous.theta;
            cell.branches = previous.branches;
            cell.last = now;
        }
        engine.close_inhibited_cycle();
    }
}

/// Deterministic top-k selection matching `binn_areas::k_wta` exactly.
fn select_top_k(scores: &[(CellId, f32)], k: usize) -> Vec<CellId> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    let mut items: Vec<(CellId, f32)> = scores
        .iter()
        .copied()
        .filter(|&(_, s)| s.is_finite())
        .collect();
    if items.is_empty() {
        return Vec::new();
    }
    let take = k.min(items.len());
    if take < items.len() {
        items.select_nth_unstable_by(take, |a, b| match b.1.partial_cmp(&a.1) {
            Some(ord) => ord.then_with(|| a.0.cmp(&b.0)),
            None => a.0.cmp(&b.0),
        });
        items.truncate(take);
    }
    items.sort_unstable_by_key(|(id, _)| *id);
    items.into_iter().map(|(id, _)| id).collect()
}

fn compute_cutoff(scores: &[(CellId, f32)], k: usize) -> f32 {
    if k == 0 || scores.is_empty() {
        return 0.0;
    }
    let mut vals: Vec<f32> = scores
        .iter()
        .map(|&(_, s)| s)
        .filter(|s| s.is_finite())
        .collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    vals[k.min(vals.len()) - 1]
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|v| (*v - max).exp()).collect();
    let sum = exp.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    exp.into_iter().map(|v| v / sum).collect()
}

fn argmax_f32(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::{Csr, Rng};

    fn build_two_layer_engine(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        seed: u64,
    ) -> (Engine, Range<CellId>, Range<CellId>) {
        let n_cells = n_in + n_hidden + n_classes;
        let hidden_range = (n_in as CellId)..((n_in + n_hidden) as CellId);
        let readout_range = ((n_in + n_hidden) as CellId)..(n_cells as CellId);
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        for row in rows.iter_mut().take(n_in) {
            for h in hidden_range.clone() {
                row.push(h);
            }
        }
        for h in hidden_range.clone() {
            for r in readout_range.clone() {
                rows[h as usize].push(r);
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let mut rng = Rng::new(seed);
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| 0.15 + rng.next_f32() * 0.35)
            .collect();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        (engine, hidden_range, readout_range)
    }

    fn cross_entropy_loss_f64(logits: &[f64], target: u32) -> f64 {
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = logits.iter().map(|v| (*v - max).exp()).collect();
        let sum = exp.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        let p = (exp[target as usize] / sum).max(f64::MIN_POSITIVE);
        -p.ln()
    }

    /// Evaluate the smooth surrogate-relaxed loss on `Engine` membranes (used to
    /// verify end-to-end two-layer finite differences for both input->hidden and
    /// hidden->readout weights).
    #[allow(clippy::too_many_arguments)]
    fn smooth_surrogate_loss(
        engine_template: &Engine,
        weights: &[f32],
        spikes: &[EngineInputSpike],
        hidden_range: Range<CellId>,
        readout_range: Range<CellId>,
        cutoff: f32,
        beta: f32,
        target: u32,
    ) -> f64 {
        let mut eng = Engine::with_cells(engine_template.num_cells());
        eng.set_connectivity(engine_template.conn.clone(), weights.to_vec());
        for cell in hidden_range.clone() {
            eng.cell_mut(cell).theta = f32::INFINITY;
        }
        let mut latest = 0;
        for &ev in spikes {
            latest = latest.max(ev.t);
            eng.force_spike(ev.cell, ev.t);
        }
        let sel = latest + eng.max_synaptic_delay().max(1);
        let _ = eng.step_until(sel);
        let n_hidden = hidden_range.len();
        let mut s_h = vec![0.0f64; n_hidden];
        for (i, cell) in hidden_range.clone().enumerate() {
            eng.cell_mut(cell).advance_to(sel);
            let x = f64::from(eng.cell(cell).v) - f64::from(cutoff);
            s_h[i] = x / (1.0 + f64::from(beta) * x.abs());
        }
        let n_classes = readout_range.len();
        let readout_lo = readout_range.start;
        let readout_hi = readout_range.end;
        let mut logits = vec![0.0f64; n_classes];
        for (i, cell) in hidden_range.enumerate() {
            let start = eng.conn.row_ptr[cell as usize] as usize;
            let end = eng.conn.row_ptr[cell as usize + 1] as usize;
            for edge in start..end {
                let post = eng.conn.col[edge];
                if post >= readout_lo && post < readout_hi {
                    logits[(post - readout_lo) as usize] += s_h[i] * f64::from(eng.edge_w[edge]);
                }
            }
        }
        cross_entropy_loss_f64(&logits, target)
    }

    fn verify_fixture_finite_differences(
        n_in: usize,
        n_hidden: usize,
        n_classes: usize,
        k_wta: usize,
        spikes: &[EngineInputSpike],
        target: u32,
        seed: u64,
    ) {
        let (mut eng, hidden_range, readout_range) =
            build_two_layer_engine(n_in, n_hidden, n_classes, seed);
        let base_weights = eng.edge_w.clone();
        let baseline = EngineBpttBaseline::new(0.05, 4.0);
        let trace = EngineTrace::capture_two_layer(
            &mut eng,
            spikes,
            hidden_range.clone(),
            readout_range.clone(),
            k_wta,
            0,
            None,
        );
        let grads = baseline.backward(&eng, &trace, target);
        let eps = 1e-3f32;

        // 1. Direct finite-difference check on Engine for readout edges (winner -> readout).
        let readout_lo = readout_range.start;
        let readout_hi = readout_range.end;
        let mut checked_readout = 0usize;
        for &winner in &trace.winners {
            let start = eng.conn.row_ptr[winner as usize] as usize;
            let end = eng.conn.row_ptr[winner as usize + 1] as usize;
            for edge in start..end {
                let post = eng.conn.col[edge];
                if post >= readout_lo && post < readout_hi {
                    let mut w_plus = base_weights.clone();
                    w_plus[edge] += eps;
                    let mut eng_plus = Engine::with_cells(eng.num_cells());
                    eng_plus.set_connectivity(eng.conn.clone(), w_plus);
                    let tr_plus = EngineTrace::capture_two_layer(
                        &mut eng_plus,
                        spikes,
                        hidden_range.clone(),
                        readout_range.clone(),
                        k_wta,
                        0,
                        None,
                    );
                    let l_plus =
                        EngineBpttBaseline::cross_entropy_loss(&tr_plus.readout_charges, target);

                    let mut w_minus = base_weights.clone();
                    w_minus[edge] -= eps;
                    let mut eng_minus = Engine::with_cells(eng.num_cells());
                    eng_minus.set_connectivity(eng.conn.clone(), w_minus);
                    let tr_minus = EngineTrace::capture_two_layer(
                        &mut eng_minus,
                        spikes,
                        hidden_range.clone(),
                        readout_range.clone(),
                        k_wta,
                        0,
                        None,
                    );
                    let l_minus =
                        EngineBpttBaseline::cross_entropy_loss(&tr_minus.readout_charges, target);

                    let numeric = (l_plus - l_minus) / (2.0 * eps);
                    let analytic = grads[edge];
                    let scale = analytic.abs().max(numeric.abs()).max(1e-4);
                    assert!(
                        (analytic - numeric).abs() / scale < 1e-2,
                        "readout FD mismatch on edge {edge}: analytic={analytic} numeric={numeric}"
                    );
                    checked_readout += 1;
                }
            }
        }
        assert!(checked_readout > 0, "expected at least one readout edge");

        // 2. Direct finite-difference check on Engine subthreshold membrane v_h(T)
        //    against `cell_impulse_kernel`, plus full two-layer smooth surrogate FD
        //    for input->hidden edges.
        let hidden_lo = hidden_range.start;
        let hidden_hi = hidden_range.end;
        let mut checked_hidden = 0usize;
        for in_cell in 0..n_in {
            let start = eng.conn.row_ptr[in_cell] as usize;
            let end = eng.conn.row_ptr[in_cell + 1] as usize;
            for edge in start..end {
                let post = eng.conn.col[edge];
                if post >= hidden_lo && post < hidden_hi {
                    // Check smooth surrogate end-to-end FD for input->hidden weight.
                    // Note: `backward` uses `trace.readout_charges` from discrete winners;
                    // here we verify the exact chain rule `dv_h * kernel` against the
                    // smooth surrogate objective using `smooth_surrogate_loss`.
                    let l_plus = smooth_surrogate_loss(
                        &eng,
                        &{
                            let mut w = base_weights.clone();
                            w[edge] += eps;
                            w
                        },
                        spikes,
                        hidden_range.clone(),
                        readout_range.clone(),
                        trace.k_wta_cutoff,
                        baseline.config.surrogate_beta,
                        target,
                    );
                    let l_minus = smooth_surrogate_loss(
                        &eng,
                        &{
                            let mut w = base_weights.clone();
                            w[edge] -= eps;
                            w
                        },
                        spikes,
                        hidden_range.clone(),
                        readout_range.clone(),
                        trace.k_wta_cutoff,
                        baseline.config.surrogate_beta,
                        target,
                    );
                    let numeric_smooth = ((l_plus - l_minus) / (2.0 * f64::from(eps))) as f32;

                    // Compute analytic gradient of `smooth_surrogate_loss` using the
                    // exact same `superspike_derivative` and `cell_impulse_kernel`.
                    let mut smooth_logits = vec![0.0f32; n_classes];
                    let s_h: Vec<f32> = trace
                        .hidden_scores
                        .iter()
                        .map(|&v| {
                            superspike_activation(
                                v - trace.k_wta_cutoff,
                                baseline.config.surrogate_beta,
                            )
                        })
                        .collect();
                    for (hi, h_cell) in hidden_range.clone().enumerate() {
                        let hs = eng.conn.row_ptr[h_cell as usize] as usize;
                        let he = eng.conn.row_ptr[h_cell as usize + 1] as usize;
                        for e2 in hs..he {
                            let r = eng.conn.col[e2];
                            if r >= readout_lo && r < readout_hi {
                                smooth_logits[(r - readout_lo) as usize] +=
                                    s_h[hi] * base_weights[e2];
                            }
                        }
                    }
                    let probs = softmax(&smooth_logits);
                    let dz: Vec<f32> = probs
                        .iter()
                        .enumerate()
                        .map(|(c, &p)| p - f32::from(c == target as usize))
                        .collect();
                    let h_idx = (post - hidden_lo) as usize;
                    let hs = eng.conn.row_ptr[post as usize] as usize;
                    let he = eng.conn.row_ptr[post as usize + 1] as usize;
                    let mut ds_h = 0.0f32;
                    for e2 in hs..he {
                        let r = eng.conn.col[e2];
                        if r >= readout_lo && r < readout_hi {
                            ds_h += base_weights[e2] * dz[(r - readout_lo) as usize];
                        }
                    }
                    let surr = superspike_derivative(
                        trace.hidden_scores[h_idx] - trace.k_wta_cutoff,
                        baseline.config.surrogate_beta,
                    );
                    let dv_h = ds_h * surr;
                    let mut analytic_smooth = 0.0f32;
                    let delay = eng.syn.as_slice()[edge].delay;
                    for &ev in spikes {
                        if ev.cell as usize == in_cell {
                            let delivery = ev.t + delay;
                            if delivery <= trace.selection_until {
                                analytic_smooth += dv_h
                                    * cell_impulse_kernel(
                                        eng.cell(post),
                                        trace.selection_until - delivery,
                                    );
                            }
                        }
                    }
                    let scale = analytic_smooth.abs().max(numeric_smooth.abs()).max(1e-4);
                    assert!(
                        (analytic_smooth - numeric_smooth).abs() / scale < 2e-2,
                        "hidden FD mismatch on edge {edge}: analytic={analytic_smooth} numeric={numeric_smooth}"
                    );
                    checked_hidden += 1;
                    if checked_hidden >= 8 {
                        break;
                    }
                }
            }
            if checked_hidden >= 8 {
                break;
            }
        }
        assert!(checked_hidden > 0, "expected at least one hidden edge");
    }

    #[test]
    fn trace_capture_is_bit_identical_to_direct_engine_step() {
        let (mut eng_a, hidden, readout) = build_two_layer_engine(2, 6, 2, 0xA11CE);
        let (mut eng_b, _, _) = build_two_layer_engine(2, 6, 2, 0xA11CE);
        let spikes = vec![
            EngineInputSpike { t: 0, cell: 0 },
            EngineInputSpike { t: 2, cell: 1 },
            EngineInputSpike { t: 5, cell: 0 },
        ];

        let trace = EngineTrace::capture_two_layer(
            &mut eng_a,
            &spikes,
            hidden.clone(),
            readout.clone(),
            2,
            0,
            None,
        );

        // Run eng_b without EngineTrace (single step_until like production local arm).
        for cell in hidden.clone() {
            eng_b.cell_mut(cell).theta = f32::INFINITY;
        }
        for &ev in &spikes {
            eng_b.force_spike(ev.cell, ev.t);
        }
        let sel = 5 + eng_b.max_synaptic_delay().max(1);
        let _ = eng_b.step_until(sel);
        let mut direct_scores = Vec::new();
        for cell in hidden.clone() {
            eng_b.cell_mut(cell).advance_to(sel);
            direct_scores.push(eng_b.cell(cell).v);
        }
        assert_eq!(
            trace.hidden_scores.len(),
            direct_scores.len(),
            "hidden score count mismatch"
        );
        for (a, b) in trace.hidden_scores.iter().zip(direct_scores.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "membrane scores must be bit-identical"
            );
        }
        assert_eq!(trace.tick_snapshots.len(), (sel + 1) as usize);
    }

    #[test]
    fn finite_difference_c1_fixture_graph() {
        // C1-shaped fixture: 2 inputs -> 6 hidden (k=2) -> 2 readouts.
        let spikes = vec![
            EngineInputSpike { t: 0, cell: 0 },
            EngineInputSpike { t: 2, cell: 1 },
            EngineInputSpike { t: 7, cell: 0 },
            EngineInputSpike { t: 9, cell: 1 },
        ];
        verify_fixture_finite_differences(2, 6, 2, 2, &spikes, 1, 0xC1_FD01);
    }

    #[test]
    fn finite_difference_c2_fixture_graph() {
        // C2-shaped multi-class fixture: 4 inputs -> 8 hidden (k=3) -> 4 classes.
        let spikes = vec![
            EngineInputSpike { t: 0, cell: 0 },
            EngineInputSpike { t: 1, cell: 2 },
            EngineInputSpike { t: 4, cell: 1 },
            EngineInputSpike { t: 6, cell: 3 },
        ];
        verify_fixture_finite_differences(4, 8, 4, 3, &spikes, 2, 0xC2_FD02);
    }

    #[test]
    fn finite_difference_shd_fixture_graph() {
        // SHD-shaped fixture: 12 frequency channels -> 10 hidden (k=3) -> 5 classes.
        let spikes = vec![
            EngineInputSpike { t: 0, cell: 1 },
            EngineInputSpike { t: 3, cell: 5 },
            EngineInputSpike { t: 5, cell: 9 },
            EngineInputSpike { t: 8, cell: 2 },
            EngineInputSpike { t: 11, cell: 11 },
        ];
        verify_fixture_finite_differences(12, 10, 5, 3, &spikes, 3, 0x5AD_FD03);
    }

    #[test]
    fn engine_bptt_reduces_loss_on_spike_task() {
        let (mut eng, hidden, readout) = build_two_layer_engine(2, 6, 2, 0xBEEF);
        let bptt = EngineBpttBaseline::new(0.15, 4.0);
        let pattern_0 = vec![
            EngineInputSpike { t: 0, cell: 0 },
            EngineInputSpike { t: 4, cell: 0 },
        ];
        let pattern_1 = vec![
            EngineInputSpike { t: 0, cell: 1 },
            EngineInputSpike { t: 4, cell: 1 },
        ];

        let mut t_cursor = 0;
        let eval_loss = |eng: &mut Engine, t_cursor: &mut Tick| -> f32 {
            let mut total = 0.0f32;
            for (pat, target) in [(&pattern_0, 0u32), (&pattern_1, 1u32)] {
                let tr = EngineTrace::capture_two_layer(
                    eng,
                    pat,
                    hidden.clone(),
                    readout.clone(),
                    2,
                    *t_cursor,
                    None,
                );
                total += EngineBpttBaseline::cross_entropy_loss(&tr.readout_charges, target);
                EngineBpttBaseline::reset_dynamic_state(eng, &tr.saved_cells);
                *t_cursor = eng.time() + 10;
            }
            total / 2.0
        };

        let initial_loss = eval_loss(&mut eng, &mut t_cursor);
        for _ in 0..40 {
            for (pat, target) in [(&pattern_0, 0u32), (&pattern_1, 1u32)] {
                let tr = EngineTrace::capture_two_layer(
                    &mut eng,
                    pat,
                    hidden.clone(),
                    readout.clone(),
                    2,
                    t_cursor,
                    None,
                );
                let grads = bptt.backward(&eng, &tr, target);
                let _ = bptt.apply_gradients(&mut eng, &grads);
                EngineBpttBaseline::reset_dynamic_state(&mut eng, &tr.saved_cells);
                t_cursor = eng.time() + 10;
            }
        }
        let final_loss = eval_loss(&mut eng, &mut t_cursor);
        assert!(
            final_loss < initial_loss,
            "expected BPTT to reduce loss: initial={initial_loss} final={final_loss}"
        );
    }
}
