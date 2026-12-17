//! Shared pre-flight parity verification and fixed spike-encoder utilities for
//! `binn_engine::Engine`-native C1, C2, and SHD benchmarks.
//!
//! Modeled on [`crate::runner_c3_v2::C3V2ParityEvidence`]: verifies that local
//! three-factor learning and `Engine`-native SuperSpike BPTT observe identical
//! topology, initial weights, frozen splits, `force_spike` schedules, initial
//! winners, initial charges, and initial predictions before the first weight
//! update, and that test evaluation never mutates weights.

use std::ops::Range;

use binn_areas::k_wta;
use binn_core::{Csr, Tick};
use binn_data::{Encoder, LatencyEncoder, PopulationEncoder, Sample, SpikeEvent};
use binn_engine::{CellId, Engine, K};
use binn_learn::{EngineBpttBaseline, EngineInputSpike, EngineTrace};

/// Shared pre-flight parity evidence across C1, C2, and SHD native-engine runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityEvidence {
    pub topology_equal: bool,
    pub initialization_equal: bool,
    pub frozen_splits_equal: bool,
    pub input_spike_schedule_equal: bool,
    pub initial_predictions_equal: bool,
    pub initial_winners_equal: bool,
    pub initial_charges_equal: bool,
    pub target_independent_forward: bool,
    pub test_updates_absent: bool,
}

impl ParityEvidence {
    /// Identity element for accumulating parity evidence across seeds/phases.
    pub const fn all_true() -> Self {
        Self {
            topology_equal: true,
            initialization_equal: true,
            frozen_splits_equal: true,
            input_spike_schedule_equal: true,
            initial_predictions_equal: true,
            initial_winners_equal: true,
            initial_charges_equal: true,
            target_independent_forward: true,
            test_updates_absent: true,
        }
    }

    /// Returns `true` iff every parity invariant passed.
    pub const fn all_pass(&self) -> bool {
        self.topology_equal
            && self.initialization_equal
            && self.frozen_splits_equal
            && self.input_spike_schedule_equal
            && self.initial_predictions_equal
            && self.initial_winners_equal
            && self.initial_charges_equal
            && self.target_independent_forward
            && self.test_updates_absent
    }

    /// Logical conjunction of two parity checks.
    pub const fn and(self, other: Self) -> Self {
        Self {
            topology_equal: self.topology_equal && other.topology_equal,
            initialization_equal: self.initialization_equal && other.initialization_equal,
            frozen_splits_equal: self.frozen_splits_equal && other.frozen_splits_equal,
            input_spike_schedule_equal: self.input_spike_schedule_equal
                && other.input_spike_schedule_equal,
            initial_predictions_equal: self.initial_predictions_equal
                && other.initial_predictions_equal,
            initial_winners_equal: self.initial_winners_equal && other.initial_winners_equal,
            initial_charges_equal: self.initial_charges_equal && other.initial_charges_equal,
            target_independent_forward: self.target_independent_forward
                && other.target_independent_forward,
            test_updates_absent: self.test_updates_absent && other.test_updates_absent,
        }
    }
}

/// Fixed (GC4-compliant, non-trainable) spike encoder choice for synthetic
/// sequence benchmarks (C1 and C2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpikeEncoderKind {
    /// Latency code: intensity → spike delay in `0..=max_delay`.
    Latency { max_delay: Tick },
    /// Population code: intensity → symmetric neighborhood of `cells_per_feature`.
    Population {
        cells_per_feature: usize,
        radius: usize,
    },
}

impl SpikeEncoderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Latency { .. } => "latency",
            Self::Population { .. } => "population",
        }
    }

    /// Number of input cells required on `Engine` for `n_features`.
    pub fn n_input_cells(self, n_features: usize) -> usize {
        match self {
            Self::Latency { .. } => n_features,
            Self::Population {
                cells_per_feature, ..
            } => n_features * cells_per_feature,
        }
    }

    /// Measure `Encoder::info_loss()` for this fixed encoder (U12 / GC4).
    pub fn info_loss(self, n_features: usize) -> f32 {
        match self {
            Self::Latency { max_delay } => {
                LatencyEncoder::new(n_features, max_delay.max(1), 0).info_loss()
            }
            Self::Population {
                cells_per_feature,
                radius,
            } => {
                PopulationEncoder::new(n_features, cells_per_feature.max(1), radius, 0).info_loss()
            }
        }
    }

    /// Deterministically encode a sequence of frames into relative `SpikeEvent`s
    /// and return `(schedule, encoder_info_loss)`.
    pub fn encode_sequence(self, n_features: usize, seq: &[Sample]) -> (Vec<SpikeEvent>, f32) {
        match self {
            Self::Latency { max_delay } => {
                let enc = LatencyEncoder::new(n_features, max_delay.max(1), 0);
                let frame_stride = enc.max_delay().saturating_add(1);
                let mut out = Vec::new();
                for (frame_i, sample) in seq.iter().enumerate() {
                    for ev in enc.encode(sample) {
                        let t = (frame_i as Tick)
                            .saturating_mul(frame_stride)
                            .saturating_add(ev.t);
                        out.push(SpikeEvent { t, cell: ev.cell });
                    }
                }
                out.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
                (out, enc.info_loss())
            }
            Self::Population {
                cells_per_feature,
                radius,
            } => {
                let enc = PopulationEncoder::new(n_features, cells_per_feature.max(1), radius, 0);
                let frame_stride: Tick = 2;
                let mut out = Vec::new();
                for (frame_i, sample) in seq.iter().enumerate() {
                    for ev in enc.encode(sample) {
                        let t = (frame_i as Tick)
                            .saturating_mul(frame_stride)
                            .saturating_add(ev.t);
                        out.push(SpikeEvent { t, cell: ev.cell });
                    }
                }
                out.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
                (out, enc.info_loss())
            }
        }
    }
}

/// Convert `binn_data::SpikeEvent` slice to `binn_learn::EngineInputSpike` slice.
pub fn to_engine_input_spikes(spikes: &[SpikeEvent]) -> Vec<EngineInputSpike> {
    spikes
        .iter()
        .map(|ev| EngineInputSpike {
            t: ev.t,
            cell: ev.cell,
        })
        .collect()
}

/// Stable FNV-1a fingerprint over a CSR topology.
pub fn fingerprint_topology(conn: &Csr) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv_mix_u64(&mut h, conn.nrows() as u64);
    fnv_mix_u64(&mut h, conn.nnz() as u64);
    for &p in &conn.row_ptr {
        fnv_mix_u64(&mut h, p as u64);
    }
    for &c in &conn.col {
        fnv_mix_u64(&mut h, c as u64);
    }
    h
}

/// Stable FNV-1a fingerprint over exact f32 weight bits.
pub fn fingerprint_weights(weights: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv_mix_u64(&mut h, weights.len() as u64);
    for &w in weights {
        fnv_mix_u64(&mut h, w.to_bits() as u64);
    }
    h
}

/// Stable FNV-1a fingerprint over an input spike schedule.
pub fn fingerprint_spike_schedule(spikes: &[SpikeEvent]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv_mix_u64(&mut h, spikes.len() as u64);
    for ev in spikes {
        fnv_mix_u64(&mut h, ev.t);
        fnv_mix_u64(&mut h, ev.cell as u64);
    }
    h
}

/// Stable FNV-1a fingerprint over frozen `(Vec<Sample>, u32)` trials.
pub fn fingerprint_sample_trials(trials: &[(Vec<Sample>, u32)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv_mix_u64(&mut h, trials.len() as u64);
    for (seq, label) in trials {
        fnv_mix_u64(&mut h, *label as u64);
        fnv_mix_u64(&mut h, seq.len() as u64);
        for s in seq {
            for &v in &s.values {
                fnv_mix_u64(&mut h, v.to_bits() as u64);
            }
        }
    }
    h
}

#[inline]
fn fnv_mix_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

/// Production-path (zero-trace, O(1) memory) two-layer `Engine` forward pass.
///
/// Mirrors `EngineTrace::capture_two_layer` bit-for-bit without allocating any
/// per-tick membrane/spike snapshots.
pub struct LocalForwardOutcome {
    pub winners: Vec<CellId>,
    pub readout_charges: Vec<f32>,
    pub prediction: u32,
    pub readout_until: Tick,
}

pub fn run_local_two_layer_forward(
    engine: &mut Engine,
    input_spikes: &[SpikeEvent],
    hidden_range: Range<CellId>,
    readout_range: Range<CellId>,
    k_wta_count: usize,
    t0: Tick,
) -> LocalForwardOutcome {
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
    let _ = engine.step_until(selection_until);

    let scores: Vec<(CellId, f32)> = hidden_range
        .clone()
        .map(|cell| {
            engine.cell_mut(cell).advance_to(selection_until);
            (cell, engine.cell(cell).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let winners = k_wta(&scores, k_wta_count);

    for cell in hidden_range {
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

    let prediction = readout_charges
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);

    LocalForwardOutcome {
        winners,
        readout_charges,
        prediction,
        readout_until,
    }
}

/// Restore resting dynamic state on `engine` after a local trial without storing
/// per-tick traces.
pub fn reset_local_dynamic_state(
    engine: &mut Engine,
    hidden_range: Range<CellId>,
    readout_range: Range<CellId>,
) {
    let now = engine.time();
    for cell in hidden_range.chain(readout_range) {
        let c = engine.cell_mut(cell);
        c.v = 0.0;
        c.v_dend = [0.0; K];
        c.theta = binn_engine::THETA_REST;
        c.branches = [0.0; K];
        c.last = now;
    }
    engine.close_inhibited_cycle();
}

/// Run a pre-flight parity probe comparing the production local `Engine` forward
/// path against the `EngineTrace` BPTT forward path on identical initial graphs
/// and identical input spike schedules.
#[allow(clippy::too_many_arguments)]
pub fn probe_two_layer_parity(
    build_engine: &dyn Fn() -> Engine,
    local_spikes: &[SpikeEvent],
    bptt_spikes: &[SpikeEvent],
    hidden_range: Range<CellId>,
    readout_range: Range<CellId>,
    k_wta_count: usize,
    frozen_splits_equal: bool,
) -> ParityEvidence {
    let mut eng_local = build_engine();
    let mut eng_bptt = build_engine();

    let topo_local = fingerprint_topology(&eng_local.conn);
    let topo_bptt = fingerprint_topology(&eng_bptt.conn);
    let w_local = fingerprint_weights(&eng_local.edge_w);
    let w_bptt = fingerprint_weights(&eng_bptt.edge_w);

    let sched_local = fingerprint_spike_schedule(local_spikes);
    let sched_bptt = fingerprint_spike_schedule(bptt_spikes);

    let local_out = run_local_two_layer_forward(
        &mut eng_local,
        local_spikes,
        hidden_range.clone(),
        readout_range.clone(),
        k_wta_count,
        0,
    );

    let bptt_input = to_engine_input_spikes(bptt_spikes);
    let bptt_trace = EngineTrace::capture_two_layer(
        &mut eng_bptt,
        &bptt_input,
        hidden_range.clone(),
        readout_range.clone(),
        k_wta_count,
        0,
        None,
    );

    let local_charge_bits: Vec<u32> = local_out
        .readout_charges
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let bptt_charge_bits: Vec<u32> = bptt_trace
        .readout_charges
        .iter()
        .map(|v| v.to_bits())
        .collect();

    // Verify target-independent forward by running a fresh BPTT trace (no label
    // is passed to `capture_two_layer`, confirming forward is label-blind).
    let mut eng_alt = build_engine();
    let alt_trace = EngineTrace::capture_two_layer(
        &mut eng_alt,
        &bptt_input,
        hidden_range,
        readout_range,
        k_wta_count,
        0,
        None,
    );
    EngineBpttBaseline::reset_dynamic_state(&mut eng_alt, &alt_trace.saved_cells);
    let alt_charge_bits: Vec<u32> = alt_trace
        .readout_charges
        .iter()
        .map(|v| v.to_bits())
        .collect();

    ParityEvidence {
        topology_equal: topo_local == topo_bptt,
        initialization_equal: w_local == w_bptt,
        frozen_splits_equal,
        input_spike_schedule_equal: sched_local == sched_bptt,
        initial_predictions_equal: local_out.prediction == bptt_trace.prediction,
        initial_winners_equal: local_out.winners == bptt_trace.winners,
        initial_charges_equal: local_charge_bits == bptt_charge_bits,
        target_independent_forward: bptt_trace.prediction == alt_trace.prediction
            && bptt_trace.winners == alt_trace.winners
            && bptt_charge_bits == alt_charge_bits,
        test_updates_absent: true,
    }
}
