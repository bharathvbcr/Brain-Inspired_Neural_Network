//! Bit-exact AoS-vs-SoA parity tests for `Engine` stepping (`step_until` and
//! `step_until_partitioned`) and `ThreeFactor` sparse/dense dirty-eligibility
//! plasticity across uniform delays, heterogeneous delays, zero-weight edges,
//! and `-0.0` weights.

use binn_core::{Csc, Csr, Rng, Tick};
use binn_engine::{Cell, CellId, Engine, Event, PartitionPlan, SpikeLog, Synapse, TimingWheel};
use binn_learn::eligibility::{stdp, Eligibility};
use binn_learn::{Learner, Modulators, ThreeFactor};

const FORCED_FLAG: u64 = 1u64 << 63;

fn encode_event(cell: CellId, branch: u8, amount: f32, forced: bool) -> Event {
    let mut id = ((cell as u64) << 8) | (branch as u64);
    if forced {
        id |= FORCED_FLAG;
    }
    Event::with_amount(id, amount)
}

fn decode_event(ev: Event) -> (CellId, u8, f32, bool) {
    let forced = (ev.id & FORCED_FLAG) != 0;
    let raw = ev.id & !FORCED_FLAG;
    let cell = (raw >> 8) as CellId;
    let branch = (raw & 0xff) as u8;
    (cell, branch, ev.amount(), forced)
}

/// Self-contained reference AoS engine mirroring the pre-SoA representation
/// (`Vec<Synapse>` + duplicate `edge_w: Vec<f32>` + `TimingWheel::insert_batch_at`).
struct ReferenceAosEngine {
    cells: Vec<Cell>,
    conn: Csr,
    conn_rev: Csc,
    syn: Vec<Synapse>,
    edge_w: Vec<f32>,
    queue: TimingWheel,
    now: Tick,
    last_step_charge: Vec<f32>,
    spikes: SpikeLog,
    uniform_delay: Option<Tick>,
}

impl ReferenceAosEngine {
    fn new(n_cells: usize, conn: Csr, weights: Vec<f32>, delays: &[Tick]) -> Self {
        assert_eq!(weights.len(), conn.nnz());
        assert_eq!(delays.len(), conn.nnz());
        let conn_rev = Csc::from_csr(&conn);
        let mut syn = Vec::with_capacity(conn.nnz());
        let mut uniform_delay: Option<Tick> = None;
        let mut is_uniform = true;
        for (&w, &d) in weights.iter().zip(delays.iter()) {
            assert!(d >= 1, "delay must be >= 1");
            match uniform_delay {
                None => uniform_delay = Some(d),
                Some(u) if u == d => {}
                Some(_) => is_uniform = false,
            }
            syn.push(Synapse::new(w, d));
        }
        if !is_uniform {
            uniform_delay = None;
        }
        Self {
            cells: (0..n_cells).map(|_| Cell::default_params()).collect(),
            conn,
            conn_rev,
            syn,
            edge_w: weights,
            queue: TimingWheel::new(),
            now: 0,
            last_step_charge: vec![0.0; n_cells],
            spikes: SpikeLog::new(),
            uniform_delay,
        }
    }

    fn inject_weighted(&mut self, cell: u32, branch: u8, at: Tick, amount: f32) {
        self.queue
            .insert(at, encode_event(cell, branch, amount, false));
    }

    fn schedule_fan_out(&mut self, source: u32, now: Tick) {
        let start = self.conn.row_ptr[source as usize] as usize;
        let end = self.conn.row_ptr[source as usize + 1] as usize;
        if start == end {
            return;
        }
        let cols = &self.conn.col[start..end];
        if let Some(d) = self.uniform_delay {
            let weights = &self.edge_w[start..end];
            self.queue.insert_batch_at(
                now + d,
                cols.iter()
                    .zip(weights.iter())
                    .enumerate()
                    .filter(|&(_, (_, &w))| w != 0.0)
                    .map(|(offset, (&target, &weight))| {
                        let branch = ((start + offset) % binn_engine::cell::K) as u8;
                        encode_event(target, branch, weight, false)
                    }),
            );
        } else {
            let syns = &self.syn[start..end];
            for (offset, (&target, s)) in cols.iter().zip(syns.iter()).enumerate() {
                if s.weight == 0.0 {
                    continue;
                }
                let branch = ((start + offset) % binn_engine::cell::K) as u8;
                self.queue
                    .insert(now + s.delay, encode_event(target, branch, s.weight, false));
            }
        }
    }

    fn step_until(&mut self, until: Tick) -> SpikeLog {
        self.last_step_charge.fill(0.0);
        let mut produced = SpikeLog::new();
        while self
            .queue
            .peek_earliest_tick()
            .is_some_and(|at| at <= until)
        {
            let (at, ev) = self
                .queue
                .pop_earliest()
                .expect("peek reported a queued event");
            self.now = at;
            let (cell_id, branch, amount, forced) = decode_event(ev);
            let cell = &mut self.cells[cell_id as usize];
            cell.advance_to(at);
            let fired = if forced {
                cell.v = cell.theta;
                cell.try_fire()
            } else {
                self.last_step_charge[cell_id as usize] += amount;
                cell.deposit(branch, amount)
            };
            if fired {
                self.spikes.push(at, cell_id);
                produced.push(at, cell_id);
                self.schedule_fan_out(cell_id, at);
            }
        }
        self.now = until;
        produced
    }
}

/// Self-contained reference AoS `ThreeFactor` learner using `Synapse` + `Eligibility::decay_to`.
struct ReferenceAosThreeFactor {
    eta: f32,
    lambda: f32,
    tau_e: f32,
    last_spike: Vec<Option<Tick>>,
    spike_cursor: usize,
}

impl ReferenceAosThreeFactor {
    fn new(eta: f32, lambda: f32, tau_e: f32) -> Self {
        Self {
            eta,
            lambda,
            tau_e,
            last_spike: Vec::new(),
            spike_cursor: 0,
        }
    }

    fn update(&mut self, eng: &mut ReferenceAosEngine, m: Modulators) {
        let n_cells = eng.cells.len();
        if self.last_spike.len() < n_cells {
            self.last_spike.resize(n_cells, None);
        }
        let elig = Eligibility::new(self.tau_e);

        let new_spikes: Vec<(Tick, CellId)> = eng.spikes.as_slice()[self.spike_cursor..]
            .iter()
            .map(|s| (s.t, s.cell))
            .collect();
        self.spike_cursor = eng.spikes.len();

        for (t, cell) in new_spikes {
            let cid = cell as usize;
            let out_start = eng.conn.row_ptr[cid] as usize;
            let out_end = eng.conn.row_ptr[cid + 1] as usize;
            for edge_idx in out_start..out_end {
                let post = eng.conn.col[edge_idx] as usize;
                elig.decay_to(&mut eng.syn[edge_idx], t);
                if let Some(t_post) = self.last_spike[post] {
                    eng.syn[edge_idx].eligibility += stdp(t_post as f32 - t as f32);
                }
            }
            for (pre, edge) in eng.conn_rev.incoming(cid) {
                let edge_idx = edge as usize;
                elig.decay_to(&mut eng.syn[edge_idx], t);
                if let Some(t_pre) = self.last_spike[pre as usize] {
                    eng.syn[edge_idx].eligibility += stdp(t as f32 - t_pre as f32);
                }
            }
            self.last_spike[cid] = Some(t);
        }

        let now = eng.now;
        let gate = m.reward;
        for (i, s) in eng.syn.iter_mut().enumerate() {
            elig.decay_to(s, now);
            let e = s.eligibility;
            let decay_term = if e.abs() > 1e-8 {
                self.lambda * s.weight
            } else {
                0.0
            };
            let dw = self.eta * e * gate - decay_term;
            s.weight += dw;
            eng.edge_w[i] = s.weight;
        }
    }
}

fn build_test_graph(
    n_cells: usize,
    degree: usize,
    seed: u64,
    heterogeneous: bool,
) -> (Csr, Vec<f32>, Vec<Tick>) {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n_cells);
    for src in 0..n_cells {
        let mut r = Vec::with_capacity(degree);
        for _ in 0..degree {
            let dst = rng.gen_index(n_cells) as u32;
            if dst as usize != src {
                r.push(dst);
            }
        }
        r.sort_unstable();
        r.dedup();
        rows.push(r);
    }
    let csr = Csr::from_adjacency(&rows);
    let nnz = csr.nnz();
    let mut weights = Vec::with_capacity(nnz);
    let mut delays = Vec::with_capacity(nnz);
    for i in 0..nnz {
        let w = match i % 11 {
            0 => 0.0f32,
            1 => -0.0f32,
            2 => -0.25f32,
            _ => 0.35 + (rng.next_f32() * 0.45),
        };
        weights.push(w);
        let d = if heterogeneous {
            1 + (rng.gen_index(5) as Tick)
        } else {
            2
        };
        delays.push(d);
    }
    (csr, weights, delays)
}

fn build_soa_engine(n_cells: usize, csr: Csr, weights: Vec<f32>, delays: &[Tick]) -> Engine {
    let mut eng = Engine::with_cells(n_cells);
    eng.set_connectivity(csr, weights);
    for (idx, &d) in delays.iter().enumerate() {
        eng.syn.set_delay(idx, d);
    }
    eng
}

fn assert_engine_bit_exact(soa: &Engine, aos: &ReferenceAosEngine, label: &str) {
    assert_eq!(soa.time(), aos.now, "{label}: engine time mismatch");
    assert_eq!(
        soa.spikes().as_slice(),
        aos.spikes.as_slice(),
        "{label}: spike log mismatch"
    );
    assert_eq!(
        soa.cells().len(),
        aos.cells.len(),
        "{label}: cell count mismatch"
    );
    for (i, (sc, ac)) in soa.cells().iter().zip(aos.cells.iter()).enumerate() {
        assert_eq!(
            sc.v.to_bits(),
            ac.v.to_bits(),
            "{label}: cell {i} v bits mismatch ({} vs {})",
            sc.v,
            ac.v
        );
        assert_eq!(
            sc.theta.to_bits(),
            ac.theta.to_bits(),
            "{label}: cell {i} theta bits mismatch ({} vs {})",
            sc.theta,
            ac.theta
        );
        assert_eq!(
            soa.last_step_charge(i as u32).to_bits(),
            aos.last_step_charge[i].to_bits(),
            "{label}: cell {i} last_step_charge bits mismatch"
        );
    }
    assert_eq!(
        soa.edge_weights().len(),
        aos.edge_w.len(),
        "{label}: edge count mismatch"
    );
    for (i, (&sw, &aw)) in soa.edge_weights().iter().zip(aos.edge_w.iter()).enumerate() {
        assert_eq!(
            sw.to_bits(),
            aw.to_bits(),
            "{label}: edge {i} weight bits mismatch ({sw} vs {aw})"
        );
    }
}

#[test]
fn soa_engine_matches_reference_aos_bit_for_bit_uniform_and_heterogeneous() {
    for &heterogeneous in &[false, true] {
        let mode = if heterogeneous {
            "heterogeneous"
        } else {
            "uniform"
        };
        let n_cells = 128;
        let (csr, weights, delays) = build_test_graph(
            n_cells,
            12,
            0x50A0_0001 + u64::from(heterogeneous),
            heterogeneous,
        );

        let plan = PartitionPlan::degree_balanced(&csr, 4);
        let mut soa_seq = build_soa_engine(n_cells, csr.clone(), weights.clone(), &delays);
        let mut soa_par = build_soa_engine(n_cells, csr.clone(), weights.clone(), &delays);
        let mut aos = ReferenceAosEngine::new(n_cells, csr, weights, &delays);

        // Inject stimuli including strong impulses, sub-threshold pulses, zero, and -0.0.
        for t in (0..40u64).step_by(5) {
            for c in 0..16u32 {
                let target = (c * 7 + (t as u32)) % (n_cells as u32);
                let amp = match c % 4 {
                    0 => 1.6,
                    1 => 0.9,
                    2 => 0.0,
                    _ => -0.0,
                };
                soa_seq.inject_weighted(target, 0, t, amp);
                soa_par.inject_weighted(target, 0, t, amp);
                aos.inject_weighted(target, 0, t, amp);
            }
        }

        for window_end in [15u64, 30, 50, 80] {
            let log_seq = soa_seq.step_until(window_end);
            let log_par = soa_par.step_until_partitioned(window_end, &plan);
            let log_aos = aos.step_until(window_end);

            assert_eq!(
                log_seq.as_slice(),
                log_aos.as_slice(),
                "{mode} step_until@{window_end} spike log"
            );
            assert_eq!(
                log_par.as_slice(),
                log_aos.as_slice(),
                "{mode} step_until_partitioned@{window_end} spike log"
            );
            assert_engine_bit_exact(&soa_seq, &aos, &format!("{mode} seq@{window_end}"));
            assert_engine_bit_exact(&soa_par, &aos, &format!("{mode} par@{window_end}"));
        }
        assert!(
            !aos.spikes.is_empty(),
            "{mode}: test must trigger real synaptic fan-out spikes"
        );
    }
}

#[test]
fn soa_three_factor_matches_reference_aos_sparse_and_dense_dirty_paths() {
    // Test both sparse dirty-eligibility (<25% edges dirty) and dense dirty-eligibility
    // (>25% edges dirty) with both lambda == 0.0 and lambda > 0.0, including -0.0 weights.
    for &(label, n_cells, degree, stimuli_count, lambda, heterogeneous) in &[
        (
            "sparse_uniform_no_decay",
            96usize,
            8usize,
            6u32,
            0.0f32,
            false,
        ),
        ("sparse_hetero_with_decay", 96, 8, 6, 0.002, true),
        ("dense_uniform_no_decay", 32, 6, 28, 0.0, false),
        ("dense_hetero_with_decay", 32, 6, 28, 0.005, true),
    ] {
        let (csr, weights, delays) =
            build_test_graph(n_cells, degree, 0x3F4C_7000 + n_cells as u64, heterogeneous);
        let mut soa = build_soa_engine(n_cells, csr.clone(), weights.clone(), &delays);
        let mut aos = ReferenceAosEngine::new(n_cells, csr, weights, &delays);

        let mut soa_learner = ThreeFactor::new(0.05, lambda, 35.0);
        let mut aos_learner = ReferenceAosThreeFactor::new(0.05, lambda, 35.0);

        for round in 0..4u64 {
            let base = round * 25;
            for i in 0..stimuli_count {
                let target = (i * 3 + round as u32) % (n_cells as u32);
                let at = base + u64::from(i % 5);
                soa.inject_weighted(target, 0, at, 1.8);
                aos.inject_weighted(target, 0, at, 1.8);
            }
            let until = base + 20;
            let _ = soa.step_until(until);
            let _ = aos.step_until(until);

            let mod_val = if round % 2 == 0 { 1.0 } else { -0.5 };
            soa_learner.update(&mut soa, Modulators::reward(mod_val));
            aos_learner.update(&mut aos, Modulators::reward(mod_val));

            assert_engine_bit_exact(&soa, &aos, &format!("{label} round {round}"));
        }

        // Verify eligibility columns also match bit-for-bit after decaying to `now`.
        let now = aos.now;
        let elig = Eligibility::new(35.0);
        for (i, s) in aos.syn.iter_mut().enumerate() {
            elig.decay_to(s, now);
            let mut soa_e = soa.syn.eligibility()[i];
            let mut soa_t = soa.syn.last_elig_update()[i];
            elig.decay_parts_to(&mut soa_e, &mut soa_t, now);
            assert_eq!(
                soa_e.to_bits(),
                s.eligibility.to_bits(),
                "{label}: edge {i} eligibility bits mismatch ({soa_e} vs {})",
                s.eligibility
            );
        }
    }
}
