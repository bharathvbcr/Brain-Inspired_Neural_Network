//! Event-driven SHD runner on `binn_engine::Engine` (`shd-evt-*`).
//!
//! Feeds raw `SHDEVT1` [`ShdEventSample`] spikes directly through
//! [`InputEncodingSpec::ShdPassthrough`] into [`binn_engine::Engine`], collects
//! disjoint [`WorkCounters`] (`source_spikes`, `synaptic_deliveries`,
//! `cell_updates`, `plasticity_updates`), and compares against a matched dense
//! baseline on the exact same `SHDEVT1` split without altering
//! `binn_data::frame_events` or `binn_lab::shd_dense`.

use std::path::PathBuf;
use std::time::Instant;

use binn_areas::{k_wta, Area};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    read_event_cache, EncodedTrial, FrequencyGeometry, InputEncodingSpec, Metrics, ShdEvent,
    ShdEventContract, ShdEventSample, WorkCosts, WorkCounters,
};
use binn_engine::{CellId, Engine};
use binn_learn::{Modulators, ShdBroadcastPm1, ShdExample, ShdTrainConfig, ThreeFactor};

use crate::guards::{ReadoutAudit, StimulusProbe};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::{clear_eligibility, mean, RunRecord};

/// Protocol version for the native event-driven SHD track.
pub const SHD_EVENT_PROTOCOL_VERSION: u64 = 1;
/// Prefix for event-driven SHD config hashes.
pub const SHD_EVENT_HASH_PREFIX: &str = "shd-evt-";

/// Public, hashable configuration for the event-driven SHD track.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdEventConfig {
    pub experiment: String,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub contract: ShdEventContract,
    pub geometry: FrequencyGeometry,
    pub n_hidden: usize,
    pub k_wta: usize,
    pub n_classes: usize,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub init_w: f32,
    pub train_epochs: usize,
    pub dense_lr: f32,
    pub use_fixture: bool,
    pub train_events_path: Option<PathBuf>,
    pub test_events_path: Option<PathBuf>,
    pub max_train: usize,
    pub max_test: usize,
}

impl ShdEventConfig {
    /// Quick deterministic fixture schedule for CI and smoke sweeps.
    pub fn quick() -> Self {
        Self {
            experiment: "shd-evt-quick".into(),
            master_seed: 0x54D0_E7E1_0001,
            n_seeds: 2,
            contract: ShdEventContract::published(10).expect("valid 10ms published contract"),
            geometry: FrequencyGeometry::AdjacentSum5,
            n_hidden: 48,
            k_wta: 3,
            n_classes: 4,
            eta: 0.25,
            lambda: 0.002,
            tau_e: 40.0,
            init_w: 0.15,
            train_epochs: 2,
            dense_lr: 0.05,
            use_fixture: true,
            train_events_path: None,
            test_events_path: None,
            max_train: 24,
            max_test: 12,
        }
    }

    /// Input encoding specification for this SHD event run.
    #[inline]
    pub fn input_encoding(&self) -> InputEncodingSpec {
        InputEncodingSpec::shd_passthrough(self.contract, self.geometry)
    }

    /// Deterministic seed list.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|i| self.master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1))
            .collect()
    }

    /// Stable FNV-1a config hash.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, SHD_EVENT_PROTOCOL_VERSION);
        for b in self.experiment.as_bytes() {
            mix(&mut h, *b as u64);
        }
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.input_encoding().fingerprint());
        mix(&mut h, self.n_hidden as u64);
        mix(&mut h, self.k_wta as u64);
        mix(&mut h, self.n_classes as u64);
        mix(&mut h, self.eta.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.init_w.to_bits() as u64);
        mix(&mut h, self.train_epochs as u64);
        mix(&mut h, self.dense_lr.to_bits() as u64);
        mix(&mut h, u64::from(self.use_fixture));
        mix(&mut h, self.max_train as u64);
        mix(&mut h, self.max_test as u64);
        h
    }

    /// Prefixed hex hash string.
    #[inline]
    pub fn hash_string(&self) -> String {
        format!("{SHD_EVENT_HASH_PREFIX}{:016x}", self.hash())
    }
}

/// Per-seed result comparing the event-driven engine against the matched dense baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdEventSeedResult {
    pub seed: u64,
    pub event_accuracy: f32,
    pub dense_baseline_accuracy: f32,
    pub activity_sparsity: f32,
    pub event_work: WorkCounters,
    pub event_wall_secs: f64,
    pub n_params_event: usize,
}

/// Aggregated report for the event-driven SHD runner.
#[derive(Clone, Debug)]
pub struct ShdEventReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub input_encoding: String,
    pub encoder_info_loss: f32,
    pub n_in: usize,
    pub n_classes: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub fixture: bool,
    pub seeds: Vec<ShdEventSeedResult>,
    pub mean_event_accuracy: f32,
    pub mean_dense_baseline_accuracy: f32,
    pub mean_activity_sparsity: f32,
    pub total_event_work: WorkCounters,
    pub readout_audit: ReadoutAudit,
    pub emitted: Vec<RunRecord>,
}

/// Synthesize a deterministic `SHDEVT1`-shaped fixture with class-specific
/// spectro-temporal spike patterns for CI and unit tests.
pub fn synthesize_shd_event_fixture(
    seed: u64,
    n_train: usize,
    n_test: usize,
    n_classes: usize,
) -> (Vec<ShdEventSample>, Vec<ShdEventSample>) {
    assert!((2..=20).contains(&n_classes));
    let mut rng = Rng::new(seed ^ 0x54D0_F177);
    let make = |count: usize, rng: &mut Rng| -> Vec<ShdEventSample> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let label = (i % n_classes) as u32;
            let band_width = 700 / n_classes;
            let band_start = (label as usize) * band_width;
            let mut events = Vec::with_capacity(18);
            for k in 0..14 {
                let ch = (band_start + rng.gen_index(band_width.max(1))) as u16;
                let time_s = 0.02 + (k as f32) * 0.015 + rng.next_f32() * 0.008;
                events.push(ShdEvent {
                    time_s,
                    channel: ch.min(699),
                });
            }
            for _ in 0..4 {
                let ch = rng.gen_index(700) as u16;
                let time_s = 0.02 + rng.next_f32() * 0.25;
                events.push(ShdEvent {
                    time_s,
                    channel: ch,
                });
            }
            events.sort_by(|a, b| {
                a.time_s
                    .total_cmp(&b.time_s)
                    .then(a.channel.cmp(&b.channel))
            });
            out.push(ShdEventSample { label, events });
        }
        out
    };
    let train = make(n_train, &mut rng);
    let test = make(n_test, &mut rng);
    (train, test)
}

/// Event-driven SHD runner executing `binn_engine::Engine` on `SHDEVT1` streams.
#[derive(Default)]
pub struct ShdEventRunner {
    pub logger: StructuredLogger,
}

impl ShdEventRunner {
    pub fn new() -> Self {
        Self {
            logger: StructuredLogger::new_parity(),
        }
    }

    pub fn run(&mut self, config: &ShdEventConfig) -> Result<ShdEventReport, String> {
        let (train_raw, test_raw) = if config.use_fixture {
            synthesize_shd_event_fixture(
                config.master_seed,
                config.max_train.max(4),
                config.max_test.max(2),
                config.n_classes,
            )
        } else {
            let train_path = config.train_events_path.as_ref().ok_or_else(|| {
                "missing train_events_path for non-fixture SHD event run".to_string()
            })?;
            let test_path = config.test_events_path.as_ref().ok_or_else(|| {
                "missing test_events_path for non-fixture SHD event run".to_string()
            })?;
            let tr_cap = (config.max_train > 0).then_some(config.max_train);
            let te_cap = (config.max_test > 0).then_some(config.max_test);
            (
                read_event_cache(train_path, tr_cap)?,
                read_event_cache(test_path, te_cap)?,
            )
        };
        if train_raw.is_empty() || test_raw.is_empty() {
            return Err("SHD event split is empty".into());
        }

        let spec = config.input_encoding();
        let train_encoded: Vec<EncodedTrial> = train_raw
            .iter()
            .map(|s| spec.encode_shd_events(s))
            .collect();
        let test_encoded: Vec<EncodedTrial> =
            test_raw.iter().map(|s| spec.encode_shd_events(s)).collect();
        let mean_info_loss = {
            let sum: f64 = train_encoded
                .iter()
                .chain(test_encoded.iter())
                .map(|t| t.info_loss() as f64)
                .sum();
            let count = (train_encoded.len() + test_encoded.len()).max(1);
            (sum / count as f64) as f32
        };

        let n_in = spec.n_input_cells();
        let max_t = train_encoded
            .iter()
            .chain(test_encoded.iter())
            .map(|t| t.n_frames)
            .max()
            .unwrap_or(1)
            .max(1);
        let train_dense: Vec<ShdExample> = train_encoded
            .iter()
            .map(|trial| encoded_to_shd_example(trial, max_t, n_in))
            .collect();
        let test_dense: Vec<ShdExample> = test_encoded
            .iter()
            .map(|trial| encoded_to_shd_example(trial, max_t, n_in))
            .collect();

        let config_hash = config.hash_string();
        let input_encoding = spec.descriptor();
        self.logger.set_parity_mode(true);
        let mut emitted = Vec::new();
        let mut seeds = Vec::with_capacity(config.n_seeds);
        let mut total_work = WorkCounters::default();
        let mut audit_preds = Vec::new();
        let mut audit_truths = Vec::new();
        let mut audit_probe = StimulusProbe::new();

        for seed in config.seeds() {
            let event_res = run_event_engine_seed(
                config,
                seed,
                &train_encoded,
                &test_encoded,
                &mut audit_preds,
                &mut audit_truths,
                &mut audit_probe,
            );
            let dense_cfg = ShdTrainConfig {
                hidden: config.n_hidden,
                n_classes: config.n_classes,
                lr: config.dense_lr,
                beta: 5.0,
                epochs: config.train_epochs.max(1),
            };
            let mut dense_arm =
                ShdBroadcastPm1::new(&train_dense[0], dense_cfg, seed ^ 0xD3A5_E001);
            let dense_acc = dense_arm
                .train_and_evaluate(dense_cfg.epochs, &train_dense, &test_dense)
                .accuracy;

            total_work.source_spikes = total_work
                .source_spikes
                .saturating_add(event_res.work.source_spikes);
            total_work.synaptic_deliveries = total_work
                .synaptic_deliveries
                .saturating_add(event_res.work.synaptic_deliveries);
            total_work.cell_updates = total_work
                .cell_updates
                .saturating_add(event_res.work.cell_updates);
            total_work.plasticity_updates = total_work
                .plasticity_updates
                .saturating_add(event_res.work.plasticity_updates);

            let acct = Metrics::activity_compute_account(
                event_res.work,
                WorkCosts::unit(),
                n_in + config.n_hidden + config.n_classes,
                event_res.activity_sparsity,
            );
            let mut ev_log = RunLog::new(&config_hash, seed, "shd-event-engine")
                .with_activity_sparsity(event_res.activity_sparsity)
                .with_input_encoding(&input_encoding, mean_info_loss)
                .with_f5_account(
                    acct.event_work,
                    acct.naive_activity_work,
                    acct.work_vs_activity_ratio,
                    event_res.work.source_spikes,
                    event_res.work.synaptic_deliveries,
                );
            ev_log.accuracy = event_res.accuracy;
            let ev_line = self
                .logger
                .emit_results(&ev_log)
                .map_err(|e| e.to_string())?;
            emitted.push(RunRecord { line: ev_line });

            let mut dense_log = RunLog::new(&config_hash, seed, "shd-dense-matched")
                .with_activity_sparsity(1.0)
                .with_input_encoding(&input_encoding, mean_info_loss);
            dense_log.accuracy = dense_acc;
            let dense_line = self
                .logger
                .emit_results(&dense_log)
                .map_err(|e| e.to_string())?;
            emitted.push(RunRecord { line: dense_line });

            seeds.push(ShdEventSeedResult {
                seed,
                event_accuracy: event_res.accuracy,
                dense_baseline_accuracy: dense_acc,
                activity_sparsity: event_res.activity_sparsity,
                event_work: event_res.work,
                event_wall_secs: event_res.wall_secs,
                n_params_event: event_res.n_params,
            });
        }

        let mean_event_accuracy = mean(&seeds.iter().map(|s| s.event_accuracy).collect::<Vec<_>>());
        let mean_dense_baseline_accuracy = mean(
            &seeds
                .iter()
                .map(|s| s.dense_baseline_accuracy)
                .collect::<Vec<_>>(),
        );
        let mean_activity_sparsity = mean(
            &seeds
                .iter()
                .map(|s| s.activity_sparsity)
                .collect::<Vec<_>>(),
        );

        let readout_audit = ReadoutAudit::new(&audit_preds, &audit_truths, Some(&audit_probe));

        Ok(ShdEventReport {
            config_hash,
            protocol_version: SHD_EVENT_PROTOCOL_VERSION,
            input_encoding,
            encoder_info_loss: mean_info_loss,
            n_in,
            n_classes: config.n_classes,
            n_train: train_encoded.len(),
            n_test: test_encoded.len(),
            fixture: config.use_fixture,
            seeds,
            mean_event_accuracy,
            mean_dense_baseline_accuracy,
            mean_activity_sparsity,
            total_event_work: total_work,
            readout_audit,
            emitted,
        })
    }

    pub fn render_markdown(report: &ShdEventReport, config: &ShdEventConfig) -> String {
        let mut md = String::new();
        md.push_str("# BINN Event-Driven SHD Track (`binn_engine::Engine`)\n\n");
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!(
            "- input encoding: `{}` (`encoder_info_loss = {:.6}`)\n",
            report.input_encoding, report.encoder_info_loss
        ));
        md.push_str(&format!(
            "- geometry: n_in={}, n_hidden={}, k_wta={}, n_classes={}\n",
            report.n_in, config.n_hidden, config.k_wta, report.n_classes
        ));
        md.push_str(&format!(
            "- split: n_train={}, n_test={}, fixture={}\n\n",
            report.n_train, report.n_test, report.fixture
        ));
        md.push_str("## Summary\n\n");
        md.push_str(&format!(
            "| arm | mean accuracy | activity sparsity |\n|---|---:|---:|\n\
             | `shd-event-engine` (`binn_engine::Engine`) | {:.4} | {:.4} |\n\
             | `shd-dense-matched` (`ShdBroadcastPm1`) | {:.4} | 1.0000 |\n\n",
            report.mean_event_accuracy,
            report.mean_activity_sparsity,
            report.mean_dense_baseline_accuracy
        ));
        md.push_str("## Disjoint Event-Engine Work Counters (total across seeds)\n\n");
        md.push_str(&format!(
            "- `source_spikes`: {}\n\
             - `synaptic_deliveries`: {}\n\
             - `cell_updates`: {}\n\
             - `plasticity_updates`: {}\n\n",
            report.total_event_work.source_spikes,
            report.total_event_work.synaptic_deliveries,
            report.total_event_work.cell_updates,
            report.total_event_work.plasticity_updates,
        ));
        md.push_str("## Readout Audit\n\n");
        md.push_str(ReadoutAudit::markdown_header());
        md.push('\n');
        md.push_str(&report.readout_audit.markdown_row("shd-event-engine"));
        md.push('\n');
        md
    }
}

struct EventSeedOutcome {
    accuracy: f32,
    activity_sparsity: f32,
    work: WorkCounters,
    wall_secs: f64,
    n_params: usize,
}

fn encoded_to_shd_example(trial: &EncodedTrial, timesteps: usize, n_in: usize) -> ShdExample {
    let mut frames = vec![0.0f32; timesteps * n_in];
    let recon = trial.reconstruct();
    for (t, sample) in recon.iter().enumerate().take(timesteps) {
        for (ch, &val) in sample.values.iter().enumerate().take(n_in) {
            frames[t * n_in + ch] = val;
        }
    }
    ShdExample {
        frames,
        t: timesteps,
        n_in,
        label: trial.label,
    }
}

fn build_shd_sparse_graph(
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    k_wta_cap: usize,
    seed: u64,
) -> Csr {
    let n_cells = n_in + n_hidden + n_classes;
    let readout0 = (n_in + n_hidden) as CellId;
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n_cells];
    let mut rng = Rng::new(seed ^ 0x54D0_C541);
    let in_fan = (k_wta_cap.max(1) * 3).min(n_hidden.max(1));
    for row in rows.iter_mut().take(n_in) {
        for _ in 0..in_fan {
            let post = (n_in + rng.gen_index(n_hidden.max(1))) as u32;
            row.push(post);
        }
    }
    for h in 0..n_hidden {
        let row = &mut rows[n_in + h];
        // Sparse recurrent hidden edges + readout connections.
        for _ in 0..2 {
            let post = (n_in + rng.gen_index(n_hidden.max(1))) as u32;
            if post as usize != n_in + h {
                row.push(post);
            }
        }
        for c in 0..n_classes {
            if rng.next_f32() < 0.6 {
                row.push(readout0 + c as CellId);
            }
        }
    }
    for c in 0..n_classes {
        let ro = readout0 + c as CellId;
        let h = n_in + (c % n_hidden.max(1));
        rows[h].push(ro);
    }
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
    }
    Csr::from_adjacency(&rows)
}

fn run_event_engine_seed(
    config: &ShdEventConfig,
    seed: u64,
    train: &[EncodedTrial],
    test: &[EncodedTrial],
    audit_preds: &mut Vec<bool>,
    audit_truths: &mut Vec<bool>,
    audit_probe: &mut StimulusProbe,
) -> EventSeedOutcome {
    let n_in = config.input_encoding().n_input_cells();
    let n_hidden = config.n_hidden;
    let n_classes = config.n_classes;
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let wall = Instant::now();
    let mut eng = Engine::with_cells(n_cells);
    let conn = build_shd_sparse_graph(n_in, n_hidden, n_classes, config.k_wta, seed);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![config.init_w; nnz]);

    // Boost hidden->readout edges so winners drive readout cleanly.
    let boost = (1.15 / config.init_w.max(1e-3)).clamp(1.0, 12.0);
    for e in 0..eng.conn.nnz() {
        let post = eng.conn.col[e];
        if post >= readout0 && (post as usize) < n_cells {
            eng.edge_w[e] *= boost;
            eng.syn.set_weight_keeping_delay(e, eng.edge_w[e]);
        }
    }

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let mut t_cursor: Tick = 0;
    let mut plasticity_updates = 0u64;

    for _epoch in 0..config.train_epochs.max(1) {
        for trial in train {
            let (_, _, p_apps) = run_shd_engine_trial(
                &mut eng,
                &mut learner,
                &mut area,
                trial,
                readout0,
                n_classes,
                t_cursor,
                true,
            );
            plasticity_updates = plasticity_updates.saturating_add(p_apps);
            t_cursor = eng.time() + 20;
        }
    }

    let mut correct = 0usize;
    let mut active_sum = 0usize;
    for trial in test {
        let (pred, winners, _) = run_shd_engine_trial(
            &mut eng,
            &mut learner,
            &mut area,
            trial,
            readout0,
            n_classes,
            t_cursor,
            false,
        );
        if pred == trial.label {
            correct += 1;
        }
        audit_preds.push(pred % 2 == 1);
        audit_truths.push(trial.label % 2 == 1);
        audit_probe.observe_indices(&winners);
        active_sum += winners.len();
        t_cursor = eng.time() + 20;
    }

    let ew = eng.work();
    let work = WorkCounters {
        source_spikes: ew.source_spikes,
        synaptic_deliveries: ew.synaptic_deliveries,
        cell_updates: ew.cell_updates,
        plasticity_updates,
    };
    let activity_sparsity = if test.is_empty() || n_hidden == 0 {
        0.0
    } else {
        active_sum as f32 / (test.len() * n_hidden) as f32
    };

    EventSeedOutcome {
        accuracy: correct as f32 / test.len().max(1) as f32,
        activity_sparsity,
        work,
        wall_secs: wall.elapsed().as_secs_f64(),
        n_params: nnz,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_shd_engine_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    trial: &EncodedTrial,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
) -> (u32, Vec<CellId>, u64) {
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let saved_thresholds: Vec<f32> = hidden_cells.iter().map(|&c| eng.cell(c).theta).collect();
    for &c in &hidden_cells {
        eng.cell_mut(c).theta = f32::INFINITY;
    }

    let mut latest_at = t0;
    for ev in trial.spikes() {
        let at = t0.saturating_add(ev.t);
        latest_at = latest_at.max(at);
        eng.force_spike(ev.cell, at);
    }

    let selection_until = latest_at.saturating_add(eng.max_synaptic_delay().max(1));
    let _ = eng.step_until(selection_until);

    let scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&c| {
            eng.cell_mut(c).advance_to(selection_until);
            (c, eng.cell(c).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let winners = k_wta(&scores, area.k);
    for (&c, th) in hidden_cells.iter().zip(saved_thresholds) {
        eng.cell_mut(c).theta = th;
    }

    let winner_at = selection_until + 1;
    for &w in &winners {
        eng.force_spike(w, winner_at);
    }
    let readout_until = winner_at.saturating_add(eng.max_synaptic_delay().max(1) + 2);
    let _ = eng.step_until(readout_until);

    let mut best_class = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for c in 0..n_classes {
        let ro = readout0 + c as CellId;
        eng.cell_mut(ro).advance_to(readout_until);
        let v = eng.cell(ro).v;
        if v > best_v {
            best_v = v;
            best_class = c as u32;
        }
    }
    let correct = best_class == trial.label;

    let selected = readout0 + best_class;
    let action_at = readout_until.saturating_add(1);
    let delay = eng.max_synaptic_delay().max(1) + 4;

    let mut plasticity_apps = 0u64;
    if train {
        let reward = if correct { 1.0 } else { -1.0 };
        eng.force_spike(selected, action_at);
        let until_sel = action_at.saturating_add(delay);
        let _ = eng.step_until(until_sel);
        plasticity_apps =
            plasticity_apps.saturating_add(learner.update_counted(eng, Modulators::reward(reward)));
        clear_eligibility(eng);
        if !correct && (trial.label as usize) < n_classes {
            let target_ro = readout0 + trial.label;
            let target_at = until_sel.saturating_add(2);
            eng.force_spike(target_ro, target_at);
            let until_tgt = target_at.saturating_add(delay);
            let _ = eng.step_until(until_tgt);
            plasticity_apps = plasticity_apps
                .saturating_add(learner.update_counted(eng, Modulators::reward(1.0)));
            clear_eligibility(eng);
        }
    } else {
        eng.force_spike(selected, action_at);
        let _ = eng.step_until(action_at.saturating_add(delay));
    }

    // Trial isolation reset.
    let now = eng.time();
    let n_cells = eng.cells().len() as CellId;
    for cell_id in 0..n_cells {
        let cell = eng.cell_mut(cell_id);
        cell.v = 0.0;
        cell.v_dend = [0.0; binn_engine::K];
        cell.last = now;
    }
    clear_eligibility(eng);
    learner.reset_pairing_state();
    eng.close_inhibited_cycle();

    (best_class, winners, plasticity_apps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shd_event_runner_executes_engine_and_emits_disjoint_work_counters() {
        let cfg = ShdEventConfig::quick();
        let mut runner = ShdEventRunner::new();
        let report = runner.run(&cfg).expect("SHD event fixture sweep succeeds");
        assert_eq!(report.protocol_version, SHD_EVENT_PROTOCOL_VERSION);
        assert!(report.config_hash.starts_with(SHD_EVENT_HASH_PREFIX));
        assert!(report.input_encoding.contains("shd-passthrough"));
        assert!(report.encoder_info_loss.is_finite());
        assert_eq!(report.seeds.len(), cfg.n_seeds);
        assert!(
            report.total_event_work.source_spikes > 0,
            "Engine must process SHDEVT1 source spikes"
        );
        assert!(
            report.total_event_work.synaptic_deliveries > 0,
            "Engine must deliver synaptic events"
        );
        assert!(
            report.total_event_work.cell_updates > 0,
            "Engine must perform cell updates"
        );
        assert!(
            report.total_event_work.plasticity_updates > 0,
            "Engine must perform plasticity updates"
        );
        for rec in &report.emitted {
            assert!(rec.line.contains("input_encoding="));
            assert!(rec.line.contains("encoder_info_loss="));
        }
        let md = ShdEventRunner::render_markdown(&report, &cfg);
        assert!(md.contains("binn_engine::Engine"));
        assert!(md.contains("source_spikes"));
    }

    #[test]
    fn shd_event_runner_is_deterministic_across_repeated_runs() {
        let mut cfg = ShdEventConfig::quick();
        cfg.n_seeds = 1;
        let mut a = ShdEventRunner::new();
        let mut b = ShdEventRunner::new();
        let ra = a.run(&cfg).unwrap();
        let rb = b.run(&cfg).unwrap();
        assert_eq!(ra.config_hash, rb.config_hash);
        assert_eq!(ra.mean_event_accuracy, rb.mean_event_accuracy);
        assert_eq!(
            ra.mean_dense_baseline_accuracy,
            rb.mean_dense_baseline_accuracy
        );
        assert_eq!(ra.total_event_work, rb.total_event_work);
        assert_eq!(ra.seeds[0].event_work, rb.seeds[0].event_work);
    }
}
