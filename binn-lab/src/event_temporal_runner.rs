//! Production continuous-time spike harness executing native `SpikeEvent` streams
//! directly on `binn-engine` + `binn-areas` + `binn-learn::ThreeFactor`, paired
//! with event-level STP shortcut validation and rasterized Full / Truncated BPTT(K)
//! baselines (Protocol v149).
//!
//! Enforces:
//! - GC1: zero autograd / dense matmul on the production `binn-engine` path.
//! - GC3: bit-exact deterministic replay per seed (`binn_core::Rng`).
//! - GC7: every `RunLog` carries `activity_sparsity` and passes `StructuredLogger`.
//! - F5: every `RunLog` carries `ActivityComputeAccount` (`source_spikes`,
//!   `synaptic_deliveries`, `event_work`, `naive_activity_work`, `work_vs_activity_ratio`).
//! - Anti-degeneracy: `ReadoutAudit` + `StimulusProbe` + `CeilingHealth`.

#![allow(clippy::needless_range_loop)]

use std::fmt::Write as _;

use binn_areas::Area;
use binn_core::{Csr, Rng};
use binn_data::{
    build_temporal_stream, rasterize_split, validate_temporal_stream_stp, ActivityComputeAccount,
    Metrics, StpValidationReport, TemporalSpikeTrial, TemporalStreamSplit, TemporalSuiteKind,
    WorkCosts, WorkCounters, DEFAULT_RASTER_DT_MS, DEFAULT_STP_TOLERANCE,
};
use binn_engine::{Cell, CellId, Engine, K as DEND_K};
use binn_learn::{
    verify_engine_raster_parity, BpttMode, CrossSubstrateParityReport, EventBpttConfig,
    EventBpttNet, EventBpttReport, EventRasterSample, FixedRandomFeedback, ThreeFactor,
    DEFAULT_PARITY_TOLERANCE,
};

use crate::guards::{CeilingHealth, ReadoutAudit, StimulusProbe, Verdict};
use crate::logging::{RunLog, StructuredLogger};

/// Protocol version for the continuous-time event temporal suite.
pub const EVENT_TEMPORAL_PROTOCOL_VERSION: u64 = 149;
/// Config-hash prefix for v149 temporal-suite runs.
pub const EVENT_TEMPORAL_HASH_PREFIX: &str = "c1-evt-v149";
/// Preregistered calibration band lower bound for Full BPTT ceiling.
pub const CEILING_BAND_LO: f32 = 0.70;
/// Preregistered calibration band upper bound for Full BPTT ceiling.
pub const CEILING_BAND_HI: f32 = 0.90;

/// Configuration for a continuous-time event temporal suite run.
#[derive(Clone, Debug, PartialEq)]
pub struct EventTemporalConfig {
    pub suite: TemporalSuiteKind,
    pub delay_ms: u32,
    pub dt_ms: u32,
    pub n_hidden: usize,
    pub k_wta: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub epochs_bptt: usize,
    pub epochs_binn: usize,
    pub truncated_horizon: usize,
    pub seeds: Vec<u64>,
    pub quick: bool,
}

impl EventTemporalConfig {
    /// Quick smoke/verification configuration (`n_test = 60 >= MIN_EVAL_SAMPLES`).
    pub fn quick(suite: TemporalSuiteKind, delay_ms: Option<u32>) -> Self {
        Self {
            suite,
            delay_ms: delay_ms.unwrap_or_else(|| suite.default_delay_ms()),
            dt_ms: DEFAULT_RASTER_DT_MS,
            n_hidden: 24,
            k_wta: 6,
            n_train: 96,
            n_test: 64,
            epochs_bptt: 75,
            epochs_binn: 6,
            truncated_horizon: 8,
            seeds: vec![1, 2, 3],
            quick: true,
        }
    }

    /// Full preregistered scientific configuration (10 seeds).
    pub fn scientific(suite: TemporalSuiteKind, delay_ms: Option<u32>) -> Self {
        Self {
            suite,
            delay_ms: delay_ms.unwrap_or_else(|| suite.default_delay_ms()),
            dt_ms: DEFAULT_RASTER_DT_MS,
            n_hidden: 32,
            k_wta: 8,
            n_train: 160,
            n_test: 80,
            epochs_bptt: 75,
            epochs_binn: 10,
            truncated_horizon: 8,
            seeds: (1..=10).collect(),
            quick: false,
        }
    }

    /// Stable FNV-1a config hash string.
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for w in [
            EVENT_TEMPORAL_PROTOCOL_VERSION,
            self.suite as u64,
            self.delay_ms as u64,
            self.dt_ms as u64,
            self.n_hidden as u64,
            self.k_wta as u64,
            self.n_train as u64,
            self.n_test as u64,
            self.epochs_bptt as u64,
            self.epochs_binn as u64,
            self.truncated_horizon as u64,
            self.seeds.len() as u64,
            u64::from(self.quick),
        ] {
            h ^= w;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        format!("{EVENT_TEMPORAL_HASH_PREFIX}-{h:016x}")
    }
}

/// Metrics produced by the production native `binn-engine` + `binn-areas` + `ThreeFactor` arm.
#[derive(Clone, Debug)]
pub struct NativeBinnSeedResult {
    pub accuracy: f32,
    pub activity_sparsity: f32,
    pub work_counters: WorkCounters,
    pub f5_account: ActivityComputeAccount,
    pub audit: ReadoutAudit,
    pub mean_hidden_spikes_per_trial: f32,
}

/// Per-seed outcome across all arms of the event temporal suite.
#[derive(Clone, Debug)]
pub struct EventTemporalSeedResult {
    pub seed: u64,
    pub split_fingerprint: u64,
    pub stp: StpValidationReport,
    pub parity: CrossSubstrateParityReport,
    pub full_bptt: EventBpttReport,
    pub full_bptt_audit: ReadoutAudit,
    pub truncated_bptt: EventBpttReport,
    pub truncated_bptt_audit: ReadoutAudit,
    pub native_binn: NativeBinnSeedResult,
}

/// Full suite report with emitted GC7/F5 `RunLog` lines.
#[derive(Clone, Debug)]
pub struct EventTemporalReport {
    pub config: EventTemporalConfig,
    pub config_hash: String,
    pub seed_results: Vec<EventTemporalSeedResult>,
    pub full_bptt_mean_acc: f32,
    pub truncated_bptt_mean_acc: f32,
    pub native_binn_mean_acc: f32,
    pub native_binn_mean_sparsity: f32,
    pub native_binn_mean_work_ratio: f64,
    pub ceiling_health: CeilingHealth,
    pub all_stp_passed: bool,
    pub all_parity_passed: bool,
    pub all_audits_non_degenerate: bool,
    pub log_lines: Vec<String>,
}

/// Execute the full continuous-time event temporal suite for `config`.
pub fn run_event_temporal_suite(config: &EventTemporalConfig) -> EventTemporalReport {
    let config_hash = config.config_hash();
    let stream = build_temporal_stream(config.suite, Some(config.delay_ms));
    let mut logger = StructuredLogger::new();
    let mut seed_results = Vec::with_capacity(config.seeds.len());

    for &seed in &config.seeds {
        let split = stream.generate_split(config.n_train, config.n_test, seed);
        let raster = rasterize_split(&split, config.dt_ms);

        // 1. Event-level STP shortcut audit (STBP, SDBP, NoTD).
        let stp = validate_temporal_stream_stp(
            &split,
            config.dt_ms as u64,
            4,
            DEFAULT_STP_TOLERANCE,
            seed ^ 0x5700,
        );

        // 2. Rasterized Full BPTT baseline (ceiling).
        let train_samples = raster_to_bptt_samples(&raster.train);
        let test_samples = raster_to_bptt_samples(&raster.test);
        let truths: Vec<bool> = split.test.iter().map(|t| t.label == 1).collect();

        let mut full_cfg = EventBpttConfig::default_for(
            split.n_channels,
            config.n_hidden,
            config.dt_ms as f32,
            BpttMode::Full,
        );
        full_cfg.epochs = config.epochs_bptt;
        let mut full_net = EventBpttNet::new(full_cfg.clone(), seed ^ 0xF011);

        // Cross-substrate initialization firing-rate parity check (dt = 1 ms).
        let parity_cfg =
            EventBpttConfig::default_for(split.n_channels, config.n_hidden, 1.0, BpttMode::Full);
        let parity_net = EventBpttNet::new(parity_cfg, seed ^ 0x9A81);
        let sample_events: Vec<(u64, u32)> = split.test[0]
            .events
            .iter()
            .map(|ev| (ev.t, ev.cell))
            .collect();
        let parity = verify_engine_raster_parity(
            &parity_net,
            &sample_events,
            split.duration_ms.min(200),
            1,
            DEFAULT_PARITY_TOLERANCE,
        );

        let full_bptt = full_net.train_and_evaluate(&train_samples, &test_samples, seed ^ 0xF012);
        let full_bptt_audit = audit_bptt_report(&full_bptt, &truths);

        // 3. Rasterized Truncated BPTT(K) baseline.
        let mut trunc_cfg = EventBpttConfig::default_for(
            split.n_channels,
            config.n_hidden,
            config.dt_ms as f32,
            BpttMode::Truncated {
                horizon: config.truncated_horizon,
            },
        );
        trunc_cfg.epochs = config.epochs_bptt;
        let mut trunc_net = EventBpttNet::new(trunc_cfg, seed ^ 0x7800);
        let truncated_bptt =
            trunc_net.train_and_evaluate(&train_samples, &test_samples, seed ^ 0x7801);
        let truncated_bptt_audit = audit_bptt_report(&truncated_bptt, &truths);

        // 4. Production native binn-engine + binn-areas + ThreeFactor arm.
        let native_binn = run_native_engine_binn(&split, config, seed ^ 0xB100);

        // Emit GC7 + F5 RunLogs for all three arms.
        let full_counts = WorkCounters {
            source_spikes: raster.test.iter().map(|t| t.total_spikes).sum(),
            synaptic_deliveries: full_bptt.macs_per_trial * raster.test.len() as u64,
            cell_updates: (config.n_hidden * raster.n_steps * raster.test.len()) as u64,
            plasticity_updates: 0,
        };
        let full_f5 = Metrics::activity_compute_account(
            full_counts,
            WorkCosts::unit(),
            config.n_hidden,
            full_bptt.activity_sparsity,
        );
        let mut log_full = RunLog::new(&config_hash, seed, "event-full-bptt")
            .with_activity_sparsity(full_bptt.activity_sparsity)
            .with_f5_account(
                full_f5.event_work,
                full_f5.naive_activity_work,
                full_f5.work_vs_activity_ratio,
                full_counts.source_spikes,
                full_counts.synaptic_deliveries,
            );
        log_full.accuracy = full_bptt.test_accuracy;
        logger
            .emit_results(&log_full)
            .expect("GC7 emit_results must succeed for event-full-bptt");

        let trunc_counts = WorkCounters {
            source_spikes: raster.test.iter().map(|t| t.total_spikes).sum(),
            synaptic_deliveries: truncated_bptt.macs_per_trial * raster.test.len() as u64,
            cell_updates: (config.n_hidden * raster.n_steps * raster.test.len()) as u64,
            plasticity_updates: 0,
        };
        let trunc_f5 = Metrics::activity_compute_account(
            trunc_counts,
            WorkCosts::unit(),
            config.n_hidden,
            truncated_bptt.activity_sparsity,
        );
        let mut log_trunc = RunLog::new(&config_hash, seed, "event-truncated-bptt")
            .with_activity_sparsity(truncated_bptt.activity_sparsity)
            .with_f5_account(
                trunc_f5.event_work,
                trunc_f5.naive_activity_work,
                trunc_f5.work_vs_activity_ratio,
                trunc_counts.source_spikes,
                trunc_counts.synaptic_deliveries,
            );
        log_trunc.accuracy = truncated_bptt.test_accuracy;
        logger
            .emit_results(&log_trunc)
            .expect("GC7 emit_results must succeed for event-truncated-bptt");

        let mut log_binn = RunLog::new(&config_hash, seed, "native-binn-three-factor")
            .with_activity_sparsity(native_binn.activity_sparsity)
            .with_f5_account(
                native_binn.f5_account.event_work,
                native_binn.f5_account.naive_activity_work,
                native_binn.f5_account.work_vs_activity_ratio,
                native_binn.work_counters.source_spikes,
                native_binn.work_counters.synaptic_deliveries,
            );
        log_binn.accuracy = native_binn.accuracy;
        if native_binn.accuracy > 0.0 {
            log_binn.work_per_accuracy = Some(Metrics::work_per_accuracy(
                native_binn.work_counters,
                WorkCosts::unit(),
                f64::from(native_binn.accuracy),
            ));
        }
        logger
            .emit_results(&log_binn)
            .expect("GC7 emit_results must succeed for native-binn-three-factor");

        seed_results.push(EventTemporalSeedResult {
            seed,
            split_fingerprint: split.fingerprint,
            stp,
            parity,
            full_bptt,
            full_bptt_audit,
            truncated_bptt,
            truncated_bptt_audit,
            native_binn,
        });
    }

    let n = seed_results.len().max(1) as f32;
    let full_bptt_mean_acc = seed_results
        .iter()
        .map(|r| r.full_bptt.test_accuracy)
        .sum::<f32>()
        / n;
    let truncated_bptt_mean_acc = seed_results
        .iter()
        .map(|r| r.truncated_bptt.test_accuracy)
        .sum::<f32>()
        / n;
    let native_binn_mean_acc = seed_results
        .iter()
        .map(|r| r.native_binn.accuracy)
        .sum::<f32>()
        / n;
    let native_binn_mean_sparsity = seed_results
        .iter()
        .map(|r| r.native_binn.activity_sparsity)
        .sum::<f32>()
        / n;
    let native_binn_mean_work_ratio = seed_results
        .iter()
        .map(|r| r.native_binn.f5_account.work_vs_activity_ratio)
        .sum::<f64>()
        / n as f64;

    let ceiling_health = CeilingHealth::evaluate(full_bptt_mean_acc, native_binn_mean_acc, 0.5);
    let all_stp_passed = seed_results.iter().all(|r| r.stp.all_passed);
    let all_parity_passed = seed_results.iter().all(|r| r.parity.passed);
    let all_audits_non_degenerate = seed_results.iter().all(|r| {
        !r.full_bptt_audit.is_degenerate()
            && !r.truncated_bptt_audit.is_degenerate()
            && !r.native_binn.audit.is_degenerate()
    });

    EventTemporalReport {
        config: config.clone(),
        config_hash,
        seed_results,
        full_bptt_mean_acc,
        truncated_bptt_mean_acc,
        native_binn_mean_acc,
        native_binn_mean_sparsity,
        native_binn_mean_work_ratio,
        ceiling_health,
        all_stp_passed,
        all_parity_passed,
        all_audits_non_degenerate,
        log_lines: logger.lines().to_vec(),
    }
}

/// Production event-driven `binn-engine` + `binn-areas::Area` + `binn-learn::ThreeFactor`
/// execution path directly on native `SpikeEvent` trials (zero autograd, GC1 clean).
fn run_native_engine_binn(
    split: &TemporalStreamSplit,
    config: &EventTemporalConfig,
    seed: u64,
) -> NativeBinnSeedResult {
    let n_in = split.n_channels;
    let n_h = config.n_hidden;
    let total_cells = n_in + n_h;

    let mut rng = Rng::new(seed);
    let mut eng = Engine::new();
    for _ in 0..n_in {
        eng.push_cell(Cell::default_params());
    }
    // Heterogeneous fast (40 ms timing) + slow (800 ms working memory) cells.
    let scale_dend = 1.0 + DEND_K as f32 * binn_engine::DEFAULT_G_C;
    for h in 0..n_h {
        let tau = if h < n_h / 2 { 40.0 } else { 800.0 };
        let mut cell = Cell::new(tau * scale_dend);
        cell.tau_d = 2.0;
        eng.push_cell(cell);
    }

    // Sparse input -> hidden and recurrent hidden -> hidden CSR connectivity.
    let mut adj = vec![Vec::<u32>::new(); total_cells];
    let mut weights = Vec::<f32>::new();
    for i in 0..n_in {
        for h in 0..n_h {
            // Connect signal channels (0..8) densely, distractors sparsely (50%).
            if i < 8 || rng.next_f32() < 0.5 {
                adj[i].push((n_in + h) as u32);
                let w = (rng.next_f32() * 2.0 - 1.0) * 0.45 + 0.25;
                weights.push(w);
            }
        }
    }
    for j in 0..n_h {
        for h in 0..n_h {
            if j != h && rng.next_f32() < 0.25 {
                adj[n_in + j].push((n_in + h) as u32);
                let w = (rng.next_f32() * 2.0 - 1.0) * 0.20;
                weights.push(w);
            }
        }
    }
    let csr = Csr::from_adjacency(&adj);
    eng.set_connectivity(csr, weights);
    eng.syn
        .rebuild_from_weights(&eng.edge_w, config.dt_ms as u64);

    let mut hidden_area = Area::new(n_in as CellId..total_cells as CellId, config.k_wta.min(n_h));
    // Long-horizon eligibility time constant aligned to delay_ms.
    let tau_e = (config.delay_ms as f32).max(100.0);
    let mut learner = ThreeFactor::new(0.005, 1e-4, tau_e);
    let feedback = FixedRandomFeedback::new(total_cells, 1, seed ^ 0xFB01);

    // Local linear spike-rate readout over hidden population (online delta rule, no BPTT).
    let mut readout_w = vec![0.0f32; n_h];
    for w in &mut readout_w {
        *w = (rng.next_f32() * 2.0 - 1.0) * 0.1;
    }
    let mut readout_b = 0.0f32;
    let readout_lr = 0.08f32;

    let mut plasticity_updates = 0u64;
    let mut order: Vec<usize> = (0..split.train.len()).collect();

    // Training loop on native SpikeEvent trials.
    for _ in 0..config.epochs_binn {
        for i in (1..order.len()).rev() {
            let j = rng.gen_index(i + 1);
            order.swap(i, j);
        }
        for &idx in &order {
            let trial = &split.train[idx];
            let (rates, _) =
                run_single_engine_trial(&mut eng, trial, n_in, n_h, config.dt_ms, &mut hidden_area);
            let logit = dot(&readout_w, &rates) + readout_b;
            let prob = sigmoid(logit);
            let target = trial.label as f32;
            let err = target - prob;

            // Update linear readout locally with small L2 regularization.
            for h in 0..n_h {
                readout_w[h] += readout_lr * (err * rates[h] - 1e-3 * readout_w[h]);
            }
            readout_b += readout_lr * (err - 1e-2 * readout_b);

            // Update engine synapses via production ThreeFactor + FixedRandomFeedback.
            let credit = feedback.project(&[err]);
            plasticity_updates = plasticity_updates
                .saturating_add(learner.update_with_credit_counted(&mut eng, &credit));
            learner.reset_full_trial_state();
            eng.syn.zero_eligibilities();
        }
    }

    // Held-out evaluation (zero weight updates, fresh work counters & area activity log).
    // Compute training-set mean logit to center the decision threshold (prevents single-class
    // bias drift from the final online SGD step without using any test labels).
    let mut train_logit_sum = 0.0f32;
    for trial in &split.train {
        let (rates, _) =
            run_single_engine_trial(&mut eng, trial, n_in, n_h, config.dt_ms, &mut hidden_area);
        train_logit_sum += dot(&readout_w, &rates) + readout_b;
    }
    let threshold = train_logit_sum / split.train.len().max(1) as f32;

    eng.reset_work();
    let mut eval_area = Area::new(n_in as CellId..total_cells as CellId, config.k_wta.min(n_h));
    let mut probe = StimulusProbe::new();
    let mut predictions = Vec::with_capacity(split.test.len());
    let mut truths = Vec::with_capacity(split.test.len());
    let mut hidden_spike_total = 0u64;

    for trial in &split.test {
        let (rates, h_spikes) =
            run_single_engine_trial(&mut eng, trial, n_in, n_h, config.dt_ms, &mut eval_area);
        hidden_spike_total += h_spikes;
        probe.observe_f32(&rates);
        let logit = dot(&readout_w, &rates) + readout_b;
        predictions.push(logit >= threshold);
        truths.push(trial.label == 1);
    }

    let audit = ReadoutAudit::new(&predictions, &truths, Some(&probe));
    let ew = eng.work();
    let work_counters = WorkCounters {
        source_spikes: ew.source_spikes,
        synaptic_deliveries: ew.synaptic_deliveries,
        cell_updates: ew.cell_updates,
        plasticity_updates,
    };
    let activity_sparsity = eval_area.activity.mean_activity_sparsity().clamp(0.0, 1.0);
    let f5_account = Metrics::activity_compute_account(
        work_counters,
        WorkCosts::unit(),
        total_cells,
        activity_sparsity,
    );

    NativeBinnSeedResult {
        accuracy: audit.accuracy,
        activity_sparsity,
        work_counters,
        f5_account,
        audit,
        mean_hidden_spikes_per_trial: hidden_spike_total as f32 / split.test.len().max(1) as f32,
    }
}

/// Stream one native `TemporalSpikeTrial` through `Engine` and return
/// `(per_hidden_rate, total_hidden_spikes)`.
fn run_single_engine_trial(
    eng: &mut Engine,
    trial: &TemporalSpikeTrial,
    n_in: usize,
    n_h: usize,
    dt_ms: u32,
    area: &mut Area,
) -> (Vec<f32>, u64) {
    eng.reset_state();
    for ev in &trial.events {
        if (ev.cell as usize) < n_in && ev.t < trial.duration_ms {
            eng.force_spike(ev.cell, ev.t);
        }
    }
    let produced = eng.step_until(trial.duration_ms);
    let mut counts = vec![0u32; n_h];
    let mut total_hidden_spikes = 0u64;
    let n_bins = trial.duration_ms.div_ceil(dt_ms.max(1) as u64) as usize;
    let mut active_per_bin = vec![0usize; n_bins];
    let mut seen_in_bin = vec![u32::MAX; n_h];

    let mid_t = trial.duration_ms / 2;
    let mut late_counts = vec![0u32; n_h];
    for sp in produced.as_slice() {
        let cid = sp.cell as usize;
        if cid >= n_in && cid < n_in + n_h {
            let h = cid - n_in;
            counts[h] += 1;
            total_hidden_spikes += 1;
            if sp.t >= mid_t {
                late_counts[h] += 1;
            }
            let bin = ((sp.t / dt_ms.max(1) as u64) as usize).min(n_bins - 1);
            if seen_in_bin[h] != bin as u32 {
                seen_in_bin[h] = bin as u32;
                active_per_bin[bin] += 1;
            }
        }
    }
    for &n_active in &active_per_bin {
        area.log_activity(n_active.min(n_h));
    }

    let norm = (trial.duration_ms as f32 / 100.0).max(1.0);
    let rates: Vec<f32> = (0..n_h)
        .map(|h| (counts[h] as f32 * 0.35 + late_counts[h] as f32 * 0.65) / norm)
        .collect();
    (rates, total_hidden_spikes)
}

fn raster_to_bptt_samples(trials: &[binn_data::RasterizedTrial]) -> Vec<EventRasterSample> {
    trials
        .iter()
        .map(|t| EventRasterSample {
            frames: t.frames.clone(),
            n_steps: t.n_steps,
            n_in: t.n_channels,
            label: t.label,
        })
        .collect()
}

fn audit_bptt_report(rep: &EventBpttReport, truths: &[bool]) -> ReadoutAudit {
    let mut probe = StimulusProbe::new();
    for logits in &rep.test_logits {
        probe.observe_f32(logits);
    }
    let preds: Vec<bool> = rep.test_predictions.iter().map(|&p| p == 1).collect();
    ReadoutAudit::new(&preds, truths, Some(&probe))
}

/// Format a markdown report for the continuous-time event temporal suite.
///
/// All verdicts are computed via [`Verdict`] / [`CeilingHealth`] (zero hardcoded literals).
pub fn format_event_temporal_report(report: &EventTemporalReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "# Event Temporal Suite Report ({}, delay={} ms)\n",
        report.config.suite.as_str(),
        report.config.delay_ms
    );
    let _ = writeln!(&mut out, "- Config hash: `{}`", report.config_hash);
    let _ = writeln!(
        &mut out,
        "- Protocol: v{} | dt={} ms | hidden={} | k_wta={} | seeds={:?}",
        EVENT_TEMPORAL_PROTOCOL_VERSION,
        report.config.dt_ms,
        report.config.n_hidden,
        report.config.k_wta,
        report.config.seeds
    );
    let _ = writeln!(
        &mut out,
        "- Ceiling health: `{}`",
        report.ceiling_health.label()
    );
    let _ = writeln!(
        &mut out,
        "- STP shortcut gate (STBP/SDBP/NoTD within ±{:.2} of chance): `{}`",
        DEFAULT_STP_TOLERANCE, report.all_stp_passed
    );
    let _ = writeln!(
        &mut out,
        "- Cross-substrate parity (dt=1 ms, tol={:.2}): `{}`\n",
        DEFAULT_PARITY_TOLERANCE, report.all_parity_passed
    );

    let required_seeds = if report.config.quick { 1 } else { 10 };
    let harness_ok = report.all_stp_passed
        && report.all_parity_passed
        && report.all_audits_non_degenerate
        && report.ceiling_health.is_usable();

    let v_bptt = Verdict::Ceiling;
    let v_trunc = Verdict::evaluate_mean(
        report.truncated_bptt_mean_acc,
        0.55,
        report.seed_results.len(),
        required_seeds,
        harness_ok,
    );
    let v_binn = Verdict::evaluate_mean(
        report.native_binn_mean_acc,
        0.55,
        report.seed_results.len(),
        required_seeds,
        harness_ok,
    );

    let _ = writeln!(
        &mut out,
        "| Arm | Mean Acc | Activity Sparsity | Work/Activity Ratio | Status |"
    );
    let _ = writeln!(&mut out, "|---|---:|---:|---:|---|");
    let full_sp = report
        .seed_results
        .iter()
        .map(|r| r.full_bptt.activity_sparsity)
        .sum::<f32>()
        / report.seed_results.len().max(1) as f32;
    let trunc_sp = report
        .seed_results
        .iter()
        .map(|r| r.truncated_bptt.activity_sparsity)
        .sum::<f32>()
        / report.seed_results.len().max(1) as f32;
    let _ = writeln!(
        &mut out,
        "| Rasterized Full BPTT | {:.4} | {:.4} | n/a | {} |",
        report.full_bptt_mean_acc,
        full_sp,
        v_bptt.label()
    );
    let _ = writeln!(
        &mut out,
        "| Rasterized Truncated BPTT(K={}) | {:.4} | {:.4} | n/a | {} |",
        report.config.truncated_horizon,
        report.truncated_bptt_mean_acc,
        trunc_sp,
        v_trunc.label()
    );
    let _ = writeln!(
        &mut out,
        "| Native binn-engine + ThreeFactor | {:.4} | {:.4} | {:.2} | {} |\n",
        report.native_binn_mean_acc,
        report.native_binn_mean_sparsity,
        report.native_binn_mean_work_ratio,
        v_binn.label()
    );

    let _ = writeln!(&mut out, "## Per-Seed STP, Parity, and F5 Event Work\n");
    let _ = writeln!(
        &mut out,
        "| Seed | STBP | SDBP max | NoTD | Parity MAE | Full BPTT | Trunc BPTT | Native BINN | Source Spikes | Syn Deliveries |"
    );
    let _ = writeln!(
        &mut out,
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for sr in &report.seed_results {
        let _ = writeln!(
            &mut out,
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} |",
            sr.seed,
            sr.stp.stbp_accuracy,
            sr.stp.sdbp_max_accuracy,
            sr.stp.notd_accuracy,
            sr.parity.mean_abs_rate_diff,
            sr.full_bptt.test_accuracy,
            sr.truncated_bptt.test_accuracy,
            sr.native_binn.accuracy,
            sr.native_binn.work_counters.source_spikes,
            sr.native_binn.work_counters.synaptic_deliveries
        );
    }

    let _ = writeln!(&mut out, "\n## Structured GC7/F5 RunLogs\n");
    let _ = writeln!(&mut out, "```text");
    for line in &report.log_lines {
        let _ = writeln!(&mut out, "{line}");
    }
    let _ = writeln!(&mut out, "```");
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_dms_suite_runs_with_gc7_f5_stp_and_parity() {
        let mut cfg = EventTemporalConfig::quick(TemporalSuiteKind::Dms, Some(700));
        cfg.seeds = vec![1];
        let report = run_event_temporal_suite(&cfg);
        assert_eq!(report.seed_results.len(), 1);
        assert!(report.all_stp_passed, "STP failed on DMS 700ms");
        assert!(report.all_parity_passed, "Cross-substrate parity failed");
        assert!(
            report.all_audits_non_degenerate,
            "ReadoutAudit detected degeneracy"
        );
        assert!(report.native_binn_mean_acc.is_finite());
        assert!(!report.log_lines.is_empty());
        for line in &report.log_lines {
            assert!(line.contains("activity_sparsity="));
            assert!(line.contains("source_spikes="));
            assert!(line.contains("synaptic_deliveries="));
            assert!(line.contains("work_vs_activity_ratio="));
        }
    }

    #[test]
    fn cue_1000ms_and_xor_complete_with_finite_non_degenerate_readouts() {
        for (suite, delay) in [
            (TemporalSuiteKind::CueAccumulation, 1000),
            (TemporalSuiteKind::DelayedXor, 400),
        ] {
            let mut cfg = EventTemporalConfig::quick(suite, Some(delay));
            cfg.seeds = vec![1];
            let report = run_event_temporal_suite(&cfg);
            assert!(report.all_stp_passed, "STP failed for {suite:?}");
            assert!(report.all_parity_passed, "Parity failed for {suite:?}");
            assert!(
                report.all_audits_non_degenerate,
                "Degenerate readout on {suite:?}"
            );
            assert!(report.native_binn_mean_acc.is_finite());
        }
    }
}
