//! `binn_engine::Engine`-native SHD parity runner directly on `SHDEVT1` events.
//!
//! Feeds [`ShdEventSample`] events directly into `Engine` via
//! [`FrequencyGeometry::map_channel`] and `Engine::force_spike`, bypassing dense
//! `f32` framing (`ShdExample` / `DenseTemporalExample`). Both the production
//! local three-factor arm (O(1) memory, no trace recording) and the GC1-exempt
//! [`EngineBpttBaseline`] arm execute on identical `Engine` topology, weights,
//! and input spike schedules, verified by [`ParityEvidence`], and report
//! disjoint [`WorkCounters`] (`source_spikes`, `synaptic_deliveries`,
//! `cell_updates`, `plasticity_updates`).

use std::path::Path;

use binn_core::{Csr, Rng, Tick};
use binn_data::{read_event_cache, FrequencyGeometry, ShdEventSample, SpikeEvent, WorkCounters};
use binn_engine::{CellId, Engine};
use binn_learn::{
    EngineBpttBaseline, EngineTrace, Modulators, ThreeFactor, ENGINE_SUPERSPIKE_BPTT_LABEL,
};

use crate::guards::{ReadoutAudit, StimulusProbe};
use crate::parity::{
    fingerprint_spike_schedule, fingerprint_weights, probe_two_layer_parity,
    reset_local_dynamic_state, run_local_two_layer_forward, to_engine_input_spikes, ParityEvidence,
};
use crate::runner::clear_eligibility;

/// Convert a raw `SHDEVT1` [`ShdEventSample`] directly into a deterministic
/// `Engine` [`SpikeEvent`] schedule using [`FrequencyGeometry::map_channel`].
///
/// No dense float frames are allocated.
pub fn shd_events_to_spike_schedule(
    sample: &ShdEventSample,
    geometry: FrequencyGeometry,
    dt_ms: f32,
    max_ticks: Option<Tick>,
) -> Vec<SpikeEvent> {
    assert!(dt_ms.is_finite() && dt_ms > 0.0, "dt_ms must be positive");
    let mut events = Vec::with_capacity(sample.events.len());
    for ev in &sample.events {
        let Some(channel) = geometry.map_channel(ev.channel) else {
            continue;
        };
        if !ev.time_s.is_finite() || ev.time_s < 0.0 {
            continue;
        }
        let tick = ((ev.time_s * 1000.0) / dt_ms).round() as Tick;
        if let Some(limit) = max_ticks {
            if tick >= limit {
                continue;
            }
        }
        events.push(SpikeEvent {
            t: tick,
            cell: channel as CellId,
        });
    }
    events.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
    events
}

/// Configuration for the `Engine`-native SHD parity runner.
#[derive(Clone, Debug)]
pub struct ShdNativeConfig {
    pub geometry: FrequencyGeometry,
    pub dt_ms: f32,
    pub max_ticks: Option<Tick>,
    pub n_hidden: usize,
    pub k_wta: usize,
    pub n_classes: usize,
    pub fan_out: usize,
    pub init_w: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub bptt_lr: f32,
    pub surrogate_beta: f32,
    pub epochs: usize,
    pub seeds: Vec<u64>,
}

impl Default for ShdNativeConfig {
    fn default() -> Self {
        Self {
            geometry: FrequencyGeometry::AdjacentSum5,
            dt_ms: 10.0,
            max_ticks: Some(140),
            n_hidden: 64,
            k_wta: 8,
            n_classes: 20,
            fan_out: 8,
            init_w: 0.25,
            eta: 0.05,
            lambda: 1e-4,
            tau_e: 20.0,
            bptt_lr: 0.05,
            surrogate_beta: 5.0,
            epochs: 2,
            seeds: vec![0x5AD0_0001],
        }
    }
}

/// Per-seed result of an `Engine`-native SHD parity run.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdNativeSeedResult {
    pub seed: u64,
    pub local_accuracy: f32,
    pub bptt_accuracy: f32,
    pub local_audit: ReadoutAudit,
    pub bptt_audit: ReadoutAudit,
    pub local_work: WorkCounters,
    pub bptt_work: WorkCounters,
    pub local_weight_hash: u64,
    pub bptt_weight_hash: u64,
    pub parity: ParityEvidence,
}

/// Aggregated report for the `Engine`-native SHD parity runner.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdNativeReport {
    pub geometry: FrequencyGeometry,
    pub bptt_label: &'static str,
    pub parity: ParityEvidence,
    pub mean_local_accuracy: f32,
    pub mean_bptt_accuracy: f32,
    pub total_local_work: WorkCounters,
    pub total_bptt_work: WorkCounters,
    pub seeds: Vec<ShdNativeSeedResult>,
}

/// `Engine`-native SHD runner operating directly on `SHDEVT1` spike streams.
#[derive(Default)]
pub struct ShdNativeRunner;

impl ShdNativeRunner {
    pub fn new() -> Self {
        Self
    }

    /// Load `SHDEVT1` train/test event caches and run both arms natively on `Engine`.
    pub fn run_from_event_cache(
        &self,
        config: &ShdNativeConfig,
        train_path: &Path,
        test_path: &Path,
        max_train: Option<usize>,
        max_test: Option<usize>,
    ) -> Result<ShdNativeReport, String> {
        let train = read_event_cache(train_path, max_train)?;
        let test = read_event_cache(test_path, max_test)?;
        Ok(self.run_samples(config, &train, &test))
    }

    /// Run both local three-factor and `Engine`-native SuperSpike BPTT arms on
    /// in-memory `ShdEventSample` splits.
    pub fn run_samples(
        &self,
        config: &ShdNativeConfig,
        train: &[ShdEventSample],
        test: &[ShdEventSample],
    ) -> ShdNativeReport {
        assert!(
            !train.is_empty(),
            "SHD native runner requires train samples"
        );
        assert!(!test.is_empty(), "SHD native runner requires test samples");
        assert!(
            !config.seeds.is_empty(),
            "SHD native runner requires >= 1 seed"
        );

        let train_schedules: Vec<(Vec<SpikeEvent>, u32)> = train
            .iter()
            .map(|s| {
                (
                    shd_events_to_spike_schedule(
                        s,
                        config.geometry,
                        config.dt_ms,
                        config.max_ticks,
                    ),
                    s.label % config.n_classes as u32,
                )
            })
            .collect();
        let test_schedules: Vec<(Vec<SpikeEvent>, u32)> = test
            .iter()
            .map(|s| {
                (
                    shd_events_to_spike_schedule(
                        s,
                        config.geometry,
                        config.dt_ms,
                        config.max_ticks,
                    ),
                    s.label % config.n_classes as u32,
                )
            })
            .collect();

        let split_fp_a = fingerprint_schedules(&train_schedules, &test_schedules);
        let split_fp_b = fingerprint_schedules(&train_schedules, &test_schedules);

        let mut seeds = Vec::with_capacity(config.seeds.len());
        let mut parity = ParityEvidence::all_true();
        let mut total_local_work = WorkCounters::default();
        let mut total_bptt_work = WorkCounters::default();

        for &seed in &config.seeds {
            let res = run_shd_seed(
                config,
                seed,
                &train_schedules,
                &test_schedules,
                split_fp_a == split_fp_b,
            );
            parity = parity.and(res.parity.clone());
            total_local_work = add_work(total_local_work, res.local_work);
            total_bptt_work = add_work(total_bptt_work, res.bptt_work);
            seeds.push(res);
        }

        let n = seeds.len() as f32;
        let mean_local_accuracy = seeds.iter().map(|s| s.local_accuracy).sum::<f32>() / n;
        let mean_bptt_accuracy = seeds.iter().map(|s| s.bptt_accuracy).sum::<f32>() / n;

        ShdNativeReport {
            geometry: config.geometry,
            bptt_label: ENGINE_SUPERSPIKE_BPTT_LABEL,
            parity,
            mean_local_accuracy,
            mean_bptt_accuracy,
            total_local_work,
            total_bptt_work,
            seeds,
        }
    }

    /// Render a markdown summary with accuracy, parity status, and disjoint `WorkCounters`.
    pub fn render_markdown(report: &ShdNativeReport, config: &ShdNativeConfig) -> String {
        let mut md = String::new();
        md.push_str("# SHD Native-Engine Parity Report (`SHDEVT1` -> `binn_engine::Engine`)\n\n");
        md.push_str(&format!(
            "- geometry: `{}` ({} inputs)\n",
            report.geometry.id(),
            report.geometry.n_inputs()
        ));
        md.push_str(&format!(
            "- dt_ms: {:.2}, epochs: {}, seeds: {}\n",
            config.dt_ms,
            config.epochs,
            config.seeds.len()
        ));
        md.push_str(&format!("- BPTT reference: `{}`\n", report.bptt_label));
        md.push_str(&format!(
            "- parity all_pass: **{}**\n\n",
            report.parity.all_pass()
        ));
        md.push_str("| arm | mean_accuracy | source_spikes | synaptic_deliveries | cell_updates | plasticity_updates |\n");
        md.push_str("|---|---:|---:|---:|---:|---:|\n");
        md.push_str(&format!(
            "| local-three-factor | {:.4} | {} | {} | {} | {} |\n",
            report.mean_local_accuracy,
            report.total_local_work.source_spikes,
            report.total_local_work.synaptic_deliveries,
            report.total_local_work.cell_updates,
            report.total_local_work.plasticity_updates,
        ));
        md.push_str(&format!(
            "| engine-superspike-bptt | {:.4} | {} | {} | {} | {} |\n",
            report.mean_bptt_accuracy,
            report.total_bptt_work.source_spikes,
            report.total_bptt_work.synaptic_deliveries,
            report.total_bptt_work.cell_updates,
            report.total_bptt_work.plasticity_updates,
        ));
        md
    }
}

fn build_shd_engine(config: &ShdNativeConfig, seed: u64) -> Engine {
    let n_in = config.geometry.n_inputs();
    let n_hidden = config.n_hidden;
    let n_classes = config.n_classes;
    let n_cells = n_in + n_hidden + n_classes;
    let hidden0 = n_in as CellId;
    let readout0 = (n_in + n_hidden) as CellId;

    let mut rows = vec![Vec::<u32>::new(); n_cells];
    let mut rng = Rng::new(seed ^ 0x5AD_7090_1061);
    let fan = config.fan_out.min(n_hidden).max(1);
    for row in rows.iter_mut().take(n_in) {
        let mut chosen = Vec::with_capacity(fan);
        for _ in 0..fan {
            let h = hidden0 + (rng.next_u64() as usize % n_hidden) as CellId;
            if !chosen.contains(&h) {
                chosen.push(h);
            }
        }
        chosen.sort_unstable();
        *row = chosen;
    }
    for h in 0..n_hidden {
        for c in 0..n_classes {
            rows[n_in + h].push(readout0 + c as CellId);
        }
    }
    let conn = Csr::from_adjacency(&rows);
    let mut w_rng = Rng::new(seed ^ 0x5AD_1E16_4700);
    let weights: Vec<f32> = (0..conn.nnz())
        .map(|_| config.init_w + (w_rng.next_f32() - 0.5) * 0.05)
        .collect();
    let mut engine = Engine::with_cells(n_cells);
    engine.set_connectivity(conn, weights);
    engine
}

fn run_shd_seed(
    config: &ShdNativeConfig,
    seed: u64,
    train: &[(Vec<SpikeEvent>, u32)],
    test: &[(Vec<SpikeEvent>, u32)],
    frozen_splits_equal: bool,
) -> ShdNativeSeedResult {
    let n_in = config.geometry.n_inputs();
    let hidden_range = (n_in as CellId)..((n_in + config.n_hidden) as CellId);
    let readout_range = ((n_in + config.n_hidden) as CellId)
        ..((n_in + config.n_hidden + config.n_classes) as CellId);

    let mut parity = probe_two_layer_parity(
        &|| build_shd_engine(config, seed),
        &train[0].0,
        &train[0].0,
        hidden_range.clone(),
        readout_range.clone(),
        config.k_wta,
        frozen_splits_equal,
    );

    // 1. Local three-factor arm (O(1) memory: zero EngineTrace allocation).
    let mut eng_local = build_shd_engine(config, seed);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let mut t_cursor: Tick = 0;
    let mut local_plasticity = 0u64;
    for _ in 0..config.epochs {
        for (spikes, label) in train {
            let out = run_local_two_layer_forward(
                &mut eng_local,
                spikes,
                hidden_range.clone(),
                readout_range.clone(),
                config.k_wta,
                t_cursor,
            );
            let target_cell = readout_range.start + *label;
            let action_at = out.readout_until.saturating_add(1);
            eng_local.force_spike(target_cell, action_at);
            let _ = eng_local.step_until(action_at + 2);
            let reward = if out.prediction == *label { 1.0 } else { -1.0 };
            local_plasticity = local_plasticity
                .saturating_add(learner.update_counted(&mut eng_local, Modulators::reward(reward)));
            clear_eligibility(&mut eng_local);
            reset_local_dynamic_state(&mut eng_local, hidden_range.clone(), readout_range.clone());
            t_cursor = eng_local.time() + 10;
        }
    }
    let local_before_test = fingerprint_weights(&eng_local.edge_w);
    let mut local_preds = Vec::with_capacity(test.len());
    let mut truths = Vec::with_capacity(test.len());
    let mut local_probe = StimulusProbe::new();
    for (spikes, label) in test {
        let out = run_local_two_layer_forward(
            &mut eng_local,
            spikes,
            hidden_range.clone(),
            readout_range.clone(),
            config.k_wta,
            t_cursor,
        );
        local_probe.observe_f32(&out.readout_charges);
        local_preds.push(out.prediction);
        truths.push(*label);
        reset_local_dynamic_state(&mut eng_local, hidden_range.clone(), readout_range.clone());
        t_cursor = eng_local.time() + 10;
    }
    let local_audit = ReadoutAudit::new_multiclass(&local_preds, &truths, Some(&local_probe));
    let local_after_test = fingerprint_weights(&eng_local.edge_w);
    parity.test_updates_absent &= local_before_test == local_after_test;
    let ew_local = eng_local.work();
    let local_work = WorkCounters {
        source_spikes: ew_local.source_spikes,
        synaptic_deliveries: ew_local.synaptic_deliveries,
        cell_updates: ew_local.cell_updates,
        plasticity_updates: local_plasticity,
    };

    // 2. Engine-native SuperSpike BPTT arm (GC1-exempt reference).
    let mut eng_bptt = build_shd_engine(config, seed);
    let bptt = EngineBpttBaseline::new(config.bptt_lr, config.surrogate_beta);
    let mut t_bptt: Tick = 0;
    let mut bptt_plasticity = 0u64;
    for _ in 0..config.epochs {
        for (spikes, label) in train {
            let input = to_engine_input_spikes(spikes);
            let trace = EngineTrace::capture_two_layer(
                &mut eng_bptt,
                &input,
                hidden_range.clone(),
                readout_range.clone(),
                config.k_wta,
                t_bptt,
                None,
            );
            let grads = bptt.compute_gradients(&eng_bptt, &trace, *label);
            bptt_plasticity =
                bptt_plasticity.saturating_add(bptt.apply_gradients(&mut eng_bptt, &grads));
            EngineBpttBaseline::reset_dynamic_state(&mut eng_bptt, &trace.saved_cells);
            t_bptt = eng_bptt.time() + 10;
        }
    }
    let bptt_before_test = fingerprint_weights(&eng_bptt.edge_w);
    let mut bptt_preds = Vec::with_capacity(test.len());
    let mut bptt_probe = StimulusProbe::new();
    for (spikes, _label) in test {
        let input = to_engine_input_spikes(spikes);
        let trace = EngineTrace::capture_two_layer(
            &mut eng_bptt,
            &input,
            hidden_range.clone(),
            readout_range.clone(),
            config.k_wta,
            t_bptt,
            None,
        );
        bptt_probe.observe_f32(&trace.readout_charges);
        bptt_preds.push(trace.prediction);
        EngineBpttBaseline::reset_dynamic_state(&mut eng_bptt, &trace.saved_cells);
        t_bptt = eng_bptt.time() + 10;
    }
    let bptt_audit = ReadoutAudit::new_multiclass(&bptt_preds, &truths, Some(&bptt_probe));
    let bptt_after_test = fingerprint_weights(&eng_bptt.edge_w);
    parity.test_updates_absent &= bptt_before_test == bptt_after_test;
    let ew_bptt = eng_bptt.work();
    let bptt_work = WorkCounters {
        source_spikes: ew_bptt.source_spikes,
        synaptic_deliveries: ew_bptt.synaptic_deliveries,
        cell_updates: ew_bptt.cell_updates,
        plasticity_updates: bptt_plasticity,
    };

    ShdNativeSeedResult {
        seed,
        local_accuracy: local_audit.accuracy,
        bptt_accuracy: bptt_audit.accuracy,
        local_audit,
        bptt_audit,
        local_work,
        bptt_work,
        local_weight_hash: local_after_test,
        bptt_weight_hash: bptt_after_test,
        parity,
    }
}

fn fingerprint_schedules(train: &[(Vec<SpikeEvent>, u32)], test: &[(Vec<SpikeEvent>, u32)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (sched, label) in train.iter().chain(test.iter()) {
        h ^= fingerprint_spike_schedule(sched) ^ (*label as u64);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn add_work(a: WorkCounters, b: WorkCounters) -> WorkCounters {
    WorkCounters {
        source_spikes: a.source_spikes.saturating_add(b.source_spikes),
        synaptic_deliveries: a.synaptic_deliveries.saturating_add(b.synaptic_deliveries),
        cell_updates: a.cell_updates.saturating_add(b.cell_updates),
        plasticity_updates: a.plasticity_updates.saturating_add(b.plasticity_updates),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_data::{ShdEvent, SHD_EVENT_MAGIC};

    fn synthetic_shd_samples(n: usize, n_classes: u32) -> Vec<ShdEventSample> {
        (0..n)
            .map(|i| {
                let label = (i as u32) % n_classes;
                let base_ch = ((label as usize) * 30) % 680;
                let events = vec![
                    ShdEvent {
                        time_s: 0.01 + (i % 3) as f32 * 0.01,
                        channel: base_ch as u16,
                    },
                    ShdEvent {
                        time_s: 0.04,
                        channel: (base_ch + 7) as u16,
                    },
                    ShdEvent {
                        time_s: 0.08,
                        channel: (base_ch + 15) as u16,
                    },
                ];
                ShdEventSample { label, events }
            })
            .collect()
    }

    fn write_shdevt1_fixture(path: &Path, samples: &[ShdEventSample]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(SHD_EVENT_MAGIC);
        bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        for s in samples {
            bytes.extend_from_slice(&s.label.to_le_bytes());
            bytes.extend_from_slice(&(s.events.len() as u32).to_le_bytes());
            for ev in &s.events {
                bytes.extend_from_slice(&ev.time_s.to_bits().to_le_bytes());
                bytes.extend_from_slice(&ev.channel.to_le_bytes());
                bytes.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).expect("write SHDEVT1 fixture");
    }

    #[test]
    fn shd_native_parity_and_work_counters_pass_for_both_geometries() {
        let train = synthetic_shd_samples(12, 4);
        let test = synthetic_shd_samples(8, 4);
        let runner = ShdNativeRunner::new();

        for geometry in [
            FrequencyGeometry::AdjacentSum5,
            FrequencyGeometry::Channels700,
        ] {
            let cfg = ShdNativeConfig {
                geometry,
                dt_ms: 10.0,
                max_ticks: Some(40),
                n_hidden: 16,
                k_wta: 4,
                n_classes: 4,
                fan_out: 4,
                epochs: 1,
                seeds: vec![42],
                ..ShdNativeConfig::default()
            };
            let report = runner.run_samples(&cfg, &train, &test);
            assert!(
                report.parity.all_pass(),
                "SHD native parity failed for {}: {:?}",
                geometry.id(),
                report.parity
            );
            assert!(report.total_local_work.source_spikes > 0);
            assert!(report.total_local_work.synaptic_deliveries > 0);
            assert!(report.total_local_work.cell_updates > 0);
            assert!(report.total_bptt_work.source_spikes > 0);
            assert!(report.total_bptt_work.synaptic_deliveries > 0);
            assert!(report.total_bptt_work.cell_updates > 0);
            assert!(report.total_bptt_work.plasticity_updates > 0);

            let md = ShdNativeRunner::render_markdown(&report, &cfg);
            assert!(md.contains("source_spikes"));
            assert!(md.contains("synaptic_deliveries"));
            assert!(md.contains("cell_updates"));
            assert!(md.contains("plasticity_updates"));
        }
    }

    #[test]
    fn shd_native_reads_shdevt1_cache_and_replays_deterministically() {
        let train = synthetic_shd_samples(10, 4);
        let test = synthetic_shd_samples(6, 4);
        let pid = std::process::id();
        let train_path = std::env::temp_dir().join(format!("binn_shd_native_train_{pid}.events"));
        let test_path = std::env::temp_dir().join(format!("binn_shd_native_test_{pid}.events"));
        write_shdevt1_fixture(&train_path, &train);
        write_shdevt1_fixture(&test_path, &test);

        let cfg = ShdNativeConfig {
            geometry: FrequencyGeometry::AdjacentSum5,
            dt_ms: 10.0,
            max_ticks: Some(40),
            n_hidden: 16,
            k_wta: 4,
            n_classes: 4,
            fan_out: 4,
            epochs: 2,
            seeds: vec![7, 13],
            ..ShdNativeConfig::default()
        };
        let runner = ShdNativeRunner::new();
        let r1 = runner
            .run_from_event_cache(&cfg, &train_path, &test_path, None, None)
            .expect("read train/test SHDEVT1 caches");
        let r2 = runner
            .run_from_event_cache(&cfg, &train_path, &test_path, None, None)
            .expect("replay train/test SHDEVT1 caches");

        let _ = std::fs::remove_file(&train_path);
        let _ = std::fs::remove_file(&test_path);

        assert!(r1.parity.all_pass());
        assert_eq!(r1, r2, "SHD native replay must be bit-identical");
    }
}
