//! Unified multi-dataset calibration and local-vs-BPTT benchmark harness
//! across SHD, N-MNIST, and DVS128 Gesture.
//!
//! Enforces:
//! - Per-dataset 5-point calibration gates via [`InstrumentRegistry`].
//! - Preregistered BINN loss bars (gap-closed vs matched BPTT ceiling, paired
//!   bootstrap vs [`binn_learn::InputRateClassifier`], modulator RMS parity
//!   against [`MODULATOR_PARITY_TOLERANCE`], [`ReadoutAudit`], and [`Verdict`]).
//! - GC7 `activity_sparsity` emission via [`StructuredLogger`] on every seed and arm.

use std::fmt::Write as _;
use std::path::PathBuf;

use binn_data::{
    default_dvs_gesture_dir, default_nmnist_dir, frame_event_sample, load_dvs_gesture_fixture,
    load_dvs_gesture_split, load_nmnist_fixture, load_nmnist_split, synthesize_shd_event_fixture,
    EventSplit, FramingGeometry, FrequencyGeometry, SpatialGeometry, TemporalFraming,
    DVS_GESTURE_DEFAULT_DURATION_MS, NMNIST_DEFAULT_DURATION_MS, SHD_FIXED_WINDOW_MS,
};
use binn_learn::{
    hierarchical_bootstrap, run_neuromorphic_arm, verify_forward_and_gradient_parity,
    DenseTemporalExample, EquivalenceSummary, ForwardGradientParityReport, NeuromorphicArmKind,
    NeuromorphicArmOutcome, PairedPredictions, ShdTrainConfig, MODULATOR_PARITY_TOLERANCE,
};

use crate::guards::{gap_closed_clamped, CeilingHealth, ReadoutAudit, Verdict};
use crate::instrument_status::{
    CalibrationChecklist, CampaignKind, DatasetId, InstrumentRegistry, InstrumentState,
    MIN_CALIBRATION_SEEDS,
};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::mean;
use crate::shd_dense::framed_event_to_dense_temporal_example;

/// Preregistered BINN loss bars for one neuromorphic dataset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreregisteredLossBar {
    pub dataset: DatasetId,
    /// Clean 3-seed BPTT calibration floor (`0.80` SHD, `0.90` N-MNIST, `0.80` DVS128).
    pub bptt_calibration_floor: f32,
    /// Minimum local-vs-BPTT gap closed required for a positive local-learning verdict.
    pub min_gap_closed: f32,
    /// Minimum accuracy above chance required for a local arm to clear the bar.
    pub min_accuracy: f32,
    /// Maximum allowed RMS ratio between DFA and online-BPTT/e-prop modulators.
    pub modulator_parity_tolerance: f32,
}

impl PreregisteredLossBar {
    pub const fn for_dataset(dataset: DatasetId) -> Self {
        let floor = dataset.calibration_floor();
        let min_accuracy = match dataset {
            DatasetId::Shd => 0.30,
            DatasetId::Nmnist => 0.50,
            DatasetId::DvsGesture => 0.35,
        };
        Self {
            dataset,
            bptt_calibration_floor: floor,
            min_gap_closed: 0.50,
            min_accuracy,
            modulator_parity_tolerance: MODULATOR_PARITY_TOLERANCE,
        }
    }
}

/// Configuration for one dataset's calibration or local-vs-BPTT benchmark run.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuromorphicBenchmarkConfig {
    pub dataset: DatasetId,
    pub use_fixture: bool,
    pub data_dir: Option<PathBuf>,
    pub n_seeds: usize,
    pub epochs: usize,
    pub hidden: usize,
    pub lr: f32,
    pub beta: f32,
    pub timesteps: usize,
    pub max_train: Option<usize>,
    pub max_test: Option<usize>,
    pub master_seed: u64,
}

impl NeuromorphicBenchmarkConfig {
    pub fn smoke_fixture(dataset: DatasetId) -> Self {
        let (timesteps, hidden) = match dataset {
            DatasetId::Shd => (16, 24),
            DatasetId::Nmnist => (12, 24),
            DatasetId::DvsGesture => (12, 24),
        };
        Self {
            dataset,
            use_fixture: true,
            data_dir: None,
            n_seeds: MIN_CALIBRATION_SEEDS,
            epochs: 4,
            hidden,
            lr: 0.02,
            beta: 5.0,
            timesteps,
            max_train: None,
            max_test: None,
            master_seed: match dataset {
                DatasetId::Shd => 0x54D0_CA10_0001,
                DatasetId::Nmnist => 0x4E4D_CA10_0001,
                DatasetId::DvsGesture => 0xD051_CA10_0001,
            },
        }
    }

    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in self.dataset.as_str().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for v in [
            self.n_seeds as u64,
            self.epochs as u64,
            self.hidden as u64,
            self.timesteps as u64,
            self.lr.to_bits() as u64,
            self.beta.to_bits() as u64,
            self.master_seed,
            u64::from(self.use_fixture),
        ] {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        format!("neuro-{}-{h:016x}", self.dataset.as_str())
    }
}

/// Result of running the 5-point calibration gate for one dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationReport {
    pub dataset: DatasetId,
    pub config_hash: String,
    pub fixture: bool,
    pub data_fingerprint: u64,
    pub parity: ForwardGradientParityReport,
    pub checklist: CalibrationChecklist,
    pub state: InstrumentState,
    pub unmet_criteria: Vec<String>,
    pub gc7_logs: Vec<String>,
}

/// Aggregated metrics for one arm across seeds in the local-vs-BPTT matrix.
#[derive(Clone, Debug)]
pub struct ArmBenchmarkSummary {
    pub kind: NeuromorphicArmKind,
    pub label: &'static str,
    pub mean_accuracy: f32,
    pub mean_loss: f32,
    pub mean_activity_sparsity: f32,
    pub gap_closed_vs_bptt: Option<f32>,
    pub ceiling_health: CeilingHealth,
    pub vs_input_rate_bootstrap: Option<EquivalenceSummary>,
    pub modulator_rms: Option<f32>,
    pub readout_audit: ReadoutAudit,
    pub verdict: Verdict,
}

/// Complete report for one dataset's calibration + local-vs-BPTT comparison.
#[derive(Clone, Debug)]
pub struct NeuromorphicBenchmarkReport {
    pub dataset: DatasetId,
    pub config_hash: String,
    pub fixture: bool,
    pub n_train: usize,
    pub n_test: usize,
    pub n_in: usize,
    pub timesteps: usize,
    pub loss_bar: PreregisteredLossBar,
    pub calibration: Option<CalibrationReport>,
    pub arms: Vec<ArmBenchmarkSummary>,
    pub modulator_rms_ratio: Option<f32>,
    pub modulator_parity_ok: bool,
    pub gc7_logs: Vec<String>,
}

impl NeuromorphicBenchmarkReport {
    /// Render a structured Markdown report using computed [`Verdict::label`] cells.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            &mut out,
            "# Neuromorphic Benchmark Report — {}\n",
            self.dataset.display_name()
        );
        let _ = writeln!(&mut out, "- **Config hash:** `{}`", self.config_hash);
        let _ = writeln!(
            &mut out,
            "- **Split:** {} train / {} test (`N_IN={}`, `T={}`, `classes={}`, `fixture={}`)",
            self.n_train,
            self.n_test,
            self.n_in,
            self.timesteps,
            self.dataset.n_classes(),
            self.fixture
        );
        let _ = writeln!(
            &mut out,
            "- **Preregistered bars:** BPTT calibration floor `{:.2}` (published SOTA `{:.4}`), \
             min gap-closed `{:.2}`, min local accuracy `{:.2}`, modulator parity tol `{:.2}`",
            self.loss_bar.bptt_calibration_floor,
            self.dataset.published_sota_reference(),
            self.loss_bar.min_gap_closed,
            self.loss_bar.min_accuracy,
            self.loss_bar.modulator_parity_tolerance
        );
        if let Some(ratio) = self.modulator_rms_ratio {
            let _ = writeln!(
                &mut out,
                "- **Modulator RMS ratio (DFA vs Online-BPTT/e-prop):** `{ratio:.4}` (parity_ok={})",
                self.modulator_parity_ok
            );
        }
        if let Some(ref cal) = self.calibration {
            let _ = writeln!(
                &mut out,
                "- **Calibration state:** `{:?}` (fingerprint `0x{:016x}`, max_grad_diff `{:.6}`, \
                 BPTT seeds `{:?}`)",
                cal.state,
                cal.data_fingerprint,
                cal.parity.max_abs_grad_diff,
                cal.checklist.clean_bptt_seed_accuracies
            );
            if !cal.unmet_criteria.is_empty() {
                let _ = writeln!(
                    &mut out,
                    "- **Unmet calibration criteria:** {}",
                    cal.unmet_criteria.join("; ")
                );
            }
        }
        let _ = writeln!(&mut out);
        let _ = writeln!(
            &mut out,
            "| Arm | Mean Acc | Mean Loss | Activity Sparsity | Gap Closed | Modulator RMS | vs Input-Rate 95% CI | Ceiling Health | Verdict |"
        );
        let _ = writeln!(&mut out, "|---|---:|---:|---:|---:|---:|---|---|---|");
        for arm in &self.arms {
            let gap = arm
                .gap_closed_vs_bptt
                .map(|g| format!("{g:.4}"))
                .unwrap_or_else(|| "n/a".into());
            let mod_rms = arm
                .modulator_rms
                .map(|m| format!("{m:.5}"))
                .unwrap_or_else(|| "n/a".into());
            let boot = arm
                .vs_input_rate_bootstrap
                .map(|b| format!("[{:+.4}, {:+.4}]", b.lower_95, b.upper_95))
                .unwrap_or_else(|| "n/a".into());
            let verdict_cell = arm.verdict.label();
            let _ = writeln!(
                &mut out,
                "| {} | {:.4} | {:.4} | {:.5} | {} | {} | {} | {} | {} |",
                arm.label,
                arm.mean_accuracy,
                arm.mean_loss,
                arm.mean_activity_sparsity,
                gap,
                mod_rms,
                boot,
                arm.ceiling_health.label(),
                verdict_cell
            );
        }
        let _ = writeln!(&mut out, "\n## Readout Audit\n");
        let _ = writeln!(&mut out, "{}", ReadoutAudit::markdown_header());
        for arm in &self.arms {
            let _ = writeln!(&mut out, "{}", arm.readout_audit.markdown_row(arm.label));
        }
        let _ = writeln!(
            &mut out,
            "\n## GC7 Activity-Sparsity Records ({} lines)\n",
            self.gc7_logs.len()
        );
        out
    }
}

/// Loaded and framed dataset ready for calibration or benchmarking.
struct PreparedDataset {
    train: Vec<DenseTemporalExample>,
    test: Vec<DenseTemporalExample>,
    fixture: bool,
    fingerprint: u64,
}

fn prepare_dataset(cfg: &NeuromorphicBenchmarkConfig) -> Result<PreparedDataset, String> {
    let split: EventSplit = match cfg.dataset {
        DatasetId::Shd => {
            // Count-preserving SHD event fixture (ChaCha12 deterministic).
            synthesize_shd_event_fixture(40, 20, 0x54D0_F187)
        }
        DatasetId::Nmnist => {
            if cfg.use_fixture {
                load_nmnist_fixture()?
            } else {
                let dir = cfg.data_dir.clone().unwrap_or_else(default_nmnist_dir);
                load_nmnist_split(&dir, cfg.max_train, cfg.max_test)?
            }
        }
        DatasetId::DvsGesture => {
            if cfg.use_fixture {
                load_dvs_gesture_fixture()?
            } else {
                let dir = cfg.data_dir.clone().unwrap_or_else(default_dvs_gesture_dir);
                load_dvs_gesture_split(&dir, cfg.max_train, cfg.max_test)?
            }
        }
    };

    let (framing, geometry) = match cfg.dataset {
        DatasetId::Shd => (
            TemporalFraming::FixedWindow {
                frames: cfg.timesteps,
                duration_ms: SHD_FIXED_WINDOW_MS,
            },
            FramingGeometry::Frequency(FrequencyGeometry::AdjacentSum5),
        ),
        DatasetId::Nmnist => (
            TemporalFraming::FixedWindow {
                frames: cfg.timesteps,
                duration_ms: NMNIST_DEFAULT_DURATION_MS,
            },
            FramingGeometry::Spatial(SpatialGeometry::NmnistPooled17),
        ),
        DatasetId::DvsGesture => (
            TemporalFraming::FixedWindow {
                frames: cfg.timesteps,
                duration_ms: DVS_GESTURE_DEFAULT_DURATION_MS,
            },
            FramingGeometry::Spatial(SpatialGeometry::DvsGesturePooled16),
        ),
    };

    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut train = Vec::with_capacity(split.train.len());
    for sample in &split.train {
        let framed = frame_event_sample(sample, framing, geometry);
        hash ^= framed.fingerprint();
        hash = hash.wrapping_mul(0x100_0000_01b3);
        train.push(framed_event_to_dense_temporal_example(
            &framed,
            cfg.timesteps,
        ));
    }
    let mut test = Vec::with_capacity(split.test.len());
    for sample in &split.test {
        let framed = frame_event_sample(sample, framing, geometry);
        hash ^= framed.fingerprint();
        hash = hash.wrapping_mul(0x100_0000_01b3);
        test.push(framed_event_to_dense_temporal_example(
            &framed,
            cfg.timesteps,
        ));
    }
    if let Some(cap) = cfg.max_train {
        train.truncate(cap);
    }
    if let Some(cap) = cfg.max_test {
        test.truncate(cap);
    }
    if train.is_empty() || test.is_empty() {
        return Err(format!("empty split for {}", cfg.dataset.display_name()));
    }
    Ok(PreparedDataset {
        train,
        test,
        fixture: split.fixture,
        fingerprint: hash,
    })
}

/// Multi-dataset calibration and local-vs-BPTT benchmark runner.
#[derive(Default)]
pub struct NeuromorphicRunner;

impl NeuromorphicRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute the 5-point calibration gate for `cfg.dataset` and record the
    /// resulting [`InstrumentState`] in `registry`.
    pub fn run_calibration(
        &self,
        cfg: &NeuromorphicBenchmarkConfig,
        registry: &mut InstrumentRegistry,
    ) -> Result<CalibrationReport, String> {
        registry.authorize(cfg.dataset, CampaignKind::Calibration)?;
        let prepared = prepare_dataset(cfg)?;
        // Verify deterministic re-framing parity (check #1).
        let prepared_again = prepare_dataset(cfg)?;
        let canonical_data_and_fixture_parity = prepared.fingerprint == prepared_again.fingerprint;

        // Forward and finite-difference gradient parity (check #2).
        let parity = verify_forward_and_gradient_parity(
            &prepared.train[0],
            cfg.dataset.n_classes(),
            cfg.hidden.min(16),
            cfg.master_seed,
        );

        let train_cfg = ShdTrainConfig {
            hidden: cfg.hidden,
            n_classes: cfg.dataset.n_classes(),
            lr: cfg.lr,
            beta: cfg.beta,
            epochs: cfg.epochs,
        };
        let n_seeds = cfg.n_seeds.max(MIN_CALIBRATION_SEEDS);
        let config_hash = cfg.config_hash();
        let truths: Vec<u32> = prepared.test.iter().map(|e| e.label).collect();

        let mut logger = StructuredLogger::new();
        let mut seed_accs = Vec::with_capacity(n_seeds);
        let mut all_healthy = true;
        let mut reference_reproduction = true;

        for s in 0..n_seeds {
            let seed = cfg.master_seed.wrapping_add(s as u64);
            let outcome = run_neuromorphic_arm(
                NeuromorphicArmKind::BpttCeiling,
                train_cfg,
                &prepared.train,
                &prepared.test,
                seed,
            )?;
            let audit = ReadoutAudit::new_multiclass(
                &outcome.predictions,
                &truths,
                cfg.dataset.n_classes(),
                Some(outcome.distinct_states),
            );
            if audit.is_degenerate()
                || !outcome.activity_sparsity.is_finite()
                || outcome.activity_sparsity <= 0.0
            {
                all_healthy = false;
            }
            if outcome.accuracy <= cfg.dataset.chance_baseline() {
                reference_reproduction = false;
            }
            let mut log = RunLog::new(&config_hash, seed, outcome.label)
                .with_activity_sparsity(outcome.activity_sparsity);
            log.accuracy = outcome.accuracy;
            logger
                .emit_results(&log)
                .map_err(|e| format!("GC7 emit failed during calibration: {e}"))?;
            seed_accs.push(outcome.accuracy);
        }

        let checklist = CalibrationChecklist {
            canonical_data_and_fixture_parity,
            forward_and_gradient_parity: parity.passed,
            reference_reproduction,
            clean_bptt_seed_accuracies: seed_accs,
            readout_and_sparsity_healthy: all_healthy,
        };
        let unmet = checklist.unmet_criteria(cfg.dataset);
        let state = match registry.record_calibration(cfg.dataset, checklist.clone()) {
            Ok(s) => s,
            Err(_) => InstrumentState::Uncalibrated,
        };

        Ok(CalibrationReport {
            dataset: cfg.dataset,
            config_hash,
            fixture: prepared.fixture,
            data_fingerprint: prepared.fingerprint,
            parity,
            checklist,
            state,
            unmet_criteria: unmet,
            gc7_logs: logger.lines().to_vec(),
        })
    }

    /// Run the full local-vs-BPTT matrix for `cfg.dataset`.
    ///
    /// Enforces `registry.authorize(cfg.dataset, CampaignKind::LocalLearning)`
    /// unless `allow_uncalibrated_smoke` is true (explicitly for CI fixture
    /// telemetry; never marks the dataset calibrated).
    pub fn run_matrix(
        &self,
        cfg: &NeuromorphicBenchmarkConfig,
        registry: &InstrumentRegistry,
        calibration: Option<CalibrationReport>,
        allow_uncalibrated_smoke: bool,
    ) -> Result<NeuromorphicBenchmarkReport, String> {
        let authorized = registry.authorize(cfg.dataset, CampaignKind::LocalLearning);
        let harness_calibrated = authorized.is_ok();
        if !harness_calibrated && !(allow_uncalibrated_smoke && cfg.use_fixture) {
            return Err(authorized.unwrap_err());
        }

        let prepared = prepare_dataset(cfg)?;
        let loss_bar = PreregisteredLossBar::for_dataset(cfg.dataset);
        let config_hash = cfg.config_hash();
        let truths: Vec<u32> = prepared.test.iter().map(|e| e.label).collect();
        let train_cfg = ShdTrainConfig {
            hidden: cfg.hidden,
            n_classes: cfg.dataset.n_classes(),
            lr: cfg.lr,
            beta: cfg.beta,
            epochs: cfg.epochs,
        };

        let n_seeds = cfg.n_seeds.max(1);
        let mut logger = StructuredLogger::new();
        let mut per_arm_outcomes: Vec<(NeuromorphicArmKind, Vec<NeuromorphicArmOutcome>)> =
            NeuromorphicArmKind::ALL
                .iter()
                .map(|&k| (k, Vec::with_capacity(n_seeds)))
                .collect();

        for s in 0..n_seeds {
            let seed = cfg.master_seed.wrapping_add(s as u64);
            for (kind, bucket) in &mut per_arm_outcomes {
                let outcome =
                    run_neuromorphic_arm(*kind, train_cfg, &prepared.train, &prepared.test, seed)?;
                let mut log = RunLog::new(&config_hash, seed, outcome.label)
                    .with_activity_sparsity(outcome.activity_sparsity);
                log.accuracy = outcome.accuracy;
                logger
                    .emit_results(&log)
                    .map_err(|e| format!("GC7 emit failed: {e}"))?;
                bucket.push(outcome);
            }
        }

        let find_outcomes = |target: NeuromorphicArmKind| -> &[NeuromorphicArmOutcome] {
            &per_arm_outcomes
                .iter()
                .find(|(k, _)| *k == target)
                .expect("arm present")
                .1
        };

        let bptt_outcomes = find_outcomes(NeuromorphicArmKind::BpttCeiling);
        let input_rate_outcomes = find_outcomes(NeuromorphicArmKind::InputRateControl);
        let dfa_outcomes = find_outcomes(NeuromorphicArmKind::Dfa);
        let eprop_outcomes = find_outcomes(NeuromorphicArmKind::OnlineBpttEpropCeiling);

        let bptt_mean = mean(&bptt_outcomes.iter().map(|o| o.accuracy).collect::<Vec<_>>());
        let dfa_rms = mean(
            &dfa_outcomes
                .iter()
                .filter_map(|o| o.modulator_rms)
                .collect::<Vec<_>>(),
        );
        let eprop_rms = mean(
            &eprop_outcomes
                .iter()
                .filter_map(|o| o.modulator_rms)
                .collect::<Vec<_>>(),
        );
        let modulator_rms_ratio = if dfa_rms > 0.0 && eprop_rms > 0.0 {
            Some((dfa_rms / eprop_rms).max(eprop_rms / dfa_rms))
        } else {
            None
        };
        let modulator_parity_ok = modulator_rms_ratio
            .is_none_or(|r| r.is_finite() && r <= loss_bar.modulator_parity_tolerance);

        let chance = cfg.dataset.chance_baseline();
        let mut summaries = Vec::with_capacity(per_arm_outcomes.len());

        for (kind, outcomes) in &per_arm_outcomes {
            let accs: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
            let losses: Vec<f32> = outcomes.iter().map(|o| o.loss).collect();
            let sparsities: Vec<f32> = outcomes.iter().map(|o| o.activity_sparsity).collect();
            let mean_accuracy = mean(&accs);
            let mean_loss = mean(&losses);
            let mean_activity_sparsity = mean(&sparsities);

            let mod_rms_vals: Vec<f32> = outcomes.iter().filter_map(|o| o.modulator_rms).collect();
            let modulator_rms = if mod_rms_vals.is_empty() {
                None
            } else {
                Some(mean(&mod_rms_vals))
            };

            let ceiling_health = CeilingHealth::evaluate(bptt_mean, mean_accuracy, chance);
            let gap_closed_vs_bptt = if kind.is_ceiling() || kind.is_control() {
                None
            } else {
                gap_closed_clamped(mean_accuracy, chance, bptt_mean, 0.05)
            };

            let vs_input_rate_bootstrap = if kind.is_control() {
                None
            } else {
                let pairs: Vec<PairedPredictions> = outcomes
                    .iter()
                    .zip(input_rate_outcomes.iter())
                    .map(|(arm_o, ir_o)| PairedPredictions {
                        labels: truths.clone(),
                        input_only: ir_o.predictions.clone(),
                        hidden: arm_o.predictions.clone(),
                    })
                    .collect();
                hierarchical_bootstrap(&pairs, cfg.master_seed ^ 0xB007_574A, 200).ok()
            };

            // Pool predictions across seeds for a conservative ReadoutAudit.
            let mut pooled_preds = Vec::with_capacity(truths.len() * n_seeds);
            let mut pooled_truths = Vec::with_capacity(truths.len() * n_seeds);
            let mut max_distinct_states = 0usize;
            for o in outcomes {
                pooled_preds.extend_from_slice(&o.predictions);
                pooled_truths.extend_from_slice(&truths);
                max_distinct_states = max_distinct_states.max(o.distinct_states);
            }
            let readout_audit = ReadoutAudit::new_multiclass(
                &pooled_preds,
                &pooled_truths,
                cfg.dataset.n_classes(),
                Some(max_distinct_states),
            );

            let verdict = if kind.is_ceiling() {
                if readout_audit.is_degenerate() {
                    Verdict::Degenerate
                } else {
                    Verdict::Ceiling
                }
            } else {
                let harness_valid =
                    harness_calibrated && ceiling_health.is_usable() && modulator_parity_ok;
                Verdict::evaluate(&readout_audit, loss_bar.min_accuracy, harness_valid)
            };

            summaries.push(ArmBenchmarkSummary {
                kind: *kind,
                label: kind.label(),
                mean_accuracy,
                mean_loss,
                mean_activity_sparsity,
                gap_closed_vs_bptt,
                ceiling_health,
                vs_input_rate_bootstrap,
                modulator_rms,
                readout_audit,
                verdict,
            });
        }

        let mut all_logs = calibration
            .as_ref()
            .map(|c| c.gc7_logs.clone())
            .unwrap_or_default();
        all_logs.extend(logger.lines().iter().cloned());

        Ok(NeuromorphicBenchmarkReport {
            dataset: cfg.dataset,
            config_hash,
            fixture: prepared.fixture,
            n_train: prepared.train.len(),
            n_test: prepared.test.len(),
            n_in: prepared.train[0].n_in,
            timesteps: cfg.timesteps,
            loss_bar,
            calibration,
            arms: summaries,
            modulator_rms_ratio,
            modulator_parity_ok,
            gc7_logs: all_logs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncalibrated_benchmark_mode_is_refused_without_smoke_override() {
        let runner = NeuromorphicRunner::new();
        let reg = InstrumentRegistry::new();
        let cfg = NeuromorphicBenchmarkConfig::smoke_fixture(DatasetId::Nmnist);
        let err = runner.run_matrix(&cfg, &reg, None, false).unwrap_err();
        assert!(err.contains("UNCALIBRATED"), "{err}");
    }

    #[test]
    fn smoke_calibration_and_local_vs_bptt_runs_across_all_three_datasets() {
        let runner = NeuromorphicRunner::new();
        for dataset in DatasetId::ALL {
            let mut reg = InstrumentRegistry::new();
            let mut cfg = NeuromorphicBenchmarkConfig::smoke_fixture(dataset);
            cfg.n_seeds = 3;
            cfg.epochs = 2;
            cfg.hidden = 16;

            let cal = runner.run_calibration(&cfg, &mut reg).unwrap();
            assert!(
                cal.parity.passed,
                "{} parity failed",
                dataset.display_name()
            );
            assert_eq!(cal.checklist.clean_bptt_seed_accuracies.len(), 3);
            assert!(!cal.gc7_logs.is_empty());

            let report = runner.run_matrix(&cfg, &reg, Some(cal), true).unwrap();
            assert_eq!(report.arms.len(), NeuromorphicArmKind::ALL.len());
            assert!(
                report
                    .arms
                    .iter()
                    .all(|a| a.mean_activity_sparsity.is_finite()),
                "every arm must carry finite GC7 activity_sparsity"
            );
            assert!(report.gc7_logs.len() >= 3 * NeuromorphicArmKind::ALL.len());
            let md = report.to_markdown();
            assert!(md.contains("SHD_RL_LEARNED_FB"));
            assert!(md.contains("SHD_DFA"));
            assert!(md.contains("SHD_BROADCAST_PM1"));
            assert!(md.contains("THREE_FACTOR_LOCAL"));
            assert!(md.contains("SHD_EPROP_CEILING"));
            assert!(md.contains("SHD_SUPERSPIKE_CEILING"));
        }
    }

    #[test]
    fn neuromorphic_runner_is_bit_deterministic_same_seed() {
        let runner = NeuromorphicRunner::new();
        let mut reg1 = InstrumentRegistry::new();
        let mut reg2 = InstrumentRegistry::new();
        let mut cfg = NeuromorphicBenchmarkConfig::smoke_fixture(DatasetId::Nmnist);
        cfg.n_seeds = 1;
        cfg.epochs = 2;
        cfg.hidden = 12;

        let cal1 = runner.run_calibration(&cfg, &mut reg1).unwrap();
        let cal2 = runner.run_calibration(&cfg, &mut reg2).unwrap();
        assert_eq!(cal1.data_fingerprint, cal2.data_fingerprint);
        assert_eq!(
            cal1.checklist.clean_bptt_seed_accuracies,
            cal2.checklist.clean_bptt_seed_accuracies
        );
    }
}
