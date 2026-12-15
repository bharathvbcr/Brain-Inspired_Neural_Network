//! Unified prequential online runner for non-stationary drift streams.
//!
//! Compares three matched arms on identical stream trajectories:
//! 1. `three-factor-local`: production BINN path (`ThreeFactor` + `binn-areas`
//!    k-WTA + `binn-engine::Engine`). Strictly GC1-compliant (no autograd).
//! 2. `sliding-window-sgd`: `SlidingWindowSgdBaseline` (GC1-exempt baseline).
//! 3. `continual-bptt`: `ContinualBpttBaseline` (GC1-exempt baseline).
//!
//! Every arm is audited with [`ReadoutAudit`] + [`StimulusProbe`], verified for
//! parameter-count parity within `config.param_match_tolerance`, and emitted
//! through [`StructuredLogger::emit_results`] with mandatory `activity_sparsity`
//! (GC7) and F5 [`WorkCounters`].

use std::fmt::Write as _;

use binn_areas::{k_wta, wire, Area, AreaRole, Pos, WiringPrior};
use binn_core::{Csr, Tick};
use binn_data::{
    load_fixture, load_shd_split, DriftSample, DriftStream, Encoder, LatencyEncoder, Metrics,
    RecoveryEvent, RecoveryTimeMetric, RollingAccuracyTracker, Sample, ShdDriftStream, ShdSplit,
    WorkCosts, WorkCounters,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    ContinualBpttBaseline, LearnWorkCounters, Modulators, ShdMatchedWeights,
    SlidingWindowSgdBaseline, ThreeFactor, CONTINUAL_BPTT_LABEL, SLIDING_WINDOW_SGD_LABEL,
};

use crate::drift_config::{DriftRunConfig, DriftSuite, DRIFT_PROTOCOL_VERSION};
use crate::guards::{ReadoutAudit, StimulusProbe, Verdict};
use crate::logging::{json_escape, RunLog, StructuredLogger};
use crate::runner::clear_eligibility;

/// Arm identifier for the production online three-factor assembly learner.
pub const ARM_THREE_FACTOR_LOCAL: &str = "three-factor-local";
/// Arm identifier for the sliding-window SGD baseline.
pub const ARM_SLIDING_WINDOW_SGD: &str = "sliding-window-sgd";
/// Arm identifier for the continual surrogate-LIF BPTT baseline.
pub const ARM_CONTINUAL_BPTT: &str = "continual-bptt";

/// Parameter-count parity check for one baseline arm against the local path.
#[derive(Clone, Debug)]
pub struct ParamParityCheck {
    pub arm: String,
    pub n_params_arm: usize,
    pub n_params_local: usize,
    pub relative_diff: f64,
    pub tolerance: f64,
    pub passed: bool,
}

/// Per-step trace entry exported as JSONL for downstream analysis.
#[derive(Clone, Debug)]
pub struct DriftTraceRecord {
    pub config_hash: String,
    pub suite: String,
    pub regime: String,
    pub seed: u64,
    pub arm: String,
    pub step: usize,
    pub correct: bool,
    pub rolling_accuracy: f64,
    pub activity_sparsity: f32,
}

/// Per-arm metrics for one replicate seed.
#[derive(Clone, Debug)]
pub struct DriftArmOutcome {
    pub arm: String,
    pub label: String,
    pub seed: u64,
    pub n_params: usize,
    pub work: WorkCounters,
    pub event_work: f64,
    pub mean_accuracy: f64,
    pub final_rolling_accuracy: f64,
    pub pre_drift_accuracy: f64,
    pub post_drift_min_accuracy: f64,
    pub mean_recovery_steps: Option<f64>,
    pub recovery_rate: f64,
    pub recovery_events: Vec<RecoveryEvent>,
    pub activity_sparsity: f32,
    pub audit: ReadoutAudit,
    pub verdict: Verdict,
    pub rolling_curve: Vec<f64>,
    pub traces: Vec<DriftTraceRecord>,
}

/// Per-seed combined outcome across all three arms.
#[derive(Clone, Debug)]
pub struct DriftSeedResult {
    pub seed: u64,
    pub local: DriftArmOutcome,
    pub sgd: DriftArmOutcome,
    pub bptt: DriftArmOutcome,
    pub parity_checks: Vec<ParamParityCheck>,
}

/// Aggregated drift benchmark report.
#[derive(Clone, Debug)]
pub struct DriftReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub suite: DriftSuite,
    pub regime: String,
    pub test_only: bool,
    pub checkpoint_loaded: bool,
    pub seeds: Vec<DriftSeedResult>,
    pub structured_logs: Vec<String>,
    pub all_param_parity_passed: bool,
    pub all_audits_non_degenerate: bool,
    pub mean_acc_local: f64,
    pub mean_acc_sgd: f64,
    pub mean_acc_bptt: f64,
    pub mean_recovery_local: Option<f64>,
    pub mean_recovery_sgd: Option<f64>,
    pub mean_recovery_bptt: Option<f64>,
    pub mean_sparsity_local: f32,
    pub mean_sparsity_sgd: f32,
    pub mean_sparsity_bptt: f32,
}

/// Unified prequential drift runner.
#[derive(Default)]
pub struct DriftRunner;

impl DriftRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute the full drift schedule in `config`.
    pub fn run(&mut self, config: &DriftRunConfig) -> Result<DriftReport, String> {
        assert!(!config.seeds.is_empty(), "DriftRunConfig requires >=1 seed");

        let shd_split: Option<ShdSplit> = match config.suite {
            DriftSuite::Synth => None,
            DriftSuite::Shd => {
                if let Some(dir) = &config.shd_dir {
                    Some(load_shd_split(dir)?)
                } else if config.quick {
                    Some(load_fixture()?)
                } else {
                    let default_dir = binn_data::default_shd_dir();
                    match load_shd_split(&default_dir) {
                        Ok(s) => Some(s),
                        Err(_) => Some(load_fixture()?),
                    }
                }
            }
        };

        let checkpoint_weights: Option<ShdMatchedWeights> = match &config.checkpoint_path {
            Some(p) => Some(ShdMatchedWeights::load(p)?),
            None => None,
        };

        let mut logger = StructuredLogger::new();
        let mut seed_results = Vec::with_capacity(config.seeds.len());

        for &seed in &config.seeds {
            let res = run_single_seed(
                config,
                seed,
                shd_split.as_ref(),
                checkpoint_weights.as_ref(),
                &mut logger,
            )?;
            seed_results.push(res);
        }

        let all_param_parity_passed = seed_results
            .iter()
            .all(|s| s.parity_checks.iter().all(|c| c.passed));
        let all_audits_non_degenerate = seed_results.iter().all(|s| {
            !s.local.audit.is_degenerate()
                && !s.sgd.audit.is_degenerate()
                && !s.bptt.audit.is_degenerate()
        });

        let mean_acc_local = mean_f64(seed_results.iter().map(|s| s.local.mean_accuracy));
        let mean_acc_sgd = mean_f64(seed_results.iter().map(|s| s.sgd.mean_accuracy));
        let mean_acc_bptt = mean_f64(seed_results.iter().map(|s| s.bptt.mean_accuracy));

        let mean_recovery_local = mean_opt_f64(
            seed_results
                .iter()
                .filter_map(|s| s.local.mean_recovery_steps),
        );
        let mean_recovery_sgd = mean_opt_f64(
            seed_results
                .iter()
                .filter_map(|s| s.sgd.mean_recovery_steps),
        );
        let mean_recovery_bptt = mean_opt_f64(
            seed_results
                .iter()
                .filter_map(|s| s.bptt.mean_recovery_steps),
        );

        let mean_sparsity_local = mean_f32(seed_results.iter().map(|s| s.local.activity_sparsity));
        let mean_sparsity_sgd = mean_f32(seed_results.iter().map(|s| s.sgd.activity_sparsity));
        let mean_sparsity_bptt = mean_f32(seed_results.iter().map(|s| s.bptt.activity_sparsity));

        Ok(DriftReport {
            config_hash: config.hash_string(),
            protocol_version: DRIFT_PROTOCOL_VERSION,
            suite: config.suite,
            regime: config.regime.as_str().to_string(),
            test_only: config.test_only,
            checkpoint_loaded: checkpoint_weights.is_some(),
            seeds: seed_results,
            structured_logs: logger.lines().to_vec(),
            all_param_parity_passed,
            all_audits_non_degenerate,
            mean_acc_local,
            mean_acc_sgd,
            mean_acc_bptt,
            mean_recovery_local,
            mean_recovery_sgd,
            mean_recovery_bptt,
            mean_sparsity_local,
            mean_sparsity_sgd,
            mean_sparsity_bptt,
        })
    }

    /// Render a markdown report. All verdict cells are derived from
    /// [`Verdict::evaluate`] (never hardcoded).
    pub fn render_markdown(report: &DriftReport, config: &DriftRunConfig) -> String {
        let mut md = String::new();
        let _ = writeln!(
            md,
            "# Non-Stationary Drift Benchmark — {} ({})\n",
            report.suite.as_str(),
            report.regime
        );
        let _ = writeln!(md, "- config hash: `{}`", report.config_hash);
        let _ = writeln!(md, "- protocol version: {}", report.protocol_version);
        let _ = writeln!(md, "- suite: `{}`", report.suite.as_str());
        let _ = writeln!(md, "- regime: `{}`", report.regime);
        let _ = writeln!(md, "- test-only corruption: {}", report.test_only);
        let _ = writeln!(
            md,
            "- checkpoint loaded (read-only): {}",
            report.checkpoint_loaded
        );
        let _ = writeln!(md, "- quick/PILOT: {}", config.quick);
        let _ = writeln!(md, "- seeds ({}): {:?}", config.seeds.len(), config.seeds);
        let _ = writeln!(
            md,
            "- parameter parity passed (tol {:.0}%): {}",
            config.param_match_tolerance * 100.0,
            report.all_param_parity_passed
        );
        let _ = writeln!(
            md,
            "- all readout audits non-degenerate: {}\n",
            report.all_audits_non_degenerate
        );

        let _ = writeln!(md, "## Summary by Arm\n");
        let _ = writeln!(
            md,
            "| Arm | Mean Acc | Mean Recovery (steps) | Activity Sparsity | Params (seed 0) | Event Work (seed 0) | Audit Verdict (seed 0) |"
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---|");

        if let Some(first) = report.seeds.first() {
            let rows = [
                (
                    ARM_THREE_FACTOR_LOCAL,
                    report.mean_acc_local,
                    report.mean_recovery_local,
                    report.mean_sparsity_local,
                    &first.local,
                ),
                (
                    ARM_SLIDING_WINDOW_SGD,
                    report.mean_acc_sgd,
                    report.mean_recovery_sgd,
                    report.mean_sparsity_sgd,
                    &first.sgd,
                ),
                (
                    ARM_CONTINUAL_BPTT,
                    report.mean_acc_bptt,
                    report.mean_recovery_bptt,
                    report.mean_sparsity_bptt,
                    &first.bptt,
                ),
            ];
            for (name, acc, rec, sp, arm0) in rows {
                let rec_str = rec
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "unrecovered".into());
                let verdict_str = arm0.verdict.label();
                let _ = writeln!(
                    md,
                    "| {name} | {acc:.4} | {rec_str} | {sp:.4} | {} | {:.1} | {verdict_str} |",
                    arm0.n_params, arm0.event_work
                );
            }
        }

        let _ = writeln!(md, "\n## Parameter Parity Checks\n");
        let _ = writeln!(
            md,
            "| Seed | Arm | Arm Params | Local Params | Rel Diff | Tol | Within Tol |"
        );
        let _ = writeln!(md, "|---:|---|---:|---:|---:|---:|---|");
        for s in &report.seeds {
            for chk in &s.parity_checks {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {:.4} | {:.4} | {} |",
                    s.seed,
                    chk.arm,
                    chk.n_params_arm,
                    chk.n_params_local,
                    chk.relative_diff,
                    chk.tolerance,
                    chk.passed
                );
            }
        }

        let _ = writeln!(md, "\n## Readout Audit Diagnostics (Seed 0)\n");
        let _ = writeln!(
            md,
            "| Arm | Acc | 95% Wilson CI | Const Baseline | Distinct Preds | Distinct States | n | Defects |"
        );
        let _ = writeln!(md, "|---|---:|---|---:|---:|---:|---:|---|");
        if let Some(first) = report.seeds.first() {
            let _ = writeln!(
                md,
                "{}",
                first.local.audit.markdown_row(ARM_THREE_FACTOR_LOCAL)
            );
            let _ = writeln!(
                md,
                "{}",
                first.sgd.audit.markdown_row(ARM_SLIDING_WINDOW_SGD)
            );
            let _ = writeln!(md, "{}", first.bptt.audit.markdown_row(ARM_CONTINUAL_BPTT));
        }

        let _ = writeln!(md, "\n## Structured GC7 Logs\n");
        let _ = writeln!(md, "```text");
        for line in &report.structured_logs {
            let _ = writeln!(md, "{line}");
        }
        let _ = writeln!(md, "```");
        md
    }

    /// Render per-step JSONL trace + per-seed summary JSONL records (stdlib JSON).
    pub fn render_jsonl(report: &DriftReport) -> String {
        let mut out = String::new();
        for s in &report.seeds {
            let parity_ok = s.parity_checks.iter().all(|c| c.passed);
            for arm in [&s.local, &s.sgd, &s.bptt] {
                let rec_json = arm
                    .mean_recovery_steps
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_else(|| "null".into());
                let _ = writeln!(
                    out,
                    "{{\"kind\":\"summary\",\"schema\":\"drift-stream-v1\",\"config_hash\":\"{}\",\
                     \"suite\":\"{}\",\"regime\":\"{}\",\"test_only\":{},\"seed\":{},\"arm\":\"{}\",\
                     \"n_params\":{},\"param_parity_ok\":{},\"event_work\":{:.6},\
                     \"mean_accuracy\":{:.6},\"final_rolling_accuracy\":{:.6},\
                     \"pre_drift_accuracy\":{:.6},\"post_drift_min_accuracy\":{:.6},\
                     \"mean_recovery_steps\":{},\"recovery_rate\":{:.6},\
                     \"activity_sparsity\":{:.6},\"degenerate\":{},\"verdict\":\"{}\"}}",
                    json_escape(&report.config_hash),
                    json_escape(report.suite.as_str()),
                    json_escape(&report.regime),
                    report.test_only,
                    s.seed,
                    json_escape(&arm.arm),
                    arm.n_params,
                    parity_ok,
                    arm.event_work,
                    arm.mean_accuracy,
                    arm.final_rolling_accuracy,
                    arm.pre_drift_accuracy,
                    arm.post_drift_min_accuracy,
                    rec_json,
                    arm.recovery_rate,
                    arm.activity_sparsity,
                    arm.audit.is_degenerate(),
                    json_escape(arm.verdict.label()),
                );
                for tr in &arm.traces {
                    let _ = writeln!(
                        out,
                        "{{\"kind\":\"step\",\"config_hash\":\"{}\",\"suite\":\"{}\",\
                         \"regime\":\"{}\",\"seed\":{},\"arm\":\"{}\",\"step\":{},\
                         \"correct\":{},\"rolling_accuracy\":{:.6},\"activity_sparsity\":{:.6}}}",
                        json_escape(&tr.config_hash),
                        json_escape(&tr.suite),
                        json_escape(&tr.regime),
                        tr.seed,
                        json_escape(&tr.arm),
                        tr.step,
                        tr.correct,
                        tr.rolling_accuracy,
                        tr.activity_sparsity,
                    );
                }
            }
        }
        out
    }
}

fn run_single_seed(
    config: &DriftRunConfig,
    seed: u64,
    shd_split: Option<&ShdSplit>,
    checkpoint: Option<&ShdMatchedWeights>,
    logger: &mut StructuredLogger,
) -> Result<DriftSeedResult, String> {
    let mut stream_cfg = config.stream.clone();
    stream_cfg.seed = seed;
    stream_cfg.regime = config.regime;
    stream_cfg.test_only_corruption = config.test_only;

    // Pre-generate the exact sequence of learner-facing DriftSamples once per
    // seed so all three arms observe the bit-identical stream.
    let (warmup_samples, eval_samples, n_in, n_classes, seq_len, change_points) = match config.suite
    {
        DriftSuite::Synth => {
            let mut stream = DriftStream::new(stream_cfg.clone());
            let cps = stream.change_points().to_vec();
            let mut eval = Vec::with_capacity(stream_cfg.total_steps);
            while let Some(s) = stream.next_sample() {
                eval.push(s);
            }
            (
                Vec::new(),
                eval,
                stream_cfg.n_features,
                stream_cfg.n_classes,
                stream_cfg.sequence_len,
                cps,
            )
        }
        DriftSuite::Shd => {
            let split = shd_split.ok_or_else(|| "missing SHD split".to_string())?;
            let mut warmup = Vec::new();
            if config.test_only && checkpoint.is_none() {
                let mut warm_cfg = stream_cfg.clone();
                warm_cfg.total_steps = split.train.len().min(if config.quick { 32 } else { 128 });
                let mut train_stream = ShdDriftStream::new(split.clone(), warm_cfg, false);
                while let Some(s) = train_stream.next_sample() {
                    warmup.push(s);
                }
            }
            let mut test_stream = ShdDriftStream::new(split.clone(), stream_cfg.clone(), true);
            let cps = test_stream.change_points().to_vec();
            let mut eval = Vec::with_capacity(stream_cfg.total_steps);
            while let Some(s) = test_stream.next_sample() {
                eval.push(s);
            }
            (warmup, eval, split.n_in, split.n_classes, split.t, cps)
        }
    };

    // 1. Production ThreeFactor + binn-areas k-WTA arm.
    let local = run_local_three_factor_arm(
        config,
        seed,
        &warmup_samples,
        &eval_samples,
        n_in,
        n_classes,
        seq_len,
        &change_points,
    );

    // Compute parameter-matched hidden widths for baselines unless explicitly overridden.
    let n_params_local = local.n_params;
    let sgd_hidden = if config.sgd_hidden > 0 {
        config.sgd_hidden
    } else {
        matched_sgd_hidden(n_params_local, n_in, n_classes)
    };
    let bptt_hidden = if config.bptt_hidden > 0 {
        config.bptt_hidden
    } else {
        matched_bptt_hidden(n_params_local, n_in, n_classes)
    };

    // 2. SlidingWindowSgdBaseline arm.
    let sgd = run_sliding_window_sgd_arm(
        config,
        seed,
        &warmup_samples,
        &eval_samples,
        n_in,
        sgd_hidden,
        n_classes,
        &change_points,
    );

    // 3. ContinualBpttBaseline arm.
    let bptt = run_continual_bptt_arm(
        config,
        seed,
        &warmup_samples,
        &eval_samples,
        n_in,
        bptt_hidden,
        n_classes,
        &change_points,
        checkpoint,
    );

    let parity_checks = vec![
        check_param_parity(
            ARM_SLIDING_WINDOW_SGD,
            sgd.n_params,
            n_params_local,
            config.param_match_tolerance,
        ),
        check_param_parity(
            ARM_CONTINUAL_BPTT,
            bptt.n_params,
            n_params_local,
            config.param_match_tolerance,
        ),
    ];

    // Emit GC7-enforced structured logs for every arm.
    for arm in [&local, &sgd, &bptt] {
        let acct = Metrics::activity_compute_account(
            arm.work,
            WorkCosts::unit(),
            config.n_hidden,
            arm.activity_sparsity,
        );
        let mut log = RunLog::new(config.hash_string(), seed, &arm.arm)
            .with_activity_sparsity(arm.activity_sparsity)
            .with_f5_account(
                acct.event_work,
                acct.naive_activity_work,
                acct.work_vs_activity_ratio,
                arm.work.source_spikes,
                arm.work.synaptic_deliveries,
            );
        log.accuracy = arm.mean_accuracy as f32;
        if arm.mean_accuracy > 0.0 {
            log.work_per_accuracy = Some(Metrics::work_per_accuracy(
                arm.work,
                WorkCosts::unit(),
                arm.mean_accuracy,
            ));
        }
        log.note = format!(
            "regime={} params={} recovery={}",
            config.regime.as_str(),
            arm.n_params,
            arm.mean_recovery_steps
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "none".into())
        );
        logger
            .emit_results(&log)
            .map_err(|e| format!("GC7 emit failed for {}: {e}", arm.arm))?;
    }

    Ok(DriftSeedResult {
        seed,
        local,
        sgd,
        bptt,
        parity_checks,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_local_three_factor_arm(
    config: &DriftRunConfig,
    seed: u64,
    warmup: &[DriftSample],
    eval: &[DriftSample],
    n_in: usize,
    n_classes: usize,
    seq_len: usize,
    change_points: &[usize],
) -> DriftArmOutcome {
    let n_hidden = config.n_hidden;
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let conn = build_drift_sparse_csr(config, seed, n_in, n_hidden, n_classes);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![config.init_w; nnz]);
    let readout_boost = (1.15 / config.init_w.max(1e-3)).clamp(1.0, 10.0);
    boost_readouts(&mut eng, readout0, n_classes, readout_boost);

    let mut area = Area::new(
        n_in as CellId..(n_in + n_hidden) as CellId,
        config.k_wta.min(n_hidden).max(1),
    );
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let enc = LatencyEncoder::new(n_in, (seq_len as Tick).max(1), 0);
    let mut t_cursor: Tick = 0;

    // Optional intact training warmup before test-only corruption.
    for sample in warmup {
        let _ = run_local_step(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &sample.sequence,
            sample.label,
            readout0,
            n_classes,
            t_cursor,
            true,
        );
        t_cursor = eng.time() + 16;
    }

    eng.reset_work();
    learner.reset_plasticity_updates();

    let mut tracker = RollingAccuracyTracker::new(config.rolling_window);
    let mut rolling_curve = Vec::with_capacity(eval.len());
    let mut traces = Vec::with_capacity(eval.len());
    let mut pred_parity = Vec::with_capacity(eval.len());
    let mut truth_parity = Vec::with_capacity(eval.len());
    let mut probe = StimulusProbe::new();
    let mut correct_total = 0usize;
    let mut sparsity_sum = 0.0f64;

    for (step, sample) in eval.iter().enumerate() {
        let (pred, charges, active_count) = run_local_step(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &sample.sequence,
            sample.label,
            readout0,
            n_classes,
            t_cursor,
            true,
        );
        t_cursor = eng.time() + 16;

        probe.observe_f32(&charges);
        pred_parity.push(pred % 2 == 0);
        truth_parity.push(sample.label % 2 == 0);

        let is_correct = pred == sample.label;
        if is_correct {
            correct_total += 1;
        }
        let roll = tracker.push(is_correct);
        rolling_curve.push(roll);

        let sp = Metrics::sparsity(active_count.min(n_hidden), n_hidden);
        sparsity_sum += sp as f64;
        traces.push(DriftTraceRecord {
            config_hash: config.hash_string(),
            suite: config.suite.as_str().into(),
            regime: config.regime.as_str().into(),
            seed,
            arm: ARM_THREE_FACTOR_LOCAL.into(),
            step,
            correct: is_correct,
            rolling_accuracy: roll,
            activity_sparsity: sp,
        });
    }

    let n_params = learner.n_params(&eng);
    let work = to_work_counters(learner.work_counters(&eng));
    finalize_arm_outcome(
        ARM_THREE_FACTOR_LOCAL,
        "THREE_FACTOR_LOCAL_KWTA",
        seed,
        n_params,
        work,
        correct_total,
        eval.len(),
        (sparsity_sum / eval.len().max(1) as f64) as f32,
        rolling_curve,
        change_points,
        config,
        &pred_parity,
        &truth_parity,
        &probe,
        traces,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sliding_window_sgd_arm(
    config: &DriftRunConfig,
    seed: u64,
    warmup: &[DriftSample],
    eval: &[DriftSample],
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    change_points: &[usize],
) -> DriftArmOutcome {
    let mut model = SlidingWindowSgdBaseline::new(
        n_in,
        hidden,
        n_classes,
        config.sgd_lr,
        config.sgd_window,
        seed,
    );

    for sample in warmup {
        let feat = sample.flat_features();
        model.observe(&feat, sample.label);
    }
    model.reset_work_counters();

    let mut tracker = RollingAccuracyTracker::new(config.rolling_window);
    let mut rolling_curve = Vec::with_capacity(eval.len());
    let mut traces = Vec::with_capacity(eval.len());
    let mut pred_parity = Vec::with_capacity(eval.len());
    let mut truth_parity = Vec::with_capacity(eval.len());
    let mut probe = StimulusProbe::new();
    let mut correct_total = 0usize;
    let mut sparsity_sum = 0.0f64;

    for (step, sample) in eval.iter().enumerate() {
        let feat = sample.flat_features();
        let (pred, logits, sp) = model.predict(&feat);
        probe.observe_f32(&logits);
        pred_parity.push(pred % 2 == 0);
        truth_parity.push(sample.label % 2 == 0);

        let is_correct = pred == sample.label;
        if is_correct {
            correct_total += 1;
        }
        let roll = tracker.push(is_correct);
        rolling_curve.push(roll);
        sparsity_sum += sp as f64;

        // Prequential test-then-train update.
        model.observe(&feat, sample.label);

        traces.push(DriftTraceRecord {
            config_hash: config.hash_string(),
            suite: config.suite.as_str().into(),
            regime: config.regime.as_str().into(),
            seed,
            arm: ARM_SLIDING_WINDOW_SGD.into(),
            step,
            correct: is_correct,
            rolling_accuracy: roll,
            activity_sparsity: sp,
        });
    }

    let n_params = model.n_params();
    let work = to_work_counters(model.work_counters());
    finalize_arm_outcome(
        ARM_SLIDING_WINDOW_SGD,
        SLIDING_WINDOW_SGD_LABEL,
        seed,
        n_params,
        work,
        correct_total,
        eval.len(),
        (sparsity_sum / eval.len().max(1) as f64) as f32,
        rolling_curve,
        change_points,
        config,
        &pred_parity,
        &truth_parity,
        &probe,
        traces,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_continual_bptt_arm(
    config: &DriftRunConfig,
    seed: u64,
    warmup: &[DriftSample],
    eval: &[DriftSample],
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    change_points: &[usize],
    checkpoint: Option<&ShdMatchedWeights>,
) -> DriftArmOutcome {
    let mut model = if let Some(w) = checkpoint {
        ContinualBpttBaseline::from_matched_weights(
            w,
            config.bptt_lr,
            config.bptt_beta,
            config.bptt_truncation,
            config.bptt_rehearsal,
            config.bptt_reinit_rate,
            seed,
        )
    } else {
        ContinualBpttBaseline::new(
            n_in,
            hidden,
            n_classes,
            config.bptt_lr,
            config.bptt_beta,
            config.bptt_truncation,
            config.bptt_rehearsal,
            config.bptt_reinit_rate,
            false,
            seed,
        )
    };

    for sample in warmup {
        let frames = sample.frame_vectors();
        model.observe_sequence(&frames, sample.label);
    }
    model.reset_work_counters();

    let mut tracker = RollingAccuracyTracker::new(config.rolling_window);
    let mut rolling_curve = Vec::with_capacity(eval.len());
    let mut traces = Vec::with_capacity(eval.len());
    let mut pred_parity = Vec::with_capacity(eval.len());
    let mut truth_parity = Vec::with_capacity(eval.len());
    let mut probe = StimulusProbe::new();
    let mut correct_total = 0usize;
    let mut sparsity_sum = 0.0f64;

    for (step, sample) in eval.iter().enumerate() {
        let frames = sample.frame_vectors();
        let (pred, logits, sp) = model.predict_sequence(&frames);
        probe.observe_f32(&logits);
        pred_parity.push(pred % 2 == 0);
        truth_parity.push(sample.label % 2 == 0);

        let is_correct = pred == sample.label;
        if is_correct {
            correct_total += 1;
        }
        let roll = tracker.push(is_correct);
        rolling_curve.push(roll);
        sparsity_sum += sp as f64;

        // Prequential test-then-train update.
        model.observe_sequence(&frames, sample.label);

        traces.push(DriftTraceRecord {
            config_hash: config.hash_string(),
            suite: config.suite.as_str().into(),
            regime: config.regime.as_str().into(),
            seed,
            arm: ARM_CONTINUAL_BPTT.into(),
            step,
            correct: is_correct,
            rolling_accuracy: roll,
            activity_sparsity: sp,
        });
    }

    let n_params = model.n_params();
    let work = to_work_counters(model.work_counters());
    finalize_arm_outcome(
        ARM_CONTINUAL_BPTT,
        CONTINUAL_BPTT_LABEL,
        seed,
        n_params,
        work,
        correct_total,
        eval.len(),
        (sparsity_sum / eval.len().max(1) as f64) as f32,
        rolling_curve,
        change_points,
        config,
        &pred_parity,
        &truth_parity,
        &probe,
        traces,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_arm_outcome(
    arm: &str,
    label: &str,
    seed: u64,
    n_params: usize,
    work: WorkCounters,
    correct_total: usize,
    total_steps: usize,
    activity_sparsity: f32,
    rolling_curve: Vec<f64>,
    change_points: &[usize],
    config: &DriftRunConfig,
    pred_parity: &[bool],
    truth_parity: &[bool],
    probe: &StimulusProbe,
    traces: Vec<DriftTraceRecord>,
) -> DriftArmOutcome {
    let mean_accuracy = if total_steps == 0 {
        0.0
    } else {
        correct_total as f64 / total_steps as f64
    };
    let final_rolling_accuracy = rolling_curve.last().copied().unwrap_or(0.0);
    let recovery_events = RecoveryTimeMetric::compute(
        &rolling_curve,
        change_points,
        config.baseline_window,
        config.recovery_epsilon,
    );
    let mean_recovery_steps = RecoveryTimeMetric::mean_recovery_time(&recovery_events);
    let recovery_rate = RecoveryTimeMetric::recovery_rate(&recovery_events);
    let pre_drift_accuracy = if recovery_events.is_empty() {
        mean_accuracy
    } else {
        mean_f64(recovery_events.iter().map(|e| e.pre_drift_baseline))
    };
    let post_drift_min_accuracy = recovery_events
        .iter()
        .map(|e| e.post_drift_min)
        .fold(f64::INFINITY, f64::min);
    let post_drift_min_accuracy = if post_drift_min_accuracy.is_finite() {
        post_drift_min_accuracy
    } else {
        mean_accuracy
    };

    let audit = ReadoutAudit::new(pred_parity, truth_parity, Some(probe));
    let verdict = Verdict::evaluate(&audit, 0.55, true);
    let event_work = Metrics::total_work(work, WorkCosts::unit());

    DriftArmOutcome {
        arm: arm.into(),
        label: label.into(),
        seed,
        n_params,
        work,
        event_work,
        mean_accuracy,
        final_rolling_accuracy,
        pre_drift_accuracy,
        post_drift_min_accuracy,
        mean_recovery_steps,
        recovery_rate,
        recovery_events,
        activity_sparsity,
        audit,
        verdict,
        rolling_curve,
        traces,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_local_step(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    seq: &[Sample],
    label: u32,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
) -> (u32, Vec<f32>, usize) {
    let frame_stride = enc.max_delay().saturating_add(1);
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let saved_thresholds: Vec<f32> = hidden_cells.iter().map(|&c| eng.cell(c).theta).collect();
    for &cell in &hidden_cells {
        eng.cell_mut(cell).theta = f32::INFINITY;
    }

    let mut latest_input_at = t0;
    for (frame_i, sample) in seq.iter().enumerate() {
        let encoded = enc.encode(sample);
        for ev in &encoded {
            let at = t0
                + (frame_i as Tick)
                    .saturating_mul(frame_stride)
                    .saturating_add(ev.t);
            latest_input_at = latest_input_at.max(at);
            eng.force_spike(ev.cell, at);
        }
    }

    let selection_until = latest_input_at
        .checked_add(eng.max_synaptic_delay().max(1))
        .expect("selection window overflow");
    let _ = eng.step_until(selection_until);

    let scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            (cell, eng.cell(cell).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let active_cells = k_wta(&scores, area.effective_k());
    let active_count = active_cells.len();
    area.log_activity(active_count);

    for &cell in &hidden_cells {
        eng.cell_mut(cell).v = 0.0;
    }
    let winner_at = selection_until
        .checked_add(1)
        .expect("winner time overflow");
    for &cell in &active_cells {
        eng.force_spike(cell, winner_at);
    }
    let readout_until = winner_at
        .checked_add(eng.max_synaptic_delay().max(1) + 4)
        .expect("readout horizon overflow");
    let produced = eng.step_until(readout_until);

    let mut charges: Vec<f32> = (0..n_classes)
        .map(|c| eng.last_step_charge(readout0 + c as CellId))
        .collect();
    for (c, ch) in charges.iter_mut().enumerate() {
        let cell = readout0 + c as CellId;
        if produced.as_slice().iter().any(|sp| sp.cell == cell) {
            *ch += 1.0;
        }
    }

    let pred = charges
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);

    let selected = readout0 + pred;
    let target = readout0 + label;
    let action_at = readout_until.checked_add(1).expect("action time overflow");
    let delay = eng.max_synaptic_delay().max(1) + 4;

    if train {
        let correct = pred == label;
        let reward = if correct { 1.0 } else { -1.0 };
        eng.force_spike(selected, action_at);
        let until_sel = action_at
            .checked_add(delay)
            .expect("selected horizon overflow");
        let _ = eng.step_until(until_sel);
        let _ = learner.update_counted(eng, Modulators::reward(reward));
        clear_eligibility(eng);

        if !correct && target != selected {
            let target_at = until_sel
                .checked_add(2)
                .expect("target action time overflow");
            eng.force_spike(target, target_at);
            let until_tgt = target_at
                .checked_add(delay)
                .expect("target horizon overflow");
            let _ = eng.step_until(until_tgt);
            let _ = learner.update_counted(eng, Modulators::reward(1.0));
            clear_eligibility(eng);
        }
    } else {
        learner.observe_spikes(eng);
        clear_eligibility(eng);
    }

    for (&cell, theta) in hidden_cells.iter().zip(saved_thresholds) {
        eng.cell_mut(cell).theta = theta;
    }

    (pred, charges, active_count)
}

fn build_drift_sparse_csr(
    config: &DriftRunConfig,
    seed: u64,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
) -> Csr {
    let n_cells = n_in + n_hidden + n_classes;
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n_cells];

    // Input -> Hidden (sparse wiring via binn-areas WiringPrior).
    let in_range = 0..n_in as CellId;
    let hid_range = n_in as CellId..(n_in + n_hidden) as CellId;
    let p_inter = config.p_sparse.clamp(0.05, 1.0);
    let prior = WiringPrior::new(
        seed ^ 0xD81F_7A8C,
        vec![in_range, hid_range.clone()],
        0.0,
        p_inter,
    );
    let proj = wire(AreaRole::Sensory, Pos::new(0), &prior);
    for (u, v) in proj.edges() {
        if (u as usize) < n_in && hid_range.contains(&v) {
            rows[u as usize].push(v);
        }
    }

    // Guarantee every input has at least one efferent edge into hidden.
    for (i, row) in rows.iter_mut().enumerate().take(n_in) {
        if row.is_empty() {
            row.push((n_in + (i % n_hidden)) as u32);
        }
    }

    // Hidden -> Readout (all-to-all so any assembly can drive any class readout).
    let readout0 = (n_in + n_hidden) as u32;
    for h in 0..n_hidden {
        let u = n_in + h;
        for c in 0..n_classes {
            rows[u].push(readout0 + c as u32);
        }
    }

    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
    }
    Csr::from_adjacency(&rows)
}

fn boost_readouts(eng: &mut Engine, readout0: CellId, n_classes: usize, factor: f32) {
    let r_end = readout0 + n_classes as CellId;
    let cols = eng.conn.col.clone();
    for (idx, &post) in cols.iter().enumerate() {
        if post >= readout0 && post < r_end {
            let new_w = eng.syn.as_slice()[idx].weight * factor;
            eng.syn.as_mut_slice()[idx].weight = new_w;
            eng.edge_w[idx] = new_w;
        }
    }
}

fn matched_sgd_hidden(target_params: usize, n_in: usize, n_classes: usize) -> usize {
    let denom = (n_in + n_classes + 1).max(1) as f64;
    let h = (target_params.saturating_sub(n_classes) as f64 / denom).round();
    (h as usize).max(1)
}

fn matched_bptt_hidden(target_params: usize, n_in: usize, n_classes: usize) -> usize {
    let denom = (n_in + n_classes).max(1) as f64;
    let h = (target_params.saturating_sub(n_classes) as f64 / denom).round();
    (h as usize).max(1)
}

fn check_param_parity(
    arm: &str,
    n_params_arm: usize,
    n_params_local: usize,
    tolerance: f64,
) -> ParamParityCheck {
    let denom = n_params_local.max(1) as f64;
    let relative_diff = (n_params_arm as f64 - n_params_local as f64).abs() / denom;
    ParamParityCheck {
        arm: arm.into(),
        n_params_arm,
        n_params_local,
        relative_diff,
        tolerance,
        passed: relative_diff <= tolerance,
    }
}

#[inline]
fn to_work_counters(w: LearnWorkCounters) -> WorkCounters {
    WorkCounters {
        source_spikes: w.source_spikes,
        synaptic_deliveries: w.synaptic_deliveries,
        cell_updates: w.cell_updates,
        plasticity_updates: w.plasticity_updates,
    }
}

fn mean_f64(iter: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for v in iter {
        sum += v;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

fn mean_f32(iter: impl Iterator<Item = f32>) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for v in iter {
        sum += v as f64;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

fn mean_opt_f64(iter: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sum = 0.0;
    let mut n = 0usize;
    for v in iter {
        sum += v;
        n += 1;
    }
    if n == 0 {
        None
    } else {
        Some(sum / n as f64)
    }
}
