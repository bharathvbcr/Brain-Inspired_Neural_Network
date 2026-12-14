//! Class-Incremental & Non-Stationary Drift Continual Learning Benchmark (Tier 3).
//!
//! Default mode (no `--drift` flag): preserves the legacy class-incremental
//! benchmark comparing Online Learned B_i Alignment vs offline BPTT.
//!
//! Drift mode (`--drift abrupt|gradual|burst`): runs a prequential synthetic
//! concept-drift benchmark streaming from [`binn_data::SyntheticStream`], comparing
//! production `ThreeFactor` + `binn-areas` k-WTA against pure-Rust
//! [`SlidingWindowSgdBaseline`] and [`ContinualBpttBaseline`], with mandatory
//! [`ReadoutAudit`], [`StimulusProbe`], and GC7 `activity_sparsity` logging via
//! [`StructuredLogger::emit_results`].

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::{
    DriftSchedule, Metrics, RecoveryTimeMetric, RollingAccuracyTracker, SynthConfig,
    SyntheticStream, WorkCosts,
};
use binn_lab::{
    baseline_to_work_counters, freeze_trials, samples_to_gradient_examples, write_report, Config,
    OnlineLocalDriftLearner, ReadoutAudit, RunLog, StimulusProbe, StructuredLogger,
};
use binn_learn::{
    ContinualBpttBaseline, MatchedGradient, MatchedRlLearnedFb, SlidingWindowSgdBaseline,
    CONTINUAL_BPTT_LABEL, DEFAULT_MATCHED_BETA, SLIDING_WINDOW_SGD_LABEL,
};

const EXPERIMENT_NAME: &str = "continual-learning";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DriftMode {
    Abrupt,
    Gradual,
    Burst,
}

impl DriftMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "abrupt" => Ok(Self::Abrupt),
            "gradual" => Ok(Self::Gradual),
            "burst" => Ok(Self::Burst),
            other => Err(format!(
                "unknown --drift mode {other:?}; expected abrupt, gradual, or burst"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Abrupt => "abrupt",
            Self::Gradual => "gradual",
            Self::Burst => "burst",
        }
    }
}

struct DriftCli {
    mode: DriftMode,
    quick: bool,
    seed: u64,
    steps: usize,
    window: usize,
    out: Option<PathBuf>,
}

fn parse_drift_cli(args: &[String]) -> Result<Option<DriftCli>, String> {
    let mut mode: Option<DriftMode> = None;
    let mut quick = false;
    let mut seed: u64 = 6_100_001;
    let mut steps: Option<usize> = None;
    let mut window: usize = 24;
    let mut out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--drift" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--drift requires a value (abrupt|gradual|burst)".to_string())?;
                mode = Some(DriftMode::parse(val)?);
            }
            "--quick" => quick = true,
            "--seed" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--seed requires an integer".to_string())?;
                seed = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed {val:?}: {e}"))?;
            }
            "--steps" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--steps requires an integer".to_string())?;
                let n = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --steps {val:?}: {e}"))?;
                if n < 20 {
                    return Err("--steps must be >= 20".to_string());
                }
                steps = Some(n);
            }
            "--window" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--window requires an integer".to_string())?;
                let w = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --window {val:?}: {e}"))?;
                if w == 0 {
                    return Err("--window must be >= 1".to_string());
                }
                window = w;
            }
            "--out" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--out requires a file path".to_string())?;
                out = Some(PathBuf::from(val));
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
        i += 1;
    }

    let Some(mode) = mode else {
        return Ok(None);
    };
    let steps = steps.unwrap_or(if quick { 160 } else { 400 });
    Ok(Some(DriftCli {
        mode,
        quick,
        seed,
        steps,
        window,
        out,
    }))
}

fn run_drift_benchmark(cli: &DriftCli) -> Result<(), String> {
    let n_features = 8;
    let n_classes = 4;
    let change_point = cli.steps / 2;
    let schedule = match cli.mode {
        DriftMode::Abrupt => DriftSchedule::Abrupt {
            change_step: change_point as u64,
            shift: 1,
        },
        DriftMode::Gradual => DriftSchedule::Gradual {
            start_step: (cli.steps / 3) as u64,
            end_step: (cli.steps * 2 / 3) as u64,
            shift: 1,
        },
        DriftMode::Burst => DriftSchedule::BurstNoise {
            rate: 0.25,
            burst_len: 4,
            intensity: 0.75,
        },
    };

    let cfg = SynthConfig {
        seed: cli.seed,
        n_features,
        n_classes,
        sequence_len: 1,
        difficulty: 0.12,
        depth: 1,
        drift: Some(schedule),
    };
    let cfg_hash = format!("drift-{}-{:016x}", cli.mode.as_str(), cfg.fingerprint());
    let mut stream = SyntheticStream::new(cfg);

    let hidden_local = 16;
    let k_winners = 4;
    let mut local = OnlineLocalDriftLearner::new(
        n_features,
        hidden_local,
        n_classes,
        k_winners,
        0.04,
        1e-4,
        8.0,
        cli.seed,
    );
    let mut sw_sgd = SlidingWindowSgdBaseline::new(n_features, n_classes, 0.25, 32, cli.seed);
    let mut cbptt = ContinualBpttBaseline::new(n_features, 12, n_classes, 0.08, cli.seed);

    let recovery_target = 0.50;
    let mut local_roll = RollingAccuracyTracker::new(cli.window);
    let mut sgd_roll = RollingAccuracyTracker::new(cli.window);
    let mut bptt_roll = RollingAccuracyTracker::new(cli.window);

    let mut local_rec = RecoveryTimeMetric::new(change_point, recovery_target);
    let mut sgd_rec = RecoveryTimeMetric::new(change_point, recovery_target);
    let mut bptt_rec = RecoveryTimeMetric::new(change_point, recovery_target);

    let mut local_probe = StimulusProbe::new();
    let mut sgd_probe = StimulusProbe::new();
    let mut bptt_probe = StimulusProbe::new();

    let mut local_preds_bin = Vec::with_capacity(cli.steps);
    let mut sgd_preds_bin = Vec::with_capacity(cli.steps);
    let mut bptt_preds_bin = Vec::with_capacity(cli.steps);
    let mut truths_bin = Vec::with_capacity(cli.steps);

    let mut local_sparsity_sum = 0.0_f64;
    let mut bptt_sparsity_sum = 0.0_f64;

    for step in 0..cli.steps {
        let sample = stream.next_sample();
        let label = sample.label.unwrap_or(0);
        truths_bin.push(label.is_multiple_of(2));

        let (l_pred, l_scores, l_sp) = local.observe_dense(&sample.values, label);
        local_probe.observe_f32(&l_scores);
        local_preds_bin.push(l_pred.is_multiple_of(2));
        local_sparsity_sum += f64::from(l_sp);
        let l_r = local_roll.record(l_pred == label);
        local_rec.observe(step, l_r);

        let (s_pred, s_logits) = sw_sgd.observe(&sample.values, label);
        sgd_probe.observe_f32(&s_logits);
        sgd_preds_bin.push(s_pred.is_multiple_of(2));
        let s_r = sgd_roll.record(s_pred == label);
        sgd_rec.observe(step, s_r);

        let (b_pred, b_logits, b_sp) = cbptt.observe_dense(&sample.values, label);
        bptt_probe.observe_f32(&b_logits);
        bptt_preds_bin.push(b_pred.is_multiple_of(2));
        bptt_sparsity_sum += f64::from(b_sp);
        let b_r = bptt_roll.record(b_pred == label);
        bptt_rec.observe(step, b_r);
    }

    let local_audit = ReadoutAudit::new(&local_preds_bin, &truths_bin, Some(&local_probe));
    let sgd_audit = ReadoutAudit::new(&sgd_preds_bin, &truths_bin, Some(&sgd_probe));
    let bptt_audit = ReadoutAudit::new(&bptt_preds_bin, &truths_bin, Some(&bptt_probe));

    let local_sparsity = (local_sparsity_sum / cli.steps as f64) as f32;
    let bptt_sparsity = (bptt_sparsity_sum / cli.steps as f64) as f32;
    // Dense linear baseline touches all inputs every step => activity_sparsity = 1.0.
    let sgd_sparsity = 1.0_f32;

    let local_work = local.work_counters();
    let sgd_work = baseline_to_work_counters(sw_sgd.work_counters());
    let bptt_work = baseline_to_work_counters(cbptt.work_counters());

    let local_acct = Metrics::activity_compute_account(
        local_work,
        WorkCosts::unit(),
        hidden_local,
        local_sparsity,
    );
    let sgd_acct =
        Metrics::activity_compute_account(sgd_work, WorkCosts::unit(), n_classes, sgd_sparsity);
    let bptt_acct =
        Metrics::activity_compute_account(bptt_work, WorkCosts::unit(), 12, bptt_sparsity);

    let mut logger = StructuredLogger::new();
    let emit_arm = |logger: &mut StructuredLogger,
                    cond: &str,
                    acc: f32,
                    sparsity: f32,
                    work: binn_data::WorkCounters,
                    acct: binn_data::ActivityComputeAccount,
                    note: String|
     -> Result<String, String> {
        let mut log = RunLog::new(&cfg_hash, cli.seed, cond)
            .with_activity_sparsity(sparsity)
            .with_f5_account(
                acct.event_work,
                acct.naive_activity_work,
                acct.work_vs_activity_ratio,
                work.source_spikes,
                work.synaptic_deliveries,
            );
        log.accuracy = acc;
        log.note = note;
        logger.emit_results(&log).map_err(|e| e.to_string())
    };

    let fmt_rec = |r: Option<usize>| match r {
        Some(v) => v.to_string(),
        None => "unrecovered".to_string(),
    };

    let line_local = emit_arm(
        &mut logger,
        "local-three-factor-kwta",
        local_roll.cumulative_accuracy() as f32,
        local_sparsity,
        local_work,
        local_acct,
        format!(
            "params={} rolling={:.4} recovery_steps={} distinct_states={}",
            local.n_params(),
            local_roll.rolling_accuracy(),
            fmt_rec(local_rec.recovery_steps()),
            local_probe.n_distinct_states()
        ),
    )?;
    let line_sgd = emit_arm(
        &mut logger,
        SLIDING_WINDOW_SGD_LABEL,
        sgd_roll.cumulative_accuracy() as f32,
        sgd_sparsity,
        sgd_work,
        sgd_acct,
        format!(
            "params={} rolling={:.4} recovery_steps={} distinct_states={}",
            sw_sgd.n_params(),
            sgd_roll.rolling_accuracy(),
            fmt_rec(sgd_rec.recovery_steps()),
            sgd_probe.n_distinct_states()
        ),
    )?;
    let line_bptt = emit_arm(
        &mut logger,
        CONTINUAL_BPTT_LABEL,
        bptt_roll.cumulative_accuracy() as f32,
        bptt_sparsity,
        bptt_work,
        bptt_acct,
        format!(
            "params={} rolling={:.4} recovery_steps={} distinct_states={}",
            cbptt.n_params(),
            bptt_roll.rolling_accuracy(),
            fmt_rec(bptt_rec.recovery_steps()),
            bptt_probe.n_distinct_states()
        ),
    )?;

    let mut report = String::new();
    report.push_str(&format!(
        "========================================================================\n\
         Synthetic Drift Benchmark ({EXPERIMENT_NAME})\n\
         mode={} quick={} seed={} steps={} window={} change_point={}\n\
         config_hash={}\n\
         ========================================================================\n",
        cli.mode.as_str(),
        cli.quick,
        cli.seed,
        cli.steps,
        cli.window,
        change_point,
        cfg_hash
    ));
    report.push_str(&format!(
        "Arm: local-three-factor-kwta | params={} | cum_acc={:.4} | rolling_acc={:.4} | recovery_steps={} | activity_sparsity={:.4} | event_work={:.0} | probe_states={}\n",
        local.n_params(),
        local_roll.cumulative_accuracy(),
        local_roll.rolling_accuracy(),
        fmt_rec(local_rec.recovery_steps()),
        local_sparsity,
        local_acct.event_work,
        local_probe.n_distinct_states(),
    ));
    report.push_str(&format!(
        "Arm: {SLIDING_WINDOW_SGD_LABEL} | params={} | cum_acc={:.4} | rolling_acc={:.4} | recovery_steps={} | activity_sparsity={:.4} | event_work={:.0} | probe_states={}\n",
        sw_sgd.n_params(),
        sgd_roll.cumulative_accuracy(),
        sgd_roll.rolling_accuracy(),
        fmt_rec(sgd_rec.recovery_steps()),
        sgd_sparsity,
        sgd_acct.event_work,
        sgd_probe.n_distinct_states(),
    ));
    report.push_str(&format!(
        "Arm: {CONTINUAL_BPTT_LABEL} | params={} | cum_acc={:.4} | rolling_acc={:.4} | recovery_steps={} | activity_sparsity={:.4} | event_work={:.0} | probe_states={}\n",
        cbptt.n_params(),
        bptt_roll.cumulative_accuracy(),
        bptt_roll.rolling_accuracy(),
        fmt_rec(bptt_rec.recovery_steps()),
        bptt_sparsity,
        bptt_acct.event_work,
        bptt_probe.n_distinct_states(),
    ));
    report.push_str(&format!(
        "\nReadoutAudit (binary parity projection):\n{}\n{}\n{}\n{}\n",
        ReadoutAudit::markdown_header(),
        local_audit.markdown_row("local-three-factor-kwta"),
        sgd_audit.markdown_row(SLIDING_WINDOW_SGD_LABEL),
        bptt_audit.markdown_row(CONTINUAL_BPTT_LABEL),
    ));
    report.push_str(&format!(
        "\nStructuredLogger (GC7):\n{line_local}\n{line_sgd}\n{line_bptt}\n"
    ));

    print!("{report}");
    if let Some(ref path) = cli.out {
        write_report(path, &report)?;
    }
    Ok(())
}

fn run_legacy_class_incremental() {
    let n_tasks = 3;
    let hidden = 256;
    let epochs_per_task = 40;
    let master_seed = 0x0071_AC00_001C_00F4_u64;

    println!("========================================================================");
    println!("Continual Learning Advantage Benchmark ({EXPERIMENT_NAME})");
    println!("Tasks={n_tasks}, hidden={hidden}, epochs_per_task={epochs_per_task}");
    println!("========================================================================\n");

    let mut cfg = Config::c1_default();
    cfg.n_hidden = hidden;

    let splits: Vec<_> = (0..n_tasks)
        .map(|t| {
            let seed = master_seed ^ (t as u64 * 0x1111_0222);
            freeze_trials(&cfg, seed)
        })
        .collect();

    let mut learned_fb =
        MatchedRlLearnedFb::new(hidden, 0.05, 0.0, 0.01, DEFAULT_MATCHED_BETA, master_seed);
    let mut bptt =
        MatchedGradient::new_feedforward(hidden, 0.05, DEFAULT_MATCHED_BETA, master_seed);

    for t_idx in 0..n_tasks {
        let train_data = samples_to_gradient_examples(&splits[t_idx].train);
        let test_data = samples_to_gradient_examples(&splits[t_idx].test);

        let r_fb = learned_fb.train_and_evaluate(epochs_per_task, &train_data, &test_data);
        let r_bptt = bptt.train_and_evaluate(epochs_per_task, &train_data, &test_data);

        println!(
            "Task {}: Train Acc -> LearnedFB={:.4} | BPTT={:.4}",
            t_idx + 1,
            r_fb.accuracy,
            r_bptt.accuracy
        );

        // Evaluate retention on previous tasks
        for (prev_t, split) in splits.iter().enumerate().take(t_idx + 1) {
            let prev_test = samples_to_gradient_examples(&split.test);
            let acc_fb = learned_fb.evaluate(&prev_test);
            let acc_bptt = bptt.evaluate(&prev_test);
            println!(
                "   -> Retention on Task {}: LearnedFB={:.4} | BPTT={:.4}",
                prev_t + 1,
                acc_fb,
                acc_bptt
            );
        }
    }

    println!("\nContinual Learning Evaluation Complete.");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_drift_cli(&args) {
        Ok(Some(cli)) => match run_drift_benchmark(&cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("{EXPERIMENT_NAME}: {err}");
                ExitCode::from(2)
            }
        },
        Ok(None) => {
            run_legacy_class_incremental();
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{EXPERIMENT_NAME}: {err}");
            ExitCode::from(2)
        }
    }
}
