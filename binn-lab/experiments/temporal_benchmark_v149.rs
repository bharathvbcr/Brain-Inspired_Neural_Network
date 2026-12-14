//! Protocol-v149 modular long-horizon temporal benchmark and calibration harness.
//!
//! Runs calibration, Segregated Temporal Probe (STP) shortcut audits (STBP,
//! SDBP, NoTD), and parameter-matched local vs truncated/full BPTT comparisons
//! across Delayed Match-to-Sample, Cue Accumulation, and Delayed-XOR.
//!
//! Enforces:
//! - `ReadoutAudit` + `StimulusProbe` + `CeilingHealth` (`binn_lab::guards`)
//! - GC7 `activity_sparsity` via `RunLog::with_activity_sparsity` and
//!   `StructuredLogger::emit_results` on every arm and seed
//! - Deterministic FNV-1a config fingerprinting and gated freeze emission

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use binn_data::{
    notd_transform, sdbp_random_window, sdbp_single_frame, stbp_transform, CueAccumulationConfig,
    DelayedXorConfig, DmsConfig, TemporalSuiteExample, TemporalSuiteSplit, TemporalTaskConfig,
    TemporalTaskKind, TEMPORAL_SUITE_CHANCE, TEMPORAL_SUITE_N_CLASSES,
};
use binn_lab::guards::{CeilingHealth, ReadoutAudit, StimulusProbe, Verdict};
use binn_lab::{
    authorize_campaign, mean_or_nan, write_report, CampaignKind, RunLog, StructuredLogger,
};
use binn_learn::{
    train_temporal_arm, DenseTemporalExample, InputRateClassifier, InputRateConfig,
    RecurrentAlifConfig, RecurrentAlifNet, ShdExample, TemporalTrainingArm,
};

const PROTOCOL_VERSION: u64 = 149;
const CALIBRATION_MASTER_SEED: u64 = 0x7E4A_5149_CA1B_0001;
const SCIENTIFIC_MASTER_SEED: u64 = 0x7E4A_5149_5C1E_0001;
const DEFAULT_FREEZE_PATH: &str = "results/temporal_task_calibration_v149.txt";

/// Preregistered STP upper bound (`chance + 0.03`).
const STP_MAX_ACC: f32 = TEMPORAL_SUITE_CHANCE + 0.03;
/// Preregistered full BPTT calibration band.
const CEILING_MIN_ACC: f32 = 0.70;
const CEILING_MAX_ACC: f32 = 0.90;
/// Preregistered local learning floor.
const LOCAL_MIN_ACC: f32 = 0.55;
/// Input channel width locked in PREREG v149.
const DEFAULT_N_IN: usize = 12;
const DEFAULT_DECISION_DUR: usize = 4;

#[derive(Clone, Debug)]
struct ArmAggregate {
    arm: TemporalTrainingArm,
    accuracy: f32,
    loss: f32,
    activity_sparsity: f32,
    any_degenerate: bool,
    audit_verdict: Verdict,
}

#[derive(Clone, Debug)]
struct StpAuditResult {
    stbp_acc: f32,
    sdbp_acc: f32,
    notd_acc: f32,
}

impl StpAuditResult {
    fn passes(&self) -> bool {
        self.stbp_acc <= STP_MAX_ACC && self.sdbp_acc <= STP_MAX_ACC && self.notd_acc <= STP_MAX_ACC
    }
}

#[derive(Clone, Debug)]
struct CellSummary {
    config: TemporalTaskConfig,
    config_hash: String,
    arms: Vec<ArmAggregate>,
    stp: StpAuditResult,
    ceiling_health: CeilingHealth,
    calibration_pass: bool,
}

fn main() -> ExitCode {
    if let Err(error) = authorize_campaign(CampaignKind::Calibration) {
        eprintln!("temporal-benchmark-v149: {error}");
        return ExitCode::from(3);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("temporal-benchmark-v149: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut calibrate = false;
    let mut out: Option<PathBuf> = None;
    let mut freeze_path = PathBuf::from(DEFAULT_FREEZE_PATH);
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--calibrate" => calibrate = true,
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                ));
            }
            "--freeze-path" => {
                i += 1;
                freeze_path = PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--freeze-path requires a path".to_string())?,
                );
            }
            "-h" | "--help" => {
                println!(
                    "Usage: temporal-benchmark-v149 [--quick] [--calibrate] \
                     [--freeze-path PATH] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }

    let report_path = out.unwrap_or_else(|| {
        if calibrate {
            PathBuf::from("results/temporal_calibration_v149.md")
        } else {
            PathBuf::from("results/temporal_benchmark_v149.md")
        }
    });

    execute_suite(quick, calibrate, &freeze_path, &report_path)
}

fn candidate_tasks(delays: &[usize]) -> Vec<TemporalTaskConfig> {
    let mut out = Vec::with_capacity(delays.len() * 3);
    for &t_delay in delays {
        out.push(TemporalTaskConfig::Dms(DmsConfig::new(
            DEFAULT_N_IN,
            2,
            t_delay,
            0.25,
            DEFAULT_DECISION_DUR,
        )));
        out.push(TemporalTaskConfig::CueAccumulation(
            CueAccumulationConfig::new(DEFAULT_N_IN, 5, 20, t_delay, DEFAULT_DECISION_DUR),
        ));
        out.push(TemporalTaskConfig::DelayedXor(DelayedXorConfig::new(
            DEFAULT_N_IN,
            2,
            t_delay,
            DEFAULT_DECISION_DUR,
        )));
    }
    out
}

fn suite_to_dense(examples: &[TemporalSuiteExample]) -> Vec<DenseTemporalExample> {
    examples
        .iter()
        .map(|ex| DenseTemporalExample {
            frames: ex.frames.clone(),
            timesteps: ex.timesteps,
            n_in: ex.n_in,
            label: ex.label,
        })
        .collect()
}

fn suite_to_shd(examples: &[TemporalSuiteExample]) -> Vec<ShdExample> {
    examples
        .iter()
        .map(|ex| ShdExample {
            frames: ex.frames.clone(),
            t: ex.timesteps,
            n_in: ex.n_in,
            label: ex.label,
        })
        .collect()
}

fn config_fingerprint(cfg: TemporalTaskConfig, hidden: usize, epochs: usize) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100_0000_01b3);
    };
    mix(&mut hash, PROTOCOL_VERSION);
    mix(&mut hash, cfg.kind() as u64);
    mix(&mut hash, cfg.n_in() as u64);
    mix(&mut hash, cfg.t_delay() as u64);
    mix(&mut hash, cfg.total_timesteps() as u64);
    mix(&mut hash, cfg.decision_duration() as u64);
    mix(&mut hash, hidden as u64);
    mix(&mut hash, epochs as u64);
    format!("temporal-v{PROTOCOL_VERSION}-{hash:016x}")
}

fn execute_suite(
    quick: bool,
    calibrate: bool,
    freeze_path: &Path,
    report_path: &Path,
) -> Result<(), String> {
    let n_seeds = if quick {
        1
    } else if calibrate {
        5
    } else {
        10
    };
    let n_train = if quick {
        80
    } else if calibrate {
        240
    } else {
        400
    };
    let n_test = if quick {
        60
    } else if calibrate {
        120
    } else {
        200
    };
    let hidden = if quick {
        24
    } else if calibrate {
        48
    } else {
        64
    };
    let epochs = if quick {
        12
    } else if calibrate {
        25
    } else {
        30
    };
    let lr = 5e-3f32;
    let delays: &[usize] = if quick { &[8, 16] } else { &[8, 16, 32] };
    let master_seed = if calibrate {
        CALIBRATION_MASTER_SEED
    } else {
        SCIENTIFIC_MASTER_SEED
    };

    let arms: Vec<TemporalTrainingArm> = if quick {
        vec![
            TemporalTrainingArm::LocalBroadcastPm1,
            TemporalTrainingArm::LocalDfa,
            TemporalTrainingArm::LocalEprop,
            TemporalTrainingArm::TruncatedBptt { k: 1 },
            TemporalTrainingArm::TruncatedBptt { k: 16 },
            TemporalTrainingArm::FullBptt,
        ]
    } else {
        vec![
            TemporalTrainingArm::LocalBroadcastPm1,
            TemporalTrainingArm::LocalDfa,
            TemporalTrainingArm::LocalEprop,
            TemporalTrainingArm::TruncatedBptt { k: 1 },
            TemporalTrainingArm::TruncatedBptt { k: 16 },
            TemporalTrainingArm::TruncatedBptt { k: 32 },
            TemporalTrainingArm::FullBptt,
        ]
    };

    let mut logger = StructuredLogger::new();
    let mut cells = Vec::new();

    for cfg in candidate_tasks(delays) {
        let cfg_hash = config_fingerprint(cfg, hidden, epochs);
        let alif_cfg = RecurrentAlifConfig::new(
            cfg.n_in(),
            hidden,
            TEMPORAL_SUITE_N_CLASSES,
            cfg.decision_duration(),
        );

        let mut acc_by_arm: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
        let mut loss_by_arm: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
        let mut sparsity_by_arm: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
        let mut degen_by_arm = vec![false; arms.len()];
        let mut last_audit_by_arm: Vec<Option<ReadoutAudit>> = vec![None; arms.len()];

        let mut stbp_accs = Vec::new();
        let mut sdbp_accs = Vec::new();
        let mut notd_accs = Vec::new();

        for seed_idx in 0..n_seeds {
            let seed = master_seed
                ^ (seed_idx as u64).wrapping_mul(0x1000_0149)
                ^ ((cfg.kind() as u64) << 40)
                ^ ((cfg.t_delay() as u64) << 16);

            let split = TemporalSuiteSplit::generate(cfg, n_train, n_test, seed)?;
            let train_dense = suite_to_dense(&split.train);
            let test_dense = suite_to_dense(&split.test);
            let truths: Vec<bool> = split.test.iter().map(|e| e.label == 1).collect();

            // Shared-forward base network cloned across all arms.
            let initial = RecurrentAlifNet::new(alif_cfg, seed);
            let ref_fwd = initial.forward(&train_dense[0]);
            let expected_params = initial.parameter_count();

            for (arm_idx, &arm) in arms.iter().enumerate() {
                let mut model = initial.clone();
                if model.parameter_count() != expected_params {
                    return Err(format!("parameter count mismatch for {}", arm.label()));
                }
                if model.forward(&train_dense[0]) != ref_fwd {
                    return Err(format!(
                        "shared-forward clone parity failed for {}",
                        arm.label()
                    ));
                }

                train_temporal_arm(&mut model, arm, &train_dense, epochs, lr, seed);
                let eval = model.evaluate(&test_dense);

                // ReadoutAudit + StimulusProbe guard.
                let mut probe = StimulusProbe::new();
                for state in &eval.readout_states {
                    probe.observe_f32(state);
                }
                let preds_bool: Vec<bool> = eval.predictions.iter().map(|&p| p == 1).collect();
                let audit = ReadoutAudit::new(&preds_bool, &truths, Some(&probe));
                if audit.is_degenerate() {
                    degen_by_arm[arm_idx] = true;
                }
                last_audit_by_arm[arm_idx] = Some(audit);

                // GC7: emit RunLog with activity_sparsity (abort if missing).
                let mut log = RunLog::new(&cfg_hash, seed, arm.label())
                    .with_activity_sparsity(eval.activity_sparsity);
                log.accuracy = eval.accuracy;
                log.note = format!(
                    "task={} t_delay={} loss={:.6}",
                    cfg.kind().slug(),
                    cfg.t_delay(),
                    eval.loss
                );
                logger
                    .emit_results(&log)
                    .map_err(|e| format!("GC7 emit_results failed: {e}"))?;

                acc_by_arm[arm_idx].push(eval.accuracy);
                loss_by_arm[arm_idx].push(eval.loss);
                sparsity_by_arm[arm_idx].push(eval.activity_sparsity);
            }

            // Segregated Temporal Probe (STP) shortcut checks:
            // 1) STBP: time-permuted sequence evaluated with cloned Full BPTT.
            let stbp_train = suite_to_dense(&stbp_transform(&split.train, seed ^ 0x57B1));
            let stbp_test = suite_to_dense(&stbp_transform(&split.test, seed ^ 0x57B2));
            let mut stbp_net = initial.clone();
            train_temporal_arm(
                &mut stbp_net,
                TemporalTrainingArm::FullBptt,
                &stbp_train,
                epochs,
                lr,
                seed,
            );
            stbp_accs.push(stbp_net.evaluate(&stbp_test).accuracy);

            // 2) SDBP: single frame (frame 0) and narrow 2-step random window.
            let sdbp_single_train = suite_to_dense(&sdbp_single_frame(&split.train, 0));
            let sdbp_single_test = suite_to_dense(&sdbp_single_frame(&split.test, 0));
            let mut sdbp_single_net = initial.clone();
            train_temporal_arm(
                &mut sdbp_single_net,
                TemporalTrainingArm::FullBptt,
                &sdbp_single_train,
                epochs,
                lr,
                seed,
            );
            let single_acc = sdbp_single_net.evaluate(&sdbp_single_test).accuracy;

            let sdbp_win_train =
                suite_to_dense(&sdbp_random_window(&split.train, 2, seed ^ 0x5DB1));
            let sdbp_win_test = suite_to_dense(&sdbp_random_window(&split.test, 2, seed ^ 0x5DB2));
            let mut sdbp_win_net = initial.clone();
            train_temporal_arm(
                &mut sdbp_win_net,
                TemporalTrainingArm::FullBptt,
                &sdbp_win_train,
                epochs,
                lr,
                seed,
            );
            let win_acc = sdbp_win_net.evaluate(&sdbp_win_test).accuracy;
            sdbp_accs.push(single_acc.max(win_acc));

            // 3) NoTD: per-channel mean rates evaluated with InputRateClassifier.
            let notd_train = suite_to_shd(&notd_transform(&split.train));
            let notd_test = suite_to_shd(&notd_transform(&split.test));
            let mut rate_clf = InputRateClassifier::new(
                InputRateConfig {
                    n_in: cfg.n_in(),
                    n_classes: TEMPORAL_SUITE_N_CLASSES,
                    lr: 0.05,
                    epochs,
                },
                seed,
            );
            notd_accs.push(
                rate_clf
                    .train_and_evaluate(&notd_train, &notd_test)
                    .accuracy,
            );
        }

        let mut arm_aggs = Vec::with_capacity(arms.len());
        for (idx, &arm) in arms.iter().enumerate() {
            let acc = mean_or_nan(&acc_by_arm[idx]);
            let loss = mean_or_nan(&loss_by_arm[idx]);
            let sparsity = mean_or_nan(&sparsity_by_arm[idx]);
            let floor = if arm == TemporalTrainingArm::FullBptt {
                CEILING_MIN_ACC
            } else {
                LOCAL_MIN_ACC
            };
            let audit_verdict = if arm.is_gradient_baseline() {
                if degen_by_arm[idx] {
                    Verdict::Degenerate
                } else {
                    Verdict::Ceiling
                }
            } else if let Some(audit) = last_audit_by_arm[idx].as_ref() {
                if n_seeds == 1 {
                    Verdict::evaluate(audit, floor, !degen_by_arm[idx])
                } else {
                    Verdict::evaluate_mean(acc, floor, n_seeds, n_seeds, !degen_by_arm[idx])
                }
            } else {
                Verdict::InvalidHarness
            };
            arm_aggs.push(ArmAggregate {
                arm,
                accuracy: acc,
                loss,
                activity_sparsity: sparsity,
                any_degenerate: degen_by_arm[idx],
                audit_verdict,
            });
        }

        let full_bptt_acc = arm_aggs
            .iter()
            .find(|a| a.arm == TemporalTrainingArm::FullBptt)
            .map_or(f32::NAN, |a| a.accuracy);
        let local_eprop_acc = arm_aggs
            .iter()
            .find(|a| a.arm == TemporalTrainingArm::LocalEprop)
            .map_or(f32::NAN, |a| a.accuracy);
        let ceiling_health =
            CeilingHealth::evaluate(full_bptt_acc, local_eprop_acc, TEMPORAL_SUITE_CHANCE);
        let stp = StpAuditResult {
            stbp_acc: mean_or_nan(&stbp_accs),
            sdbp_acc: mean_or_nan(&sdbp_accs),
            notd_acc: mean_or_nan(&notd_accs),
        };
        let no_degen = arm_aggs
            .iter()
            .filter(|a| {
                matches!(
                    a.arm,
                    TemporalTrainingArm::FullBptt | TemporalTrainingArm::LocalEprop
                )
            })
            .all(|a| !a.any_degenerate);
        let ceiling_in_band = (CEILING_MIN_ACC..=CEILING_MAX_ACC).contains(&full_bptt_acc);
        let calibration_pass = no_degen
            && ceiling_health.is_usable()
            && ceiling_in_band
            && local_eprop_acc >= LOCAL_MIN_ACC
            && stp.passes();

        cells.push(CellSummary {
            config: cfg,
            config_hash: cfg_hash,
            arms: arm_aggs,
            stp,
            ceiling_health,
            calibration_pass,
        });
    }

    // Count distinct tasks with at least one passing calibration cell.
    let mut passing_tasks = Vec::new();
    for kind in [
        TemporalTaskKind::DelayedMatchToSample,
        TemporalTaskKind::CueAccumulation,
        TemporalTaskKind::DelayedXor,
    ] {
        if cells
            .iter()
            .any(|c| c.config.kind() == kind && c.calibration_pass)
        {
            passing_tasks.push(kind);
        }
    }
    let suite_gate_passed = passing_tasks.len() >= 2;
    let overall_verdict = if quick {
        Verdict::Underpowered
    } else if suite_gate_passed {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    let mut report = String::new();
    report.push_str("# Protocol v149 — Modular Long-Horizon Temporal Suite\n\n");
    report.push_str(&format!("**Protocol:** v{PROTOCOL_VERSION}  \n"));
    report.push_str(&format!(
        "**Mode:** {}  \n",
        if calibrate {
            "calibration"
        } else {
            "benchmark"
        }
    ));
    report.push_str(&format!(
        "**Schedule:** {} (`n_seeds={n_seeds}`, `n_train={n_train}`, `n_test={n_test}`, `hidden={hidden}`, `epochs={epochs}`)  \n",
        if quick { "QUICK / pilot" } else { "scientific" }
    ));
    report.push_str(&format!(
        "**GC7 RunLog records emitted:** {}  \n",
        logger.lines().len()
    ));
    report.push_str(&format!(
        "**Overall Verdict:** **{}** (`{}/3` tasks passed calibration gates)\n\n",
        overall_verdict.label(),
        passing_tasks.len()
    ));

    report.push_str("## STP Shortcut Audit & Ceiling Health\n\n");
    report.push_str(
        "| Task | `t_delay` | Config Hash | STBP | SDBP | NoTD | STP Gate | Ceiling Health | Gate Verdict |\n",
    );
    report.push_str("|---|---:|---|---:|---:|---:|---|---|---|\n");
    for cell in &cells {
        let stp_label = if cell.stp.passes() { "ok" } else { "shortcut" };
        let cell_verdict = if cell.calibration_pass {
            Verdict::Pass
        } else if !cell.ceiling_health.is_usable() || !cell.stp.passes() {
            Verdict::InvalidHarness
        } else {
            Verdict::Fail
        };
        report.push_str(&format!(
            "| {} | {} | `{}` | {:.4} | {:.4} | {:.4} | {} | {} | {} |\n",
            cell.config.kind().display_name(),
            cell.config.t_delay(),
            cell.config_hash,
            cell.stp.stbp_acc,
            cell.stp.sdbp_acc,
            cell.stp.notd_acc,
            stp_label,
            cell.ceiling_health.label(),
            cell_verdict.label(),
        ));
    }

    report.push_str("\n## Parameter-Matched Arm Metrics\n\n");
    report
        .push_str("| Task | `t_delay` | Arm | Accuracy | Loss | `activity_sparsity` | Verdict |\n");
    report.push_str("|---|---:|---|---:|---:|---:|---|\n");
    for cell in &cells {
        for arm in &cell.arms {
            report.push_str(&format!(
                "| {} | {} | `{}` | {:.4} | {:.4} | {:.6} | {} |\n",
                cell.config.kind().display_name(),
                cell.config.t_delay(),
                arm.arm.label(),
                arm.accuracy,
                arm.loss,
                arm.activity_sparsity,
                arm.audit_verdict.label(),
            ));
        }
    }

    write_report(report_path, &report)?;

    // Freeze emission: ONLY on non-quick `--calibrate` when all gates pass.
    if calibrate && !quick {
        if suite_gate_passed {
            let mut freeze_body = format!("protocol={PROTOCOL_VERSION}\n");
            for cell in cells.iter().filter(|c| c.calibration_pass) {
                freeze_body.push_str(&format!(
                    "task={} t_delay={} hash={}\n",
                    cell.config.kind().slug(),
                    cell.config.t_delay(),
                    cell.config_hash
                ));
            }
            if let Some(parent) = freeze_path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(freeze_path, freeze_body).map_err(|e| e.to_string())?;
        } else {
            eprintln!(
                "temporal-benchmark-v149: refusing to write freeze file {} — \
                 only {}/3 tasks passed calibration + STP gates (need >= 2)",
                freeze_path.display(),
                passing_tasks.len()
            );
        }
    }

    println!("{report}");
    Ok(())
}
