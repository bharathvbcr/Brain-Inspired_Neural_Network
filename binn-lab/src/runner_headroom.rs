//! Configurable-headroom temporal matched-architecture runner (`c1-headroom-*`).
//!
//! Executes all seven primary local credit rules and the SuperSpike BPTT ceiling
//! on one shared parameter and compute grid, selecting each arm's operating point
//! on a disjoint calibration seed block before confirmatory evaluation (`n >= 20`),
//! enforcing [`CeilingHealth`], [`ReadoutAudit`], T-4 ceiling band `(0.70, 0.90)`,
//! and GC7 activity-sparsity logging.

use std::fmt::Write as _;

use rayon::prelude::*;

use binn_data::{HeadroomTemporalExample, HeadroomTemporalSplit};
use binn_learn::{
    run_headroom_arm, HeadroomArm, HeadroomTrainSpec, RuntimeArmEval, RuntimeTemporalExample,
};

use crate::guards::{gap_closed_clamped, CeilingHealth, ReadoutAudit, StimulusProbe, Verdict};
use crate::headroom_config::{HeadroomConfig, T4_CEILING_MAX, T4_CEILING_MIN};
use crate::logging::{RunLog, StructuredLogger};

/// Selected grid operating point for one arm from the calibration seed block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectedGridPoint {
    pub lr: f32,
    pub lambda: f32,
    pub cal_mean_accuracy: f32,
}

/// Per-seed confirmatory record for one arm.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadroomSeedEval {
    pub seed: u64,
    pub accuracy: f32,
    pub loss: f32,
    pub activity_sparsity: f32,
    pub gap_closed: f32,
}

/// Aggregated confirmatory summary for one arm.
#[derive(Clone, Debug)]
pub struct HeadroomArmSummary {
    pub arm: HeadroomArm,
    pub selected: SelectedGridPoint,
    pub seeds: Vec<HeadroomSeedEval>,
    pub mean_accuracy: f32,
    pub std_error: f32,
    pub accuracy_lcb95: f32,
    pub mean_gap_closed: f32,
    pub gap_closed_se: f32,
    pub gap_closed_lcb95: f32,
    pub mean_activity_sparsity: f32,
    pub ceiling_health: CeilingHealth,
    pub readout_audit: ReadoutAudit,
    pub verdict: Verdict,
}

/// Full report for one `c1-headroom-*` execution.
#[derive(Clone, Debug)]
pub struct HeadroomReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub pilot: bool,
    pub ceiling_mean: f32,
    pub ceiling_se: f32,
    pub ceiling_in_t4_band: bool,
    pub any_ceiling_inversion: bool,
    pub any_readout_defect: bool,
    pub evaluable: bool,
    pub arms: Vec<HeadroomArmSummary>,
    /// Structured GC7-checked JSONL records emitted for every `(arm, seed)`.
    pub gc7_logs_jsonl: String,
}

#[derive(Default)]
pub struct HeadroomRunner;

impl HeadroomRunner {
    pub fn new() -> Self {
        Self
    }

    /// Run calibration operating-point selection followed by disjoint confirmatory evaluation.
    pub fn run(&mut self, config: &HeadroomConfig) -> HeadroomReport {
        config
            .task
            .validate()
            .expect("HeadroomConfig task must be valid");
        config.assert_disjoint_seed_blocks();
        let grid = config.grid_points();
        assert!(!grid.is_empty(), "HeadroomConfig grid must be non-empty");

        let cal_seeds = config.cal_seeds();
        let conf_seeds = config.conf_seeds();

        let cal_splits: Vec<(
            u64,
            Vec<RuntimeTemporalExample>,
            Vec<RuntimeTemporalExample>,
        )> = cal_seeds
            .iter()
            .map(|&s| generate_runtime_split(config, s))
            .collect();

        // Phase 1: Disjoint calibration seed block — select operating point per arm.
        let mut selected_points: Vec<(HeadroomArm, SelectedGridPoint)> =
            Vec::with_capacity(HeadroomArm::ALL_ARMS.len());
        for arm in HeadroomArm::ALL_ARMS {
            let mut best: Option<SelectedGridPoint> = None;
            for &(lr, lambda) in &grid {
                let spec = make_spec(config, lr, lambda);
                let accs: Vec<f32> = cal_splits
                    .par_iter()
                    .map(|(seed, train, test)| {
                        run_headroom_arm(arm, &spec, *seed, train, test).accuracy
                    })
                    .collect();
                let acc_sum: f32 = accs.iter().sum();
                let mean_acc = acc_sum / cal_splits.len().max(1) as f32;
                let better = match best {
                    None => true,
                    Some(prev) => mean_acc > prev.cal_mean_accuracy + 1e-7,
                };
                if better {
                    best = Some(SelectedGridPoint {
                        lr,
                        lambda,
                        cal_mean_accuracy: mean_acc,
                    });
                }
            }
            selected_points.push((arm, best.expect("grid is non-empty")));
        }

        // Phase 2: Disjoint confirmatory seed block — evaluate every arm at its selected point.
        let conf_splits: Vec<(
            u64,
            Vec<RuntimeTemporalExample>,
            Vec<RuntimeTemporalExample>,
        )> = conf_seeds
            .iter()
            .map(|&s| generate_runtime_split(config, s))
            .collect();

        type RawArmEval = (HeadroomArm, SelectedGridPoint, Vec<(u64, RuntimeArmEval)>);
        let mut raw_evals: Vec<RawArmEval> = Vec::with_capacity(HeadroomArm::ALL_ARMS.len());
        let mut logger = StructuredLogger::new();
        let mut gc7_logs_jsonl = String::new();
        let config_hash = config.hash_string();

        for (arm, sel) in selected_points {
            let spec = make_spec(config, sel.lr, sel.lambda);
            let per_seed: Vec<(u64, RuntimeArmEval)> = conf_splits
                .par_iter()
                .map(|(seed, train, test)| {
                    (*seed, run_headroom_arm(arm, &spec, *seed, train, test))
                })
                .collect();
            for (seed, eval) in &per_seed {
                let mut log = RunLog::new(&config_hash, *seed, arm.label())
                    .with_activity_sparsity(eval.activity_sparsity);
                log.accuracy = eval.accuracy;
                log.note = format!(
                    "graph={} rung={} lr={} lambda={}",
                    config.forward.label(),
                    config.difficulty_rung,
                    sel.lr,
                    sel.lambda
                );
                // GC7 structural gate: refuses emission if activity_sparsity is missing.
                let line = logger
                    .emit_results(&log)
                    .expect("GC7: every headroom arm run must record activity_sparsity");
                gc7_logs_jsonl.push_str(&line);
                gc7_logs_jsonl.push('\n');
            }
            raw_evals.push((arm, sel, per_seed));
        }

        // Locate ceiling per-seed accuracies first.
        let ceiling_entry = raw_evals
            .iter()
            .find(|(arm, _, _)| arm.is_ceiling())
            .expect("SuperSpikeBptt ceiling arm must be present");
        let ceiling_accs: Vec<f32> = ceiling_entry.2.iter().map(|(_, e)| e.accuracy).collect();
        let (ceiling_mean, ceiling_se) = mean_and_se(&ceiling_accs);

        // Strict T-4 ceiling band check: (0.70, 0.90).
        let ceiling_in_t4_band = ceiling_mean > T4_CEILING_MIN && ceiling_mean < T4_CEILING_MAX;
        let pilot = config.quick || config.n_conf_seeds < config.scientific_n_seeds;

        // First pass: build audits and ceiling health for every arm so any
        // inversion or degeneracy on the ceiling blocks PASS/FAIL suite-wide.
        let mut audits: Vec<ReadoutAudit> = Vec::with_capacity(raw_evals.len());
        let mut healths: Vec<CeilingHealth> = Vec::with_capacity(raw_evals.len());
        let mut means_ses: Vec<(f32, f32)> = Vec::with_capacity(raw_evals.len());

        for (arm, _, per_seed) in &raw_evals {
            let accs: Vec<f32> = per_seed.iter().map(|(_, e)| e.accuracy).collect();
            let (mean, se) = mean_and_se(&accs);
            means_ses.push((mean, se));

            let mut all_preds = Vec::new();
            let mut all_truths = Vec::new();
            let mut probe = StimulusProbe::new();
            for (_, e) in per_seed {
                all_preds.extend_from_slice(&e.predictions);
                all_truths.extend_from_slice(&e.truths);
                for rv in &e.rate_vectors {
                    probe.observe_f32(rv);
                }
            }
            let audit = ReadoutAudit::new(&all_preds, &all_truths, Some(&probe));
            audits.push(audit);

            let health = if arm.is_ceiling() {
                CeilingHealth::evaluate(ceiling_mean, ceiling_mean, config.chance_baseline)
            } else {
                CeilingHealth::evaluate(ceiling_mean, mean, config.chance_baseline)
            };
            healths.push(health);
        }

        let ceiling_idx = raw_evals
            .iter()
            .position(|(arm, _, _)| arm.is_ceiling())
            .expect("ceiling index");
        let ceiling_degenerate = audits[ceiling_idx].is_degenerate();
        let any_ceiling_inversion = healths.iter().any(|h| !h.is_usable());
        let any_readout_defect = audits.iter().any(|a| a.is_degenerate());
        let evaluable = ceiling_in_t4_band && !ceiling_degenerate && !any_ceiling_inversion;

        let mut arms = Vec::with_capacity(raw_evals.len());
        for (idx, (arm, sel, per_seed)) in raw_evals.into_iter().enumerate() {
            let (mean_accuracy, std_error) = means_ses[idx];
            let accuracy_lcb95 = mean_accuracy - config.g2_confidence_z * std_error;

            let mut seed_evals = Vec::with_capacity(per_seed.len());
            let mut gaps = Vec::with_capacity(per_seed.len());
            let mut sparsities = Vec::with_capacity(per_seed.len());
            for (seed_i, (seed, eval)) in per_seed.into_iter().enumerate() {
                let gap = if arm.is_ceiling() {
                    1.0
                } else {
                    gap_closed_clamped(
                        eval.accuracy,
                        config.chance_baseline,
                        ceiling_accs[seed_i],
                        config.g2_min_reference_gap,
                    )
                    .unwrap_or(0.0)
                };
                gaps.push(gap);
                sparsities.push(eval.activity_sparsity);
                seed_evals.push(HeadroomSeedEval {
                    seed,
                    accuracy: eval.accuracy,
                    loss: eval.loss,
                    activity_sparsity: eval.activity_sparsity,
                    gap_closed: gap,
                });
            }
            let (mean_gap_closed, gap_closed_se) = mean_and_se(&gaps);
            let gap_closed_lcb95 = mean_gap_closed - config.g2_confidence_z * gap_closed_se;
            let (mean_activity_sparsity, _) = mean_and_se(&sparsities);

            let readout_audit = audits[idx].clone();
            let ceiling_health = healths[idx];

            let verdict = if arm.is_ceiling() {
                if readout_audit.is_degenerate() {
                    Verdict::Degenerate
                } else if !ceiling_in_t4_band || any_ceiling_inversion {
                    Verdict::InvalidHarness
                } else {
                    Verdict::Ceiling
                }
            } else if readout_audit.is_degenerate() {
                Verdict::Degenerate
            } else if !evaluable || !ceiling_health.is_usable() {
                Verdict::InvalidHarness
            } else if pilot {
                Verdict::Underpowered
            } else if gap_closed_lcb95 > config.g2_min_gap_closed
                && mean_accuracy >= config.g2_min_accuracy
            {
                Verdict::Pass
            } else {
                Verdict::Fail
            };

            arms.push(HeadroomArmSummary {
                arm,
                selected: sel,
                seeds: seed_evals,
                mean_accuracy,
                std_error,
                accuracy_lcb95,
                mean_gap_closed,
                gap_closed_se,
                gap_closed_lcb95,
                mean_activity_sparsity,
                ceiling_health,
                readout_audit,
                verdict,
            });
        }

        HeadroomReport {
            config_hash,
            protocol_version: config.protocol_version,
            pilot,
            ceiling_mean,
            ceiling_se,
            ceiling_in_t4_band,
            any_ceiling_inversion,
            any_readout_defect,
            evaluable,
            arms,
            gc7_logs_jsonl,
        }
    }

    /// Render a self-contained markdown report with per-arm summary and per-seed spreads.
    pub fn render_markdown(report: &HeadroomReport, config: &HeadroomConfig) -> String {
        let mut md = String::new();
        let _ = writeln!(
            md,
            "# BINN Configurable-Headroom Temporal Matched-Arch Suite (`{}`)\n",
            config.forward.label()
        );
        let _ = writeln!(
            md,
            "- schedule: **{}**",
            if report.pilot {
                "PILOT (development only — not a scientific verdict)"
            } else {
                "SCIENTIFIC"
            }
        );
        let _ = writeln!(md, "- config hash: `{}`", report.config_hash);
        let _ = writeln!(md, "- protocol version: {}", report.protocol_version);
        let _ = writeln!(md, "- forward graph: **{}**", config.forward.label());
        let _ = writeln!(
            md,
            "- difficulty rung: {} (`n_features={}, sequence_len={}, max_lag={}, distractors={}, signal_clutter={}, noise_amp={:.2}, clutter_amp={:.2}`)",
            config.difficulty_rung,
            config.task.n_features,
            config.task.sequence_len,
            config.task.max_lag,
            config.task.distractor_events,
            config.task.signal_clutter_events,
            config.task.noise_amplitude,
            config.task.clutter_amplitude,
        );
        let _ = writeln!(
            md,
            "- architecture: `hidden={}, in_scale={:.4}, beta={:.1}, epochs={}, batch={}, train/test={}/{}`",
            config.n_hidden,
            config.in_scale,
            config.beta,
            config.epochs,
            config.batch_size,
            config.n_train,
            config.n_test,
        );
        let _ = writeln!(
            md,
            "- disjoint seed blocks: calibration `n={}` (`0x{:016x}`) vs confirmatory `n={}` (`0x{:016x}`)",
            config.n_cal_seeds,
            config.cal_master_seed,
            config.n_conf_seeds,
            config.conf_master_seed,
        );
        let _ = writeln!(
            md,
            "- shared hyperparameter grid: `lr={:?}`, `lambda={:?}`",
            config.lr_grid, config.lambda_grid
        );
        let t4_status = if report.evaluable {
            "EVALUABLE (T-4 band 0.70 < ceiling < 0.90 MET; zero inversions)"
        } else {
            "NOT EVALUABLE (T-4 gate or ceiling/readout guard failed — verdicts refused)"
        };
        let _ = writeln!(
            md,
            "- T-4 ceiling gate: **{t4_status}** (ceiling = {:.4} ± {:.4})\n",
            report.ceiling_mean, report.ceiling_se
        );

        let _ = writeln!(md, "## Confirmatory Results\n");
        let _ = writeln!(
            md,
            "| arm | selected `(lr, λ)` | cal acc | mean acc | SE | 95% acc LCB | gap closed | 95% gap LCB | GC7 sparsity | ceiling health | readout defects | verdict |"
        );
        let _ = writeln!(
            md,
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"
        );
        for row in &report.arms {
            let _ = writeln!(
                md,
                "| {} | `({:.4}, {:.4})` | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} | {} |",
                row.arm.display_name(),
                row.selected.lr,
                row.selected.lambda,
                row.selected.cal_mean_accuracy,
                row.mean_accuracy,
                row.std_error,
                row.accuracy_lcb95,
                row.mean_gap_closed,
                row.gap_closed_lcb95,
                row.mean_activity_sparsity,
                row.ceiling_health.label(),
                row.readout_audit.defects.len(),
                row.verdict.label(),
            );
        }

        let _ = writeln!(md, "\n## Per-Seed Confirmatory Accuracy Spread\n");
        let _ = write!(md, "| seed |");
        for row in &report.arms {
            let _ = write!(md, " {} |", row.arm.display_name());
        }
        let _ = writeln!(md);
        let _ = write!(md, "|---:|");
        for _ in &report.arms {
            let _ = write!(md, "---:|");
        }
        let _ = writeln!(md);
        let n_seeds = report.arms.first().map(|a| a.seeds.len()).unwrap_or(0);
        for i in 0..n_seeds {
            let seed = report.arms[0].seeds[i].seed;
            let _ = write!(md, "| `0x{seed:016x}` |");
            for row in &report.arms {
                let _ = write!(md, " {:.4} |", row.seeds[i].accuracy);
            }
            let _ = writeln!(md);
        }

        md
    }
}

fn make_spec(config: &HeadroomConfig, lr: f32, lambda: f32) -> HeadroomTrainSpec {
    HeadroomTrainSpec {
        n_in: config.task.n_features,
        timesteps: config.task.sequence_len,
        hidden: config.n_hidden,
        forward: config.forward,
        lr,
        lambda,
        epochs: config.epochs,
        batch_size: config.batch_size,
        beta: config.beta,
        in_scale: config.in_scale,
    }
}

fn generate_runtime_split(
    config: &HeadroomConfig,
    seed: u64,
) -> (
    u64,
    Vec<RuntimeTemporalExample>,
    Vec<RuntimeTemporalExample>,
) {
    let split = HeadroomTemporalSplit::generate(config.n_train, config.n_test, config.task, seed)
        .expect("HeadroomTemporalSplit::generate");
    let train = split.train.iter().map(to_runtime_example).collect();
    let test = split.test.iter().map(to_runtime_example).collect();
    (seed, train, test)
}

fn to_runtime_example(ex: &HeadroomTemporalExample) -> RuntimeTemporalExample {
    RuntimeTemporalExample::new(
        ex.frames.clone(),
        ex.timesteps,
        ex.n_features,
        ex.label as f32,
    )
}

fn mean_and_se(xs: &[f32]) -> (f32, f32) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f32;
    let mean = xs.iter().sum::<f32>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::dfa_match_config::DfaMatchConfig;
    use crate::eventprop_match_config::EventPropMatchConfig;
    use crate::match_config::MatchConfig;
    use crate::rl_match_config::RlMatchConfig;
    use crate::runner::Runner;
    use binn_learn::MatchedForward;

    #[test]
    fn headroom_runner_is_deterministic_gc3_and_logs_sparsity() {
        let cfg = HeadroomConfig::quick(1, MatchedForward::FeedForward);
        let mut r1 = HeadroomRunner::new();
        let mut r2 = HeadroomRunner::new();
        let rep1 = r1.run(&cfg);
        let rep2 = r2.run(&cfg);

        assert_eq!(rep1.config_hash, rep2.config_hash);
        assert_eq!(rep1.ceiling_mean.to_bits(), rep2.ceiling_mean.to_bits());
        assert_eq!(rep1.arms.len(), 8);
        assert_eq!(rep1.gc7_logs_jsonl, rep2.gc7_logs_jsonl);
        assert!(rep1.gc7_logs_jsonl.contains("activity_sparsity"));
        for (a, b) in rep1.arms.iter().zip(rep2.arms.iter()) {
            assert_eq!(a.mean_accuracy.to_bits(), b.mean_accuracy.to_bits());
            assert_eq!(
                a.mean_activity_sparsity.to_bits(),
                b.mean_activity_sparsity.to_bits()
            );
            assert_eq!(a.verdict, b.verdict);
        }
    }

    #[test]
    fn archived_g2_and_canonical_c1_hashes_are_bit_identical() {
        assert_eq!(Config::c1_default().hash_string(), "c1-118207fbc3eaba53");
        assert_eq!(
            MatchConfig::scientific().hash_string(),
            "c1-match-6f6000f148f7d30c"
        );
        assert_eq!(
            DfaMatchConfig::scientific().hash_string(),
            "c1-dfa-f79c01ea36fe27d7"
        );
        assert_eq!(
            RlMatchConfig::scientific().hash_string(),
            "c1-rl-d35e13c758e522f8"
        );
        assert_eq!(
            EventPropMatchConfig::scientific().hash_string(),
            "c1-eventprop-f1e841c29755b1c8"
        );
    }

    #[test]
    fn f1_f2_f3_f4_decomposition_switches_cover_all_16_rungs_and_preserve_canonical_c1() {
        use std::collections::BTreeSet;
        let mut hashes = BTreeSet::new();
        for mask in 0u8..16 {
            let f1 = (mask & 1) != 0;
            let f2 = (mask & 2) != 0;
            let f3 = (mask & 4) != 0;
            let f4 = (mask & 8) != 0;
            let cfg = Config::c1_decomposition(f1, f2, f3, f4);
            assert!(
                hashes.insert(cfg.hash_string()),
                "duplicate hash for decomposition mask {mask:04b}"
            );
        }
        assert_eq!(hashes.len(), 16);

        // Quick execution smoke for F1-only, F2-only, and F4 all-units-update.
        let base_quick = Config::c1_quick();
        let mut runner = Runner::new();
        let base_rep = runner.run_c1(&base_quick);

        // Verify all-off explicit check is bit-identical to c1_quick.
        let mut explicit_off = base_quick.clone();
        explicit_off.f1_clear_pairing = false;
        explicit_off.f2_full_membrane_reset = false;
        explicit_off.f3_natural_spiking = false;
        explicit_off.f4_all_units_update = false;
        assert_eq!(base_quick.hash_string(), explicit_off.hash_string());
        let off_rep = runner.run_c1(&explicit_off);
        assert_eq!(
            base_rep.seeds[0].local_assembly.to_bits(),
            off_rep.seeds[0].local_assembly.to_bits()
        );
        assert_eq!(
            base_rep.seeds[0].activity_sparsity.to_bits(),
            off_rep.seeds[0].activity_sparsity.to_bits()
        );

        // F4 all-units-update must increase activity sparsity to ~1.0 (every hidden unit fires).
        let mut f4_cfg = base_quick.clone();
        f4_cfg.f4_all_units_update = true;
        let f4_rep = runner.run_c1(&f4_cfg);
        assert!(
            f4_rep.seeds[0].activity_sparsity > 0.95,
            "F4 all-units-update should fire all hidden units; got sparsity {}",
            f4_rep.seeds[0].activity_sparsity
        );
    }
}
