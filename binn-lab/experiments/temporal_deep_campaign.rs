//! Protocol-v144/v145 temporal-task calibration and shared-forward depth run.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use binn_data::{
    time_shuffle, TemporalDifficulty, TemporalOrderSplit, WorkCounters, TEMPORAL_DIFFICULTIES,
    TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_lab::benchmark_harness::{
    safe_work_per_accuracy, ArmRole, BenchmarkArm, BenchmarkHarness, BudgetTarget, MeasuredArm,
};
use binn_lab::guards::CeilingHealth;
use binn_lab::{
    mean_or_nan, temporal_order_to_dense_examples, temporal_order_to_shd_examples, write_report,
};
use binn_learn::{
    random_feedback, train_bptt, train_feedback, train_learned_feedback, InputRateClassifier,
    InputRateConfig, ParameterCount, SharedTemporalNet,
};

const CALIBRATION_PROTOCOL: u64 = 144;
const DEPTH_PROTOCOL: u64 = 145;
const CALIBRATION_MASTER_SEED: u64 = 0x7E4A_5144_0000_0001;
const SCIENTIFIC_MASTER_SEED: u64 = 0x7E4A_5145_0000_0001;
/// Constant-predictor rate for the temporal-order task; a BPTT ceiling must
/// clear it before anything can be measured against it.
const CHANCE: f32 = 1.0 / TEMPORAL_ORDER_N_CLASSES as f32;
const FREEZE_PATH: &str = "results/temporal_task_calibration_v144.txt";

#[derive(Clone, Copy, Debug, PartialEq)]
struct CalibrationResult {
    difficulty: TemporalDifficulty,
    rfb: f32,
    bptt: f32,
    raw: f32,
    shuffled: f32,
}

fn main() -> ExitCode {
    if let Err(error) = binn_lab::authorize_campaign(binn_lab::CampaignKind::LocalLearning) {
        eprintln!("temporal-deep-campaign: {error}");
        return ExitCode::from(3);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("temporal-deep-campaign: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut depth_run = false;
    let mut out: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--quick" => quick = true,
            "--depth-run" => depth_run = true,
            "--out" => {
                index += 1;
                out = Some(PathBuf::from(
                    args.get(index)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                ));
            }
            "-h" | "--help" => {
                println!("Usage: temporal-deep-campaign [--quick] [--depth-run] [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        index += 1;
    }
    if depth_run {
        run_depth(
            quick,
            out.unwrap_or_else(|| PathBuf::from("results/temporal_depth_v145.md")),
        )
    } else {
        run_calibration(
            quick,
            out.unwrap_or_else(|| PathBuf::from("results/temporal_calibration_v144.md")),
        )
    }
}

struct TemporalArm<F> {
    label: String,
    role: ArmRole,
    n_cells: usize,
    n_params: usize,
    epochs: usize,
    n_train: usize,
    exec: Option<F>,
}

impl<F> BenchmarkArm for TemporalArm<F>
where
    F: FnOnce(usize) -> f32,
{
    type Output = f32;

    fn label(&self) -> &str {
        &self.label
    }

    fn role(&self) -> ArmRole {
        self.role
    }

    fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<f32> {
        let epochs = match (self.role, budget_target) {
            (ArmRole::Reference, Some(target)) => target.train_epochs.max(1),
            _ => self.epochs,
        };
        let wall = Instant::now();
        let accuracy = (self.exec.take().expect("TemporalArm run once"))(epochs);
        let wall_secs = wall.elapsed().as_secs_f64();
        let work = WorkCounters {
            source_spikes: 0,
            synaptic_deliveries: (self.n_train * epochs * self.n_params) as u64,
            cell_updates: (self.n_train * epochs * self.n_cells) as u64,
            plasticity_updates: (self.n_train * epochs * self.n_params) as u64,
        };
        MeasuredArm {
            label: self.label.clone(),
            role: self.role,
            accuracy,
            activity_sparsity: 1.0,
            n_cells: self.n_cells,
            n_params: self.n_params,
            train_epochs: epochs,
            work,
            wall_secs,
            peak_rss_bytes: 0,
            work_per_accuracy: safe_work_per_accuracy(work, accuracy),
            payload: accuracy,
        }
    }
}

fn run_calibration(quick: bool, out: PathBuf) -> Result<(), String> {
    let n_seeds = if quick { 1 } else { 3 };
    let n_train = if quick { 40 } else { 200 };
    let n_test = if quick { 20 } else { 100 };
    let epochs = if quick { 3 } else { 20 };
    let hidden = if quick { 16 } else { 64 };
    let harness = BenchmarkHarness::strict();
    let mut last_budget_md = String::new();
    let mut results = Vec::new();
    for difficulty in TEMPORAL_DIFFICULTIES {
        let mut rfb = Vec::new();
        let mut bptt = Vec::new();
        let mut raw = Vec::new();
        let mut shuffled = Vec::new();
        for seed_index in 0..n_seeds {
            let seed = CALIBRATION_MASTER_SEED
                ^ (seed_index as u64).wrapping_mul(0x1000_009D)
                ^ ((difficulty.jitter_radius as u64) << 32)
                ^ difficulty.distractor_events as u64;
            let split = TemporalOrderSplit::generate(n_train, n_test, difficulty, seed)?;
            let train = temporal_order_to_dense_examples(&split.train);
            let test = temporal_order_to_dense_examples(&split.test);
            let initial = SharedTemporalNet::new(
                TEMPORAL_ORDER_N_IN,
                TEMPORAL_ORDER_T,
                TEMPORAL_ORDER_N_CLASSES,
                &[hidden],
                0.9,
                1.0,
                5.0,
                seed,
            );
            let mut treatment = initial.clone();
            let mut ceiling = initial.clone();
            if treatment.forward(&train[0]) != ceiling.forward(&train[0]) {
                return Err("shared-forward clone parity failed".into());
            }
            let net_params = ParameterCount::n_params(&initial);
            let n_cells = TEMPORAL_ORDER_N_IN + hidden + TEMPORAL_ORDER_N_CLASSES;
            let feedback = random_feedback(&initial, seed);
            let raw_train = temporal_order_to_shd_examples(&split.train);
            let raw_test = temporal_order_to_shd_examples(&split.test);
            let shuffled_train =
                temporal_order_to_dense_examples(&time_shuffle(&split.train, seed ^ 0x715A));
            let shuffled_test =
                temporal_order_to_dense_examples(&time_shuffle(&split.test, seed ^ 0x7E57));
            let mut shuffled_model = initial.clone();

            let mut local_arm = TemporalArm {
                label: "matched-rfb".into(),
                role: ArmRole::Local,
                n_cells,
                n_params: net_params,
                epochs,
                n_train: train.len(),
                exec: Some(|ep| {
                    train_feedback(&mut treatment, &feedback, &train, ep, 0.005);
                    treatment.accuracy(&test)
                }),
            };
            let mut ceiling_arm = TemporalArm {
                label: "bptt-ceiling".into(),
                role: ArmRole::Reference,
                n_cells,
                n_params: net_params,
                epochs,
                n_train: train.len(),
                exec: Some(|ep| {
                    train_bptt(&mut ceiling, &train, ep);
                    ceiling.accuracy(&test)
                }),
            };
            let raw_params = TEMPORAL_ORDER_N_IN * TEMPORAL_ORDER_N_CLASSES;
            let mut raw_arm = TemporalArm {
                label: "raw-rate-control".into(),
                role: ArmRole::Contrast,
                n_cells: TEMPORAL_ORDER_N_IN + TEMPORAL_ORDER_N_CLASSES,
                n_params: raw_params,
                epochs,
                n_train: raw_train.len(),
                exec: Some(|ep| {
                    let mut raw_model = InputRateClassifier::new(
                        InputRateConfig {
                            n_in: TEMPORAL_ORDER_N_IN,
                            n_classes: TEMPORAL_ORDER_N_CLASSES,
                            lr: 0.005,
                            epochs: ep,
                        },
                        seed,
                    );
                    raw_model.train_and_evaluate(&raw_train, &raw_test).accuracy
                }),
            };
            let mut shuffled_arm = TemporalArm {
                label: "time-shuffled-bptt".into(),
                role: ArmRole::Contrast,
                n_cells,
                n_params: net_params,
                epochs,
                n_train: shuffled_train.len(),
                exec: Some(|ep| {
                    train_bptt(&mut shuffled_model, &shuffled_train, ep);
                    shuffled_model.accuracy(&shuffled_test)
                }),
            };
            let mut others: [&mut dyn BenchmarkArm<Output = f32>; 3] =
                [&mut ceiling_arm, &mut raw_arm, &mut shuffled_arm];
            let run = harness.run(&mut local_arm, &mut others);
            let summaries = run.summaries();
            last_budget_md = BenchmarkHarness::render_budget_section(&summaries, &run.parity);
            rfb.push(run.local.payload);
            bptt.push(run.references[0].payload);
            raw.push(run.references[1].payload);
            shuffled.push(run.references[2].payload);
        }
        results.push(CalibrationResult {
            difficulty,
            rfb: mean_or_nan(&rfb),
            bptt: mean_or_nan(&bptt),
            raw: mean_or_nan(&raw),
            shuffled: mean_or_nan(&shuffled),
        });
    }
    let selected = results
        .iter()
        .rev()
        .find(|result| {
            (0.55..=0.80).contains(&result.rfb)
                && (0.65..=0.90).contains(&result.bptt)
                && result.raw <= 0.28
                && result.shuffled <= 0.28
        })
        .copied();
    let verdict = if quick {
        "PILOT"
    } else if selected.is_some() {
        "PASS"
    } else {
        "INVALID_TASK — no frozen candidate satisfies all calibration gates"
    };
    let mut rows = String::new();
    for result in &results {
        rows.push_str(&format!(
            "| ({}, {}) | {:.4} | {:.4} | {:.4} | {:.4} | {} |\n",
            result.difficulty.jitter_radius,
            result.difficulty.distractor_events,
            result.rfb,
            result.bptt,
            result.raw,
            result.shuffled,
            if Some(*result) == selected {
                "selected"
            } else {
                "no"
            },
        ));
    }
    let report = format!(
        "# Shortcut-resistant temporal task calibration\n\n\
         **Protocol:** v{CALIBRATION_PROTOCOL}  \n\
         **Schedule:** {}  \n\
         **Verdict:** **{verdict}**\n\n\
         | (jitter, distractors) | Matched RFB | BPTT | Raw rate | Time shuffled | Selected |\n\
         |---|---:|---:|---:|---:|---|\n\
         {rows}\n\
         Raw-rate insufficiency is structural: every quartet has byte-identical channel counts.\n\n\
         {last_budget_md}",
        if quick {
            "QUICK / non-citable"
        } else {
            "calibration-only seed family"
        },
    );
    write_report(&out, &report)?;
    if !quick {
        match selected {
            Some(result) => {
                let hash = calibration_hash(result.difficulty);
                fs::write(
                    FREEZE_PATH,
                    format!(
                        "protocol={CALIBRATION_PROTOCOL}\nhash=temporal-v144-{hash:016x}\n\
                         jitter={}\ndistractors={}\n",
                        result.difficulty.jitter_radius, result.difficulty.distractor_events
                    ),
                )
                .map_err(|error| error.to_string())?;
            }
            None => {
                // Never leave a stale freeze after a failed fresh calibration.
                if Path::new(FREEZE_PATH).is_file() {
                    return Err(format!(
                        "calibration invalid but an existing {FREEZE_PATH} must be adjudicated manually"
                    ));
                }
            }
        }
    }
    println!("{report}");
    Ok(())
}

fn run_depth(quick: bool, out: PathBuf) -> Result<(), String> {
    let difficulty = read_freeze(Path::new(FREEZE_PATH))?;
    let n_seeds = if quick { 1 } else { 10 };
    let n_train = if quick { 40 } else { 1_000 };
    let n_test = if quick { 20 } else { 500 };
    let epochs = if quick { 3 } else { 40 };
    let width = if quick { 16 } else { 128 };
    let harness = BenchmarkHarness::strict();
    let mut rows = String::new();
    let mut any_inversion = false;
    let mut last_budget_md = String::new();
    for depth in 1..=4 {
        let mut treatment_acc = Vec::new();
        let mut ceiling_acc = Vec::new();
        for seed_index in 0..n_seeds {
            let seed = SCIENTIFIC_MASTER_SEED ^ (seed_index as u64).wrapping_mul(0x1000_00D5);
            let split = TemporalOrderSplit::generate(n_train, n_test, difficulty, seed)?;
            let train = temporal_order_to_dense_examples(&split.train);
            let test = temporal_order_to_dense_examples(&split.test);
            let widths = vec![width; depth];
            let initial = SharedTemporalNet::new(
                TEMPORAL_ORDER_N_IN,
                TEMPORAL_ORDER_T,
                TEMPORAL_ORDER_N_CLASSES,
                &widths,
                0.9,
                1.0,
                5.0,
                seed,
            );
            let mut treatment = initial.clone();
            let mut ceiling = initial.clone();
            let mut feedback = random_feedback(&initial, seed);
            let base_params = ParameterCount::n_params(&initial);
            let feedback_params: usize = feedback.iter().map(Vec::len).sum();
            let n_cells = TEMPORAL_ORDER_N_IN + width * depth + TEMPORAL_ORDER_N_CLASSES;

            let mut local_arm = TemporalArm {
                label: format!("learned-feedback-d{depth}"),
                role: ArmRole::Local,
                n_cells,
                n_params: base_params + feedback_params,
                epochs,
                n_train: train.len(),
                exec: Some(|ep| {
                    train_learned_feedback(&mut treatment, &mut feedback, &train, ep, 0.005, 0.01);
                    treatment.accuracy(&test)
                }),
            };
            let mut ceiling_arm = TemporalArm {
                label: format!("bptt-ceiling-d{depth}"),
                role: ArmRole::Reference,
                n_cells,
                n_params: base_params,
                epochs,
                n_train: train.len(),
                exec: Some(|ep| {
                    train_bptt(&mut ceiling, &train, ep);
                    ceiling.accuracy(&test)
                }),
            };
            let mut others: [&mut dyn BenchmarkArm<Output = f32>; 1] = [&mut ceiling_arm];
            let run = harness.run(&mut local_arm, &mut others);
            let summaries = run.summaries();
            any_inversion |= run.parity.requires_invalid_harness();
            last_budget_md = BenchmarkHarness::render_budget_section(&summaries, &run.parity);
            treatment_acc.push(run.local.payload);
            ceiling_acc.push(run.references[0].payload);
        }
        let treatment = mean_or_nan(&treatment_acc);
        let ceiling = mean_or_nan(&ceiling_acc);
        // 2026-08-21: was a bare `ceiling + 0.01 < treatment` inversion test,
        // which is silent when the BPTT ceiling never learned and the treatment
        // is below it. `CeilingHealth` tests the reference against chance first.
        let health = CeilingHealth::evaluate(ceiling, treatment, CHANCE);
        any_inversion |= !health.is_usable();
        rows.push_str(&format!(
            "| {depth} | {width} × {depth} | {treatment:.4} | {ceiling:.4} | {} |\n",
            health.label()
        ));
    }
    let verdict = if quick {
        "PILOT"
    } else if any_inversion {
        "INVALID_HARNESS"
    } else {
        "PASS (mechanical schedule complete; scientific interpretation remains exploratory)"
    };
    let report = format!(
        "# Shared-forward temporal depth experiment\n\n\
         **Protocol:** v{DEPTH_PROTOCOL}  \n\
         **Schedule:** {}  \n\
         **Verdict:** **{verdict}**\n\n\
         | Depth | Widths | Learned feedback | True BPTT | Ceiling health |\n\
         |---:|---|---:|---:|---|\n\
         {rows}\n\
         {last_budget_md}",
        if quick {
            "QUICK / non-citable"
        } else {
            "10 fresh seeds, 40 epochs"
        }
    );
    write_report(&out, &report)?;
    println!("{report}");
    Ok(())
}

fn read_freeze(path: &Path) -> Result<TemporalDifficulty, String> {
    let text = fs::read_to_string(path).map_err(|_| {
        format!(
            "depth run refused: missing calibration freeze {}",
            path.display()
        )
    })?;
    let jitter = parse_field(&text, "jitter")?;
    let distractors = parse_field(&text, "distractors")?;
    let difficulty = TemporalDifficulty::new(jitter, distractors);
    if !TEMPORAL_DIFFICULTIES.contains(&difficulty) {
        return Err("calibration freeze names a non-preregistered difficulty".into());
    }
    Ok(difficulty)
}

fn parse_field(text: &str, name: &str) -> Result<usize, String> {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .ok_or_else(|| format!("calibration freeze missing {name}"))?
        .parse()
        .map_err(|error| format!("invalid {name}: {error}"))
}

fn calibration_hash(difficulty: TemporalDifficulty) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in [
        CALIBRATION_PROTOCOL,
        CALIBRATION_MASTER_SEED,
        difficulty.jitter_radius as u64,
        difficulty.distractor_events as u64,
    ] {
        hash ^= value;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_hashes_are_candidate_specific() {
        let hashes: Vec<_> = TEMPORAL_DIFFICULTIES
            .iter()
            .copied()
            .map(calibration_hash)
            .collect();
        for (index, hash) in hashes.iter().enumerate() {
            assert!(!hashes[..index].contains(hash));
        }
    }

    #[test]
    fn freeze_parser_rejects_unregistered_grid_points() {
        let path =
            std::env::temp_dir().join(format!("binn-temporal-freeze-{}.txt", std::process::id()));
        fs::write(&path, "jitter=2\ndistractors=7\n").unwrap();
        let result = read_freeze(&path);
        fs::remove_file(path).unwrap();
        assert!(result.is_err());
    }
}
