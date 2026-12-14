//! Protocol-v149 paired recurrent ALIF e-prop contrast with dual-timescale eligibility.
//!
//! Tests whether recurrent adaptive-threshold LIF dynamics, online dual-timescale
//! e-prop eligibility traces across `0..T`, `FixedRandomFeedback` with RMS parity
//! normalization, and strictly local rate homeostasis solve rate-immune Variant B
//! temporal spike-order credit assignment without channel-rate shortcuts.
//!
//! Protocol hygiene: fresh version (v149), fresh config hash, and fresh seed family.
//! All arms (local ALIF e-prop, SGD BPTT, Adam BPTT) are tuned on the exact same
//! preregistered `(lr, tau_a, beta_a, tau_f)` grid on a disjoint validation split
//! before freezing hyperparameters and evaluating on 5 fresh held-out seeds.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use rayon::prelude::*;

use binn_data::{
    time_shuffle, RateAccessibility, TemporalDifficulty, TemporalOrderSplit,
    RATE_ACCESSIBLE_MARKER_EVENTS, TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_N_CLASSES,
    TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_lab::{
    mean as mean_of, temporal_order_to_dense_examples, temporal_order_to_shd_examples,
    write_report, ReadoutAudit, StimulusProbe,
};
use binn_learn::{
    train_alif_bptt_adam, train_alif_bptt_sgd, train_alif_eprop, DenseTemporalExample,
    FixedRandomFeedback, InputRateClassifier, InputRateConfig, RecurrentAlifActivity,
    RecurrentAlifConfig, RecurrentAlifNet, ALIF_ACTIVE_RATE_MIN, ALIF_SATURATED_RATE_MIN,
};

const PROTOCOL_VERSION: u64 = 149;
const MASTER_SEED: u64 = 0x9A1F_E149_0000_0001;
const VALIDATION_SEED: u64 = 0x9A1F_E149_5641_4C01;
const N_SEEDS: usize = 5;
const N_VAL_TRAIN: usize = 80;
const N_VAL_EVAL: usize = 60;
const VAL_EPOCHS: usize = 12;
const N_TRAIN: usize = 200;
const N_TEST: usize = 100;
const EPOCHS: usize = 25;
const HIDDEN: usize = 64;

// Preregistered hyperparameter grid shared identically by all arms.
const LR_GRID: [f32; 3] = [0.005, 0.015, 0.03];
const TAU_A_GRID: [f32; 2] = [10.0, 20.0];
const BETA_A_GRID: [f32; 2] = [0.15, 0.30];
const TAU_F_GRID: [f32; 2] = [8.0, 16.0];

// Preregistered acceptance thresholds.
const RAW_RATE_HIGH: f32 = 0.90;
const CONTROL_CHANCE_MAX: f32 = 0.30;
const BPTT_FLOOR: f32 = 0.90;
const VARIANT_B_MEAN_FLOOR: f32 = 0.75;
const VARIANT_B_SEED_FLOOR: f32 = 0.65;
const ACTIVE_FRAC_MIN: f32 = 0.05;
const ACTIVE_FRAC_MAX: f32 = 0.50;

#[derive(Clone, Copy, Debug, PartialEq)]
struct GridPoint {
    lr: f32,
    tau_a: f32,
    beta_a: f32,
    tau_f: f32,
}

impl GridPoint {
    fn to_config(self) -> RecurrentAlifConfig {
        RecurrentAlifConfig::new(
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            HIDDEN,
            self.tau_a,
            self.beta_a,
            self.tau_f,
        )
    }

    fn format_short(self) -> String {
        format!(
            "lr={:.3}, tau_a={:.1}, beta_a={:.2}, tau_f={:.1}",
            self.lr, self.tau_a, self.beta_a, self.tau_f
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct FrozenGridSelection {
    local: GridPoint,
    local_val_acc: f32,
    bptt_sgd: GridPoint,
    bptt_sgd_val_acc: f32,
    bptt_adam: GridPoint,
    bptt_adam_val_acc: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    RateAccessible,
    RateImmune,
}

impl Variant {
    const ALL: [Self; 2] = [Self::RateAccessible, Self::RateImmune];

    const fn label(self) -> &'static str {
        match self {
            Self::RateAccessible => "A. rate-accessible",
            Self::RateImmune => "B. rate-immune",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PredictionHealth {
    accuracy: f32,
    classes: usize,
    majority: f32,
    distinct_states: usize,
    audit_fatal_free: bool,
}

#[derive(Clone, Copy, Debug)]
struct VariantSeedResult {
    seed: u64,
    variant: Variant,
    raw_rate: PredictionHealth,
    time_shuffled: Option<PredictionHealth>,
    local_train: PredictionHealth,
    local_test: PredictionHealth,
    bptt_sgd_test: PredictionHealth,
    bptt_adam_test: PredictionHealth,
    local_activity: RecurrentAlifActivity,
    bptt_adam_activity: RecurrentAlifActivity,
    end_modulator_rms: f32,
    param_count_local: usize,
    param_count_bptt: usize,
    replay_ok: bool,
    no_test_update: bool,
    pair_contract: bool,
    all_finite: bool,
}

#[derive(Clone, Copy, Debug)]
struct DifficultyAuditRow {
    difficulty: TemporalDifficulty,
    raw_rate_mean: f32,
    local_mean: f32,
    local_min: f32,
    local_max: f32,
    bptt_sgd_mean: f32,
    bptt_adam_mean: f32,
    local_active_frac: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutcomeCode {
    Pass,
    Fail,
    InvalidHarness,
}

impl OutcomeCode {
    const fn headline(self) -> &'static str {
        match self {
            Self::Pass => "PASS — recurrent ALIF e-prop solves Variant B without rate shortcuts",
            Self::Fail => "FAIL — recurrent ALIF e-prop missed Variant B preregistered gate",
            Self::InvalidHarness => {
                "INVALID_HARNESS — control validity, BPTT floor, or mechanical audit failed"
            }
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("recurrent-alif-eprop-contrast: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let expected_hash = config_hash();
    let mut out = PathBuf::from("results/recurrent_alif_eprop_v149.md");
    let args: Vec<String> = env::args().skip(1).collect();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--out" => {
                index += 1;
                out = PathBuf::from(
                    args.get(index)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                );
            }
            "--config-hash" => {
                index += 1;
                let requested = args
                    .get(index)
                    .ok_or_else(|| "--config-hash requires a value".to_string())?;
                if requested != &expected_hash {
                    return Err(format!(
                        "config hash mismatch: requested {requested}, expected {expected_hash}"
                    ));
                }
            }
            "-h" | "--help" => {
                println!(
                    "Usage: recurrent-alif-eprop-contrast \
                     [--config-hash {expected_hash}] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        index += 1;
    }

    let primary_difficulty = easiest_difficulty();

    // Step 1: Tune all arms on the exact same preregistered grid on a disjoint validation split.
    let frozen = tune_on_disjoint_validation(primary_difficulty)?;

    // Step 2: Evaluate frozen grid points on 5 fresh held-out seeds (Variant A & Variant B).
    let per_seed: Result<Vec<Vec<VariantSeedResult>>, String> = (0..N_SEEDS)
        .into_par_iter()
        .map(|seed_index| {
            let seed = derive_seed(seed_index);
            let immune = TemporalOrderSplit::generate_with_rate_accessibility(
                N_TRAIN,
                N_TEST,
                primary_difficulty,
                seed,
                RateAccessibility::Immune,
            )?;
            let accessible = TemporalOrderSplit::generate_with_rate_accessibility(
                N_TRAIN,
                N_TEST,
                primary_difficulty,
                seed,
                RateAccessibility::Accessible,
            )?;
            let pair_contract = paired_intervention_is_exact(&immune, &accessible);
            if !pair_contract {
                return Err(format!(
                    "paired task intervention contract failed at seed {seed}"
                ));
            }
            let mut pair_results = Vec::with_capacity(Variant::ALL.len());
            for variant in Variant::ALL {
                let split = match variant {
                    Variant::RateAccessible => &accessible,
                    Variant::RateImmune => &immune,
                };
                pair_results.push(run_variant_seed(
                    seed,
                    variant,
                    split,
                    frozen,
                    pair_contract,
                )?);
            }
            Ok(pair_results)
        })
        .collect();
    let results: Vec<VariantSeedResult> = per_seed?.into_iter().flatten().collect();

    // GC7: Refuse to emit report unless sparsity metrics are valid on every run.
    for r in &results {
        if !r.local_activity.is_valid() || !r.bptt_adam_activity.is_valid() {
            return Err(format!(
                "GC7 refusal: non-finite or out-of-range activity sparsity on seed {}",
                r.seed
            ));
        }
    }

    let var_a: Vec<_> = results
        .iter()
        .copied()
        .filter(|r| r.variant == Variant::RateAccessible)
        .collect();
    let var_b: Vec<_> = results
        .iter()
        .copied()
        .filter(|r| r.variant == Variant::RateImmune)
        .collect();

    let (outcome, health_summary) = evaluate_gates(&var_a, &var_b);

    // Step 3: If Variant B passed the primary gate, evaluate generalization across TEMPORAL_DIFFICULTIES.
    let difficulty_rows = if outcome == OutcomeCode::Pass {
        TEMPORAL_DIFFICULTIES
            .par_iter()
            .map(|&difficulty| run_difficulty_audit(difficulty, frozen))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };

    let report = render_report(
        &expected_hash,
        frozen,
        &results,
        &var_a,
        &var_b,
        outcome,
        &health_summary,
        &difficulty_rows,
    );
    write_report(&out, &report)?;
    println!("{report}");
    Ok(())
}

fn preregistered_grid() -> Vec<GridPoint> {
    let mut grid = Vec::new();
    for &lr in &LR_GRID {
        for &tau_a in &TAU_A_GRID {
            for &beta_a in &BETA_A_GRID {
                for &tau_f in &TAU_F_GRID {
                    grid.push(GridPoint {
                        lr,
                        tau_a,
                        beta_a,
                        tau_f,
                    });
                }
            }
        }
    }
    grid
}

fn tune_on_disjoint_validation(
    difficulty: TemporalDifficulty,
) -> Result<FrozenGridSelection, String> {
    let val_split = TemporalOrderSplit::generate_with_rate_accessibility(
        N_VAL_TRAIN,
        N_VAL_EVAL,
        difficulty,
        VALIDATION_SEED,
        RateAccessibility::Immune,
    )?;
    let val_train = temporal_order_to_dense_examples(&val_split.train);
    let val_eval = temporal_order_to_dense_examples(&val_split.test);
    let grid = preregistered_grid();

    struct GridEvalRow {
        point: GridPoint,
        local: Option<(f32, f32)>,
        sgd: Option<f32>,
        adam: Option<f32>,
    }

    let evaluated: Vec<GridEvalRow> = grid
        .par_iter()
        .map(|&gp| {
            let cfg = gp.to_config();
            let initial = RecurrentAlifNet::new(cfg, VALIDATION_SEED);
            let feedback =
                FixedRandomFeedback::new(HIDDEN, TEMPORAL_ORDER_N_CLASSES, VALIDATION_SEED);

            let mut local = initial.clone();
            let local_res =
                if train_alif_eprop(&mut local, &feedback, &val_train, VAL_EPOCHS, gp.lr).is_ok() {
                    let act = local.activity_summary(&val_eval);
                    let acc = local.accuracy(&val_eval);
                    let healthy = act.is_valid()
                        && act.active_fraction >= ACTIVE_FRAC_MIN
                        && act.active_fraction <= ACTIVE_FRAC_MAX;
                    let score = if healthy { acc } else { acc - 1.0 };
                    Some((score, acc))
                } else {
                    None
                };

            let mut sgd = initial.clone();
            let sgd_res = if train_alif_bptt_sgd(&mut sgd, &val_train, VAL_EPOCHS, gp.lr).is_ok() {
                Some(sgd.accuracy(&val_eval))
            } else {
                None
            };

            let mut adam = initial;
            let adam_res = if train_alif_bptt_adam(&mut adam, &val_train, VAL_EPOCHS, gp.lr).is_ok()
            {
                Some(adam.accuracy(&val_eval))
            } else {
                None
            };

            GridEvalRow {
                point: gp,
                local: local_res,
                sgd: sgd_res,
                adam: adam_res,
            }
        })
        .collect();

    let mut best_local = (grid[0], f32::NEG_INFINITY, -1.0f32);
    let mut best_sgd = (grid[0], -1.0f32);
    let mut best_adam = (grid[0], -1.0f32);
    for row in evaluated {
        if let Some((score, acc)) = row.local {
            if score > best_local.1 {
                best_local = (row.point, score, acc);
            }
        }
        if let Some(acc) = row.sgd {
            if acc > best_sgd.1 {
                best_sgd = (row.point, acc);
            }
        }
        if let Some(acc) = row.adam {
            if acc > best_adam.1 {
                best_adam = (row.point, acc);
            }
        }
    }

    Ok(FrozenGridSelection {
        local: best_local.0,
        local_val_acc: best_local.2,
        bptt_sgd: best_sgd.0,
        bptt_sgd_val_acc: best_sgd.1,
        bptt_adam: best_adam.0,
        bptt_adam_val_acc: best_adam.1,
    })
}

fn run_variant_seed(
    seed: u64,
    variant: Variant,
    split: &TemporalOrderSplit,
    frozen: FrozenGridSelection,
    pair_contract: bool,
) -> Result<VariantSeedResult, String> {
    let train = temporal_order_to_dense_examples(&split.train);
    let test = temporal_order_to_dense_examples(&split.test);
    let raw_train = temporal_order_to_shd_examples(&split.train);
    let raw_test = temporal_order_to_shd_examples(&split.test);

    // 1. Raw-rate control.
    let mut raw = InputRateClassifier::new(
        InputRateConfig {
            n_in: TEMPORAL_ORDER_N_IN,
            n_classes: TEMPORAL_ORDER_N_CLASSES,
            lr: frozen.local.lr,
            epochs: EPOCHS,
        },
        seed,
    );
    let raw_report = raw.train_and_evaluate(&raw_train, &raw_test);
    let raw_rate = PredictionHealth {
        accuracy: raw_report.accuracy,
        classes: raw_report.n_distinct_predicted,
        majority: raw_report.majority_pred_frac,
        distinct_states: raw_test.len(),
        audit_fatal_free: true,
    };

    // 2. Recurrent ALIF local e-prop arm + bit-exact replay.
    let local_init = RecurrentAlifNet::new(frozen.local.to_config(), seed);
    let feedback = FixedRandomFeedback::new(HIDDEN, TEMPORAL_ORDER_N_CLASSES, seed);
    let mut local = local_init.clone();
    let local_diag = train_alif_eprop(&mut local, &feedback, &train, EPOCHS, frozen.local.lr)?;
    let local_train = prediction_health(&local, &train);
    let local_test = prediction_health(&local, &test);
    let local_activity = local.activity_summary(&test);
    let end_modulator_rms = local.modulator_rms(&train, &feedback);

    let mut local_replay = local_init.clone();
    let local_replay_diag = train_alif_eprop(
        &mut local_replay,
        &feedback,
        &train,
        EPOCHS,
        frozen.local.lr,
    )?;
    let local_replay_ok = local.parameter_fingerprint() == local_replay.parameter_fingerprint()
        && local_diag == local_replay_diag;

    // 3. Time-shuffled control on Variant B.
    let time_shuffled = if variant == Variant::RateImmune {
        let shuf_train = temporal_order_to_dense_examples(&time_shuffle(&split.train, seed));
        let shuf_test =
            temporal_order_to_dense_examples(&time_shuffle(&split.test, seed ^ 0x5A0F_F1ED));
        let mut shuf_model = local_init.clone();
        train_alif_eprop(
            &mut shuf_model,
            &feedback,
            &shuf_train,
            EPOCHS,
            frozen.local.lr,
        )?;
        Some(prediction_health(&shuf_model, &shuf_test))
    } else {
        None
    };

    // 4. Parameter-matched SGD BPTT comparator + replay.
    let bptt_sgd_init = RecurrentAlifNet::new(frozen.bptt_sgd.to_config(), seed);
    let mut bptt_sgd = bptt_sgd_init.clone();
    let sgd_diag = train_alif_bptt_sgd(&mut bptt_sgd, &train, EPOCHS, frozen.bptt_sgd.lr)
        .map_err(|e| format!("SGD BPTT failed: {e}"))?;
    let bptt_sgd_test = prediction_health(&bptt_sgd, &test);
    let mut sgd_replay = bptt_sgd_init;
    let sgd_replay_diag = train_alif_bptt_sgd(&mut sgd_replay, &train, EPOCHS, frozen.bptt_sgd.lr)
        .map_err(|e| format!("SGD BPTT replay failed: {e}"))?;
    let sgd_replay_ok = bptt_sgd.parameter_fingerprint() == sgd_replay.parameter_fingerprint()
        && sgd_diag == sgd_replay_diag;

    // 5. Parameter-matched Adam BPTT comparator + replay.
    let bptt_adam_init = RecurrentAlifNet::new(frozen.bptt_adam.to_config(), seed);
    let mut bptt_adam = bptt_adam_init.clone();
    let adam_diag = train_alif_bptt_adam(&mut bptt_adam, &train, EPOCHS, frozen.bptt_adam.lr)
        .map_err(|e| format!("Adam BPTT failed: {e}"))?;
    let bptt_adam_test = prediction_health(&bptt_adam, &test);
    let bptt_adam_activity = bptt_adam.activity_summary(&test);
    let mut adam_replay = bptt_adam_init;
    let adam_replay_diag =
        train_alif_bptt_adam(&mut adam_replay, &train, EPOCHS, frozen.bptt_adam.lr)
            .map_err(|e| format!("Adam BPTT replay failed: {e}"))?;
    let adam_replay_ok = bptt_adam.parameter_fingerprint() == adam_replay.parameter_fingerprint()
        && adam_diag == adam_replay_diag;

    let param_count_local = local.trainable_parameter_count();
    let param_count_bptt = bptt_adam.trainable_parameter_count();
    if param_count_local != param_count_bptt
        || param_count_local != bptt_sgd.trainable_parameter_count()
    {
        return Err(format!(
            "parameter count mismatch: local={param_count_local}, sgd={}, adam={param_count_bptt}",
            bptt_sgd.trainable_parameter_count()
        ));
    }

    let all_finite = local.all_parameters_finite()
        && bptt_sgd.all_parameters_finite()
        && bptt_adam.all_parameters_finite()
        && end_modulator_rms.is_finite()
        && end_modulator_rms > 0.0;

    Ok(VariantSeedResult {
        seed,
        variant,
        raw_rate,
        time_shuffled,
        local_train,
        local_test,
        bptt_sgd_test,
        bptt_adam_test,
        local_activity,
        bptt_adam_activity,
        end_modulator_rms,
        param_count_local,
        param_count_bptt,
        replay_ok: local_replay_ok && sgd_replay_ok && adam_replay_ok,
        no_test_update: raw_report.no_test_update,
        pair_contract,
        all_finite,
    })
}

fn run_difficulty_audit(
    difficulty: TemporalDifficulty,
    frozen: FrozenGridSelection,
) -> Result<DifficultyAuditRow, String> {
    let mut raw_accs = Vec::with_capacity(N_SEEDS);
    let mut local_accs = Vec::with_capacity(N_SEEDS);
    let mut sgd_accs = Vec::with_capacity(N_SEEDS);
    let mut adam_accs = Vec::with_capacity(N_SEEDS);
    let mut active_fracs = Vec::with_capacity(N_SEEDS);

    for seed_index in 0..N_SEEDS {
        let seed = derive_seed(seed_index);
        let split = TemporalOrderSplit::generate_with_rate_accessibility(
            N_TRAIN,
            N_TEST,
            difficulty,
            seed,
            RateAccessibility::Immune,
        )?;
        let train = temporal_order_to_dense_examples(&split.train);
        let test = temporal_order_to_dense_examples(&split.test);
        let raw_train = temporal_order_to_shd_examples(&split.train);
        let raw_test = temporal_order_to_shd_examples(&split.test);

        let mut raw = InputRateClassifier::new(
            InputRateConfig {
                n_in: TEMPORAL_ORDER_N_IN,
                n_classes: TEMPORAL_ORDER_N_CLASSES,
                lr: frozen.local.lr,
                epochs: EPOCHS,
            },
            seed,
        );
        raw_accs.push(raw.train_and_evaluate(&raw_train, &raw_test).accuracy);

        let feedback = FixedRandomFeedback::new(HIDDEN, TEMPORAL_ORDER_N_CLASSES, seed);
        let mut local = RecurrentAlifNet::new(frozen.local.to_config(), seed);
        train_alif_eprop(&mut local, &feedback, &train, EPOCHS, frozen.local.lr)?;
        local_accs.push(local.accuracy(&test));
        active_fracs.push(local.activity_summary(&test).active_fraction);

        let mut sgd = RecurrentAlifNet::new(frozen.bptt_sgd.to_config(), seed);
        train_alif_bptt_sgd(&mut sgd, &train, EPOCHS, frozen.bptt_sgd.lr)
            .map_err(|e| format!("SGD BPTT difficulty audit failed: {e}"))?;
        sgd_accs.push(sgd.accuracy(&test));

        let mut adam = RecurrentAlifNet::new(frozen.bptt_adam.to_config(), seed);
        train_alif_bptt_adam(&mut adam, &train, EPOCHS, frozen.bptt_adam.lr)
            .map_err(|e| format!("Adam BPTT difficulty audit failed: {e}"))?;
        adam_accs.push(adam.accuracy(&test));
    }

    let local_min = local_accs.iter().copied().fold(f32::INFINITY, f32::min);
    let local_max = local_accs.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    Ok(DifficultyAuditRow {
        difficulty,
        raw_rate_mean: mean_of(&raw_accs),
        local_mean: mean_of(&local_accs),
        local_min,
        local_max,
        bptt_sgd_mean: mean_of(&sgd_accs),
        bptt_adam_mean: mean_of(&adam_accs),
        local_active_frac: mean_of(&active_fracs),
    })
}

struct GateHealthSummary {
    mechanical_ok: bool,
    controls_ok: bool,
    bptt_ok: bool,
    activity_ok: bool,
    scientific_ok: bool,
}

fn evaluate_gates(
    var_a: &[VariantSeedResult],
    var_b: &[VariantSeedResult],
) -> (OutcomeCode, GateHealthSummary) {
    let all = var_a.iter().chain(var_b.iter());
    let mechanical_ok = all.clone().all(|r| {
        r.replay_ok
            && r.no_test_update
            && r.pair_contract
            && r.all_finite
            && r.param_count_local == r.param_count_bptt
            && r.local_activity.is_valid()
            && r.bptt_adam_activity.is_valid()
            && r.local_test.audit_fatal_free
            && r.local_test.distinct_states > 1
            && r.local_test.majority.is_finite()
    });

    let raw_a_mean = mean_of(
        &var_a
            .iter()
            .map(|r| r.raw_rate.accuracy)
            .collect::<Vec<_>>(),
    );
    let raw_b_mean = mean_of(
        &var_b
            .iter()
            .map(|r| r.raw_rate.accuracy)
            .collect::<Vec<_>>(),
    );
    let shuf_b_mean = mean_of(
        &var_b
            .iter()
            .filter_map(|r| r.time_shuffled.map(|s| s.accuracy))
            .collect::<Vec<_>>(),
    );

    let bptt_a_best = mean_of(
        &var_a
            .iter()
            .map(|r| r.bptt_adam_test.accuracy.max(r.bptt_sgd_test.accuracy))
            .collect::<Vec<_>>(),
    );
    let bptt_b_best = mean_of(
        &var_b
            .iter()
            .map(|r| r.bptt_adam_test.accuracy.max(r.bptt_sgd_test.accuracy))
            .collect::<Vec<_>>(),
    );

    let controls_ok = raw_a_mean >= RAW_RATE_HIGH
        && raw_b_mean <= CONTROL_CHANCE_MAX
        && shuf_b_mean <= CONTROL_CHANCE_MAX;
    let bptt_ok = bptt_a_best >= BPTT_FLOOR && bptt_b_best >= BPTT_FLOOR;

    let local_b_accs: Vec<f32> = var_b.iter().map(|r| r.local_test.accuracy).collect();
    let local_b_mean = mean_of(&local_b_accs);
    let local_b_min = local_b_accs.iter().copied().fold(f32::INFINITY, f32::min);
    let all_4_classes = var_b
        .iter()
        .all(|r| r.local_test.classes == TEMPORAL_ORDER_N_CLASSES);

    let local_b_active_mean = mean_of(
        &var_b
            .iter()
            .map(|r| r.local_activity.active_fraction)
            .collect::<Vec<_>>(),
    );
    let activity_ok = (ACTIVE_FRAC_MIN..=ACTIVE_FRAC_MAX).contains(&local_b_active_mean);

    let scientific_ok = local_b_mean >= VARIANT_B_MEAN_FLOOR
        && local_b_min >= VARIANT_B_SEED_FLOOR
        && all_4_classes
        && activity_ok;

    let outcome = classify_verdict(mechanical_ok, controls_ok, bptt_ok, scientific_ok);
    (
        outcome,
        GateHealthSummary {
            mechanical_ok,
            controls_ok,
            bptt_ok,
            activity_ok,
            scientific_ok,
        },
    )
}

fn classify_verdict(
    mechanical_ok: bool,
    controls_ok: bool,
    bptt_ok: bool,
    scientific_ok: bool,
) -> OutcomeCode {
    if !mechanical_ok || !controls_ok || !bptt_ok {
        OutcomeCode::InvalidHarness
    } else if scientific_ok {
        OutcomeCode::Pass
    } else {
        OutcomeCode::Fail
    }
}

fn prediction_health(
    model: &RecurrentAlifNet,
    examples: &[DenseTemporalExample],
) -> PredictionHealth {
    let before = model.parameter_fingerprint();
    let mut counts = [0usize; TEMPORAL_ORDER_N_CLASSES];
    let mut correct = 0usize;
    let mut probe = StimulusProbe::new();
    let mut bin_preds = Vec::with_capacity(examples.len());
    let mut bin_truths = Vec::with_capacity(examples.len());

    for example in examples {
        let fwd = model.forward(example);
        probe.observe_f32(&fwd.features);
        let pred = fwd.prediction as usize;
        counts[pred] += 1;
        correct += usize::from(pred == example.label as usize);
        bin_preds.push(pred >= 2);
        bin_truths.push(example.label >= 2);
    }
    assert_eq!(
        before,
        model.parameter_fingerprint(),
        "prediction_health mutated model parameters"
    );

    let audit = ReadoutAudit::new(&bin_preds, &bin_truths, Some(&probe));
    let audit_fatal_free = audit.defects.iter().all(|d| !d.is_fatal());

    PredictionHealth {
        accuracy: correct as f32 / examples.len() as f32,
        classes: counts.iter().filter(|&&c| c > 0).count(),
        majority: counts.iter().copied().max().unwrap_or(0) as f32 / examples.len() as f32,
        distinct_states: probe.n_distinct_states(),
        audit_fatal_free,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_report(
    expected_hash: &str,
    frozen: FrozenGridSelection,
    results: &[VariantSeedResult],
    var_a: &[VariantSeedResult],
    var_b: &[VariantSeedResult],
    outcome: OutcomeCode,
    health: &GateHealthSummary,
    difficulty_rows: &[DifficultyAuditRow],
) -> String {
    let summarize =
        |slice: &[VariantSeedResult]| -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
            let raw = mean_of(
                &slice
                    .iter()
                    .map(|r| r.raw_rate.accuracy)
                    .collect::<Vec<_>>(),
            );
            let local_vec: Vec<f32> = slice.iter().map(|r| r.local_test.accuracy).collect();
            let local_mean = mean_of(&local_vec);
            let local_min = local_vec.iter().copied().fold(f32::INFINITY, f32::min);
            let local_max = local_vec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sgd_mean = mean_of(
                &slice
                    .iter()
                    .map(|r| r.bptt_sgd_test.accuracy)
                    .collect::<Vec<_>>(),
            );
            let adam_mean = mean_of(
                &slice
                    .iter()
                    .map(|r| r.bptt_adam_test.accuracy)
                    .collect::<Vec<_>>(),
            );
            let mean_rate = mean_of(
                &slice
                    .iter()
                    .map(|r| r.local_activity.mean_rate)
                    .collect::<Vec<_>>(),
            );
            let active = mean_of(
                &slice
                    .iter()
                    .map(|r| r.local_activity.active_fraction)
                    .collect::<Vec<_>>(),
            );
            let sat = mean_of(
                &slice
                    .iter()
                    .map(|r| r.local_activity.saturated_fraction)
                    .collect::<Vec<_>>(),
            );
            let mod_rms = mean_of(
                &slice
                    .iter()
                    .map(|r| r.end_modulator_rms)
                    .collect::<Vec<_>>(),
            );
            (
                raw, local_mean, local_min, local_max, sgd_mean, adam_mean, mean_rate, active, sat,
                mod_rms,
            )
        };

    let a = summarize(var_a);
    let b = summarize(var_b);
    let shuf_b = mean_of(
        &var_b
            .iter()
            .filter_map(|r| r.time_shuffled.map(|s| s.accuracy))
            .collect::<Vec<_>>(),
    );
    let param_count = var_b.first().map_or(0, |r| r.param_count_local);

    let mut seed_rows = String::new();
    for r in results {
        let shuf_str = match r.time_shuffled {
            Some(s) => format!("{:.4}", s.accuracy),
            None => "—".to_string(),
        };
        seed_rows.push_str(&format!(
            "| {} | {} | {:.4} | {} | {:.4} | {:.4} | {}/4 | {:.4} | {:.4} | {:.4} | {:.4} | {:.3} | {:.3e} | {} |\n",
            r.seed,
            r.variant.label(),
            r.raw_rate.accuracy,
            shuf_str,
            r.local_train.accuracy,
            r.local_test.accuracy,
            r.local_test.classes,
            r.bptt_sgd_test.accuracy,
            r.bptt_adam_test.accuracy,
            r.local_activity.mean_rate,
            r.local_activity.active_fraction,
            r.local_activity.saturated_fraction,
            r.end_modulator_rms,
            yes_no(r.replay_ok),
        ));
    }

    let mut diff_section = String::new();
    if !difficulty_rows.is_empty() {
        diff_section.push_str(
            "\n## Generalization audit across `TEMPORAL_DIFFICULTIES`\n\n\
             | Jitter | Distractors | Raw-rate | ALIF Local mean | ALIF Local min–max | SGD BPTT | Adam BPTT | Local active frac |\n\
             |---:|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for row in difficulty_rows {
            diff_section.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {:.4}–{:.4} | {:.4} | {:.4} | {:.4} |\n",
                row.difficulty.jitter_radius,
                row.difficulty.distractor_events,
                row.raw_rate_mean,
                row.local_mean,
                row.local_min,
                row.local_max,
                row.bptt_sgd_mean,
                row.bptt_adam_mean,
                row.local_active_frac,
            ));
        }
    }

    format!(
        "# Recurrent ALIF e-prop with dual-timescale eligibility\n\n\
         **Protocol:** v{PROTOCOL_VERSION}  \n\
         **Hash:** `{expected_hash}`  \n\
         **Schedule:** paired Variant A/B contrast; {N_SEEDS} fresh seeds; {N_TRAIN}/{N_TEST}; {EPOCHS} epochs; hidden={HIDDEN}; trainable params={param_count} (exact parity across all arms)  \n\
         **Verdict:** **{}**\n\n\
         ## Disjoint validation grid selection\n\n\
         All arms tuned on the identical 24-point grid (`lr` in `{LR_GRID:?}`, `tau_a` in `{TAU_A_GRID:?}`, `beta_a` in `{BETA_A_GRID:?}`, `tau_f` in `{TAU_F_GRID:?}`) on disjoint seed `{VALIDATION_SEED}` ({N_VAL_TRAIN}/{N_VAL_EVAL}, {VAL_EPOCHS} epochs) and frozen before test evaluation.\n\n\
         - **Recurrent ALIF Local e-prop:** `{}` (val acc = {:.4})\n\
         - **SGD BPTT (optimizer-matched):** `{}` (val acc = {:.4})\n\
         - **Adam BPTT:** `{}` (val acc = {:.4})\n\n\
         ## Primary contrast summary (`jitter=0, distractors=4`)\n\n\
         | Variant | Raw-rate | Time-shuffled | ALIF Local mean | ALIF Local min–max | SGD BPTT | Adam BPTT | Local hidden mean | Local active frac | Local saturated frac | End mod RMS |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | A. rate-accessible | {:.4} | — | {:.4} | {:.4}–{:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3e} |\n\
         | B. rate-immune | {:.4} | {:.4} | {:.4} | {:.4}–{:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3e} |\n\n\
         Hidden activity is evaluated on held-out examples after training (`active frac` >= {ALIF_ACTIVE_RATE_MIN:.2}, `saturated frac` >= {ALIF_SATURATED_RATE_MIN:.2}).\n\n\
         ## Per-seed audit\n\n\
         | Seed | Variant | Raw rate | Time-shuf | Local train | Local test | Classes | SGD BPTT | Adam BPTT | Hidden mean | Active frac | Sat frac | End mod RMS | Replay |\n\
         |---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n\
         {seed_rows}\n\
         Mechanical health: **{}**. Control validity: **{}**. BPTT reference health: **{}**. Activity health: **{}**. Scientific Variant B gate: **{}**.\n\
         {diff_section}",
        outcome.headline(),
        frozen.local.format_short(),
        frozen.local_val_acc,
        frozen.bptt_sgd.format_short(),
        frozen.bptt_sgd_val_acc,
        frozen.bptt_adam.format_short(),
        frozen.bptt_adam_val_acc,
        a.0,
        a.1,
        a.2,
        a.3,
        a.4,
        a.5,
        a.6,
        a.7,
        a.8,
        a.9,
        b.0,
        shuf_b,
        b.1,
        b.2,
        b.3,
        b.4,
        b.5,
        b.6,
        b.7,
        b.8,
        b.9,
        yes_no(health.mechanical_ok),
        yes_no(health.controls_ok),
        yes_no(health.bptt_ok),
        yes_no(health.activity_ok),
        yes_no(health.scientific_ok),
    )
}

fn derive_seed(seed_index: usize) -> u64 {
    MASTER_SEED ^ (seed_index as u64).wrapping_mul(0x1000_0149)
}

fn paired_intervention_is_exact(
    immune: &TemporalOrderSplit,
    accessible: &TemporalOrderSplit,
) -> bool {
    if immune.seed != accessible.seed
        || immune.difficulty != accessible.difficulty
        || immune.train.len() != accessible.train.len()
        || immune.test.len() != accessible.test.len()
    {
        return false;
    }
    immune
        .train
        .iter()
        .chain(&immune.test)
        .zip(accessible.train.iter().chain(&accessible.test))
        .all(|(base, marked)| {
            if base.label != marked.label {
                return false;
            }
            let mut recovered = marked.clone();
            for event in 0..RATE_ACCESSIBLE_MARKER_EVENTS {
                let time = event * TEMPORAL_ORDER_T / RATE_ACCESSIBLE_MARKER_EVENTS;
                recovered.frames[time * TEMPORAL_ORDER_N_IN + base.label as usize] -= 1.0;
            }
            let base_total = base.frames.iter().sum::<f32>();
            let marked_total = marked.frames.iter().sum::<f32>();
            recovered == *base && marked_total - base_total == RATE_ACCESSIBLE_MARKER_EVENTS as f32
        })
}

fn easiest_difficulty() -> TemporalDifficulty {
    let difficulty = TEMPORAL_DIFFICULTIES[0];
    assert_eq!(difficulty, TemporalDifficulty::new(0, 4));
    difficulty
}

fn config_hash() -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in [
        PROTOCOL_VERSION,
        MASTER_SEED,
        VALIDATION_SEED,
        N_SEEDS as u64,
        N_VAL_TRAIN as u64,
        N_VAL_EVAL as u64,
        VAL_EPOCHS as u64,
        N_TRAIN as u64,
        N_TEST as u64,
        EPOCHS as u64,
        HIDDEN as u64,
        RATE_ACCESSIBLE_MARKER_EVENTS as u64,
        RAW_RATE_HIGH.to_bits() as u64,
        CONTROL_CHANCE_MAX.to_bits() as u64,
        BPTT_FLOOR.to_bits() as u64,
        VARIANT_B_MEAN_FLOOR.to_bits() as u64,
        VARIANT_B_SEED_FLOOR.to_bits() as u64,
        ACTIVE_FRAC_MIN.to_bits() as u64,
        ACTIVE_FRAC_MAX.to_bits() as u64,
        0xA11F_E909_5631_3439,
    ] {
        hash ^= value;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    format!("recurrent-alif-eprop-v149-{hash:016x}")
}

const fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_classification_table_is_frozen() {
        assert_eq!(classify_verdict(true, true, true, true), OutcomeCode::Pass);
        assert_eq!(classify_verdict(true, true, true, false), OutcomeCode::Fail);
        assert_eq!(
            classify_verdict(false, true, true, true),
            OutcomeCode::InvalidHarness
        );
        assert_eq!(
            classify_verdict(true, false, true, true),
            OutcomeCode::InvalidHarness
        );
        assert_eq!(
            classify_verdict(true, true, false, true),
            OutcomeCode::InvalidHarness
        );
    }

    #[test]
    fn paired_intervention_contract_is_exact() {
        let diff = easiest_difficulty();
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            diff,
            derive_seed(0),
            RateAccessibility::Immune,
        )
        .unwrap();
        let mut accessible = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            diff,
            derive_seed(0),
            RateAccessibility::Accessible,
        )
        .unwrap();
        assert!(paired_intervention_is_exact(&immune, &accessible));
        accessible.train[0].frames[0] += 1.0;
        assert!(!paired_intervention_is_exact(&immune, &accessible));
    }

    #[test]
    fn protocol_v149_hash_is_fresh_and_stable() {
        let h = config_hash();
        assert!(h.starts_with("recurrent-alif-eprop-v149-"));
        assert_eq!(h, config_hash());
        assert_ne!(h, "shortcut-access-v148-953d6f24133cafb6");
    }
}
