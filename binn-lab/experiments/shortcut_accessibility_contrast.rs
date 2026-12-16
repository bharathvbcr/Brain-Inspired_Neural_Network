//! Protocol-v149 paired shortcut-accessibility contrast with Glorot feedback
//! and matched adaptive / SGD optimizer pairs.
//!
//! This is one experiment, not two separately selectable runs. Both variants
//! use the same four-class examples, model, initialization, Glorot-scale
//! immutable feedback, BPTT references, seed, and schedule. The sole
//! intervention is whether class identity is available in the per-channel count
//! vector. Each variant evaluates two matched pairs:
//!
//! 1. Adaptive pair: per-synapse [`LocalAdaptive`] (`train_feedback_adaptive_with_optimizer`)
//!    against [`Adam`] (`train_bptt_with_optimizer`) under identical optimizer
//!    hyperparameters (`ADAM_LR`, `ADAM_BETA1`, `ADAM_BETA2`, `ADAM_EPS`,
//!    `GRADIENT_CLIP_NORM`) with optimizer state persisted across checkpoint
//!    intervals.
//! 2. SGD pair: `train_feedback` against `train_bptt_sgd` at identical `LOCAL_LR`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::{
    RateAccessibility, TemporalDifficulty, TemporalOrderSplit, RATE_ACCESSIBLE_MARKER_EVENTS,
    TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_lab::guards::{Degeneracy, StimulusProbe, MIN_EVAL_SAMPLES};
use binn_lab::{
    mean as mean_of, temporal_order_to_dense_examples, temporal_order_to_shd_examples, write_report,
};
use binn_learn::{
    random_feedback_glorot, train_bptt_sgd, train_bptt_with_optimizer, train_feedback,
    train_feedback_adaptive_with_optimizer, Adam, DenseTemporalExample, InputRateClassifier,
    InputRateConfig, LocalAdaptive, SharedTemporalNet, StepDiagnostics, ADAM_BETA1, ADAM_BETA2,
    ADAM_EPS, ADAM_LR, GRADIENT_CLIP_NORM,
};

const PROTOCOL_VERSION: u64 = 149;
const MASTER_SEED: u64 = 0x7E4A_5149_0000_0001;
const N_SEEDS: usize = 3;
const N_TRAIN: usize = 200;
const N_TEST: usize = 100;
const EPOCHS: usize = 20;
const CHECKPOINT_INTERVALS: usize = 4;
const HIDDEN: usize = 64;
const LOCAL_LR: f32 = 0.005;
const RAW_RATE_HIGH: f32 = 0.90;
const RAW_RATE_CHANCE_MAX: f32 = 0.30;
const BPTT_FLOOR: f32 = 0.90;
const LOCAL_HIGH: f32 = 0.80;
const LOCAL_CHANCE_MAX: f32 = 0.30;
const STEP_RATIO_MAX: f32 = 10.0;
const ACTIVE_RATE_MIN: f32 = 0.01;
const SATURATED_RATE_MIN: f32 = 0.99;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    RateAccessible,
    RateImmune,
}

impl Variant {
    const ALL: [Self; 2] = [Self::RateAccessible, Self::RateImmune];

    const fn accessibility(self) -> RateAccessibility {
        match self {
            Self::RateAccessible => RateAccessibility::Accessible,
            Self::RateImmune => RateAccessibility::Immune,
        }
    }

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
    fatal_degeneracy: bool,
    no_test_update: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActivitySummary {
    mean_rate: f32,
    active_fraction: f32,
    saturated_fraction: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct StepScaleSummary {
    hidden_step_rms: f32,
    readout_step_rms: f32,
    layer_gradient_rms: f32,
    readout_gradient_rms: f32,
}

impl StepScaleSummary {
    fn is_live(self) -> bool {
        [
            self.hidden_step_rms,
            self.readout_step_rms,
            self.layer_gradient_rms,
            self.readout_gradient_rms,
        ]
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
    }

    fn hidden_to_readout_ratio(self) -> f32 {
        if self.readout_step_rms > 0.0 && self.readout_step_rms.is_finite() {
            self.hidden_step_rms / self.readout_step_rms
        } else {
            f32::NAN
        }
    }

    fn step_ratio_within_order_of_magnitude(self) -> bool {
        let ratio = self.hidden_to_readout_ratio();
        ratio.is_finite() && ((1.0 / STEP_RATIO_MAX)..=STEP_RATIO_MAX).contains(&ratio)
    }
}

#[derive(Clone, Copy, Debug)]
struct ArmResult {
    train: PredictionHealth,
    test: PredictionHealth,
    activity: ActivitySummary,
    steps: StepScaleSummary,
    replay: bool,
}

#[derive(Clone, Copy, Debug)]
struct VariantResult {
    seed: u64,
    variant: Variant,
    raw_rate: PredictionHealth,
    local_adaptive: ArmResult,
    bptt_adaptive: ArmResult,
    local_sgd: ArmResult,
    bptt_sgd: ArmResult,
    end_modulator_rms: f32,
    end_sgd_modulator_rms: f32,
    replay: bool,
    no_test_update: bool,
    pair_contract: bool,
}

fn main() -> ExitCode {
    if let Err(error) = binn_lab::authorize_campaign(binn_lab::CampaignKind::LocalLearning) {
        eprintln!("shortcut-accessibility-contrast: {error}");
        return ExitCode::from(3);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("shortcut-accessibility-contrast: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let expected_hash = config_hash();
    let mut out = PathBuf::from("results/shortcut_accessibility_contrast_v149.md");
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
                    "Usage: shortcut-accessibility-contrast \
                     [--config-hash {expected_hash}] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        index += 1;
    }

    let difficulty = easiest_difficulty();
    let mut results = Vec::with_capacity(N_SEEDS * Variant::ALL.len());
    for seed_index in 0..N_SEEDS {
        let seed = MASTER_SEED ^ (seed_index as u64).wrapping_mul(0x1000_00EF);
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            N_TRAIN,
            N_TEST,
            difficulty,
            seed,
            RateAccessibility::Immune,
        )?;
        let accessible = TemporalOrderSplit::generate_with_rate_accessibility(
            N_TRAIN,
            N_TEST,
            difficulty,
            seed,
            RateAccessibility::Accessible,
        )?;
        let pair_contract = paired_intervention_is_exact(&immune, &accessible);
        if !pair_contract {
            return Err(format!(
                "paired task intervention contract failed at seed {seed}"
            ));
        }

        for variant in Variant::ALL {
            let split = match variant {
                Variant::RateAccessible => &accessible,
                Variant::RateImmune => &immune,
            };
            results.push(run_variant(
                seed,
                variant,
                split,
                pair_contract,
                EPOCHS,
                CHECKPOINT_INTERVALS,
            )?);
        }
    }

    let report = render_report(&results, &expected_hash);
    write_report(&out, &report)?;
    println!("{report}");
    Ok(())
}

fn render_report(results: &[VariantResult], expected_hash: &str) -> String {
    let accessible = aggregate(results, Variant::RateAccessible);
    let immune = aggregate(results, Variant::RateImmune);
    let mechanical_health = results.iter().all(|result| {
        result.replay
            && result.no_test_update
            && result.pair_contract
            && activity_is_finite(result.local_adaptive.activity)
            && activity_is_finite(result.bptt_adaptive.activity)
            && activity_is_finite(result.local_sgd.activity)
            && activity_is_finite(result.bptt_sgd.activity)
            && result.local_adaptive.steps.is_live()
            && result.bptt_adaptive.steps.is_live()
            && result.local_sgd.steps.is_live()
            && result.bptt_sgd.steps.is_live()
            && result
                .local_adaptive
                .steps
                .step_ratio_within_order_of_magnitude()
            && result.end_modulator_rms.is_finite()
            && result.end_modulator_rms > 0.0
            && result.end_sgd_modulator_rms.is_finite()
            && result.end_sgd_modulator_rms > 0.0
            && !result.bptt_adaptive.test.fatal_degeneracy
    });
    let reference_health = accessible.raw_rate.accuracy >= RAW_RATE_HIGH
        && immune.raw_rate.accuracy <= RAW_RATE_CHANCE_MAX
        && accessible.bptt_adaptive.test.accuracy >= BPTT_FLOOR
        && immune.bptt_adaptive.test.accuracy >= BPTT_FLOOR
        && accessible.raw_rate.classes == TEMPORAL_ORDER_N_CLASSES
        && accessible.bptt_adaptive.test.classes == TEMPORAL_ORDER_N_CLASSES
        && immune.bptt_adaptive.test.classes == TEMPORAL_ORDER_N_CLASSES
        && !accessible.raw_rate.fatal_degeneracy;
    let outcome = classify_outcome(
        accessible.local_adaptive.test.accuracy,
        immune.local_adaptive.test.accuracy,
    );
    let verdict = if !mechanical_health || !reference_health {
        "INVALID_HARNESS — task/reference/mechanical/step-ratio control failed"
    } else {
        outcome
    };

    let mut seed_rows = String::new();
    for result in results {
        let la = result.local_adaptive;
        let ba = result.bptt_adaptive;
        let ls = result.local_sgd;
        let bs = result.bptt_sgd;
        seed_rows.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {:.4} | {}/4 | {:.3} | {:.4} | {:.4} | {:.4} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.4}/{:.4}/{:.3} | {:.3e} | {} | {} |\n",
            result.seed,
            result.variant.label(),
            result.raw_rate.accuracy,
            la.train.accuracy,
            la.test.accuracy,
            la.test.classes,
            la.test.majority,
            ba.test.accuracy,
            ls.test.accuracy,
            bs.test.accuracy,
            la.steps.hidden_step_rms,
            la.steps.readout_step_rms,
            la.steps.layer_gradient_rms,
            la.steps.readout_gradient_rms,
            la.activity.mean_rate,
            la.activity.active_fraction,
            la.activity.saturated_fraction,
            result.end_modulator_rms,
            yes_no(result.no_test_update),
            yes_no(result.replay),
        ));
    }

    format!(
        "# Shortcut-accessibility contrast (matched adaptive + SGD)\n\n\
         **Protocol:** v{PROTOCOL_VERSION}  \n\
         **Hash:** `{expected_hash}`  \n\
         **Schedule:** one paired experiment; {N_SEEDS} fresh seeds; \
         {N_TRAIN}/{N_TEST}; {EPOCHS} epochs ({CHECKPOINT_INTERVALS} persisted checkpoint intervals); \
         hidden={HIDDEN}; Glorot feedback; adaptive lr={ADAM_LR:.4}; SGD lr={LOCAL_LR:.3}  \n\
         **Verdict:** **{verdict}**\n\n\
         ## Frozen intervention\n\n\
         Both variants use the same four-class multiclass model, initialization, \
         Glorot-scale immutable feedback (`random_feedback_glorot`), labels, nuisance realization, \
         seed, and schedule. Variant A adds {RATE_ACCESSIBLE_MARKER_EVENTS} fixed-total \
         events on the class-indexed channel; variant B is the exact byte-identical-count \
         task at `(jitter=0, distractors=4)`. Each variant evaluates two matched pairs: \
         `LocalAdaptive` vs `train_bptt` (`Adam`) with persisted optimizer state across \
         checkpoint intervals, and `train_feedback` vs `train_bptt_sgd` at identical SGD `lr`. \
         No variant can be run separately.\n\n\
         ## Matched summary\n\n\
         | Variant | Raw-rate test | Local-Adapt train | Local-Adapt test | BPTT-Adam test | Local-SGD test | BPTT-SGD test | Local-Adapt hidden_step_rms | Local-Adapt readout_step_rms | Step ratio | Local-Adapt layer_gradient_rms | Local-Adapt readout_gradient_rms | local_activity (mean/act/sat) | BPTT-Adam activity (mean/act/sat) | Local-SGD activity (mean/act/sat) | BPTT-SGD activity (mean/act/sat) | end_modulator_rms |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|\n\
         | A. rate-accessible | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3e} | {:.3e} | {:.3} | {:.3e} | {:.3e} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.3e} |\n\
         | B. rate-immune | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3e} | {:.3e} | {:.3} | {:.3e} | {:.3e} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.4}/{:.4}/{:.3} | {:.3e} |\n\n\
         Hidden activity is evaluated on held-out examples after training. `active_fraction` is \
         the fraction of final hidden rates >= {ACTIVE_RATE_MIN:.2}; `saturated_fraction` is the \
         fraction >= {SATURATED_RATE_MIN:.2}. `end_modulator_rms` is evaluated after training \
         over the frozen training set without applying updates.\n\n\
         ## Per-seed audit\n\n\
         | Seed | Variant | Raw rate | Local-Adapt train | Local-Adapt test | Classes | Majority | BPTT-Adam test | Local-SGD test | BPTT-SGD test | hidden_step_rms | readout_step_rms | layer_gradient_rms | readout_gradient_rms | local_activity (mean/act/sat) | end_modulator_rms | no_test_update | replay |\n\
         |---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|\n\
         {seed_rows}\n\
         Mechanical health (including hidden/readout step RMS ratio within [{:.1}, {:.1}]): **{}**. \
         Reference health: **{}**. Every evaluation preserved parameter fingerprints (`no_test_update`): **{}**. \
         Bit-identical `replay` across all matched arms: **{}**. \
         The paired task intervention was exact for every seed: **{}**.\n\n\
         ## Preregistered kill criterion\n\n\
         - Mechanical, step-ratio, reference, or rate-accessible positive control failure (`A <= {LOCAL_CHANCE_MAX:.2}` and `B <= {LOCAL_CHANCE_MAX:.2}`): invalid harness.\n\
         - `A >= {LOCAL_HIGH:.2}` and `B >= {LOCAL_HIGH:.2}`: local adaptive with Glorot feedback learns both variants.\n\
         - `A >= {LOCAL_HIGH:.2}` and `B <= {LOCAL_CHANCE_MAX:.2}`: true credit-assignment gap remains on rate-immune variant despite matched adaptive scale.\n\
         - Any intermediate pattern: stop without a claim or follow-up sweep.\n",
        accessible.raw_rate.accuracy,
        accessible.local_adaptive.train.accuracy,
        accessible.local_adaptive.test.accuracy,
        accessible.bptt_adaptive.test.accuracy,
        accessible.local_sgd.test.accuracy,
        accessible.bptt_sgd.test.accuracy,
        accessible.local_adaptive.steps.hidden_step_rms,
        accessible.local_adaptive.steps.readout_step_rms,
        accessible.local_adaptive.steps.hidden_to_readout_ratio(),
        accessible.local_adaptive.steps.layer_gradient_rms,
        accessible.local_adaptive.steps.readout_gradient_rms,
        accessible.local_adaptive.activity.mean_rate,
        accessible.local_adaptive.activity.active_fraction,
        accessible.local_adaptive.activity.saturated_fraction,
        accessible.bptt_adaptive.activity.mean_rate,
        accessible.bptt_adaptive.activity.active_fraction,
        accessible.bptt_adaptive.activity.saturated_fraction,
        accessible.local_sgd.activity.mean_rate,
        accessible.local_sgd.activity.active_fraction,
        accessible.local_sgd.activity.saturated_fraction,
        accessible.bptt_sgd.activity.mean_rate,
        accessible.bptt_sgd.activity.active_fraction,
        accessible.bptt_sgd.activity.saturated_fraction,
        accessible.end_modulator_rms,
        immune.raw_rate.accuracy,
        immune.local_adaptive.train.accuracy,
        immune.local_adaptive.test.accuracy,
        immune.bptt_adaptive.test.accuracy,
        immune.local_sgd.test.accuracy,
        immune.bptt_sgd.test.accuracy,
        immune.local_adaptive.steps.hidden_step_rms,
        immune.local_adaptive.steps.readout_step_rms,
        immune.local_adaptive.steps.hidden_to_readout_ratio(),
        immune.local_adaptive.steps.layer_gradient_rms,
        immune.local_adaptive.steps.readout_gradient_rms,
        immune.local_adaptive.activity.mean_rate,
        immune.local_adaptive.activity.active_fraction,
        immune.local_adaptive.activity.saturated_fraction,
        immune.bptt_adaptive.activity.mean_rate,
        immune.bptt_adaptive.activity.active_fraction,
        immune.bptt_adaptive.activity.saturated_fraction,
        immune.local_sgd.activity.mean_rate,
        immune.local_sgd.activity.active_fraction,
        immune.local_sgd.activity.saturated_fraction,
        immune.bptt_sgd.activity.mean_rate,
        immune.bptt_sgd.activity.active_fraction,
        immune.bptt_sgd.activity.saturated_fraction,
        immune.end_modulator_rms,
        1.0 / STEP_RATIO_MAX,
        STEP_RATIO_MAX,
        yes_no(mechanical_health),
        yes_no(reference_health),
        yes_no(results.iter().all(|result| result.no_test_update)),
        yes_no(results.iter().all(|result| result.replay)),
        yes_no(results.iter().all(|result| result.pair_contract)),
    )
}

fn run_variant(
    seed: u64,
    variant: Variant,
    split: &TemporalOrderSplit,
    pair_contract: bool,
    epochs: usize,
    checkpoint_intervals: usize,
) -> Result<VariantResult, String> {
    assert_eq!(
        variant.accessibility(),
        match variant {
            Variant::RateAccessible => RateAccessibility::Accessible,
            Variant::RateImmune => RateAccessibility::Immune,
        }
    );
    assert!(
        checkpoint_intervals > 0 && epochs.is_multiple_of(checkpoint_intervals),
        "epochs ({epochs}) must be divisible by checkpoint_intervals ({checkpoint_intervals})"
    );
    let epochs_per_interval = epochs / checkpoint_intervals;

    let train = temporal_order_to_dense_examples(&split.train);
    let test = temporal_order_to_dense_examples(&split.test);
    let raw_train = temporal_order_to_shd_examples(&split.train);
    let raw_test = temporal_order_to_shd_examples(&split.test);

    let mut raw = InputRateClassifier::new(
        InputRateConfig {
            n_in: TEMPORAL_ORDER_N_IN,
            n_classes: TEMPORAL_ORDER_N_CLASSES,
            lr: LOCAL_LR,
            epochs,
        },
        seed,
    );
    let raw_rate_report = raw.train_and_evaluate(&raw_train, &raw_test);
    let raw_rate_defects = multiclass_defects(
        raw_test.len(),
        raw_rate_report.n_distinct_predicted,
        raw_test.len(),
        TEMPORAL_ORDER_N_CLASSES,
    );
    let raw_rate = PredictionHealth {
        accuracy: raw_rate_report.accuracy,
        classes: raw_rate_report.n_distinct_predicted,
        majority: raw_rate_report.majority_pred_frac,
        distinct_states: raw_test.len(),
        fatal_degeneracy: raw_rate_defects.iter().any(|d| d.is_fatal()),
        no_test_update: raw_rate_report.no_test_update,
    };

    let initial = new_model(seed);
    let feedback = random_feedback_glorot(&initial, seed);

    // 1a. LocalAdaptive arm (persisting optimizer across checkpoint intervals).
    let mut local_adaptive_model = initial.clone();
    let local_adaptive_diag = run_local_adaptive_checkpointed(
        &mut local_adaptive_model,
        &feedback,
        &train,
        checkpoint_intervals,
        epochs_per_interval,
    );
    if local_adaptive_diag.is_empty() {
        return Err("local adaptive training emitted no diagnostics".into());
    }
    let mut local_adaptive_replay_model = initial.clone();
    let local_adaptive_replay_diag = run_local_adaptive_checkpointed(
        &mut local_adaptive_replay_model,
        &feedback,
        &train,
        checkpoint_intervals,
        epochs_per_interval,
    );
    let local_adaptive_replay_ok = local_adaptive_model.parameter_fingerprint()
        == local_adaptive_replay_model.parameter_fingerprint()
        && local_adaptive_diag == local_adaptive_replay_diag;
    let local_adaptive = evaluate_arm(
        &local_adaptive_model,
        &train,
        &test,
        &local_adaptive_diag,
        local_adaptive_replay_ok,
    )?;
    let end_modulator_rms = local_adaptive_model
        .feedback_modulator_rms(&train, &feedback)
        .into_iter()
        .next()
        .ok_or_else(|| "local adaptive arm emitted no modulator layer".to_string())?;

    // 1b. Matched BPTT Adam arm (persisting Adam across checkpoint intervals).
    let mut bptt_adaptive_model = initial.clone();
    let bptt_adaptive_diag = run_bptt_adam_checkpointed(
        &mut bptt_adaptive_model,
        &train,
        checkpoint_intervals,
        epochs_per_interval,
    );
    if bptt_adaptive_diag.is_empty() {
        return Err("BPTT adaptive training emitted no diagnostics".into());
    }
    let mut bptt_adaptive_replay_model = initial.clone();
    let bptt_adaptive_replay_diag = run_bptt_adam_checkpointed(
        &mut bptt_adaptive_replay_model,
        &train,
        checkpoint_intervals,
        epochs_per_interval,
    );
    let bptt_adaptive_replay_ok = bptt_adaptive_model.parameter_fingerprint()
        == bptt_adaptive_replay_model.parameter_fingerprint()
        && bptt_adaptive_diag == bptt_adaptive_replay_diag;
    let bptt_adaptive = evaluate_arm(
        &bptt_adaptive_model,
        &train,
        &test,
        &bptt_adaptive_diag,
        bptt_adaptive_replay_ok,
    )?;

    // 2a. Matched Local SGD arm.
    let mut local_sgd_model = initial.clone();
    let local_sgd_diag = train_feedback(&mut local_sgd_model, &feedback, &train, epochs, LOCAL_LR);
    if local_sgd_diag.is_empty() {
        return Err("local SGD training emitted no diagnostics".into());
    }
    let mut local_sgd_replay_model = initial.clone();
    let local_sgd_replay_diag = train_feedback(
        &mut local_sgd_replay_model,
        &feedback,
        &train,
        epochs,
        LOCAL_LR,
    );
    let local_sgd_replay_ok = local_sgd_model.parameter_fingerprint()
        == local_sgd_replay_model.parameter_fingerprint()
        && local_sgd_diag == local_sgd_replay_diag;
    let local_sgd = evaluate_arm(
        &local_sgd_model,
        &train,
        &test,
        &local_sgd_diag,
        local_sgd_replay_ok,
    )?;
    let end_sgd_modulator_rms = local_sgd_model
        .feedback_modulator_rms(&train, &feedback)
        .into_iter()
        .next()
        .ok_or_else(|| "local SGD arm emitted no modulator layer".to_string())?;

    // 2b. Matched BPTT SGD arm.
    let mut bptt_sgd_model = initial.clone();
    let bptt_sgd_diag = train_bptt_sgd(&mut bptt_sgd_model, &train, epochs, LOCAL_LR);
    if bptt_sgd_diag.is_empty() {
        return Err("BPTT SGD training emitted no diagnostics".into());
    }
    let mut bptt_sgd_replay_model = initial;
    let bptt_sgd_replay_diag = train_bptt_sgd(&mut bptt_sgd_replay_model, &train, epochs, LOCAL_LR);
    let bptt_sgd_replay_ok = bptt_sgd_model.parameter_fingerprint()
        == bptt_sgd_replay_model.parameter_fingerprint()
        && bptt_sgd_diag == bptt_sgd_replay_diag;
    let bptt_sgd = evaluate_arm(
        &bptt_sgd_model,
        &train,
        &test,
        &bptt_sgd_diag,
        bptt_sgd_replay_ok,
    )?;

    let replay =
        local_adaptive.replay && bptt_adaptive.replay && local_sgd.replay && bptt_sgd.replay;
    let no_test_update = raw_rate.no_test_update
        && local_adaptive.train.no_test_update
        && local_adaptive.test.no_test_update
        && bptt_adaptive.train.no_test_update
        && bptt_adaptive.test.no_test_update
        && local_sgd.train.no_test_update
        && local_sgd.test.no_test_update
        && bptt_sgd.train.no_test_update
        && bptt_sgd.test.no_test_update;

    Ok(VariantResult {
        seed,
        variant,
        raw_rate,
        local_adaptive,
        bptt_adaptive,
        local_sgd,
        bptt_sgd,
        end_modulator_rms,
        end_sgd_modulator_rms,
        replay,
        no_test_update,
        pair_contract,
    })
}

fn run_local_adaptive_checkpointed(
    model: &mut SharedTemporalNet,
    feedback: &[Vec<f32>],
    train: &[DenseTemporalExample],
    intervals: usize,
    epochs_per_interval: usize,
) -> Vec<StepDiagnostics> {
    let mut optimizer = LocalAdaptive::new(model);
    let mut diagnostics = Vec::with_capacity(intervals * epochs_per_interval * train.len());
    for _ in 0..intervals {
        diagnostics.extend(train_feedback_adaptive_with_optimizer(
            model,
            feedback,
            &mut optimizer,
            train,
            epochs_per_interval,
        ));
    }
    diagnostics
}

fn run_bptt_adam_checkpointed(
    model: &mut SharedTemporalNet,
    train: &[DenseTemporalExample],
    intervals: usize,
    epochs_per_interval: usize,
) -> Vec<StepDiagnostics> {
    let mut optimizer = Adam::new(model);
    let mut diagnostics = Vec::with_capacity(intervals * epochs_per_interval * train.len());
    for _ in 0..intervals {
        diagnostics.extend(train_bptt_with_optimizer(
            model,
            &mut optimizer,
            train,
            epochs_per_interval,
        ));
    }
    diagnostics
}

fn evaluate_arm(
    model: &SharedTemporalNet,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    diagnostics: &[StepDiagnostics],
    replay: bool,
) -> Result<ArmResult, String> {
    let steps = summarize_steps(diagnostics)?;
    let train_health = prediction_health(model, train);
    let test_health = prediction_health(model, test);
    let activity = activity_summary(model, test);
    Ok(ArmResult {
        train: train_health,
        test: test_health,
        activity,
        steps,
        replay,
    })
}

fn summarize_steps(diagnostics: &[StepDiagnostics]) -> Result<StepScaleSummary, String> {
    if diagnostics.is_empty() {
        return Err("empty step diagnostics".into());
    }
    let mut hidden_step = 0.0f64;
    let mut readout_step = 0.0f64;
    let mut layer_grad = 0.0f64;
    let mut readout_grad = 0.0f64;
    for d in diagnostics {
        let hs = *d
            .layer_step_rms
            .first()
            .ok_or_else(|| "missing hidden layer step RMS".to_string())?;
        let lg = *d
            .layer_gradient_rms
            .first()
            .ok_or_else(|| "missing hidden layer gradient RMS".to_string())?;
        if !hs.is_finite()
            || !d.readout_step_rms.is_finite()
            || !lg.is_finite()
            || !d.readout_gradient_rms.is_finite()
        {
            return Ok(StepScaleSummary {
                hidden_step_rms: if hs.is_finite() { hs } else { f32::NAN },
                readout_step_rms: if d.readout_step_rms.is_finite() {
                    d.readout_step_rms
                } else {
                    f32::NAN
                },
                layer_gradient_rms: if lg.is_finite() { lg } else { f32::NAN },
                readout_gradient_rms: if d.readout_gradient_rms.is_finite() {
                    d.readout_gradient_rms
                } else {
                    f32::NAN
                },
            });
        }
        hidden_step += f64::from(hs);
        readout_step += f64::from(d.readout_step_rms);
        layer_grad += f64::from(lg);
        readout_grad += f64::from(d.readout_gradient_rms);
    }
    let n = diagnostics.len() as f64;
    Ok(StepScaleSummary {
        hidden_step_rms: (hidden_step / n) as f32,
        readout_step_rms: (readout_step / n) as f32,
        layer_gradient_rms: (layer_grad / n) as f32,
        readout_gradient_rms: (readout_grad / n) as f32,
    })
}

fn aggregate(results: &[VariantResult], variant: Variant) -> VariantResult {
    let selected: Vec<_> = results
        .iter()
        .copied()
        .filter(|result| result.variant == variant)
        .collect();
    assert!(!selected.is_empty());
    VariantResult {
        seed: 0,
        variant,
        raw_rate: aggregate_health(selected.iter().map(|result| result.raw_rate)),
        local_adaptive: aggregate_arm(selected.iter().map(|result| result.local_adaptive)),
        bptt_adaptive: aggregate_arm(selected.iter().map(|result| result.bptt_adaptive)),
        local_sgd: aggregate_arm(selected.iter().map(|result| result.local_sgd)),
        bptt_sgd: aggregate_arm(selected.iter().map(|result| result.bptt_sgd)),
        end_modulator_rms: mean(selected.iter().map(|result| result.end_modulator_rms)),
        end_sgd_modulator_rms: mean(selected.iter().map(|result| result.end_sgd_modulator_rms)),
        replay: selected.iter().all(|result| result.replay),
        no_test_update: selected.iter().all(|result| result.no_test_update),
        pair_contract: selected.iter().all(|result| result.pair_contract),
    }
}

fn aggregate_arm(values: impl Iterator<Item = ArmResult>) -> ArmResult {
    let values: Vec<_> = values.collect();
    ArmResult {
        train: aggregate_health(values.iter().map(|v| v.train)),
        test: aggregate_health(values.iter().map(|v| v.test)),
        activity: aggregate_activity(values.iter().map(|v| v.activity)),
        steps: StepScaleSummary {
            hidden_step_rms: mean(values.iter().map(|v| v.steps.hidden_step_rms)),
            readout_step_rms: mean(values.iter().map(|v| v.steps.readout_step_rms)),
            layer_gradient_rms: mean(values.iter().map(|v| v.steps.layer_gradient_rms)),
            readout_gradient_rms: mean(values.iter().map(|v| v.steps.readout_gradient_rms)),
        },
        replay: values.iter().all(|v| v.replay),
    }
}

fn aggregate_health(values: impl Iterator<Item = PredictionHealth>) -> PredictionHealth {
    let values: Vec<_> = values.collect();
    PredictionHealth {
        accuracy: mean(values.iter().map(|value| value.accuracy)),
        classes: values.iter().map(|value| value.classes).min().unwrap_or(0),
        majority: mean(values.iter().map(|value| value.majority)),
        distinct_states: values
            .iter()
            .map(|value| value.distinct_states)
            .min()
            .unwrap_or(0),
        fatal_degeneracy: values.iter().any(|value| value.fatal_degeneracy),
        no_test_update: values.iter().all(|value| value.no_test_update),
    }
}

fn aggregate_activity(values: impl Iterator<Item = ActivitySummary>) -> ActivitySummary {
    let values: Vec<_> = values.collect();
    ActivitySummary {
        mean_rate: mean(values.iter().map(|value| value.mean_rate)),
        active_fraction: mean(values.iter().map(|value| value.active_fraction)),
        saturated_fraction: mean(values.iter().map(|value| value.saturated_fraction)),
    }
}

fn classify_outcome(accessible_local: f32, immune_local: f32) -> &'static str {
    if accessible_local <= LOCAL_CHANCE_MAX && immune_local <= LOCAL_CHANCE_MAX {
        "INVALID_HARNESS — multiclass local adaptive path failed its rate-accessible positive control"
    } else if accessible_local >= LOCAL_HIGH && immune_local >= LOCAL_HIGH {
        "PASS — local adaptive with Glorot feedback learns both rate-accessible and rate-immune variants"
    } else if accessible_local >= LOCAL_HIGH && immune_local <= LOCAL_CHANCE_MAX {
        "FAIL — true credit-assignment gap remains on rate-immune variant despite matched adaptive scale"
    } else {
        "FAIL — intermediate matched contrast; stop without a claim or follow-up sweep"
    }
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

fn multiclass_defects(
    n_samples: usize,
    distinct_predictions: usize,
    distinct_states: usize,
    distinct_truths: usize,
) -> Vec<Degeneracy> {
    let mut defects = Vec::new();
    if n_samples < MIN_EVAL_SAMPLES {
        defects.push(Degeneracy::UnderpoweredEvalSet);
    }
    if n_samples > 0 && distinct_truths <= 1 {
        defects.push(Degeneracy::SingleClassEvalSet);
    }
    if n_samples > 0 && distinct_predictions <= 1 {
        defects.push(Degeneracy::ConstantPrediction);
    }
    if n_samples > 1 && distinct_states <= 1 {
        defects.push(Degeneracy::StimulusNotDelivered);
    }
    defects
}

fn prediction_health(
    model: &SharedTemporalNet,
    examples: &[DenseTemporalExample],
) -> PredictionHealth {
    let before = model.parameter_fingerprint();
    let mut counts = [0usize; TEMPORAL_ORDER_N_CLASSES];
    let mut truth_counts = [0usize; TEMPORAL_ORDER_N_CLASSES];
    let mut correct = 0usize;
    let mut probe = StimulusProbe::new();
    for example in examples {
        let forward = model.forward(example);
        probe.observe_f32(&forward.final_rates);
        let prediction = forward.prediction as usize;
        counts[prediction] += 1;
        truth_counts[example.label as usize] += 1;
        correct += usize::from(prediction == example.label as usize);
    }
    let no_test_update = before == model.parameter_fingerprint();
    assert!(
        no_test_update,
        "evaluation mutated shared-forward parameters"
    );
    let classes = counts.iter().filter(|&&count| count > 0).count();
    let distinct_truths = truth_counts.iter().filter(|&&count| count > 0).count();
    let distinct_states = probe.n_distinct_states();
    let defects = multiclass_defects(examples.len(), classes, distinct_states, distinct_truths);
    PredictionHealth {
        accuracy: correct as f32 / examples.len() as f32,
        classes,
        majority: counts.iter().copied().max().unwrap_or(0) as f32 / examples.len() as f32,
        distinct_states,
        fatal_degeneracy: defects.iter().any(|d| d.is_fatal()),
        no_test_update,
    }
}

fn activity_summary(
    model: &SharedTemporalNet,
    examples: &[DenseTemporalExample],
) -> ActivitySummary {
    let before = model.parameter_fingerprint();
    let rates: Vec<f32> = examples
        .iter()
        .flat_map(|example| model.forward(example).final_rates)
        .collect();
    assert_eq!(before, model.parameter_fingerprint());
    let n = rates.len() as f32;
    ActivitySummary {
        mean_rate: rates.iter().sum::<f32>() / n,
        active_fraction: rates
            .iter()
            .filter(|&&rate| rate >= ACTIVE_RATE_MIN)
            .count() as f32
            / n,
        saturated_fraction: rates
            .iter()
            .filter(|&&rate| rate >= SATURATED_RATE_MIN)
            .count() as f32
            / n,
    }
}

fn activity_is_finite(summary: ActivitySummary) -> bool {
    [
        summary.mean_rate,
        summary.active_fraction,
        summary.saturated_fraction,
    ]
    .iter()
    .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

fn new_model(seed: u64) -> SharedTemporalNet {
    SharedTemporalNet::new(
        TEMPORAL_ORDER_N_IN,
        TEMPORAL_ORDER_T,
        TEMPORAL_ORDER_N_CLASSES,
        &[HIDDEN],
        0.9,
        1.0,
        5.0,
        seed,
    )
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
        N_SEEDS as u64,
        N_TRAIN as u64,
        N_TEST as u64,
        EPOCHS as u64,
        CHECKPOINT_INTERVALS as u64,
        HIDDEN as u64,
        LOCAL_LR.to_bits() as u64,
        ADAM_LR.to_bits() as u64,
        ADAM_BETA1.to_bits() as u64,
        ADAM_BETA2.to_bits() as u64,
        ADAM_EPS.to_bits() as u64,
        GRADIENT_CLIP_NORM.to_bits() as u64,
        RATE_ACCESSIBLE_MARKER_EVENTS as u64,
        RAW_RATE_HIGH.to_bits() as u64,
        RAW_RATE_CHANCE_MAX.to_bits() as u64,
        BPTT_FLOOR.to_bits() as u64,
        LOCAL_HIGH.to_bits() as u64,
        LOCAL_CHANCE_MAX.to_bits() as u64,
        STEP_RATIO_MAX.to_bits() as u64,
        0x5348_4F52_5443_5554,
    ] {
        hash ^= value;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    format!("shortcut-access-v149-{hash:016x}")
}

/// Mean of an iterator, refusing an empty one.
///
/// The `assert!` is the difference from [`binn_lab::mean`], which returns `0.0`
/// for an empty slice: this binary's authors chose to fail rather than report a
/// mean of nothing. It is kept, and the arithmetic below it is not duplicated -
/// for every non-empty input `mean_of` is the same single-pass `sum / len`.
fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let values: Vec<_> = values.collect();
    assert!(!values.is_empty());
    mean_of(&values)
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
    fn binary_contains_both_variants_and_no_variant_selector() {
        assert_eq!(Variant::ALL.len(), 2);
        assert_ne!(
            Variant::RateAccessible.accessibility(),
            Variant::RateImmune.accessibility()
        );
    }

    #[test]
    fn paired_contract_accepts_only_the_frozen_marker_intervention() {
        let difficulty = easiest_difficulty();
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            difficulty,
            7,
            RateAccessibility::Immune,
        )
        .unwrap();
        let mut accessible = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            difficulty,
            7,
            RateAccessibility::Accessible,
        )
        .unwrap();
        assert!(paired_intervention_is_exact(&immune, &accessible));
        accessible.train[0].frames[0] += 1.0;
        assert!(!paired_intervention_is_exact(&immune, &accessible));
    }

    #[test]
    fn outcome_table_is_frozen() {
        assert!(classify_outcome(0.90, 0.85).starts_with("PASS"));
        assert!(classify_outcome(0.25, 0.25).starts_with("INVALID_HARNESS"));
        assert!(classify_outcome(0.90, 0.25).starts_with("FAIL"));
        assert!(classify_outcome(0.60, 0.25).starts_with("FAIL"));
    }

    #[test]
    fn protocol_hash_is_stable() {
        let hash = config_hash();
        assert!(hash.starts_with("shortcut-access-v149-"));
        assert_eq!(hash.len(), "shortcut-access-v149-".len() + 16);
        assert_eq!(hash, config_hash());
    }

    #[test]
    fn matched_arms_replay_is_bit_identical_and_report_contains_required_fields() {
        let difficulty = easiest_difficulty();
        let seed = MASTER_SEED;
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            16,
            16,
            difficulty,
            seed,
            RateAccessibility::Immune,
        )
        .unwrap();
        let accessible = TemporalOrderSplit::generate_with_rate_accessibility(
            16,
            16,
            difficulty,
            seed,
            RateAccessibility::Accessible,
        )
        .unwrap();
        assert!(paired_intervention_is_exact(&immune, &accessible));

        let acc_res = run_variant(seed, Variant::RateAccessible, &accessible, true, 2, 2).unwrap();
        let imm_res = run_variant(seed, Variant::RateImmune, &immune, true, 2, 2).unwrap();

        for res in [acc_res, imm_res] {
            assert!(res.replay, "replay failed for {:?}", res.variant);
            assert!(
                res.no_test_update,
                "test update detected for {:?}",
                res.variant
            );
            assert!(res.local_adaptive.steps.is_live());
            assert!(res.bptt_adaptive.steps.is_live());
            assert!(res.local_sgd.steps.is_live());
            assert!(res.bptt_sgd.steps.is_live());
            assert!(
                res.local_adaptive
                    .steps
                    .step_ratio_within_order_of_magnitude(),
                "step ratio out of [0.1, 10.0] for {:?}: {}",
                res.variant,
                res.local_adaptive.steps.hidden_to_readout_ratio()
            );
            assert!(activity_is_finite(res.local_adaptive.activity));
            assert!(activity_is_finite(res.bptt_adaptive.activity));
            assert!(activity_is_finite(res.local_sgd.activity));
            assert!(activity_is_finite(res.bptt_sgd.activity));
        }

        let hash = config_hash();
        let report = render_report(&[acc_res, imm_res], &hash);
        for required in [
            "hidden_step_rms",
            "readout_step_rms",
            "layer_gradient_rms",
            "readout_gradient_rms",
            "local_activity",
            "end_modulator_rms",
            "no_test_update",
            "replay",
            hash.as_str(),
        ] {
            assert!(
                report.contains(required),
                "report missing required field `{required}`"
            );
        }
    }
}
