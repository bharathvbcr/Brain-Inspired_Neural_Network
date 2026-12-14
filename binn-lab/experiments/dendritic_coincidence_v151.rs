//! Protocol-v151 paired multi-compartment dendritic coincidence experiment.
//!
//! Evaluates BINN's native `K = 4` multi-compartment dendritic `Cell` with
//! heterogeneous `tau_d`, local plateau-gated STDP eligibility, and local
//! contrastive trace alignment (`PostSynapticCredit` + `MarginScaledCredit`)
//! on paired Variant A (rate-accessible) and Variant B (rate-immune) across
//! 5 fresh seeds, alongside parameter-matched BPTT (Adam & SGD), raw-rate and
//! time-shuffled controls, and causal plateau/delay ablations.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::{
    time_shuffle, RateAccessibility, TemporalDifficulty, TemporalOrderSplit,
    RATE_ACCESSIBLE_MARKER_EVENTS, TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_N_CLASSES,
    TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_lab::{
    mean as mean_of, temporal_order_to_dense_examples, temporal_order_to_shd_examples, write_report,
};
use binn_learn::{
    train_bptt, train_bptt_sgd, DendriticCoincidenceConfig, DendriticCoincidenceNet,
    DendriticEvalSummary, DenseTemporalExample, InputRateClassifier, InputRateConfig,
    SharedTemporalNet, DENDRITIC_DEFAULT_HIDDEN, DENDRITIC_MATCHED_BPTT_WIDTH,
};

const PROTOCOL_VERSION: u64 = 151;
const MASTER_SEED: u64 = 0xDE1D_5151_0000_0001;
const N_SEEDS: usize = 5;
const N_TRAIN: usize = 200;
const N_VAL: usize = 80;
const N_TEST: usize = 100;
const EPOCHS: usize = 20;
const TUNE_EPOCHS: usize = 12;

// Preregistered tuning grid shared across arms on the disjoint validation split.
const GRID_LR: [f32; 2] = [0.025, 0.045];
const GRID_PLATEAU_THRESHOLD: [f32; 2] = [0.70, 0.80];
const GRID_TAU_D_SPREAD: [f32; 2] = [1.0, 1.25];
const GRID_SIGMA: [f32; 2] = [0.75, 1.25];

// Preregistered acceptance thresholds.
const VARIANT_B_MEAN_FLOOR: f32 = 0.75;
const VARIANT_B_MIN_SEED_FLOOR: f32 = 0.65;
const CONTROL_CHANCE_CEILING: f32 = 0.30;
const BPTT_FLOOR: f32 = 0.90;
const SOMATIC_ACTIVE_MIN: f32 = 0.05;
const SOMATIC_ACTIVE_MAX: f32 = 0.50;
const PLATEAU_ACTIVE_MAX: f32 = 0.50;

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
struct GridPoint {
    lr: f32,
    plateau_threshold: f32,
    tau_d_spread: f32,
    sigma: f32,
}

#[derive(Clone, Copy, Debug)]
struct PredictionHealth {
    accuracy: f32,
    classes: usize,
}

#[derive(Clone, Copy, Debug)]
struct VariantSeedResult {
    seed: u64,
    variant: Variant,
    selected_grid: GridPoint,
    selected_bptt_sgd_lr: f32,
    dendritic_params: usize,
    bptt_params: usize,
    raw_rate: PredictionHealth,
    time_shuffled: PredictionHealth,
    dendritic_train: DendriticEvalSummary,
    dendritic_test: DendriticEvalSummary,
    bptt_adam_test: PredictionHealth,
    bptt_sgd_test: PredictionHealth,
    ablation_no_plateau_acc: f32,
    ablation_shuffle_delay_acc: f32,
    replay_ok: bool,
    no_test_update: bool,
    pair_contract: bool,
}

fn main() -> ExitCode {
    if let Err(error) = binn_lab::authorize_campaign(binn_lab::CampaignKind::HarnessValidation) {
        eprintln!("dendritic-coincidence-v151: {error}");
        return ExitCode::from(3);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("dendritic-coincidence-v151: {error}");
            ExitCode::from(2)
        }
    }
}

/// GC7 guard: refuse to emit a report if either somatic sparsity or dendritic
/// plateau sparsity is missing or non-finite.
fn validate_sparsity_for_report(
    somatic_active_fraction: Option<f32>,
    plateau_fraction: Option<f32>,
) -> Result<(f32, f32), String> {
    let somatic = somatic_active_fraction
        .ok_or_else(|| "GC7 refusal: missing somatic_active_fraction".to_string())?;
    let plateau = plateau_fraction
        .ok_or_else(|| "GC7 refusal: missing dendritic plateau_fraction".to_string())?;
    if !somatic.is_finite() || !plateau.is_finite() {
        return Err(format!(
            "GC7 refusal: non-finite sparsity (somatic={somatic}, plateau={plateau})"
        ));
    }
    Ok((somatic, plateau))
}

fn run() -> Result<(), String> {
    let expected_hash = config_hash();
    let mut out = PathBuf::from("results/dendritic_coincidence_v151.md");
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
                    "Usage: dendritic-coincidence-v151 \
                     [--config-hash {expected_hash}] [--out PATH]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        index += 1;
    }

    let difficulty = TEMPORAL_DIFFICULTIES[0]; // (jitter=0, distractors=4)
    let mut results = Vec::with_capacity(N_SEEDS * Variant::ALL.len());

    for seed_index in 0..N_SEEDS {
        let seed = MASTER_SEED ^ (seed_index as u64).wrapping_mul(0x1000_00F1);
        let val_seed = seed ^ 0x00A1_7A11_0000_0001;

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
        let immune_val = TemporalOrderSplit::generate_with_rate_accessibility(
            N_VAL,
            4,
            difficulty,
            val_seed,
            RateAccessibility::Immune,
        )?;
        let accessible_val = TemporalOrderSplit::generate_with_rate_accessibility(
            N_VAL,
            4,
            difficulty,
            val_seed,
            RateAccessibility::Accessible,
        )?;

        let pair_contract = paired_intervention_is_exact(&immune, &accessible);
        if !pair_contract {
            return Err(format!(
                "paired task intervention contract failed at seed {seed}"
            ));
        }

        for variant in Variant::ALL {
            let (split, val_split) = match variant {
                Variant::RateAccessible => (&accessible, &accessible_val),
                Variant::RateImmune => (&immune, &immune_val),
            };
            results.push(run_variant_seed(
                seed,
                variant,
                split,
                val_split,
                pair_contract,
            )?);
        }
    }

    // GC7 check on every single seed before emitting any report.
    for r in &results {
        let _ = validate_sparsity_for_report(
            Some(r.dendritic_test.somatic_active_fraction),
            Some(r.dendritic_test.plateau_fraction),
        )?;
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

    let mean_a_dend = mean_of(
        &var_a
            .iter()
            .map(|r| r.dendritic_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_b_dend = mean_of(
        &var_b
            .iter()
            .map(|r| r.dendritic_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let (min_b_dend, max_b_dend) = min_max(
        &var_b
            .iter()
            .map(|r| r.dendritic_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let (min_a_dend, max_a_dend) = min_max(
        &var_a
            .iter()
            .map(|r| r.dendritic_test.accuracy)
            .collect::<Vec<_>>(),
    );

    let mean_b_raw = mean_of(
        &var_b
            .iter()
            .map(|r| r.raw_rate.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_b_shuf = mean_of(
        &var_b
            .iter()
            .map(|r| r.time_shuffled.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_b_adam = mean_of(
        &var_b
            .iter()
            .map(|r| r.bptt_adam_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_b_sgd = mean_of(
        &var_b
            .iter()
            .map(|r| r.bptt_sgd_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_a_raw = mean_of(
        &var_a
            .iter()
            .map(|r| r.raw_rate.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_a_adam = mean_of(
        &var_a
            .iter()
            .map(|r| r.bptt_adam_test.accuracy)
            .collect::<Vec<_>>(),
    );
    let mean_a_sgd = mean_of(
        &var_a
            .iter()
            .map(|r| r.bptt_sgd_test.accuracy)
            .collect::<Vec<_>>(),
    );

    let mean_b_somatic = mean_of(
        &var_b
            .iter()
            .map(|r| r.dendritic_test.somatic_active_fraction)
            .collect::<Vec<_>>(),
    );
    let mean_b_plateau = mean_of(
        &var_b
            .iter()
            .map(|r| r.dendritic_test.plateau_fraction)
            .collect::<Vec<_>>(),
    );
    let mean_a_somatic = mean_of(
        &var_a
            .iter()
            .map(|r| r.dendritic_test.somatic_active_fraction)
            .collect::<Vec<_>>(),
    );
    let mean_a_plateau = mean_of(
        &var_a
            .iter()
            .map(|r| r.dendritic_test.plateau_fraction)
            .collect::<Vec<_>>(),
    );
    let mean_b_no_plat = mean_of(
        &var_b
            .iter()
            .map(|r| r.ablation_no_plateau_acc)
            .collect::<Vec<_>>(),
    );
    let mean_b_shuf_del = mean_of(
        &var_b
            .iter()
            .map(|r| r.ablation_shuffle_delay_acc)
            .collect::<Vec<_>>(),
    );

    let parity_ok = results.iter().all(|r| r.dendritic_params == r.bptt_params);
    let replay_ok = results.iter().all(|r| r.replay_ok);
    let finite_ok = results.iter().all(|r| r.dendritic_test.all_finite);
    let no_test_update_ok = results.iter().all(|r| r.no_test_update);
    let pair_contract_ok = results.iter().all(|r| r.pair_contract);

    // Control validity gate: raw-rate and time-shuffled controls must remain <= 0.30 on Variant B,
    // and the parameter-matched BPTT ceiling (Adam reference) must reach >= 0.90 with 4/4 classes.
    // Optimizer-matched BPTT-SGD is tuned on the same lr grid and reported alongside BPTT-Adam.
    let controls_valid = var_b
        .iter()
        .all(|r| r.raw_rate.accuracy <= CONTROL_CHANCE_CEILING)
        && var_b
            .iter()
            .all(|r| r.time_shuffled.accuracy <= CONTROL_CHANCE_CEILING)
        && mean_b_adam >= BPTT_FLOOR
        && var_b
            .iter()
            .all(|r| r.bptt_adam_test.classes == TEMPORAL_ORDER_N_CLASSES);

    let activity_healthy = var_b.iter().all(|r| {
        let s = r.dendritic_test.somatic_active_fraction;
        let p = r.dendritic_test.plateau_fraction;
        (SOMATIC_ACTIVE_MIN..=SOMATIC_ACTIVE_MAX).contains(&s) && p > 0.0 && p <= PLATEAU_ACTIVE_MAX
    });

    let scientific_pass = mean_b_dend >= VARIANT_B_MEAN_FLOOR
        && min_b_dend >= VARIANT_B_MIN_SEED_FLOOR
        && var_b
            .iter()
            .all(|r| r.dendritic_test.distinct_classes == TEMPORAL_ORDER_N_CLASSES);

    let verdict = if !parity_ok
        || !replay_ok
        || !finite_ok
        || !no_test_update_ok
        || !pair_contract_ok
        || !controls_valid
    {
        "INVALID_HARNESS — control, parity, or mechanical health gate failed"
    } else if !activity_healthy || !scientific_pass {
        "FAIL — Variant B dendritic coincidence missed scientific or activity health gate"
    } else {
        "PASS — multi-compartment dendritic coincidence solves Variant B locally"
    };

    let mut seed_rows = String::new();
    for r in &results {
        seed_rows.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {}/4 | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | lr={:.3},th={:.2},sp={:.2},sig={:.2} / sgd={:.3} | {} |\n",
            r.seed,
            r.variant.label(),
            r.raw_rate.accuracy,
            r.time_shuffled.accuracy,
            r.dendritic_train.accuracy,
            r.dendritic_test.accuracy,
            r.dendritic_test.distinct_classes,
            r.bptt_adam_test.accuracy,
            r.bptt_sgd_test.accuracy,
            r.dendritic_test.somatic_active_fraction,
            r.dendritic_test.plateau_fraction,
            r.ablation_no_plateau_acc,
            r.ablation_shuffle_delay_acc,
            r.selected_grid.lr,
            r.selected_grid.plateau_threshold,
            r.selected_grid.tau_d_spread,
            r.selected_grid.sigma,
            r.selected_bptt_sgd_lr,
            yes_no(r.replay_ok),
        ));
    }

    let dend_params = results[0].dendritic_params;
    let bptt_params = results[0].bptt_params;

    let report = format!(
        "# Multi-compartment dendritic coincidence with local contrastive eligibility\n\n\
         **Protocol:** v{PROTOCOL_VERSION}  \n\
         **Hash:** `{expected_hash}`  \n\
         **Schedule:** paired Variant A & B; {N_SEEDS} fresh seeds; \
         {N_TRAIN}/{N_VAL}/{N_TEST} (train/val/test); {EPOCHS} epochs; \
         dendritic hidden={DENDRITIC_DEFAULT_HIDDEN} (K=4 compartments, {dend_params} params) \
         vs parameter-matched BPTT width={DENDRITIC_MATCHED_BPTT_WIDTH} ({bptt_params} params)  \n\
         **Verdict:** **{verdict}**\n\n\
         ## Summary\n\n\
         | Variant | Raw-rate | Time-shuffled | Dendritic test (mean) | Dendritic test (min–max) | BPTT-Adam test | BPTT-SGD test | Somatic active frac | Plateau frac | Ablation: no plateau | Ablation: shuffled delays |\n\
         |---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|\n\
         | A. rate-accessible | {mean_a_raw:.4} | — | {mean_a_dend:.4} | {min_a_dend:.4}–{max_a_dend:.4} | {mean_a_adam:.4} | {mean_a_sgd:.4} | {mean_a_somatic:.4} | {mean_a_plateau:.4} | — | — |\n\
         | B. rate-immune | {mean_b_raw:.4} | {mean_b_shuf:.4} | {mean_b_dend:.4} | {min_b_dend:.4}–{max_b_dend:.4} | {mean_b_adam:.4} | {mean_b_sgd:.4} | {mean_b_somatic:.4} | {mean_b_plateau:.4} | {mean_b_no_plat:.4} | {mean_b_shuf_del:.4} |\n\n\
         ## Per-seed audit\n\n\
         | Seed | Variant | Raw rate | Time-shuf | Dend train | Dend test | Classes | BPTT-Adam | BPTT-SGD | Somatic frac | Plateau frac | No-plateau | Shuf-delay | Selected grid | Replay |\n\
         |---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n\
         {seed_rows}\n\
         Parameter parity ({dend_params} == {bptt_params}): **{}**. \
         Controls valid: **{}**. Activity health: **{}**. \
         Bit-exact replay: **{}**. All parameters finite: **{}**. \
         Paired intervention exact: **{}**.\n",
        yes_no(parity_ok),
        yes_no(controls_valid),
        yes_no(activity_healthy),
        yes_no(replay_ok),
        yes_no(finite_ok),
        yes_no(pair_contract_ok),
    );

    write_report(&out, &report)?;
    println!("{report}");
    Ok(())
}

fn run_variant_seed(
    seed: u64,
    variant: Variant,
    split: &TemporalOrderSplit,
    val_split: &TemporalOrderSplit,
    pair_contract: bool,
) -> Result<VariantSeedResult, String> {
    let train = temporal_order_to_dense_examples(&split.train);
    let val = temporal_order_to_dense_examples(&val_split.train);
    let test = temporal_order_to_dense_examples(&split.test);
    let raw_train = temporal_order_to_shd_examples(&split.train);
    let raw_test = temporal_order_to_shd_examples(&split.test);

    // 1. Raw-rate control.
    let mut raw = InputRateClassifier::new(
        InputRateConfig {
            n_in: TEMPORAL_ORDER_N_IN,
            n_classes: TEMPORAL_ORDER_N_CLASSES,
            lr: 0.01,
            epochs: EPOCHS,
        },
        seed,
    );
    let raw_report = raw.train_and_evaluate(&raw_train, &raw_test);
    let raw_rate = PredictionHealth {
        accuracy: raw_report.accuracy,
        classes: raw_report.n_distinct_predicted,
    };

    // 2. Preregistered grid tuning on disjoint validation split for DendriticCoincidenceNet.
    let mut best_grid = GridPoint {
        lr: GRID_LR[0],
        plateau_threshold: GRID_PLATEAU_THRESHOLD[0],
        tau_d_spread: GRID_TAU_D_SPREAD[0],
        sigma: GRID_SIGMA[0],
    };
    let mut best_val_score = -1.0f32;
    for &lr in &GRID_LR {
        for &plateau_threshold in &GRID_PLATEAU_THRESHOLD {
            for &tau_d_spread in &GRID_TAU_D_SPREAD {
                for &sigma in &GRID_SIGMA {
                    let cfg = DendriticCoincidenceConfig {
                        lr,
                        plateau_threshold,
                        tau_d_spread,
                        sigma,
                        ..DendriticCoincidenceConfig::default()
                    };
                    let mut cand = DendriticCoincidenceNet::new(cfg, seed);
                    cand.train(&train, TUNE_EPOCHS);
                    let eval = cand.evaluate(&val);
                    let healthy = (SOMATIC_ACTIVE_MIN..=SOMATIC_ACTIVE_MAX)
                        .contains(&eval.somatic_active_fraction)
                        && eval.plateau_fraction > 0.0
                        && eval.plateau_fraction <= PLATEAU_ACTIVE_MAX;
                    let score = if healthy {
                        eval.accuracy
                    } else {
                        eval.accuracy - 1.0
                    };
                    if score > best_val_score {
                        best_val_score = score;
                        best_grid = GridPoint {
                            lr,
                            plateau_threshold,
                            tau_d_spread,
                            sigma,
                        };
                    }
                }
            }
        }
    }

    // 3. Train selected DendriticCoincidenceNet for full schedule + bit-exact replay check.
    let selected_cfg = DendriticCoincidenceConfig {
        lr: best_grid.lr,
        plateau_threshold: best_grid.plateau_threshold,
        tau_d_spread: best_grid.tau_d_spread,
        sigma: best_grid.sigma,
        ..DendriticCoincidenceConfig::default()
    };
    let mut dendritic = DendriticCoincidenceNet::new(selected_cfg, seed);
    let dendritic_params = dendritic.param_count();
    dendritic.train(&train, EPOCHS);
    let dendritic_train = dendritic.evaluate(&train);
    let fp_before_test = dendritic.parameter_fingerprint();
    let dendritic_test = dendritic.evaluate(&test);
    let fp_after_test = dendritic.parameter_fingerprint();

    let mut dendritic_replay = DendriticCoincidenceNet::new(selected_cfg, seed);
    dendritic_replay.train(&train, EPOCHS);
    let dendritic_replay_test = dendritic_replay.evaluate(&test);
    let dend_replay_ok = dendritic.parameter_fingerprint()
        == dendritic_replay.parameter_fingerprint()
        && dendritic_test == dendritic_replay_test;

    // 4. Time-shuffled control on Variant B (using dendritic learner on time-shuffled splits).
    let shuf_train = temporal_order_to_dense_examples(&time_shuffle(&split.train, seed));
    let shuf_test = temporal_order_to_dense_examples(&time_shuffle(&split.test, seed ^ 0x5A11));
    let mut shuf_net = DendriticCoincidenceNet::new(selected_cfg, seed);
    shuf_net.train(&shuf_train, EPOCHS);
    let shuf_eval = shuf_net.evaluate(&shuf_test);
    let time_shuffled = PredictionHealth {
        accuracy: shuf_eval.accuracy,
        classes: shuf_eval.distinct_classes,
    };

    // 5. Causal ablations on Variant B (no plateau gating, shuffled compartment delays).
    let mut no_plateau = DendriticCoincidenceNet::new(
        DendriticCoincidenceConfig {
            plateau_gating: false,
            ..selected_cfg
        },
        seed,
    );
    no_plateau.train(&train, EPOCHS);
    let ablation_no_plateau_acc = no_plateau.evaluate(&test).accuracy;

    let mut shuf_delay = DendriticCoincidenceNet::new(
        DendriticCoincidenceConfig {
            shuffle_compartment_delays: true,
            ..selected_cfg
        },
        seed,
    );
    shuf_delay.train(&train, EPOCHS);
    let ablation_shuffle_delay_acc = shuf_delay.evaluate(&test).accuracy;

    // 6. Parameter-matched BPTT baselines (Adam and SGD tuned on the same lr grid).
    let initial_bptt = SharedTemporalNet::new(
        TEMPORAL_ORDER_N_IN,
        TEMPORAL_ORDER_T,
        TEMPORAL_ORDER_N_CLASSES,
        &[DENDRITIC_MATCHED_BPTT_WIDTH],
        0.8,
        1.0,
        5.0,
        seed,
    );
    let bptt_params = initial_bptt.loss_and_gradients(&train[0]).1.flat().len();

    let mut bptt_adam = initial_bptt.clone();
    let _ = train_bptt(&mut bptt_adam, &train, EPOCHS);
    let bptt_adam_test = eval_bptt(&bptt_adam, &test);

    let mut best_sgd_lr = GRID_LR[0];
    let mut best_sgd_val = -1.0f32;
    for &lr in &GRID_LR {
        let mut cand = initial_bptt.clone();
        let _ = train_bptt_sgd(&mut cand, &train, TUNE_EPOCHS, lr);
        let acc = eval_bptt(&cand, &val).accuracy;
        if acc > best_sgd_val {
            best_sgd_val = acc;
            best_sgd_lr = lr;
        }
    }
    let mut bptt_sgd = initial_bptt.clone();
    let _ = train_bptt_sgd(&mut bptt_sgd, &train, EPOCHS, best_sgd_lr);
    let bptt_sgd_test = eval_bptt(&bptt_sgd, &test);

    let mut bptt_replay = initial_bptt;
    let _ = train_bptt(&mut bptt_replay, &train, EPOCHS);
    let bptt_replay_ok = bptt_adam.parameter_fingerprint() == bptt_replay.parameter_fingerprint();

    Ok(VariantSeedResult {
        seed,
        variant,
        selected_grid: best_grid,
        selected_bptt_sgd_lr: best_sgd_lr,
        dendritic_params,
        bptt_params,
        raw_rate,
        time_shuffled,
        dendritic_train,
        dendritic_test,
        bptt_adam_test,
        bptt_sgd_test,
        ablation_no_plateau_acc,
        ablation_shuffle_delay_acc,
        replay_ok: dend_replay_ok && bptt_replay_ok,
        no_test_update: raw_report.no_test_update && fp_before_test == fp_after_test,
        pair_contract,
    })
}

fn eval_bptt(model: &SharedTemporalNet, examples: &[DenseTemporalExample]) -> PredictionHealth {
    let mut correct = 0usize;
    let mut counts = [0usize; TEMPORAL_ORDER_N_CLASSES];
    for ex in examples {
        let fwd = model.forward(ex);
        if fwd.prediction == ex.label {
            correct += 1;
        }
        counts[fwd.prediction as usize] += 1;
    }
    let classes = counts.iter().filter(|&&c| c > 0).count();
    PredictionHealth {
        accuracy: correct as f32 / examples.len() as f32,
        classes,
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
            recovered.frames == base.frames
        })
}

fn min_max(values: &[f32]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in values {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

fn yes_no(flag: bool) -> &'static str {
    if flag {
        "yes"
    } else {
        "no"
    }
}

fn config_hash() -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let difficulty: TemporalDifficulty = TEMPORAL_DIFFICULTIES[0];
    for word in [
        PROTOCOL_VERSION,
        MASTER_SEED,
        N_SEEDS as u64,
        N_TRAIN as u64,
        N_VAL as u64,
        N_TEST as u64,
        EPOCHS as u64,
        DENDRITIC_DEFAULT_HIDDEN as u64,
        DENDRITIC_MATCHED_BPTT_WIDTH as u64,
        difficulty.jitter_radius as u64,
        difficulty.distractor_events as u64,
    ] {
        hash ^= word;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    format!("dendritic-coincidence-v{PROTOCOL_VERSION}-{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gc7_refuses_report_when_somatic_or_plateau_sparsity_missing() {
        assert!(validate_sparsity_for_report(None, Some(0.25)).is_err());
        assert!(validate_sparsity_for_report(Some(0.25), None).is_err());
        assert!(validate_sparsity_for_report(Some(f32::NAN), Some(0.25)).is_err());
        assert!(validate_sparsity_for_report(Some(0.25), Some(f32::INFINITY)).is_err());
        assert_eq!(
            validate_sparsity_for_report(Some(0.25), Some(0.22)).unwrap(),
            (0.25, 0.22)
        );
    }

    #[test]
    fn config_hash_is_fresh_v151_identifier() {
        let h = config_hash();
        assert!(h.starts_with("dendritic-coincidence-v151-"));
        assert!(!h.contains("v145") && !h.contains("v146") && !h.contains("v148"));
    }
}
