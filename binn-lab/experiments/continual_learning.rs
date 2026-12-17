//! Class-Incremental Continual Learning Benchmark (Tier 3).
//!
//! Evaluates retention and catastrophic forgetting across matched seeds when
//! tasks are presented sequentially without experience replay memory.
//!
//! Compares:
//! - Online Local Learning (Online Learned B_i Alignment)
//! - Global BPTT without Replay Memory (`MatchedGradient::new_feedforward`)

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{
    freeze_trials, mean, samples_to_gradient_examples, write_report, BinnLossCondition,
    ComparisonDirection, ConfidenceMethod, Config, LossGateSpec, SeedIndependence, StatGate,
    StatGateVerdict, DEFAULT_BOOTSTRAP_DRAWS,
};
use binn_learn::{MatchedGradient, MatchedRlLearnedFb, DEFAULT_MATCHED_BETA};

const EXPERIMENT_NAME: &str = "continual-learning";
const SCIENTIFIC_N_SEEDS: usize = 10;
const MASTER_SEED: u64 = 0x0071_AC00_001C_00F4_u64;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{EXPERIMENT_NAME}: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut n_seeds: Option<usize> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--seeds" => {
                i += 1;
                let parsed = args
                    .get(i)
                    .ok_or_else(|| "--seeds requires a positive integer".to_string())?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --seeds value: {e}"))?;
                if parsed == 0 {
                    return Err("--seeds must be >= 1".into());
                }
                n_seeds = Some(parsed);
            }
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                ));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: continual-learning [--quick] [--seeds N] [--out PATH]\n\
                     Scientific default: --seeds {SCIENTIFIC_N_SEEDS}. Quick default: 3 seeds (PILOT)."
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }

    let n_seeds = n_seeds.unwrap_or(if quick { 3 } else { SCIENTIFIC_N_SEEDS });
    let n_tasks = 3usize;
    let hidden = if quick { 64 } else { 256 };
    let epochs_per_task = if quick { 10 } else { 40 };

    let retention_gate = LossGateSpec {
        name: "continual-retention-vs-bptt",
        scientific_n_seeds: SCIENTIFIC_N_SEEDS,
        direction: ComparisonDirection::HigherIsBetter,
        min_margin: 0.0,
        confidence: ConfidenceMethod::ConservativeMin {
            draws: DEFAULT_BOOTSTRAP_DRAWS,
        },
        loss_condition: BinnLossCondition::BoundFailsMargin,
    };
    let forgetting_gate = LossGateSpec {
        name: "continual-forgetting-vs-bptt",
        scientific_n_seeds: SCIENTIFIC_N_SEEDS,
        direction: ComparisonDirection::LowerIsBetter,
        min_margin: 0.0,
        confidence: ConfidenceMethod::ConservativeMin {
            draws: DEFAULT_BOOTSTRAP_DRAWS,
        },
        loss_condition: BinnLossCondition::ForgettingNotBelowBaseline,
    };

    let mut cfg = Config::c1_default();
    cfg.n_hidden = hidden;
    if quick {
        cfg.n_train = 24;
        cfg.n_test = 16;
    }

    let mut retention_fb = Vec::with_capacity(n_seeds);
    let mut retention_bptt = Vec::with_capacity(n_seeds);
    let mut forgetting_fb = Vec::with_capacity(n_seeds);
    let mut forgetting_bptt = Vec::with_capacity(n_seeds);
    let mut seed_rows = String::new();

    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    for seed_idx in 0..n_seeds {
        let seed = MASTER_SEED ^ GOLDEN.wrapping_mul(seed_idx as u64 + 1);
        let splits: Vec<_> = (0..n_tasks)
            .map(|t| {
                let task_seed = seed ^ ((t as u64 + 1).wrapping_mul(0x1111_0222));
                freeze_trials(&cfg, task_seed)
            })
            .collect();

        let mut learned_fb =
            MatchedRlLearnedFb::new(hidden, 0.05, 0.0, 0.01, DEFAULT_MATCHED_BETA, seed);
        let mut bptt = MatchedGradient::new_feedforward(hidden, 0.05, DEFAULT_MATCHED_BETA, seed);

        let mut initial_fb = vec![0.0f32; n_tasks];
        let mut initial_bptt = vec![0.0f32; n_tasks];
        let mut seed_forget_fb = Vec::new();
        let mut seed_forget_bptt = Vec::new();

        for t_idx in 0..n_tasks {
            let train_data = samples_to_gradient_examples(&splits[t_idx].train);
            let test_data = samples_to_gradient_examples(&splits[t_idx].test);

            let r_fb = learned_fb.train_and_evaluate(epochs_per_task, &train_data, &test_data);
            let r_bptt = bptt.train_and_evaluate(epochs_per_task, &train_data, &test_data);
            initial_fb[t_idx] = r_fb.accuracy;
            initial_bptt[t_idx] = r_bptt.accuracy;

            for (prev_t, split) in splits.iter().enumerate().take(t_idx) {
                let prev_test = samples_to_gradient_examples(&split.test);
                let after_fb = learned_fb.evaluate(&prev_test);
                let after_bptt = bptt.evaluate(&prev_test);
                seed_forget_fb.push((initial_fb[prev_t] - after_fb).max(0.0));
                seed_forget_bptt.push((initial_bptt[prev_t] - after_bptt).max(0.0));
            }
        }

        let final_fb: Vec<f32> = splits
            .iter()
            .map(|split| learned_fb.evaluate(&samples_to_gradient_examples(&split.test)))
            .collect();
        let final_bptt: Vec<f32> = splits
            .iter()
            .map(|split| bptt.evaluate(&samples_to_gradient_examples(&split.test)))
            .collect();

        let ret_fb = mean(&final_fb);
        let ret_bptt = mean(&final_bptt);
        let forg_fb = mean(&seed_forget_fb);
        let forg_bptt = mean(&seed_forget_bptt);

        retention_fb.push(ret_fb);
        retention_bptt.push(ret_bptt);
        forgetting_fb.push(forg_fb);
        forgetting_bptt.push(forg_bptt);
        seed_rows.push_str(&format!(
            "| {seed} | {ret_fb:.4} | {ret_bptt:.4} | {forg_fb:.4} | {forg_bptt:.4} |\n"
        ));
    }

    let is_pilot = quick || n_seeds < SCIENTIFIC_N_SEEDS;
    let retention_outcome = StatGate::evaluate_paired(
        &retention_gate,
        &retention_fb,
        &retention_bptt,
        MASTER_SEED ^ 0x5E7E_0001,
        is_pilot,
        true,
    );
    let forgetting_outcome = StatGate::evaluate_paired(
        &forgetting_gate,
        &forgetting_fb,
        &forgetting_bptt,
        MASTER_SEED ^ 0xF06E_0002,
        is_pilot,
        true,
    );

    let overall_verdict = if is_pilot
        || retention_outcome.verdict == StatGateVerdict::Pilot
        || forgetting_outcome.verdict == StatGateVerdict::Pilot
    {
        StatGateVerdict::Pilot
    } else if retention_outcome.verdict == StatGateVerdict::InvalidHarness
        || forgetting_outcome.verdict == StatGateVerdict::InvalidHarness
    {
        StatGateVerdict::InvalidHarness
    } else if retention_outcome.verdict == StatGateVerdict::Pass
        && forgetting_outcome.verdict == StatGateVerdict::Pass
    {
        StatGateVerdict::Pass
    } else {
        StatGateVerdict::Fail
    };

    let report = format!(
        "# Continual Learning Benchmark ({EXPERIMENT_NAME})\n\n\
         - schedule: {}\n\
         - seeds: {n_seeds} (scientific floor >= {SCIENTIFIC_N_SEEDS})\n\
         {}\n\
         - tasks: {n_tasks}, hidden: {hidden}, epochs/task: {epochs_per_task}\n\
         - retention loss gate: {}\n\
         - forgetting loss gate: {}\n\
         - verdict: **{}**\n\n\
         ## Paired StatGate summary\n\n\
         | Metric | LearnedFB mean | BPTT mean | Paired Δ 95% CI | Gate verdict |\n\
         |---|---:|---:|---|---|\n\
         | Final retention | {:.4} | {:.4} | {} | {} |\n\
         | Mean forgetting | {:.4} | {:.4} | {} | {} |\n\n\
         - {}\n\
         - {}\n\n\
         ## Per-seed outcomes\n\n\
         | Seed | Retention FB | Retention BPTT | Forgetting FB | Forgetting BPTT |\n\
         |---:|---:|---:|---:|---:|\n\
         {seed_rows}",
        if is_pilot { "PILOT" } else { "scientific" },
        SeedIndependence::IndependentPerSeed.header_line(),
        retention_gate.summary_line(),
        forgetting_gate.summary_line(),
        overall_verdict.as_str(),
        mean(&retention_fb),
        mean(&retention_bptt),
        retention_outcome.ci.format_short(),
        retention_outcome.verdict.as_str(),
        mean(&forgetting_fb),
        mean(&forgetting_bptt),
        forgetting_outcome.ci.format_short(),
        forgetting_outcome.verdict.as_str(),
        retention_outcome.summary_line(),
        forgetting_outcome.summary_line(),
    );

    if let Some(path) = out {
        write_report(&path, &report)?;
    }
    println!("{report}");
    Ok(())
}
