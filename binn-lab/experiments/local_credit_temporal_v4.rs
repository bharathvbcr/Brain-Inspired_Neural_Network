//! Preregistered `local-credit-temporal-v4` benchmark harness.
//!
//! Protocol ID: `local-credit-temporal-v4`
//! SHA-256: `da88c7fbcb0bde429fff32c1eafe7593015cee207e65e98f1c10e42ff79372eb`
//!
//! Strictly isolates learning-rate grid tuning (`[0.002, 0.005, 0.015, 0.05]`)
//! to validation seeds `1001..=1003` before evaluating test seeds `2001..=2012`
//! on both dense and 80%-sparse connectivity.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::guards::{ReadoutAudit, StimulusProbe, Verdict};
use binn_lab::write_report;
use binn_learn::local_credit_temporal::{
    evaluate_rate_only_classifier, generate_rate_immune_dataset, summarize_arm, AdaptiveStepRule,
    ArmSummary, BpttRefNet, Connectivity, ThreeFactorDelayNet, CHANCE_ACCURACY, DEFAULT_HIDDEN,
    LOCAL_CREDIT_TEMPORAL_V4_ID, LOCAL_CREDIT_TEMPORAL_V4_SHA256, LR_GRID, N_CLASSES, TEST_SEEDS,
    VAL_SEEDS,
};
use rayon::prelude::*;

const N_TRAIN_QUARTETS: usize = 32;
const N_VAL_QUARTETS: usize = 24;
const N_TEST_QUARTETS: usize = 32;
const DEFAULT_EPOCHS: usize = 25;
const GAP_CLOSED_GATE: f32 = 0.80;
const LCB_95_GATE: f32 = 0.80;

struct RegimeResult {
    connectivity: Connectivity,
    bptt: ArmSummary,
    local_adam: ArmSummary,
    local_audit: ReadoutAudit,
    bptt_audit: ReadoutAudit,
    verdict: Verdict,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("local-credit-temporal-v4: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let mut out = PathBuf::from("/tmp/local_credit_temporal_v4.md");
    let mut epochs = DEFAULT_EPOCHS;
    let args: Vec<String> = env::args().skip(1).collect();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out" => {
                idx += 1;
                out = PathBuf::from(
                    args.get(idx)
                        .ok_or_else(|| "--out requires a path".to_string())?,
                );
            }
            "--epochs" => {
                idx += 1;
                epochs = args
                    .get(idx)
                    .ok_or_else(|| "--epochs requires an integer".to_string())?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --epochs: {e}"))?;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: local-credit-temporal-v4 [--out PATH] [--epochs N]\n\
                     Protocol: {LOCAL_CREDIT_TEMPORAL_V4_ID} ({LOCAL_CREDIT_TEMPORAL_V4_SHA256})"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}")),
        }
        idx += 1;
    }

    // Verify rate-only control on first test seed.
    let rate_train = generate_rate_immune_dataset(N_TRAIN_QUARTETS, TEST_SEEDS[0]);
    let rate_test = generate_rate_immune_dataset(N_TEST_QUARTETS, TEST_SEEDS[0] ^ 0x7E57);
    let rate_only_acc = evaluate_rate_only_classifier(&rate_train, &rate_test, TEST_SEEDS[0]);

    let mut results = Vec::new();
    for connectivity in [Connectivity::Dense, Connectivity::Sparse80] {
        results.push(run_regime(connectivity, epochs));
    }

    let mut md = String::new();
    md.push_str("# local-credit-temporal-v4 Benchmark Report\n\n");
    md.push_str(&format!(
        "- **Protocol:** `{LOCAL_CREDIT_TEMPORAL_V4_ID}`\n"
    ));
    md.push_str(&format!(
        "- **Preregistration SHA-256:** `{LOCAL_CREDIT_TEMPORAL_V4_SHA256}`\n"
    ));
    md.push_str(&format!("- **LR grid:** `{LR_GRID:?}`\n"));
    md.push_str(&format!("- **Validation seeds:** `{VAL_SEEDS:?}`\n"));
    md.push_str(&format!("- **Test seeds (n=12):** `{TEST_SEEDS:?}`\n"));
    md.push_str(&format!(
        "- **Rate-only classifier accuracy:** `{rate_only_acc:.4}` (chance `{CHANCE_ACCURACY:.4}`)\n\n"
    ));
    md.push_str(
        "| Connectivity | Arm | Selected LR | Mean Acc | SE | 95% LCB | Gap Closed | Audit | Verdict |\n",
    );
    md.push_str("|---|---|---:|---:|---:|---:|---:|---|---|\n");

    for res in &results {
        let bptt_verdict = Verdict::evaluate(&res.bptt_audit, 0.90, true);
        let bptt_audit_lbl = if !res.bptt_audit.is_degenerate() {
            "valid"
        } else {
            "degenerate"
        };
        let local_audit_lbl = if !res.local_audit.is_degenerate() {
            "valid"
        } else {
            "degenerate"
        };
        md.push_str(&format!(
            "| {} | `bptt-ref` | {:.4} | {:.4} | {:.4} | {:.4} | {:.1}% | {} | {} |\n",
            res.connectivity.label(),
            res.bptt.selected_lr,
            res.bptt.mean_accuracy,
            res.bptt.std_error,
            res.bptt.lcb_95,
            res.bptt.gap_closed * 100.0,
            bptt_audit_lbl,
            bptt_verdict.label(),
        ));
        md.push_str(&format!(
            "| {} | `three-factor-delay-2026` (matched Adam) | {:.4} | {:.4} | {:.4} | {:.4} | {:.1}% | {} | {} |\n",
            res.connectivity.label(),
            res.local_adam.selected_lr,
            res.local_adam.mean_accuracy,
            res.local_adam.std_error,
            res.local_adam.lcb_95,
            res.local_adam.gap_closed * 100.0,
            local_audit_lbl,
            res.verdict.label(),
        ));
    }

    println!("{md}");
    write_report(&out, &md).map_err(|e| format!("failed to write {}: {e}", out.display()))?;
    Ok(())
}

fn tune_bptt_lr_par(connectivity: Connectivity, epochs: usize) -> f32 {
    let scores: Vec<(f32, f32)> = LR_GRID
        .par_iter()
        .map(|&lr| {
            let sum: f32 = VAL_SEEDS
                .par_iter()
                .map(|&seed| {
                    let train = generate_rate_immune_dataset(N_TRAIN_QUARTETS, seed);
                    let val = generate_rate_immune_dataset(N_VAL_QUARTETS, seed ^ 0x5641_4C00);
                    let mut net = BpttRefNet::new(DEFAULT_HIDDEN, connectivity, seed);
                    net.train(&train, epochs, lr, seed);
                    net.accuracy(&val)
                })
                .sum();
            (lr, sum / VAL_SEEDS.len() as f32)
        })
        .collect();
    let mut best_lr = LR_GRID[0];
    let mut best_acc = -1.0f32;
    for (lr, acc) in scores {
        if acc > best_acc {
            best_acc = acc;
            best_lr = lr;
        }
    }
    best_lr
}

fn tune_local_lr_par(connectivity: Connectivity, rule: AdaptiveStepRule, epochs: usize) -> f32 {
    let scores: Vec<(f32, f32)> = LR_GRID
        .par_iter()
        .map(|&lr| {
            let sum: f32 = VAL_SEEDS
                .par_iter()
                .map(|&seed| {
                    let train = generate_rate_immune_dataset(N_TRAIN_QUARTETS, seed);
                    let val = generate_rate_immune_dataset(N_VAL_QUARTETS, seed ^ 0x5641_4C00);
                    let mut net = ThreeFactorDelayNet::new(DEFAULT_HIDDEN, connectivity, seed);
                    net.train(&train, epochs, lr, rule, seed);
                    net.accuracy(&val)
                })
                .sum();
            (lr, sum / VAL_SEEDS.len() as f32)
        })
        .collect();
    let mut best_lr = LR_GRID[0];
    let mut best_acc = -1.0f32;
    for (lr, acc) in scores {
        if acc > best_acc {
            best_acc = acc;
            best_lr = lr;
        }
    }
    best_lr
}

fn run_regime(connectivity: Connectivity, epochs: usize) -> RegimeResult {
    // Strictly isolate LR tuning to validation seeds 1001..=1003.
    let bptt_lr = tune_bptt_lr_par(connectivity, epochs);
    let local_lr = tune_local_lr_par(connectivity, AdaptiveStepRule::MatchedAdam, epochs);

    let per_seed: Vec<_> = TEST_SEEDS
        .par_iter()
        .map(|&seed| {
            let train = generate_rate_immune_dataset(N_TRAIN_QUARTETS, seed);
            let test = generate_rate_immune_dataset(N_TEST_QUARTETS, seed ^ 0x7E57);
            let labels_bin: Vec<bool> = test.iter().map(|ex| ex.label < N_CLASSES / 2).collect();

            let mut bptt = BpttRefNet::new(DEFAULT_HIDDEN, connectivity, seed);
            bptt.train(&train, epochs, bptt_lr, seed);
            let (bp, bs) = bptt.predictions_and_states(&test);
            let b_acc = bp
                .iter()
                .zip(&test)
                .filter(|(&p, ex)| p == ex.label)
                .count() as f32
                / test.len() as f32;
            let bp_bin: Vec<bool> = bp.iter().map(|&p| p < N_CLASSES / 2).collect();

            let mut local = ThreeFactorDelayNet::new(DEFAULT_HIDDEN, connectivity, seed);
            local.train(
                &train,
                epochs,
                local_lr,
                AdaptiveStepRule::MatchedAdam,
                seed,
            );
            let (lp, ls) = local.predictions_and_states(&test);
            let l_acc = lp
                .iter()
                .zip(&test)
                .filter(|(&p, ex)| p == ex.label)
                .count() as f32
                / test.len() as f32;
            let lp_bin: Vec<bool> = lp.iter().map(|&p| p < N_CLASSES / 2).collect();

            (labels_bin, b_acc, bp_bin, bs, l_acc, lp_bin, ls)
        })
        .collect();

    let mut bptt_accs = Vec::with_capacity(TEST_SEEDS.len());
    let mut local_accs = Vec::with_capacity(TEST_SEEDS.len());
    let mut bptt_preds_bin = Vec::new();
    let mut local_preds_bin = Vec::new();
    let mut labels_bin = Vec::new();
    let mut bptt_probe = StimulusProbe::new();
    let mut local_probe = StimulusProbe::new();

    for (lb, b_acc, bp_bin, bs, l_acc, lp_bin, ls) in per_seed {
        labels_bin.extend(lb);
        bptt_accs.push(b_acc);
        bptt_preds_bin.extend(bp_bin);
        for s in &bs {
            bptt_probe.observe_f32(s);
        }
        local_accs.push(l_acc);
        local_preds_bin.extend(lp_bin);
        for s in &ls {
            local_probe.observe_f32(s);
        }
    }

    let bptt_mean = bptt_accs.iter().sum::<f32>() / bptt_accs.len() as f32;
    let bptt = summarize_arm(bptt_lr, bptt_accs, bptt_mean);
    let local_adam = summarize_arm(local_lr, local_accs, bptt.mean_accuracy);

    let bptt_audit = ReadoutAudit::new(&bptt_preds_bin, &labels_bin, Some(&bptt_probe));
    let local_audit = ReadoutAudit::new(&local_preds_bin, &labels_bin, Some(&local_probe));

    let harness_valid = bptt.mean_accuracy >= 0.90 && local_adam.gap_closed >= GAP_CLOSED_GATE;
    let verdict = Verdict::evaluate(&local_audit, LCB_95_GATE, harness_valid);

    RegimeResult {
        connectivity,
        bptt,
        local_adam,
        local_audit,
        bptt_audit,
        verdict,
    }
}
