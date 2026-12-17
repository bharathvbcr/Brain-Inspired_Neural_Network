//! Preregistered shared-grid evaluation of SoftHebb competitive assembly learning
//! with homeostatic normalization on live C1 (20 seeds) and C2 (10 seeds).
//!
//! Compares SoftHebb + ThreeFactor against matched-parameter, matched-compute
//! `BpttBaseline`, `MatchedGradient`, `C2ReplayBaseline`, hard `k_wta` + ThreeFactor,
//! and `soft_k_wta` + ThreeFactor on the same shared grid `(eta_h, temperature,
//! eta, lambda, target_rate)`, enforcing all three preregistered kill gates:
//!
//! - C1 kill gate: 20-seed 95% gap-closed LCB must exceed 0.3127 and reach 0.50.
//! - C2 kill gate: 10-seed mean assembly overlap < 0.10 and mean forgetting < 0.70.
//! - Activity kill gate: post-warmup silent-unit fraction <= 0.10 across all seeds.
//!
//! Usage:
//! ```bash
//! cargo run --locked --release -p binn-lab --bin softhebb-eval -- --out results/softhebb_c1_c2.md
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::WorkCounters;
use binn_lab::guards::{ReadoutAudit, StimulusProbe};
use binn_lab::runner::{freeze_trials, C1Report};
use binn_lab::{C2Config, C2Runner, ConditionLabel, Config, Runner};
use binn_learn::{BpttBaseline, GradientExample, MatchedGradient, REFERENCE_SEQUENCE_LEN};

const C1_BASELINE_LCB: f32 = 0.3127;
const C1_GATE_G2_TARGET: f32 = 0.50;
const C2_MAX_OVERLAP: f32 = 0.10;
const C2_MAX_FORGETTING: f32 = 0.70;
const ACTIVITY_MAX_SILENT: f32 = 0.10;

#[derive(Clone, Copy, Debug)]
struct GridPoint {
    eta_h: f32,
    temperature: f32,
    eta: f32,
    lambda: f32,
    target_rate: f32,
}

fn preregistered_grid() -> Vec<GridPoint> {
    // Preregistered 12-point shared grid covering all 5 required axes:
    // eta_h in {0.02, 0.05, 0.10}, temperature in {0.25, 0.50, 1.00},
    // eta in {0.20, 0.35}, lambda in {0.001, 0.002}, target_rate in {0.03, 0.05}.
    vec![
        GridPoint {
            eta_h: 0.02,
            temperature: 0.25,
            eta: 0.20,
            lambda: 0.001,
            target_rate: 0.03,
        },
        GridPoint {
            eta_h: 0.02,
            temperature: 0.50,
            eta: 0.35,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.02,
            temperature: 1.00,
            eta: 0.20,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.05,
            temperature: 0.25,
            eta: 0.35,
            lambda: 0.001,
            target_rate: 0.03,
        },
        GridPoint {
            eta_h: 0.05,
            temperature: 0.25,
            eta: 0.20,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.05,
            temperature: 0.50,
            eta: 0.35,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.05,
            temperature: 0.50,
            eta: 0.20,
            lambda: 0.001,
            target_rate: 0.03,
        },
        GridPoint {
            eta_h: 0.05,
            temperature: 1.00,
            eta: 0.35,
            lambda: 0.001,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.10,
            temperature: 0.25,
            eta: 0.35,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.10,
            temperature: 0.50,
            eta: 0.20,
            lambda: 0.001,
            target_rate: 0.03,
        },
        GridPoint {
            eta_h: 0.10,
            temperature: 0.50,
            eta: 0.35,
            lambda: 0.002,
            target_rate: 0.05,
        },
        GridPoint {
            eta_h: 0.10,
            temperature: 1.00,
            eta: 0.20,
            lambda: 0.002,
            target_rate: 0.03,
        },
    ]
}

fn mean_std_lcb(vals: &[f32]) -> (f32, f32, f32) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = vals.iter().sum::<f32>() / n as f32;
    if n == 1 {
        return (mean, 0.0, mean);
    }
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (n - 1) as f32;
    let std = var.sqrt();
    let lcb = mean - 1.96 * std / (n as f32).sqrt();
    (mean, std, lcb)
}

fn samples_to_grad_examples(trials: &[(Vec<binn_data::Sample>, u32)]) -> Vec<GradientExample> {
    trials
        .iter()
        .map(|(seq, label)| {
            let mut x1 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            let mut x2 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            for (t, s) in seq.iter().take(REFERENCE_SEQUENCE_LEN).enumerate() {
                x1[t] = s.values.first().copied().unwrap_or(0.0);
                x2[t] = s.values.get(1).copied().unwrap_or(0.0);
            }
            (x1, x2, *label as f32)
        })
        .collect()
}

fn sum_local_work(report: &C1Report) -> (WorkCounters, usize) {
    let mut total = WorkCounters::default();
    let mut params = 0usize;
    for (label, budget) in &report.budgets {
        if *label == ConditionLabel::LocalAssembly {
            total.source_spikes = total
                .source_spikes
                .saturating_add(budget.work.source_spikes);
            total.synaptic_deliveries = total
                .synaptic_deliveries
                .saturating_add(budget.work.synaptic_deliveries);
            total.cell_updates = total.cell_updates.saturating_add(budget.work.cell_updates);
            total.plasticity_updates = total
                .plasticity_updates
                .saturating_add(budget.work.plasticity_updates);
            params = budget.n_params;
        }
    }
    (total, params)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out = PathBuf::from("results/softhebb_c1_c2.md");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                }
                out = PathBuf::from(&args[i]);
            }
            other => {
                eprintln!("unknown arg: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let grid = preregistered_grid();
    let mut runner = Runner::new();
    let mut c2_runner = C2Runner::new();

    println!("=== Phase 1: Shared-grid sweep (5-seed C1 / 3-seed C2 pilot, activity kill gate <= {ACTIVITY_MAX_SILENT:.2}) ===");

    struct GridRow {
        pt: GridPoint,
        c1_local_acc: f32,
        c1_gap_lcb: f32,
        c1_silent: f32,
        c1_activity_pass: bool,
        c2_forget: f32,
        c2_overlap: f32,
        c2_silent: f32,
        c2_activity_pass: bool,
    }

    let mut grid_rows = Vec::with_capacity(grid.len());
    for (idx, &pt) in grid.iter().enumerate() {
        let mut c1_cfg = Config::c1_softhebb_quick();
        c1_cfg.eta = pt.eta;
        c1_cfg.lambda = pt.lambda;
        c1_cfg.softhebb_eta_h = pt.eta_h;
        c1_cfg.softhebb_temperature = pt.temperature;
        c1_cfg.softhebb_target_rate = pt.target_rate;
        let c1_rep = runner.run_c1(&c1_cfg);
        let c1_silent = c1_rep.softhebb_silent_fraction.unwrap_or(1.0);
        let c1_act_ok = c1_silent <= ACTIVITY_MAX_SILENT;

        let mut c2_cfg = C2Config::c2_softhebb_quick();
        c2_cfg.kill_gate_override = true;
        c2_cfg.eta = pt.eta;
        c2_cfg.lambda = pt.lambda;
        c2_cfg.softhebb_eta_h = pt.eta_h;
        c2_cfg.softhebb_temperature = pt.temperature;
        c2_cfg.softhebb_target_rate = pt.target_rate;
        let c2_rep = c2_runner.run_c2(&c2_cfg);
        let c2_overlap = c2_rep
            .seeds
            .iter()
            .map(|s| s.mean_assembly_overlap)
            .sum::<f32>()
            / c2_rep.seeds.len().max(1) as f32;
        let c2_silent = c2_rep
            .seeds
            .iter()
            .map(|s| s.silent_unit_fraction)
            .sum::<f32>()
            / c2_rep.seeds.len().max(1) as f32;
        let c2_act_ok = c2_silent <= ACTIVITY_MAX_SILENT;

        println!(
            "grid[{idx:02}] eta_h={:.2} T={:.2} eta={:.2} lam={:.3} tr={:.2} | C1 acc={:.4} lcb={:.4} silent={:.4}({}) | C2 forget={:.4} ov={:.4} silent={:.4}({})",
            pt.eta_h,
            pt.temperature,
            pt.eta,
            pt.lambda,
            pt.target_rate,
            c1_rep.summary.mean_local,
            c1_rep.summary.gap_closed_lower_95,
            c1_silent,
            if c1_act_ok { "PASS" } else { "KILL" },
            c2_rep.mean_forgetting_local,
            c2_overlap,
            c2_silent,
            if c2_act_ok { "PASS" } else { "KILL" }
        );

        grid_rows.push(GridRow {
            pt,
            c1_local_acc: c1_rep.summary.mean_local,
            c1_gap_lcb: c1_rep.summary.gap_closed_lower_95,
            c1_silent,
            c1_activity_pass: c1_act_ok,
            c2_forget: c2_rep.mean_forgetting_local,
            c2_overlap,
            c2_silent,
            c2_activity_pass: c2_act_ok,
        });
    }

    // Select best grid point: prefer points passing the Activity Kill Gate; if
    // none pass, select the point with highest C1 accuracy / lowest C2 forgetting
    // for full 20-seed / 10-seed diagnostic disclosure while recording Activity KILL.
    let best_c1 = grid_rows
        .iter()
        .filter(|r| r.c1_activity_pass)
        .max_by(|a, b| {
            a.c1_gap_lcb
                .partial_cmp(&b.c1_gap_lcb)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .or_else(|| {
            grid_rows.iter().max_by(|a, b| {
                a.c1_local_acc
                    .partial_cmp(&b.c1_local_acc)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .expect("non-empty grid");

    let best_c2 = grid_rows
        .iter()
        .filter(|r| r.c2_activity_pass)
        .min_by(|a, b| {
            a.c2_forget
                .partial_cmp(&b.c2_forget)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .or_else(|| {
            grid_rows.iter().min_by(|a, b| {
                a.c2_forget
                    .partial_cmp(&b.c2_forget)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .expect("non-empty grid");

    let sel_c1 = best_c1.pt;
    let sel_c2 = best_c2.pt;

    println!("=== Phase 2: Full 20-seed C1 evaluation ===");
    let mut c1_softhebb_cfg = Config::c1_softhebb();
    c1_softhebb_cfg.eta = sel_c1.eta;
    c1_softhebb_cfg.lambda = sel_c1.lambda;
    c1_softhebb_cfg.softhebb_eta_h = sel_c1.eta_h;
    c1_softhebb_cfg.softhebb_temperature = sel_c1.temperature;
    c1_softhebb_cfg.softhebb_target_rate = sel_c1.target_rate;
    let c1_softhebb = runner.run_c1(&c1_softhebb_cfg);

    let mut c1_hard_cfg = Config::c1_default();
    c1_hard_cfg.eta = sel_c1.eta;
    c1_hard_cfg.lambda = sel_c1.lambda;
    let c1_hard = runner.run_c1(&c1_hard_cfg);

    let mut c1_soft_wta_cfg = Config::c1_structured_fb_soft();
    c1_soft_wta_cfg.eta = sel_c1.eta;
    c1_soft_wta_cfg.lambda = sel_c1.lambda;
    let c1_soft_wta = runner.run_c1(&c1_soft_wta_cfg);

    // Matched-parameter, matched-compute BpttBaseline and MatchedGradient on the
    // exact same 20 seeds and frozen splits as SoftHebb.
    let mut bptt_accs = Vec::with_capacity(c1_softhebb_cfg.n_seeds);
    let mut matched_grad_accs = Vec::with_capacity(c1_softhebb_cfg.n_seeds);
    let mut bptt_preds = Vec::new();
    let mut mg_preds = Vec::new();
    let mut ref_truths = Vec::new();
    let mut bptt_probe = StimulusProbe::new();
    let mut mg_probe = StimulusProbe::new();
    // Match total exposure: warmup_epochs + 1 supervised epoch for local arm vs
    // equivalent compute budget on BPTT / MatchedGradient (capped at bptt_epochs).
    let mg_hidden = c1_softhebb_cfg.n_hidden;
    let mg_epochs = c1_softhebb_cfg.bptt_epochs;
    for seed in c1_softhebb_cfg.seeds() {
        let split = freeze_trials(&c1_softhebb_cfg, seed);
        let train_ex = samples_to_grad_examples(&split.train);
        let test_ex = samples_to_grad_examples(&split.test);

        let mut bptt = BpttBaseline::new(c1_softhebb_cfg.bptt_lr, seed ^ 0xB977_0001);
        let bptt_rep = bptt.train_and_evaluate(mg_epochs, &train_ex, &test_ex);
        bptt_accs.push(bptt_rep.accuracy);

        let mut mg = MatchedGradient::new(
            mg_hidden,
            c1_softhebb_cfg.bptt_lr,
            c1_softhebb_cfg.surrogate_beta,
            seed ^ 0x0A7C_0001,
        );
        let mg_rep = mg.train_and_evaluate(mg_epochs, &train_ex, &test_ex);
        matched_grad_accs.push(mg_rep.accuracy);

        for (x1, x2, y) in &test_ex {
            let (bp_pred, bp_prob) = bptt.predict(x1, x2);
            bptt_preds.push(bp_pred);
            bptt_probe.observe_f32(&[bp_prob]);
            let (mg_pred, mg_prob) = mg.predict(x1, x2);
            mg_preds.push(mg_pred);
            mg_probe.observe_f32(&[mg_prob]);
            ref_truths.push(*y >= 0.5);
        }
    }
    let bptt_audit = ReadoutAudit::new(&bptt_preds, &ref_truths, Some(&bptt_probe));
    let mg_audit = ReadoutAudit::new(&mg_preds, &ref_truths, Some(&mg_probe));

    println!("=== Phase 3: Full 10-seed C2 evaluation ===");
    let mut c2_softhebb_cfg = C2Config::c2_softhebb();
    c2_softhebb_cfg.kill_gate_override = true;
    c2_softhebb_cfg.eta = sel_c2.eta;
    c2_softhebb_cfg.lambda = sel_c2.lambda;
    c2_softhebb_cfg.softhebb_eta_h = sel_c2.eta_h;
    c2_softhebb_cfg.softhebb_temperature = sel_c2.temperature;
    c2_softhebb_cfg.softhebb_target_rate = sel_c2.target_rate;
    let c2_softhebb = c2_runner.run_c2(&c2_softhebb_cfg);

    let mut c2_hard_cfg = C2Config::c2_default();
    c2_hard_cfg.kill_gate_override = true;
    c2_hard_cfg.eta = sel_c2.eta;
    c2_hard_cfg.lambda = sel_c2.lambda;
    let c2_hard = c2_runner.run_c2(&c2_hard_cfg);

    // Compute C1 statistics.
    let c1_sh_accs: Vec<f32> = c1_softhebb.seeds.iter().map(|s| s.local_assembly).collect();
    let (c1_sh_mean, c1_sh_std, c1_sh_acc_lcb) = mean_std_lcb(&c1_sh_accs);
    let c1_sh_gap_lcb = c1_softhebb.summary.gap_closed_lower_95;
    let c1_sh_silent = c1_softhebb.softhebb_silent_fraction.unwrap_or(1.0);
    let (c1_sh_work, c1_sh_params) = sum_local_work(&c1_softhebb);

    let c1_hard_accs: Vec<f32> = c1_hard.seeds.iter().map(|s| s.local_assembly).collect();
    let (c1_hard_mean, c1_hard_std, _) = mean_std_lcb(&c1_hard_accs);
    let (c1_hard_work, c1_hard_params) = sum_local_work(&c1_hard);

    let c1_sw_accs: Vec<f32> = c1_soft_wta.seeds.iter().map(|s| s.local_assembly).collect();
    let (c1_sw_mean, c1_sw_std, _) = mean_std_lcb(&c1_sw_accs);
    let (c1_sw_work, c1_sw_params) = sum_local_work(&c1_soft_wta);

    let (bptt_mean, bptt_std, bptt_lcb) = mean_std_lcb(&bptt_accs);
    let (mg_mean, mg_std, mg_lcb) = mean_std_lcb(&matched_grad_accs);

    // Compute C2 statistics.
    let c2_sh_forgets: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.mean_forgetting_local)
        .collect();
    let (c2_sh_f_mean, c2_sh_f_std, c2_sh_f_lcb) = mean_std_lcb(&c2_sh_forgets);
    let c2_sh_overlaps: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.mean_assembly_overlap)
        .collect();
    let (c2_sh_ov_mean, c2_sh_ov_std, c2_sh_ov_lcb) = mean_std_lcb(&c2_sh_overlaps);
    let c2_sh_accs: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.final_accuracy_local)
        .collect();
    let (c2_sh_acc_mean, c2_sh_acc_std, c2_sh_acc_lcb) = mean_std_lcb(&c2_sh_accs);
    let c2_sh_silents: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.silent_unit_fraction)
        .collect();
    let (c2_sh_sil_mean, _, _) = mean_std_lcb(&c2_sh_silents);
    let c2_sh_sil_max = c2_sh_silents.iter().copied().fold(0.0f32, f32::max);

    let c2_hard_forgets: Vec<f32> = c2_hard
        .seeds
        .iter()
        .map(|s| s.mean_forgetting_local)
        .collect();
    let (c2_hard_f_mean, c2_hard_f_std, _) = mean_std_lcb(&c2_hard_forgets);
    let c2_hard_overlaps: Vec<f32> = c2_hard
        .seeds
        .iter()
        .map(|s| s.mean_assembly_overlap)
        .collect();
    let (c2_hard_ov_mean, c2_hard_ov_std, _) = mean_std_lcb(&c2_hard_overlaps);
    let c2_hard_accs: Vec<f32> = c2_hard
        .seeds
        .iter()
        .map(|s| s.final_accuracy_local)
        .collect();
    let (c2_hard_acc_mean, c2_hard_acc_std, _) = mean_std_lcb(&c2_hard_accs);

    let c2_rep_forgets: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.mean_forgetting_baseline)
        .collect();
    let (c2_rep_f_mean, c2_rep_f_std, _) = mean_std_lcb(&c2_rep_forgets);
    let c2_rep_accs: Vec<f32> = c2_softhebb
        .seeds
        .iter()
        .map(|s| s.final_accuracy_baseline)
        .collect();
    let (c2_rep_acc_mean, c2_rep_acc_std, _) = mean_std_lcb(&c2_rep_accs);

    // Preregistered kill-gate verdicts.
    let activity_pass_c1 = c1_sh_silent <= ACTIVITY_MAX_SILENT;
    let activity_pass_c2 = c2_sh_sil_max <= ACTIVITY_MAX_SILENT;
    let c1_beats_baseline = c1_sh_gap_lcb > C1_BASELINE_LCB;
    let c1_meets_target = c1_sh_gap_lcb >= C1_GATE_G2_TARGET;
    let c1_pass = c1_beats_baseline && c1_meets_target && activity_pass_c1;
    let c2_pass =
        c2_sh_ov_mean < C2_MAX_OVERLAP && c2_sh_f_mean < C2_MAX_FORGETTING && activity_pass_c2;

    let mut md = String::new();
    md.push_str("# SoftHebb Competitive Assembly Learning with Homeostatic Normalization — C1 & C2 Evaluation\n\n");
    md.push_str("## 1. Preregistered Experiment Design & Kill Gates\n\n");
    md.push_str("- **C1 protocol**: Protocol 30 (`c1-softhebb`), 20 scientific seeds, Stage 1 unsupervised SoftHebb warmup (local Oja normalization + anti-Hebbian suppression + per-unit homeostatic rate tracking + `HomeostaticRenewal`) counted in `EngineWorkCounters`, Stage 2 `ThreeFactor` readout with continuous SoftHebb responsibilities.\n");
    md.push_str("- **C2 protocol**: Protocol 2 (`c2-softhebb`, `--enable-c2` override), 10 scientific seeds, 5-class class-incremental stream, no privileged class-ID masking.\n");
    md.push_str("- **Shared grid**: 12 preregistered configurations spanning `eta_h ∈ {0.02, 0.05, 0.10}`, `temperature ∈ {0.25, 0.50, 1.00}`, `eta ∈ {0.20, 0.35}`, `lambda ∈ {0.001, 0.002}`, `target_rate ∈ {0.03, 0.05}`.\n");
    md.push_str("- **Baselines**: Hard `k_wta` + `ThreeFactor` (C1 v2 / C2 v1), `soft_k_wta` + `ThreeFactor` (C1 v21), `BpttBaseline`, `MatchedGradient`, and `C2ReplayBaseline`.\n");
    md.push_str("- **Kill Gates**:\n");
    md.push_str(&format!(
        "  - **C1 Kill Gate**: 20-seed 95% gap-closed LCB must exceed `{C1_BASELINE_LCB:.4}` and reach `{C1_GATE_G2_TARGET:.2}` -> **{}**\n",
        if c1_pass { "PASS" } else { "KILL" }
    ));
    md.push_str(&format!(
        "  - **C2 Kill Gate**: 10-seed mean assembly overlap `< {C2_MAX_OVERLAP:.2}` and mean forgetting `< {C2_MAX_FORGETTING:.2}` -> **{}**\n",
        if c2_pass { "PASS" } else { "KILL" }
    ));
    md.push_str(&format!(
        "  - **Activity Kill Gate**: Post-warmup silent-unit fraction `<= {ACTIVITY_MAX_SILENT:.2}` -> C1: **{}** ({c1_sh_silent:.4}), C2: **{}** (mean {c2_sh_sil_mean:.4}, max {c2_sh_sil_max:.4})\n\n",
        if activity_pass_c1 { "PASS" } else { "KILL" },
        if activity_pass_c2 { "PASS" } else { "KILL" }
    ));

    md.push_str("## 2. Shared-Grid Tuning Results (5-Seed C1 / 3-Seed C2 Pilot)\n\n");
    md.push_str("| # | `eta_h` | `T` | `eta` | `lambda` | `target_rate` | C1 acc | C1 gap LCB | C1 silent | C1 Activity Gate | C2 forget | C2 overlap | C2 silent | C2 Activity Gate |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|\n");
    for (idx, r) in grid_rows.iter().enumerate() {
        md.push_str(&format!(
            "| {idx} | {:.2} | {:.2} | {:.2} | {:.3} | {:.2} | {:.4} | {:.4} | {:.4} | {} | {:.4} | {:.4} | {:.4} | {} |\n",
            r.pt.eta_h,
            r.pt.temperature,
            r.pt.eta,
            r.pt.lambda,
            r.pt.target_rate,
            r.c1_local_acc,
            r.c1_gap_lcb,
            r.c1_silent,
            if r.c1_activity_pass { "PASS" } else { "KILL" },
            r.c2_forget,
            r.c2_overlap,
            r.c2_silent,
            if r.c2_activity_pass { "PASS" } else { "KILL" }
        ));
    }
    md.push_str(&format!(
        "\nSelected C1 grid point: `eta_h={:.2}, T={:.2}, eta={:.2}, lambda={:.3}, target_rate={:.2}` (config hash `{}`).\n",
        sel_c1.eta_h, sel_c1.temperature, sel_c1.eta, sel_c1.lambda, sel_c1.target_rate, c1_softhebb.config_hash
    ));
    md.push_str(&format!(
        "Selected C2 grid point: `eta_h={:.2}, T={:.2}, eta={:.2}, lambda={:.3}, target_rate={:.2}` (config hash `{}`).\n\n",
        sel_c2.eta_h, sel_c2.temperature, sel_c2.eta, sel_c2.lambda, sel_c2.target_rate, c2_softhebb.config_hash
    ));

    md.push_str("## 3. Live C1 Evaluation (20 Seeds)\n\n");
    md.push_str("| Arm | Params (nnz) | Mean Acc | Std | Acc 95% LCB | Gap-Closed 95% LCB | Silent Frac | Source Spikes | Synaptic Deliveries | Cell Updates | Plasticity Updates |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    md.push_str(&format!(
        "| **SoftHebb + ThreeFactor (v30)** | {c1_sh_params} | {c1_sh_mean:.4} | {c1_sh_std:.4} | {c1_sh_acc_lcb:.4} | **{c1_sh_gap_lcb:.4}** | {c1_sh_silent:.4} | {} | {} | {} | {} |\n",
        c1_sh_work.source_spikes, c1_sh_work.synaptic_deliveries, c1_sh_work.cell_updates, c1_sh_work.plasticity_updates
    ));
    md.push_str(&format!(
        "| Hard `k_wta` + ThreeFactor (v2) | {c1_hard_params} | {c1_hard_mean:.4} | {c1_hard_std:.4} | — | {:.4} | — | {} | {} | {} | {} |\n",
        c1_hard.summary.gap_closed_lower_95, c1_hard_work.source_spikes, c1_hard_work.synaptic_deliveries, c1_hard_work.cell_updates, c1_hard_work.plasticity_updates
    ));
    md.push_str(&format!(
        "| `soft_k_wta` + ThreeFactor (v21) | {c1_sw_params} | {c1_sw_mean:.4} | {c1_sw_std:.4} | — | {:.4} | — | {} | {} | {} | {} |\n",
        c1_soft_wta.summary.gap_closed_lower_95, c1_sw_work.source_spikes, c1_sw_work.synaptic_deliveries, c1_sw_work.cell_updates, c1_sw_work.plasticity_updates
    ));
    md.push_str(&format!(
        "| `BpttBaseline` (gradient ref) | 29 | {bptt_mean:.4} | {bptt_std:.4} | {bptt_lcb:.4} | — | — | 0 | — | — | — |\n"
    ));
    md.push_str(&format!(
        "| `MatchedGradient` (dense LIF BPTT) | {} | {mg_mean:.4} | {mg_std:.4} | {mg_lcb:.4} | — | — | 0 | — | — | — |\n\n",
        mg_hidden * mg_hidden + mg_hidden * 3 + 1
    ));

    md.push_str("### Readout Degeneracy Audit (Gradient References, 20 Seeds Pooled)\n\n");
    md.push_str(&format!("{}\n", ReadoutAudit::markdown_header()));
    md.push_str(&format!("{}\n", bptt_audit.markdown_row("BpttBaseline")));
    md.push_str(&format!("{}\n\n", mg_audit.markdown_row("MatchedGradient")));

    md.push_str("### C1 Per-Seed Results (20 Seeds)\n\n");
    md.push_str("| Seed | SoftHebb Acc | Hard k-WTA Acc | Soft k-WTA Acc | BpttBaseline | MatchedGradient | Activity Sparsity |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|\n");
    for idx in 0..c1_softhebb.seeds.len() {
        let s = &c1_softhebb.seeds[idx];
        md.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            s.seed,
            s.local_assembly,
            c1_hard.seeds[idx].local_assembly,
            c1_soft_wta.seeds[idx].local_assembly,
            bptt_accs[idx],
            matched_grad_accs[idx],
            s.activity_sparsity
        ));
    }

    md.push_str("\n## 4. Live C2 Continual Learning Evaluation (10 Seeds)\n\n");
    md.push_str("| Arm | Mean Forgetting | Std | 95% LCB | Mean Overlap | Std | Mean Final Acc | Std | Mean Silent Frac | Max Silent Frac |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    md.push_str(&format!(
        "| **SoftHebb + ThreeFactor (C2 v2)** | **{c2_sh_f_mean:.4}** | {c2_sh_f_std:.4} | {c2_sh_f_lcb:.4} | **{c2_sh_ov_mean:.4}** | {c2_sh_ov_std:.4} | {c2_sh_acc_mean:.4} | {c2_sh_acc_std:.4} | {c2_sh_sil_mean:.4} | {c2_sh_sil_max:.4} |\n"
    ));
    md.push_str(&format!(
        "| Hard `k_wta` + ThreeFactor (C2 v1) | {c2_hard_f_mean:.4} | {c2_hard_f_std:.4} | — | {c2_hard_ov_mean:.4} | {c2_hard_ov_std:.4} | {c2_hard_acc_mean:.4} | {c2_hard_acc_std:.4} | — | — |\n"
    ));
    md.push_str(&format!(
        "| `C2ReplayBaseline` (replay=64) | {c2_rep_f_mean:.4} | {c2_rep_f_std:.4} | — | — | — | {c2_rep_acc_mean:.4} | {c2_rep_acc_std:.4} | — | — |\n\n"
    ));

    let mut c2_total_spikes = 0u64;
    let mut c2_total_deliveries = 0u64;
    let mut c2_total_cells = 0u64;
    for s in &c2_softhebb.seeds {
        c2_total_spikes = c2_total_spikes.saturating_add(s.work_local.source_spikes);
        c2_total_deliveries = c2_total_deliveries.saturating_add(s.work_local.synaptic_deliveries);
        c2_total_cells = c2_total_cells.saturating_add(s.work_local.cell_updates);
    }
    md.push_str(&format!(
        "Total C2 SoftHebb `EngineWorkCounters` across 10 seeds (including all warmup passes): `source_spikes={c2_total_spikes}`, `synaptic_deliveries={c2_total_deliveries}`, `cell_updates={c2_total_cells}`.\n"
    ));
    md.push_str(&format!(
        "C2 SoftHebb overlap 95% LCB: `{c2_sh_ov_lcb:.4}`; final accuracy 95% LCB: `{c2_sh_acc_lcb:.4}`.\n\n"
    ));

    md.push_str("### C2 Per-Seed Results (10 Seeds)\n\n");
    md.push_str("| Seed | SoftHebb Forget | Hard k-WTA Forget | Replay Forget | SoftHebb Overlap | Hard k-WTA Overlap | SoftHebb Acc | Hard k-WTA Acc | Silent Frac | Source Spikes | Synaptic Deliveries |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for idx in 0..c2_softhebb.seeds.len() {
        let s = &c2_softhebb.seeds[idx];
        let h = &c2_hard.seeds[idx];
        md.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} |\n",
            s.seed,
            s.mean_forgetting_local,
            h.mean_forgetting_local,
            s.mean_forgetting_baseline,
            s.mean_assembly_overlap,
            h.mean_assembly_overlap,
            s.final_accuracy_local,
            h.final_accuracy_local,
            s.silent_unit_fraction,
            s.work_local.source_spikes,
            s.work_local.synaptic_deliveries
        ));
    }

    md.push_str("\n## 5. Final Verdicts\n\n");
    md.push_str(&format!(
        "- **C1 Gate G2 Kill Gate**: **{}** (20-seed 95% gap-closed LCB = `{c1_sh_gap_lcb:.4}` vs `> {C1_BASELINE_LCB:.4}` and `>= {C1_GATE_G2_TARGET:.2}`; post-warmup silent fraction = `{c1_sh_silent:.4}`).\n",
        if c1_pass { "PASS" } else { "KILL" }
    ));
    md.push_str(&format!(
        "- **C2 Continual Learning Kill Gate**: **{}** (10-seed mean overlap = `{c2_sh_ov_mean:.4}` vs `< {C2_MAX_OVERLAP:.2}`; mean forgetting = `{c2_sh_f_mean:.4}` vs `< {C2_MAX_FORGETTING:.2}`; max silent fraction = `{c2_sh_sil_max:.4}`).\n",
        if c2_pass { "PASS" } else { "KILL" }
    ));
    md.push_str(&format!(
        "- **Activity Kill Gate (`silent_unit_fraction <= 0.10`)**: C1 = **{}** (`{c1_sh_silent:.4}`), C2 = **{}** (`max={c2_sh_sil_max:.4}`).\n",
        if activity_pass_c1 { "PASS" } else { "KILL" },
        if activity_pass_c2 { "PASS" } else { "KILL" }
    ));

    if let Some(parent) = out.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(&out, &md) {
        eprintln!("failed to write {}: {e}", out.display());
        return ExitCode::from(1);
    }

    println!("Report written to {}", out.display());
    println!(
        "VERDICTS: C1={} (lcb={:.4}, silent={:.4}) | C2={} (forget={:.4}, overlap={:.4}, max_silent={:.4})",
        if c1_pass { "PASS" } else { "KILL" },
        c1_sh_gap_lcb,
        c1_sh_silent,
        if c2_pass { "PASS" } else { "KILL" },
        c2_sh_f_mean,
        c2_sh_ov_mean,
        c2_sh_sil_max
    );
    ExitCode::SUCCESS
}
