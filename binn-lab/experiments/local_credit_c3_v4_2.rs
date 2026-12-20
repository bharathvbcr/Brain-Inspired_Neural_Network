//! Protocol v4.2 (`local-credit-c3-v4.2`) strict-local clipping, hard k-WTA sparsity sweep,
//! and binary-spike STE benchmark binary.
//!
//! Verifies the frozen `local-credit-c3-v4.2/config.json` SHA-256 against `PREREGISTRATION.md`
//! before running any test seed, runs the 4-point LR grid `{0.005, 0.015, 0.05, 0.15}` on
//! validation seeds `9001..=9003`, evaluates once on 12 fresh test seeds `101..=112` across
//! `D = 1..=6` for `smooth`, `hard-wta-k8-ste`, `hard-wta-k4-ste`, `hard-wta-k2-ste`,
//! `hard-wta-k1-ste`, and `binary-spike-ste`, and writes `local-credit-c3-v4.2/results.csv`
//! and `local-credit-c3-v4.2/RESULTS.md`.

use std::fs;
use std::path::PathBuf;

use rayon::prelude::*;

use binn_lab::guards::{Degeneracy, ReadoutAudit};
use binn_lab::local_credit_c3::{
    chance_to_bptt_gap_closed_pct, compute_d_star, evaluate_kill_gate_verdict_v4_2,
    forward_param_count, sha256_hex, summarize_seeds, train_and_eval_cell, CreditArm, DepthSummary,
    Dynamics, TrainBudget, LR_GRID, TEST_SEEDS, V4_2_ARMS, V4_2_DYNAMICS, VAL_SEEDS,
};

const V4_2_MAX_DEPTH: usize = 6;

struct ArmRun {
    arm: CreditArm,
    dynamics: Dynamics,
    selected_lr: f32,
    val_grid: Vec<(f32, f32)>,
    depth_summaries: Vec<(usize, DepthSummary)>,
    d_star: usize,
    audit_pass_count: usize,
    audit_total_count: usize,
}

fn select_lr(arm: CreditArm, dynamics: Dynamics, budget: TrainBudget) -> (f32, Vec<(f32, f32)>) {
    let val_depths = [4usize, 5, 6];
    let mut grid = Vec::with_capacity(LR_GRID.len());
    let mut best_lr = LR_GRID[0];
    let mut best_score = f32::NEG_INFINITY;

    for &lr in &LR_GRID {
        let scores: Vec<f32> = val_depths
            .iter()
            .flat_map(|&d| VAL_SEEDS.iter().map(move |&s| (d, s)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(d, s)| {
                train_and_eval_cell(arm, d, s, lr, dynamics, budget)
                    .1
                    .disjoint_acc
            })
            .collect();
        let avg = scores.iter().sum::<f32>() / scores.len().max(1) as f32;
        grid.push((lr, avg));
        if avg > best_score + 1e-6 {
            best_score = avg;
            best_lr = lr;
        }
    }
    (best_lr, grid)
}

fn main() {
    let out_dir = PathBuf::from("local-credit-c3-v4.2");
    let config_path = out_dir.join("config.json");
    let prereg_path = out_dir.join("PREREGISTRATION.md");
    let config_bytes = fs::read(&config_path).expect("read local-credit-c3-v4.2/config.json");
    let config_sha256 = sha256_hex(&config_bytes);
    let prereg_text =
        fs::read_to_string(&prereg_path).expect("read local-credit-c3-v4.2/PREREGISTRATION.md");
    assert!(
        prereg_text.contains(&config_sha256),
        "Frozen config SHA-256 `{config_sha256}` is not recorded in PREREGISTRATION.md! Refusing to run test seeds."
    );

    // Ensure ReadoutAudit / Degeneracy types are actively linked for audit coverage.
    let _sanity_audit = ReadoutAudit::new(&[true, false], &[true, false], None);
    let _sanity_deg_check = _sanity_audit
        .defects
        .iter()
        .any(|d| matches!(d, Degeneracy::ConstantPrediction));

    let budget = TrainBudget::protocol_default();
    let mut all_runs: Vec<ArmRun> = Vec::new();
    let mut csv_lines = vec![
        "protocol,dynamics,arm,selected_lr,depth,forward_params,extra_feedback_params,seed,disjoint_acc,full_space_acc,distinct_states,readout_audit_ok".to_string(),
    ];

    for &dynamics in &V4_2_DYNAMICS {
        for &arm in &V4_2_ARMS {
            let (selected_lr, val_grid) = select_lr(arm, dynamics, budget);
            let mut depth_summaries = Vec::with_capacity(V4_2_MAX_DEPTH);
            let mut audit_pass_count = 0usize;
            let mut audit_total_count = 0usize;

            for depth in 1..=V4_2_MAX_DEPTH {
                let cells: Vec<(u64, _)> = TEST_SEEDS
                    .par_iter()
                    .map(|&seed| {
                        let (_, eval) =
                            train_and_eval_cell(arm, depth, seed, selected_lr, dynamics, budget);
                        (seed, eval)
                    })
                    .collect();

                let mut disj = Vec::with_capacity(TEST_SEEDS.len());
                let mut full = Vec::with_capacity(TEST_SEEDS.len());
                for (seed, eval) in cells {
                    disj.push(eval.disjoint_acc);
                    full.push(eval.full_space_acc);
                    audit_total_count += 1;
                    if eval.readout_audit_ok {
                        audit_pass_count += 1;
                    }
                    csv_lines.push(format!(
                        "local-credit-c3-v4.2,{},{},{:.4},{},{},{},{},{:.6},{:.6},{},{}",
                        dynamics.as_str(),
                        arm.as_str(),
                        selected_lr,
                        depth,
                        forward_param_count(depth),
                        arm.extra_feedback_params(depth),
                        seed,
                        eval.disjoint_acc,
                        eval.full_space_acc,
                        eval.n_distinct_states,
                        eval.readout_audit_ok
                    ));
                }
                depth_summaries.push((depth, summarize_seeds(&disj, &full)));
            }

            let d_star = compute_d_star(&depth_summaries);
            let d6 = depth_summaries[V4_2_MAX_DEPTH - 1].1;
            eprintln!(
                "[v4.2/{:16}] {:26} lr={:.3} D*={} D6={:.4} +/- {:.4} (LCB={:.4}, full={:.4})",
                dynamics.as_str(),
                arm.as_str(),
                selected_lr,
                d_star,
                d6.mean,
                d6.sd,
                d6.lcb_95,
                d6.full_space_mean,
            );
            all_runs.push(ArmRun {
                arm,
                dynamics,
                selected_lr,
                val_grid,
                depth_summaries,
                d_star,
                audit_pass_count,
                audit_total_count,
            });
        }
    }

    let mut md = String::new();
    md.push_str("# Protocol v4.2 (`local-credit-c3-v4.2`) — Strict-Local Clipping, Hard k-WTA Sparsity Sweep & Binary-Spike STE Results\n\n");
    md.push_str(&format!(
        "- Frozen `config.json` SHA-256: `{config_sha256}`\n"
    ));
    md.push_str("- Forward architecture: `H = 32`, `beta = 0.5`, strictly matched `P(D) = 2112D + 132` across all arms\n");
    md.push_str("- Strict locality: `dkp-pc-opcond-strict-local` clamps every forward and feedback synapse independently to `[-5.0, 5.0]` with zero `global_norm()` coupling\n");
    md.push_str("- Validation seeds: `9001..=9003`; Fresh test seeds: `101..=112` (`n = 12`, `t_crit = 2.200985`)\n");
    md.push_str("- Splits: strict 75%/25% zero-overlap disjoint splits for `D >= 4`\n");
    md.push_str("- Kill gate: `D* >= 6` (95% LCB >= 0.650) OR `>= 80.0%` chance-to-BPTT gap closed at `D = 6`\n\n");

    md.push_str("## Cross-Dynamics Overview (`D = 6`)\n\n");
    md.push_str("| Dynamics | Active Fraction | Arm | Selected LR | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | Gap Closed @ D=6 | Verdict |\n");
    md.push_str("|---|---:|---|---:|---:|---:|---:|---:|---|\n");
    for &dynamics in &V4_2_DYNAMICS {
        let runs: Vec<&ArmRun> = all_runs.iter().filter(|r| r.dynamics == dynamics).collect();
        let bptt_d6_mean = runs
            .iter()
            .find(|r| r.arm == CreditArm::BpttTerminal)
            .map(|r| r.depth_summaries[V4_2_MAX_DEPTH - 1].1.mean)
            .unwrap_or(1.0);
        let active_frac = match dynamics {
            Dynamics::Smooth => "100.0%",
            Dynamics::HardWtaSte | Dynamics::HardWtaK8Ste => "25.0% (8/32)",
            Dynamics::HardWtaK4Ste => "12.5% (4/32)",
            Dynamics::HardWtaK2Ste => "6.25% (2/32)",
            Dynamics::HardWtaK1Ste => "3.125% (1/32)",
            Dynamics::BinarySpikeSte => "event-driven {0,1}",
        };
        for r in &runs {
            let d6 = r.depth_summaries[V4_2_MAX_DEPTH - 1].1;
            let gap = chance_to_bptt_gap_closed_pct(d6.mean, bptt_d6_mean);
            let verdict = evaluate_kill_gate_verdict_v4_2(r.arm, r.d_star, gap, bptt_d6_mean);
            md.push_str(&format!(
                "| `{}` | {} | `{}` | {:.3} | {} | {:.4} ± {:.4} | {:.4} | {:.1}% | {} |\n",
                dynamics.as_str(),
                active_frac,
                r.arm.as_str(),
                r.selected_lr,
                r.d_star,
                d6.mean,
                d6.sd,
                d6.lcb_95,
                gap,
                verdict
            ));
        }
    }
    md.push('\n');

    for &dynamics in &V4_2_DYNAMICS {
        let runs: Vec<&ArmRun> = all_runs.iter().filter(|r| r.dynamics == dynamics).collect();
        let bptt_d6_mean = runs
            .iter()
            .find(|r| r.arm == CreditArm::BpttTerminal)
            .map(|r| r.depth_summaries[V4_2_MAX_DEPTH - 1].1.mean)
            .unwrap_or(1.0);

        md.push_str(&format!(
            "## Dynamics: `{}` (`D = 1..={}`)\n\n",
            dynamics.as_str(),
            V4_2_MAX_DEPTH
        ));
        md.push_str("### Summary & Kill Gate Verdict\n\n");
        md.push_str("| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |\n");
        md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
        for r in &runs {
            let d6 = r.depth_summaries[V4_2_MAX_DEPTH - 1].1;
            let gap = chance_to_bptt_gap_closed_pct(d6.mean, bptt_d6_mean);
            let verdict = evaluate_kill_gate_verdict_v4_2(r.arm, r.d_star, gap, bptt_d6_mean);
            md.push_str(&format!(
                "| `{}` | {:.3} | {} | {} | {} | {:.4} ± {:.4} | {:.4} | {:.4} | {:.1}% | {}/{} | {} |\n",
                r.arm.as_str(),
                r.selected_lr,
                forward_param_count(6),
                r.arm.extra_feedback_params(6),
                r.d_star,
                d6.mean,
                d6.sd,
                d6.lcb_95,
                d6.full_space_mean,
                gap,
                r.audit_pass_count,
                r.audit_total_count,
                verdict
            ));
        }

        md.push_str("\n### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)\n\n");
        md.push_str("| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |\n");
        md.push_str("|---|---:|---:|---:|---:|---:|\n");
        for r in &runs {
            md.push_str(&format!(
                "| `{}` | {:.4} | {:.4} | {:.4} | {:.4} | {:.3} |\n",
                r.arm.as_str(),
                r.val_grid[0].1,
                r.val_grid[1].1,
                r.val_grid[2].1,
                r.val_grid[3].1,
                r.selected_lr
            ));
        }

        md.push_str(&format!(
            "\n### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..={}`)\n\n",
            V4_2_MAX_DEPTH
        ));
        md.push_str(
            "| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |\n",
        );
        md.push_str("|---:|---:|---|---:|---:|---:|---:|\n");
        for depth in 1..=V4_2_MAX_DEPTH {
            for r in &runs {
                let s = r.depth_summaries[depth - 1].1;
                md.push_str(&format!(
                    "| {} | {} | `{}` | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                    depth,
                    forward_param_count(depth),
                    r.arm.as_str(),
                    s.mean,
                    s.sd,
                    s.lcb_95,
                    s.full_space_mean
                ));
            }
        }
        md.push('\n');
    }

    fs::write(out_dir.join("results.csv"), csv_lines.join("\n") + "\n")
        .expect("write local-credit-c3-v4.2/results.csv");
    fs::write(out_dir.join("RESULTS.md"), md).expect("write local-credit-c3-v4.2/RESULTS.md");
    println!(
        "Wrote local-credit-c3-v4.2/results.csv and RESULTS.md (config SHA-256: {config_sha256})"
    );
}
