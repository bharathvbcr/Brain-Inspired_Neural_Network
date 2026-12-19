//! Protocol v4 (`local-credit-c3-v4`) reproducible C3 non-abelian D4 benchmark binary.
//!
//! Runs the 4-point LR grid `{0.005, 0.015, 0.05, 0.15}` on 3 disjoint validation seeds
//! (`9001..=9003`), evaluates once on 12 fresh test seeds (`101..=112`), and writes
//! `local-credit-c3-v4/results.csv` and `local-credit-c3-v4/RESULTS.md`.

use std::fs;
use std::path::PathBuf;

use rayon::prelude::*;

use binn_lab::guards::{Degeneracy, ReadoutAudit};
use binn_lab::local_credit_c3::{
    chance_to_bptt_gap_closed_pct, compute_d_star, evaluate_kill_gate_verdict, forward_param_count,
    sha256_hex, summarize_seeds, train_and_eval_cell, CreditArm, DepthSummary, Dynamics,
    TrainBudget, LR_GRID, TEST_SEEDS, V4_ARMS, V4_REFERENCE_SHA256, VAL_SEEDS,
};

struct ArmRun {
    arm: CreditArm,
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
    let out_dir = PathBuf::from("local-credit-c3-v4");
    let config_path = out_dir.join("config.json");
    let config_bytes = fs::read(&config_path).expect("read local-credit-c3-v4/config.json");
    let config_sha256 = sha256_hex(&config_bytes);
    let dynamics = Dynamics::Smooth;
    let budget = TrainBudget::protocol_default();
    let max_d = dynamics.max_depth();

    // Ensure ReadoutAudit / Degeneracy types are actively linked for audit coverage.
    let _sanity_audit = ReadoutAudit::new(&[true, false], &[true, false], None);
    let _sanity_deg_check = _sanity_audit
        .defects
        .iter()
        .any(|d| matches!(d, Degeneracy::ConstantPrediction));

    let mut arm_runs = Vec::with_capacity(V4_ARMS.len());
    let mut csv_lines = vec![
        "protocol,dynamics,arm,selected_lr,depth,forward_params,extra_feedback_params,seed,disjoint_acc,full_space_acc,distinct_states,readout_audit_ok".to_string(),
    ];

    for &arm in &V4_ARMS {
        let (selected_lr, val_grid) = select_lr(arm, dynamics, budget);
        let mut depth_summaries = Vec::with_capacity(max_d);
        let mut audit_pass_count = 0usize;
        let mut audit_total_count = 0usize;

        for depth in 1..=max_d {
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
                    "local-credit-c3-v4,{},{},{:.4},{},{},{},{},{:.6},{:.6},{},{}",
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
        eprintln!(
            "[v4] {:18} lr={:.3} D*={} D6={:.4} (full={:.4})",
            arm.as_str(),
            selected_lr,
            d_star,
            depth_summaries[5].1.mean,
            depth_summaries[5].1.full_space_mean,
        );
        arm_runs.push(ArmRun {
            arm,
            selected_lr,
            val_grid,
            depth_summaries,
            d_star,
            audit_pass_count,
            audit_total_count,
        });
    }

    let bptt_d6_mean = arm_runs
        .iter()
        .find(|r| r.arm == CreditArm::BpttTerminal)
        .map(|r| r.depth_summaries[5].1.mean)
        .unwrap_or(1.0);

    let mut md = String::new();
    md.push_str("# Protocol v4 (`local-credit-c3-v4`) — C3 Non-Abelian D4 Results\n\n");
    md.push_str(&format!(
        "- Reference preregistration SHA-256: `{V4_REFERENCE_SHA256}`\n"
    ));
    md.push_str(&format!(
        "- Archived `config.json` SHA-256: `{config_sha256}`\n"
    ));
    md.push_str(
        "- Dynamics: `smooth` (`D = 1..=8`, `H = 32`, `beta = 0.5`, `P(D) = 2112D + 132`)\n",
    );
    md.push_str("- Validation seeds: `9001..=9003`; Fresh test seeds: `101..=112` (`n = 12`, `t_crit = 2.200985`)\n");
    md.push_str("- Splits: strict 75%/25% zero-overlap disjoint splits for `D >= 4`\n\n");

    md.push_str("## Summary & Kill Gate Verdict (`D* >= 6` or `>= 80%` chance-to-BPTT gap closed at `D = 6`)\n\n");
    md.push_str("| Arm | Selected LR | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for r in &arm_runs {
        let d6 = r.depth_summaries[5].1;
        let gap = chance_to_bptt_gap_closed_pct(d6.mean, bptt_d6_mean);
        let verdict = evaluate_kill_gate_verdict(r.arm, r.d_star, gap);
        md.push_str(&format!(
            "| `{}` | {:.3} | {} | {} | {:.4} ± {:.4} | {:.4} | {:.4} | {:.1}% | {}/{} | {} |\n",
            r.arm.as_str(),
            r.selected_lr,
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

    md.push_str("\n## Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)\n\n");
    md.push_str("| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|\n");
    for r in &arm_runs {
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

    md.push_str("\n## Disjoint Held-Out Accuracy & 95% LCB by Depth (`D = 1..=8`)\n\n");
    md.push_str(
        "| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |\n",
    );
    md.push_str("|---:|---:|---|---:|---:|---:|---:|\n");
    for depth in 1..=max_d {
        for r in &arm_runs {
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

    fs::write(out_dir.join("results.csv"), csv_lines.join("\n") + "\n")
        .expect("write local-credit-c3-v4/results.csv");
    fs::write(out_dir.join("RESULTS.md"), md).expect("write local-credit-c3-v4/RESULTS.md");
    println!(
        "Wrote local-credit-c3-v4/results.csv and RESULTS.md (config SHA-256: {config_sha256})"
    );
}
