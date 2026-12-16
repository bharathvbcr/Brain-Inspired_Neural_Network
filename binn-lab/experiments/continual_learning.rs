//! Class-Incremental Continual Learning Benchmark (Tier 3) — compatibility shim.
//!
//! Canonical multi-domain execution now lives in `binn-suite`
//! (`cargo run --locked --release -p binn-suite -- run --domain continual_learning`).
//! This legacy shim preserves the `continual-learning` binary name and its
//! matched feedforward arm/ceiling construction (`MatchedRlLearnedFb` vs
//! `MatchedGradient::new_feedforward`), while auditing its readout through
//! [`binn_lab::guards::ReadoutAudit`] and [`binn_lab::guards::Verdict::evaluate`].

use std::process::ExitCode;

use binn_lab::guards::{ReadoutAudit, StimulusProbe, Verdict};
use binn_lab::{freeze_trials, samples_to_gradient_examples, Config};
use binn_learn::{MatchedGradient, MatchedRlLearnedFb, DEFAULT_MATCHED_BETA};

const EXPERIMENT_NAME: &str = "continual-learning";
const RETENTION_FLOOR: f32 = 0.55;

fn audit_predictions(preds: &[bool], truths: &[bool], rates: &[Vec<f32>]) -> ReadoutAudit {
    let mut probe = StimulusProbe::new();
    for r in rates {
        probe.observe_f32(r);
    }
    ReadoutAudit::new(preds, truths, Some(&probe))
}

fn main() -> ExitCode {
    let n_tasks = 3;
    let hidden = 256;
    let epochs_per_task = 40;
    let master_seed = 0x0071_AC00_001C_00F4_u64;

    println!("========================================================================");
    println!("Continual Learning Advantage Benchmark ({EXPERIMENT_NAME})");
    println!("Tasks={n_tasks}, hidden={hidden}, epochs_per_task={epochs_per_task}");
    println!("========================================================================\n");

    let mut cfg = Config::c1_default();
    cfg.n_hidden = hidden;

    let splits: Vec<_> = (0..n_tasks)
        .map(|t| {
            let seed = master_seed ^ (t as u64 * 0x1111_0222);
            freeze_trials(&cfg, seed)
        })
        .collect();

    let mut learned_fb =
        MatchedRlLearnedFb::new(hidden, 0.05, 0.0, 0.01, DEFAULT_MATCHED_BETA, master_seed);
    let mut bptt =
        MatchedGradient::new_feedforward(hidden, 0.05, DEFAULT_MATCHED_BETA, master_seed);

    for (t_idx, current_split) in splits.iter().enumerate() {
        let train_data = samples_to_gradient_examples(&current_split.train);
        let test_data = samples_to_gradient_examples(&current_split.test);

        let r_fb = learned_fb.train_and_evaluate(epochs_per_task, &train_data, &test_data);
        let r_bptt = bptt.train_and_evaluate(epochs_per_task, &train_data, &test_data);

        println!(
            "Task {}: Train Acc -> LearnedFB={:.4} | BPTT={:.4}",
            t_idx + 1,
            r_fb.accuracy,
            r_bptt.accuracy
        );

        // Evaluate retention on previous tasks
        for (prev_t, split) in splits.iter().enumerate().take(t_idx + 1) {
            let prev_test = samples_to_gradient_examples(&split.test);
            let (fb_p, fb_t, fb_r) = learned_fb.evaluate_predictions(&prev_test);
            let (bp_p, bp_t, bp_r) = bptt.evaluate_predictions(&prev_test);
            let fb_audit = audit_predictions(&fb_p, &fb_t, &fb_r);
            let bp_audit = audit_predictions(&bp_p, &bp_t, &bp_r);
            println!(
                "   -> Retention on Task {}: LearnedFB={:.4} | BPTT={:.4}",
                prev_t + 1,
                fb_audit.accuracy,
                bp_audit.accuracy
            );
        }
    }

    let all_tests: Vec<_> = splits
        .iter()
        .flat_map(|s| samples_to_gradient_examples(&s.test))
        .collect();
    let (fb_p, fb_t, fb_r) = learned_fb.evaluate_predictions(&all_tests);
    let (bp_p, bp_t, bp_r) = bptt.evaluate_predictions(&all_tests);
    let fb_audit = audit_predictions(&fb_p, &fb_t, &fb_r);
    let bptt_audit = audit_predictions(&bp_p, &bp_t, &bp_r);
    let fb_verdict = Verdict::evaluate(&fb_audit, RETENTION_FLOOR, true);
    let bptt_verdict = Verdict::evaluate(&bptt_audit, RETENTION_FLOOR, true);

    println!("\nPooled Retention Audit (n={}):", all_tests.len());
    println!("  LearnedFB: {fb_audit} -> verdict={}", fb_verdict.label());
    println!(
        "  BPTT:      {bptt_audit} -> verdict={}",
        bptt_verdict.label()
    );
    println!("\nContinual Learning Evaluation Complete.");
    ExitCode::SUCCESS
}
