//! Class-Incremental Continual Learning Benchmark (Tier 3) — compatibility shim.
//!
//! Canonical multi-domain execution now lives in `binn-suite`
//! (`cargo run --locked --release -p binn-suite -- run --domain continual_learning`).
//! This thin legacy shim preserves the `continual-learning` binary name while
//! auditing its readout through [`binn_lab::guards::ReadoutAudit`] and
//! [`binn_lab::guards::Verdict::evaluate`].

use std::process::ExitCode;

use binn_engine::{DEFAULT_TAU_M, THETA_REST};
use binn_lab::guards::{ReadoutAudit, StimulusProbe, Verdict};
use binn_lab::{freeze_trials, samples_to_dense_temporal_examples, Config};
use binn_learn::{
    random_feedback, train_bptt, train_learned_feedback_adam, SharedTemporalNet,
    DEFAULT_MATCHED_BETA,
};

const EXPERIMENT_NAME: &str = "continual-learning";
const RETENTION_FLOOR: f32 = 0.55;

fn eval_audited(
    model: &SharedTemporalNet,
    examples: &[binn_learn::DenseTemporalExample],
) -> ReadoutAudit {
    let mut preds = Vec::with_capacity(examples.len());
    let mut truths = Vec::with_capacity(examples.len());
    let mut probe = StimulusProbe::new();
    for ex in examples {
        let fwd = model.forward(ex);
        probe.observe_f32(&fwd.final_rates);
        preds.push(fwd.prediction == 1);
        truths.push(ex.label == 1);
    }
    ReadoutAudit::new(&preds, &truths, Some(&probe))
}

fn main() -> ExitCode {
    let n_tasks = 3;
    let hidden = 64;
    let epochs_per_task = 10;
    let master_seed = 0x0071_AC00_001C_00F4_u64;

    println!("========================================================================");
    println!("Continual Learning Advantage Benchmark ({EXPERIMENT_NAME})");
    println!("Tasks={n_tasks}, hidden={hidden}, epochs_per_task={epochs_per_task}");
    println!("========================================================================\n");

    let mut cfg = Config::c1_quick();
    cfg.n_test = 24;
    let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();
    let widths = [hidden];

    let splits: Vec<_> = (0..n_tasks)
        .map(|t| {
            let seed = master_seed ^ ((t as u64 + 1).wrapping_mul(0x1111_0222));
            freeze_trials(&cfg, seed)
        })
        .collect();
    let task_trains: Vec<_> = splits
        .iter()
        .map(|s| samples_to_dense_temporal_examples(&s.train, 2))
        .collect();
    let task_tests: Vec<_> = splits
        .iter()
        .map(|s| samples_to_dense_temporal_examples(&s.test, 2))
        .collect();
    let timesteps = task_trains[0][0].timesteps;

    let mut learned_fb = SharedTemporalNet::new(
        2,
        timesteps,
        2,
        &widths,
        alpha,
        THETA_REST,
        DEFAULT_MATCHED_BETA,
        master_seed,
    );
    let mut fb = random_feedback(&learned_fb, master_seed ^ 0xC2C2_0001);
    let mut bptt = SharedTemporalNet::new(
        2,
        timesteps,
        2,
        &widths,
        alpha,
        THETA_REST,
        DEFAULT_MATCHED_BETA,
        master_seed,
    );

    for (t_idx, train) in task_trains.iter().enumerate() {
        train_learned_feedback_adam(&mut learned_fb, &mut fb, train, epochs_per_task, 0.01);
        train_bptt(&mut bptt, train, epochs_per_task);

        let fb_cur = eval_audited(&learned_fb, &task_tests[t_idx]);
        let bptt_cur = eval_audited(&bptt, &task_tests[t_idx]);
        println!(
            "Task {}: Eval Acc -> LearnedFB={:.4} | BPTT={:.4}",
            t_idx + 1,
            fb_cur.accuracy,
            bptt_cur.accuracy
        );
    }

    let all_tests: Vec<_> = task_tests.into_iter().flatten().collect();
    let fb_audit = eval_audited(&learned_fb, &all_tests);
    let bptt_audit = eval_audited(&bptt, &all_tests);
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
