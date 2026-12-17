//! Class-Incremental Continual Learning Benchmark (Tier 3).
//!
//! Evaluates forward transfer vs catastrophic forgetting rate when tasks are
//! presented sequentially without experience replay memory.
//!
//! Compares:
//! - Online Local Learning (Online Learned B_i Alignment)
//! - Global BPTT without Replay Memory

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::{
    freeze_trials, print_ungated_log_banner, samples_to_gradient_examples, Config, SeedMetricLog,
    SeedMetricRecord, C1_PROTOCOL_VERSION,
};
use binn_learn::{MatchedGradient, MatchedRlLearnedFb, DEFAULT_MATCHED_BETA};

const EXPERIMENT_NAME: &str = "continual-learning";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let log_jsonl = args
        .windows(2)
        .find(|pair| pair[0] == "--log-jsonl")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| PathBuf::from("results/continual_learning.jsonl"));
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
    let cfg_hash = cfg.hash_string();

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

    let mut fb_initial_acc = vec![0.0f32; n_tasks];
    let mut bptt_initial_acc = vec![0.0f32; n_tasks];
    let mut fb_final_retention = vec![0.0f32; n_tasks];
    let mut bptt_final_retention = vec![0.0f32; n_tasks];

    for t_idx in 0..n_tasks {
        let train_data = samples_to_gradient_examples(&splits[t_idx].train);
        let test_data = samples_to_gradient_examples(&splits[t_idx].test);

        let r_fb = learned_fb.train_and_evaluate(epochs_per_task, &train_data, &test_data);
        let r_bptt = bptt.train_and_evaluate(epochs_per_task, &train_data, &test_data);
        fb_initial_acc[t_idx] = r_fb.accuracy;
        bptt_initial_acc[t_idx] = r_bptt.accuracy;

        println!(
            "Task {}: Train Acc -> LearnedFB={:.4} | BPTT={:.4}",
            t_idx + 1,
            r_fb.accuracy,
            r_bptt.accuracy
        );

        // Evaluate retention on previous tasks
        for (prev_t, split) in splits.iter().enumerate().take(t_idx + 1) {
            let prev_test = samples_to_gradient_examples(&split.test);
            let acc_fb = learned_fb.evaluate(&prev_test);
            let acc_bptt = bptt.evaluate(&prev_test);
            if t_idx + 1 == n_tasks {
                fb_final_retention[prev_t] = acc_fb;
                bptt_final_retention[prev_t] = acc_bptt;
            }
            println!(
                "   -> Retention on Task {}: LearnedFB={:.4} | BPTT={:.4}",
                prev_t + 1,
                acc_fb,
                acc_bptt
            );
        }
    }

    let fb_mean_retention: f64 = fb_final_retention
        .iter()
        .map(|&v| f64::from(v))
        .sum::<f64>()
        / n_tasks as f64;
    let bptt_mean_retention: f64 = bptt_final_retention
        .iter()
        .map(|&v| f64::from(v))
        .sum::<f64>()
        / n_tasks as f64;
    let fb_forgetting: f64 = fb_initial_acc[..n_tasks - 1]
        .iter()
        .zip(&fb_final_retention[..n_tasks - 1])
        .map(|(&init, &fin)| f64::from(init - fin))
        .sum::<f64>()
        / (n_tasks - 1) as f64;
    let bptt_forgetting: f64 = bptt_initial_acc[..n_tasks - 1]
        .iter()
        .zip(&bptt_final_retention[..n_tasks - 1])
        .map(|(&init, &fin)| f64::from(init - fin))
        .sum::<f64>()
        / (n_tasks - 1) as f64;

    let mut metric_log = SeedMetricLog::new();
    metric_log.push(
        SeedMetricRecord::new(
            EXPERIMENT_NAME,
            &cfg_hash,
            C1_PROTOCOL_VERSION,
            master_seed,
            master_seed,
            "learned-fb",
        )
        .with_metric("accuracy", fb_mean_retention)
        .with_metric("retention", fb_mean_retention)
        .with_metric("forgetting", fb_forgetting),
    );
    metric_log.push(
        SeedMetricRecord::new(
            EXPERIMENT_NAME,
            &cfg_hash,
            C1_PROTOCOL_VERSION,
            master_seed,
            master_seed,
            "bptt",
        )
        .with_metric("accuracy", bptt_mean_retention)
        .with_metric("retention", bptt_mean_retention)
        .with_metric("forgetting", bptt_forgetting),
    );
    if let Err(err) = metric_log.write_jsonl(&log_jsonl) {
        eprintln!("failed to write {}: {err}", log_jsonl.display());
        return ExitCode::from(1);
    }
    print_ungated_log_banner(EXPERIMENT_NAME, &log_jsonl);

    println!("\nContinual Learning Evaluation Complete.");
    ExitCode::SUCCESS
}
