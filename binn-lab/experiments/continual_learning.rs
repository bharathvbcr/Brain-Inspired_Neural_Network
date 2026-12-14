//! Class-Incremental Continual Learning Benchmark (Tier 3).
//!
//! Delegates to [`NeuromorphicContinualBenchmark`] (default: Split-N-MNIST fixture)
//! and evaluates parameter-matched continual backprop baselines (EWC, SI, MAS,
//! reservoir ER, DER++) on identical task-free streams with `activity_sparsity`
//! logging (GC7).

use std::process::ExitCode;

use binn_data::{ContinualTrack, NeuromorphicContinualBenchmark};
use binn_learn::{
    ContinualDerPpBaseline, ContinualErBaseline, ContinualEwcBaseline, ContinualLifConfig,
    ContinualMasBaseline, ContinualSiBaseline, MatchedForward, DEFAULT_MATCHED_BETA,
};

const EXPERIMENT_NAME: &str = "continual-learning";

fn main() -> ExitCode {
    let master_seed = 0x0071_AC00_001C_00F4_u64;
    let hidden = 32usize;
    let replay_cap = 32usize;

    let bm_meta =
        NeuromorphicContinualBenchmark::open(ContinualTrack::SplitNmnist, None, None, master_seed);
    let n_in = bm_meta.n_in();
    let n_classes = bm_meta.n_classes();
    let n_phases = bm_meta.n_phases();

    println!("========================================================================");
    println!("Continual Learning Benchmark ({EXPERIMENT_NAME})");
    println!(
        "Track={} (modality={}, tasks={}, classes={}, n_in={}, fixture={})",
        bm_meta.track().as_str(),
        bm_meta.modality().as_str(),
        n_phases,
        n_classes,
        n_in,
        bm_meta.is_fixture()
    );
    println!("dataset_cache_hash={}", bm_meta.dataset_cache_hash());
    println!("========================================================================\n");

    let cfg = ContinualLifConfig {
        n_in,
        n_hidden: hidden,
        n_classes,
        forward: MatchedForward::Recurrent,
        beta: DEFAULT_MATCHED_BETA,
        lr: 0.04,
        seed: master_seed,
    };

    let mut ewc = ContinualEwcBaseline::new(cfg, 10.0);
    let mut si = ContinualSiBaseline::new(cfg, 1.0, 0.1);
    let mut mas = ContinualMasBaseline::new(cfg, 1.0);
    let mut er = ContinualErBaseline::new_er(cfg, replay_cap, 4);
    let mut der = ContinualDerPpBaseline::new_der_pp(cfg, replay_cap, 4, 0.5, 0.5);

    let mut bm =
        NeuromorphicContinualBenchmark::open(ContinualTrack::SplitNmnist, None, None, master_seed);

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            ewc.observe(&ex.frames, ex.t, ex.label);
            si.observe(&ex.frames, ex.t, ex.label);
            mas.observe(&ex.frames, ex.t, ex.label);
            er.observe(&ex.frames, ex.t, ex.label);
            der.observe(&ex.frames, ex.t, ex.label);
        }
        let labeled: Vec<_> = batch
            .iter()
            .map(|e| (e.frames.as_slice(), e.t, e.label))
            .collect();
        let unlabeled: Vec<_> = batch.iter().map(|e| (e.frames.as_slice(), e.t)).collect();
        ewc.consolidate_task(&labeled);
        si.consolidate_task();
        mas.consolidate_task(&unlabeled);

        let probe = bm.probe_phase(phase);
        let probe_refs: Vec<_> = probe
            .iter()
            .map(|e| (e.frames.as_slice(), e.t, e.label))
            .collect();
        println!(
            "Task {}: EWC={:.4} | SI={:.4} | MAS={:.4} | ER={:.4} | DER++={:.4}",
            phase + 1,
            ewc.evaluate_with_sparsity(&probe_refs).0,
            si.evaluate_with_sparsity(&probe_refs).0,
            mas.evaluate_with_sparsity(&probe_refs).0,
            er.evaluate_with_sparsity(&probe_refs).0,
            der.evaluate_with_sparsity(&probe_refs).0,
        );
        if !bm.advance_phase() {
            break;
        }
    }

    println!(
        "\nFinal activity_sparsity: EWC={:.4} SI={:.4} MAS={:.4} ER={:.4} DER++={:.4} (n_params={})",
        ewc.mean_activity_sparsity(),
        si.mean_activity_sparsity(),
        mas.mean_activity_sparsity(),
        er.mean_activity_sparsity(),
        der.mean_activity_sparsity(),
        ewc.n_params()
    );
    println!("Continual Learning Evaluation Complete.");
    ExitCode::SUCCESS
}
