//! U21-U23 exploratory extension harness.
//!
//! Produces separate result notes for consolidation, pruning, and resting-state
//! dynamics while preserving the protocol-v2 G2 FAIL.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use binn_core::{Csr, Rng};
use binn_data::{ClassIncConfig, ClassIncrementalStream, Metrics};
use binn_engine::{
    characterize, matched_null, simulate_resting, Engine, RestingConfig, RestingNull, RestingRaster,
};
use binn_lab::mean;
use binn_learn::{
    prune, replay_schedule, ConsolidationBudget, ConsolidationMode, ExactReplayBuffer,
    GenerativeReplay, PostSynapticCredit, PruningStrategy, ReplayItem, ReplaySource,
    SleepConsolidationLearner, ThreeFactor,
};

const G2_HASH: &str = "c1-118207fbc3eaba53";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let enabled = args.iter().any(|arg| arg == "--enable-extensions")
        || env::var("BINN_OVERRIDE_G2_FOR")
            .map(|v| {
                v.split(',').any(|part| {
                    matches!(
                        part.trim().to_ascii_lowercase().as_str(),
                        "u21" | "u22" | "u23" | "extensions" | "all"
                    )
                })
            })
            .unwrap_or(false);
    if !enabled {
        eprintln!("U21-U23 require --enable-extensions (post-G2 exploratory override)");
        return ExitCode::from(2);
    }
    let quick = args.iter().any(|arg| arg == "--quick");
    let out_dir = args
        .windows(2)
        .find(|pair| pair[0] == "--out-dir")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| PathBuf::from("results"));
    if let Err(error) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create {}: {error}", out_dir.display());
        return ExitCode::from(1);
    }
    let suffix = if quick { "_quick" } else { "" };
    let outputs = [
        (
            out_dir.join(format!("u21_consolidation{suffix}.md")),
            consolidation_note(quick),
        ),
        (
            out_dir.join(format!("u22_pruning{suffix}.md")),
            pruning_note(quick),
        ),
        (
            out_dir.join(format!("u23_resting{suffix}.md")),
            resting_note(quick),
        ),
    ];
    for (path, note) in outputs {
        if let Err(error) = write_note(&path, &note) {
            eprintln!("failed to write {}: {error}", path.display());
            return ExitCode::from(1);
        }
        println!("results note: {}", path.display());
    }
    ExitCode::SUCCESS
}

fn write_note(path: &Path, note: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, note)
}

#[derive(Clone)]
struct LocalLearner {
    n_classes: usize,
    n_features: usize,
    weights: Vec<f32>,
    eta: f32,
}

impl LocalLearner {
    fn new(n_classes: usize, n_features: usize) -> Self {
        Self {
            n_classes,
            n_features,
            weights: vec![0.0; n_classes * n_features],
            eta: 0.2,
        }
    }

    fn predict(&self, features: &[f32]) -> u32 {
        (0..self.n_classes)
            .max_by(|&a, &b| {
                self.score(a, features)
                    .partial_cmp(&self.score(b, features))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0) as u32
    }

    fn score(&self, class: usize, features: &[f32]) -> f32 {
        (0..self.n_features)
            .map(|i| self.weights[class * self.n_features + i] * features[i])
            .sum()
    }

    fn observe(&mut self, item: &ReplayItem, use_label: bool) {
        let class = if use_label {
            item.label as usize
        } else {
            self.predict(&item.features) as usize
        };
        for weight in &mut self.weights {
            *weight *= 0.999;
        }
        for (i, &feature) in item.features.iter().enumerate() {
            let index = class * self.n_features + i;
            self.weights[index] += self.eta * feature;
        }
        // Shared per-feature capacity creates measurable class interference.
        for feature in 0..self.n_features {
            let norm: f32 = (0..self.n_classes)
                .map(|class| self.weights[class * self.n_features + feature].abs())
                .sum();
            if norm > 1.0 {
                for class in 0..self.n_classes {
                    self.weights[class * self.n_features + feature] /= norm;
                }
            }
        }
    }

    fn accuracy(&self, items: &[ReplayItem]) -> f32 {
        if items.is_empty() {
            return 0.0;
        }
        items
            .iter()
            .filter(|item| self.predict(&item.features) == item.label)
            .count() as f32
            / items.len() as f32
    }
}

fn consolidation_note(quick: bool) -> String {
    let seeds = if quick { 3 } else { 10 };
    let mut mode_forgetting = Vec::new();
    let mut mode_accuracy = Vec::new();
    let modes = [
        ConsolidationMode::NoSleep,
        ConsolidationMode::ExactReplay,
        ConsolidationMode::GenerativeReplay,
        ConsolidationMode::OfflineLocal,
        ConsolidationMode::SleepProvenance,
    ];
    for mode in modes {
        let mut forgettings = Vec::new();
        let mut accuracies = Vec::new();
        for seed_index in 0..seeds {
            let stream_config = if quick {
                ClassIncConfig::quick(0x2100 + seed_index as u64)
            } else {
                ClassIncConfig::scientific(0x2100 + seed_index as u64)
            };
            let n_classes = stream_config.n_classes;
            let n_features = stream_config.n_features;
            let budget = ConsolidationBudget {
                max_items: if quick { 24 } else { 64 },
                offline_updates: if quick { 24 } else { 64 },
            };
            let mut stream = ClassIncrementalStream::new(stream_config);
            let mut learner = LocalLearner::new(n_classes, n_features);
            let mut sleep_learner = SleepConsolidationLearner::new(n_classes, n_features);
            let mut exact = ExactReplayBuffer::new(budget.max_items);
            let mut generator = GenerativeReplay::new();
            let mut learned_accuracy = vec![0.0; n_classes];
            while !stream.exhausted() {
                let class = stream.phase();
                for example in stream.drain_phase_train() {
                    let item = ReplayItem {
                        features: example.flat_features(),
                        label: example.label,
                        source: ReplaySource::Train,
                    };
                    if mode == ConsolidationMode::SleepProvenance {
                        sleep_learner.observe_wake(&item);
                    } else {
                        learner.observe(&item, true);
                    }
                    exact.observe(item.clone());
                    generator.observe(&item);
                }
                let probe = probe_items(&stream, class as u32);
                learned_accuracy[class] = if mode == ConsolidationMode::SleepProvenance {
                    sleep_learner.accuracy(&probe)
                } else {
                    learner.accuracy(&probe)
                };
                let replays =
                    replay_schedule(mode, &exact, &generator, budget, 0x51EE_0000 + class as u64);
                if mode == ConsolidationMode::SleepProvenance {
                    sleep_learner.consolidate_sleep(&replays);
                } else {
                    for replay in replays {
                        learner.observe(&replay, mode != ConsolidationMode::OfflineLocal);
                    }
                }
                if !stream.advance_phase() {
                    break;
                }
            }
            let mut final_acc = Vec::new();
            let mut forgetting = Vec::new();
            for (class, &initial_accuracy) in learned_accuracy.iter().enumerate() {
                let probes = probe_items(&stream, class as u32);
                let accuracy = if mode == ConsolidationMode::SleepProvenance {
                    sleep_learner.accuracy(&probes)
                } else {
                    learner.accuracy(&probes)
                };
                final_acc.push(accuracy);
                forgetting
                    .push(Metrics::forgetting(initial_accuracy as f64, accuracy as f64) as f32);
            }
            accuracies.push(mean(&final_acc));
            forgettings.push(mean(&forgetting));
        }
        mode_accuracy.push((mode, mean(&accuracies)));
        mode_forgetting.push((mode, mean(&forgettings)));
    }
    let mut table = String::new();
    for (mode, forgetting) in &mode_forgetting {
        let accuracy = mode_accuracy
            .iter()
            .find(|(candidate, _)| candidate == mode)
            .map(|(_, value)| *value)
            .unwrap_or(0.0);
        table.push_str(&format!(
            "| {} | {:.4} | {:.4} |\n",
            mode.as_str(),
            forgetting,
            accuracy
        ));
    }
    format!(
        "# U21 — offline consolidation / replay\n\n\
         **Exploratory post-G2 override.** `{G2_HASH}` remains a FAIL.\n\n\
         - schedule: {}\n- seeds: {seeds}\n\
         - exact and generated arms use the same replay/update budget\n\
         - test examples are rejected by replay storage and generation\n\n\
         | arm | mean forgetting | final mean accuracy |\n|---|---:|---:|\n{table}\n\
         `offline-local-consolidation` and `sleep-provenance-consolidation` drop replay \
         labels and reinforce the locally predicted assembly (`sleep-provenance-consolidation` \
         adds decoupled coordinate-wise erase/write gating, homeostatic dormancy renewal, \
         and bipartite episodic provenance); the other replay arms disclose supervised \
         labels. The comparison identifies whether offline local consolidation \
         adds value beyond matched replay without changing the C1 decision.\n",
        if quick { "PILOT" } else { "scientific" }
    )
}

fn probe_items(stream: &ClassIncrementalStream, class: u32) -> Vec<ReplayItem> {
    stream
        .probe_class(class)
        .into_iter()
        .map(|example| ReplayItem {
            features: example.flat_features(),
            label: example.label,
            source: ReplaySource::Test,
        })
        .collect()
}

const U22_N_FEATURES: usize = 16;
const U22_N_CLASSES: usize = 4;
const U22_N_CELLS: usize = U22_N_FEATURES + U22_N_CLASSES;
const U22_TAU_E: f32 = 40.0;

fn pruning_note(quick: bool) -> String {
    let strategies = [
        PruningStrategy::Magnitude,
        PruningStrategy::Age,
        PruningStrategy::Eligibility,
        PruningStrategy::Random,
    ];
    let train_trials = if quick { 60 } else { 180 };
    let recover_trials = if quick { 40 } else { 120 };
    let eval_trials = if quick { 80 } else { 200 };

    let mut rows = String::new();
    for strategy in strategies {
        let mut engine = build_spiking_u22_engine(0x2200);
        let mut learner = ThreeFactor::new(0.05, 0.005, U22_TAU_E);

        // Stage 1: train classes 0 & 1 earlier, then classes 2 & 3 later so
        // synapse recency and lazily decayed eligibility diverge across classes.
        let mut total_spikes = 0u64;
        let mut total_cell_ticks = 0u64;
        let (sp1, ct1) =
            train_spiking_classifier(&mut engine, &mut learner, train_trials / 2, 0x2201, &[0, 1]);
        let (sp2, ct2) = train_spiking_classifier(
            &mut engine,
            &mut learner,
            train_trials - train_trials / 2,
            0x2205,
            &[2, 3],
        );
        total_spikes += sp1 + sp2;
        total_cell_ticks += ct1 + ct2;

        let (before, sp_b, ct_b) =
            spiking_accuracy_classes(&engine, eval_trials, 0x2206, &[0, 1, 2, 3]);
        total_spikes += sp_b;
        total_cell_ticks += ct_b;

        let report = prune(&mut engine, strategy, 0.5, 0x2202, Some(learner.tau_e));
        assert_eq!(engine.conn.nnz(), report.active_after);
        assert_eq!(engine.conn_rev.nnz(), report.active_after);

        let (after, sp_a, ct_a) =
            spiking_accuracy_classes(&engine, eval_trials, 0x2206, &[0, 1, 2, 3]);
        total_spikes += sp_a;
        total_cell_ticks += ct_a;

        // Recovery runs ThreeFactor on the compacted topology; pruned edges cannot regrow.
        let (sp_r, ct_r) = train_spiking_classifier(
            &mut engine,
            &mut learner,
            recover_trials,
            0x2203,
            &[0, 1, 2, 3],
        );
        assert_eq!(engine.conn.nnz(), report.active_after);
        assert_eq!(engine.conn_rev.nnz(), report.active_after);
        total_spikes += sp_r;
        total_cell_ticks += ct_r;

        let (recovered, sp_rec, ct_rec) =
            spiking_accuracy_classes(&engine, eval_trials, 0x2206, &[0, 1, 2, 3]);
        let (old_after_recovery, sp_old, ct_old) =
            spiking_accuracy_classes(&engine, eval_trials, 0x2204, &[0, 1]);
        total_spikes += sp_rec + sp_old;
        total_cell_ticks += ct_rec + ct_old;

        let activity_sparsity = if total_cell_ticks == 0 {
            1.0
        } else {
            (1.0 - (total_spikes as f64 / total_cell_ticks as f64)).clamp(0.0, 1.0) as f32
        };

        rows.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {:.3} | {:.4} |\n",
            strategy.as_str(),
            before,
            after,
            recovered,
            old_after_recovery,
            engine.conn.nnz(),
            report.realized_sparsity,
            activity_sparsity,
        ));
    }
    format!(
        "# U22 — active forgetting / synaptic pruning\n\n\
         **Exploratory post-G2 override.** `{G2_HASH}` remains a FAIL.\n\n\
         - schedule: {}\n- matched target sparsity: 0.50\n\
         - spiking `Engine` + `ThreeFactor` plasticity (`tau_e = {:.1}`), ChaCha12 seeded (GC3)\n\
         - pruning compacts CSR and CSC topology so pruned edges cannot regrow during recovery\n\n\
         | rule | accuracy before | after prune | after recovery | old-class retention | compacted nnz | realized sparsity | activity sparsity |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|\n{rows}\n\
         Magnitude, age, eligibility (decayed to `engine.time()`), and random pruning \
         receive the exact same edge budget on the compacted CSR/CSC topology. The table \
         exposes recovery, interference on old classes, compacted edge count, and \
         activity sparsity (GC7); no rule is selected post hoc.\n",
        if quick { "PILOT" } else { "scientific" },
        U22_TAU_E,
    )
}

fn build_spiking_u22_engine(seed: u64) -> Engine {
    let rows: Vec<Vec<u32>> = (0..U22_N_CELLS)
        .map(|pre| {
            if pre < U22_N_FEATURES {
                (U22_N_FEATURES..U22_N_CELLS)
                    .map(|post| post as u32)
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let conn = Csr::from_adjacency(&rows);
    let mut rng = Rng::new(seed);
    let mut weights = Vec::with_capacity(conn.nnz());
    for _ in 0..conn.nnz() {
        weights.push(0.15 + rng.next_f32() * 0.15);
    }
    let mut engine = Engine::with_cells(U22_N_CELLS);
    engine.set_connectivity(conn, weights);
    engine
}

fn draw_classification(rng: &mut Rng, label: usize) -> Vec<f32> {
    (0..U22_N_FEATURES)
        .map(|feature| {
            let prototype = if feature % U22_N_CLASSES == label {
                0.85
            } else {
                0.15
            };
            (0.75 * prototype + 0.25 * rng.next_f32()).clamp(0.0, 1.0)
        })
        .collect()
}

fn csr_class_scores(engine: &Engine, features: &[f32]) -> [f32; U22_N_CLASSES] {
    let mut scores = [0.0f32; U22_N_CLASSES];
    for (feature, &val) in features.iter().enumerate().take(U22_N_FEATURES) {
        let start = engine.conn.row_ptr[feature] as usize;
        let end = engine.conn.row_ptr[feature + 1] as usize;
        for edge in start..end {
            let post = engine.conn.col[edge] as usize;
            if (U22_N_FEATURES..U22_N_CELLS).contains(&post) {
                scores[post - U22_N_FEATURES] += engine.edge_w[edge] * val;
            }
        }
    }
    scores
}

fn run_spiking_trial(engine: &mut Engine, features: &[f32], t0: u64) -> (usize, u64) {
    for (feature, &val) in features.iter().enumerate().take(U22_N_FEATURES) {
        if val >= 0.45 {
            let offset = if val >= 0.72 { 1 } else { 3 };
            engine.force_spike(feature as u32, t0 + offset);
        }
    }
    let produced = engine.step_until(t0 + 6);
    let mut class_spikes = [0u32; U22_N_CLASSES];
    for sp in produced.as_slice() {
        let cell = sp.cell as usize;
        if (U22_N_FEATURES..U22_N_CELLS).contains(&cell) {
            class_spikes[cell - U22_N_FEATURES] += 1;
        }
    }
    let fallback_scores = csr_class_scores(engine, features);
    let pred = (0..U22_N_CLASSES)
        .max_by(|&a, &b| {
            class_spikes[a]
                .cmp(&class_spikes[b])
                .then_with(|| {
                    engine
                        .cell((U22_N_FEATURES + a) as u32)
                        .v
                        .partial_cmp(&engine.cell((U22_N_FEATURES + b) as u32).v)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    fallback_scores[a]
                        .partial_cmp(&fallback_scores[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.cmp(&a))
        })
        .unwrap_or(0);
    (pred, produced.len() as u64)
}

fn train_spiking_classifier(
    engine: &mut Engine,
    learner: &mut ThreeFactor,
    n_trials: usize,
    seed: u64,
    classes: &[usize],
) -> (u64, u64) {
    let mut rng = Rng::new(seed);
    let mut total_spikes = 0u64;
    let mut total_cell_ticks = 0u64;
    for i in 0..n_trials {
        let label = classes[i % classes.len()];
        let features = draw_classification(&mut rng, label);
        let t0 = engine.time() + 1;
        let (pred, fwd_spikes) = run_spiking_trial(engine, &features, t0);
        // Teacher spike on the target class cell drives pre-before-post STDP.
        engine.force_spike((U22_N_FEATURES + label) as u32, t0 + 7);
        let teach_log = engine.step_until(t0 + 10);
        total_spikes += fwd_spikes + teach_log.len() as u64;
        total_cell_ticks += (U22_N_CELLS as u64) * 10;

        let mut credit = PostSynapticCredit::zeros(U22_N_CELLS);
        credit.set((U22_N_FEATURES + label) as u32, 1.0);
        if pred != label {
            credit.set((U22_N_FEATURES + pred) as u32, -0.6);
        }
        let _ = learner.update_with_credit_counted(engine, &credit);

        // Allow membrane voltages to relax before the next trial while advancing time.
        let rest_log = engine.step_until(t0 + 16);
        total_spikes += rest_log.len() as u64;
        total_cell_ticks += (U22_N_CELLS as u64) * 6;
    }
    (total_spikes, total_cell_ticks)
}

fn spiking_accuracy_classes(
    engine: &Engine,
    n: usize,
    seed: u64,
    classes: &[usize],
) -> (f32, u64, u64) {
    let mut eval = Engine::with_cells(engine.num_cells());
    eval.set_connectivity(engine.conn.clone(), engine.edge_w.clone());
    let mut rng = Rng::new(seed);
    let mut correct = 0usize;
    let mut total_spikes = 0u64;
    let mut total_cell_ticks = 0u64;
    for i in 0..n {
        let label = classes[i % classes.len()];
        let features = draw_classification(&mut rng, label);
        eval.reset_state();
        let (pred, sp) = run_spiking_trial(&mut eval, &features, 0);
        total_spikes += sp;
        total_cell_ticks += (U22_N_CELLS as u64) * 6;
        if pred == label {
            correct += 1;
        }
    }
    (correct as f32 / n as f32, total_spikes, total_cell_ticks)
}

fn resting_note(quick: bool) -> String {
    let ticks = if quick { 300 } else { 3_000 };
    let (mut engine, templates) = resting_engine(0x2300);
    let config = RestingConfig {
        seed: 0x2301,
        ticks,
        background_probability: 0.015,
        background_drive: 1.05,
        reactivation_overlap: 0.25,
    };
    let raster = simulate_resting(&mut engine, config);
    let actual = characterize(&raster, &templates, config.reactivation_overlap);
    let nulls = [
        RestingNull::RateMatched,
        RestingNull::ActivityMatched,
        RestingNull::SpectrumMatched,
    ];
    let mut table = format!(
        "| observed | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
        actual.mean_activity,
        actual.metastability,
        actual.reactivation_rate,
        actual.transition_rate,
        actual.lag1_autocorrelation
    );
    let mut spectrum_raster = None;
    for null in nulls {
        let null_raster = matched_null(&raster, null, 0x2302);
        let metrics = characterize(&null_raster, &templates, config.reactivation_overlap);
        table.push_str(&format!(
            "| {:?} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            null,
            metrics.mean_activity,
            metrics.metastability,
            metrics.reactivation_rate,
            metrics.transition_rate,
            metrics.lag1_autocorrelation
        ));
        if null == RestingNull::SpectrumMatched {
            spectrum_raster = Some(null_raster);
        }
    }
    let observed_gain = replay_structure_score(&raster, &templates);
    let ablated_gain = replay_structure_score(&spectrum_raster.expect("spectrum null"), &templates);
    format!(
        "# U23 — resting-state dynamics\n\n\
         **Exploratory post-G2 override.** `{G2_HASH}` remains a FAIL.\n\n\
         - schedule: {}\n- ticks: {ticks}\n\
         - stimulus-free background is unlabeled endogenous noise\n\
         - causal consolidation proxy, structured rest: {:.4}\n\
         - causal ablation, spectrum-matched rest: {:.4}\n\n\
         | condition | mean activity | metastability | reactivation | transitions | lag-1 autocorrelation |\n\
         |---|---:|---:|---:|---:|---:|\n{table}\n\
         The spectrum null circularly shifts each cell train, preserving its \
         temporal spectrum while ablating coordinated assembly timing. This is \
         characterized as resting-state dynamics, not a biological Default Mode Network.\n",
        if quick { "PILOT" } else { "scientific" },
        observed_gain,
        ablated_gain
    )
}

fn resting_engine(seed: u64) -> (Engine, Vec<Vec<u32>>) {
    let n_cells = 64usize;
    let templates: Vec<Vec<u32>> = (0..4)
        .map(|class| (0..8).map(|i| (class * 16 + i) as u32).collect())
        .collect();
    let mut rng = Rng::new(seed);
    let rows: Vec<Vec<u32>> = (0..n_cells)
        .map(|pre| {
            let group = pre / 16;
            let mut row = Vec::new();
            for _ in 0..6 {
                let post = group * 16 + rng.gen_index(16);
                if post != pre && !row.contains(&(post as u32)) {
                    row.push(post as u32);
                }
            }
            row
        })
        .collect();
    let conn = Csr::from_adjacency(&rows);
    let mut engine = Engine::with_cells(n_cells);
    engine.set_connectivity(conn.clone(), vec![0.22; conn.nnz()]);
    (engine, templates)
}

fn replay_structure_score(raster: &RestingRaster, templates: &[Vec<u32>]) -> f32 {
    if raster.spikes_by_tick.is_empty() {
        return 0.0;
    }
    let structured = raster
        .spikes_by_tick
        .iter()
        .map(|spikes| {
            templates
                .iter()
                .map(|template| spikes.iter().filter(|cell| template.contains(cell)).count())
                .max()
                .unwrap_or(0) as f32
        })
        .sum::<f32>();
    structured / raster.spikes_by_tick.len() as f32
}
