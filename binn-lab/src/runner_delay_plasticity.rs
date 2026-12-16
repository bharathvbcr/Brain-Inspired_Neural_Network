//! Preregistered kill-gate runner for local three-factor discrete delay plasticity.
//!
//! Evaluates three arms on identical train/test splits and ChaCha12 seeds:
//! - `local-delay-plasticity`: native `Engine` + `ThreeFactorDelay`
//! - `fixed-delay1-local`: native `Engine` + `ThreeFactor` (delay fixed at 1)
//! - `matched-gradient-reference`: parameter-matched `SharedTemporalNet` + `train_bptt`
//!
//! Every arm logs GC7 `activity_sparsity` and disjoint [`EngineWorkCounters`]
//! through [`StructuredLogger`].

use std::path::Path;

use binn_core::{Csr, Rng, Tick};
use binn_data::{
    load_shd_split_capped, FrequencyGeometry, ShdEventContract, TemporalOrderSplit,
    TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_CHANCE, TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN,
    TEMPORAL_ORDER_T,
};
use binn_engine::{Cell, CellId, Engine, EngineWorkCounters};
use binn_learn::{
    train_bptt, DenseTemporalExample, PostSynapticCredit, SharedTemporalNet, ThreeFactor,
    ThreeFactorDelay,
};

use crate::delay_plasticity_config::{
    DelayDataset, DelayPlasticityConfig, DELAY_PLASTICITY_EXPERIMENT,
};
use crate::guards::{ReadoutAudit, StimulusProbe};
use crate::logging::{RunLog, StructuredLogger};
use crate::runner::{mean, mean_var, std_error, temporal_order_to_dense_examples};
use crate::shd_dense::{contract_alpha, load_shd_dense_examples};

/// One arm's per-seed outcome.
#[derive(Clone, Debug)]
pub struct DelayArmSeedResult {
    pub seed: u64,
    pub arm: &'static str,
    pub train_accuracy: f32,
    pub test_accuracy: f32,
    pub activity_sparsity: f32,
    pub work: EngineWorkCounters,
    pub mean_final_delay: f32,
    pub max_final_delay: Tick,
    pub param_count: usize,
    pub readout_audit: ReadoutAudit,
}

/// Multi-seed summary statistics for one arm.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayArmSummary {
    pub arm: &'static str,
    pub mean_acc: f32,
    pub std_acc: f32,
    pub se_acc: f32,
    pub min_acc: f32,
    pub max_acc: f32,
    pub mean_sparsity: f32,
    pub mean_source_spikes: f64,
    pub mean_synaptic_deliveries: f64,
    pub mean_cell_updates: f64,
    pub mean_final_delay: f32,
    pub param_count: usize,
}

/// Complete multi-seed report for the delay-plasticity kill-gate.
#[derive(Clone, Debug)]
pub struct DelayPlasticityReport {
    pub config: DelayPlasticityConfig,
    pub config_hash: String,
    pub dataset_label: String,
    pub n_in: usize,
    pub timesteps: usize,
    pub n_classes: usize,
    pub chance: f32,
    pub local_delay_seeds: Vec<DelayArmSeedResult>,
    pub fixed_delay1_seeds: Vec<DelayArmSeedResult>,
    pub gradient_ref_seeds: Vec<DelayArmSeedResult>,
    pub local_delay: DelayArmSummary,
    pub fixed_delay1: DelayArmSummary,
    pub gradient_ref: DelayArmSummary,
    pub paired_delay_gain: f32,
    pub delay_beats_delay1_seeds: usize,
    pub gap_closed: f32,
    pub deterministic_replay: bool,
    pub gc7_logs: Vec<String>,
}

/// Preregistered runner for the three-arm delay-plasticity comparison.
pub struct DelayPlasticityRunner;

impl DelayPlasticityRunner {
    /// Run the three-arm comparison on `TemporalOrderSplit`.
    pub fn run_temporal_order(
        config: &DelayPlasticityConfig,
    ) -> Result<DelayPlasticityReport, String> {
        let difficulty_idx = match config.dataset {
            DelayDataset::TemporalOrder { difficulty_idx } => difficulty_idx,
            DelayDataset::Shd => {
                return Err("run_temporal_order requires DelayDataset::TemporalOrder".into())
            }
        };
        let difficulty = *TEMPORAL_DIFFICULTIES.get(difficulty_idx).ok_or_else(|| {
            format!(
                "invalid temporal-order difficulty index {difficulty_idx} (max {})",
                TEMPORAL_DIFFICULTIES.len() - 1
            )
        })?;
        let label = format!(
            "TemporalOrderSplit (jitter={}, distractors={})",
            difficulty.jitter_radius, difficulty.distractor_events
        );
        Self::run_with_generator(
            config,
            label,
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            TEMPORAL_ORDER_CHANCE,
            0.85,
            |seed| {
                let split =
                    TemporalOrderSplit::generate(config.n_train, config.n_test, difficulty, seed)?;
                Ok((
                    temporal_order_to_dense_examples(&split.train),
                    temporal_order_to_dense_examples(&split.test),
                ))
            },
        )
    }

    /// Run the three-arm comparison on `SHDEVT1` event caches or `BINNSHD1`
    /// framed caches (such as `data/shd/fixture/`).
    pub fn run_shd(
        config: &DelayPlasticityConfig,
        train_events: &Path,
        test_events: &Path,
    ) -> Result<DelayPlasticityReport, String> {
        let contract = ShdEventContract::fixed(100)?;
        let geometry = FrequencyGeometry::AdjacentSum5;
        let alpha = contract_alpha(contract);

        let (train, test, timesteps) = match load_shd_dense_examples(
            train_events,
            contract,
            geometry,
            100,
            Some(config.n_train),
        ) {
            Ok(tr) => {
                let te = load_shd_dense_examples(
                    test_events,
                    contract,
                    geometry,
                    100,
                    Some(config.n_test),
                )?;
                (tr, te, 100usize)
            }
            Err(_) => {
                let dir = train_events
                    .parent()
                    .ok_or_else(|| format!("invalid SHD path {}", train_events.display()))?;
                let split = load_shd_split_capped(dir, Some(config.n_train), Some(config.n_test))?;
                let to_dense = |s: &binn_data::ShdSample| DenseTemporalExample {
                    frames: s.frames.clone(),
                    timesteps: s.t,
                    n_in: s.n_in,
                    label: s.label,
                };
                let tr: Vec<DenseTemporalExample> = split.train.iter().map(to_dense).collect();
                let te: Vec<DenseTemporalExample> = split.test.iter().map(to_dense).collect();
                (tr, te, split.t)
            }
        };
        if train.is_empty() || test.is_empty() {
            return Err("SHD cache yielded empty train or test split".into());
        }
        let n_in = train[0].n_in;
        let n_classes = train
            .iter()
            .chain(&test)
            .map(|e| e.label as usize + 1)
            .max()
            .unwrap_or(20)
            .max(2);
        let label = format!(
            "SHD ({} train / {} test, {} ch, T={})",
            train.len(),
            test.len(),
            n_in,
            timesteps
        );
        Self::run_with_generator(
            config,
            label,
            n_in,
            timesteps,
            n_classes,
            1.0 / n_classes as f32,
            alpha,
            |_seed| Ok((train.clone(), test.clone())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_generator<F>(
        config: &DelayPlasticityConfig,
        dataset_label: String,
        n_in: usize,
        timesteps: usize,
        n_classes: usize,
        chance: f32,
        bptt_alpha: f32,
        mut make_split: F,
    ) -> Result<DelayPlasticityReport, String>
    where
        F: FnMut(u64) -> Result<(Vec<DenseTemporalExample>, Vec<DenseTemporalExample>), String>,
    {
        if config.n_seeds == 0 {
            return Err("n_seeds must be >= 1".into());
        }
        let hash = config.config_hash();
        let mut logger = StructuredLogger::new();
        let mut local_delay_seeds = Vec::with_capacity(config.n_seeds);
        let mut fixed_delay1_seeds = Vec::with_capacity(config.n_seeds);
        let mut gradient_ref_seeds = Vec::with_capacity(config.n_seeds);

        let mut deterministic_replay = true;

        for idx in 0..config.n_seeds {
            let seed = config.seed_for(idx);
            let (train, test) = make_split(seed)?;

            let delay_res = run_spiking_arm(
                config, &train, &test, n_in, timesteps, n_classes, seed, true,
            );
            let delay1_res = run_spiking_arm(
                config, &train, &test, n_in, timesteps, n_classes, seed, false,
            );
            let grad_res = run_gradient_arm(
                config, &train, &test, n_in, timesteps, n_classes, bptt_alpha, seed,
            );

            // GC3 provenance check on seed 0: replay local delay plasticity and
            // assert byte-identical outcome.
            if idx == 0 {
                let replay = run_spiking_arm(
                    config, &train, &test, n_in, timesteps, n_classes, seed, true,
                );
                deterministic_replay = replay.test_accuracy.to_bits()
                    == delay_res.test_accuracy.to_bits()
                    && replay.activity_sparsity.to_bits() == delay_res.activity_sparsity.to_bits()
                    && replay.mean_final_delay.to_bits() == delay_res.mean_final_delay.to_bits()
                    && replay.work == delay_res.work;
            }

            for res in [&delay_res, &delay1_res, &grad_res] {
                let mut log = RunLog::new(&hash, seed, res.arm)
                    .with_activity_sparsity(res.activity_sparsity)
                    .with_f5_account(
                        (res.work.source_spikes + res.work.synaptic_deliveries) as f64,
                        res.work.cell_updates as f64,
                        if res.work.cell_updates > 0 {
                            (res.work.source_spikes + res.work.synaptic_deliveries) as f64
                                / res.work.cell_updates as f64
                        } else {
                            0.0
                        },
                        res.work.source_spikes,
                        res.work.synaptic_deliveries,
                    );
                log.accuracy = res.test_accuracy;
                logger
                    .emit_results(&log)
                    .map_err(|e| format!("GC7 logging failed: {e}"))?;
            }

            local_delay_seeds.push(delay_res);
            fixed_delay1_seeds.push(delay1_res);
            gradient_ref_seeds.push(grad_res);
        }

        let local_delay = summarize("local-delay-plasticity", &local_delay_seeds);
        let fixed_delay1 = summarize("fixed-delay1-local", &fixed_delay1_seeds);
        let gradient_ref = summarize("matched-gradient-reference", &gradient_ref_seeds);

        let paired_gains: Vec<f32> = local_delay_seeds
            .iter()
            .zip(&fixed_delay1_seeds)
            .map(|(d, b)| d.test_accuracy - b.test_accuracy)
            .collect();
        let paired_delay_gain = mean(&paired_gains);
        let delay_beats_delay1_seeds = paired_gains.iter().filter(|&&g| g > 0.0).count();
        let denom = (gradient_ref.mean_acc - fixed_delay1.mean_acc).max(1e-6);
        let gap_closed = (local_delay.mean_acc - fixed_delay1.mean_acc) / denom;

        Ok(DelayPlasticityReport {
            config: config.clone(),
            config_hash: hash,
            dataset_label,
            n_in,
            timesteps,
            n_classes,
            chance,
            local_delay_seeds,
            fixed_delay1_seeds,
            gradient_ref_seeds,
            local_delay,
            fixed_delay1,
            gradient_ref,
            paired_delay_gain,
            delay_beats_delay1_seeds,
            gap_closed,
            deterministic_replay,
            gc7_logs: logger.lines().to_vec(),
        })
    }
}

impl DelayPlasticityReport {
    /// Render a Markdown summary report including multi-seed spread, sparsity, and work counters.
    pub fn to_markdown(&self) -> String {
        let verdict = if !self.deterministic_replay {
            "FAIL_DETERMINISM"
        } else if self.paired_delay_gain > 0.0
            && self.local_delay.mean_acc > self.chance
            && self.delay_beats_delay1_seeds * 2 > self.config.n_seeds
        {
            "PASS (local delay plasticity beats delay-1 baseline)"
        } else {
            "FAIL (local delay plasticity did not clear delay-1 baseline)"
        };

        let mut rows = String::new();
        for s in [&self.local_delay, &self.fixed_delay1, &self.gradient_ref] {
            rows.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} | [{:.4}, {:.4}] | {:.4} | {:.1} | {:.1} | {:.1} | {:.2} | {} |\n",
                s.arm,
                s.mean_acc,
                s.std_acc,
                s.se_acc,
                s.min_acc,
                s.max_acc,
                s.mean_sparsity,
                s.mean_source_spikes,
                s.mean_synaptic_deliveries,
                s.mean_cell_updates,
                s.mean_final_delay,
                s.param_count,
            ));
        }

        let mut seed_rows = String::new();
        for ((d, b), g) in self
            .local_delay_seeds
            .iter()
            .zip(&self.fixed_delay1_seeds)
            .zip(&self.gradient_ref_seeds)
        {
            seed_rows.push_str(&format!(
                "| `{:#018x}` | {:.4} | {:.4} | {:+.4} | {:.4} | {:.4} | {:.2} | {} |\n",
                d.seed,
                d.test_accuracy,
                b.test_accuracy,
                d.test_accuracy - b.test_accuracy,
                g.test_accuracy,
                d.activity_sparsity,
                d.mean_final_delay,
                d.max_final_delay,
            ));
        }

        format!(
            "# {DELAY_PLASTICITY_EXPERIMENT}\n\n\
             **Protocol:** v{}  \n\
             **Config Hash:** `{}`  \n\
             **Dataset:** {} (`n_in={}`, `T={}`, `classes={}`, `chance={:.2}`)  \n\
             **Seeds:** {} ChaCha12 seeds (`deterministic_replay={}`)  \n\
             **Verdict:** **{verdict}**\n\n\
             ## Arm Summary\n\n\
             | Arm | Mean Acc | Std | SE | Range [min, max] | Activity Sparsity | Source Spikes | Synaptic Deliveries | Cell Updates | Mean Delay | Params |\n\
             |---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|\n\
             {rows}\n\
             - **Paired gain (`local-delay-plasticity` - `fixed-delay1-local`):** `{:+.4}` ({}/{} seeds improved)\n\
             - **Delay-substrate gap closed vs gradient reference:** `{:.2}%`\n\n\
             ## Per-Seed Breakdown\n\n\
             | Seed | Delay Plasticity | Delay-1 Baseline | Gain | Gradient Ref | Delay Sparsity | Mean Delay | Max Delay |\n\
             |---|---:|---:|---:|---:|---:|---:|---:|\n\
             {seed_rows}",
            self.config.protocol_version,
            self.config_hash,
            self.dataset_label,
            self.n_in,
            self.timesteps,
            self.n_classes,
            self.chance,
            self.config.n_seeds,
            self.deterministic_replay,
            self.paired_delay_gain,
            self.delay_beats_delay1_seeds,
            self.config.n_seeds,
            self.gap_closed * 100.0,
        )
    }
}

fn summarize(arm: &'static str, seeds: &[DelayArmSeedResult]) -> DelayArmSummary {
    let accs: Vec<f32> = seeds.iter().map(|s| s.test_accuracy).collect();
    let (mean_acc, var_acc) = mean_var(&accs);
    let min_acc = accs.iter().copied().fold(f32::INFINITY, f32::min);
    let max_acc = accs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sparsities: Vec<f32> = seeds.iter().map(|s| s.activity_sparsity).collect();
    let delays: Vec<f32> = seeds.iter().map(|s| s.mean_final_delay).collect();
    let n = seeds.len().max(1) as f64;
    DelayArmSummary {
        arm,
        mean_acc,
        std_acc: var_acc.sqrt(),
        se_acc: std_error(&accs),
        min_acc,
        max_acc,
        mean_sparsity: mean(&sparsities),
        mean_source_spikes: seeds
            .iter()
            .map(|s| s.work.source_spikes as f64)
            .sum::<f64>()
            / n,
        mean_synaptic_deliveries: seeds
            .iter()
            .map(|s| s.work.synaptic_deliveries as f64)
            .sum::<f64>()
            / n,
        mean_cell_updates: seeds
            .iter()
            .map(|s| s.work.cell_updates as f64)
            .sum::<f64>()
            / n,
        mean_final_delay: mean(&delays),
        param_count: seeds.first().map(|s| s.param_count).unwrap_or(0),
    }
}

/// Build the native `Engine` for both spiking arms (identical topology & initial weights).
fn build_spiking_engine(
    config: &DelayPlasticityConfig,
    n_in: usize,
    n_classes: usize,
    seed: u64,
    use_delays: bool,
) -> Engine {
    let n_detectors = n_classes * config.cells_per_class;
    let total_cells = n_in + n_detectors;
    let mut eng = Engine::with_cells(total_cells);
    for det in n_in..total_cells {
        let cell = eng.cell_mut(det as CellId);
        *cell = Cell::new(config.detector_tau_m);
        cell.tau_d = config.detector_tau_d;
    }

    let mut rows = Vec::with_capacity(total_cells);
    let det_cols: Vec<u32> = (n_in..total_cells).map(|c| c as u32).collect();
    for _ in 0..n_in {
        rows.push(det_cols.clone());
    }
    for _ in 0..n_detectors {
        rows.push(Vec::new());
    }
    let conn = Csr::from_adjacency(&rows);
    let nnz = conn.nnz();

    let mut rng = Rng::new(seed ^ 0x511A_0000_0000_0001);
    let weights: Vec<f32> = (0..nnz).map(|_| 0.38 + 0.10 * rng.next_f32()).collect();

    if use_delays {
        let init_span = config.max_delay.clamp(1, 16) as usize;
        let delays: Vec<Tick> = (0..nnz)
            .map(|_| 1 + rng.gen_index(init_span) as Tick)
            .collect();
        eng.set_connectivity_with_delays(conn, weights, &delays);
    } else {
        eng.set_connectivity(conn, weights);
    }
    eng
}

/// Run one example through `eng`, returning per-class detector spike counts and
/// total detector spikes.
fn run_trial(
    eng: &mut Engine,
    example: &DenseTemporalExample,
    n_in: usize,
    n_classes: usize,
    cells_per_class: usize,
    horizon: Tick,
) -> (Vec<u32>, u32) {
    eng.reset_state();
    for t in 0..example.timesteps {
        let row = &example.frames[t * n_in..(t + 1) * n_in];
        for (ch, &val) in row.iter().enumerate() {
            if val > 0.0 {
                eng.force_spike(ch as CellId, (t + 1) as Tick);
            }
        }
    }
    let produced = eng.step_until(horizon);
    let mut counts = vec![0u32; n_classes];
    let mut total_det_spikes = 0u32;
    for sp in produced.as_slice() {
        let idx = sp.cell as usize;
        if idx >= n_in {
            let class = (idx - n_in) / cells_per_class;
            if class < n_classes {
                counts[class] += 1;
                total_det_spikes += 1;
            }
        }
    }
    (counts, total_det_spikes)
}

fn predict_from_counts(counts: &[u32]) -> u32 {
    let mut best_c = 0usize;
    let mut best_v = 0u32;
    for (c, &v) in counts.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_c = c;
        }
    }
    best_c as u32
}

#[allow(clippy::too_many_arguments)]
fn run_spiking_arm(
    config: &DelayPlasticityConfig,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    n_in: usize,
    timesteps: usize,
    n_classes: usize,
    seed: u64,
    use_delay_plasticity: bool,
) -> DelayArmSeedResult {
    let mut eng = build_spiking_engine(config, n_in, n_classes, seed, use_delay_plasticity);
    let n_detectors = n_classes * config.cells_per_class;
    let total_cells = n_in + n_detectors;
    let horizon = timesteps as Tick
        + if use_delay_plasticity {
            config.max_delay
        } else {
            1
        }
        + 4;

    let mut delay_learner = ThreeFactorDelay::new(
        config.eta_w,
        config.lambda,
        config.tau_e,
        config.eta_d,
        config.tau_d,
        config.max_delay,
    )
    .with_delay_elig_tau(config.tau_e_d);
    let mut fixed_learner = ThreeFactor::new(config.eta_w, config.lambda, config.tau_e);

    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut rng = Rng::new(seed ^ 0x0ADE_0000_0000_0001);

    for _epoch in 0..config.epochs {
        // Deterministic Fisher-Yates shuffle per epoch using ChaCha12.
        for i in (1..order.len()).rev() {
            let j = rng.gen_index(i + 1);
            order.swap(i, j);
        }
        for &idx in &order {
            let ex = &train[idx];
            if use_delay_plasticity {
                delay_learner.reset_full_trial_state();
            } else {
                fixed_learner.reset_full_trial_state();
            }
            let (counts, _) = run_trial(
                &mut eng,
                ex,
                n_in,
                n_classes,
                config.cells_per_class,
                horizon,
            );
            let total: f32 = counts.iter().sum::<u32>() as f32;
            let mut credit = PostSynapticCredit::zeros(total_cells);
            let target = ex.label as usize;
            for (c, &count) in counts.iter().enumerate().take(n_classes) {
                let p_c = if total > 0.0 {
                    count as f32 / total
                } else {
                    1.0 / n_classes as f32
                };
                let signal = if c == target { 1.0 - p_c } else { -p_c };
                let start = n_in + c * config.cells_per_class;
                for cell in start..start + config.cells_per_class {
                    credit.set(cell as CellId, signal);
                }
            }
            if use_delay_plasticity {
                delay_learner.update_with_credit_counted(&mut eng, &credit);
            } else {
                fixed_learner.update_with_credit_counted(&mut eng, &credit);
            }
            // Keep excitatory weights bounded so detector cells stay in a sparse firing regime.
            let nnz = eng.edge_w.len();
            for e in 0..nnz {
                let w = eng.edge_w[e].clamp(0.02, 0.55);
                if w.to_bits() != eng.edge_w[e].to_bits() {
                    eng.edge_w[e] = w;
                    eng.syn.set_weight_keeping_delay(e, w);
                }
            }
        }
    }

    // Evaluate train accuracy (frozen weights/delays).
    let train_correct = train
        .iter()
        .filter(|ex| {
            let (counts, _) = run_trial(
                &mut eng,
                ex,
                n_in,
                n_classes,
                config.cells_per_class,
                horizon,
            );
            predict_from_counts(&counts) == ex.label
        })
        .count();
    let train_accuracy = train_correct as f32 / train.len().max(1) as f32;

    // Evaluate test accuracy and record clean held-out work counters + activity sparsity.
    eng.reset_work();
    let mut test_correct = 0usize;
    let mut total_det_spikes = 0u64;
    let mut probe = StimulusProbe::new();
    let mut preds_c0 = Vec::with_capacity(test.len());
    let mut truths_c0 = Vec::with_capacity(test.len());
    for ex in test {
        let (counts, det_spikes) = run_trial(
            &mut eng,
            ex,
            n_in,
            n_classes,
            config.cells_per_class,
            horizon,
        );
        probe.observe_indices(&counts);
        let pred = predict_from_counts(&counts);
        preds_c0.push(pred == 0);
        truths_c0.push(ex.label == 0);
        if pred == ex.label {
            test_correct += 1;
        }
        total_det_spikes += det_spikes as u64;
    }
    let readout_audit = ReadoutAudit::new(&preds_c0, &truths_c0, Some(&probe));
    let work = eng.work();
    let test_accuracy = test_correct as f32 / test.len().max(1) as f32;
    let denom = (test.len() * n_detectors * timesteps).max(1) as f32;
    let activity_sparsity = (total_det_spikes as f32 / denom).clamp(0.0, 1.0);

    let syns = eng.syn.as_slice();
    let mean_final_delay = if syns.is_empty() {
        0.0
    } else {
        syns.iter().map(|s| s.delay as f32).sum::<f32>() / syns.len() as f32
    };
    let max_final_delay = eng.max_synaptic_delay();
    let param_count = if use_delay_plasticity {
        syns.len() * 2
    } else {
        syns.len()
    };

    DelayArmSeedResult {
        seed,
        arm: if use_delay_plasticity {
            "local-delay-plasticity"
        } else {
            "fixed-delay1-local"
        },
        train_accuracy,
        test_accuracy,
        activity_sparsity,
        work,
        mean_final_delay,
        max_final_delay,
        param_count,
        readout_audit,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gradient_arm(
    config: &DelayPlasticityConfig,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    n_in: usize,
    timesteps: usize,
    n_classes: usize,
    alpha: f32,
    seed: u64,
) -> DelayArmSeedResult {
    // Match total parameter budget to the local delay arm (2 * n_in * n_detectors).
    let target_params = 2 * n_in * n_classes * config.cells_per_class;
    let per_unit = (n_in + n_classes + 1).max(1);
    let hidden = (target_params / per_unit).clamp(8, 128);
    let mut model =
        SharedTemporalNet::new(n_in, timesteps, n_classes, &[hidden], alpha, 1.0, 5.0, seed);
    let _ = train_bptt(&mut model, train, config.bptt_epochs);
    let train_accuracy = model.accuracy(train);
    let test_accuracy = model.accuracy(test);

    let mut mean_rate_sum = 0.0f32;
    let mut probe = StimulusProbe::new();
    let mut preds_c0 = Vec::with_capacity(test.len());
    let mut truths_c0 = Vec::with_capacity(test.len());
    for ex in test {
        let fwd = model.forward(ex);
        probe.observe_f32(&fwd.logits);
        preds_c0.push(fwd.prediction == 0);
        truths_c0.push(ex.label == 0);
        if !fwd.final_rates.is_empty() {
            mean_rate_sum += fwd.final_rates.iter().sum::<f32>() / fwd.final_rates.len() as f32;
        }
    }
    let readout_audit = ReadoutAudit::new(&preds_c0, &truths_c0, Some(&probe));
    let activity_sparsity = (mean_rate_sum / test.len().max(1) as f32).clamp(0.0, 1.0);
    let param_count = hidden * n_in + hidden + n_classes * hidden + n_classes;
    let eval_steps = (test.len() * timesteps * hidden) as u64;

    DelayArmSeedResult {
        seed,
        arm: "matched-gradient-reference",
        train_accuracy,
        test_accuracy,
        activity_sparsity,
        work: EngineWorkCounters {
            source_spikes: 0,
            synaptic_deliveries: (test.len() * timesteps * hidden * n_in) as u64,
            cell_updates: eval_steps,
        },
        mean_final_delay: 1.0,
        max_final_delay: 1,
        param_count,
        readout_audit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_plasticity_pilot_runs_three_arms_deterministically_and_logs_gc7() {
        let mut cfg = DelayPlasticityConfig::temporal_order_pilot();
        cfg.n_seeds = 2;
        cfg.n_train = 64;
        cfg.n_test = 32;
        cfg.epochs = 6;
        cfg.bptt_epochs = 6;

        let report = DelayPlasticityRunner::run_temporal_order(&cfg).expect("pilot run");
        assert!(report.deterministic_replay, "GC3 replay must be bit-exact");
        assert_eq!(report.local_delay_seeds.len(), 2);
        assert_eq!(report.fixed_delay1_seeds.len(), 2);
        assert_eq!(report.gradient_ref_seeds.len(), 2);
        // 3 arms * 2 seeds = 6 GC7-compliant log lines.
        assert_eq!(report.gc7_logs.len(), 6);
        for line in &report.gc7_logs {
            assert!(line.contains("activity_sparsity="));
            assert!(line.contains("activity-sparsity="));
        }
        assert!(report.local_delay.mean_sparsity.is_finite());
        assert!(report.local_delay.mean_source_spikes > 0.0);
        let md = report.to_markdown();
        assert!(md.contains(&report.config_hash));
        assert!(md.contains("local-delay-plasticity"));
        assert!(md.contains("fixed-delay1-local"));
        assert!(md.contains("matched-gradient-reference"));
    }
}
