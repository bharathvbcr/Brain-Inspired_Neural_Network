//! R1 / U16 harness: multi-area composition vs additive baseline.
//!
//! Opt-in only — requires `--enable-r1` / `--override-g2-for r1` (or env).
//!
//! Protocol: for each `n_areas` in `[min, max]`, build a [`Hub`], learn a
//! parity (compositional) task with hub-routed features, and compare against
//! an additive late-fusion baseline that uses the same per-area experts
//! without hub interaction. Composition *compounds* when
//! `acc_composed > acc_additive + margin`.

use binn_areas::{Hub, PredictiveActivation, PredictiveHierarchy, PredictiveMode};
use binn_core::Rng;
use binn_learn::{
    FreeEnergyTracker, MatchedHubBackprop, PredictiveCodingLearner, PC_MATCHED_BACKPROP_LABEL,
};

use crate::c3_v2_config::{
    PcHyperParams, PC_ALPHA_X_GRID, PC_ETA_W_GRID, PC_K_STEPS_GRID, PC_LAMBDA_GRID,
};
use crate::guards::ReadoutAudit;
use crate::logging::{TraceArea, TraceProjection, TraceRecorder};
use crate::r1_config::R1Config;
use crate::runner::{mean, mean_var};

/// Per-`n_areas` outcome (mean over seeds).
#[derive(Clone, Debug, PartialEq)]
pub struct AreaSweepPoint {
    pub n_areas: usize,
    pub mean_composed: f32,
    pub mean_additive: f32,
    pub mean_pc_hub: f32,
    pub var_pc_hub: f32,
    pub ci95_pc_hub: f32,
    pub mean_matched_bp_1x: f32,
    pub mean_matched_bp_compute: f32,
    pub pc_fe_reduction_ratio: f32,
    pub pc_fe_non_decrease_fraction: f32,
    pub pc_macs_per_sample: f64,
    pub bp_1x_macs_per_sample: f64,
    pub bp_compute_macs_per_sample: f64,
    pub mean_nnz: f32,
    pub mean_locality: f32,
    pub compounds: bool,
    pub pc_compounds: bool,
    pub seed_composed: Vec<f32>,
    pub seed_additive: Vec<f32>,
    pub seed_pc_hub: Vec<f32>,
    pub seed_matched_bp_1x: Vec<f32>,
    pub seed_matched_bp_compute: Vec<f32>,
}

/// Aggregated R1 report.
#[derive(Clone, Debug, PartialEq)]
pub struct R1Report {
    pub config_hash: String,
    pub protocol_version: u64,
    pub kill_gate_override: bool,
    pub points: Vec<AreaSweepPoint>,
    /// Fraction of sweep points where legacy linear composition compounds.
    pub compound_fraction: f32,
    /// Fraction of sweep points where the settled predictive hub compounds over additive.
    pub pc_compound_fraction: f32,
    pub verdict: R1Verdict,
    pub pc_verdict: R1Verdict,
    pub pc_params: PcHyperParams,
    pub bp_lr: f32,
    pub bp_lambda: f32,
    /// Disclosed budgets (shared across the sweep).
    pub cells_per_area: usize,
    pub train_per_point: usize,
    pub test_per_point: usize,
}

/// R1 reporting verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R1Verdict {
    Pilot,
    /// Scientific schedule completed; composition compounds on a majority of points.
    Compounds,
    /// Scientific schedule completed; composition does not clearly compound.
    Additive,
}

impl R1Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Compounds => "COMPOUNDS",
            Self::Additive => "ADDITIVE",
        }
    }
}

/// R1 experiment runner.
#[derive(Default)]
pub struct R1Runner;

impl R1Runner {
    pub fn new() -> Self {
        Self
    }

    /// Run the R1 composition sweep.
    ///
    /// Panics if `kill_gate_override` is false.
    pub fn run_r1(&mut self, config: &R1Config) -> R1Report {
        assert!(
            config.kill_gate_override,
            "R1Runner::run_r1 requires kill_gate_override (CLI --enable-r1)"
        );
        assert!(config.min_areas >= 2);
        assert!(config.max_areas >= config.min_areas);

        // Tune settled predictive hub & matched backprop on a disjoint validation
        // seed using the preregistered hyperparameter grid before scientific seeds.
        let val_seed = config.master_seed ^ 0x5231_5641_4C49_4431;
        let val_areas = config.max_areas.max(config.min_areas);
        let (pc_params, bp_lr, bp_lambda) = tune_r1_pc_grid(config, val_seed, val_areas);

        let mut points = Vec::new();
        for n_areas in config.min_areas..=config.max_areas {
            let mut seed_composed = Vec::with_capacity(config.n_seeds);
            let mut seed_additive = Vec::with_capacity(config.n_seeds);
            let mut seed_pc_hub = Vec::with_capacity(config.n_seeds);
            let mut seed_matched_bp_1x = Vec::with_capacity(config.n_seeds);
            let mut seed_matched_bp_compute = Vec::with_capacity(config.n_seeds);
            let mut nnz_acc = 0.0f32;
            let mut loc_acc = 0.0f32;
            let mut fe_ratio_acc = 0.0f64;
            let mut fe_non_dec_acc = 0.0f64;
            let mut pc_macs_acc = 0.0f64;
            let mut bp1_macs_acc = 0.0f64;
            let mut bpk_macs_acc = 0.0f64;
            for seed in config.seeds() {
                let outcome = run_r1_point(config, seed, n_areas, pc_params, bp_lr, bp_lambda);
                seed_composed.push(outcome.composed);
                seed_additive.push(outcome.additive);
                seed_pc_hub.push(outcome.pc_hub);
                seed_matched_bp_1x.push(outcome.matched_bp_1x);
                seed_matched_bp_compute.push(outcome.matched_bp_compute);
                nnz_acc += outcome.nnz as f32;
                loc_acc += outcome.locality;
                fe_ratio_acc += f64::from(outcome.pc_tracker.mean_reduction_ratio());
                fe_non_dec_acc += f64::from(outcome.pc_tracker.non_decrease_fraction());
                pc_macs_acc += outcome.pc_tracker.mean_macs_per_sample();
                bp1_macs_acc += outcome.bp_1x_macs_per_sample;
                bpk_macs_acc += outcome.bp_compute_macs_per_sample;
            }
            let n_s = config.n_seeds.max(1) as f64;
            let mean_composed = mean(&seed_composed);
            let mean_additive = mean(&seed_additive);
            let (mean_pc_hub, var_pc_hub) = mean_var(&seed_pc_hub);
            let ci95_pc_hub = 1.96 * (var_pc_hub.max(0.0) / n_s as f32).sqrt();
            let mean_matched_bp_1x = mean(&seed_matched_bp_1x);
            let mean_matched_bp_compute = mean(&seed_matched_bp_compute);
            let compounds = mean_composed > mean_additive + config.compound_margin;
            let pc_compounds = mean_pc_hub > mean_additive + config.compound_margin;
            points.push(AreaSweepPoint {
                n_areas,
                mean_composed,
                mean_additive,
                mean_pc_hub,
                var_pc_hub,
                ci95_pc_hub,
                mean_matched_bp_1x,
                mean_matched_bp_compute,
                pc_fe_reduction_ratio: (fe_ratio_acc / n_s) as f32,
                pc_fe_non_decrease_fraction: (fe_non_dec_acc / n_s) as f32,
                pc_macs_per_sample: pc_macs_acc / n_s,
                bp_1x_macs_per_sample: bp1_macs_acc / n_s,
                bp_compute_macs_per_sample: bpk_macs_acc / n_s,
                mean_nnz: nnz_acc / config.n_seeds.max(1) as f32,
                mean_locality: loc_acc / config.n_seeds.max(1) as f32,
                compounds,
                pc_compounds,
                seed_composed,
                seed_additive,
                seed_pc_hub,
                seed_matched_bp_1x,
                seed_matched_bp_compute,
            });
        }

        let compound_fraction = if points.is_empty() {
            0.0
        } else {
            points.iter().filter(|p| p.compounds).count() as f32 / points.len() as f32
        };
        let pc_compound_fraction = if points.is_empty() {
            0.0
        } else {
            points.iter().filter(|p| p.pc_compounds).count() as f32 / points.len() as f32
        };

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            R1Verdict::Pilot
        } else if compound_fraction >= 0.5 {
            R1Verdict::Compounds
        } else {
            R1Verdict::Additive
        };
        let pc_verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            R1Verdict::Pilot
        } else if pc_compound_fraction >= 0.5 {
            R1Verdict::Compounds
        } else {
            R1Verdict::Additive
        };

        R1Report {
            config_hash: config.hash_string(),
            protocol_version: crate::r1_config::R1_PROTOCOL_VERSION,
            kill_gate_override: config.kill_gate_override,
            points,
            compound_fraction,
            pc_compound_fraction,
            verdict,
            pc_verdict,
            pc_params,
            bp_lr,
            bp_lambda,
            cells_per_area: config.cells_per_area,
            train_per_point: config.n_train,
            test_per_point: config.n_test,
        }
    }

    /// Static JSONL trace for one representative `(seed, n_areas)` point.
    ///
    /// Emits `meta` + `topology` + `flow_static` from Hub CSR / coupling only.
    /// No Engine, no SpikeLog, no invented spikes.
    pub fn export_static_trace(config: &R1Config, seed: u64, n_areas: usize) -> TraceRecorder {
        assert!(n_areas >= 2, "export_static_trace requires n_areas >= 2");
        let hub = Hub::with_central_hub(n_areas, config.cells_per_area, config.k_wta);
        let csr = hub.compose_csr(seed ^ 0xA0EA_0001, config.p_intra, config.p_inter);
        let coupling = hub_coupling_scores(&hub, &csr);
        let areas = trace_areas_from_hub(&hub);
        let topo_projections = projection_nnz(&hub, &csr);
        let flow_projections: Vec<TraceProjection> = topo_projections
            .iter()
            .map(|p| TraceProjection {
                src: p.src,
                dst: p.dst,
                nnz: p.nnz,
                coupling: Some(vec![coupling[p.src as usize], coupling[p.dst as usize]]),
            })
            .collect();

        let mut tr = TraceRecorder::new();
        tr.emit_meta(
            &config.hash_string(),
            seed,
            "hub-composed",
            "r1",
            2, // binary majority label
            config.k_wta as u32,
            hub.num_cells() as u32,
        );
        tr.emit_topology(&areas, &topo_projections);
        tr.emit_flow_static(&flow_projections);
        tr
    }

    /// Render results markdown.
    pub fn render_results_markdown(report: &R1Report, config: &R1Config) -> String {
        let mut md = String::new();
        md.push_str("# R1 / U16 — multi-area composition\n\n");
        md.push_str(
            "**Kill-gate override:** this run is an **exploratory post-G2 branch**. \
             Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. R1 does **not** \
             reopen the v8 kill-gate; it requires `--enable-r1` / `--override-g2-for r1`.\n\n",
        );
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!("- quick/PILOT: {}\n", config.quick));
        md.push_str(&format!("- seeds: {}\n", config.n_seeds));
        md.push_str(&format!(
            "- area sweep: {}..= {}\n",
            config.min_areas, config.max_areas
        ));
        md.push_str(&format!(
            "- cells/area × k-WTA: {} × {}\n",
            config.cells_per_area, config.k_wta
        ));
        md.push_str(&format!(
            "- train / test per point: {} / {}\n",
            report.train_per_point, report.test_per_point
        ));
        md.push_str(&format!(
            "- compound margin: {:.3}\n",
            config.compound_margin
        ));
        md.push_str(&format!(
            "- legacy linear compound fraction: {:.3} (verdict: **{}**)\n",
            report.compound_fraction,
            report.verdict.as_str()
        ));
        md.push_str(&format!(
            "- settled predictive hub compound fraction: {:.3} (verdict: **{}**)\n",
            report.pc_compound_fraction,
            report.pc_verdict.as_str()
        ));
        md.push_str(&format!(
            "- settled predictive hub hyperparams (preregistered grid): `eta_w={}, alpha_x={}, K={}, lambda={}`\n",
            report.pc_params.eta_w,
            report.pc_params.alpha_x,
            report.pc_params.k_steps,
            report.pc_params.lambda
        ));
        md.push_str(&format!(
            "- matched backprop (`{}`) hyperparams: `lr={}, lambda={}`\n\n",
            PC_MATCHED_BACKPROP_LABEL, report.bp_lr, report.bp_lambda
        ));
        if config.quick {
            md.push_str(
                "> PILOT only: the quick schedule validates the harness and cannot \
                 alone license a scientific composition claim.\n\n",
            );
        }
        md.push_str("## Composition vs additive vs settled predictive hub vs matched backprop\n\n");
        md.push_str(
            "| n_areas | legacy composed | additive | settled PC hub | ±95% CI | PC compounds | matched BP (1x) | matched BP (compute) | FE ratio | PC MACs/sample | compute vs 1x BP | mean nnz | locality |\n\
             |---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for p in &report.points {
            let mult = if p.bp_1x_macs_per_sample > 0.0 {
                p.pc_macs_per_sample / p.bp_1x_macs_per_sample
            } else {
                1.0
            };
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {:.4} | {:.4} | {:.4} | {:.1} | {:.2}x | {:.0} | {:.3} |\n",
                p.n_areas,
                p.mean_composed,
                p.mean_additive,
                p.mean_pc_hub,
                p.ci95_pc_hub,
                p.pc_compounds,
                p.mean_matched_bp_1x,
                p.mean_matched_bp_compute,
                p.pc_fe_reduction_ratio,
                p.pc_macs_per_sample,
                mult,
                p.mean_nnz,
                p.mean_locality
            ));
        }
        md.push_str(
            "\n## Protocol\n\n\
             Task: noisy majority of `n_areas` latent bits (compositional pooling). \
             **Composed** path: hub-routed linear readout (coupling from hub CSR). \
             **Additive** path: identical learner with uniform coupling (no hub \
             structure; matched train/test and learning rates).\n\n\
             Budgets disclosed: cells = `n_areas × cells_per_area`, nnz from hub CSR, \
             train/test counts above.\n\n",
        );
        md.push_str(
            "## Full scientific schedule\n\n\
             ```bash\n\
             cargo run -p binn-lab --release --bin r1 -- --enable-r1 \\\n\
               --out results/r1_composition.md\n\
             ```\n",
        );
        md
    }
}

struct PointOutcome {
    composed: f32,
    additive: f32,
    pc_hub: f32,
    matched_bp_1x: f32,
    matched_bp_compute: f32,
    pc_tracker: FreeEnergyTracker,
    bp_1x_macs_per_sample: f64,
    bp_compute_macs_per_sample: f64,
    nnz: usize,
    locality: f32,
}

fn encode_r1_input(bits: &[f32]) -> Vec<f32> {
    // Center noisy bits around the 0.5 boundary + append constant bias node 1.0
    // (matching ComposedMajority's bias term) so nonlinear hidden hub units can
    // denoise each spoke before pooling.
    let mut out = Vec::with_capacity(bits.len() + 1);
    for &b in bits {
        out.push((b - 0.5) * 2.0);
    }
    out.push(1.0);
    out
}

fn tune_r1_pc_grid(config: &R1Config, val_seed: u64, n_areas: usize) -> (PcHyperParams, f32, f32) {
    let mut val_train_rng = Rng::new(val_seed ^ 0x71A1_0001);
    let val_train: Vec<(Vec<f32>, u32)> = (0..config.n_train)
        .map(|_| draw_majority(&mut val_train_rng, n_areas))
        .collect();
    let mut val_test_rng = Rng::new(val_seed ^ 0x7E57_0001);
    let val_test: Vec<(Vec<f32>, u32)> = (0..config.n_test)
        .map(|_| draw_majority(&mut val_test_rng, n_areas))
        .collect();

    let n_hidden = (n_areas * 2).max(config.cells_per_area);
    let mut best_pc = PcHyperParams::default();
    let mut best_pc_acc = -1.0f32;

    for &k_steps in &PC_K_STEPS_GRID {
        for &eta_w in &PC_ETA_W_GRID {
            for &alpha_x in &PC_ALPHA_X_GRID {
                for &lambda in &PC_LAMBDA_GRID {
                    let params = PcHyperParams {
                        eta_w,
                        alpha_x,
                        k_steps,
                        lambda,
                    };
                    let (acc, tracker) =
                        eval_r1_pc_hub(n_areas, n_hidden, val_seed, params, &val_train, &val_test);
                    if acc > best_pc_acc && tracker.non_decrease_fraction() <= 0.10 {
                        best_pc_acc = acc;
                        best_pc = params;
                    }
                }
            }
        }
    }

    let mut best_bp_lr = PC_ETA_W_GRID[0];
    let mut best_bp_lambda = PC_LAMBDA_GRID[0];
    let mut best_bp_acc = -1.0f32;
    let init_h = PredictiveHierarchy::new_full_csr(
        &[n_areas + 1, n_hidden, 2],
        0.5,
        PredictiveActivation::Tanh,
        PredictiveMode::Discriminative,
        val_seed ^ 0x5043_A100,
    );
    for &lr in &PC_ETA_W_GRID {
        for &lambda in &PC_LAMBDA_GRID {
            let mut bp = MatchedHubBackprop::from_weights(
                n_areas + 1,
                n_hidden,
                2,
                init_h.w_ff[0].clone(),
                init_h.w_ff[1].clone(),
                lr,
                lambda,
            );
            for (bits, label) in &val_train {
                let x = encode_r1_input(bits);
                let tgt = [f32::from(*label == 0), f32::from(*label == 1)];
                bp.train_example(&x, &tgt, 1);
            }
            let mut ok = 0usize;
            for (bits, label) in &val_test {
                let x = encode_r1_input(bits);
                ok += usize::from(bp.predict_class(&x) == *label);
            }
            let acc = ok as f32 / val_test.len().max(1) as f32;
            if acc > best_bp_acc {
                best_bp_acc = acc;
                best_bp_lr = lr;
                best_bp_lambda = lambda;
            }
        }
    }

    (best_pc, best_bp_lr, best_bp_lambda)
}

fn eval_r1_pc_hub(
    n_areas: usize,
    n_hidden: usize,
    seed: u64,
    params: PcHyperParams,
    train: &[(Vec<f32>, u32)],
    test: &[(Vec<f32>, u32)],
) -> (f32, FreeEnergyTracker) {
    let mut hierarchy = PredictiveHierarchy::new_full_csr(
        &[n_areas + 1, n_hidden, 2],
        0.5,
        PredictiveActivation::Tanh,
        PredictiveMode::Discriminative,
        seed ^ 0x5043_A100,
    );
    let mut learner =
        PredictiveCodingLearner::new(params.eta_w, params.lambda, params.alpha_x, params.k_steps);
    for (bits, label) in train {
        let x = encode_r1_input(bits);
        let tgt = [f32::from(*label == 0), f32::from(*label == 1)];
        let _ = learner.train_step(&mut hierarchy, &x, &tgt);
    }

    let before_test = hierarchy.weight_bits();
    let mut scores_scratch = Vec::with_capacity(2);
    let mut preds = Vec::with_capacity(test.len());
    let mut truths = Vec::with_capacity(test.len());
    for (bits, label) in test {
        let x = encode_r1_input(bits);
        let _ = hierarchy.forward_initialize(&x);
        let winner = hierarchy.project_area_to_winners(2, 0, 1, &mut scores_scratch)[0];
        preds.push(winner == 1);
        truths.push(*label == 1);
    }
    let after_test = hierarchy.weight_bits();
    assert_eq!(
        before_test, after_test,
        "R1 settled predictive hub must not mutate weights during test inference"
    );
    let audit = ReadoutAudit::new(&preds, &truths, None);
    (audit.accuracy, learner.tracker)
}

fn run_r1_point(
    config: &R1Config,
    seed: u64,
    n_areas: usize,
    pc_params: PcHyperParams,
    bp_lr: f32,
    bp_lambda: f32,
) -> PointOutcome {
    let hub = Hub::with_central_hub(n_areas, config.cells_per_area, config.k_wta);
    let csr = hub.compose_csr(seed ^ 0xA0EA_0001, config.p_intra, config.p_inter);
    let locality = hub.event_locality(&csr, seed ^ 0xA0EA_0001, config.p_intra, config.p_inter);
    let nnz = csr.nnz();

    // Hub routing weights: for each spoke→hub edge count a soft coupling score.
    let coupling = hub_coupling_scores(&hub, &csr);

    let mut composed = ComposedMajority::new(n_areas, config.lr, seed ^ 0xC0A9_0001, &coupling);
    // Additive: same architecture but uniform coupling (no hub structure) +
    // matched lr/train — tests whether hub routing compounds over flat fusion.
    let flat = vec![1.0f32; n_areas];
    let mut additive =
        ComposedMajority::new(n_areas, config.additive_lr, seed ^ 0xADD1_0001, &flat);

    // Freeze identical train & test splits across all four arms.
    let mut train_rng = Rng::new(seed ^ 0x71A1_0001);
    let train_split: Vec<(Vec<f32>, u32)> = (0..config.n_train)
        .map(|_| draw_majority(&mut train_rng, n_areas))
        .collect();
    let mut test_rng = Rng::new(seed ^ 0x7E57_0001);
    let test_split: Vec<(Vec<f32>, u32)> = (0..config.n_test)
        .map(|_| draw_majority(&mut test_rng, n_areas))
        .collect();

    for (bits, label) in &train_split {
        composed.observe(bits, *label);
        additive.observe(bits, *label);
    }

    let mut ok_c = 0usize;
    let mut ok_a = 0usize;
    for (bits, label) in &test_split {
        if composed.predict(bits) == *label {
            ok_c += 1;
        }
        if additive.predict(bits) == *label {
            ok_a += 1;
        }
    }

    // Settled predictive hub + matched-parameter/matched-compute backprop.
    let n_hidden = (n_areas * 2).max(config.cells_per_area);
    let (pc_hub, pc_tracker) = eval_r1_pc_hub(
        n_areas,
        n_hidden,
        seed,
        pc_params,
        &train_split,
        &test_split,
    );

    let init_h = PredictiveHierarchy::new_full_csr(
        &[n_areas + 1, n_hidden, 2],
        0.5,
        PredictiveActivation::Tanh,
        PredictiveMode::Discriminative,
        seed ^ 0x5043_A100,
    );
    let mut bp_1x = MatchedHubBackprop::from_weights(
        n_areas + 1,
        n_hidden,
        2,
        init_h.w_ff[0].clone(),
        init_h.w_ff[1].clone(),
        bp_lr,
        bp_lambda,
    );
    for (bits, label) in &train_split {
        let x = encode_r1_input(bits);
        let tgt = [f32::from(*label == 0), f32::from(*label == 1)];
        bp_1x.train_example(&x, &tgt, 1);
    }
    let bp1_macs = bp_1x.mean_macs_per_sample().max(1.0);
    let bp1_preds: Vec<bool> = test_split
        .iter()
        .map(|(bits, _)| bp_1x.predict_class(&encode_r1_input(bits)) == 1)
        .collect();
    let truths: Vec<bool> = test_split.iter().map(|(_, y)| *y == 1).collect();
    let matched_bp_1x = ReadoutAudit::new(&bp1_preds, &truths, None).accuracy;

    let matched_inner_steps =
        ((pc_tracker.mean_macs_per_sample() / bp1_macs).round() as usize).max(1);
    let mut bp_compute = MatchedHubBackprop::from_weights(
        n_areas + 1,
        n_hidden,
        2,
        init_h.w_ff[0].clone(),
        init_h.w_ff[1].clone(),
        bp_lr,
        bp_lambda,
    );
    for (bits, label) in &train_split {
        let x = encode_r1_input(bits);
        let tgt = [f32::from(*label == 0), f32::from(*label == 1)];
        bp_compute.train_example(&x, &tgt, matched_inner_steps);
    }
    let bpk_preds: Vec<bool> = test_split
        .iter()
        .map(|(bits, _)| bp_compute.predict_class(&encode_r1_input(bits)) == 1)
        .collect();
    let matched_bp_compute = ReadoutAudit::new(&bpk_preds, &truths, None).accuracy;

    let n = config.n_test.max(1) as f32;
    PointOutcome {
        composed: ok_c as f32 / n,
        additive: ok_a as f32 / n,
        pc_hub,
        matched_bp_1x,
        matched_bp_compute,
        pc_tracker,
        bp_1x_macs_per_sample: bp1_macs,
        bp_compute_macs_per_sample: bp_compute.mean_macs_per_sample(),
        nnz,
        locality,
    }
}

fn draw_majority(rng: &mut Rng, n_areas: usize) -> (Vec<f32>, u32) {
    let mut bits = Vec::with_capacity(n_areas);
    let mut sum = 0u32;
    for _ in 0..n_areas {
        let b = if rng.next_f32() < 0.5 { 0u32 } else { 1u32 };
        sum += b;
        // Substantial noise so hub coupling can matter vs flat fusion.
        let noise = (rng.next_f32() - 0.5) * 0.55;
        bits.push(b as f32 + noise);
    }
    let label = u32::from(sum * 2 > n_areas as u32);
    (bits, label)
}

fn trace_areas_from_hub(hub: &Hub) -> Vec<TraceArea> {
    hub.areas
        .iter()
        .enumerate()
        .map(|(i, a)| TraceArea {
            id: i as u32,
            name: if i == hub.hub_index {
                "hub".into()
            } else {
                format!("area{i}")
            },
            start: a.cells.start,
            end: a.cells.end,
        })
        .collect()
}

/// Per directed `(src_area, dst_area)` CSR edge counts (nnz > 0 only).
fn projection_nnz(hub: &Hub, csr: &binn_core::Csr) -> Vec<TraceProjection> {
    let n = hub.n_areas();
    let mut counts = vec![0u64; n * n];
    for (pre, post) in csr.edges() {
        let Some(pa) = hub.areas.iter().position(|a| a.contains(pre)) else {
            continue;
        };
        let Some(qa) = hub.areas.iter().position(|a| a.contains(post)) else {
            continue;
        };
        counts[pa * n + qa] += 1;
    }
    let mut out = Vec::new();
    for src in 0..n {
        for dst in 0..n {
            let nnz = counts[src * n + dst];
            if nnz > 0 {
                out.push(TraceProjection {
                    src: src as u32,
                    dst: dst as u32,
                    nnz,
                    coupling: None,
                });
            }
        }
    }
    out
}

/// Soft hub-coupling score per area from CSR fan-in/out to the hub range.
fn hub_coupling_scores(hub: &Hub, csr: &binn_core::Csr) -> Vec<f32> {
    let hub_range = hub.hub_area().cells.clone();
    let mut scores = vec![0.0f32; hub.n_areas()];
    for (pre, post) in csr.edges() {
        let pre_area = hub.areas.iter().position(|a| a.contains(pre));
        let post_area = hub.areas.iter().position(|a| a.contains(post));
        if let (Some(pa), Some(qa)) = (pre_area, post_area) {
            if pa != qa && (hub_range.contains(&pre) || hub_range.contains(&post)) {
                scores[pa] += 1.0;
                scores[qa] += 1.0;
            }
        }
    }
    let max = scores.iter().cloned().fold(1.0f32, f32::max).max(1.0);
    for s in &mut scores {
        *s = (*s / max).clamp(0.05, 1.0);
    }
    // Hub area itself gets full coupling.
    scores[hub.hub_index] = 1.0;
    scores
}

struct ComposedMajority {
    w: Vec<f32>,
    bias: f32,
    lr: f32,
    coupling: Vec<f32>,
}

impl ComposedMajority {
    fn new(n: usize, lr: f32, seed: u64, coupling: &[f32]) -> Self {
        let mut rng = Rng::new(seed);
        let w = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.05).collect();
        Self {
            w,
            bias: 0.0,
            lr,
            coupling: coupling.to_vec(),
        }
    }

    fn logit(&self, bits: &[f32]) -> f32 {
        let mut s = self.bias;
        for ((w, c), b) in self.w.iter().zip(self.coupling.iter()).zip(bits.iter()) {
            s += *w * *b * *c;
        }
        s
    }

    fn observe(&mut self, bits: &[f32], label: u32) {
        let y = label as f32;
        let p = sigmoid(self.logit(bits));
        let err = y - p;
        for ((w, c), b) in self.w.iter_mut().zip(self.coupling.iter()).zip(bits.iter()) {
            *w += self.lr * err * *b * *c;
        }
        self.bias += self.lr * err;
    }

    fn predict(&self, bits: &[f32]) -> u32 {
        u32::from(sigmoid(self.logit(bits)) >= 0.5)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r1_quick_pilot_runs_with_override() {
        let mut cfg = R1Config::r1_quick();
        cfg.kill_gate_override = true;
        cfg.n_seeds = 1;
        cfg.min_areas = 3;
        cfg.max_areas = 4;
        cfg.n_train = 80;
        cfg.n_test = 40;
        let mut runner = R1Runner::new();
        let report = runner.run_r1(&cfg);
        assert_eq!(report.verdict, R1Verdict::Pilot);
        assert!(report.kill_gate_override);
        assert!(report.config_hash.starts_with("r1-"));
        assert_eq!(report.points.len(), 2);
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn r1_refuses_without_override() {
        let cfg = R1Config::r1_quick();
        let mut runner = R1Runner::new();
        let _ = runner.run_r1(&cfg);
    }

    #[test]
    fn hub_coupling_scores_reflect_measured_coupling() {
        // The previous version asserted `scores.len() == 4` and `all(> 0.0)`.
        // Both hold by construction: the vector is built as
        // `vec![0.0; hub.n_areas()]`, and every entry is clamped to a floor of
        // 0.05 before returning. Deleting the entire edge-accumulation loop
        // left every non-hub score at exactly 0.05 and the test still passed,
        // so it could not tell a measured coupling from no measurement at all.
        let hub = Hub::with_central_hub(4, 8, 1);
        let csr = hub.compose_csr(7, 0.4, 0.08);
        let scores = hub_coupling_scores(&hub, &csr);

        assert_eq!(scores.len(), hub.n_areas());
        assert_eq!(scores[hub.hub_index], 1.0, "the hub area is full coupling");
        assert!(
            scores.iter().all(|s| (0.05..=1.0).contains(s)),
            "every score must land inside the clamp: {scores:?}"
        );

        // The load-bearing assertion: at least one area other than the hub must
        // sit strictly above the floor, which is only possible if cross-area
        // edges were actually counted.
        let above_floor = scores
            .iter()
            .enumerate()
            .filter(|(i, s)| *i != hub.hub_index && **s > 0.05)
            .count();
        assert!(
            above_floor > 0,
            "no non-hub area scored above the 0.05 floor, so no coupling was \
             measured — the scores carry no information: {scores:?}"
        );
    }

    #[test]
    fn hub_coupling_scores_floor_means_no_coupling() {
        // Pins the other side: with no edges to count, every non-hub area sits
        // exactly on the floor. That is what makes "above the floor" in the
        // test above evidence of measurement rather than of the clamp.
        let hub = Hub::with_central_hub(4, 8, 1);
        let empty = binn_core::Csr::from_adjacency(&vec![Vec::new(); hub.num_cells()]);
        let scores = hub_coupling_scores(&hub, &empty);
        for (index, score) in scores.iter().enumerate() {
            if index == hub.hub_index {
                assert_eq!(*score, 1.0);
            } else {
                assert_eq!(
                    *score, 0.05,
                    "area {index} without edges must be at the floor"
                );
            }
        }
    }

    #[test]
    fn export_static_trace_meta_topology_flow_no_spikes() {
        let mut cfg = R1Config::r1_quick();
        cfg.kill_gate_override = true;
        let seed = cfg.seeds()[0];
        let n_areas = cfg.max_areas;
        let tr = R1Runner::export_static_trace(&cfg, seed, n_areas);
        let lines = tr.lines();
        assert_eq!(lines.len(), 3, "meta + topology + flow_static only");
        assert!(lines[0].contains(r#""type":"meta""#));
        assert!(lines[0].contains(r#""experiment":"r1""#));
        assert!(lines[1].contains(r#""type":"topology""#));
        assert!(lines[1].contains(r#""name":"hub""#));
        assert!(lines[2].contains(r#""type":"flow_static""#));
        assert!(lines[2].contains(r#""coupling":["#));
        for line in lines {
            assert!(!line.contains(r#""type":"spike""#));
            assert!(!line.contains(r#""type":"kwta""#));
            assert!(!line.contains(r#""type":"stimulus""#));
        }
        let hub = Hub::with_central_hub(n_areas, cfg.cells_per_area, cfg.k_wta);
        let csr = hub.compose_csr(seed ^ 0xA0EA_0001, cfg.p_intra, cfg.p_inter);
        let expected_nnz: u64 = projection_nnz(&hub, &csr).iter().map(|p| p.nnz).sum();
        assert_eq!(expected_nnz, csr.nnz() as u64);
    }
}
