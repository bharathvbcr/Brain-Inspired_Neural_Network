//! R1 / U16 harness: multi-area composition vs additive baseline.
//!
//! Opt-in only — requires `--enable-r1` / `--override-g2-for r1` (or env).
//!
//! Protocol: for each `n_areas` in `[min, max]`, build a [`Hub`], learn a
//! parity (compositional) task with hub-routed features, and compare against
//! an additive late-fusion baseline that uses the same per-area experts
//! without hub interaction. Composition *compounds* when
//! `acc_composed > acc_additive + margin`.

use binn_areas::{k_wta, Hub, MultiAreaNetwork};
use binn_core::{Csr, Rng};
use binn_learn::{IpcHyperparams, MultiAreaLearner, IPC_DEFAULT_WEIGHT_BOUND};

use crate::c3_v2_config::{IPC_ETA_GRID, IPC_GAMMA_GRID, IPC_LAMBDA_GRID};
use crate::guards::Z_95;
use crate::logging::{TraceArea, TraceProjection, TraceRecorder};
use crate::r1_config::R1Config;
use crate::runner::{mean, mean_var};

/// Validation-tuned hyperparameters for R1 iPC and matched backprop.
#[derive(Clone, Debug, PartialEq)]
pub struct R1TunedHyperparams {
    pub ipc: IpcHyperparams,
    pub backprop_eta: f32,
    pub backprop_lambda: f32,
}

/// Per-`n_areas` outcome (mean over seeds).
#[derive(Clone, Debug, PartialEq)]
pub struct AreaSweepPoint {
    pub n_areas: usize,
    pub mean_composed: f32,
    pub var_composed: f32,
    pub mean_additive: f32,
    pub var_additive: f32,
    pub mean_backprop: f32,
    pub var_backprop: f32,
    pub mean_nnz: f32,
    pub mean_locality: f32,
    pub mean_sparsity: f32,
    pub compounds: bool,
    pub seed_composed: Vec<f32>,
    pub seed_additive: Vec<f32>,
    pub seed_backprop: Vec<f32>,
}

/// Aggregated R1 report.
#[derive(Clone, Debug, PartialEq)]
pub struct R1Report {
    pub config_hash: String,
    pub protocol_version: u64,
    pub kill_gate_override: bool,
    pub points: Vec<AreaSweepPoint>,
    /// Fraction of sweep points where composition compounds.
    pub compound_fraction: f32,
    pub verdict: R1Verdict,
    /// Disclosed budgets (shared across the sweep).
    pub cells_per_area: usize,
    pub train_per_point: usize,
    pub test_per_point: usize,
    pub tuned: R1TunedHyperparams,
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

        let tuned = tune_r1_hyperparams(config);

        let mut points = Vec::new();
        for n_areas in config.min_areas..=config.max_areas {
            let mut seed_composed = Vec::with_capacity(config.n_seeds);
            let mut seed_additive = Vec::with_capacity(config.n_seeds);
            let mut seed_backprop = Vec::with_capacity(config.n_seeds);
            let mut nnz_acc = 0.0f32;
            let mut loc_acc = 0.0f32;
            let mut sparsity_acc = 0.0f32;
            for seed in config.seeds() {
                let outcome = run_r1_point(config, seed, n_areas, &tuned);
                seed_composed.push(outcome.composed);
                seed_additive.push(outcome.additive);
                seed_backprop.push(outcome.backprop);
                nnz_acc += outcome.nnz as f32;
                loc_acc += outcome.locality;
                sparsity_acc += outcome.sparsity;
            }
            let (mean_composed, var_composed) = mean_var(&seed_composed);
            let (mean_additive, var_additive) = mean_var(&seed_additive);
            let (mean_backprop, var_backprop) = mean_var(&seed_backprop);
            let compounds = mean_composed > mean_additive + config.compound_margin;
            let denom = config.n_seeds.max(1) as f32;
            points.push(AreaSweepPoint {
                n_areas,
                mean_composed,
                var_composed,
                mean_additive,
                var_additive,
                mean_backprop,
                var_backprop,
                mean_nnz: nnz_acc / denom,
                mean_locality: loc_acc / denom,
                mean_sparsity: sparsity_acc / denom,
                compounds,
                seed_composed,
                seed_additive,
                seed_backprop,
            });
        }

        let compound_fraction = if points.is_empty() {
            0.0
        } else {
            points.iter().filter(|p| p.compounds).count() as f32 / points.len() as f32
        };

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            R1Verdict::Pilot
        } else if compound_fraction >= 0.5 {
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
            verdict,
            cells_per_area: config.cells_per_area,
            train_per_point: config.n_train,
            test_per_point: config.n_test,
            tuned,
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
            "- compound fraction: {:.3}\n",
            report.compound_fraction
        ));
        md.push_str(&format!("- verdict: **{}**\n", report.verdict.as_str()));
        md.push_str(&format!(
            "- validation-tuned `ipc-hub-composed`: `eta_ff={:.2}, eta_td={:.2}, gamma={:.2}, lambda={:.4}`\n",
            report.tuned.ipc.eta_ff,
            report.tuned.ipc.eta_td,
            report.tuned.ipc.gamma,
            report.tuned.ipc.lambda,
        ));
        md.push_str(&format!(
            "- validation-tuned `matched-backprop`: `eta={:.2}, lambda={:.4}`\n\n",
            report.tuned.backprop_eta, report.tuned.backprop_lambda,
        ));
        if config.quick {
            md.push_str(
                "> PILOT only: the quick schedule validates the harness and cannot \
                 alone license a scientific composition claim.\n\n",
            );
        }
        md.push_str("## Composition vs additive and matched backprop\n\n");
        md.push_str(
            "| n_areas | ipc-hub-composed (mean ± 95% CI) | seed min..max | additive | matched-backprop | compounds | mean nnz | locality | sparsity |\n\
             |---:|---|---|---:|---:|---|---:|---:|---:|\n",
        );
        for p in &report.points {
            let (clo, chi) = r1_ci95_bounds(p.mean_composed, p.var_composed, p.seed_composed.len());
            let cmin = p
                .seed_composed
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let cmax = p
                .seed_composed
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            md.push_str(&format!(
                "| {} | {:.4} [{:.4}, {:.4}] | {:.4}..{:.4} | {:.4} | {:.4} | {} | {:.0} | {:.3} | {:.3} |\n",
                p.n_areas,
                p.mean_composed,
                clo,
                chi,
                cmin,
                cmax,
                p.mean_additive,
                p.mean_backprop,
                p.compounds,
                p.mean_nnz,
                p.mean_locality,
                p.mean_sparsity,
            ));
        }

        md.push_str("\n## Matched-backprop gap (`ipc-hub-composed` minus `matched-backprop`)\n\n");
        md.push_str(
            "| n_areas | iPC mean | backprop mean | gap mean | gap variance | gap 95% CI |\n\
             |---:|---:|---:|---:|---:|---|\n",
        );
        for p in &report.points {
            let diffs: Vec<f32> = p
                .seed_composed
                .iter()
                .zip(p.seed_backprop.iter())
                .map(|(a, b)| a - b)
                .collect();
            let (gap_mean, gap_var) = mean_var(&diffs);
            let (glo, ghi) = r1_ci95_bounds(gap_mean, gap_var, diffs.len());
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:+.4} | {:.6} | [{:+.4}, {:+.4}] |\n",
                p.n_areas, p.mean_composed, p.mean_backprop, gap_mean, gap_var, glo, ghi
            ));
        }

        md.push_str(
            "\n## Protocol\n\n\
             Task: noisy majority of `n_areas` latent bits (compositional pooling). \
             **`ipc-hub-composed`** path: `MultiAreaNetwork` with sparse spoke k-WTA \
             populations, spoke→hub feedforward CSR projections, top-down hub→spoke \
             `PredictiveAreaProjection`s, and strictly local single-step iPC plasticity. \
             **`additive`** path: uniform flat linear late-fusion baseline on identical splits. \
             **`matched-backprop`** path: parameter- and compute-matched hub baseline trained \
             with exact gradient backprop on identical splits and shared validation grid.\n\n\
             Budgets disclosed: cells = `n_areas × cells_per_area`, nnz from hub CSR, \
             event-driven sparsity = `1 - k_wta / cells_per_area`, train/test counts above.\n\n",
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
    backprop: f32,
    nnz: usize,
    locality: f32,
    sparsity: f32,
}

fn run_r1_point(
    config: &R1Config,
    seed: u64,
    n_areas: usize,
    tuned: &R1TunedHyperparams,
) -> PointOutcome {
    let hub = Hub::with_central_hub(n_areas, config.cells_per_area, config.k_wta);
    let csr = hub.compose_csr(seed ^ 0xA0EA_0001, config.p_intra, config.p_inter);
    let locality = hub.event_locality(&csr, seed ^ 0xA0EA_0001, config.p_intra, config.p_inter);
    let nnz = csr.nnz();

    let mut ipc_hub = IpcHubComposed::new(&hub, seed ^ 0x1BC0_0001, tuned.ipc);
    let mut backprop_hub = MatchedHubBackprop::new(
        &hub,
        seed ^ 0x1BC0_0001,
        tuned.backprop_eta,
        tuned.backprop_lambda,
    );

    // Additive: uniform flat linear fusion (no hub structure) on identical splits.
    let flat = vec![1.0f32; n_areas];
    let mut additive =
        ComposedMajority::new(n_areas, config.additive_lr, seed ^ 0xADD1_0001, &flat);

    let mut train_rng = Rng::new(seed ^ 0x71A1_0001);
    for _ in 0..config.n_train {
        let (bits, label) = draw_majority(&mut train_rng, n_areas);
        ipc_hub.observe(&bits, label);
        additive.observe(&bits, label);
        backprop_hub.observe(&bits, label);
    }

    let mut test_rng = Rng::new(seed ^ 0x7E57_0001);
    let mut ok_c = 0usize;
    let mut ok_a = 0usize;
    let mut ok_b = 0usize;
    for _ in 0..config.n_test {
        let (bits, label) = draw_majority(&mut test_rng, n_areas);
        if ipc_hub.predict(&bits) == label {
            ok_c += 1;
        }
        if additive.predict(&bits) == label {
            ok_a += 1;
        }
        if backprop_hub.predict(&bits) == label {
            ok_b += 1;
        }
    }
    let n = config.n_test.max(1) as f32;
    let sparsity = 1.0 - (config.k_wta as f32 / config.cells_per_area.max(1) as f32);
    PointOutcome {
        composed: ok_c as f32 / n,
        additive: ok_a as f32 / n,
        backprop: ok_b as f32 / n,
        nnz,
        locality,
        sparsity,
    }
}

/// Tune R1 `ipc-hub-composed` and `matched-backprop` on the shared preregistered grid
/// using validation splits completely disjoint from the locked scientific seeds.
fn tune_r1_hyperparams(config: &R1Config) -> R1TunedHyperparams {
    let mut val_cfg = config.clone();
    val_cfg.master_seed = 0xA100_7A1D_0001;
    val_cfg.n_seeds = if config.quick { 1 } else { 2 };
    val_cfg.n_train = config.n_train.min(500);
    val_cfg.n_test = config.n_test.min(150);
    let val_areas = config.max_areas.min(8).max(config.min_areas);
    let val_seeds = val_cfg.seeds();

    let mut best_ipc = IpcHyperparams::default();
    let mut best_ipc_acc = -1.0f32;
    for &eta in &IPC_ETA_GRID {
        for &gamma in &IPC_GAMMA_GRID {
            for &lambda in &IPC_LAMBDA_GRID {
                let hp = IpcHyperparams {
                    eta_ff: eta,
                    eta_td: eta,
                    gamma,
                    lambda,
                    w_bound: IPC_DEFAULT_WEIGHT_BOUND,
                };
                let mut accs = Vec::with_capacity(val_seeds.len());
                for &seed in &val_seeds {
                    let hub =
                        Hub::with_central_hub(val_areas, val_cfg.cells_per_area, val_cfg.k_wta);
                    let mut model = IpcHubComposed::new(&hub, seed ^ 0x1BC0_0001, hp);
                    let mut tr = Rng::new(seed ^ 0x71A1_0001);
                    for _ in 0..val_cfg.n_train {
                        let (bits, label) = draw_majority(&mut tr, val_areas);
                        model.observe(&bits, label);
                    }
                    let mut te = Rng::new(seed ^ 0x7E57_0001);
                    let mut ok = 0usize;
                    for _ in 0..val_cfg.n_test {
                        let (bits, label) = draw_majority(&mut te, val_areas);
                        if model.predict(&bits) == label {
                            ok += 1;
                        }
                    }
                    accs.push(ok as f32 / val_cfg.n_test.max(1) as f32);
                }
                let score = mean(&accs);
                if score > best_ipc_acc {
                    best_ipc_acc = score;
                    best_ipc = hp;
                }
            }
        }
    }

    let mut best_bp_eta = config.lr;
    let mut best_bp_lambda = 0.0f32;
    let mut best_bp_acc = -1.0f32;
    for &eta in &IPC_ETA_GRID {
        for &lambda in &IPC_LAMBDA_GRID {
            let mut accs = Vec::with_capacity(val_seeds.len());
            for &seed in &val_seeds {
                let hub = Hub::with_central_hub(val_areas, val_cfg.cells_per_area, val_cfg.k_wta);
                let mut model = MatchedHubBackprop::new(&hub, seed ^ 0x1BC0_0001, eta, lambda);
                let mut tr = Rng::new(seed ^ 0x71A1_0001);
                for _ in 0..val_cfg.n_train {
                    let (bits, label) = draw_majority(&mut tr, val_areas);
                    model.observe(&bits, label);
                }
                let mut te = Rng::new(seed ^ 0x7E57_0001);
                let mut ok = 0usize;
                for _ in 0..val_cfg.n_test {
                    let (bits, label) = draw_majority(&mut te, val_areas);
                    if model.predict(&bits) == label {
                        ok += 1;
                    }
                }
                accs.push(ok as f32 / val_cfg.n_test.max(1) as f32);
            }
            let score = mean(&accs);
            if score > best_bp_acc {
                best_bp_acc = score;
                best_bp_eta = eta;
                best_bp_lambda = lambda;
            }
        }
    }

    R1TunedHyperparams {
        ipc: best_ipc,
        backprop_eta: best_bp_eta,
        backprop_lambda: best_bp_lambda,
    }
}

fn r1_ci95_bounds(mean_val: f32, variance: f32, n: usize) -> (f32, f32) {
    if n <= 1 {
        return (mean_val, mean_val);
    }
    let se = (variance.max(0.0) / n as f32).sqrt();
    let half = Z_95 * se;
    (mean_val - half, mean_val + half)
}

/// Encode a single area's noisy local scalar into a sparse k-WTA assembly
/// (`k_wta` active cells out of `cells_per_area`), strictly local to that area.
fn encode_area_kwta(bit_val: f32, cells_per_area: usize, k: usize) -> Vec<f32> {
    let half = cells_per_area / 2;
    let scores: Vec<(u32, f32)> = (0..cells_per_area)
        .map(|c| {
            let pref = if c < half { 0.0f32 } else { 1.0f32 };
            let jitter = ((c % half.max(1)) as f32) * 1e-4;
            let drive = -(bit_val - pref).abs() - jitter;
            (c as u32, drive)
        })
        .collect();
    let winners = k_wta(&scores, k);
    let mut act = vec![0.0f32; cells_per_area];
    for w in winners {
        act[w as usize] = 1.0;
    }
    act
}

/// Build sparse spoke↔hub CSR connectivity (`cells_per_area × cells_per_area`).
fn build_hub_projection_csr(cells_per_area: usize, seed: u64) -> (Csr, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut adj = vec![Vec::<u32>::new(); cells_per_area];
    for (r, row) in adj.iter_mut().enumerate() {
        for c in 0..cells_per_area {
            if rng.next_f32() < 0.35 || c == r {
                row.push(c as u32);
            }
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let scale = 0.25 / (cells_per_area as f32).sqrt();
    let weights: Vec<f32> = (0..csr.nnz())
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect();
    (csr, weights)
}

/// Bidirectional predictive hub-composed network (`ipc-hub-composed`).
///
/// Uses [`MultiAreaNetwork`] with spoke→hub feedforward CSR projections and
/// hub→spoke [`binn_areas::PredictiveAreaProjection`]s trained with strictly
/// local single-step iPC updates via [`MultiAreaLearner`].
struct IpcHubComposed {
    net: MultiAreaNetwork,
    learner: MultiAreaLearner,
    hub_index: usize,
    cells_per_area: usize,
    k_wta: usize,
    w_readout: Vec<f32>,
    bias: f32,
    hp: IpcHyperparams,
}

impl IpcHubComposed {
    fn new(hub: &Hub, seed: u64, hp: IpcHyperparams) -> Self {
        let n_areas = hub.n_areas();
        let cpa = hub.cells_per_area;
        let k = hub.areas[0].k;
        let mut net = MultiAreaNetwork::new(n_areas, cpa, k);
        for a in 0..n_areas {
            if a == hub.hub_index {
                continue;
            }
            let (csr, w_ff) =
                build_hub_projection_csr(cpa, seed ^ ((a as u64 + 1).wrapping_mul(0x9E37_79B9)));
            net.add_projection(a, hub.hub_index, csr.clone(), w_ff.clone());
            net.add_predictive_projection(hub.hub_index, a, csr, w_ff);
        }
        let mut rng = Rng::new(seed ^ 0x5EAD_0001);
        let w_readout: Vec<f32> = (0..cpa)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.2)
            .collect();
        Self {
            net,
            learner: MultiAreaLearner::new(hp.eta_ff, hp.eta_td, hp.lambda, 20.0, seed),
            hub_index: hub.hub_index,
            cells_per_area: cpa,
            k_wta: k,
            w_readout,
            bias: 0.0,
            hp,
        }
    }

    fn forward_states(&self, bits: &[f32]) -> (Vec<Vec<f32>>, Vec<f32>, f32) {
        let n_areas = self.net.areas.len();
        let cpa = self.cells_per_area;
        let mut spoke_acts: Vec<Vec<f32>> = (0..n_areas)
            .map(|a| encode_area_kwta(bits[a], cpa, self.k_wta))
            .collect();

        // Bottom-up sparse CSR SpMV from all spokes into the hub + hub's own local input
        let mut hub_charge = spoke_acts[self.hub_index].clone();
        let mut proj_i = 0usize;
        for (a, act) in spoke_acts.iter().enumerate() {
            if a == self.hub_index {
                continue;
            }
            let proj = &self.net.projections[proj_i];
            proj_i += 1;
            for (row, &x_pre) in act.iter().enumerate() {
                if x_pre == 0.0 {
                    continue;
                }
                let start = proj.conn.row_ptr[row] as usize;
                let end = proj.conn.row_ptr[row + 1] as usize;
                for edge in start..end {
                    let col = proj.conn.col[edge] as usize;
                    hub_charge[col] += proj.weights[edge] * x_pre;
                }
            }
        }
        let scale = 1.0 / (n_areas as f32).sqrt();
        for v in &mut hub_charge {
            *v = (*v * scale).tanh();
        }
        spoke_acts[self.hub_index] = hub_charge.clone();

        let mut logit = self.bias;
        for (w, &h) in self.w_readout.iter().zip(hub_charge.iter()) {
            logit += w * h;
        }
        (spoke_acts, hub_charge, logit)
    }

    fn observe(&mut self, bits: &[f32], label: u32) {
        let (spoke_acts, hub_state, logit) = self.forward_states(bits);
        let p = sigmoid(logit);
        let err_out = label as f32 - p;
        let cpa = self.cells_per_area;

        // 1. Single top-down predictive coding pass from hub to all spokes
        let mut delta_bu_hub = vec![0.0f32; cpa];
        let mut spoke_errors = Vec::with_capacity(self.net.predictive_projections.len());
        for pred_proj in &self.net.predictive_projections {
            let lower = pred_proj.lower_idx;
            let e_l = pred_proj.prediction_error(&spoke_acts[lower], &hub_state);
            pred_proj.accumulate_error_bottom_up(&e_l, &mut delta_bu_hub);
            spoke_errors.push(e_l);
        }

        // 2. One-step hub state correction combining readout error & bottom-up error
        let mut e_hub = vec![0.0f32; cpa];
        for j in 0..cpa {
            let local_target_err = err_out * self.w_readout[j];
            let d_tanh = 1.0 - hub_state[j] * hub_state[j];
            e_hub[j] = (local_target_err + self.hp.gamma * delta_bu_hub[j]) * d_tanh;
        }

        // 3. Strictly local iPC updates on W_td (hub -> spoke) and W_ff (spoke -> hub)
        for (proj_i, pred_proj) in self.net.predictive_projections.iter_mut().enumerate() {
            self.learner.update_ipc_top_down_weights(
                &pred_proj.feedback_conn,
                &mut pred_proj.weights,
                &spoke_errors[proj_i],
                &hub_state,
                self.hp.eta_td,
                self.hp.lambda,
                self.hp.w_bound,
            );
        }
        let mut proj_i = 0usize;
        for (a, act) in spoke_acts.iter().enumerate() {
            if a == self.hub_index {
                continue;
            }
            let ff_proj = &mut self.net.projections[proj_i];
            proj_i += 1;
            self.learner.update_ipc_feedforward_weights(
                &ff_proj.conn,
                &mut ff_proj.weights,
                act,
                &e_hub,
                self.hp.eta_ff,
                self.hp.lambda,
                self.hp.w_bound,
            );
        }

        // 4. Local readout update
        for (w, &h) in self.w_readout.iter_mut().zip(hub_state.iter()) {
            *w = (*w + self.hp.eta_ff * err_out * h - self.hp.lambda * *w)
                .clamp(-self.hp.w_bound, self.hp.w_bound);
        }
        self.bias = (self.bias + self.hp.eta_ff * err_out).clamp(-self.hp.w_bound, self.hp.w_bound);
    }

    fn predict(&self, bits: &[f32]) -> u32 {
        let (_, _, logit) = self.forward_states(bits);
        u32::from(sigmoid(logit) >= 0.5)
    }
}

/// Parameter- and compute-matched backprop baseline on the identical hub CSR topology.
struct MatchedHubBackprop {
    net: MultiAreaNetwork,
    hub_index: usize,
    cells_per_area: usize,
    k_wta: usize,
    w_readout: Vec<f32>,
    bias: f32,
    eta: f32,
    lambda: f32,
}

impl MatchedHubBackprop {
    fn new(hub: &Hub, seed: u64, eta: f32, lambda: f32) -> Self {
        let n_areas = hub.n_areas();
        let cpa = hub.cells_per_area;
        let k = hub.areas[0].k;
        let mut net = MultiAreaNetwork::new(n_areas, cpa, k);
        for a in 0..n_areas {
            if a == hub.hub_index {
                continue;
            }
            let (csr, w_ff) =
                build_hub_projection_csr(cpa, seed ^ ((a as u64 + 1).wrapping_mul(0x9E37_79B9)));
            net.add_projection(a, hub.hub_index, csr, w_ff);
        }
        let mut rng = Rng::new(seed ^ 0x5EAD_0001);
        let w_readout: Vec<f32> = (0..cpa)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.2)
            .collect();
        Self {
            net,
            hub_index: hub.hub_index,
            cells_per_area: cpa,
            k_wta: k,
            w_readout,
            bias: 0.0,
            eta,
            lambda,
        }
    }

    fn forward_states(&self, bits: &[f32]) -> (Vec<Vec<f32>>, Vec<f32>, f32) {
        let n_areas = self.net.areas.len();
        let cpa = self.cells_per_area;
        let mut spoke_acts: Vec<Vec<f32>> = (0..n_areas)
            .map(|a| encode_area_kwta(bits[a], cpa, self.k_wta))
            .collect();
        let mut hub_charge = spoke_acts[self.hub_index].clone();
        let mut proj_i = 0usize;
        for (a, act) in spoke_acts.iter().enumerate() {
            if a == self.hub_index {
                continue;
            }
            let proj = &self.net.projections[proj_i];
            proj_i += 1;
            for (row, &x_pre) in act.iter().enumerate() {
                if x_pre == 0.0 {
                    continue;
                }
                let start = proj.conn.row_ptr[row] as usize;
                let end = proj.conn.row_ptr[row + 1] as usize;
                for edge in start..end {
                    let col = proj.conn.col[edge] as usize;
                    hub_charge[col] += proj.weights[edge] * x_pre;
                }
            }
        }
        let scale = 1.0 / (n_areas as f32).sqrt();
        for v in &mut hub_charge {
            *v = (*v * scale).tanh();
        }
        spoke_acts[self.hub_index] = hub_charge.clone();
        let mut logit = self.bias;
        for (w, &h) in self.w_readout.iter().zip(hub_charge.iter()) {
            logit += w * h;
        }
        (spoke_acts, hub_charge, logit)
    }

    fn observe(&mut self, bits: &[f32], label: u32) {
        let (spoke_acts, hub_state, logit) = self.forward_states(bits);
        let p = sigmoid(logit);
        let err_out = label as f32 - p;
        let scale = 1.0 / (self.net.areas.len() as f32).sqrt();
        let cpa = self.cells_per_area;

        let mut delta_hub = vec![0.0f32; cpa];
        for j in 0..cpa {
            let d_tanh = 1.0 - hub_state[j] * hub_state[j];
            delta_hub[j] = err_out * self.w_readout[j] * d_tanh * scale;
        }

        let mut proj_i = 0usize;
        for (a, act) in spoke_acts.iter().enumerate() {
            if a == self.hub_index {
                continue;
            }
            let ff_proj = &mut self.net.projections[proj_i];
            proj_i += 1;
            for (row, &x_pre) in act.iter().enumerate() {
                if x_pre == 0.0 {
                    continue;
                }
                let start = ff_proj.conn.row_ptr[row] as usize;
                let end = ff_proj.conn.row_ptr[row + 1] as usize;
                for edge in start..end {
                    let col = ff_proj.conn.col[edge] as usize;
                    let w = ff_proj.weights[edge];
                    ff_proj.weights[edge] = (w + self.eta * delta_hub[col] * x_pre
                        - self.lambda * w)
                        .clamp(-IPC_DEFAULT_WEIGHT_BOUND, IPC_DEFAULT_WEIGHT_BOUND);
                }
            }
        }

        for (w, &h) in self.w_readout.iter_mut().zip(hub_state.iter()) {
            *w = (*w + self.eta * err_out * h - self.lambda * *w)
                .clamp(-IPC_DEFAULT_WEIGHT_BOUND, IPC_DEFAULT_WEIGHT_BOUND);
        }
        self.bias = (self.bias + self.eta * err_out)
            .clamp(-IPC_DEFAULT_WEIGHT_BOUND, IPC_DEFAULT_WEIGHT_BOUND);
    }

    fn predict(&self, bits: &[f32]) -> u32 {
        let (_, _, logit) = self.forward_states(bits);
        u32::from(sigmoid(logit) >= 0.5)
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
