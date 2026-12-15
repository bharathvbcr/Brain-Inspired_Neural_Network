//! R2 protocol-v2 / Gate G4 spiking multi-area harness (`r2-v2-*`).
//!
//! Replaces the protocol-v1 logistic regression proxy (`ComposedMajority` /
//! `DirectedComposedMajority`) with real spiking execution on
//! [`binn_engine::Engine`]:
//! - Multi-area [`binn_areas::Hub`] topology loaded via [`Hub::compose_csr`]
//!   into [`Engine::set_connectivity`].
//! - Trial inputs encoded into spikes via [`binn_data::LatencyEncoder`].
//! - Event-driven stepping via [`Engine::step_until`], per-area [`k_wta`]
//!   competition, and dual readout cells.
//! - Online synaptic plasticity via [`ThreeFactor`] with broadcast
//!   [`Modulators`] or optional directed credit ([`FixedRandomFeedback`] /
//!   [`ReinforceFeedback`]).
//! - Clean between-trial reset of membrane state, eligibility traces, and
//!   STDP pairing state, plus [`EngineWorkCounters`] accounting.
//! - Mandatory [`StimulusProbe`] + [`ReadoutAudit`] on every `(seed, n_areas)`
//!   evaluation split, plus positive-control and activity-sparsity validity
//!   checks.
//! - Statistically bounded curve classification requiring:
//!   1. Zero fatal [`ReadoutAudit`] defects (`Degenerate` otherwise).
//!   2. Positive control and activity sparsity within band (`InvalidHarness` otherwise).
//!   3. Unconditional mid-curve collapse detection (`last + degrade_abs_eps < peak`
//!      triggers `Degrade` even when `last >= first`).
//!   4. Final-point 95% lower confidence bound strictly above `chance_floor`.
//!   5. Positive per-seed log-linear slope whose 95% CI excludes zero and
//!      `last - first >= plateau_abs_eps` for `Healthy` / `Go`.
//!
//! **Gate G4 is DECISION, not kill.** A healthy non-plateauing curve over the
//! disclosed sweep (`3..=24`) justifies exploring the next order of magnitude
//! — it is **not** proof of scaling to 10⁴–10⁶ areas.

use binn_areas::{k_wta, Hub};
use binn_core::{Csr, Rng, Tick};
use binn_data::{Encoder, LatencyEncoder, Metrics, Sample};
use binn_engine::{CellId, Engine, EngineWorkCounters};
use binn_learn::{reinforce_term, FixedRandomFeedback, Modulators, ReinforceFeedback, ThreeFactor};

use crate::guards::{ReadoutAudit, StimulusProbe};
use crate::r2_v2_config::{R2V2Config, R2V2CreditMode, R2_V2_PROTOCOL_VERSION};
use crate::runner::{clear_eligibility, mean, std_error};
use crate::runner_r2::LogLinearFit;

/// Statistical curve shape under protocol-v2 Gate G4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveShapeV2 {
    /// Positive slope (95% CI > 0), final 95% LCB > chance_floor, no mid-curve collapse.
    Healthy,
    /// Non-collapsing, above-chance final LCB, but slope CI includes 0 or gain < plateau_abs_eps.
    Plateau,
    /// Unconditional mid-curve collapse (`last + degrade_abs_eps < peak`) or significant downward trend.
    Degrade,
    /// Final-point 95% lower confidence bound did not clear the preregistered chance floor.
    BelowChance,
    /// At least one `(seed, n_areas)` evaluation split failed [`ReadoutAudit`] with a fatal defect.
    Degenerate,
}

impl CurveShapeV2 {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Plateau => "plateau",
            Self::Degrade => "degrade",
            Self::BelowChance => "below-chance",
            Self::Degenerate => "degenerate",
        }
    }
}

/// Gate G4 decision under protocol v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateG4V2Decision {
    /// PILOT / quick — never a scientific GO or NO-GO.
    Pilot,
    /// Healthy non-plateauing curve with valid harness and non-degenerate readouts.
    Go,
    /// Plateau, degrade, or below-chance curve with valid harness and non-degenerate readouts.
    NoGo,
    /// Fatal [`ReadoutAudit`] defect (constant predictor or stimulus not delivered).
    Degenerate,
    /// Positive control failed or mean activity sparsity fell outside the preregistered band.
    InvalidHarness,
}

impl GateG4V2Decision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Go => "GO",
            Self::NoGo => "NO-GO",
            Self::Degenerate => "DEGENERATE",
            Self::InvalidHarness => "INVALID_HARNESS",
        }
    }
}

/// Per-seed log-linear slope summary with 95% confidence interval.
#[derive(Clone, Debug, PartialEq)]
pub struct SlopeStatsV2 {
    /// Fit over point means (for continuity with v1 reporting).
    pub mean_curve_fit: LogLinearFit,
    /// Per-seed log-linear slopes (one per seed).
    pub seed_slopes: Vec<f32>,
    /// Mean of per-seed slopes.
    pub mean_slope: f32,
    /// 95% lower confidence bound on per-seed slope.
    pub slope_ci95_low: f32,
    /// 95% upper confidence bound on per-seed slope.
    pub slope_ci95_high: f32,
}

/// Aggregated readout-audit summary across seeds at one area count.
#[derive(Clone, Debug, PartialEq)]
pub struct PointAuditSummary {
    /// True if any seed at this area count had a fatal [`ReadoutAudit`] defect.
    pub any_degenerate: bool,
    /// Minimum distinct pre-readout states observed across seeds (`StimulusProbe`).
    pub min_distinct_states: usize,
    /// Minimum distinct predictions observed across seeds.
    pub min_distinct_predictions: usize,
    /// Human-readable summary of any defects encountered.
    pub defect_notes: Vec<String>,
}

/// One point on the protocol-v2 spiking scaling curve.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingPointV2 {
    pub n_areas: usize,
    pub mean_capability: f32,
    pub ci95_low: f32,
    pub ci95_high: f32,
    pub seed_capabilities: Vec<f32>,
    pub mean_nnz: f32,
    pub mean_work: EngineWorkCounters,
    pub mean_activity_sparsity: f32,
    pub audit: PointAuditSummary,
}

/// Aggregated protocol-v2 Gate G4 report.
#[derive(Clone, Debug, PartialEq)]
pub struct R2V2Report {
    pub config_hash: String,
    pub protocol_version: u64,
    pub credit_mode: R2V2CreditMode,
    pub kill_gate_override: bool,
    pub pilot: bool,
    pub points: Vec<ScalingPointV2>,
    pub slope_stats: SlopeStatsV2,
    pub positive_control_mean: f32,
    pub positive_control_degenerate: bool,
    pub mean_activity_sparsity: f32,
    pub shape: CurveShapeV2,
    pub decision: GateG4V2Decision,
    /// Disclosed sweep ceiling (do not extrapolate beyond this as proof).
    pub disclosed_max_areas: usize,
}

/// Protocol-v2 Gate G4 spiking runner.
#[derive(Default)]
pub struct R2V2Runner;

impl R2V2Runner {
    pub fn new() -> Self {
        Self
    }

    /// Run the protocol-v2 spiking scaling sweep on [`Engine`].
    ///
    /// # Panics
    ///
    /// Panics if `config.kill_gate_override` is false or `area_counts()` is empty.
    pub fn run(&mut self, config: &R2V2Config) -> R2V2Report {
        assert!(
            config.kill_gate_override,
            "R2V2Runner::run requires kill_gate_override (CLI --enable-r2)"
        );
        let counts = config.area_counts();
        assert!(
            !counts.is_empty(),
            "R2-v2 sweep requires at least one area count"
        );
        let seeds = config.seeds();
        assert!(!seeds.is_empty(), "R2-v2 sweep requires at least one seed");

        let mut points = Vec::with_capacity(counts.len());
        let mut all_sparsities = Vec::new();

        for &n_areas in &counts {
            let mut caps = Vec::with_capacity(seeds.len());
            let mut audits = Vec::with_capacity(seeds.len());
            let mut nnz_acc = 0.0f32;
            let mut work_spikes = 0u64;
            let mut work_deliveries = 0u64;
            let mut work_updates = 0u64;
            let mut point_sparsities = Vec::with_capacity(seeds.len());

            for &seed in &seeds {
                let outcome = run_spiking_point(config, seed, n_areas);
                caps.push(outcome.accuracy);
                nnz_acc += outcome.nnz as f32;
                work_spikes = work_spikes.saturating_add(outcome.work.source_spikes);
                work_deliveries = work_deliveries.saturating_add(outcome.work.synaptic_deliveries);
                work_updates = work_updates.saturating_add(outcome.work.cell_updates);
                point_sparsities.push(outcome.activity_sparsity);
                all_sparsities.push(outcome.activity_sparsity);
                audits.push(outcome.audit);
            }

            let mean_cap = mean(&caps);
            let (ci95_low, ci95_high) = if caps.len() > 1 {
                let half = config.confidence_z * std_error(&caps);
                (
                    (mean_cap - half).clamp(0.0, 1.0),
                    (mean_cap + half).clamp(0.0, 1.0),
                )
            } else {
                // Single-seed fallback: use the Wilson 95% interval from ReadoutAudit.
                let a = &audits[0];
                (a.accuracy_lcb95, a.accuracy_ucb95)
            };

            let n_s = seeds.len() as u64;
            let audit_summary = summarize_audits(&audits);
            points.push(ScalingPointV2 {
                n_areas,
                mean_capability: mean_cap,
                ci95_low,
                ci95_high,
                seed_capabilities: caps,
                mean_nnz: nnz_acc / seeds.len() as f32,
                mean_work: EngineWorkCounters {
                    source_spikes: work_spikes / n_s,
                    synaptic_deliveries: work_deliveries / n_s,
                    cell_updates: work_updates / n_s,
                },
                mean_activity_sparsity: mean(&point_sparsities),
                audit: audit_summary,
            });
        }

        // Positive-control check on the exact same spiking hub substrate.
        let mut pc_accs = Vec::with_capacity(seeds.len());
        let mut pc_degenerate = false;
        for &seed in &seeds {
            let pc = run_spiking_positive_control(config, seed);
            if pc.audit.is_degenerate() {
                pc_degenerate = true;
            }
            pc_accs.push(pc.accuracy);
        }
        let positive_control_mean = mean(&pc_accs);
        let mean_activity_sparsity = mean(&all_sparsities);

        let slope_stats = compute_slope_stats(&points, config.confidence_z);
        let pilot = config.quick || config.n_seeds < config.scientific_n_seeds;
        let shape = classify_shape_v2(&points, &slope_stats, config);
        let decision = decide_g4_v2(
            shape,
            positive_control_mean,
            pc_degenerate,
            mean_activity_sparsity,
            config,
            pilot,
        );

        R2V2Report {
            config_hash: config.hash_string(),
            protocol_version: R2_V2_PROTOCOL_VERSION,
            credit_mode: config.credit_mode,
            kill_gate_override: config.kill_gate_override,
            pilot,
            points,
            slope_stats,
            positive_control_mean,
            positive_control_degenerate: pc_degenerate,
            mean_activity_sparsity,
            shape,
            decision,
            disclosed_max_areas: config.max_areas,
        }
    }

    /// Render protocol-v2 Gate G4 markdown report with full statistical and substrate disclosure.
    pub fn render_results_markdown(report: &R2V2Report, config: &R2V2Config) -> String {
        let mut md = String::new();
        md.push_str(
            "# R2 / U17 (Protocol v2) — Spiking Multi-Area Scaling Curve (Gate G4 DECISION)\n\n",
        );
        md.push_str(
            "**Kill-gate override:** this run is an **exploratory post-G2 branch**. \
             Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. R2 does **not** \
             reopen the v8 kill-gate; it requires `--enable-r2` / `--override-g2-for r2`.\n\n",
        );
        md.push_str(
            "**Gate G4 is DECISION, not kill.** A GO (healthy, non-plateauing curve \
             with statistically positive slope and above-chance final LCB) justifies \
             exploring the *next order of magnitude* of areas. It is **not** proof the \
             curve continues to 10⁴–10⁶ areas (v7 F6 / v8 U17).\n\n",
        );
        md.push_str("## Substrate & Protocol Metadata\n\n");
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!(
            "- substrate: `binn_engine::Engine` (LIF cells) + `binn_areas::Hub::compose_csr` + \
             `binn_data::LatencyEncoder` + per-area `k_wta` + `binn_learn::ThreeFactor` (`{}`)\n",
            report.credit_mode.as_str()
        ));
        md.push_str(&format!(
            "- schedule: **{}** (quick={}, seeds={}, scientific_n_seeds={})\n",
            if report.pilot { "PILOT" } else { "SCIENTIFIC" },
            config.quick,
            config.n_seeds,
            config.scientific_n_seeds
        ));
        md.push_str(&format!(
            "- disclosed sweep: {}..={} step {} (cells_per_area={}, k_wta={}, n_train={}, n_test={})\n",
            config.min_areas,
            config.max_areas,
            config.area_step,
            config.cells_per_area,
            config.k_wta,
            config.n_train,
            config.n_test
        ));
        md.push_str(&format!(
            "- statistical thresholds: chance_floor={:.2}, plateau_abs_eps={:.2}, \
             degrade_abs_eps={:.2}, z={:.2}\n",
            config.chance_floor,
            config.plateau_abs_eps,
            config.degrade_abs_eps,
            config.confidence_z
        ));
        md.push_str(&format!(
            "- harness validity: positive_control_mean={:.4} (min {:.2}, degenerate={}), \
             mean_activity_sparsity={:.4} (band [{:.2}, {:.2}])\n",
            report.positive_control_mean,
            config.positive_control_min_accuracy,
            report.positive_control_degenerate,
            report.mean_activity_sparsity,
            config.activity_sparsity_min,
            config.activity_sparsity_max
        ));
        md.push_str(&format!(
            "- log-linear fit (mean curve): capability ≈ {:.4} · ln(n) + {:.4} (R²={:.3})\n",
            report.slope_stats.mean_curve_fit.slope,
            report.slope_stats.mean_curve_fit.intercept,
            report.slope_stats.mean_curve_fit.r_squared
        ));
        md.push_str(&format!(
            "- per-seed slope: mean={:.4}, 95% CI=[{:.4}, {:.4}]\n",
            report.slope_stats.mean_slope,
            report.slope_stats.slope_ci95_low,
            report.slope_stats.slope_ci95_high
        ));
        md.push_str(&format!("- curve shape: **{}**\n", report.shape.as_str()));
        md.push_str(&format!(
            "- G4 decision: **{}**\n\n",
            report.decision.as_str()
        ));

        if report.pilot {
            md.push_str(
                "> **PILOT only:** the quick / low-seed schedule validates the spiking harness \
                 and cannot support a scientific G4 GO or NO-GO verdict.\n\n",
            );
        }

        md.push_str("## Capability, 95% CI, ReadoutAudit, and Engine Work Counters\n\n");
        md.push_str(
            "| n_areas | mean cap | 95% CI | ReadoutAudit | min states | mean nnz | \
             source_spikes | synaptic_deliveries | cell_updates | sparsity |\n\
             |---:|---:|---|---|---:|---:|---:|---:|---:|---:|\n",
        );
        for p in &report.points {
            let audit_status = if p.audit.any_degenerate {
                "DEGENERATE"
            } else {
                "ok"
            };
            md.push_str(&format!(
                "| {} | {:.4} | [{:.4}, {:.4}] | {} | {} | {:.0} | {} | {} | {} | {:.4} |\n",
                p.n_areas,
                p.mean_capability,
                p.ci95_low,
                p.ci95_high,
                audit_status,
                p.audit.min_distinct_states,
                p.mean_nnz,
                p.mean_work.source_spikes,
                p.mean_work.synaptic_deliveries,
                p.mean_work.cell_updates,
                p.mean_activity_sparsity,
            ));
        }

        md.push_str("\n## Per-seed capabilities\n\n");
        md.push_str("| n_areas | seed capabilities |\n|---:|---|\n");
        for p in &report.points {
            let vals: Vec<String> = p
                .seed_capabilities
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect();
            md.push_str(&format!("| {} | [{}] |\n", p.n_areas, vals.join(", ")));
        }

        md.push_str(
            "\n## Go / no-go interpretation (Protocol v2)\n\n\
             | decision | meaning |\n|---|---|\n\
             | GO | Valid harness, non-degenerate readouts, final 95% LCB > chance_floor, \
             no mid-curve collapse, and per-seed slope 95% CI strictly > 0 |\n\
             | NO-GO | Valid harness and non-degenerate readouts, but curve plateaus, \
             degrades/collapses, or stays at/below chance |\n\
             | DEGENERATE | Fatal `ReadoutAudit` defect (constant predictor or stimulus-blind state) |\n\
             | INVALID_HARNESS | Positive control below floor or activity sparsity outside band |\n\
             | PILOT | Quick / underpowered seed schedule; no scientific GO/NO-GO |\n\n",
        );
        md.push_str(
            "## Reproduce\n\n\
             ```bash\n\
             cargo run --locked --release -p binn-lab --bin r2 -- --enable-r2 \\\n\
               --out results/r2_v2_scaling.md\n\
             ```\n",
        );
        md
    }
}

/// Outcome of one `(seed, n_areas)` spiking evaluation point.
#[derive(Clone, Debug)]
pub struct SpikingPointOutcome {
    pub accuracy: f32,
    pub nnz: usize,
    pub work: EngineWorkCounters,
    pub activity_sparsity: f32,
    pub audit: ReadoutAudit,
    pub state_diversity: f32,
}

/// Multi-area spiking hub network running inside [`binn_engine::Engine`].
struct SpikingHubNet {
    engine: Engine,
    hub: Hub,
    encoder: LatencyEncoder,
    learner: ThreeFactor,
    dfa: Option<FixedRandomFeedback>,
    rfb: Option<ReinforceFeedback>,
    credit_mode: R2V2CreditMode,
    readout_0: CellId,
    readout_1: CellId,
    n_areas: usize,
    nnz: usize,
}

impl SpikingHubNet {
    fn new(config: &R2V2Config, seed: u64, n_areas: usize) -> Self {
        let hub = Hub::with_central_hub(n_areas, config.cells_per_area, config.k_wta);
        let hub_csr = hub.compose_csr(seed ^ 0xA2EA_0001, config.p_intra, config.p_inter);
        let n_hub_cells = hub.num_cells();
        let readout_0 = n_hub_cells as CellId;
        let readout_1 = (n_hub_cells + 1) as CellId;
        let input_base = (n_hub_cells + 2) as CellId;
        let total_cells = n_hub_cells + 2 + n_areas;

        let mut rng = Rng::new(seed ^ 0xC0A9_2026);
        let hub_range = hub.hub_area().cells.clone();

        let mut row_ptr = Vec::with_capacity(total_cells + 1);
        let mut col = Vec::new();
        let mut weights = Vec::new();
        row_ptr.push(0u32);

        // 1. Copy Hub::compose_csr rows verbatim, plus hub-area -> readout edges.
        for row in 0..n_hub_cells {
            let start = hub_csr.row_ptr[row] as usize;
            let end = hub_csr.row_ptr[row + 1] as usize;
            for &dst in &hub_csr.col[start..end] {
                col.push(dst);
                weights.push(0.35 + 0.30 * rng.next_f32());
            }
            if hub_range.contains(&(row as CellId)) {
                col.push(readout_0);
                weights.push(0.45 + 0.40 * rng.next_f32());
                col.push(readout_1);
                weights.push(0.45 + 0.40 * rng.next_f32());
            }
            row_ptr.push(col.len() as u32);
        }

        // 2. Readout cells have no outgoing edges.
        row_ptr.push(col.len() as u32);
        row_ptr.push(col.len() as u32);

        // 3. Input cells: input_base + a projects into hub.areas[a].cells.
        for area in hub.areas.iter().take(n_areas) {
            for dst in area.cells.clone() {
                col.push(dst);
                weights.push(0.65 + 0.50 * rng.next_f32());
            }
            row_ptr.push(col.len() as u32);
        }

        let conn = Csr::from_parts(row_ptr, col).expect("valid spiking hub CSR");
        let nnz = conn.nnz();
        let mut engine = Engine::with_cells(total_cells);
        engine.set_connectivity(conn, weights);

        let encoder = LatencyEncoder::new(n_areas, config.latency_max_delay.max(1), input_base);
        let learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
        let (dfa, rfb) = match config.credit_mode {
            R2V2CreditMode::LocalThreeFactor => (None, None),
            R2V2CreditMode::GradedDfa => (
                Some(FixedRandomFeedback::new(total_cells, 2, seed ^ 0xDFA0_0001)),
                None,
            ),
            R2V2CreditMode::ReinforceFb => (
                None,
                Some(ReinforceFeedback::new(total_cells, seed ^ 0xFB00_0001)),
            ),
        };

        Self {
            engine,
            hub,
            encoder,
            learner,
            dfa,
            rfb,
            credit_mode: config.credit_mode,
            readout_0,
            readout_1,
            n_areas,
            nnz,
        }
    }

    /// Run one spiking trial inside `binn_engine::Engine`, optionally updating weights,
    /// then cleanly resetting membrane state and eligibility traces.
    fn run_trial(
        &mut self,
        sample: &Sample,
        label: u32,
        train: bool,
        probe: Option<&mut StimulusProbe>,
        trial_rng: &mut Rng,
    ) -> (u32, usize, usize) {
        let n_hub_cells = self.hub.num_cells();
        let saved_thresholds: Vec<f32> = (0..n_hub_cells as CellId)
            .map(|c| self.engine.cell(c).theta)
            .collect();
        for c in 0..n_hub_cells as CellId {
            self.engine.cell_mut(c).theta = f32::INFINITY;
        }

        // Encode sample into spikes with LatencyEncoder and inject into Engine.
        let events = self.encoder.encode(sample);
        let mut latest_in: Tick = 0;
        for ev in &events {
            latest_in = latest_in.max(ev.t);
            self.engine.force_spike(ev.cell, ev.t);
        }

        // Phase 1: propagate input spikes into spoke areas.
        let syn_delay = self.engine.max_synaptic_delay().max(1);
        let spoke_until = latest_in.saturating_add(syn_delay);
        let _ = self.engine.step_until(spoke_until);

        let mut total_winners = 0usize;
        let spoke_winner_at = spoke_until.saturating_add(1);
        let hub_idx = self.hub.hub_index;

        for area_idx in 0..self.n_areas {
            if area_idx == hub_idx {
                continue;
            }
            let cells = self.hub.areas[area_idx].cells.clone();
            let k = self.hub.areas[area_idx].effective_k();
            let scores: Vec<(CellId, f32)> = cells
                .clone()
                .map(|c| {
                    self.engine.cell_mut(c).advance_to(spoke_until);
                    (c, self.engine.cell(c).v)
                })
                .filter(|(_, v)| v.is_finite() && *v > 0.0)
                .collect();
            let winners = k_wta(&scores, k);
            self.hub.areas[area_idx].log_activity(winners.len());
            total_winners += winners.len();
            for c in cells {
                self.engine.cell_mut(c).v = 0.0;
            }
            for w in winners {
                self.engine.force_spike(w, spoke_winner_at);
            }
        }

        // Phase 2: propagate spoke winners through Hub::compose_csr into hub area.
        let hub_until = spoke_winner_at.saturating_add(syn_delay);
        let _ = self.engine.step_until(hub_until);

        let hub_cells = self.hub.areas[hub_idx].cells.clone();
        let hub_k = self.hub.areas[hub_idx].effective_k();
        let mut hub_state = Vec::with_capacity(self.hub.cells_per_area + 2);
        let mut hub_scores = Vec::with_capacity(self.hub.cells_per_area);
        for c in hub_cells.clone() {
            self.engine.cell_mut(c).advance_to(hub_until);
            let v = self.engine.cell(c).v;
            hub_state.push(v);
            if v.is_finite() && v > 0.0 {
                hub_scores.push((c, v));
            }
        }
        let hub_winners = k_wta(&hub_scores, hub_k);
        self.hub.areas[hub_idx].log_activity(hub_winners.len());
        total_winners += hub_winners.len();
        for c in hub_cells {
            self.engine.cell_mut(c).v = 0.0;
        }
        let hub_winner_at = hub_until.saturating_add(1);
        for &w in &hub_winners {
            self.engine.force_spike(w, hub_winner_at);
        }

        // Phase 3: propagate hub winners into readout_0 / readout_1.
        let readout_until = hub_winner_at.saturating_add(syn_delay + 2);
        let produced = self.engine.step_until(readout_until);
        let fired_0 = produced.as_slice().iter().any(|s| s.cell == self.readout_0);
        let fired_1 = produced.as_slice().iter().any(|s| s.cell == self.readout_1);
        let charge_0 = self.engine.last_step_charge(self.readout_0);
        let charge_1 = self.engine.last_step_charge(self.readout_1);

        if let Some(p) = probe {
            hub_state.push(charge_0);
            hub_state.push(charge_1);
            p.observe_f32(&hub_state);
        }

        let prediction = match (fired_0, fired_1) {
            (true, false) => 0u32,
            (false, true) => 1u32,
            _ => {
                let diff = charge_1 - charge_0;
                if diff.abs() > 1e-6 {
                    u32::from(diff > 0.0)
                } else {
                    u32::from(trial_rng.next_f32() >= 0.5)
                }
            }
        };

        // Phase 4: online ThreeFactor plasticity (training trials only).
        if train {
            let selected = if prediction == 0 {
                self.readout_0
            } else {
                self.readout_1
            };
            let action_at = readout_until.saturating_add(1);
            self.engine.force_spike(selected, action_at);
            let learn_until = action_at.saturating_add(syn_delay);
            let _ = self.engine.step_until(learn_until);

            match self.credit_mode {
                R2V2CreditMode::LocalThreeFactor => {
                    let r = if prediction == label { 1.0f32 } else { -1.0f32 };
                    let _ = self
                        .learner
                        .update_counted(&mut self.engine, Modulators::reward(r));
                }
                R2V2CreditMode::GradedDfa => {
                    let p1 = sigmoid(charge_1 - charge_0);
                    let y1 = label as f32;
                    let err1 = y1 - p1;
                    let err0 = (1.0 - y1) - (1.0 - p1);
                    let mut signal = self
                        .dfa
                        .as_ref()
                        .expect("graded-dfa requires FixedRandomFeedback")
                        .project(&[err0, err1]);
                    signal.set(self.readout_0, err0);
                    signal.set(self.readout_1, err1);
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                }
                R2V2CreditMode::ReinforceFb => {
                    let p1 = sigmoid(charge_1 - charge_0);
                    let a = prediction as f32;
                    let r = if prediction == label { 1.0f32 } else { -1.0f32 };
                    let rf = reinforce_term(r, a, p1);
                    let mut signal = self
                        .rfb
                        .as_ref()
                        .expect("reinforce-fb requires ReinforceFeedback")
                        .credit(rf);
                    signal.set(self.readout_0, -rf);
                    signal.set(self.readout_1, rf);
                    let _ = self
                        .learner
                        .update_with_credit_counted(&mut self.engine, &signal);
                }
            }
            clamp_engine_weights(&mut self.engine, -4.0, 4.0);
        }

        // Phase 5: clean between-trial reset of membrane state, thresholds,
        // eligibility traces, and STDP pairing state.
        self.engine.reset_state();
        for (idx, &theta) in saved_thresholds.iter().enumerate() {
            self.engine.cell_mut(idx as CellId).theta = theta;
        }
        clear_eligibility(&mut self.engine);
        self.learner.reset_full_trial_state();

        (prediction, total_winners, n_hub_cells)
    }

    fn work(&self) -> EngineWorkCounters {
        self.engine.work()
    }
}

fn clamp_engine_weights(engine: &mut Engine, lo: f32, hi: f32) {
    for edge in 0..engine.edge_w.len() {
        let w = engine.edge_w[edge].clamp(lo, hi);
        if w.to_bits() != engine.edge_w[edge].to_bits() {
            engine.edge_w[edge] = w;
            engine.syn.set_weight_keeping_delay(edge, w);
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn draw_majority_sample(rng: &mut Rng, n_areas: usize) -> (Sample, u32) {
    let mut vals = Vec::with_capacity(n_areas);
    let mut sum = 0u32;
    for _ in 0..n_areas {
        let b = if rng.next_f32() < 0.5 { 0u32 } else { 1u32 };
        sum += b;
        let noise = (rng.next_f32() - 0.5) * 0.55;
        vals.push((b as f32 + noise).clamp(0.0, 1.0));
    }
    let label = u32::from(sum * 2 > n_areas as u32);
    (Sample::with_label(vals, label), label)
}

fn draw_positive_control_sample(rng: &mut Rng, n_areas: usize) -> (Sample, u32) {
    let label = if rng.next_f32() < 0.5 { 0u32 } else { 1u32 };
    let split = (n_areas / 2).max(1);
    let mut vals = Vec::with_capacity(n_areas);
    for a in 0..n_areas {
        let high = if label == 0 { a < split } else { a >= split };
        let base = if high { 0.92f32 } else { 0.0f32 };
        let jitter = if high {
            (rng.next_f32() - 0.5) * 0.12
        } else {
            0.0
        };
        vals.push((base + jitter).clamp(0.0, 1.0));
    }
    (Sample::with_label(vals, label), label)
}

/// Execute one `(seed, n_areas)` point on `binn_engine::Engine` and audit its readout.
pub fn run_spiking_point(config: &R2V2Config, seed: u64, n_areas: usize) -> SpikingPointOutcome {
    let mut net = SpikingHubNet::new(config, seed, n_areas);
    let mut train_rng = Rng::new(seed ^ 0x71A2_0002);
    for _ in 0..config.n_train {
        let (sample, label) = draw_majority_sample(&mut train_rng, n_areas);
        let _ = net.run_trial(&sample, label, true, None, &mut train_rng);
    }

    let mut test_rng = Rng::new(seed ^ 0x7E52_0002);
    let mut probe = StimulusProbe::new();
    let mut preds = Vec::with_capacity(config.n_test);
    let mut truths = Vec::with_capacity(config.n_test);
    let mut active_sum = 0usize;
    let mut pop_sum = 0usize;

    for _ in 0..config.n_test {
        let (sample, label) = draw_majority_sample(&mut test_rng, n_areas);
        let (pred, winners, pop) =
            net.run_trial(&sample, label, false, Some(&mut probe), &mut test_rng);
        preds.push(pred == 1);
        truths.push(label == 1);
        active_sum += winners;
        pop_sum += pop;
    }

    let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));
    let activity_sparsity = Metrics::sparsity(active_sum.min(pop_sum), pop_sum.max(1));

    SpikingPointOutcome {
        accuracy: audit.accuracy,
        nnz: net.nnz,
        work: net.work(),
        activity_sparsity,
        audit,
        state_diversity: probe.state_diversity(),
    }
}

/// Execute the spiking positive-control check (trivially separable half-split task).
pub fn run_spiking_positive_control(config: &R2V2Config, seed: u64) -> SpikingPointOutcome {
    let n_areas = config.min_areas.max(2);
    let mut net = SpikingHubNet::new(config, seed ^ 0x0E51_EA52, n_areas);
    let n_train = config.n_train.max(100);
    let n_test = config.n_test.max(60);

    let mut train_rng = Rng::new(seed ^ 0x51A2_0001);
    for _ in 0..n_train {
        let (sample, label) = draw_positive_control_sample(&mut train_rng, n_areas);
        let _ = net.run_trial(&sample, label, true, None, &mut train_rng);
    }

    let mut test_rng = Rng::new(seed ^ 0x5E52_0001);
    let mut probe = StimulusProbe::new();
    let mut preds = Vec::with_capacity(n_test);
    let mut truths = Vec::with_capacity(n_test);
    let mut active_sum = 0usize;
    let mut pop_sum = 0usize;

    for _ in 0..n_test {
        let (sample, label) = draw_positive_control_sample(&mut test_rng, n_areas);
        let (pred, winners, pop) =
            net.run_trial(&sample, label, false, Some(&mut probe), &mut test_rng);
        preds.push(pred == 1);
        truths.push(label == 1);
        active_sum += winners;
        pop_sum += pop;
    }

    let audit = ReadoutAudit::new(&preds, &truths, Some(&probe));
    let activity_sparsity = Metrics::sparsity(active_sum.min(pop_sum), pop_sum.max(1));

    SpikingPointOutcome {
        accuracy: audit.accuracy,
        nnz: net.nnz,
        work: net.work(),
        activity_sparsity,
        audit,
        state_diversity: probe.state_diversity(),
    }
}

fn summarize_audits(audits: &[ReadoutAudit]) -> PointAuditSummary {
    let any_degenerate = audits.iter().any(ReadoutAudit::is_degenerate);
    let min_distinct_states = audits
        .iter()
        .filter_map(|a| a.n_distinct_states)
        .min()
        .unwrap_or(0);
    let min_distinct_predictions = audits
        .iter()
        .map(|a| a.n_distinct_predictions)
        .min()
        .unwrap_or(0);
    let mut defect_notes = Vec::new();
    for (idx, a) in audits.iter().enumerate() {
        if !a.defects.is_empty() {
            defect_notes.push(format!("seed[{idx}]: {:?}", a.defects));
        }
    }
    PointAuditSummary {
        any_degenerate,
        min_distinct_states,
        min_distinct_predictions,
        defect_notes,
    }
}

fn fit_xy_log_linear(n_areas: &[usize], ys: &[f32]) -> LogLinearFit {
    let n = n_areas.len() as f32;
    if n_areas.len() < 2 || ys.len() != n_areas.len() {
        return LogLinearFit {
            slope: 0.0,
            intercept: ys.first().copied().unwrap_or(0.0),
            r_squared: 0.0,
        };
    }
    let xs: Vec<f32> = n_areas.iter().map(|&a| (a as f32).max(1.0).ln()).collect();
    let mean_x = xs.iter().sum::<f32>() / n;
    let mean_y = ys.iter().sum::<f32>() / n;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..n_areas.len() {
        let dx = xs[i] - mean_x;
        num += dx * (ys[i] - mean_y);
        den += dx * dx;
    }
    let slope = if den.abs() < 1e-12 { 0.0 } else { num / den };
    let intercept = mean_y - slope * mean_x;
    let mut ss_tot = 0.0f32;
    let mut ss_res = 0.0f32;
    for i in 0..n_areas.len() {
        let pred = slope * xs[i] + intercept;
        ss_tot += (ys[i] - mean_y) * (ys[i] - mean_y);
        ss_res += (ys[i] - pred) * (ys[i] - pred);
    }
    let r_squared = if ss_tot < 1e-12 {
        0.0
    } else {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    };
    LogLinearFit {
        slope,
        intercept,
        r_squared,
    }
}

/// Compute mean-curve fit and per-seed slope 95% confidence interval.
pub fn compute_slope_stats(points: &[ScalingPointV2], confidence_z: f32) -> SlopeStatsV2 {
    let areas: Vec<usize> = points.iter().map(|p| p.n_areas).collect();
    let means: Vec<f32> = points.iter().map(|p| p.mean_capability).collect();
    let mean_curve_fit = fit_xy_log_linear(&areas, &means);

    let n_seeds = points
        .iter()
        .map(|p| p.seed_capabilities.len())
        .min()
        .unwrap_or(0);
    let mut seed_slopes = Vec::with_capacity(n_seeds);
    for s in 0..n_seeds {
        let ys: Vec<f32> = points.iter().map(|p| p.seed_capabilities[s]).collect();
        seed_slopes.push(fit_xy_log_linear(&areas, &ys).slope);
    }

    let (mean_slope, slope_ci95_low, slope_ci95_high) = if seed_slopes.len() > 1 {
        let m = mean(&seed_slopes);
        let half = confidence_z * std_error(&seed_slopes);
        (m, m - half, m + half)
    } else if let Some(&only) = seed_slopes.first() {
        // With 1 seed we cannot estimate between-seed variance; CI collapses to 0 lower bound
        // for safety if non-positive, or stays wide enough not to certify GO (pilot blocks GO too).
        (only, only.min(0.0), only.max(0.0))
    } else {
        (
            mean_curve_fit.slope,
            mean_curve_fit.slope.min(0.0),
            mean_curve_fit.slope.max(0.0),
        )
    };

    SlopeStatsV2 {
        mean_curve_fit,
        seed_slopes,
        mean_slope,
        slope_ci95_low,
        slope_ci95_high,
    }
}

/// Statistically bounded curve shape classifier for protocol-v2 Gate G4.
///
/// Rules (in strict precedence order):
/// 1. Any fatal [`ReadoutAudit`] defect at any point ⇒ [`CurveShapeV2::Degenerate`].
/// 2. Unconditional mid-curve collapse: `last + degrade_abs_eps < peak` ⇒ [`CurveShapeV2::Degrade`]
///    even when `last >= first`.
/// 3. Final-point 95% lower confidence bound `<= chance_floor` ⇒ [`CurveShapeV2::BelowChance`].
/// 4. Fewer than 2 area counts ⇒ [`CurveShapeV2::Plateau`].
/// 5. Positive per-seed slope whose 95% CI strictly excludes zero (`slope_ci95_low > 0.0`)
///    AND `last - first >= plateau_abs_eps` ⇒ [`CurveShapeV2::Healthy`].
/// 6. Significantly negative slope (`slope_ci95_high < 0.0`) AND `first - last > degrade_abs_eps`
///    ⇒ [`CurveShapeV2::Degrade`].
/// 7. Otherwise ⇒ [`CurveShapeV2::Plateau`].
pub fn classify_shape_v2(
    points: &[ScalingPointV2],
    slope_stats: &SlopeStatsV2,
    config: &R2V2Config,
) -> CurveShapeV2 {
    if points.iter().any(|p| p.audit.any_degenerate) {
        return CurveShapeV2::Degenerate;
    }
    if points.is_empty() {
        return CurveShapeV2::BelowChance;
    }

    let first = points.first().unwrap().mean_capability;
    let last_pt = points.last().unwrap();
    let last = last_pt.mean_capability;
    let peak = points
        .iter()
        .map(|p| p.mean_capability)
        .fold(f32::NEG_INFINITY, f32::max);

    // Unconditional mid-curve collapse detection (even when last >= first).
    if points.len() >= 2 && last + config.degrade_abs_eps < peak {
        return CurveShapeV2::Degrade;
    }

    // Final-point 95% LCB must strictly clear the preregistered chance floor.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(last_pt.ci95_low > config.chance_floor) {
        return CurveShapeV2::BelowChance;
    }

    if points.len() < 2 {
        return CurveShapeV2::Plateau;
    }

    let gain = last - first;
    if slope_stats.slope_ci95_low > 0.0 && gain >= config.plateau_abs_eps {
        CurveShapeV2::Healthy
    } else if slope_stats.slope_ci95_high < 0.0 && (first - last) > config.degrade_abs_eps {
        CurveShapeV2::Degrade
    } else {
        CurveShapeV2::Plateau
    }
}

/// Gate G4 protocol-v2 decision function.
///
/// Precedence:
/// 1. `Degenerate` if curve shape or positive control failed `ReadoutAudit`.
/// 2. `InvalidHarness` if positive control < floor or activity sparsity outside band.
/// 3. `Pilot` if `pilot` is true (`--quick` or `n_seeds < scientific_n_seeds`).
/// 4. `Go` only if `shape == CurveShapeV2::Healthy`.
/// 5. `NoGo` otherwise.
pub fn decide_g4_v2(
    shape: CurveShapeV2,
    positive_control_mean: f32,
    positive_control_degenerate: bool,
    mean_activity_sparsity: f32,
    config: &R2V2Config,
    pilot: bool,
) -> GateG4V2Decision {
    if shape == CurveShapeV2::Degenerate || positive_control_degenerate {
        return GateG4V2Decision::Degenerate;
    }
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let pc_bad = !(positive_control_mean >= config.positive_control_min_accuracy);
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let sparsity_bad = !(mean_activity_sparsity >= config.activity_sparsity_min
        && mean_activity_sparsity <= config.activity_sparsity_max);
    if pc_bad || sparsity_bad {
        return GateG4V2Decision::InvalidHarness;
    }
    if pilot {
        return GateG4V2Decision::Pilot;
    }
    if shape == CurveShapeV2::Healthy {
        GateG4V2Decision::Go
    } else {
        GateG4V2Decision::NoGo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_point(n_areas: usize, seed_caps: Vec<f32>, degenerate: bool) -> ScalingPointV2 {
        let m = mean(&seed_caps);
        let half = if seed_caps.len() > 1 {
            crate::guards::Z_95 * std_error(&seed_caps)
        } else {
            0.05
        };
        ScalingPointV2 {
            n_areas,
            mean_capability: m,
            ci95_low: (m - half).clamp(0.0, 1.0),
            ci95_high: (m + half).clamp(0.0, 1.0),
            seed_capabilities: seed_caps,
            mean_nnz: 100.0,
            mean_work: EngineWorkCounters {
                source_spikes: 100,
                synaptic_deliveries: 500,
                cell_updates: 600,
            },
            mean_activity_sparsity: 0.12,
            audit: PointAuditSummary {
                any_degenerate: degenerate,
                min_distinct_states: if degenerate { 1 } else { 20 },
                min_distinct_predictions: if degenerate { 1 } else { 2 },
                defect_notes: Vec::new(),
            },
        }
    }

    #[test]
    fn below_chance_curve_never_classifies_healthy_or_go() {
        let cfg = R2V2Config::scientific();
        let pts = vec![
            synthetic_point(
                3,
                vec![0.44, 0.45, 0.46, 0.45, 0.44, 0.46, 0.45, 0.45],
                false,
            ),
            synthetic_point(
                6,
                vec![0.47, 0.48, 0.49, 0.48, 0.47, 0.49, 0.48, 0.48],
                false,
            ),
        ];
        let stats = compute_slope_stats(&pts, cfg.confidence_z);
        assert!(stats.slope_ci95_low > 0.0, "slope is positive");
        let shape = classify_shape_v2(&pts, &stats, &cfg);
        assert_eq!(shape, CurveShapeV2::BelowChance);
        let decision = decide_g4_v2(shape, 0.90, false, 0.12, &cfg, false);
        assert_ne!(decision, GateG4V2Decision::Go);
        assert_eq!(decision, GateG4V2Decision::NoGo);
    }

    #[test]
    fn mid_curve_collapse_triggers_degrade_even_when_last_exceeds_first() {
        let cfg = R2V2Config::scientific();
        // [0.50, 0.90, 0.53]: last > first (+0.03 >= plateau_abs_eps), but collapsed from 0.90!
        let pts = vec![
            synthetic_point(3, vec![0.50; 8], false),
            synthetic_point(9, vec![0.90; 8], false),
            synthetic_point(15, vec![0.53; 8], false),
        ];
        let stats = compute_slope_stats(&pts, cfg.confidence_z);
        let shape = classify_shape_v2(&pts, &stats, &cfg);
        assert_eq!(shape, CurveShapeV2::Degrade);
        let decision = decide_g4_v2(shape, 0.90, false, 0.12, &cfg, false);
        assert_ne!(decision, GateG4V2Decision::Go);
        assert_eq!(decision, GateG4V2Decision::NoGo);
    }

    #[test]
    fn degenerate_readout_audit_rejects_even_rising_curve() {
        let cfg = R2V2Config::scientific();
        let pts = vec![
            synthetic_point(
                3,
                vec![0.60, 0.61, 0.59, 0.60, 0.61, 0.59, 0.60, 0.60],
                false,
            ),
            synthetic_point(
                9,
                vec![0.80, 0.81, 0.79, 0.80, 0.81, 0.79, 0.80, 0.80],
                true,
            ),
        ];
        let stats = compute_slope_stats(&pts, cfg.confidence_z);
        let shape = classify_shape_v2(&pts, &stats, &cfg);
        assert_eq!(shape, CurveShapeV2::Degenerate);
        let decision = decide_g4_v2(shape, 0.90, false, 0.12, &cfg, false);
        assert_eq!(decision, GateG4V2Decision::Degenerate);
    }

    #[test]
    fn healthy_curve_with_positive_slope_ci_and_above_chance_lcb_gets_go() {
        let cfg = R2V2Config::scientific();
        let pts = vec![
            synthetic_point(
                3,
                vec![0.60, 0.61, 0.59, 0.60, 0.61, 0.59, 0.60, 0.60],
                false,
            ),
            synthetic_point(
                9,
                vec![0.72, 0.73, 0.71, 0.72, 0.73, 0.71, 0.72, 0.72],
                false,
            ),
            synthetic_point(
                15,
                vec![0.82, 0.83, 0.81, 0.82, 0.83, 0.81, 0.82, 0.82],
                false,
            ),
        ];
        let stats = compute_slope_stats(&pts, cfg.confidence_z);
        assert!(stats.slope_ci95_low > 0.0);
        let shape = classify_shape_v2(&pts, &stats, &cfg);
        assert_eq!(shape, CurveShapeV2::Healthy);
        let decision = decide_g4_v2(shape, 0.90, false, 0.12, &cfg, false);
        assert_eq!(decision, GateG4V2Decision::Go);
        // Under pilot, even a healthy curve stays Pilot.
        assert_eq!(
            decide_g4_v2(shape, 0.90, false, 0.12, &cfg, true),
            GateG4V2Decision::Pilot
        );
    }

    #[test]
    fn failed_positive_control_or_sparsity_yields_invalid_harness() {
        let cfg = R2V2Config::scientific();
        assert_eq!(
            decide_g4_v2(CurveShapeV2::Healthy, 0.52, false, 0.12, &cfg, false),
            GateG4V2Decision::InvalidHarness
        );
        assert_eq!(
            decide_g4_v2(CurveShapeV2::Healthy, 0.90, false, 0.001, &cfg, false),
            GateG4V2Decision::InvalidHarness
        );
        assert_eq!(
            decide_g4_v2(CurveShapeV2::Healthy, 0.90, false, 0.80, &cfg, false),
            GateG4V2Decision::InvalidHarness
        );
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn r2_v2_refuses_without_override() {
        let cfg = R2V2Config::quick();
        let mut runner = R2V2Runner::new();
        let _ = runner.run(&cfg);
    }

    #[test]
    fn spiking_engine_integration_records_work_and_non_degenerate_probe() {
        let mut cfg = R2V2Config::quick();
        cfg.kill_gate_override = true;
        cfg.n_seeds = 1;
        cfg.n_train = 60;
        cfg.n_test = 60;
        let outcome = run_spiking_point(&cfg, cfg.seeds()[0], 6);
        assert!(
            outcome.work.source_spikes > 0,
            "Engine must record non-zero source_spikes"
        );
        assert!(
            outcome.work.synaptic_deliveries > 0,
            "Engine must record non-zero synaptic_deliveries"
        );
        assert!(
            outcome.work.cell_updates > 0,
            "Engine must record non-zero cell_updates"
        );
        assert!(
            outcome.audit.n_distinct_states.unwrap_or(0) > 1,
            "StimulusProbe must observe >1 distinct pre-readout states (got {:?})",
            outcome.audit.n_distinct_states
        );
        assert!(
            outcome.state_diversity > 0.0,
            "StimulusProbe state_diversity must be positive"
        );
    }

    #[test]
    fn spiking_positive_control_clears_floor_and_is_non_degenerate() {
        let mut cfg = R2V2Config::quick();
        cfg.kill_gate_override = true;
        let pc = run_spiking_positive_control(&cfg, cfg.seeds()[0]);
        assert!(
            !pc.audit.is_degenerate(),
            "positive control must not be degenerate: {}",
            pc.audit
        );
        assert!(
            pc.accuracy >= cfg.positive_control_min_accuracy,
            "positive control accuracy {:.4} below floor {:.2}",
            pc.accuracy,
            cfg.positive_control_min_accuracy
        );
    }

    #[test]
    fn r2_v2_quick_pilot_is_deterministic_and_supports_all_credit_modes() {
        for mode in [
            R2V2CreditMode::LocalThreeFactor,
            R2V2CreditMode::GradedDfa,
            R2V2CreditMode::ReinforceFb,
        ] {
            let mut cfg = R2V2Config::quick();
            cfg.kill_gate_override = true;
            cfg.credit_mode = mode;
            cfg.n_seeds = 1;
            cfg.n_train = 50;
            cfg.n_test = 60;
            let mut r1 = R2V2Runner::new();
            let mut r2 = R2V2Runner::new();
            let rep1 = r1.run(&cfg);
            let rep2 = r2.run(&cfg);
            assert_eq!(rep1, rep2, "mode {:?} must be deterministic", mode);
            assert!(rep1.config_hash.starts_with("r2-v2-"));
            assert_eq!(rep1.protocol_version, 2);
            assert_eq!(rep1.points.len(), 3);
            assert!(rep1.pilot);
            assert_ne!(rep1.decision, GateG4V2Decision::Go);
            let md = R2V2Runner::render_results_markdown(&rep1, &cfg);
            assert!(md.contains("binn_engine::Engine"));
            assert!(md.contains("ReadoutAudit"));
            assert!(md.contains("source_spikes"));
        }
    }
}
