//! `GateAdapter` trait and canonical G2–G5 adapters wrapping `binn-lab` runners.

use binn_core::Csr;
use binn_data::{Metrics, WorkCosts};
use binn_engine::{Engine, PartitionPlan};
use binn_lab::{C2Config, C2Runner, Config, FalsificationControls, R2Config, R2Runner, Runner};

use crate::manifest::{ControlId, GateId};

/// Raw pre-falsification verdict reported by a gate adapter before negative
/// controls and mechanistic ablations are checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawGateVerdict {
    Pass,
    Pilot,
    Fail,
}

impl RawGateVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Pilot => "PILOT",
            Self::Fail => "FAIL",
        }
    }
}

/// Single-seed observation returned by a [`GateAdapter`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeedObservation {
    pub seed: u64,
    /// Primary capability / accuracy metric (higher is better; in `[0, 1]`).
    pub primary_metric: f32,
    /// Optional secondary metric (e.g. forgetting, scaling slope, work/accuracy).
    pub secondary_metric: Option<f32>,
    pub secondary_metric_name: Option<&'static str>,
    pub activity_sparsity: Option<f32>,
    pub n_params: usize,
    pub n_eval_samples: usize,
}

/// Unified interface implemented by every gate harness audited by `binn-falsify`.
pub trait GateAdapter {
    fn gate_id(&self) -> GateId;
    fn name(&self) -> &'static str;
    fn config_hash(&self) -> String;
    fn seeds(&self) -> Vec<u64>;
    fn chance_level(&self) -> f32;
    fn primary_metric_name(&self) -> &'static str;
    fn is_quick(&self) -> bool;
    fn raw_verdict(&self, baseline_obs: &[SeedObservation]) -> RawGateVerdict;
    fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation;
}

/// Construct the canonical adapter for `gate`.
pub fn build_adapter(gate: GateId, quick: bool) -> Box<dyn GateAdapter> {
    match gate {
        GateId::G2 => Box::new(G2Adapter::new(quick)),
        GateId::G3 => Box::new(G3Adapter::new(quick)),
        GateId::G4 => Box::new(G4Adapter::new(quick)),
        GateId::G5 => Box::new(G5Adapter::new(quick)),
    }
}

/// Gate G2 adapter wrapping `binn_lab::Runner` (C1 coincidence task).
pub struct G2Adapter {
    config: Config,
    runner: Runner,
}

impl G2Adapter {
    pub fn new(quick: bool) -> Self {
        let config = if quick {
            Config::c1_quick()
        } else {
            Config::c1_default()
        };
        Self {
            config,
            runner: Runner::new(),
        }
    }
}

impl GateAdapter for G2Adapter {
    fn gate_id(&self) -> GateId {
        GateId::G2
    }

    fn name(&self) -> &'static str {
        "G2 / C1 Spiking Coincidence"
    }

    fn config_hash(&self) -> String {
        self.config.hash_string()
    }

    fn seeds(&self) -> Vec<u64> {
        self.config.seeds()
    }

    fn chance_level(&self) -> f32 {
        0.5
    }

    fn primary_metric_name(&self) -> &'static str {
        "accuracy"
    }

    fn is_quick(&self) -> bool {
        self.config.quick
    }

    fn raw_verdict(&self, baseline_obs: &[SeedObservation]) -> RawGateVerdict {
        if self.config.quick || baseline_obs.len() < self.config.scientific_n_seeds {
            return RawGateVerdict::Pilot;
        }
        let mean_acc = mean_primary(baseline_obs);
        if mean_acc > 0.55 {
            RawGateVerdict::Pass
        } else {
            RawGateVerdict::Fail
        }
    }

    fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation {
        let controls = control
            .map(ControlId::to_controls)
            .unwrap_or_else(FalsificationControls::baseline);
        let out = self
            .runner
            .run_c1_seed_with_controls(&self.config, seed, true, &controls);
        SeedObservation {
            seed,
            primary_metric: out.accuracy,
            secondary_metric: Some(out.budget.work_per_accuracy as f32),
            secondary_metric_name: Some("work_per_accuracy"),
            activity_sparsity: Some(out.activity_sparsity),
            n_params: out.n_params,
            n_eval_samples: out.n_test,
        }
    }
}

/// Gate G3 adapter wrapping `binn_lab::C2Runner` (class-incremental continual learning).
pub struct G3Adapter {
    config: C2Config,
    runner: C2Runner,
}

impl G3Adapter {
    pub fn new(quick: bool) -> Self {
        let mut config = if quick {
            C2Config::c2_quick()
        } else {
            C2Config::c2_default()
        };
        config.kill_gate_override = true;
        Self {
            config,
            runner: C2Runner::new(),
        }
    }
}

impl GateAdapter for G3Adapter {
    fn gate_id(&self) -> GateId {
        GateId::G3
    }

    fn name(&self) -> &'static str {
        "G3 / C2 Class-Incremental Continual Learning"
    }

    fn config_hash(&self) -> String {
        self.config.hash_string()
    }

    fn seeds(&self) -> Vec<u64> {
        self.config.seeds()
    }

    fn chance_level(&self) -> f32 {
        1.0 / self.config.stream.n_classes.max(1) as f32
    }

    fn primary_metric_name(&self) -> &'static str {
        "final_accuracy"
    }

    fn is_quick(&self) -> bool {
        self.config.quick
    }

    fn raw_verdict(&self, baseline_obs: &[SeedObservation]) -> RawGateVerdict {
        if self.config.quick || baseline_obs.len() < self.config.scientific_n_seeds {
            return RawGateVerdict::Pilot;
        }
        let mean_acc = mean_primary(baseline_obs);
        if mean_acc > self.chance_level() + 0.05 {
            RawGateVerdict::Pass
        } else {
            RawGateVerdict::Fail
        }
    }

    fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation {
        let controls = control
            .map(ControlId::to_controls)
            .unwrap_or_else(FalsificationControls::baseline);
        let out = self
            .runner
            .run_c2_seed_with_controls(&self.config, seed, &controls);
        SeedObservation {
            seed,
            primary_metric: out.final_accuracy,
            secondary_metric: Some(out.mean_forgetting),
            secondary_metric_name: Some("mean_forgetting"),
            activity_sparsity: Some(out.mean_overlap),
            n_params: out.n_params,
            n_eval_samples: out.n_test,
        }
    }
}

/// Gate G4 adapter wrapping `binn_lab::R2Runner` (multi-area scaling curve).
pub struct G4Adapter {
    config: R2Config,
    runner: R2Runner,
}

impl G4Adapter {
    pub fn new(quick: bool) -> Self {
        let mut config = if quick {
            R2Config::r2_quick()
        } else {
            R2Config::r2_default()
        };
        config.kill_gate_override = true;
        Self {
            config,
            runner: R2Runner::new(),
        }
    }
}

impl GateAdapter for G4Adapter {
    fn gate_id(&self) -> GateId {
        GateId::G4
    }

    fn name(&self) -> &'static str {
        "G4 / R2 Multi-Area Scaling Curve"
    }

    fn config_hash(&self) -> String {
        self.config.hash_string()
    }

    fn seeds(&self) -> Vec<u64> {
        self.config.seeds()
    }

    fn chance_level(&self) -> f32 {
        0.5
    }

    fn primary_metric_name(&self) -> &'static str {
        "mean_capability"
    }

    fn is_quick(&self) -> bool {
        self.config.quick
    }

    fn raw_verdict(&self, baseline_obs: &[SeedObservation]) -> RawGateVerdict {
        if self.config.quick || baseline_obs.len() < self.config.scientific_n_seeds {
            return RawGateVerdict::Pilot;
        }
        let mean_slope = baseline_obs
            .iter()
            .filter_map(|o| o.secondary_metric)
            .sum::<f32>()
            / baseline_obs.len().max(1) as f32;
        if mean_slope > 0.0 && mean_primary(baseline_obs) > 0.55 {
            RawGateVerdict::Pass
        } else {
            RawGateVerdict::Fail
        }
    }

    fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation {
        let controls = control
            .map(ControlId::to_controls)
            .unwrap_or_else(FalsificationControls::baseline);
        let out = self
            .runner
            .run_r2_seed_with_controls(&self.config, seed, &controls);
        SeedObservation {
            seed,
            primary_metric: out.mean_capability,
            secondary_metric: Some(out.slope),
            secondary_metric_name: Some("log_linear_slope"),
            activity_sparsity: None,
            n_params: out.mean_nnz.round() as usize,
            n_eval_samples: out.n_test,
        }
    }
}

/// Gate G5 adapter wrapping the efficiency harness (`experiments/efficiency.rs:L57-L111`)
/// with partitioned engine parity and F5 activity-vs-compute work accounting.
pub struct G5Adapter {
    config: Config,
    runner: Runner,
    parity_ok: bool,
}

impl G5Adapter {
    pub fn new(quick: bool) -> Self {
        let config = if quick {
            Config::c1_quick()
        } else {
            Config::c1_default()
        };
        let parity_ok = check_partitioned_parity(if quick { 64 } else { 128 });
        Self {
            config,
            runner: Runner::new(),
            parity_ok,
        }
    }
}

impl GateAdapter for G5Adapter {
    fn gate_id(&self) -> GateId {
        GateId::G5
    }

    fn name(&self) -> &'static str {
        "G5 / U18-U20 Throughput & Efficiency"
    }

    fn config_hash(&self) -> String {
        format!("g5-{}", self.config.hash_string())
    }

    fn seeds(&self) -> Vec<u64> {
        self.config.seeds()
    }

    fn chance_level(&self) -> f32 {
        0.5
    }

    fn primary_metric_name(&self) -> &'static str {
        "local_accuracy"
    }

    fn is_quick(&self) -> bool {
        self.config.quick
    }

    fn raw_verdict(&self, baseline_obs: &[SeedObservation]) -> RawGateVerdict {
        if !self.parity_ok {
            return RawGateVerdict::Fail;
        }
        if self.config.quick || baseline_obs.len() < self.config.scientific_n_seeds {
            return RawGateVerdict::Pilot;
        }
        let mean_acc = mean_primary(baseline_obs);
        if mean_acc > 0.55 {
            RawGateVerdict::Pass
        } else {
            RawGateVerdict::Fail
        }
    }

    fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation {
        let controls = control
            .map(ControlId::to_controls)
            .unwrap_or_else(FalsificationControls::baseline);
        let out = self
            .runner
            .run_c1_seed_with_controls(&self.config, seed, true, &controls);
        let f5 = Metrics::activity_compute_account(
            out.budget.work,
            WorkCosts::unit(),
            out.budget.n_cells,
            out.activity_sparsity,
        );
        SeedObservation {
            seed,
            primary_metric: out.accuracy,
            secondary_metric: Some(f5.work_vs_activity_ratio as f32),
            secondary_metric_name: Some("work_vs_activity_ratio"),
            activity_sparsity: Some(out.activity_sparsity),
            n_params: out.n_params,
            n_eval_samples: out.n_test,
        }
    }
}

fn mean_primary(obs: &[SeedObservation]) -> f32 {
    if obs.is_empty() {
        return 0.0;
    }
    obs.iter().map(|o| o.primary_metric).sum::<f32>() / obs.len() as f32
}

/// Deterministic partitioned-vs-sequential engine parity check (mirroring U18).
fn check_partitioned_parity(n_cells: usize) -> bool {
    let mut rows = vec![Vec::new(); n_cells];
    for (i, row) in rows.iter_mut().enumerate() {
        row.push(((i + 1) % n_cells) as u32);
        row.push(((i + 7) % n_cells) as u32);
    }
    let csr = Csr::from_adjacency(&rows);
    let weights = vec![0.6f32; csr.nnz()];

    let mut seq = Engine::with_cells(n_cells);
    seq.set_connectivity(csr.clone(), weights.clone());
    let mut par = Engine::with_cells(n_cells);
    par.set_connectivity(csr.clone(), weights);

    for i in (0..n_cells).step_by(4) {
        seq.inject(i as u32, 0, 1);
        par.inject(i as u32, 0, 1);
    }

    let plan = PartitionPlan::degree_balanced(&csr, 4);
    let seq_spikes = seq.step_until(20);
    let par_spikes = par.step_until_partitioned(20, &plan);
    seq_spikes.as_slice() == par_spikes.as_slice()
}
