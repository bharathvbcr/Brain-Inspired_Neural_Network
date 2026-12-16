//! Domain 6: Event-Driven Sparse Efficiency & F5 Work-per-Accuracy (U18–U20 / Gate G5).
//!
//! Verifies deterministic partitioned-engine parity (`Engine::step_until` vs
//! `Engine::step_until_partitioned`) and measures sparse k-WTA live-engine
//! readout accuracy alongside F5 `activity != compute` accounting.

use binn_areas::wta::{soft_k_wta, WtaAnnealer};
use binn_core::sparse::Csr;
use binn_core::Rng;
use binn_data::{Metrics, Sample, SynthConfig, SyntheticStream, WorkCosts, WorkCounters};
use binn_engine::{CellId, Engine, PartitionPlan};
use binn_lab::guards::{StimulusProbe, MIN_EVAL_SAMPLES};

use crate::contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParitySpec, RunProfile,
};
use crate::sota::SotaEntryId;

/// Event-Driven Sparse Efficiency domain benchmark.
pub struct SparseEfficiencyDomain;

const HIDDEN: usize = 64;
const K_WTA: usize = 8;
const STIM_TICKS: u64 = 6;
const INPUT_GAIN: f32 = 0.35;

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

fn input_projection(n_features: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed ^ 0x1_9E37_79B9);
    (0..HIDDEN * n_features)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect()
}

fn present_stimulus(
    engine: &mut Engine,
    w_in: &[f32],
    sample: &Sample,
) -> (Vec<(CellId, f32)>, u64) {
    engine.reset_state();
    let n_features = sample.values.len();
    let mut deliveries = 0u64;
    for t in 0..STIM_TICKS {
        for i in 0..HIDDEN {
            let mut drive = 0.0f32;
            for (j, &val) in sample.values.iter().enumerate() {
                drive += w_in[i * n_features + j] * val;
            }
            let amount = drive * INPUT_GAIN;
            if amount.abs() > 1e-6 {
                engine.inject_weighted(i as CellId, 0, t, amount);
                deliveries += 1;
            }
        }
    }
    engine.step_until(STIM_TICKS);
    let scores = (0..HIDDEN as CellId)
        .map(|id| {
            let c = engine.cell(id);
            (id, c.v + c.dendritic_coincidence_score())
        })
        .collect();
    (scores, deliveries)
}

fn check_partitioned_parity(n_cells: usize) -> bool {
    let conn = Csr::from_adjacency(&(0..n_cells).map(|_| Vec::<u32>::new()).collect::<Vec<_>>());
    let weights: Vec<f32> = Vec::new();
    let mut seq = Engine::with_cells(n_cells);
    seq.set_connectivity(conn.clone(), weights.clone());
    let mut par = Engine::with_cells(n_cells);
    par.set_connectivity(conn.clone(), weights);

    for c in (0..n_cells).step_by(4) {
        seq.force_spike(c as CellId, 1);
        par.force_spike(c as CellId, 1);
    }
    let seq_spikes = seq.step_until(16);
    let plan = PartitionPlan::degree_balanced(&conn, 4);
    let (par_spikes, _) = par.step_until_partitioned_profiled(16, &plan);
    seq_spikes == par_spikes && seq.work() == par.work()
}

impl DomainBenchmark for SparseEfficiencyDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::SparseEfficiency
    }

    fn display_name(&self) -> &'static str {
        "Event-Driven Sparse Efficiency (G5/F5)"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &["efficiency", "extensions"]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("sparse_efficiency_loihi_ref")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.0,
            require_matched_architecture: true,
            notes: "identical HIDDEN=64 readout weight vector for sparse k-WTA vs dense readout",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "G5-EFFICIENCY",
            min_accuracy: 0.65,
            min_eval_samples: MIN_EVAL_SAMPLES,
            chance_rate: 0.50,
            min_sparsity: 0.01,
            max_sparsity: 0.50,
            requires_ceiling_health: false,
        }
    }

    fn gate_status(&self) -> GateStatus {
        GateStatus::LegacyGated {
            gate_name: "post-g2-u20",
            reason: "legacy efficiency binary requires --enable-efficiency; partitioned parity & F5 efficiency audited here".to_string(),
        }
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let (n_cells_parity, n_epochs, n_total) = match profile {
            RunProfile::Quick => (64, 5, 180),
            RunProfile::Full => (256, 12, 320),
        };
        let parity_ok = check_partitioned_parity(n_cells_parity);
        let n_train = n_total * 2 / 3;

        let mut stream = SyntheticStream::new(SynthConfig {
            seed,
            n_features: 8,
            n_classes: 2,
            sequence_len: 1,
            difficulty: 0.15,
            depth: 1,
        });
        let dataset: Vec<Sample> = (0..n_total).map(|_| stream.next_sample()).collect();
        let (train_samples, test_samples) = dataset.split_at(n_train);
        let w_in = input_projection(dataset[0].values.len(), seed);

        let mut engine = Engine::with_cells(HIDDEN);
        let annealer = WtaAnnealer::new(0.4, 0.05, n_epochs * n_train);
        let mut sparse_w = vec![0.0f32; HIDDEN];
        let mut sparse_b = 0.0f32;
        let mut dense_w = vec![0.0f32; HIDDEN];
        let mut dense_b = 0.0f32;

        let mut step_idx = 0usize;
        for _ in 0..n_epochs {
            for sample in train_samples {
                let temp = annealer.temperature_at(step_idx);
                step_idx += 1;
                let (scores, _) = present_stimulus(&mut engine, &w_in, sample);
                let winners = soft_k_wta(&scores, K_WTA, temp, seed ^ step_idx as u64);
                let y = f32::from(sample.label != Some(0));

                // Sparse k-WTA readout update.
                let mut z_s = sparse_b;
                for &id in &winners {
                    z_s += sparse_w[id as usize];
                }
                let err_s = y - sigmoid(z_s);
                for &id in &winners {
                    sparse_w[id as usize] += 0.08 * err_s;
                }
                sparse_b += 0.08 * err_s;

                // Dense readout ceiling update.
                let mut z_d = dense_b;
                for &(id, s) in &scores {
                    z_d += dense_w[id as usize] * s;
                }
                let err_d = y - sigmoid(z_d);
                for &(id, s) in &scores {
                    dense_w[id as usize] += 0.05 * err_d * s;
                }
                dense_b += 0.05 * err_d;
            }
        }

        let mut t_preds = Vec::with_capacity(test_samples.len());
        let mut t_truths = Vec::with_capacity(test_samples.len());
        let mut t_probe = StimulusProbe::new();
        let mut c_preds = Vec::with_capacity(test_samples.len());
        let mut c_truths = Vec::with_capacity(test_samples.len());
        let mut c_probe = StimulusProbe::new();

        let mut total_deliveries = 0u64;
        let mut total_spikes = 0u64;
        let mut correct_sparse = 0usize;

        for (idx, sample) in test_samples.iter().enumerate() {
            let (scores, deliveries) = present_stimulus(&mut engine, &w_in, sample);
            total_deliveries += deliveries;
            total_spikes += K_WTA as u64;
            let winners = soft_k_wta(&scores, K_WTA, 0.0, seed ^ idx as u64);
            t_probe.observe_indices(&winners);
            let score_vals: Vec<f32> = scores.iter().map(|&(_, s)| s).collect();
            c_probe.observe_f32(&score_vals);

            let truth = sample.label != Some(0);
            let mut z_s = sparse_b;
            for &id in &winners {
                z_s += sparse_w[id as usize];
            }
            let pred_s = z_s > 0.0;
            if pred_s == truth {
                correct_sparse += 1;
            }
            t_preds.push(pred_s);
            t_truths.push(truth);

            let mut z_d = dense_b;
            for &(id, s) in &scores {
                z_d += dense_w[id as usize] * s;
            }
            c_preds.push(z_d > 0.0);
            c_truths.push(truth);
        }

        let sparsity = K_WTA as f32 / HIDDEN as f32;
        let acc = correct_sparse as f64 / test_samples.len().max(1) as f64;
        let counters = WorkCounters {
            source_spikes: total_spikes,
            synaptic_deliveries: total_deliveries,
            ..WorkCounters::default()
        };
        let f5 = Metrics::activity_compute_account(counters, WorkCosts::unit(), HIDDEN, sparsity);
        let wpa = if acc > 1e-6 {
            Some(f5.event_work / acc)
        } else {
            None
        };
        let params = HIDDEN + 1;

        DomainRawOutput {
            treatment: BaselineArm {
                name: "sparse-kwta-live-engine".to_string(),
                kind: BaselineKind::LocalTreatment,
                param_count: params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: sparsity,
                work_per_accuracy: wpa,
            },
            ceiling: BaselineArm {
                name: "dense-membrane-readout".to_string(),
                kind: BaselineKind::GradientCeiling,
                param_count: params,
                predictions: c_preds,
                truths: c_truths,
                probe: c_probe,
                activity_sparsity: 1.0,
                work_per_accuracy: None,
            },
            extra_arms: Vec::new(),
            activity_sparsity: Some(sparsity),
            harness_valid: parity_ok,
            notes: format!(
                "partitioned_parity={parity_ok}, f5_event_work={:.1}, work_vs_activity_ratio={:.2}",
                f5.event_work, f5.work_vs_activity_ratio
            ),
        }
    }
}
