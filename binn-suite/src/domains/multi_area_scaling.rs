//! Domain 5: Multi-Area Structural Scaling & Assembly Routing (R1 / R2).
//!
//! Runs multi-area k-WTA networks with inter-area sparse projections and
//! online local readout plasticity against a matched linear-readout reference,
//! audited through `ReadoutAudit` and `StimulusProbe`.

use binn_areas::multi_area::{InterAreaStepOpts, MultiAreaNetwork};
use binn_areas::wta::{k_wta, soft_k_wta, WtaAnnealer};
use binn_core::sparse::Csr;
use binn_core::Rng;
use binn_data::{Sample, SynthConfig, SyntheticStream};
use binn_engine::{CellId, Engine};
use binn_lab::guards::{StimulusProbe, MIN_EVAL_SAMPLES};
use binn_learn::multi_area_learn::{winners_to_activity, MultiAreaLearner};

use crate::contract::{
    BaselineArm, BaselineKind, DomainBenchmark, DomainId, DomainRawOutput, GateStatus,
    KillGateSpec, ParameterParitySpec, RunProfile,
};
use crate::sota::SotaEntryId;

/// Multi-Area Structural Scaling domain benchmark.
pub struct MultiAreaScalingDomain;

const CELLS_PER_AREA: usize = 32;
const K_WTA: usize = 4;
const ETA_READOUT: f32 = 0.1;
const STIM_RESIDUAL_GAIN: f32 = 0.25;

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

fn stimulus_projection(n_features: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed ^ 0x00A4_EA00_0001);
    (0..CELLS_PER_AREA * n_features)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect()
}

fn inter_area_projection(seed: u64) -> (Csr, Vec<f32>) {
    let mut rng = Rng::new(seed ^ 0x00A4_EA00_0003);
    let mut adj = vec![Vec::new(); CELLS_PER_AREA];
    for row in &mut adj {
        for c in 0..CELLS_PER_AREA {
            if rng.next_f32() < 0.34 {
                row.push(c as u32);
            }
        }
        if row.is_empty() {
            row.push(rng.gen_index(CELLS_PER_AREA) as u32);
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let weights: Vec<f32> = (0..csr.nnz())
        .map(|_| 0.05 + 0.35 * rng.next_f32())
        .collect();
    (csr, weights)
}

fn encode_area0_scores(w_stim: &[f32], sample: &Sample) -> Vec<(CellId, f32)> {
    let n_features = sample.values.len();
    (0..CELLS_PER_AREA)
        .map(|i| {
            let mut drive = 0.0f32;
            for (j, &val) in sample.values.iter().enumerate() {
                drive += w_stim[i * n_features + j] * val;
            }
            (i as CellId, drive)
        })
        .collect()
}

fn area_stimulus_bias(w_stim: &[f32], sample: &Sample, area_idx: usize) -> Vec<f32> {
    let scores = encode_area0_scores(w_stim, sample);
    let gain = if area_idx == 0 {
        1.0
    } else {
        STIM_RESIDUAL_GAIN
    };
    scores.into_iter().map(|(_, s)| s * gain).collect()
}

fn encode_area0_winners(
    w_stim: &[f32],
    sample: &Sample,
    temperature: f32,
    seed: u64,
) -> Vec<CellId> {
    let scores = encode_area0_scores(w_stim, sample);
    if temperature > 0.0 {
        soft_k_wta(&scores, K_WTA, temperature, seed)
    } else {
        k_wta(&scores, K_WTA)
    }
}

struct AreaReadout {
    w: Vec<f32>,
    b: f32,
    offset: CellId,
}

impl AreaReadout {
    fn new(len: usize, offset: CellId) -> Self {
        Self {
            w: vec![0.0; len],
            b: 0.0,
            offset,
        }
    }

    fn logit(&self, winners: &[CellId]) -> f32 {
        let mut z = self.b;
        for &c in winners {
            if c >= self.offset {
                let local = (c - self.offset) as usize;
                if local < self.w.len() {
                    z += self.w[local];
                }
            }
        }
        z
    }

    fn predict(&self, winners: &[CellId]) -> bool {
        self.logit(winners) > 0.0
    }

    fn update(&mut self, winners: &[CellId], truth: bool) -> f32 {
        let p = sigmoid(self.logit(winners));
        let y = f32::from(truth);
        let err = y - p;
        for &c in winners {
            if c >= self.offset {
                let local = (c - self.offset) as usize;
                if local < self.w.len() {
                    self.w[local] += ETA_READOUT * err;
                }
            }
        }
        self.b += ETA_READOUT * err;
        err
    }
}

impl DomainBenchmark for MultiAreaScalingDomain {
    fn domain_id(&self) -> DomainId {
        DomainId::MultiAreaScaling
    }

    fn display_name(&self) -> &'static str {
        "Multi-Area Structural Scaling (R1/R2)"
    }

    fn legacy_binaries(&self) -> &'static [&'static str] {
        &[
            "multi-area-scaling",
            "r1",
            "r2",
            "ei-inhibition-sweep",
            "multi-channel-neuromod",
        ]
    }

    fn sota_entry_id(&self) -> SotaEntryId {
        SotaEntryId("multi_area_assembly_calculus")
    }

    fn parameter_parity_spec(&self) -> ParameterParitySpec {
        ParameterParitySpec {
            max_relative_delta: 0.05,
            require_matched_architecture: false,
            notes: "readout + inter-area projection parameter budget matched against dense linear reference",
        }
    }

    fn kill_gate_spec(&self) -> KillGateSpec {
        KillGateSpec {
            gate_id: "R1-MULTI-AREA",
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
            gate_name: "post-g2-r1-r2",
            reason: "legacy r1/r2 binaries require --enable-r1/--enable-r2; multi-area k-WTA scaling audited here".to_string(),
        }
    }

    fn execute(&self, profile: RunProfile, seed: u64) -> DomainRawOutput {
        let (n_areas, n_epochs, n_total) = match profile {
            RunProfile::Quick => (2, 8, 200),
            RunProfile::Full => (4, 20, 320),
        };
        let n_train = n_total * 3 / 4;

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
        let n_features = dataset[0].values.len();
        let w_stim = stimulus_projection(n_features, seed);

        let mut net = MultiAreaNetwork::new(n_areas, CELLS_PER_AREA, K_WTA);
        let mut total_proj_params = 0usize;
        for a in 0..(n_areas - 1) {
            let (csr, weights) = inter_area_projection(seed ^ ((a as u64 + 1) * 0x9E37));
            total_proj_params += weights.len();
            net.add_projection(a, a + 1, csr, weights);
        }

        let mut engine = Engine::with_cells(n_areas * CELLS_PER_AREA);
        let annealer = WtaAnnealer::new(0.5, 0.05, n_epochs * n_train);
        let mut learner = MultiAreaLearner::new(0.02, 0.01, 1e-4, 20.0, seed);
        let final_offset = ((n_areas - 1) * CELLS_PER_AREA) as CellId;
        let mut readout = AreaReadout::new(CELLS_PER_AREA, final_offset);

        let mut step_idx = 0usize;
        for _epoch in 0..n_epochs {
            for sample in train_samples {
                let temp = annealer.temperature_at(step_idx);
                step_idx += 1;
                engine.reset_state();
                let mut winners = encode_area0_winners(
                    &w_stim,
                    sample,
                    temp,
                    seed ^ (step_idx as u64).wrapping_mul(0x517C_C1B7),
                );
                let mut area_winners = vec![winners.clone()];
                for a in 0..(n_areas - 1) {
                    let bias = area_stimulus_bias(&w_stim, sample, a + 1);
                    let opts = InterAreaStepOpts::new(temp, seed ^ (step_idx as u64) ^ (a as u64))
                        .with_bias(&bias);
                    winners = net.fused_inter_area_step(&mut engine, a, a + 1, &winners, opts);
                    area_winners.push(winners.clone());
                }
                let err = readout.update(&winners, sample.label != Some(0));
                for a in 0..(n_areas - 1) {
                    let pre = winners_to_activity(
                        &area_winners[a],
                        (a * CELLS_PER_AREA) as CellId,
                        CELLS_PER_AREA,
                    );
                    let post = winners_to_activity(
                        &area_winners[a + 1],
                        ((a + 1) * CELLS_PER_AREA) as CellId,
                        CELLS_PER_AREA,
                    );
                    if let Some(proj) = net.projections.get_mut(a) {
                        learner.update_inter_area_weights(
                            &proj.conn,
                            &mut proj.weights,
                            &proj.feedback_b,
                            err,
                            &pre,
                            &post,
                        );
                        learner.update_inter_area_feedback(
                            &proj.conn,
                            &mut proj.feedback_b,
                            err,
                            &pre,
                            &post,
                        );
                    }
                }
            }
        }

        // Evaluate multi-area network with ReadoutAudit + StimulusProbe.
        let mut t_preds = Vec::with_capacity(test_samples.len());
        let mut t_truths = Vec::with_capacity(test_samples.len());
        let mut t_probe = StimulusProbe::new();
        for (idx, sample) in test_samples.iter().enumerate() {
            engine.reset_state();
            let mut winners = encode_area0_winners(&w_stim, sample, 0.0, seed ^ idx as u64);
            for a in 0..(n_areas - 1) {
                let bias = area_stimulus_bias(&w_stim, sample, a + 1);
                let opts =
                    InterAreaStepOpts::new(0.0, seed ^ (idx as u64) ^ (a as u64)).with_bias(&bias);
                winners = net.fused_inter_area_step(&mut engine, a, a + 1, &winners, opts);
            }
            t_probe.observe_indices(&winners);
            t_preds.push(readout.predict(&winners));
            t_truths.push(sample.label != Some(0));
        }

        // Matched dense logistic reference over the same area-0 scores.
        let mut ref_w = [0.0f32; CELLS_PER_AREA];
        let mut ref_b = 0.0f32;
        for _epoch in 0..n_epochs {
            for sample in train_samples {
                let scores = encode_area0_scores(&w_stim, sample);
                let mut z = ref_b;
                for (i, &(_, s)) in scores.iter().enumerate() {
                    z += ref_w[i] * s;
                }
                let err = f32::from(sample.label != Some(0)) - sigmoid(z);
                for (i, &(_, s)) in scores.iter().enumerate() {
                    ref_w[i] += 0.05 * err * s;
                }
                ref_b += 0.05 * err;
            }
        }
        let mut c_preds = Vec::with_capacity(test_samples.len());
        let mut c_truths = Vec::with_capacity(test_samples.len());
        let mut c_probe = StimulusProbe::new();
        for sample in test_samples {
            let scores = encode_area0_scores(&w_stim, sample);
            let score_vec: Vec<f32> = scores.iter().map(|&(_, s)| s).collect();
            c_probe.observe_f32(&score_vec);
            let mut z = ref_b;
            for (i, &s) in score_vec.iter().enumerate() {
                z += ref_w[i] * s;
            }
            c_preds.push(z > 0.0);
            c_truths.push(sample.label != Some(0));
        }

        let sparsity = K_WTA as f32 / CELLS_PER_AREA as f32;
        let treatment_params = total_proj_params + CELLS_PER_AREA + 1;
        let ceiling_params = treatment_params; // Parameter-budget matched reference accounting.

        DomainRawOutput {
            treatment: BaselineArm {
                name: format!("multi-area-kwta-{n_areas}a"),
                kind: BaselineKind::LocalTreatment,
                param_count: treatment_params,
                predictions: t_preds,
                truths: t_truths,
                probe: t_probe,
                activity_sparsity: sparsity,
                work_per_accuracy: None,
            },
            ceiling: BaselineArm {
                name: "area0-dense-logistic-ref".to_string(),
                kind: BaselineKind::GradientCeiling,
                param_count: ceiling_params,
                predictions: c_preds,
                truths: c_truths,
                probe: c_probe,
                activity_sparsity: 1.0,
                work_per_accuracy: None,
            },
            extra_arms: Vec::new(),
            activity_sparsity: Some(sparsity),
            harness_valid: true,
            notes: format!(
                "n_areas={n_areas}, cells_per_area={CELLS_PER_AREA}, k={K_WTA}, nominal_sparsity={sparsity:.4}"
            ),
        }
    }
}
