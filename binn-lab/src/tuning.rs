//! Validation-driven hyperparameter tuning and sealed-split evaluation helpers for `binn-lab`.
//!
//! Re-exports [`SealedEvaluationSplit`], [`TuningCertificate`], [`TuningTrialRecord`],
//! and [`ValidationTuner`] from `binn-data`, and integrates them with `binn-lab`'s
//! [`ReadoutAudit`], [`StimulusProbe`], and [`CeilingHealth`] guards.

pub use binn_data::{
    partition_sealed_by_speaker, SealedEvaluationSplit, TuningCertificate, TuningTrialRecord,
    ValidationTuner,
};

use binn_data::{CoincidenceTask, Sample};

use crate::config::Config;
use crate::guards::{CeilingHealth, ReadoutAudit, StimulusProbe};

/// Default learning-rate grid for C1 / matched-architecture backprop baselines.
pub const DEFAULT_LR_GRID: [f32; 4] = [0.005, 0.01, 0.02, 0.05];

/// Default Adam learning-rate grid for `SharedTemporalNet` BPTT ceilings.
pub const DEFAULT_ADAM_LR_GRID: [f32; 4] = [3e-4, 1e-3, 3e-3, 1e-2];

/// Default learning-rate grid for C2 class-incremental replay baselines.
pub const DEFAULT_C2_LR_GRID: [f32; 4] = [0.05, 0.15, 0.25, 0.40];

/// Default learning-rate grid for C3 credit-depth baselines.
pub const DEFAULT_C3_LR_GRID: [f32; 4] = [0.05, 0.10, 0.20, 0.40];

/// Default learning-rate grid for SHD calibration ceilings.
pub const DEFAULT_SHD_LR_GRID: [f32; 4] = [0.005, 0.01, 0.02, 0.05];

/// Construct a deterministic [`SealedEvaluationSplit`] of C1 coincidence trials.
///
/// Uses disjoint ChaCha12 seed domains for train (`seed`), validation
/// (`seed ^ 0x5A1D_0001`), and test (`seed ^ 0x7E57_0001`). Leaves legacy
/// [`crate::runner::freeze_trials`] and [`crate::runner::FrozenSplit`]
/// completely untouched so archived hashes remain byte-identical.
pub fn freeze_sealed_trials(
    config: &Config,
    n_val: usize,
    seed: u64,
) -> SealedEvaluationSplit<(Vec<Sample>, u32)> {
    let n_val = n_val.max(1);
    let mut task_tr = CoincidenceTask::new(seed, config.sequence_len, config.max_lag);
    let train = (0..config.n_train).map(|_| task_tr.next_trial()).collect();
    let mut task_va = CoincidenceTask::new(seed ^ 0x5A1D_0001, config.sequence_len, config.max_lag);
    let val = (0..n_val).map(|_| task_va.next_trial()).collect();
    let mut task_te = CoincidenceTask::new(seed ^ 0x7E57_0001, config.sequence_len, config.max_lag);
    let test = (0..config.n_test).map(|_| task_te.next_trial()).collect();
    SealedEvaluationSplit::new(train, val, test, seed)
}

/// Result of a single sealed test evaluation paired with its [`ReadoutAudit`]
/// and [`TuningCertificate`].
#[derive(Clone, Debug)]
pub struct AuditedSealedOutcome<M> {
    pub audit: ReadoutAudit,
    pub certificate: TuningCertificate,
    pub metadata: M,
}

/// Evaluate a binary predictor once on a [`SealedEvaluationSplit`] and return
/// both its [`ReadoutAudit`] and the [`TuningCertificate`] that unlocked it.
pub fn evaluate_sealed_binary_audited<T, M>(
    split: SealedEvaluationSplit<T>,
    cert: TuningCertificate,
    eval_fn: impl FnOnce(&[T]) -> (Vec<bool>, Vec<bool>, Option<StimulusProbe>, M),
) -> AuditedSealedOutcome<M> {
    let (preds, truths, probe, metadata) = split.evaluate_once(&cert, eval_fn);
    let audit = ReadoutAudit::new(&preds, &truths, probe.as_ref());
    AuditedSealedOutcome {
        audit,
        certificate: cert,
        metadata,
    }
}

/// Combined ceiling-health assessment anchored by a [`TuningCertificate`].
#[derive(Clone, Debug)]
pub struct TunedCeilingAssessment {
    pub reference_mean: f32,
    pub treatment_mean: f32,
    pub chance: f32,
    pub health: CeilingHealth,
    pub certificate: TuningCertificate,
}

impl TunedCeilingAssessment {
    /// Evaluate ceiling health for a tuned reference arm against a treatment arm.
    pub fn evaluate(
        reference_mean: f32,
        treatment_mean: f32,
        chance: f32,
        certificate: TuningCertificate,
    ) -> Self {
        let health = CeilingHealth::evaluate(reference_mean, treatment_mean, chance);
        Self {
            reference_mean,
            treatment_mean,
            chance,
            health,
            certificate,
        }
    }

    pub fn is_usable(&self) -> bool {
        self.health.is_usable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freeze_sealed_trials_is_deterministic_and_disjoint() {
        let cfg = Config::c1_quick();
        let a = freeze_sealed_trials(&cfg, 12, 0x1234);
        let b = freeze_sealed_trials(&cfg, 12, 0x1234);
        assert_eq!(a.split_id(), b.split_id());
        assert_eq!(a.train(), b.train());
        assert_eq!(a.val(), b.val());
        assert_eq!(a.test_len(), cfg.n_test);
        assert_ne!(a.train(), a.val());
    }

    #[test]
    fn evaluate_sealed_binary_audited_integrates_readout_audit_and_ceiling_health() {
        let cfg = Config::c1_quick();
        let split = freeze_sealed_trials(&cfg, 10, 0xABCD);
        let tuner = ValidationTuner::new(0x5678);
        let (best_lr, cert) = tuner.select(
            &split,
            &DEFAULT_LR_GRID,
            |lr| format!("lr={lr}"),
            |_tr, val, &lr, _seed| {
                // Deterministic synthetic validation score peaking at 0.02.
                1.0 - (lr - 0.02).abs() + (val.len() as f32 * 0.0)
            },
        );
        assert_eq!(best_lr, 0.02);

        let outcome = evaluate_sealed_binary_audited(split, cert, |test| {
            let mut probe = StimulusProbe::new();
            let mut preds = Vec::with_capacity(test.len());
            let mut truths = Vec::with_capacity(test.len());
            for (idx, (seq, label)) in test.iter().enumerate() {
                probe.observe_f32(&[idx as f32, seq[0].values[0]]);
                let truth = *label != 0;
                preds.push(truth);
                truths.push(truth);
            }
            (preds, truths, Some(probe), best_lr)
        });
        assert!(!outcome.audit.is_degenerate());
        assert_eq!(outcome.metadata, 0.02);
        let assessment = TunedCeilingAssessment::evaluate(
            outcome.audit.accuracy,
            0.80,
            0.5,
            outcome.certificate,
        );
        assert!(assessment.is_usable());
        assert_eq!(
            assessment.certificate.candidates_scored(),
            DEFAULT_LR_GRID.len()
        );
    }

    #[test]
    fn migrated_tuned_presets_emit_ledgers_and_are_deterministic() {
        let grid = [0.01f32, 0.05];

        // 1. C1 tuned preset
        let mut c1_cfg = Config::c1_quick();
        c1_cfg.n_seeds = 1;
        c1_cfg.n_train = 12;
        c1_cfg.n_test = 8;
        c1_cfg.bptt_epochs = 2;
        c1_cfg.n_hidden = 8;
        let mut r1 = crate::Runner::new();
        let mut r2 = crate::Runner::new();
        let c1_a = r1.run_c1_tuned(&c1_cfg, &grid);
        let c1_b = r2.run_c1_tuned(&c1_cfg, &grid);
        assert_eq!(c1_a, c1_b);
        assert_eq!(
            c1_a.seeds[0].gradient_certificate.ledger().len(),
            grid.len()
        );
        assert_eq!(
            c1_a.seeds[0].eligibility_certificate.ledger().len(),
            grid.len()
        );

        // 2. Matched-architecture tuned preset
        let mut m_cfg = crate::MatchConfig::quick();
        m_cfg.base.n_seeds = 1;
        m_cfg.base.n_train = 12;
        m_cfg.base.n_test = 8;
        m_cfg.base.bptt_epochs = 2;
        m_cfg.base.n_hidden = 8;
        let mut mr1 = crate::MatchRunner::new();
        let mut mr2 = crate::MatchRunner::new();
        let m_a = mr1.run_tuned(&m_cfg, &grid);
        let m_b = mr2.run_tuned(&m_cfg, &grid);
        assert_eq!(m_a, m_b);
        assert_eq!(m_a.seeds[0].certificate.ledger().len(), grid.len());

        // 3. C2 tuned preset
        let mut c2_cfg = crate::C2Config::c2_quick();
        c2_cfg.kill_gate_override = true;
        c2_cfg.n_seeds = 1;
        let mut c2r1 = crate::C2Runner::new();
        let mut c2r2 = crate::C2Runner::new();
        let c2_a = c2r1.run_c2_tuned(&c2_cfg, &[0.15, 0.35]);
        let c2_b = c2r2.run_c2_tuned(&c2_cfg, &[0.15, 0.35]);
        assert_eq!(c2_a, c2_b);
        assert_eq!(c2_a.seeds[0].certificate.ledger().len(), 2);

        // 4. C3 tuned preset
        let mut c3_cfg = crate::C3Config::c3_quick();
        c3_cfg.kill_gate_override = true;
        c3_cfg.n_seeds = 1;
        c3_cfg.max_depth = 2;
        c3_cfg.n_train = 40;
        c3_cfg.n_test = 20;
        let mut c3r1 = crate::C3Runner::new();
        let mut c3r2 = crate::C3Runner::new();
        let c3_a = c3r1.run_c3_tuned(&c3_cfg, &[0.10, 0.20]);
        let c3_b = c3r2.run_c3_tuned(&c3_cfg, &[0.10, 0.20]);
        assert_eq!(c3_a, c3_b);
        assert_eq!(c3_a.depth_results[0].certificates[0].ledger().len(), 2);

        // 5. C3-v2 tuned preset
        let mut c3v2_cfg = crate::C3V2Config::quick();
        c3v2_cfg.kill_gate_override = true;
        c3v2_cfg.n_seeds = 1;
        c3v2_cfg.max_depth = 2;
        c3v2_cfg.n_train = 20;
        c3v2_cfg.n_test = 16;
        let mut c3v2r1 = crate::C3V2Runner::new();
        let mut c3v2r2 = crate::C3V2Runner::new();
        let c3v2_a = c3v2r1.run_tuned(&c3v2_cfg, &[0.05, 0.10]);
        let c3v2_b = c3v2r2.run_tuned(&c3v2_cfg, &[0.05, 0.10]);
        assert_eq!(c3v2_a, c3v2_b);
        assert_eq!(c3v2_a.depth_results[0].certificates[0].ledger().len(), 2);

        // 6. SHD calibration tuned preset (fixture)
        let mut shd_cfg = crate::ShdCalConfig::quick();
        shd_cfg.base.n_seeds = 1;
        shd_cfg.shd_epochs = 2;
        shd_cfg.shd_hidden = 16;
        let mut sr1 = crate::ShdCalRunner::new();
        let mut sr2 = crate::ShdCalRunner::new();
        let shd_a = sr1.run_tuned(&shd_cfg, &[0.01, 0.02]).unwrap();
        let shd_b = sr2.run_tuned(&shd_cfg, &[0.01, 0.02]).unwrap();
        assert_eq!(shd_a, shd_b);
        assert_eq!(shd_a.seeds[0].certificate.ledger().len(), 2);
    }
}
