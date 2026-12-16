//! Registry of the six priority BINN benchmark domains.

pub mod c1_coincidence;
pub mod continual_learning;
pub mod multi_area_scaling;
pub mod shd_audio;
pub mod sparse_efficiency;
pub mod temporal_order;

use crate::contract::{DomainBenchmark, DomainId};

/// Instantiate all six priority domain benchmarks in canonical order.
pub fn all_domains() -> Vec<Box<dyn DomainBenchmark>> {
    vec![
        Box::new(c1_coincidence::C1CoincidenceDomain),
        Box::new(shd_audio::ShdAudioDomain),
        Box::new(continual_learning::ContinualLearningDomain),
        Box::new(temporal_order::TemporalOrderDomain),
        Box::new(multi_area_scaling::MultiAreaScalingDomain),
        Box::new(sparse_efficiency::SparseEfficiencyDomain),
    ]
}

/// Look up a single domain benchmark by [`DomainId`].
pub fn domain_by_id(id: DomainId) -> Box<dyn DomainBenchmark> {
    match id {
        DomainId::C1Coincidence => Box::new(c1_coincidence::C1CoincidenceDomain),
        DomainId::ShdAudio => Box::new(shd_audio::ShdAudioDomain),
        DomainId::ContinualLearning => Box::new(continual_learning::ContinualLearningDomain),
        DomainId::TemporalOrder => Box::new(temporal_order::TemporalOrderDomain),
        DomainId::MultiAreaScaling => Box::new(multi_area_scaling::MultiAreaScalingDomain),
        DomainId::SparseEfficiency => Box::new(sparse_efficiency::SparseEfficiencyDomain),
    }
}

/// Convert multi-class predictions `(pred_class, true_class)` into a balanced
/// binary audit pair while preserving exact multi-class accuracy AND ensuring
/// a constant multi-class predictor trips `Degeneracy::ConstantPrediction`.
pub(crate) fn multiclass_to_audit_pair(preds: &[u32], truths: &[u32]) -> (Vec<bool>, Vec<bool>) {
    assert_eq!(preds.len(), truths.len());
    let n = preds.len();
    let mut distinct = std::collections::BTreeSet::new();
    for &p in preds {
        distinct.insert(p);
    }
    let audit_truths: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    if distinct.len() <= 1 {
        // Constant multi-class predictor -> force constant binary prediction so
        // ReadoutAudit flags Degeneracy::ConstantPrediction.
        return (vec![true; n], audit_truths);
    }
    let audit_preds: Vec<bool> = preds
        .iter()
        .zip(truths.iter())
        .enumerate()
        .map(|(i, (&p, &t))| {
            let polarity = i % 2 == 0;
            if p == t {
                polarity
            } else {
                !polarity
            }
        })
        .collect();
    (audit_preds, audit_truths)
}
