//! Central scientific-authorization gate and per-dataset calibration registry
//! for SHD, N-MNIST, and DVS128 Gesture instruments.
//!
//! Each dataset tracks its own [`InstrumentState`] independently so calibrating
//! one dataset unlocks `LocalLearning`, `Transfer`, and `Optimizer` campaigns
//! for that dataset only, without affecting uncalibrated datasets.

use std::collections::BTreeMap;

/// Supported neuromorphic benchmark datasets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DatasetId {
    Shd,
    Nmnist,
    DvsGesture,
}

impl DatasetId {
    pub const ALL: [Self; 3] = [Self::Shd, Self::Nmnist, Self::DvsGesture];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shd => "shd",
            Self::Nmnist => "nmnist",
            Self::DvsGesture => "dvs-gesture",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Shd => "SHD",
            Self::Nmnist => "N-MNIST",
            Self::DvsGesture => "DVS128 Gesture",
        }
    }

    pub fn from_str_id(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "shd" => Ok(Self::Shd),
            "nmnist" | "n-mnist" => Ok(Self::Nmnist),
            "dvs-gesture" | "dvs_gesture" | "dvs128" | "dvs128-gesture" => Ok(Self::DvsGesture),
            other => Err(format!(
                "unknown dataset `{other}` (expected one of: shd, nmnist, dvs-gesture)"
            )),
        }
    }

    pub const fn n_classes(self) -> usize {
        match self {
            Self::Shd => 20,
            Self::Nmnist => 10,
            Self::DvsGesture => 11,
        }
    }

    pub const fn chance_baseline(self) -> f32 {
        match self {
            Self::Shd => 1.0 / 20.0,
            Self::Nmnist => 1.0 / 10.0,
            Self::DvsGesture => 1.0 / 11.0,
        }
    }

    /// Clean 3-seed BPTT calibration floor grounded in published SOTA targets:
    /// - SHD: `>= 0.80` (vs 96.26% Zenke Lab leaderboard)
    /// - N-MNIST: `>= 0.90` (vs 97.7% BitFair benchmark)
    /// - DVS128 Gesture: `>= 0.80` (vs 96.5% BitFair benchmark)
    pub const fn calibration_floor(self) -> f32 {
        match self {
            Self::Shd => 0.80,
            Self::Nmnist => 0.90,
            Self::DvsGesture => 0.80,
        }
    }

    /// Published SOTA reference accuracy for provenance reporting.
    pub const fn published_sota_reference(self) -> f32 {
        match self {
            Self::Shd => 0.9626,
            Self::Nmnist => 0.977,
            Self::DvsGesture => 0.965,
        }
    }
}

/// Convenience accessor for a dataset's clean BPTT calibration floor.
pub const fn dataset_calibration_floor(dataset: DatasetId) -> f32 {
    dataset.calibration_floor()
}

/// Minimum clean BPTT reference seeds required for calibration point #4.
pub const MIN_CALIBRATION_SEEDS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstrumentState {
    Uncalibrated,
    Calibrated,
}

/// Default compile-time state for SHD (preserved for backward compatibility with
/// existing SHD campaign binaries and `campaign_gate_refuse.rs`).
pub const SHD_INSTRUMENT_STATE: InstrumentState = InstrumentState::Uncalibrated;

/// Default compile-time state for any dataset prior to passing its 5-point gate.
pub const fn default_instrument_state(dataset: DatasetId) -> InstrumentState {
    match dataset {
        DatasetId::Shd => SHD_INSTRUMENT_STATE,
        DatasetId::Nmnist => InstrumentState::Uncalibrated,
        DatasetId::DvsGesture => InstrumentState::Uncalibrated,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CampaignKind {
    Calibration,
    Parity,
    HarnessValidation,
    LocalLearning,
    Transfer,
    Optimizer,
}

impl CampaignKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Parity => "parity",
            Self::HarnessValidation => "harness-validation",
            Self::LocalLearning => "local-learning",
            Self::Transfer => "transfer",
            Self::Optimizer => "optimizer",
        }
    }

    pub const fn allowed_while_uncalibrated(self) -> bool {
        matches!(
            self,
            Self::Calibration | Self::Parity | Self::HarnessValidation
        )
    }
}

/// 5-point calibration checklist from `results/SHD_INSTRUMENT_STATUS.md`,
/// enforced independently per dataset before unlocking local-learning campaigns.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationChecklist {
    /// 1. Canonical data and fixture parity verified (fingerprint + manifest).
    pub canonical_data_and_fixture_parity: bool,
    /// 2. Matched forward and gradient parity verified.
    pub forward_and_gradient_parity: bool,
    /// 3. Reference reproduction verified.
    pub reference_reproduction: bool,
    /// 4. Clean BPTT reference seed accuracies (requires >= 3 seeds, each >= floor).
    pub clean_bptt_seed_accuracies: Vec<f32>,
    /// 5. Readout anti-degeneracy and activity-sparsity health checks passed.
    pub readout_and_sparsity_healthy: bool,
}

impl CalibrationChecklist {
    /// Return a list of unmet calibration criteria for `dataset`. Empty iff PASS.
    pub fn unmet_criteria(&self, dataset: DatasetId) -> Vec<String> {
        let mut unmet = Vec::new();
        if !self.canonical_data_and_fixture_parity {
            unmet.push("1. canonical data and fixture parity".into());
        }
        if !self.forward_and_gradient_parity {
            unmet.push("2. forward and gradient parity".into());
        }
        if !self.reference_reproduction {
            unmet.push("3. reference reproduction".into());
        }
        let floor = dataset.calibration_floor();
        if self.clean_bptt_seed_accuracies.len() < MIN_CALIBRATION_SEEDS {
            unmet.push(format!(
                "4. clean BPTT seeds ({} < required {MIN_CALIBRATION_SEEDS})",
                self.clean_bptt_seed_accuracies.len()
            ));
        } else if self
            .clean_bptt_seed_accuracies
            .iter()
            .any(|&acc| !acc.is_finite() || acc < floor)
        {
            unmet.push(format!(
                "4. clean BPTT seeds below floor {floor:.2} ({:?})",
                self.clean_bptt_seed_accuracies
            ));
        }
        if !self.readout_and_sparsity_healthy {
            unmet.push("5. readout and activity-sparsity health checks".into());
        }
        unmet
    }

    pub fn passes(&self, dataset: DatasetId) -> bool {
        self.unmet_criteria(dataset).is_empty()
    }
}

/// Per-dataset calibration record held inside [`InstrumentRegistry`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetCalibrationRecord {
    pub state: InstrumentState,
    pub checklist: Option<CalibrationChecklist>,
}

/// Per-dataset calibration registry tracking independent authorization gates
/// across SHD, N-MNIST, and DVS128 Gesture.
#[derive(Clone, Debug, PartialEq)]
pub struct InstrumentRegistry {
    records: BTreeMap<DatasetId, DatasetCalibrationRecord>,
}

impl Default for InstrumentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl InstrumentRegistry {
    /// Initialize all datasets to their default compile-time states (`Uncalibrated`).
    pub fn new() -> Self {
        let mut records = BTreeMap::new();
        for dataset in DatasetId::ALL {
            records.insert(
                dataset,
                DatasetCalibrationRecord {
                    state: default_instrument_state(dataset),
                    checklist: None,
                },
            );
        }
        Self { records }
    }

    pub fn state(&self, dataset: DatasetId) -> InstrumentState {
        self.records
            .get(&dataset)
            .map_or(InstrumentState::Uncalibrated, |r| r.state)
    }

    pub fn record(&self, dataset: DatasetId) -> Option<&DatasetCalibrationRecord> {
        self.records.get(&dataset)
    }

    /// Evaluate a 5-point [`CalibrationChecklist`] for `dataset` and update its
    /// [`InstrumentState`] independently of other datasets.
    ///
    /// Transitions `dataset` to [`InstrumentState::Calibrated`] if and only if
    /// all 5 points pass; otherwise keeps it [`InstrumentState::Uncalibrated`]
    /// and returns the unmet criteria.
    pub fn record_calibration(
        &mut self,
        dataset: DatasetId,
        checklist: CalibrationChecklist,
    ) -> Result<InstrumentState, String> {
        let unmet = checklist.unmet_criteria(dataset);
        if unmet.is_empty() {
            self.records.insert(
                dataset,
                DatasetCalibrationRecord {
                    state: InstrumentState::Calibrated,
                    checklist: Some(checklist),
                },
            );
            Ok(InstrumentState::Calibrated)
        } else {
            self.records.insert(
                dataset,
                DatasetCalibrationRecord {
                    state: InstrumentState::Uncalibrated,
                    checklist: Some(checklist),
                },
            );
            Err(format!(
                "{} calibration incomplete; unmet checklist items: {}",
                dataset.display_name(),
                unmet.join("; ")
            ))
        }
    }

    /// Authorize or block `kind` for `dataset` according to its independent state.
    pub fn authorize(&self, dataset: DatasetId, kind: CampaignKind) -> Result<(), String> {
        authorize_state(dataset, self.state(dataset), kind)
    }
}

fn authorize_state(
    dataset: DatasetId,
    state: InstrumentState,
    kind: CampaignKind,
) -> Result<(), String> {
    match (state, kind) {
        (InstrumentState::Calibrated, _) => Ok(()),
        (InstrumentState::Uncalibrated, k) if k.allowed_while_uncalibrated() => Ok(()),
        (InstrumentState::Uncalibrated, blocked) => Err(format!(
            "{} instrument is UNCALIBRATED; blocked {} campaign. Only calibration, parity, \
             and harness-validation work is authorized. See results/SHD_INSTRUMENT_STATUS.md",
            dataset.display_name(),
            blocked.as_str()
        )),
    }
}

/// Authorize a campaign for `dataset` against its default compile-time state.
pub fn authorize_campaign_for(dataset: DatasetId, kind: CampaignKind) -> Result<(), String> {
    authorize_state(dataset, default_instrument_state(dataset), kind)
}

/// Backward-compatible SHD campaign authorization gate.
pub fn authorize_campaign(kind: CampaignKind) -> Result<(), String> {
    authorize_campaign_for(DatasetId::Shd, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passing_checklist(dataset: DatasetId) -> CalibrationChecklist {
        let floor = dataset.calibration_floor();
        CalibrationChecklist {
            canonical_data_and_fixture_parity: true,
            forward_and_gradient_parity: true,
            reference_reproduction: true,
            clean_bptt_seed_accuracies: vec![floor + 0.01, floor + 0.02, floor + 0.03],
            readout_and_sparsity_healthy: true,
        }
    }

    #[test]
    fn uncalibrated_state_allows_only_instrument_work() {
        for dataset in DatasetId::ALL {
            assert!(authorize_campaign_for(dataset, CampaignKind::Calibration).is_ok());
            assert!(authorize_campaign_for(dataset, CampaignKind::Parity).is_ok());
            assert!(authorize_campaign_for(dataset, CampaignKind::HarnessValidation).is_ok());
            assert!(authorize_campaign_for(dataset, CampaignKind::LocalLearning).is_err());
            assert!(authorize_campaign_for(dataset, CampaignKind::Transfer).is_err());
            assert!(authorize_campaign_for(dataset, CampaignKind::Optimizer).is_err());
        }
        assert!(authorize_campaign(CampaignKind::LocalLearning).is_err());
    }

    #[test]
    fn calibrating_one_dataset_unlocks_only_that_dataset() {
        let mut reg = InstrumentRegistry::new();
        assert_eq!(reg.state(DatasetId::Shd), InstrumentState::Uncalibrated);
        assert_eq!(reg.state(DatasetId::Nmnist), InstrumentState::Uncalibrated);
        assert_eq!(
            reg.state(DatasetId::DvsGesture),
            InstrumentState::Uncalibrated
        );

        let state = reg
            .record_calibration(DatasetId::Nmnist, passing_checklist(DatasetId::Nmnist))
            .unwrap();
        assert_eq!(state, InstrumentState::Calibrated);

        // N-MNIST is unlocked for all campaign kinds.
        assert!(reg
            .authorize(DatasetId::Nmnist, CampaignKind::LocalLearning)
            .is_ok());
        assert!(reg
            .authorize(DatasetId::Nmnist, CampaignKind::Transfer)
            .is_ok());
        assert!(reg
            .authorize(DatasetId::Nmnist, CampaignKind::Optimizer)
            .is_ok());

        // SHD and DVS128 Gesture remain independently blocked.
        assert!(reg
            .authorize(DatasetId::Shd, CampaignKind::LocalLearning)
            .is_err());
        assert!(reg
            .authorize(DatasetId::DvsGesture, CampaignKind::LocalLearning)
            .is_err());
    }

    #[test]
    fn five_point_checklist_enforces_dataset_specific_floors_and_three_seeds() {
        assert!((DatasetId::Shd.calibration_floor() - 0.80).abs() < 1e-6);
        assert!((DatasetId::Nmnist.calibration_floor() - 0.90).abs() < 1e-6);
        assert!((DatasetId::DvsGesture.calibration_floor() - 0.80).abs() < 1e-6);

        let mut reg = InstrumentRegistry::new();
        // 0.85 passes SHD (0.80) but fails N-MNIST (0.90).
        let mut checklist = passing_checklist(DatasetId::Nmnist);
        checklist.clean_bptt_seed_accuracies = vec![0.85, 0.86, 0.87];
        assert!(reg
            .record_calibration(DatasetId::Nmnist, checklist.clone())
            .is_err());
        assert_eq!(reg.state(DatasetId::Nmnist), InstrumentState::Uncalibrated);

        // Same accuracies pass SHD (floor 0.80).
        assert_eq!(
            reg.record_calibration(DatasetId::Shd, checklist).unwrap(),
            InstrumentState::Calibrated
        );

        // Fewer than 3 seeds fails even if above floor.
        let mut two_seeds = passing_checklist(DatasetId::DvsGesture);
        two_seeds.clean_bptt_seed_accuracies = vec![0.95, 0.96];
        assert!(reg
            .record_calibration(DatasetId::DvsGesture, two_seeds)
            .is_err());
    }
}
