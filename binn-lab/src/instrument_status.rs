//! Central scientific-authorization gate for the SHD instrument.

use std::path::Path;

use binn_data::ShdSplit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstrumentState {
    Uncalibrated,
    Calibrated,
}

pub const SHD_INSTRUMENT_STATE: InstrumentState = InstrumentState::Uncalibrated;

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
}

/// Zero-sized capability token proving that [`authorize_campaign`] succeeded.
///
/// The private `()` field prevents construction outside this module, so
/// unguarded callers cannot invoke [`load_authorized_shd_split`],
/// [`load_authorized_shd_split_capped`], or [`crate::ShdCalRunner::run`].
///
/// ```compile_fail
/// use binn_lab::AuthorizedCampaign;
/// let _forged = AuthorizedCampaign(());
/// ```
///
/// ```compile_fail
/// use std::path::Path;
/// use binn_lab::load_authorized_shd_split;
/// let _ = load_authorized_shd_split(Path::new("data/shd"));
/// ```
///
/// ```compile_fail
/// use binn_lab::{ShdCalConfig, ShdCalRunner};
/// let mut runner = ShdCalRunner::new();
/// let _ = runner.run(&ShdCalConfig::quick());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthorizedCampaign(());

pub fn authorize_campaign(kind: CampaignKind) -> Result<AuthorizedCampaign, String> {
    match (SHD_INSTRUMENT_STATE, kind) {
        (
            InstrumentState::Uncalibrated,
            CampaignKind::Calibration | CampaignKind::Parity | CampaignKind::HarnessValidation,
        )
        | (InstrumentState::Calibrated, _) => Ok(AuthorizedCampaign(())),
        (InstrumentState::Uncalibrated, blocked) => Err(format!(
            "SHD instrument is UNCALIBRATED; blocked {} campaign. Only calibration, parity, \
             and harness-validation work is authorized. See results/SHD_INSTRUMENT_STATUS.md",
            blocked.as_str()
        )),
    }
}

/// Load official SHD splits only after holding an [`AuthorizedCampaign`] token.
pub fn load_authorized_shd_split(
    _auth: &AuthorizedCampaign,
    dir: &Path,
) -> Result<ShdSplit, String> {
    binn_data::load_shd_split(dir)
}

/// Load capped official SHD splits only after holding an [`AuthorizedCampaign`] token.
pub fn load_authorized_shd_split_capped(
    _auth: &AuthorizedCampaign,
    dir: &Path,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<ShdSplit, String> {
    binn_data::load_shd_split_capped(dir, max_train, max_test)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authorized_campaign_token_is_zero_sized() {
        assert_eq!(std::mem::size_of::<AuthorizedCampaign>(), 0);
    }

    #[test]
    fn uncalibrated_state_allows_only_instrument_work() {
        assert!(authorize_campaign(CampaignKind::Calibration).is_ok());
        assert!(authorize_campaign(CampaignKind::Parity).is_ok());
        assert!(authorize_campaign(CampaignKind::HarnessValidation).is_ok());
        assert!(authorize_campaign(CampaignKind::LocalLearning).is_err());
        assert!(authorize_campaign(CampaignKind::Transfer).is_err());
        assert!(authorize_campaign(CampaignKind::Optimizer).is_err());
    }
}
