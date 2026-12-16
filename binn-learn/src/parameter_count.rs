//! Unified trainable parameter counting across `binn-learn` models and baselines.
//!
//! Every baseline and reference model implements [`ParameterCount`] so experiment
//! harnesses in `binn-lab` can query exact parameter counts without hand-duplicating
//! weight-dimension formulas.

/// Total trainable scalar parameter count for a model or baseline.
pub trait ParameterCount {
    /// Returns the exact number of trainable scalar parameters in `self`.
    fn n_params(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::ParameterCount;
    use crate::{
        AttentionConfig, AttentionParams, BpttBaseline, C2ReplayBaseline, EpropReference,
        MatchedArch, MatchedBroadcastErr, MatchedDeepGradient, MatchedDfa, MatchedEventProp,
        MatchedForward, MatchedGradient, MatchedLocal, MatchedRl3LayerLearnedFb,
        MatchedRl4LayerLearnedFb, MatchedRlDeepLearnedFb, MatchedRlFlat, MatchedRlGraded,
        MatchedRlLearnedFb, MatchedRlReinforceFb, MatchedRlRpe, SharedTemporalNet,
        SurrogateLifReference, DEFAULT_EPROP_BETA, DEFAULT_MATCHED_BETA, DEFAULT_SURROGATE_BETA,
    };

    #[test]
    fn parameter_count_matches_exact_formulas_across_baselines() {
        let c2 = C2ReplayBaseline::new(16, 4, 0.05, 8, 1);
        assert_eq!(ParameterCount::n_params(&c2), 4 * 17);

        let bptt = BpttBaseline::new(0.05, 1);
        assert_eq!(bptt.n_params(), 29);

        let surr = SurrogateLifReference::new(32, 0.05, DEFAULT_SURROGATE_BETA, 1);
        assert_eq!(surr.n_params(), 32 * 2 + 32 * 32 + 32 + 1);

        let eprop = EpropReference::new(32, 0.05, DEFAULT_EPROP_BETA, 1);
        assert_eq!(eprop.n_params(), 32 * 2 + 32 + 1);

        let stn = SharedTemporalNet::new(4, 8, 4, &[16, 16], 0.9, 1.0, 5.0, 1);
        assert_eq!(stn.n_params(), stn.parameter_count());

        let attn_cfg = AttentionConfig::new(16, 1).expect("attention config");
        let attn = AttentionParams::deterministic(16, 4, attn_cfg, 1).expect("attention params");
        assert_eq!(attn.n_params(), attn.parameter_count());

        let arch = MatchedArch::on(MatchedForward::Recurrent, 16, DEFAULT_MATCHED_BETA, 1);
        let expected_arch = 16 * 2 + 16 * 16 + 16 + 1;
        assert_eq!(arch.n_params(), expected_arch);
        assert_eq!(
            MatchedGradient::new(16, 0.05, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedLocal::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedBroadcastErr::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedDfa::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedEventProp::new(16, 0.05, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedRlFlat::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedRlGraded::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedRlReinforceFb::new(16, 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch
        );
        assert_eq!(
            MatchedRlRpe::new(16, 0.05, 0.001, 0.01, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch + 16 + 1
        );
        assert_eq!(
            MatchedRlLearnedFb::new(16, 0.05, 0.001, 0.01, DEFAULT_MATCHED_BETA, 1).n_params(),
            expected_arch + 16
        );
        assert_eq!(
            MatchedDeepGradient::new(&[16, 12], 0.05, 0.001, DEFAULT_MATCHED_BETA, 1).n_params(),
            16 * 2 + 12 * 16 + 12 + 1
        );
        assert_eq!(
            MatchedRlDeepLearnedFb::new(16, 12, 0.05, 0.001, 0.01, DEFAULT_MATCHED_BETA, 1)
                .n_params(),
            16 * 2 + 12 * 16 + 12 + 16 + 12
        );
        assert_eq!(
            MatchedRl3LayerLearnedFb::new(16, 12, 8, 0.05, 0.001, 0.01, DEFAULT_MATCHED_BETA, 1)
                .n_params(),
            16 * 2 + 12 * 16 + 8 * 12 + 8 + 16 + 12 + 8
        );
        assert_eq!(
            MatchedRl4LayerLearnedFb::new(16, 12, 8, 6, 0.05, 0.001, 0.01, DEFAULT_MATCHED_BETA, 1)
                .n_params(),
            16 * 2 + 12 * 16 + 8 * 12 + 6 * 8 + 6 + 16 + 12 + 8 + 6
        );
    }

    #[test]
    fn surrogate_lif_for_param_budget_matches_within_strict_tolerance() {
        for target in [300usize, 1_000, 4_200, 5_800, 16_769] {
            let a =
                SurrogateLifReference::for_param_budget(target, 0.05, DEFAULT_SURROGATE_BETA, 42);
            let b =
                SurrogateLifReference::for_param_budget(target, 0.05, DEFAULT_SURROGATE_BETA, 42);
            assert_eq!(a.hidden(), b.hidden());
            assert_eq!(a.n_params(), b.n_params());
            let rel_err = (a.n_params() as f64 - target as f64).abs() / target as f64;
            assert!(
                rel_err <= 0.10,
                "SurrogateLifReference::for_param_budget({target}) produced {} params (h={}, rel_err={rel_err:.4})",
                a.n_params(),
                a.hidden()
            );
        }
    }

    #[test]
    fn eprop_for_param_budget_matches_within_strict_tolerance() {
        for target in [50usize, 300, 1_000, 4_200, 5_800] {
            let a = EpropReference::for_param_budget(target, 0.05, DEFAULT_EPROP_BETA, 42);
            let b = EpropReference::for_param_budget(target, 0.05, DEFAULT_EPROP_BETA, 42);
            assert_eq!(a.hidden(), b.hidden());
            assert_eq!(a.n_params(), b.n_params());
            assert!(
                a.n_params().abs_diff(target) <= 2,
                "EpropReference::for_param_budget({target}) produced {} params (h={})",
                a.n_params(),
                a.hidden()
            );
        }
    }
}
