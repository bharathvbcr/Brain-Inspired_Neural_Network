//! Canonical parameter-counting interface for all `binn-learn` models and baselines.
//!
//! Every baseline and reference struct in `binn-learn` implements [`ParameterCount`]
//! so benchmark harnesses in `binn-lab` never hand-code parameter formulas or omit
//! auxiliary feedback / critic matrices from budget disclosure.

/// Exact trainable and auxiliary parameter counts for a learner or baseline model.
pub trait ParameterCount {
    /// Number of trainable forward / recurrent / readout parameters (weights + biases).
    fn n_params(&self) -> usize;

    /// Number of auxiliary parameters outside the forward path (e.g., fixed or learned
    /// feedback matrices, critic weights). Defaults to `0` for models without extra
    /// feedback or critic parameters.
    fn aux_params(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::ParameterCount;
    use crate::{
        AttentionConfig, AttentionParams, BpttBaseline, C2ReplayBaseline, EpropReference,
        MatchedArch, MatchedBroadcastErr, MatchedDeepGradient, MatchedDfa, MatchedEventProp,
        MatchedForward, MatchedGradient, MatchedLocal, MatchedRl3LayerLearnedFb,
        MatchedRl4LayerLearnedFb, MatchedRlDeepLearnedFb, MatchedRlFlat, MatchedRlGraded,
        MatchedRlLearnedFb, MatchedRlReinforceFb, MatchedRlRpe, SharedTemporalNet, ShdAlifArch,
        ShdAlifArm, ShdAlifConfig, ShdAlifRule, ShdArmWeights, ShdBroadcastPm1, ShdDfa,
        ShdEpropCeiling, ShdExample, ShdMatchedWeights, ShdRlLearnedFb, ShdRlReinforceFb,
        ShdSuperSpikeCeiling, ShdTrainConfig, SurrogateLifReference,
    };

    #[test]
    fn core_baselines_report_exact_parameter_counts() {
        let c2 = C2ReplayBaseline::new(16, 4, 0.05, 10, 1);
        assert_eq!(ParameterCount::n_params(&c2), 4 * (16 + 1));
        assert_eq!(c2.n_params(), ParameterCount::n_params(&c2));
        assert_eq!(c2.aux_params(), 0);

        let slif = SurrogateLifReference::new(12, 0.05, 5.0, 2);
        assert_eq!(slif.n_params(), 12 * 2 + 12 * 12 + 12 + 1);
        assert_eq!(slif.aux_params(), 0);

        let bptt = BpttBaseline::new(0.05, 3);
        assert_eq!(bptt.n_params(), 4 * 2 + 4 * 4 + 4 + 1);
        assert_eq!(bptt.aux_params(), 0);

        let eprop = EpropReference::new(10, 0.05, 5.0, 4);
        assert_eq!(eprop.n_params(), 10 * 2 + 10 + 1);
        assert_eq!(eprop.aux_params(), 0);

        let net = SharedTemporalNet::new(6, 8, 4, &[10, 8], 0.9, 1.0, 5.0, 5);
        let expected_net = (10 * 6 + 10) + (8 * 10 + 8) + (4 * 8 + 4);
        assert_eq!(net.n_params(), expected_net);
        assert_eq!(net.parameter_count(), expected_net);
        assert_eq!(net.aux_params(), 0);

        let cfg = AttentionConfig::new(8, 2).expect("valid attention config");
        let attn = AttentionParams::deterministic(16, 4, cfg, 6).expect("valid attention");
        let expected_attn = 16 * 8 + 2 * 4 * 8 * 8 + 4 * 8;
        assert_eq!(attn.n_params(), expected_attn);
        assert_eq!(attn.parameter_count(), expected_attn);
        assert_eq!(attn.iter_all().count(), expected_attn);
        assert_eq!(attn.aux_params(), 0);
    }

    #[test]
    fn matched_baselines_report_exact_and_aux_parameter_counts() {
        let h = 16;
        let expected_arch = h * 2 + h * h + h + 1;

        let arch = MatchedArch::on(MatchedForward::Recurrent, h, 5.0, 1);
        assert_eq!(arch.n_params(), expected_arch);
        assert_eq!(arch.aux_params(), 0);

        let grad = MatchedGradient::new(h, 0.05, 5.0, 1);
        assert_eq!(grad.n_params(), expected_arch);
        assert_eq!(grad.aux_params(), 0);

        let local = MatchedLocal::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(local.n_params(), expected_arch);
        assert_eq!(local.aux_params(), 0);

        let bc = MatchedBroadcastErr::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(bc.n_params(), expected_arch);
        assert_eq!(bc.aux_params(), 0);

        let dfa = MatchedDfa::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(dfa.n_params(), expected_arch);
        assert_eq!(dfa.aux_params(), h);

        let ep = MatchedEventProp::new(h, 0.05, 5.0, 1);
        assert_eq!(ep.n_params(), expected_arch);
        assert_eq!(ep.aux_params(), 0);

        let deep_grad = MatchedDeepGradient::new(&[8, 6, 4], 0.05, 0.001, 5.0, 1);
        assert_eq!(deep_grad.n_params(), 8 * 2 + 6 * 8 + 4 * 6 + 4 + 1);
        assert_eq!(deep_grad.aux_params(), 0);

        let rl_flat = MatchedRlFlat::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(rl_flat.n_params(), expected_arch);
        assert_eq!(rl_flat.aux_params(), 0);

        let rl_graded = MatchedRlGraded::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(rl_graded.n_params(), expected_arch);
        assert_eq!(rl_graded.aux_params(), 0);

        let rl_rfb = MatchedRlReinforceFb::new(h, 0.05, 0.001, 5.0, 1);
        assert_eq!(rl_rfb.n_params(), expected_arch);
        assert_eq!(rl_rfb.aux_params(), h);

        let rl_rpe = MatchedRlRpe::new(h, 0.05, 0.001, 0.01, 5.0, 1);
        assert_eq!(rl_rpe.n_params(), expected_arch);
        assert_eq!(rl_rpe.aux_params(), h + 1);

        let rl_lfb = MatchedRlLearnedFb::new(h, 0.05, 0.001, 0.01, 5.0, 1);
        assert_eq!(rl_lfb.n_params(), expected_arch);
        assert_eq!(rl_lfb.aux_params(), h);

        let rl_deep = MatchedRlDeepLearnedFb::new(8, 6, 0.05, 0.001, 0.01, 5.0, 1);
        assert_eq!(rl_deep.n_params(), 8 * 2 + 6 * 8 + 6);
        assert_eq!(rl_deep.aux_params(), 8 + 6);

        let rl_3l = MatchedRl3LayerLearnedFb::new(8, 6, 4, 0.05, 0.001, 0.01, 5.0, 1);
        assert_eq!(rl_3l.n_params(), 8 * 2 + 6 * 8 + 4 * 6 + 4);
        assert_eq!(rl_3l.aux_params(), 8 + 6 + 4);

        let rl_4l = MatchedRl4LayerLearnedFb::new(8, 6, 4, 3, 0.05, 0.001, 0.01, 5.0, 1);
        assert_eq!(rl_4l.n_params(), 8 * 2 + 6 * 8 + 4 * 6 + 3 * 4 + 3);
        assert_eq!(rl_4l.aux_params(), 8 + 6 + 4 + 3);
    }

    #[test]
    fn shd_baselines_report_exact_parameter_counts() {
        let ex = ShdExample {
            frames: vec![0.0; 4 * 8],
            t: 4,
            n_in: 8,
            label: 0,
        };
        let cfg = ShdTrainConfig {
            hidden: 10,
            n_classes: 3,
            lr: 0.05,
            beta: 5.0,
            epochs: 1,
        };
        let expected = 10 * 8 + 3 * 10 + 3;

        let bc = ShdBroadcastPm1::new(&ex, cfg, 1);
        assert_eq!(bc.n_params(), expected);
        assert_eq!(bc.aux_params(), 0);

        let dfa = ShdDfa::new(&ex, cfg, 1);
        assert_eq!(dfa.n_params(), expected);
        assert_eq!(dfa.aux_params(), 10 * 3);

        let rfb = ShdRlReinforceFb::new(&ex, cfg, 1);
        assert_eq!(rfb.n_params(), expected);
        assert_eq!(rfb.aux_params(), 10);

        let lfb = ShdRlLearnedFb::new(&ex, cfg, 1);
        assert_eq!(lfb.n_params(), expected);
        assert_eq!(lfb.aux_params(), 10);

        let eprop = ShdEpropCeiling::new(&ex, cfg, 1);
        assert_eq!(eprop.n_params(), expected);
        assert_eq!(eprop.aux_params(), 0);

        let ss = ShdSuperSpikeCeiling::new(&ex, cfg, 1);
        assert_eq!(ss.n_params(), expected);
        assert_eq!(ss.aux_params(), 0);

        let mw = ShdMatchedWeights::deterministic(8, 10, 3, 1);
        assert_eq!(mw.n_params(), expected);
        assert_eq!(mw.aux_params(), 0);

        let aw = ShdArmWeights::new(
            mw.clone(),
            crate::MatchedArm::parse("ff+fixed").expect("valid arm"),
            Vec::new(),
        )
        .expect("valid arm weights");
        assert_eq!(aw.n_params(), expected);
        assert_eq!(aw.aux_params(), 0);

        let alif_cfg = ShdAlifConfig::feedforward_fixed(10, 3, 0.05, 1);
        let alif_arch = ShdAlifArch::new(&ex, &alif_cfg, 1);
        assert_eq!(alif_arch.n_params(), 10 * 8 + 10 * 10 + 3 * 10 + 3);
        let alif_arm = ShdAlifArm::new(&ex, &alif_cfg, ShdAlifRule::Dfa, 1);
        assert_eq!(alif_arm.n_params(), 10 * 8 + 10 * 10 + 3 * 10 + 3);
        assert_eq!(alif_arm.aux_params(), 10 * 3);
    }
}
