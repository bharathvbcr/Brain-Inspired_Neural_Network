//! Integration tests for the preregistered `local-credit-temporal-v4` benchmark.

use binn_learn::local_credit_temporal::{
    generate_rate_immune_dataset, summarize_arm, AdaptiveStepRule, BpttRefNet, Connectivity,
    ThreeFactorDelayNet, DEFAULT_HIDDEN, D_MAX, LOCAL_CREDIT_TEMPORAL_V4_ID,
    LOCAL_CREDIT_TEMPORAL_V4_SHA256, LR_GRID, RING_BUFFER_LEN, TEST_SEEDS, VAL_SEEDS,
};
use rayon::prelude::*;

#[test]
fn protocol_v4_constants_are_preregistered() {
    assert_eq!(LOCAL_CREDIT_TEMPORAL_V4_ID, "local-credit-temporal-v4");
    assert_eq!(
        LOCAL_CREDIT_TEMPORAL_V4_SHA256,
        "da88c7fbcb0bde429fff32c1eafe7593015cee207e65e98f1c10e42ff79372eb"
    );
    assert_eq!(LR_GRID, [0.002, 0.005, 0.015, 0.05]);
    assert_eq!(VAL_SEEDS, [1001, 1002, 1003]);
    assert_eq!(TEST_SEEDS.len(), 12);
    assert_eq!(TEST_SEEDS[0], 2001);
    assert_eq!(TEST_SEEDS[11], 2012);
    assert_eq!(D_MAX, 16);
    assert_eq!(RING_BUFFER_LEN, 17);
}

#[test]
fn three_factor_delay_clears_dense_and_sparse80_gates_across_12_seeds() {
    let n_train_quartets = 32;
    let n_test_quartets = 32;
    let epochs = 25;

    for (connectivity, bptt_lr, local_lr) in [
        (Connectivity::Dense, 0.005f32, 0.015f32),
        (Connectivity::Sparse80, 0.015f32, 0.050f32),
    ] {
        let pairs: Vec<(f32, f32)> = TEST_SEEDS
            .par_iter()
            .map(|&seed| {
                let train = generate_rate_immune_dataset(n_train_quartets, seed);
                let test = generate_rate_immune_dataset(n_test_quartets, seed ^ 0x7E57);

                let mut bptt = BpttRefNet::new(DEFAULT_HIDDEN, connectivity, seed);
                bptt.train(&train, epochs, bptt_lr, seed);
                let b_acc = bptt.accuracy(&test);

                let mut local = ThreeFactorDelayNet::new(DEFAULT_HIDDEN, connectivity, seed);
                local.train(
                    &train,
                    epochs,
                    local_lr,
                    AdaptiveStepRule::MatchedAdam,
                    seed,
                );
                let l_acc = local.accuracy(&test);
                (b_acc, l_acc)
            })
            .collect();

        let bptt_accs: Vec<f32> = pairs.iter().map(|p| p.0).collect();
        let local_accs: Vec<f32> = pairs.iter().map(|p| p.1).collect();
        let bptt_mean = bptt_accs.iter().sum::<f32>() / bptt_accs.len() as f32;
        let local_summary = summarize_arm(local_lr, local_accs, bptt_mean);

        assert!(
            bptt_mean >= 0.90,
            "{}: bptt-ref mean {:.4} below 0.90",
            connectivity.label(),
            bptt_mean
        );
        assert!(
            local_summary.gap_closed >= 0.80,
            "{}: three-factor-delay-2026 gap_closed {:.3} below 0.80 (mean={:.4}, bptt={:.4})",
            connectivity.label(),
            local_summary.gap_closed,
            local_summary.mean_accuracy,
            bptt_mean
        );
        assert!(
            local_summary.lcb_95 >= 0.80,
            "{}: three-factor-delay-2026 95% LCB {:.4} below 0.80 (mean={:.4}, se={:.4})",
            connectivity.label(),
            local_summary.lcb_95,
            local_summary.mean_accuracy,
            local_summary.std_error
        );
    }
}
