//! Reproducible multi-seed (N = 8) evaluation for
//! `results/PREREG_2026-12-14_RATE_ELIGIBILITY_REPAIR.md`.
//!
//! Run in release mode to print the full table of mean ± std accuracies,
//! modulator RMS ratios (both normalised and raw transport), and early-spike
//! gradient cosines:
//!
//! ```text
//! cargo test --locked --release -p binn-learn --test rate_eligibility_repair_eval -- --ignored --nocapture
//! ```

use binn_core::Rng;
use binn_learn::{
    EpropReference, GradientExample, MatchedBroadcastErr, MatchedDfa, MatchedForward,
    MatchedGradient, MatchedLocal, MatchedRlGraded, MatchedRlLearnedFb, MatchedRlReinforceFb,
    ModulatorScale, ShdBroadcastPm1, ShdDfa, ShdEpropCeiling, ShdExample, ShdRlLearnedFb,
    ShdRlReinforceFb, ShdSuperSpikeCeiling, ShdTrainConfig, DEFAULT_MATCHED_BETA,
    REFERENCE_SEQUENCE_LEN,
};

const SEEDS: [u64; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

fn mean_std(xs: &[f32]) -> (f32, f32) {
    let n = xs.len() as f32;
    let m = xs.iter().sum::<f32>() / n;
    let var = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / (n - 1.0).max(1.0);
    (m, var.sqrt())
}

fn disjoint_shd_fixture(
    n: usize,
    n_in: usize,
    t: usize,
    classes: usize,
    seed: u64,
) -> Vec<ShdExample> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let label = rng.gen_index(classes) as u32;
            let mut frames = vec![0.0f32; t * n_in];
            for _ in 0..(t / 3).max(1) {
                let tt = rng.gen_index(t);
                let c = (label as usize * 3 + rng.gen_index(3)) % n_in;
                frames[tt * n_in + c] = 1.0;
            }
            ShdExample {
                frames,
                t,
                n_in,
                label,
            }
        })
        .collect()
}

fn early_onset_shd_fixture(
    n: usize,
    n_in: usize,
    t: usize,
    active_window: usize,
    classes: usize,
    seed: u64,
) -> Vec<ShdExample> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let label = rng.gen_index(classes) as u32;
            let mut frames = vec![0.0f32; t * n_in];
            for _ in 0..6 {
                let tt = rng.gen_index(active_window);
                let c = (label as usize * 3 + rng.gen_index(3)) % n_in;
                frames[tt * n_in + c] = 1.0;
            }
            ShdExample {
                frames,
                t,
                n_in,
                label,
            }
        })
        .collect()
}

fn gen_coincidence(n: usize, seed: u64) -> Vec<GradientExample> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut x1 = [0.0f32; REFERENCE_SEQUENCE_LEN];
        let mut x2 = [0.0f32; REFERENCE_SEQUENCE_LEN];
        let t1 = rng.gen_index(REFERENCE_SEQUENCE_LEN);
        x1[t1] = 1.0;
        let coincident = rng.next_f32() < 0.5;
        let t2 = if coincident {
            if t1 + 1 < REFERENCE_SEQUENCE_LEN && rng.next_f32() < 0.5 {
                t1 + 1
            } else if t1 > 0 {
                t1 - 1
            } else {
                t1
            }
        } else {
            let mut t = rng.gen_index(REFERENCE_SEQUENCE_LEN);
            while (t as isize - t1 as isize).abs() <= 1 {
                t = rng.gen_index(REFERENCE_SEQUENCE_LEN);
            }
            t
        };
        x2[t2] = 1.0;
        let y = if (t1 as isize - t2 as isize).abs() <= 1 {
            1.0
        } else {
            0.0
        };
        out.push((x1, x2, y));
    }
    out
}

fn load_binnshd1(path: &str) -> Vec<ShdExample> {
    let bytes = std::fs::read(path).expect("read BINNSHD1 fixture");
    assert_eq!(&bytes[0..8], b"BINNSHD1");
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let t = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let n_in = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let mut off = 20usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let label = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        off += 4;
        let mut frames = Vec::with_capacity(t * n_in);
        for _ in 0..(t * n_in) {
            frames.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        out.push(ShdExample {
            frames,
            t,
            n_in,
            label,
        });
    }
    out
}

#[test]
#[ignore]
fn preregistered_eight_seed_evaluation() {
    println!("=== 1. SHD Disjoint Fixture (T=16, N_IN=24, C=5, epochs=60, 8 seeds) ===");
    let train16 = disjoint_shd_fixture(120, 24, 16, 5, 11);
    let test16 = disjoint_shd_fixture(60, 24, 16, 5, 12);
    for &hidden in &[24usize, 64, 128] {
        let cfg = ShdTrainConfig {
            hidden,
            n_classes: 5,
            lr: 0.05,
            beta: 5.0,
            epochs: 60,
        };
        let mut ss_acc = Vec::new();
        let mut ep_norm_acc = Vec::new();
        let mut ep_raw_acc = Vec::new();
        let mut dfa_acc = Vec::new();
        let mut pm1_acc = Vec::new();
        let mut rlb_acc = Vec::new();
        let mut rll_acc = Vec::new();
        let mut dfa_mod = ModulatorScale::new();
        let mut ep_norm_mod = ModulatorScale::new();
        let mut ep_raw_mod = ModulatorScale::new();

        for &seed in &SEEDS {
            ss_acc.push(
                ShdSuperSpikeCeiling::new(&train16[0], cfg, seed)
                    .train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            let mut ep_n = ShdEpropCeiling::new(&train16[0], cfg, seed);
            ep_norm_acc.push(
                ep_n.train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            ep_norm_mod.merge(&ep_n.modulator_scale());

            let mut ep_r = ShdEpropCeiling::new(&train16[0], cfg, seed).with_raw_transport();
            ep_raw_acc.push(
                ep_r.train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            ep_raw_mod.merge(&ep_r.modulator_scale());

            let mut dfa = ShdDfa::new(&train16[0], cfg, seed);
            dfa_acc.push(
                dfa.train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            dfa_mod.merge(&dfa.modulator_scale());

            pm1_acc.push(
                ShdBroadcastPm1::new(&train16[0], cfg, seed)
                    .train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            rlb_acc.push(
                ShdRlReinforceFb::new(&train16[0], cfg, seed)
                    .train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
            rll_acc.push(
                ShdRlLearnedFb::new(&train16[0], cfg, seed)
                    .train_and_evaluate(cfg.epochs, &train16, &test16)
                    .accuracy,
            );
        }
        let (ss_m, ss_s) = mean_std(&ss_acc);
        let (en_m, en_s) = mean_std(&ep_norm_acc);
        let (er_m, er_s) = mean_std(&ep_raw_acc);
        let (df_m, df_s) = mean_std(&dfa_acc);
        let (pm_m, pm_s) = mean_std(&pm1_acc);
        let (rb_m, rb_s) = mean_std(&rlb_acc);
        let (rl_m, rl_s) = mean_std(&rll_acc);
        println!(
            "H={hidden:3} | SuperSpike {ss_m:.4}±{ss_s:.4} | EpropNorm {en_m:.4}±{en_s:.4} (ratio {:.2}) | EpropRaw {er_m:.4}±{er_s:.4} (ratio {:.2}) | DFA {df_m:.4}±{df_s:.4} | Pm1 {pm_m:.4}±{pm_s:.4} | RlFb {rb_m:.4}±{rb_s:.4} | RlLearned {rl_m:.4}±{rl_s:.4}",
            ModulatorScale::ratio(&dfa_mod, &ep_norm_mod),
            ModulatorScale::ratio(&dfa_mod, &ep_raw_mod),
        );
        assert!(ss_m >= 0.99);
        assert!(en_m >= 0.70);
        assert!(er_m >= 0.70);
        assert!(df_m >= 0.70);
    }

    println!("\n=== 2. Early-Onset Long-Horizon SHD Fixture (T=100, signal in t=0..20, H=64, 8 seeds) ===");
    let train100 = early_onset_shd_fixture(120, 24, 100, 20, 5, 101);
    let test100 = early_onset_shd_fixture(60, 24, 100, 20, 5, 102);
    let cfg100 = ShdTrainConfig {
        hidden: 64,
        n_classes: 5,
        lr: 0.05,
        beta: 5.0,
        epochs: 40,
    };
    let mut ss100 = Vec::new();
    let mut en100 = Vec::new();
    let mut er100 = Vec::new();
    let mut df100 = Vec::new();
    let mut dfa_mod100 = ModulatorScale::new();
    let mut en_mod100 = ModulatorScale::new();
    let mut er_mod100 = ModulatorScale::new();
    for &seed in &SEEDS {
        ss100.push(
            ShdSuperSpikeCeiling::new(&train100[0], cfg100, seed)
                .train_and_evaluate(cfg100.epochs, &train100, &test100)
                .accuracy,
        );
        let mut ep_n = ShdEpropCeiling::new(&train100[0], cfg100, seed);
        en100.push(
            ep_n.train_and_evaluate(cfg100.epochs, &train100, &test100)
                .accuracy,
        );
        en_mod100.merge(&ep_n.modulator_scale());

        let mut ep_r = ShdEpropCeiling::new(&train100[0], cfg100, seed).with_raw_transport();
        er100.push(
            ep_r.train_and_evaluate(cfg100.epochs, &train100, &test100)
                .accuracy,
        );
        er_mod100.merge(&ep_r.modulator_scale());

        let mut dfa = ShdDfa::new(&train100[0], cfg100, seed);
        df100.push(
            dfa.train_and_evaluate(cfg100.epochs, &train100, &test100)
                .accuracy,
        );
        dfa_mod100.merge(&dfa.modulator_scale());
    }
    let (ss_m, ss_s) = mean_std(&ss100);
    let (en_m, en_s) = mean_std(&en100);
    let (er_m, er_s) = mean_std(&er100);
    let (df_m, df_s) = mean_std(&df100);
    println!(
        "T=100 H=64 | SuperSpike {ss_m:.4}±{ss_s:.4} | EpropNorm {en_m:.4}±{en_s:.4} (ratio {:.2}) | EpropRaw {er_m:.4}±{er_s:.4} (ratio {:.2}) | DFA {df_m:.4}±{df_s:.4}",
        ModulatorScale::ratio(&dfa_mod100, &en_mod100),
        ModulatorScale::ratio(&dfa_mod100, &er_mod100),
    );
    assert!(en_m >= 0.60);
    assert!(er_m >= 0.60);
    assert!(df_m >= 0.60);

    println!("\n=== 3. Tracked SHD Fixture Split (data/shd/fixture, 8 seeds) ===");
    let fix_train = load_binnshd1("../data/shd/fixture/train.bin");
    let fix_test = load_binnshd1("../data/shd/fixture/test.bin");
    let fix_classes = fix_train
        .iter()
        .chain(fix_test.iter())
        .map(|e| e.label as usize + 1)
        .max()
        .unwrap_or(2);
    let cfg_fix = ShdTrainConfig {
        hidden: 64,
        n_classes: fix_classes,
        lr: 0.05,
        beta: 5.0,
        epochs: 30,
    };
    let mut ss_f = Vec::new();
    let mut en_f = Vec::new();
    let mut er_f = Vec::new();
    let mut df_f = Vec::new();
    for &seed in &SEEDS {
        ss_f.push(
            ShdSuperSpikeCeiling::new(&fix_train[0], cfg_fix, seed)
                .train_and_evaluate(cfg_fix.epochs, &fix_train, &fix_test)
                .accuracy,
        );
        en_f.push(
            ShdEpropCeiling::new(&fix_train[0], cfg_fix, seed)
                .train_and_evaluate(cfg_fix.epochs, &fix_train, &fix_test)
                .accuracy,
        );
        er_f.push(
            ShdEpropCeiling::new(&fix_train[0], cfg_fix, seed)
                .with_raw_transport()
                .train_and_evaluate(cfg_fix.epochs, &fix_train, &fix_test)
                .accuracy,
        );
        df_f.push(
            ShdDfa::new(&fix_train[0], cfg_fix, seed)
                .train_and_evaluate(cfg_fix.epochs, &fix_train, &fix_test)
                .accuracy,
        );
    }
    println!(
        "SHD fixture (n_train={}, n_test={}, T={}, N_IN={}, C={}) | SuperSpike {:.4}±{:.4} | EpropNorm {:.4}±{:.4} | EpropRaw {:.4}±{:.4} | DFA {:.4}±{:.4}",
        fix_train.len(),
        fix_test.len(),
        fix_train[0].t,
        fix_train[0].n_in,
        fix_classes,
        mean_std(&ss_f).0,
        mean_std(&ss_f).1,
        mean_std(&en_f).0,
        mean_std(&en_f).1,
        mean_std(&er_f).0,
        mean_std(&er_f).1,
        mean_std(&df_f).0,
        mean_std(&df_f).1,
    );

    println!("\n=== 4. Matched-Architecture Coincidence Suite (H=64, T=16, 8 seeds) ===");
    let c_train = gen_coincidence(160, 0xB177_00B7);
    let c_test = gen_coincidence(64, 0x7E57_0002);
    for &fwd in &[MatchedForward::FeedForward, MatchedForward::Recurrent] {
        let mut grad = Vec::new();
        let mut local = Vec::new();
        let mut dfa = Vec::new();
        let mut bc = Vec::new();
        let mut rl_g = Vec::new();
        let mut rl_fb = Vec::new();
        let mut rl_lfb = Vec::new();
        for &seed in &SEEDS {
            grad.push(
                MatchedGradient::on(fwd, 64, 0.02, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            local.push(
                MatchedLocal::on(fwd, 64, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            dfa.push(
                MatchedDfa::on(fwd, 64, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            bc.push(
                MatchedBroadcastErr::on(fwd, 64, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            rl_g.push(
                MatchedRlGraded::on(fwd, 64, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            rl_fb.push(
                MatchedRlReinforceFb::on(fwd, 64, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
            rl_lfb.push(
                MatchedRlLearnedFb::on(fwd, 64, 0.05, 0.0, 0.01, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(80, &c_train, &c_test)
                    .accuracy,
            );
        }
        println!(
            "{:11} | MatchedGrad {:.4}±{:.4} | Local {:.4}±{:.4} | DFA {:.4}±{:.4} | BcErr {:.4}±{:.4} | RlGraded {:.4}±{:.4} | RlFb {:.4}±{:.4} | RlLearned {:.4}±{:.4}",
            fwd.label(),
            mean_std(&grad).0, mean_std(&grad).1,
            mean_std(&local).0, mean_std(&local).1,
            mean_std(&dfa).0, mean_std(&dfa).1,
            mean_std(&bc).0, mean_std(&bc).1,
            mean_std(&rl_g).0, mean_std(&rl_g).1,
            mean_std(&rl_fb).0, mean_std(&rl_fb).1,
            mean_std(&rl_lfb).0, mean_std(&rl_lfb).1,
        );
        assert!(mean_std(&grad).0 >= 0.90);
    }

    let mut eprop_ref = Vec::new();
    for &seed in &SEEDS {
        eprop_ref.push(
            EpropReference::with_defaults(32, 0.05, seed)
                .train_and_evaluate(120, &c_train, &c_test)
                .accuracy,
        );
    }
    println!(
        "EpropReference (H=32, 8 seeds) | {:.4}±{:.4}",
        mean_std(&eprop_ref).0,
        mean_std(&eprop_ref).1
    );
}
