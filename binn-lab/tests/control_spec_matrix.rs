//! End-to-end tests for the unified `ControlSpec` matrix across `binn-engine`,
//! `binn-learn`, and `binn-lab` (C1, C2, R2).

use std::collections::HashSet;

use binn_core::Csr;
use binn_engine::{Cell, CellId, DendriteMode, Engine, PLATEAU_THRESHOLD};
use binn_lab::{
    freeze_trials, freeze_trials_shuffled, C2Config, C2Runner, Config, ControlSpec, ControlSuite,
    R2Config, R2Runner, Runner,
};
use binn_learn::{Modulators, ThreeFactor};

#[test]
fn archived_config_hashes_preserved_with_default_control_and_dendrite_mode() {
    let c1 = Config::c1_default();
    assert_eq!(c1.control, ControlSpec::None);
    assert_eq!(c1.dendrite_mode, DendriteMode::Linear);
    assert_eq!(c1.hash_string(), "c1-118207fbc3eaba53");

    let c2_def = C2Config::c2_default();
    assert_eq!(c2_def.control, ControlSpec::None);
    assert_eq!(c2_def.dendrite_mode, DendriteMode::Linear);
    assert_eq!(c2_def.hash_string(), "c2-c45f08841f2f9df9");

    let c2_quick = C2Config::c2_quick();
    assert_eq!(c2_quick.hash_string(), "c2-ddc6176952829d90");

    let r2_def = R2Config::r2_default();
    assert_eq!(r2_def.control, ControlSpec::None);
    assert_eq!(r2_def.hash_string(), "r2-afafa0fa6f43e3fc");

    let r2_quick = R2Config::r2_quick();
    assert_eq!(r2_quick.hash_string(), "r2-a35e33f9937b57bd");
}

#[test]
fn every_control_produces_distinct_hash_across_c1_c2_r2() {
    let mut c1_hashes = HashSet::new();
    let mut c2_hashes = HashSet::new();
    let mut r2_hashes = HashSet::new();
    let base_c1 = Config::c1_quick();
    let base_c2 = C2Config::c2_quick();
    let base_r2 = R2Config::r2_quick();
    c1_hashes.insert(base_c1.hash_string());
    c2_hashes.insert(base_c2.hash_string());
    r2_hashes.insert(base_r2.hash_string());

    for &ctrl in ControlSuite::All.controls() {
        let mut c1 = base_c1.clone();
        c1.control = ctrl;
        assert!(
            c1_hashes.insert(c1.hash_string()),
            "C1 hash collision for {ctrl:?}"
        );

        let mut c2 = base_c2.clone();
        c2.control = ctrl;
        assert!(
            c2_hashes.insert(c2.hash_string()),
            "C2 hash collision for {ctrl:?}"
        );

        let mut r2 = base_r2.clone();
        r2.control = ctrl;
        assert!(
            r2_hashes.insert(r2.hash_string()),
            "R2 hash collision for {ctrl:?}"
        );
    }
}

#[test]
fn shuffled_labels_preserves_test_split_and_features() {
    let cfg = Config::c1_quick();
    let seed = cfg.seeds()[0];
    let normal = freeze_trials(&cfg, seed);
    let shuffled = freeze_trials_shuffled(&cfg, seed);

    assert_eq!(normal.test.len(), shuffled.test.len());
    for ((seq_a, lbl_a), (seq_b, lbl_b)) in normal.test.iter().zip(shuffled.test.iter()) {
        assert_eq!(lbl_a, lbl_b, "test labels must never be shuffled");
        assert_eq!(seq_a.len(), seq_b.len());
    }
    assert_eq!(normal.train.len(), shuffled.train.len());
    let any_changed = normal
        .train
        .iter()
        .zip(shuffled.train.iter())
        .any(|((_, la), (_, lb))| la != lb);
    assert!(any_changed, "training labels should be permuted");
}

#[test]
fn readout_only_leaves_hidden_weights_unchanged() {
    // 2 inputs -> 4 hidden -> 2 readouts
    let mut eng = Engine::with_cells(8);
    let conn = Csr::from_parts(
        vec![0, 2, 4, 5, 6, 7, 8, 8, 8],
        vec![2, 3, 4, 5, 6, 6, 7, 7],
    )
    .expect("csr");
    let init_w = vec![0.35f32; conn.nnz()];
    eng.set_connectivity(conn, init_w);

    let readout_0: CellId = 6;
    let readout_1: CellId = 7;
    let mut learner =
        ThreeFactor::new(0.25, 0.01, 40.0).with_post_range(readout_0..(readout_1 + 1));

    let hidden_before: Vec<u32> = eng
        .conn
        .col
        .iter()
        .enumerate()
        .filter(|&(_, &post)| post < readout_0)
        .map(|(idx, _)| eng.edge_w[idx].to_bits())
        .collect();

    eng.force_spike(0, 1);
    eng.force_spike(2, 3);
    eng.force_spike(6, 5);
    let _ = eng.step_until(6);
    let _ = learner.update_counted(&mut eng, Modulators::reward(1.0));

    let hidden_after: Vec<u32> = eng
        .conn
        .col
        .iter()
        .enumerate()
        .filter(|&(_, &post)| post < readout_0)
        .map(|(idx, _)| eng.edge_w[idx].to_bits())
        .collect();
    assert_eq!(
        hidden_before, hidden_after,
        "ReadoutOnly must leave all hidden synapses bit-identical"
    );
    let readout_moved = eng
        .conn
        .col
        .iter()
        .enumerate()
        .filter(|&(_, &post)| post >= readout_0)
        .any(|(idx, _)| eng.edge_w[idx].to_bits() != 0.35f32.to_bits());
    assert!(readout_moved, "ReadoutOnly must update readout synapses");
}

#[test]
fn single_compartment_and_nonlinear_plateau_mechanisms_verified() {
    // SingleCompartment routes all branches to branch 0.
    let mut sc = Cell::with_dendrite_mode(DendriteMode::SingleCompartment);
    sc.theta = 10.0;
    assert!(!sc.deposit(2, 0.3));
    assert!(!sc.deposit(3, 0.4));
    assert!((sc.v_dend[0] - 0.7).abs() < 1e-6);
    assert_eq!(sc.v_dend[2], 0.0);
    assert_eq!(sc.v_dend[3], 0.0);

    // NonlinearPlateau invokes branch_plateau and dendritic_coincidence_score.
    let mut np = Cell::with_dendrite_mode(DendriteMode::NonlinearPlateau);
    np.theta = 10.0;
    assert!(!np.deposit(1, PLATEAU_THRESHOLD + 0.1));
    assert!(np.branch_plateau(1));
    assert!(np.dendritic_coincidence_score() > 0.0);
}

#[test]
fn c1_c2_r2_control_arms_run_and_render_paired_tables() {
    // C1 quick baseline + no-kwta + frozen-weights
    let mut runner = Runner::new();
    let base_c1 = Config::c1_quick();
    let base_rep = runner.run_c1(&base_c1);

    let mut no_kwta_cfg = base_c1.clone();
    no_kwta_cfg.control = ControlSpec::NoKwta;
    let no_kwta_rep = runner.run_c1(&no_kwta_cfg);
    assert!(
        no_kwta_rep.mean_activity_sparsity >= base_rep.mean_activity_sparsity,
        "NoKwta should not reduce sparsity below k-WTA ({} vs {})",
        no_kwta_rep.mean_activity_sparsity,
        base_rep.mean_activity_sparsity
    );

    let table_c1 =
        Runner::render_control_table_markdown(&base_rep, &[(ControlSpec::NoKwta, no_kwta_rep)]);
    assert!(table_c1.contains("Paired control / ablation matrix"));
    assert!(table_c1.contains("`no-kwta`"));

    // C2 quick baseline + shuffled-labels + frozen-weights
    let mut c2_runner = C2Runner::new();
    let mut base_c2 = C2Config::c2_quick();
    base_c2.kill_gate_override = true;
    let base_c2_rep = c2_runner.run_c2(&base_c2);
    let mut shuf_c2 = base_c2.clone();
    shuf_c2.control = ControlSpec::ShuffledLabels;
    let shuf_c2_rep = c2_runner.run_c2(&shuf_c2);
    let table_c2 = C2Runner::render_control_table_markdown(
        &base_c2_rep,
        &[(ControlSpec::ShuffledLabels, shuf_c2_rep)],
    );
    assert!(table_c2.contains("`shuffled-labels`"));

    // R2 quick baseline + shuffled-labels + frozen-weights
    let mut r2_runner = R2Runner::new();
    let mut base_r2 = R2Config::r2_quick();
    base_r2.kill_gate_override = true;
    let base_r2_rep = r2_runner.run_r2(&base_r2);
    let mut shuf_r2 = base_r2.clone();
    shuf_r2.control = ControlSpec::ShuffledLabels;
    let shuf_r2_rep = r2_runner.run_r2(&shuf_r2);
    let mut frozen_r2 = base_r2.clone();
    frozen_r2.control = ControlSpec::FrozenWeights;
    let frozen_r2_rep = r2_runner.run_r2(&frozen_r2);
    assert_ne!(base_r2_rep.config_hash, shuf_r2_rep.config_hash);
    assert_ne!(base_r2_rep.config_hash, frozen_r2_rep.config_hash);
    let table_r2 = R2Runner::render_control_table_markdown(
        &base_r2_rep,
        &[
            (ControlSpec::ShuffledLabels, shuf_r2_rep),
            (ControlSpec::FrozenWeights, frozen_r2_rep),
        ],
    );
    assert!(table_r2.contains("`shuffled-labels`"));
    assert!(table_r2.contains("`frozen-weights`"));
}
