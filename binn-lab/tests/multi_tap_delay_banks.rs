//! End-to-end GC3 determinism and multi-tap delay-line bank integration test.
//!
//! Covers `binn_areas::wire_delay_banks` -> `binn_engine::Engine::set_connectivity_with_delays`
//! -> `binn_learn::ThreeFactor` -> `binn_learn::prune`.

use binn_areas::{wire_delay_banks, AreaRole, DelayTapSchedule, Pos, WiringPrior};
use binn_engine::Engine;
use binn_learn::{prune, Learner, Modulators, PruningStrategy, ThreeFactor};

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn run_multi_tap_pipeline(seed: u64) -> (u64, usize, u64) {
    let areas = vec![0..16u32, 16..32u32];
    let prior = WiringPrior::new(seed, areas, 0.35, 0.15).with_max_fan_out(8);
    let schedule = DelayTapSchedule::RandomUniform {
        taps: 5,
        max_delay: 15,
    };
    let (conn, delays) = wire_delay_banks(AreaRole::Association, Pos::new(0), &prior, &schedule);
    let nnz = conn.nnz();

    let mut engine = Engine::with_cells(prior.num_cells());
    engine.set_connectivity_with_delays(conn, vec![0.15; nnz], &delays);
    let mut learner = ThreeFactor::new(0.1, 1e-3, 30.0);

    for trial in 0..4u64 {
        let t0 = 5 + trial * 25;
        for c in 0..4u32 {
            let cell = ((seed as u32).wrapping_add(trial as u32 * 7 + c * 3)) % 32;
            engine.inject_weighted(cell, 0, t0 + u64::from(c), 1.5);
        }
        engine.step_until(t0 + 20);
        let reward = if trial % 2 == 0 { 1.0 } else { -0.5 };
        learner.update(&mut engine, Modulators::reward(reward));
    }

    let report = prune(&mut engine, PruningStrategy::Magnitude, 0.4, seed);
    assert_eq!(report.active_before, nnz);
    assert!(report.active_after < report.active_before);

    // Fingerprint spikes, weights, eligibilities, and delays bit-for-bit.
    let mut buf = Vec::with_capacity(engine.spikes().len() * 12 + engine.edge_w.len() * 16);
    for sp in engine.spikes().as_slice() {
        buf.extend_from_slice(&sp.t.to_le_bytes());
        buf.extend_from_slice(&sp.cell.to_le_bytes());
    }
    for (&w, syn) in engine.edge_w.iter().zip(engine.syn.as_slice()) {
        assert_eq!(w.to_bits(), syn.weight.to_bits());
        buf.extend_from_slice(&w.to_bits().to_le_bytes());
        buf.extend_from_slice(&syn.eligibility.to_bits().to_le_bytes());
        buf.extend_from_slice(&syn.delay.to_le_bytes());
    }
    (
        fnv1a64(&buf),
        report.active_after,
        engine.max_synaptic_delay(),
    )
}

#[test]
fn multi_tap_wiring_stepping_three_factor_and_prune_is_deterministic_gc3() {
    let (hash_a, active_a, max_d_a) = run_multi_tap_pipeline(0x5EED_1234);
    let (hash_b, active_b, max_d_b) = run_multi_tap_pipeline(0x5EED_1234);
    assert_eq!(
        hash_a, hash_b,
        "GC3: same seed must yield bit-identical fingerprint"
    );
    assert_eq!(active_a, active_b);
    assert_eq!(max_d_a, max_d_b);
    assert!((1..=15).contains(&max_d_a));

    let (hash_c, _, _) = run_multi_tap_pipeline(0x5EED_5678);
    assert_ne!(
        hash_a, hash_c,
        "distinct seeds should produce distinct runs"
    );
}
