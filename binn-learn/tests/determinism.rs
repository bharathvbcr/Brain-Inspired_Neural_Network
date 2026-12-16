//! GC3: same seed ⇒ identical weight-update hash (U09–U10).

use binn_core::{Csr, Rng};
use binn_engine::Engine;
use binn_learn::three_factor::{coincidence_engine, run_coincidence_trial};
use binn_learn::{DelayPlasticity, Learner, Modulators, ThreeFactor};

fn weight_fingerprint(seed: u64) -> u64 {
    let _ = seed; // coincidence path is deterministic without RNG draws
    let mut eng = coincidence_engine(0.1);
    let mut learner = ThreeFactor::new(0.4, 0.0, 35.0);
    for i in 0..5u64 {
        run_coincidence_trial(&mut eng, &mut learner, Modulators::reward(1.0), 10 + i * 20);
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &w in &eng.edge_w {
        hash ^= w.to_bits() as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    for syn in eng.syn.as_slice() {
        hash ^= syn.eligibility.to_bits() as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

#[derive(Debug, PartialEq, Eq)]
struct DelayPlasticitySnapshot {
    weights: Vec<u32>,
    int_delays: Vec<u64>,
    latent_delays: Vec<u32>,
    spikes: Vec<(u64, u32)>,
}

fn delay_plasticity_run(seed: u64) -> DelayPlasticitySnapshot {
    let n = 16usize;
    let max_delay = 12u64;
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let mut r: Vec<u32> = (0..4).map(|_| rng.gen_index(n) as u32).collect();
        r.sort_unstable();
        r.dedup();
        rows.push(r);
    }
    let conn = Csr::from_adjacency(&rows);
    let nnz = conn.nnz();
    let weights: Vec<f32> = (0..nnz).map(|_| 0.1 + 0.3 * rng.next_f32()).collect();
    let delays = DelayPlasticity::sample_initial_delays(nnz, max_delay, &mut rng);

    let mut eng = Engine::with_cells(n);
    eng.set_connectivity_with_delays(conn, weights, delays);
    let dp = DelayPlasticity::from_synapses(&eng.syn, 0.3, 25.0, max_delay);
    let mut learner = ThreeFactor::new(0.1, 1e-4, 25.0).with_delay_plasticity(dp);

    for step in 0..8u64 {
        let t0 = 5 + step * 20;
        eng.force_spike((step as u32) % (n as u32), t0);
        eng.force_spike(((step as u32) + 3) % (n as u32), t0 + 6);
        let _ = eng.step_until(t0 + 18);
        learner.update(&mut eng, Modulators::reward(1.0));
    }

    DelayPlasticitySnapshot {
        weights: eng.edge_w.iter().map(|w| w.to_bits()).collect(),
        int_delays: eng.syn.as_slice().iter().map(|s| s.delay).collect(),
        latent_delays: learner
            .delay_plasticity()
            .expect("dp attached")
            .latent_delays()
            .iter()
            .map(|d| d.to_bits())
            .collect(),
        spikes: eng.spikes().iter().map(|s| (s.t, s.cell)).collect(),
    }
}

#[test]
fn gc3_same_seed_identical_weight_update_hash() {
    let seed = 0xB177_C0DE_0000_0009;
    let a = weight_fingerprint(seed);
    let b = weight_fingerprint(seed);
    assert_eq!(a, b, "same protocol must yield identical weight hash");
    assert_ne!(a, 0);
}

#[test]
fn gc3_same_seed_identical_delay_plasticity_state() {
    let seed = 0xDE1A_7000_0000_0042;
    let a = delay_plasticity_run(seed);
    let b = delay_plasticity_run(seed);
    assert_eq!(
        a.weights, b.weights,
        "weights must be bit-identical for same seed"
    );
    assert_eq!(
        a.int_delays, b.int_delays,
        "integer delays must be identical for same seed"
    );
    assert_eq!(
        a.latent_delays, b.latent_delays,
        "latent delays must be bit-identical for same seed"
    );
    assert_eq!(
        a.spikes, b.spikes,
        "spike trains must be identical for same seed"
    );
}
