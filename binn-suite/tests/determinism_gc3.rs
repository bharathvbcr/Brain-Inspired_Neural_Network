//! GC3 same-seed determinism fingerprint test for `binn-suite`.

use binn_suite::{DomainId, RunProfile, ScorecardSerializer, SuiteHarness};

#[test]
fn gc3_binn_suite_same_seed_identical_scorecard_fingerprint() {
    let harness = SuiteHarness::new().expect("load embedded SOTA registry");
    let seed = 0x00B1_AA50_0000_0042;

    let run_a = harness
        .run_all(RunProfile::Quick, seed)
        .expect("first suite run");
    let run_b = harness
        .run_all(RunProfile::Quick, seed)
        .expect("second suite run");

    assert_eq!(run_a.rows.len(), DomainId::ALL.len());
    assert_eq!(run_b.rows.len(), DomainId::ALL.len());
    assert_eq!(
        run_a.fingerprint, run_b.fingerprint,
        "GC3 violation: same-seed binn-suite fingerprint differed"
    );

    for (a, b) in run_a.rows.iter().zip(run_b.rows.iter()) {
        assert_eq!(a.domain_id, b.domain_id);
        assert_eq!(
            a.treatment_accuracy.to_bits(),
            b.treatment_accuracy.to_bits()
        );
        assert_eq!(a.ceiling_accuracy.to_bits(), b.ceiling_accuracy.to_bits());
        assert_eq!(
            a.activity_sparsity.map(f32::to_bits),
            b.activity_sparsity.map(f32::to_bits)
        );
        assert_eq!(a.verdict, b.verdict);
        assert_eq!(a.ceiling_health, b.ceiling_health);
    }

    // Serialized artifacts must also be byte-identical across runs.
    assert_eq!(
        ScorecardSerializer::to_json(&run_a).expect("json a"),
        ScorecardSerializer::to_json(&run_b).expect("json b")
    );
    assert_eq!(
        ScorecardSerializer::to_csv(&run_a).expect("csv a"),
        ScorecardSerializer::to_csv(&run_b).expect("csv b")
    );
    assert_eq!(
        ScorecardSerializer::to_markdown(&run_a).expect("md a"),
        ScorecardSerializer::to_markdown(&run_b).expect("md b")
    );
}
