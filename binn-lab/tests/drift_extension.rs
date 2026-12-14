//! Integration tests for the in-place synthetic stream and SHD drift extension.
//!
//! Verifies:
//! 1. `shd-instrument stream-drift` on the SHD fixture with `test-only-spike-dropout-p90`,
//!    `test-only-burst-noise-r25-l3`, and `channel-gain-drift-r30`, checking
//!    `ReadoutAudit`, `StimulusProbe`, GC7 `activity_sparsity`, and deterministic replay.
//! 2. `continual-learning --drift abrupt --quick` (and gradual/burst), checking
//!    `ReadoutAudit`, `StimulusProbe`, GC7 `activity_sparsity`, and deterministic replay.
//! 3. Gate F bit-identity check confirming `shd-instrument train-cell` determinism
//!    on the intact path after extending `shd_instrument.rs`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use binn_data::{ShdEvent, ShdEventSample, SHD_EVENT_MAGIC};

fn write_tiny_event_cache(path: &PathBuf, samples: &[ShdEventSample]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(SHD_EVENT_MAGIC);
    buf.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for s in samples {
        buf.extend_from_slice(&s.label.to_le_bytes());
        buf.extend_from_slice(&(s.events.len() as u32).to_le_bytes());
        for ev in &s.events {
            buf.extend_from_slice(&ev.time_s.to_le_bytes());
            buf.extend_from_slice(&ev.channel.to_le_bytes());
            buf.extend_from_slice(&0_u16.to_le_bytes());
        }
    }
    fs::write(path, buf).expect("write event cache");
}

fn tiny_shd_events(n_samples: usize, seed_offset: usize) -> Vec<ShdEventSample> {
    (0..n_samples)
        .map(|i| {
            let label = (i % 4) as u32;
            let mut events = Vec::new();
            for k in 0..12 {
                let time_s = 0.02 + (k as f32) * 0.04;
                let channel = ((label as usize * 50 + k * 7 + i + seed_offset) % 700) as u16;
                events.push(ShdEvent { time_s, channel });
            }
            ShdEventSample { label, events }
        })
        .collect()
}

#[test]
fn shd_instrument_stream_drift_runs_on_fixture_with_gc7_and_audits() {
    let bin = env!("CARGO_BIN_EXE_shd-instrument");
    let run_once = |temporal: &str| {
        let out = Command::new(bin)
            .args([
                "stream-drift",
                "--fixture",
                "--temporal",
                temporal,
                "--temporal-seed",
                "42",
                "--window",
                "8",
            ])
            .output()
            .expect("spawn shd-instrument stream-drift");
        assert!(
            out.status.success(),
            "stream-drift ({temporal}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("utf8 stdout")
    };

    let stdout_a = run_once("test-only-spike-dropout-p90");
    let stdout_b = run_once("test-only-spike-dropout-p90");
    assert_eq!(
        stdout_a, stdout_b,
        "stream-drift must be bit-identical for the same temporal seed"
    );
    assert!(
        stdout_a.contains("activity_sparsity="),
        "GC7 activity_sparsity missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("activity-sparsity="),
        "GC7 activity-sparsity alias missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("\"distinct_states\":"),
        "StimulusProbe distinct_states missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("\"readout_degenerate\":"),
        "ReadoutAudit status missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("CONTINUAL_BPTT_BASELINE"),
        "ContinualBpttBaseline arm missing:\n{stdout_a}"
    );

    // Also smoke-test burst noise and channel gain drift.
    let burst_out = run_once("test-only-burst-noise-r25-l3");
    assert!(burst_out.contains("test-only-burst-noise-r25-l3"));
    let gain_out = run_once("channel-gain-drift-r30");
    assert!(gain_out.contains("channel-gain-drift-r30"));
}

#[test]
fn continual_learning_drift_abrupt_quick_emits_audits_and_gc7_sparsity() {
    let bin = env!("CARGO_BIN_EXE_continual-learning");
    let run_once = |mode: &str| {
        let out = Command::new(bin)
            .args(["--drift", mode, "--quick", "--seed", "6100001"])
            .output()
            .expect("spawn continual-learning --drift");
        assert!(
            out.status.success(),
            "continual-learning --drift {mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("utf8 stdout")
    };

    let stdout_a = run_once("abrupt");
    let stdout_b = run_once("abrupt");
    assert_eq!(
        stdout_a, stdout_b,
        "continual-learning --drift abrupt must replay deterministically"
    );
    assert!(
        stdout_a.contains("ReadoutAudit"),
        "ReadoutAudit section missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("probe_states="),
        "StimulusProbe probe_states missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("activity_sparsity="),
        "GC7 activity_sparsity missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("SLIDING_WINDOW_SGD_BASELINE"),
        "SlidingWindowSgdBaseline missing:\n{stdout_a}"
    );
    assert!(
        stdout_a.contains("CONTINUAL_BPTT_BASELINE"),
        "ContinualBpttBaseline missing:\n{stdout_a}"
    );

    // Smoke-test gradual and burst modes as well.
    let gradual = run_once("gradual");
    assert!(gradual.contains("mode=gradual"));
    let burst = run_once("burst");
    assert!(burst.contains("mode=burst"));
}

#[test]
fn gate_f_train_cell_bit_identity_preserved_after_stream_drift_extension() {
    let bin = env!("CARGO_BIN_EXE_shd-instrument");
    let dir = std::env::temp_dir().join(format!("binn-gate-f-bit-id-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp dir");

    let train_path = dir.join("train.events");
    let test_path = dir.join("test.events");
    let weights_path = dir.join("init.weights");
    let orders_path = dir.join("orders.bin");
    let out_a = dir.join("cell_a.json");
    let out_b = dir.join("cell_b.json");

    write_tiny_event_cache(&train_path, &tiny_shd_events(8, 0));
    write_tiny_event_cache(&test_path, &tiny_shd_events(4, 100));

    let init_status = Command::new(bin)
        .args([
            "init",
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5290001",
            "--epochs",
            "2",
            "--n-train",
            "8",
            "--weights",
            weights_path.to_str().unwrap(),
            "--orders",
            orders_path.to_str().unwrap(),
        ])
        .output()
        .expect("run shd-instrument init");
    assert!(
        init_status.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init_status.stderr)
    );

    let run_train = |out_file: &PathBuf| {
        let out = Command::new(bin)
            .args([
                "train-cell",
                "--train-events",
                train_path.to_str().unwrap(),
                "--test-events",
                test_path.to_str().unwrap(),
                "--contract",
                "fixed-t100",
                "--geometry",
                "adjacent-sum-5",
                "--weights",
                weights_path.to_str().unwrap(),
                "--orders",
                orders_path.to_str().unwrap(),
                "--epochs",
                "2",
                "--out",
                out_file.to_str().unwrap(),
            ])
            .output()
            .expect("run shd-instrument train-cell");
        assert!(
            out.status.success(),
            "train-cell failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    run_train(&out_a);
    run_train(&out_b);

    // Strip non-deterministic wall_secs / timestamp fields if present and compare
    // every numeric/accuracy/loss field bit-for-bit.
    let norm = |p: &PathBuf| -> String {
        let text = fs::read_to_string(p).expect("read cell json");
        text.split(',')
            .filter(|kv| {
                !kv.contains("\"wall_secs\"")
                    && !kv.contains("\"finished_at\"")
                    && !kv.contains("\"started_at\"")
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    assert_eq!(
        norm(&out_a),
        norm(&out_b),
        "train-cell output must remain bit-identical across runs"
    );

    let _ = fs::remove_dir_all(&dir);
}
