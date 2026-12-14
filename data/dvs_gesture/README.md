# DVS128 Gesture offline cache (BINN)

Count-preserving `BINNEVT1` spike-event cache + positional `DVSSBJ1` subject
sidecars for IBM DVS128 Gesture (`128×128×2` DVS sensor, 11 gesture classes,
official 29-subject split: `user01..user23` train / `user24..user29` test).
Passthrough event frames only (GC4 — no learned front-end encoder).

## Layout

```
data/dvs_gesture/
  README.md            # this file (tracked)
  fixture/             # tiny deterministic CI smoke cache (tracked)
    train.events
    test.events
    train.subjects
    test.subjects
    binning.json
    FIXTURE
  train.events         # full DVS128 Gesture (gitignored)
  test.events          # full DVS128 Gesture (gitignored)
  train.subjects       # positional DVSSBJ1 subject sidecar (gitignored)
  test.subjects        # positional DVSSBJ1 subject sidecar (gitignored)
  binning.json         # provenance manifest with shared horizon + SHA-256
```

## Offline conversion (pure Rust, zero ML framework deps)

```bash
cargo run --locked --release -p binn-data --bin convert-dvs-gesture -- \
  --raw-dir data/dvs_gesture/raw --out-dir data/dvs_gesture --skip-download
```

With optional archive download helper enabled:

```bash
cargo build --locked -p binn-data --features vision-convert
```
