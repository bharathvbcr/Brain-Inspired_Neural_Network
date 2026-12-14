# N-MNIST offline cache (BINN)

Count-preserving `BINNEVT1` spike-event cache for N-MNIST (`34×34×2` ATIS sensor,
10 digit classes, official 60,000 train / 10,000 test split). Passthrough event
frames only (GC4 — no learned front-end encoder).

## Layout

```
data/nmnist/
  README.md            # this file (tracked)
  fixture/             # tiny deterministic CI smoke cache (tracked)
    train.events
    test.events
    binning.json
    FIXTURE
  train.events         # full N-MNIST (gitignored) — 60,000 train
  test.events          # full N-MNIST (gitignored) — 10,000 test
  binning.json         # provenance manifest with shared horizon + SHA-256
```

## Offline conversion (pure Rust, zero ML framework deps)

```bash
cargo run --locked --release -p binn-data --bin convert-nmnist -- \
  --raw-dir data/nmnist/raw --out-dir data/nmnist --skip-download
```

With optional archive download helper enabled:

```bash
cargo build --locked -p binn-data --features vision-convert
```
