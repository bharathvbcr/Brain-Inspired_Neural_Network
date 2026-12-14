use std::hint::black_box;

use binn_learn::{
    alif_eprop_step, DenseTemporalExample, FixedRandomFeedback, RecurrentAlifConfig,
    RecurrentAlifNet, RecurrentAlifWorkspace,
};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};

fn recurrent_alif_eprop_bench(c: &mut Criterion) {
    let n_in = 32usize;
    let timesteps = 32usize;
    let hidden = 64usize;
    let n_classes = 4usize;

    let mut frames = vec![0.0f32; timesteps * n_in];
    for offset in 0..4 {
        frames[(7 + offset) * n_in + offset] = 1.0;
        frames[(13 + offset) * n_in + 4 + offset] = 1.0;
    }
    let example = DenseTemporalExample {
        frames,
        timesteps,
        n_in,
        label: 0,
    };

    let cfg = RecurrentAlifConfig::new(n_in, timesteps, n_classes, hidden, 16.0, 0.25, 16.0);
    let mut net = RecurrentAlifNet::new(cfg, 42);
    let feedback = FixedRandomFeedback::new(hidden, n_classes, 42);
    let mut ws = RecurrentAlifWorkspace::default();

    let n_synapses = (hidden * n_in + hidden * (hidden - 1)) as u64;
    let mut group = c.benchmark_group("recurrent_alif_dual_eligibility");
    group.throughput(Throughput::Elements(n_synapses * timesteps as u64));

    group.bench_function("forward_elig_32x64_t32", |b| {
        b.iter(|| {
            net.forward_into(black_box(&example), true, &mut ws);
            black_box(ws.elig_in[0]);
        });
    });

    group.bench_function("eprop_step_32x64_t32", |b| {
        b.iter(|| {
            let diag = alif_eprop_step(&mut net, &feedback, black_box(&example), 0.01, &mut ws)
                .expect("finite e-prop step");
            black_box(diag);
        });
    });
    group.finish();
}

criterion_group!(benches, recurrent_alif_eprop_bench);
criterion_main!(benches);
