use std::hint::black_box;

use binn_learn::{
    PredictiveEpropArm, PredictiveEpropConfig, ShdExample, StochEpArm, StochEpConfig,
};
use criterion::{criterion_group, criterion_main, Criterion};

fn make_sparse_shd_example(t_steps: usize, n_in: usize, label: u32) -> ShdExample {
    let mut frames = vec![0.0f32; t_steps * n_in];
    for t in 0..t_steps {
        for rep in 0..8usize {
            let ch = (t * 37 + rep * 83) % n_in;
            frames[t * n_in + ch] = 1.0;
        }
    }
    ShdExample {
        frames,
        t: t_steps,
        n_in,
        label,
    }
}

fn recurrent_local_benches(c: &mut Criterion) {
    let (t_steps, n_in, hidden, n_classes) = (50usize, 140usize, 64usize, 20usize);
    let ex = make_sparse_shd_example(t_steps, n_in, 3);

    let mut group = c.benchmark_group("recurrent_local_step");

    let pe_cfg = PredictiveEpropConfig::rec_alif(hidden, n_classes, 0.01, 1);
    let mut pe_arm = PredictiveEpropArm::new(&ex, pe_cfg, 42);
    group.bench_function("predictive_eprop_rec_alif_140x64_t50", |b| {
        b.iter(|| {
            black_box(pe_arm.step(black_box(&ex)));
        });
    });

    let sep_cfg = StochEpConfig::rec_alif(hidden, n_classes, 0.01, 1, 2, 0.2);
    let mut sep_arm = StochEpArm::new(&ex, sep_cfg, 42);
    group.bench_function("stochep_rec_alif_140x64_t50_k2", |b| {
        b.iter(|| {
            black_box(sep_arm.step(black_box(&ex)));
        });
    });

    group.finish();
}

criterion_group!(benches, recurrent_local_benches);
criterion_main!(benches);
