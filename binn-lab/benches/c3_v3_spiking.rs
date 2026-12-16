use std::hint::black_box;

use binn_data::partition_disjoint_split;
use binn_lab::{C3V3Arm, C3V3Config, C3V3SpikingGraph};
use criterion::{criterion_group, criterion_main, Criterion};

fn c3_v3_hot_paths(c: &mut Criterion) {
    let config = C3V3Config::quick();
    let mut group = c.benchmark_group("c3_v3_multilayer_spiking");

    for depth in [1usize, 2, 4] {
        let split = partition_disjoint_split(
            config.master_seed,
            depth,
            config.n_states,
            config.n_operations,
            64,
            60,
        );
        let example = split.test[0].clone();
        let mut graph = C3V3SpikingGraph::new(&config, config.master_seed, depth);
        group.bench_function(format!("forward_d{depth}"), |b| {
            b.iter(|| {
                let trace = graph.forward(black_box(&example));
                let pred = trace.prediction;
                let _ = graph.learn_and_finish(
                    trace,
                    C3V3Arm::ZeroPlasticityControl,
                    false,
                    config.surrogate_beta,
                    None,
                );
                black_box(pred);
            });
        });
    }

    let split_d2 = partition_disjoint_split(
        config.master_seed,
        2,
        config.n_states,
        config.n_operations,
        64,
        60,
    );
    let ex_d2 = split_d2.train[0].clone();
    for arm in [C3V3Arm::Broadcast, C3V3Arm::Eprop, C3V3Arm::SuperSpikeBptt] {
        let mut graph = C3V3SpikingGraph::new(&config, config.master_seed, 2);
        group.bench_function(format!("train_step_d2_{}", arm.as_str()), |b| {
            b.iter(|| {
                let trace = graph.forward(black_box(&ex_d2));
                let apps = graph.learn_and_finish(trace, arm, true, config.surrogate_beta, None);
                black_box(apps);
            });
        });
    }

    group.bench_function("partition_disjoint_split_d2", |b| {
        b.iter(|| {
            black_box(partition_disjoint_split(
                black_box(config.master_seed),
                2,
                config.n_states,
                config.n_operations,
                120,
                60,
            ));
        });
    });

    group.finish();
}

criterion_group!(benches, c3_v3_hot_paths);
criterion_main!(benches);
