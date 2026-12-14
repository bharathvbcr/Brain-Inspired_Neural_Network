//! CLI driver for the cross-simulator benchmark fixture exporter and BINN runner.
//!
//! Subcommands:
//! - `export`: generate a deterministic connected CSR + stimulus fixture (`BINNFIX1`)
//!   with SHA-256 metadata.
//! - `run`: run BINN sequential and partitioned engines with warmup iterations on an
//!   exported fixture, asserting exact bit-for-bit spike and work parity.
//! - `smoke`: fast connected-graph smoke parity check (used by `scripts/check_gc5.sh`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_lab::bench_suite::{
    run_binn_both_modes, BenchFixture, FixtureSpec, ScalePreset, TopologyKind, TrackKind,
};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        eprintln!("usage: bench-suite <export|run|smoke> [options]");
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    match cmd {
        "export" => cmd_export(rest),
        "run" => cmd_run(rest),
        "smoke" => cmd_smoke(rest),
        _ => {
            eprintln!("unknown subcommand '{cmd}' (expected export, run, or smoke)");
            ExitCode::from(2)
        }
    }
}

fn cmd_export(args: &[String]) -> ExitCode {
    let scale_str = arg_val(args, "--scale").unwrap_or_else(|| "100k".into());
    let topology_str = arg_val(args, "--topology").unwrap_or_else(|| "modular".into());
    let track_str = arg_val(args, "--track").unwrap_or_else(|| "single_lif".into());
    let seed: u64 = arg_val(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(101);
    let ticks: u32 = arg_val(args, "--ticks")
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let max_delay: u32 = arg_val(args, "--max-delay")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let out_bin = match arg_val(args, "--out-bin") {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("export requires --out-bin <path>");
            return ExitCode::from(2);
        }
    };
    let out_meta = arg_val(args, "--out-meta")
        .map(PathBuf::from)
        .unwrap_or_else(|| out_bin.with_extension("meta.json"));

    let topology = match TopologyKind::parse(&topology_str) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let track = match TrackKind::parse(&track_str) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };

    let mut spec = if let (Some(nc), Some(fo)) = (
        arg_val(args, "--n-cells").and_then(|s| s.parse::<usize>().ok()),
        arg_val(args, "--fan-out").and_then(|s| s.parse::<usize>().ok()),
    ) {
        FixtureSpec {
            topology,
            track,
            n_cells: nc,
            fan_out: fo,
            ticks,
            max_delay: max_delay.max(1),
            seed,
            n_modules: 8,
            intra_module_prob: 0.80,
        }
    } else {
        let preset = match ScalePreset::parse(&scale_str) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
        };
        FixtureSpec::from_preset(preset, topology, track, seed, ticks, max_delay)
    };
    if let Some(fo) = arg_val(args, "--fan-out").and_then(|s| s.parse::<usize>().ok()) {
        spec.fan_out = fo;
    }

    let fixture = BenchFixture::generate(&spec);
    match fixture.write_binary(&out_bin, Some(&out_meta)) {
        Ok(sha) => {
            println!(
                "{{\"bin\":\"{}\",\"meta\":\"{}\",\"fixture_sha256\":\"{}\",\"n_cells\":{},\"nnz\":{},\"n_events\":{},\"ticks\":{},\"topology\":\"{}\",\"track\":\"{}\",\"seed\":{}}}",
                out_bin.display(),
                out_meta.display(),
                sha,
                fixture.n_cells,
                fixture.nnz(),
                fixture.n_events(),
                fixture.ticks,
                fixture.topology.as_str(),
                fixture.track.as_str(),
                fixture.seed,
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("export failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_run(args: &[String]) -> ExitCode {
    let fixture_path = match arg_val(args, "--fixture") {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("run requires --fixture <path>");
            return ExitCode::from(2);
        }
    };
    let warmup: usize = arg_val(args, "--warmup")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let partitions: usize = arg_val(args, "--partitions")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let dump_spikes = arg_val(args, "--dump-spikes").map(PathBuf::from);
    let out_json = arg_val(args, "--out-json").map(PathBuf::from);

    let (fixture, fixture_sha) = match BenchFixture::read_binary(&fixture_path) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("failed to load fixture: {e}");
            return ExitCode::from(1);
        }
    };

    let (seq, par) = match run_binn_both_modes(&fixture, warmup, partitions, dump_spikes.as_deref())
    {
        Ok(res) => res,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
    };

    let payload = format!(
        "{{\n  \"fixture_sha256\": \"{}\",\n  \"topology\": \"{}\",\n  \"track\": \"{}\",\n  \"n_cells\": {},\n  \"nnz\": {},\n  \"ticks\": {},\n  \"seed\": {},\n  \"warmup\": {},\n  \"partitions\": {},\n  \"cut_edges\": {},\n  \"parity_exact\": true,\n  \"binn_seq\": {{\n    \"wall_secs\": {:.9},\n    \"synaptic_deliveries_per_sec\": {:.3},\n    \"peak_rss_bytes\": {},\n    \"source_spikes\": {},\n    \"synaptic_deliveries\": {},\n    \"cell_updates\": {},\n    \"spike_count\": {},\n    \"spike_raster_sha256\": \"{}\"\n  }},\n  \"binn_part\": {{\n    \"wall_secs\": {:.9},\n    \"synaptic_deliveries_per_sec\": {:.3},\n    \"peak_rss_bytes\": {},\n    \"source_spikes\": {},\n    \"synaptic_deliveries\": {},\n    \"cell_updates\": {},\n    \"spike_count\": {},\n    \"spike_raster_sha256\": \"{}\"\n  }}\n}}\n",
        fixture_sha,
        fixture.topology.as_str(),
        fixture.track.as_str(),
        fixture.n_cells,
        fixture.nnz(),
        fixture.ticks,
        fixture.seed,
        warmup,
        partitions,
        seq.cut_edges,
        seq.wall_secs,
        seq.synaptic_deliveries_per_sec,
        seq.peak_rss_bytes,
        seq.work.source_spikes,
        seq.work.synaptic_deliveries,
        seq.work.cell_updates,
        seq.spike_count,
        seq.spike_raster_sha256,
        par.wall_secs,
        par.synaptic_deliveries_per_sec,
        par.peak_rss_bytes,
        par.work.source_spikes,
        par.work.synaptic_deliveries,
        par.work.cell_updates,
        par.spike_count,
        par.spike_raster_sha256,
    );

    if let Some(path) = out_json {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(&path, &payload) {
            eprintln!("failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
    }
    print!("{payload}");
    ExitCode::SUCCESS
}

fn cmd_smoke(args: &[String]) -> ExitCode {
    let quick = args.iter().any(|a| a == "--quick");
    let n_cells = if quick { 512 } else { 1_000 };
    let fan_out = if quick { 32 } else { 50 };
    let ticks = if quick { 20 } else { 30 };

    for &topology in &[TopologyKind::ErdosRenyi, TopologyKind::Modular] {
        for &track in &[TrackKind::SingleLif, TrackKind::DendriticLif] {
            let spec = FixtureSpec {
                topology,
                track,
                n_cells,
                fan_out,
                ticks,
                max_delay: 4,
                seed: 2026,
                n_modules: 8,
                intra_module_prob: 0.80,
            };
            let fixture = BenchFixture::generate(&spec);
            let (seq, par) = match run_binn_both_modes(&fixture, 1, 4, None) {
                Ok(res) => res,
                Err(e) => {
                    eprintln!("SMOKE FAIL ({:?}/{:?}): {e}", topology, track);
                    return ExitCode::from(1);
                }
            };
            if seq.spike_count == 0 || seq.work.synaptic_deliveries == 0 || seq.cut_edges == 0 {
                eprintln!(
                    "SMOKE FAIL ({:?}/{:?}): degenerate graph (spikes={}, deliveries={}, cut_edges={})",
                    topology, track, seq.spike_count, seq.work.synaptic_deliveries, seq.cut_edges
                );
                return ExitCode::from(1);
            }
            if seq.spike_raster_sha256 != par.spike_raster_sha256 || seq.work != par.work {
                eprintln!(
                    "SMOKE FAIL ({:?}/{:?}): sequential/partitioned mismatch",
                    topology, track
                );
                return ExitCode::from(1);
            }
        }
    }
    println!(
        "SMOKE PASS: connected ER & modular graphs (n_cells={n_cells}, fan_out={fan_out}, nnz={}) verified exact seq/partitioned parity on single_lif & dendritic_lif tracks",
        n_cells * fan_out
    );
    ExitCode::SUCCESS
}
