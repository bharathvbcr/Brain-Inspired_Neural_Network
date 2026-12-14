"""Unified Rust + Python cross-simulator benchmark orchestrator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from scripts.benchmarks.fixture_io import read_spike_raster
from scripts.benchmarks.manifest import (
    environment_record,
    validate_manifest_for_repro,
    write_immutable_manifest,
)
from scripts.benchmarks.parity import (
    verify_binn_exact_parity,
    verify_cross_simulator_parity,
)
from scripts.benchmarks.stats import compute_spread

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_TRACKS: dict[str, tuple[str, ...]] = {
    "brian2": ("single_lif", "dendritic_lif"),
    "norse": ("single_lif",),
    "snntorch": ("single_lif",),
}


def _find_bench_binary(root: Path) -> Path:
    candidate = root / "target" / "release" / "bench-suite"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"release binary not found at {candidate}; run "
        "`cargo build --locked --release -p binn-lab --bin bench-suite`"
    )


def _run_json_cmd(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def _format_markdown_report(
    manifest: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    parity_reports: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# Cross-Simulator Scaling Benchmark Report")
    lines.append("")
    lines.append(
        "**Scope:** Opt-in engineering performance benchmark isolated from frozen "
        "C1/G2/v143-v148 scientific claim protocols. Modeled work counters are "
        "software work proxies, **not hardware energy**."
    )
    lines.append("")
    env = manifest["environment"]
    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- **Git HEAD:** `{env['git_head']}`")
    lines.append(f"- **Cargo.lock SHA-256:** `{env['cargo_lock_sha256']}`")
    lines.append(f"- **rustc:** `{env['rustc']}`")
    lines.append(f"- **OS / CPU:** `{env['os_platform']}` / `{env['cpu_info']}`")
    lines.append(f"- **Topology:** `{manifest['topology']}`")
    lines.append(f"- **Scales:** `{', '.join(manifest['scales'])}`")
    lines.append(f"- **Tracks:** `{', '.join(manifest['tracks'])}`")
    lines.append(f"- **Seeds ({len(manifest['seeds'])}):** `{manifest['seeds']}`")
    lines.append(f"- **Warmup iterations:** `{manifest['warmup']}`")
    lines.append(f"- **Primary metric:** `{manifest['primary_metric']}`")
    lines.append(f"- **Strongest external baseline:** `{manifest['strongest_baseline']}`")
    lines.append("")
    lines.append("## Throughput, Wall-Clock Time, and Peak RSS (Median / IQR / MAD)")
    lines.append("")
    lines.append(
        "| Scale | Track | Simulator | Wall s (med / IQR / MAD) | "
        "Synaptic deliv/s (med / IQR / MAD) | Peak RSS MiB (med / IQR / MAD) | Spikes (med) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for row in summary_rows:
        w = row["wall_secs"]
        d = row["synaptic_deliveries_per_sec"]
        r = row["peak_rss_mib"]
        sp = row["spike_count"]
        lines.append(
            f"| {row['scale']} | {row['track']} | {row['simulator']} "
            f"| {w['median']:.4f} / {w['iqr']:.4f} / {w['mad']:.4f} "
            f"| {d['median']:,.0f} / {d['iqr']:,.0f} / {d['mad']:,.0f} "
            f"| {r['median']:.1f} / {r['iqr']:.1f} / {r['mad']:.1f} "
            f"| {sp['median']:.0f} |"
        )
    lines.append("")
    lines.append("## Spike Parity Verification")
    lines.append("")
    lines.append(
        "| Scale | Track | Candidate vs Ref | Pass | Exact | "
        "Ref Spikes | Cand Spikes | Count Rel Err | Exact F1 | ±1-tick F1 |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|")
    for p in parity_reports:
        lines.append(
            f"| {p['scale']} | {p['track']} | {p['simulator']} vs {p['reference']} "
            f"| {'PASS' if p['passed'] else 'FAIL'} | {p['exact_match']} "
            f"| {p['ref_spike_count']} | {p['cand_spike_count']} "
            f"| {p['count_rel_err']:.4f} | {p['exact_tick_f1']:.4f} | {p['tol_tick_f1']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_suite(
    scales: list[str],
    tracks: list[str],
    topology: str,
    seeds: list[int],
    ticks: int,
    max_delay: int,
    warmup: int,
    external_simulators: list[str],
    out_dir: Path,
    partitions: int = 4,
) -> dict[str, Any]:
    bench_bin = _find_bench_binary(ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = out_dir / "fixtures"
    rasters_dir = out_dir / "rasters"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    rasters_dir.mkdir(parents=True, exist_ok=True)

    fixture_sha256s: dict[str, str] = {}
    trials: list[dict[str, Any]] = []
    parity_reports: list[dict[str, Any]] = []

    # Per-(scale, track, simulator) metric collectors
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    def record(scale: str, track: str, sim: str, seed: int, entry: dict[str, Any]) -> None:
        key = (scale, track, sim)
        grouped.setdefault(key, []).append(entry)
        trials.append({"scale": scale, "track": track, "simulator": sim, "seed": seed, **entry})

    for scale in scales:
        for track in tracks:
            for seed_idx, seed in enumerate(seeds):
                fix_key = f"{scale}_{topology}_{track}_seed{seed}"
                bin_path = fixtures_dir / f"{fix_key}.bin"
                meta_path = fixtures_dir / f"{fix_key}.meta.json"

                export_info = _run_json_cmd(
                    [
                        str(bench_bin),
                        "export",
                        "--scale",
                        scale,
                        "--topology",
                        topology,
                        "--track",
                        track,
                        "--seed",
                        str(seed),
                        "--ticks",
                        str(ticks),
                        "--max-delay",
                        str(max_delay),
                        "--out-bin",
                        str(bin_path),
                        "--out-meta",
                        str(meta_path),
                    ],
                    cwd=ROOT,
                )
                fixture_sha256s[fix_key] = export_info["fixture_sha256"]

                # Dump spikes on the first seed of each (scale, track) for parity verification
                dump_ref = rasters_dir / f"{fix_key}_binn_seq.spk" if seed_idx == 0 else None
                run_cmd = [
                    str(bench_bin),
                    "run",
                    "--fixture",
                    str(bin_path),
                    "--warmup",
                    str(warmup),
                    "--partitions",
                    str(partitions),
                ]
                if dump_ref is not None:
                    run_cmd.extend(["--dump-spikes", str(dump_ref)])

                binn_res = _run_json_cmd(run_cmd, cwd=ROOT)
                binn_parity = verify_binn_exact_parity(binn_res)
                if not binn_parity.passed:
                    raise RuntimeError(f"BINN exact parity failed: {binn_parity.reason}")
                if seed_idx == 0:
                    parity_reports.append({"scale": scale, **binn_parity.to_dict()})

                for mode in ("binn_seq", "binn_part"):
                    record(scale, track, mode, seed, binn_res[mode])

                ref_ticks = ref_cells = None
                if dump_ref is not None:
                    ref_ticks, ref_cells = read_spike_raster(dump_ref)

                for sim in external_simulators:
                    supported = EXTERNAL_TRACKS.get(sim, ("single_lif",))
                    if track not in supported:
                        continue
                    dump_cand = rasters_dir / f"{fix_key}_{sim}.spk" if seed_idx == 0 else None
                    py_cmd = [
                        sys.executable,
                        "-m",
                        "scripts.benchmarks.run_adapter",
                        "--simulator",
                        sim,
                        "--fixture",
                        str(bin_path),
                        "--warmup",
                        str(warmup),
                    ]
                    if dump_cand is not None:
                        py_cmd.extend(["--dump-spikes", str(dump_cand)])
                    sim_res = _run_json_cmd(py_cmd, cwd=ROOT)
                    record(scale, track, sim, seed, sim_res)

                    if dump_cand is not None and ref_ticks is not None and ref_cells is not None:
                        cand_ticks, cand_cells = read_spike_raster(dump_cand)
                        p_rep = verify_cross_simulator_parity(
                            ref_ticks=ref_ticks,
                            ref_cells=ref_cells,
                            cand_ticks=cand_ticks,
                            cand_cells=cand_cells,
                            simulator=sim,
                            track=track,
                        )
                        parity_reports.append({"scale": scale, **p_rep.to_dict()})
                        if not p_rep.passed:
                            raise RuntimeError(p_rep.reason)

    summary_rows: list[dict[str, Any]] = []
    noise_floor: dict[str, Any] = {}
    best_ext_name = "none"
    best_ext_dps = -1.0

    for (scale, track, sim), entries in sorted(grouped.items()):
        wall_stats = compute_spread([e["wall_secs"] for e in entries]).to_dict()
        dps_stats = compute_spread([e["synaptic_deliveries_per_sec"] for e in entries]).to_dict()
        rss_bytes_stats = compute_spread([e["peak_rss_bytes"] for e in entries]).to_dict()
        rss_mib_stats = compute_spread(
            [e["peak_rss_bytes"] / (1024.0 * 1024.0) for e in entries]
        ).to_dict()
        spike_stats = compute_spread([e["spike_count"] for e in entries]).to_dict()

        row = {
            "scale": scale,
            "track": track,
            "simulator": sim,
            "wall_secs": wall_stats,
            "synaptic_deliveries_per_sec": dps_stats,
            "peak_rss_bytes": rss_bytes_stats,
            "peak_rss_mib": rss_mib_stats,
            "spike_count": spike_stats,
        }
        summary_rows.append(row)
        noise_floor[f"{scale}:{track}:{sim}"] = {
            "wall_secs_median": wall_stats["median"],
            "wall_secs_iqr": wall_stats["iqr"],
            "wall_secs_mad": wall_stats["mad"],
            "deliveries_per_sec_median": dps_stats["median"],
            "deliveries_per_sec_iqr": dps_stats["iqr"],
            "deliveries_per_sec_mad": dps_stats["mad"],
            "peak_rss_bytes_median": rss_bytes_stats["median"],
            "peak_rss_bytes_iqr": rss_bytes_stats["iqr"],
            "peak_rss_bytes_mad": rss_bytes_stats["mad"],
        }
        if sim not in ("binn_seq", "binn_part") and dps_stats["median"] > best_ext_dps:
            best_ext_dps = float(dps_stats["median"])
            best_ext_name = f"{sim} ({scale}/{track})"

    manifest = {
        "schema_version": 1,
        "benchmark_suite": "binn_cross_simulator_v1",
        "environment": environment_record(ROOT),
        "topology": topology,
        "scales": scales,
        "tracks": tracks,
        "ticks": ticks,
        "max_delay": max_delay,
        "warmup": warmup,
        "partitions": partitions,
        "seeds": seeds,
        "external_simulators": external_simulators,
        "fixture_sha256s": fixture_sha256s,
        "strongest_baseline": best_ext_name,
        "scale": ",".join(scales),
        "primary_metric": "synaptic_deliveries_per_sec",
        "noise_floor": noise_floor,
        "parity_all_passed": all(p["passed"] for p in parity_reports),
    }

    manifest_path = out_dir / "manifest.json"
    write_immutable_manifest(manifest_path, manifest)

    results_payload = {
        "manifest_path": str(manifest_path),
        "summary": summary_rows,
        "parity": parity_reports,
        "trials": trials,
    }
    (out_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    md = _format_markdown_report(manifest, summary_rows, parity_reports)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")

    sys.stdout.write(md + "\n")
    sys.stdout.write(f"Manifest written: {manifest_path}\n")
    sys.stdout.write(f"Summary written:  {out_dir / 'summary.md'}\n")
    return results_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified Rust + Python cross-simulator benchmark suite."
    )
    parser.add_argument("--quick", action="store_true", help="Fast 100k 5-seed benchmark sweep.")
    parser.add_argument(
        "--scales",
        default="100k",
        help="Comma-separated scales (100k,1m,10m).",
    )
    parser.add_argument(
        "--tracks",
        default="single_lif,dendritic_lif",
        help="Comma-separated tracks (single_lif,dendritic_lif).",
    )
    parser.add_argument("--topology", default="modular", choices=("er", "modular"))
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds (>=5 recommended).")
    parser.add_argument("--seed-base", type=int, default=1001, help="First seed integer.")
    parser.add_argument("--ticks", type=int, default=30, help="Simulation ticks per run.")
    parser.add_argument("--max-delay", type=int, default=4, help="Max positive integer delay.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per trial.")
    parser.add_argument("--partitions", type=int, default=4, help="BINN partition count.")
    parser.add_argument(
        "--simulators",
        default="brian2,norse,snntorch",
        help="Comma-separated external Python simulators (or 'none').",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Validate an existing manifest and reproduce its benchmark configuration.",
    )
    parser.add_argument(
        "--strict-git",
        action="store_true",
        help="Fail on git HEAD mismatch when reproducing from --manifest.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    args = parser.parse_args(argv)

    if args.manifest is not None:
        m = validate_manifest_for_repro(args.manifest, ROOT, strict_git=args.strict_git)
        scales = list(m["scales"])
        tracks = list(m["tracks"])
        topology = str(m["topology"])
        seeds = [int(s) for s in m["seeds"]]
        ticks = int(m["ticks"])
        max_delay = int(m["max_delay"])
        warmup = int(m["warmup"])
        partitions = int(m.get("partitions", 4))
        ext_sims = list(m.get("external_simulators", ["brian2", "norse", "snntorch"]))
    else:
        if args.quick:
            scales = ["100k"]
            tracks = ["single_lif", "dendritic_lif"]
            seeds = [args.seed_base + i for i in range(max(args.seeds, 5))]
            ticks = min(args.ticks, 30)
            warmup = max(args.warmup, 1)
        else:
            scales = [s.strip() for s in args.scales.split(",") if s.strip()]
            tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
            seeds = [args.seed_base + i for i in range(args.seeds)]
            ticks = args.ticks
            warmup = args.warmup
        topology = args.topology
        max_delay = args.max_delay
        partitions = args.partitions
        if args.simulators.strip().lower() in ("none", ""):
            ext_sims = []
        else:
            ext_sims = [s.strip() for s in args.simulators.split(",") if s.strip()]

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = ROOT / "results" / "benchmarks" / f"run_{stamp}"

    run_suite(
        scales=scales,
        tracks=tracks,
        topology=topology,
        seeds=seeds,
        ticks=ticks,
        max_delay=max_delay,
        warmup=warmup,
        external_simulators=ext_sims,
        out_dir=out_dir,
        partitions=partitions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
