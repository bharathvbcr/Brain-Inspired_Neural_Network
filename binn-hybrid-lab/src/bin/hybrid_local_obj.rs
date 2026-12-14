use std::path::{Path, PathBuf};
use std::process::ExitCode;

use binn_hybrid_lab::{run_local_obj, LocalObjConfig, LocalObjReport};

fn main() -> ExitCode {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let quick = args.iter().any(|a| a == "--quick");
    let held_out = args.iter().any(|a| a == "--held-out");
    let out_dir = args
        .windows(2)
        .find(|pair| pair[0] == "--out-dir")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| PathBuf::from("hybrid-results/local-obj"));

    let config = if quick {
        LocalObjConfig::quick()
    } else if held_out {
        LocalObjConfig::held_out()
    } else {
        LocalObjConfig::development()
    };

    let report = run_local_obj(&config);
    if let Err(err) = write_report(&out_dir, &report) {
        eprintln!("failed to write local-objective report: {err}");
        return ExitCode::from(1);
    }

    println!("BINN-Hybrid local-obj protocol: {}", report.protocol_hash);
    for d in &report.decisions {
        println!(
            "{} best_D*={} compute={:.2}x verdict={}",
            d.arm.as_str(),
            d.best_d_star
                .map(|v| v.to_string())
                .unwrap_or_else(|| "none".into()),
            d.mean_compute_ratio_vs_bptt,
            d.verdict.as_str()
        );
    }
    println!("results: {}", out_dir.display());
    ExitCode::SUCCESS
}

fn write_report(out_dir: &Path, report: &LocalObjReport) -> std::io::Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let stem = &report.protocol_hash;
    std::fs::write(out_dir.join(format!("{stem}.md")), report.render_markdown())?;
    std::fs::write(out_dir.join(format!("{stem}.csv")), report.render_csv())?;
    Ok(())
}
