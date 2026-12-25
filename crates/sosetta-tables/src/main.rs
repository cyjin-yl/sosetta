// SPDX-License-Identifier: AGPL-3.0-only
//! CLI entrypoint for `sosetta-tables`: compiles/invokes `scan.c` and reduces
//! its chunk diagrams into the four `sosetta-core` decision tables.

use sosetta_tables::{load_target_record, reduce_and_emit, run_scans, Scan, WALK_FEATURES, WIDE_FEATURES};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

fn usage() -> ! {
    eprintln!(
        "sosetta-tables {} — offline A64 decision-table scanner & BDD reducer\n\
         \n\
         USAGE:\n\
           sosetta-tables --scanner <path> --work <dir> [--scanner-source <scan.c>]\n\
                          [--target <name>] [--targets <sosetta-targets.json>]\n\
                          [--workers <n>] [--output <tables-dir>]\n",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let mut scanner: Option<PathBuf> = None;
    let mut scanner_source = PathBuf::from("crates/sosetta-tables/scanner/scan.c");
    let mut work: Option<PathBuf> = None;
    let mut target_name = "sm8250-kryo585".to_owned();
    let mut targets_path = PathBuf::from("configs/sosetta-targets.json");
    let mut workers: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut output_dir = PathBuf::from("crates/sosetta-core/tables");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => usage(),
            "--scanner" => scanner = Some(PathBuf::from(next_arg(&args, &mut i, "--scanner")?)),
            "--scanner-source" => {
                scanner_source = PathBuf::from(next_arg(&args, &mut i, "--scanner-source")?)
            }
            "--work" => work = Some(PathBuf::from(next_arg(&args, &mut i, "--work")?)),
            "--target" => target_name = next_arg(&args, &mut i, "--target")?,
            "--targets" => targets_path = PathBuf::from(next_arg(&args, &mut i, "--targets")?),
            "--workers" => {
                workers = next_arg(&args, &mut i, "--workers")?
                    .parse()
                    .map_err(|_| "invalid --workers value".to_owned())?;
                if workers == 0 {
                    return Err("--workers must be at least 1".to_owned());
                }
            }
            "--output" => output_dir = PathBuf::from(next_arg(&args, &mut i, "--output")?),
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let scanner = scanner
        .ok_or("missing required --scanner <path>")?
        .canonicalize()
        .map_err(|e| format!("resolve --scanner: {e}"))?;
    let work = work.ok_or("missing required --work <dir>")?;

    let catalog_text = fs::read_to_string(&targets_path)
        .map_err(|e| format!("read {}: {e}", targets_path.display()))?;
    let record = load_target_record(&catalog_text, &target_name)?;

    let (decoders, source_sha, bin_sha) =
        run_scans(&scanner, &scanner_source, &work, &record.llvm_mattr, workers)?;
    let walk = Scan::load(&work.join("walk"), workers)?;
    let target = Scan::load(&work.join("target"), workers)?;
    let writes = Scan::load(&work.join("writes"), workers)?;

    let mut source_header: Vec<String> = decoders.into_iter().map(|d| format!("decoder {d}")).collect();
    source_header.push(format!("walk-features {WALK_FEATURES}"));
    source_header.push(format!("wide-features {WIDE_FEATURES}"));
    source_header.push(format!("scanner-sha256 {source_sha}"));
    source_header.push(format!("scanner-binary-sha256 {bin_sha}"));
    source_header.push(format!("words {}", 1u64 << 32));
    source_header.push("check target-mismatches 0".to_owned());
    source_header.push("check form-mismatches 0".to_owned());

    let summary = reduce_and_emit(&walk, &target, &writes, &record, &source_header, &output_dir)?;
    println!("{}", summary.to_json().compact());
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("sosetta-tables: {err}");
        process::exit(1);
    }
}
