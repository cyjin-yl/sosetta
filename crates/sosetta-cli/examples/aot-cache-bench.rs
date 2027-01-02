// SPDX-License-Identifier: AGPL-3.0-only
//! Time fresh CLI processes against synthetic data under a private temporary root.

#[path = "../tests/fixtures/aot.rs"]
mod fixture;

use sosetta_core::aot_cache::{aot_cache_key, binary_id_from_macho, AotCacheKey};
use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;
use std::env;
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WARMUPS: usize = 5;
const TARGET: &str = "sm8250-kryo585";

fn invoke(command: &mut Command) -> Result<(Duration, String)> {
    let start = Instant::now();
    let output = command.output()?;
    let elapsed = start.elapsed();
    if !output.status.success() {
        return Err(format!("{command:?}: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok((elapsed, String::from_utf8(output.stdout)?))
}

fn report(label: &str, samples: &mut [Duration]) {
    samples.sort_unstable();
    let ms = |p: usize| samples[(samples.len() * p).div_ceil(100) - 1].as_secs_f64() * 1000.0;
    println!("{label} p50_ms={:.4} p99_ms={:.4}", ms(50), ms(99));
}

fn source_fixture(shift: u8, variant: u32) -> Vec<u8> {
    // Same 32 KiB straight-line text and signed extent for both slot sizes.
    let mut words = vec![0x9100_0421; 8192]; // ADD X1, X1, #1
    words[0] = 0xD940_8041; // LDAPUR
    words[1] += variant << 10; // Vary the ADD immediate to give each input its own CDHash.
    words[8191] = 0xD65F_0BFF; // RETAA
    fixture::signed_with_limit(&words, shift, 65536)
}

fn prepare_command(cli: &Path, dir: &Path, page_size: u32) -> Command {
    let mut command = Command::new(cli);
    command.current_dir(dir).args([
        "prepare-page-patch",
        "--target",
        TARGET,
        "--plain-pointer-abi",
        "--db-root",
        "db",
        "--page-patch-key-file",
        "key",
        "--xnu-page-size",
        &page_size.to_string(),
    ]);
    command
}

struct Entry {
    path: PathBuf,
    metadata: fs::Metadata,
    bytes: Vec<u8>,
}

impl Entry {
    fn check_unchanged(&self) -> Result<()> {
        let after = fs::symlink_metadata(&self.path)?;
        if self.metadata.ino() != after.ino()
            || self.metadata.modified()? != after.modified()?
            || fs::read(&self.path)? != self.bytes
        {
            return Err(format!("cached entry changed: {}", self.path.display()).into());
        }
        Ok(())
    }
}

fn check_cold(
    dir: &Path,
    key: &AotCacheKey,
    page_size: u32,
    stdout: &str,
) -> Result<(Entry, Json)> {
    let mut report = Json::parse(stdout)?;
    if report.get("cache_hit") != Some(&Json::Bool(false))
        || report.get("translated") != Some(&Json::Bool(true))
        || report.get("page_size") != Some(&Json::Int(page_size.into()))
        || report.get("relative_path") != Some(&Json::Str(key.relative_path.clone()))
        || report.get("original_cdhash") != Some(&Json::Str(key.binary_id.clone()))
        || report.get("edit_count") != Some(&Json::Int(5))
    {
        return Err(format!("unexpected cold result: {stdout}").into());
    }
    let path = dir.join("db").join(&key.relative_path);
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.mode() & 0o777 != 0o600 || metadata.len() != 180 {
        return Err("unexpected SOSP file type, mode or length".into());
    }
    let bytes = fs::read(&path)?;
    report.set("cache_hit", true).set("translated", false);
    Ok((
        Entry {
            path,
            metadata,
            bytes,
        },
        report,
    ))
}

fn measure(cli: &Path, dir: &Path, shift: u8, samples: usize) -> Result<()> {
    let source = source_fixture(shift, 0);
    fs::write(dir.join("input"), &source)?;
    let page_size = 1_u32 << shift;
    let (_, relative) = invoke(Command::new(cli).current_dir(dir).args([
        "aot-cache-key",
        "--target",
        TARGET,
        "--input",
        "input",
        "--raw-path",
    ]))?;
    let (cdhash, _) = binary_id_from_macho(&source, false)?;
    let key = aot_cache_key(TARGET, "v1", "plain-pointer-abi", &cdhash)?;
    if relative.trim() != key.relative_path {
        return Err("CLI and library cache paths disagree".into());
    }
    let mut prepare = prepare_command(cli, dir, page_size);
    prepare.args(["--input", "input"]);
    let mut lookup = Command::new(cli);
    lookup
        .current_dir(dir)
        .args(prepare.get_args())
        .arg("--lookup-only");
    let mut cold = Vec::with_capacity(samples);
    let mut hit = Vec::with_capacity(samples);
    let mut read_only = Vec::with_capacity(samples);
    let mut reference = None;
    for round in 0..samples + WARMUPS {
        let (elapsed, stdout) = invoke(&mut prepare)?;
        let (entry, expected) = check_cold(dir, &key, page_size, &stdout)?;
        if round >= WARMUPS {
            cold.push(elapsed);
        }
        if reference.get_or_insert_with(|| entry.bytes.clone()) != &entry.bytes {
            return Err("cold producers disagreed on the bundle".into());
        }
        let mut hits = [(&mut prepare, &mut hit), (&mut lookup, &mut read_only)];
        if round % 2 == 1 {
            hits.reverse();
        }
        for (command, times) in hits {
            let (elapsed, stdout) = invoke(command)?;
            entry.check_unchanged()?;
            if Json::parse(&stdout)? != expected {
                return Err(format!("unexpected cache hit: {stdout}").into());
            }
            if round >= WARMUPS {
                times.push(elapsed);
            }
        }
        fs::remove_dir_all(dir.join("db"))?;
    }
    if fs::read(dir.join("input"))? != source {
        return Err("input changed".into());
    }
    println!(
        "page_size={page_size} samples={samples} exact=true bundle_sha256={}",
        sha256_hex(&reference.unwrap())
    );
    report("cold", &mut cold);
    report("hit", &mut hit);
    report("lookup_only", &mut read_only);
    Ok(())
}

fn time_group(commands: &mut [Command], expected: &str) -> Result<Duration> {
    let mut time = Duration::ZERO;
    let mut reports = String::new();
    for command in commands {
        let (elapsed, stdout) = invoke(command)?;
        time += elapsed;
        reports.push_str(&stdout);
    }
    if reports != expected {
        return Err("cache reports differ from the expected ordered hits".into());
    }
    Ok(time)
}

fn measure_batch(cli: &Path, dir: &Path, shift: u8, samples: usize) -> Result<()> {
    const INPUTS: u32 = 8;
    let page_size = 1_u32 << shift;
    let mut batch = prepare_command(cli, dir, page_size);
    let mut singles = Vec::new();
    let mut entries = Vec::new();
    let mut expected = String::new();
    let mut bundles = Vec::new();
    for index in 0..INPUTS {
        let name = format!("input-{index}");
        let source = source_fixture(shift, index);
        fs::write(dir.join(&name), &source)?;
        let (cdhash, _) = binary_id_from_macho(&source, false)?;
        let key = aot_cache_key(TARGET, "v1", "plain-pointer-abi", &cdhash)?;
        let mut single = prepare_command(cli, dir, page_size);
        single.args(["--input", &name]);
        let (_, stdout) = invoke(&mut single)?;
        let (entry, expected_hit) = check_cold(dir, &key, page_size, &stdout)?;
        expected.push_str(&expected_hit.compact());
        expected.push('\n');
        bundles.extend_from_slice(&entry.bytes);
        entries.push(entry);
        batch.args(["--batch-input", &name]);
        singles.push(single);
    }
    for mode in ["hit", "lookup_only"] {
        if mode == "lookup_only" {
            for command in singles.iter_mut().chain(std::iter::once(&mut batch)) {
                command.arg("--lookup-only");
            }
        }
        let mut separate_times = Vec::with_capacity(samples);
        let mut batch_times = Vec::with_capacity(samples);
        for round in 0..samples + WARMUPS {
            let mut cases = [
                (&mut singles[..], &mut separate_times),
                (std::slice::from_mut(&mut batch), &mut batch_times),
            ];
            if round % 2 == 1 {
                cases.reverse();
            }
            for (commands, times) in cases {
                let elapsed = time_group(commands, &expected)?;
                if round >= WARMUPS {
                    times.push(elapsed);
                }
            }
        }
        for (index, entry) in entries.iter().enumerate() {
            entry.check_unchanged()?;
            if fs::read(dir.join(format!("input-{index}")))? != source_fixture(shift, index as u32)
            {
                return Err(format!("input {index} changed").into());
            }
        }
        println!(
            "page_size={page_size} mode={mode} inputs={INPUTS} samples={samples} exact=true bundles_sha256={}",
            sha256_hex(&bundles)
        );
        report("separate", &mut separate_times);
        report("batch", &mut batch_times);
    }
    fs::remove_dir_all(dir.join("db"))?;
    Ok(())
}

fn main() -> Result<()> {
    const USAGE: &str = "usage: aot-cache-bench /path/to/sosetta [--batch] [samples]";
    let mut args = env::args().skip(1).peekable();
    let cli = fs::canonicalize(args.next().ok_or(USAGE)?)?;
    let batch = args.next_if(|arg| arg == "--batch").is_some();
    let samples = args.next().map(|n| n.parse()).transpose()?.unwrap_or(101);
    if args.next().is_some() || !(1..=10000).contains(&samples) {
        return Err(USAGE.into());
    }
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let dir = env::temp_dir().join(format!("sosetta-aot-{}-{nonce}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let run = if batch { measure_batch } else { measure };
    let result = fs::write(dir.join("key"), b"synthetic SOSP benchmark only")
        .map_err(Into::into)
        .and_then(|_| {
            [12, 14]
                .into_iter()
                .try_for_each(|shift| run(&cli, &dir, shift, samples))
        });
    fs::remove_dir_all(dir)?;
    result
}
