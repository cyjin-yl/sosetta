// SPDX-License-Identifier: AGPL-3.0-only
//! Time fresh CLI processes against synthetic data under a private temporary root.

#[path = "../tests/fixtures/aot.rs"]
mod fixture;

use sosetta_core::aot_cache::{aot_cache_key, binary_id_from_macho};
use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;
use std::env;
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::Path;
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

fn measure(cli: &Path, dir: &Path, shift: u8, samples: usize) -> Result<()> {
    // Same 32 KiB straight-line text and signed extent for both slot sizes.
    let mut words = vec![0x9100_0421; 8192]; // ADD X1, X1, #1
    words[0] = 0xD940_8041; // LDAPUR
    words[8191] = 0xD65F_0BFF; // RETAA
    let source = fixture::signed_with_limit(&words, shift, 65536);
    fs::write(dir.join("input"), &source)?;
    fs::write(dir.join("key"), b"synthetic SOSP benchmark only")?;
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
    let entry = dir.join("db").join(&key.relative_path);
    let mut prepare = Command::new(cli);
    prepare.current_dir(dir).args([
        "prepare-page-patch",
        "--target",
        TARGET,
        "--plain-pointer-abi",
        "--input",
        "input",
        "--db-root",
        "db",
        "--page-patch-key-file",
        "key",
        "--xnu-page-size",
        &page_size.to_string(),
    ]);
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
        let mut expected = Json::parse(&stdout)?;
        if expected.get("cache_hit") != Some(&Json::Bool(false))
            || expected.get("translated") != Some(&Json::Bool(true))
            || expected.get("page_size") != Some(&Json::Int(page_size.into()))
            || expected.get("relative_path") != Some(&Json::Str(key.relative_path.clone()))
            || expected.get("original_cdhash") != Some(&Json::Str(cdhash.clone()))
            || expected.get("edit_count") != Some(&Json::Int(5))
        {
            return Err(format!("unexpected cold result: {stdout}").into());
        }
        if round >= WARMUPS {
            cold.push(elapsed);
        }
        let before = fs::symlink_metadata(&entry)?;
        let bytes = fs::read(&entry)?;
        if !before.is_file() || before.mode() & 0o777 != 0o600 || bytes.len() != 180 {
            return Err("unexpected SOSP file type, mode or length".into());
        }
        if reference.get_or_insert_with(|| bytes.clone()) != &bytes {
            return Err("cold producers disagreed on the bundle".into());
        }
        expected.set("cache_hit", true).set("translated", false);
        let mut hits = [(&mut prepare, &mut hit), (&mut lookup, &mut read_only)];
        if round % 2 == 1 {
            hits.reverse();
        }
        for (command, times) in hits {
            let (elapsed, stdout) = invoke(command)?;
            let after = fs::symlink_metadata(&entry)?;
            if Json::parse(&stdout)? != expected
                || before.ino() != after.ino()
                || before.modified()? != after.modified()?
                || fs::read(&entry)? != bytes
            {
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

fn main() -> Result<()> {
    const USAGE: &str = "usage: aot-cache-bench /path/to/sosetta [samples]";
    let mut args = env::args().skip(1);
    let cli = fs::canonicalize(args.next().ok_or(USAGE)?)?;
    let samples = args.next().map(|n| n.parse()).transpose()?.unwrap_or(101);
    if args.next().is_some() || !(1..=10000).contains(&samples) {
        return Err(USAGE.into());
    }
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let dir = env::temp_dir().join(format!("sosetta-aot-{}-{nonce}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let result = [12, 14]
        .into_iter()
        .try_for_each(|shift| measure(&cli, &dir, shift, samples));
    fs::remove_dir_all(dir)?;
    result
}
