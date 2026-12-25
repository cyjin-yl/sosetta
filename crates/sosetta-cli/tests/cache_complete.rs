// SPDX-License-Identifier: AGPL-3.0-only
//! Exercise complete-cache publication through the actual CLI, using authored
//! split-cache bytes and independently constructed SHA-256 CodeDirectories.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use sosetta_core::json::Json;
use sosetta_core::macho::{verify_code_pages, CodeSigRange};
use sosetta_core::sha256::{hmac_sha256, sha256, sha256_hex};

const NAME: &str = "dyld_shared_cache_arm64e";
type Files = BTreeMap<String, Vec<u8>>;

fn number(value: &Json) -> usize {
    match value { Json::Int(number) => (*number).try_into().unwrap(), _ => panic!("expected integer") }
}
fn text(value: &Json) -> &str {
    match value { Json::Str(text) => text, _ => panic!("expected string") }
}
fn list(value: &Json) -> &[Json] {
    match value { Json::List(items) => items, _ => panic!("expected list") }
}
fn read32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn read64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
fn put_be(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn sign(bytes: &mut Vec<u8>) {
    // Append rather than overwrite: audit fixtures can use the placeholder
    // signature allocation for synthetic slide-info.
    let offset = bytes.len().div_ceil(4096) * 4096;
    let pages = offset / 4096;
    let directory_length = 64 + pages * 32;
    let signature_length = 20 + directory_length;
    let allocation = signature_length.div_ceil(4096) * 4096;
    bytes.resize(offset + allocation, 0);
    put64(bytes, 0x28, offset as u64);
    put64(bytes, 0x30, allocation as u64);
    for (at, value) in [(0, 0xFADE0CC0), (4, signature_length as u32), (8, 1), (12, 0), (16, 20)] {
        put_be(bytes, offset + at, value);
    }
    let directory = offset + 20;
    for (at, value) in [
        (0, 0xFADE0C02), (4, directory_length as u32), (8, 0x20100), (12, 2),
        (16, 64), (20, 48), (24, 0), (28, pages as u32), (32, offset as u32),
    ] { put_be(bytes, directory + at, value); }
    bytes[directory + 36..directory + 40].copy_from_slice(&[32, 2, 0, 12]);
    bytes[directory + 48..directory + 59].copy_from_slice(b"cache-test\0");
    for page in 0..pages {
        let digest = sha256(&bytes[page * 4096..(page + 1) * 4096]);
        let at = directory + 64 + page * 32;
        bytes[at..at + 32].copy_from_slice(&digest);
    }
    verify_code_pages(bytes, CodeSigRange { offset: offset as u64, size: allocation as u64 }).unwrap();
}

/// Two executable subcaches from the public corpus, plus one unmodified
/// read-only subcache that must also be copied and verified for publication.
fn split_files() -> Files {
    let corpus = Json::parse(include_str!("../../sosetta-core/tests/corpus/cache-fixtures.json")).unwrap();
    let Json::Object(specs) = corpus.get("sets").unwrap().get("split").unwrap() else { panic!("missing split fixture") };
    let mut files: Files = specs.iter().map(|(suffix, spec)| {
        let mut bytes = vec![0; number(spec.get("size").unwrap())];
        for chunk in list(spec.get("chunks").unwrap()) {
            let [offset, encoded] = list(chunk) else { panic!("bad chunk") };
            let (offset, encoded) = (number(offset), text(encoded));
            for at in (0..encoded.len()).step_by(2) {
                bytes[offset + at / 2] = u8::from_str_radix(&encoded[at..at + 2], 16).unwrap();
            }
        }
        (suffix.clone(), bytes)
    }).collect();
    let mut child = vec![0; 0x4000];
    child[..16].copy_from_slice(&files[""][..16]);
    child[0x58..0x68].fill(0xD7);
    put32(&mut child, 0x10, 0x200);
    put32(&mut child, 0x14, 1);
    put64(&mut child, 0x200, 0x180080000);
    put64(&mut child, 0x208, 0x1000);
    put64(&mut child, 0x210, 0x1000);
    put32(&mut child, 0x218, 1);
    put32(&mut child, 0x21c, 1);
    child[0x1000..0x2000].fill(0x5A);

    let main = files.get_mut("").unwrap();
    let (old_at, old_count) = (read32(main, 0x188) as usize, read32(main, 0x18c) as usize);
    let entries = main[old_at..old_at + 56 * old_count].to_vec();
    let at = main.len();
    main.resize(at + 56 * (old_count + 1), 0);
    main[at..at + entries.len()].copy_from_slice(&entries);
    let extra = at + entries.len();
    main[extra..extra + 16].copy_from_slice(&child[0x58..0x68]);
    main[extra + 24..extra + 30].copy_from_slice(b".data\0");
    put32(main, 0x188, at as u32);
    put32(main, 0x18c, (old_count + 1) as u32);
    files.insert(".data".into(), child);
    for bytes in files.values_mut() { sign(bytes); }
    files
}

struct Work(PathBuf);
impl Work {
    fn new(files: &Files) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("sosetta-cli-complete-{}-{nonce}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        let work = Self(path);
        for (suffix, bytes) in files { fs::write(work.0.join(format!("{NAME}{suffix}")), bytes).unwrap(); }
        work
    }
    fn command(&self, output: &Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sosetta"));
        command.args(["cache-translate", "--complete-cache", "--apply-pauth", "--cache"])
            .arg(self.0.join(NAME)).arg("--output-dir").arg(output)
            .env("SOSETTA_SNAPSHOT_DIR", &self.0);
        command
    }
}
impl Drop for Work {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn error(output: &Output) -> String {
    assert!(!output.status.success(), "command unexpectedly succeeded");
    String::from_utf8(output.stderr.clone()).unwrap()
}

fn report_json(raw: &str) -> Json {
    // The core's minimal JSON type stores integers only. Validate the CLI's
    // floating-point timing separately, then parse the complete remaining
    // report with that nondeterministic field normalized.
    let field = "\"elapsed_ms\":";
    let start = raw.find(field).unwrap() + field.len();
    let end = start + raw[start..].find(',').unwrap();
    let elapsed: f64 = raw[start..end].trim().parse().unwrap();
    assert!(elapsed.is_finite() && elapsed >= 0.0);
    let mut normalized = raw.to_owned();
    normalized.replace_range(start..end, "0");
    Json::parse(&normalized).unwrap()
}

#[test]
fn complete_cache_publishes_every_file_with_bound_hashes_signatures_and_reports() {
    let files = split_files();
    let work = Work::new(&files);
    let destination = work.0.join("complete");
    let result = work.command(&destination).output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let manifest = Json::parse(&fs::read_to_string(destination.join("sosetta-cache-manifest.json")).unwrap()).unwrap();
    let raw_report = fs::read_to_string(destination.join("sosetta-translation-report.json")).unwrap();
    assert_eq!(raw_report.trim_end(), String::from_utf8(result.stdout).unwrap().trim_end());
    let report = report_json(&raw_report);
    assert_eq!(report.get("complete_cache"), Some(&Json::Bool(true)));
    assert_eq!(report.get("complete_cache_manifest"), Some(&manifest));
    assert_eq!(manifest.get("schema"), Some(&Json::Str("sosetta-complete-cache-v1".into())));
    assert_eq!(manifest.get("cache_files"), Some(&Json::Int(3)));
    assert_eq!(manifest.get("images_considered"), Some(&Json::Int(5)));
    assert_eq!(manifest.get("files_preserved"), Some(&Json::Int(1)));
    assert_eq!(manifest.get("os_boot_verified"), Some(&Json::Bool(false)));
    let mut page_total = 0;
    let mut byte_total = 0;
    let mut names = BTreeSet::new();
    for file in list(manifest.get("files").unwrap()) {
        let name = text(file.get("name").unwrap());
        assert!(names.insert(name.to_owned()), "duplicate manifest file");
        let bytes = fs::read(destination.join(name)).unwrap();
        let original = &files[name.strip_prefix(NAME).unwrap()];
        assert_eq!(text(file.get("input_sha256").unwrap()), sha256_hex(original));
        assert_eq!(text(file.get("output_sha256").unwrap()), sha256_hex(&bytes));
        assert_eq!(number(file.get("bytes").unwrap()), bytes.len());
        let signature = verify_code_pages(&bytes, CodeSigRange { offset: read64(&bytes, 0x28), size: read64(&bytes, 0x30) }).unwrap();
        assert_eq!(text(file.get("cdhash").unwrap()), signature.cdhash);
        assert_eq!(number(file.get("code_pages_verified").unwrap()), signature.code_pages_verified);
        page_total += signature.code_pages_verified;
        byte_total += bytes.len();
        if name.ends_with(".data") {
            assert_eq!(file.get("translated"), Some(&Json::Bool(false)));
            assert_eq!(&bytes, original);
        } else {
            assert_eq!(file.get("translated"), Some(&Json::Bool(true)));
        }
    }
    assert_eq!(names, files.keys().map(|suffix| format!("{NAME}{suffix}")).collect());
    assert_eq!(number(manifest.get("code_pages_verified").unwrap()), page_total);
    assert_eq!(number(manifest.get("output_bytes").unwrap()), byte_total);
    assert_eq!(fs::read_dir(&destination).unwrap().count(), files.len() + 2);
}

#[test]
fn complete_cache_requires_explicit_unsealed_policy_and_publishes_its_limitations() {
    let path = "/usr/lib/system/libcorecrypto_noasm.dylib";
    let mut files = split_files();
    let main = files.get_mut("").unwrap();
    // Add an authored, stale seal to the first image without altering its
    // bounded executable section or the other images' code.
    let command = 0x1020;
    let old_size = read32(main, command + 4) as usize;
    let commands_size = read32(main, 0x1014) as usize;
    let section = command + old_size;
    main.copy_within(section..command + commands_size, section + 80);
    main[section..section + 80].fill(0);
    put32(main, command + 4, (old_size + 80) as u32);
    put32(main, command + 64, 5);
    main[section..section + 12].copy_from_slice(b"__fips_hmacs");
    main[section + 16..section + 22].copy_from_slice(b"__TEXT");
    put64(main, section + 32, 0x180000E00);
    put64(main, section + 40, 32);
    put32(main, section + 48, 0x1E00);
    main[0x1E00..0x1E20].fill(0x5A);
    let identity = 0x1250;
    assert_eq!(read32(main, identity), 0xD);
    let old_identity_size = read32(main, identity + 4) as usize;
    let identity_size = (24 + path.len() + 1).div_ceil(8) * 8;
    main[identity..identity + identity_size].fill(0);
    put32(main, identity, 0xD);
    put32(main, identity + 4, identity_size as u32);
    put32(main, identity + 8, 24);
    main[identity + 24..identity + 24 + path.len()].copy_from_slice(path.as_bytes());
    put32(main, 0x1014, (commands_size + 80 + identity_size - old_identity_size) as u32);
    let name_offset = main.len();
    main.extend_from_slice(path.as_bytes());
    main.push(0);
    put32(main, 0x800 + 24, name_offset as u32);
    sign(main);

    let work = Work::new(&files);
    let strict = work.0.join("strict");
    assert!(error(&work.command(&strict).output().unwrap()).contains("FIPS __text offset"));
    assert!(!strict.exists());
    let destination = work.0.join("preserved");
    let result = work.command(&destination).arg("--preserve-unsealed-fips").output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let report = report_json(&fs::read_to_string(destination.join("sosetta-translation-report.json")).unwrap());
    let manifest = Json::parse(&fs::read_to_string(destination.join("sosetta-cache-manifest.json")).unwrap()).unwrap();
    for value in [&report, &manifest] {
        assert_eq!(value.get("preserved_unsealed_fips"), Some(&Json::Int(1)));
        assert_eq!(value.get("unsealed_fips_policy"), Some(&Json::Str("preserve_known_apple_variants".into())));
        assert_eq!(value.get("os_boot_verified"), Some(&Json::Bool(false)));
    }
    assert_eq!(report.get("total_fips_seals"), Some(&Json::Int(0)));
    let image = list(report.get("images").unwrap()).iter().find(|image| text(image.get("path").unwrap()) == path).unwrap();
    assert_eq!(image.get("fips_treatment"), Some(&Json::Str("preserved_unsealed".into())));
    assert_eq!(image.get("fips_integrity"), Some(&Json::Str("hmac_mismatch_preserved".into())));
    assert_eq!(image.get("fips_hmac_resealed"), Some(&Json::Bool(false)));
    let output = fs::read(destination.join(NAME)).unwrap();
    assert_ne!(output[0x1400..0x1470], files[""][0x1400..0x1470]);
    assert_eq!(output[0x1E00..0x1E20], files[""][0x1E00..0x1E20]);
    assert_ne!(output[0x1E00..0x1E20], hmac_sha256(&[0; 32], &output[0x2400..0x2470]));
    verify_code_pages(&output, CodeSigRange { offset: read64(&output, 0x28), size: read64(&output, 0x30) }).unwrap();
}

#[test]
fn existing_output_and_external_report_are_preserved() {
    let work = Work::new(&split_files());
    let destination = work.0.join("existing");
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("owner"), b"existing cache owner").unwrap();
    let rejected = work.command(&destination).output().unwrap();
    assert!(error(&rejected).contains("refusing to replace"));
    assert_eq!(fs::read(destination.join("owner")).unwrap(), b"existing cache owner");
    assert_eq!(fs::read_dir(&destination).unwrap().count(), 1);

    let report = work.0.join("existing-report.json");
    fs::write(&report, b"preserve this report").unwrap();
    let fresh = work.0.join("fresh");
    let rejected = work.command(&fresh).arg("--report").arg(&report).output().unwrap();
    assert!(error(&rejected).contains("refusing to replace report"));
    assert_eq!(fs::read(&report).unwrap(), b"preserve this report");
    assert!(!fresh.exists());
}

#[test]
fn invalid_untouched_subcache_signature_cannot_publish_a_partial_directory() {
    let mut files = split_files();
    files.get_mut(".data").unwrap()[0x1000] ^= 1;
    let work = Work::new(&files);
    let destination = work.0.join("complete");
    let report = work.0.join("report.json");
    let rejected = work.command(&destination).arg("--report").arg(&report).output().unwrap();
    let message = error(&rejected);
    assert!(message.contains(".data") && message.contains("code-page hash mismatch"), "{message}");
    assert!(!destination.exists(), "incomplete cache appeared at final destination");
    assert!(!report.exists());
}

#[test]
fn complete_cache_rejects_image_filters_before_opening_the_input() {
    let work = Work::new(&Files::new());
    let destination = work.0.join("complete");
    let rejected = work.command(&destination).args(["--image", "/usr/lib/unknown.dylib"]).output().unwrap();
    assert!(error(&rejected).contains("no --image filters"));
    assert!(!destination.exists());
    assert_eq!(fs::read_dir(&work.0).unwrap().count(), 0, "argument rejection created files");
}

#[test]
fn cache_translate_threads_1_and_4_are_byte_for_byte_identical() {
    let work = Work::new(&split_files());
    let out1 = work.0.join("out-t1");
    let out4 = work.0.join("out-t4");
    let rep1 = work.0.join("report-t1.json");
    let rep4 = work.0.join("report-t4.json");

    let run1 = work
        .command(&out1)
        .args(["--threads", "1", "--report"])
        .arg(&rep1)
        .output()
        .unwrap();
    assert!(
        run1.status.success(),
        "--threads 1 failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );

    let run4 = work
        .command(&out4)
        .args(["--threads", "4", "--report"])
        .arg(&rep4)
        .output()
        .unwrap();
    assert!(
        run4.status.success(),
        "--threads 4 failed: {}",
        String::from_utf8_lossy(&run4.stderr)
    );

    // Every published file in the complete cache bundle must match byte-for-byte.
    let list_files = |dir: &Path| -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    };
    let files1 = list_files(&out1);
    let files4 = list_files(&out4);
    assert_eq!(files1, files4);
    assert!(files1.contains(NAME));
    assert!(files1.contains("sosetta-cache-manifest.json"));
    for name in &files1 {
        if name == "sosetta-translation-report.json" {
            continue;
        }
        assert_eq!(
            fs::read(out1.join(name)).unwrap(),
            fs::read(out4.join(name)).unwrap(),
            "output file {name} differed between --threads 1 and --threads 4"
        );
    }

    // Translation reports (excluding wall-clock elapsed_ms line) must be byte-for-byte identical.
    let strip_elapsed = |text: &str| -> String {
        text.lines()
            .filter(|line| !line.trim_start().starts_with(r#""elapsed_ms":"#))
            .collect::<Vec<_>>()
            .join("
")
    };
    let r1 = strip_elapsed(&fs::read_to_string(&rep1).unwrap());
    let r4 = strip_elapsed(&fs::read_to_string(&rep4).unwrap());
    assert_eq!(r1, r4, "translation report differed between --threads 1 and --threads 4");

    // Embedded report in bundle must also match byte-for-byte.
    let b1 = strip_elapsed(&fs::read_to_string(out1.join("sosetta-translation-report.json")).unwrap());
    let b4 = strip_elapsed(&fs::read_to_string(out4.join("sosetta-translation-report.json")).unwrap());
    assert_eq!(b1, b4, "embedded bundle report differed between --threads 1 and --threads 4");

    // --threads 0 must be rejected cleanly.
    let out0 = work.0.join("out-t0");
    let bad = work.command(&out0).args(["--threads", "0"]).output().unwrap();
    assert!(error(&bad).contains("--threads"));
    assert!(!out0.exists());
}
