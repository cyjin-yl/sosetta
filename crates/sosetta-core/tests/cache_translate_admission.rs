// SPDX-License-Identifier: BSD-2-Clause-Patent
//! The cache writer must use the reader/auditor's byte bounds and code proof.
//!
//! All inputs come from the authored public-source corpus. The signatures here
//! are constructed independently of the production signer, so malformed input
//! tests reach admission instead of failing on an unrelated page-hash mismatch.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use sosetta_core::cache::{translate_cache_subcaches, translate_cache_with, translate_cache_with_pacga, translate_cache_with_policies,
    CacheTranslateReport, FipsTreatment, UnprovenPac, UnsealedFips};
use sosetta_core::cache_audit::audit_cache;
use sosetta_core::dyld_cache::{Cache, CacheError};
use sosetta_core::json::Json;
use sosetta_core::pacga::Policy;
use sosetta_core::pauth;
use sosetta_core::macho::{verify_code_pages, CodeSigRange};
use sosetta_core::sha256::{hmac_sha256, sha256};

const NAME: &str = "dyld_shared_cache_arm64e";
const BASE: u64 = 0x180000000;
type Files = BTreeMap<String, Vec<u8>>;

fn list(value: &Json) -> &[Json] {
    match value { Json::List(items) => items, _ => panic!("expected list") }
}

fn text(value: &Json) -> &str {
    match value { Json::Str(text) => text, _ => panic!("expected string") }
}

fn number(value: &Json) -> usize {
    match value { Json::Int(number) => (*number).try_into().unwrap(), _ => panic!("expected integer") }
}

fn fixture(name: &str) -> Files {
    let corpus = Json::parse(include_str!("corpus/cache-fixtures.json")).unwrap();
    let Json::Object(files) = corpus.get("sets").unwrap().get(name).unwrap() else {
        panic!("missing fixture {name}")
    };
    files.iter().map(|(suffix, spec)| {
        let mut bytes = vec![0; number(spec.get("size").unwrap())];
        for chunk in list(spec.get("chunks").unwrap()) {
            let [offset, encoded] = list(chunk) else { panic!("bad chunk") };
            let (offset, encoded) = (number(offset), text(encoded));
            for at in (0..encoded.len()).step_by(2) {
                bytes[offset + at / 2] = u8::from_str_radix(&encoded[at..at + 2], 16).unwrap();
            }
        }
        (suffix.clone(), bytes)
    }).collect()
}

fn u32le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64le(bytes: &[u8], at: usize) -> u64 {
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
    // Some audit fixtures keep synthetic slide-info in the placeholder
    // signature allocation. Append a real signature instead of destroying
    // that metadata while upgrading them to writer inputs.
    let offset = bytes.len().div_ceil(4096) * 4096;
    put64(bytes, 0x28, offset as u64);
    let slots = offset.div_ceil(4096);
    let directory_length = 64 + 32 * slots;
    let signature_length = 20 + directory_length;
    let allocation = (u64le(bytes, 0x30) as usize).max(signature_length.div_ceil(4096) * 4096);
    bytes.resize(bytes.len().max(offset + allocation), 0);
    put64(bytes, 0x30, allocation as u64);
    bytes[offset..offset + allocation].fill(0);
    for (at, value) in [(0, 0xFADE0CC0), (4, signature_length as u32), (8, 1), (12, 0), (16, 20)] {
        put_be(bytes, offset + at, value);
    }
    let directory = offset + 20;
    for (at, value) in [
        (0, 0xFADE0C02), (4, directory_length as u32), (8, 0x20100), (12, 2),
        (16, 64), (20, 48), (24, 0), (28, slots as u32), (32, offset as u32),
    ] {
        put_be(bytes, directory + at, value);
    }
    bytes[directory + 36..directory + 40].copy_from_slice(&[32, 2, 0, 12]);
    bytes[directory + 48..directory + 59].copy_from_slice(b"cache-test\0");
    for page in 0..slots {
        let digest = sha256(&bytes[page * 4096..((page + 1) * 4096).min(offset)]);
        let at = directory + 64 + page * 32;
        bytes[at..at + 32].copy_from_slice(&digest);
    }
    verify_code_pages(bytes, CodeSigRange { offset: offset as u64, size: allocation as u64 }).unwrap();
}

fn sign_all(files: &mut Files) {
    for bytes in files.values_mut() { sign(bytes); }
}

struct Disk(PathBuf);

impl Disk {
    fn new(files: &Files) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sosetta-cache-admission-{}-{nonce}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        let disk = Self(path);
        for (suffix, bytes) in files { fs::write(disk.0.join(format!("{NAME}{suffix}")), bytes).unwrap(); }
        disk
    }

    fn main(&self) -> PathBuf { self.0.join(NAME) }
}

impl Drop for Disk {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn audit(files: &Files) -> Result<Json, CacheError> {
    let cache = Cache::load(NAME, |suffix| files.get(suffix).cloned()
        .ok_or_else(|| CacheError(format!("missing {suffix}"))))?;
    audit_cache(&cache, None, true)
}

/// The writer on a fixture that keeps a PAC-shaped word outside every proof on
/// purpose (a function the proof must reject, or data): leave it and say so.
fn translate_leaving(main: &Path, output: Option<&Path>, images: &[String]) -> CacheTranslateReport {
    translate_cache_with(&Cache::open(main).unwrap(), output, images, true, true, UnprovenPac::Leave).unwrap()
}

fn reject_in_both(mut files: Files, label: &str) {
    sign_all(&mut files);
    assert!(audit(&files).is_err(), "auditor admitted {label}");
    let disk = Disk::new(&files);
    let result = std::panic::catch_unwind(|| translate_cache_subcaches(&disk.main(), None, &[], true, true));
    assert!(result.is_ok(), "writer panicked on {label}");
    assert!(result.unwrap().is_err(), "writer admitted {label}");
}

#[test]
fn image_paths_outside_the_old_header_window_are_bounded_and_readable() {
    let mut files = fixture("proof-1");
    let bytes = files.get_mut("").unwrap();
    let path_at = 4 * 1024 * 1024 + 64;
    bytes.resize(0x405000, 0);
    let path = b"/usr/lib/test0.dylib\0";
    bytes[path_at..path_at + path.len()].copy_from_slice(path);
    put32(bytes, 0x300 + 24, path_at as u32);
    put64(bytes, 0x28, 0x404000);
    sign_all(&mut files);
    assert!(audit(&files).is_ok());
    let disk = Disk::new(&files);
    let report = translate_leaving(&disk.main(), None, &[]);
    assert_eq!(report.selected_images, 1);
    assert_eq!(report.image_summaries[0].path, "/usr/lib/test0.dylib");

    for bad_path in [files[""].len() as u32, u32::MAX] {
        let mut broken = files.clone();
        put32(broken.get_mut("").unwrap(), 0x300 + 24, bad_path);
        reject_in_both(broken, "out-of-bounds image path");
    }
}

#[test]
fn mapping_and_image_identity_checks_are_shared_with_the_writer() {
    for (label, at, value, wide) in [
        ("overlapping file mappings", 0x220 + 16, 0x1000, true),
        ("overlapping virtual mappings", 0x220, BASE + 0x1000, true),
        ("protection exceeds maximum", 0x200 + 28, 7, false),
        ("duplicate image address", 0x800 + 32, BASE, true),
    ] {
        let mut files = fixture("rich");
        let bytes = files.get_mut("").unwrap();
        if wide { put64(bytes, at, value); } else { put32(bytes, at, value as u32); }
        reject_in_both(files, label);
    }
    let mut files = fixture("rich");
    let bytes = files.get_mut("").unwrap();
    let first_path = u32le(bytes, 0x800 + 24);
    put32(bytes, 0x800 + 32 + 24, first_path);
    reject_in_both(files, "duplicate image path");

    let mut files = fixture("split");
    files.get_mut(".01").unwrap()[0x58] ^= 1;
    reject_in_both(files, "subcache UUID mismatch");
}

#[test]
fn invalid_load_commands_and_function_start_extents_are_not_silently_truncated() {
    for (label, at, value) in [
        ("zero load command size", 0x1024, 0),
        ("load command exceeds declared command bytes", 0x1024, 0x1000),
        ("function starts cross the LINKEDIT mapping", 0x11f0 + 12, 0x2000),
    ] {
        let mut files = fixture("rich");
        put32(files.get_mut("").unwrap(), at, value);
        reject_in_both(files, label);
    }
    let mut files = fixture("rich");
    let bytes = files.get_mut("").unwrap();
    put32(bytes, 0x11f0 + 12, 1);
    bytes[0x8000] = 0x80;
    reject_in_both(files, "unterminated function-start ULEB128");
}

#[test]
fn a_missing_requested_image_cannot_turn_into_a_partial_success() {
    let mut files = fixture("rich");
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let selected = vec!["/usr/lib/liblower.dylib".into(), "/usr/lib/absent.dylib".into()];
    let error = translate_cache_subcaches(&disk.main(), None, &selected, true, true).unwrap_err();
    assert!(error.to_string().contains("/usr/lib/absent.dylib"), "{error}");
}

fn counts(report: &Json) -> BTreeMap<String, usize> {
    list(report.get("images").unwrap()).iter().map(|image| {
        (text(image.get("path").unwrap()).to_owned(), number(image.get("proven_instructions").unwrap()))
    }).collect()
}

#[test]
fn writer_proof_matches_audited_roots_selectors_unwind_and_split_cache_reads() {
    for name in ["rich", "split", "objc-pool", "section-ends", "guard-table-unrooted"] {
        let mut files = fixture(name);
        sign_all(&mut files);
        let expected = counts(&audit(&files).unwrap());
        let disk = Disk::new(&files);
        let output = disk.0.join("translated");
        let report = translate_leaving(&disk.main(), Some(&output), &[]);
        let actual: BTreeMap<_, _> = report.image_summaries.iter()
            .map(|image| (image.path.clone(), image.proven_instructions)).collect();
        assert_eq!(actual, expected, "{name}: writer proof differs from audit");
        assert!(!report.os_boot_verified);
        for summary in &report.modified_subcaches {
            let result = fs::read(output.join(&summary.filename)).unwrap();
            let signature = CodeSigRange { offset: u64le(&result, 0x28), size: u64le(&result, 0x30) };
            assert_eq!(verify_code_pages(&result, signature).unwrap().cdhash, summary.new_cdhash);
        }
        if name == "section-ends" {
            assert_eq!(report.total_pauth_edits, 0, "unproven PAuth-shaped data was changed");
            assert_eq!(report.total_sosetta_inline + report.total_sosetta_islands, 0);
            assert_eq!(fs::read(output.join(NAME)).unwrap(), files[""]);
        }
    }
}

#[test]
fn embedded_header_location_does_not_choose_the_code_output_file() {
    let mut files = fixture("rich");
    let main = files.get_mut("").unwrap();
    let mut child = vec![0; 0x3000];
    child[..16].copy_from_slice(&main[..16]);
    child[0x58..0x68].fill(0xA5);
    put32(&mut child, 0x10, 0x200);
    put32(&mut child, 0x14, 1);
    put64(&mut child, 0x28, 0x2000);
    put64(&mut child, 0x30, 0x1000);
    let header_va = 0x190000000;
    put64(&mut child, 0x200, header_va);
    put64(&mut child, 0x208, 0x1000);
    put64(&mut child, 0x210, 0x1000);
    put32(&mut child, 0x218, 5);
    put32(&mut child, 0x21c, 5);
    let header_len = 32 + u32le(main, 0x1000 + 20) as usize;
    child[0x1000..0x1000 + header_len].copy_from_slice(&main[0x1000..0x1000 + header_len]);
    assert!(main[0x300..0x338].iter().all(|&byte| byte == 0));
    put32(main, 0x188, 0x300);
    put32(main, 0x18c, 1);
    main[0x300..0x310].copy_from_slice(&child[0x58..0x68]);
    main[0x318..0x321].copy_from_slice(b".headers\0");
    put64(main, 0x800, header_va);
    files.insert(".headers".into(), child);
    sign_all(&mut files);
    let expected = counts(&audit(&files).unwrap())["/usr/lib/liblower.dylib"];
    assert_eq!(expected, 52);
    let disk = Disk::new(&files);
    let report = translate_cache_subcaches(&disk.main(), None, &["/usr/lib/liblower.dylib".into()], true, true).unwrap();
    assert_eq!(report.image_summaries[0].proven_instructions, expected);
    assert_eq!(report.image_summaries[0].subcache_index, 0);
    assert_eq!(report.modified_subcaches.len(), 1);
    assert_eq!(report.modified_subcaches[0].filename, NAME);
    assert!(report.total_pauth_edits > 0);
}

#[test]
fn an_escaped_reservation_and_an_open_consumer_block_the_selected_domain() {
    let mut files = fixture("exhausted");
    sign_all(&mut files);
    let disk = Disk::new(&files);

    // liblower has no reservation escape and enough tail space for islands.
    // It must not be changed when another selected image can consume the
    // reservation that libescape lets leave its own code.
    let alone = translate_cache_subcaches(
        &disk.main(), None, &["/usr/lib/liblower.dylib".into()], true, true,
    ).unwrap();
    assert!(alone.total_sosetta_islands > 0);
    assert!(alone.exclusive_domain.islands_admitted);
    assert!(!alone.exclusive_domain.unaudited_images_qualified);

    let together = translate_cache_subcaches(&disk.main(), None, &[], true, true).unwrap();
    assert_eq!(together.exclusive_domain.images_with_escapes, 1);
    assert_eq!(together.exclusive_domain.images_with_open_store_exclusives, 1);
    assert!(!together.exclusive_domain.islands_admitted);
    assert_eq!(together.total_sosetta_islands, 0);
    assert_eq!(together.total_pool_used_bytes, 0);
    assert!(together.total_sosetta_inline > 0, "safe equal-width edits were lost");
    let lower = together.image_summaries.iter().find(|image| image.path == "/usr/lib/liblower.dylib").unwrap();
    assert!(lower.retained_by_reason["unresolved_exclusive_state_escape"] > 0);
}

fn fips_fixture() -> Files {
    let mut files = fixture("rich");
    let main = files.get_mut("").unwrap();
    let text_command = 0x1020;
    let old_size = u32le(main, text_command + 4) as usize;
    let commands_size = u32le(main, 0x1000 + 20) as usize;
    let section = text_command + old_size;
    main.copy_within(section..text_command + commands_size, section + 80);
    main[section..section + 80].fill(0);
    put32(main, text_command + 4, (old_size + 80) as u32);
    put32(main, text_command + 64, 5);
    put32(main, 0x1000 + 20, (commands_size + 80) as u32);
    main[section..section + 12].copy_from_slice(b"__fips_hmacs");
    main[section + 16..section + 22].copy_from_slice(b"__TEXT");
    put64(main, section + 32, BASE + 0xE00);
    put64(main, section + 40, 32);
    put32(main, section + 48, 0x1E00);
    // The FIPS consumer reads __text from mach_header + section.offset.
    // Its virtual bytes map to cache fileoff 0x1400, but this embedded
    // Mach-O header itself is already at fileoff 0x1000.
    put32(main, 0x1068 + 48, 0x400);
    let seal = hmac_sha256(&[0; 32], &main[0x1400..0x1470]);
    main[0x1E00..0x1E20].copy_from_slice(&seal);
    files
}

#[test]
fn a_valid_fips_seal_tracks_the_rewritten_text_before_pages_are_signed() {
    let mut files = fips_fixture();
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let report = translate_cache_subcaches(
        &disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()], true, true,
    ).unwrap();
    assert_eq!(report.total_fips_seals, 1);
    assert!(report.image_summaries[0].fips_hmac_resealed);
    let result = fs::read(output.join(NAME)).unwrap();
    assert_ne!(result[0x1400..0x1470], files[""][0x1400..0x1470]);
    assert_ne!(result[0x1E00..0x1E20], files[""][0x1E00..0x1E20]);
    assert_eq!(result[0x1E00..0x1E20], hmac_sha256(&[0; 32], &result[0x1400..0x1470]));
    let signature = CodeSigRange { offset: u64le(&result, 0x28), size: u64le(&result, 0x30) };
    verify_code_pages(&result, signature).unwrap();
}

#[test]
fn a_page_signed_but_invalid_fips_seal_is_rejected_before_output() {
    let mut files = fips_fixture();
    files.get_mut("").unwrap()[0x1E00] ^= 1;
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let error = translate_cache_subcaches(
        &disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()], true, true,
    ).unwrap_err();
    assert!(error.to_string().contains("original __fips_hmacs does not match __text"), "{error}");
    assert!(!output.exists());
}

#[test]
fn a_matching_fips_hmac_cannot_hide_the_wrong_consumer_text_offset() {
    let mut files = fips_fixture();
    let main = files.get_mut("").unwrap();
    put32(main, 0x1068 + 48, 0x1400);
    assert_eq!(&main[0x1E00..0x1E20], &hmac_sha256(&[0; 32], &main[0x1400..0x1470]));
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let error = translate_cache_subcaches(
        &disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()], true, true,
    ).unwrap_err();
    assert!(error.to_string().contains("FIPS") && error.to_string().contains("offset"), "{error}");
    assert!(!output.exists());
}

/// Give the authored sealed image both a cache path and an LC_ID_DYLIB. The
/// optional stale form models the real variants' cache-file-relative offsets
/// and a seal that no longer matches either __text or the consumer's bytes.
fn named_fips_fixture(path: &str, stale: bool) -> Files {
    let mut files = fips_fixture();
    let main = files.get_mut("").unwrap();
    let old_commands_size = u32le(main, 0x1014) as usize;
    let mut command = 0x1020;
    while u32le(main, command) != 0xD { command += u32le(main, command + 4) as usize; }
    let old_size = u32le(main, command + 4) as usize;
    assert_eq!(command + old_size, 0x1020 + old_commands_size);
    let size = (24 + path.len() + 1).div_ceil(8) * 8;
    assert!(command + size < 0x1400);
    main[command..command + size].fill(0);
    put32(main, command, 0xD);
    put32(main, command + 4, size as u32);
    put32(main, command + 8, 24);
    main[command + 24..command + 24 + path.len()].copy_from_slice(path.as_bytes());
    put32(main, 0x1014, (old_commands_size + size - old_size) as u32);
    let name_offset = main.len();
    main.extend_from_slice(path.as_bytes());
    main.push(0);
    put32(main, 0x800 + 24, name_offset as u32);
    if stale {
        put32(main, 0x1068 + 48, 0x1400);
        main[0x1E00..0x1E20].fill(0x5A);
    }
    files
}

const NOASM: &str = "/usr/lib/system/libcorecrypto_noasm.dylib";
const TRACE: &str = "/usr/lib/system/libcorecrypto_trace.dylib";

#[test]
fn known_unsealed_fips_variants_require_explicit_preservation_and_keep_their_failure() {
    for path in [NOASM, TRACE] {
        let mut files = named_fips_fixture(path, true);
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let snapshot = Cache::open(&disk.main()).unwrap();
        let rejected = disk.0.join("strict");
        let error = translate_cache_with(&snapshot, Some(&rejected), &[path.into()],
            true, true, UnprovenPac::Refuse).unwrap_err();
        assert!(error.to_string().contains("FIPS __text offset"), "{error}");
        assert!(!rejected.exists());

        let output = disk.0.join("preserved");
        let report = translate_cache_with_policies(&snapshot, Some(&output), &[path.into()],
            true, true, UnprovenPac::Refuse, UnsealedFips::PreserveKnownVariants).unwrap();
        assert_eq!(report.preserved_unsealed_fips, 1);
        assert_eq!(report.total_fips_seals, 0);
        assert_eq!(report.image_summaries[0].fips_treatment, FipsTreatment::PreservedUnsealed);
        assert_eq!(report.image_summaries[0].fips_treatment.integrity_status(), "hmac_mismatch_preserved");
        assert!(!report.image_summaries[0].fips_hmac_resealed);
        let result = fs::read(output.join(NAME)).unwrap();
        let header_end = 0x1020 + u32le(&files[""], 0x1014) as usize;
        assert_eq!(result[0x1000..header_end], files[""][0x1000..header_end], "load commands were repaired");
        assert_ne!(result[0x1400..0x1470], files[""][0x1400..0x1470], "text was silently excluded");
        assert_eq!(result[0x1E00..0x1E20], files[""][0x1E00..0x1E20], "invalid seal was replaced");
        // Header is at fileoff 0x1000; its stale section.offset is 0x1400.
        for bytes in [&files[""], &result] {
            assert_ne!(bytes[0x1E00..0x1E20], hmac_sha256(&[0; 32], &bytes[0x2400..0x2470]));
        }
        verify_code_pages(&result, CodeSigRange { offset: u64le(&result, 0x28), size: u64le(&result, 0x30) }).unwrap();
    }
}

#[test]
fn opting_in_does_not_change_the_valid_main_corecrypto_reseal_contract() {
    let path = "/usr/lib/system/libcorecrypto.dylib";
    let mut files = named_fips_fixture(path, false);
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("resealed");
    let report = translate_cache_with_policies(&Cache::open(&disk.main()).unwrap(), Some(&output),
        &[path.into()], true, true, UnprovenPac::Refuse, UnsealedFips::PreserveKnownVariants).unwrap();
    assert_eq!(report.total_fips_seals, 1);
    assert_eq!(report.preserved_unsealed_fips, 0);
    assert_eq!(report.image_summaries[0].fips_treatment, FipsTreatment::Resealed);
    let result = fs::read(output.join(NAME)).unwrap();
    assert_ne!(result[0x1E00..0x1E20], files[""][0x1E00..0x1E20]);
    assert_eq!(result[0x1E00..0x1E20], hmac_sha256(&[0; 32], &result[0x1400..0x1470]));
}

#[test]
fn preservation_rejects_other_names_and_mismatched_install_identity() {
    for path in ["/usr/lib/system/libcorecrypto.dylib", "/usr/lib/system/libcorecrypto_noasm2.dylib", NOASM] {
        let mut files = named_fips_fixture(path, true);
        if path == NOASM {
            let main = files.get_mut("").unwrap();
            let end = 0x1020 + u32le(main, 0x1014) as usize;
            let name = main[0x1020..end].windows(path.len()).position(|window| window == path.as_bytes()).unwrap() + 0x1020;
            main[name] = b'!'; // The cache path alone cannot confer an identity.
        }
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let output = disk.0.join("rejected");
        let error = translate_cache_with_policies(&Cache::open(&disk.main()).unwrap(), Some(&output),
            &[path.into()], true, true, UnprovenPac::Refuse, UnsealedFips::PreserveKnownVariants).unwrap_err();
        assert!(error.to_string().contains("FIPS"), "{error}");
        assert!(!output.exists());
    }
}

#[test]
fn preservation_does_not_admit_malformed_sections_or_unrecognized_integrity_contracts() {
    for case in ["short-seal", "code-seal", "overlap", "bad-field-offset", "header-relative",
        "valid-text-hmac", "valid-consumer-hmac", "other-image-owner"]
    {
        let mut files = named_fips_fixture(NOASM, true);
        let main = files.get_mut("").unwrap();
        let seal_section = 0x1020 + 72 + 4 * 80;
        match case {
            "short-seal" => put64(main, seal_section + 40, 31),
            "code-seal" => put32(main, seal_section + 64, 0x80000400),
            "overlap" => put64(main, seal_section + 32, BASE + 0x400),
            "bad-field-offset" => put32(main, seal_section + 48, 0xE00),
            "header-relative" => put32(main, 0x1068 + 48, 0x400),
            "valid-text-hmac" | "valid-consumer-hmac" => {
                let at = if case == "valid-text-hmac" { 0x1400 } else { 0x2400 };
                let seal = hmac_sha256(&[0; 32], &main[at..at + 0x70]);
                main[0x1E00..0x1E20].copy_from_slice(&seal);
            }
            "other-image-owner" => {
                // The second image still contains its sections but its segment
                // now claims the preceding seal as data. It is not selected.
                put64(main, 0x2020 + 24, BASE + 0xE00);
                put64(main, 0x2020 + 32, 0x1200);
            }
            _ => unreachable!(),
        }
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let output = disk.0.join("rejected");
        let result = translate_cache_with_policies(&Cache::open(&disk.main()).unwrap(), Some(&output),
            &[NOASM.into()], true, true, UnprovenPac::Refuse, UnsealedFips::PreserveKnownVariants);
        assert!(result.is_err(), "admitted {case}");
        assert!(!output.exists(), "{case} was refused after creating output");
    }
}

#[test]
fn preservation_checks_the_consumers_post_rewrite_result_before_writing() {
    // The stale consumer points into another selected image. Give its seal the
    // HMAC of that image's *translated* bytes, so input mismatch alone would
    // incorrectly turn into a successful integrity comparison after conversion.
    let mut reference = fixture("rich");
    sign_all(&mut reference);
    let baseline = Disk::new(&reference);
    let converted = baseline.0.join("converted");
    translate_leaving(&baseline.main(), Some(&converted), &[]);
    let bytes = fs::read(converted.join(NAME)).unwrap();
    let forged_future_seal = hmac_sha256(&[0; 32], &bytes[0x2400..0x2470]);
    assert_ne!(forged_future_seal, hmac_sha256(&[0; 32], &reference[""][0x2400..0x2470]));
    let mut files = named_fips_fixture(NOASM, true);
    files.get_mut("").unwrap()[0x1E00..0x1E20].copy_from_slice(&forged_future_seal);
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("rejected");
    let error = translate_cache_with_policies(&Cache::open(&disk.main()).unwrap(), Some(&output),
        &[], true, true, UnprovenPac::Leave, UnsealedFips::PreserveKnownVariants).unwrap_err();
    assert!(error.to_string().contains("integrity-failure result changed"), "{error}");
    assert!(!output.join(NAME).exists(), "failure-changing bytes were written");
}

fn data_in_code_fixture(entries: &[(u32, u16, u16)]) -> Files {
    let mut files = fixture("rich");
    let main = files.get_mut("").unwrap();
    let command = 0x1020 + u32le(main, 0x1014) as usize;
    assert_eq!(command, 0x1230);
    assert!(main[command..command + 16].iter().all(|&byte| byte == 0));
    put32(main, 0x1010, 5);
    put32(main, 0x1014, (command + 16 - 0x1020) as u32);
    put32(main, command, 0x29); // LC_DATA_IN_CODE
    put32(main, command + 4, 16);
    // This image's __LINKEDIT fileoff is zero; its VM base maps to cache
    // fileoff 0x8000. The table therefore lives at 0x8f00, not 0x0f00.
    put32(main, command + 8, 0xF00);
    put32(main, command + 12, (entries.len() * 8) as u32);
    for (index, &(offset, length, kind)) in entries.iter().enumerate() {
        let at = 0x8F00 + index * 8;
        put32(main, at, offset);
        main[at + 4..at + 6].copy_from_slice(&length.to_le_bytes());
        main[at + 6..at + 8].copy_from_slice(&kind.to_le_bytes());
    }
    files
}

#[test]
fn declared_data_inside_translated_code_preserves_its_exact_original_bytes() {
    // 0xd9408041 resembles an LDAPUR instruction and was previously replaced
    // by an island branch despite its explicit DATA_IN_CODE declaration.
    // The entry offset is relative to the embedded Mach-O header at fileoff
    // 0x1000, so 0x404 designates this cache file's byte 0x1404.
    let mut files = data_in_code_fixture(&[(0x404, 4, 1)]);
    assert_eq!(u32le(&files[""], 0x1404), 0xD9408041);
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let report = translate_leaving(&disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()]);
    let translated = fs::read(output.join(NAME)).unwrap();
    assert_eq!(&translated[0x1404..0x1408], &files[""][0x1404..0x1408], "declared data became an island branch");
    assert_eq!(u32le(&translated, 0x1400), 0xD503237F,
               "tentative function falling into declared data was incorrectly admitted");
    assert_eq!(u32le(&translated, 0x1424) & 0xFC000000, 0x14000000, "independent proven FJCVTZS did not become an island branch");
    assert!(report.total_pauth_edits > 0 && report.total_sosetta_islands > 0);
    let signature = CodeSigRange { offset: u64le(&translated, 0x28), size: u64le(&translated, 0x30) };
    verify_code_pages(&translated, signature).unwrap();
}

#[test]
fn all_declared_data_kinds_and_partial_words_are_excluded_from_translation() {
    for (relative, length, kind) in [
        (0x404, 4, 1), (0x404, 4, 2), (0x404, 4, 3), (0x404, 4, 4), (0x404, 4, 5),
        (0x405, 1, 1),
    ] {
        let mut files = data_in_code_fixture(&[(relative, length, kind)]);
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let output = disk.0.join("translated");
        translate_leaving(&disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()]);
        let translated = fs::read(output.join(NAME)).unwrap();
        assert_eq!(u32le(&translated, 0x1404), 0xD9408041,
                   "kind {kind}, delta {relative:#x}, length {length} became code");
        assert_eq!(u32le(&translated, 0x1400), 0xD503237F);
        assert_eq!(u32le(&translated, 0x1424) & 0xFC000000, 0x14000000);
    }
    // A branch around the declared word keeps the rest of that same function
    // provable: the adjacent LDAPUR #0 at +0x408 still receives its inline
    // lowering, while the data word between the branch and target is intact.
    let mut files = data_in_code_fixture(&[(0x404, 4, 1)]);
    put32(files.get_mut("").unwrap(), 0x1400, 0x14000002); // B +8
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    translate_leaving(&disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()]);
    let translated = fs::read(output.join(NAME)).unwrap();
    assert_eq!(u32le(&translated, 0x1404), 0xD9408041);
    assert_eq!(u32le(&translated, 0x1408), 0xF8BFC041);

    // LINKEDIT payload offsets and DICE entry offsets have different anchors:
    // 0x2f00 - fileoff 0x2000 still reads the table at cache fileoff 0x8f00,
    // while entry 0x404 remains relative to this Mach-O's own header.
    let mut files = data_in_code_fixture(&[(0x404, 4, 1)]);
    let main = files.get_mut("").unwrap();
    put64(main, 0x11A8 + 40, 0x2000);
    put32(main, 0x11F0 + 8, 0x2000); // LC_FUNCTION_STARTS payload
    put32(main, 0x1230 + 8, 0x2F00); // LC_DATA_IN_CODE payload
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let report = translate_leaving(&disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()]);
    let translated = fs::read(output.join(NAME)).unwrap();
    assert_eq!(u32le(&translated, 0x1404), 0xD9408041);
    assert_eq!(u32le(&translated, 0x1424) & 0xFC000000, 0x14000000);
    assert!(report.total_sosetta_islands > 0);

    // An empty load command is common linker output and declares no data.
    let mut files = data_in_code_fixture(&[]);
    put32(files.get_mut("").unwrap(), 0x1230 + 8, 0);
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let report = translate_leaving(&disk.main(), None, &["/usr/lib/liblower.dylib".into()]);
    assert_eq!(report.image_summaries[0].proven_instructions, 52);
}

#[test]
fn malformed_data_in_code_commands_tables_and_entries_are_rejected() {
    for (label, at, value) in [
        ("partial data-in-code table entry", 0x1230 + 12, 7),
        ("data-in-code table crosses LINKEDIT mapping", 0x1230 + 8, 0xFFC),
        ("unknown data-in-code entry kind", 0x8F00 + 4, (6 << 16) | 4),
        ("zero-length data-in-code entry", 0x8F00 + 4, 1 << 16),
        ("data-in-code offset exceeds the owning image", 0x8F00, u32::MAX),
        ("cache file offset used instead of header delta", 0x8F00, 0x1404),
        ("data-in-code entry covers Mach-O header", 0x8F00, 0),
        ("data-in-code entry crosses instruction section end", 0x8F00, 0x46F),
        ("partial 16-bit jump-table element", 0x8F00 + 4, (3 << 16) | 1),
        ("partial 32-bit jump-table element", 0x8F00 + 4, (4 << 16) | 2),
        ("partial absolute jump-table element", 0x8F00 + 4, (5 << 16) | 3),
    ] {
        let mut files = data_in_code_fixture(&[(0x404, 4, 1)]);
        put32(files.get_mut("").unwrap(), at, value);
        reject_in_both(files, label);
    }
    for (label, field) in [("data-in-code table leaves LINKEDIT VM extent", 32),
                           ("data-in-code table leaves LINKEDIT file extent", 48)] {
        let mut files = data_in_code_fixture(&[(0x404, 4, 1)]);
        put64(files.get_mut("").unwrap(), 0x11A8 + field, 0x800);
        reject_in_both(files, label);
    }
    let mut duplicate = data_in_code_fixture(&[(0x404, 4, 1)]);
    let main = duplicate.get_mut("").unwrap();
    main.copy_within(0x1230..0x1240, 0x1240);
    put32(main, 0x1010, 6);
    put32(main, 0x1014, 0x230);
    reject_in_both(duplicate, "duplicate LC_DATA_IN_CODE command");
    reject_in_both(data_in_code_fixture(&[(0x404, 4, 1), (0x404, 4, 1)]), "duplicate data-in-code entry");
    reject_in_both(data_in_code_fixture(&[(0x404, 4, 1), (0x406, 2, 1)]), "overlapping data-in-code entries");
}

#[test]
fn a_declared_function_root_cannot_override_declared_data() {
    reject_in_both(data_in_code_fixture(&[(0x400, 4, 1)]), "function root overlaps DATA_IN_CODE");
}

#[test]
fn a_data_hole_does_not_turn_call_fallthrough_into_a_section_end() {
    let mut files = data_in_code_fixture(&[(0x408, 4, 1)]);
    let main = files.get_mut("").unwrap();
    // Without unwind coverage the first declared function is a tentative
    // root. Its PACIBSP; BL next_function; DATA path cannot be accepted by
    // treating the exclusion at +0x408 as the physical section's end.
    main[0x1158..0x1168].fill(0);
    main[0x1158..0x1163].copy_from_slice(b"__no_unwind");
    put32(main, 0x1404, 0x94000008); // BL from +0x404 to the function at +0x424
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let report = translate_leaving(&disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()]);
    let translated = fs::read(output.join(NAME)).unwrap();
    assert_eq!(u32le(&translated, 0x1400), 0xD503237F,
               "a fake section end admitted the tentative PACIBSP function");
    assert_eq!(&translated[0x1408..0x140C], &files[""][0x1408..0x140C]);
    assert!(report.total_sosetta_islands > 0, "other proven functions were not translated");
    // The rejected function's RETAB is neither proven nor declared data: the
    // writer says so, and by default writes nothing at all.
    assert_eq!((report.unproven_pac.count, report.unproven_pac.left_unchanged), (1, true));
    assert_eq!(report.unproven_pac.records, [("/usr/lib/liblower.dylib".to_owned(), 0x180000420, 0xD65F0FFF, "RETAB")]);
    assert_eq!(u32le(&translated, 0x1420), 0xD65F0FFF);
    let refused = disk.0.join("refused");
    let error = translate_cache_subcaches(&disk.main(), Some(&refused), &["/usr/lib/liblower.dylib".into()], true, true)
        .unwrap_err();
    assert!(error.0.contains("1 word(s) shaped like non-hint PAC instructions are not proven code")
            && error.0.contains("0x180000420 0xd65f0fff RETAB"), "{}", error.0);
    assert!(!refused.exists(), "a refused cache left output behind");
}

#[test]
fn the_writer_proves_against_the_whole_cache_and_refuses_an_edge_nobody_proved() {
    // test1 calls a function of test0. Alone, the reference proof rejects
    // test1's root for leaving the image; against the cache's code it is
    // proven, and test0's own proof holds the address it relied on.
    let mut files = fixture("objc-cross-owner");
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let report = translate_cache_subcaches(&disk.main(), None, &[], true, true).unwrap();
    assert_eq!(report.code_closure.get("edges_by_target").unwrap().compact(), r#"{"proven_code": 1}"#);
    assert_eq!(report.code_closure.get("closed"), Some(&Json::Bool(true)));
    let proven: BTreeMap<_, _> = report.image_summaries.iter()
        .map(|image| (image.path.as_str(), image.proven_instructions)).collect();
    assert_eq!(proven, BTreeMap::from([("/usr/lib/test0.dylib", 9), ("/usr/lib/test1.dylib", 2)]));
    // Without test0 the edge cannot be checked: counted, and not called closed.
    let alone = translate_cache_subcaches(&disk.main(), None, &["/usr/lib/test1.dylib".into()], true, true).unwrap();
    assert_eq!(alone.code_closure.get("edges_by_target").unwrap().compact(), r#"{"unaudited_image": 1}"#);
    assert_eq!(alone.code_closure.get("closed"), Some(&Json::Bool(false)));

    // test0's only root branches to an address in test1 that test1 never proves.
    let mut files = fixture("driver-chain");
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let error = translate_cache_subcaches(&disk.main(), Some(&output), &[], true, true).unwrap_err();
    assert!(error.0.contains("cache code closure is open") && error.0.contains(r#"{"not_proven_by_its_image": 1}"#), "{}", error.0);
    assert!(!output.exists());
}

#[test]
fn authenticated_stubs_of_a_stub_island_are_rewritten_and_an_unknown_entry_is_refused() {
    // The island of this cache is the mapping at file offset 0x3000. No image
    // owns it and no proof walks it; the writer knows its entries by form.
    // adrp x17, .; add x17, x17, #0; ldr x16, [x17]; braa x16, x17
    const STUB: [u32; 4] = [0x9000_0011, 0x9100_0231, 0xF940_0230, 0xD71F_0A11];
    let mut files = fixture("proof-island");
    let main = files.get_mut("").unwrap();
    for entry in [0x3000, 0x3020] {
        for (index, word) in STUB.into_iter().enumerate() {
            put32(main, entry + 4 * index, word);
        }
    }
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    // Selecting one image does not leave the island out: every image calls through it.
    let report = translate_leaving(&disk.main(), Some(&output), &["/usr/lib/test0.dylib".into()]);
    let translated = fs::read(output.join(NAME)).unwrap();
    let signature = CodeSigRange { offset: u64le(&translated, 0x28), size: u64le(&translated, 0x30) };
    let changed: Vec<_> = (0..signature.offset as usize).step_by(4)
        .filter(|&at| u32le(&translated, at) != u32le(&files[""], at)).collect();
    assert_eq!(changed, [0x300C, 0x302C], "only the two authenticated branches may change");
    assert_eq!((u32le(&translated, 0x300C), u32le(&translated, 0x302C)), (0xD61F_0200, 0xD61F_0200)); // br x16
    assert_eq!((report.total_stub_island_edits, report.total_pauth_edits), (2, 0));
    assert_eq!(report.modified_subcaches[0].stub_island_edits, 2);
    verify_code_pages(&translated, signature).unwrap();

    // The output's native BR form remains an owned island entry. Reopening
    // the written cache must not turn a valid indirect call into an unknown
    // entry, nor rewrite any further bytes on a second pass.
    let mut lowered = files.clone();
    lowered.insert("".into(), translated.clone());
    let again = Disk::new(&lowered);
    let second_output = again.0.join("translated-again");
    let second = translate_leaving(&again.main(), Some(&second_output), &["/usr/lib/test0.dylib".into()]);
    assert_eq!(second.total_stub_island_edits, 0);
    assert_eq!(fs::read(second_output.join(NAME)).unwrap(), translated);
    let closure = second.code_closure.get("stub_islands").unwrap();
    assert_eq!(closure.get("entries_by_form").unwrap().get("adrp_add_ldr_br"), Some(&Json::Int(2)));

    // The fixture as it comes has a lone RETAB where an entry should be.
    let mut files = fixture("proof-island");
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let refused = disk.0.join("refused");
    let error = translate_cache_with(&Cache::open(&disk.main()).unwrap(), Some(&refused), &[], true, true, UnprovenPac::Leave)
        .map(|_| ()).unwrap_err();
    assert!(error.0.contains("stub island entry 0x180002000 has no known form"), "{}", error.0);
    assert!(!refused.exists(), "a refused cache left output behind");
}

fn authored_stub_island() -> Files {
    let mut files = fixture("proof-island");
    let main = files.get_mut("").unwrap();
    for (index, word) in [0x9000_0011, 0x9100_0231, 0xF940_0230, 0xD71F_0A11].into_iter().enumerate() {
        put32(main, 0x3000 + 4 * index, word);
    }
    files
}

#[test]
fn stub_flags_do_not_authorize_rewriting_non_executable_or_writable_data() {
    for protection in [1, 3, 7] {
        let mut files = authored_stub_island();
        let main = files.get_mut("").unwrap();
        // Both mapping tables agree, so this reaches stub admission instead
        // of failing on contradictory mapping metadata.
        for offset in [0x220 + 24, 0x220 + 28, 0x240 + 48, 0x240 + 52] {
            put32(main, offset, protection);
        }
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let output = disk.0.join("rejected");
        let result = translate_cache_with(&Cache::open(&disk.main()).unwrap(), Some(&output),
            &["/usr/lib/test0.dylib".into()], true, true, UnprovenPac::Leave);
        assert!(result.is_err(), "mapping protection {protection} allowed stub-shaped data to be rewritten");
        assert!(!output.exists(), "stub admission failed after writing output");
    }
}

#[test]
fn stub_flags_cannot_override_image_data_ownership() {
    let mut files = authored_stub_island();
    let main = files.get_mut("").unwrap();
    // The second, unselected image owns the stub-shaped bytes as the tail
    // of its segment, without declaring them as instructions. This is valid
    // image geometry; a flag on the mapping cannot overrule that ownership.
    put64(main, 0x2000 + 32 + 32, 0x2000); // __TEXT vmsize
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("rejected");
    let result = translate_cache_with(&Cache::open(&disk.main()).unwrap(), Some(&output),
        &["/usr/lib/test0.dylib".into()], true, true, UnprovenPac::Leave);
    assert!(result.is_err(), "an unselected image's segment data was rewritten as a shared stub");
    assert!(!output.exists(), "overlap rejection left output behind");
}

#[test]
fn an_unselected_images_ordinary_zero_tail_is_preserved_without_dice() {
    for named_section in [false, true] {
        let mut files = fixture("rich");
        let main = files.get_mut("").unwrap();
        let header = 0x5000;
        let text_command = header + 32;
        put64(main, text_command + 32, 0x3000);
        put64(main, text_command + 48, 0x3000);
        if named_section {
            let old_size = u32le(main, text_command + 4) as usize;
            let commands_size = u32le(main, header + 20) as usize;
            let section = text_command + old_size;
            main.copy_within(section..text_command + commands_size, section + 80);
            main[section..section + 80].fill(0);
            put32(main, text_command + 4, (old_size + 80) as u32);
            put32(main, text_command + 64, 4);
            put32(main, header + 20, (commands_size + 80) as u32);
            main[section..section + 11].copy_from_slice(b"__zero_data");
            main[section + 16..section + 22].copy_from_slice(b"__TEXT");
            put64(main, section + 32, BASE + 0x5000);
            put64(main, section + 40, 0x2000);
            put32(main, section + 48, 0x6000);
        }
        assert!(main[0x6000..0x8000].iter().all(|&byte| byte == 0));
        sign_all(&mut files);
        let disk = Disk::new(&files);
        let output = disk.0.join("translated");
        let report = translate_cache_subcaches(
            &disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()], true, true,
        ).unwrap();
        let translated = fs::read(output.join(NAME)).unwrap();
        assert_eq!(&translated[0x6000..0x8000], &files[""][0x6000..0x8000],
                   "islands overwrote an unselected image's zero-valued ownership");
        assert_eq!((report.total_sosetta_islands, report.total_pool_used_bytes), (0, 0));
        assert!(report.total_sosetta_inline > 0);
        verify_code_pages(&translated, CodeSigRange { offset: u64le(&translated, 0x28), size: u64le(&translated, 0x30) }).unwrap();
    }
}

#[test]
fn an_unselected_images_zero_data_tail_is_not_an_island_pool() {
    let mut files = fixture("rich");
    let main = files.get_mut("").unwrap();
    // Extend libtable's TEXT and add an all-zero instruction section covering
    // the cache's RX tail. The DICE record says that entire section is data.
    let header = 0x5000;
    let text_command = header + 32;
    let old_size = u32le(main, text_command + 4) as usize;
    let commands_size = u32le(main, header + 20) as usize;
    let section = text_command + old_size;
    main.copy_within(section..text_command + commands_size, section + 80);
    main[section..section + 80].fill(0);
    put32(main, text_command + 4, (old_size + 80) as u32);
    put32(main, text_command + 64, 4);
    put64(main, text_command + 32, 0x3000);
    put64(main, text_command + 48, 0x3000);
    main[section..section + 15].copy_from_slice(b"__declared_data");
    main[section + 16..section + 22].copy_from_slice(b"__TEXT");
    put64(main, section + 32, BASE + 0x5000);
    put64(main, section + 40, 0x2000);
    put32(main, section + 48, 0x6000);
    put32(main, section + 64, 0x80000400);
    assert!(main[0x6000..0x8000].iter().all(|&byte| byte == 0));
    let dice = text_command + commands_size + 80;
    put32(main, header + 16, 5);
    put32(main, header + 20, (commands_size + 80 + 16) as u32);
    put32(main, dice, 0x29);
    put32(main, dice + 4, 16);
    put32(main, dice + 8, 0xF00);
    put32(main, dice + 12, 8);
    put32(main, 0x8F00, 0x1000); // BASE+0x5000 minus this header at BASE+0x4000
    main[0x8F04..0x8F06].copy_from_slice(&0x2000u16.to_le_bytes());
    main[0x8F06..0x8F08].copy_from_slice(&1u16.to_le_bytes());
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("translated");
    let report = translate_cache_subcaches(
        &disk.main(), Some(&output), &["/usr/lib/liblower.dylib".into()], true, true,
    ).unwrap();
    let translated = fs::read(output.join(NAME)).unwrap();
    let changed: Vec<_> = (0x6000..0x8000).filter(|&at| translated[at] != files[""][at]).take(4).collect();
    assert!(changed.is_empty(), "islands overwrote a different image's declared zero data at {changed:x?}");
    assert_eq!(report.total_sosetta_islands, 0);
    assert_eq!(report.total_pool_used_bytes, 0);
    assert!(report.total_sosetta_inline > 0, "safe inline translation should still run");
}

/// Shrink the zero tail of a file's only executable mapping to about `keep`
/// bytes by writing one nonzero word that no image owns.
fn squeeze_tail(bytes: &mut [u8], keep: usize) {
    let (table, _) = (u32le(bytes, 0x10) as usize, u32le(bytes, 0x14));
    let (fileoff, size) = (u64le(bytes, table + 16) as usize, u64le(bytes, table + 8) as usize);
    assert_eq!(u32le(bytes, table + 28) & 4, 4, "the first mapping is executable");
    put32(bytes, fileoff + size - keep - 4, 0xd503201f);
}

fn branch_target(word: u32, at: u64) -> Option<u64> {
    (word & 0xfc00_0000 == 0x1400_0000).then(|| at.wrapping_add((((word << 6) as i32) >> 4) as i64 as u64))
}

#[test]
fn an_island_without_room_in_its_own_file_borrows_what_a_neighbour_has_left() {
    let selection: Vec<String> = ["/usr/lib/liblower.dylib", "/usr/lib/libpads.dylib", "/usr/lib/libtable.dylib"]
        .map(str::to_owned).into();
    let mut roomy = fixture("split");
    sign_all(&mut roomy);
    let roomy_disk = Disk::new(&roomy);
    let reference = translate_cache_subcaches(&roomy_disk.main(), None, &selection, true, true).unwrap();
    let exhausted = |report: &CacheTranslateReport, path: &str| report.image_summaries.iter()
        .find(|image| image.path == path).unwrap().retained_by_reason.get("island_pool_exhausted").copied().unwrap_or(0);

    let mut files = fixture("split");
    squeeze_tail(files.get_mut("").unwrap(), 200);
    squeeze_tail(files.get_mut(".01").unwrap(), 400);
    sign_all(&mut files);
    let disk = Disk::new(&files);
    let output = disk.0.join("out");
    let report = translate_cache_subcaches(&disk.main(), Some(&output), &selection, true, true).unwrap();
    let [main, lender] = &report.modified_subcaches[..] else { panic!("both files are written") };
    assert_eq!(lender.filename, format!("{NAME}.01"));
    // Each file's own sites come first: .01 lends only what libtable left.
    assert!(selection.iter().all(|path| exhausted(&reference, path) == 0));
    assert_eq!(exhausted(&report, "/usr/lib/libtable.dylib"), 0);
    assert!(main.borrowed_islands > 0 && main.borrowed_islands == lender.lent_islands);
    assert!(lender.lent_bytes > 0 && lender.pool_used_bytes <= lender.pool_bytes);
    // Lending is bounded by the room that is left; what does not fit is retained.
    let retained: usize = selection.iter().map(|path| exhausted(&report, path)).sum();
    assert!(retained > 0);
    assert_eq!(report.total_sosetta_islands + retained, reference.total_sosetta_islands);

    // Every borrowed site branches into .01, and its island there returns to the next instruction.
    let read = |suffix: &str| fs::read(output.join(format!("{NAME}{suffix}"))).unwrap();
    let (main_out, lender_out) = (read(""), read(".01"));
    let mapping = |bytes: &[u8]| {
        let table = u32le(bytes, 0x10) as usize;
        (u64le(bytes, table), u64le(bytes, table + 8), u64le(bytes, table + 16))
    };
    let ((main_va, main_size, main_off), (lend_va, lend_size, lend_off)) = (mapping(&main_out), mapping(&lender_out));
    let mut borrowed = 0;
    for at in (0..main_size).step_by(4) {
        let site = main_va + at;
        let Some(target) = branch_target(u32le(&main_out, (main_off + at) as usize), site) else { continue };
        if !(lend_va..lend_va + lend_size).contains(&target) { continue; }
        borrowed += 1;
        let start = (lend_off + target - lend_va) as usize;
        let returns = (0..40u64).any(|word| branch_target(u32le(&lender_out, start + 4 * word as usize), target + 4 * word)
            == Some(site + 4));
        assert!(returns, "the island for {site:#x} does not return to it");
    }
    assert_eq!(borrowed, main.borrowed_islands);
    for bytes in [&main_out, &lender_out] {
        verify_code_pages(bytes, CodeSigRange { offset: u64le(bytes, 0x28), size: u64le(bytes, 0x30) }).unwrap();
    }
}

#[test]
fn pacga_becomes_the_kernel_call_only_under_its_policy() {
    const PACGA: u32 = 0x9AC2_3020; // pacga x0, x1, x2
    let mut files = fixture("rich");
    put32(files.get_mut("").unwrap(), 0x1404, PACGA);
    sign_all(&mut files);
    let service = pauth::lower_with(PACGA, Policy::Qarma5Svc).unwrap().unwrap().1;
    assert_ne!(service, PACGA);
    for (policy, expected) in [(Policy::Reject, PACGA), (Policy::Qarma5Svc, service)] {
        let disk = Disk::new(&files);
        let output = disk.0.join("translated");
        translate_cache_with_pacga(&Cache::open(&disk.main()).unwrap(), Some(&output), &["/usr/lib/liblower.dylib".into()],
            true, true, UnprovenPac::Leave, UnsealedFips::Refuse, policy).unwrap();
        let translated = fs::read(output.join(NAME)).unwrap();
        assert_eq!(u32le(&translated, 0x1404), expected);
        let signature = CodeSigRange { offset: u64le(&translated, 0x28), size: u64le(&translated, 0x30) };
        verify_code_pages(&translated, signature).unwrap();
    }
}
