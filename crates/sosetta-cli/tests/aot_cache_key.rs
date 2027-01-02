// SPDX-License-Identifier: AGPL-3.0-only
//! CLI cache keys, authenticated SOSP preparation and portable `sosetta rt-bench`.

#[path = "fixtures/aot.rs"]
mod fixture;

use fixture::signed_with_limit;
use sosetta_core::json::Json;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sosetta-aot-key-it-{name}-{}-{}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sosetta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sosetta")
}

fn signed_arm64e_fixture(words: &[u32], page_shift: u8) -> Vec<u8> {
    signed_with_limit(words, page_shift, 1 << page_shift)
}

#[test]
fn aot_cache_key_cli_matches_between_signed_macho_input_and_explicit_cdhash() {
    let dir = temp_dir("signed");
    let macho_path = dir.join("signed.arm64e");
    let raw = signed_arm64e_fixture(&[0xD65F_03C0], 12);
    fs::write(&macho_path, &raw).unwrap();

    let by_input = Command::new(sosetta_bin())
        .args(["aot-cache-key", "--target", "sm8250-kryo585", "--input", macho_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(by_input.status.success(), "{}", String::from_utf8_lossy(&by_input.stderr));
    let j_input = Json::parse(&String::from_utf8(by_input.stdout).unwrap()).unwrap();
    assert_eq!(j_input.get("schema"), Some(&Json::Str("sosetta-aot-cache-key-v1".into())));
    assert_eq!(j_input.get("binary_id_kind"), Some(&Json::Str("cdhash".into())));

    let cdhash = match j_input.get("binary_id") {
        Some(Json::Str(s)) => s.clone(),
        other => panic!("unexpected binary_id: {other:?}"),
    };
    let rel_path = match j_input.get("relative_path") {
        Some(Json::Str(s)) => s.clone(),
        other => panic!("unexpected relative_path: {other:?}"),
    };
    assert_eq!(cdhash.len(), 40);
    assert!(rel_path.ends_with(".aot") && rel_path.len() == 74);

    let by_cdhash = Command::new(sosetta_bin())
        .args(["aot-cache-key", "--target", "sm8250-kryo585", "--cdhash", &cdhash.to_uppercase()])
        .output()
        .unwrap();
    assert!(by_cdhash.status.success(), "{}", String::from_utf8_lossy(&by_cdhash.stderr));
    let j_cdhash = Json::parse(&String::from_utf8(by_cdhash.stdout).unwrap()).unwrap();
    assert_eq!(j_input, j_cdhash);

    let raw_out = Command::new(sosetta_bin())
        .args(["aot-cache-key", "--target", "sm8250-kryo585", "--cdhash", &cdhash, "--raw-path"])
        .output()
        .unwrap();
    assert!(raw_out.status.success());
    assert_eq!(String::from_utf8(raw_out.stdout).unwrap().trim(), rel_path);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod prepared {
    use super::*;
    use sosetta_core::macho::{verify_code_pages, MachO};
    use sosetta_rt::page_patch_ffi::{sosetta_page_patch_apply_page_rs, SOSETTA_PP_OK};
    use std::os::unix::fs::{symlink, MetadataExt};
    use std::path::Path;
    use std::process::{Output, Stdio};

    const KEY: &[u8] = b"synthetic SOSP test key\0";
    const WORDS: &[u32] = &[0xD940_8041, 0xD65F_0BFF]; // LDAPUR, RETAA

    fn command(dir: &Path, subcommand: &str) -> Command {
        let mut cmd = Command::new(sosetta_bin());
        cmd.current_dir(dir)
            .env_remove("SOSETTA_PAGE_PATCH_KEY_FILE")
            .args([subcommand, "--target", "sm8250-kryo585", "--plain-pointer-abi",
                   "--input", "source", "--page-patch-key-file", "key"]);
        cmd
    }

    fn prepare(dir: &Path) -> Command {
        let mut cmd = command(dir, "prepare-page-patch");
        cmd.args(["--db-root", "db"]);
        cmd
    }

    fn report(out: Output) -> Json {
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        Json::parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap()
    }

    fn reject(cmd: &mut Command, expected: &str) {
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{out:?}");
        assert!(stderr.contains(expected), "{stderr}");
    }

    fn path(dir: &Path, result: &Json) -> PathBuf {
        let Some(Json::Str(name)) = result.get("db_path") else { panic!("missing path") };
        dir.join(name)
    }

    #[test]
    fn batch_reuses_entries_in_order_and_rechecks_every_source_and_bundle() {
        let dir = temp_dir("batch");
        let source = signed_arm64e_fixture(WORDS, 12);
        fs::write(dir.join("first"), &source).unwrap();
        fs::write(dir.join("second input"), signed_arm64e_fixture(&[0xD65F_0BFF], 12)).unwrap();
        fs::write(dir.join("key"), KEY).unwrap();
        let batch = |names: &[&str]| {
            let mut cmd = Command::new(sosetta_bin());
            cmd.current_dir(&dir).args([
                "prepare-page-patch", "--target", "sm8250-kryo585", "--plain-pointer-abi",
                "--db-root", "db", "--page-patch-key-file", "key", "--xnu-page-size", "4096",
            ]);
            for name in names {
                cmd.args(["--batch-input", name]);
            }
            cmd
        };
        let inputs = ["first", "second input", "first"];
        reject(batch(&inputs).args(["--input", "first"]), "either --input");
        reject(batch(&inputs).arg("--lookup-only"), "batch item 1");
        assert!(!dir.join("db").exists());

        let cold = batch(&inputs).output().unwrap();
        assert!(cold.status.success(), "{}", String::from_utf8_lossy(&cold.stderr));
        let reports: Vec<_> = std::str::from_utf8(&cold.stdout).unwrap().lines()
            .map(|line| Json::parse(line).unwrap()).collect();
        assert_eq!(reports.len(), 3);
        assert_ne!(path(&dir, &reports[0]), path(&dir, &reports[1]));
        assert_eq!(path(&dir, &reports[0]), path(&dir, &reports[2]));
        for (report, hit) in reports.iter().zip([false, false, true]) {
            assert_eq!(report.get("cache_hit"), Some(&Json::Bool(hit)));
            assert_eq!(report.get("translated"), Some(&Json::Bool(!hit)));
        }
        let hot = batch(&inputs).arg("--lookup-only").output().unwrap();
        assert!(hot.status.success());
        let first = format!("{}\n", reports[2].compact());
        let mut second = reports[1].clone();
        second.set("cache_hit", true).set("translated", false);
        assert_eq!(hot.stdout, format!("{first}{}\n{first}", second.compact()).as_bytes());

        // This copy shares the first CodeDirectory but has a stale signed page.
        let mut changed = source;
        changed[0x800] ^= 1;
        fs::write(dir.join("changed"), changed).unwrap();
        let failed = batch(&["first", "changed", "second input"]).arg("--lookup-only").output().unwrap();
        assert_eq!(failed.status.code(), Some(2));
        assert_eq!(failed.stdout, first.as_bytes());
        let error = String::from_utf8(failed.stderr).unwrap();
        assert!(error.contains("batch item 2") && error.contains("code-page hash mismatch"), "{error}");

        let entry = path(&dir, &second);
        let mut invalid = fs::read(&entry).unwrap();
        invalid[68] ^= 1;
        fs::write(&entry, &invalid).unwrap();
        reject(&mut batch(&inputs), "AuthenticationFailed");
        assert_eq!(fs::read(entry).unwrap(), invalid);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cold_then_fresh_process_hits_match_translate_and_apply_via_c_abi() {
        let dir = temp_dir("prepared");
        let source = signed_arm64e_fixture(WORDS, 12);
        fs::write(dir.join("source"), &source).unwrap();
        fs::write(dir.join("key"), KEY).unwrap();
        reject(prepare(&dir).arg("--lookup-only"), "cache miss");
        assert!(!dir.join("db").exists());

        let cold = report(prepare(&dir).output().unwrap());
        assert_eq!(cold.get("cache_hit"), Some(&Json::Bool(false)));
        assert_eq!(cold.get("translated"), Some(&Json::Bool(true)));
        // Two instruction sites plus a three-word out-of-line island.
        assert_eq!(cold.get("edit_count"), Some(&Json::Int(5)));
        assert_eq!(cold.get("target_cpu_id"), Some(&Json::Int(0x585)));
        assert_eq!(cold.get("translator_abi_rev"), Some(&Json::Int(1)));
        let sig = MachO::parse(&source).unwrap().code_signature.unwrap();
        let original = verify_code_pages(&source, sig).unwrap();
        let key = Command::new(sosetta_bin())
            .args(["aot-cache-key", "--target", "sm8250-kryo585", "--cdhash",
                   &original.cdhash, "--raw-path"]).output().unwrap();
        assert!(key.status.success());
        let bundle = path(&dir, &cold);
        assert_eq!(bundle, dir.join("db").join(std::str::from_utf8(&key.stdout).unwrap().trim()));
        let before = fs::metadata(&bundle).unwrap();
        assert_eq!(before.mode() & 0o777, 0o600);
        let bytes = fs::read(&bundle).unwrap();
        for lookup_only in [false, true] {
            let mut cmd = prepare(&dir);
            if lookup_only {
                cmd.arg("--lookup-only");
            }
            let hit = report(cmd.output().unwrap());
            assert_eq!(hit.get("cache_hit"), Some(&Json::Bool(true)));
            assert_eq!(hit.get("translated"), Some(&Json::Bool(false)));
            assert_eq!(path(&dir, &hit), bundle);
        }
        let after = fs::metadata(&bundle).unwrap();
        assert_eq!(before.ino(), after.ino());
        assert_eq!(before.modified().unwrap(), after.modified().unwrap());
        assert_eq!(fs::read(&bundle).unwrap(), bytes);

        #[cfg(target_os = "linux")]
        let mut expected = {
            report(command(&dir, "translate").args([
                "--output", "translated", "--report", "report", "--retained", "reject",
                "--page-patch-bundle", "reference.sosp", "--page-patch-target-cpu", "0x585",
            ]).output().unwrap());
            assert_eq!(bytes, fs::read(dir.join("reference.sosp")).unwrap());
            fs::read(dir.join("translated")).unwrap()
        };
        // Paired image/report publication is Linux-only. Compare the same
        // translator's in-memory output on macOS.
        #[cfg(target_os = "macos")]
        let mut expected = {
            use sosetta_core::stage2::{translate_with_page_edits, PlanMode, RetainedPolicy};
            translate_with_page_edits(
                &source, RetainedPolicy::Reject, false, false, &Default::default(), PlanMode::PostRiir,
            ).unwrap().0
        };
        // Only the standalone translator changes the CPU subtype in the Mach-O header.
        expected[8..12].copy_from_slice(&source[8..12]);
        let cdhash = sosetta_core::sha256::sha256(&source[4096 + 20..]);
        for _ in 0..2 {
            let mut page = source[..4096].to_vec();
            let mut count = 0;
            // SAFETY: the byte slices and count are live and disjoint during the call.
            let status = unsafe {
                sosetta_page_patch_apply_page_rs(
                    bytes.as_ptr(), bytes.len(), KEY.as_ptr(), KEY.len(), cdhash.as_ptr(),
                    0x585, 1, 0, 0, page.as_mut_ptr(), page.len(), &mut count,
                )
            };
            assert_eq!((status, count), (SOSETTA_PP_OK, 5));
            assert_eq!(page, &expected[..4096]);
        }
        assert_eq!(fs::read(dir.join("source")).unwrap(), source);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mismatches_are_errors_and_never_replaced_or_retranslated() {
        let dir = temp_dir("reject");
        let mut source = signed_arm64e_fixture(WORDS, 14);
        let mut fat = Vec::new();
        for value in [0xCAFE_BABE_u32, 1, 0x0100_000C, 2, 0x4000, source.len() as u32, 14] {
            fat.extend_from_slice(&value.to_be_bytes());
        }
        fat.resize(0x4000, 0);
        fat.extend_from_slice(&source);
        fs::write(dir.join("source"), &fat).unwrap();
        fs::write(dir.join("key"), KEY).unwrap();
        let run = || {
            let mut cmd = prepare(&dir);
            cmd.arg("--universal-slice");
            cmd
        };
        let cold = report(run().output().unwrap());
        let bundle = path(&dir, &cold);
        let bytes = fs::read(&bundle).unwrap();
        assert_eq!(cold.get("slice_offset"), Some(&Json::Int(0x4000)));
        assert_eq!(cold.get("page_size"), Some(&Json::Int(16384)));
        assert_eq!(report(run().args(["--xnu-page-size", "16384", "--lookup-only"]).output().unwrap())
            .get("cache_hit"), Some(&Json::Bool(true)));
        reject(run().args(["--xnu-page-size", "4096"]), "differs from signing page size");
        assert_eq!(report(run().output().unwrap()).get("cache_hit"), Some(&Json::Bool(true)));
        reject(run().args(["--page-patch-target-cpu", "1"]), "TargetCpuMismatch");
        reject(run().args(["--retained", "report"]), "unknown");
        fs::write(dir.join("key"), b"wrong").unwrap();
        reject(&mut run(), "AuthenticationFailed");
        fs::write(dir.join("key"), b"").unwrap();
        reject(&mut run(), "empty");
        fs::write(dir.join("key"), KEY).unwrap();
        fs::write(dir.join("source"), &source).unwrap();
        reject(&mut run(), "SliceOffsetMismatch");
        source[0x800] ^= 1;
        fs::write(dir.join("source"), &source).unwrap();
        reject(&mut run(), "code-page hash mismatch");
        assert_eq!(fs::read(&bundle).unwrap(), bytes);
        fs::write(dir.join("source"), &fat).unwrap();
        let mut corrupt = bytes.clone();
        corrupt[68] ^= 1;
        fs::write(&bundle, &corrupt).unwrap();
        reject(&mut run(), "AuthenticationFailed");
        assert_eq!(fs::read(&bundle).unwrap(), corrupt);
        fs::write(&bundle, &bytes[..99]).unwrap();
        reject(&mut run(), "Truncated");
        assert_eq!(fs::read(&bundle).unwrap(), &bytes[..99]);
        fs::rename(&bundle, dir.join("entry")).unwrap();
        symlink(dir.join("entry"), &bundle).unwrap();
        reject(&mut run(), "regular");
        assert_eq!(fs::read(dir.join("source")).unwrap(), fat);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn xnu_requires_compatible_geometry_on_misses_and_hits() {
        use sosetta_core::page_patch::{encode_bundle, parse_header, PagePatchEntry, ENTRY_LEN, HEADER_LEN};

        let dir = temp_dir("xnu");
        fs::write(dir.join("key"), KEY).unwrap();
        let input = dir.join("source");
        let mut source = signed_with_limit(&[0xD65F_0BFF], 12, 4096 + 128);
        fs::write(&input, &source).unwrap();
        reject(prepare(&dir).args(["--xnu-page-size", "16384"]), "differs from signing page size");
        reject(prepare(&dir).args(["--xnu-page-size", "8192"]), "differs from signing page size");
        let run = || {
            let mut cmd = prepare(&dir);
            cmd.args(["--xnu-page-size", "4096", "--page-patch-target-cpu", "0x585",
                      "--page-patch-abi-rev", "1"]);
            cmd
        };
        reject(run().args(["--page-patch-abi-rev", "2"]), "requires target CPU");
        reject(run().args(["--page-patch-target-cpu", "1"]), "requires target CPU");
        assert!(!dir.join("db").exists());

        // A partial tail outside the edited page contributes to the exact code limit.
        let cold = report(run().output().unwrap());
        assert_eq!(cold.get("code_limit"), Some(&Json::Int(4224)));
        let entry = path(&dir, &cold);
        let header = parse_header(&fs::read(&entry).unwrap()).unwrap();
        assert_eq!(header.code_limit, 4224);
        assert_eq!(report(run().output().unwrap()).get("cache_hit"), Some(&Json::Bool(true)));
        for (page_index, offset) in [(0, 8), (0, 32), (1, 0)] {
            let at = (page_index * 4096 + offset) as usize;
            let original_word = u32::from_le_bytes(source[at..at + 4].try_into().unwrap());
            let edit = PagePatchEntry { page_index, offset, original_word, new_word: original_word ^ 1 };
            let mut bytes = [0; HEADER_LEN + ENTRY_LEN];
            encode_bundle(&header, &[edit], KEY, &mut bytes).unwrap();
            fs::write(&entry, bytes).unwrap();
            reject(&mut run(), "Mach-O header or falls outside complete eligible pages");
            assert_eq!(fs::read(&entry).unwrap(), bytes);
        }
        let cd = 4224 + 20;
        source[cd + 72..cd + 80].copy_from_slice(&4095u64.to_be_bytes());
        fs::write(&input, &source).unwrap();
        reject(&mut run(), "execSegLimit");
        source[cd + 64..cd + 72].copy_from_slice(&1u64.to_be_bytes());
        fs::write(&input, &source).unwrap();
        reject(&mut run(), "zero-based");
        fs::write(&input, signed_with_limit(&[0xD65F_0BFF], 12, 3072)).unwrap();
        reject(&mut prepare(&dir), "outside complete eligible pages");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_producers_publish_one_complete_entry() {
        let dir = temp_dir("race");
        fs::write(dir.join("source"), signed_arm64e_fixture(WORDS, 12)).unwrap();
        fs::write(dir.join("key"), KEY).unwrap();
        let children: Vec<_> = (0..6).map(|_| {
            prepare(&dir).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
        }).collect();
        let results: Vec<_> = children.into_iter()
            .map(|child| report(child.wait_with_output().unwrap())).collect();
        assert_eq!(results.iter().filter(|result| result.get("translated") == Some(&Json::Bool(true))).count(), 1);
        assert!(results.iter().all(|result| path(&dir, result) == path(&dir, &results[0])));
        assert_eq!(report(prepare(&dir).arg("--lookup-only").output().unwrap()).get("cache_hit"),
                   Some(&Json::Bool(true)));
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn rt_bench_cli_produces_valid_v060_benchmark_json() {
    let out = Command::new(sosetta_bin())
        .args(["rt-bench", "--tier1-iters", "400", "--tier2-iters", "50000"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    for needle in [
        "\"v060_benchmarks\"",
        "\"page_warmup\"",
        "\"foreign_sites\": 32",
        "\"batch_warmup_traps\": 1",
        "\"batch_warmup_icache_flushes\": 2",
        "\"traps_avoided\": 31",
        "\"trap_reduction_ratio\": 32.0",
        "\"tier1_int_fast_path\"",
        "\"full_state_bytes\": 800",
        "\"int_state_bytes\": 272",
        "\"bit_exact_verified\": true",
        "\"prewarm_helpers_cold_start\"",
        "\"prewarm_helpers_emitted\": 27",
        "\"prewarmed_helpers_emitted_per_page\": 0",
    ] {
        assert!(text.contains(needle), "rt-bench output missing {needle}:\n{text}");
    }
}
