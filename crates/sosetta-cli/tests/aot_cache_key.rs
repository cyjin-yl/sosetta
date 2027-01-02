// SPDX-License-Identifier: AGPL-3.0-only
//! CLI cache keys, authenticated SOSP preparation and portable `sosetta rt-bench`.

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

fn signed_with_limit(words: &[u32], page_shift: u8, sig_off: usize) -> Vec<u8> {
    let base: u64 = 0x1_0000_0000;
    let text_off: usize = 0x400;
    let page_size: usize = 1 << page_shift;
    let slots = sig_off.div_ceil(page_size);
    let ident = b"sosetta.aot.fixture\0";
    let version: u32 = 0x20400;
    let ident_off: usize = 88;
    let hash_off: usize = ((ident_off + ident.len() + 7) / 8) * 8;
    let mut cd = vec![0u8; hash_off + 32 * slots];
    let cd_len = cd.len() as u32;
    cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
    cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
    cd[8..12].copy_from_slice(&version.to_be_bytes());
    cd[12..16].copy_from_slice(&2u32.to_be_bytes());
    cd[16..20].copy_from_slice(&(hash_off as u32).to_be_bytes());
    cd[20..24].copy_from_slice(&(ident_off as u32).to_be_bytes());
    cd[28..32].copy_from_slice(&(slots as u32).to_be_bytes());
    cd[32..36].copy_from_slice(&(sig_off as u32).to_be_bytes());
    cd[36] = 32;
    cd[37] = 2;
    cd[39] = page_shift;
    cd[72..80].copy_from_slice(&(sig_off as u64).to_be_bytes());
    cd[ident_off..ident_off + ident.len()].copy_from_slice(ident);

    let sb_hdr_len = 20usize;
    let sig_size = sb_hdr_len + cd.len();

    let mut sec = vec![0u8; 80];
    sec[..6].copy_from_slice(b"__text");
    sec[16..22].copy_from_slice(b"__TEXT");
    sec[32..40].copy_from_slice(&(base + text_off as u64).to_le_bytes());
    sec[40..48].copy_from_slice(&(words.len() as u64 * 4).to_le_bytes());
    sec[48..52].copy_from_slice(&(text_off as u32).to_le_bytes());
    sec[52..56].copy_from_slice(&2u32.to_le_bytes());
    sec[64..68].copy_from_slice(&0x8000_0400u32.to_le_bytes());

    let mut text_cmd = vec![0u8; 72];
    text_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
    text_cmd[4..8].copy_from_slice(&152u32.to_le_bytes());
    text_cmd[8..14].copy_from_slice(b"__TEXT");
    text_cmd[24..32].copy_from_slice(&base.to_le_bytes());
    text_cmd[32..40].copy_from_slice(&(sig_off as u64).to_le_bytes());
    text_cmd[48..56].copy_from_slice(&(sig_off as u64).to_le_bytes());
    text_cmd[56..60].copy_from_slice(&5u32.to_le_bytes());
    text_cmd[60..64].copy_from_slice(&5u32.to_le_bytes());
    text_cmd[64..68].copy_from_slice(&1u32.to_le_bytes());
    text_cmd.extend_from_slice(&sec);

    let mut le_cmd = vec![0u8; 72];
    le_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
    le_cmd[4..8].copy_from_slice(&72u32.to_le_bytes());
    le_cmd[8..18].copy_from_slice(b"__LINKEDIT");
    le_cmd[24..32].copy_from_slice(&(base + sig_off as u64).to_le_bytes());
    le_cmd[32..40].copy_from_slice(&(page_size as u64).to_le_bytes());
    le_cmd[40..48].copy_from_slice(&(sig_off as u64).to_le_bytes());
    le_cmd[48..56].copy_from_slice(&(sig_size as u64).to_le_bytes());
    le_cmd[56..60].copy_from_slice(&1u32.to_le_bytes());
    le_cmd[60..64].copy_from_slice(&1u32.to_le_bytes());

    let mut cs_cmd = vec![0u8; 16];
    cs_cmd[0..4].copy_from_slice(&0x1Du32.to_le_bytes());
    cs_cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
    cs_cmd[8..12].copy_from_slice(&(sig_off as u32).to_le_bytes());
    cs_cmd[12..16].copy_from_slice(&(sig_size as u32).to_le_bytes());

    let mut main_cmd = vec![0u8; 24];
    main_cmd[0..4].copy_from_slice(&0x8000_0028u32.to_le_bytes());
    main_cmd[4..8].copy_from_slice(&24u32.to_le_bytes());
    main_cmd[8..16].copy_from_slice(&(text_off as u64).to_le_bytes());

    let cmds = [text_cmd, le_cmd, main_cmd, cs_cmd];
    let cmds_len = cmds.iter().map(Vec::len).sum::<usize>() as u32;
    let mut img = vec![0u8; sig_off + sig_size];
    img[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    img[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
    img[8..12].copy_from_slice(&2u32.to_le_bytes());
    img[12..16].copy_from_slice(&2u32.to_le_bytes());
    img[16..20].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
    img[20..24].copy_from_slice(&cmds_len.to_le_bytes());
    let mut off = 32;
    for chunk in &cmds {
        img[off..off + chunk.len()].copy_from_slice(chunk);
        off += chunk.len();
    }
    for (chunk, word) in img[text_off..].chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }

    for (page, slot) in img[..sig_off].chunks(page_size).zip(cd[hash_off..].chunks_exact_mut(32)) {
        slot.copy_from_slice(&sosetta_core::sha256::sha256(page));
    }

    let mut sb = vec![0u8; sb_hdr_len];
    sb[0..4].copy_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sb[4..8].copy_from_slice(&(sig_size as u32).to_be_bytes());
    sb[8..12].copy_from_slice(&1u32.to_be_bytes());
    sb[12..16].copy_from_slice(&0u32.to_be_bytes());
    sb[16..20].copy_from_slice(&(sb_hdr_len as u32).to_be_bytes());
    img[sig_off..sig_off + sb.len()].copy_from_slice(&sb);
    img[sig_off + sb.len()..sig_off + sig_size].copy_from_slice(&cd);
    img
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

#[cfg(target_os = "linux")]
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

        report(command(&dir, "translate").args([
            "--output", "translated", "--report", "report", "--retained", "reject",
            "--page-patch-bundle", "reference.sosp", "--page-patch-target-cpu", "0x585",
        ]).output().unwrap());
        assert_eq!(bytes, fs::read(dir.join("reference.sosp")).unwrap());
        let mut expected = fs::read(dir.join("translated")).unwrap();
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
