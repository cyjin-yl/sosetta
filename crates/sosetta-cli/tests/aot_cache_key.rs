// SPDX-License-Identifier: AGPL-3.0-only
//! Integration tests for `sosetta aot-cache-key` and portable `sosetta rt-bench`.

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

fn signed_arm64e_fixture() -> Vec<u8> {
    let base: u64 = 0x1_0000_0000;
    let text_off: usize = 0x400;
    let page_size: usize = 4096;
    let sig_off: usize = page_size;
    let ident = b"sosetta.aot.fixture\0";
    let version: u32 = 0x20400;
    let ident_off: usize = 88;
    let hash_off: usize = ((ident_off + ident.len() + 7) / 8) * 8;
    let mut cd = vec![0u8; hash_off + 32];
    let cd_len = cd.len() as u32;
    cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
    cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
    cd[8..12].copy_from_slice(&version.to_be_bytes());
    cd[12..16].copy_from_slice(&2u32.to_be_bytes());
    cd[16..20].copy_from_slice(&(hash_off as u32).to_be_bytes());
    cd[20..24].copy_from_slice(&(ident_off as u32).to_be_bytes());
    cd[28..32].copy_from_slice(&1u32.to_be_bytes());
    cd[32..36].copy_from_slice(&(sig_off as u32).to_be_bytes());
    cd[36] = 32;
    cd[37] = 2;
    cd[39] = 12;
    cd[ident_off..ident_off + ident.len()].copy_from_slice(ident);

    let sb_hdr_len = 20usize;
    let sig_size = sb_hdr_len + cd.len();

    let mut sec = vec![0u8; 80];
    sec[..6].copy_from_slice(b"__text");
    sec[16..22].copy_from_slice(b"__TEXT");
    sec[32..40].copy_from_slice(&(base + text_off as u64).to_le_bytes());
    sec[40..48].copy_from_slice(&4u64.to_le_bytes());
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

    let cmds_len = (text_cmd.len() + le_cmd.len() + cs_cmd.len()) as u32;
    let mut img = vec![0u8; sig_off + sig_size];
    img[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    img[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
    img[8..12].copy_from_slice(&2u32.to_le_bytes());
    img[12..16].copy_from_slice(&2u32.to_le_bytes());
    img[16..20].copy_from_slice(&3u32.to_le_bytes());
    img[20..24].copy_from_slice(&cmds_len.to_le_bytes());
    let mut off = 32;
    for chunk in [&text_cmd, &le_cmd, &cs_cmd] {
        img[off..off + chunk.len()].copy_from_slice(chunk);
        off += chunk.len();
    }
    img[text_off..text_off + 4].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

    let page_hash = sosetta_core::sha256::sha256(&img[..page_size]);
    cd[hash_off..hash_off + 32].copy_from_slice(&page_hash);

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
    let raw = signed_arm64e_fixture();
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
