// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end integration tests for `sosetta cache-cut`, `sosetta cache-seal`,
//! and `sosetta cache-soft-links` on a synthetic split arm64e dyld shared cache
//! (authored bytes only; no Apple binaries).

use sosetta_core::json::Json;
use sosetta_core::sha256::{sha256, sha256_hex};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: usize = 0x1000;
const SLIDE_PAGE: usize = 0x4000;
const MAIN: &str = "dyld_shared_cache_arm64e";
const SUB1: &str = "dyld_shared_cache_arm64e.01";

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sosetta-cache-trim-it-{name}-{}-{}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sosetta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sosetta")
}

fn pad8(mut v: Vec<u8>) -> Vec<u8> {
    while v.len() % 8 != 0 {
        v.push(0);
    }
    v
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u16(buf: &mut [u8], at: usize, v: u16) {
    buf[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], at: usize, v: u64) {
    buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn lc_segment_64(name: &str, vmaddr: u64, vmsize: u64, fileoff: u64, filesize: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(72);
    push_u32(&mut out, 0x19);
    push_u32(&mut out, 72);
    let mut segname = [0u8; 16];
    segname[..name.len()].copy_from_slice(name.as_bytes());
    out.extend_from_slice(&segname);
    push_u64(&mut out, vmaddr);
    push_u64(&mut out, vmsize);
    push_u64(&mut out, fileoff);
    push_u64(&mut out, filesize);
    for w in [5u32, 5, 0, 0] {
        push_u32(&mut out, w);
    }
    out
}

fn lc_dylib(cmd: u32, name: &str, use_flags: Option<u32>) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some(flags) = use_flags {
        for w in [cmd, 0, 28, 0x1a74_1800, 0x10000, 0x10000, flags] {
            push_u32(&mut body, w);
        }
    } else {
        for w in [cmd, 0, 24, 0, 0x10000, 0x10000] {
            push_u32(&mut body, w);
        }
    }
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    body = pad8(body);
    let len = body.len() as u32;
    put_u32(&mut body, 4, len);
    body
}

fn lc_linkedit_data(cmd: u32, off: u32, size: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    for w in [cmd, 16, off, size] {
        push_u32(&mut out, w);
    }
    out
}

fn lc_symtab(symoff: u32, nsyms: u32, stroff: u32, strsize: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    for w in [0x02, 24, symoff, nsyms, stroff, strsize] {
        push_u32(&mut out, w);
    }
    out
}

fn lc_dysymtab(indoff: u32, nind: u32) -> Vec<u8> {
    let mut vals = [0u32; 20];
    vals[0] = 0x0b;
    vals[1] = 80;
    vals[14] = indoff;
    vals[15] = nind;
    let mut out = Vec::with_capacity(80);
    for w in vals {
        push_u32(&mut out, w);
    }
    out
}

fn build_macho(cmds: &[Vec<u8>]) -> Vec<u8> {
    let mut blob = Vec::new();
    for c in cmds {
        blob.extend_from_slice(c);
    }
    let mut hdr = Vec::with_capacity(32 + blob.len());
    for w in [
        0xfeed_facfu32,
        0x0100_000c,
        0x8000_0002,
        6,
        cmds.len() as u32,
        blob.len() as u32,
        0,
        0,
    ] {
        push_u32(&mut hdr, w);
    }
    hdr.extend_from_slice(&blob);
    hdr
}

fn make_16k_sig(data: &[u8], limit: usize, ident: &[u8]) -> Vec<u8> {
    let count = limit.div_ceil(SLIDE_PAGE) as u32;
    let fixed = 88u32;
    let mut name = ident.to_vec();
    name.push(0);
    let table = fixed + name.len() as u32;
    let mut slots = Vec::new();
    let mut off = 0;
    while off < limit {
        let end = (off + SLIDE_PAGE).min(limit);
        slots.extend_from_slice(&sha256(&data[off..end]));
        off += SLIDE_PAGE;
    }
    let cd_len = table + slots.len() as u32;
    let mut cd = Vec::new();
    for w in [
        0xfade_0c02u32,
        cd_len,
        0x20400,
        2,
        table,
        fixed,
        0,
        count,
        limit as u32,
    ] {
        cd.extend_from_slice(&w.to_be_bytes());
    }
    cd.extend_from_slice(&[32, 2, 0, 14]);
    cd.extend_from_slice(&0u32.to_be_bytes());
    for w in [0u32, 0, 0] {
        cd.extend_from_slice(&w.to_be_bytes());
    }
    for q in [0u64, 0, limit as u64, 0] {
        cd.extend_from_slice(&q.to_be_bytes());
    }
    cd.extend_from_slice(&name);
    cd.extend_from_slice(&slots);

    let mut sb = Vec::new();
    for w in [0xfade_0cc0u32, 20 + cd_len, 1, 0, 20] {
        sb.extend_from_slice(&w.to_be_bytes());
    }
    sb.extend_from_slice(&cd);
    sb
}

fn build_synthetic_cache(cache_dir: &Path, prog_path: &Path, delayed_lazy_edge: bool) {
    fs::create_dir_all(cache_dir).unwrap();
    let mut main = vec![0u8; 0x50000];
    let mut sub1 = vec![0u8; 0x34000];

    for (off, b) in main.iter_mut().enumerate().skip(0x04000) {
        let v = ((off * 7 + 0x11) & 0xff) as u8;
        *b = if v == 0 { 0x55 } else { v };
    }
    for (off, b) in sub1.iter_mut().enumerate().skip(0x04000) {
        let v = ((off * 13 + 0x22) & 0xff) as u8;
        *b = if v == 0 { 0xaa } else { v };
    }

    let make_lazy_blob = |path: &str| {
        let mut v = Vec::new();
        for w in [0x20u32, 0, 0, 1, 0x18, 0x40, 0, 0] {
            push_u32(&mut v, w);
        }
        v.extend_from_slice(path.as_bytes());
        v.extend_from_slice(b"\0_sym\0");
        v
    };
    let lazy1_off = 0x20100usize;
    let lazy1 = make_lazy_blob("/usr/lib/liblazy.dylib");
    main[lazy1_off..lazy1_off + lazy1.len()].copy_from_slice(&lazy1);

    let lazy2_off = 0x20200usize;
    let lazy2 = make_lazy_blob("/usr/lib/liblazy_skip.dylib");
    main[lazy2_off..lazy2_off + lazy2.len()].copy_from_slice(&lazy2);

    let mut libkeep_extra = vec![
        lc_dylib(0x0d, "/usr/lib/libkeep.dylib", None),
        lc_dylib(0x0c, "/usr/lib/libdelayed.dylib", Some(8)),
        lc_linkedit_data(0x3a, lazy1_off as u32, lazy1.len() as u32),
        lc_linkedit_data(0x3a, lazy2_off as u32, lazy2.len() as u32),
    ];
    if delayed_lazy_edge {
        // Also reach liblazy through a delayed edge, so a --without-lazy
        // counterfactual demotes it (kept -> delayed) instead of dropping it.
        libkeep_extra.push(lc_dylib(0x0c, "/usr/lib/liblazy.dylib", Some(8)));
    }

    let specs: Vec<(&str, u64, u64, Vec<Vec<u8>>)> = vec![
        ("/usr/lib/libkeep.dylib", 0x1_8000_4000, 0x1_9000_4000, libkeep_extra),
        (
            "/usr/lib/libdelayed.dylib",
            0x1_8000_8000,
            0x1_9000_8000,
            vec![lc_dylib(0x0d, "/usr/lib/libdelayed.dylib", None)],
        ),
        (
            "/usr/lib/liblazy.dylib",
            0x1_8000_c000,
            0x1_9000_c000,
            vec![lc_dylib(0x0d, "/usr/lib/liblazy.dylib", None)],
        ),
        (
            "/usr/lib/liblazy_skip.dylib",
            0x1_8001_0000,
            0x1_9001_0000,
            vec![lc_dylib(0x0d, "/usr/lib/liblazy_skip.dylib", None)],
        ),
        (
            "/usr/lib/libdrop.dylib",
            0x1_8001_4000,
            0x1_9001_4000,
            vec![
                lc_dylib(0x0d, "/usr/lib/libdrop.dylib", None),
                lc_segment_64("__OBJC_RO", 0x1_9002_0000, 0x4000, 0x20000, 0x4000),
            ],
        ),
        (
            "/usr/lib/objc/libobjcMsgSend.A.dylib",
            0x1_8001_8000,
            0x1_9001_8000,
            vec![lc_dylib(0x0d, "/usr/lib/objc/libobjcMsgSend.A.dylib", None)],
        ),
        (
            "/System/Library/Frameworks/Soft.framework/Versions/A/Soft",
            0x1_8001_c000,
            0x1_9001_c000,
            vec![lc_dylib(
                0x0d,
                "/System/Library/Frameworks/Soft.framework/Versions/A/Soft",
                None,
            )],
        ),
    ];

    for (idx, (_, text_vm, data_vm, extra)) in specs.iter().enumerate() {
        let base_le = (0x22000 + idx * 0x4000) as u32;
        let mut cmds = vec![
            lc_segment_64("__TEXT", *text_vm, 0x4000, text_vm - 0x1_8000_0000, 0x4000),
            lc_segment_64("__DATA", *data_vm, 0x4000, data_vm - 0x1_9000_0000, 0x4000),
            lc_segment_64("__LINKEDIT", 0x1_8002_0000, 0x30000, 0x20000, 0x30000),
            lc_linkedit_data(0x26, base_le, 0x1000),
            lc_linkedit_data(0x8000_0033, base_le + 0x1000, 0x1000),
            lc_symtab(base_le + 0x2000, 128, base_le + 0x2800, 0x800),
            lc_dysymtab(base_le + 0x3000, 1024),
        ];
        cmds.extend(extra.iter().cloned());
        let macho = build_macho(&cmds);
        let off = (text_vm - 0x1_8000_0000) as usize;
        main[off..off + macho.len()].copy_from_slice(&macho);
        if idx == 0 {
            let soft = b"\0/System/Library/Frameworks/Soft.framework/Soft\0";
            main[off + 0x1800..off + 0x1800 + soft.len()].copy_from_slice(soft);
        }
    }

    main[0..16].copy_from_slice(b"dyld_v1  arm64e\0");
    put_u64(&mut main, 0x28, 0x50000);
    put_u64(&mut main, 0x98, 0x1_8004_0000);
    put_u64(&mut main, 0xa0, 0x2000);

    put_u32(&mut main, 0x138, 0x400);
    put_u32(&mut main, 0x13c, 2);
    put_u64(&mut main, 0x400, 0x1_8000_4000);
    put_u64(&mut main, 0x408, 0x1c000);
    put_u64(&mut main, 0x410, 0x04000);
    put_u32(&mut main, 0x428, 5);
    put_u32(&mut main, 0x42c, 5);

    put_u64(&mut main, 0x438, 0x1_8002_0000);
    put_u64(&mut main, 0x440, 0x30000);
    put_u64(&mut main, 0x448, 0x20000);
    put_u32(&mut main, 0x460, 1);
    put_u32(&mut main, 0x464, 1);

    put_u32(&mut main, 0x188, 0x600);
    put_u32(&mut main, 0x18c, 1);
    main[0x618..0x61c].copy_from_slice(b".01\0");

    put_u32(&mut main, 0x1c0, 0x800);
    put_u32(&mut main, 0x1c4, specs.len() as u32);
    let mut str_at = 0xc00usize;
    for (idx, (path, text_vm, _, _)) in specs.iter().enumerate() {
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        main[str_at..str_at + raw.len()].copy_from_slice(&raw);
        let entry = 0x800 + 32 * idx;
        put_u64(&mut main, entry, *text_vm);
        put_u32(&mut main, entry + 24, str_at as u32);
        str_at += raw.len();
    }

    sub1[0..16].copy_from_slice(b"dyld_v1  arm64e\0");
    put_u64(&mut sub1, 0x28, 0x34000);
    let slide_off = 0x1000usize;
    let slide_pages = 12usize;
    let slide_size = 24 + 2 * slide_pages;
    put_u32(&mut sub1, 0x138, 0x400);
    put_u32(&mut sub1, 0x13c, 1);
    put_u64(&mut sub1, 0x400, 0x1_9000_4000);
    put_u64(&mut sub1, 0x408, 0x30000);
    put_u64(&mut sub1, 0x410, 0x04000);
    put_u64(&mut sub1, 0x418, slide_off as u64);
    put_u64(&mut sub1, 0x420, slide_size as u64);
    put_u32(&mut sub1, 0x428, 3);
    put_u32(&mut sub1, 0x42c, 3);

    put_u32(&mut sub1, slide_off, 5);
    put_u32(&mut sub1, slide_off + 4, SLIDE_PAGE as u32);
    put_u32(&mut sub1, slide_off + 8, slide_pages as u32);
    for p in 0..slide_pages {
        put_u16(&mut sub1, slide_off + 24 + 2 * p, (p + 1) as u16);
    }

    let main_sig_len = make_16k_sig(&main, 0x50000, b"com.apple.dyld.main").len() as u64;
    let sub1_sig_len = make_16k_sig(&sub1, 0x34000, b"com.apple.dyld.sub1").len() as u64;
    put_u64(&mut main, 0x30, main_sig_len);
    put_u64(&mut sub1, 0x30, sub1_sig_len);
    let main_sig = make_16k_sig(&main, 0x50000, b"com.apple.dyld.main");
    let sub1_sig = make_16k_sig(&sub1, 0x34000, b"com.apple.dyld.sub1");
    main.extend_from_slice(&main_sig);
    sub1.extend_from_slice(&sub1_sig);
    fs::write(cache_dir.join(MAIN), &main).unwrap();
    fs::write(cache_dir.join(SUB1), &sub1).unwrap();

    // Universal (fat) program pointing at /usr/lib/libkeep.dylib
    let arm64 = build_macho(&[lc_dylib(0x0c, "/usr/lib/libkeep.dylib", None)]);
    let mut fat = Vec::new();
    for w in [
        0xcafe_babeu32,
        1,
        0x0100_000c,
        0x8000_0002,
        0x1000,
        arm64.len() as u32,
        12,
    ] {
        fat.extend_from_slice(&w.to_be_bytes());
    }
    fat.resize(0x1000, 0);
    fat.extend_from_slice(&arm64);
    fs::write(prog_path, &fat).unwrap();
}

#[test]
fn cut_seal_and_soft_links_end_to_end_on_synthetic_split_cache() {
    let dir = temp_dir("e2e");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let tr_dir = dir.join("translated");
    let sealed_dir = dir.join("sealed");
    let seal_report = dir.join("seal.json");

    build_synthetic_cache(&cache_dir, &prog_path, false);

    // 1. cache-cut
    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--without-lazy",
            "/usr/lib/liblazy_skip.dylib",
            "--image",
            "/usr/lib/nonexistent.dylib",
            "--plan",
            plan_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut failed: {}", String::from_utf8_lossy(&cut.stderr));

    let plan = Json::parse(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    assert_eq!(plan.get("schema"), Some(&Json::Str("route-a-trimmed-dyld-cache-plan-v1".into())));
    assert_eq!(
        plan.get("images"),
        Some(&Json::List(vec![
            "/usr/lib/libkeep.dylib".into(),
            "/usr/lib/liblazy.dylib".into(),
            "/usr/lib/objc/libobjcMsgSend.A.dylib".into(),
        ]))
    );
    assert_eq!(
        plan.get("delayed_images"),
        Some(&Json::List(vec!["/usr/lib/libdelayed.dylib".into()]))
    );
    assert_eq!(
        plan.get("not_in_cache"),
        Some(&Json::List(vec!["/usr/lib/nonexistent.dylib".into()]))
    );

    // Verify slide info v5 in subcache .01:
    // pages 0,1,2 kept/delayed/lazy -> untouched (1,2,3);
    // pages 3,4 dropped (lazy_skip, drop) -> NO_REBASE (0xffff);
    // page 5 objcMsgSend -> untouched (6);
    // page 6 Soft dropped -> NO_REBASE (0xffff);
    // page 7 __OBJC_RO -> untouched (8).
    let sub1 = fs::read(cache_dir.join(SUB1)).unwrap();
    let starts: Vec<u16> = (0..8)
        .map(|i| u16::from_le_bytes(sub1[0x1018 + 2 * i..0x101a + 2 * i].try_into().unwrap()))
        .collect();
    assert_eq!(starts, vec![1, 2, 3, 0xffff, 0xffff, 6, 0xffff, 8]);
    // Dropped data page 4 (offset 0x14000..0x18000) is zeroed/punched; __OBJC_RO page 7 (0x20000..0x24000) stays non-zero.
    assert!(sub1[0x14000..0x18000].iter().all(|&b| b == 0));
    assert!(sub1[0x20000..0x24000].iter().any(|&b| b != 0));
    // Delayed image __TEXT tail (0x9000..0xc000 in main) is zeroed, header page (0x8000..0x9000) stays.
    let cut_main = fs::read(cache_dir.join(MAIN)).unwrap();
    assert!(cut_main[0x8000..0x8020].iter().any(|&b| b != 0));
    assert!(cut_main[0x9000..0xc000].iter().all(|&b| b == 0));

    // Verify updated 16 KiB CodeDirectory hashes in cut main & sub1.
    for raw in [&cut_main, &sub1] {
        let limit = u64::from_le_bytes(raw[0x28..0x30].try_into().unwrap()) as usize;
        let cd_off = limit + u32::from_be_bytes(raw[limit + 16..limit + 20].try_into().unwrap()) as usize;
        let hash_off = u32::from_be_bytes(raw[cd_off + 16..cd_off + 20].try_into().unwrap()) as usize;
        let slots = u32::from_be_bytes(raw[cd_off + 28..cd_off + 32].try_into().unwrap()) as usize;
        for p in 0..slots {
            let start = p * SLIDE_PAGE;
            let end = (start + SLIDE_PAGE).min(limit);
            let expected = sha256(&raw[start..end]);
            let actual = &raw[cd_off + hash_off + 32 * p..cd_off + hash_off + 32 * (p + 1)];
            assert_eq!(actual, expected.as_slice(), "16K page hash mismatch at page {p}");
        }
    }

    // 2. Simulate translated MAIN overlay and run cache-seal
    fs::create_dir_all(&tr_dir).unwrap();
    let mut tr_main = cut_main.clone();
    tr_main[0x4800..0x4804].copy_from_slice(&0xd503_201fu32.to_le_bytes());
    fs::write(tr_dir.join(MAIN), &tr_main).unwrap();

    let seal = Command::new(sosetta_bin())
        .args([
            "cache-seal",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--translated",
            tr_dir.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--output",
            sealed_dir.to_str().unwrap(),
            "--report",
            seal_report.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(seal.status.success(), "cache-seal failed: {}", String::from_utf8_lossy(&seal.stderr));

    let rep = Json::parse(&fs::read_to_string(&seal_report).unwrap()).unwrap();
    assert_eq!(rep.get("schema"), Some(&Json::Str("route-a-trimmed-dyld-cache-v1".into())));
    let Some(Json::List(files)) = rep.get("files") else { panic!("missing files list") };
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].get("translated"), Some(&Json::Bool(true)));
    assert_eq!(files[1].get("translated"), Some(&Json::Bool(false)));

    // Verify 4 KiB ad-hoc CodeDirectory, cdhash, patch-table clearing, and dropped header clearing.
    let sealed_main = fs::read(sealed_dir.join(MAIN)).unwrap();
    assert_eq!(&sealed_main[0x4800..0x4804], &0xd503_201fu32.to_le_bytes());
    // Patch table (0x40000..0x42000) cleared:
    assert!(sealed_main[0x40000..0x42000].iter().all(|&b| b == 0));
    // Dropped image (libdrop at 0x14000) header cleared:
    assert!(sealed_main[0x14000..0x14100].iter().all(|&b| b == 0));

    for (entry, fname) in files.iter().zip([MAIN, SUB1]) {
        let raw = fs::read(sealed_dir.join(fname)).unwrap();
        let limit = u64::from_le_bytes(raw[0x28..0x30].try_into().unwrap()) as usize;
        let sig_size = u64::from_le_bytes(raw[0x30..0x38].try_into().unwrap()) as usize;
        assert_eq!(raw.len(), limit + sig_size);
        let cd_off = limit + u32::from_be_bytes(raw[limit + 16..limit + 20].try_into().unwrap()) as usize;
        let cd_len = u32::from_be_bytes(raw[cd_off + 4..cd_off + 8].try_into().unwrap()) as usize;
        assert_eq!(raw[cd_off + 39], 12, "sealed CodeDirectory must use 4 KiB pages");
        let cdhash = &sha256_hex(&raw[cd_off..cd_off + cd_len])[..40];
        assert_eq!(entry.get("cdhash"), Some(&Json::Str(cdhash.to_owned())));
        let hash_off = u32::from_be_bytes(raw[cd_off + 16..cd_off + 20].try_into().unwrap()) as usize;
        let slots = u32::from_be_bytes(raw[cd_off + 28..cd_off + 32].try_into().unwrap()) as usize;
        assert_eq!(slots, limit.div_ceil(PAGE));
        for p in 0..slots {
            let start = p * PAGE;
            let end = (start + PAGE).min(limit);
            let expected = sha256(&raw[start..end]);
            let actual = &raw[cd_off + hash_off + 32 * p..cd_off + hash_off + 32 * (p + 1)];
            assert_eq!(actual, expected.as_slice(), "4K page hash mismatch at page {p}");
        }
    }

    // 3. cache-soft-links (run against cut cache where candidate headers remain readable)
    let sl = Command::new(sosetta_bin())
        .args([
            "cache-soft-links",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sl.status.success(), "cache-soft-links failed: {}", String::from_utf8_lossy(&sl.stderr));
    let sl_json = Json::parse(&String::from_utf8(sl.stdout).unwrap()).unwrap();
    let Some(Json::List(cands)) = sl_json.get("candidates") else { panic!("missing candidates") };
    let names: Vec<&str> = cands
        .iter()
        .filter_map(|c| match c.get("image") {
            Some(Json::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        names.contains(&"/System/Library/Frameworks/Soft.framework/Versions/A/Soft"),
        "expected Soft.framework resolved via short alias, got {names:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_cut_report_sizes_reports_images_segments_and_waste() {
    let dir = temp_dir("sizes");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sizes_json_path = dir.join("sizes.json");

    build_synthetic_cache(&cache_dir, &prog_path, false);

    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--report-sizes",
            "--report-sizes-json",
            sizes_json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut --report-sizes failed: {}", String::from_utf8_lossy(&cut.stderr));

    // Stderr must include human-readable size breakdown.
    let stderr = String::from_utf8_lossy(&cut.stderr);
    assert!(stderr.contains("sosetta cache-cut size breakdown"), "missing stderr header: {stderr}");
    assert!(stderr.contains("by segment"), "missing segment section: {stderr}");
    assert!(stderr.contains("largest images"), "missing largest images section: {stderr}");

    // Stdout remains valid JSON and carries the embedded size_report.
    let stdout_json = Json::parse(&String::from_utf8(cut.stdout).unwrap()).unwrap();
    let file_json = Json::parse(&fs::read_to_string(&sizes_json_path).unwrap()).unwrap();
    assert_eq!(stdout_json.get("size_report"), Some(&file_json));
    assert_eq!(file_json.get("schema"), Some(&Json::Str("sosetta-cache-cut-sizes-v1".into())));

    let int = |obj: &Json, key: &str| -> u64 {
        match obj.get(key) {
            Some(Json::Int(v)) => (*v).try_into().unwrap(),
            other => panic!("expected uint for {key}, got {other:?}"),
        }
    };
    assert!(int(&file_json, "total_logical_bytes") > 0);
    assert!(int(&file_json, "total_punched_bytes") > 0);
    assert!(int(&file_json, "kept_segment_bytes") > 0);
    assert_eq!(int(&file_json, "kept_image_count"), 4);
    assert_eq!(int(&file_json, "delayed_image_count"), 1);
    assert!(file_json.get("unaligned_drop_waste_bytes").is_some());
    assert!(file_json.get("padding_and_unmapped_bytes").is_some());

    let Some(Json::List(by_seg)) = file_json.get("by_segment") else { panic!("missing by_segment") };
    assert!(!by_seg.is_empty());
    let Some(Json::List(images)) = file_json.get("images") else { panic!("missing images") };
    assert_eq!(images.len(), 5);
    // Verify descending total_bytes ranking.
    let mut prev = u64::MAX;
    for row in images {
        let total = int(row, "total_bytes");
        assert!(total <= prev, "images not sorted descending by total_bytes");
        prev = total;
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_seal_parallel_threads_matches_single_threaded_bit_for_bit() {
    let dir = temp_dir("seal-threads");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sealed_1_dir = dir.join("sealed-t1");
    let sealed_4_dir = dir.join("sealed-t4");
    let seal_1_json = dir.join("seal-t1.json");
    let seal_4_json = dir.join("seal-t4.json");

    build_synthetic_cache(&cache_dir, &prog_path, false);

    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut failed: {}", String::from_utf8_lossy(&cut.stderr));

    let seal1 = Command::new(sosetta_bin())
        .args([
            "cache-seal",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--output",
            sealed_1_dir.to_str().unwrap(),
            "--report",
            seal_1_json.to_str().unwrap(),
            "--threads",
            "1",
        ])
        .output()
        .unwrap();
    assert!(seal1.status.success(), "cache-seal --threads 1 failed: {}", String::from_utf8_lossy(&seal1.stderr));

    let seal4 = Command::new(sosetta_bin())
        .args([
            "cache-seal",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--output",
            sealed_4_dir.to_str().unwrap(),
            "--report",
            seal_4_json.to_str().unwrap(),
            "--threads",
            "4",
        ])
        .output()
        .unwrap();
    assert!(seal4.status.success(), "cache-seal --threads 4 failed: {}", String::from_utf8_lossy(&seal4.stderr));

    assert_eq!(seal1.stdout, seal4.stdout, "cache-seal stdout summary differed between --threads 1 and 4");
    assert_eq!(
        fs::read(&seal_1_json).unwrap(),
        fs::read(&seal_4_json).unwrap(),
        "seal.json differed between --threads 1 and --threads 4"
    );

    for name in [MAIN, SUB1] {
        let bytes1 = fs::read(sealed_1_dir.join(name)).unwrap();
        let bytes4 = fs::read(sealed_4_dir.join(name)).unwrap();
        assert_eq!(bytes1, bytes4, "sealed output file {name} differed between --threads 1 and --threads 4");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_seal_rejects_zero_threads() {
    let dir = temp_dir("seal-threads-zero");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sealed_dir = dir.join("sealed");
    let seal_json = dir.join("seal.json");

    build_synthetic_cache(&cache_dir, &prog_path, false);

    let seal0 = Command::new(sosetta_bin())
        .args([
            "cache-seal",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--output",
            sealed_dir.to_str().unwrap(),
            "--report",
            seal_json.to_str().unwrap(),
            "--threads",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!seal0.status.success(), "cache-seal --threads 0 must fail");
    let stderr = String::from_utf8_lossy(&seal0.stderr);
    assert!(
        stderr.contains("invalid --threads value"),
        "unexpected stderr for --threads 0: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_cut_report_sizes_attributes_roots_chains_and_without_lazy_savings() {
    let dir = temp_dir("sizes-attribution");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sizes_json_path = dir.join("sizes.json");

    build_synthetic_cache(&cache_dir, &prog_path, false);

    let soft_path = "/System/Library/Frameworks/Soft.framework/Versions/A/Soft";
    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--image",
            soft_path,
            "--plan",
            plan_path.to_str().unwrap(),
            "--report-sizes",
            "--report-sizes-json",
            sizes_json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut attribution failed: {}", String::from_utf8_lossy(&cut.stderr));

    let plan_json = Json::parse(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    assert_eq!(
        plan_json.get("schema"),
        Some(&Json::Str("route-a-trimmed-dyld-cache-plan-v1".into()))
    );

    let stderr = String::from_utf8_lossy(&cut.stderr);
    assert!(stderr.contains("kept vs delayed"), "missing kept vs delayed section: {stderr}");
    assert!(stderr.contains("root retention attribution"), "missing root attribution section: {stderr}");
    assert!(stderr.contains("--without-lazy candidates"), "missing --without-lazy hints section: {stderr}");

    let file_json = Json::parse(&fs::read_to_string(&sizes_json_path).unwrap()).unwrap();
    let int = |obj: &Json, key: &str| -> u64 {
        match obj.get(key) {
            Some(Json::Int(v)) => (*v).try_into().unwrap(),
            other => panic!("expected uint for {key}, got {other:?}"),
        }
    };

    let role_bd = file_json.get("role_breakdown").expect("missing role_breakdown");
    let kept_bd = role_bd.get("kept").expect("missing role_breakdown.kept");
    let delayed_bd = role_bd.get("delayed").expect("missing role_breakdown.delayed");
    assert_eq!(int(kept_bd, "image_count"), 5);
    assert_eq!(int(delayed_bd, "image_count"), 1);
    assert!(int(kept_bd, "segment_bytes") > 0);
    assert!(int(delayed_bd, "total_bytes") > 0);

    let Some(Json::List(by_root)) = file_json.get("by_root") else { panic!("missing by_root") };
    let soft_root_label = format!("image:{soft_path}");
    let prog_root_label = format!("program:{}", prog_path.display());
    let soft_root = by_root
        .iter()
        .find(|r| r.get("root") == Some(&Json::Str(soft_root_label.clone())))
        .expect("missing Soft.framework image root in by_root");
    assert_eq!(soft_root.get("kind"), Some(&Json::Str("image".into())));
    assert_eq!(int(soft_root, "exclusive_image_count"), 1);
    assert!(int(soft_root, "exclusive_bytes") > 0);

    let prog_root = by_root
        .iter()
        .find(|r| r.get("root") == Some(&Json::Str(prog_root_label.clone())))
        .expect("missing program root in by_root");
    assert_eq!(prog_root.get("kind"), Some(&Json::Str("program".into())));
    assert!(int(prog_root, "exclusive_image_count") >= 4);
    assert!(int(prog_root, "exclusive_bytes") > 0);

    let Some(Json::List(images)) = file_json.get("images") else { panic!("missing images") };
    let soft_img = images
        .iter()
        .find(|r| r.get("path") == Some(&Json::Str(soft_path.into())))
        .expect("missing Soft.framework in images");
    assert_eq!(int(soft_img, "retained_by_count"), 1);
    assert_eq!(
        soft_img.get("shortest_chain"),
        Some(&Json::List(vec![Json::Str(soft_root_label.clone()), Json::Str(soft_path.into())]))
    );

    let hints = file_json.get("optimization_hints").expect("missing optimization_hints");
    let Some(Json::List(lazy_cands)) = hints.get("without_lazy_candidates") else {
        panic!("missing without_lazy_candidates");
    };
    assert!(
        lazy_cands.iter().any(|c| {
            c.get("library") == Some(&Json::Str("/usr/lib/liblazy.dylib".into()))
                && int(c, "reclaimable_images") >= 1
                && int(c, "reclaimable_bytes") > 0
        }),
        "expected /usr/lib/liblazy.dylib in without_lazy_candidates, got {lazy_cands:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_cut_without_lazy_counts_demoted_image_savings() {
    let dir = temp_dir("sizes-demote");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sizes_json_path = dir.join("sizes.json");

    // liblazy is reachable through BOTH a lazy edge and a delayed edge, so the
    // --without-lazy counterfactual demotes it (kept -> delayed) instead of
    // dropping it; its savings must still be reported.
    build_synthetic_cache(&cache_dir, &prog_path, true);

    let soft_path = "/System/Library/Frameworks/Soft.framework/Versions/A/Soft";
    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--image",
            soft_path,
            "--plan",
            plan_path.to_str().unwrap(),
            "--report-sizes",
            "--report-sizes-json",
            sizes_json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut demote test failed: {}", String::from_utf8_lossy(&cut.stderr));

    let file_json = Json::parse(&fs::read_to_string(&sizes_json_path).unwrap()).unwrap();
    let int = |obj: &Json, key: &str| -> u64 {
        match obj.get(key) {
            Some(Json::Int(v)) => (*v).try_into().unwrap(),
            other => panic!("expected uint for {key}, got {other:?}"),
        }
    };

    let hints = file_json.get("optimization_hints").expect("missing optimization_hints");
    let Some(Json::List(lazy_cands)) = hints.get("without_lazy_candidates") else {
        panic!("missing without_lazy_candidates");
    };
    let liblazy = lazy_cands
        .iter()
        .find(|c| c.get("library") == Some(&Json::Str("/usr/lib/liblazy.dylib".into())))
        .expect("/usr/lib/liblazy.dylib missing from without_lazy_candidates");
    // Demoted, not dropped: no image leaves the cache.
    assert_eq!(int(liblazy, "reclaimable_images"), 0);
    assert_eq!(int(liblazy, "demoted_to_delayed_images"), 1);
    // __TEXT payload past the page-aligned image header (0x4000 - 0x1000) plus
    // the dropped linkedit ranges: symtab (16*128), strtab (0x800), dysymtab
    // (4*1024).
    assert_eq!(int(liblazy, "reclaimable_bytes"), 0x3000 + 2048 + 2048 + 4096);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cache_cut_without_lazy_reports_exact_dropped_image_savings() {
    let dir = temp_dir("sizes-drop");
    let cache_dir = dir.join("cache");
    let prog_path = dir.join("prog");
    let plan_path = dir.join("plan.json");
    let sizes_json_path = dir.join("sizes.json");

    // liblazy is reachable only through a lazy edge, so the --without-lazy
    // counterfactual drops it entirely; the hint must report the exact bytes
    // the cut would reclaim, not the full image size.
    build_synthetic_cache(&cache_dir, &prog_path, false);

    let soft_path = "/System/Library/Frameworks/Soft.framework/Versions/A/Soft";
    let cut = Command::new(sosetta_bin())
        .args([
            "cache-cut",
            "--cache",
            cache_dir.to_str().unwrap(),
            "--program",
            prog_path.to_str().unwrap(),
            "--image",
            soft_path,
            "--plan",
            plan_path.to_str().unwrap(),
            "--report-sizes",
            "--report-sizes-json",
            sizes_json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cut.status.success(), "cache-cut drop test failed: {}", String::from_utf8_lossy(&cut.stderr));

    let file_json = Json::parse(&fs::read_to_string(&sizes_json_path).unwrap()).unwrap();
    let int = |obj: &Json, key: &str| -> u64 {
        match obj.get(key) {
            Some(Json::Int(v)) => (*v).try_into().unwrap(),
            other => panic!("expected uint for {key}, got {other:?}"),
        }
    };

    let hints = file_json.get("optimization_hints").expect("missing optimization_hints");
    let Some(Json::List(lazy_cands)) = hints.get("without_lazy_candidates") else {
        panic!("missing without_lazy_candidates");
    };
    let liblazy = lazy_cands
        .iter()
        .find(|c| c.get("library") == Some(&Json::Str("/usr/lib/liblazy.dylib".into())))
        .expect("/usr/lib/liblazy.dylib missing from without_lazy_candidates");
    // Dropped entirely: exactly one image leaves the cache, none demoted.
    assert_eq!(int(liblazy, "reclaimable_images"), 1);
    assert_eq!(int(liblazy, "demoted_to_delayed_images"), 0);
    let Some(Json::List(paths)) = liblazy.get("dropped_paths") else {
        panic!("missing dropped_paths");
    };
    assert!(paths.iter().any(|p| p == &Json::Str("/usr/lib/liblazy.dylib".into())));
    // Exact reclaim: __TEXT payload past the page-aligned image header
    // (0x4000 - 0x1000), the whole __DATA segment (0x4000), and the __LINKEDIT
    // ranges that stop being retained: exports trie (0x1000), symtab (16*128),
    // strtab (0x800) and dysymtab (4*1024). The old hint charged the retained
    // image-header page and full segment sizes while missing the reclaimed
    // linkedit (reported 0x8000, actual counterfactual punch 0xa000).
    assert_eq!(
        int(liblazy, "reclaimable_bytes"),
        0x3000 + 0x4000 + 0x1000 + 2048 + 2048 + 4096
    );

    let _ = fs::remove_dir_all(&dir);
}
