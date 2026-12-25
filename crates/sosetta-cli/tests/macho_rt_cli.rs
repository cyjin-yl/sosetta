// SPDX-License-Identifier: AGPL-3.0-only
//! Integration tests for `sosetta build-macho-rt` (`--inspect-object`,
//! `--pack-archive`) and path discovery subcommands (`targets-path`,
//! `include-dir`, `paths`).

use sosetta_core::json::Json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sosetta-macho-rt-it-{name}-{}-{}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sosetta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sosetta")
}

/// Independent decoder for BSD extended-name archives + `__.SYMDEF SORTED`.
fn read_darwin_archive(raw: &[u8]) -> (BTreeMap<usize, (Vec<u8>, Vec<u8>)>, Vec<(Vec<u8>, u32)>) {
    assert_eq!(&raw[..8], b"!<arch>\n", "not an ar archive");
    let mut members = BTreeMap::new();
    let mut cursor = 8usize;
    while cursor < raw.len() {
        let header = &raw[cursor..cursor + 60];
        assert_eq!(&header[58..60], b"`\n", "invalid ar header");
        let size: usize = std::str::from_utf8(&header[48..58])
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let name_field = std::str::from_utf8(&header[..16]).unwrap().trim_end();
        assert!(name_field.starts_with("#1/"), "not BSD extended name");
        let name_len: usize = name_field[3..].parse().unwrap();
        let body = &raw[cursor + 60..cursor + 60 + size];
        let mut name = body[..name_len].to_vec();
        while name.last() == Some(&0) {
            name.pop();
        }
        members.insert(cursor, (name, body[name_len..].to_vec()));
        cursor += 60 + size + (size % 2);
    }
    assert_eq!(cursor, raw.len(), "archive size mismatch");
    let (symdef_name, index) = &members[&8];
    assert_eq!(symdef_name, b"__.SYMDEF SORTED");
    let count_bytes = u32::from_le_bytes(index[0..4].try_into().unwrap()) as usize;
    let strings_size = u32::from_le_bytes(index[4 + count_bytes..8 + count_bytes].try_into().unwrap()) as usize;
    let strings = &index[8 + count_bytes..8 + count_bytes + strings_size];
    let mut symbols = Vec::new();
    let mut off = 4;
    while off < 4 + count_bytes {
        let str_off = u32::from_le_bytes(index[off..off + 4].try_into().unwrap()) as usize;
        let mem_off = u32::from_le_bytes(index[off + 4..off + 8].try_into().unwrap());
        let end = strings[str_off..].iter().position(|&b| b == 0).unwrap();
        symbols.push((strings[str_off..str_off + end].to_vec(), mem_off));
        off += 8;
    }
    (members, symbols)
}

fn synthetic_macho_obj(words: &[u32], defined: &[&str], undef: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    let seg_cmdsize = 72u32 + 80u32;
    let symtab_cmdsize = 24u32;
    let sizeofcmds = seg_cmdsize + symtab_cmdsize;
    let text_off = 32usize + sizeofcmds as usize;
    let text_size = words.len() * 4;
    let symoff = text_off + text_size;
    let nsyms = defined.len() + undef.len();
    let stroff = symoff + nsyms * 16;

    for w in [0xFEED_FACFu32, 0x0100_000C, 0, 1, 2, sizeofcmds, 0, 0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&0x19u32.to_le_bytes());
    out.extend_from_slice(&seg_cmdsize.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    for q in [0u64, text_size as u64, text_off as u64, text_size as u64] {
        out.extend_from_slice(&q.to_le_bytes());
    }
    for w in [7u32, 5, 1, 0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut sect = [0u8; 80];
    sect[..6].copy_from_slice(b"__text");
    sect[16..22].copy_from_slice(b"__TEXT");
    sect[40..48].copy_from_slice(&(text_size as u64).to_le_bytes());
    sect[48..52].copy_from_slice(&(text_off as u32).to_le_bytes());
    sect[64..68].copy_from_slice(&0x8000_0400u32.to_le_bytes());
    out.extend_from_slice(&sect);

    let mut strtab = vec![0u8];
    let mut nlists = Vec::new();
    for sym in defined {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(sym.as_bytes());
        strtab.push(0);
        nlists.push((strx, 0x0Fu8));
    }
    for sym in undef {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(sym.as_bytes());
        strtab.push(0);
        nlists.push((strx, 0x01u8));
    }
    for w in [0x02u32, symtab_cmdsize, symoff as u32, nsyms as u32, stroff as u32, strtab.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for (strx, n_type) in nlists {
        out.extend_from_slice(&strx.to_le_bytes());
        out.push(n_type);
        out.push(1);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    out
}

#[test]
fn discovery_subcommands_return_existing_targets_and_include_paths() {
    let tp = Command::new(sosetta_bin()).arg("targets-path").output().unwrap();
    assert!(tp.status.success(), "{}", String::from_utf8_lossy(&tp.stderr));
    let targets_path = PathBuf::from(String::from_utf8(tp.stdout).unwrap().trim());
    assert!(targets_path.is_file(), "targets-path missing: {}", targets_path.display());

    let id = Command::new(sosetta_bin()).arg("include-dir").output().unwrap();
    assert!(id.status.success(), "{}", String::from_utf8_lossy(&id.stderr));
    let include_dir = PathBuf::from(String::from_utf8(id.stdout).unwrap().trim());
    assert!(include_dir.join("sosetta_rt_ffi.h").is_file());
    assert!(include_dir.join("sosetta_rt_emulate.h").is_file());
    assert!(include_dir.join("sosetta_rt_jit.h").is_file());

    let pj = Command::new(sosetta_bin()).arg("paths").output().unwrap();
    assert!(pj.status.success(), "{}", String::from_utf8_lossy(&pj.stderr));
    let parsed = Json::parse(&String::from_utf8(pj.stdout).unwrap()).unwrap();
    assert_eq!(parsed.get("schema"), Some(&Json::Str("sosetta-paths-v1".into())));
    assert_eq!(
        parsed.get("targets_path"),
        Some(&Json::Str(targets_path.to_string_lossy().into_owned()))
    );
    assert_eq!(
        parsed.get("include_dir"),
        Some(&Json::Str(include_dir.to_string_lossy().into_owned()))
    );
}

#[test]
fn build_macho_rt_inspect_object_reports_symbols_and_fp_leaks() {
    let dir = temp_dir("inspect");
    let clean_obj = dir.join("clean.o");
    fs::write(
        &clean_obj,
        synthetic_macho_obj(&[0xD65F_03C0, 0x9100_03FD], &["_sosetta_rt_emulate_rs"], &["_memcpy"]),
    )
    .unwrap();

    let out = Command::new(sosetta_bin())
        .args(["build-macho-rt", "--inspect-object", clean_obj.to_str().unwrap(), "--name", "sosetta_rt.o"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let info = Json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
    assert_eq!(info.get("name"), Some(&Json::Str("sosetta_rt.o".into())));
    assert_eq!(info.get("instruction_count"), Some(&Json::Int(2)));
    assert_eq!(info.get("fp_simd_instruction_count"), Some(&Json::Int(0)));

    let leaky_obj = dir.join("leaky.o");
    fs::write(&leaky_obj, synthetic_macho_obj(&[0x1E60_2800], &["_bad"], &[])).unwrap();
    let out2 = Command::new(sosetta_bin())
        .args(["build-macho-rt", "--inspect-object", leaky_obj.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let info2 = Json::parse(&String::from_utf8(out2.stdout).unwrap()).unwrap();
    assert_eq!(info2.get("fp_simd_instruction_count"), Some(&Json::Int(1)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn build_macho_rt_pack_archive_resolves_interleaved_symbols_via_binary_search() {
    let dir = temp_dir("pack");
    let rt_path = dir.join("rt.bin");
    let core_path = dir.join("core.bin");
    fs::write(&rt_path, b"runtime-object\0").unwrap();
    fs::write(&core_path, b"core-object").unwrap();

    let a1 = dir.join("first.a");
    let a2 = dir.join("second.a");

    let run = |out_path: &Path, rt_syms: &str, core_syms: &str| {
        let res = Command::new(sosetta_bin())
            .args([
                "build-macho-rt",
                "--pack-archive",
                out_path.to_str().unwrap(),
                "--raw-member",
                &format!("sosetta_rt.o={}:{rt_syms}", rt_path.display()),
                "--raw-member",
                &format!("sosetta_core.o={}:{core_syms}", core_path.display()),
            ])
            .output()
            .unwrap();
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    };

    run(&a1, "_z_runtime,_m_runtime,_sosetta_rt_emulate_rs", "_b_core,_a_core,_n_core");
    run(&a2, "_sosetta_rt_emulate_rs,_m_runtime,_z_runtime", "_n_core,_a_core,_b_core");

    let raw1 = fs::read(&a1).unwrap();
    let raw2 = fs::read(&a2).unwrap();
    assert_eq!(raw1, raw2, "archive packing must be independent of symbol order");

    let (members, symbols) = read_darwin_archive(&raw1);
    assert_eq!(symbols.len(), 6);
    let keys: Vec<&[u8]> = symbols.iter().map(|(k, _)| k.as_slice()).collect();
    for (member_name, payload, syms) in [
        (&b"sosetta_rt.o"[..], &b"runtime-object\0"[..], &["_z_runtime", "_m_runtime", "_sosetta_rt_emulate_rs"][..]),
        (&b"sosetta_core.o"[..], &b"core-object"[..], &["_b_core", "_a_core", "_n_core"][..]),
    ] {
        for sym in syms {
            let idx = keys.binary_search(&sym.as_bytes()).expect("ranlib binary search failed");
            let mem_off = symbols[idx].1 as usize;
            assert_eq!(members[&mem_off], (member_name.to_vec(), payload.to_vec()));
        }
    }

    // Empty symbol list archive
    let a_empty = dir.join("empty.a");
    run(&a_empty, "", "");
    let (em_members, em_syms) = read_darwin_archive(&fs::read(&a_empty).unwrap());
    assert!(em_syms.is_empty());
    let vals: Vec<_> = em_members.values().skip(1).cloned().collect();
    assert_eq!(
        vals,
        vec![
            (b"sosetta_rt.o".to_vec(), b"runtime-object\0".to_vec()),
            (b"sosetta_core.o".to_vec(), b"core-object".to_vec()),
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}
