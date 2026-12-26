// SPDX-License-Identifier: AGPL-3.0-only
//! Pure-Rust deterministic zero-FP Mach-O `libsosetta_rt.a` builder, object
//! auditor, Darwin `__.SYMDEF SORTED` static archive packer, and Sosetta asset
//! path discovery (`targets-path`, `include-dir`, `paths`).
//!
//! Pure-Rust replacement for `UniXNU-tb371fc/scripts/sosetta_runtime/build_macho_rt.py`,
//! with zero external crate dependencies.

use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const ALLOWED_EXTERNAL_UNDEFS: &[&str] = &["_bzero", "_memcpy", "_memset"];
pub const REQUIRED_EXPORTS: &[&str] = &[
    "_sosetta_rt_emulate_rs",
    "_sosetta_rt_emulate_int_only_rs",
    "_sosetta_rt_emulate_align_rs",
    "_sosetta_rt_emulate_align_int_only_rs",
    "_sosetta_jit_init_rs",
    "_sosetta_jit_prewarm_helpers_rs",
    "_sosetta_jit_warmup_page_rs",
    "_sosetta_jit_warmup_page_policy_rs",
    "_sosetta_jit_handle_sigill_rs",
    "_sosetta_jit_handle_sigbus_rs",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FpLeak {
    pub section: String,
    pub offset: u64,
    pub word: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachoObjectInfo {
    pub name: String,
    pub bytes: usize,
    pub sha256: String,
    pub instruction_count: usize,
    pub fp_simd_leaks: Vec<FpLeak>,
    pub defined_external: Vec<String>,
    pub undefined_external: Vec<String>,
}

impl MachoObjectInfo {
    pub fn to_json(&self) -> Json {
        let leaks = Json::List(
            self.fp_simd_leaks
                .iter()
                .map(|leak| {
                    Json::object()
                        .with("section", leak.section.as_str())
                        .with("offset", format!("{:#x}", leak.offset))
                        .with("word", format!("{:#010x}", leak.word))
                })
                .collect(),
        );
        Json::object()
            .with("name", self.name.as_str())
            .with("bytes", self.bytes)
            .with("sha256", self.sha256.as_str())
            .with("instruction_count", self.instruction_count)
            .with("fp_simd_instruction_count", self.fp_simd_leaks.len())
            .with("fp_simd_leaks", leaks)
            .with(
                "defined_external",
                Json::List(self.defined_external.iter().cloned().map(Json::from).collect()),
            )
            .with(
                "undefined_external",
                Json::List(self.undefined_external.iter().cloned().map(Json::from).collect()),
            )
    }
}

/// Detect AArch64 FP/AdvSIMD data-processing, load/store, and FPCR/FPSR system instructions.
pub fn is_aarch64_fp_simd(word: u32) -> bool {
    let fp_dp = matches!((word >> 25) & 0xF, 0x7 | 0xF);
    let fp_ls = (((word & 0x0A00_0000) == 0x0800_0000)
        || ((word & 0x3B00_0000) == 0x1800_0000))
        && (((word >> 26) & 1) == 1);
    let fp_sys = (word & 0xFFDF_FF00) == 0xD51B_4400;
    fp_dp || fp_ls || fp_sys
}

fn le_u32(data: &[u8], at: usize) -> Result<u32, String> {
    let raw: [u8; 4] = data
        .get(at..at + 4)
        .ok_or_else(|| format!("truncated Mach-O u32 at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(raw))
}

fn le_u64(data: &[u8], at: usize) -> Result<u64, String> {
    let raw: [u8; 8] = data
        .get(at..at + 8)
        .ok_or_else(|| format!("truncated Mach-O u64 at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(raw))
}

fn cstr_ascii(slice: &[u8]) -> Result<String, String> {
    let raw = slice.split(|&b| b == 0).next().unwrap_or(slice);
    String::from_utf8(raw.to_vec()).map_err(|_| "non-UTF-8 string in Mach-O object".to_owned())
}

/// Audit a plain-arm64 Mach-O `MH_OBJECT` relocatable file for FP/SIMD leaks and external symbols.
pub fn inspect_macho_object(name: &str, data: &[u8]) -> Result<MachoObjectInfo, String> {
    if data.len() < 32 {
        return Err(format!("{name}: truncated Mach-O object"));
    }
    let magic = le_u32(data, 0)?;
    let cpu = le_u32(data, 4)?;
    let subtype = le_u32(data, 8)?;
    let filetype = le_u32(data, 12)?;
    let ncmds = le_u32(data, 16)? as usize;
    if (magic, cpu, subtype, filetype) != (0xFEED_FACF, 0x0100_000C, 0, 1) {
        return Err(format!(
            "{name}: expected ordinary arm64 MH_OBJECT (0xfeedfacf, 0x100000c, 0, 1), \
             got ({magic:#x}, {cpu:#x}, {subtype}, {filetype})"
        ));
    }

    let mut cur = 32usize;
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut exec_sections: Vec<(String, String, usize, usize)> = Vec::new();

    for _ in 0..ncmds {
        let cmd = le_u32(data, cur)?;
        let cmdsize = le_u32(data, cur + 4)? as usize;
        if cmdsize < 8 || cur.checked_add(cmdsize).is_none_or(|end| end > data.len()) {
            return Err(format!("{name}: invalid load command size {cmdsize} at {cur:#x}"));
        }
        if cmd == 0x19 {
            // LC_SEGMENT_64
            let nsects = le_u32(data, cur + 64)? as usize;
            for idx in 0..nsects {
                let so = cur + 72 + idx * 80;
                if so + 80 > cur + cmdsize {
                    return Err(format!("{name}: section header {idx} exceeds LC_SEGMENT_64"));
                }
                let sectname = cstr_ascii(&data[so..so + 16])?;
                let segname = cstr_ascii(&data[so + 16..so + 32])?;
                let size = usize::try_from(le_u64(data, so + 40)?)
                    .map_err(|_| format!("{name}: section size overflows usize"))?;
                let offset = le_u32(data, so + 48)? as usize;
                let sflags = le_u32(data, so + 64)?;
                if sflags & 0x8000_0400 != 0 {
                    exec_sections.push((segname, sectname, offset, size));
                }
            }
        } else if cmd == 0x02 {
            // LC_SYMTAB
            symoff = le_u32(data, cur + 8)? as usize;
            nsyms = le_u32(data, cur + 12)? as usize;
            stroff = le_u32(data, cur + 16)? as usize;
        }
        cur += cmdsize;
    }

    let mut insn_count = 0usize;
    let mut fp_leaks = Vec::new();
    for (segname, sectname, offset, size) in exec_sections {
        if offset.checked_add(size).is_none_or(|end| end > data.len()) {
            return Err(format!(
                "{name}: executable section {segname},{sectname} exceeds object bounds"
            ));
        }
        let mut off = 0usize;
        while off + 4 <= size {
            let w = le_u32(data, offset + off)?;
            insn_count += 1;
            if is_aarch64_fp_simd(w) {
                fp_leaks.push(FpLeak {
                    section: format!("{segname},{sectname}"),
                    offset: off as u64,
                    word: w,
                });
            }
            off += 4;
        }
    }

    let mut defined_ext = Vec::new();
    let mut undef_ext = Vec::new();
    for idx in 0..nsyms {
        let entry = symoff
            .checked_add(idx * 16)
            .ok_or_else(|| format!("{name}: symtab offset overflow"))?;
        if entry + 16 > data.len() {
            return Err(format!("{name}: symtab entry {idx} exceeds object bounds"));
        }
        let n_strx = le_u32(data, entry)? as usize;
        let n_type = data[entry + 4];
        let str_start = stroff
            .checked_add(n_strx)
            .ok_or_else(|| format!("{name}: strtab offset overflow"))?;
        let tail = data
            .get(str_start..)
            .ok_or_else(|| format!("{name}: symbol string offset {str_start:#x} out of bounds"))?;
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| format!("{name}: unterminated symbol string at {str_start:#x}"))?;
        let sym = std::str::from_utf8(&tail[..end])
            .map_err(|_| format!("{name}: non-UTF-8 symbol name"))?
            .to_owned();
        if n_type & 0x01 != 0 {
            if (n_type & 0x0E) == 0x00 {
                // An external N_UNDF with a nonzero n_value is a common or
                // tentative definition (e.g. `int global_value;` compiled
                // with -fcommon, where n_value carries the alignment);
                // only n_value == 0 is a true undefined reference.
                let n_value = le_u64(data, entry + 8)?;
                if n_value != 0 {
                    defined_ext.push(sym);
                } else {
                    undef_ext.push(sym);
                }
            } else {
                defined_ext.push(sym);
            }
        }
    }

    defined_ext.sort();
    undef_ext.sort();
    Ok(MachoObjectInfo {
        name: name.to_owned(),
        bytes: data.len(),
        sha256: sha256_hex(data),
        instruction_count: insn_count,
        fp_simd_leaks: fp_leaks,
        defined_external: defined_ext,
        undefined_external: undef_ext,
    })
}

fn bsd_member(name: &str, payload: &[u8]) -> Result<Vec<u8>, String> {
    if !name.is_ascii() {
        return Err(format!("BSD archive member name must be ASCII: {name}"));
    }
    let name_bytes = name.as_bytes();
    let pad_len = (8 - ((60 + name_bytes.len()) % 8)) % 8;
    let ext_len = name_bytes.len() + pad_len;
    let logical_size = ext_len + payload.len();
    let hdr = format!(
        "#1/{:<13}{:<12}{:<6}{:<6}{:<8o}{:<10}`\n",
        ext_len, 0, 0, 0, 0o100644, logical_size
    );
    debug_assert_eq!(hdr.len(), 60);
    let mut out = Vec::with_capacity(60 + logical_size + (logical_size & 1));
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(name_bytes);
    out.resize(60 + ext_len, 0);
    out.extend_from_slice(payload);
    if logical_size & 1 != 0 {
        out.push(b'\n');
    }
    Ok(out)
}

/// Pack a deterministic BSD/Darwin archive with globally UTF-8-sorted `__.SYMDEF SORTED` ranlib index.
pub fn build_darwin_archive(members: &[(&str, &[u8], &[String])]) -> Result<Vec<u8>, String> {
    let mut encoded_members = Vec::with_capacity(members.len());
    for &(name, raw, _) in members {
        encoded_members.push(bsd_member(name, raw)?);
    }

    let mut sym_entries: Vec<(&str, usize)> = Vec::new();
    for (member_idx, &(_, _, defs)) in members.iter().enumerate() {
        for sym in defs {
            sym_entries.push((sym.as_str(), member_idx));
        }
    }
    // `__.SYMDEF SORTED` promises one strcmp-ordered index across the entire
    // archive. Sorting each member separately would break binary search in ld.
    sym_entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()).then(a.1.cmp(&b.1)));

    let mut strtab = Vec::new();
    let mut sym_str_offsets: Vec<(u32, usize)> = Vec::with_capacity(sym_entries.len());
    for (sym, member_idx) in sym_entries {
        let strx = u32::try_from(strtab.len()).map_err(|_| "archive strtab overflows u32")?;
        sym_str_offsets.push((strx, member_idx));
        strtab.extend_from_slice(sym.as_bytes());
        strtab.push(0);
    }
    while strtab.len() % 4 != 0 {
        strtab.push(0);
    }

    let ranlib_bytes_len = u32::try_from(sym_str_offsets.len() * 8)
        .map_err(|_| "archive ranlib table overflows u32")?;
    let strtab_len = u32::try_from(strtab.len()).map_err(|_| "archive strtab overflows u32")?;

    let mut dummy_payload = Vec::with_capacity(8 + ranlib_bytes_len as usize + strtab.len());
    dummy_payload.extend_from_slice(&ranlib_bytes_len.to_le_bytes());
    dummy_payload.resize(4 + ranlib_bytes_len as usize, 0);
    dummy_payload.extend_from_slice(&strtab_len.to_le_bytes());
    dummy_payload.extend_from_slice(&strtab);
    let symdef_member_size = bsd_member("__.SYMDEF SORTED", &dummy_payload)?.len();

    let mut offsets = Vec::with_capacity(encoded_members.len());
    let mut cursor = 8usize + symdef_member_size;
    for blob in &encoded_members {
        let off_u32 = u32::try_from(cursor).map_err(|_| "archive offset overflows u32")?;
        offsets.push(off_u32);
        cursor += blob.len();
    }

    let mut symdef_payload = Vec::with_capacity(8 + ranlib_bytes_len as usize + strtab.len());
    symdef_payload.extend_from_slice(&ranlib_bytes_len.to_le_bytes());
    for (strx, member_idx) in sym_str_offsets {
        symdef_payload.extend_from_slice(&strx.to_le_bytes());
        symdef_payload.extend_from_slice(&offsets[member_idx].to_le_bytes());
    }
    symdef_payload.extend_from_slice(&strtab_len.to_le_bytes());
    symdef_payload.extend_from_slice(&strtab);

    let symdef_member = bsd_member("__.SYMDEF SORTED", &symdef_payload)?;
    debug_assert_eq!(symdef_member.len(), symdef_member_size);

    let mut archive = Vec::with_capacity(cursor);
    archive.extend_from_slice(b"!<arch>\n");
    archive.extend_from_slice(&symdef_member);
    for blob in encoded_members {
        archive.extend_from_slice(&blob);
    }
    Ok(archive)
}

fn is_valid_sosetta_root(candidate: &Path) -> bool {
    candidate.join("Cargo.toml").is_file()
        && candidate.join("configs/sosetta-targets.json").is_file()
        && candidate.join("crates/sosetta-rt/include/sosetta_rt_ffi.h").is_file()
}

/// Resolve the standalone `cyjin-yl/sosetta` checkout root without hardcoding internal paths.
pub fn resolve_sosetta_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(dir) = explicit {
        let resolved = fs::canonicalize(dir)
            .map_err(|e| format!("invalid --sosetta-root {}: {e}", dir.display()))?;
        if is_valid_sosetta_root(&resolved) {
            return Ok(resolved);
        }
        return Err(format!(
            "--sosetta-root {} does not look like a cyjin-yl/sosetta checkout",
            resolved.display()
        ));
    }

    if let Some(env_root) = env::var_os("SOSETTA_ROOT").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_root);
        let resolved = fs::canonicalize(&path)
            .map_err(|e| format!("invalid SOSETTA_ROOT {}: {e}", path.display()))?;
        if is_valid_sosetta_root(&resolved) {
            return Ok(resolved);
        }
        return Err(format!(
            "SOSETTA_ROOT={} does not contain Cargo.toml, configs/sosetta-targets.json, and crates/sosetta-rt/include/sosetta_rt_ffi.h",
            resolved.display()
        ));
    }

    if let Ok(exe) = env::current_exe().and_then(fs::canonicalize) {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            if is_valid_sosetta_root(dir) {
                return Ok(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent) {
        if let Ok(resolved) = fs::canonicalize(workspace_root) {
            if is_valid_sosetta_root(&resolved) {
                return Ok(resolved);
            }
        }
    }

    Err("cannot locate cyjin-yl/sosetta root; set SOSETTA_ROOT or pass --sosetta-root <dir>".into())
}

fn parse_root_arg(command: &str, args: &[String]) -> Result<Option<PathBuf>, String> {
    let mut explicit = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--sosetta-root" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --sosetta-root".to_owned())?;
                explicit = Some(PathBuf::from(val));
            }
            other => return Err(format!("unknown {command} argument: {other}")),
        }
        i += 1;
    }
    Ok(explicit)
}

pub fn cmd_targets_path(args: &[String]) -> Result<i32, String> {
    let explicit = parse_root_arg("targets-path", args)?;
    let root = resolve_sosetta_root(explicit.as_deref())?;
    println!("{}", root.join("configs/sosetta-targets.json").display());
    Ok(0)
}

pub fn cmd_include_dir(args: &[String]) -> Result<i32, String> {
    let explicit = parse_root_arg("include-dir", args)?;
    let root = resolve_sosetta_root(explicit.as_deref())?;
    println!("{}", root.join("crates/sosetta-rt/include").display());
    Ok(0)
}

pub fn cmd_paths(args: &[String]) -> Result<i32, String> {
    let explicit = parse_root_arg("paths", args)?;
    let root = resolve_sosetta_root(explicit.as_deref())?;
    let targets_path = root.join("configs/sosetta-targets.json");
    let include_dir = root.join("crates/sosetta-rt/include");
    let out = Json::object()
        .with("schema", "sosetta-paths-v1")
        .with("version", env!("CARGO_PKG_VERSION"))
        .with("sosetta_root", root.to_string_lossy().into_owned())
        .with("targets_path", targets_path.to_string_lossy().into_owned())
        .with("include_dir", include_dir.to_string_lossy().into_owned())
        .with(
            "headers",
            Json::object()
                .with("emulate", include_dir.join("sosetta_rt_emulate.h").to_string_lossy().into_owned())
                .with("ffi", include_dir.join("sosetta_rt_ffi.h").to_string_lossy().into_owned())
                .with("jit", include_dir.join("sosetta_rt_jit.h").to_string_lossy().into_owned()),
        );
    println!("{}", out.pretty());
    Ok(0)
}

fn find_obj_files_recursive(dir: &Path, stem: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            find_obj_files_recursive(&path, stem, out);
        } else if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
            if fname.ends_with(".o") && fname.contains(stem) {
                out.push(path);
            }
        }
    }
}

fn compile_crate_obj(
    manifest_path: &Path,
    target_dir: &Path,
    jobs: usize,
    extra_args: &[&str],
    crate_name: &str,
) -> Result<PathBuf, String> {
    let rustflags = "-C target-feature=-fp-armv8 -C embed-bitcode=no -C panic=abort -C codegen-units=1 -C opt-level=2";
    let output = Command::new("cargo")
        .arg("rustc")
        .arg(format!("-j{jobs}"))
        .arg("--manifest-path")
        .arg(manifest_path)
        .arg("--config")
        .arg("profile.release.lto=false")
        .arg("--release")
        .arg("--target")
        .arg("aarch64-apple-ios")
        .arg("--message-format=json")
        .args(extra_args)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("RUSTFLAGS", rustflags)
        .output()
        .map_err(|e| format!("failed to run cargo rustc for {crate_name}: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprint!("{stderr}");
        return Err(format!(
            "cargo rustc failed for {crate_name} ({})",
            output.status
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let crate_underscored = crate_name.replace('-', "_");
    let mut found: Vec<PathBuf> = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(msg) = Json::parse(trimmed) else {
            continue;
        };
        if msg.get("reason") != Some(&Json::Str("compiler-artifact".into())) {
            continue;
        }
        let target_name = msg
            .get("target")
            .and_then(|t| t.get("name"))
            .and_then(|n| match n {
                Json::Str(s) => Some(s.as_str()),
                _ => None,
            });
        if target_name != Some(crate_name) && target_name != Some(crate_underscored.as_str()) {
            continue;
        }
        if let Some(Json::List(files)) = msg.get("filenames") {
            for item in files {
                if let Json::Str(f) = item {
                    let p = PathBuf::from(f);
                    if f.ends_with(".o") && p.is_file() {
                        found.push(p);
                    }
                }
            }
        }
    }

    if found.is_empty() {
        let rel_root = target_dir.join("aarch64-apple-ios/release");
        find_obj_files_recursive(&rel_root, &crate_underscored, &mut found);
        found.sort_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok());
    }
    found
        .pop()
        .ok_or_else(|| format!("no Mach-O .o artifact produced for {crate_name}"))
}

pub fn audit_and_pack_macho_rt(
    rt_raw: &[u8],
    core_raw: &[u8],
) -> Result<(Vec<u8>, Json), String> {
    let rt_info = inspect_macho_object("sosetta_rt.o", rt_raw)?;
    let core_info = inspect_macho_object("sosetta_core.o", core_raw)?;

    if !rt_info.fp_simd_leaks.is_empty() || !core_info.fp_simd_leaks.is_empty() {
        return Err(format!(
            "FP/SIMD instructions leaked into Mach-O objects: rt={} core={}",
            rt_info.fp_simd_leaks.len(),
            core_info.fp_simd_leaks.len()
        ));
    }

    let rt_defs: BTreeSet<&str> = rt_info.defined_external.iter().map(String::as_str).collect();
    let core_defs: BTreeSet<&str> = core_info.defined_external.iter().map(String::as_str).collect();
    let duplicate_defs: Vec<&str> = rt_defs.intersection(&core_defs).copied().collect();
    if !duplicate_defs.is_empty() {
        return Err(format!(
            "duplicate external definitions across archive members: {duplicate_defs:?}"
        ));
    }

    let defined_union: BTreeSet<&str> = rt_defs.union(&core_defs).copied().collect();
    let missing_exports: Vec<&str> = REQUIRED_EXPORTS
        .iter()
        .copied()
        .filter(|sym| !defined_union.contains(sym))
        .collect();
    if !missing_exports.is_empty() {
        return Err(format!("missing required C-ABI exports: {missing_exports:?}"));
    }

    let mut undef_union: BTreeSet<&str> = rt_info
        .undefined_external
        .iter()
        .chain(&core_info.undefined_external)
        .map(String::as_str)
        .collect();
    for sym in &defined_union {
        undef_union.remove(sym);
    }
    let external_undefs: Vec<String> = undef_union.into_iter().map(str::to_owned).collect();
    let allowed: BTreeSet<&str> = ALLOWED_EXTERNAL_UNDEFS.iter().copied().collect();
    let disallowed_undefs: Vec<&str> = external_undefs
        .iter()
        .map(String::as_str)
        .filter(|sym| !allowed.contains(sym))
        .collect();
    if !disallowed_undefs.is_empty() {
        return Err(format!(
            "disallowed external undefined symbols (core::fmt / panic / builtins leak): {disallowed_undefs:?}"
        ));
    }

    let archive_bytes = build_darwin_archive(&[
        ("sosetta_rt.o", rt_raw, &rt_info.defined_external),
        ("sosetta_core.o", core_raw, &core_info.defined_external),
    ])?;

    let mut exported_sorted: Vec<String> = REQUIRED_EXPORTS.iter().map(|s| (*s).to_owned()).collect();
    exported_sorted.sort();

    let report = Json::object()
        .with("schema", "sosetta-macho-rt-archive-v1")
        .with("target", "aarch64-apple-ios")
        .with(
            "archive",
            Json::object()
                .with("name", "libsosetta_rt.a")
                .with("bytes", archive_bytes.len())
                .with("sha256", sha256_hex(&archive_bytes)),
        )
        .with("members", Json::List(vec![rt_info.to_json(), core_info.to_json()]))
        .with(
            "total_instruction_count",
            rt_info.instruction_count + core_info.instruction_count,
        )
        .with("total_fp_simd_instruction_count", 0usize)
        .with(
            "exported_ffi_symbols",
            Json::List(exported_sorted.into_iter().map(Json::from).collect()),
        )
        .with(
            "external_undefined_symbols",
            Json::List(external_undefs.into_iter().map(Json::from).collect()),
        )
        .with("zero_fp_verified", true)
        .with("zero_core_fmt_verified", true)
        .with("zero_libcc_kext_collision_verified", true);

    Ok((archive_bytes, report))
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub fn cmd_build_macho_rt(args: &[String]) -> Result<i32, String> {
    let mut output_dir: Option<PathBuf> = None;
    let mut jobs: usize = 2;
    let mut sosetta_root: Option<PathBuf> = None;
    let mut inspect_object: Option<PathBuf> = None;
    let mut inspect_name: Option<String> = None;
    let mut pack_archive: Option<PathBuf> = None;
    let mut raw_members: Vec<(String, PathBuf, Vec<String>)> = Vec::new();
    let mut macho_members: Vec<(String, PathBuf)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => output_dir = Some(PathBuf::from(next_arg(args, &mut i, "--output")?)),
            "--jobs" => {
                let raw = next_arg(args, &mut i, "--jobs")?;
                jobs = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid --jobs value: {raw}"))?;
            }
            "--sosetta-root" => {
                sosetta_root = Some(PathBuf::from(next_arg(args, &mut i, "--sosetta-root")?));
            }
            "--inspect-object" => {
                inspect_object = Some(PathBuf::from(next_arg(args, &mut i, "--inspect-object")?));
            }
            "--name" => inspect_name = Some(next_arg(args, &mut i, "--name")?),
            "--pack-archive" => {
                pack_archive = Some(PathBuf::from(next_arg(args, &mut i, "--pack-archive")?));
            }
            "--member" => {
                let spec = next_arg(args, &mut i, "--member")?;
                let (name, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--member must be <name>=<path>, got: {spec}"))?;
                macho_members.push((name.to_owned(), PathBuf::from(path)));
            }
            "--raw-member" => {
                let spec = next_arg(args, &mut i, "--raw-member")?;
                let (name, rest) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--raw-member must be <name>=<path>:<syms>, got: {spec}"))?;
                let (path, syms_str) = match rest.rsplit_once(':') {
                    Some((p, s)) => (p, s),
                    None => (rest, ""),
                };
                let syms: Vec<String> = if syms_str.is_empty() {
                    Vec::new()
                } else {
                    syms_str.split(',').map(str::to_owned).collect()
                };
                raw_members.push((name.to_owned(), PathBuf::from(path), syms));
            }
            other => return Err(format!("unknown build-macho-rt argument: {other}")),
        }
        i += 1;
    }

    // Mode 1: standalone arm64 Mach-O object audit (`--inspect-object <path>`)
    if let Some(obj_path) = inspect_object {
        let raw = fs::read(&obj_path).map_err(|e| format!("read {}: {e}", obj_path.display()))?;
        let name = inspect_name.unwrap_or_else(|| {
            obj_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "object.o".to_owned())
        });
        let info = inspect_macho_object(&name, &raw)?;
        println!("{}", info.to_json().pretty());
        return Ok(0);
    }

    // Mode 2: deterministic Darwin `__.SYMDEF SORTED` static archive packing
    if let Some(archive_out) = pack_archive {
        let mut owned: Vec<(String, Vec<u8>, Vec<String>)> = Vec::new();
        for (name, path) in macho_members {
            let raw = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let info = inspect_macho_object(&name, &raw)?;
            owned.push((name, raw, info.defined_external));
        }
        for (name, path, syms) in raw_members {
            let raw = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            owned.push((name, raw, syms));
        }
        if owned.is_empty() {
            return Err("--pack-archive requires at least one --member or --raw-member".into());
        }
        let refs: Vec<(&str, &[u8], &[String])> = owned
            .iter()
            .map(|(n, b, s)| (n.as_str(), b.as_slice(), s.as_slice()))
            .collect();
        let archive = build_darwin_archive(&refs)?;
        if let Some(parent) = archive_out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        fs::write(&archive_out, &archive)
            .map_err(|e| format!("write {}: {e}", archive_out.display()))?;
        let summary = Json::object()
            .with("archive", archive_out.to_string_lossy().into_owned())
            .with("bytes", archive.len())
            .with("sha256", sha256_hex(&archive))
            .with("members", owned.len());
        println!("{}", summary.pretty());
        return Ok(0);
    }

    // Mode 3: full build & verification of zero-FP Mach-O `libsosetta_rt.a`
    let output_dir = output_dir.ok_or("build-macho-rt requires --output <dir> (or --inspect-object / --pack-archive)")?;
    let root = resolve_sosetta_root(sosetta_root.as_deref())?;
    let manifest_path = root.join("Cargo.toml");
    if !manifest_path.is_file() {
        return Err(format!(
            "missing standalone Sosetta Cargo.toml: {}",
            manifest_path.display()
        ));
    }

    fs::create_dir_all(&output_dir)
        .map_err(|e| format!("create {}: {e}", output_dir.display()))?;
    let output_dir = fs::canonicalize(&output_dir)
        .map_err(|e| format!("canonicalize {}: {e}", output_dir.display()))?;
    let target_dir = output_dir.join("cargo-target-ios");
    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("create {}: {e}", target_dir.display()))?;

    let core_obj = compile_crate_obj(
        &manifest_path,
        &target_dir,
        jobs,
        &["-p", "sosetta-core", "--no-default-features", "--", "--emit=obj,link"],
        "sosetta-core",
    )?;
    let rt_obj = compile_crate_obj(
        &manifest_path,
        &target_dir,
        jobs,
        &["-p", "sosetta-rt", "--features", "require-mem-ops", "--", "--emit=obj"],
        "sosetta-rt",
    )?;

    let rt_raw = fs::read(&rt_obj).map_err(|e| format!("read {}: {e}", rt_obj.display()))?;
    let core_raw = fs::read(&core_obj).map_err(|e| format!("read {}: {e}", core_obj.display()))?;
    let (archive_bytes, report) = audit_and_pack_macho_rt(&rt_raw, &core_raw)?;

    let archive_path = output_dir.join("libsosetta_rt.a");
    fs::write(&archive_path, &archive_bytes)
        .map_err(|e| format!("write {}: {e}", archive_path.display()))?;
    let report_path = output_dir.join("macho-archive-report.json");
    fs::write(&report_path, report.pretty() + "\n")
        .map_err(|e| format!("write {}: {e}", report_path.display()))?;

    let summary = Json::object()
        .with(
            "archive_bytes",
            report
                .get("archive")
                .and_then(|a| a.get("bytes"))
                .cloned()
                .unwrap_or(Json::Null),
        )
        .with(
            "archive_sha256",
            report
                .get("archive")
                .and_then(|a| a.get("sha256"))
                .cloned()
                .unwrap_or(Json::Null),
        )
        .with(
            "total_instruction_count",
            report.get("total_instruction_count").cloned().unwrap_or(Json::Null),
        )
        .with(
            "total_fp_simd_instruction_count",
            report
                .get("total_fp_simd_instruction_count")
                .cloned()
                .unwrap_or(Json::Null),
        )
        .with(
            "external_undefined_symbols",
            report
                .get("external_undefined_symbols")
                .cloned()
                .unwrap_or(Json::Null),
        );
    println!("{}", summary.pretty());
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_macho_obj(words: &[u32], defined: &[&str], undef: &[&str], common: &[(&str, u64)]) -> Vec<u8> {
        let mut out = Vec::new();
        let seg_cmdsize = 72u32 + 80u32;
        let symtab_cmdsize = 24u32;
        let sizeofcmds = seg_cmdsize + symtab_cmdsize;
        let text_off = 32usize + sizeofcmds as usize;
        let text_size = words.len() * 4;
        let symoff = text_off + text_size;
        let nsyms = defined.len() + undef.len() + common.len();
        let stroff = symoff + nsyms * 16;

        // mach_header_64
        for w in [0xFEED_FACFu32, 0x0100_000C, 0, 1, 2, sizeofcmds, 0, 0] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        // LC_SEGMENT_64
        out.extend_from_slice(&0x19u32.to_le_bytes());
        out.extend_from_slice(&seg_cmdsize.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]); // segname
        for q in [0u64, text_size as u64, text_off as u64, text_size as u64] {
            out.extend_from_slice(&q.to_le_bytes());
        }
        for w in [7u32, 5, 1, 0] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        // section_64 (__text, __TEXT)
        let mut sect = [0u8; 80];
        sect[..6].copy_from_slice(b"__text");
        sect[16..22].copy_from_slice(b"__TEXT");
        sect[40..48].copy_from_slice(&(text_size as u64).to_le_bytes());
        sect[48..52].copy_from_slice(&(text_off as u32).to_le_bytes());
        sect[64..68].copy_from_slice(&0x8000_0400u32.to_le_bytes());
        out.extend_from_slice(&sect);

        // LC_SYMTAB
        let mut strtab = vec![0u8];
        let mut nlists = Vec::new();
        for sym in defined {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(sym.as_bytes());
            strtab.push(0);
            nlists.push((strx, 0x0Fu8)); // N_SECT | N_EXT
        }
        for sym in undef {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(sym.as_bytes());
            strtab.push(0);
            nlists.push((strx, 0x01u8)); // N_UNDF | N_EXT
        }
        for (sym, _) in common {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(sym.as_bytes());
            strtab.push(0);
            nlists.push((strx, 0x01u8)); // N_UNDF | N_EXT, n_value set below
        }
        for w in [
            0x02u32,
            symtab_cmdsize,
            symoff as u32,
            nsyms as u32,
            stroff as u32,
            strtab.len() as u32,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(out.len(), text_off);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(out.len(), symoff);
        let undef_end = defined.len() + undef.len();
        for (idx, (strx, n_type)) in nlists.into_iter().enumerate() {
            out.extend_from_slice(&strx.to_le_bytes());
            out.push(n_type);
            out.push(1);
            out.extend_from_slice(&0u16.to_le_bytes());
            // nlists is ordered defined, undef, common; only common entries
            // carry a nonzero n_value.
            let n_value = if idx >= undef_end { common[idx - undef_end].1 } else { 0 };
            out.extend_from_slice(&n_value.to_le_bytes());
        }
        assert_eq!(out.len(), stroff);
        out.extend_from_slice(&strtab);
        out
    }

    #[test]
    fn fp_simd_detector_catches_fp_and_passes_integer_insns() {
        assert!(!is_aarch64_fp_simd(0xD65F_03C0)); // ret
        assert!(!is_aarch64_fp_simd(0x9100_03FD)); // mov x29, sp
        assert!(is_aarch64_fp_simd(0x1E60_2800)); // fadd d0, d0, d0
        assert!(is_aarch64_fp_simd(0x3DC0_0000)); // ldr q0, [x0]
        assert!(is_aarch64_fp_simd(0xD51B_4400)); // msr fpcr, x0
    }

    #[test]
    fn inspect_and_pack_rejects_fp_leak_and_disallowed_undefs() {
        let good_rt = synthetic_macho_obj(
            &[0xD65F_03C0],
            REQUIRED_EXPORTS,
            &["_memcpy", "_core_helper"],
            &[],
        );
        let good_core = synthetic_macho_obj(
            &[0xD65F_03C0],
            &["_core_helper"],
            &["_bzero"],
            &[],
        );
        let (archive, report) = audit_and_pack_macho_rt(&good_rt, &good_core).unwrap();
        assert!(archive.starts_with(b"!<arch>\n"));
        assert_eq!(report.get("zero_fp_verified"), Some(&Json::Bool(true)));
        assert_eq!(report.get("total_fp_simd_instruction_count"), Some(&Json::Int(0)));

        // FP leak must fail
        let fp_core = synthetic_macho_obj(&[0x1E60_2800], &["_core_helper"], &[], &[]);
        let err = audit_and_pack_macho_rt(&good_rt, &fp_core).unwrap_err();
        assert!(err.contains("FP/SIMD"), "{err}");

        // Disallowed external undef must fail
        let bad_undef =
            synthetic_macho_obj(&[0xD65F_03C0], &["_core_helper"], &["_rust_begin_unwind"], &[]);
        let err = audit_and_pack_macho_rt(&good_rt, &bad_undef).unwrap_err();
        assert!(err.contains("disallowed external undefined"), "{err}");

        // Missing required export must fail
        let missing_rt =
            synthetic_macho_obj(&[0xD65F_03C0], &["_sosetta_rt_emulate_rs"], &[], &[]);
        let err = audit_and_pack_macho_rt(&missing_rt, &good_core).unwrap_err();
        assert!(err.contains("missing required C-ABI exports"), "{err}");
    }

    #[test]
    fn common_symbols_with_nonzero_n_value_are_defined_not_undefined() {
        // `int global_value;` under -fcommon emits N_UNDF|N_EXT with a nonzero
        // n_value (the alignment); only n_value == 0 is a true undefined ref.
        let obj = synthetic_macho_obj(
            &[0xD65F_03C0],
            REQUIRED_EXPORTS,
            &["_memcpy"],
            &[("_core_helper", 4u64)],
        );
        let info = inspect_macho_object("common.o", &obj).unwrap();
        assert!(info.defined_external.contains(&"_core_helper".to_owned()));
        assert!(!info.undefined_external.contains(&"_core_helper".to_owned()));
        assert!(info.undefined_external.contains(&"_memcpy".to_owned()));

        // Regression: a common definition in one member must satisfy another
        // member's reference and appear in __.SYMDEF SORTED; classifying it
        // as undefined both dropped it from the archive index and tripped the
        // allowed-undefined check (LLD undefined-symbol link failure).
        let rt = synthetic_macho_obj(
            &[0xD65F_03C0],
            REQUIRED_EXPORTS,
            &["__common_helper"],
            &[],
        );
        let core = synthetic_macho_obj(&[0xD65F_03C0], &[], &[], &[("__common_helper", 8u64)]);
        let (archive, _report) = audit_and_pack_macho_rt(&rt, &core).unwrap();
        assert!(archive.starts_with(b"!<arch>\n"));
        assert!(archive
            .windows(b"__common_helper".len())
            .any(|w| w == b"__common_helper"));
    }

    #[test]
    fn darwin_archive_ranlib_index_is_globally_sorted_and_deterministic() {
        let s1 = vec!["_z_runtime".to_owned(), "_m_runtime".to_owned(), "_sosetta_rt_emulate_rs".to_owned()];
        let s2 = vec!["_b_core".to_owned(), "_a_core".to_owned(), "_n_core".to_owned()];
        let a1 = build_darwin_archive(&[
            ("sosetta_rt.o", b"runtime-object\0", &s1),
            ("sosetta_core.o", b"core-object", &s2),
        ])
        .unwrap();
        let s1_rev: Vec<String> = s1.iter().rev().cloned().collect();
        let s2_rev: Vec<String> = s2.iter().rev().cloned().collect();
        let a2 = build_darwin_archive(&[
            ("sosetta_rt.o", b"runtime-object\0", &s1_rev),
            ("sosetta_core.o", b"core-object", &s2_rev),
        ])
        .unwrap();
        assert_eq!(a1, a2);
        assert!(a1.starts_with(b"!<arch>\n"));
    }
}
