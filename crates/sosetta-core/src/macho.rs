// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Strict bounded Mach-O 64-bit & Universal (Fat) parser, 4 KiB & 16 KiB
//! SHA-256 CodeDirectory verifier/re-signer, and CMS-to-ad-hoc stager.

use std::fmt;
use crate::sha256::{cdhash_hex, sha256};

const MH_MAGIC_64: u32 = 0xFEED_FACF;
const FAT_MAGIC: u32 = 0xCAFE_BABE;
const FAT_MAGIC_64: u32 = 0xCAFE_BABF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64E: u32 = 2;

const LC_SEGMENT_64: u32 = 0x19;
const LC_CODE_SIGNATURE: u32 = 0x1D;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_DATA_IN_CODE: u32 = 0x29;
const LC_MAIN: u32 = 0x8000_0028;

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSMAGIC_BLOBWRAPPER: u32 = 0xFADE_0B01;

const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachOError(pub String);

impl fmt::Display for MachOError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MachOError {}

fn err(msg: impl Into<String>) -> MachOError {
    MachOError(msg.into())
}

#[inline]
pub fn read_u32_le(data: &[u8], off: usize) -> Result<u32, MachOError> {
    let b: [u8; 4] = data.get(off..off + 4).ok_or_else(|| err("truncated u32"))?.try_into().unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
pub fn read_u64_le(data: &[u8], off: usize) -> Result<u64, MachOError> {
    let b: [u8; 8] = data.get(off..off + 8).ok_or_else(|| err("truncated u64"))?.try_into().unwrap();
    Ok(u64::from_le_bytes(b))
}

#[inline]
pub fn read_u32_be(data: &[u8], off: usize) -> Result<u32, MachOError> {
    let b: [u8; 4] = data.get(off..off + 4).ok_or_else(|| err("truncated be u32"))?.try_into().unwrap();
    Ok(u32::from_be_bytes(b))
}

#[inline]
pub fn read_u64_be(data: &[u8], off: usize) -> Result<u64, MachOError> {
    let b: [u8; 8] = data.get(off..off + 8).ok_or_else(|| err("truncated be u64"))?.try_into().unwrap();
    Ok(u64::from_be_bytes(b))
}

fn cstr16(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[derive(Debug, Clone)]
pub struct UniversalSlice {
    pub offset: u64,
    pub bytes: u64,
    pub cpu_subtype: u32,
}

/// Extract the unique `arm64e` slice from a big-endian Fat Mach-O, or return `data` unchanged if thin.
pub fn thin_arm64e(data: &[u8]) -> Result<(&[u8], Option<UniversalSlice>), MachOError> {
    if data.len() < 8 {
        return Ok((data, None));
    }
    let magic = read_u32_be(data, 0)?;
    if magic != FAT_MAGIC && magic != FAT_MAGIC_64 {
        return Ok((data, None));
    }
    let wide = magic == FAT_MAGIC_64;
    let count = read_u32_be(data, 4)? as usize;
    let stride = if wide { 32 } else { 20 };
    if count == 0 || count > 64 || 8 + count * stride > data.len() {
        return Err(err("malformed universal header"));
    }
    let mut found = Vec::new();
    for i in 0..count {
        let base = 8 + i * stride;
        let cpu = read_u32_be(data, base)?;
        let subtype = read_u32_be(data, base + 4)?;
        let (off, len) = if wide {
            (read_u64_be(data, base + 8)?, read_u64_be(data, base + 16)?)
        } else {
            (read_u32_be(data, base + 8)? as u64, read_u32_be(data, base + 12)? as u64)
        };
        if cpu == CPU_TYPE_ARM64 && (subtype & 0x00FF_FFFF) == CPU_SUBTYPE_ARM64E {
            if off.checked_add(len).map_or(true, |e| e as usize > data.len()) || (off & 3) != 0 {
                return Err(err("universal slice leaves the file"));
            }
            found.push(UniversalSlice { offset: off, bytes: len, cpu_subtype: subtype });
        }
    }
    if found.len() != 1 {
        return Err(err("universal file does not hold exactly one arm64e slice"));
    }
    let s = found.pop().unwrap();
    Ok((&data[s.offset as usize..(s.offset + s.bytes) as usize], Some(s)))
}

#[derive(Debug, Clone)]
pub struct Segment64 {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
}

#[derive(Debug, Clone)]
pub struct Section64 {
    pub name: String,
    pub segment: String,
    pub addr: u64,
    pub size: u64,
    pub offset: u32,
    pub flags: u32,
    pub reserved2: u32,
}

impl Section64 {
    pub fn is_instruction_section(&self) -> bool {
        (self.flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) != 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CodeSigRange {
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct MachO {
    pub cputype: u32,
    pub cpusubtype: u32,
    pub filetype: u32,
    pub segments: Vec<Segment64>,
    pub sections: Vec<Section64>,
    pub entry_offset: Option<u64>,
    pub function_starts: Vec<u64>,
    pub data_in_code: Vec<(u64, u64)>, // (fileoff, len)
    pub code_signature: Option<CodeSigRange>,
}

impl MachO {
    pub fn is_arm64e(&self) -> bool {
        self.cputype == CPU_TYPE_ARM64 && (self.cpusubtype & 0x00FF_FFFF) == CPU_SUBTYPE_ARM64E
    }

    pub fn text_vmaddr(&self) -> Option<u64> {
        self.segments.iter().find(|s| s.name == "__TEXT").map(|s| s.vmaddr)
    }

    pub fn va_to_off(&self, va: u64) -> Option<u64> {
        for seg in &self.segments {
            if va >= seg.vmaddr && va < seg.vmaddr.saturating_add(seg.filesize) {
                return Some(seg.fileoff + (va - seg.vmaddr));
            }
        }
        None
    }

    pub fn parse(data: &[u8]) -> Result<Self, MachOError> {
        if data.len() < 32 {
            return Err(err("truncated Mach-O header"));
        }
        if read_u32_le(data, 0)? != MH_MAGIC_64 {
            return Err(err("not a 64-bit little-endian Mach-O"));
        }
        let cputype = read_u32_le(data, 4)?;
        let cpusubtype = read_u32_le(data, 8)?;
        let filetype = read_u32_le(data, 12)?;
        let ncmds = read_u32_le(data, 16)? as usize;
        let sizeofcmds = read_u32_le(data, 20)? as usize;
        if 32usize.checked_add(sizeofcmds).map_or(true, |e| e > data.len()) {
            return Err(err("load commands leave file"));
        }

        let mut segments = Vec::new();
        let mut sections = Vec::new();
        let mut entry_offset = None;
        let mut fn_starts_range: Option<(usize, usize)> = None;
        let mut dice_range: Option<(usize, usize)> = None;
        let mut code_signature = None;

        let mut cursor = 32usize;
        let end = 32 + sizeofcmds;
        for _ in 0..ncmds {
            if cursor + 8 > end {
                return Err(err("truncated load command"));
            }
            let cmd = read_u32_le(data, cursor)?;
            let cmdsize = read_u32_le(data, cursor + 4)? as usize;
            if cmdsize < 8 || cursor + cmdsize > end {
                return Err(err("invalid load command size"));
            }
            match cmd {
                LC_SEGMENT_64 => {
                    if cmdsize < 72 {
                        return Err(err("truncated LC_SEGMENT_64"));
                    }
                    let name = cstr16(&data[cursor + 8..cursor + 24]);
                    let vmaddr = read_u64_le(data, cursor + 24)?;
                    let vmsize = read_u64_le(data, cursor + 32)?;
                    let fileoff = read_u64_le(data, cursor + 40)?;
                    let filesize = read_u64_le(data, cursor + 48)?;
                    let maxprot = read_u32_le(data, cursor + 56)?;
                    let initprot = read_u32_le(data, cursor + 60)?;
                    let nsects = read_u32_le(data, cursor + 64)? as usize;
                    if fileoff.checked_add(filesize).map_or(true, |e| e as usize > data.len()) {
                        return Err(err("segment leaves file"));
                    }
                    if 72 + nsects * 80 > cmdsize {
                        return Err(err("sections leave LC_SEGMENT_64"));
                    }
                    for i in 0..nsects {
                        let sbase = cursor + 72 + i * 80;
                        let sname = cstr16(&data[sbase..sbase + 16]);
                        let segname = cstr16(&data[sbase + 16..sbase + 32]);
                        let addr = read_u64_le(data, sbase + 32)?;
                        let size = read_u64_le(data, sbase + 40)?;
                        let offset = read_u32_le(data, sbase + 48)?;
                        let flags = read_u32_le(data, sbase + 64)?;
                        let reserved2 = read_u32_le(data, sbase + 72)?;
                        if size > 0 && (offset as u64).checked_add(size).map_or(true, |e| e as usize > data.len()) {
                            return Err(err("section leaves file"));
                        }
                        sections.push(Section64 { name: sname, segment: segname, addr, size, offset, flags, reserved2 });
                    }
                    segments.push(Segment64 { name, vmaddr, vmsize, fileoff, filesize, maxprot, initprot });
                }
                LC_MAIN => {
                    if cmdsize >= 24 {
                        entry_offset = Some(read_u64_le(data, cursor + 8)?);
                    }
                }
                LC_FUNCTION_STARTS => {
                    if cmdsize >= 16 {
                        let off = read_u32_le(data, cursor + 8)? as usize;
                        let sz = read_u32_le(data, cursor + 12)? as usize;
                        if off.checked_add(sz).map_or(true, |e| e > data.len()) {
                            return Err(err("LC_FUNCTION_STARTS leaves file"));
                        }
                        fn_starts_range = Some((off, sz));
                    }
                }
                LC_DATA_IN_CODE => {
                    if cmdsize >= 16 {
                        let off = read_u32_le(data, cursor + 8)? as usize;
                        let sz = read_u32_le(data, cursor + 12)? as usize;
                        if off.checked_add(sz).map_or(true, |e| e > data.len()) {
                            return Err(err("LC_DATA_IN_CODE leaves file"));
                        }
                        dice_range = Some((off, sz));
                    }
                }
                LC_CODE_SIGNATURE => {
                    if cmdsize >= 16 {
                        let off = read_u32_le(data, cursor + 8)? as u64;
                        let sz = read_u32_le(data, cursor + 12)? as u64;
                        if off.checked_add(sz).map_or(true, |e| e as usize > data.len()) {
                            return Err(err("LC_CODE_SIGNATURE leaves file"));
                        }
                        code_signature = Some(CodeSigRange { offset: off, size: sz });
                    }
                }
                _ => {}
            }
            cursor += cmdsize;
        }

        let mut function_starts = Vec::new();
        if let (Some(base), Some((off, sz))) = (segments.iter().find(|s| s.name == "__TEXT").map(|s| s.vmaddr), fn_starts_range) {
            let mut pos = off;
            let limit = off + sz;
            let mut cur = base;
            while pos < limit {
                let mut val = 0u64;
                let mut shift = 0u32;
                loop {
                    if pos >= limit { break; }
                    let byte = data[pos];
                    pos += 1;
                    val |= ((byte & 0x7F) as u64) << shift;
                    if (byte & 0x80) == 0 { break; }
                    shift += 7;
                    if shift >= 64 { break; }
                }
                if val == 0 { break; }
                cur = cur.wrapping_add(val);
                function_starts.push(cur);
            }
        }

        let mut data_in_code = Vec::new();
        if let Some((off, sz)) = dice_range {
            let mut pos = off;
            while pos + 8 <= off + sz {
                let d_off = read_u32_le(data, pos)? as u64;
                let d_len = u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as u64;
                data_in_code.push((d_off, d_len));
                pos += 8;
            }
        }

        Ok(Self {
            cputype,
            cpusubtype,
            filetype,
            segments,
            sections,
            entry_offset,
            function_starts,
            data_in_code,
            code_signature,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CodeDirectory {
    pub at: usize,
    pub length: usize,
    pub version: u32,
    pub flags: u32,
    pub hash_offset: usize,
    pub special_slots: usize,
    pub code_slots: usize,
    pub code_limit: u64,
    pub page_shift: u8,
    pub identifier: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedSignature {
    pub code_pages_verified: usize,
    pub code_page_shift: u8,
    pub code_directory_version: u32,
    pub effective_code_limit: u64,
    pub cdhash: String,
}

pub fn validated_code_directory(
    data: &[u8],
    sig: CodeSigRange,
    require_ad_hoc: bool,
) -> Result<CodeDirectory, MachOError> {
    let offset = sig.offset as usize;
    let size = sig.size as usize;
    if size < 12 || offset.checked_add(size).map_or(true, |e| e > data.len()) {
        return Err(err("signature range is invalid"));
    }
    let magic = read_u32_be(data, offset)?;
    let sb_len = read_u32_be(data, offset + 4)? as usize;
    let count = read_u32_be(data, offset + 8)? as usize;
    if magic != CSMAGIC_EMBEDDED_SIGNATURE || 12 + count * 8 > sb_len || sb_len > size {
        return Err(err("invalid embedded signature"));
    }
    let mut found: Vec<(u32, usize, usize)> = Vec::new();
    let mut slot_types: Vec<u32> = Vec::with_capacity(count);
    let mut cms_blob: Option<(u32, usize)> = None;
    for slot in 0..count {
        let slot_type = read_u32_be(data, offset + 12 + 8 * slot)?;
        let rel = read_u32_be(data, offset + 16 + 8 * slot)? as usize;
        if slot_types.contains(&slot_type) {
            return Err(err("duplicate embedded signature slot"));
        }
        slot_types.push(slot_type);
        if rel < 12 + count * 8 || rel + 8 > sb_len {
            return Err(err("signature slot leaves superblob"));
        }
        let kind = read_u32_be(data, offset + rel)?;
        let blen = read_u32_be(data, offset + rel + 4)? as usize;
        if blen < 8 || rel + blen > sb_len {
            return Err(err("signature blob is truncated"));
        }
        if slot_type == 0x10000 {
            cms_blob = Some((kind, blen));
        }
        if kind == CSMAGIC_CODEDIRECTORY {
            found.push((slot_type, offset + rel, blen));
        }
    }
    let [(0, base, length)] = found[..] else {
        return Err(err("expected exactly one primary CodeDirectory"));
    };
    if slot_types.iter().any(|slot| (0x1000..0x1005).contains(slot)) {
        return Err(err("alternate CodeDirectories are unsupported"));
    }
    if length < 44 {
        return Err(err("CodeDirectory header is truncated"));
    }
    let version = read_u32_be(data, base + 8)?;
    let flags = read_u32_be(data, base + 12)?;
    let hash_offset = read_u32_be(data, base + 16)? as usize;
    let ident_offset = read_u32_be(data, base + 20)? as usize;
    let special_slots = read_u32_be(data, base + 24)? as usize;
    let code_slots = read_u32_be(data, base + 28)? as usize;
    let limit32 = read_u32_be(data, base + 32)? as u64;

    if !(0x20001..=0x20600).contains(&version) {
        return Err(err(format!("unsupported CodeDirectory version {version:#x}")));
    }
    let header_size = match version {
        v if v >= 0x20600 => 108,
        v if v >= 0x20500 => 96,
        v if v >= 0x20400 => 88,
        v if v >= 0x20300 => 64,
        v if v >= 0x20200 => 52,
        v if v >= 0x20100 => 48,
        _ => 44,
    };
    if length < header_size {
        return Err(err("versioned CodeDirectory header is truncated"));
    }
    if read_u32_be(data, base + 40)? != 0 {
        return Err(err("nonzero CodeDirectory spare2"));
    }
    if version >= 0x20100 && read_u32_be(data, base + 44)? != 0 {
        return Err(err("CodeDirectory scatter signatures are unsupported"));
    }
    let team_offset = if version >= 0x20200 { read_u32_be(data, base + 48)? as usize } else { 0 };
    let limit64 = if version >= 0x20300 {
        if read_u32_be(data, base + 52)? != 0 {
            return Err(err("nonzero CodeDirectory spare3"));
        }
        let l64 = read_u64_be(data, base + 56)?;
        if l64 != 0 && limit32 != l64.min(0xFFFF_FFFF) {
            return Err(err("CodeDirectory codeLimit and codeLimit64 disagree"));
        }
        l64
    } else {
        0
    };
    if version >= 0x20500 && read_u32_be(data, base + 92)? != 0 {
        return Err(err("pre-encryption CodeDirectory hashes are unsupported"));
    }
    if version >= 0x20600 && data[base + 96..base + 108].iter().any(|&byte| byte != 0) {
        return Err(err("linked CodeDirectory signatures are unsupported"));
    }
    let code_limit = if limit64 != 0 { limit64 } else { limit32 };
    let hash_size = data[base + 36];
    let hash_type = data[base + 37];
    let page_shift = data[base + 39];
    if hash_size != 32 || hash_type != 2 || (page_shift != 12 && page_shift != 14) {
        return Err(err("unsupported code-page signature layout"));
    }
    let page = 1u64 << page_shift;
    if code_limit != sig.offset || code_slots as u64 != (code_limit + page - 1) / page {
        return Err(err("CodeDirectory does not cover every code byte"));
    }
    // Python computes hashes_start = hash_offset - special * 32 and may go negative.
    let hashes_start = hash_offset as i128 - special_slots as i128 * 32;
    let hashes_end = hash_offset as i128 + code_slots as i128 * 32;
    if hashes_start < header_size as i128 || hashes_end > length as i128 {
        return Err(err("code-page hashes leave CodeDirectory"));
    }
    let string_at = |relative: usize, label: &str| -> Result<String, MachOError> {
        if !(header_size <= relative && relative < length) {
            return Err(err(format!("CodeDirectory {label} offset is outside its payload")));
        }
        let end = data[base + relative..base + length].iter().position(|&b| b == 0)
            .ok_or_else(|| err(format!("CodeDirectory {label} is unterminated")))? + relative;
        if (relative as i128) < hashes_end && hashes_start < end as i128 + 1 {
            return Err(err(format!("CodeDirectory {label} overlaps hash slots")));
        }
        String::from_utf8(data[base + relative..base + end].to_vec())
            .map_err(|_| err(format!("CodeDirectory {label} is not UTF-8")))
    };
    let identifier = string_at(ident_offset, "identifier")?;
    if team_offset != 0 {
        string_at(team_offset, "team identifier")?;
    }

    if require_ad_hoc {
        if (flags & 2) == 0 {
            return Err(err("not an ad-hoc CodeDirectory"));
        }
        if let Some((kind, blen)) = cms_blob {
            if kind != CSMAGIC_BLOBWRAPPER || blen != 8 {
                return Err(err("CMS-signed image; only ad-hoc images are supported"));
            }
        }
    }

    Ok(CodeDirectory {
        at: base,
        length,
        version,
        flags,
        hash_offset,
        special_slots,
        code_slots,
        code_limit,
        page_shift,
        identifier,
    })
}

pub fn verify_code_pages(data: &[u8], sig: CodeSigRange) -> Result<VerifiedSignature, MachOError> {
    let cd = validated_code_directory(data, sig, false)?;
    let page = 1usize << cd.page_shift;
    let limit = cd.code_limit as usize;
    for i in 0..cd.code_slots {
        let start = i * page;
        let end = (start + page).min(limit);
        let expected = sha256(&data[start..end]);
        let slot = cd.at + cd.hash_offset + i * 32;
        if data[slot..slot + 32] != expected {
            return Err(err(format!("code-page hash mismatch at page {i}")));
        }
    }
    Ok(VerifiedSignature {
        code_pages_verified: cd.code_slots,
        code_page_shift: cd.page_shift,
        code_directory_version: cd.version,
        effective_code_limit: cd.code_limit,
        cdhash: cdhash_hex(&data[cd.at..cd.at + cd.length]),
    })
}

pub fn resign_code_pages(data: &mut [u8], cd: &CodeDirectory) -> Result<(), MachOError> {
    resign_code_pages_threads(data, cd, 1)
}

/// Deterministic page re-signing across `threads` worker threads using `std::thread::scope`.
pub fn resign_code_pages_threads(data: &mut [u8], cd: &CodeDirectory, threads: usize) -> Result<(), MachOError> {
    if cd.page_shift != 12 && cd.page_shift != 14 {
        return Err(err("unsupported code-page signature layout"));
    }
    let page = 1usize << cd.page_shift;
    let limit = cd.code_limit as usize;
    let threads = threads.max(1);
    if threads <= 1 || cd.code_slots < 64 {
        for i in 0..cd.code_slots {
            let start = i * page;
            let end = (start + page).min(limit);
            let digest = sha256(&data[start..end]);
            let slot = cd.at + cd.hash_offset + i * 32;
            data[slot..slot + 32].copy_from_slice(&digest);
        }
        return Ok(());
    }
    let n_workers = threads.min(cd.code_slots);
    let chunk = cd.code_slots.div_ceil(n_workers);
    let hashes: Vec<[u8; 32]> = {
        let ro: &[u8] = &*data;
        let mut per_worker: Vec<Vec<[u8; 32]>> = Vec::with_capacity(n_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let first = w * chunk;
                let last = (first + chunk).min(cd.code_slots);
                if first >= last {
                    continue;
                }
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(last - first);
                    for i in first..last {
                        let start = i * page;
                        let end = (start + page).min(limit);
                        out.push(sha256(&ro[start..end]));
                    }
                    out
                }));
            }
            for handle in handles {
                per_worker.push(handle.join().expect("page hash worker panicked"));
            }
        });
        per_worker.into_iter().flatten().collect()
    };
    for (i, digest) in hashes.iter().enumerate() {
        let slot = cd.at + cd.hash_offset + i * 32;
        data[slot..slot + 32].copy_from_slice(digest);
    }
    Ok(())
}

/// Convert a validated CMS-signed Mach-O into an equal-length ad-hoc staged image.
pub fn stage_adhoc_signature(data: &[u8]) -> Result<(Vec<u8>, usize), MachOError> {
    let image = MachO::parse(data)?;
    let sig = image.code_signature.ok_or_else(|| err("image lacks an embedded code signature"))?;
    let cd = validated_code_directory(data, sig, false)?;
    verify_code_pages(data, sig)?;

    let mut out = data.to_vec();
    let offset = sig.offset as usize;
    let count = read_u32_be(&out, offset + 8)? as usize;
    let mut stripped = 0usize;
    for slot in 0..count {
        let slot_type = read_u32_be(&out, offset + 12 + 8 * slot)?;
        let rel = read_u32_be(&out, offset + 16 + 8 * slot)? as usize;
        if slot_type == 0x10000 {
            let kind = read_u32_be(&out, offset + rel)?;
            let blen = read_u32_be(&out, offset + rel + 4)? as usize;
            if kind != CSMAGIC_BLOBWRAPPER {
                return Err(err("unexpected magic in CMS signature slot"));
            }
            if blen > 8 {
                out[offset + rel + 4..offset + rel + 8].copy_from_slice(&8u32.to_be_bytes());
                out[offset + rel + 8..offset + rel + blen].fill(0);
                stripped = blen - 8;
            }
        }
    }
    let new_flags = cd.flags | 2;
    out[cd.at + 12..cd.at + 16].copy_from_slice(&new_flags.to_be_bytes());
    validated_code_directory(&out, sig, true)?;
    Ok((out, stripped))
}
