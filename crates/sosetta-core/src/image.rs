// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Bounds-checked Mach-O geometry, ported from `scripts/arm64_lowering/macho.py`.
//!
//! Every check of the Python parser is kept, in the same order, so the two
//! accept and reject the same files. Candidate ranges say where instructions
//! may occur; they are not evidence that a word is reachable code.
//!
//! Format references: Apple OSS xnu `EXTERNAL_HEADERS/mach-o/loader.h`,
//! `osfmk/mach/machine.h` and cctools `include/mach-o/fat.h`.

use std::fmt;

pub const CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub const CPU_SUBTYPE_MASK: u32 = 0xFF00_0000;
pub const CPU_SUBTYPE_ARM64E: u32 = 2;
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const MH_FILESET: u32 = 0xC;
const LC_SEGMENT_64: u32 = 0x19;
pub const LC_CODE_SIGNATURE: u32 = 0x1D;
const LC_DATA_IN_CODE: u32 = 0x29;
pub const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;
const LC_REQ_DYLD: u32 = 0x8000_0000;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x400;
const S_ATTR_DEBUG: u32 = 0x0200_0000;
pub const INSTRUCTIONS: u32 = S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
const KNOWN_REQUIRED: [u32; 8] = [
    0x8000_0018, 0x8000_001C, 0x8000_001F, 0x8000_0022, 0x8000_0023, 0x8000_0028, 0x8000_0033,
    LC_DYLD_CHAINED_FIXUPS,
];
const LINKEDIT_COMMANDS: [u32; 8] =
    [LC_CODE_SIGNATURE, 0x1E, 0x26, LC_DATA_IN_CODE, 0x2B, 0x2E, 0x8000_0033, LC_DYLD_CHAINED_FIXUPS];
const DYLIB_COMMANDS: [u32; 6] = [0xC, 0xD, 0x8000_0018, 0x8000_001F, 0x20, 0x8000_0023];
const USER_FILE_TYPES: [u32; 4] = [2, 6, 7, 8];

/// Invalid or unsafe geometry; `unsupported` names a recognized container that
/// needs a different parser (fat, fileset, shared cache, another CPU).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageError {
    pub message: String,
    pub unsupported: Option<&'static str>,
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for ImageError {}

fn fail<T>(message: impl Into<String>) -> Result<T, ImageError> {
    Err(ImageError { message: message.into(), unsupported: None })
}
fn require(condition: bool, message: impl FnOnce() -> String) -> Result<(), ImageError> {
    if condition { Ok(()) } else { fail(message()) }
}
fn unsupported<T>(message: &str, format: &'static str) -> Result<T, ImageError> {
    Err(ImageError { message: message.into(), unsupported: Some(format) })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub segment: String,
    pub addr: u64,
    pub size: u64,
    pub offset: u64,
    pub flags: u32,
    pub align: u32,
    pub reloff: u32,
    pub nreloc: u32,
    pub reserved2: u32,
}

impl Section {
    pub fn zero_fill(&self) -> bool {
        matches!(self.flags & 0xFF, 1 | 0xC | 0x12)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
    pub flags: u32,
    pub sections: Vec<Section>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub offset: u64,
    pub size: u64,
    pub command_offset: u64,
}

/// A stretch of an instruction section not covered by data-in-code entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeRange {
    pub offset: u64,
    pub size: u64,
    pub vmaddr: u64,
}

#[derive(Debug, Clone)]
pub struct Image {
    pub cpu_type: u32,
    pub subtype_raw: u32,
    pub file_type: u32,
    pub flags: u32,
    pub ncmds: u32,
    pub sizeofcmds: u32,
    pub segments: Vec<Segment>,
    /// (file offset, length, kind) in file order.
    pub data_in_code: Vec<(u64, u64, u32)>,
    pub candidate_ranges: Vec<CodeRange>,
    pub code_signature: Option<Region>,
    pub chained_fixups: Option<Region>,
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
}

impl Image {
    pub fn is_arm64e(&self) -> bool {
        self.subtype_raw & !CPU_SUBTYPE_MASK == CPU_SUBTYPE_ARM64E
    }

    /// Whether a whole proposed instruction lies inside an allowed range.
    pub fn is_candidate(&self, offset: u64, size: u64) -> bool {
        size > 0
            && self.blockers.is_empty()
            && self.candidate_ranges.iter().any(|r| r.offset <= offset && offset + size <= r.offset + r.size)
    }

    pub fn segment(&self, name: &str) -> Option<&Segment> {
        self.segments.iter().find(|segment| segment.name == name)
    }

    /// File offset of `length` file-backed bytes at `address` (`va_to_off` in the rewriter).
    pub fn offset_of(&self, address: u64, length: u64) -> Option<u64> {
        self.segments.iter().find_map(|segment| {
            let end = segment.vmaddr.checked_add(segment.filesize)?;
            (segment.vmaddr <= address && address.checked_add(length)? <= end)
                .then(|| segment.fileoff + (address - segment.vmaddr))
        })
    }
}

struct Reader<'a>(&'a [u8]);

/// Every read is preceded by the range check the Python parser makes; a failed
/// read here is still reported as an error rather than trusted.
impl Reader<'_> {
    fn bytes<const N: usize>(&self, at: u64) -> Result<[u8; N], ImageError> {
        usize::try_from(at).ok()
            .and_then(|start| self.0.get(start..start.checked_add(N)?))
            .map(|slice| slice.try_into().unwrap())
            .ok_or_else(|| ImageError { message: "truncated Mach-O structure".into(), unsupported: None })
    }
    fn u16(&self, at: u64) -> Result<u16, ImageError> {
        self.bytes(at).map(u16::from_le_bytes)
    }
    fn u32(&self, at: u64) -> Result<u32, ImageError> {
        self.bytes(at).map(u32::from_le_bytes)
    }
    fn u64(&self, at: u64) -> Result<u64, ImageError> {
        self.bytes(at).map(u64::from_le_bytes)
    }
}

fn in_range(start: u64, size: u64, limit: u64, label: impl FnOnce() -> String) -> Result<(), ImageError> {
    if start <= limit && size <= limit - start { Ok(()) } else { fail(format!("{} leaves its containing range", label())) }
}

fn vm_range(start: u64, size: u64, label: impl FnOnce() -> String) -> Result<(), ImageError> {
    // The Python limit is 2^64: start + size may equal it but not exceed it.
    if (start as u128) + (size as u128) <= 1u128 << 64 { Ok(()) } else { fail(format!("{} leaves its containing range", label())) }
}

fn name(raw: &[u8]) -> String {
    let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
    match std::str::from_utf8(&raw[..end]) {
        Ok(text) => text.to_owned(),
        // Python's "backslashreplace": keep an unusual name visible and distinct.
        Err(_) => raw[..end].iter().map(|&b| if b < 0x80 { (b as char).to_string() } else { format!("\\x{b:02x}") }).collect(),
    }
}

fn overlap(a: u64, an: u64, b: u64, bn: u64) -> bool {
    an > 0 && bn > 0 && (a as u128) < b as u128 + bn as u128 && (b as u128) < a as u128 + an as u128
}

fn disjoint(mut ranges: Vec<(u128, u128, String)>, label: &str) -> Result<(), ImageError> {
    ranges.retain(|(start, end, _)| start != end);
    ranges.sort();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return fail(format!("overlapping {label}: {} and {}", pair[0].2, pair[1].2));
        }
    }
    Ok(())
}

fn merge(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if start == end {
            continue;
        }
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

fn command_string(data: &[u8], reader: &Reader, at: u64, size: u64, minimum: u64) -> Result<(), ImageError> {
    require(size >= minimum, || "truncated string load command".into())?;
    let relative = reader.u32(at + 8)? as u64;
    require(minimum <= relative && relative < size, || "load command string offset is invalid".into())?;
    require(data[(at + relative) as usize..(at + size) as usize].contains(&0), || "unterminated load command string".into())
}

/// Parse an unmodified thin little-endian ARM64 Mach-O, failing on bad bounds.
pub fn parse(data: &[u8]) -> Result<Image, ImageError> {
    let length = data.len() as u64;
    if data.starts_with(b"dyld_v") {
        return unsupported("dyld shared cache requires cache/subcache parsing", "dyld-cache");
    }
    require(length >= 4, || "truncated file magic".into())?;
    let reader = Reader(data);
    let magic = reader.u32(0)?;
    if matches!(magic, 0xBEBA_FECA | 0xCAFE_BABE | 0xBFBA_FECA | 0xCAFE_BABF) {
        let format = if matches!(magic, 0xBFBA_FECA | 0xCAFE_BABF) { "fat64" } else { "fat32" };
        return unsupported("fat container requires explicit slice selection", format);
    }
    if matches!(magic, 0xFEED_FACE | 0xCEFA_EDFE | 0xCFFA_EDFE) {
        return unsupported("only little-endian 64-bit Mach-O is supported", "macho-other");
    }
    require(magic == MH_MAGIC_64, || "not a Mach-O file".into())?;
    require(length >= 32, || "truncated Mach-O header".into())?;
    let (cpu, subtype, filetype) = (reader.u32(4)?, reader.u32(8)?, reader.u32(12)?);
    let (ncmds, sizeofcmds, flags, reserved) = (reader.u32(16)?, reader.u32(20)?, reader.u32(24)?, reader.u32(28)?);
    if filetype == MH_FILESET {
        return unsupported("MH_FILESET requires member/address ownership parsing", "fileset");
    }
    if cpu != CPU_TYPE_ARM64 {
        return unsupported(&format!("unsupported CPU type {cpu:#x}"), "thin64-other-cpu");
    }
    in_range(32, sizeofcmds as u64, length, || "load commands".into())?;
    require(sizeofcmds % 8 == 0, || "unaligned load command area".into())?;
    require(ncmds <= sizeofcmds / 8, || "load command count exceeds command area".into())?;

    let mut blockers = Vec::new();
    let mut warnings = Vec::new();
    if !USER_FILE_TYPES.contains(&filetype) {
        blockers.push(format!("unsupported_userland_filetype:{filetype:#x}"));
    }
    if reserved != 0 {
        blockers.push("nonzero_reserved_header_field".into());
    }
    if flags & 0x8000_0000 != 0 {
        blockers.push("shared_cache_image_requires_cache_mapping".into());
    }
    let mut segments: Vec<Segment> = Vec::new();
    let mut dice: Vec<(u64, u64, u32)> = Vec::new();
    let mut metadata: Vec<(u32, Region)> = Vec::new();
    let mut encryption_seen = false;
    let command_end = 32 + sizeofcmds as u64;
    let mut at = 32u64;
    for index in 0..ncmds {
        in_range(at, 8, command_end, || format!("load command {index}"))?;
        let (command, size) = (reader.u32(at)?, reader.u32(at + 4)? as u64);
        require(size >= 8 && size % 8 == 0, || format!("bad load command {index} size/alignment"))?;
        in_range(at, size, command_end, || format!("load command {index}"))?;
        if command & LC_REQ_DYLD != 0 && !KNOWN_REQUIRED.contains(&command) {
            blockers.push(format!("unknown_required_load_command:{command:#x}"));
        }
        if command == LC_SEGMENT_64 {
            require(size >= 72, || "truncated LC_SEGMENT_64".into())?;
            let (vmaddr, vmsize, fileoff, filesize) =
                (reader.u64(at + 24)?, reader.u64(at + 32)?, reader.u64(at + 40)?, reader.u64(at + 48)?);
            let (maxprot, initprot, nsects, segflags) =
                (reader.u32(at + 56)?, reader.u32(at + 60)?, reader.u32(at + 64)?, reader.u32(at + 68)?);
            require(size == 72 + 80 * nsects as u64, || "LC_SEGMENT_64 section count/size mismatch".into())?;
            let segment_name = name(&data[(at + 8) as usize..(at + 24) as usize]);
            vm_range(vmaddr, vmsize, || format!("segment {segment_name} VM"))?;
            in_range(fileoff, filesize, length, || format!("segment {segment_name} file"))?;
            require(filesize <= vmsize, || format!("segment {segment_name} file size exceeds VM size"))?;
            require(initprot & !maxprot == 0, || format!("segment {segment_name} initial protection exceeds maximum"))?;
            if (initprot | maxprot) & !7 != 0 {
                blockers.push(format!("unsupported_segment_protection:{segment_name}"));
            }
            if segflags & 1 != 0 {
                blockers.push(format!("unsupported_highvm_segment:{segment_name}"));
            }
            if segflags & 8 != 0 {
                blockers.push(format!("protected_segment:{segment_name}"));
            }
            let mut sections = Vec::new();
            for section_index in 0..nsects as u64 {
                let pos = at + 72 + 80 * section_index;
                let sectname = name(&data[pos as usize..(pos + 16) as usize]);
                let segname = name(&data[(pos + 16) as usize..(pos + 32) as usize]);
                let (addr, sectsize) = (reader.u64(pos + 32)?, reader.u64(pos + 40)?);
                let (offset, align, reloff, nreloc, sectflags, reserved2) = (
                    reader.u32(pos + 48)? as u64, reader.u32(pos + 52)?, reader.u32(pos + 56)?,
                    reader.u32(pos + 60)?, reader.u32(pos + 64)?, reader.u32(pos + 72)?,
                );
                let label = format!("section {segment_name},{sectname}");
                require(segname == segment_name, || format!("{label} segment name mismatch"))?;
                vm_range(addr, sectsize, || format!("{label} VM"))?;
                let segment_end = vmaddr as u128 + vmsize as u128;
                require(
                    vmaddr <= addr && addr as u128 <= segment_end && sectsize as u128 <= segment_end - addr as u128,
                    || format!("{label} leaves segment VM range"),
                )?;
                require(align <= 63, || format!("{label} has invalid alignment exponent"))?;
                if sectsize != 0 {
                    require(addr % (1u64 << align) == 0, || format!("{label} violates declared VM alignment"))?;
                }
                let section = Section {
                    name: sectname, segment: segname, addr, size: sectsize, offset, flags: sectflags, align, reloff, nreloc, reserved2,
                };
                if !section.zero_fill() && sectsize != 0 {
                    in_range(offset, sectsize, length, || format!("{label} file"))?;
                    require(
                        fileoff <= offset && offset <= fileoff + filesize && sectsize <= fileoff + filesize - offset,
                        || format!("{label} leaves segment file range"),
                    )?;
                    require(offset >= command_end, || format!("{label} overlaps header/load commands"))?;
                    if segflags & 1 == 0 {
                        require(addr - vmaddr == offset - fileoff, || format!("{label} file/VM mapping is inconsistent"))?;
                    }
                }
                if nreloc != 0 {
                    in_range(reloff as u64, nreloc as u64 * 8, length, || format!("{label} relocations"))?;
                }
                if sectflags & INSTRUCTIONS != 0 {
                    require(!section.zero_fill(), || format!("{label} is zero-fill instruction data"))?;
                    require(initprot & 4 != 0, || format!("{label} is not executable"))?;
                    require(sectflags & S_ATTR_DEBUG == 0, || format!("{label} is debug instruction data"))?;
                    require(addr % 4 == 0 && offset % 4 == 0 && sectsize % 4 == 0,
                            || format!("{label} has unaligned instruction geometry"))?;
                    if sectflags & S_ATTR_PURE_INSTRUCTIONS == 0 {
                        warnings.push(format!("mixed_instruction_section:{segment_name},{}", section.name));
                    }
                }
                sections.push(section);
            }
            disjoint(sections.iter().map(|s| (s.addr as u128, s.addr as u128 + s.size as u128, s.name.clone())).collect(),
                     "section VM ranges")?;
            disjoint(sections.iter().filter(|s| !s.zero_fill())
                         .map(|s| (s.offset as u128, s.offset as u128 + s.size as u128, s.name.clone())).collect(),
                     "section file ranges")?;
            segments.push(Segment { name: segment_name, vmaddr, vmsize, fileoff, filesize, maxprot, initprot,
                                    flags: segflags, sections });
        } else if LINKEDIT_COMMANDS.contains(&command) {
            require(size == 16, || format!("bad linkedit command {command:#x} size"))?;
            require(!metadata.iter().any(|(seen, _)| *seen == command), || format!("duplicate linkedit command {command:#x}"))?;
            let (offset, region_size) = (reader.u32(at + 8)? as u64, reader.u32(at + 12)? as u64);
            in_range(offset, region_size, length, || format!("linkedit command {command:#x}"))?;
            if region_size != 0 {
                require(offset >= command_end, || "linkedit data overlaps header/load commands".into())?;
            }
            metadata.push((command, Region { offset, size: region_size, command_offset: at }));
            if command == LC_DATA_IN_CODE {
                require(region_size % 8 == 0, || "data-in-code table has partial entry".into())?;
                let mut pos = offset;
                while pos < offset + region_size {
                    let (entry_offset, entry_length, kind) = (reader.u32(pos)? as u64, reader.u16(pos + 4)? as u64, reader.u16(pos + 6)? as u32);
                    in_range(entry_offset, entry_length, length, || "data-in-code entry".into())?;
                    if entry_length != 0 {
                        require(entry_offset >= command_end, || "data-in-code entry overlaps header/load commands".into())?;
                        dice.push((entry_offset, entry_length, kind));
                    }
                    pos += 8;
                }
            }
        } else if command == 0x21 || command == 0x2C {
            require(size == 24, || "bad encryption load command size".into())?;
            require(!encryption_seen, || "duplicate encryption load command".into())?;
            encryption_seen = true;
            let (offset, region_size, cryptid) = (reader.u32(at + 8)? as u64, reader.u32(at + 12)? as u64, reader.u32(at + 16)?);
            in_range(offset, region_size, length, || "encrypted region".into())?;
            if cryptid != 0 {
                blockers.push(format!("encrypted_image:cryptid={cryptid}"));
            }
        } else if DYLIB_COMMANDS.contains(&command) {
            command_string(data, &reader, at, size, 24)?;
        } else if matches!(command, 0xE | 0xF | 0x27 | 0x8000_001C) {
            command_string(data, &reader, at, size, 12)?;
        } else if command == 0x22 || command == 0x8000_0022 {
            require(size == 48, || "bad dyld-info command size".into())?;
            for pair in 0..5u64 {
                in_range(reader.u32(at + 8 + 8 * pair)? as u64, reader.u32(at + 12 + 8 * pair)? as u64, length,
                         || "dyld-info region".into())?;
            }
        } else if command == 0x2 {
            require(size == 24, || "bad LC_SYMTAB command size".into())?;
            in_range(reader.u32(at + 8)? as u64, reader.u32(at + 12)? as u64 * 16, length, || "64-bit symbol table".into())?;
            in_range(reader.u32(at + 16)? as u64, reader.u32(at + 20)? as u64, length, || "symbol string table".into())?;
        } else if command == 0xB {
            require(size == 80, || "bad LC_DYSYMTAB command size".into())?;
            for (start_index, record) in [(6u64, 8u64), (8, 56), (10, 4), (12, 4), (14, 8), (16, 8)] {
                in_range(reader.u32(at + 8 + 4 * start_index)? as u64,
                         reader.u32(at + 12 + 4 * start_index)? as u64 * record, length,
                         || "dynamic symbol table region".into())?;
            }
        } else if command == 0x8000_0028 {
            require(size == 24, || "bad LC_MAIN command size".into())?;
        } else if command == 0x1B {
            require(size == 24, || "bad LC_UUID command size".into())?;
        } else if command == 0x32 {
            require(size >= 24, || "truncated LC_BUILD_VERSION".into())?;
            require(size == 24 + 8 * reader.u32(at + 20)? as u64, || "LC_BUILD_VERSION tool count/size mismatch".into())?;
        }
        at += size;
    }
    require(at == command_end, || "load command count/sizeofcmds mismatch".into())?;
    require(!segments.is_empty(), || "Mach-O has no segments".into())?;
    disjoint(segments.iter().map(|s| (s.fileoff as u128, s.fileoff as u128 + s.filesize as u128, s.name.clone())).collect(),
             "segment file ranges")?;
    disjoint(segments.iter().map(|s| (s.vmaddr as u128, s.vmaddr as u128 + s.vmsize as u128, s.name.clone())).collect(),
             "segment VM ranges")?;

    let instruction_sections: Vec<&Section> = segments.iter().flat_map(|segment| &segment.sections)
        .filter(|section| section.flags & INSTRUCTIONS != 0 && section.size != 0).collect();
    for (command, region) in &metadata {
        for section in &instruction_sections {
            require(!overlap(region.offset, region.size, section.offset, section.size),
                    || format!("linkedit command {command:#x} overlaps instruction section"))?;
        }
    }
    dice.sort();
    for &(offset, size, _) in &dice {
        require(instruction_sections.iter().any(|s| s.offset <= offset && offset + size <= s.offset + s.size),
                || "data-in-code entry is not contained in an instruction section".into())?;
    }
    let excluded = merge(dice.iter().map(|&(offset, size, _)| (offset, offset + size)).collect());
    let mut candidates = Vec::new();
    for section in &instruction_sections {
        // Widen each intersection to whole words: a data-in-code entry can be unaligned.
        let end_of_section = section.offset + section.size;
        let mut cuts = merge(excluded.iter()
            .filter(|&&(start, end)| overlap(start, end - start, section.offset, section.size))
            .map(|&(start, end)| (section.offset.max(start / 4 * 4), end_of_section.min((end + 3) / 4 * 4))).collect());
        cuts.push((end_of_section, end_of_section));
        let mut cursor = section.offset;
        for (start, end) in cuts {
            if cursor < start {
                candidates.push(CodeRange { offset: cursor, size: start - cursor, vmaddr: section.addr + cursor - section.offset });
            }
            cursor = cursor.max(end);
        }
    }
    if !blockers.is_empty() {
        candidates.clear();
    }
    candidates.sort_by_key(|range| range.offset);
    let find = |wanted: u32| metadata.iter().find(|(command, _)| *command == wanted).map(|(_, region)| *region);
    Ok(Image {
        cpu_type: cpu, subtype_raw: subtype, file_type: filetype, flags, ncmds, sizeofcmds,
        code_signature: find(LC_CODE_SIGNATURE), chained_fixups: find(LC_DYLD_CHAINED_FIXUPS),
        segments, data_in_code: dice, candidate_ranges: candidates, blockers, warnings,
    })
}
