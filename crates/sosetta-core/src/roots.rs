// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Where the control-flow walk may start, read from an image's own metadata.
//!
//! Ported from `seeds`, `unwind_encodings`, `unwind_lsdas`, `landing_pads` and
//! `pointer_targets` in `scripts/route_a_zeta/zeta_userland_code.py`.
//!
//! The linker records a function start for every `__text` atom, jump tables
//! and constant tables included, so a start is a strong root only when a
//! nonzero `__unwind_info` encoding covers it. Everything else found here is a
//! candidate that the walk must first prove.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::image::Image;
use crate::proof::ProofError;

const LC_SYMTAB: u32 = 0x2;
const LC_UNIXTHREAD: u32 = 0x5;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_MAIN: u32 = 0x8000_0028;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;
// DYLD_CHAINED_PTR_ARM64E rebases hold an absolute address; USERLAND and USERLAND24 an offset from __TEXT.
const DYLD_CHAINED_PTR_ARM64E: u16 = 1;
// Standalone kexts: the arm64e bit layout with a vm offset from the image header.
const DYLD_CHAINED_PTR_ARM64E_KERNEL: u16 = 7;
const DYLD_CHAINED_PTR_ARM64E_USERLAND: u16 = 9;
const DYLD_CHAINED_PTR_ARM64E_USERLAND24: u16 = 12;

type Checked<T> = Result<T, ProofError>;

fn fail<T>(message: impl Into<String>) -> Checked<T> {
    Err(ProofError(message.into()))
}

/// Little-endian reads that report a short buffer instead of trusting an offset.
pub(crate) struct Bytes<'a>(pub &'a [u8]);

impl<'a> Bytes<'a> {
    fn array<const N: usize>(&self, at: u128) -> Checked<[u8; N]> {
        usize::try_from(at).ok()
            .and_then(|start| self.0.get(start..start.checked_add(N)?))
            .map(|slice| slice.try_into().unwrap())
            .ok_or_else(|| ProofError("image metadata is truncated".into()))
    }
    pub fn u8(&self, at: u128) -> Checked<u8> {
        self.array::<1>(at).map(|bytes| bytes[0])
    }
    pub fn u16(&self, at: u128) -> Checked<u16> {
        self.array(at).map(u16::from_le_bytes)
    }
    pub fn u32(&self, at: u128) -> Checked<u32> {
        self.array(at).map(u32::from_le_bytes)
    }
    pub fn i32(&self, at: u128) -> Checked<i32> {
        self.array(at).map(i32::from_le_bytes)
    }
    pub fn u64(&self, at: u128) -> Checked<u64> {
        self.array(at).map(u64::from_le_bytes)
    }
}

/// One ULEB128 value of any length; a value above 2^128 saturates, which keeps
/// it outside every address range it could be compared with.
pub(crate) fn uleb128(bytes: &Bytes, mut at: u128, end: u128) -> Checked<(u128, u128)> {
    let (mut value, mut shift) = (0u128, 0u32);
    loop {
        if at >= end {
            return fail("truncated ULEB128");
        }
        let byte = bytes.u8(at)?;
        at += 1;
        let part = u128::from(byte & 0x7F);
        if part != 0 {
            value = if shift >= 128 || part << shift >> shift != part { u128::MAX } else { value | part << shift };
        }
        shift = shift.saturating_add(7);
        if byte & 0x80 == 0 {
            return Ok((value, at));
        }
    }
}

/// The roots an image declares.
pub struct Seeds {
    /// The entry point and the function starts a nonzero unwind encoding covers.
    pub strong: BTreeSet<u64>,
    /// The other function starts and the defined symbols.
    pub weak: BTreeSet<u64>,
    pub starts: BTreeSet<u64>,
}

fn load_commands<'a>(data: &'a [u8], image: &Image) -> Checked<Vec<(u32, u128)>> {
    let bytes = Bytes(data);
    let (mut commands, mut at) = (Vec::new(), 32u128);
    for _ in 0..image.ncmds {
        commands.push((bytes.u32(at)?, at));
        at += u128::from(bytes.u32(at + 4)?);
    }
    Ok(commands)
}

fn text_base(image: &Image) -> Checked<u64> {
    image.segment("__TEXT").map(|segment| segment.vmaddr).ok_or_else(|| ProofError("image has no __TEXT segment".into()))
}

fn unwind_section<'a>(data: &'a [u8], image: &Image) -> Checked<Option<&'a [u8]>> {
    let Some(section) = image.segments.iter().flat_map(|segment| &segment.sections).find(|section| section.name == "__unwind_info")
    else {
        return Ok(None);
    };
    let end = section.offset.checked_add(section.size).filter(|&end| end <= data.len() as u64);
    match end {
        Some(end) => Ok(Some(&data[section.offset as usize..end as usize])),
        None => fail("__unwind_info leaves the file"),
    }
}

pub fn seeds(data: &[u8], image: &Image) -> Checked<Seeds> {
    let bytes = Bytes(data);
    let base = text_base(image)?;
    let (mut starts, mut strong, mut symbols) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for (command, at) in load_commands(data, image)? {
        match command {
            LC_FUNCTION_STARTS => {
                let (offset, length) = (u128::from(bytes.u32(at + 8)?), u128::from(bytes.u32(at + 12)?));
                let (mut cursor, mut address) = (offset, u128::from(base));
                while cursor < offset + length && bytes.u8(cursor)? != 0 {
                    let (delta, next) = uleb128(&bytes, cursor, offset + length)?;
                    cursor = next;
                    address = address.saturating_add(delta);
                    match u64::try_from(address) {
                        Ok(start) => starts.insert(start),
                        Err(_) => return fail("a function start leaves the 64-bit address space"),
                    };
                }
            }
            LC_MAIN => {
                // An entry beyond the address space is no instruction address; the declared-entry
                // check has already refused it.
                if let Some(entry) = base.checked_add(bytes.u64(at + 8)?) {
                    strong.insert(entry);
                }
            }
            LC_UNIXTHREAD => {
                if (bytes.u32(at + 8)?, bytes.u32(at + 12)?) != (6, 68) {
                    return fail("unsupported LC_UNIXTHREAD state");
                }
                strong.insert(bytes.u64(at + 16 + 32 * 8)?);
            }
            LC_SYMTAB => {
                let (symoff, nsyms) = (u128::from(bytes.u32(at + 8)?), u128::from(bytes.u32(at + 12)?));
                for index in 0..nsyms {
                    let kind = bytes.u8(symoff + 16 * index + 4)?;
                    if kind & 0xE0 == 0 && kind & 0xE == 0xE {
                        symbols.insert(bytes.u64(symoff + 16 * index + 8)?);
                    }
                }
            }
            _ => {}
        }
    }
    let covering = unwind_encodings(data, image, base)?;
    for &address in &starts {
        // The nearest unwind entry at or below the start decides.
        if covering.range(..=u128::from(address)).next_back().is_some_and(|(_, &encoding)| encoding != 0) {
            strong.insert(address);
        }
    }
    let weak = starts.union(&symbols).filter(|address| !strong.contains(address)).copied().collect();
    Ok(Seeds { strong, weak, starts })
}

/// Function address -> compact unwind encoding, from `__TEXT,__unwind_info`.
fn unwind_encodings(data: &[u8], image: &Image, base: u64) -> Checked<BTreeMap<u128, u32>> {
    match unwind_section(data, image)? {
        Some(blob) => unwind_blob_encodings(blob, base),
        None => Ok(BTreeMap::new()),
    }
}

/// Function address -> compact unwind encoding, from the bytes of an `__unwind_info` section.
pub(crate) fn unwind_blob_encodings(blob: &[u8], base: u64) -> Checked<BTreeMap<u128, u32>> {
    let mut result = BTreeMap::new();
    let blob = Bytes(blob);
    let (version, common_off, common_count) = (blob.u32(0)?, u128::from(blob.u32(4)?), u128::from(blob.u32(8)?));
    let (index_off, index_count) = (u128::from(blob.u32(20)?), u128::from(blob.u32(24)?));
    if version != 1 {
        return fail("unsupported __unwind_info version");
    }
    // `struct.unpack_from` refuses a table past the end even when it is empty.
    let table = |offset: u128, count: u128| -> Checked<()> {
        if offset + 4 * count > blob.0.len() as u128 { fail("__unwind_info table leaves the section") } else { Ok(()) }
    };
    table(common_off, common_count)?;
    let mut common = Vec::new();
    for index in 0..common_count {
        common.push(blob.u32(common_off + 4 * index)?);
    }
    for index in 0..index_count.saturating_sub(1) {
        let function = u128::from(blob.u32(index_off + 12 * index)?);
        let second = u128::from(blob.u32(index_off + 12 * index + 4)?);
        blob.u32(index_off + 12 * index + 8)?;
        let kind = blob.u32(second)?;
        let (entries_off, count) = (u128::from(blob.u16(second + 4)?), u128::from(blob.u16(second + 6)?));
        if kind == 2 {
            for entry in 0..count {
                let offset = u128::from(blob.u32(second + entries_off + 8 * entry)?);
                result.insert(u128::from(base) + offset, blob.u32(second + entries_off + 8 * entry + 4)?);
            }
        } else if kind == 3 {
            let (local_off, local_count) = (u128::from(blob.u16(second + 8)?), u128::from(blob.u16(second + 10)?));
            table(second + local_off, local_count)?;
            let mut encodings = common.clone();
            for entry in 0..local_count {
                encodings.push(blob.u32(second + local_off + 4 * entry)?);
            }
            for entry in 0..count {
                let packed = blob.u32(second + entries_off + 4 * entry)?;
                let Some(&encoding) = encodings.get((packed >> 24) as usize) else {
                    return fail("__unwind_info names an encoding outside its tables");
                };
                result.insert(u128::from(base) + function + u128::from(packed & 0xFF_FFFF), encoding);
            }
        } else {
            return fail("unsupported __unwind_info page kind");
        }
    }
    Ok(result)
}

/// Function address -> LSDA address, from the LSDA index of an `__unwind_info` blob.
pub(crate) fn unwind_lsdas(blob: &[u8], base: u64) -> Checked<HashMap<u128, u128>> {
    let blob = Bytes(blob);
    let (version, index_off, index_count) = (blob.u32(0)?, u128::from(blob.u32(20)?), u128::from(blob.u32(24)?));
    blob.u32(24)?;
    if version != 1 {
        return fail("unsupported __unwind_info version");
    }
    let mut result = HashMap::new();
    if index_count < 2 {
        return Ok(result);
    }
    let first = u128::from(blob.u32(index_off + 8)?);
    let last = u128::from(blob.u32(index_off + 12 * (index_count - 1) + 8)?);
    let mut at = first;
    while at < last {
        let (function, lsda) = (u128::from(blob.u32(at)?), u128::from(blob.u32(at + 4)?));
        result.insert(u128::from(base) + function, u128::from(base) + lsda);
        at += 8;
    }
    Ok(result)
}

/// One call-site table value of the Itanium C++ ABI exception table.
fn encoded(table: &Bytes, at: u128, encoding: u8) -> Checked<(i128, u128)> {
    match encoding {
        0x01 => {
            let (value, next) = uleb128(table, at, table.0.len() as u128)?;
            Ok((i128::try_from(value).unwrap_or(i128::MAX), next))
        }
        0x03 => Ok((i128::from(table.u32(at)?), at + 4)),
        0x0B => Ok((i128::from(table.i32(at)?), at + 4)),
        other => fail(format!("unsupported LSDA call-site encoding {other:#x}")),
    }
}

/// Landing pads of one LSDA in a standalone image, whose reads past the
/// mapped bytes stop at the end of the file, as slices do.
fn landing_pads(data: &[u8], image: &Image, function: u128, lsda: u128, pads: &mut BTreeSet<u64>) -> Checked<()> {
    let Some(offset) = u64::try_from(lsda).ok().and_then(|address| image.offset_of(address, 1)) else {
        return fail(format!("address {lsda:#x} is not file-backed"));
    };
    lsda_landing_pads(function, lsda, |length| {
        let end = (offset as u128).saturating_add(length).min(data.len() as u128);
        Ok(&data[offset as usize..end as usize])
    }, pads)
}

/// Landing pads of one LSDA, with LPStart at the function; `read(length)`
/// returns the bytes at the LSDA. Pads outside the 64-bit address space cannot
/// be instruction addresses and are dropped.
pub(crate) fn lsda_landing_pads<'d>(function: u128, lsda: u128, read: impl Fn(u128) -> Checked<&'d [u8]>,
                                    pads: &mut BTreeSet<u64>) -> Checked<()> {
    let header = Bytes(read(32)?);
    let limit = header.0.len() as u128;
    if header.u8(0)? != 0xFF {
        return fail(format!("LSDA at {lsda:#x} has an explicit LPStart"));
    }
    let mut at = 1u128;
    if header.u8(at)? != 0xFF {
        at = uleb128(&header, at + 1, limit)?.1;
    } else {
        at += 1;
    }
    let call_site_encoding = header.u8(at)?;
    let (length, next) = uleb128(&header, at + 1, limit)?;
    at = next;
    let table = Bytes(read(at.saturating_add(length))?);
    while at < table.0.len() as u128 {
        at = encoded(&table, at, call_site_encoding)?.1;
        at = encoded(&table, at, call_site_encoding)?.1;
        let (pad, next) = encoded(&table, at, call_site_encoding)?;
        at = uleb128(&table, next, table.0.len() as u128)?.1;
        if pad != 0 {
            if let Ok(address) = u64::try_from((function as i128).saturating_add(pad)) {
                pads.insert(address);
            }
        }
    }
    Ok(())
}

/// Entry points of `S_SYMBOL_STUBS` sections in a standalone image, strided by
/// each section's declared stub size (`reserved2`).
pub fn image_stub_entries(image: &Image) -> BTreeSet<u64> {
    const S_SYMBOL_STUBS: u32 = 8;
    let mut entries = BTreeSet::new();
    for segment in &image.segments {
        for section in &segment.sections {
            if section.flags & 0xFF == S_SYMBOL_STUBS && section.reserved2 != 0 && section.reserved2 % 4 == 0 {
                let end = u128::from(section.addr) + u128::from(section.size);
                entries.extend((u128::from(section.addr)..end).step_by(section.reserved2 as usize).map(|entry| entry as u64));
            }
        }
    }
    entries
}

/// Exception landing pads named by the LSDAs that the image's `__unwind_info` lists.
pub fn image_landing_pads(data: &[u8], image: &Image) -> Checked<BTreeSet<u64>> {
    let mut pads = BTreeSet::new();
    let Some(blob) = unwind_section(data, image)? else { return Ok(pads) };
    for (function, lsda) in unwind_lsdas(blob, text_base(image)?)? {
        landing_pads(data, image, function, lsda, &mut pads)?;
    }
    Ok(pads)
}

/// Rebase targets of LC_DYLD_CHAINED_FIXUPS (arm64e, kernel, userland and userland24 chains).
pub fn pointer_targets(data: &[u8], image: &Image) -> Checked<BTreeSet<u64>> {
    let bytes = Bytes(data);
    let base = text_base(image)?;
    let mut targets = BTreeSet::new();
    for (command, at) in load_commands(data, image)? {
        if command != LC_DYLD_CHAINED_FIXUPS {
            continue;
        }
        let offset = u128::from(bytes.u32(at + 8)?);
        let (version, starts_offset) = (bytes.u32(offset)?, u128::from(bytes.u32(offset + 4)?));
        if version != 0 {
            return fail("unsupported chained fixups version");
        }
        let starts = offset + starts_offset;
        for index in 0..u128::from(bytes.u32(starts)?) {
            let info_offset = u128::from(bytes.u32(starts + 4 + 4 * index)?);
            if info_offset == 0 {
                continue;
            }
            let seg = starts + info_offset;
            let (page_size, pointer_format) = (u128::from(bytes.u16(seg + 4)?), bytes.u16(seg + 6)?);
            let (segment_offset, page_count) = (bytes.u64(seg + 8)?, u128::from(bytes.u16(seg + 20)?));
            if !matches!(pointer_format, DYLD_CHAINED_PTR_ARM64E | DYLD_CHAINED_PTR_ARM64E_KERNEL
                                         | DYLD_CHAINED_PTR_ARM64E_USERLAND | DYLD_CHAINED_PTR_ARM64E_USERLAND24) {
                return fail(format!("unsupported chained pointer format {pointer_format}"));
            }
            let absolute = pointer_format == DYLD_CHAINED_PTR_ARM64E;
            let Some(segment) = image.segments.iter()
                .find(|segment| i128::from(segment.vmaddr) - i128::from(base) == i128::from(segment_offset))
            else {
                return fail("chained fixups name a segment the image does not have");
            };
            for page in 0..page_count {
                let start = bytes.u16(seg + 22 + 2 * page)?;
                if start == 0xFFFF {
                    continue;
                }
                let mut cursor = u128::from(segment.fileoff) + page * page_size + u128::from(start);
                loop {
                    let value = bytes.u64(cursor)?;
                    if value >> 62 & 1 == 0 {
                        // A rebase: authenticated ones hold a 32-bit offset from __TEXT.
                        let target = if value >> 63 != 0 {
                            base.checked_add(value & 0xFFFF_FFFF)
                        } else {
                            (if absolute { 0 } else { base }).checked_add(value & 0x7FF_FFFF_FFFF)
                        };
                        if let Some(target) = target {
                            targets.insert(target);
                        }
                    }
                    let step = u128::from(value >> 51 & 0x7FF);
                    if step == 0 {
                        break;
                    }
                    cursor += 8 * step;
                }
            }
        }
    }
    Ok(targets)
}
