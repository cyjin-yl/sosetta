// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Whole-ISA Sosetta audit and subcache island-pool planning for dyld shared caches.
//!
//! Supports both `PlanMode::ReferenceV1` (the retired Python planner with
//! stricter shared pool ownership) and `PlanMode::PostRiir` (Call-Graph SCC
//! `exclusive_analysis`, multiple owned RX zero-slack spans, and four-way
//! `RuntimeTier` overflow classification).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::dyld_cache::{self, Cache, CacheError, FileResolver, Image};
use crate::image::Section;
use crate::islands::{self, Allocator, ConsumerClosure, LiveExclusive, Pool};
use crate::json::{hex, Json};
use crate::pauth;
use crate::proof::{self, Grade, Insns, Proof, Roots};
use crate::rules::{self, LoweringKind, FRAME};
use crate::runtime_tier::{self, RuntimeTier};
use crate::pacga::Policy;
use crate::stage2::{self, PlanMode};
use crate::verdict::{self, Status, Verdict};

pub const SCHEMA: &str = "sosetta-cache-audit-v1";
const VM_PROT_WRITE: u32 = 2;
const VM_PROT_EXECUTE: u32 = 4;
/// `DYLD_CACHE_MAPPING_TEXT_STUBS`: the mapping holds the cache's stub island.
const MAPPING_TEXT_STUBS: u64 = 1 << 3;

type Checked<T> = Result<T, CacheError>;

/// Trailing zero slack at the end of a subcache file's executable mapping (primary span).
pub fn subcache_pool(cache: &Cache, file: usize) -> Checked<Option<Pool>> {
    let cache_file = &cache.files[file];
    let executable: Vec<_> = cache_file.mappings.iter()
        .filter(|mapping| mapping.initprot & VM_PROT_EXECUTE != 0)
        .collect();
    let [mapping] = executable[..] else { return Ok(None) };
    if (mapping.initprot | mapping.maxprot) & VM_PROT_WRITE != 0 {
        return Ok(None);
    }
    let (signature, signature_size) = (u128::from(cache_file.signature.0), u128::from(cache_file.signature.1));
    let (offset, size) = (u128::from(mapping.fileoff), u128::from(mapping.size));
    if signature < offset + size && offset < signature + signature_size {
        return Ok(None);
    }
    let view = &cache_file.data[mapping.fileoff as usize..(offset + size) as usize];
    let nonzero_end = view.iter().rposition(|&byte| byte != 0).map_or(0, |last| last as u64 + 1);
    // Zero bytes are owned just as nonzero bytes are. This includes segments,
    // sections, headers and known cache metadata, not only declared DICE, and
    // includes images outside the caller's selection.
    let region = cache.regions.binary_search_by_key(&mapping.address, |region| region.address)
        .expect("a cache mapping has a region");
    let protected_end = cache.pool_protection()?.region_ends[region].saturating_sub(mapping.fileoff);
    let used = u128::from(nonzero_end.max(protected_end));
    let start = (used + u128::from(islands::GUARD_BYTES)).div_ceil(u128::from(islands::ALIGN)) * u128::from(islands::ALIGN);
    if start >= u128::from(mapping.size) {
        return Ok(None);
    }
    let start = start as u64;
    let pool_size = (mapping.size - start) / 4 * 4;
    if pool_size == 0 {
        return Ok(None);
    }
    Ok(Some(Pool { segment: cache_file.name.clone(), vmaddr: mapping.address + start, fileoff: mapping.fileoff + start, size: pool_size }))
}

/// Whether a mapping of `file` holds the cache's stub island. Its zero tail
/// is not lent: every entry of a stub island mapping is a stub or unused.
pub(crate) fn holds_stub_island(cache: &Cache, file: usize) -> bool {
    cache.files[file].slid.iter().any(|slid| slid.flags & MAPPING_TEXT_STUBS != 0)
}

/// The island pools of every cache file, in one pass over the images.
///
/// For each file with exactly one non-writable executable mapping below its
/// code signature, in this order:
/// 1. the primary mapping-tail pool (`subcache_pool`), after every image-owned
///    byte and every known cache metadata range;
/// 2. all-zero gaps between the end of a regular executable code section and
///    the next section of its segment, provided no other image, any section,
///    header or known cache metadata owns the gap.
///
/// What makes a byte padding is who owns it. A section owns its bytes, zero or
/// not: a zero-valued literal or table tail reads the same as padding and
/// nothing here tracks what code reads. A segment owns its bytes outside its
/// sections, of which only (2) is taken. Outside images a cache has tables and
/// stub islands of its own, some with zero-valued entries. Being zero and
/// bounded by two images does not establish ownership, so inter-image gaps
/// are left alone. The distinct tail policy is shared with the writer.
pub fn subcache_pools(cache: &Cache) -> Checked<Vec<Vec<(Pool, Option<String>)>>> {
    // The one executable mapping of each file that may hold pools.
    let mappings: Vec<Option<&dyld_cache::Mapping>> = cache.files.iter().map(|cache_file| {
        let executable: Vec<_> = cache_file.mappings.iter()
            .filter(|mapping| mapping.initprot & VM_PROT_EXECUTE != 0)
            .collect();
        let [mapping] = executable[..] else { return None };
        if (mapping.initprot | mapping.maxprot) & VM_PROT_WRITE != 0 { return None; }
        let (signature, signature_size) = (u128::from(cache_file.signature.0), u128::from(cache_file.signature.1));
        let (offset, size) = (u128::from(mapping.fileoff), u128::from(mapping.size));
        (!(signature < offset + size && offset < signature + signature_size)).then_some(mapping)
    }).collect();
    let mut by_address: Vec<(u64, usize)> = mappings.iter().enumerate()
        .filter_map(|(file, mapping)| mapping.map(|mapping| (mapping.address, file))).collect();
    by_address.sort_unstable();
    // Every mapping intersection, including when a segment starts before a
    // mapping or reaches another file. Looking only at its start loses owners.
    let place = |address: u64, size: u64| -> Vec<(usize, u64, u64)> {
        let (low, high) = (u128::from(address), u128::from(address) + u128::from(size));
        by_address.iter().filter_map(|&(_, file)| {
            let mapping = mappings[file]?;
            let start = low.max(u128::from(mapping.address));
            let end = high.min(u128::from(mapping.address) + u128::from(mapping.size));
            (start < end).then(|| (file,
                mapping.fileoff + (start - u128::from(mapping.address)) as u64,
                mapping.fileoff + (end - u128::from(mapping.address)) as u64))
        }).collect()
    };

    // Per file: what images own, and the gaps after their regular code sections.
    let mut owned: Vec<Vec<(u64, u64, usize, usize)>> = vec![Vec::new(); cache.files.len()];
    let mut protected = cache.pool_protection()?.metadata.clone();
    let mut after_code: Vec<Vec<(u64, u64, usize, usize, String)>> = vec![Vec::new(); cache.files.len()];
    for (owner, (address, path)) in cache.images.iter().enumerate() {
        let image = Image::parse(cache, *address, path)?;
        let commands = u32::from_le_bytes(cache.read(i128::from(*address) + 20, 4)?.try_into().unwrap());
        for (file, low, high) in place(*address, 32 + u64::from(commands)) {
            protected[file].push((low, high));
        }
        for (segment_index, (_, segment)) in image.segments.iter().enumerate() {
            for (file, low, high) in place(segment.vmaddr, segment.vmsize) {
                owned[file].push((low, high, owner, segment_index));
            }
        }
        let fips = image.sections.iter().any(|section| section.name == "__fips_hmacs");
        let mut sections: Vec<&dyld_cache::Section> = image.sections.iter().chain(&image.selector_sections).collect();
        sections.sort_by_key(|section| section.addr);
        for (index, section) in sections.iter().enumerate() {
            // A section the builder moved out of its segment is still the image's.
            for (file, low, high) in place(section.addr, section.size) {
                protected[file].push((low, high));
            }
            let regular_code = section.flags & dyld_cache::INSTRUCTIONS != 0
                && section.flags & 0xFF == 0
                && !islands::is_excluded_slack_section_name(&section.name)
                && !(fips && section.name == "__text");
            let Some((segment_index, (_, segment))) = image.segments.iter().enumerate()
                .find(|(_, (name, _))| regular_code && *name == section.segment) else { continue };
            let segment_end = u128::from(segment.vmaddr) + u128::from(segment.vmsize);
            let section_end = u128::from(section.addr) + u128::from(section.size);
            let next = sections.get(index + 1).map_or(segment_end, |next| u128::from(next.addr).min(segment_end));
            if section_end < next {
                for (file, low, high) in place(section_end as u64, (next - section_end) as u64) {
                    after_code[file].push((low, high, owner, segment_index, format!("{path}:{}", section.name)));
                }
            }
        }
    }

    let mut pools = Vec::with_capacity(cache.files.len());
    for (file, cache_file) in cache.files.iter().enumerate() {
        let mut out: Vec<(Pool, Option<String>)> = Vec::new();
        let Some(mapping) = mappings[file] else {
            pools.push(out);
            continue;
        };
        let primary = subcache_pool(cache, file)?;
        let limit = primary.as_ref().map_or(mapping.fileoff + mapping.size, |pool| pool.fileoff)
            .min(cache_file.signature.0);
        out.extend(primary.map(|pool| (pool, None)));

        let mut candidates = std::mem::take(&mut after_code[file]);
        candidates.sort_unstable();
        // Candidate starts (including the taken clamp) never decrease.
        // Retire expired prefixes; ranges further on can still be nested.
        protected[file].sort_unstable();
        owned[file].sort_unstable();
        let mut metadata = protected[file].as_slice();
        let mut segments = owned[file].as_slice();
        let mut taken = 0u64;
        for (low, high, owner, segment, label) in candidates {
            let (low, high) = (low.max(taken), high.min(limit));
            if low >= high { continue; }
            while metadata.first().is_some_and(|&(_, end)| end <= low) {
                metadata = &metadata[1..];
            }
            if metadata.first().is_some_and(|&(start, _)| start < high) { continue; }
            while segments.first().is_some_and(|&(_, end, _, _)| end <= low) {
                segments = &segments[1..];
            }
            // Exempt precisely this segment. An overlapping second segment
            // of the same image is still an owner, even inside a larger one.
            if segments.iter().take_while(|entry| entry.0 < high).any(|&(_, end, other, other_segment)|
                (other, other_segment) != (owner, segment) && low < end) {
                continue;
            }
            if cache_file.data[low as usize..high as usize].iter().any(|&byte| byte != 0) {
                continue;
            }
            let start = (low + islands::GUARD_BYTES).div_ceil(islands::ALIGN) * islands::ALIGN;
            let end = high & !3;
            if start >= end {
                continue;
            }
            taken = high;
            out.push((Pool {
                segment: cache_file.name.clone(),
                vmaddr: mapping.address + (start - mapping.fileoff),
                fileoff: start,
                size: end - start,
            }, Some(label)));
        }
        pools.push(out);
    }
    Ok(pools)
}

fn kind_name(kind: LoweringKind) -> &'static str {
    match kind {
        LoweringKind::Inline => "inline",
        LoweringKind::Island => "island",
    }
}

struct Site {
    va: u64,
    word: u32,
    blocker: Option<String>,
}

#[derive(Default)]
struct Group {
    sites: usize,
    instructions: BTreeMap<String, usize>,
    reasons: BTreeMap<String, usize>,
    runtime_tiers: BTreeMap<&'static str, usize>,
}

/// Word-aligned intervals excluded by `LC_DATA_IN_CODE` (`[low, high)`).
///
/// Any byte declared as data excludes its whole A64 word before decoders,
/// jump-table recognition, root derivation or cross-image coverage see it.
fn excluded_data_ranges(image: &Image) -> Vec<(u128, u128)> {
    let mut excluded: Vec<(u128, u128)> = Vec::new();
    for entry in &image.data_in_code {
        let low = u128::from(entry.addr) & !3;
        let high = (u128::from(entry.addr) + u128::from(entry.size) + 3) & !3;
        match excluded.last_mut() {
            Some(previous) if low <= previous.1 => previous.1 = previous.1.max(high),
            _ => excluded.push((low, high)),
        }
    }
    excluded
}

/// Candidate instruction spans of `sections` after carving out `excluded` DICE words.
fn candidate_code_spans(sections: &[dyld_cache::CodeSection], excluded: &[(u128, u128)]) -> Vec<Section> {
    let mut spans = Vec::new();
    for code in sections {
        let (low, high) = (u128::from(code.section.addr), u128::from(code.section.addr) + u128::from(code.section.size));
        let mut cursor = low;
        let mut push = |start: u128, end: u128| {
            if start < end {
                spans.push(Section {
                    name: code.section.name.clone(), segment: code.section.segment.clone(), addr: start as u64,
                    size: (end - start) as u64, offset: code.offset + (start - low) as u64,
                    flags: code.section.flags, align: 0, reloff: 0, nreloc: 0, reserved2: code.section.reserved2,
                });
            }
        };
        for &(start, end) in excluded {
            if end <= cursor || start >= high {
                continue;
            }
            push(cursor, start.max(low));
            cursor = cursor.max(end.min(high));
        }
        push(cursor, high);
    }
    spans
}

/// Code that some proof of the cache owns: the DICE-excluded instruction spans
/// of every image and the stub islands (`instruction_geometry` and the island
/// list of `prove-zeta-dyld-cache.py`). Images of a cache call each other and
/// the islands directly, so a walk that reaches one of these ranges has left
/// its image for other code, not for nowhere, while a `LC_DATA_IN_CODE` hole
/// is never mistaken for code owned by another proof.
pub fn cache_code_ranges(cache: &Cache) -> Checked<Vec<(u64, u64)>> {
    let mut ranges = Vec::new();
    for (address, path) in &cache.images {
        let image = Image::parse(cache, *address, path)?;
        let sections = image.instruction_sections()?;
        let excluded = excluded_data_ranges(&image);
        for span in candidate_code_spans(&sections, &excluded) {
            ranges.push((span.addr, span.addr.saturating_add(span.size)));
        }
    }
    for cache_file in &cache.files {
        ranges.extend(cache_file.slid.iter().filter(|slid| slid.flags & MAPPING_TEXT_STUBS != 0)
            .map(|slid| (slid.mapping.address, slid.mapping.address.saturating_add(slid.mapping.size))));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (low, high) in ranges {
        if low >= high {
            continue;
        }
        match merged.last_mut() {
            Some((_, prev_high)) if low <= *prev_high => *prev_high = (*prev_high).max(high),
            _ => merged.push((low, high)),
        }
    }
    Ok(merged)
}

/// One 16-byte entry of a stub island, by what it is.
///
/// The islands of a cache hold only these: three ways to reach an address in
/// an image (`adrp`+`add`, or `adr` and a multiple of 2 MiB added or
/// subtracted, for targets `adrp` cannot name from there) and the
/// authenticated stub that loads its target from a pointer.
fn stub_form(words: [u32; 4], at: u64) -> (&'static str, Option<u64>) {
    let page = |word: u32| ((i64::from(word) << 40 >> 45 << 2) | i64::from(word >> 29 & 3)) as u64;
    match words {
        [0, 0, 0, 0] => ("zero", None),
        [adrp, add, 0xd61f_0200, 0xd420_0020] if adrp & 0x9f00_001f == 0x9000_0010 && add & 0xff80_03ff == 0x9100_0210 => {
            let offset = u64::from(add >> 10 & 0xfff) << if add & 1 << 22 == 0 { 0 } else { 12 };
            ("adrp_add_br", Some((at & !0xfff).wrapping_add(page(adrp) << 12).wrapping_add(offset)))
        }
        [adr, mov, far, 0xd61f_0200] if adr & 0x9f00_001f == 0x1000_0010 && mov & 0xffe0_001f == 0xd280_0011
            && far & !0x4000_0000 == 0x8b11_5610 => {
            let (near, far_bytes) = (at.wrapping_add(page(adr)), u64::from(mov >> 5 & 0xffff) << 21);
            if far == 0x8b11_5610 {
                ("adr_mov_add_br", Some(near.wrapping_add(far_bytes)))
            } else {
                ("adr_mov_sub_br", Some(near.wrapping_sub(far_bytes)))
            }
        }
        [adrp, add, 0xf940_0230, 0xd71f_0a11] if adrp & 0x9f00_001f == 0x9000_0011 && add & 0xff80_03ff == 0x9100_0231 =>
            ("adrp_add_ldr_braa", None),
        // The writer's equal-width plain-pointer form. It remains an owned
        // indirect stub when the signed output is reopened for verification.
        [adrp, add, 0xf940_0230, 0xd61f_0200] if adrp & 0x9f00_001f == 0x9000_0011 && add & 0xff80_03ff == 0x9100_0231 =>
            ("adrp_add_ldr_br", None),
        _ => ("other", None),
    }
}

/// A stub island mapped from the start of its file begins with the page that
/// holds the file's cache header; its entries follow. That is how the islands
/// of a real cache lie, one to a file. An island mapped from anywhere else has
/// no header in it.
fn island_header_bytes(mapping: &dyld_cache::Mapping) -> u64 {
    if mapping.fileoff == 0 { 0x4000 } else { 0 }
}

/// One 16-byte entry of a stub island: where it is in its file, its address,
/// its form and, for a direct stub, where it goes.
pub(crate) struct IslandEntry {
    pub offset: u64,
    pub address: u64,
    pub form: &'static str,
    pub target: Option<u64>,
}

/// Every entry of the stub islands that `file` holds.
///
/// An island is 16-byte entries from its header page, if it has one, to its
/// end. A header page with a stub in it is refused: entries are read from the
/// page after it, and a stub before that would be passed over without a word.
pub(crate) fn island_entries(cache: &Cache, file: usize) -> Checked<Vec<IslandEntry>> {
    let cache_file = &cache.files[file];
    let mut entries = Vec::new();
    for slid in cache_file.slid.iter().filter(|slid| slid.flags & MAPPING_TEXT_STUBS != 0) {
        let (address, size, header) = (slid.mapping.address, slid.mapping.size, island_header_bytes(&slid.mapping));
        if slid.mapping.initprot != 5 || slid.mapping.maxprot != 5
            || address % 16 != 0 || slid.mapping.fileoff % 16 != 0
        {
            return Err(CacheError(format!(
                "{}: stub island {address:#x} must be an aligned read/execute-only mapping", cache_file.name)));
        }
        let bytes = usize::try_from(slid.mapping.fileoff).ok().zip(usize::try_from(size).ok())
            .and_then(|(start, size)| cache_file.data.get(start..start.checked_add(size)?))
            .filter(|_| size >= header && size % 16 == 0)
            .ok_or_else(|| CacheError(format!(
                "{}: stub island {address:#x} is not a whole number of 16-byte entries after its header page", cache_file.name)))?;
        // The mapping flag cannot turn an image's data, a section, or cache
        // metadata into instructions. Reuse the ownership index that also
        // keeps island/helper allocation out of those bytes. It includes
        // unselected images and protects zero-valued ownership as well.
        let region = cache.regions.binary_search_by_key(&address, |region| region.address)
            .expect("a cache mapping has a region");
        if cache.pool_protection()?.region_ends[region] > slid.mapping.fileoff + header {
            return Err(CacheError(format!(
                "{}: stub island {address:#x} entries overlap image-owned bytes or cache metadata", cache_file.name)));
        }
        for (slot, entry) in bytes.chunks_exact(16).enumerate() {
            let offset = 16 * slot as u64;
            let words: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(entry[4 * i..4 * i + 4].try_into().expect("four bytes")));
            let (form, target) = stub_form(words, address + offset);
            if offset >= header {
                entries.push(IslandEntry { offset: slid.mapping.fileoff + offset, address: address + offset, form, target });
            } else if !matches!(form, "zero" | "other") {
                return Err(CacheError(format!(
                    "{}: stub island {address:#x} has a stub at {:#x}, inside its header page", cache_file.name, address + offset)));
            }
        }
    }
    Ok(entries)
}

/// What a cache pass keeps of each image's proof, so that it can check
/// afterwards that every address a walk left its image for is code another
/// proof established (`zeta_closure.close` of the whole-cache prover).
///
/// An accepted walk that ends in another image's instruction section has only
/// shown that the address lies in that section. Whether an instruction starts
/// there is the other image's proof to say.
pub(crate) struct ImageProofRecord {
    image_path: String,
    sections: Vec<(u64, u64, Vec<u64>)>,
    reached: Vec<u64>,
}

pub struct Links {
    coverage: Vec<(u64, u64)>,
    images: Vec<String>,
    /// Audited instruction sections: begin, end, image and one bit per word,
    /// set where the image's proof holds an instruction.
    sections: Vec<(u64, u64, usize, Vec<u64>)>,
    /// The addresses each image's accepted walks ended at.
    reached: Vec<(usize, Vec<u64>)>,
}

impl Links {
    pub fn new(cache: &Cache) -> Checked<Links> {
        Ok(Links { coverage: cache_code_ranges(cache)?, images: Vec::new(), sections: Vec::new(), reached: Vec::new() })
    }

    /// The image's proof against the code of the whole cache, as the default
    /// audit builds it, for the cache writer.
    pub(crate) fn prove<'c>(&self, cache: &'c Cache, image_path: &str, slide_targets: Option<&[u64]>)
        -> Checked<Option<(usize, Vec<dyld_cache::CodeSection>, Proof<'c>)>> {
        Ok(build_image_proof_with_coverage(cache, image_path, slide_targets, Some(&self.coverage))?
            .map(|(file, sections, proof, _)| (file, sections, proof)))
    }

    /// Build a compact proof record without mutating `self` (for parallel proving).
    pub(crate) fn build_record(image_path: &str, sections: &[dyld_cache::CodeSection], proof: &Proof) -> ImageProofRecord {
        let mut sec_bits: Vec<(u64, u64, Vec<u64>)> = Vec::with_capacity(sections.len());
        for code in sections {
            let bits = vec![0u64; (code.section.size as usize / 4).div_ceil(64)];
            sec_bits.push((code.section.addr, code.section.addr.saturating_add(code.section.size), bits));
        }
        for (_, va) in proof.insns.iter().filter(|&(index, _)| proof.code[index].is_some()) {
            let section = sec_bits.iter_mut().find(|section| section.0 <= va && va < section.1)
                .expect("a proven word lies in one of its image's instruction sections");
            let word = ((va - section.0) / 4) as usize;
            section.2[word / 64] |= 1 << (word % 64);
        }
        ImageProofRecord {
            image_path: image_path.to_owned(),
            sections: sec_bits,
            reached: proof.reached.iter().copied().collect(),
        }
    }

    /// Insert a previously built proof record in deterministic image order.
    pub(crate) fn insert_record(&mut self, record: ImageProofRecord) {
        let image = self.images.len();
        self.images.push(record.image_path);
        for (begin, end, bits) in record.sections {
            self.sections.push((begin, end, image, bits));
        }
        self.reached.push((image, record.reached));
    }



    /// The stub island entry holding `address`: its form and where it goes.
    fn stub(cache: &Cache, address: u64) -> Option<(&'static str, Option<u64>)> {
        let slid = cache.files.iter().flat_map(|file| &file.slid)
            .find(|slid| slid.flags & MAPPING_TEXT_STUBS != 0 && (address.wrapping_sub(slid.mapping.address)) < slid.mapping.size)?;
        let offset = address - slid.mapping.address;
        if offset < island_header_bytes(&slid.mapping) || offset % 16 != 0 {
            return Some(("not_an_entry", None));
        }
        let bytes = cache.read(i128::from(address), 16).ok()?;
        let words: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("four bytes")));
        Some(stub_form(words, address))
    }

    /// What the proofs of this pass say about `target`.
    fn kind(&self, cache: &Cache, target: u64) -> (&'static str, Option<usize>) {
        if target & 3 != 0 {
            return ("misaligned", None);
        }
        let position = self.sections.partition_point(|section| section.0 <= target);
        if let Some((begin, _, image, bits)) = position.checked_sub(1).map(|at| &self.sections[at]).filter(|section| target < section.1) {
            let word = ((target - begin) / 4) as usize;
            let proven = bits[word / 64] >> (word % 64) & 1 == 1;
            return (if proven { "proven_code" } else { "not_proven_by_its_image" }, Some(*image));
        }
        match Links::stub(cache, target) {
            Some(("zero" | "other" | "not_an_entry", _)) => ("island_not_a_stub", None),
            Some(_) => ("island_stub", None),
            None => {
                let position = self.coverage.partition_point(|&(begin, _)| begin <= target);
                if position > 0 && target < self.coverage[position - 1].1 { ("unaudited_image", None) } else { ("outside_cache_code", None) }
            }
        }
    }

    /// The cache-level account: every edge out of an image and every direct
    /// island stub, by what stands at its target.
    pub(crate) fn report(&mut self, cache: &Cache) -> Checked<Json> {
        self.sections.sort_unstable_by_key(|section| section.0);
        let closes = |kind: &str| matches!(kind, "proven_code" | "island_stub");
        let (mut edges, mut by_kind, mut open, mut records) = (0usize, BTreeMap::new(), 0usize, Vec::new());
        let mut targets = BTreeSet::new();
        for (image, reached) in &self.reached {
            for &target in reached {
                let (kind, owner) = self.kind(cache, target);
                edges += 1;
                targets.insert(target);
                *by_kind.entry(kind).or_insert(0usize) += 1;
                if !closes(kind) {
                    open += 1;
                    if records.len() < 16 {
                        let mut record = Json::object().with("from", self.images[*image].clone()).with("target", hex(target)).with("kind", kind);
                        if let Some(owner) = owner {
                            record.set("owner", self.images[owner].clone());
                        }
                        records.push(record);
                    }
                }
            }
        }
        let (mut forms, mut stub_targets, mut open_stubs, mut stub_records) = (BTreeMap::new(), BTreeMap::new(), 0usize, Vec::new());
        let (mut islands, mut island_bytes) = (0usize, 0u64);
        for (file, cache_file) in cache.files.iter().enumerate() {
            for slid in cache_file.slid.iter().filter(|slid| slid.flags & MAPPING_TEXT_STUBS != 0) {
                islands += 1;
                island_bytes += slid.mapping.size;
            }
            for entry in island_entries(cache, file)? {
                *forms.entry(entry.form).or_insert(0usize) += 1;
                let Some(target) = entry.target else { continue };
                let (kind, owner) = self.kind(cache, target);
                *stub_targets.entry(kind).or_insert(0usize) += 1;
                if !closes(kind) {
                    open_stubs += 1;
                    if stub_records.len() < 16 {
                        let mut record = Json::object().with("stub", hex(entry.address)).with("target", hex(target)).with("kind", kind);
                        if let Some(owner) = owner {
                            record.set("owner", self.images[owner].clone());
                        }
                        stub_records.push(record);
                    }
                }
            }
        }
        Ok(Json::object()
            .with("scope", "audited-images")
            .with("edges", edges)
            .with("distinct_targets", targets.len())
            .with("edges_by_target", Json::from(by_kind))
            .with("open_edges", open)
            .with("open_edge_records", Json::List(records))
            .with("stub_islands", Json::object()
                .with("mappings", islands)
                .with("bytes", island_bytes)
                .with("entries_by_form", Json::from(forms))
                .with("direct_stubs_by_target", Json::from(stub_targets))
                .with("open_direct_stubs", open_stubs)
                .with("open_direct_stub_records", Json::List(stub_records)))
            .with("closed", open == 0 && open_stubs == 0))
    }
}

fn build_image_proof_with_coverage<'c>(
    cache: &'c Cache,
    image_path: &str,
    slide_targets: Option<&[u64]>,
    coverage: Option<&[(u64, u64)]>,
) -> Checked<Option<(usize, Vec<dyld_cache::CodeSection>, Proof<'c>, BTreeMap<&'static str, usize>)>> {
    let Some(&(address, _)) = cache.images.iter().find(|(_, path)| path == image_path) else {
        return Err(CacheError(format!("image not found in shared cache: {image_path}")));
    };
    let image = Image::parse(cache, address, image_path)?;
    let sections = image.instruction_sections()?;
    if sections.is_empty() {
        return Ok(None);
    }
    let file = sections[0].file;
    let data = &cache.files[file].data;
    let (strong, weak, starts) = image.roots()?;
    let ordered = vec![(Grade::Landing, image.landing_pads()?), (Grade::Stub, image.stub_entries()?)];
    let excluded = excluded_data_ranges(&image);
    let is_data = |address: u64| {
        let address = u128::from(address);
        let position = excluded.partition_point(|&(low, _)| low <= address);
        position > 0 && address < excluded[position - 1].1
    };
    if let Some(&address) = strong.iter().chain(&weak).chain(&starts)
        .chain(ordered.iter().flat_map(|(_, entries)| entries)).find(|&&address| is_data(address))
    {
        return Err(CacheError(format!("{image_path}: declared code root {address:#x} overlaps data-in-code")));
    }
    let spans = candidate_code_spans(&sections, &excluded);
    let insns = Insns::new(data, &spans.iter().collect::<Vec<_>>()).with_section_ends(sections.iter()
        .map(|code| u128::from(code.section.addr) + u128::from(code.section.size)));
    let mut pointers = BTreeSet::new();
    if let Some(targets) = slide_targets.filter(|targets| !targets.is_empty()) {
        for code in &sections {
            let (low, high) = (code.section.addr, u128::from(code.section.addr) + u128::from(code.section.size));
            let first = targets.partition_point(|&target| target < low);
            let last = targets.partition_point(|&target| u128::from(target) < high);
            pointers.extend(targets[first..last].iter().filter(|&&target| target & 3 == 0 && !is_data(target)));
        }
    }
    // Code other proofs own (`Coverage`). Both per-image candidate spans and
    // cache-wide ranges exclude `LC_DATA_IN_CODE` holes so declared data is
    // never mistaken for code owned by another proof.
    let external: Vec<(u64, u64)> = match coverage {
        Some(ranges) => ranges.to_vec(),
        None => {
            let mut own: Vec<(u64, u64)> = spans.iter()
                .map(|span| (span.addr, span.addr.saturating_add(span.size))).collect();
            own.sort_unstable();
            own
        }
    };
    let declared = BTreeMap::from([
        ("unwind_covered_starts", strong.len()), ("uncovered_starts_and_symbols", weak.len()),
        ("function_starts", starts.len()), ("slide_pointers", pointers.len()),
        ("landing_pads", ordered[0].1.len()), ("stubs", ordered[1].1.len()),
    ]);
    let roots = Roots { strong, weak, starts, pointers, ordered, guard_entries: BTreeSet::new(), external };
    let proof = proof::prove_roots(insns, &FileResolver { cache, file }, &roots, true)?;
    Ok(Some((file, sections, proof, declared)))
}

/// `audit_image` in `ReferenceV1` mode.
pub fn audit_image(cache: &Cache, image_path: &str, share_helpers: bool, slide_targets: Option<&[u64]>,
                   allocator: Option<&mut Allocator>) -> Checked<Json> {
    audit_image_with_mode(cache, image_path, share_helpers, slide_targets, None, allocator, PlanMode::ReferenceV1, false, Policy::Reject)
}

/// `audit_image_with_mode`: prove, classify and plan lowerings for one cached image.
///
/// `block_islands` plans a `PostRiir` image without islands, for a cache whose
/// reservation domain does not admit them.
pub fn audit_image_with_mode(
    cache: &Cache,
    image_path: &str,
    share_helpers: bool,
    slide_targets: Option<&[u64]>,
    mut links: Option<&mut Links>,
    allocator: Option<&mut Allocator>,
    mode: PlanMode,
    block_islands: bool,
    policy: Policy,
) -> Checked<Json> {
    let coverage = links.as_ref().map(|links| links.coverage.as_slice());
    let Some((file, sections, proof, declared)) = build_image_proof_with_coverage(cache, image_path, slide_targets, coverage)? else {
        let mut empty = Json::object()
            .with("path", image_path).with("subcache", Json::Null).with("proven_instructions", 0)
            .with("equal_width_edits", 0).with("census", Json::object()).with("native_requires", Json::object())
            .with("lowerable", Json::object()).with("retained", Json::List(vec![]))
            .with("island_pool_used_bytes", 0).with("island_pool_unshared_bytes", 0)
            .with("shared_helpers", 0).with("native_on_target", true);
        if mode == PlanMode::PostRiir {
            let tiers: BTreeMap<String, usize> = RuntimeTier::ALL.iter().map(|t| (t.as_str().to_owned(), 0)).collect();
            empty.set("retained_runtime_tiers", Json::from(tiers));
            empty.set("exclusive_state", exclusive_state(&[], &ConsumerClosure::default()));
        }
        return Ok(empty);
    };
    let (sections, proof) = (sections.as_slice(), &proof);

    let (mut sites, mut section_words, mut equal_width) = (Vec::new(), 0i128, 0usize);
    // PAC-shaped words the equal-width stage would leave alone: entries of
    // decoded jump tables, which are data, and words no proof reached, which
    // are data or code and so stand between this image and a full rewrite.
    let (mut table_candidates, mut unproven_candidates) = (0usize, 0usize);
    // What the unproven ones would be if they were instructions. RETAB or
    // BLRAA can hardly be an accident of data; the looser LDRAA pattern can.
    let mut unproven_forms: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unproven_records = Vec::new();
    let mut proven_bits: Vec<Vec<u64>> = Vec::new();
    for code in sections {
        let base = u128::from(code.section.addr);
        let mut bits = vec![0u64; if links.is_some() { (code.section.size as usize / 4).div_ceil(64) } else { 0 }];
        for va in (base..base + u128::from(code.section.size)).step_by(4) {
            section_words += 1;
            let va = va as u64;
            let Some(index) = proof.insns.index(va).filter(|&index| proof.code[index].is_some()) else {
                if let Some(word) = proof.insns.index(va).map(|index| proof.insns.word(index)).filter(|&word| pauth::is_candidate(word)) {
                    if proof.data_words.contains(&va) {
                        table_candidates += 1;
                    } else {
                        unproven_candidates += 1;
                        let form = pauth::describe(word).map_or("UNALLOCATED", |form| form.mnemonic);
                        *unproven_forms.entry(form).or_insert(0) += 1;
                        if unproven_records.len() < 16 {
                            unproven_records.push(Json::object().with("va", hex(va)).with("word", format!("{word:#010x}")).with("form", form));
                        }
                    }
                }
                continue;
            };
            let (mut word, mut blocker) = (proof.insns.word(index), None);
            match pauth::lower_with(word, policy) {
                Ok(Some((_, replacement))) => {
                    word = replacement;
                    equal_width += 1;
                }
                Ok(None) => {}
                Err(failure) => blocker = Some(failure.reason.to_owned()),
            }
            sites.push(Site { va, word, blocker });
            if !bits.is_empty() {
                let word = ((va - code.section.addr) / 4) as usize;
                bits[word / 64] |= 1 << (word % 64);
            }
        }
        proven_bits.push(bits);
    }
    if let Some(links) = links.as_deref_mut() {
        let image = links.images.len();
        links.images.push(image_path.to_owned());
        for (code, bits) in sections.iter().zip(proven_bits) {
            links.sections.push((code.section.addr, code.section.addr.saturating_add(code.section.size), image, bits));
        }
        links.reached.push((image, proof.reached.iter().copied().collect()));
    }
    let mut verdicts: HashMap<u32, Verdict> = HashMap::new();
    for site in &sites {
        verdicts.entry(site.word).or_insert_with(|| verdict::classify(site.word));
    }
    let mut word_counts: HashMap<u32, usize> = HashMap::new();
    if share_helpers {
        for site in &sites {
            *word_counts.entry(site.word).or_insert(0) += 1;
        }
    }
    let mut own;
    let allocator = match allocator {
        Some(allocator) => allocator,
        None => {
            own = match mode {
                PlanMode::ReferenceV1 => Allocator::new(subcache_pool(cache, file)?),
                PlanMode::PostRiir => Allocator::with_spans(subcache_pools(cache)?.swap_remove(file)),
            };
            &mut own
        }
    };
    let (used_before, helpers_before) = (allocator.used, allocator.all_helpers.len());

    let mut census: BTreeMap<&str, usize> = BTreeMap::new();
    let mut requires: BTreeMap<&str, usize> = BTreeMap::new();
    let mut lowered_by_rule: BTreeMap<&str, usize> = BTreeMap::new();
    let mut strategies: BTreeMap<String, usize> = BTreeMap::new();
    let mut retained_groups: BTreeMap<String, Group> = BTreeMap::new();
    let mut tier_totals: BTreeMap<&'static str, usize> = RuntimeTier::ALL.iter().map(|t| (t.as_str(), 0)).collect();
    let mut emitted: BTreeSet<u32> = BTreeSet::new();
    let mut unshared_bytes = 0u64;
    // The reference reads the reservation state only when a site needs it; the
    // cache-wide domain of a `PostRiir` report needs it from every image.
    let mut live: Option<LiveExclusive> = (mode == PlanMode::PostRiir).then(|| islands::exclusive_live(proof));
    let mut closure: Option<ConsumerClosure> = (mode == PlanMode::PostRiir).then(|| islands::proof_consumer_closure(proof));
    let mut max_branch_distance = 0u64;
    let mut unique_lowered_words: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();

    for site in &sites {
        let verdict = &verdicts[&site.word];
        *census.entry(verdict.status.name()).or_insert(0) += 1;
        if verdict.status == Status::Native {
            if let Some(requirement) = verdict.requires {
                *requires.entry(requirement).or_insert(0) += 1;
            }
            continue;
        }
        let feature = verdict.feature.map_or_else(|| verdict.status.name().to_uppercase(), str::to_owned);
        let foreign = verdict.status == Status::Foreign;
        let (mut lowering, mut reason) = match if foreign { rules::lower_sm8250(site.word) } else { Ok(None) } {
            Ok(lowering) => (lowering, site.blocker.clone().unwrap_or_else(|| {
                if foreign { "no_lowering_rule".into() } else { verdict.status.name().into() }
            })),
            Err(rejected) => (None, rejected.as_str().to_owned()),
        };
        let (mut used_shared, mut placed) = (false, None);
        if let Some(found) = lowering.as_ref().filter(|lowering| lowering.kind == LoweringKind::Island) {
            let blocked: Option<&'static str> = match mode {
                PlanMode::ReferenceV1 => {
                    let exclusive = live.get_or_insert_with(|| islands::exclusive_live(proof));
                    if !exclusive.escapes.is_empty() || exclusive.live.contains(&site.va) {
                        Some("inside_exclusive_sequence")
                    } else {
                        None
                    }
                }
                // The image's own store-exclusives decide here; whether another
                // image of the cache could consume an escaped reservation is the
                // cache-wide `exclusive_domain` of the report.
                PlanMode::PostRiir => {
                    let exclusive = live.get_or_insert_with(|| islands::exclusive_live(proof));
                    let closure = closure.get_or_insert_with(|| islands::proof_consumer_closure(proof));
                    islands::island_block(&exclusive.live, !exclusive.escapes.is_empty(), closure, site.va)
                        .or(block_islands.then_some("unresolved_exclusive_state_escape"))
                }
            };
            if let Some(why) = blocked {
                (lowering, reason) = (None, why.into());
            } else {
                let body = found.words().map_err(|why| CacheError(why.as_str().to_owned()))?;
                unshared_bytes += 4 * (body.len() as u64 + 1);
                let helper = if share_helpers && word_counts[&site.word] >= 2 {
                    rules::shared_helper_slice(site.word, found).map_err(|why| CacheError(why.as_str().to_owned()))?.map(<[u32]>::to_vec)
                } else {
                    None
                };
                let result = match &helper {
                    Some(body) => allocator.place_shared(site.va, site.word, body, FRAME).map(|island| (island, true)),
                    None => allocator.place(site.va, body).map(|island| (island, false)),
                };
                match result {
                    Ok((island, shared)) => (placed, used_shared) = (Some(island), shared),
                    Err(failure) => (lowering, reason) = (None, failure.as_str().into()),
                }
            }
        }
        let Some(lowering) = lowering else {
            let tier = runtime_tier::classify_retained(site.word, &reason);
            *tier_totals.entry(tier.as_str()).or_insert(0) += 1;
            let group = retained_groups.entry(feature).or_default();
            group.sites += 1;
            *group.instructions.entry(verdict.name.clone()).or_insert(0) += 1;
            *group.reasons.entry(reason).or_insert(0) += 1;
            *group.runtime_tiers.entry(tier.as_str()).or_insert(0) += 1;
            continue;
        };
        *lowered_by_rule.entry(lowering.rule).or_insert(0) += 1;
        let strategy = if used_shared { format!("{}:shared_helper", lowering.strategy) } else { lowering.strategy.to_owned() };
        *strategies.entry(format!("{}:{}:{strategy}", lowering.rule, kind_name(lowering.kind))).or_insert(0) += 1;
        unique_lowered_words.entry(lowering.feature).or_default().insert(site.word);
        match placed {
            None => {
                emitted.insert(lowering.words().map_err(|why| CacheError(why.as_str().to_owned()))?[0]);
            }
            Some(island) => {
                emitted.insert(island.site_word);
                emitted.extend(&island.words);
                max_branch_distance = max_branch_distance.max(island.island_va.abs_diff(site.va));
            }
        }
    }
    for helper in &allocator.all_helpers {
        emitted.extend(&helper.words);
    }
    let bad: Vec<String> = emitted.iter().map(|&word| (word, verdict::classify(word)))
        .filter(|(_, verdict)| verdict.status != Status::Native)
        .take(4).map(|(word, verdict)| format!("{word:#010x} {}", verdict.name)).collect();
    if !bad.is_empty() {
        return Err(CacheError(format!("cache lowering emitted non-native word(s): {}", bad.join(", "))));
    }

    let native = retained_groups.is_empty();
    let retained = Json::List(retained_groups.into_iter().map(|(feature, group)| {
        let mut item = Json::object()
            .with("feature", feature).with("sites", group.sites)
            .with("instructions", Json::from(group.instructions)).with("reasons", Json::from(group.reasons))
            .with("instructions_unchanged", true).with("executes_on_target", false);
        if mode == PlanMode::PostRiir {
            item.set("runtime_tiers", Json::from(group.runtime_tiers.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>()));
        }
        item
    }).collect());
    let pool_bytes = match mode {
        PlanMode::ReferenceV1 => allocator.pool.as_ref().map_or(0, |pool| pool.size),
        PlanMode::PostRiir => allocator.total_pool_bytes(),
    };
    let mut rec = Json::object()
        .with("path", image_path)
        .with("subcache", cache.files[file].name.clone())
        .with("subcache_pool_bytes", pool_bytes)
        .with("proven_instructions", proof.proven())
        .with("unproven_words", section_words - proof.proven() as i128)
        .with("equal_width_edits", equal_width)
        .with("census", Json::from(census))
        .with("native_requires", Json::from(requires))
        .with("lowered", {
            let mut lowered = Json::object()
                .with("by_rule", Json::from(lowered_by_rule))
                .with("strategies", Json::from(strategies))
                .with("unique_words_by_feature", Json::from(unique_lowered_words.iter()
                    .map(|(feature, words)| (*feature, words.len())).collect::<BTreeMap<_, _>>()));
            if mode == PlanMode::PostRiir {
                // The words themselves, so that exactly the encodings a real
                // cache uses can be executed on the target (replay.py --words).
                lowered.set("unique_words", Json::from(unique_lowered_words.into_iter()
                    .map(|(feature, words)| (feature, Json::List(words.into_iter().map(|word| Json::from(format!("{word:#010x}"))).collect())))
                    .collect::<BTreeMap<_, _>>()));
            }
            lowered
        })
        .with("retained", retained)
        .with("island_pool_used_bytes", allocator.used - used_before)
        .with("island_pool_unshared_bytes", unshared_bytes)
        .with("shared_helpers_added", allocator.all_helpers.len() - helpers_before)
        .with("max_branch_distance_bytes", max_branch_distance)
        .with("native_on_target", native);
    if mode == PlanMode::PostRiir {
        rec.set("retained_runtime_tiers", Json::from(tier_totals.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>()));
        if let (Some(live), Some(closure)) = (&live, &closure) {
            rec.set("exclusive_state", exclusive_state(&live.escapes, closure));
        }
        rec.set("pac_candidates_not_proven_code", Json::object()
            .with("jump_table_entries", table_candidates)
            .with("unproven", unproven_candidates)
            .with("unproven_by_form", Json::from(unproven_forms))
            .with("unproven_records", Json::List(unproven_records)));
        // Where the walk started and where it was turned back: a root below
        // unwind grade is accepted only if nothing it reaches is in doubt.
        let count = |items: &mut dyn Iterator<Item = &'static str>| {
            let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
            items.for_each(|name| *counts.entry(name).or_insert(0) += 1);
            Json::from(counts)
        };
        let mut proven_by_grade: BTreeMap<&'static str, usize> = BTreeMap::new();
        proof.code.iter().flatten().for_each(|found| *proven_by_grade.entry(found.name()).or_insert(0) += 1);
        rec.set("proof", Json::object()
            .with("declared_roots", Json::from(declared))
            .with("proven_words_by_grade", Json::from(proven_by_grade))
            .with("rejected_roots_by_grade", count(&mut proof.roots.rejected.iter().map(|(_, found)| found.name())))
            .with("anomalies", count(&mut proof.anomalies.iter().map(|&(kind, _)| kind.name())))
            // Addresses outside this image's proof where its walks ended;
            // the cache's `code_closure` says what stands there.
            .with("targets_outside_image", proof.reached.len()));
    }
    Ok(rec)
}

/// What one image contributes to the cache-wide reservation domain. The
/// first escapes and open store-exclusives are named so a report can be followed up.
fn exclusive_state(escapes: &[islands::LiveEscape], closure: &ConsumerClosure) -> Json {
    Json::object()
        .with("escapes", escapes.len())
        .with("escape_records", Json::List(escapes.iter().take(16).map(|escape| {
            let mut record = Json::object().with("va", hex(escape.va)).with("reason", escape.reason);
            if let Some(target) = escape.target {
                record.set("target", hex(target));
            }
            record
        }).collect()))
        .with("store_exclusives", closure.consumers)
        .with("open_store_exclusives", closure.open.len())
        .with("open_store_exclusive_records", Json::List(closure.open.iter().take(16).map(|open| Json::object()
            .with("va", hex(open.va)).with("at", hex(open.at)).with("reason", open.reason)).collect()))
        .with("store_exclusives_closed", closure.closed())
}

/// `audit_cache` in `ReferenceV1` mode, with the writer's conservative pool ownership.
pub fn audit_cache(cache: &Cache, image_paths: Option<&[String]>, share_helpers: bool) -> Checked<Json> {
    audit_cache_with_mode(cache, image_paths, share_helpers, PlanMode::ReferenceV1, Policy::Reject)
}

/// `audit_cache_with_mode`: audit selected (or all) images of a split dyld shared cache.
///
/// A `PostRiir` plan whose islands the cache-wide reservation domain does not
/// admit is planned again without islands, so the report never counts islands
/// that could not be written.
///
/// `policy` is the PACGA policy of the equal-width stage, as the reference
/// audit takes it: `qarma5-svc-v1` counts PACGA as lowered to its SVC. The
/// audit binds no runtime kernel; that is the translator's admission.
pub fn audit_cache_with_mode(
    cache: &Cache,
    image_paths: Option<&[String]>,
    share_helpers: bool,
    mode: PlanMode,
    policy: Policy,
) -> Checked<Json> {
    let report = audit_cache_pass(cache, image_paths, share_helpers, mode, false, policy)?;
    let refused = report.get("exclusive_domain").and_then(|domain| domain.get("islands_admitted")) == Some(&Json::Bool(false));
    if refused { audit_cache_pass(cache, image_paths, share_helpers, mode, true, policy) } else { Ok(report) }
}

fn audit_cache_pass(
    cache: &Cache,
    image_paths: Option<&[String]>,
    share_helpers: bool,
    mode: PlanMode,
    block_islands: bool,
    policy: Policy,
) -> Checked<Json> {
    let selected: Vec<String> = match image_paths {
        Some(paths) => paths.to_vec(),
        None => cache.images.iter().map(|(_, path)| path.clone()).collect(),
    };
    let slide_targets = cache.slide_targets()?;
    let mut links = match mode {
        PlanMode::ReferenceV1 => None,
        PlanMode::PostRiir => Some(Links::new(cache)?),
    };

    let by_path: HashMap<&str, u64> = cache.images.iter().map(|(address, path)| (path.as_str(), *address)).collect();
    let mut groups: Vec<(usize, Vec<&str>)> = Vec::new();
    let mut records: HashMap<&str, Json> = HashMap::new();
    for path in &selected {
        let Some(&address) = by_path.get(path.as_str()) else {
            return Err(CacheError(format!("image not found in shared cache: {path}")));
        };
        let sections = Image::parse(cache, address, path)?.instruction_sections()?;
        match sections.first() {
            None => {
                records.insert(path, audit_image_with_mode(cache, path, share_helpers, Some(&slide_targets), links.as_mut(), None, mode, block_islands, policy)?);
            }
            Some(code) => match groups.iter_mut().find(|(file, _)| *file == code.file) {
                Some((_, paths)) => paths.push(path),
                None => groups.push((code.file, vec![path])),
            },
        }
    }

    let mut spans = match mode {
        PlanMode::ReferenceV1 => Vec::new(),
        PlanMode::PostRiir => subcache_pools(cache)?,
    };
    let mut inventory: BTreeMap<&str, u64> = BTreeMap::new();
    for (file, cache_file) in cache.files.iter().enumerate() {
        let bytes = match mode {
            PlanMode::ReferenceV1 => subcache_pool(cache, file)?.map_or(0, |pool| pool.size),
            PlanMode::PostRiir => spans[file].iter().map(|(pool, _)| pool.size).sum(),
        };
        inventory.insert(&cache_file.name, bytes);
    }

    let mut touched: BTreeMap<String, Json> = BTreeMap::new();
    let mut aggregate_tiers: BTreeMap<String, usize> = RuntimeTier::ALL.iter().map(|t| (t.as_str().to_owned(), 0)).collect();

    for (file, paths) in &groups {
        let mut allocator = match mode {
            PlanMode::ReferenceV1 => Allocator::new(subcache_pool(cache, *file)?),
            PlanMode::PostRiir => Allocator::with_spans(std::mem::take(&mut spans[*file])),
        };
        let pool_size = match mode {
            PlanMode::ReferenceV1 => allocator.pool.as_ref().map_or(0, |pool| pool.size),
            PlanMode::PostRiir => allocator.total_pool_bytes(),
        };
        for path in paths {
            let record = audit_image_with_mode(cache, path, share_helpers, Some(&slide_targets), links.as_mut(), Some(&mut allocator), mode, block_islands, policy)?;
            if let Some(Json::Object(tiers)) = record.get("retained_runtime_tiers") {
                for (tier, count) in tiers {
                    if let Json::Int(count) = count {
                        *aggregate_tiers.entry(tier.clone()).or_insert(0) += *count as usize;
                    }
                }
            }
            records.insert(path, record);
        }
        let mut entry = Json::object()
            .with("pool_bytes", pool_size)
            .with("used_bytes", allocator.used)
            .with("remaining_bytes", pool_size - allocator.used);
        if mode == PlanMode::PostRiir {
            entry.set("span_count", allocator.spans.len());
            entry.set("spans", Json::List(allocator.spans.iter().map(|span| Json::object()
                .with("section", span.section.clone())
                .with("va", hex(span.pool.vmaddr))
                .with("fileoff", span.pool.fileoff)
                .with("bytes", span.pool.size)
                .with("used_bytes", span.used)).collect()));
        }
        let helpers = match mode {
            PlanMode::ReferenceV1 => allocator.helpers.len(),
            PlanMode::PostRiir => allocator.all_helpers.len(),
        };
        touched.insert(cache.files[*file].name.clone(), entry.with("shared_helpers", helpers).with("islands", allocator.islands));
    }

    let images: Vec<Json> = selected.iter().map(|path| records[path.as_str()].clone()).collect();
    let mut root = Json::object()
        .with("schema", SCHEMA)
        .with("sosetta_schema", stage2::SCHEMA)
        .with("target", stage2::target_summary())
        .with("decoder", stage2::decoder_identity())
        .with("pacga_policy", policy.name())
        .with("share_helpers", share_helpers)
        .with("cache_files", cache.files.len())
        .with("cache_total_images", cache.images.len())
        .with("audited_images", images.len())
        .with("total_subcache_pool_bytes", inventory.values().sum::<u64>())
        .with("subcaches", Json::Object(touched))
        .with("images", Json::List(images))
        .with("image_written", false)
        .with("os_boot_verified", false);
    if mode == PlanMode::PostRiir {
        root.set("analysis_mode", "post-riir-closed-consumers-multispan-v1");
        root.set("retained_runtime_tiers", Json::from(aggregate_tiers));
        // Images of a cache share one address space and call each other. Each
        // image's plan lets its own escapes through once its own
        // store-exclusives are closed; that only holds for the cache when no
        // audited image has an open store-exclusive to consume them.
        let count = |wanted: fn(&Json) -> bool| selected.iter()
            .filter(|path| records[path.as_str()].get("exclusive_state").is_some_and(wanted)).count();
        let escaping = count(|state| !matches!(state.get("escapes"), Some(Json::Int(0))));
        let open = count(|state| state.get("store_exclusives_closed") != Some(&Json::Bool(true)));
        let unproven: i128 = selected.iter().filter_map(|path| {
            match records[path.as_str()].get("pac_candidates_not_proven_code").and_then(|counts| counts.get("unproven")) {
                Some(Json::Int(count)) => Some(*count),
                _ => None,
            }
        }).sum();
        root.set("unproven_pac_candidates", unproven);
        let mut unique: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for path in &selected {
            if let Some(Json::Object(by_feature)) = records[path.as_str()].get("lowered").and_then(|lowered| lowered.get("unique_words")) {
                for (feature, words) in by_feature {
                    if let Json::List(words) = words {
                        unique.entry(feature.clone()).or_default().extend(words.iter().filter_map(|word| match word {
                            Json::Str(word) => Some(word.clone()),
                            _ => None,
                        }));
                    }
                }
            }
        }
        root.set("lowered_unique_words", Json::from(unique.into_iter()
            .map(|(feature, words)| (feature, Json::List(words.into_iter().map(Json::from).collect()))).collect::<BTreeMap<_, _>>()));
        root.set("exclusive_domain", Json::object()
            .with("scope", "audited-images")
            .with("images_with_escapes", escaping)
            .with("images_with_open_store_exclusives", open)
            .with("islands_admitted", escaping == 0 || open == 0)
            .with("islands_planned", !block_islands)
            .with("unaudited_images_qualified", false));
        if let Some(mut links) = links {
            root.set("code_closure", links.report(cache)?);
        }
    }
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::stub_form;

    #[test]
    fn stub_island_entries_are_told_apart_and_their_direct_targets_computed() {
        // adrp x16, .+0x1234000; add x16, x16, #0x5a8; br x16; brk #1
        assert_eq!(stub_form([0x9000_91b0, 0x9116_a210, 0xd61f_0200, 0xd420_0020], 0x1_8813_8010),
                   ("adrp_add_br", Some(0x1_8936_c5a8)));
        // adr x16, .+0x97168; mov x17, #0x83a; sub x16, x16, x17, lsl #21; br x16
        assert_eq!(stub_form([0x104b_8b50, 0xd281_0751, 0xcb11_5610, 0xd61f_0200], 0x2_880d_4180),
                   ("adr_mov_sub_br", Some(0x1_80d6_b2e8)));
        assert_eq!(stub_form([0x104b_8b50, 0xd281_0751, 0x8b11_5610, 0xd61f_0200], 0x1_8000_0000),
                   ("adr_mov_add_br", Some(0x2_8749_7168)));
        // adrp x17; add x17, x17, #imm; ldr x16, [x17]; braa x16, x17: the target is a pointer's.
        assert_eq!(stub_form([0x9000_0011, 0x9100_0231, 0xf940_0230, 0xd71f_0a11], 0x1_8813_8020), ("adrp_add_ldr_braa", None));
        assert_eq!(stub_form([0; 4], 0x1_8813_8030), ("zero", None));
        // The same ADRP/ADD ending in anything but BRK #1 is not an entry this audit knows.
        assert_eq!(stub_form([0x9000_91b0, 0x9116_a210, 0xd61f_0200, 0xd503_201f], 0x1_8813_8010), ("other", None));
    }
}
