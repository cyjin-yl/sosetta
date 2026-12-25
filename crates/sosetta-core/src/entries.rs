// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Addresses a Mach-O declares, read only to veto jump-table guard proofs.
//!
//! The returned set is not code evidence and is never added to the roots of
//! the control-flow walk. It holds LC_MAIN, LC_THREAD/LC_UNIXTHREAD and
//! LC_ROUTINES_64 entries, defined symbols and local export addresses (both a
//! resolver stub and its resolver). A re-export names another image; its
//! library ordinal is not an address. An unsupported or malformed declaration
//! is an error: a guard proof must not pass because a declaration was skipped.
//!
//! Ported from `scripts/route_a_zeta/zeta_macho_entries.py`, whose readers
//! follow Apple's dyld at commit fd8d0c4d52320ebf64db34f3cb280310d905c5ae
//! (`mach_o/UnsafeHeader.cpp`, `mach_o/ExportsTrie.cpp`, `common/MachOLoaded.cpp`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x2;
const LC_THREAD: u32 = 0x4;
const LC_UNIXTHREAD: u32 = 0x5;
const LC_ROUTINES_64: u32 = 0x1A;
const LC_MAIN: u32 = 0x8000_0028;
const LC_DYLD_INFO: u32 = 0x22;
const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const DYLIB_LOADS: [u32; 5] = [0xC, 0x8000_0018, 0x8000_001F, 0x20, 0x8000_0023];
const MAX_COMMAND_BYTES: u64 = 16 * 1024 * 1024;
const MAX_METADATA_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TRIE_NODES: usize = 1_000_000;
const MAX_TRIE_EDGES: u64 = 2_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntriesError(pub String);

impl fmt::Display for EntriesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Mach-O declared entries: {}", self.0)
    }
}
impl std::error::Error for EntriesError {}

type Checked<T> = Result<T, EntriesError>;

fn require(condition: bool, message: &str) -> Checked<()> {
    if condition { Ok(()) } else { Err(EntriesError(message.into())) }
}

/// `start..start + size` lies inside `0..limit`.
fn range(start: u128, size: u128, limit: u128, label: &str) -> Checked<()> {
    require(start <= limit && size <= limit - start, &format!("{label} is out of bounds"))
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn name(raw: &[u8]) -> &[u8] {
    &raw[..raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len())]
}
fn find_nul(bytes: &[u8], from: usize, to: usize) -> Option<usize> {
    bytes.get(from..to)?.iter().position(|&byte| byte == 0).map(|at| from + at)
}

struct Segment<'a> {
    name: &'a [u8],
    address: u64,
    size: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
}

struct Layout<'a> {
    filetype: u32,
    flags: u32,
    header_size: u64,
    segments: Vec<Segment<'a>>,
    /// (address, size) of every section, in load-command order: symbol ordinals index this.
    sections: Vec<(u64, u64)>,
    commands: Vec<(u32, &'a [u8])>,
    dependencies: u64,
    text: usize,
    linkedit: Option<usize>,
}

impl<'a> Layout<'a> {
    fn read(data: &'a [u8]) -> Checked<Layout<'a>> {
        let length = data.len() as u128;
        range(0, 32, length, "standalone read")?;
        let word = |index: usize| u32_at(data, 4 * index);
        let (magic, cpu, filetype, ncmds, sizeofcmds, flags) = (word(0), word(1), word(3), word(4), word(5), word(6));
        require(magic == 0xFEED_FACF && cpu == 0x0100_000C, "requires a thin little-endian ARM64 Mach-O")?;
        require(matches!(filetype, 2 | 6 | 7 | 8 | 11), "unsupported Mach-O file type")?;
        require(u64::from(sizeofcmds) <= MAX_COMMAND_BYTES && sizeofcmds % 8 == 0 && ncmds <= sizeofcmds / 8,
                "invalid load-command geometry")?;
        range(32, u128::from(sizeofcmds), length, "standalone read")?;
        let commands = &data[32..32 + sizeofcmds as usize];
        let mut layout = Layout {
            filetype, flags, header_size: 32 + u64::from(sizeofcmds), segments: Vec::new(), sections: Vec::new(),
            commands: Vec::new(), dependencies: 0, text: 0, linkedit: None,
        };
        let mut names: HashSet<&[u8]> = HashSet::new();
        let mut singletons: HashSet<u32> = HashSet::new();
        let mut cursor = 0usize;
        for _ in 0..ncmds {
            range(cursor as u128, 8, commands.len() as u128, "load-command header")?;
            let (command, size) = (u32_at(commands, cursor), u32_at(commands, cursor + 4) as usize);
            require(size >= 8 && size % 8 == 0, "invalid load-command size")?;
            range(cursor as u128, size as u128, commands.len() as u128, "load command")?;
            let body = &commands[cursor..cursor + size];
            if command == LC_SEGMENT_64 {
                require(size >= 72, "truncated segment command")?;
                let segment_name = name(&body[8..24]);
                let (address, vm_size, fileoff, filesize) =
                    (u64_at(body, 24), u64_at(body, 32), u64_at(body, 40), u64_at(body, 48));
                let (initprot, nsects, segment_flags) = (u32_at(body, 60), u32_at(body, 64), u32_at(body, 68));
                require(!segment_name.is_empty() && names.insert(segment_name), "empty or duplicate segment name")?;
                require(segment_flags & 1 == 0, "SG_HIGHVM segment is unsupported")?;
                range(address.into(), vm_size.into(), 1 << 64, "segment VM range")?;
                range(fileoff.into(), filesize.into(), 1 << 64, "segment file range")?;
                require(filesize <= vm_size, "segment file size exceeds VM size")?;
                range(fileoff.into(), filesize.into(), length, "standalone segment bytes")?;
                require(size as u64 == 72 + 80 * u64::from(nsects), "invalid section-table size")?;
                let end = u128::from(address) + u128::from(vm_size);
                for index in 0..nsects as usize {
                    let at = 72 + index * 80;
                    let (section_address, section_size) = (u64_at(body, at + 32), u64_at(body, at + 40));
                    require(name(&body[at + 16..at + 32]) == segment_name, "section declares a different segment")?;
                    require(address <= section_address && u128::from(section_address) <= end
                                && u128::from(section_size) <= end - u128::from(section_address),
                            "section leaves its segment")?;
                    layout.sections.push((section_address, section_size));
                }
                layout.segments.push(Segment { name: segment_name, address, size: vm_size, fileoff, filesize, initprot });
            } else {
                // DYLD_INFO and DYLD_INFO_ONLY are the same command family.
                let key = if command == LC_DYLD_INFO_ONLY { LC_DYLD_INFO } else { command };
                if matches!(key, LC_MAIN | LC_THREAD | LC_UNIXTHREAD | LC_ROUTINES_64 | LC_SYMTAB | LC_DYLD_INFO
                                 | LC_DYLD_EXPORTS_TRIE) {
                    require(singletons.insert(key), "duplicate declaration command")?;
                    layout.commands.push((command, body));
                } else if DYLIB_LOADS.contains(&command) {
                    require(size >= 24, "truncated dependent-library command")?;
                    let offset = u32_at(body, 8) as usize;
                    require(offset >= 24 && offset < size && find_nul(body, offset, size).is_some(),
                            "unterminated dependent-library name")?;
                    layout.dependencies += 1;
                }
            }
            cursor += size;
        }
        require(cursor == commands.len(), "unconsumed load-command bytes")?;
        require([LC_MAIN, LC_THREAD, LC_UNIXTHREAD].iter().filter(|key| singletons.contains(key)).count() <= 1,
                "conflicting process/thread entry commands")?;
        let mut occupied: Vec<(u128, u128)> = layout.segments.iter().filter(|segment| segment.size != 0)
            .map(|segment| (segment.address.into(), u128::from(segment.address) + u128::from(segment.size))).collect();
        occupied.sort();
        require(occupied.windows(2).all(|pair| pair[0].1 <= pair[1].0), "overlapping segment VM ranges")?;
        let text = layout.segments.iter().position(|segment| segment.name == b"__TEXT");
        layout.linkedit = layout.segments.iter().position(|segment| segment.name == b"__LINKEDIT");
        require(text.is_some_and(|text| layout.segments[text].filesize >= layout.header_size),
                "Mach-O header is not covered by __TEXT")?;
        layout.text = text.unwrap();
        require(layout.segments[layout.text].fileoff == 0, "standalone __TEXT does not contain file header")?;
        Ok(layout)
    }

    fn text(&self) -> &Segment<'a> {
        &self.segments[self.text]
    }

    /// An export's image-relative value; dyld allows two's-complement offsets below `__TEXT`.
    fn relative_address(&self, value: u64) -> Checked<u64> {
        let address = i128::from(self.text().address) + i128::from(value as i64);
        let inside = |segment: &Segment| {
            i128::from(segment.address) <= address && address < i128::from(segment.address) + i128::from(segment.size)
        };
        require((0..1i128 << 64).contains(&address) && self.segments.iter().any(inside),
                "export address leaves image VM ranges")?;
        Ok(address as u64)
    }

    fn code_address(&self, address: u128, label: &str) -> Checked<u64> {
        let backed = |segment: &Segment| {
            segment.initprot & 4 != 0 && u128::from(segment.address) <= address
                && address + 4 <= u128::from(segment.address) + u128::from(segment.filesize)
        };
        require(address < 1 << 64 && address % 4 == 0 && self.segments.iter().any(backed),
                &format!("{label} is not an aligned file-backed executable address"))?;
        Ok(address as u64)
    }
}

/// Bounded reads of `__LINKEDIT` metadata.
struct Metadata<'a> {
    data: &'a [u8],
    remaining: u64,
}

impl<'a> Metadata<'a> {
    fn read(&mut self, layout: &Layout, offset: u64, length: u64, label: &str) -> Checked<&'a [u8]> {
        if length == 0 {
            return Ok(&[]);
        }
        require(length <= self.remaining, &format!("{label} exceeds metadata budget"))?;
        let Some(linkedit) = layout.linkedit.map(|index| &layout.segments[index]) else {
            return Err(EntriesError(format!("{label} lacks __LINKEDIT")));
        };
        let end = u128::from(linkedit.fileoff) + u128::from(linkedit.filesize);
        require(linkedit.fileoff <= offset && u128::from(offset) <= end && u128::from(length) <= end - u128::from(offset),
                &format!("{label} leaves file-backed __LINKEDIT"))?;
        self.remaining -= length;
        range(offset.into(), length.into(), self.data.len() as u128, "standalone read")?;
        Ok(&self.data[offset as usize..(offset + length) as usize])
    }
}

/// One ULEB128 value below 2^64 starting at `cursor`; returns it and the next offset.
fn uleb(blob: &[u8], mut cursor: usize, end: usize) -> Checked<(u64, usize)> {
    let mut value = 0u64;
    for index in 0..10 {
        require(cursor < end, "truncated ULEB128")?;
        let byte = blob[cursor];
        cursor += 1;
        require(index != 9 || byte <= 1, "ULEB128 overflows uint64")?;
        value |= u64::from(byte & 0x7F) << (index * 7);
        if byte & 0x80 == 0 {
            return Ok((value, cursor));
        }
    }
    Err(EntriesError("unterminated ULEB128".into()))
}

fn terminal(blob: &[u8], begin: usize, end: usize, layout: &Layout, found: &mut BTreeSet<u64>) -> Checked<()> {
    let (flags, cursor) = uleb(blob, begin, end)?;
    let (value, mut cursor) = uleb(blob, cursor, end)?;
    let kind = flags & 3;
    require(flags < 64 && kind != 3, "unknown export flags or kind")?;
    require(flags & 32 == 0, "function-variant exports need an explicit variant-table model")?;
    let (reexport, resolver) = (flags & 8 != 0, flags & 16 != 0);
    require(!(reexport && resolver) && (kind == 0 || !(reexport || resolver)), "incompatible export flags")?;
    if reexport {
        require(1 <= value && value <= layout.dependencies, "invalid re-export library ordinal")?;
        require(cursor < end && find_nul(blob, cursor, end) == Some(end - 1), "unterminated or trailing re-export name")?;
        cursor = end;
    } else if kind == 2 {
        found.insert(value);
    } else {
        let address = layout.relative_address(value)?;
        if resolver {
            let (resolver_offset, next) = uleb(blob, cursor, end)?;
            cursor = next;
            let resolver_address = layout.relative_address(resolver_offset)?;
            layout.code_address(address.into(), "export stub")?;
            layout.code_address(resolver_address.into(), "export resolver")?;
            found.insert(resolver_address);
        }
        // Thread-local exports name descriptors. Keeping those addresses is a
        // conservative veto, not a claim that a descriptor is executable.
        found.insert(address);
    }
    require(cursor == end, "unconsumed export terminal payload")
}

fn export_entries(blob: &[u8], layout: &Layout, found: &mut BTreeSet<u64>) -> Checked<()> {
    if blob.is_empty() {
        return Ok(());
    }
    let length = blob.len();
    let mut states: HashMap<usize, u8> = HashMap::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut stack = vec![(0usize, false)];
    let (mut parsed_bytes, mut edge_count) = (0usize, 0u64);
    while let Some((node, leaving)) = stack.pop() {
        if leaving {
            states.insert(node, 2);
            continue;
        }
        let state = states.get(&node).copied().unwrap_or(0);
        require(state != 1, "cycle in export trie")?;
        if state == 2 {
            continue;
        }
        require(states.len() < MAX_TRIE_NODES, "export trie exceeds node budget")?;
        range(node as u128, 1, length as u128, "export trie node")?;
        states.insert(node, 1);
        let (terminal_size, cursor) = uleb(blob, node, length)?;
        range(cursor as u128, terminal_size.into(), length as u128, "export terminal")?;
        let terminal_end = cursor + terminal_size as usize;
        if terminal_size != 0 {
            terminal(blob, cursor, terminal_end, layout, found)?;
        }
        range(terminal_end as u128, 1, length as u128, "export child count")?;
        let children_count = blob[terminal_end];
        let mut cursor = terminal_end + 1;
        edge_count += u64::from(children_count);
        require(edge_count <= MAX_TRIE_EDGES, "export trie exceeds edge budget")?;
        let mut children = Vec::new();
        let mut initials: HashSet<u8> = HashSet::new();
        for _ in 0..children_count {
            let name_end = find_nul(blob, cursor, length);
            require(name_end.is_some_and(|end| end > cursor), "empty or unterminated export trie edge")?;
            require(initials.insert(blob[cursor]), "ambiguous export trie edges")?;
            let (child, next) = uleb(blob, name_end.unwrap() + 1, length)?;
            cursor = next;
            require(0 < child && child < length as u64, "invalid export trie child offset")?;
            children.push(child as usize);
        }
        parsed_bytes += cursor - node;
        require(parsed_bytes <= length, "overlapping or excessive export trie records")?;
        spans.push((node, cursor));
        stack.push((node, true));
        stack.extend(children.iter().rev().map(|&child| (child, false)));
    }
    spans.sort();
    require(spans.windows(2).all(|pair| pair[0].1 <= pair[1].0), "overlapping export trie node records")
}

fn symbol_entries(body: &[u8], layout: &Layout, metadata: &mut Metadata, found: &mut BTreeSet<u64>) -> Checked<()> {
    require(body.len() == 24, "invalid LC_SYMTAB size")?;
    let (symoff, count, stroff, strsize) = (u32_at(body, 8), u32_at(body, 12), u32_at(body, 16), u32_at(body, 20));
    let symbols = metadata.read(layout, symoff.into(), u64::from(count) * 16, "symbol table")?;
    let strings = metadata.read(layout, stroff.into(), strsize.into(), "symbol strings")?;
    let last_nul = strings.iter().rposition(|&byte| byte == 0);
    let text = layout.text();
    for index in 0..count as usize {
        let at = index * 16;
        let (strx, kind, section, desc, value) =
            (u32_at(symbols, at) as usize, symbols[at + 4], symbols[at + 5], u16_at(symbols, at + 6), u64_at(symbols, at + 8));
        require(last_nul.is_some_and(|last| strx <= last), "symbol name leaves its string table")?;
        if kind & 0xE0 != 0 {
            continue;       // N_STAB debug values are not symbol addresses.
        }
        let symbol_type = kind & 0xE;
        require(symbol_type == 0xE || section == 0, "non-section symbol has a section ordinal")?;
        if symbol_type == 0xE {
            // N_SECT: preferred absolute VM address.
            require(1 <= section && usize::from(section) <= layout.sections.len(), "invalid symbol section ordinal")?;
            let (owner_address, owner_size) = layout.sections[usize::from(section) - 1];
            let owner_end = u128::from(owner_address) + u128::from(owner_size);
            // ld64's PIE executable header atom is N_EXT|N_SECT, ordinal 1,
            // REFERENCED_DYNAMICALLY, but points at the Mach header before
            // __text. Non-PIE headers are N_ABS and use the ordinary case below.
            // This exact linker declaration remains deny-only metadata.
            let symbol_name = &strings[strx..find_nul(strings, strx, strings.len()).unwrap()];
            let header_symbol = layout.filetype == 2 && layout.flags & 0x20_0000 != 0 && kind == 0xF && section == 1
                && desc == 0x10 && symbol_name == b"__mh_execute_header" && value == text.address
                && u128::from(text.address) + u128::from(layout.header_size) <= u128::from(owner_address)
                && owner_end <= u128::from(text.address) + u128::from(text.size);
            require((owner_address <= value && u128::from(value) <= owner_end) || header_symbol,
                    "defined symbol leaves its section")?;
            found.insert(value);
        } else if symbol_type == 2 {
            found.insert(value);        // N_ABS has no image-relative adjustment.
        } else if symbol_type == 0xA {
            // N_INDR's value is a string-table index.
            require(last_nul.is_some_and(|last| value <= last as u64), "indirect symbol name leaves its string table")?;
        } else {
            require(matches!(symbol_type, 0 | 0xC), "unknown nlist symbol type")?;
        }
    }
    Ok(())
}

/// The guard-veto addresses of one thin ARM64 Mach-O file.
pub fn declared_entries(data: &[u8]) -> Checked<BTreeSet<u64>> {
    let layout = Layout::read(data)?;
    let mut metadata = Metadata { data, remaining: MAX_METADATA_BYTES };
    let mut found = BTreeSet::new();
    let mut read_tries: HashSet<(u32, u32)> = HashSet::new();
    for &(command, body) in &layout.commands {
        match command {
            LC_MAIN => {
                require(body.len() == 24, "invalid LC_MAIN size")?;
                let entry = u128::from(layout.text().address) + u128::from(u64_at(body, 8));
                found.insert(layout.code_address(entry, "LC_MAIN entry")?);
            }
            LC_THREAD | LC_UNIXTHREAD => {
                require(body.len() == 16 + 68 * 4, "unsupported LC_UNIXTHREAD state size")?;
                require(u32_at(body, 8) == 6 && u32_at(body, 12) == 68, "unsupported LC_UNIXTHREAD state")?;
                found.insert(layout.code_address(u64_at(body, 16 + 32 * 8).into(), "LC_UNIXTHREAD PC")?);
            }
            LC_ROUTINES_64 => {
                require(body.len() == 72, "invalid LC_ROUTINES_64 size")?;
                let address = u64_at(body, 8);
                if address != 0 {
                    found.insert(layout.code_address(address.into(), "LC_ROUTINES_64 initializer")?);
                }
            }
            LC_SYMTAB => symbol_entries(body, &layout, &mut metadata, &mut found)?,
            _ => {
                let (offset, length) = if command == LC_DYLD_EXPORTS_TRIE {
                    require(body.len() == 16, "invalid LC_DYLD_EXPORTS_TRIE size")?;
                    (u32_at(body, 8), u32_at(body, 12))
                } else {
                    require(body.len() == 48, "invalid LC_DYLD_INFO size")?;
                    (u32_at(body, 40), u32_at(body, 44))
                };
                if read_tries.insert((offset, length)) {
                    let blob = metadata.read(&layout, offset.into(), length.into(), "exports trie")?;
                    export_entries(blob, &layout, &mut found)?;
                }
            }
        }
    }
    Ok(found)
}
