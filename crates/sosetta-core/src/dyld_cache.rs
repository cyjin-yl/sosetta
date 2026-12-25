// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Read a split arm64e dyld shared cache: files, mappings, images and code roots.
//!
//! Ported from `scripts/route_a_zeta/zeta_dyld_cache.py` (`CacheFile`,
//! `Cache`, `Image`, `Coverage`), which remains the reference for every check
//! here. Only what proving and auditing the cache's code needs: the main file
//! and its subcaches, every mapping with its slide info, the image list, each
//! image's segments, instruction sections, function starts and unwind
//! encodings, and the rebase targets of slide info version 5. Nothing here
//! writes.
//!
//! Structures follow dyld's include/mach-o/dyld_cache_format.h and
//! fixup-chains.h:
//! <https://github.com/apple-oss-distributions/dyld/blob/main/include/mach-o/dyld_cache_format.h>
//!
//! Addresses the reference computes with unbounded integers are held as
//! `i128`/`u128` until they are checked, so a value past the 64-bit space is
//! refused where the reference refuses it instead of wrapping.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::path::Path;
use std::sync::OnceLock;

use crate::proof::ProofError;
use crate::roots::{self, Bytes};

// Preserve the cache reader's public input type while sharing its stable
// backing with the offline writer.
pub use crate::input::FileData;
#[cfg(unix)]
pub use crate::input::FileMap;

const LC_SEGMENT_64: u32 = 0x19;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_DATA_IN_CODE: u32 = 0x29;
const LC_ID_DYLIB: u32 = 0xD;
pub const INSTRUCTIONS: u32 = 0x8000_0400;
pub const S_SYMBOL_STUBS: u32 = 8;
/// Fast-mode `__objc_stubs` entry: adrp/ldr x1, adrp/add/ldr/braa x16, 2 brk.
const OBJC_STUB: u64 = 32;
pub const VM_PROT_EXECUTE: u32 = 4;
const SLIDE_V5_NO_REBASE: u16 = 0xFFFF;
const HEADER_MAPPINGS: u128 = 0x10;
const HEADER_SIGNATURE: u128 = 0x28;
const HEADER_MAPPING_SLIDE: u128 = 0x138;
const HEADER_SUBCACHES: u128 = 0x188;
const HEADER_IMAGES: u128 = 0x1C0;
const HEADER_OBJC_OPTS: u128 = 0x1D0;
/// `dyld_subcache_entry`: uuid, cacheVMOffset, fileSuffix[32].
const SUBCACHE_ENTRY: u128 = 56;
/// adrp x1; add x1, x1, #imm12; b local msgSend; brk #1
const OBJC_SELECTOR_STUB: u64 = 16;
const MAX_OBJC_MSGSEND_IMAGES: u64 = 4096;
const U64_LIMIT: u128 = 1 << 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheError(pub String);

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CacheError {}

impl From<ProofError> for CacheError {
    fn from(error: ProofError) -> CacheError {
        CacheError(error.0)
    }
}

type Checked<T> = Result<T, CacheError>;

fn fail<T>(message: impl Into<String>) -> Checked<T> {
    Err(CacheError(message.into()))
}

fn require(condition: bool, message: impl FnOnce() -> String) -> Checked<()> {
    if condition { Ok(()) } else { fail(message()) }
}

/// `bounded`: `size` bytes at `offset` stay inside `data`.
fn bounded(data: &[u8], offset: u128, size: u128, label: &str) -> Checked<()> {
    let length = data.len() as u128;
    require(offset <= length && size <= length - offset, || format!("{label} leaves the cache file"))
}

/// Little-endian reads that fail like `struct.unpack_from` on a short buffer.
struct Le<'a>(&'a [u8]);

impl Le<'_> {
    fn array<const N: usize>(&self, at: u128) -> Checked<[u8; N]> {
        usize::try_from(at).ok()
            .and_then(|start| self.0.get(start..start.checked_add(N)?))
            .map(|slice| slice.try_into().unwrap())
            .ok_or_else(|| CacheError(format!("unpack requires {N} bytes at {at:#x}")))
    }
    fn u16(&self, at: u128) -> Checked<u16> {
        self.array(at).map(u16::from_le_bytes)
    }
    fn u32(&self, at: u128) -> Checked<u32> {
        self.array(at).map(u32::from_le_bytes)
    }
    fn u64(&self, at: u128) -> Checked<u64> {
        self.array(at).map(u64::from_le_bytes)
    }
}

/// The text before the first NUL.
fn before_nul(raw: &[u8]) -> &[u8] {
    raw.split(|&byte| byte == 0).next().unwrap_or(raw)
}

/// `bytes.decode()`: strict UTF-8.
fn utf8(raw: &[u8], what: &str) -> Checked<String> {
    String::from_utf8(raw.to_vec()).map_err(|_| CacheError(format!("{what} is not UTF-8")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mapping {
    pub address: u64,
    pub size: u64,
    pub fileoff: u64,
    pub maxprot: u32,
    pub initprot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidMapping {
    pub mapping: Mapping,
    pub info_offset: u64,
    pub info_size: u64,
    pub flags: u64,
}

/// One file of a split cache.
pub struct CacheFile {
    /// The file name (`path.name` in the reference).
    pub name: String,
    pub data: FileData,
    pub mappings: Vec<Mapping>,
    /// (offset, size) of the code signature.
    pub signature: (u64, u64),
    pub slid: Vec<SlidMapping>,
}

impl CacheFile {
    pub fn parse(name: String, data: impl Into<FileData>) -> Checked<CacheFile> {
        let data = data.into();
        require(data.len() as u128 >= HEADER_IMAGES + 8, || format!("{name}: truncated cache header"))?;
        let magic = &data[..16];
        let trimmed = &magic[..magic.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1)];
        if !magic.starts_with(b"dyld_v1") || !trimmed.ends_with(b"arm64e") {
            return fail(format!("{name}: not an arm64e dyld cache file"));
        }
        let le = Le(&data);
        let (offset, count) = (u128::from(le.u32(HEADER_MAPPINGS)?), u128::from(le.u32(HEADER_MAPPINGS + 4)?));
        require(offset >= HEADER_IMAGES + 8 && count > 0, || "unsupported cache header/mapping layout".into())?;
        bounded(&data, offset, 32 * count, "mapping table")?;
        let mut mappings = Vec::new();
        for index in 0..count {
            let at = offset + 32 * index;
            mappings.push(Mapping {
                address: le.u64(at)?, size: le.u64(at + 8)?, fileoff: le.u64(at + 16)?,
                maxprot: le.u32(at + 24)?, initprot: le.u32(at + 28)?,
            });
        }
        let signature = (le.u64(HEADER_SIGNATURE)?, le.u64(HEADER_SIGNATURE + 8)?);
        bounded(&data, signature.0.into(), signature.1.into(), "code signature")?;
        require(signature.0 > 0 && signature.1 > 0, || "cache lacks a code signature".into())?;
        let mut occupied = Vec::new();
        for mapping in &mappings {
            let (fileoff, size) = (u128::from(mapping.fileoff), u128::from(mapping.size));
            bounded(&data, fileoff, size, "mapped bytes")?;
            require(size > 0 && u128::from(mapping.address) + size <= U64_LIMIT && fileoff + size <= u128::from(signature.0),
                    || "invalid mapping range".into())?;
            require(mapping.initprot & !mapping.maxprot == 0, || "mapping protection exceeds maximum".into())?;
            occupied.push((fileoff, fileoff + size));
        }
        occupied.sort_unstable();
        require(occupied.windows(2).all(|pair| pair[0].1 <= pair[1].0), || "overlapping file mappings".into())?;
        let (slide_offset, slide_count) =
            (u128::from(le.u32(HEADER_MAPPING_SLIDE)?), u128::from(le.u32(HEADER_MAPPING_SLIDE + 4)?));
        bounded(&data, slide_offset, 56 * slide_count, "mapping/slide table")?;
        let mut slid = Vec::new();
        for index in 0..slide_count {
            let at = slide_offset + 56 * index;
            slid.push(SlidMapping {
                mapping: Mapping {
                    address: le.u64(at)?, size: le.u64(at + 8)?, fileoff: le.u64(at + 16)?,
                    maxprot: le.u32(at + 48)?, initprot: le.u32(at + 52)?,
                },
                info_offset: le.u64(at + 24)?, info_size: le.u64(at + 32)?, flags: le.u64(at + 40)?,
            });
        }
        let known: HashSet<Mapping> = mappings.iter().copied().collect();
        for entry in &slid {
            require(known.contains(&entry.mapping), || "slide mapping differs from mapping table".into())?;
            bounded(&data, entry.info_offset.into(), entry.info_size.into(), "slide info")?;
        }
        Ok(CacheFile { name, data, mappings, signature, slid })
    }
}

/// One virtual mapping of the whole cache; ordered as the reference sorts its tuples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Region {
    pub address: u64,
    pub size: u64,
    pub file: usize,
    pub fileoff: u64,
    pub maxprot: u32,
}

impl Region {
    fn end(&self) -> u128 {
        u128::from(self.address) + u128::from(self.size)
    }
}

pub struct Cache {
    pub files: Vec<CacheFile>,
    /// Every mapping of every file, sorted by address.
    pub regions: Vec<Region>,
    /// (address, install name) in image-table order.
    pub images: Vec<(u64, String)>,
    /// Images the ObjC optimization header lists as message-send selector pools.
    pub objc_msgsend_images: BTreeSet<u64>,
    /// Image ownership and the cache metadata already parsed from this snapshot.
    /// Shared pool planning must also protect unselected images' zero bytes.
    pool_protection: OnceLock<Checked<PoolProtection>>,
}

/// Small pool-planning index; no image contents or proofs are retained.
pub(crate) struct PoolProtection {
    /// Highest protected file offset in each entry of `Cache::regions`.
    pub region_ends: Vec<u64>,
    /// Cache-owned file ranges, separate from image-owned virtual ranges.
    pub metadata: Vec<Vec<(u64, u64)>>,
}

impl Cache {
    /// Snapshot the main file at `main` and the subcaches its header names.
    /// Each header and its later code reads use the same independent backing.
    pub fn open(main: &Path) -> Checked<Cache> {
        let name = main.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        Cache::load(&name, |suffix| {
            let mut path = main.as_os_str().to_owned();
            path.push(suffix);
            FileData::open(Path::new(&path)).map_err(|error| CacheError(error.to_string()))
        })
    }

    /// The cache whose main file is named `name`; `read(suffix)` returns the
    /// bytes of the file named `name + suffix` (the main file for "").
    pub fn load<D: Into<FileData>>(name: &str, mut read: impl FnMut(&str) -> Checked<D>) -> Checked<Cache> {
        let main = CacheFile::parse(name.to_owned(), read("")?)?;
        let le = Le(&main.data);
        let (offset, count) = (u128::from(le.u32(HEADER_SUBCACHES)?), u128::from(le.u32(HEADER_SUBCACHES + 4)?));
        bounded(&main.data, offset, SUBCACHE_ENTRY * count, "subcache table")?;
        let table = main.data[offset as usize..(offset + SUBCACHE_ENTRY * count) as usize].to_vec();
        let mut files = vec![main];
        let mut suffixes: HashSet<String> = HashSet::new();
        for entry in table.chunks_exact(SUBCACHE_ENTRY as usize) {
            let raw = &entry[24..56];
            require(raw.contains(&0), || "unterminated subcache suffix".into())?;
            let raw = before_nul(raw);
            require(raw.is_ascii(), || "subcache suffix is not ASCII".into())?;
            let suffix = String::from_utf8(raw.to_vec()).unwrap();
            require(suffix.starts_with('.') && !suffix.contains('/') && !suffix.contains('\\')
                    && suffix != "." && suffix != ".." && !suffixes.contains(&suffix),
                    || "invalid/duplicate subcache suffix".into())?;
            suffixes.insert(suffix.clone());
            let child = CacheFile::parse(format!("{name}{suffix}"), read(&suffix)?)?;
            require(child.data[0x58..0x68] == entry[..16], || "subcache UUID mismatch".into())?;
            files.push(child);
        }
        let mut regions: Vec<Region> = files.iter().enumerate()
            .flat_map(|(file, cache_file)| cache_file.mappings.iter().map(move |mapping| Region {
                address: mapping.address, size: mapping.size, file, fileoff: mapping.fileoff, maxprot: mapping.maxprot,
            }))
            .collect();
        regions.sort_unstable();
        require(regions.windows(2).all(|pair| pair[0].end() <= u128::from(pair[1].address)),
                || "overlapping virtual cache mappings".into())?;
        let mut cache = Cache {
            files, regions, images: Vec::new(), objc_msgsend_images: BTreeSet::new(),
            pool_protection: OnceLock::new(),
        };
        let header = &cache.files[0].data;
        let le = Le(header);
        let (offset, count) = (u128::from(le.u32(HEADER_IMAGES)?), u128::from(le.u32(HEADER_IMAGES + 4)?));
        bounded(header, offset, 32 * count, "image table")?;
        let (mut images, mut paths, mut addresses) = (Vec::new(), HashSet::new(), HashSet::new());
        for index in 0..count {
            let at = offset + 32 * index;
            let (address, path_offset) = (le.u64(at)?, u128::from(le.u32(at + 24)?));
            bounded(header, path_offset, 1, "image path")?;
            let start = path_offset as usize;
            let end = header[start..].iter().position(|&byte| byte == 0).map(|length| start + length);
            let Some(end) = end.filter(|&end| end > start) else {
                return fail("missing/unterminated image path");
            };
            let path = utf8(&header[start..end], "image path")?;
            require(!paths.contains(&path) && !addresses.contains(&address), || "duplicate image path/address".into())?;
            paths.insert(path.clone());
            addresses.insert(address);
            cache.locate(address.into())?;
            images.push((address, path));
        }
        cache.images = images;
        cache.objc_msgsend_images = cache.objc_msgsend()?;
        Ok(cache)
    }

    /// `_objc_msgsend_images`: the v4 ObjC optimization header's message-send image array.
    ///
    /// These are existing image-table entries, not new code roots. Each image
    /// independently bounds and validates its adjacent selector-stub records.
    /// Legacy v1/v2 headers do not contain this array; unknown layouts fail.
    fn objc_msgsend(&self) -> Checked<BTreeSet<u64>> {
        let le = Le(&self.files[0].data);
        let header_end = u128::from(le.u32(HEADER_MAPPINGS)?);
        if header_end < HEADER_OBJC_OPTS + 16 {
            return Ok(BTreeSet::new());
        }
        let (offset, size) = (u128::from(le.u64(HEADER_OBJC_OPTS)?), u128::from(le.u64(HEADER_OBJC_OPTS + 8)?));
        if offset == 0 && size == 0 {
            return Ok(BTreeSet::new());
        }
        require(offset > 0 && size >= 8, || "invalid ObjC optimization header".into())?;
        let base = u128::from(self.files[0].mappings[0].address);
        require(base + offset + size <= U64_LIMIT, || "ObjC optimization header overflow".into())?;
        let version = Le(self.read((base + offset) as i128, 8)?).u32(0)?;
        if version == 1 || version == 2 {
            require(size == if version == 1 { 56 } else { 72 }, || "unknown legacy ObjC optimization layout".into())?;
            self.read((base + offset) as i128, size)?;
            return Ok(BTreeSet::new());
        }
        require(version == 4 && size == 136, || "unsupported ObjC optimization layout".into())?;
        let table_offset = u128::from(Le(self.read((base + offset) as i128, size)?).u64(0x80)?);
        require(table_offset > 0 && base + table_offset + 16 <= U64_LIMIT, || "invalid ObjC message-send image table".into())?;
        let table = Le(self.read((base + table_offset) as i128, 16)?);
        let (count, array_offset) = (table.u64(0)?, u128::from(table.u64(8)?));
        require(0 < count && count <= MAX_OBJC_MSGSEND_IMAGES, || "invalid ObjC message-send image count".into())?;
        require(array_offset > 0 && base + array_offset + u128::from(count) * 8 <= U64_LIMIT,
                || "invalid ObjC message-send image array".into())?;
        let array = Le(self.read((base + array_offset) as i128, u128::from(count) * 8)?);
        let mut addresses = Vec::new();
        for index in 0..u128::from(count) {
            addresses.push(base + u128::from(array.u64(8 * index)?));
        }
        let known: HashSet<u128> = self.images.iter().map(|&(address, _)| u128::from(address)).collect();
        let unique: BTreeSet<u128> = addresses.iter().copied().collect();
        require(unique.len() as u64 == count && addresses.iter().all(|address| known.contains(address)),
                || "ObjC message-send array has duplicate or undeclared images".into())?;
        Ok(unique.into_iter().map(|address| address as u64).collect())
    }

    /// (file index, file offset, bytes left in the mapping) of an unslid address.
    pub fn locate(&self, address: i128) -> Checked<(usize, u64, u64)> {
        if let Ok(address) = u64::try_from(address) {
            let position = self.regions.partition_point(|region| region.address <= address);
            if position > 0 {
                let region = self.regions[position - 1];
                if u128::from(address) < region.end() {
                    let room = (region.end() - u128::from(address)) as u64;
                    return Ok((region.file, region.fileoff + (address - region.address), room));
                }
            }
        }
        fail(format!("{address:#x} is not mapped by the cache"))
    }

    pub fn read(&self, address: i128, length: u128) -> Checked<&[u8]> {
        let (file, offset, room) = self.locate(address)?;
        if u128::from(room) < length {
            return fail(format!("{address:#x}+{length:#x} crosses a mapping"));
        }
        Ok(&self.files[file].data[offset as usize..(u128::from(offset) + length) as usize])
    }

    /// Protect every image's declared ranges, even when all their bytes are
    /// zero or the caller selected another image. Intersect each range with
    /// every mapping it reaches; segments need not start in the mapping whose
    /// tail they own. The known cache tables are protected independently.
    pub(crate) fn pool_protection(&self) -> Checked<&PoolProtection> {
        self.pool_protection.get_or_init(|| {
            fn file_range(cache: &Cache, ranges: &mut [Vec<(u64, u64)>], file: usize,
                          offset: u128, size: u128) -> Checked<()> {
                bounded(&cache.files[file].data, offset, size, "pool metadata")?;
                if size != 0 {
                    ranges[file].push((offset as u64, (offset + size) as u64));
                }
                Ok(())
            }
            fn virtual_range(cache: &Cache, ranges: &mut [Vec<(u64, u64)>], address: u128,
                             size: u128) -> Checked<()> {
                let (file, offset, room) = cache.locate(address as i128)?;
                require(size <= u128::from(room), || "pool metadata crosses a mapping".into())?;
                file_range(cache, ranges, file, offset.into(), size)
            }

            let mut metadata = vec![Vec::new(); self.files.len()];
            for (file, cache_file) in self.files.iter().enumerate() {
                let le = Le(&cache_file.data);
                let mapping = u128::from(le.u32(HEADER_MAPPINGS)?);
                file_range(self, &mut metadata, file, 0, mapping)?;
                file_range(self, &mut metadata, file, mapping, 32 * u128::from(le.u32(HEADER_MAPPINGS + 4)?))?;
                file_range(self, &mut metadata, file, le.u32(HEADER_MAPPING_SLIDE)?.into(),
                           56 * u128::from(le.u32(HEADER_MAPPING_SLIDE + 4)?))?;
                for slid in &cache_file.slid {
                    file_range(self, &mut metadata, file, slid.info_offset.into(), slid.info_size.into())?;
                }
            }
            let le = Le(&self.files[0].data);
            file_range(self, &mut metadata, 0, le.u32(HEADER_SUBCACHES)?.into(),
                       SUBCACHE_ENTRY * u128::from(le.u32(HEADER_SUBCACHES + 4)?))?;
            let (images, count) = (u128::from(le.u32(HEADER_IMAGES)?), u128::from(le.u32(HEADER_IMAGES + 4)?));
            file_range(self, &mut metadata, 0, images, 32 * count)?;
            for index in 0..count {
                let offset = le.u32(images + 32 * index + 24)? as usize;
                let length = self.files[0].data[offset..].iter().position(|&byte| byte == 0)
                    .ok_or_else(|| CacheError("unterminated image path in pool metadata".into()))? + 1;
                file_range(self, &mut metadata, 0, offset as u128, length as u128)?;
            }
            if u128::from(le.u32(HEADER_MAPPINGS)?) >= HEADER_OBJC_OPTS + 16 {
                let (offset, size) = (u128::from(le.u64(HEADER_OBJC_OPTS)?), u128::from(le.u64(HEADER_OBJC_OPTS + 8)?));
                if size != 0 {
                    let base = u128::from(self.files[0].mappings[0].address);
                    virtual_range(self, &mut metadata, base + offset, size)?;
                    let header = Le(self.read((base + offset) as i128, size)?);
                    if header.u32(0)? == 4 {
                        let table_address = base + u128::from(header.u64(0x80)?);
                        virtual_range(self, &mut metadata, table_address, 16)?;
                        let table = Le(self.read(table_address as i128, 16)?);
                        virtual_range(self, &mut metadata, base + u128::from(table.u64(8)?),
                                      8 * u128::from(table.u64(0)?))?;
                    }
                }
            }

            let mut region_ends = vec![0; self.regions.len()];
            for (index, region) in self.regions.iter().enumerate() {
                let end = region.fileoff + region.size;
                for &(low, high) in &metadata[region.file] {
                    if low < end && region.fileoff < high {
                        region_ends[index] = region_ends[index].max(high.min(end));
                    }
                }
            }
            let mut protect = |address: u64, size: u64| {
                let (low, high) = (u128::from(address), u128::from(address) + u128::from(size));
                let first = self.regions.partition_point(|region| region.end() <= low);
                for (index, region) in self.regions.iter().enumerate().skip(first)
                    .take_while(|(_, region)| u128::from(region.address) < high) {
                    let end = high.min(region.end());
                    if low.max(u128::from(region.address)) < end {
                        region_ends[index] = region_ends[index].max(region.fileoff + (end - u128::from(region.address)) as u64);
                    }
                }
            };
            for (address, path) in &self.images {
                let image = Image::parse(self, *address, path)?;
                let commands = Le(self.read(i128::from(*address) + 20, 4)?).u32(0)?;
                protect(*address, 32 + u64::from(commands));
                for (_, segment) in &image.segments { protect(segment.vmaddr, segment.vmsize); }
                for section in image.all_sections() { protect(section.addr, section.size); }
                for entry in image.data_in_code { protect(entry.addr, entry.size); }
            }
            Ok(PoolProtection { region_ends, metadata })
        }).as_ref().map_err(Clone::clone)
    }

    /// Sorted unique rebase targets of every slid mapping (slide info version 5).
    pub fn slide_targets(&self) -> Checked<Vec<u64>> {
        let mut targets = Vec::new();
        for cache_file in &self.files {
            let le = Le(&cache_file.data);
            for entry in &cache_file.slid {
                if entry.info_size == 0 {
                    continue;
                }
                let info = u128::from(entry.info_offset);
                require(entry.info_size >= 24, || "truncated slide info header".into())?;
                let (version, page_size, count) = (le.u32(info)?, u128::from(le.u32(info + 4)?), u128::from(le.u32(info + 8)?));
                let value_add = le.u64(info + 16)?;
                if version != 5 {
                    return fail(format!("{}: slide info version {version}, expected 5", cache_file.name));
                }
                require((page_size == 4096 || page_size == 16384) && count * page_size == u128::from(entry.mapping.size),
                        || "unsupported slide page geometry".into())?;
                require(24 + 2 * count <= u128::from(entry.info_size), || "slide page starts leave slide info".into())?;
                require(u128::from(value_add) + 0x3_FFFF_FFFF < U64_LIMIT, || "slide target overflows address".into())?;
                let fileoff = u128::from(entry.mapping.fileoff);
                for page in 0..count {
                    let delta = le.u16(info + 24 + 2 * page)?;
                    if delta == SLIDE_V5_NO_REBASE {
                        continue;
                    }
                    let mut at = fileoff + page * page_size + u128::from(delta);
                    let end = fileoff + (page + 1) * page_size;
                    loop {
                        require(at % 8 == 0 && at + 8 <= end, || "slide chain leaves its page".into())?;
                        let raw = le.u64(at)?;
                        targets.push((raw & 0x3_FFFF_FFFF) + value_add);
                        let step = u128::from((raw >> 52) & 0x7FF);
                        if step == 0 {
                            break;
                        }
                        at += step * 8;
                    }
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();
        Ok(targets)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub segment: String,
    pub name: String,
    pub addr: u64,
    pub size: u64,
    /// The load command's file offset, or the cache offset of a selector pool.
    pub fileoff: u64,
    pub flags: u32,
    pub reserved2: u32,
}

/// An instruction section with the cache file and offset that hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSection {
    pub section: Section,
    pub offset: u64,
    pub file: usize,
}

/// A declared non-instruction range, resolved from its Mach-O header-relative
/// offset to an unslid address. Cache-file offsets are obtained via `Cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataInCode {
    pub addr: u64,
    pub size: u64,
    pub kind: u16,
}

pub struct Image<'c> {
    pub cache: &'c Cache,
    pub address: u64,
    pub path: String,
    /// Segments by name, in load-command order.
    pub segments: Vec<(String, Segment)>,
    pub sections: Vec<Section>,
    function_starts_command: Option<(u32, u32)>,
    pub selector_sections: Vec<Section>,
    pub data_in_code: Vec<DataInCode>,
}

impl<'c> Image<'c> {
    pub fn parse(cache: &'c Cache, address: u64, path: &str) -> Checked<Image<'c>> {
        let header = Le(cache.read(address.into(), 24)?);
        let (magic, cpu, filetype) = (header.u32(0)?, header.u32(4)?, header.u32(12)?);
        let (ncmds, sizeofcmds) = (header.u32(16)?, header.u32(20)?);
        if magic != 0xFEED_FACF || cpu != 0x0100_000C || !matches!(filetype, 2 | 6 | 7 | 8) {
            return fail(format!("{path}: no 64-bit Mach-O header at {address:#x}"));
        }
        require(sizeofcmds % 8 == 0 && ncmds <= sizeofcmds / 8, || format!("{path}: bad command geometry"))?;
        let commands = cache.read(i128::from(address) + 32, sizeofcmds.into())?;
        let le = Le(commands);
        let length = commands.len() as u128;
        let mut image = Image {
            cache, address, path: path.to_owned(), segments: Vec::new(), sections: Vec::new(),
            function_starts_command: None, selector_sections: Vec::new(), data_in_code: Vec::new(),
        };
        let mut data_in_code_command = None;
        let objc_pool = cache.objc_msgsend_images.contains(&address);
        let mut install_name: Option<String> = None;
        let mut at = 0u128;
        for _ in 0..ncmds {
            require(at + 8 <= length, || format!("{path}: truncated command"))?;
            let (command, size) = (le.u32(at)?, u128::from(le.u32(at + 4)?));
            require(size >= 8 && size % 8 == 0 && at + size <= length, || format!("{path}: bad command size"))?;
            let body = &commands[at as usize..(at + size) as usize];
            if command == LC_SEGMENT_64 {
                require(size >= 72, || format!("{path}: truncated segment"))?;
                let name = utf8(before_nul(&body[8..24]), "segment name")?;
                let segment = Segment {
                    vmaddr: le.u64(at + 24)?, vmsize: le.u64(at + 32)?,
                    fileoff: le.u64(at + 40)?, filesize: le.u64(at + 48)?,
                };
                let end = u128::from(segment.vmaddr) + u128::from(segment.vmsize);
                require(image.segment(&name).is_none() && end <= U64_LIMIT, || format!("{path}: invalid segment range"))?;
                image.segments.push((name.clone(), segment));
                let nsects = u128::from(le.u32(at + 64)?);
                require(size == 72 + 80 * nsects, || format!("{path}: bad section table"))?;
                for index in 0..nsects {
                    let base = at + 72 + 80 * index;
                    let (addr, size) = (le.u64(base + 32)?, le.u64(base + 40)?);
                    let fileoff = le.u32(base + 48)?;
                    let (flags, reserved2) = (le.u32(base + 64)?, le.u32(base + 72)?);
                    require(u128::from(segment.vmaddr) <= u128::from(addr) && u128::from(addr) <= end
                            && u128::from(size) <= end - u128::from(addr),
                            || format!("{path}: section leaves its segment"))?;
                    let section_name = utf8(before_nul(&commands[base as usize..base as usize + 16]), "section name")?;
                    image.sections.push(Section {
                        segment: name.clone(), name: section_name, addr, size, fileoff: fileoff.into(), flags, reserved2,
                    });
                }
            } else if command == LC_FUNCTION_STARTS {
                require(size == 16 && image.function_starts_command.is_none(),
                        || format!("{path}: invalid function starts command"))?;
                image.function_starts_command = Some((le.u32(at + 8)?, le.u32(at + 12)?));
            } else if command == LC_DATA_IN_CODE {
                require(size == 16 && data_in_code_command.is_none(),
                        || format!("{path}: invalid or duplicate data-in-code command"))?;
                data_in_code_command = Some((le.u32(at + 8)?, le.u32(at + 12)?));
            } else if command == LC_ID_DYLIB && objc_pool {
                require(size >= 24 && install_name.is_none(), || format!("{path}: invalid pool dylib identity"))?;
                let start = u128::from(le.u32(at + 8)?);
                require(24 <= start && start < size, || format!("{path}: pool dylib name leaves command"))?;
                let raw = &body[start as usize..];
                require(raw.contains(&0), || format!("{path}: unterminated pool dylib name"))?;
                install_name = Some(utf8(before_nul(raw), "pool dylib name")?);
            }
            at += size;
        }
        require(at == u128::from(sizeofcmds), || format!("{path}: unconsumed load command bytes"))?;
        if objc_pool {
            require(filetype == 6 && install_name.as_deref() == Some(path),
                    || format!("{path}: ObjC pool image identity differs"))?;
            let section = image.selector_stub_section()?;
            image.selector_sections.push(section);
        }
        if let Some((offset, size)) = data_in_code_command {
            image.data_in_code = image.parse_data_in_code(offset, size, sizeofcmds)?;
        }
        Ok(image)
    }

    fn parse_data_in_code(&self, offset: u32, size: u32, sizeofcmds: u32) -> Checked<Vec<DataInCode>> {
        let path = &self.path;
        require(size % 8 == 0, || format!("{path}: data-in-code table has a partial entry"))?;
        if size == 0 {
            return Ok(Vec::new());
        }
        let linkedit = self.segment("__LINKEDIT")
            .ok_or_else(|| CacheError(format!("{path}: data-in-code table has no __LINKEDIT segment")))?;
        let (offset, size) = (u128::from(offset), u128::from(size));
        let (fileoff, filesize) = (u128::from(linkedit.fileoff), u128::from(linkedit.filesize));
        require(linkedit.filesize <= linkedit.vmsize && fileoff + filesize <= U64_LIMIT
                && fileoff <= offset && offset + size <= fileoff + filesize,
                || format!("{path}: data-in-code table leaves file-backed __LINKEDIT"))?;
        let address = u128::from(linkedit.vmaddr) + offset - fileoff;
        let end = address + size;
        require(end <= U64_LIMIT, || format!("{path}: data-in-code table address overflows"))?;
        let header_end = u128::from(self.address) + 32 + u128::from(sizeofcmds);
        require(end <= u128::from(self.address) || header_end <= address,
                || format!("{path}: data-in-code table overlaps Mach-O load commands"))?;
        let sections = self.instruction_sections()?;
        require(!sections.iter().any(|code| address < u128::from(code.section.addr) + u128::from(code.section.size)
                                    && u128::from(code.section.addr) < end),
                || format!("{path}: data-in-code table overlaps an instruction section"))?;
        let data = Le(self.cache.read(address as i128, size)?);
        let mut entries = Vec::new();
        for at in (0..size).step_by(8) {
            let (offset, length, kind) = (data.u32(at)?, data.u16(at + 4)?, data.u16(at + 6)?);
            let width = match kind {
                1 | 2 => 1,
                3 => 2,
                4 | 5 => 4,
                _ => return fail(format!("{path}: unknown data-in-code kind {kind}")),
            };
            require(length > 0 && length % width == 0,
                    || format!("{path}: invalid data-in-code entry length"))?;
            // loader.h and mach_o/DataInCode.h define the entry offset from
            // mach_header, unlike the LINKEDIT command's file offset above.
            let start = u128::from(self.address) + u128::from(offset);
            let end = start + u128::from(length);
            require(end <= U64_LIMIT, || format!("{path}: data-in-code entry address overflows"))?;
            let owners: Vec<_> = self.sections.iter().filter(|section| section.flags & INSTRUCTIONS != 0
                && u128::from(section.addr) <= start && end <= u128::from(section.addr) + u128::from(section.size)).collect();
            let [owner] = owners[..] else {
                return fail(format!("{path}: data-in-code entry is not contained in one instruction section"));
            };
            let segment = self.segment(&owner.segment).unwrap();
            require(segment.filesize <= segment.vmsize
                    && u128::from(segment.vmaddr) <= start && end <= u128::from(segment.vmaddr) + u128::from(segment.filesize),
                    || format!("{path}: data-in-code entry is not file-backed"))?;
            self.cache.read(start as i128, u128::from(length))?;
            entries.push(DataInCode { addr: start as u64, size: length.into(), kind });
        }
        entries.sort_unstable_by_key(|entry| entry.addr);
        require(entries.windows(2).all(|pair| u128::from(pair[0].addr) + u128::from(pair[0].size) <= u128::from(pair[1].addr)),
                || format!("{path}: overlapping data-in-code entries"))?;
        Ok(entries)
    }

    pub fn segment(&self, name: &str) -> Option<&Segment> {
        self.segments.iter().find(|(segment, _)| segment == name).map(|(_, segment)| segment)
    }

    fn text(&self) -> Checked<&Segment> {
        self.segment("__TEXT").ok_or_else(|| CacheError(format!("{}: no __TEXT segment", self.path)))
    }

    fn all_sections(&self) -> impl Iterator<Item = &Section> {
        self.sections.iter().chain(&self.selector_sections)
    }

    /// Validate all 16-byte selector records after a declared pool's __TEXT.
    ///
    /// The enclosing RX mapping bounds the read. Only the contiguous exact
    /// ADRP/ADD/B/BRK records become code; trailing zero padding is excluded.
    /// Any other data, opcode, gap, target, or following image rejects this
    /// layout. The branch target remains owned and proved by this Mach-O.
    fn selector_stub_section(&self) -> Checked<Section> {
        let path = &self.path;
        let text = self.segment("__TEXT").filter(|text| text.vmaddr == self.address)
            .ok_or_else(|| CacheError(format!("{path}: invalid ObjC pool __TEXT")))?;
        let start = u128::from(text.vmaddr) + u128::from(text.vmsize);
        let (index, header_off, room) = self.cache.locate(self.address.into())?;
        let end = u128::from(self.address) + u128::from(room);
        require(u128::from(self.address) < start && start < end && start % 16 == 0 && (end - start) % 16 == 0
                && end - start <= 1 << 27, || format!("{path}: invalid selector-stub extent"))?;
        require(!self.cache.images.iter().any(|&(address, _)| start <= u128::from(address) && u128::from(address) < end),
                || format!("{path}: selector pool overlaps another image"))?;
        let mapping = self.cache.files[index].mappings.iter()
            .find(|mapping| mapping.address <= self.address && u128::from(self.address) < u128::from(mapping.address) + u128::from(mapping.size))
            .ok_or_else(|| CacheError(format!("{path}: no mapping holds the image")))?;
        require(mapping.maxprot == 5 && mapping.initprot == 5, || format!("{path}: selector pool is not read/execute only"))?;
        let start = start as u64;
        let offset = header_off + (start - self.address);
        let raw = self.cache.read(start.into(), end - u128::from(start))?;
        let records: Vec<[u32; 4]> = raw.chunks_exact(16)
            .map(|record| std::array::from_fn(|word| u32::from_le_bytes(record[4 * word..4 * word + 4].try_into().unwrap())))
            .collect();
        let used = records.iter().rposition(|record| record.iter().any(|&word| word != 0)).map_or(0, |last| last + 1);
        require(used > 0 && records[..used].iter().all(|record| record.iter().any(|&word| word != 0)),
                || format!("{path}: empty or interrupted selector-stub records"))?;
        let records = &records[..used];
        require(records.iter().all(|r| r[0] & 0x9F00_001F == 0x9000_0001 && r[1] & 0xFFC0_03FF == 0x9100_0021
                                   && r[2] & 0xFC00_0000 == 0x1400_0000 && r[3] == 0xD420_0020),
                || format!("{path}: unsupported selector-stub record"))?;
        let displacement = i128::from(((records[0][2] & 0x03FF_FFFF) ^ 0x0200_0000) as i32 - 0x0200_0000);
        let target = i128::from(start) + 8 + displacement * 4;
        let declared = self.function_starts()?.iter().any(|&function| function as i128 == target)
            && self.sections.iter().any(|section| section.flags & INSTRUCTIONS != 0
                && i128::from(section.addr) <= target && target < i128::from(section.addr) + i128::from(section.size));
        require(declared, || format!("{path}: selector target lacks a declared function"))?;
        let agree = records.iter().enumerate().all(|(row, record)| {
            let distance = target - i128::from(start) - 8 - 16 * row as i128;
            (-(1 << 27)..1 << 27).contains(&distance)
                && i128::from(record[2] & 0x03FF_FFFF) == distance.div_euclid(4) & 0x03FF_FFFF
        });
        require(agree, || format!("{path}: selector records have different branch targets"))?;
        Ok(Section {
            segment: "__CACHE_OBJC".into(), name: "__selector_stubs".into(), addr: start,
            size: used as u64 * OBJC_SELECTOR_STUB, fileoff: offset, flags: INSTRUCTIONS | S_SYMBOL_STUBS,
            reserved2: OBJC_SELECTOR_STUB as u32,
        })
    }

    /// Instruction sections with the file and offset that hold them, all in one cache file.
    pub fn instruction_sections(&self) -> Checked<Vec<CodeSection>> {
        let path = &self.path;
        let (mut found, mut files) = (Vec::new(), BTreeSet::new());
        for section in self.all_sections() {
            if section.flags & INSTRUCTIONS == 0 || section.size == 0 {
                continue;
            }
            require(section.addr % 4 == 0 && section.size % 4 == 0 && !matches!(section.flags & 0xFF, 1 | 0xC | 0x12),
                    || format!("{path}: invalid instruction section"))?;
            let (index, offset, room) = self.cache.locate(section.addr.into())?;
            if room < section.size {
                return fail(format!("{path}: {} crosses a mapping", section.name));
            }
            require(offset % 4 == 0, || format!("{path}: unaligned code file offset"))?;
            let end = u128::from(section.addr) + u128::from(section.size);
            require(self.cache.regions.iter().any(|region| region.file == index && region.address <= section.addr
                                                  && end <= region.end() && region.maxprot & VM_PROT_EXECUTE != 0),
                    || format!("{path}: instruction section is not executable"))?;
            files.insert(index);
            found.push(CodeSection { section: section.clone(), offset, file: index });
        }
        if files.len() > 1 {
            return fail(format!("{path}: instruction sections span cache files"));
        }
        Ok(found)
    }

    /// Declared function starts in order; a value past the 64-bit space saturates.
    pub fn function_starts(&self) -> Checked<Vec<u128>> {
        let (Some((dataoff, datasize)), Some(linkedit)) = (self.function_starts_command, self.segment("__LINKEDIT")) else {
            return Ok(Vec::new());
        };
        if datasize == 0 {
            return Ok(Vec::new());
        }
        let at = i128::from(linkedit.vmaddr) + i128::from(dataoff) - i128::from(linkedit.fileoff);
        let blob = Bytes(self.cache.read(at, datasize.into())?);
        let (mut starts, mut cursor, mut address) = (Vec::new(), 0u128, u128::from(self.text()?.vmaddr));
        let end = blob.0.len() as u128;
        while cursor < end && blob.0[cursor as usize] != 0 {
            let (delta, next) = roots::uleb128(&blob, cursor, end)?;
            cursor = next;
            address = address.saturating_add(delta);
            starts.push(address);
        }
        Ok(starts)
    }

    fn unwind_info(&self) -> Option<&Section> {
        self.sections.iter().find(|section| section.name == "__unwind_info")
    }

    /// Function address -> compact unwind encoding.
    pub fn unwind_encodings(&self) -> Checked<BTreeMap<u128, u32>> {
        let Some(section) = self.unwind_info() else { return Ok(BTreeMap::new()) };
        let blob = self.cache.read(section.addr.into(), section.size.into())?;
        Ok(roots::unwind_blob_encodings(blob, self.text()?.vmaddr)?)
    }

    /// Exception landing pads named by the LSDAs that __unwind_info lists.
    pub fn landing_pads(&self) -> Checked<BTreeSet<u64>> {
        let mut pads = BTreeSet::new();
        let Some(section) = self.unwind_info() else { return Ok(pads) };
        let blob = self.cache.read(section.addr.into(), section.size.into())?;
        for (function, lsda) in roots::unwind_lsdas(blob, self.text()?.vmaddr)? {
            let read = |length: u128| self.cache.read(lsda as i128, length).map_err(|error| ProofError(error.0));
            roots::lsda_landing_pads(function, lsda, read, &mut pads)?;
        }
        Ok(pads)
    }

    /// Entry points of stub sections: S_SYMBOL_STUBS by their stub size, and
    /// fast-mode __objc_stubs when every entry has the fixed layout.
    pub fn stub_entries(&self) -> Checked<BTreeSet<u64>> {
        let mut entries = BTreeSet::new();
        let mut every = |section: &Section, step: u64| {
            let end = u128::from(section.addr) + u128::from(section.size);
            entries.extend((u128::from(section.addr)..end).step_by(step as usize).map(|entry| entry as u64));
        };
        for section in self.all_sections() {
            if section.flags & 0xFF == S_SYMBOL_STUBS && section.reserved2 != 0 {
                every(section, section.reserved2.into());
            } else if section.name == "__objc_stubs" && section.size % OBJC_STUB == 0 {
                let raw = self.cache.read(section.addr.into(), section.size.into())?;
                let word = |entry: &[u8], index: usize| u32::from_le_bytes(entry[4 * index..4 * index + 4].try_into().unwrap());
                let fixed = raw.chunks_exact(OBJC_STUB as usize).all(|entry| {
                    word(entry, 0) & 0x9F00_001F == 0x9000_0001                          // adrp x1
                        && matches!(word(entry, 5), 0xD71F_0A11 | 0xD61F_0200)          // braa x16, x17 / br x16
                });
                if fixed {
                    every(section, OBJC_STUB);
                }
            }
        }
        Ok(entries)
    }

    /// (strong, weak, starts): unwind-covered function starts, the other starts, all starts.
    ///
    /// Starts past the 64-bit space cannot be instruction addresses or bound
    /// one, so they are left out.
    pub fn roots(&self) -> Checked<(BTreeSet<u64>, BTreeSet<u64>, BTreeSet<u64>)> {
        let starts = self.function_starts()?;
        let covering = self.unwind_encodings()?;
        let (mut strong, mut all) = (BTreeSet::new(), BTreeSet::new());
        for &start in &starts {
            let Ok(address) = u64::try_from(start) else { continue };
            all.insert(address);
            if covering.range(..=start).next_back().is_some_and(|(_, &encoding)| encoding != 0) {
                strong.insert(address);
            }
        }
        let weak = all.difference(&strong).copied().collect();
        Ok((strong, weak, all))
    }
}

/// Reads the jump tables of one cache file: `_va_to_off` of the reference.
pub struct FileResolver<'c> {
    pub cache: &'c Cache,
    pub file: usize,
}

impl crate::proof::FileBacked for FileResolver<'_> {
    fn offset_of(&self, address: u64, length: u64) -> Option<u64> {
        self.cache.locate(address.into()).ok()
            .filter(|&(file, _, room)| file == self.file && room >= length)
            .map(|(_, offset, _)| offset)
    }
}
