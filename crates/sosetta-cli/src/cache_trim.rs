// SPDX-License-Identifier: AGPL-3.0-only
//! Cut and seal Apple arm64e dyld shared caches for minimal bring-up roots,
//! and scan kept images for soft-linked framework/library path candidates.
//!
//! Pure-Rust replacement for `trim_dyld_cache.py` (`cut`, `seal`) and
//! `dsc/soft2.py` (`cache-soft-links`), with zero external crate dependencies.

use sosetta_core::json::Json;
use sosetta_core::sha256::{sha256, sha256_hex};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt};
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

pub const MAIN_CACHE: &str = "dyld_shared_cache_arm64e";
pub const PAGE: u64 = 0x1000;
pub const SLIDE_PAGE: u64 = 0x4000;
pub const NO_REBASE: u16 = 0xffff;

const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0b;
const LC_LOAD_DYLIB: u32 = 0x0c;
const LC_ID_DYLIB: u32 = 0x0d;
const LC_SEGMENT_64: u32 = 0x19;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_DATA_IN_CODE: u32 = 0x29;
const LC_LAZY_LOAD_DYLIB_INFO: u32 = 0x3a;
const LC_LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
const LC_REEXPORT_DYLIB: u32 = 0x8000_001f;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;

const USE_COMMAND: u32 = 0x1a74_1800;
pub const DELAYED_FLAG: u32 = 8;

const WANT_FUNCTION_STARTS: u32 = 1 << 0;
const WANT_DATA_IN_CODE: u32 = 1 << 1;
const WANT_EXPORTS: u32 = 1 << 2;
const WANT_SYMTAB: u32 = 1 << 3;
const WANT_ALL_LINKEDIT: u32 = WANT_FUNCTION_STARTS | WANT_DATA_IN_CODE | WANT_EXPORTS | WANT_SYMTAB;

#[cfg(target_os = "linux")]
extern "C" {
    fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
}

#[cfg(target_os = "linux")]
const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
#[cfg(target_os = "linux")]
const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
#[cfg(target_os = "linux")]
const SEEK_DATA: i32 = 3;
#[cfg(target_os = "linux")]
const SEEK_HOLE: i32 = 4;

fn le_u32(data: &[u8], at: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = data
        .get(at..at + 4)
        .ok_or_else(|| format!("short read (u32) at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(bytes))
}

fn le_u64(data: &[u8], at: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = data
        .get(at..at + 8)
        .ok_or_else(|| format!("short read (u64) at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(bytes))
}

fn be_u32(data: &[u8], at: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = data
        .get(at..at + 4)
        .ok_or_else(|| format!("short read (be u32) at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_be_bytes(bytes))
}

fn cstr_utf8(slice: &[u8]) -> Result<String, String> {
    let raw = slice.split(|&b| b == 0).next().unwrap_or(slice);
    String::from_utf8(raw.to_vec()).map_err(|_| "non-UTF-8 C string in Mach-O/cache".to_owned())
}

#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; len];
    let mut done = 0usize;
    while done < len {
        let n = file
            .read_at(&mut buf[done..], offset + done as u64)
            .map_err(|e| format!("pread at {:#x}: {e}", offset + done as u64))?;
        if n == 0 {
            return Err(format!("unexpected EOF at {:#x} (needed {} bytes)", offset + done as u64, len - done));
        }
        done += n;
    }
    Ok(buf)
}

#[cfg(unix)]
fn read_at_upto(file: &File, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = file
            .read_at(&mut buf[done..], offset + done as u64)
            .map_err(|e| format!("pread at {:#x}: {e}", offset + done as u64))?;
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(done)
}

#[cfg(unix)]
fn write_all_at(file: &File, offset: u64, data: &[u8]) -> Result<(), String> {
    let mut done = 0usize;
    while done < data.len() {
        let n = file
            .write_at(&data[done..], offset + done as u64)
            .map_err(|e| format!("pwrite at {:#x}: {e}", offset + done as u64))?;
        if n == 0 {
            return Err(format!("short pwrite at {:#x}", offset + done as u64));
        }
        done += n;
    }
    Ok(())
}

fn read_cstr_at(file: &File, offset: u64) -> Result<String, String> {
    let mut out = Vec::new();
    let mut at = offset;
    let mut chunk = [0u8; 256];
    loop {
        let n = read_at_upto(file, at, &mut chunk)?;
        if n == 0 {
            break;
        }
        if let Some(pos) = chunk[..n].iter().position(|&b| b == 0) {
            out.extend_from_slice(&chunk[..pos]);
            break;
        }
        out.extend_from_slice(&chunk[..n]);
        at += n as u64;
    }
    String::from_utf8(out).map_err(|_| format!("non-UTF-8 string at {offset:#x}"))
}

/// Extract the arm64 slice of a universal Mach-O file; return non-fat inputs unchanged.
pub fn thin_arm64(data: &[u8]) -> Result<&[u8], String> {
    if data.get(0..4) != Some(&[0xca, 0xfe, 0xba, 0xbe]) {
        return Ok(data);
    }
    let nfat = be_u32(data, 4)? as usize;
    for i in 0..nfat {
        let base = 8 + 20 * i;
        let cpu = be_u32(data, base)?;
        let offset = be_u32(data, base + 8)? as usize;
        let size = be_u32(data, base + 12)? as usize;
        if cpu == 0x0100_000c {
            let end = offset
                .checked_add(size)
                .ok_or_else(|| "fat slice range overflows".to_owned())?;
            return data
                .get(offset..end)
                .ok_or_else(|| "fat arm64 slice exceeds file bounds".to_owned());
        }
    }
    Err("universal file without an arm64 slice".to_owned())
}

/// Parse Mach-O 64-bit load commands from an in-memory image slice starting at `at`.
pub fn parse_commands(data: &[u8], at: usize) -> Result<Vec<(u32, Vec<u8>)>, String> {
    let count = le_u32(data, at + 16)? as usize;
    let mut offset = at + 32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let cmd = le_u32(data, offset)?;
        let length = le_u32(data, offset + 4)? as usize;
        if length < 8 {
            return Err(format!("load command {cmd:#x} has invalid size {length}"));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| "load command length overflows".to_owned())?;
        let slice = data
            .get(offset..end)
            .ok_or_else(|| format!("load command {cmd:#x} leaves header bounds"))?;
        out.push((cmd, slice.to_vec()));
        offset = end;
    }
    Ok(out)
}

fn load_command_flag(cmd: u32) -> Option<u32> {
    match cmd {
        LC_LOAD_DYLIB => Some(0),
        LC_LOAD_WEAK_DYLIB => Some(1),
        LC_REEXPORT_DYLIB => Some(2),
        LC_LOAD_UPWARD_DYLIB => Some(4),
        _ => None,
    }
}

/// Return `(install_name, dylib_use_command_flags)` for every dylib dependency load command.
pub fn dependencies(found: &[(u32, Vec<u8>)]) -> Result<Vec<(String, u32)>, String> {
    let mut out = Vec::new();
    for (cmd, data) in found {
        if let Some(default_flag) = load_command_flag(*cmd) {
            let name_off = le_u32(data, 8)? as usize;
            let marker = le_u32(data, 12)?;
            let is_use = marker == USE_COMMAND && name_off >= 28;
            let flags = if is_use { le_u32(data, 24)? } else { default_flag };
            let name = cstr_utf8(
                data.get(name_off..)
                    .ok_or_else(|| format!("dylib name offset {name_off:#x} out of bounds"))?,
            )?;
            out.push((name, flags));
        }
    }
    Ok(out)
}

/// Extract the library install path from one `LC_LAZY_LOAD_DYLIB_INFO` payload.
pub fn lazy_library(data: &[u8]) -> Result<String, String> {
    let header_size = le_u32(data, 0)? as usize;
    cstr_utf8(
        data.get(header_size..)
            .ok_or_else(|| format!("lazy load library offset {header_size:#x} out of bounds"))?,
    )
}

/// Merge overlapping or adjacent half-open ranges `[start, end)`.
pub fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut result: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = result.last_mut() {
            if start <= last.1 {
                if end > last.1 {
                    last.1 = end;
                }
                continue;
            }
        }
        result.push((start, end));
    }
    result
}

/// Subtract merged `kept` ranges from merged `ranges`.
pub fn subtract(ranges: &[(u64, u64)], kept: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut result = Vec::new();
    for &(mut start, end) in ranges {
        let idx = kept.partition_point(|&(s, _)| s <= start);
        let mut at = idx.saturating_sub(1);
        while at < kept.len() && kept[at].0 < end {
            let (low, high) = kept[at];
            if high > start {
                if low > start {
                    result.push((start, low));
                }
                if high > start {
                    start = high;
                }
            }
            at += 1;
        }
        if start < end {
            result.push((start, end));
        }
    }
    result
}

/// Restrict each half-open range to whole aligned blocks of `size` bytes inside it.
pub fn whole(ranges: &[(u64, u64)], size: u64) -> Vec<(u64, u64)> {
    let mut result = Vec::new();
    for &(start, end) in ranges {
        let low = start.div_ceil(size) * size;
        let high = (end / size) * size;
        if low < high {
            result.push((low, high));
        }
    }
    result
}

/// Punch sparse holes for whole pages so they release storage and read back as zero.
#[cfg(test)]
pub fn punch(path: &Path, ranges: &[(u64, u64)]) -> Result<(), String> {
    if ranges.is_empty() {
        return Ok(());
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("open {} for punch: {e}", path.display()))?;
    punch_file(&file, path, ranges)
}

#[cfg(target_os = "linux")]
fn punch_file(file: &File, path: &Path, ranges: &[(u64, u64)]) -> Result<(), String> {
    let fd = file.as_raw_fd();
    for &(start, end) in ranges {
        if end <= start {
            continue;
        }
        let rc = unsafe {
            fallocate(
                fd,
                FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE,
                start as i64,
                (end - start) as i64,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(format!("cannot punch a hole in {}: {err}", path.display()));
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn punch_file(file: &File, path: &Path, ranges: &[(u64, u64)]) -> Result<(), String> {
    let zeros = vec![0u8; 64 * 1024];
    for &(mut start, end) in ranges {
        while start < end {
            let n = ((end - start) as usize).min(zeros.len());
            write_all_at(file, start, &zeros[..n])
                .map_err(|e| format!("zero-fill {} at {start:#x}: {e}", path.display()))?;
            start += n as u64;
        }
    }
    Ok(())
}

fn link_data(found: &[(u32, Vec<u8>)], wanted: u32) -> Result<Vec<(u64, u64)>, String> {
    let mut out = Vec::new();
    for (cmd, data) in found {
        match *cmd {
            LC_FUNCTION_STARTS if wanted & WANT_FUNCTION_STARTS != 0 => {
                let off = u64::from(le_u32(data, 8)?);
                let size = u64::from(le_u32(data, 12)?);
                out.push((off, off + size));
            }
            LC_DATA_IN_CODE if wanted & WANT_DATA_IN_CODE != 0 => {
                let off = u64::from(le_u32(data, 8)?);
                let size = u64::from(le_u32(data, 12)?);
                out.push((off, off + size));
            }
            LC_DYLD_EXPORTS_TRIE if wanted & WANT_EXPORTS != 0 => {
                let off = u64::from(le_u32(data, 8)?);
                let size = u64::from(le_u32(data, 12)?);
                out.push((off, off + size));
            }
            LC_SYMTAB if wanted & WANT_SYMTAB != 0 => {
                let symoff = u64::from(le_u32(data, 8)?);
                let nsyms = u64::from(le_u32(data, 12)?);
                let stroff = u64::from(le_u32(data, 16)?);
                let strsize = u64::from(le_u32(data, 20)?);
                out.push((symoff, symoff + 16 * nsyms));
                out.push((stroff, stroff + strsize));
            }
            LC_DYSYMTAB if wanted & WANT_SYMTAB != 0 => {
                let off = u64::from(le_u32(data, 56)?);
                let count = u64::from(le_u32(data, 60)?);
                out.push((off, off + 4 * count));
            }
            _ => {}
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct Region {
    address: u64,
    size: u64,
    file_off: u64,
    name: String,
}

#[derive(Debug, Clone)]
struct SlideRegion {
    address: u64,
    _size: u64,
    name: String,
    slide_off: u64,
}

#[derive(Debug, Clone)]
struct Segment {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    _filesize: u64,
}

/// Split dyld shared cache reader/editor where `newer` (if provided) overlays `directory`.
struct TrimCache {
    main_name: String,
    file_order: Vec<String>,
    files: BTreeMap<String, File>,
    paths: BTreeMap<String, PathBuf>,
    regions: Vec<Region>,
    slides: Vec<SlideRegion>,
    image_order: Vec<String>,
    images: BTreeMap<String, u64>,
    alias: Option<BTreeMap<String, String>>,
}

impl TrimCache {
    fn open(cache_arg: &Path, newer: Option<&Path>, write: bool) -> Result<Self, String> {
        let (directory, main_name) = if cache_arg.is_file() {
            let parent = cache_arg
                .parent()
                .ok_or_else(|| format!("{} has no parent directory", cache_arg.display()))?
                .to_path_buf();
            let name = cache_arg
                .file_name()
                .ok_or_else(|| format!("{} has no file name", cache_arg.display()))?
                .to_string_lossy()
                .into_owned();
            (parent, name)
        } else {
            (cache_arg.to_path_buf(), MAIN_CACHE.to_owned())
        };

        let mut roots: Vec<PathBuf> = Vec::new();
        if let Some(n) = newer {
            roots.push(n.to_path_buf());
        }
        roots.push(directory);

        let mut cache = TrimCache {
            main_name: main_name.clone(),
            file_order: Vec::new(),
            files: BTreeMap::new(),
            paths: BTreeMap::new(),
            regions: Vec::new(),
            slides: Vec::new(),
            image_order: Vec::new(),
            images: BTreeMap::new(),
            alias: None,
        };

        cache.open_member(&roots, &main_name, write)?;
        let main_hdr = read_exact_at(&cache.files[&main_name], 0, 0x1d0)?;
        let sub_off = u64::from(le_u32(&main_hdr, 0x188)?);
        let sub_count = le_u32(&main_hdr, 0x18c)? as usize;
        if sub_count > 0 {
            let sub_raw = read_exact_at(&cache.files[&main_name], sub_off, 56 * sub_count)?;
            for i in 0..sub_count {
                let suffix = cstr_utf8(&sub_raw[56 * i + 24..56 * i + 56])?;
                let sub_name = format!("{main_name}{suffix}");
                cache.open_member(&roots, &sub_name, write)?;
            }
        }

        for name in &cache.file_order {
            let file = &cache.files[name];
            let hdr = read_exact_at(file, 0, 0x140)?;
            let map_off = u64::from(le_u32(&hdr, 0x138)?);
            let map_count = le_u32(&hdr, 0x13c)? as usize;
            if map_count > 0 {
                let raw = read_exact_at(file, map_off, 56 * map_count)?;
                for i in 0..map_count {
                    let base = 56 * i;
                    let address = le_u64(&raw, base)?;
                    let size = le_u64(&raw, base + 8)?;
                    let file_off = le_u64(&raw, base + 16)?;
                    let slide_off = le_u64(&raw, base + 24)?;
                    let slide_size = le_u64(&raw, base + 32)?;
                    cache.regions.push(Region {
                        address,
                        size,
                        file_off,
                        name: name.clone(),
                    });
                    if slide_size != 0 {
                        cache.slides.push(SlideRegion {
                            address,
                            _size: size,
                            name: name.clone(),
                            slide_off,
                        });
                    }
                }
            }
        }
        cache
            .regions
            .sort_by(|a, b| (a.address, a.size, a.file_off, &a.name).cmp(&(b.address, b.size, b.file_off, &b.name)));

        let img_off = u64::from(le_u32(&main_hdr, 0x1c0)?);
        let img_count = le_u32(&main_hdr, 0x1c4)? as usize;
        if img_count > 0 {
            let main_file = &cache.files[&main_name];
            let img_raw = read_exact_at(main_file, img_off, 32 * img_count)?;
            for i in 0..img_count {
                let base = 32 * i;
                let address = le_u64(&img_raw, base)?;
                let path_off = u64::from(le_u32(&img_raw, base + 24)?);
                let path = read_cstr_at(main_file, path_off)?;
                if !cache.images.contains_key(&path) {
                    cache.image_order.push(path.clone());
                    cache.images.insert(path, address);
                }
            }
        }
        Ok(cache)
    }

    fn open_member(&mut self, roots: &[PathBuf], name: &str, write: bool) -> Result<(), String> {
        let path = roots
            .iter()
            .map(|r| r.join(name))
            .find(|p| p.is_file())
            .ok_or_else(|| format!("cache member not found: {name}"))?;
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .open(&path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        self.file_order.push(name.to_owned());
        self.files.insert(name.to_owned(), file);
        self.paths.insert(name.to_owned(), path);
        Ok(())
    }

    fn locate_region(&self, address: u64) -> Result<&Region, String> {
        let idx = self.regions.partition_point(|r| r.address <= address);
        if idx == 0 {
            return Err(format!("{address:#x} is in no mapping of the cache"));
        }
        let region = &self.regions[idx - 1];
        if address < region.address || address - region.address >= region.size {
            return Err(format!("{address:#x} is in no mapping of the cache"));
        }
        Ok(region)
    }

    fn locate(&self, address: u64) -> Result<(String, u64), String> {
        let region = self.locate_region(address)?;
        Ok((region.name.clone(), address - region.address + region.file_off))
    }

    fn header_bytes(&self, image: &str) -> Result<u64, String> {
        let base = self.images[image];
        let (name, at) = self.locate(base)?;
        let hdr = read_exact_at(&self.files[&name], at, 32)?;
        let sizeofcmds = u64::from(le_u32(&hdr, 20)?);
        Ok(32 + sizeofcmds)
    }

    fn commands(&self, image: &str) -> Result<Vec<(u32, Vec<u8>)>, String> {
        let base = self.images[image];
        let (name, at) = self.locate(base)?;
        let file = &self.files[&name];
        let hdr = read_exact_at(file, at, 32)?;
        let sizeofcmds = le_u32(&hdr, 20)? as usize;
        let full = read_exact_at(file, at, 32 + sizeofcmds)?;
        parse_commands(&full, 0)
    }

    fn segments_from(found: &[(u32, Vec<u8>)]) -> Result<Vec<Segment>, String> {
        let mut out = Vec::new();
        for (cmd, data) in found {
            if *cmd == LC_SEGMENT_64 {
                let raw_name = data
                    .get(8..24)
                    .ok_or_else(|| "truncated LC_SEGMENT_64".to_owned())?;
                let trimmed = match raw_name.iter().rposition(|&b| b != 0) {
                    Some(end) => &raw_name[..=end],
                    None => &[],
                };
                let name = String::from_utf8(trimmed.to_vec())
                    .map_err(|_| "non-UTF-8 segment name".to_owned())?;
                out.push(Segment {
                    name,
                    vmaddr: le_u64(data, 24)?,
                    vmsize: le_u64(data, 32)?,
                    fileoff: le_u64(data, 40)?,
                    _filesize: le_u64(data, 48)?,
                });
            }
        }
        Ok(out)
    }

    fn segments(&self, image: &str) -> Result<Vec<Segment>, String> {
        let found = self.commands(image)?;
        Self::segments_from(&found)
    }

    fn linkedit_file(&self, found: &[(u32, Vec<u8>)]) -> Result<String, String> {
        let segs = Self::segments_from(found)?;
        let seg = segs
            .iter()
            .find(|s| s.name == "__LINKEDIT")
            .ok_or_else(|| "image has no __LINKEDIT segment".to_owned())?;
        Ok(self.locate(seg.vmaddr)?.0)
    }

    fn lazy_libraries(&self, found: &[(u32, Vec<u8>)]) -> Result<Vec<String>, String> {
        let mut entries = Vec::new();
        for (cmd, data) in found {
            if *cmd == LC_LAZY_LOAD_DYLIB_INFO {
                entries.push((u64::from(le_u32(data, 8)?), le_u32(data, 12)? as usize));
            }
        }
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let segs = Self::segments_from(found)?;
        let linkedit = segs
            .iter()
            .find(|s| s.name == "__LINKEDIT")
            .ok_or_else(|| "lazy-load image has no __LINKEDIT segment".to_owned())?;
        let mut out = Vec::with_capacity(entries.len());
        for (start, size) in entries {
            let va = linkedit
                .vmaddr
                .checked_add(start)
                .and_then(|v| v.checked_sub(linkedit.fileoff))
                .ok_or_else(|| "lazy-load __LINKEDIT address overflow".to_owned())?;
            let (file_name, at) = self.locate(va)?;
            let raw = read_exact_at(&self.files[&file_name], at, size)?;
            out.push(lazy_library(&raw)?);
        }
        Ok(out)
    }

    fn resolve(&mut self, name: &str) -> Result<Option<String>, String> {
        if self.images.contains_key(name) {
            return Ok(Some(name.to_owned()));
        }
        if self.alias.is_none() {
            let mut alias = BTreeMap::new();
            for image in &self.image_order {
                for (cmd, data) in self.commands(image)? {
                    if cmd == LC_ID_DYLIB {
                        let off = le_u32(&data, 8)? as usize;
                        let id = cstr_utf8(
                            data.get(off..)
                                .ok_or_else(|| "LC_ID_DYLIB name out of bounds".to_owned())?,
                        )?;
                        alias.insert(id, image.clone());
                    }
                }
                let parts: Vec<&str> = image.split('/').collect();
                if parts.len() > 3 && parts[parts.len() - 3] == "Versions" {
                    let mut short = parts[..parts.len() - 3].to_vec();
                    short.push(parts[parts.len() - 1]);
                    alias.entry(short.join("/")).or_insert_with(|| image.clone());
                }
            }
            self.alias = Some(alias);
        }
        Ok(self.alias.as_ref().unwrap().get(name).cloned())
    }

    fn closure(
        &mut self,
        names: &[String],
        delayed: bool,
        without: &BTreeSet<String>,
    ) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
        let mut seen = BTreeSet::new();
        let mut waiting: Vec<String> = names.to_vec();
        let mut missing = BTreeSet::new();
        while let Some(name) = waiting.pop() {
            match self.resolve(&name)? {
                None => {
                    missing.insert(name);
                }
                Some(image) => {
                    if seen.insert(image.clone()) {
                        let found = self.commands(&image)?;
                        for (lib, flags) in dependencies(&found)? {
                            if delayed || (flags & DELAYED_FLAG == 0) {
                                waiting.push(lib);
                            }
                        }
                        for lib in self.lazy_libraries(&found)? {
                            if !without.contains(&lib) {
                                waiting.push(lib);
                            }
                        }
                    }
                }
            }
        }
        Ok((seen, missing))
    }
}

struct CodeDirInfo {
    at: u64,
    hash_offset: u64,
    n_code_slots: u64,
    code_limit: u64,
}

fn directory_at(file: &File) -> Result<CodeDirInfo, String> {
    let hdr = read_exact_at(file, 0x28, 8)?;
    let offset = le_u64(&hdr, 0)?;
    let sb = read_exact_at(file, offset, 20)?;
    let magic = be_u32(&sb, 0)?;
    let count = be_u32(&sb, 8)?;
    let slot = be_u32(&sb, 12)?;
    let blob = be_u32(&sb, 16)?;
    if magic != 0xfade_0cc0 || count == 0 || slot != 0 {
        return Err("a cache file has no plain signature".to_owned());
    }
    let at = offset + u64::from(blob);
    let cd = read_exact_at(file, at, 40)?;
    let cd_magic = be_u32(&cd, 0)?;
    let hash_offset = u64::from(be_u32(&cd, 16)?);
    let n_code_slots = u64::from(be_u32(&cd, 28)?);
    let code_limit = u64::from(be_u32(&cd, 32)?);
    let hash_size = cd[36];
    let hash_type = cd[37];
    if cd_magic != 0xfade_0c02 || (hash_size, hash_type) != (32, 2) || code_limit != offset {
        return Err("a cache file has another CodeDirectory than expected".to_owned());
    }
    Ok(CodeDirInfo {
        at,
        hash_offset,
        n_code_slots,
        code_limit,
    })
}

fn hash_page_range(
    file: &File,
    limit: u64,
    first_page: u64,
    last_page: u64,
    zero_hash: &[u8; 32],
) -> Result<Vec<u8>, String> {
    const BATCH_PAGES: u64 = 64;
    let page_usize = PAGE as usize;
    let zero_page = [0u8; PAGE as usize];
    let total_pages = last_page.saturating_sub(first_page);
    let mut out = Vec::with_capacity((total_pages as usize) * 32);
    let mut buf = vec![0u8; (BATCH_PAGES as usize) * page_usize];
    let mut page = first_page;
    while page < last_page {
        let batch_pages = (last_page - page).min(BATCH_PAGES);
        let batch_off = page * PAGE;
        let batch_bytes = limit.saturating_sub(batch_off).min(batch_pages * PAGE) as usize;
        let n = read_at_upto(file, batch_off, &mut buf[..batch_bytes])?;
        if n != batch_bytes {
            return Err(format!(
                "short read hashing pages at {batch_off:#x}: got {n}, expected {batch_bytes}"
            ));
        }
        for k in 0..(batch_pages as usize) {
            let start = k * page_usize;
            let end = (start + page_usize).min(batch_bytes);
            let slice = &buf[start..end];
            if slice.len() == page_usize && slice == zero_page {
                out.extend_from_slice(zero_hash);
            } else {
                out.extend_from_slice(&sha256(slice));
            }
        }
        page += batch_pages;
    }
    Ok(out)
}

/// Build an ad-hoc 4 KiB-page SuperBlob + CodeDirectory (version 0x20400) over `file[0..limit]`.
/// Returns `(superblob_bytes, cdhash_hex_40)`.
#[allow(dead_code)]
pub fn signature(file: &File, limit: u64, identifier: &[u8]) -> Result<(Vec<u8>, String), String> {
    signature_threads(file, limit, identifier, 1)
}

/// Deterministic multi-threaded variant of `signature` using `std::thread::scope`.
/// Guarantees byte-for-byte identical output across any `threads >= 1`.
pub fn signature_threads(
    file: &File,
    limit: u64,
    identifier: &[u8],
    threads: usize,
) -> Result<(Vec<u8>, String), String> {
    let count = limit.div_ceil(PAGE);
    let count_u32 = u32::try_from(count).map_err(|_| "code slot count overflows u32".to_owned())?;
    let limit_u32 = u32::try_from(limit).map_err(|_| "codeLimit overflows u32".to_owned())?;
    let fixed: u32 = 88;
    let mut name = Vec::with_capacity(identifier.len() + 1);
    name.extend_from_slice(identifier);
    name.push(0);
    let table = fixed + u32::try_from(name.len()).map_err(|_| "identifier too long".to_owned())?;

    let zero_page = [0u8; PAGE as usize];
    let zero_hash = sha256(&zero_page);
    let threads = threads.max(1);
    let slots = if threads <= 1 || count <= 1 {
        hash_page_range(file, limit, 0, count, &zero_hash)?
    } else {
        let n_workers = (threads as u64).min(count) as usize;
        let chunk = count.div_ceil(n_workers as u64);
        let parts: Vec<Result<Vec<u8>, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let first = (w as u64) * chunk;
                let last = (first + chunk).min(count);
                if first >= last {
                    continue;
                }
                let zh = &zero_hash;
                handles.push(scope.spawn(move || hash_page_range(file, limit, first, last, zh)));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("cache-seal page hash worker panicked"))
                .collect()
        });
        let mut combined = Vec::with_capacity((count as usize) * 32);
        for part in parts {
            combined.extend_from_slice(&part?);
        }
        combined
    };

    let cd_len = table + u32::try_from(slots.len()).map_err(|_| "CodeDirectory overflows u32".to_owned())?;
    let mut directory = Vec::with_capacity(cd_len as usize);
    // >9I4BI
    for word in [
        0xfade_0c02u32,
        cd_len,
        0x0002_0400u32,
        2u32, // CS_ADHOC
        table,
        fixed,
        0u32,
        count_u32,
        limit_u32,
    ] {
        directory.extend_from_slice(&word.to_be_bytes());
    }
    directory.extend_from_slice(&[32u8, 2u8, 0u8, 12u8]);
    directory.extend_from_slice(&0u32.to_be_bytes());
    // >3IQ3Q
    for word in [0u32, 0u32, 0u32] {
        directory.extend_from_slice(&word.to_be_bytes());
    }
    for qword in [0u64, 0u64, limit, 0u64] {
        directory.extend_from_slice(&qword.to_be_bytes());
    }
    directory.extend_from_slice(&name);
    directory.extend_from_slice(&slots);
    debug_assert_eq!(directory.len(), cd_len as usize);

    let cdhash = sha256_hex(&directory)[..40].to_owned();
    let blob_len = 20u32 + cd_len;
    let mut blob = Vec::with_capacity(blob_len as usize);
    for word in [0xfade_0cc0u32, blob_len, 1u32, 0u32, 20u32] {
        blob.extend_from_slice(&word.to_be_bytes());
    }
    blob.extend_from_slice(&directory);
    Ok((blob, cdhash))
}

#[cfg(target_os = "linux")]
fn copy_sparse(original: &File, target: &File, limit: u64) -> Result<(), String> {
    let fd = original.as_raw_fd();
    let mut at = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    while at < limit {
        let data_at = unsafe { lseek(fd, at as i64, SEEK_DATA) };
        if data_at < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(6) {
                // ENXIO: no more data extents before EOF
                break;
            }
            // Fallback for filesystems that do not support SEEK_DATA
            return copy_sparse_scan(original, target, at, limit);
        }
        at = data_at as u64;
        if at >= limit {
            break;
        }
        let hole_at = unsafe { lseek(fd, at as i64, SEEK_HOLE) };
        let end = if hole_at < 0 {
            limit
        } else {
            (hole_at as u64).min(limit)
        };
        while at < end {
            let chunk_len = ((end - at) as usize).min(buf.len());
            let n = read_at_upto(original, at, &mut buf[..chunk_len])?;
            if n == 0 {
                break;
            }
            let mut off = 0usize;
            while off < n {
                let page_end = (off + PAGE as usize).min(n);
                let slice = &buf[off..page_end];
                if slice.iter().any(|&b| b != 0) {
                    write_all_at(target, at + off as u64, slice)?;
                }
                off = page_end;
            }
            at += n as u64;
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn copy_sparse(original: &File, target: &File, limit: u64) -> Result<(), String> {
    copy_sparse_scan(original, target, 0, limit)
}

fn copy_sparse_scan(original: &File, target: &File, mut at: u64, limit: u64) -> Result<(), String> {
    let mut buf = vec![0u8; 1 << 20];
    while at < limit {
        let chunk_len = ((limit - at) as usize).min(buf.len());
        let n = read_at_upto(original, at, &mut buf[..chunk_len])?;
        if n == 0 {
            break;
        }
        let mut off = 0usize;
        while off < n {
            let page_end = (off + PAGE as usize).min(n);
            let slice = &buf[off..page_end];
            if slice.iter().any(|&b| b != 0) {
                write_all_at(target, at + off as u64, slice)?;
            }
            off = page_end;
        }
        at += n as u64;
    }
    Ok(())
}

fn stored_bytes_of(path: &Path) -> Result<u64, String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        Ok(meta.blocks() * 512)
    }
    #[cfg(not(unix))]
    {
        Ok(meta.len())
    }
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub fn cmd_cache_cut(args: &[String]) -> Result<i32, String> {
    let mut cache_path: Option<PathBuf> = None;
    let mut programs: Vec<PathBuf> = Vec::new();
    let mut images: Vec<String> = Vec::new();
    let mut without_lazy: BTreeSet<String> = BTreeSet::new();
    let mut plan_path: Option<PathBuf> = None;
    let mut report_sizes = false;
    let mut report_sizes_json: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => cache_path = Some(PathBuf::from(next_arg(args, &mut i, "--cache")?)),
            "--program" => programs.push(PathBuf::from(next_arg(args, &mut i, "--program")?)),
            "--image" => images.push(next_arg(args, &mut i, "--image")?),
            "--without-lazy" => {
                without_lazy.insert(next_arg(args, &mut i, "--without-lazy")?);
            }
            "--plan" => plan_path = Some(PathBuf::from(next_arg(args, &mut i, "--plan")?)),
            "--report-sizes" => report_sizes = true,
            "--report-sizes-json" => {
                report_sizes_json = Some(PathBuf::from(next_arg(args, &mut i, "--report-sizes-json")?));
            }
            other => return Err(format!("unknown cache-cut argument: {other}")),
        }
        i += 1;
    }
    let cache_path = cache_path.ok_or("cache-cut requires --cache")?;
    let plan_path = plan_path.ok_or("cache-cut requires --plan")?;

    struct RootSpec {
        label: String,
        kind: &'static str,
        seeds: Vec<String>,
    }
    #[derive(Default)]
    struct ImageEdges {
        eager: Vec<String>,
        delayed: Vec<String>,
        lazy: Vec<(String, String)>, // (raw_lib_name, resolved_image)
    }

    let mut cache = TrimCache::open(&cache_path, None, true)?;
    let mut root_specs: Vec<RootSpec> = Vec::new();
    let mut wanted: Vec<String> = Vec::new();
    for img in &images {
        root_specs.push(RootSpec {
            label: format!("image:{img}"),
            kind: "image",
            seeds: vec![img.clone()],
        });
        wanted.push(img.clone());
    }
    for program in &programs {
        let raw = fs::read(program).map_err(|e| format!("{}: {e}", program.display()))?;
        let data = thin_arm64(&raw)?;
        let mut prog_seeds = Vec::new();
        if data.get(0..4) == Some(&[0xcf, 0xfa, 0xed, 0xfe]) {
            let cmds = parse_commands(data, 0)?;
            for (name, flags) in dependencies(&cmds)? {
                if flags & DELAYED_FLAG == 0 {
                    prog_seeds.push(name.clone());
                    wanted.push(name);
                }
            }
        }
        root_specs.push(RootSpec {
            label: format!("program:{}", program.display()),
            kind: "program",
            seeds: prog_seeds,
        });
    }
    let mut objc_seeds = Vec::new();
    for name in &cache.image_order {
        if name.starts_with("/usr/lib/objc/libobjcMsgSend") {
            objc_seeds.push(name.clone());
            wanted.push(name.clone());
        }
    }
    if !objc_seeds.is_empty() {
        root_specs.push(RootSpec {
            label: "builtin:objc-msgsend".to_owned(),
            kind: "builtin",
            seeds: objc_seeds,
        });
    }

    let (keep, missing) = cache.closure(&wanted, false, &without_lazy)?;
    let (known, _) = cache.closure(&wanted, true, &without_lazy)?;
    let delayed: BTreeSet<String> = known.difference(&keep).cloned().collect();

    let want_sizes = report_sizes || report_sizes_json.is_some();

    // Capture in-memory dependency graph and resolved root seeds BEFORE punching any pages,
    // so --report-sizes can compute exact per-root exclusive bytes, shortest retention chains,
    // and --without-lazy savings hints with zero impact on cache output or plan.json.
    let mut dep_graph: BTreeMap<String, ImageEdges> = BTreeMap::new();
    let mut resolved_roots: Vec<(String, &'static str, Vec<String>)> = Vec::new();
    let mut all_lazy_names: BTreeSet<String> = BTreeSet::new();
    if want_sizes {
        for spec in &root_specs {
            let mut rseeds = Vec::new();
            for seed in &spec.seeds {
                if let Some(resolved) = cache.resolve(seed)? {
                    rseeds.push(resolved);
                }
            }
            resolved_roots.push((spec.label.clone(), spec.kind, rseeds));
        }
        let known_list: Vec<String> = known.iter().cloned().collect();
        for img in &known_list {
            let found = cache.commands(img)?;
            let mut edges = ImageEdges::default();
            for (lib, flags) in dependencies(&found)? {
                if let Some(target) = cache.resolve(&lib)? {
                    if flags & DELAYED_FLAG == 0 {
                        edges.eager.push(target);
                    } else {
                        edges.delayed.push(target);
                    }
                }
            }
            for lib in cache.lazy_libraries(&found)? {
                if !without_lazy.contains(&lib) {
                    if let Some(target) = cache.resolve(&lib)? {
                        all_lazy_names.insert(lib.clone());
                        edges.lazy.push((lib, target));
                    }
                }
            }
            dep_graph.insert(img.clone(), edges);
        }
    }

    fn bfs_graph(
        seeds: &[String],
        graph: &BTreeMap<String, ImageEdges>,
        include_delayed: bool,
        skip_lazy: Option<&str>,
    ) -> (BTreeSet<String>, BTreeMap<String, Option<String>>) {
        let mut seen = BTreeSet::new();
        let mut parent: BTreeMap<String, Option<String>> = BTreeMap::new();
        let mut q = VecDeque::new();
        for s in seeds {
            if graph.contains_key(s) && seen.insert(s.clone()) {
                parent.insert(s.clone(), None);
                q.push_back(s.clone());
            }
        }
        while let Some(cur) = q.pop_front() {
            if let Some(edges) = graph.get(&cur) {
                for next in &edges.eager {
                    if graph.contains_key(next) && seen.insert(next.clone()) {
                        parent.insert(next.clone(), Some(cur.clone()));
                        q.push_back(next.clone());
                    }
                }
                if include_delayed {
                    for next in &edges.delayed {
                        if graph.contains_key(next) && seen.insert(next.clone()) {
                            parent.insert(next.clone(), Some(cur.clone()));
                            q.push_back(next.clone());
                        }
                    }
                }
                for (raw_lib, next) in &edges.lazy {
                    if skip_lazy == Some(raw_lib.as_str()) {
                        continue;
                    }
                    if graph.contains_key(next) && seen.insert(next.clone()) {
                        parent.insert(next.clone(), Some(cur.clone()));
                        q.push_back(next.clone());
                    }
                }
            }
        }
        (seen, parent)
    }

    fn build_chain(root_label: &str, target: &str, parent: &BTreeMap<String, Option<String>>) -> Vec<String> {
        let mut rev = vec![target.to_owned()];
        let mut cur = target;
        while let Some(Some(prev)) = parent.get(cur) {
            rev.push(prev.clone());
            cur = prev.as_str();
        }
        rev.push(root_label.to_owned());
        rev.reverse();
        rev
    }
    let mut drop_ranges: Vec<(u64, u64)> = Vec::new();
    let mut linkedit_kept: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    let mut linkedit_all: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    let mut image_size_rows: Vec<(String, &'static str, u64, u64, BTreeMap<String, u64>)> = Vec::new();
    // Per-kept-image byte savings when that image is demoted to delayed instead
    // of dropped: the __TEXT payload past the page-aligned image header, plus
    // the __LINKEDIT reduction (delayed keeps only function starts, data in
    // code and exports, dropping symtab + dysymtab ranges).
    let mut demote_savings: BTreeMap<String, u64> = BTreeMap::new();
    // Per-known-image byte savings when that image is dropped entirely instead
    // of kept/delayed, for the --without-lazy hints: the segment payload the
    // cut would newly punch plus the __LINKEDIT ranges that stop being
    // retained. Exact per-image deltas; file offsets are unique per image.
    let mut drop_savings: BTreeMap<String, u64> = BTreeMap::new();
    let mut segment_totals: BTreeMap<String, (u64, u64, usize)> = BTreeMap::new();

    for image in &cache.image_order {
        let found = cache.commands(image)?;
        let linkedit = cache.linkedit_file(&found)?;
        linkedit_all
            .entry(linkedit.clone())
            .or_default()
            .extend(link_data(&found, WANT_ALL_LINKEDIT)?);
        let is_kept = keep.contains(image);
        let is_delayed = delayed.contains(image);
        let few_mask = if is_kept {
            WANT_ALL_LINKEDIT
        } else if is_delayed {
            WANT_FUNCTION_STARTS | WANT_DATA_IN_CODE | WANT_EXPORTS
        } else {
            WANT_FUNCTION_STARTS | WANT_DATA_IN_CODE
        };
        let image_le = link_data(&found, few_mask)?;
        let image_le_bytes: u64 = merged(image_le.clone()).iter().map(|&(s, e)| e - s).sum();
        linkedit_kept
            .entry(linkedit)
            .or_default()
            .extend(image_le);

        let segs = TrimCache::segments_from(&found)?;
        if want_sizes && (is_kept || is_delayed) {
            let mut per_seg: BTreeMap<String, u64> = BTreeMap::new();
            let mut img_total = 0u64;
            for seg in &segs {
                if seg.vmsize == 0 || seg.name == "__LINKEDIT" {
                    continue;
                }
                if is_delayed && seg.name == "__TEXT" {
                    continue;
                }
                *per_seg.entry(seg.name.clone()).or_insert(0) += seg.vmsize;
                img_total += seg.vmsize;
            }
            for (seg_name, &bytes) in &per_seg {
                let entry = segment_totals.entry(seg_name.clone()).or_insert((0, 0, 0));
                if is_kept {
                    entry.0 += bytes;
                } else {
                    entry.1 += bytes;
                }
                entry.2 += 1;
            }
            let role = if is_kept { "kept" } else { "delayed" };
            image_size_rows.push((image.clone(), role, img_total, image_le_bytes, per_seg));
            if is_kept {
                let base = cache.images[image];
                let head = (base + cache.header_bytes(image)?).div_ceil(PAGE) * PAGE;
                let mut text_drop = 0u64;
                for seg in &segs {
                    if seg.name == "__TEXT" && seg.vmsize > head - base {
                        text_drop += (seg.vmaddr + seg.vmsize).saturating_sub(head);
                    }
                }
                let delayed_le =
                    link_data(&found, WANT_FUNCTION_STARTS | WANT_DATA_IN_CODE | WANT_EXPORTS)?;
                let delayed_le_bytes: u64 =
                    merged(delayed_le).iter().map(|&(s, e)| e - s).sum();
                let le_delta = image_le_bytes.saturating_sub(delayed_le_bytes);
                demote_savings.insert(image.clone(), text_drop + le_delta);
            }

            // Exact counterfactual drop savings: mirror the drop branch and
            // linkedit-hole math below. A delayed image already punches its
            // __TEXT payload past the aligned header, so only kept images add
            // it; dropped images retain only function starts and data in code.
            let base = cache.images[image];
            let head = (base + cache.header_bytes(image)?).div_ceil(PAGE) * PAGE;
            let mut payload_drop = 0u64;
            for seg in &segs {
                if seg.name == "__TEXT" {
                    if !is_delayed && seg.vmsize > head - base {
                        payload_drop += (seg.vmaddr + seg.vmsize).saturating_sub(head);
                    }
                } else if seg.name != "__LINKEDIT" && seg.name != "__OBJC_RO" && seg.vmsize > 0 {
                    payload_drop += seg.vmsize;
                }
            }
            let dropped_le = link_data(&found, WANT_FUNCTION_STARTS | WANT_DATA_IN_CODE)?;
            let dropped_le_bytes: u64 =
                merged(dropped_le).iter().map(|&(s, e)| e - s).sum();
            let le_delta = image_le_bytes.saturating_sub(dropped_le_bytes);
            drop_savings.insert(image.clone(), payload_drop + le_delta);
        }

        if is_kept {
            continue;
        }
        let base = cache.images[image];
        let head = (base + cache.header_bytes(image)?).div_ceil(PAGE) * PAGE;
        for seg in segs {
            if seg.name == "__TEXT" {
                if seg.vmsize > head - base {
                    drop_ranges.push((head, seg.vmaddr + seg.vmsize));
                }
            } else if seg.name != "__LINKEDIT"
                && seg.name != "__OBJC_RO"
                && !is_delayed
                && seg.vmsize > 0
            {
                drop_ranges.push((seg.vmaddr, seg.vmaddr + seg.vmsize));
            }
        }
    }

    let drop_ranges = merged(drop_ranges);
    let mut kept_ranges: Vec<(u64, u64)> = Vec::new();
    for image in keep.union(&delayed) {
        let is_delayed = delayed.contains(image);
        for seg in cache.segments(image)? {
            if seg.vmsize > 0 && seg.name != "__LINKEDIT" && !(is_delayed && seg.name == "__TEXT") {
                kept_ranges.push((seg.vmaddr, seg.vmaddr + seg.vmsize));
            }
        }
    }
    let kept_ranges = merged(kept_ranges);
    let drop_ranges = subtract(&drop_ranges, &kept_ranges);

    let mut holes: BTreeMap<String, Vec<(u64, u64)>> = cache
        .file_order
        .iter()
        .map(|name| (name.clone(), Vec::new()))
        .collect();
    let mut unaligned_drop_waste: BTreeMap<String, u64> = cache
        .file_order
        .iter()
        .map(|name| (name.clone(), 0u64))
        .collect();
    let data_regions: BTreeMap<(u64, String), u64> = cache
        .slides
        .iter()
        .map(|s| ((s.address, s.name.clone()), s.slide_off))
        .collect();

    for (mut start, end) in drop_ranges {
        while start < end {
            let region = cache.locate_region(start)?.clone();
            let stop = end.min(region.address + region.size);
            if stop <= start {
                break;
            }
            let at = start - region.address + region.file_off;
            let span_len = stop - start;
            let slide = data_regions.get(&(region.address, region.name.clone())).copied();
            let align = if slide.is_some() { SLIDE_PAGE } else { PAGE };
            let aligned = whole(&[(at, at + span_len)], align);
            let aligned_bytes: u64 = aligned.iter().map(|&(l, h)| h - l).sum();
            *unaligned_drop_waste.entry(region.name.clone()).or_insert(0) +=
                span_len.saturating_sub(aligned_bytes);
            for (low, high) in aligned {
                holes.entry(region.name.clone()).or_default().push((low, high));
                if let Some(slide_off) = slide {
                    let file = &cache.files[&region.name];
                    let shdr = read_exact_at(file, slide_off, 12)?;
                    let version = le_u32(&shdr, 0)?;
                    let page = u64::from(le_u32(&shdr, 4)?);
                    let count = u64::from(le_u32(&shdr, 8)?);
                    if version != 5 || page != SLIDE_PAGE {
                        return Err(format!("unexpected slide info: version={version}, page={page}"));
                    }
                    let first = (low - region.file_off) / SLIDE_PAGE;
                    let limit_idx = (first + (high - low) / SLIDE_PAGE).min(count);
                    if limit_idx > first {
                        let entries = (limit_idx - first) as usize;
                        let mut patch = Vec::with_capacity(entries * 2);
                        for _ in 0..entries {
                            patch.extend_from_slice(&NO_REBASE.to_le_bytes());
                        }
                        write_all_at(file, slide_off + 24 + 2 * first, &patch)?;
                    }
                }
            }
            start = stop;
        }
    }

    let mut total_kept_linkedit_bytes = 0u64;
    for (name, ranges) in linkedit_all {
        let kept_merged = merged(linkedit_kept.remove(&name).unwrap_or_default());
        total_kept_linkedit_bytes += kept_merged.iter().map(|&(s, e)| e - s).sum::<u64>();
        let sub = subtract(&merged(ranges), &kept_merged);
        let raw_sub: u64 = sub.iter().map(|&(s, e)| e - s).sum();
        let whole_sub = whole(&sub, PAGE);
        let whole_bytes: u64 = whole_sub.iter().map(|&(s, e)| e - s).sum();
        *unaligned_drop_waste.entry(name.clone()).or_insert(0) += raw_sub.saturating_sub(whole_bytes);
        holes.entry(name).or_default().extend(whole_sub);
    }

    for name in &cache.file_order {
        let file_holes = &holes[name];
        let file = &cache.files[name];
        let path = &cache.paths[name];
        punch_file(file, path, file_holes)?;

        let dir = directory_at(file)?;
        let table = dir.at + dir.hash_offset;
        let mut dirty: BTreeSet<u64> = BTreeSet::new();
        for &(low, high) in file_holes {
            for p in (low / SLIDE_PAGE)..high.div_ceil(SLIDE_PAGE) {
                dirty.insert(p);
            }
        }
        for s in &cache.slides {
            if &s.name == name {
                let count = u64::from(le_u32(&read_exact_at(file, s.slide_off + 8, 4)?, 0)?);
                let last = s.slide_off + 24 + 2 * count;
                for p in (s.slide_off / SLIDE_PAGE)..=(last / SLIDE_PAGE) {
                    dirty.insert(p);
                }
            }
        }
        let mut page_buf = vec![0u8; SLIDE_PAGE as usize];
        for page in dirty {
            if page < dir.n_code_slots {
                let off = page * SLIDE_PAGE;
                let want = (dir.code_limit.saturating_sub(off) as usize).min(SLIDE_PAGE as usize);
                let n = read_at_upto(file, off, &mut page_buf[..want])?;
                if n != want {
                    return Err(format!("short read re-hashing page {page} in {name}"));
                }
                let digest = sha256(&page_buf[..want]);
                write_all_at(file, table + 32 * page, &digest)?;
            }
        }
        file.sync_data().map_err(|e| format!("sync {}: {e}", path.display()))?;
    }

    let mut total_stored: u64 = 0;
    let mut total_logical: u64 = 0;
    let mut total_punched: u64 = 0;
    let mut total_unaligned_waste: u64 = 0;
    let mut file_rows: Vec<Json> = Vec::new();
    for name in &cache.file_order {
        let path = &cache.paths[name];
        let logical = fs::metadata(path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        let stored = stored_bytes_of(path)?;
        let punched: u64 = merged(holes[name].clone()).iter().map(|&(l, h)| h - l).sum();
        let waste = unaligned_drop_waste.get(name).copied().unwrap_or(0);
        total_logical += logical;
        total_stored += stored;
        total_punched += punched;
        total_unaligned_waste += waste;
        if want_sizes {
            file_rows.push(
                Json::object()
                    .with("file", name.as_str())
                    .with("logical_bytes", logical)
                    .with("stored_bytes", stored)
                    .with("punched_bytes", punched)
                    .with("unaligned_drop_waste_bytes", waste),
            );
        }
    }

    let size_report = if want_sizes {
        let kept_segment_bytes: u64 = kept_ranges.iter().map(|&(s, e)| e - s).sum();
        let padding_and_unmapped_bytes =
            total_stored.saturating_sub(kept_segment_bytes.saturating_add(total_kept_linkedit_bytes));

        image_size_rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut seg_vec: Vec<(String, u64, u64, usize)> = segment_totals
            .into_iter()
            .map(|(k, (kb, db, n))| (k, kb, db, n))
            .collect();
        seg_vec.sort_by(|a, b| (b.1 + b.2).cmp(&(a.1 + a.2)).then_with(|| a.0.cmp(&b.0)));

        let by_segment_json = Json::List(
            seg_vec
                .iter()
                .map(|(name, kept_b, delayed_b, img_count)| {
                    Json::object()
                        .with("segment", name.as_str())
                        .with("total_bytes", kept_b + delayed_b)
                        .with("kept_bytes", *kept_b)
                        .with("delayed_bytes", *delayed_b)
                        .with("image_count", *img_count)
                })
                .collect(),
        );

        let image_info: BTreeMap<&str, (&'static str, u64, u64)> = image_size_rows
            .iter()
            .map(|(path, role, total, le_bytes, _)| (path.as_str(), (*role, *total, *le_bytes)))
            .collect();

        // Compute per-root reachability, exclusive bytes, and shortest retention chains.
        let mut root_reach: Vec<(String, &'static str, BTreeSet<String>, BTreeSet<String>)> = Vec::new();
        let mut image_roots: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut shortest_chains: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut all_resolved_seeds: Vec<String> = Vec::new();

        for (label, kind, seeds) in &resolved_roots {
            all_resolved_seeds.extend(seeds.iter().cloned());
            let (r_keep, _) = bfs_graph(seeds, &dep_graph, false, None);
            let (r_known, parents) = bfs_graph(seeds, &dep_graph, true, None);
            let r_delayed: BTreeSet<String> = r_known.difference(&r_keep).cloned().collect();
            for img in &r_known {
                image_roots.entry(img.clone()).or_default().insert(label.clone());
                let chain = build_chain(label, img, &parents);
                let replace = match shortest_chains.get(img) {
                    None => true,
                    Some(prev) => chain.len() < prev.len() || (chain.len() == prev.len() && chain < *prev),
                };
                if replace {
                    shortest_chains.insert(img.clone(), chain);
                }
            }
            root_reach.push((label.clone(), *kind, r_keep, r_delayed));
        }

        struct RootSummary {
            label: String,
            kind: &'static str,
            kept_images: usize,
            delayed_images: usize,
            kept_bytes: u64,
            delayed_bytes: u64,
            exclusive_images: usize,
            exclusive_bytes: u64,
            top_exclusive: Vec<(String, &'static str, u64)>,
        }
        let mut root_summaries: Vec<RootSummary> = Vec::with_capacity(root_reach.len());
        for (label, kind, r_keep, r_delayed) in &root_reach {
            let kept_bytes: u64 = r_keep
                .iter()
                .filter_map(|p| image_info.get(p.as_str()).map(|v| v.1))
                .sum();
            let delayed_bytes: u64 = r_delayed
                .iter()
                .filter_map(|p| image_info.get(p.as_str()).map(|v| v.1))
                .sum();
            let mut excl: Vec<(String, &'static str, u64)> = r_keep
                .iter()
                .chain(r_delayed.iter())
                .filter(|p| image_roots.get(p.as_str()).is_some_and(|rs| rs.len() == 1))
                .filter_map(|p| {
                    image_info
                        .get(p.as_str())
                        .map(|&(role, bytes, _)| (p.clone(), role, bytes))
                })
                .collect();
            excl.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let exclusive_bytes: u64 = excl.iter().map(|v| v.2).sum();
            let exclusive_images = excl.len();
            excl.truncate(5);
            root_summaries.push(RootSummary {
                label: label.clone(),
                kind: *kind,
                kept_images: r_keep.len(),
                delayed_images: r_delayed.len(),
                kept_bytes,
                delayed_bytes,
                exclusive_images,
                exclusive_bytes,
                top_exclusive: excl,
            });
        }
        root_summaries.sort_by(|a, b| {
            b.exclusive_bytes
                .cmp(&a.exclusive_bytes)
                .then_with(|| (b.kept_bytes + b.delayed_bytes).cmp(&(a.kept_bytes + a.delayed_bytes)))
                .then_with(|| a.label.cmp(&b.label))
        });

        let by_root_json = Json::List(
            root_summaries
                .iter()
                .map(|r| {
                    Json::object()
                        .with("root", r.label.as_str())
                        .with("kind", r.kind)
                        .with("kept_image_count", r.kept_images)
                        .with("delayed_image_count", r.delayed_images)
                        .with("kept_bytes", r.kept_bytes)
                        .with("delayed_bytes", r.delayed_bytes)
                        .with("total_reachable_bytes", r.kept_bytes + r.delayed_bytes)
                        .with("exclusive_image_count", r.exclusive_images)
                        .with("exclusive_bytes", r.exclusive_bytes)
                        .with(
                            "top_exclusive_images",
                            Json::List(
                                r.top_exclusive
                                    .iter()
                                    .map(|(p, role, bytes)| {
                                        Json::object()
                                            .with("path", p.as_str())
                                            .with("role", *role)
                                            .with("total_bytes", *bytes)
                                    })
                                    .collect(),
                            ),
                        )
                })
                .collect(),
        );

        // Kept vs delayed role breakdown.
        let mut kept_seg_sum = 0u64;
        let mut kept_le_sum = 0u64;
        let mut delayed_seg_sum = 0u64;
        let mut delayed_le_sum = 0u64;
        for (_, role, total, le_bytes, _) in &image_size_rows {
            if *role == "kept" {
                kept_seg_sum += *total;
                kept_le_sum += *le_bytes;
            } else {
                delayed_seg_sum += *total;
                delayed_le_sum += *le_bytes;
            }
        }
        let role_breakdown_json = Json::object()
            .with(
                "kept",
                Json::object()
                    .with("image_count", keep.len())
                    .with("segment_bytes", kept_seg_sum)
                    .with("linkedit_kept_bytes", kept_le_sum)
                    .with("total_bytes", kept_seg_sum + kept_le_sum),
            )
            .with(
                "delayed",
                Json::object()
                    .with("image_count", delayed.len())
                    .with("segment_bytes", delayed_seg_sum)
                    .with("linkedit_kept_bytes", delayed_le_sum)
                    .with("total_bytes", delayed_seg_sum + delayed_le_sum),
            );

        // Compute --without-lazy savings candidates (exact counterfactual BFS per lazy library).
        struct LazyHint {
            library: String,
            reclaimable_images: usize,
            reclaimable_bytes: u64,
            demoted_to_delayed_images: usize,
            dropped_paths: Vec<String>,
        }
        let mut lazy_hints: Vec<LazyHint> = Vec::new();
        for lazy_lib in &all_lazy_names {
            let (new_keep, _) = bfs_graph(&all_resolved_seeds, &dep_graph, false, Some(lazy_lib.as_str()));
            let (new_known, _) = bfs_graph(&all_resolved_seeds, &dep_graph, true, Some(lazy_lib.as_str()));
            let mut dropped: Vec<(String, u64)> = known
                .difference(&new_known)
                .map(|p| (p.clone(), drop_savings.get(p.as_str()).copied().unwrap_or(0)))
                .collect();
            dropped.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            // Demoted images stay in the cache but lose their __TEXT payload and
            // symtab/dysymtab linkedit data; count those savings alongside drops.
            let demoted: Vec<String> = keep
                .difference(&new_keep)
                .filter(|p| new_known.contains(*p))
                .cloned()
                .collect();
            let demoted_bytes: u64 = demoted
                .iter()
                .filter_map(|p| demote_savings.get(p.as_str()).copied())
                .sum();
            let reclaimable_bytes: u64 = dropped
                .iter()
                .map(|v| v.1)
                .sum::<u64>()
                .saturating_add(demoted_bytes);
            let demoted_count = demoted.len();
            if !dropped.is_empty() || demoted_count > 0 {
                lazy_hints.push(LazyHint {
                    library: lazy_lib.clone(),
                    reclaimable_images: dropped.len(),
                    reclaimable_bytes,
                    demoted_to_delayed_images: demoted_count,
                    dropped_paths: dropped.into_iter().take(5).map(|v| v.0).collect(),
                });
            }
        }
        lazy_hints.sort_by(|a, b| {
            b.reclaimable_bytes
                .cmp(&a.reclaimable_bytes)
                .then_with(|| b.reclaimable_images.cmp(&a.reclaimable_images))
                .then_with(|| a.library.cmp(&b.library))
        });

        let top_exclusive_roots_json = Json::List(
            root_summaries
                .iter()
                .filter(|r| r.exclusive_bytes > 0)
                .take(10)
                .map(|r| {
                    Json::object()
                        .with("root", r.label.as_str())
                        .with("kind", r.kind)
                        .with("exclusive_image_count", r.exclusive_images)
                        .with("exclusive_bytes", r.exclusive_bytes)
                })
                .collect(),
        );
        let without_lazy_json = Json::List(
            lazy_hints
                .iter()
                .map(|h| {
                    Json::object()
                        .with("library", h.library.as_str())
                        .with("reclaimable_images", h.reclaimable_images)
                        .with("reclaimable_bytes", h.reclaimable_bytes)
                        .with("demoted_to_delayed_images", h.demoted_to_delayed_images)
                        .with(
                            "dropped_paths",
                            Json::List(h.dropped_paths.iter().cloned().map(Json::from).collect()),
                        )
                })
                .collect(),
        );
        let largest_delayed_json = Json::List(
            image_size_rows
                .iter()
                .filter(|(_, role, _, _, _)| *role == "delayed")
                .take(10)
                .map(|(path, _, total, le_bytes, _)| {
                    let roots_list = image_roots
                        .get(path)
                        .map(|s| s.iter().cloned().map(Json::from).collect())
                        .unwrap_or_default();
                    Json::object()
                        .with("path", path.as_str())
                        .with("total_bytes", *total)
                        .with("linkedit_kept_bytes", *le_bytes)
                        .with("retained_by_roots", Json::List(roots_list))
                })
                .collect(),
        );
        let optimization_hints_json = Json::object()
            .with("top_exclusive_roots", top_exclusive_roots_json)
            .with("without_lazy_candidates", without_lazy_json)
            .with("largest_delayed_images", largest_delayed_json);

        let image_json_rows: Vec<Json> = image_size_rows
            .iter()
            .map(|(path, role, total, le_bytes, segs)| {
                let seg_obj = Json::Object(
                    segs.iter()
                        .map(|(sn, &sz)| (sn.clone(), Json::from(sz)))
                        .collect(),
                );
                let roots_vec: Vec<Json> = image_roots
                    .get(path)
                    .map(|s| s.iter().cloned().map(Json::from).collect())
                    .unwrap_or_default();
                let roots_count = roots_vec.len();
                let chain_vec: Vec<Json> = shortest_chains
                    .get(path)
                    .map(|c| c.iter().cloned().map(Json::from).collect())
                    .unwrap_or_default();
                Json::object()
                    .with("path", path.as_str())
                    .with("role", *role)
                    .with("total_bytes", *total)
                    .with("linkedit_kept_bytes", *le_bytes)
                    .with("segments", seg_obj)
                    .with("retained_by_roots", Json::List(roots_vec))
                    .with("retained_by_count", roots_count)
                    .with("shortest_chain", Json::List(chain_vec))
            })
            .collect();
        let largest_json = Json::List(image_json_rows.iter().take(25).cloned().collect());

        let full_report = Json::object()
            .with("schema", "sosetta-cache-cut-sizes-v1")
            .with("total_logical_bytes", total_logical)
            .with("total_stored_bytes", total_stored)
            .with("total_punched_bytes", total_punched)
            .with("kept_segment_bytes", kept_segment_bytes)
            .with("kept_linkedit_bytes", total_kept_linkedit_bytes)
            .with("unaligned_drop_waste_bytes", total_unaligned_waste)
            .with("padding_and_unmapped_bytes", padding_and_unmapped_bytes)
            .with("kept_image_count", keep.len())
            .with("delayed_image_count", delayed.len())
            .with("role_breakdown", role_breakdown_json)
            .with("by_segment", by_segment_json)
            .with("by_root", by_root_json)
            .with("optimization_hints", optimization_hints_json)
            .with("largest_images", largest_json)
            .with("images", Json::List(image_json_rows))
            .with("files", Json::List(file_rows));

        if let Some(ref json_path) = report_sizes_json {
            fs::write(json_path, full_report.pretty() + "\n")
                .map_err(|e| format!("write {}: {e}", json_path.display()))?;
        }

        if report_sizes {
            eprintln!("=== sosetta cache-cut size breakdown ===");
            eprintln!(
                "logical={total_logical} stored={total_stored} punched={total_punched} \
                 kept_segments={kept_segment_bytes} kept_linkedit={total_kept_linkedit_bytes} \
                 unaligned_waste={total_unaligned_waste} padding_and_unmapped={padding_and_unmapped_bytes}"
            );
            eprintln!("--- kept vs delayed ---");
            eprintln!(
                "  kept   : {:>5} images  segments={:>12} B  linkedit={:>10} B",
                keep.len(),
                kept_seg_sum,
                kept_le_sum
            );
            eprintln!(
                "  delayed: {:>5} images  segments={:>12} B  linkedit={:>10} B",
                delayed.len(),
                delayed_seg_sum,
                delayed_le_sum
            );
            eprintln!("--- by segment ---");
            for (name, kept_b, delayed_b, img_count) in &seg_vec {
                eprintln!(
                    "  {:<16} {:>12} B (kept={} delayed={} images={})",
                    name,
                    kept_b + delayed_b,
                    kept_b,
                    delayed_b,
                    img_count
                );
            }
            eprintln!("--- root retention attribution (top 15) ---");
            for r in root_summaries.iter().take(15) {
                let top_hint = r
                    .top_exclusive
                    .first()
                    .map(|(p, _, b)| format!(" top_excl={p} ({b} B)"))
                    .unwrap_or_default();
                eprintln!(
                    "  excl={:>12} B ({:>3} imgs)  reach={:>12} B (kept={} delayed={})  {}{}",
                    r.exclusive_bytes,
                    r.exclusive_images,
                    r.kept_bytes + r.delayed_bytes,
                    r.kept_images,
                    r.delayed_images,
                    r.label,
                    top_hint
                );
            }
            if !lazy_hints.is_empty() {
                eprintln!("--- optimization hints (--without-lazy candidates) ---");
                for h in lazy_hints.iter().take(10) {
                    eprintln!(
                        "  reclaim={:>12} B ({:>3} dropped, {:>3} demoted)  --without-lazy {}",
                        h.reclaimable_bytes,
                        h.reclaimable_images,
                        h.demoted_to_delayed_images,
                        h.library
                    );
                }
            }
            eprintln!("--- largest images (top 20) ---");
            for (path, role, total, le_bytes, _) in image_size_rows.iter().take(20) {
                let nroots = image_roots.get(path).map(|s| s.len()).unwrap_or(0);
                eprintln!("  {:>12} B  [le={:>9} B]  ({:<7} roots={:>2})  {}", total, le_bytes, role, nroots, path);
            }
        }
        Some(full_report)
    } else {
        None
    };

    let plan = Json::object()
        .with("schema", "route-a-trimmed-dyld-cache-plan-v1")
        .with(
            "programs",
            Json::List(programs.iter().map(|p| Json::from(p.to_string_lossy().into_owned())).collect()),
        )
        .with("images", Json::List(keep.iter().cloned().map(Json::from).collect()))
        .with("delayed_images", Json::List(delayed.iter().cloned().map(Json::from).collect()))
        .with("not_in_cache", Json::List(missing.iter().cloned().map(Json::from).collect()))
        .with("cache_images", cache.images.len())
        .with("stored_bytes", total_stored);
    fs::write(&plan_path, plan.pretty() + "\n")
        .map_err(|e| format!("write {}: {e}", plan_path.display()))?;

    let mut summary = Json::object()
        .with("schema", "route-a-trimmed-dyld-cache-plan-v1")
        .with("programs", programs.len())
        .with("images", keep.len())
        .with("delayed_images", delayed.len())
        .with("not_in_cache", Json::List(missing.iter().cloned().map(Json::from).collect()))
        .with("cache_images", cache.images.len())
        .with("stored_bytes", total_stored);
    if let Some(sr) = size_report {
        summary.set("size_report", sr);
    }
    println!("{}", summary.pretty());
    Ok(0)
}

fn json_string_list(obj: &Json, key: &str) -> Result<Vec<String>, String> {
    match obj.get(key) {
        Some(Json::List(items)) => items
            .iter()
            .map(|v| match v {
                Json::Str(s) => Ok(s.clone()),
                _ => Err(format!("plan field {key:?} must contain strings")),
            })
            .collect(),
        _ => Err(format!("plan missing string list {key:?}")),
    }
}

pub fn cmd_cache_seal(args: &[String]) -> Result<i32, String> {
    let mut cache_path: Option<PathBuf> = None;
    let mut translated_path: Option<PathBuf> = None;
    let mut plan_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut threads: usize = 1;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => cache_path = Some(PathBuf::from(next_arg(args, &mut i, "--cache")?)),
            "--translated" => translated_path = Some(PathBuf::from(next_arg(args, &mut i, "--translated")?)),
            "--plan" => plan_path = Some(PathBuf::from(next_arg(args, &mut i, "--plan")?)),
            "--output" => output_path = Some(PathBuf::from(next_arg(args, &mut i, "--output")?)),
            "--report" => report_path = Some(PathBuf::from(next_arg(args, &mut i, "--report")?)),
            "--threads" => {
                let raw = next_arg(args, &mut i, "--threads")?;
                threads = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid --threads value (must be >= 1): {raw}"))?;
            }
            other => return Err(format!("unknown cache-seal argument: {other}")),
        }
        i += 1;
    }
    let cache_path = cache_path.ok_or("cache-seal requires --cache")?;
    let plan_path = plan_path.ok_or("cache-seal requires --plan")?;
    let output_path = output_path.ok_or("cache-seal requires --output")?;
    let report_path = report_path.ok_or("cache-seal requires --report")?;

    let plan_text = fs::read_to_string(&plan_path)
        .map_err(|e| format!("read {}: {e}", plan_path.display()))?;
    let plan = Json::parse(&plan_text).map_err(|e| format!("parse {}: {e}", plan_path.display()))?;
    let plan_images = json_string_list(&plan, "images")?;
    let plan_delayed = json_string_list(&plan, "delayed_images")?;

    let cache = TrimCache::open(&cache_path, translated_path.as_deref(), false)?;
    let present: BTreeSet<String> = plan_images
        .iter()
        .chain(plan_delayed.iter())
        .cloned()
        .collect();

    let mut exports: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    let mut all_link: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    let mut drop_ranges: Vec<(u64, u64)> = Vec::new();

    for image in &cache.image_order {
        let base = cache.images[image];
        let found = cache.commands(image)?;
        let linkedit = cache.linkedit_file(&found)?;
        all_link
            .entry(linkedit.clone())
            .or_default()
            .extend(link_data(&found, WANT_ALL_LINKEDIT)?);
        if present.contains(image) {
            exports
                .entry(linkedit)
                .or_default()
                .extend(link_data(&found, WANT_EXPORTS)?);
        } else {
            drop_ranges.push((base, base + cache.header_bytes(image)?));
        }
    }

    let mut kept_ranges: Vec<(u64, u64)> = Vec::new();
    for image in &present {
        if cache.images.contains_key(image) {
            for seg in cache.segments(image)? {
                if seg.vmsize > 0 && seg.name != "__LINKEDIT" {
                    kept_ranges.push((seg.vmaddr, seg.vmaddr + seg.vmsize));
                }
            }
        }
    }
    let kept_ranges = merged(kept_ranges);

    let mut clear: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for (name, ranges) in all_link {
        let exp = exports.remove(&name).unwrap_or_default();
        clear.insert(name, subtract(&merged(ranges), &merged(exp)));
    }
    for (start, end) in subtract(&merged(drop_ranges), &kept_ranges) {
        let (name, at) = cache.locate(start)?;
        clear.entry(name).or_default().push((at, at + (end - start)));
    }

    // The patch table serves only a file on disk that replaces an image of the cache.
    let patch_hdr = read_exact_at(&cache.files[&cache.main_name], 0x98, 16)?;
    let patch_addr = le_u64(&patch_hdr, 0)?;
    let patch_size = le_u64(&patch_hdr, 8)?;
    if patch_size > 0 {
        let (name, at) = cache.locate(patch_addr)?;
        clear.entry(name).or_default().push((at, at + patch_size));
    }

    let mut dir_builder = fs::DirBuilder::new();
    #[cfg(unix)]
    dir_builder.mode(0o700);
    dir_builder
        .create(&output_path)
        .map_err(|e| format!("create {}: {e}", output_path.display()))?;

    let mut report_files: Vec<Json> = Vec::new();
    let mut total_stored: u64 = 0;

    for name in &cache.file_order {
        let source = &cache.files[name];
        let limit = le_u64(&read_exact_at(source, 0x28, 8)?, 0)?;
        let target_path = output_path.join(name);
        let target = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&target_path)
            .map_err(|e| format!("create {}: {e}", target_path.display()))?;
        target
            .set_len(limit)
            .map_err(|e| format!("truncate {}: {e}", target_path.display()))?;
        copy_sparse(source, &target, limit)?;

        let clear_merged = merged(clear.remove(name).unwrap_or_default());
        for &(start, end) in &clear_merged {
            let low = (start.div_ceil(PAGE) * PAGE).min(end);
            let high = ((end / PAGE) * PAGE).max(start);
            if low >= high {
                let zeros = vec![0u8; (end - start) as usize];
                write_all_at(&target, start, &zeros)?;
            } else {
                if low > start {
                    let zeros = vec![0u8; (low - start) as usize];
                    write_all_at(&target, start, &zeros)?;
                }
                if end > high {
                    let zeros = vec![0u8; (end - high) as usize];
                    write_all_at(&target, high, &zeros)?;
                }
            }
        }
        punch_file(&target, &target_path, &whole(&clear_merged, PAGE))?;

        let raw_sig_size = 20u64 + 88u64 + (name.len() as u64) + 32u64 + 32u64 * limit.div_ceil(PAGE);
        let sig_size = raw_sig_size.div_ceil(SLIDE_PAGE) * SLIDE_PAGE;
        write_all_at(&target, 0x30, &sig_size.to_le_bytes())?;

        let ident = format!("org.route-a.{name}");
        let (blob, cdhash) = signature_threads(&target, limit, ident.as_bytes(), threads)?;
        if (blob.len() as u64) > sig_size {
            return Err(format!("signature blob ({}) exceeds reserved size ({sig_size})", blob.len()));
        }
        write_all_at(&target, limit, &blob)?;
        let pad_len = (sig_size as usize) - blob.len();
        if pad_len > 0 {
            let pad = vec![0u8; pad_len];
            write_all_at(&target, limit + blob.len() as u64, &pad)?;
        }
        target.sync_data().map_err(|e| format!("sync {}: {e}", target_path.display()))?;

        let stored = stored_bytes_of(&target_path)?;
        total_stored += stored;
        let is_translated = translated_path
            .as_ref()
            .is_some_and(|tr| cache.paths[name].parent() == Some(tr.as_path()));
        report_files.push(
            Json::object()
                .with("file", name.as_str())
                .with("bytes", limit + sig_size)
                .with("stored_bytes", stored)
                .with("cdhash", cdhash)
                .with("translated", is_translated),
        );
    }

    let file_count = report_files.len();
    let value = Json::object()
        .with("schema", "route-a-trimmed-dyld-cache-v1")
        .with("apple_files", true)
        .with("private", true)
        .with("complete", false)
        .with("images", Json::List(plan_images.into_iter().map(Json::from).collect()))
        .with("delayed_images", Json::List(plan_delayed.into_iter().map(Json::from).collect()))
        .with("files", Json::List(report_files))
        .with("stored_bytes", total_stored);
    fs::write(&report_path, value.pretty() + "\n")
        .map_err(|e| format!("write {}: {e}", report_path.display()))?;

    let summary = Json::object()
        .with("files", file_count)
        .with("stored_bytes", total_stored);
    println!("{}", summary.compact());
    Ok(0)
}

/// Scan raw `__TEXT` bytes for `/System/...` or `/usr/lib/...` printable ASCII path strings.
pub fn scan_text_paths(bytes: &[u8]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/'
            && (bytes[i..].starts_with(b"/System/") || bytes[i..].starts_with(b"/usr/lib/"))
        {
            let start = i;
            i += 1;
            while i < bytes.len() && (0x20..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            if let Ok(s) = std::str::from_utf8(&bytes[start..i]) {
                found.insert(s.to_owned());
            }
        } else {
            i += 1;
        }
    }
    found
}

pub fn cmd_cache_soft_links(args: &[String]) -> Result<i32, String> {
    let mut cache_path: Option<PathBuf> = None;
    let mut plan_path: Option<PathBuf> = None;
    let mut programs: Vec<PathBuf> = Vec::new();
    let mut images: Vec<String> = Vec::new();
    let mut without_lazy: BTreeSet<String> = BTreeSet::new();
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => cache_path = Some(PathBuf::from(next_arg(args, &mut i, "--cache")?)),
            "--plan" => plan_path = Some(PathBuf::from(next_arg(args, &mut i, "--plan")?)),
            "--program" => programs.push(PathBuf::from(next_arg(args, &mut i, "--program")?)),
            "--image" => images.push(next_arg(args, &mut i, "--image")?),
            "--without-lazy" => {
                without_lazy.insert(next_arg(args, &mut i, "--without-lazy")?);
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown cache-soft-links argument: {other}")),
        }
        i += 1;
    }
    let cache_path = cache_path.ok_or("cache-soft-links requires --cache")?;
    let plan_path = plan_path.ok_or("cache-soft-links requires --plan")?;

    let plan_text = fs::read_to_string(&plan_path)
        .map_err(|e| format!("read {}: {e}", plan_path.display()))?;
    let plan = Json::parse(&plan_text).map_err(|e| format!("parse {}: {e}", plan_path.display()))?;
    let keep: BTreeSet<String> = json_string_list(&plan, "images")?.into_iter().collect();

    let mut cache = TrimCache::open(&cache_path, None, false)?;
    let mut roots = images;
    for program in &programs {
        let raw = fs::read(program).map_err(|e| format!("{}: {e}", program.display()))?;
        let data = thin_arm64(&raw)?;
        if data.get(0..4) == Some(&[0xcf, 0xfa, 0xed, 0xfe]) {
            let cmds = parse_commands(data, 0)?;
            for (name, flags) in dependencies(&cmds)? {
                if flags & DELAYED_FLAG == 0 {
                    roots.push(name);
                }
            }
        }
    }
    let (run, _) = if roots.is_empty() {
        (keep.clone(), BTreeSet::new())
    } else {
        cache.closure(&roots, false, &without_lazy)?
    };

    let mut who: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let inspected: Vec<String> = run.intersection(&keep).cloned().collect();
    for image in &inspected {
        let mut refs = BTreeSet::new();
        for seg in cache.segments(image)? {
            if seg.name == "__TEXT" && seg.vmsize > 0 {
                let (file_name, at) = cache.locate(seg.vmaddr)?;
                let raw = read_exact_at(&cache.files[&file_name], at, seg.vmsize as usize)?;
                for candidate in scan_text_paths(&raw) {
                    if let Some(resolved) = cache.resolve(&candidate)? {
                        if !keep.contains(&resolved) {
                            refs.insert(resolved);
                        }
                    }
                }
            }
        }
        let base = image.rsplit('/').next().unwrap_or(image).to_owned();
        for r in refs {
            who.entry(r).or_default().push(base.clone());
        }
    }

    let mut entries: Vec<(String, Vec<String>)> = who.into_iter().collect();
    entries.sort_by(|a, b| {
        let ba = a.0.rsplit('/').next().unwrap_or(&a.0);
        let bb = b.0.rsplit('/').next().unwrap_or(&b.0);
        (ba, &a.0).cmp(&(bb, &b.0))
    });

    if json_out {
        let mut rows = Vec::new();
        for (target, referrers) in entries {
            let (closure, _) = cache.closure(std::slice::from_ref(&target), false, &without_lazy)?;
            let added: Vec<String> = closure.difference(&keep).cloned().collect();
            let mut added_bytes = 0u64;
            for img in &added {
                for seg in cache.segments(img)? {
                    if seg.name != "__LINKEDIT" {
                        added_bytes += seg.vmsize;
                    }
                }
            }
            rows.push(
                Json::object()
                    .with("image", target)
                    .with("added_images", added.len())
                    .with("added_mib", added_bytes >> 20)
                    .with("referrers", Json::List(referrers.into_iter().map(Json::from).collect())),
            );
        }
        let out = Json::object()
            .with("programs", programs.len())
            .with("images", run.len())
            .with("candidates", Json::List(rows));
        println!("{}", out.pretty());
    } else {
        println!("{} programs {} images", programs.len(), run.len());
        for (target, referrers) in entries {
            let (closure, _) = cache.closure(std::slice::from_ref(&target), false, &without_lazy)?;
            let added: Vec<String> = closure.difference(&keep).cloned().collect();
            let mut added_bytes = 0u64;
            for img in &added {
                for seg in cache.segments(img)? {
                    if seg.name != "__LINKEDIT" {
                        added_bytes += seg.vmsize;
                    }
                }
            }
            let base = target.rsplit('/').next().unwrap_or(&target);
            let sample: Vec<&str> = referrers.iter().take(5).map(String::as_str).collect();
            println!("{base} {} {} MB <- {}", added.len(), added_bytes >> 20, sample.join(" "));
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sosetta-{prefix}-{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn range_that_kept_image_touches_stays() {
        let dropped = merged(vec![(0x5000, 0x9000), (0, 0x3000), (0x3000, 0x4000)]);
        assert_eq!(dropped, vec![(0, 0x4000), (0x5000, 0x9000)]);
        let kept = vec![(0x1000, 0x1800), (0x3800, 0x5400), (0x8fff, 0xa000)];
        let left = subtract(&dropped, &kept);
        assert_eq!(left, vec![(0, 0x1000), (0x1800, 0x3800), (0x5400, 0x8fff)]);
        assert_eq!(whole(&left, 0x1000), vec![(0, 0x1000), (0x2000, 0x3000), (0x6000, 0x8000)]);
    }

    #[test]
    fn signature_covers_every_page_and_holes() {
        let dir = temp_dir("sig");
        let path = dir.join("blob");
        let mut data = vec![b'a'; 0x1000];
        data.extend_from_slice(&vec![0u8; 0x2000]);
        data.extend_from_slice(&vec![b'b'; 0x234]);
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        let f = File::open(&path).unwrap();
        let (blob, cdhash) = signature(&f, data.len() as u64, b"org.route-a.test").unwrap();
        let size = be_u32(&blob, 4).unwrap() as usize;
        let count = be_u32(&blob, 8).unwrap();
        let slot = be_u32(&blob, 12).unwrap();
        let at = be_u32(&blob, 16).unwrap() as usize;
        let directory = &blob[at..];
        assert_eq!((size, count, slot), (blob.len(), 1, 0));
        assert_eq!(cdhash, sha256_hex(directory)[..40]);
        let table = be_u32(directory, 16).unwrap() as usize;
        let mut expected_pages = Vec::new();
        for chunk in data.chunks(0x1000) {
            expected_pages.extend_from_slice(&sha256(chunk));
        }
        assert_eq!(&directory[table..], expected_pages.as_slice());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lazy_load_command_extracts_library_path() {
        let mut data = Vec::new();
        for w in [0x20u32, 0, 0, 1, 0x18, 0x40, 0, 0] {
            data.extend_from_slice(&w.to_le_bytes());
        }
        data.extend_from_slice(b"/usr/lib/libz.1.dylib\0_inflate\0\0\0");
        assert_eq!(lazy_library(&data).unwrap(), "/usr/lib/libz.1.dylib");
    }

    #[test]
    fn punched_pages_read_as_zeros() {
        let dir = temp_dir("punch");
        let path = dir.join("file");
        fs::write(&path, vec![b'x'; 0x4000]).unwrap();
        punch(&path, &[(0x1000, 0x3000)]).unwrap();
        let mut expected = vec![b'x'; 0x1000];
        expected.extend_from_slice(&vec![0u8; 0x2000]);
        expected.extend_from_slice(&vec![b'x'; 0x1000]);
        assert_eq!(fs::read(&path).unwrap(), expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_text_paths_finds_system_and_usr_lib() {
        let raw = b"\0/System/Library/Frameworks/CoreAudio.framework/CoreAudio\0junk\0/usr/lib/libz.1.dylib\0";
        let paths = scan_text_paths(raw);
        assert!(paths.contains("/System/Library/Frameworks/CoreAudio.framework/CoreAudio"));
        assert!(paths.contains("/usr/lib/libz.1.dylib"));
        assert_eq!(paths.len(), 2);
    }
}
