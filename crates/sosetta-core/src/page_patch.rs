// SPDX-License-Identifier: BSD-2-Clause-Patent
//! `#![no_std]`, zero-allocation authenticated binary page-patch format and
//! page-in verifier bound to an original Mach-O CDHash, slice offset, target
//! CPU ID, and translator ABI revision.
//!
//! All slice accesses avoid panicking index expressions so the compiled
//! `#![no_std]` object stays free of `core::slice::index::slice_index_fail`
//! and `core::fmt` symbols in the Mach-O EL1 runtime archive.
//!
//! Layout (little-endian):
//! - Header (`HEADER_LEN = 100` bytes):
//!   - `0..4`: magic `b"SOSP"`
//!   - `4..8`: format version (`FORMAT_VERSION = 1`)
//!   - `8..12`: `page_size` (power of two, >= 4096)
//!   - `12..20`: `code_limit` (u64)
//!   - `20..24`: `target_cpu_id` (u32)
//!   - `24..28`: `translator_abi_rev` (u32)
//!   - `28..48`: `original_cdhash` (`[u8; 20]`)
//!   - `48..56`: `slice_offset` (u64)
//!   - `56..60`: `edit_count` (u32)
//!   - `60..68`: `reserved` (must be 0)
//!   - `68..100`: `hmac_sha256` (`[u8; 32]`) over bytes `0..68` concatenated
//!     with the encoded entry bytes `100..100 + edit_count * 16`
//! - Entries (`ENTRY_LEN = 16` bytes each, strictly sorted by `(page_index, offset)`):
//!   - `0..4`: `page_index` (u32)
//!   - `4..8`: `offset` (u32, 4-byte aligned, `< page_size`)
//!   - `8..12`: `original_word` (u32)
//!   - `12..16`: `new_word` (u32)

use crate::sha256::Sha256;

pub const MAGIC: [u8; 4] = *b"SOSP";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_LEN: usize = 100;
pub const SIGNED_HEADER_LEN: usize = 68;
pub const ENTRY_LEN: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagePatchHeader {
    pub version: u32,
    pub page_size: u32,
    pub code_limit: u64,
    pub target_cpu_id: u32,
    pub translator_abi_rev: u32,
    pub original_cdhash: [u8; 20],
    pub slice_offset: u64,
    pub edit_count: u32,
    pub tag: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagePatchEntry {
    pub page_index: u32,
    pub offset: u32,
    pub original_word: u32,
    pub new_word: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagePatchError {
    Truncated,
    LengthMismatch,
    BadMagic,
    UnsupportedVersion,
    NonZeroReserved,
    InvalidPageSize,
    InvalidKey,
    AuthenticationFailed,
    CdHashMismatch,
    TargetCpuMismatch,
    AbiRevMismatch,
    SliceOffsetMismatch,
    UnalignedOffset,
    OffsetOutOfRange,
    EditOutsideCodeLimit,
    UnsortedOrDuplicateEntry,
    PageBufferSizeMismatch,
    StaleOriginalWord,
    BufferTooSmall,
}

fn read_u32(buf: &[u8], at: usize) -> Result<u32, PagePatchError> {
    let end = at.checked_add(4).ok_or(PagePatchError::Truncated)?;
    let s = buf.get(at..end).ok_or(PagePatchError::Truncated)?;
    match s {
        [a, b, c, d] => Ok(u32::from_le_bytes([*a, *b, *c, *d])),
        _ => Err(PagePatchError::Truncated),
    }
}

fn read_u64(buf: &[u8], at: usize) -> Result<u64, PagePatchError> {
    let end = at.checked_add(8).ok_or(PagePatchError::Truncated)?;
    let s = buf.get(at..end).ok_or(PagePatchError::Truncated)?;
    match s {
        [a, b, c, d, e, f, g, h] => Ok(u64::from_le_bytes([*a, *b, *c, *d, *e, *f, *g, *h])),
        _ => Err(PagePatchError::Truncated),
    }
}

fn write_bytes(dst: &mut [u8], at: usize, src: &[u8]) -> Result<(), PagePatchError> {
    let end = at.checked_add(src.len()).ok_or(PagePatchError::BufferTooSmall)?;
    let target = dst.get_mut(at..end).ok_or(PagePatchError::BufferTooSmall)?;
    for (d, s) in target.iter_mut().zip(src.iter()) {
        *d = *s;
    }
    Ok(())
}

fn copy_exact<const N: usize>(src: &[u8], at: usize) -> Result<[u8; N], PagePatchError> {
    let end = at.checked_add(N).ok_or(PagePatchError::Truncated)?;
    let s = src.get(at..end).ok_or(PagePatchError::Truncated)?;
    let mut out = [0u8; N];
    for (d, b) in out.iter_mut().zip(s.iter()) {
        *d = *b;
    }
    Ok(out)
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn compute_tag(key: &[u8], header_prefix: &[u8], entries_bytes: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let mut h = Sha256::new();
        h.update(key);
        let d = h.finalize();
        for (dst, src) in key_block.iter_mut().zip(d.iter()) {
            *dst = *src;
        }
    } else {
        for (dst, src) in key_block.iter_mut().zip(key.iter()) {
            *dst = *src;
        }
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for ((ip, op), &kb) in ipad.iter_mut().zip(opad.iter_mut()).zip(key_block.iter()) {
        *ip ^= kb;
        *op ^= kb;
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(header_prefix);
    inner.update(entries_bytes);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    outer.finalize()
}

/// Parse the header without checking the MAC (internal helper).
pub fn parse_header(buf: &[u8]) -> Result<PagePatchHeader, PagePatchError> {
    if buf.len() < HEADER_LEN {
        return Err(PagePatchError::Truncated);
    }
    if copy_exact::<4>(buf, 0)? != MAGIC {
        return Err(PagePatchError::BadMagic);
    }
    let version = read_u32(buf, 4)?;
    if version != FORMAT_VERSION {
        return Err(PagePatchError::UnsupportedVersion);
    }
    let page_size = read_u32(buf, 8)?;
    if page_size < 4096 || !page_size.is_power_of_two() {
        return Err(PagePatchError::InvalidPageSize);
    }
    let code_limit = read_u64(buf, 12)?;
    let target_cpu_id = read_u32(buf, 20)?;
    let translator_abi_rev = read_u32(buf, 24)?;
    let original_cdhash = copy_exact::<20>(buf, 28)?;
    let slice_offset = read_u64(buf, 48)?;
    let edit_count = read_u32(buf, 56)?;
    let reserved = read_u64(buf, 60)?;
    if reserved != 0 {
        return Err(PagePatchError::NonZeroReserved);
    }
    let tag = copy_exact::<32>(buf, 68)?;

    let entries_len = (edit_count as usize)
        .checked_mul(ENTRY_LEN)
        .ok_or(PagePatchError::LengthMismatch)?;
    let expected_len = HEADER_LEN
        .checked_add(entries_len)
        .ok_or(PagePatchError::LengthMismatch)?;
    if buf.len() != expected_len {
        return Err(PagePatchError::LengthMismatch);
    }

    Ok(PagePatchHeader {
        version,
        page_size,
        code_limit,
        target_cpu_id,
        translator_abi_rev,
        original_cdhash,
        slice_offset,
        edit_count,
        tag,
    })
}

/// Authenticate and validate an entire serialized page-patch bundle against the
/// expected original CDHash, target CPU ID, translator ABI revision, and slice
/// offset.
pub fn verify_bundle(
    buf: &[u8],
    key: &[u8],
    expected_cdhash: &[u8; 20],
    expected_target_cpu: u32,
    expected_abi_rev: u32,
    expected_slice_offset: u64,
) -> Result<PagePatchHeader, PagePatchError> {
    if key.is_empty() {
        return Err(PagePatchError::InvalidKey);
    }
    let header = parse_header(buf)?;
    let header_prefix = buf.get(..SIGNED_HEADER_LEN).ok_or(PagePatchError::Truncated)?;
    let entries_bytes = buf.get(HEADER_LEN..).ok_or(PagePatchError::Truncated)?;
    let expected_tag = compute_tag(key, header_prefix, entries_bytes);
    if !ct_eq_32(&header.tag, &expected_tag) {
        return Err(PagePatchError::AuthenticationFailed);
    }
    if &header.original_cdhash != expected_cdhash {
        return Err(PagePatchError::CdHashMismatch);
    }
    if header.target_cpu_id != expected_target_cpu {
        return Err(PagePatchError::TargetCpuMismatch);
    }
    if header.translator_abi_rev != expected_abi_rev {
        return Err(PagePatchError::AbiRevMismatch);
    }
    if header.slice_offset != expected_slice_offset {
        return Err(PagePatchError::SliceOffsetMismatch);
    }

    let page_size_u64 = u64::from(header.page_size);
    let mut prev: Option<(u32, u32)> = None;
    let mut i = 0usize;
    while i < header.edit_count as usize {
        let base = HEADER_LEN
            .checked_add(i.checked_mul(ENTRY_LEN).ok_or(PagePatchError::LengthMismatch)?)
            .ok_or(PagePatchError::LengthMismatch)?;
        let page_index = read_u32(buf, base)?;
        let offset = read_u32(buf, base.checked_add(4).ok_or(PagePatchError::LengthMismatch)?)?;
        if offset % 4 != 0 {
            return Err(PagePatchError::UnalignedOffset);
        }
        if offset >= header.page_size {
            return Err(PagePatchError::OffsetOutOfRange);
        }
        let fileoff = u64::from(page_index)
            .checked_mul(page_size_u64)
            .and_then(|v| v.checked_add(u64::from(offset)))
            .ok_or(PagePatchError::EditOutsideCodeLimit)?;
        if fileoff.checked_add(4).map_or(true, |end| end > header.code_limit) {
            return Err(PagePatchError::EditOutsideCodeLimit);
        }
        let coord = (page_index, offset);
        if let Some(p) = prev {
            if coord <= p {
                return Err(PagePatchError::UnsortedOrDuplicateEntry);
            }
        }
        prev = Some(coord);
        i += 1;
    }

    Ok(header)
}

/// An authenticated, immutable view. The borrow ties reuse to the exact bytes
/// checked at admission. Consumers must discard it when the binding or key changes.
pub struct VerifiedBundle<'a> {
    header: PagePatchHeader,
    entries: &'a [u8],
}

impl<'a> VerifiedBundle<'a> {
    pub fn verify(
        buf: &'a [u8],
        key: &[u8],
        expected_cdhash: &[u8; 20],
        expected_target_cpu: u32,
        expected_abi_rev: u32,
        expected_slice_offset: u64,
    ) -> Result<Self, PagePatchError> {
        let header = verify_bundle(
            buf, key, expected_cdhash, expected_target_cpu, expected_abi_rev, expected_slice_offset,
        )?;
        let entries = buf.get(HEADER_LEN..).ok_or(PagePatchError::Truncated)?;
        Ok(Self { header, entries })
    }

    pub fn header(&self) -> PagePatchHeader {
        self.header
    }

    /// Check a validated slice's signed bytes before publishing or reusing a cache entry.
    pub fn check_original(&self, code: &[u8], page_size: u32) -> Result<(), PagePatchError> {
        self.check_original_in(code, page_size, 0..code.len())
    }

    /// Also constrain every edit to a caller-supplied slice-relative byte range.
    /// A page provider can exclude headers and incomplete pages without rounding
    /// the authenticated code limit or shortening the validated source.
    pub fn check_original_in(
        &self,
        code: &[u8],
        page_size: u32,
        allowed: core::ops::Range<usize>,
    ) -> Result<(), PagePatchError> {
        if page_size != self.header.page_size {
            return Err(PagePatchError::InvalidPageSize);
        }
        if code.len() as u64 != self.header.code_limit {
            return Err(PagePatchError::LengthMismatch);
        }
        for entry in self.entries.chunks_exact(ENTRY_LEN) {
            // verify_bundle bounded each word by code_limit, which fits usize here.
            let at = read_u32(entry, 0)? as usize * page_size as usize + read_u32(entry, 4)? as usize;
            if at < allowed.start || at + 4 > allowed.end {
                return Err(PagePatchError::EditOutsideCodeLimit);
            }
            if read_u32(code, at)? != read_u32(entry, 8)? {
                return Err(PagePatchError::StaleOriginalWord);
            }
        }
        Ok(())
    }

    /// Select a page in the sorted edit list. Check every original word before
    /// writing any of them, including when a late word is stale.
    pub fn apply_page(&self, page_index: u32, page: &mut [u8]) -> Result<usize, PagePatchError> {
        if page.len() != self.header.page_size as usize {
            return Err(PagePatchError::PageBufferSizeMismatch);
        }
        if u64::from(page_index) * u64::from(self.header.page_size) >= self.header.code_limit {
            return Err(PagePatchError::EditOutsideCodeLimit);
        }

        let mut first = 0;
        let mut end = self.entries.len() / ENTRY_LEN;
        while first < end {
            let mid = first + (end - first) / 2;
            if read_u32(self.entries, mid * ENTRY_LEN)? < page_index {
                first = mid + 1;
            } else {
                end = mid;
            }
        }
        let tail = self.entries.get(first * ENTRY_LEN..).ok_or(PagePatchError::Truncated)?;
        let mut count = 0;
        for entry in tail.chunks_exact(ENTRY_LEN) {
            if read_u32(entry, 0)? != page_index {
                break;
            }
            if read_u32(page, read_u32(entry, 4)? as usize)? != read_u32(entry, 8)? {
                return Err(PagePatchError::StaleOriginalWord);
            }
            count += 1;
        }
        for entry in tail.chunks_exact(ENTRY_LEN).take(count) {
            let offset = read_u32(entry, 4)? as usize;
            write_bytes(page, offset, &read_u32(entry, 12)?.to_le_bytes())?;
        }
        Ok(count)
    }
}

/// Authenticate and apply one validated original page. Rust callers holding
/// immutable bundle storage can verify once and reuse `VerifiedBundle` across pages.
pub fn apply_page(
    buf: &[u8],
    key: &[u8],
    expected_cdhash: &[u8; 20],
    expected_target_cpu: u32,
    expected_abi_rev: u32,
    expected_slice_offset: u64,
    page_index: u32,
    page_buf: &mut [u8],
) -> Result<usize, PagePatchError> {
    VerifiedBundle::verify(
        buf,
        key,
        expected_cdhash,
        expected_target_cpu,
        expected_abi_rev,
        expected_slice_offset,
    )?.apply_page(page_index, page_buf)
}

/// Serialize and HMAC-authenticate a slice of sorted `PagePatchEntry` records
/// into caller-provided `out` (`#![no_std]`, zero heap allocation).
pub fn encode_bundle(
    header: &PagePatchHeader,
    entries: &[PagePatchEntry],
    key: &[u8],
    out: &mut [u8],
) -> Result<usize, PagePatchError> {
    if key.is_empty() {
        return Err(PagePatchError::InvalidKey);
    }
    if header.page_size < 4096 || !header.page_size.is_power_of_two() {
        return Err(PagePatchError::InvalidPageSize);
    }
    let total = HEADER_LEN
        .checked_add(
            entries
                .len()
                .checked_mul(ENTRY_LEN)
                .ok_or(PagePatchError::LengthMismatch)?,
        )
        .ok_or(PagePatchError::LengthMismatch)?;
    if out.len() < total {
        return Err(PagePatchError::BufferTooSmall);
    }

    write_bytes(out, 0, &MAGIC)?;
    write_bytes(out, 4, &FORMAT_VERSION.to_le_bytes())?;
    write_bytes(out, 8, &header.page_size.to_le_bytes())?;
    write_bytes(out, 12, &header.code_limit.to_le_bytes())?;
    write_bytes(out, 20, &header.target_cpu_id.to_le_bytes())?;
    write_bytes(out, 24, &header.translator_abi_rev.to_le_bytes())?;
    write_bytes(out, 28, &header.original_cdhash)?;
    write_bytes(out, 48, &header.slice_offset.to_le_bytes())?;
    write_bytes(out, 56, &(entries.len() as u32).to_le_bytes())?;
    write_bytes(out, 60, &0u64.to_le_bytes())?;

    for (i, e) in entries.iter().enumerate() {
        let base = HEADER_LEN
            .checked_add(i.checked_mul(ENTRY_LEN).ok_or(PagePatchError::LengthMismatch)?)
            .ok_or(PagePatchError::LengthMismatch)?;
        write_bytes(out, base, &e.page_index.to_le_bytes())?;
        write_bytes(out, base + 4, &e.offset.to_le_bytes())?;
        write_bytes(out, base + 8, &e.original_word.to_le_bytes())?;
        write_bytes(out, base + 12, &e.new_word.to_le_bytes())?;
    }

    let header_prefix = out.get(..SIGNED_HEADER_LEN).ok_or(PagePatchError::BufferTooSmall)?;
    let entries_bytes = out.get(HEADER_LEN..total).ok_or(PagePatchError::BufferTooSmall)?;
    let tag = compute_tag(key, header_prefix, entries_bytes);
    write_bytes(out, 68, &tag)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header() -> PagePatchHeader {
        PagePatchHeader {
            version: FORMAT_VERSION,
            page_size: 4096,
            code_limit: 8192,
            target_cpu_id: 0x0100_000c,
            translator_abi_rev: 1,
            original_cdhash: [0xabu8; 20],
            slice_offset: 0x4000,
            edit_count: 0,
            tag: [0u8; 32],
        }
    }

    #[test]
    fn round_trip_verify_and_apply_page() {
        let key = b"kernel-sosetta-hmac-key";
        let hdr = sample_header();
        let entries = [
            PagePatchEntry {
                page_index: 0,
                offset: 0x10,
                original_word: 0xd503_201f,
                new_word: 0xaa1e_03fd,
            },
            PagePatchEntry {
                page_index: 1,
                offset: 0x20,
                original_word: 0xdac1_0000,
                new_word: 0xd503_201f,
            },
        ];
        let mut buf = [0u8; HEADER_LEN + 2 * ENTRY_LEN];
        let len = encode_bundle(&hdr, &entries, key, &mut buf).unwrap();
        assert_eq!(len, buf.len());

        let parsed = verify_bundle(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000).unwrap();
        assert_eq!(parsed.edit_count, 2);

        let mut page1 = [0u8; 4096];
        page1[0x20..0x24].copy_from_slice(&0xdac1_0000u32.to_le_bytes());
        let n = apply_page(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000, 1, &mut page1).unwrap();
        assert_eq!(n, 1);
        assert_eq!(&page1[0x20..0x24], &0xd503_201fu32.to_le_bytes());
    }

    #[test]
    fn prepared_bundle_reuses_pages_and_rejects_a_late_mismatch_atomically() {
        let mut header = sample_header();
        header.code_limit = 3 * 4096 + 8;
        let entries = [
            PagePatchEntry { page_index: 0, offset: 0, original_word: 0, new_word: 1 },
            PagePatchEntry { page_index: 2, offset: 16, original_word: 0, new_word: 2 },
            PagePatchEntry { page_index: 2, offset: 4092, original_word: 0, new_word: 3 },
            PagePatchEntry { page_index: 3, offset: 4, original_word: 0, new_word: 4 },
        ];
        let mut bytes = [0; HEADER_LEN + 4 * ENTRY_LEN];
        encode_bundle(&header, &entries, b"test", &mut bytes).unwrap();
        let prepared = VerifiedBundle::verify(
            &bytes, b"test", &header.original_cdhash, header.target_cpu_id, 1, header.slice_offset,
        ).unwrap();
        let mut code = [0; 3 * 4096 + 8];
        assert_eq!(prepared.check_original(&code, 4096), Ok(()));
        assert_eq!(prepared.check_original_in(&code, 4096, 0..3 * 4096),
                   Err(PagePatchError::EditOutsideCodeLimit));
        assert_eq!(prepared.check_original_in(&code, 4096, 4..code.len()),
                   Err(PagePatchError::EditOutsideCodeLimit));
        assert_eq!(prepared.check_original(&code, 16384), Err(PagePatchError::InvalidPageSize));
        assert_eq!(prepared.check_original(&code[..4096], 4096), Err(PagePatchError::LengthMismatch));
        code[3 * 4096 - 1] = 1;
        assert_eq!(prepared.check_original(&code, 4096), Err(PagePatchError::StaleOriginalWord));
        let original = code;
        assert_eq!(prepared.apply_page(2, &mut code[8192..12288]), Err(PagePatchError::StaleOriginalWord));
        assert_eq!(code, original);

        for index in [3, 1, 0, 2, 2] {
            let mut page = [0; 4096];
            let expected = entries.iter().filter(|e| e.page_index == index);
            assert_eq!(prepared.apply_page(index, &mut page), Ok(expected.clone().count()));
            for edit in expected {
                assert_eq!(read_u32(&page, edit.offset as usize), Ok(edit.new_word));
            }
        }
        assert_eq!(prepared.apply_page(4, &mut [0; 4096]), Err(PagePatchError::EditOutsideCodeLimit));
    }

    #[test]
    fn rejects_tampering_wrong_bindings_and_stale_word() {
        let key = b"kernel-sosetta-hmac-key";
        let hdr = sample_header();
        let entries = [PagePatchEntry {
            page_index: 0,
            offset: 0x10,
            original_word: 0xdac1_0000,
            new_word: 0xd503_201f,
        }];
        let mut buf = [0u8; HEADER_LEN + ENTRY_LEN];
        encode_bundle(&hdr, &entries, key, &mut buf).unwrap();

        let mut tampered = buf;
        tampered[HEADER_LEN + 12] ^= 0x01;
        assert_eq!(
            verify_bundle(&tampered, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000),
            Err(PagePatchError::AuthenticationFailed)
        );
        assert_eq!(
            verify_bundle(&buf, b"wrong-key", &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000),
            Err(PagePatchError::AuthenticationFailed)
        );
        assert_eq!(
            verify_bundle(&buf, key, &[0xcd; 20], hdr.target_cpu_id, 1, 0x4000),
            Err(PagePatchError::CdHashMismatch)
        );
        assert_eq!(
            verify_bundle(&buf, key, &hdr.original_cdhash, 99, 1, 0x4000),
            Err(PagePatchError::TargetCpuMismatch)
        );
        assert_eq!(
            verify_bundle(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 2, 0x4000),
            Err(PagePatchError::AbiRevMismatch)
        );
        assert_eq!(
            verify_bundle(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0),
            Err(PagePatchError::SliceOffsetMismatch)
        );
        let mut page0 = [0u8; 4096];
        page0[0x10..0x14].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(
            apply_page(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000, 0, &mut page0),
            Err(PagePatchError::StaleOriginalWord)
        );
    }

    #[test]
    fn rejects_unsorted_and_out_of_bounds_entries() {
        let key = b"k";
        let hdr = sample_header();
        let dup = [
            PagePatchEntry { page_index: 0, offset: 0x10, original_word: 0, new_word: 1 },
            PagePatchEntry { page_index: 0, offset: 0x10, original_word: 0, new_word: 2 },
        ];
        let mut buf = [0u8; HEADER_LEN + 2 * ENTRY_LEN];
        encode_bundle(&hdr, &dup, key, &mut buf).unwrap();
        assert_eq!(
            verify_bundle(&buf, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000),
            Err(PagePatchError::UnsortedOrDuplicateEntry)
        );

        let oob = [PagePatchEntry { page_index: 2, offset: 0, original_word: 0, new_word: 1 }];
        let mut buf2 = [0u8; HEADER_LEN + ENTRY_LEN];
        encode_bundle(&hdr, &oob, key, &mut buf2).unwrap();
        assert_eq!(
            verify_bundle(&buf2, key, &hdr.original_cdhash, hdr.target_cpu_id, 1, 0x4000),
            Err(PagePatchError::EditOutsideCodeLimit)
        );
    }
}
