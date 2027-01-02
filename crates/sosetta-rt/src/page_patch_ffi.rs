// SPDX-License-Identifier: BSD-2-Clause-Patent
//! `#![no_std]`, zero-allocation, panic-free C ABI wrapper around
//! `sosetta_core::page_patch` for XNU EL1 and freestanding C consumers.
//!
//! Status codes match `scripts/route_a_page_patch/sosetta_page_patch.h` in
//! `cyjin-yl/UniXNU-tb371fc`.

use core::slice;
use sosetta_core::page_patch::{self, PagePatchError, PagePatchHeader, HEADER_LEN};

pub const SOSETTA_PP_OK: i32 = 0;
pub const SOSETTA_PP_DISABLED: i32 = 1;
pub const SOSETTA_PP_ERR_BAD_MAGIC: i32 = -1;
pub const SOSETTA_PP_ERR_BAD_VERSION: i32 = -2;
pub const SOSETTA_PP_ERR_BAD_PAGE_SIZE: i32 = -3;
pub const SOSETTA_PP_ERR_RESERVED_NONZERO: i32 = -4;
pub const SOSETTA_PP_ERR_TRUNCATED: i32 = -5;
pub const SOSETTA_PP_ERR_CDHASH_MISMATCH: i32 = -6;
pub const SOSETTA_PP_ERR_SLICE_MISMATCH: i32 = -7;
pub const SOSETTA_PP_ERR_HMAC_INVALID: i32 = -8;
pub const SOSETTA_PP_ERR_BAD_ENTRY: i32 = -9;
pub const SOSETTA_PP_ERR_ORIG_WORD_MISMATCH: i32 = -10;

/// Packed 100-byte little-endian SOSP v1 header matching
/// `struct sosetta_page_patch_header` byte-for-byte.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SosettaPagePatchHeaderC {
    pub magic: [u8; 4],
    pub version: u32,
    pub page_size: u32,
    pub code_limit: u64,
    pub target_cpu_id: u32,
    pub translator_abi_rev: u32,
    pub original_cdhash: [u8; 20],
    pub slice_offset: u64,
    pub edit_count: u32,
    pub reserved: u64,
    pub hmac_sha256: [u8; 32],
}

fn map_error(err: PagePatchError) -> i32 {
    match err {
        PagePatchError::BadMagic => SOSETTA_PP_ERR_BAD_MAGIC,
        PagePatchError::UnsupportedVersion => SOSETTA_PP_ERR_BAD_VERSION,
        PagePatchError::InvalidPageSize | PagePatchError::PageBufferSizeMismatch => {
            SOSETTA_PP_ERR_BAD_PAGE_SIZE
        }
        PagePatchError::NonZeroReserved => SOSETTA_PP_ERR_RESERVED_NONZERO,
        PagePatchError::Truncated | PagePatchError::LengthMismatch | PagePatchError::BufferTooSmall => {
            SOSETTA_PP_ERR_TRUNCATED
        }
        PagePatchError::CdHashMismatch => SOSETTA_PP_ERR_CDHASH_MISMATCH,
        PagePatchError::SliceOffsetMismatch => SOSETTA_PP_ERR_SLICE_MISMATCH,
        PagePatchError::InvalidKey | PagePatchError::AuthenticationFailed => {
            SOSETTA_PP_ERR_HMAC_INVALID
        }
        PagePatchError::TargetCpuMismatch
        | PagePatchError::AbiRevMismatch
        | PagePatchError::UnalignedOffset
        | PagePatchError::OffsetOutOfRange
        | PagePatchError::EditOutsideCodeLimit
        | PagePatchError::UnsortedOrDuplicateEntry => SOSETTA_PP_ERR_BAD_ENTRY,
        PagePatchError::StaleOriginalWord => SOSETTA_PP_ERR_ORIG_WORD_MISMATCH,
    }
}

fn header_to_c(h: &PagePatchHeader) -> SosettaPagePatchHeaderC {
    SosettaPagePatchHeaderC {
        magic: page_patch::MAGIC,
        version: h.version.to_le(),
        page_size: h.page_size.to_le(),
        code_limit: h.code_limit.to_le(),
        target_cpu_id: h.target_cpu_id.to_le(),
        translator_abi_rev: h.translator_abi_rev.to_le(),
        original_cdhash: h.original_cdhash,
        slice_offset: h.slice_offset.to_le(),
        edit_count: h.edit_count.to_le(),
        reserved: 0,
        hmac_sha256: h.tag,
    }
}

/// Authenticate and validate an entire serialized SOSP v1 page-patch bundle.
///
/// # Safety
/// Callers must ensure non-null pointers remain valid for their declared byte
/// lengths for the duration of the call. Null pointers are rejected safely with
/// a negative status code.
#[no_mangle]
pub unsafe extern "C" fn sosetta_page_patch_verify_bundle_rs(
    buf: *const u8,
    buf_len: usize,
    key: *const u8,
    key_len: usize,
    expected_cdhash: *const u8,
    expected_target_cpu: u32,
    expected_abi_rev: u32,
    expected_slice_offset: u64,
    out_header: *mut SosettaPagePatchHeaderC,
) -> i32 {
    if buf.is_null() || buf_len < HEADER_LEN {
        return SOSETTA_PP_ERR_TRUNCATED;
    }
    if key.is_null() || key_len == 0 {
        return SOSETTA_PP_ERR_HMAC_INVALID;
    }
    if expected_cdhash.is_null() {
        return SOSETTA_PP_ERR_CDHASH_MISMATCH;
    }
    let buf_slice = slice::from_raw_parts(buf, buf_len);
    let key_slice = slice::from_raw_parts(key, key_len);
    let cdhash_slice = slice::from_raw_parts(expected_cdhash, 20);
    let mut cdhash = [0u8; 20];
    for (d, s) in cdhash.iter_mut().zip(cdhash_slice.iter()) {
        *d = *s;
    }

    match page_patch::verify_bundle(
        buf_slice,
        key_slice,
        &cdhash,
        expected_target_cpu,
        expected_abi_rev,
        expected_slice_offset,
    ) {
        Ok(hdr) => {
            if !out_header.is_null() {
                core::ptr::write_unaligned(out_header, header_to_c(&hdr));
            }
            SOSETTA_PP_OK
        }
        Err(err) => map_error(err),
    }
}

/// Authenticate the bundle and apply all edits targeting `page_index` onto
/// `page_buf` (which must contain the validated original code page).
///
/// # Safety
/// Callers must ensure non-null pointers remain valid for their declared byte
/// lengths and that `page_buf` does not alias `buf`, `key`, or
/// `expected_cdhash`. Null pointers are rejected safely with a negative status
/// code.
#[no_mangle]
pub unsafe extern "C" fn sosetta_page_patch_apply_page_rs(
    buf: *const u8,
    buf_len: usize,
    key: *const u8,
    key_len: usize,
    expected_cdhash: *const u8,
    expected_target_cpu: u32,
    expected_abi_rev: u32,
    expected_slice_offset: u64,
    page_index: u32,
    page_buf: *mut u8,
    page_len: usize,
    out_patched_count: *mut usize,
) -> i32 {
    if buf.is_null() || buf_len < HEADER_LEN {
        return SOSETTA_PP_ERR_TRUNCATED;
    }
    if key.is_null() || key_len == 0 {
        return SOSETTA_PP_ERR_HMAC_INVALID;
    }
    if expected_cdhash.is_null() {
        return SOSETTA_PP_ERR_CDHASH_MISMATCH;
    }
    if page_buf.is_null() || page_len == 0 {
        return SOSETTA_PP_ERR_BAD_PAGE_SIZE;
    }

    let buf_slice = slice::from_raw_parts(buf, buf_len);
    let key_slice = slice::from_raw_parts(key, key_len);
    let cdhash_slice = slice::from_raw_parts(expected_cdhash, 20);
    let mut cdhash = [0u8; 20];
    for (d, s) in cdhash.iter_mut().zip(cdhash_slice.iter()) {
        *d = *s;
    }
    let page_slice = slice::from_raw_parts_mut(page_buf, page_len);

    match page_patch::apply_page(
        buf_slice,
        key_slice,
        &cdhash,
        expected_target_cpu,
        expected_abi_rev,
        expected_slice_offset,
        page_index,
        page_slice,
    ) {
        Ok(patched) => {
            if !out_patched_count.is_null() {
                core::ptr::write_unaligned(out_patched_count, patched);
            }
            SOSETTA_PP_OK
        }
        Err(err) => map_error(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sosetta_core::page_patch::{encode_bundle, PagePatchEntry, ENTRY_LEN};

    #[test]
    fn c_abi_header_size_matches_wire_format() {
        assert_eq!(core::mem::size_of::<SosettaPagePatchHeaderC>(), HEADER_LEN);
        assert_eq!(core::mem::align_of::<SosettaPagePatchHeaderC>(), 1);
    }

    #[test]
    fn c_abi_verify_apply_and_null_guards() {
        let key = b"ffi-test-hmac-key";
        let cdhash = [0x42u8; 20];
        let hdr = PagePatchHeader {
            version: page_patch::FORMAT_VERSION,
            page_size: 4096,
            code_limit: 4096,
            target_cpu_id: 0x585,
            translator_abi_rev: 1,
            original_cdhash: cdhash,
            slice_offset: 0x4000,
            edit_count: 0,
            tag: [0u8; 32],
        };
        let entries = [PagePatchEntry {
            page_index: 0,
            offset: 0x10,
            original_word: 0xd503_201f,
            new_word: 0xd503_237f,
        }];
        let mut bundle = [0u8; HEADER_LEN + ENTRY_LEN];
        encode_bundle(&hdr, &entries, key, &mut bundle).unwrap();

        let mut out_hdr = SosettaPagePatchHeaderC {
            magic: [0; 4],
            version: 0,
            page_size: 0,
            code_limit: 0,
            target_cpu_id: 0,
            translator_abi_rev: 0,
            original_cdhash: [0; 20],
            slice_offset: 0,
            edit_count: 0,
            reserved: 0,
            hmac_sha256: [0; 32],
        };
        let mut page = [0u8; 4096];
        page[0x10..0x14].copy_from_slice(&0xd503_201fu32.to_le_bytes());
        let mut patched = 0usize;

        unsafe {
            assert_eq!(
                sosetta_page_patch_verify_bundle_rs(
                    core::ptr::null(),
                    0,
                    key.as_ptr(),
                    key.len(),
                    cdhash.as_ptr(),
                    0x585,
                    1,
                    0x4000,
                    core::ptr::null_mut(),
                ),
                SOSETTA_PP_ERR_TRUNCATED
            );
            assert_eq!(
                sosetta_page_patch_verify_bundle_rs(
                    bundle.as_ptr(),
                    bundle.len(),
                    key.as_ptr(),
                    key.len(),
                    cdhash.as_ptr(),
                    0x585,
                    1,
                    0x4000,
                    &mut out_hdr,
                ),
                SOSETTA_PP_OK
            );
            assert_eq!(out_hdr.magic, *b"SOSP");
            assert_eq!(
                sosetta_page_patch_apply_page_rs(
                    bundle.as_ptr(),
                    bundle.len(),
                    key.as_ptr(),
                    key.len(),
                    cdhash.as_ptr(),
                    0x585,
                    1,
                    0x4000,
                    0,
                    page.as_mut_ptr(),
                    page.len(),
                    &mut patched,
                ),
                SOSETTA_PP_OK
            );
            assert_eq!(patched, 1);
            assert_eq!(&page[0x10..0x14], &0xd503_237fu32.to_le_bytes());
        }
    }
}
