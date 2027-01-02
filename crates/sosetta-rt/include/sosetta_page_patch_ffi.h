/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#ifndef SOSETTA_PAGE_PATCH_FFI_H
#define SOSETTA_PAGE_PATCH_FFI_H

#include <stddef.h>
#include <stdint.h>

#define SOSETTA_PAGE_PATCH_HEADER_SIZE 100u
#define SOSETTA_PAGE_PATCH_ENTRY_SIZE  16u
#define SOSETTA_PAGE_PATCH_CDHASH_LEN  20u
#define SOSETTA_PAGE_PATCH_HMAC_LEN    32u

enum sosetta_page_patch_status {
	SOSETTA_PP_OK = 0,
	SOSETTA_PP_DISABLED = 1,
	SOSETTA_PP_ERR_BAD_MAGIC = -1,
	SOSETTA_PP_ERR_BAD_VERSION = -2,
	SOSETTA_PP_ERR_BAD_PAGE_SIZE = -3,
	SOSETTA_PP_ERR_RESERVED_NONZERO = -4,
	SOSETTA_PP_ERR_TRUNCATED = -5,
	SOSETTA_PP_ERR_CDHASH_MISMATCH = -6,
	SOSETTA_PP_ERR_SLICE_MISMATCH = -7,
	SOSETTA_PP_ERR_HMAC_INVALID = -8,
	SOSETTA_PP_ERR_BAD_ENTRY = -9,
	SOSETTA_PP_ERR_ORIG_WORD_MISMATCH = -10,
};

struct __attribute__((packed)) sosetta_page_patch_header {
	uint8_t  magic[4];
	uint32_t version;
	uint32_t page_size;
	uint64_t code_limit;
	uint32_t target_cpu_id;
	uint32_t translator_abi_rev;
	uint8_t  original_cdhash[SOSETTA_PAGE_PATCH_CDHASH_LEN];
	uint64_t slice_offset;
	uint32_t edit_count;
	uint64_t reserved;
	uint8_t  hmac_sha256[SOSETTA_PAGE_PATCH_HMAC_LEN];
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct sosetta_page_patch_header) == SOSETTA_PAGE_PATCH_HEADER_SIZE,
    "sosetta_page_patch_header must be 100 bytes");
#endif

#ifdef __cplusplus
extern "C" {
#endif

int32_t sosetta_page_patch_verify_bundle_rs(
	const uint8_t *buf,
	size_t buf_len,
	const uint8_t *key,
	size_t key_len,
	const uint8_t *expected_cdhash,
	uint32_t expected_target_cpu,
	uint32_t expected_abi_rev,
	uint64_t expected_slice_offset,
	struct sosetta_page_patch_header *out_header);

int32_t sosetta_page_patch_apply_page_rs(
	const uint8_t *buf,
	size_t buf_len,
	const uint8_t *key,
	size_t key_len,
	const uint8_t *expected_cdhash,
	uint32_t expected_target_cpu,
	uint32_t expected_abi_rev,
	uint64_t expected_slice_offset,
	uint32_t page_index,
	uint8_t *page_buf,
	size_t page_len,
	size_t *out_patched_count);

#ifdef __cplusplus
}
#endif

#endif /* SOSETTA_PAGE_PATCH_FFI_H */
