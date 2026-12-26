// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// C-ABI FFI header for pure-Rust #![no_std] libsosetta_rt.a in XNU 12377 EL1
// (osfmk/arm64/sleh.c) and freestanding AArch64 runtimes.
//
// Matches sosetta/crates/sosetta-rt/src/{emulate,ffi,jit}.rs byte-for-byte
// (sizeof(struct sosetta_rt_state) == 800, sizeof(struct sosetta_rt_int_state) == 272,
// sizeof(struct sosetta_rt_ops) == 72, sizeof(struct sosetta_jit_stats) == 104,
// sizeof(struct sosetta_jit_warmup_stats) == 64, zero hardware FP in EL1).

#ifndef SOSETTA_RT_FFI_H
#define SOSETTA_RT_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOSETTA_RT_UNHANDLED   0
#define SOSETTA_RT_HANDLED     1
#define SOSETTA_RT_NEEDS_FP    2
#define SOSETTA_RT_MEM_FAULT  (-1)

#define SOSETTA_RT_FEAT_LRCPC2   (1u << 0)
#define SOSETTA_RT_FEAT_JSCVT    (1u << 1)
#define SOSETTA_RT_FEAT_FLAGM    (1u << 2)
#define SOSETTA_RT_FEAT_FLAGM2   (1u << 3)
#define SOSETTA_RT_FEAT_SHA3     (1u << 4)
#define SOSETTA_RT_FEAT_SHA512   (1u << 5)
#define SOSETTA_RT_FEAT_FRINTTS  (1u << 6)
#define SOSETTA_RT_FEAT_FCMA     (1u << 7)
#define SOSETTA_RT_FEAT_SB       (1u << 8)
#define SOSETTA_RT_FEAT_ECV      (1u << 9)
#define SOSETTA_RT_FEAT_DIT      (1u << 10)
#define SOSETTA_RT_FEAT_SSBS     (1u << 11)
#define SOSETTA_RT_FEAT_CSSC     (1u << 12)
#define SOSETTA_RT_FEAT_LSE2     (1u << 13)
#define SOSETTA_RT_FEAT_ALL      0x3FFFu

#define SOSETTA_RT_PSTATE_DIT_BIT   (1u << 24)
#define SOSETTA_RT_PSTATE_SSBS_BIT  (1u << 12)

#define SOSETTA_RT_FPSR_IOC  (1u << 0)
#define SOSETTA_RT_FPSR_IXC  (1u << 4)
#define SOSETTA_RT_FPSR_IDC  (1u << 7)

#ifndef SOSETTA_JIT_HELPER_SLOTS
#define SOSETTA_JIT_HELPER_SLOTS 256u
#endif
#ifndef SOSETTA_JIT_UNHANDLED
#define SOSETTA_JIT_UNHANDLED    0
#define SOSETTA_JIT_PATCHED      1
#define SOSETTA_JIT_EMULATED     2
#define SOSETTA_JIT_MEM_FAULT  (-1)
#endif

#ifndef SOSETTA_RT_TYPES_DEFINED
#define SOSETTA_RT_TYPES_DEFINED
struct sosetta_rt_state {
    uint64_t x[31];
    uint64_t sp;
    uint64_t pc;
    uint32_t nzcv;         /* bits [31:28] = N, Z, C, V */
    uint32_t fpcr;
    uint32_t fpsr;
    uint32_t virt_pstate;  /* bit 24 = DIT, bit 12 = SSBS */
    uint8_t  v[32][16] __attribute__((aligned(16)));
};

/* Lean integer/system state (272 bytes, zero FP/NEON copy). */
struct sosetta_rt_int_state {
    uint64_t x[31];
    uint64_t sp;
    uint64_t pc;
    uint32_t pstate;       /* bits [31:28] = N, Z, C, V; bits [27:0] preserved */
    uint32_t virt_pstate;  /* bit 24 = DIT, bit 12 = SSBS */
};

struct sosetta_rt_ops {
    void *ctx;
    int (*read_mem)(void *ctx, uint64_t addr, void *dst, size_t size, int acquire);
    int (*write_mem)(void *ctx, uint64_t addr, const void *src, size_t size, int release);
    uint64_t (*read_cntvct)(void *ctx);
    uint64_t (*read_cntpct)(void *ctx);
    void (*lock)(void *ctx);
    void (*unlock)(void *ctx);
    void (*flush_icache)(void *ctx, uint64_t start, size_t len);
    int (*is_code_site)(void *ctx, uint64_t addr);
};
#endif /* SOSETTA_RT_TYPES_DEFINED */

#ifndef SOSETTA_JIT_TYPES_DEFINED
#define SOSETTA_JIT_TYPES_DEFINED
struct sosetta_jit_helper_entry {
    uint32_t word;
    uint32_t pad;
    uint64_t helper_va;
};

struct sosetta_jit_stats {
    uint64_t traps_total;
    uint64_t patched_inline;
    uint64_t patched_island;
    uint64_t patched_shared;
    uint64_t helpers_emitted;
    uint64_t emulated_fallback;
    uint64_t rejected_exclusive;
    uint64_t rejected_pool_full;
    uint64_t rejected_range;
    uint64_t align_emulated;
    /* v0.6.0 page-batch warmup counters (appended to preserve ABI order) */
    uint64_t pages_warmed;
    uint64_t sites_batch_patched;
    uint64_t traps_avoided;
};

struct sosetta_jit_warmup_stats {
    uint32_t words_scanned;
    uint32_t sites_patched;
    uint32_t sites_skipped_exclusive;
    uint32_t sites_skipped_pool_full;
    uint32_t sites_skipped_range;
    uint32_t fault_site_patched;
    uint32_t helpers_emitted;
    uint32_t sites_skipped_unproven;
    uint64_t island_flush_start;
    size_t   island_flush_len;
    uint64_t code_flush_start;
    size_t   code_flush_len;
};

struct sosetta_jit_pool {
    uint8_t *base;
    size_t   capacity;
    size_t   used;
    uint64_t code_lo;
    uint64_t code_hi;
    int      share_helpers;
    struct sosetta_jit_helper_entry helpers[SOSETTA_JIT_HELPER_SLOTS];
    struct sosetta_jit_stats stats;
};
#endif /* SOSETTA_JIT_TYPES_DEFINED */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct sosetta_rt_state) == 800,
    "struct sosetta_rt_state must match Rust SosettaRtState (800 bytes)");
_Static_assert(_Alignof(struct sosetta_rt_state) == 16,
    "struct sosetta_rt_state must match Rust SosettaRtState (16-byte alignment)");
_Static_assert(__builtin_offsetof(struct sosetta_rt_state, v) == 288,
    "struct sosetta_rt_state.v offset must be 288 bytes");
_Static_assert(sizeof(struct sosetta_rt_int_state) == 272,
    "struct sosetta_rt_int_state must match Rust SosettaRtIntState (272 bytes)");
_Static_assert(_Alignof(struct sosetta_rt_int_state) == 8,
    "struct sosetta_rt_int_state must match Rust SosettaRtIntState (8-byte alignment)");
_Static_assert(__builtin_offsetof(struct sosetta_rt_int_state, pstate) == 264,
    "struct sosetta_rt_int_state.pstate offset must be 264 bytes");
_Static_assert(__builtin_offsetof(struct sosetta_rt_int_state, virt_pstate) == 268,
    "struct sosetta_rt_int_state.virt_pstate offset must be 268 bytes");
_Static_assert(sizeof(struct sosetta_rt_ops) == 72,
    "struct sosetta_rt_ops must match Rust SosettaRtOps (72 bytes)");
_Static_assert(sizeof(struct sosetta_jit_helper_entry) == 16,
    "struct sosetta_jit_helper_entry must match Rust HelperEntry (16 bytes)");
_Static_assert(sizeof(struct sosetta_jit_stats) == 104,
    "struct sosetta_jit_stats must match Rust SosettaJitStats (104 bytes)");
_Static_assert(sizeof(struct sosetta_jit_warmup_stats) == 64,
    "struct sosetta_jit_warmup_stats must match Rust SosettaJitWarmupStats (64 bytes)");
#endif

int sosetta_rt_emulate_rs(
    struct sosetta_rt_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

int sosetta_rt_emulate_int_only_rs(
    struct sosetta_rt_int_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

int sosetta_rt_emulate_align_rs(
    struct sosetta_rt_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

int sosetta_rt_emulate_align_int_only_rs(
    struct sosetta_rt_int_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

void sosetta_jit_init_rs(
    struct sosetta_jit_pool *pool,
    uint8_t *island_mem,
    size_t capacity,
    uint64_t code_lo,
    uint64_t code_hi,
    int share_helpers);

size_t sosetta_jit_prewarm_helpers_rs(
    struct sosetta_jit_pool *pool,
    const struct sosetta_rt_ops *ops);

int sosetta_jit_warmup_page_rs(
    struct sosetta_jit_pool *pool,
    uint64_t page_base_va,
    size_t page_size,
    uint64_t fault_va,
    const struct sosetta_rt_ops *ops,
    struct sosetta_jit_warmup_stats *out_stats);

int sosetta_jit_warmup_page_policy_rs(
    struct sosetta_jit_pool *pool,
    uint64_t page_base_va,
    size_t page_size,
    uint64_t fault_va,
    const struct sosetta_rt_ops *ops,
    uint32_t policy,
    struct sosetta_jit_warmup_stats *out_stats);

int sosetta_jit_handle_sigill_rs(
    struct sosetta_jit_pool *pool,
    struct sosetta_rt_state *st,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

int sosetta_jit_handle_sigbus_rs(
    struct sosetta_jit_pool *pool,
    struct sosetta_rt_state *st,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

#ifdef __cplusplus
}
#endif

#endif /* SOSETTA_RT_FFI_H */
