// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// Sosetta Tier 2 Real-Time Lazy Self-Patching JIT Translator (freestanding).
//
// On the first SIGILL at a foreign instruction inside a writable / JIT code
// window, Sosetta lowers the instruction into target-native A64 words (inline
// 1-word patch, direct island, or 4-word shared-helper trampoline), flushes
// the island D/I caches before atomically publishing the site branch, and
// resumes execution AT the patched PC so every subsequent execution runs at
// native Snapdragon 870 speed with zero traps.
//
// Defensive invariants (matching sosetta-core rules.rs and islands.rs):
//   * Never patches inside or adjacent to an LL/SC exclusive sequence
//     (LDXR/LDAXR/LDXP/STXR/STLXR/STXP scan window).
//   * Keeps the 128-byte XNU signal red zone below SP untouched by adjusting
//     SP by -0xA0 (160 bytes) before any scratch spill.
//   * Publishes island words + cache maintenance (DC CVAU; DSB ISH; IC IVAU;
//     DSB ISH; ISB) strictly BEFORE atomically writing the site instruction.
//   * Any unpatchable, out-of-range, exclusive-guarded, or pool-exhausted site
//     falls back transparently to Tier 1 (sosetta_rt_emulate).

#ifndef SOSETTA_RT_JIT_H
#define SOSETTA_RT_JIT_H

#include <stddef.h>
#include <stdint.h>
#include "sosetta_rt_emulate.h"

#define SOSETTA_JIT_FRAME        0xA0u
#define SOSETTA_JIT_RED_ZONE     128
#define SOSETTA_JIT_VECTOR_SLOT  0u
#define SOSETTA_JIT_PAIR_SLOT    16u
#define SOSETTA_JIT_HELPER_SLOTS 256u
#define SOSETTA_JIT_MAX_BODY     48u

#define SOSETTA_JIT_UNHANDLED    0
#define SOSETTA_JIT_PATCHED      1  /* site patched; caller resumes at st->pc */
#define SOSETTA_JIT_EMULATED     2  /* fell back to Tier 1; st->pc advanced by 4 */
#define SOSETTA_JIT_MEM_FAULT  (-1)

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
    uint64_t code_lo;     /* optional bounds of writable JIT code window */
    uint64_t code_hi;
    int      share_helpers;
    struct sosetta_jit_helper_entry helpers[SOSETTA_JIT_HELPER_SLOTS];
    struct sosetta_jit_stats stats;
};
#endif /* SOSETTA_JIT_TYPES_DEFINED */

static inline void sosetta_jit_init(struct sosetta_jit_pool *pool, void *island_mem,
                                    size_t capacity, uint64_t code_lo, uint64_t code_hi,
                                    int share_helpers) {
    pool->base = (uint8_t *)island_mem;
    pool->capacity = capacity & ~(size_t)3u;
    pool->used = 0u;
    pool->code_lo = code_lo;
    pool->code_hi = code_hi;
    pool->share_helpers = share_helpers;
    for (size_t i = 0; i < SOSETTA_JIT_HELPER_SLOTS; i++) {
        pool->helpers[i].word = 0u;
        pool->helpers[i].helper_va = 0u;
    }
    pool->stats.traps_total = 0u;
    pool->stats.patched_inline = 0u;
    pool->stats.patched_island = 0u;
    pool->stats.patched_shared = 0u;
    pool->stats.helpers_emitted = 0u;
    pool->stats.emulated_fallback = 0u;
    pool->stats.rejected_exclusive = 0u;
    pool->stats.rejected_pool_full = 0u;
    pool->stats.rejected_range = 0u;
    pool->stats.align_emulated = 0u;
    pool->stats.pages_warmed = 0u;
    pool->stats.sites_batch_patched = 0u;
    pool->stats.traps_avoided = 0u;
}

static inline void sosetta_jit_flush_icache(uint64_t start, size_t len) {
#if defined(__aarch64__)
    uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    uint64_t dline = 4ULL << ((ctr >> 16) & 15u);
    uint64_t iline = 4ULL << (ctr & 15u);
    uint64_t end = start + (uint64_t)len;
    for (uint64_t p = start & ~(dline - 1ULL); p < end; p += dline) {
        __asm__ volatile("dc cvau, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb ish" ::: "memory");
    for (uint64_t p = start & ~(iline - 1ULL); p < end; p += iline) {
        __asm__ volatile("ic ivau, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb ish\nisb" ::: "memory");
#else
    (void)start; (void)len;
#endif
}

/* --- Minimal verified A64 encoders (mirroring sosetta-core encode.rs) - */

#define SOSETTA_A64_NOP     0xD503201Fu
#define SOSETTA_A64_RET     0xD65F03C0u
#define SOSETTA_A64_DSB_SY  0xD5033F9Fu
#define SOSETTA_A64_ISB     0xD5033FDFu

enum {
    SOSETTA_CC_EQ = 0, SOSETTA_CC_NE = 1, SOSETTA_CC_CS = 2, SOSETTA_CC_CC = 3,
    SOSETTA_CC_VS = 6, SOSETTA_CC_VC = 7, SOSETTA_CC_HI = 8, SOSETTA_CC_GE = 10,
    SOSETTA_CC_LT = 11, SOSETTA_CC_GT = 12
};

static inline int sosetta_a64_branch(uint64_t src, uint64_t dst, int link, uint32_t *out) {
    int64_t delta = (int64_t)(dst - src);
    if ((delta & 3) != 0 || delta < -(1LL << 27) || delta >= (1LL << 27)) {
        return 0;
    }
    uint32_t op = link ? 0x94000000u : 0x14000000u;
    *out = op | (((uint32_t)(delta >> 2)) & 0x03FFFFFFu);
    return 1;
}

static inline uint32_t sosetta_a64_b_rel(int words) {
    return 0x14000000u | ((uint32_t)words & 0x03FFFFFFu);
}
static inline uint32_t sosetta_a64_b_cond(unsigned cond, int words) {
    return 0x54000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (cond & 15u);
}
static inline uint32_t sosetta_a64_cbz(unsigned sf, unsigned rt, int words, unsigned nz) {
    return 0x34000000u | (sf << 31) | (nz << 24) | (((uint32_t)words & 0x7FFFFu) << 5) | rt;
}
static inline uint32_t sosetta_a64_tbz(unsigned rt, unsigned bit, int words, unsigned nz) {
    return 0x36000000u | ((bit >> 5) << 31) | (nz << 24) | ((bit & 31u) << 19)
         | (((uint32_t)words & 0x3FFFu) << 5) | rt;
}
static inline uint32_t sosetta_a64_add_imm(unsigned rd, unsigned rn, int val) {
    uint32_t op = val >= 0 ? 0x91000000u : 0xD1000000u;
    uint32_t mag = (uint32_t)(val >= 0 ? val : -val);
    return op | (mag << 10) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_ldapr(unsigned sz, unsigned rt, unsigned rn) {
    return 0x38BFC000u | (sz << 30) | (rn << 5) | rt;
}
static inline uint32_t sosetta_a64_stlr(unsigned sz, unsigned rt, unsigned rn) {
    return 0x089FFC00u | (sz << 30) | (rn << 5) | rt;
}
static inline uint32_t sosetta_a64_sbfm(unsigned sf, unsigned rd, unsigned rn, unsigned immr, unsigned imms) {
    return 0x13000000u | (sf << 31) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_ubfm(unsigned sf, unsigned rd, unsigned rn, unsigned immr, unsigned imms) {
    return sosetta_a64_sbfm(sf, rd, rn, immr, imms) | 0x40000000u;
}
static inline uint32_t sosetta_a64_bfm(unsigned sf, unsigned rd, unsigned rn, unsigned immr, unsigned imms) {
    return sosetta_a64_sbfm(sf, rd, rn, immr, imms) | 0x20000000u;
}
static inline uint32_t sosetta_a64_sext(unsigned rd, unsigned rn, unsigned bits, unsigned to64) {
    return sosetta_a64_sbfm(to64, rd, rn, 0u, bits - 1u);
}
static inline uint32_t sosetta_a64_ubfx(unsigned rd, unsigned rn, unsigned lsb, unsigned width) {
    return sosetta_a64_ubfm(1u, rd, rn, lsb, lsb + width - 1u);
}
static inline uint32_t sosetta_a64_bfi(unsigned rd, unsigned rn, unsigned lsb, unsigned width) {
    return sosetta_a64_bfm(1u, rd, rn, (64u - lsb) % 64u, width - 1u);
}
static inline uint32_t sosetta_a64_lsl_imm32(unsigned rd, unsigned rn, unsigned sh) {
    return sosetta_a64_ubfm(0u, rd, rn, (32u - sh) % 32u, 31u - sh);
}
static inline uint32_t sosetta_a64_extr(unsigned rd, unsigned rn, unsigned rm, unsigned lsb) {
    return 0x93C00000u | (rm << 16) | (lsb << 10) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_orr_reg(unsigned rd, unsigned rn, unsigned rm, unsigned sf) {
    return 0x2A000000u | (sf << 31) | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_mov_reg(unsigned rd, unsigned rm, unsigned sf) {
    return sosetta_a64_orr_reg(rd, 31u, rm, sf);
}
static inline uint32_t sosetta_a64_adds_reg(unsigned rd, unsigned rn, unsigned rm, unsigned sf) {
    return 0x2B000000u | (sf << 31) | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_subs_reg(unsigned rd, unsigned rn, unsigned rm, unsigned sf) {
    return 0x6B000000u | (sf << 31) | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_neg(unsigned rd, unsigned rm) {
    return 0xCB0003E0u | (rm << 16) | rd;
}
static inline uint32_t sosetta_a64_neg_sf(unsigned rd, unsigned rm, unsigned sf) {
    return 0x4B0003E0u | ((sf & 1u) << 31) | (rm << 16) | rd;
}
static inline uint32_t sosetta_a64_csel(unsigned rd, unsigned rn, unsigned rm, unsigned cond, unsigned sf) {
    return 0x1A800000u | ((sf & 1u) << 31) | (rm << 16) | ((cond & 15u) << 12) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_movz(unsigned rd, unsigned imm16, unsigned sf) {
    return 0x52800000u | ((sf & 1u) << 31) | ((imm16 & 0xFFFFu) << 5) | rd;
}
static inline uint32_t sosetta_a64_movn(unsigned rd, unsigned imm16, unsigned sf) {
    return 0x12800000u | ((sf & 1u) << 31) | ((imm16 & 0xFFFFu) << 5) | rd;
}
static inline uint32_t sosetta_a64_cmp_imm(unsigned rn, unsigned imm12) {
    return 0xF100001Fu | (imm12 << 10) | (rn << 5);
}
static inline uint32_t sosetta_a64_ccmp_reg(unsigned rn, unsigned rm, unsigned nzcv, unsigned cond) {
    return 0xFA400000u | (rm << 16) | (cond << 12) | (rn << 5) | nzcv;
}
static inline uint32_t sosetta_a64_csneg(unsigned rd, unsigned rn, unsigned rm, unsigned cond) {
    return 0xDA800400u | (rm << 16) | (cond << 12) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_shift_var(unsigned rd, unsigned rn, unsigned rm, unsigned right) {
    return 0x9AC02000u | (right << 10) | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_rbit(unsigned sf, unsigned rd, unsigned rn) {
    return 0x5AC00000u | (sf << 31) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_clz(unsigned sf, unsigned rd, unsigned rn) {
    return 0x5AC01000u | (sf << 31) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_str_sp(unsigned rt, unsigned off) {
    return 0xF90003E0u | ((off / 8u) << 10) | rt;
}
static inline uint32_t sosetta_a64_ldr_sp(unsigned rt, unsigned off) {
    return sosetta_a64_str_sp(rt, off) | 0x00400000u;
}
static inline uint32_t sosetta_a64_str_sp_pre(unsigned rt, int off) {
    return 0xF8000FE0u | (((uint32_t)off & 0x1FFu) << 12) | rt;
}
static inline uint32_t sosetta_a64_ldr_sp_post(unsigned rt, int off) {
    return 0xF84007E0u | (((uint32_t)off & 0x1FFu) << 12) | rt;
}
static inline uint32_t sosetta_a64_stp_sp(unsigned r1, unsigned r2, unsigned off) {
    return 0xA90003E0u | ((off / 8u) << 15) | (r2 << 10) | r1;
}
static inline uint32_t sosetta_a64_ldp_sp(unsigned r1, unsigned r2, unsigned off) {
    return sosetta_a64_stp_sp(r1, r2, off) | 0x00400000u;
}
static inline uint32_t sosetta_a64_str_q_sp(unsigned rt, unsigned off) {
    return 0x3D8003E0u | ((off / 16u) << 10) | rt;
}
static inline uint32_t sosetta_a64_ldr_q_sp(unsigned rt, unsigned off) {
    return sosetta_a64_str_q_sp(rt, off) | 0x00400000u;
}
static inline uint32_t sosetta_a64_fcvtzs_w_d(unsigned rd, unsigned rn) {
    return 0x1E780000u | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_fmov_x_d(unsigned rd, unsigned rn) {
    return 0x9E660000u | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_eor_v(unsigned rd, unsigned rn, unsigned rm) {
    return 0x6E201C00u | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_bic_v(unsigned rd, unsigned rn, unsigned rm) {
    return 0x4E601C00u | (rm << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_shl_2d(unsigned rd, unsigned rn, unsigned sh) {
    return 0x4F005400u | ((64u + sh) << 16) | (rn << 5) | rd;
}
static inline uint32_t sosetta_a64_sri_2d(unsigned rd, unsigned rn, unsigned sh) {
    return 0x6F004400u | ((128u - sh) << 16) | (rn << 5) | rd;
}

/* Specific constant EL0 MRS/MSR and bitmask immediates */
#define SOSETTA_A64_MRS_NZCV(rt)    (0xD53B4200u | (rt))
#define SOSETTA_A64_MSR_NZCV(rt)    (0xD51B4200u | (rt))
#define SOSETTA_A64_MRS_FPSR(rt)    (0xD53B4420u | (rt))
#define SOSETTA_A64_MSR_FPSR(rt)    (0xD51B4420u | (rt))
#define SOSETTA_A64_MRS_CNTVCT(rt)  (0xD53BE040u | (rt))
#define SOSETTA_A64_MRS_CNTPCT(rt)  (0xD53BE020u | (rt))
#define SOSETTA_A64_AND_MASK52(rd, rn) (0x9240CC00u | ((rn) << 5) | (rd)) /* N=1,immr=0,imms=51 */
#define SOSETTA_A64_ORR_BIT52(rd, rn)  (0xB24C0000u | ((rn) << 5) | (rd)) /* N=1,immr=12,imms=0 */
#define SOSETTA_A64_EOR_BIT29(rd, rn)  (0xD2630000u | ((rn) << 5) | (rd)) /* N=1,immr=35,imms=0 */

static inline int sosetta_jit_pick_scratch(const unsigned *pool, unsigned pool_len,
                                           uint32_t used_mask, unsigned *out, unsigned count) {
    unsigned got = 0u;
    for (unsigned i = 0; i < pool_len && got < count; i++) {
        if (!(used_mask & (1u << pool[i]))) {
            out[got++] = pool[i];
        }
    }
    return got == count;
}

/* Conservative local check for LL/SC exclusive access sequences (LDXR/STXR/LDXP/STXP/CLREX).
 * Matches sosetta_core::decode::is_exclusive_access_word bit-for-bit. */
static inline int sosetta_jit_is_exclusive_word(uint32_t w) {
    /* CLREX (#imm4) */
    if ((w & 0xFFFFF0FFu) == 0xD503305Fu) {
        return 1;
    }
    /* Load/store exclusive single (LDXR/LDAXR/STXR/STLXR, B/H/W/X) */
    if ((w & 0x3FA00000u) == 0x08000000u) {
        uint32_t l = (w >> 22) & 1u;
        uint32_t rs = (w >> 16) & 31u;
        uint32_t rt2 = (w >> 10) & 31u;
        return (l != 0u && rs == 31u && rt2 == 31u) || (l == 0u && rt2 == 31u);
    }
    /* Load/store exclusive pair (LDXP/LDAXP/STXP/STLXP, W/X; bit 21 = 1) */
    if ((w & 0xBFA00000u) == 0x88200000u) {
        uint32_t l = (w >> 22) & 1u;
        uint32_t rs = (w >> 16) & 31u;
        return l == 0u || rs == 31u;
    }
    return 0;
}

/* Keep bulk reads within a single 4 KiB page and retry word by word for
 * providers that only accept individual instruction reads. */
static inline int sosetta_jit_has_exclusive(const struct sosetta_rt_ops *ops,
                                            uint64_t start, size_t len) {
    uint32_t words[16];
    if (len > 4u && len <= sizeof words && (start & 4095u) + len <= 4096u &&
        ops && ops->read_mem && sosetta_rt_read_mem(ops, start, words, len, 0) == 0) {
        for (size_t i = 0; i < len / 4u; ++i) {
            if (sosetta_jit_is_exclusive_word(words[i])) return 1;
        }
        return 0;
    }
    for (size_t off = 0; off < len; off += 4u) {
        uint32_t w = 0;
        if (sosetta_rt_read_mem(ops, start + off, &w, sizeof w, 0) == 0 &&
            sosetta_jit_is_exclusive_word(w)) return 1;
    }
    return 0;
}

static inline int sosetta_jit_near_exclusive(const struct sosetta_jit_pool *pool,
                                             uint64_t pc,
                                             const struct sosetta_rt_ops *ops) {
    if (pc < pool->code_lo || pc > pool->code_hi || pool->code_hi - pc < 4u) return 0;
    uint64_t before = pc - pool->code_lo;
    uint64_t after = pool->code_hi - pc - 4u;
    before = before > 64u ? 64u : (before & ~3ull);
    after = after > 64u ? 64u : (after & ~3ull);
    return before && after &&
           sosetta_jit_has_exclusive(ops, pc - before, (size_t)before) &&
           sosetta_jit_has_exclusive(ops, pc + 4u, (size_t)after);
}

struct sosetta_jit_plan {
    int      kind;          /* 0=none, 1=inline, 2=island */
    int      can_share;     /* 1 if eligible for 4-word X30-saving shared helper */
    unsigned body_len;      /* full island body (without trailing B site+4) */
    unsigned share_off;     /* slice start in body[] for shared helper */
    unsigned share_len;     /* slice len in body[] for shared helper (without RET) */
    uint32_t body[SOSETTA_JIT_MAX_BODY];
};

static inline int sosetta_jit_build_plan(uint32_t word, uint32_t policy, struct sosetta_jit_plan *p) {
    static const unsigned GPR_SCR[4] = { 16u, 17u, 15u, 14u };
    static const unsigned VEC_SCR[4] = { 31u, 30u, 29u, 28u };
    p->kind = 0;
    p->can_share = 0;
    p->body_len = 0u;
    p->share_off = 0u;
    p->share_len = 0u;

    /* 1. FEAT_LRCPC2 */
    if ((policy & SOSETTA_RT_FEAT_LRCPC2) && (word & 0x3F200C00u) == 0x19000000u) {
        unsigned sz = word >> 30, opc = (word >> 22) & 3u;
        if ((opc == 2u && sz == 3u) || (opc == 3u && sz >= 2u)) return 0;
        int imm9 = (int)sosetta_rt_sext((word >> 12) & 0x1FFu, 9u);
        unsigned rn = (word >> 5) & 31u, rt = word & 31u;
        int store = (opc == 0u), is_signed = (opc >= 2u);
        uint32_t access = store ? sosetta_a64_stlr(sz, rt, rn) : sosetta_a64_ldapr(sz, rt, rn);
        if (imm9 == 0 && !(is_signed && rt != 31u)) {
            p->kind = 1;
            p->body[0] = access;
            p->body_len = 1u;
            return 1;
        }
        unsigned n = 0u;
        if (!store && rt != 31u) {
            if (imm9 != 0) p->body[n++] = sosetta_a64_add_imm(rt, rn, imm9);
            p->body[n++] = sosetta_a64_ldapr(sz, rt, imm9 ? rt : rn);
            if (is_signed) p->body[n++] = sosetta_a64_sext(rt, rt, 8u << sz, opc == 2u);
            p->kind = 2; p->body_len = n;
            return 1;
        }
        if (rn != 31u && (rt != rn || rt == 31u)) {
            p->body[n++] = sosetta_a64_add_imm(rn, rn, imm9);
            p->body[n++] = store ? sosetta_a64_stlr(sz, rt, rn) : sosetta_a64_ldapr(sz, rt, rn);
            p->body[n++] = sosetta_a64_add_imm(rn, rn, -imm9);
            p->kind = 2; p->body_len = n;
            return 1;
        }
        if (rn == 31u && imm9 < -SOSETTA_JIT_RED_ZONE) {
            return 0; /* red-zone rejection -> Tier 1 emulate */
        }
        unsigned sc[1];
        if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, (1u << rt) | (1u << rn), sc, 1u)) return 0;
        unsigned base = (rn == 31u) ? 31u : rn;
        int delta = (rn == 31u) ? ((int)SOSETTA_JIT_FRAME + imm9) : imm9;
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
        p->body[n++] = sosetta_a64_str_sp(sc[0], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = sosetta_a64_add_imm(sc[0], base, delta);
        p->body[n++] = store ? sosetta_a64_stlr(sz, rt, sc[0]) : sosetta_a64_ldapr(sz, rt, sc[0]);
        p->body[n++] = sosetta_a64_ldr_sp(sc[0], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
        p->kind = 2; p->body_len = n;
        return 1;
    }

    /* 2. FEAT_JSCVT: FJCVTZS (exact 34/36-word Sosetta algorithm) */
    if ((policy & SOSETTA_RT_FEAT_JSCVT) && (word & 0xFFFFFC00u) == 0x1E7E0000u) {
        unsigned rn = (word >> 5) & 31u, rd = word & 31u;
        unsigned sc[3];
        if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, (rd < 31u) ? (1u << rd) : 0u, sc, 3u)) return 0;
        unsigned a = sc[0], b = sc[1], d = (rd == 31u) ? sc[2] : rd;
        unsigned n = 0u;
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
        p->body[n++] = sosetta_a64_stp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
        if (rd == 31u) p->body[n++] = sosetta_a64_str_sp(d, SOSETTA_JIT_VECTOR_SLOT);
        p->body[n++] = SOSETTA_A64_MRS_FPSR(a);
        p->body[n++] = SOSETTA_A64_MSR_FPSR(31u);
        p->body[n++] = sosetta_a64_fcvtzs_w_d(d, rn);
        p->body[n++] = SOSETTA_A64_MRS_FPSR(b);
        p->body[n++] = sosetta_a64_orr_reg(a, a, b, 1u);
        p->body[n++] = SOSETTA_A64_MSR_FPSR(a);
        p->body[n++] = sosetta_a64_fmov_x_d(a, rn);
        unsigned idx_mod = n++; /* tbnz b, #0, modular */
        unsigned idx_inx1 = n++; /* tbnz b, #4, inexact */
        unsigned idx_ex1 = n++; /* cbnz wd, exact */
        unsigned idx_inx2 = n++; /* cbnz xa, inexact */
        unsigned lbl_exact = n;
        p->body[n++] = sosetta_a64_adds_reg(31u, 31u, 31u, 1u);
        unsigned idx_done1 = n++; /* b done */
        unsigned lbl_mod = n;
        p->body[n++] = sosetta_a64_ubfx(b, a, 52u, 11u);
        p->body[n++] = sosetta_a64_add_imm(b, b, -1075);
        p->body[n++] = sosetta_a64_cmp_imm(b, 31u);
        unsigned idx_zero = n++; /* b.gt zero */
        p->body[n++] = SOSETTA_A64_AND_MASK52(d, a);
        p->body[n++] = SOSETTA_A64_ORR_BIT52(d, d);
        unsigned idx_right = n++; /* tbnz b, #63, right */
        p->body[n++] = sosetta_a64_shift_var(d, d, b, 0u);
        unsigned idx_sign1 = n++; /* b sign */
        unsigned lbl_right = n;
        p->body[n++] = sosetta_a64_neg(b, b);
        p->body[n++] = sosetta_a64_shift_var(d, d, b, 1u);
        unsigned lbl_sign = n;
        p->body[n++] = sosetta_a64_cmp_imm(a, 0u);
        p->body[n++] = sosetta_a64_csneg(d, d, d, SOSETTA_CC_GE);
        p->body[n++] = sosetta_a64_mov_reg(d, d, 0u);
        unsigned idx_inx3 = n++; /* b inexact */
        unsigned lbl_zero = n;
        p->body[n++] = sosetta_a64_mov_reg(d, 31u, 0u);
        unsigned lbl_inx = n;
        p->body[n++] = SOSETTA_A64_MSR_NZCV(31u);
        unsigned lbl_done = n;
        if (rd == 31u) p->body[n++] = sosetta_a64_ldr_sp(d, SOSETTA_JIT_VECTOR_SLOT);
        p->body[n++] = sosetta_a64_ldp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
        /* Patch internal branches */
        p->body[idx_mod]   = sosetta_a64_tbz(b, 0u, (int)(lbl_mod - idx_mod), 1u);
        p->body[idx_inx1]  = sosetta_a64_tbz(b, 4u, (int)(lbl_inx - idx_inx1), 1u);
        p->body[idx_ex1]   = sosetta_a64_cbz(0u, d, (int)(lbl_exact - idx_ex1), 1u);
        p->body[idx_inx2]  = sosetta_a64_cbz(1u, a, (int)(lbl_inx - idx_inx2), 1u);
        p->body[idx_done1] = sosetta_a64_b_rel((int)(lbl_done - idx_done1));
        p->body[idx_zero]  = sosetta_a64_b_cond(SOSETTA_CC_GT, (int)(lbl_zero - idx_zero));
        p->body[idx_right] = sosetta_a64_tbz(b, 63u, (int)(lbl_right - idx_right), 1u);
        p->body[idx_sign1] = sosetta_a64_b_rel((int)(lbl_sign - idx_sign1));
        p->body[idx_inx3]  = sosetta_a64_b_rel((int)(lbl_inx - idx_inx3));
        p->kind = 2; p->body_len = n;
        if (rd != 30u && rd != 31u) {
            p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u;
        }
        return 1;
    }

    /* 3. FEAT_FlagM2: XAFLAG / AXFLAG */
    if ((policy & SOSETTA_RT_FEAT_FLAGM2) && (word == 0xD500403Fu || word == 0xD500405Fu)) {
        unsigned n = 0u;
        if (word == 0xD500403Fu) {
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_EQ, 6);
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_CS, 3);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 8u, SOSETTA_CC_EQ);
            p->body[n++] = sosetta_a64_b_rel(7);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 2u, SOSETTA_CC_EQ);
            p->body[n++] = sosetta_a64_b_rel(5);
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_CS, 3);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 3u, SOSETTA_CC_NE);
            p->body[n++] = sosetta_a64_b_rel(2);
            p->body[n++] = sosetta_a64_subs_reg(31u, 31u, 31u, 1u);
        } else {
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_VS, 12);
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_EQ, 6);
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_CS, 3);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 0u, SOSETTA_CC_EQ);
            p->body[n++] = sosetta_a64_b_rel(9);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 2u, SOSETTA_CC_EQ);
            p->body[n++] = sosetta_a64_b_rel(7);
            p->body[n++] = sosetta_a64_b_cond(SOSETTA_CC_CS, 3);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 4u, SOSETTA_CC_NE);
            p->body[n++] = sosetta_a64_b_rel(4);
            p->body[n++] = sosetta_a64_subs_reg(31u, 31u, 31u, 1u);
            p->body[n++] = sosetta_a64_b_rel(2);
            p->body[n++] = sosetta_a64_ccmp_reg(31u, 31u, 4u, SOSETTA_CC_VC);
        }
        p->kind = 2; p->body_len = n;
        p->can_share = 1; p->share_off = 0u; p->share_len = n;
        return 1;
    }

    /* 4. FEAT_FlagM: CFINV, RMIF, SETF8/16 */
    if (policy & SOSETTA_RT_FEAT_FLAGM) {
        if (word == 0xD500401Fu) {
            unsigned a = GPR_SCR[0], n = 0u;
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_str_sp(a, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = SOSETTA_A64_MRS_NZCV(a);
            p->body[n++] = SOSETTA_A64_EOR_BIT29(a, a);
            p->body[n++] = SOSETTA_A64_MSR_NZCV(a);
            p->body[n++] = sosetta_a64_ldr_sp(a, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n;
            p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u;
            return 1;
        }
        if ((word & 0xFFE07C10u) == 0xBA000400u) {
            unsigned shift = (word >> 15) & 63u, rn = (word >> 5) & 31u, mask = word & 15u;
            if (!mask) {
                p->kind = 1; p->body[0] = SOSETTA_A64_NOP; p->body_len = 1u;
                return 1;
            }
            unsigned sc[2], n = 0u;
            if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, (rn < 31u) ? (1u << rn) : 0u, sc, 2u)) return 0;
            unsigned a = sc[0], b = sc[1];
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_stp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = SOSETTA_A64_MRS_NZCV(a);
            for (unsigned low = 0u; low < 4u; ) {
                if (!((mask >> low) & 1u)) { low++; continue; }
                unsigned width = 1u;
                while (low + width < 4u && ((mask >> (low + width)) & 1u)) width++;
                p->body[n++] = sosetta_a64_extr(b, rn, rn, (shift + low) % 64u);
                p->body[n++] = sosetta_a64_bfi(a, b, 28u + low, width);
                low += width;
            }
            p->body[n++] = SOSETTA_A64_MSR_NZCV(a);
            p->body[n++] = sosetta_a64_ldp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n;
            if (rn != 30u) { p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u; }
            return 1;
        }
        if ((word & 0xFFFFBC1Fu) == 0x3A00080Du) {
            unsigned wide = (word >> 14) & 1u, rn = (word >> 5) & 31u;
            unsigned sc[2], n = 0u;
            if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, (rn < 31u) ? (1u << rn) : 0u, sc, 2u)) return 0;
            unsigned a = sc[0], b = sc[1];
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_stp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = SOSETTA_A64_MRS_NZCV(a);
            p->body[n++] = sosetta_a64_lsl_imm32(b, rn, wide ? 15u : 23u);
            p->body[n++] = sosetta_a64_adds_reg(b, b, b, 0u);
            p->body[n++] = SOSETTA_A64_MRS_NZCV(b);
            p->body[n++] = sosetta_a64_ubfx(a, a, 29u, 1u);
            p->body[n++] = sosetta_a64_bfi(b, a, 29u, 1u);
            p->body[n++] = SOSETTA_A64_MSR_NZCV(b);
            p->body[n++] = sosetta_a64_ldp_sp(a, b, SOSETTA_JIT_PAIR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n;
            if (rn != 30u) { p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u; }
            return 1;
        }
    }

    /* 5. FEAT_SHA3: EOR3, BCAX, RAX1, XAR */
    if ((policy & SOSETTA_RT_FEAT_SHA3) && (word & 0xFF000000u) == 0xCE000000u) {
        unsigned rm = (word >> 16) & 31u, rn = (word >> 5) & 31u, rd = word & 31u, n = 0u;
        if ((word & 0xFFE08000u) == 0xCE000000u) {
            unsigned ra = (word >> 10) & 31u;
            if (ra != rd) {
                p->body[n++] = sosetta_a64_eor_v(rd, rn, rm);
                p->body[n++] = sosetta_a64_eor_v(rd, rd, ra);
                p->kind = 2; p->body_len = n; return 1;
            }
            if (rm != rd) {
                p->body[n++] = sosetta_a64_eor_v(rd, rn, ra);
                p->body[n++] = sosetta_a64_eor_v(rd, rd, rm);
                p->kind = 2; p->body_len = n; return 1;
            }
            if (rn != rd) {
                p->body[n++] = sosetta_a64_eor_v(rd, rm, ra);
                p->body[n++] = sosetta_a64_eor_v(rd, rd, rn);
                p->kind = 2; p->body_len = n; return 1;
            }
            p->kind = 1; p->body[0] = SOSETTA_A64_NOP; p->body_len = 1u; return 1;
        }
        if ((word & 0xFFE08000u) == 0xCE200000u) {
            unsigned ra = (word >> 10) & 31u;
            if (rd != rn) {
                p->body[n++] = sosetta_a64_bic_v(rd, rm, ra);
                p->body[n++] = sosetta_a64_eor_v(rd, rd, rn);
                p->kind = 2; p->body_len = n; return 1;
            }
            unsigned sc[1];
            uint32_t used = (1u << rd) | (1u << rn) | (1u << rm) | (1u << ra);
            if (!sosetta_jit_pick_scratch(VEC_SCR, 4u, used, sc, 1u)) return 0;
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_str_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_bic_v(sc[0], rm, ra);
            p->body[n++] = sosetta_a64_eor_v(rd, rn, sc[0]);
            p->body[n++] = sosetta_a64_ldr_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n; return 1;
        }
        if ((word & 0xFFE0FC00u) == 0xCE608C00u) {
            if (rd != rn && rd != rm) {
                p->body[n++] = sosetta_a64_shl_2d(rd, rm, 1u);
                p->body[n++] = sosetta_a64_sri_2d(rd, rm, 63u);
                p->body[n++] = sosetta_a64_eor_v(rd, rd, rn);
                p->kind = 2; p->body_len = n; return 1;
            }
            unsigned sc[1];
            uint32_t used = (1u << rd) | (1u << rn) | (1u << rm);
            if (!sosetta_jit_pick_scratch(VEC_SCR, 4u, used, sc, 1u)) return 0;
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_str_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_shl_2d(sc[0], rm, 1u);
            p->body[n++] = sosetta_a64_sri_2d(sc[0], rm, 63u);
            p->body[n++] = sosetta_a64_eor_v(rd, rn, sc[0]);
            p->body[n++] = sosetta_a64_ldr_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n; return 1;
        }
        if ((word & 0xFFE00000u) == 0xCE800000u) {
            unsigned rot = (word >> 10) & 63u;
            if (rot == 0u || rn == rm) {
                p->kind = 1; p->body[0] = sosetta_a64_eor_v(rd, rn, rm); p->body_len = 1u;
                return 1;
            }
            if (rd != rn && rd != rm) {
                p->body[n++] = sosetta_a64_eor_v(rn, rn, rm);
                p->body[n++] = sosetta_a64_shl_2d(rd, rn, 64u - rot);
                p->body[n++] = sosetta_a64_sri_2d(rd, rn, rot);
                p->body[n++] = sosetta_a64_eor_v(rn, rn, rm);
                p->kind = 2; p->body_len = n; return 1;
            }
            unsigned sc[1];
            uint32_t used = (1u << rd) | (1u << rn) | (1u << rm);
            if (!sosetta_jit_pick_scratch(VEC_SCR, 4u, used, sc, 1u)) return 0;
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
            p->body[n++] = sosetta_a64_str_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_eor_v(sc[0], rn, rm);
            p->body[n++] = sosetta_a64_shl_2d(rd, sc[0], 64u - rot);
            p->body[n++] = sosetta_a64_sri_2d(rd, sc[0], rot);
            p->body[n++] = sosetta_a64_ldr_q_sp(sc[0], SOSETTA_JIT_VECTOR_SLOT);
            p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
            p->kind = 2; p->body_len = n; return 1;
        }
    }

    /* 6. FEAT_SB: SB -> DSB SY; ISB */
    if ((policy & SOSETTA_RT_FEAT_SB) && word == 0xD50330FFu) {
        p->kind = 2;
        p->body[0] = SOSETTA_A64_DSB_SY;
        p->body[1] = SOSETTA_A64_ISB;
        p->body_len = 2u;
        return 1;
    }

    /* 7. FEAT_ECV: MRS Xt, CNTVCTSS_EL0 / CNTPCTSS_EL0 */
    if ((policy & SOSETTA_RT_FEAT_ECV) && (word & 0xFFFFFFE0u) == 0xD53BE0C0u) {
        p->kind = 2;
        p->body[0] = SOSETTA_A64_ISB;
        p->body[1] = SOSETTA_A64_MRS_CNTVCT(word & 31u);
        p->body_len = 2u;
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_ECV) && (word & 0xFFFFFFE0u) == 0xD53BE0A0u) {
        p->kind = 2;
        p->body[0] = SOSETTA_A64_ISB;
        p->body[1] = SOSETTA_A64_MRS_CNTPCT(word & 31u);
        p->body_len = 2u;
        return 1;
    }

    /* FEAT_FRINTTS. These words run in the guest at EL0. The planner
     * itself stays integer-only, including when built for an EL1 caller.
     * Keep in sync with scalar_frintts and vector_frintts in sosetta-core. */
    if ((policy & SOSETTA_RT_FEAT_FRINTTS) && (word & 0xFFBE7C00u) == 0x1E284000u) {
        unsigned rn = (word >> 5) & 31u, rd = word & 31u;
        unsigned d = (word >> 22) & 1u, wide = (word >> 16) & 1u, cur = (word >> 15) & 1u;
        unsigned n = 0u;
        uint32_t *b = p->body;
        b[n++] = 0xF8160FF0u; /* str x16,[sp,#-160]! */
        if (d && !wide && cur) {
            /* Quiet rounding first. Raise IXC only for a valid result,
             * including the exact negative endpoint. */
            unsigned sc[1];
            if (!sosetta_jit_pick_scratch(VEC_SCR, 4u, (1u << rn) | (1u << rd), sc, 1u)) return 0;
            unsigned t = sc[0];
            b[n++] = 0x3D8007E0u | t;
            b[n++] = 0x1E67C000u | (rn << 5) | t;
            b[n++] = 0x1E78001Fu | (t << 5);
            b[n++] = 0x9E660010u | (t << 5);
            b[n++] = 0xD374FA10u;
            b[n++] = 0x51107A10u;
            b[n++] = 0x37F800B0u; /* tbnz w16,#31,valid */
            b[n++] = 0x9E660010u | (t << 5);
            b[n++] = 0xD2420610u;
            b[n++] = 0xD24B0E10u;
            b[n++] = 0xB5000070u; /* cbnz x16,invalid */
            b[n++] = 0x1E674000u | (rn << 5) | rd;
            b[n++] = 0x14000003u;
            b[n++] = 0xD2F83C10u;
            b[n++] = 0x9E670200u | rd;
            b[n++] = 0x3DC007E0u | t;
        } else {
            uint32_t transfer = (d << 22) | (d << 31);
            b[n++] = 0x1E38001Fu | (wide << 31) | (d << 22) | (rn << 5);
            b[n++] = (cur ? 0x1E27C000u : 0x1E25C000u) | (d << 22) | (rn << 5) | rd;
            b[n++] = 0x1E260010u | transfer | (rd << 5);
            b[n++] = d ? 0xD374FA10u : 0x53177A10u;
            b[n++] = (d ? 0x51107A10u : 0x51027A10u) | (wide << 15);
            b[n++] = 0x37F80070u;
            b[n++] = d ? (0xD2F83C10u | (wide << 14)) : (0x52B9E010u | (wide << 17));
            b[n++] = 0x1E270200u | transfer | rd;
        }
        b[n++] = 0xF84A07F0u;
        p->kind = 2;
        p->body_len = n;
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_FRINTTS) && (word & 0x9FBFEC00u) == 0x0E21E800u) {
        unsigned rn = (word >> 5) & 31u, rd = word & 31u;
        unsigned size = word & 0x00400000u, shape = word & 0x40400000u;
        unsigned wide = (word >> 12) & 1u, cur = (word >> 29) & 1u;
        int boundary = size && !wide && cur;
        unsigned sc[2], n = 0u;
        if (shape == 0x00400000u) return 0; /* unallocated .1d */
        if (!sosetta_jit_pick_scratch(VEC_SCR, 4u, (1u << rn) | (1u << rd), sc, 2u)) return 0;
        unsigned t = sc[0], m = sc[1], pair = (m << 10) | t;
        uint32_t *b = p->body;
        b[n++] = 0xADBB03E0u | pair;
        /* Generate IOC/IXC at the requested integer width. */
        if (size && !wide) {
            unsigned src = boundary ? t : rn;
            if (boundary) b[n++] = 0x6EE19800u | (rn << 5) | t;
            b[n++] = 0x1E78001Fu | (src << 5);
            b[n++] = 0x5E180400u | (src << 5) | m;
            b[n++] = 0x1E78001Fu | (m << 5);
        } else if (!size && wide) {
            for (unsigned half = 0; half <= (shape >> 30); ++half) {
                b[n++] = 0x0E617800u | (half << 30) | (rn << 5) | t;
                b[n++] = 0x4EE1B800u | (t << 5) | t;
            }
        } else {
            b[n++] = 0x0EA1B800u | shape | (rn << 5) | t;
        }
        if (boundary) {
            /* Distinguish +2^31 from -2^31 by adding one for positive lanes. */
            b[n++] = 0x4EE0C800u | (t << 5) | m;
            b[n++] = 0x4F415400u | (t << 5) | t;
            b[n++] = 0x6EE08400u | (m << 16) | (t << 5) | t;
        } else {
            b[n++] = (cur ? 0x2EA19800u : 0x0EA19800u) | shape | (rn << 5) | rd;
            b[n++] = (size ? 0x4F415400u : 0x4F215400u) | (rd << 5) | t;
        }
        if (size) {
            b[n++] = (wide ? 0x4F0424E0u : 0x4F042460u) | m;
            b[n++] = 0x4F061400u | m;
            b[n++] = 0x4F705400u | (m << 5) | m;
        } else {
            b[n++] = (wide ? 0x4F0567C0u : 0x4F0467C0u) | m;
        }
        b[n++] = (boundary ? 0x6EA03400u : 0x6EA03C00u) | size | (m << 16) | (t << 5) | t;
        if (boundary) {
            b[n++] = 0x4E601C00u | (t << 16) | (rn << 5) | rd;
            b[n++] = 0x6E619800u | (rd << 5) | rd;
        }
        b[n++] = 0x4F3F0400u | size | (m << 5) | m;
        b[n++] = 0x6EA01C00u | (t << 16) | (m << 5) | rd;
        b[n++] = 0xACC503E0u | pair;
        p->kind = 2;
        p->body_len = n;
        return 1;
    }

    /* FEAT_FCMA. Match fcma_mnemonic and fcma in sosetta-core. The planner
     * uses integer instructions only. The emitted FADD/FMLA runs at EL0. */
    if ((policy & SOSETTA_RT_FEAT_FCMA) &&
        ((word & 0xBF20EC00u) == 0x2E00E400u || (word & 0xBF20E400u) == 0x2E00C400u ||
         (word & 0xBF009400u) == 0x2F001000u)) {
        static const unsigned FCMA_SCR[5] = { 31u, 30u, 29u, 28u, 27u };
        unsigned q = word & (1u << 30), sz = (word >> 22) & 3u;
        unsigned rd = word & 31u, rn = (word >> 5) & 31u, rm = (word >> 16) & 31u;
        unsigned h = (word >> 11) & 1u, l = (word >> 21) & 1u;
        int indexed = (word & (1u << 24)) != 0u;
        int add = (word & 0xBF20EC00u) == 0x2E00E400u;
        if (indexed) {
            if (!((sz == 1u && (q || !h)) || (sz == 2u && q && !l))) return 0;
        } else if (sz == 0u || (sz == 3u && !q)) {
            return 0;
        }
        unsigned rot = add ? (1u | ((word >> 11) & 2u)) : ((word >> (indexed ? 13u : 11u)) & 3u);
        unsigned sc[2], n = 0u, rhs = rm;
        uint32_t used = (1u << rd) | (1u << rn) | (1u << rm);
        if (!sosetta_jit_pick_scratch(FCMA_SCR, 5u, used, sc, 2u)) return 0;
        unsigned t = sc[0], s = sc[1], pair = (s << 10) | t;
        uint32_t *b = p->body;
        int single = add || (!indexed && rot == 0u);
        unsigned reg = add ? t : s;
        b[n++] = single ? (0x3C960FE0u | reg) : (0xADBB03E0u | pair);
        if (indexed) {
            /* Duplicate the selected complex pair before rotating. */
            unsigned lane = (sz == 1u ? (4u | (l << 3)) : 8u) | (h << 4);
            b[n++] = 0x4E000400u | (lane << 16) | (rm << 5) | t;
            rhs = t;
        }
        uint32_t neg = sz == 1u ? 0x6EF8F800u : sz == 2u ? 0x6EA0F800u : 0x6EE0F800u;
        if (rot & 1u) {
            /* FCADD interleaves (-b,-a) with (a,b). FCMLA can compute
             * (-a,-b) and (b,a) independently and use the other TRN lane. */
            unsigned v = add ? t : s, swap_src = add ? t : rhs, other = add ? rhs : t;
            uint32_t swap = sz == 1u ? 0x6E600800u : sz == 2u ? 0x4EA00800u : (0x6E004000u | (swap_src << 16));
            unsigned lo = rot == 1u ? v : other, hi = rot == 1u ? other : v;
            uint32_t trn = ((rot == 1u) == add) ? 0x4E002800u : 0x4E006800u;
            b[n++] = neg | (rhs << 5) | v;
            b[n++] = swap | (swap_src << 5) | t;
            b[n++] = trn | (sz << 22) | (hi << 16) | (lo << 5) | t;
            rhs = t;
        } else if (rot == 2u) {
            b[n++] = neg | (rhs << 5) | t;
            rhs = t;
        }
        uint32_t fp = sz == 1u ? 0x0E400C00u : sz == 2u ? 0x0E20CC00u : 0x0E60CC00u;
        if (add) {
            b[n++] = (fp + 0x800u) | q | (rhs << 16) | (rn << 5) | rd;
        } else {
            /* TRN1/2 duplicates the selected component of the left operand. */
            b[n++] = 0x4E002800u | (sz << 22) | (rn << 16) | ((rot & 1u) << 14) | (rn << 5) | s;
            b[n++] = fp | q | (rhs << 16) | (s << 5) | rd;
        }
        b[n++] = single ? (0x3CCA07E0u | reg) : (0xACC503E0u | pair);
        p->kind = 2;
        p->body_len = n;
        return 1;
    }

    /* 8. FEAT_CSSC: CTZ, CNT, ABS, SMAX/UMAX/SMIN/UMIN (reg & imm), NZCV-preserving, zero-FP */
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (word & 0x7FFFFC00u) == 0x5AC01800u) {
        unsigned sf = word >> 31, rn = (word >> 5) & 31u, rd = word & 31u;
        if (rd == 31u) {
            p->kind = 1; p->body[0] = SOSETTA_A64_NOP; p->body_len = 1u;
            return 1;
        }
        p->kind = 2;
        p->body[0] = sosetta_a64_rbit(sf, rd, rn);
        p->body[1] = sosetta_a64_clz(sf, rd, rd);
        p->body_len = 2u;
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (word & 0x7FFFFC00u) == 0x5AC01C00u) {
        unsigned sf = word >> 31, rn = (word >> 5) & 31u, rd = word & 31u;
        if (rd == 31u || rn == 31u) {
            p->kind = 1;
            p->body[0] = (rd == 31u) ? SOSETTA_A64_NOP : sosetta_a64_mov_reg(rd, 31u, sf);
            p->body_len = 1u;
            return 1;
        }
        /* Match scalar_cnt in sosetta-core. Use one saved GPR, no SIMD or NZCV. */
        unsigned sc[1], n = 0u;
        if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, (1u << rd) | (1u << rn), sc, 1u)) return 0;
        unsigned s = sc[0];
        uint32_t width = sf << 31;
        uint32_t dst = (rd << 5) | rd;
        uint32_t add_self = width | 0x0B400000u | (rd << 16) | dst;
        p->kind = 2;
        p->body[n++] = sosetta_a64_str_sp_pre(s, -(int)SOSETTA_JIT_FRAME);
        p->body[n++] = width | 0x1201F000u | (rn << 5) | s; /* AND #0xAA... */
        p->body[n++] = width | 0x4B400400u | (s << 16) | (rn << 5) | rd; /* SUB LSR #1 */
        p->body[n++] = width | 0x1202E400u | (rd << 5) | s; /* AND #0xCC... */
        p->body[n++] = width | 0x1200E400u | dst; /* AND #0x33... */
        p->body[n++] = width | 0x0B400800u | (s << 16) | dst; /* ADD LSR #2 */
        p->body[n++] = add_self | (4u << 10);
        p->body[n++] = width | 0x1200CC00u | dst; /* AND #0x0F... */
        p->body[n++] = add_self | (8u << 10);
        p->body[n++] = add_self | (16u << 10);
        if (sf) p->body[n++] = add_self | (32u << 10);
        p->body[n++] = (sf ? 0x92401800u : 0x12001800u) | dst; /* AND #127 */
        p->body[n++] = sosetta_a64_ldr_sp_post(s, (int)SOSETTA_JIT_FRAME);
        p->body_len = n;
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (word & 0x7FFFFC00u) == 0x5AC02000u) {
        unsigned sf = word >> 31, rn = (word >> 5) & 31u, rd = word & 31u;
        if (rd == 31u || rn == 31u) {
            p->kind = 1;
            p->body[0] = (rd == 31u) ? SOSETTA_A64_NOP : sosetta_a64_mov_reg(rd, 31u, sf);
            p->body_len = 1u;
            return 1;
        }
        p->kind = 2;
        p->body[0] = sosetta_a64_mov_reg(rd, rn, sf);
        p->body[1] = sosetta_a64_tbz(rd, sf ? 63u : 31u, 2, 0u);
        p->body[2] = sosetta_a64_neg_sf(rd, rd, sf);
        p->body_len = 3u;
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (word & 0x7FE0F000u) == 0x1AC06000u) {
        static const unsigned COND_MAP[4] = {
            SOSETTA_CC_GT, SOSETTA_CC_HI, SOSETTA_CC_LT, SOSETTA_CC_CC
        };
        unsigned sf = word >> 31, rm = (word >> 16) & 31u, op = (word >> 10) & 3u;
        unsigned rn = (word >> 5) & 31u, rd = word & 31u;
        if (rd == 31u) {
            p->kind = 1; p->body[0] = SOSETTA_A64_NOP; p->body_len = 1u;
            return 1;
        }
        if (rn == rm) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, rn, sf); p->body_len = 1u;
            return 1;
        }
        if (op == 1u && rn == 31u) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, rm, sf); p->body_len = 1u;
            return 1;
        }
        if (op == 1u && rm == 31u) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, rn, sf); p->body_len = 1u;
            return 1;
        }
        if (op == 3u && (rn == 31u || rm == 31u)) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, 31u, sf); p->body_len = 1u;
            return 1;
        }
        unsigned sc[1];
        uint32_t used = (1u << rd) | (1u << rn) | (1u << rm);
        if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, used, sc, 1u)) return 0;
        unsigned n = 0u;
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
        p->body[n++] = sosetta_a64_str_sp(sc[0], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = SOSETTA_A64_MRS_NZCV(sc[0]);
        p->body[n++] = sosetta_a64_subs_reg(31u, rn, rm, sf);
        p->body[n++] = sosetta_a64_csel(rd, rn, rm, COND_MAP[op], sf);
        p->body[n++] = SOSETTA_A64_MSR_NZCV(sc[0]);
        p->body[n++] = sosetta_a64_ldr_sp(sc[0], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
        p->kind = 2; p->body_len = n;
        if (rd != 30u && rn != 30u && rm != 30u) {
            p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u;
        }
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (word & 0x7FF00000u) == 0x11C00000u) {
        static const unsigned COND_MAP[4] = {
            SOSETTA_CC_GT, SOSETTA_CC_HI, SOSETTA_CC_LT, SOSETTA_CC_CC
        };
        unsigned sf = word >> 31, op = (word >> 18) & 3u, imm8 = (word >> 10) & 0xFFu;
        unsigned rn = (word >> 5) & 31u, rd = word & 31u;
        if (rd == 31u) {
            p->kind = 1; p->body[0] = SOSETTA_A64_NOP; p->body_len = 1u;
            return 1;
        }
        if (op == 1u && imm8 == 0u) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, rn, sf); p->body_len = 1u;
            return 1;
        }
        if (op == 3u && imm8 == 0u) {
            p->kind = 1; p->body[0] = sosetta_a64_mov_reg(rd, 31u, sf); p->body_len = 1u;
            return 1;
        }
        if (rn == 31u) {
            int simm = (int)(int8_t)imm8;
            uint32_t insn;
            if (op == 0u) {
                insn = (simm > 0) ? sosetta_a64_movz(rd, (unsigned)simm, sf) : sosetta_a64_mov_reg(rd, 31u, sf);
            } else if (op == 1u) {
                insn = sosetta_a64_movz(rd, imm8, sf);
            } else if (op == 2u) {
                insn = (simm < 0) ? sosetta_a64_movn(rd, (unsigned)(-1 - simm), sf) : sosetta_a64_mov_reg(rd, 31u, sf);
            } else {
                insn = sosetta_a64_mov_reg(rd, 31u, sf);
            }
            p->kind = 1; p->body[0] = insn; p->body_len = 1u;
            return 1;
        }
        unsigned sc[2];
        uint32_t used = (1u << rd) | (1u << rn);
        if (!sosetta_jit_pick_scratch(GPR_SCR, 4u, used, sc, 2u)) return 0;
        uint32_t load_imm;
        if (op == 0u || op == 2u) {
            int simm = (int)(int8_t)imm8;
            load_imm = (simm < 0)
                ? sosetta_a64_movn(sc[1], (unsigned)(-1 - simm), sf)
                : sosetta_a64_movz(sc[1], (unsigned)simm, sf);
        } else {
            load_imm = sosetta_a64_movz(sc[1], imm8, sf);
        }
        unsigned n = 0u;
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, -(int)SOSETTA_JIT_FRAME);
        p->body[n++] = sosetta_a64_stp_sp(sc[0], sc[1], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = SOSETTA_A64_MRS_NZCV(sc[0]);
        p->body[n++] = load_imm;
        p->body[n++] = sosetta_a64_subs_reg(31u, rn, sc[1], sf);
        p->body[n++] = sosetta_a64_csel(rd, rn, sc[1], COND_MAP[op], sf);
        p->body[n++] = SOSETTA_A64_MSR_NZCV(sc[0]);
        p->body[n++] = sosetta_a64_ldp_sp(sc[0], sc[1], SOSETTA_JIT_PAIR_SLOT);
        p->body[n++] = sosetta_a64_add_imm(31u, 31u, (int)SOSETTA_JIT_FRAME);
        p->kind = 2; p->body_len = n;
        if (rd != 30u && rn != 30u) {
            p->can_share = 1; p->share_off = 1u; p->share_len = n - 2u;
        }
        return 1;
    }

    return 0;
}

/* Use all operand bits, even for instructions with identical low bytes.
 * Return a matching or vacant slot, or the table size on a full miss. */
static inline uint32_t sosetta_jit_helper_slot(const struct sosetta_jit_pool *pool, uint32_t word) {
#if SOSETTA_JIT_HELPER_SLOTS != 256u
#error "update helper index width with table size"
#endif
    uint32_t h = (word * 2654435761u) >> 24;
    for (uint32_t i = 0; i < SOSETTA_JIT_HELPER_SLOTS; i++) {
        uint32_t idx = (h + i) & (SOSETTA_JIT_HELPER_SLOTS - 1u);
        if (!pool->helpers[idx].helper_va || pool->helpers[idx].word == word) return idx;
    }
    return SOSETTA_JIT_HELPER_SLOTS;
}

static inline uint64_t sosetta_jit_find_helper(const struct sosetta_jit_pool *pool, uint32_t word) {
    uint32_t idx = sosetta_jit_helper_slot(pool, word);
    return idx < SOSETTA_JIT_HELPER_SLOTS ? pool->helpers[idx].helper_va : 0u;
}

static inline void sosetta_jit_store_helper(struct sosetta_jit_pool *pool, uint32_t word, uint64_t va) {
    uint32_t idx = sosetta_jit_helper_slot(pool, word);
    if (idx < SOSETTA_JIT_HELPER_SLOTS) {
        pool->helpers[idx].word = word;
        pool->helpers[idx].helper_va = va;
    }
}

/*
 * Main Tier 2 + Tier 1 trap handler entry point.
 *
 * If pool != NULL and the trapping PC can be lazily self-patched in real time,
 * writes the native lowering, synchronizes instruction caches in strict
 * publish order, and returns SOSETTA_JIT_PATCHED with st->pc unchanged (so
 * resuming immediately executes the patched native sequence).
 *
 * Otherwise delegates transparently to Tier 1 sosetta_rt_emulate().
 */
static inline void sosetta_jit_flush_icache_ops(const struct sosetta_rt_ops *ops,
                                                uint64_t start, size_t len) {
    if (len == 0u) return;
    if (ops && ops->flush_icache) {
        ops->flush_icache(ops->ctx, start, len);
        return;
    }
    sosetta_jit_flush_icache(start, len);
}

static inline int sosetta_jit_write_code_word(const struct sosetta_rt_ops *ops,
                                              uint64_t addr, uint32_t word) {
    if (ops && ops->write_mem) {
        return ops->write_mem(ops->ctx, addr, &word, sizeof word, 1);
    }
#if !defined(SOSETTA_RT_REQUIRE_MEM_OPS)
    *(volatile uint32_t *)(uintptr_t)addr = word;
    return 0;
#else
    (void)addr;
    (void)word;
    return -1;
#endif
}

#define SOSETTA_JIT_PATCH_INLINE 1u
#define SOSETTA_JIT_PATCH_ISLAND 2u
#define SOSETTA_JIT_PATCH_SHARED 3u

struct sosetta_jit_staged_site {
    uint64_t va;
    uint32_t word;
    uint32_t kind;
};

/*
 * Stage lowering bytes into pool->base without flushing icache or mutating
 * site_va yet. Returns:
 *   1 = staged (out_site filled)
 *   0 = no lowering
 *  -1 = pool full
 *  -2 = branch out of range
 */
static inline int sosetta_jit_stage_plan(struct sosetta_jit_pool *pool,
                                         uint64_t site_va,
                                         uint32_t word,
                                         const struct sosetta_jit_plan *plan,
                                         struct sosetta_jit_staged_site *out_site,
                                         uint32_t *helpers_emitted_out) {
    if (plan->kind == 1) {
        out_site->va = site_va;
        out_site->word = plan->body[0];
        out_site->kind = SOSETTA_JIT_PATCH_INLINE;
        return 1;
    }
    if (plan->kind == 2) {
        uint32_t slot = pool->share_helpers && plan->can_share
            ? sosetta_jit_helper_slot(pool, word) : SOSETTA_JIT_HELPER_SLOTS;
        if (slot < SOSETTA_JIT_HELPER_SLOTS) {
            uint64_t helper_va = pool->helpers[slot].helper_va;
            size_t need_helper = helper_va ? 0u : ((size_t)(plan->share_len + 1u) * 4u);
            size_t need_tramp = 16u; /* 4 words */
            if (need_helper + need_tramp <= pool->capacity &&
                pool->used <= pool->capacity - (need_helper + need_tramp)) {
                uint64_t cursor_va = (uint64_t)(uintptr_t)(pool->base + pool->used);
                uint64_t new_helper_va = helper_va ? helper_va : cursor_va;
                uint64_t tramp_va = helper_va ? cursor_va : (cursor_va + need_helper);
                uint32_t site_b = 0, bl_helper = 0, back_b = 0;
                if (sosetta_a64_branch(site_va, tramp_va, 0, &site_b) &&
                    sosetta_a64_branch(tramp_va + 4u, new_helper_va, 1, &bl_helper) &&
                    sosetta_a64_branch(tramp_va + 12u, site_va + 4u, 0, &back_b)) {
                    if (!helper_va) {
                        uint32_t *hp = (uint32_t *)(uintptr_t)new_helper_va;
                        for (unsigned i = 0; i < plan->share_len; i++) {
                            hp[i] = plan->body[plan->share_off + i];
                        }
                        hp[plan->share_len] = SOSETTA_A64_RET;
                        pool->helpers[slot].word = word;
                        pool->helpers[slot].helper_va = new_helper_va;
                        pool->stats.helpers_emitted++;
                        if (helpers_emitted_out) (*helpers_emitted_out)++;
                    }
                    uint32_t *tp = (uint32_t *)(uintptr_t)tramp_va;
                    tp[0] = sosetta_a64_str_sp_pre(30u, -(int)SOSETTA_JIT_FRAME);
                    tp[1] = bl_helper;
                    tp[2] = sosetta_a64_ldr_sp_post(30u, (int)SOSETTA_JIT_FRAME);
                    tp[3] = back_b;
                    pool->used += need_helper + need_tramp;
                    out_site->va = site_va;
                    out_site->word = site_b;
                    out_site->kind = SOSETTA_JIT_PATCH_SHARED;
                    return 1;
                }
                return -2;
            }
            return -1;
        } else {
            size_t need = (size_t)(plan->body_len + 1u) * 4u;
            if (need <= pool->capacity && pool->used <= pool->capacity - need) {
                uint64_t isl_va = (uint64_t)(uintptr_t)(pool->base + pool->used);
                uint32_t site_b = 0, back_b = 0;
                if (sosetta_a64_branch(site_va, isl_va, 0, &site_b) &&
                    sosetta_a64_branch(isl_va + (uint64_t)plan->body_len * 4u, site_va + 4u, 0, &back_b)) {
                    uint32_t *ip = (uint32_t *)(uintptr_t)isl_va;
                    for (unsigned i = 0; i < plan->body_len; i++) ip[i] = plan->body[i];
                    ip[plan->body_len] = back_b;
                    pool->used += need;
                    out_site->va = site_va;
                    out_site->word = site_b;
                    out_site->kind = SOSETTA_JIT_PATCH_ISLAND;
                    return 1;
                }
                return -2;
            }
            return -1;
        }
    }
    return 0;
}

/*
 * Pre-emit the hottest shared-helper stubs (FlagM, FlagM2, JSCVT, CSSC MIN/MAX)
 * up front into pool->base with deterministic layout and a single batched cache
 * flush. Matches Rust `sosetta_rt::jit::PREWARM_HELPER_WORDS` word-for-word.
 */
static inline size_t sosetta_jit_prewarm_helpers(struct sosetta_jit_pool *pool,
                                                 const struct sosetta_rt_ops *ops) {
    static const uint32_t PREWARM_WORDS[27] = {
        /* FEAT_FlagM / FEAT_FlagM2 */
        0xD500401Fu, /* cfinv */
        0xD500405Fu, /* axflag */
        0xD500403Fu, /* xaflag */
        0x3A00080Du, /* setf8  w0 */
        0x3A00480Du, /* setf16 w0 */
        0x3A00090Du, /* setf8  w8 */
        0x3A00490Du, /* setf16 w8 */
        /* FEAT_JSCVT */
        0x1E7E0000u, /* fjcvtzs w0, d0 */
        0x1E7E0001u, /* fjcvtzs w1, d0 */
        0x1E7E0008u, /* fjcvtzs w8, d0 */
        0x1E7E0009u, /* fjcvtzs w9, d0 */
        0x1E7E0020u, /* fjcvtzs w0, d1 */
        0x1E7E0108u, /* fjcvtzs w8, d8 */
        /* FEAT_CSSC SMAX/SMIN/UMAX/UMIN */
        0x9AC16000u, /* smax x0, x0, x1 */
        0x9AC16800u, /* smin x0, x0, x1 */
        0x9AC16400u, /* umax x0, x0, x1 */
        0x9AC16C00u, /* umin x0, x0, x1 */
        0x1AC16000u, /* smax w0, w0, w1 */
        0x1AC16800u, /* smin w0, w0, w1 */
        0x1AC16400u, /* umax w0, w0, w1 */
        0x1AC16C00u, /* umin w0, w0, w1 */
        0x9AC26020u, /* smax x0, x1, x2 */
        0x9AC26820u, /* smin x0, x1, x2 */
        0x9AC26420u, /* umax x0, x1, x2 */
        0x9AC26C20u, /* umin x0, x1, x2 */
        0x91C00000u, /* smax x0, x0, #0 */
        0x91C80000u  /* smin x0, x0, #0 */
    };

    if (!pool || !pool->base || !pool->share_helpers || pool->capacity < 4u) {
        return 0u;
    }
    size_t start_used = pool->used;
    size_t emitted = 0u;
    for (size_t i = 0; i < sizeof(PREWARM_WORDS) / sizeof(PREWARM_WORDS[0]); i++) {
        uint32_t word = PREWARM_WORDS[i];
        uint32_t slot = sosetta_jit_helper_slot(pool, word);
        if (slot == SOSETTA_JIT_HELPER_SLOTS) break;
        if (pool->helpers[slot].helper_va != 0u) {
            continue;
        }
        struct sosetta_jit_plan plan;
        if (!sosetta_jit_build_plan(word, SOSETTA_RT_FEAT_ALL, &plan) ||
            plan.kind != 2 || !plan.can_share) {
            continue;
        }
        size_t need = (size_t)(plan.share_len + 1u) * 4u;
        if (need > pool->capacity || pool->used > pool->capacity - need) {
            break;
        }
        uint64_t helper_va = (uint64_t)(uintptr_t)(pool->base + pool->used);
        uint32_t *hp = (uint32_t *)(uintptr_t)helper_va;
        for (unsigned j = 0; j < plan.share_len; j++) {
            hp[j] = plan.body[plan.share_off + j];
        }
        hp[plan.share_len] = SOSETTA_A64_RET;
        pool->helpers[slot].word = word;
        pool->helpers[slot].helper_va = helper_va;
        pool->used += need;
        pool->stats.helpers_emitted++;
        emitted++;
    }
    if (pool->used > start_used) {
        uint64_t start_va = (uint64_t)(uintptr_t)(pool->base + start_used);
        sosetta_jit_flush_icache_ops(ops, start_va, pool->used - start_used);
    }
    return emitted;
}

#define SOSETTA_JIT_WARMUP_CHUNK_WORDS 64u
#define SOSETTA_JIT_WARMUP_EXCL_HALO   16u
#define SOSETTA_JIT_WARMUP_BATCH_CAP   128u
#define SOSETTA_JIT_WARMUP_BITSET_U64S 64u

static inline void sosetta_jit_bit_set(uint64_t bits[SOSETTA_JIT_WARMUP_BITSET_U64S], size_t idx) {
    if ((idx >> 6) < SOSETTA_JIT_WARMUP_BITSET_U64S) {
        bits[idx >> 6] |= (1ULL << (idx & 63u));
    }
}

static inline void sosetta_jit_bit_clear(uint64_t bits[SOSETTA_JIT_WARMUP_BITSET_U64S], size_t idx) {
    if ((idx >> 6) < SOSETTA_JIT_WARMUP_BITSET_U64S) {
        bits[idx >> 6] &= ~(1ULL << (idx & 63u));
    }
}

static inline int sosetta_jit_bit_get(const uint64_t bits[SOSETTA_JIT_WARMUP_BITSET_U64S], size_t idx) {
    if ((idx >> 6) >= SOSETTA_JIT_WARMUP_BITSET_U64S) return 0;
    return (int)((bits[idx >> 6] >> (idx & 63u)) & 1ULL);
}

static inline void sosetta_jit_enqueue_va(
    uint64_t va,
    uint64_t scan_lo,
    uint64_t scan_hi,
    size_t total_words,
    const uint64_t visited[SOSETTA_JIT_WARMUP_BITSET_U64S],
    const uint64_t literal_data[SOSETTA_JIT_WARMUP_BITSET_U64S],
    uint64_t frontier[SOSETTA_JIT_WARMUP_BITSET_U64S]) {
    if ((va & 3ULL) == 0ULL && va >= scan_lo && va < scan_hi) {
        size_t tidx = (size_t)((va - scan_lo) / 4ULL);
        if (tidx < total_words &&
            !sosetta_jit_bit_get(visited, tidx) &&
            !sosetta_jit_bit_get(literal_data, tidx)) {
            sosetta_jit_bit_set(frontier, tidx);
        }
    }
}

/*
 * Self-proving intra-page forward CFG reachability + literal-pool exclusion
 * starting strictly from fault_va (mirrors Rust compute_reachable_code_bits).
 */
static inline int sosetta_jit_compute_reachable_code_bits(
    uint64_t scan_lo,
    uint64_t scan_hi,
    uint64_t fault_va,
    const struct sosetta_rt_ops *ops,
    uint64_t visited[SOSETTA_JIT_WARMUP_BITSET_U64S],
    uint64_t literal_data[SOSETTA_JIT_WARMUP_BITSET_U64S]) {
    size_t total_words = (size_t)((scan_hi - scan_lo) / 4ULL);
    if (total_words == 0u || fault_va < scan_lo || fault_va + 4ULL > scan_hi) {
        return 0;
    }
    uint64_t frontier[SOSETTA_JIT_WARMUP_BITSET_U64S] = {0};
    sosetta_jit_bit_set(frontier, (size_t)((fault_va - scan_lo) / 4ULL));

    size_t linear = total_words;
    size_t cache_chunk = ~(size_t)0u;
    uint32_t cache_words[SOSETTA_JIT_WARMUP_CHUNK_WORDS];

    for (;;) {
        size_t idx = linear;
        linear = total_words;
        if (idx >= total_words) {
            for (size_t b = 0u; b < SOSETTA_JIT_WARMUP_BITSET_U64S; b++) {
                if (frontier[b] != 0ULL) {
                    unsigned tz = (unsigned)__builtin_ctzll(frontier[b]);
                    frontier[b] &= frontier[b] - 1ULL;
                    idx = (b << 6) | (size_t)tz;
                    break;
                }
            }
            if (idx >= total_words) break;
        }
        if (idx >= total_words ||
            sosetta_jit_bit_get(visited, idx) ||
            sosetta_jit_bit_get(literal_data, idx)) {
            continue;
        }
        sosetta_jit_bit_set(visited, idx);

        size_t chunk_id = idx / SOSETTA_JIT_WARMUP_CHUNK_WORDS;
        if (chunk_id != cache_chunk) {
            size_t start_word = chunk_id * SOSETTA_JIT_WARMUP_CHUNK_WORDS;
            size_t count = total_words - start_word;
            if (count > SOSETTA_JIT_WARMUP_CHUNK_WORDS) count = SOSETTA_JIT_WARMUP_CHUNK_WORDS;
            uint64_t chunk_va = scan_lo + (uint64_t)start_word * 4ULL;
            if (sosetta_rt_read_mem(ops, chunk_va, cache_words, count * 4u, 0) != 0) {
                return SOSETTA_JIT_MEM_FAULT;
            }
            cache_chunk = chunk_id;
        }
        uint32_t word = cache_words[idx % SOSETTA_JIT_WARMUP_CHUNK_WORDS];
        uint64_t va = scan_lo + (uint64_t)idx * 4ULL;

        /* Mark intra-page PC-relative literal loads (LDR Wt/Xt/LDRSW/PRFM/St/Dt/Qt) as DATA */
        if ((word & 0x3B000000u) == 0x18000000u) {
            unsigned opc = (word >> 30) & 3u;
            unsigned v_bit = (word >> 26) & 1u;
            if (!(v_bit == 1u && opc == 3u)) {
                int64_t imm19 = (int64_t)((word >> 5) & 0x7FFFFu);
                if (imm19 & 0x40000LL) imm19 -= 0x80000LL;
                uint64_t lit_va = va + (uint64_t)(imm19 * 4LL);
                uint64_t lit_words = ((v_bit == 0u && opc == 1u) || (v_bit == 1u && opc == 1u)) ? 2ULL
                                   : (v_bit == 1u && opc == 2u) ? 4ULL : 1ULL;
                for (uint64_t k = 0ULL; k < lit_words; k++) {
                    uint64_t target = lit_va + k * 4ULL;
                    if (target >= scan_lo && target < scan_hi) {
                        size_t lit_idx = (size_t)((target - scan_lo) / 4ULL);
                        sosetta_jit_bit_set(literal_data, lit_idx);
                        sosetta_jit_bit_clear(frontier, lit_idx);
                    }
                }
            }
        }

        /* Conservative: do not fall through SVC */
        if ((word & 0xFFE0001Fu) == 0xD4000001u) {
            continue;
        }

        /* Mirror sosetta_core::decode::decode_flow */
        /* B imm26 */
        if ((word & 0xFC000000u) == 0x14000000u) {
            int64_t imm = (int64_t)(word & 0x03FFFFFFu);
            if (imm & 0x02000000LL) imm -= 0x04000000LL;
            sosetta_jit_enqueue_va(va + (uint64_t)(imm * 4LL), scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            continue;
        }
        /* BL imm26: target is code; do NOT fall through (noreturn safety) */
        if ((word & 0xFC000000u) == 0x94000000u) {
            int64_t imm = (int64_t)(word & 0x03FFFFFFu);
            if (imm & 0x02000000LL) imm -= 0x04000000LL;
            sosetta_jit_enqueue_va(va + (uint64_t)(imm * 4LL), scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            continue;
        }
        /* B.cond / BC.cond */
        if ((word & 0xFF000000u) == 0x54000000u && ((word & 0x10u) == 0u || (word & 0x0Fu) != 0x0Fu)) {
            int64_t imm = (int64_t)((word >> 5) & 0x7FFFFu);
            if (imm & 0x40000LL) imm -= 0x80000LL;
            sosetta_jit_enqueue_va(va + (uint64_t)(imm * 4LL), scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            sosetta_jit_enqueue_va(va + 4ULL, scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            continue;
        }
        /* CBZ / CBNZ */
        if ((word & 0x7E000000u) == 0x34000000u) {
            int64_t imm = (int64_t)((word >> 5) & 0x7FFFFu);
            if (imm & 0x40000LL) imm -= 0x80000LL;
            sosetta_jit_enqueue_va(va + (uint64_t)(imm * 4LL), scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            sosetta_jit_enqueue_va(va + 4ULL, scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            continue;
        }
        /* TBZ / TBNZ */
        if ((word & 0x7E000000u) == 0x36000000u) {
            int64_t imm = (int64_t)((word >> 5) & 0x3FFFu);
            if (imm & 0x2000LL) imm -= 0x4000LL;
            sosetta_jit_enqueue_va(va + (uint64_t)(imm * 4LL), scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            sosetta_jit_enqueue_va(va + 4ULL, scan_lo, scan_hi, total_words, visited, literal_data, frontier);
            continue;
        }
        /* ReturnOrStop / IndirectBranch / IndirectCall: do NOT fall through */
        if ((word & 0xFFFFFC1Fu) == 0xD65F0000u ||
            (word & 0xFFFFFBFFu) == 0xD65F0BFFu ||
            word == 0xD69F03E0u ||
            word == 0xD6BF03E0u ||
            (word & 0xFFFFFBFFu) == 0xD69F0BFFu ||
            (word & 0xFFE0001Fu) == 0xD4000002u ||
            (word & 0xFFE0001Fu) == 0xD4000003u ||
            (word & 0xFFE0001Fu) == 0xD4200000u ||
            (word & 0xFFE0001Fu) == 0xD4400000u ||
            (word & 0xFFE0001Fu) == 0xD4600000u ||
            (word & 0xFFFF0000u) == 0x00000000u ||
            (word & 0xFFFFFC1Fu) == 0xD63F0000u ||
            (word & 0xFFFFF81Fu) == 0xD63F081Fu ||
            (word & 0xFFFFF800u) == 0xD73F0800u ||
            (word & 0xFFFFFC1Fu) == 0xD61F0000u ||
            (word & 0xFFFFF81Fu) == 0xD61F081Fu ||
            (word & 0xFFFFF800u) == 0xD71F0800u) {
            continue;
        }
        /* The next word cannot be preceded by another unvisited address.
         * Still check visited and literal_data before reading it. */
        linear = idx + 1u;
    }

    for (size_t b = 0u; b < SOSETTA_JIT_WARMUP_BITSET_U64S; b++) {
        visited[b] &= ~literal_data[b];
    }
    return 0;
}

static inline void sosetta_jit_record_span(uint64_t *start, size_t *len,
                                           uint64_t seg_start, size_t seg_len) {
    if (seg_len == 0u) return;
    uint64_t seg_end = seg_start + (uint64_t)seg_len;
    if (*len == 0u) {
        *start = seg_start;
        *len = seg_len;
    } else {
        uint64_t cur_end = *start + (uint64_t)(*len);
        uint64_t new_start = seg_start < *start ? seg_start : *start;
        uint64_t new_end = seg_end > cur_end ? seg_end : cur_end;
        *start = new_start;
        *len = (size_t)(new_end - new_start);
    }
}

static inline int sosetta_jit_commit_warmup_batch(
    struct sosetta_jit_pool *pool,
    const struct sosetta_rt_ops *ops,
    size_t *batch_island_start_used,
    const struct sosetta_jit_staged_site *pending,
    size_t pending_len,
    const struct sosetta_jit_staged_site *fault_site,
    struct sosetta_jit_warmup_stats *stats) {
    if (pool->used > *batch_island_start_used) {
        uint64_t isl_va = (uint64_t)(uintptr_t)(pool->base + *batch_island_start_used);
        size_t isl_len = pool->used - *batch_island_start_used;
        sosetta_jit_flush_icache_ops(ops, isl_va, isl_len);
        sosetta_jit_record_span(&stats->island_flush_start, &stats->island_flush_len, isl_va, isl_len);
        *batch_island_start_used = pool->used;
    }

    uint64_t code_min = ~0ULL;
    uint64_t code_max = 0ULL;

    for (size_t i = 0; i < pending_len; i++) {
        if (sosetta_jit_write_code_word(ops, pending[i].va, pending[i].word) != 0) {
            if (code_max > code_min) {
                size_t clen = (size_t)(code_max - code_min);
                sosetta_jit_flush_icache_ops(ops, code_min, clen);
                sosetta_jit_record_span(&stats->code_flush_start, &stats->code_flush_len, code_min, clen);
            }
            return SOSETTA_JIT_MEM_FAULT;
        }
        if (pending[i].va < code_min) code_min = pending[i].va;
        if (pending[i].va + 4u > code_max) code_max = pending[i].va + 4u;
        stats->sites_patched++;
        if (pending[i].kind == SOSETTA_JIT_PATCH_INLINE) pool->stats.patched_inline++;
        else if (pending[i].kind == SOSETTA_JIT_PATCH_SHARED) pool->stats.patched_shared++;
        else pool->stats.patched_island++;
    }

    if (fault_site) {
        if (sosetta_jit_write_code_word(ops, fault_site->va, fault_site->word) != 0) {
            if (code_max > code_min) {
                size_t clen = (size_t)(code_max - code_min);
                sosetta_jit_flush_icache_ops(ops, code_min, clen);
                sosetta_jit_record_span(&stats->code_flush_start, &stats->code_flush_len, code_min, clen);
            }
            return SOSETTA_JIT_MEM_FAULT;
        }
        if (fault_site->va < code_min) code_min = fault_site->va;
        if (fault_site->va + 4u > code_max) code_max = fault_site->va + 4u;
        stats->sites_patched++;
        stats->fault_site_patched = 1u;
        if (fault_site->kind == SOSETTA_JIT_PATCH_INLINE) pool->stats.patched_inline++;
        else if (fault_site->kind == SOSETTA_JIT_PATCH_SHARED) pool->stats.patched_shared++;
        else pool->stats.patched_island++;
    }

    if (code_max > code_min) {
        size_t clen = (size_t)(code_max - code_min);
        sosetta_jit_flush_icache_ops(ops, code_min, clen);
        sosetta_jit_record_span(&stats->code_flush_start, &stats->code_flush_len, code_min, clen);
    }
    return 0;
}

static inline int sosetta_jit_warmup_page_policy(struct sosetta_jit_pool *pool,
                                                 uint64_t page_base_va,
                                                 size_t page_size,
                                                 uint64_t fault_va,
                                                 const struct sosetta_rt_ops *ops,
                                                 uint32_t policy,
                                                 struct sosetta_jit_warmup_stats *out_stats) {
    struct sosetta_jit_warmup_stats stats = {0};

    int valid_size = (page_size == 4096u || page_size == 16384u);
    int aligned_base = valid_size && ((page_base_va & ((uint64_t)page_size - 1ULL)) == 0ULL);
    if (!pool || !pool->base || !valid_size || !aligned_base ||
        page_base_va > (~0ULL - (uint64_t)page_size)) {
        if (out_stats) *out_stats = stats;
        return SOSETTA_JIT_MEM_FAULT;
    }
    uint64_t page_end = page_base_va + (uint64_t)page_size;
    if (fault_va != 0ULL && ((fault_va & 3ULL) != 0ULL || fault_va < page_base_va || fault_va >= page_end)) {
        if (out_stats) *out_stats = stats;
        return SOSETTA_JIT_MEM_FAULT;
    }
    if (pool->code_hi <= pool->code_lo) {
        if (out_stats) *out_stats = stats;
        return SOSETTA_JIT_UNHANDLED;
    }

    uint64_t raw_lo = page_base_va > pool->code_lo ? page_base_va : pool->code_lo;
    uint64_t scan_lo = (raw_lo <= (~0ULL - 3ULL)) ? ((raw_lo + 3ULL) & ~3ULL) : (~0ULL & ~3ULL);
    uint64_t raw_hi = page_end < pool->code_hi ? page_end : pool->code_hi;
    uint64_t scan_hi = raw_hi & ~3ULL;
    if (scan_lo >= scan_hi) {
        if (out_stats) *out_stats = stats;
        return SOSETTA_JIT_UNHANDLED;
    }

    int has_fault_in_window = (fault_va != 0ULL && fault_va >= scan_lo && fault_va + 4ULL <= scan_hi);
    int has_checker = (ops != NULL && ops->is_code_site != NULL);

    uint64_t proven_bits[SOSETTA_JIT_WARMUP_BITSET_U64S] = {0};
    uint64_t literal_bits[SOSETTA_JIT_WARMUP_BITSET_U64S] = {0};
    if (!has_checker) {
        if (!has_fault_in_window) {
            if (out_stats) *out_stats = stats;
            return SOSETTA_JIT_UNHANDLED;
        }
        int cfg_rc = sosetta_jit_compute_reachable_code_bits(
            scan_lo, scan_hi, fault_va, ops, proven_bits, literal_bits);
        if (cfg_rc != 0) {
            if (out_stats) *out_stats = stats;
            return cfg_rc;
        }
        for (size_t b = 0u; b < SOSETTA_JIT_WARMUP_BITSET_U64S; b++) {
            stats.sites_skipped_unproven += (uint32_t)__builtin_popcountll(literal_bits[b]);
        }
    }

    size_t batch_island_start_used = pool->used;
    struct sosetta_jit_staged_site pending[SOSETTA_JIT_WARMUP_BATCH_CAP];
    size_t pending_len = 0u;
    struct sosetta_jit_staged_site fault_staged = {0};
    int has_fault_staged = 0;
    int pool_full = 0;

    if (has_fault_in_window) {
        size_t fault_idx = (size_t)((fault_va - scan_lo) / 4ULL);
        int fault_allowed = has_checker
            ? (ops->is_code_site(ops->ctx, fault_va) != 0)
            : sosetta_jit_bit_get(proven_bits, fault_idx);
        if (!fault_allowed) {
            stats.sites_skipped_unproven++;
        } else {
            uint32_t word = 0;
            if (sosetta_rt_read_mem(ops, fault_va, &word, sizeof word, 0) != 0) {
                if (out_stats) *out_stats = stats;
                return SOSETTA_JIT_MEM_FAULT;
            }
            stats.words_scanned++;
            struct sosetta_jit_plan plan;
            if (sosetta_jit_build_plan(word, policy, &plan)) {
                if (sosetta_jit_near_exclusive(pool, fault_va, ops)) {
                    stats.sites_skipped_exclusive++;
                    pool->stats.rejected_exclusive++;
                } else {
                    int s = sosetta_jit_stage_plan(pool, fault_va, word, &plan, &fault_staged, &stats.helpers_emitted);
                    if (s == 1) {
                        has_fault_staged = 1;
                    } else if (s == -1) {
                        stats.sites_skipped_pool_full++;
                        pool->stats.rejected_pool_full++;
                        pool_full = 1;
                    } else if (s == -2) {
                        stats.sites_skipped_range++;
                        pool->stats.rejected_range++;
                    }
                }
            }
        }
    }

    uint32_t chunk_words_buf[SOSETTA_JIT_WARMUP_CHUNK_WORDS];
    uint8_t excl_flags[SOSETTA_JIT_WARMUP_CHUNK_WORDS + 2u * SOSETTA_JIT_WARMUP_EXCL_HALO];
    uint64_t chunk_lo = scan_lo;
    size_t chunk_idx = 0u;

    while (!pool_full && chunk_lo < scan_hi) {
        size_t rem_words = (size_t)((scan_hi - chunk_lo) / 4ULL);
        size_t chunk_words = rem_words < SOSETTA_JIT_WARMUP_CHUNK_WORDS
            ? rem_words : SOSETTA_JIT_WARMUP_CHUNK_WORDS;
        size_t chunk_len = chunk_words * 4u;

        uint64_t chunk_proven_mask = ~0ULL;
        if (!has_checker) {
            chunk_proven_mask = (chunk_idx < SOSETTA_JIT_WARMUP_BITSET_U64S) ? proven_bits[chunk_idx] : 0ULL;
            if (chunk_proven_mask == 0ULL) {
                chunk_lo += (uint64_t)chunk_len;
                chunk_idx++;
                continue;
            }
        }

        if (sosetta_rt_read_mem(ops, chunk_lo, chunk_words_buf, chunk_len, 0) != 0) {
            if (pool->used > batch_island_start_used) {
                uint64_t isl_va = (uint64_t)(uintptr_t)(pool->base + batch_island_start_used);
                sosetta_jit_flush_icache_ops(ops, isl_va, pool->used - batch_island_start_used);
            }
            if (out_stats) *out_stats = stats;
            return SOSETTA_JIT_MEM_FAULT;
        }

        int excl_ready = 0;
        size_t prefix_words = 0u;
        size_t suffix_words = 0u;

        for (size_t idx = 0; idx < chunk_words; idx++) {
            if (!has_checker && ((chunk_proven_mask >> idx) & 1ULL) == 0ULL) {
                continue;
            }
            uint64_t site_va = chunk_lo + (uint64_t)idx * 4ULL;
            if (has_fault_in_window && site_va == fault_va) {
                continue;
            }
            stats.words_scanned++;
            uint32_t word = chunk_words_buf[idx];
            uint32_t top = word >> 24;
            if (top != 0x19u && top != 0x59u && top != 0x99u && top != 0xD9u &&
                top != 0x1Eu && top != 0xD5u && top != 0xBAu && top != 0x3Au &&
                top != 0xCEu && top != 0x5Au && top != 0xDAu && top != 0x1Au &&
                top != 0x9Au && top != 0x11u && top != 0x91u) {
                continue;
            }
            if (top == 0xD5u && word != 0xD500401Fu && word != 0xD500403Fu &&
                word != 0xD500405Fu && word != 0xD50330FFu && (word & 0xFFFFFFE0u) != 0xD53BE0C0u) {
                continue;
            }
            if (has_checker && ops->is_code_site(ops->ctx, site_va) == 0) {
                stats.sites_skipped_unproven++;
                continue;
            }
            struct sosetta_jit_plan plan;
            if (!sosetta_jit_build_plan(word, policy, &plan)) {
                continue;
            }

            if (!excl_ready) {
                uint64_t ext_lo = (chunk_lo >= pool->code_lo + 64ULL) ? (chunk_lo - 64ULL) : pool->code_lo;
                uint64_t chunk_hi = chunk_lo + (uint64_t)chunk_len;
                uint64_t ext_hi = (chunk_hi + 64ULL <= pool->code_hi) ? (chunk_hi + 64ULL) : pool->code_hi;
                prefix_words = (size_t)((chunk_lo - ext_lo) / 4ULL);
                suffix_words = (size_t)((ext_hi - chunk_hi) / 4ULL);

                for (size_t p = 0; p < prefix_words; p++) {
                    uint32_t w = 0;
                    uint64_t a = ext_lo + (uint64_t)p * 4ULL;
                    excl_flags[p] = (sosetta_rt_read_mem(ops, a, &w, sizeof w, 0) == 0 &&
                                     sosetta_jit_is_exclusive_word(w)) ? 1u : 0u;
                }
                for (size_t c = 0; c < chunk_words; c++) {
                    excl_flags[prefix_words + c] = sosetta_jit_is_exclusive_word(chunk_words_buf[c]) ? 1u : 0u;
                }
                for (size_t s = 0; s < suffix_words; s++) {
                    uint32_t w = 0;
                    uint64_t a = chunk_hi + (uint64_t)s * 4ULL;
                    excl_flags[prefix_words + chunk_words + s] =
                        (sosetta_rt_read_mem(ops, a, &w, sizeof w, 0) == 0 &&
                         sosetta_jit_is_exclusive_word(w)) ? 1u : 0u;
                }
                excl_ready = 1;
            }

            size_t center = prefix_words + idx;
            size_t lo_idx = (center > SOSETTA_JIT_WARMUP_EXCL_HALO) ? (center - SOSETTA_JIT_WARMUP_EXCL_HALO) : 0u;
            size_t total = prefix_words + chunk_words + suffix_words;
            size_t hi_idx = (center + 1u + SOSETTA_JIT_WARMUP_EXCL_HALO < total)
                ? (center + 1u + SOSETTA_JIT_WARMUP_EXCL_HALO) : total;
            int saw_before = 0, saw_after = 0;
            for (size_t k = lo_idx; k < center; k++) {
                if (excl_flags[k]) { saw_before = 1; break; }
            }
            if (saw_before) {
                for (size_t k = center + 1u; k < hi_idx; k++) {
                    if (excl_flags[k]) { saw_after = 1; break; }
                }
            }
            if (saw_before && saw_after) {
                stats.sites_skipped_exclusive++;
                pool->stats.rejected_exclusive++;
                continue;
            }

            struct sosetta_jit_staged_site staged = {0};
            int s = sosetta_jit_stage_plan(pool, site_va, word, &plan, &staged, &stats.helpers_emitted);
            if (s == 1) {
                pending[pending_len++] = staged;
                if (pending_len == SOSETTA_JIT_WARMUP_BATCH_CAP) {
                    int rc = sosetta_jit_commit_warmup_batch(
                        pool, ops, &batch_island_start_used, pending, pending_len, NULL, &stats);
                    if (rc != 0) {
                        if (out_stats) *out_stats = stats;
                        return rc;
                    }
                    pending_len = 0u;
                }
            } else if (s == -1) {
                stats.sites_skipped_pool_full++;
                pool->stats.rejected_pool_full++;
                pool_full = 1;
                break;
            } else if (s == -2) {
                stats.sites_skipped_range++;
                pool->stats.rejected_range++;
            }
        }
        chunk_lo += (uint64_t)chunk_len;
        chunk_idx++;
    }

    if (pending_len > 0u || has_fault_staged) {
        int rc = sosetta_jit_commit_warmup_batch(
            pool, ops, &batch_island_start_used, pending, pending_len,
            has_fault_staged ? &fault_staged : NULL, &stats);
        if (rc != 0) {
            if (out_stats) *out_stats = stats;
            return rc;
        }
    }

    if (stats.sites_patched > 0u) {
        pool->stats.pages_warmed++;
        pool->stats.sites_batch_patched += (uint64_t)stats.sites_patched;
        uint32_t avoided = (stats.sites_patched >= stats.fault_site_patched)
            ? (stats.sites_patched - stats.fault_site_patched) : 0u;
        pool->stats.traps_avoided += (uint64_t)avoided;
    }

    if (out_stats) *out_stats = stats;
    return stats.sites_patched > 0u ? SOSETTA_JIT_PATCHED : SOSETTA_JIT_UNHANDLED;
}

static inline int sosetta_jit_warmup_page(struct sosetta_jit_pool *pool,
                                          uint64_t page_base_va,
                                          size_t page_size,
                                          uint64_t fault_va,
                                          const struct sosetta_rt_ops *ops,
                                          struct sosetta_jit_warmup_stats *out_stats) {
    return sosetta_jit_warmup_page_policy(
        pool, page_base_va, page_size, fault_va, ops, SOSETTA_RT_FEAT_ALL, out_stats);
}

static inline int sosetta_jit_handle_sigill(struct sosetta_jit_pool *pool,
                                            struct sosetta_rt_state *st,
                                            const struct sosetta_rt_ops *ops,
                                            uint32_t policy) {
    uint32_t word = 0;
    if (sosetta_rt_read_mem(ops, st->pc, &word, sizeof word, 0) != 0) {
        return SOSETTA_JIT_MEM_FAULT;
    }
    if (pool) {
        pool->stats.traps_total++;
    }

    int can_patch = (pool != NULL && pool->base != NULL && pool->code_hi > pool->code_lo &&
                     st->pc >= pool->code_lo && st->pc <= pool->code_hi && pool->code_hi - st->pc >= 4u);

    if (can_patch) {
        if (sosetta_jit_near_exclusive(pool, st->pc, ops)) {
            pool->stats.rejected_exclusive++;
            can_patch = 0;
        }
    }

    if (can_patch) {
        struct sosetta_jit_plan plan;
        if (sosetta_jit_build_plan(word, policy, &plan)) {
            size_t start_used = pool->used;
            struct sosetta_jit_staged_site staged = {0};
            int s = sosetta_jit_stage_plan(pool, st->pc, word, &plan, &staged, NULL);
            if (s == 1) {
                if (pool->used > start_used) {
                    uint64_t start_va = (uint64_t)(uintptr_t)(pool->base + start_used);
                    sosetta_jit_flush_icache_ops(ops, start_va, pool->used - start_used);
                }
                if (sosetta_jit_write_code_word(ops, staged.va, staged.word) != 0) {
                    return SOSETTA_JIT_MEM_FAULT;
                }
                sosetta_jit_flush_icache_ops(ops, staged.va, 4u);
                if (staged.kind == SOSETTA_JIT_PATCH_INLINE) pool->stats.patched_inline++;
                else if (staged.kind == SOSETTA_JIT_PATCH_SHARED) pool->stats.patched_shared++;
                else pool->stats.patched_island++;
                return SOSETTA_JIT_PATCHED;
            } else if (s == -1) {
                pool->stats.rejected_pool_full++;
            } else if (s == -2) {
                pool->stats.rejected_range++;
            }
        }
    }

    /* Tier 1 fallback: trap-and-emulate */
    int rc = sosetta_rt_emulate(st, word, ops, policy);
    if (rc == SOSETTA_RT_HANDLED) {
        if (pool) pool->stats.emulated_fallback++;
        return SOSETTA_JIT_EMULATED;
    }
    return rc == SOSETTA_RT_MEM_FAULT ? SOSETTA_JIT_MEM_FAULT : SOSETTA_JIT_UNHANDLED;
}

static inline int sosetta_jit_handle_sigbus(struct sosetta_jit_pool *pool,
                                            struct sosetta_rt_state *st,
                                            const struct sosetta_rt_ops *ops,
                                            uint32_t policy) {
    uint32_t word = 0;
    if (sosetta_rt_read_mem(ops, st->pc, &word, sizeof word, 0) != 0) {
        return SOSETTA_JIT_MEM_FAULT;
    }
    int rc = sosetta_rt_emulate_align(st, word, ops, policy);
    if (rc == SOSETTA_RT_HANDLED) {
        if (pool) pool->stats.align_emulated++;
        return SOSETTA_JIT_EMULATED;
    }
    return rc == SOSETTA_RT_MEM_FAULT ? SOSETTA_JIT_MEM_FAULT : SOSETTA_JIT_UNHANDLED;
}

#endif /* SOSETTA_RT_JIT_H */
