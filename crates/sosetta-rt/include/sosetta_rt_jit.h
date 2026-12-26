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

static inline int sosetta_jit_near_exclusive(const struct sosetta_jit_pool *pool,
                                             uint64_t pc,
                                             const struct sosetta_rt_ops *ops) {
    if (pool->code_hi <= pool->code_lo || pc < pool->code_lo || pc + 4u > pool->code_hi) {
        return 0;
    }
    uint64_t lo = (pc >= pool->code_lo + 64u) ? (pc - 64u) : pool->code_lo;
    uint64_t hi = (pc + 68u <= pool->code_hi) ? (pc + 68u) : pool->code_hi;
    int saw_before = 0, saw_after = 0;
    for (uint64_t a = lo; a < pc; a += 4u) {
        uint32_t w = 0;
        if (sosetta_rt_read_mem(ops, a, &w, sizeof w, 0) == 0 &&
            sosetta_jit_is_exclusive_word(w)) {
            saw_before = 1;
        }
    }
    for (uint64_t a = pc + 4u; a < hi; a += 4u) {
        uint32_t w = 0;
        if (sosetta_rt_read_mem(ops, a, &w, sizeof w, 0) == 0 &&
            sosetta_jit_is_exclusive_word(w)) {
            saw_after = 1;
        }
    }
    return saw_before && saw_after;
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

    /* 8. FEAT_CSSC: CTZ, ABS, SMAX/UMAX/SMIN/UMIN (reg & imm), NZCV-preserving, zero-FP */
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

static inline uint64_t sosetta_jit_find_helper(const struct sosetta_jit_pool *pool, uint32_t word) {
    uint32_t h = (word * 2654435761u) & (SOSETTA_JIT_HELPER_SLOTS - 1u);
    for (uint32_t i = 0; i < SOSETTA_JIT_HELPER_SLOTS; i++) {
        uint32_t idx = (h + i) & (SOSETTA_JIT_HELPER_SLOTS - 1u);
        if (pool->helpers[idx].helper_va == 0u) return 0u;
        if (pool->helpers[idx].word == word) return pool->helpers[idx].helper_va;
    }
    return 0u;
}

static inline void sosetta_jit_store_helper(struct sosetta_jit_pool *pool, uint32_t word, uint64_t va) {
    uint32_t h = (word * 2654435761u) & (SOSETTA_JIT_HELPER_SLOTS - 1u);
    for (uint32_t i = 0; i < SOSETTA_JIT_HELPER_SLOTS; i++) {
        uint32_t idx = (h + i) & (SOSETTA_JIT_HELPER_SLOTS - 1u);
        if (pool->helpers[idx].helper_va == 0u || pool->helpers[idx].word == word) {
            pool->helpers[idx].word = word;
            pool->helpers[idx].helper_va = va;
            return;
        }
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
                     st->pc >= pool->code_lo && st->pc + 4u <= pool->code_hi);

    if (can_patch) {
        if (sosetta_jit_near_exclusive(pool, st->pc, ops)) {
            pool->stats.rejected_exclusive++;
            can_patch = 0;
        }
    }

    if (can_patch) {
        struct sosetta_jit_plan plan;
        if (sosetta_jit_build_plan(word, policy, &plan)) {
            if (plan.kind == 1) {
                /* 1-word inline patch directly at site */
                *(volatile uint32_t *)(uintptr_t)st->pc = plan.body[0];
                sosetta_jit_flush_icache(st->pc, 4u);
                pool->stats.patched_inline++;
                return SOSETTA_JIT_PATCHED;
            }
            if (plan.kind == 2) {
                /* Optional 4-word shared-helper trampoline for long islands */
                if (pool->share_helpers && plan.can_share) {
                    uint64_t helper_va = sosetta_jit_find_helper(pool, word);
                    size_t need_helper = helper_va ? 0u : ((size_t)(plan.share_len + 1u) * 4u);
                    size_t need_tramp = 16u; /* 4 words */
                    if (pool->used + need_helper + need_tramp <= pool->capacity) {
                        uint64_t cursor_va = (uint64_t)(uintptr_t)(pool->base + pool->used);
                        uint64_t new_helper_va = helper_va ? helper_va : cursor_va;
                        uint64_t tramp_va = helper_va ? cursor_va : (cursor_va + need_helper);
                        uint32_t site_b = 0, bl_helper = 0, back_b = 0;
                        if (sosetta_a64_branch(st->pc, tramp_va, 0, &site_b) &&
                            sosetta_a64_branch(tramp_va + 4u, new_helper_va, 1, &bl_helper) &&
                            sosetta_a64_branch(tramp_va + 12u, st->pc + 4u, 0, &back_b)) {
                            if (!helper_va) {
                                uint32_t *hp = (uint32_t *)(uintptr_t)new_helper_va;
                                for (unsigned i = 0; i < plan.share_len; i++) {
                                    hp[i] = plan.body[plan.share_off + i];
                                }
                                hp[plan.share_len] = SOSETTA_A64_RET;
                                sosetta_jit_store_helper(pool, word, new_helper_va);
                                pool->stats.helpers_emitted++;
                            }
                            uint32_t *tp = (uint32_t *)(uintptr_t)tramp_va;
                            tp[0] = sosetta_a64_str_sp_pre(30u, -(int)SOSETTA_JIT_FRAME);
                            tp[1] = bl_helper;
                            tp[2] = sosetta_a64_ldr_sp_post(30u, (int)SOSETTA_JIT_FRAME);
                            tp[3] = back_b;
                            /* Publish order: flush helper + trampoline BEFORE patching site */
                            sosetta_jit_flush_icache(cursor_va, need_helper + need_tramp);
                            pool->used += need_helper + need_tramp;
                            *(volatile uint32_t *)(uintptr_t)st->pc = site_b;
                            sosetta_jit_flush_icache(st->pc, 4u);
                            pool->stats.patched_shared++;
                            return SOSETTA_JIT_PATCHED;
                        } else {
                            pool->stats.rejected_range++;
                        }
                    } else {
                        pool->stats.rejected_pool_full++;
                    }
                } else {
                    size_t need = (size_t)(plan.body_len + 1u) * 4u;
                    if (pool->used + need <= pool->capacity) {
                        uint64_t isl_va = (uint64_t)(uintptr_t)(pool->base + pool->used);
                        uint32_t site_b = 0, back_b = 0;
                        if (sosetta_a64_branch(st->pc, isl_va, 0, &site_b) &&
                            sosetta_a64_branch(isl_va + (uint64_t)plan.body_len * 4u, st->pc + 4u, 0, &back_b)) {
                            uint32_t *ip = (uint32_t *)(uintptr_t)isl_va;
                            for (unsigned i = 0; i < plan.body_len; i++) ip[i] = plan.body[i];
                            ip[plan.body_len] = back_b;
                            sosetta_jit_flush_icache(isl_va, need);
                            pool->used += need;
                            *(volatile uint32_t *)(uintptr_t)st->pc = site_b;
                            sosetta_jit_flush_icache(st->pc, 4u);
                            pool->stats.patched_island++;
                            return SOSETTA_JIT_PATCHED;
                        } else {
                            pool->stats.rejected_range++;
                        }
                    } else {
                        pool->stats.rejected_pool_full++;
                    }
                }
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
