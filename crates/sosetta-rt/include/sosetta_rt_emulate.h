// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// Sosetta Tier 1 Real-Time Instruction Emulator (freestanding, zero-libc).
//
// Decodes and emulates AArch64 EL0 instructions present in macOS / iPadOS
// arm64e userland binaries that are absent on Snapdragon 870 (SM8250 /
// Kryo 585, Armv8.2-A + FEAT_LRCPC + FEAT_FP16):
//
//   * FEAT_LRCPC2  : LDAPUR* / STLUR* (all 15 forms, arbitrary alignment)
//   * FEAT_JSCVT   : FJCVTZS (pure-integer IEEE-754, exact FPSR/NZCV/FZ)
//   * FEAT_FlagM   : CFINV, RMIF, SETF8, SETF16
//   * FEAT_FlagM2  : AXFLAG, XAFLAG
//   * FEAT_SHA3    : EOR3, BCAX, RAX1, XAR
//   * FEAT_SHA512  : SHA512H, SHA512H2, SHA512SU0, SHA512SU1
//   * FEAT_FRINTTS : FRINT32Z/X, FRINT64Z/X (scalar S/D & vector 2S/4S/2D)
//   * FEAT_FCMA    : FCADD, FCMLA (vector & indexed, FP16/FP32/FP64; EL0 HW FP)
//   * FEAT_SB      : SB (DSB SY + ISB)
//   * FEAT_ECV     : MRS Xt, CNTVCTSS_EL0 / CNTPCTSS_EL0
//   * FEAT_DIT     : MSR DIT, #imm / MRS Xt, DIT / MSR DIT, Xt (virtualized bit 24)
//   * FEAT_SSBS    : MSR SSBS, #imm / MRS Xt, SSBS / MSR SSBS, Xt (virtualized bit 12)
//   * FEAT_CSSC    : ABS, CNT, CTZ, SMAX/SMIN/UMAX/UMIN (32/64-bit reg & imm)
//   * FEAT_LSE2    : Alignment-fault fallback for unaligned LDAR/STLR/LDAPR/CAS
//
// Pure-integer paths touch no hardware FP/NEON registers and compile cleanly
// under -ffreestanding -mgeneral-regs-only, making this header directly usable
// in both EL0 signal/JIT runtimes and XNU EL1 sleh.c (define
// SOSETTA_RT_NO_HW_FP in EL1 kernel builds to disable the inline-asm FP path
// used for FEAT_FCMA).

#ifndef SOSETTA_RT_EMULATE_H
#define SOSETTA_RT_EMULATE_H

#include <stddef.h>
#include <stdint.h>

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

/* --- Low-level register and bit helpers ---------------------------------- */

static inline uint64_t sosetta_rt_get_x_zr(const struct sosetta_rt_state *st, unsigned reg) {
    return reg == 31u ? 0ULL : st->x[reg];
}

static inline uint64_t sosetta_rt_get_x_sp(const struct sosetta_rt_state *st, unsigned reg) {
    return reg == 31u ? st->sp : st->x[reg];
}

static inline void sosetta_rt_set_x_zr(struct sosetta_rt_state *st, unsigned reg, uint64_t val) {
    if (reg < 31u) {
        st->x[reg] = val;
    }
}

static inline uint64_t sosetta_rt_ror64(uint64_t x, unsigned r) {
    r &= 63u;
    return r ? ((x >> r) | (x << (64u - r))) : x;
}

static inline uint64_t sosetta_rt_rol64(uint64_t x, unsigned r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

static inline int64_t sosetta_rt_sext(uint64_t v, unsigned bits) {
    uint64_t mask = 1ULL << (bits - 1u);
    return (int64_t)((v & ((1ULL << bits) - 1u)) ^ mask) - (int64_t)mask;
}

static inline uint64_t sosetta_rt_vget64(const struct sosetta_rt_state *st, unsigned reg, unsigned lane) {
    uint64_t out = 0;
    const uint8_t *p = &st->v[reg][lane * 8u];
    for (unsigned i = 0; i < 8u; i++) {
        out |= ((uint64_t)p[i]) << (i * 8u);
    }
    return out;
}

static inline void sosetta_rt_vset64(struct sosetta_rt_state *st, unsigned reg, unsigned lane, uint64_t val) {
    uint8_t *p = &st->v[reg][lane * 8u];
    for (unsigned i = 0; i < 8u; i++) {
        p[i] = (uint8_t)(val >> (i * 8u));
    }
}

static inline uint32_t sosetta_rt_vget32(const struct sosetta_rt_state *st, unsigned reg, unsigned lane) {
    uint32_t out = 0;
    const uint8_t *p = &st->v[reg][lane * 4u];
    for (unsigned i = 0; i < 4u; i++) {
        out |= ((uint32_t)p[i]) << (i * 8u);
    }
    return out;
}

static inline void sosetta_rt_vset32(struct sosetta_rt_state *st, unsigned reg, unsigned lane, uint32_t val) {
    uint8_t *p = &st->v[reg][lane * 4u];
    for (unsigned i = 0; i < 4u; i++) {
        p[i] = (uint8_t)(val >> (i * 8u));
    }
}

static inline uint16_t sosetta_rt_vget16(const struct sosetta_rt_state *st, unsigned reg, unsigned lane) {
    const uint8_t *p = &st->v[reg][lane * 2u];
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static inline void sosetta_rt_vset16(struct sosetta_rt_state *st, unsigned reg, unsigned lane, uint16_t val) {
    uint8_t *p = &st->v[reg][lane * 2u];
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)(val >> 8u);
}

static inline void sosetta_rt_vzero(struct sosetta_rt_state *st, unsigned reg) {
    for (unsigned i = 0; i < 16u; i++) {
        st->v[reg][i] = 0u;
    }
}

static inline int sosetta_rt_read_mem(const struct sosetta_rt_ops *ops, uint64_t addr,
                                      void *dst, size_t size, int acquire) {
    if (ops && ops->read_mem) {
        return ops->read_mem(ops->ctx, addr, dst, size, acquire);
    }
#if defined(__aarch64__) && !defined(SOSETTA_RT_REQUIRE_MEM_OPS)
    const volatile uint8_t *src = (const volatile uint8_t *)(uintptr_t)addr;
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < size; i++) {
        out[i] = src[i];
    }
    if (acquire) {
        __asm__ volatile("dmb ishld" ::: "memory");
    }
    return 0;
#else
    (void)addr; (void)dst; (void)size; (void)acquire;
    return -1;
#endif
}

static inline int sosetta_rt_write_mem(const struct sosetta_rt_ops *ops, uint64_t addr,
                                       const void *src, size_t size, int release) {
    if (ops && ops->write_mem) {
        return ops->write_mem(ops->ctx, addr, src, size, release);
    }
#if defined(__aarch64__) && !defined(SOSETTA_RT_REQUIRE_MEM_OPS)
    if (release) {
        __asm__ volatile("dmb ish" ::: "memory");
    }
    volatile uint8_t *dst = (volatile uint8_t *)(uintptr_t)addr;
    const uint8_t *in = (const uint8_t *)src;
    for (size_t i = 0; i < size; i++) {
        dst[i] = in[i];
    }
    return 0;
#else
    (void)addr; (void)src; (void)size; (void)release;
    return -1;
#endif
}

/* --- FEAT_LRCPC2: LDAPUR* / STLUR* -------------------------------------- */

static inline int sosetta_rt_emul_lrcpc2(struct sosetta_rt_state *st, uint32_t word,
                                         const struct sosetta_rt_ops *ops) {
    if ((word & 0x3F200C00u) != 0x19000000u) {
        return SOSETTA_RT_UNHANDLED;
    }
    unsigned size = word >> 30;
    unsigned opc = (word >> 22) & 3u;
    if ((opc == 2u && size == 3u) || (opc == 3u && size >= 2u)) {
        return SOSETTA_RT_UNHANDLED;
    }
    int64_t imm9 = sosetta_rt_sext((word >> 12) & 0x1FFu, 9u);
    unsigned rn = (word >> 5) & 31u;
    unsigned rt = word & 31u;
    uint64_t addr = sosetta_rt_get_x_sp(st, rn) + (uint64_t)imm9;
    size_t nbytes = (size_t)1u << size;

    if (opc == 0u) {
        /* STLUR* */
        uint64_t val = sosetta_rt_get_x_zr(st, rt);
        uint8_t buf[8];
        for (size_t i = 0; i < nbytes; i++) {
            buf[i] = (uint8_t)(val >> (i * 8u));
        }
        if (sosetta_rt_write_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
    } else {
        /* LDAPUR* / LDAPURS* */
        uint8_t buf[8] = {0};
        if (sosetta_rt_read_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        uint64_t raw = 0;
        for (size_t i = 0; i < nbytes; i++) {
            raw |= ((uint64_t)buf[i]) << (i * 8u);
        }
        if (opc == 2u) {
            /* Sign-extend to 64 bits */
            raw = (uint64_t)sosetta_rt_sext(raw, (unsigned)(nbytes * 8u));
        } else if (opc == 3u) {
            /* Sign-extend to 32 bits, zero-extended to 64 */
            raw = (uint64_t)(uint32_t)(int32_t)sosetta_rt_sext(raw, (unsigned)(nbytes * 8u));
        }
        sosetta_rt_set_x_zr(st, rt, raw);
    }
    st->pc += 4u;
    return SOSETTA_RT_HANDLED;
}

/* --- FEAT_JSCVT: FJCVTZS (pure integer, exact IEEE-754) ------------------ */

static inline int sosetta_rt_emul_jscvt(struct sosetta_rt_state *st, uint32_t word) {
    if ((word & 0xFFFFFC00u) != 0x1E7E0000u) {
        return SOSETTA_RT_UNHANDLED;
    }
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;
    uint64_t bits = sosetta_rt_vget64(st, rn, 0u);
    uint64_t sign = bits >> 63;
    uint64_t exp = (bits >> 52) & 0x7FFu;
    uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    uint32_t res32 = 0u;
    int z_flag = 0;

    if (exp == 0u) {
        if (frac == 0u) {
            res32 = 0u;
            z_flag = (sign == 0u);
        } else if ((st->fpcr >> 24) & 1u) {
            /* FPCR.FZ flushes nonzero subnormal input -> IDC, Z=0 */
            st->fpsr |= SOSETTA_RT_FPSR_IDC;
            res32 = 0u;
            z_flag = 0;
        } else {
            st->fpsr |= SOSETTA_RT_FPSR_IXC;
            res32 = 0u;
            z_flag = 0;
        }
    } else if (exp == 0x7FFu) {
        st->fpsr |= SOSETTA_RT_FPSR_IOC;
        res32 = 0u;
        z_flag = 0;
    } else if (exp < 1023u) {
        st->fpsr |= SOSETTA_RT_FPSR_IXC;
        res32 = 0u;
        z_flag = 0;
    } else if (exp < 1054u) {
        unsigned rshift = (unsigned)(1075u - exp);
        uint64_t sig = (1ULL << 52) | frac;
        uint64_t mag = sig >> rshift;
        uint64_t rem = sig & ((1ULL << rshift) - 1ULL);
        res32 = sign ? (uint32_t)(0u - (uint32_t)mag) : (uint32_t)mag;
        if (rem != 0u) {
            st->fpsr |= SOSETTA_RT_FPSR_IXC;
            z_flag = 0;
        } else {
            z_flag = 1;
        }
    } else if (exp == 1054u) {
        uint64_t sig = (1ULL << 52) | frac;
        uint64_t mag = sig >> 21;
        uint64_t rem = sig & ((1ULL << 21) - 1ULL);
        res32 = sign ? (uint32_t)(0u - (uint32_t)mag) : (uint32_t)mag;
        if (sign && mag == 0x80000000ULL) {
            if (rem != 0u) {
                st->fpsr |= SOSETTA_RT_FPSR_IXC;
                z_flag = 0;
            } else {
                z_flag = 1;
            }
        } else {
            st->fpsr |= SOSETTA_RT_FPSR_IOC;
            z_flag = 0;
        }
    } else {
        /* |x| >= 2^32: always out of int32 range -> IOC, modular low 32 bits */
        st->fpsr |= SOSETTA_RT_FPSR_IOC;
        z_flag = 0;
        int32_t shift = (int32_t)exp - 1075;
        if (shift > 31) {
            res32 = 0u;
        } else {
            uint64_t sig = (1ULL << 52) | frac;
            uint32_t mag32 = (shift >= 0) ? (uint32_t)(sig << shift)
                                          : (uint32_t)(sig >> (-shift));
            res32 = sign ? (uint32_t)(0u - mag32) : mag32;
        }
    }

    st->nzcv = z_flag ? (1u << 30) : 0u;
    sosetta_rt_set_x_zr(st, rd, (uint64_t)res32);
    st->pc += 4u;
    return SOSETTA_RT_HANDLED;
}

/* --- FEAT_FlagM & FEAT_FlagM2 ------------------------------------------- */

static inline int sosetta_rt_emul_flagm(struct sosetta_rt_state *st, uint32_t word, uint32_t policy) {
    if (word == 0xD500401Fu && (policy & SOSETTA_RT_FEAT_FLAGM)) {
        /* CFINV */
        st->nzcv ^= (1u << 29);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if (word == 0xD500403Fu && (policy & SOSETTA_RT_FEAT_FLAGM2)) {
        /* XAFLAG */
        uint32_t z = (st->nzcv >> 30) & 1u;
        uint32_t c = (st->nzcv >> 29) & 1u;
        static const uint32_t map[4] = { 0x8u, 0x2u, 0x3u, 0x6u };
        st->nzcv = map[(z << 1) | c] << 28;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if (word == 0xD500405Fu && (policy & SOSETTA_RT_FEAT_FLAGM2)) {
        /* AXFLAG */
        uint32_t z = (st->nzcv >> 30) & 1u;
        uint32_t c = (st->nzcv >> 29) & 1u;
        uint32_t v = (st->nzcv >> 28) & 1u;
        uint32_t nz = z | v;
        uint32_t nc = c & (v ^ 1u);
        st->nzcv = (nz << 30) | (nc << 29);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE07C10u) == 0xBA000400u && (policy & SOSETTA_RT_FEAT_FLAGM)) {
        /* RMIF Xn, #shift, #mask */
        unsigned shift = (word >> 15) & 63u;
        unsigned rn = (word >> 5) & 31u;
        uint32_t mask = word & 15u;
        uint64_t val = sosetta_rt_ror64(sosetta_rt_get_x_zr(st, rn), shift);
        uint32_t flags = (st->nzcv >> 28) & 15u;
        flags = (flags & ~mask) | ((uint32_t)(val & 15u) & mask);
        st->nzcv = flags << 28;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFFFBC1Fu) == 0x3A00080Du && (policy & SOSETTA_RT_FEAT_FLAGM)) {
        /* SETF8 / SETF16 Wn */
        unsigned wide = (word >> 14) & 1u;
        unsigned rn = (word >> 5) & 31u;
        uint32_t val = (uint32_t)sosetta_rt_get_x_zr(st, rn);
        unsigned msb = wide ? 15u : 7u;
        uint32_t low = val & ((1u << (msb + 1u)) - 1u);
        uint32_t n = (val >> msb) & 1u;
        uint32_t z = (low == 0u) ? 1u : 0u;
        uint32_t v = ((val >> (msb + 1u)) ^ (val >> msb)) & 1u;
        uint32_t c = (st->nzcv >> 29) & 1u;
        st->nzcv = (n << 31) | (z << 30) | (c << 29) | (v << 28);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_SHA3: EOR3 / BCAX / RAX1 / XAR -------------------------------- */

static inline int sosetta_rt_emul_sha3(struct sosetta_rt_state *st, uint32_t word) {
    if ((word & 0xFF000000u) != 0xCE000000u) {
        return SOSETTA_RT_UNHANDLED;
    }
    unsigned rm = (word >> 16) & 31u;
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;

    if ((word & 0xFFE08000u) == 0xCE000000u) {
        /* EOR3 Vd.16B, Vn.16B, Vm.16B, Va.16B */
        unsigned ra = (word >> 10) & 31u;
        uint64_t lo = sosetta_rt_vget64(st, rn, 0u) ^ sosetta_rt_vget64(st, rm, 0u) ^ sosetta_rt_vget64(st, ra, 0u);
        uint64_t hi = sosetta_rt_vget64(st, rn, 1u) ^ sosetta_rt_vget64(st, rm, 1u) ^ sosetta_rt_vget64(st, ra, 1u);
        sosetta_rt_vset64(st, rd, 0u, lo);
        sosetta_rt_vset64(st, rd, 1u, hi);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE08000u) == 0xCE200000u) {
        /* BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B */
        unsigned ra = (word >> 10) & 31u;
        uint64_t lo = sosetta_rt_vget64(st, rn, 0u) ^ (sosetta_rt_vget64(st, rm, 0u) & ~sosetta_rt_vget64(st, ra, 0u));
        uint64_t hi = sosetta_rt_vget64(st, rn, 1u) ^ (sosetta_rt_vget64(st, rm, 1u) & ~sosetta_rt_vget64(st, ra, 1u));
        sosetta_rt_vset64(st, rd, 0u, lo);
        sosetta_rt_vset64(st, rd, 1u, hi);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE0FC00u) == 0xCE608C00u) {
        /* RAX1 Vd.2D, Vn.2D, Vm.2D */
        uint64_t lo = sosetta_rt_vget64(st, rn, 0u) ^ sosetta_rt_rol64(sosetta_rt_vget64(st, rm, 0u), 1u);
        uint64_t hi = sosetta_rt_vget64(st, rn, 1u) ^ sosetta_rt_rol64(sosetta_rt_vget64(st, rm, 1u), 1u);
        sosetta_rt_vset64(st, rd, 0u, lo);
        sosetta_rt_vset64(st, rd, 1u, hi);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE00000u) == 0xCE800000u) {
        /* XAR Vd.2D, Vn.2D, Vm.2D, #imm6 */
        unsigned imm6 = (word >> 10) & 63u;
        uint64_t lo = sosetta_rt_ror64(sosetta_rt_vget64(st, rn, 0u) ^ sosetta_rt_vget64(st, rm, 0u), imm6);
        uint64_t hi = sosetta_rt_ror64(sosetta_rt_vget64(st, rn, 1u) ^ sosetta_rt_vget64(st, rm, 1u), imm6);
        sosetta_rt_vset64(st, rd, 0u, lo);
        sosetta_rt_vset64(st, rd, 1u, hi);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_SHA512: SHA512H / SHA512H2 / SHA512SU0 / SHA512SU1 ------------ */

static inline uint64_t sosetta_sha512_S0(uint64_t x) {
    return sosetta_rt_ror64(x, 28u) ^ sosetta_rt_ror64(x, 34u) ^ sosetta_rt_ror64(x, 39u);
}
static inline uint64_t sosetta_sha512_S1(uint64_t x) {
    return sosetta_rt_ror64(x, 14u) ^ sosetta_rt_ror64(x, 18u) ^ sosetta_rt_ror64(x, 41u);
}
static inline uint64_t sosetta_sha512_s0(uint64_t x) {
    return sosetta_rt_ror64(x, 1u) ^ sosetta_rt_ror64(x, 8u) ^ (x >> 7u);
}
static inline uint64_t sosetta_sha512_s1(uint64_t x) {
    return sosetta_rt_ror64(x, 19u) ^ sosetta_rt_ror64(x, 61u) ^ (x >> 6u);
}

static inline int sosetta_rt_emul_sha512(struct sosetta_rt_state *st, uint32_t word) {
    unsigned rm = (word >> 16) & 31u;
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;

    if ((word & 0xFFE0FC00u) == 0xCE608000u) {
        /* SHA512H Qd, Qn, Vm.2D (Arm DDI 0602) */
        uint64_t x0 = sosetta_rt_vget64(st, rd, 0u), x1 = sosetta_rt_vget64(st, rd, 1u);
        uint64_t y0 = sosetta_rt_vget64(st, rn, 0u), y1 = sosetta_rt_vget64(st, rn, 1u);
        uint64_t w0 = sosetta_rt_vget64(st, rm, 0u), w1 = sosetta_rt_vget64(st, rm, 1u);
        uint64_t vtmp1 = ((w1 & y0) ^ (~w1 & y1)) + sosetta_sha512_S1(w1) + x1;
        uint64_t vtmp0 = vtmp1 + w0;
        uint64_t msig1 = sosetta_sha512_S1(vtmp0);
        uint64_t out0 = ((vtmp0 & w1) ^ (~vtmp0 & y0)) + msig1 + x0;
        sosetta_rt_vset64(st, rd, 0u, out0);
        sosetta_rt_vset64(st, rd, 1u, vtmp1);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE0FC00u) == 0xCE608400u) {
        /* SHA512H2 Qd, Qn, Vm.2D (Arm DDI 0602) */
        uint64_t x0 = sosetta_rt_vget64(st, rd, 0u), x1 = sosetta_rt_vget64(st, rd, 1u);
        uint64_t y0 = sosetta_rt_vget64(st, rn, 0u);
        uint64_t w0 = sosetta_rt_vget64(st, rm, 0u), w1 = sosetta_rt_vget64(st, rm, 1u);
        uint64_t out1 = ((w0 & w1) ^ (w0 & y0) ^ (w1 & y0)) + sosetta_sha512_S0(w0) + x1;
        uint64_t out0 = ((out1 & w0) ^ (out1 & w1) ^ (w0 & w1)) + sosetta_sha512_S0(out1) + x0;
        sosetta_rt_vset64(st, rd, 0u, out0);
        sosetta_rt_vset64(st, rd, 1u, out1);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFFFFC00u) == 0xCEC08000u) {
        /* SHA512SU0 Vd.2D, Vn.2D */
        uint64_t x0 = sosetta_rt_vget64(st, rd, 0u), x1 = sosetta_rt_vget64(st, rd, 1u);
        uint64_t y0 = sosetta_rt_vget64(st, rn, 0u);
        uint64_t out0 = x0 + sosetta_sha512_s0(x1);
        uint64_t out1 = x1 + sosetta_sha512_s0(y0);
        sosetta_rt_vset64(st, rd, 0u, out0);
        sosetta_rt_vset64(st, rd, 1u, out1);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0xFFE0FC00u) == 0xCE608800u) {
        /* SHA512SU1 Vd.2D, Vn.2D, Vm.2D */
        uint64_t x0 = sosetta_rt_vget64(st, rd, 0u), x1 = sosetta_rt_vget64(st, rd, 1u);
        uint64_t y0 = sosetta_rt_vget64(st, rn, 0u), y1 = sosetta_rt_vget64(st, rn, 1u);
        uint64_t w0 = sosetta_rt_vget64(st, rm, 0u), w1 = sosetta_rt_vget64(st, rm, 1u);
        uint64_t out0 = x0 + w0 + sosetta_sha512_s1(y0);
        uint64_t out1 = x1 + w1 + sosetta_sha512_s1(y1);
        sosetta_rt_vset64(st, rd, 0u, out0);
        sosetta_rt_vset64(st, rd, 1u, out1);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_FRINTTS: FRINT32Z/X, FRINT64Z/X (pure integer IEEE-754) ------- */

static inline uint64_t sosetta_frint_lane(uint64_t bits, int is_double, int int_bits,
                                          int use_fpcr_rmode, uint32_t fpcr, uint32_t *fpsr) {
    unsigned ebits = is_double ? 11u : 8u;
    unsigned fbits = is_double ? 52u : 23u;
    int32_t bias = is_double ? 1023 : 127;
    uint64_t exp_max = (1ULL << ebits) - 1ULL;
    uint64_t frac_mask = (1ULL << fbits) - 1ULL;
    uint64_t sign_shift = ebits + fbits;
    uint64_t sign = (bits >> sign_shift) & 1ULL;
    uint64_t exp = (bits >> fbits) & exp_max;
    uint64_t frac = bits & frac_mask;
    unsigned rmode = use_fpcr_rmode ? ((fpcr >> 22) & 3u) : 3u; /* 0=RN,1=RP,2=RM,3=RZ */
    int32_t limit_exp = int_bits - 1;
    uint64_t neg_min_fp = (1ULL << sign_shift) | ((uint64_t)(bias + limit_exp) << fbits);

    if (exp == 0u && frac != 0u && ((fpcr >> 24) & 1u)) {
        *fpsr |= SOSETTA_RT_FPSR_IDC;
        frac = 0u;
    }
    if (exp == 0u && frac == 0u) {
        return sign << sign_shift;
    }
    if (exp == exp_max) {
        *fpsr |= SOSETTA_RT_FPSR_IOC;
        return neg_min_fp;
    }

    int32_t uexp;
    uint64_t sig;
    if (exp == 0u) {
        uexp = 1 - bias;
        sig = frac;
    } else {
        uexp = (int32_t)exp - bias;
        sig = (1ULL << fbits) | frac;
    }

    uint64_t full_mask = is_double ? ~0ULL : 0xFFFFFFFFULL;
    if (uexp >= limit_exp) {
        if (sign && uexp == limit_exp && frac == 0u) {
            return bits & full_mask;
        }
        /* A negative fractional value just below INT_MIN can round back into
           range. Keep it for the rounded-magnitude check below; larger exact
           values and the positive boundary cannot become representable. */
        if (!sign || uexp > limit_exp || uexp >= (int32_t)fbits) {
            *fpsr |= SOSETTA_RT_FPSR_IOC;
            return neg_min_fp;
        }
    }

    int32_t fshift = (int32_t)fbits - uexp;
    if (fshift <= 0) {
        /* Already an exact integer within (-2^(int_bits-1), 2^(int_bits-1)). */
        return bits & full_mask;
    }

    uint64_t ipart = 0u;
    int nonzero_frac = 0;
    int eq_half = 0;
    int gt_half = 0;

    if ((uint32_t)fshift > fbits + 1u) {
        ipart = 0u;
        nonzero_frac = (sig != 0u);
    } else if ((uint32_t)fshift == fbits + 1u) {
        uint64_t half = 1ULL << fbits;
        ipart = 0u;
        nonzero_frac = (sig != 0u);
        eq_half = (sig == half);
        gt_half = (sig > half);
    } else {
        uint32_t s = (uint32_t)fshift;
        uint64_t half = 1ULL << (s - 1u);
        uint64_t rem = sig & ((1ULL << s) - 1ULL);
        ipart = sig >> s;
        nonzero_frac = (rem != 0u);
        eq_half = (rem == half);
        gt_half = (rem > half);
    }

    uint64_t inc = 0u;
    if (rmode == 0u) {
        inc = (uint64_t)(gt_half || (eq_half && (ipart & 1ULL)));
    } else if (rmode == 1u) {
        inc = (uint64_t)(!sign && nonzero_frac);
    } else if (rmode == 2u) {
        inc = (uint64_t)(sign && nonzero_frac);
    }

    uint64_t mag = ipart + inc;
    uint64_t limit_mag = 1ULL << limit_exp;
    if ((!sign && mag >= limit_mag) || (sign && mag > limit_mag)) {
        *fpsr |= SOSETTA_RT_FPSR_IOC;
        return neg_min_fp;
    }

    if (nonzero_frac) {
        *fpsr |= SOSETTA_RT_FPSR_IXC;
    }
    if (mag == 0u) {
        return sign << sign_shift;
    }

    unsigned msb = 63u - (unsigned)__builtin_clzll(mag);
    uint64_t out_exp = (uint64_t)(bias + (int32_t)msb);
    uint64_t out_frac = (msb <= fbits)
        ? ((mag << (fbits - msb)) & frac_mask)
        : ((mag >> (msb - fbits)) & frac_mask);
    return (sign << sign_shift) | (out_exp << fbits) | out_frac;
}

static inline int sosetta_rt_emul_frintts(struct sosetta_rt_state *st, uint32_t word) {
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;

    if ((word & 0xFFBE7C00u) == 0x1E284000u) {
        /* Scalar FRINT32Z/X, FRINT64Z/X (S/D) */
        int is_double = (int)((word >> 22) & 1u);
        int int_bits = ((word >> 16) & 1u) ? 64 : 32;
        int is_x = (int)((word >> 15) & 1u);
        uint32_t fpsr = st->fpsr;
        if (is_double) {
            uint64_t out = sosetta_frint_lane(sosetta_rt_vget64(st, rn, 0u), 1, int_bits, is_x, st->fpcr, &fpsr);
            sosetta_rt_vzero(st, rd);
            sosetta_rt_vset64(st, rd, 0u, out);
        } else {
            uint64_t out = sosetta_frint_lane((uint64_t)sosetta_rt_vget32(st, rn, 0u), 0, int_bits, is_x, st->fpcr, &fpsr);
            sosetta_rt_vzero(st, rd);
            sosetta_rt_vset32(st, rd, 0u, (uint32_t)out);
        }
        st->fpsr = fpsr;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    if ((word & 0x9FBFEC00u) == 0x0E21E800u) {
        /* Vector FRINT32Z/X, FRINT64Z/X (2S/4S/2D) */
        int q = (int)((word >> 30) & 1u);
        int is_x = (int)((word >> 29) & 1u);
        int is_double = (int)((word >> 22) & 1u);
        int int_bits = ((word >> 12) & 1u) ? 64 : 32;
        if (is_double && !q) {
            return SOSETTA_RT_UNHANDLED;
        }
        uint32_t fpsr = st->fpsr;
        uint64_t out64[2] = {0, 0};
        uint32_t out32[4] = {0, 0, 0, 0};
        if (is_double) {
            out64[0] = sosetta_frint_lane(sosetta_rt_vget64(st, rn, 0u), 1, int_bits, is_x, st->fpcr, &fpsr);
            out64[1] = sosetta_frint_lane(sosetta_rt_vget64(st, rn, 1u), 1, int_bits, is_x, st->fpcr, &fpsr);
            sosetta_rt_vset64(st, rd, 0u, out64[0]);
            sosetta_rt_vset64(st, rd, 1u, out64[1]);
        } else {
            unsigned lanes = q ? 4u : 2u;
            for (unsigned i = 0; i < lanes; i++) {
                out32[i] = (uint32_t)sosetta_frint_lane((uint64_t)sosetta_rt_vget32(st, rn, i),
                                                        0, int_bits, is_x, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < lanes; i++) {
                sosetta_rt_vset32(st, rd, i, out32[i]);
            }
        }
        st->fpsr = fpsr;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_FCMA: FCADD / FCMLA (EL0 hardware FP16/FP32/FP64 helper) ------ */

#if defined(__aarch64__) && !defined(SOSETTA_RT_NO_HW_FP)

static inline uint32_t sosetta_hw_fadd_f32(uint32_t a, uint32_t b, uint32_t fpcr, uint32_t *fpsr) {
    uint32_t out = 0, new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr s0, [%[pa]]\n"
        "ldr s1, [%[pb]]\n"
        "fadd s0, s0, s1\n"
        "str s0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pa] "r"(&a), [pb] "r"(&b), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline uint32_t sosetta_hw_fmadd_f32(uint32_t acc, uint32_t op1, uint32_t op2,
                                            uint32_t fpcr, uint32_t *fpsr) {
    uint32_t out = 0, new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "str q2, [%[sv], #32]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr s0, [%[pacc]]\n"
        "ldr s1, [%[p1]]\n"
        "ldr s2, [%[p2]]\n"
        "fmadd s0, s1, s2, s0\n"
        "str s0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "ldr q2, [%[sv], #32]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pacc] "r"(&acc), [p1] "r"(&op1), [p2] "r"(&op2), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline uint64_t sosetta_hw_fadd_f64(uint64_t a, uint64_t b, uint32_t fpcr, uint32_t *fpsr) {
    uint64_t out = 0;
    uint32_t new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr d0, [%[pa]]\n"
        "ldr d1, [%[pb]]\n"
        "fadd d0, d0, d1\n"
        "str d0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pa] "r"(&a), [pb] "r"(&b), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline uint64_t sosetta_hw_fmadd_f64(uint64_t acc, uint64_t op1, uint64_t op2,
                                            uint32_t fpcr, uint32_t *fpsr) {
    uint64_t out = 0;
    uint32_t new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "str q2, [%[sv], #32]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr d0, [%[pacc]]\n"
        "ldr d1, [%[p1]]\n"
        "ldr d2, [%[p2]]\n"
        "fmadd d0, d1, d2, d0\n"
        "str d0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "ldr q2, [%[sv], #32]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pacc] "r"(&acc), [p1] "r"(&op1), [p2] "r"(&op2), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline uint16_t sosetta_hw_fadd_f16(uint16_t a, uint16_t b, uint32_t fpcr, uint32_t *fpsr) {
    uint16_t out = 0;
    uint32_t new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp16\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr h0, [%[pa]]\n"
        "ldr h1, [%[pb]]\n"
        "fadd h0, h0, h1\n"
        "str h0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pa] "r"(&a), [pb] "r"(&b), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline uint16_t sosetta_hw_fmadd_f16(uint16_t acc, uint16_t op1, uint16_t op2,
                                            uint32_t fpcr, uint32_t *fpsr) {
    uint16_t out = 0;
    uint32_t new_fpsr = 0;
    uint8_t save[48] __attribute__((aligned(16)));
    uint64_t saved_fpcr = 0, saved_fpsr = 0, gfpcr = fpcr;
    __asm__ volatile(
        ".arch armv8.2-a+fp16\n"
        "mrs %[sfpcr], fpcr\n"
        "mrs %[sfpsr], fpsr\n"
        "stp q0, q1, [%[sv]]\n"
        "str q2, [%[sv], #32]\n"
        "msr fpcr, %[gfpcr]\n"
        "msr fpsr, xzr\n"
        "ldr h0, [%[pacc]]\n"
        "ldr h1, [%[p1]]\n"
        "ldr h2, [%[p2]]\n"
        "fmadd h0, h1, h2, h0\n"
        "str h0, [%[po]]\n"
        "mrs %x[nfpsr], fpsr\n"
        "ldp q0, q1, [%[sv]]\n"
        "ldr q2, [%[sv], #32]\n"
        "msr fpcr, %[sfpcr]\n"
        "msr fpsr, %[sfpsr]\n"
        : [sfpcr] "=&r"(saved_fpcr), [sfpsr] "=&r"(saved_fpsr), [nfpsr] "=&r"(new_fpsr)
        : [sv] "r"(save), [gfpcr] "r"(gfpcr), [pacc] "r"(&acc), [p1] "r"(&op1), [p2] "r"(&op2), [po] "r"(&out)
        : "memory");
    *fpsr |= new_fpsr;
    return out;
}

static inline int sosetta_rt_emul_fcma(struct sosetta_rt_state *st, uint32_t word) {
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;

    /* FCADD (vector): 0 Q 1 01110 size 0 Rm 111 rot 01 Rn Rd */
    if ((word & 0xBF20EC00u) == 0x2E00E400u) {
        unsigned q = (word >> 30) & 1u;
        unsigned sz = (word >> 22) & 3u;
        unsigned rm = (word >> 16) & 31u;
        unsigned rot = (word >> 12) & 1u; /* 0 = 90 deg, 1 = 270 deg */
        if (sz == 0u || (sz == 3u && !q)) {
            return SOSETTA_RT_UNHANDLED;
        }
        uint32_t fpsr = st->fpsr;
        if (sz == 1u) {
            unsigned pairs = q ? 4u : 2u;
            uint16_t out[8] = {0};
            for (unsigned e = 0; e < pairs; e++) {
                uint16_t n_re = sosetta_rt_vget16(st, rn, 2u * e);
                uint16_t n_im = sosetta_rt_vget16(st, rn, 2u * e + 1u);
                uint16_t m_re = sosetta_rt_vget16(st, rm, 2u * e);
                uint16_t m_im = sosetta_rt_vget16(st, rm, 2u * e + 1u);
                uint16_t e1 = rot ? m_im : (uint16_t)(m_im ^ 0x8000u);
                uint16_t e2 = rot ? (uint16_t)(m_re ^ 0x8000u) : m_re;
                out[2u * e]      = sosetta_hw_fadd_f16(n_re, e1, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fadd_f16(n_im, e2, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < 2u * pairs; i++) sosetta_rt_vset16(st, rd, i, out[i]);
        } else if (sz == 2u) {
            unsigned pairs = q ? 2u : 1u;
            uint32_t out[4] = {0};
            for (unsigned e = 0; e < pairs; e++) {
                uint32_t n_re = sosetta_rt_vget32(st, rn, 2u * e);
                uint32_t n_im = sosetta_rt_vget32(st, rn, 2u * e + 1u);
                uint32_t m_re = sosetta_rt_vget32(st, rm, 2u * e);
                uint32_t m_im = sosetta_rt_vget32(st, rm, 2u * e + 1u);
                uint32_t e1 = rot ? m_im : (m_im ^ 0x80000000u);
                uint32_t e2 = rot ? (m_re ^ 0x80000000u) : m_re;
                out[2u * e]      = sosetta_hw_fadd_f32(n_re, e1, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fadd_f32(n_im, e2, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < 2u * pairs; i++) sosetta_rt_vset32(st, rd, i, out[i]);
        } else {
            uint64_t n_re = sosetta_rt_vget64(st, rn, 0u), n_im = sosetta_rt_vget64(st, rn, 1u);
            uint64_t m_re = sosetta_rt_vget64(st, rm, 0u), m_im = sosetta_rt_vget64(st, rm, 1u);
            uint64_t e1 = rot ? m_im : (m_im ^ (1ULL << 63));
            uint64_t e2 = rot ? (m_re ^ (1ULL << 63)) : m_re;
            uint64_t o_re = sosetta_hw_fadd_f64(n_re, e1, st->fpcr, &fpsr);
            uint64_t o_im = sosetta_hw_fadd_f64(n_im, e2, st->fpcr, &fpsr);
            sosetta_rt_vset64(st, rd, 0u, o_re);
            sosetta_rt_vset64(st, rd, 1u, o_im);
        }
        st->fpsr = fpsr;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* FCMLA (vector): 0 Q 1 01110 size 0 Rm 110 rot[1:0] 1 Rn Rd */
    if ((word & 0xBF20E400u) == 0x2E00C400u) {
        unsigned q = (word >> 30) & 1u;
        unsigned sz = (word >> 22) & 3u;
        unsigned rm = (word >> 16) & 31u;
        unsigned rot = (word >> 11) & 3u; /* 0=0, 1=90, 2=180, 3=270 */
        if (sz == 0u || (sz == 3u && !q)) {
            return SOSETTA_RT_UNHANDLED;
        }
        uint32_t fpsr = st->fpsr;
        if (sz == 1u) {
            unsigned pairs = q ? 4u : 2u;
            uint16_t out[8] = {0};
            for (unsigned e = 0; e < pairs; e++) {
                uint16_t d_re = sosetta_rt_vget16(st, rd, 2u * e);
                uint16_t d_im = sosetta_rt_vget16(st, rd, 2u * e + 1u);
                uint16_t n_re = sosetta_rt_vget16(st, rn, 2u * e);
                uint16_t n_im = sosetta_rt_vget16(st, rn, 2u * e + 1u);
                uint16_t m_re = sosetta_rt_vget16(st, rm, 2u * e);
                uint16_t m_im = sosetta_rt_vget16(st, rm, 2u * e + 1u);
                uint16_t a_re = (rot & 1u) ? n_im : n_re;
                uint16_t b_re = (rot == 0u) ? m_re : (rot == 1u) ? (uint16_t)(m_im ^ 0x8000u)
                              : (rot == 2u) ? (uint16_t)(m_re ^ 0x8000u) : m_im;
                uint16_t b_im = (rot == 0u) ? m_im : (rot == 1u) ? m_re
                              : (rot == 2u) ? (uint16_t)(m_im ^ 0x8000u) : (uint16_t)(m_re ^ 0x8000u);
                out[2u * e]      = sosetta_hw_fmadd_f16(d_re, a_re, b_re, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fmadd_f16(d_im, a_re, b_im, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < 2u * pairs; i++) sosetta_rt_vset16(st, rd, i, out[i]);
        } else if (sz == 2u) {
            unsigned pairs = q ? 2u : 1u;
            uint32_t out[4] = {0};
            for (unsigned e = 0; e < pairs; e++) {
                uint32_t d_re = sosetta_rt_vget32(st, rd, 2u * e);
                uint32_t d_im = sosetta_rt_vget32(st, rd, 2u * e + 1u);
                uint32_t n_re = sosetta_rt_vget32(st, rn, 2u * e);
                uint32_t n_im = sosetta_rt_vget32(st, rn, 2u * e + 1u);
                uint32_t m_re = sosetta_rt_vget32(st, rm, 2u * e);
                uint32_t m_im = sosetta_rt_vget32(st, rm, 2u * e + 1u);
                uint32_t a_re = (rot & 1u) ? n_im : n_re;
                uint32_t b_re = (rot == 0u) ? m_re : (rot == 1u) ? (m_im ^ 0x80000000u)
                              : (rot == 2u) ? (m_re ^ 0x80000000u) : m_im;
                uint32_t b_im = (rot == 0u) ? m_im : (rot == 1u) ? m_re
                              : (rot == 2u) ? (m_im ^ 0x80000000u) : (m_re ^ 0x80000000u);
                out[2u * e]      = sosetta_hw_fmadd_f32(d_re, a_re, b_re, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fmadd_f32(d_im, a_re, b_im, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < 2u * pairs; i++) sosetta_rt_vset32(st, rd, i, out[i]);
        } else {
            uint64_t d_re = sosetta_rt_vget64(st, rd, 0u), d_im = sosetta_rt_vget64(st, rd, 1u);
            uint64_t n_re = sosetta_rt_vget64(st, rn, 0u), n_im = sosetta_rt_vget64(st, rn, 1u);
            uint64_t m_re = sosetta_rt_vget64(st, rm, 0u), m_im = sosetta_rt_vget64(st, rm, 1u);
            uint64_t a_re = (rot & 1u) ? n_im : n_re;
            uint64_t b_re = (rot == 0u) ? m_re : (rot == 1u) ? (m_im ^ (1ULL << 63))
                          : (rot == 2u) ? (m_re ^ (1ULL << 63)) : m_im;
            uint64_t b_im = (rot == 0u) ? m_im : (rot == 1u) ? m_re
                          : (rot == 2u) ? (m_im ^ (1ULL << 63)) : (m_re ^ (1ULL << 63));
            uint64_t o_re = sosetta_hw_fmadd_f64(d_re, a_re, b_re, st->fpcr, &fpsr);
            uint64_t o_im = sosetta_hw_fmadd_f64(d_im, a_re, b_im, st->fpcr, &fpsr);
            sosetta_rt_vset64(st, rd, 0u, o_re);
            sosetta_rt_vset64(st, rd, 1u, o_im);
        }
        st->fpsr = fpsr;
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* FCMLA (by element): 0 Q 1 01111 size L M Rm 0 rot[1:0] 1 H 0 Rn Rd */
    if ((word & 0xBF009400u) == 0x2F001000u) {
        unsigned q = (word >> 30) & 1u;
        unsigned sz = (word >> 22) & 3u;
        unsigned lbit = (word >> 21) & 1u;
        unsigned mbit = (word >> 20) & 1u;
        unsigned rm_lo = (word >> 16) & 15u;
        unsigned rot = (word >> 13) & 3u;
        unsigned hbit = (word >> 11) & 1u;
        uint32_t fpsr = st->fpsr;
        if (sz == 1u) {
            if (mbit || (!q && hbit)) {
                return SOSETTA_RT_UNHANDLED;
            }
            unsigned rm = rm_lo;
            unsigned idx = (hbit << 1) | lbit;
            unsigned pairs = q ? 4u : 2u;
            uint16_t m_re = sosetta_rt_vget16(st, rm, 2u * idx);
            uint16_t m_im = sosetta_rt_vget16(st, rm, 2u * idx + 1u);
            uint16_t out[8] = {0};
            for (unsigned e = 0; e < pairs; e++) {
                uint16_t d_re = sosetta_rt_vget16(st, rd, 2u * e);
                uint16_t d_im = sosetta_rt_vget16(st, rd, 2u * e + 1u);
                uint16_t n_re = sosetta_rt_vget16(st, rn, 2u * e);
                uint16_t n_im = sosetta_rt_vget16(st, rn, 2u * e + 1u);
                uint16_t a_re = (rot & 1u) ? n_im : n_re;
                uint16_t b_re = (rot == 0u) ? m_re : (rot == 1u) ? (uint16_t)(m_im ^ 0x8000u)
                              : (rot == 2u) ? (uint16_t)(m_re ^ 0x8000u) : m_im;
                uint16_t b_im = (rot == 0u) ? m_im : (rot == 1u) ? m_re
                              : (rot == 2u) ? (uint16_t)(m_im ^ 0x8000u) : (uint16_t)(m_re ^ 0x8000u);
                out[2u * e]      = sosetta_hw_fmadd_f16(d_re, a_re, b_re, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fmadd_f16(d_im, a_re, b_im, st->fpcr, &fpsr);
            }
            sosetta_rt_vzero(st, rd);
            for (unsigned i = 0; i < 2u * pairs; i++) sosetta_rt_vset16(st, rd, i, out[i]);
            st->fpsr = fpsr;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (sz == 2u && q == 1u && lbit == 0u) {
            unsigned rm = (mbit << 4) | rm_lo;
            unsigned idx = hbit;
            uint32_t m_re = sosetta_rt_vget32(st, rm, 2u * idx);
            uint32_t m_im = sosetta_rt_vget32(st, rm, 2u * idx + 1u);
            uint32_t out[4] = {0};
            for (unsigned e = 0; e < 2u; e++) {
                uint32_t d_re = sosetta_rt_vget32(st, rd, 2u * e);
                uint32_t d_im = sosetta_rt_vget32(st, rd, 2u * e + 1u);
                uint32_t n_re = sosetta_rt_vget32(st, rn, 2u * e);
                uint32_t n_im = sosetta_rt_vget32(st, rn, 2u * e + 1u);
                uint32_t a_re = (rot & 1u) ? n_im : n_re;
                uint32_t b_re = (rot == 0u) ? m_re : (rot == 1u) ? (m_im ^ 0x80000000u)
                              : (rot == 2u) ? (m_re ^ 0x80000000u) : m_im;
                uint32_t b_im = (rot == 0u) ? m_im : (rot == 1u) ? m_re
                              : (rot == 2u) ? (m_im ^ 0x80000000u) : (m_re ^ 0x80000000u);
                out[2u * e]      = sosetta_hw_fmadd_f32(d_re, a_re, b_re, st->fpcr, &fpsr);
                out[2u * e + 1u] = sosetta_hw_fmadd_f32(d_im, a_re, b_im, st->fpcr, &fpsr);
            }
            for (unsigned i = 0; i < 4u; i++) sosetta_rt_vset32(st, rd, i, out[i]);
            st->fpsr = fpsr;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    return SOSETTA_RT_UNHANDLED;
}

#endif /* defined(__aarch64__) && !defined(SOSETTA_RT_NO_HW_FP) */

/* --- System instructions: FEAT_SB, FEAT_ECV, FEAT_DIT, FEAT_SSBS -------- */

static inline int sosetta_rt_emul_system(struct sosetta_rt_state *st, uint32_t word,
                                         const struct sosetta_rt_ops *ops, uint32_t policy) {
    /* FEAT_SB: SB (0xD50330FF) */
    if (word == 0xD50330FFu && (policy & SOSETTA_RT_FEAT_SB)) {
#if defined(__aarch64__)
        __asm__ volatile("dsb sy\nisb" ::: "memory");
#endif
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* FEAT_ECV: MRS Xt, CNTVCTSS_EL0 (0xD53BE0C0|Rt) or CNTVCT_EL0 (0xD53BE040|Rt) */
    if (((word & 0xFFFFFFE0u) == 0xD53BE0C0u || (word & 0xFFFFFFE0u) == 0xD53BE040u)
        && (policy & SOSETTA_RT_FEAT_ECV)) {
        uint64_t v = 0;
        if (ops && ops->read_cntvct) {
            v = ops->read_cntvct(ops->ctx);
        } else {
#if defined(__aarch64__)
            __asm__ volatile("isb\nmrs %0, cntvct_el0" : "=r"(v) :: "memory");
#endif
        }
        sosetta_rt_set_x_zr(st, word & 31u, v);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    /* FEAT_ECV: MRS Xt, CNTPCTSS_EL0 (0xD53BE0A0|Rt) or CNTPCT_EL0 (0xD53BE020|Rt) */
    if (((word & 0xFFFFFFE0u) == 0xD53BE0A0u || (word & 0xFFFFFFE0u) == 0xD53BE020u)
        && (policy & SOSETTA_RT_FEAT_ECV)) {
        uint64_t v = 0;
        if (ops && ops->read_cntpct) {
            v = ops->read_cntpct(ops->ctx);
        } else {
#if defined(__aarch64__)
            __asm__ volatile("isb\nmrs %0, cntpct_el0" : "=r"(v) :: "memory");
#endif
        }
        sosetta_rt_set_x_zr(st, word & 31u, v);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* FEAT_DIT: MSR DIT, #imm (op1=3,CRn=4,CRm=imm,op2=2: 0xD503405F | imm<<8),
       MRS Xt, DIT (0xD53B42A0 | Rt), MSR DIT, Xt (0xD51B42A0 | Rt) */
    if (policy & SOSETTA_RT_FEAT_DIT) {
        if ((word & 0xFFFFF0FFu) == 0xD503405Fu) {
            unsigned imm = (word >> 8) & 15u;
            if (imm & 1u) st->virt_pstate |= SOSETTA_RT_PSTATE_DIT_BIT;
            else          st->virt_pstate &= ~SOSETTA_RT_PSTATE_DIT_BIT;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFFFFFE0u) == 0xD53B42A0u) {
            sosetta_rt_set_x_zr(st, word & 31u, (uint64_t)(st->virt_pstate & SOSETTA_RT_PSTATE_DIT_BIT));
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFFFFFE0u) == 0xD51B42A0u) {
            uint64_t v = sosetta_rt_get_x_zr(st, word & 31u);
            if (v & SOSETTA_RT_PSTATE_DIT_BIT) st->virt_pstate |= SOSETTA_RT_PSTATE_DIT_BIT;
            else                               st->virt_pstate &= ~SOSETTA_RT_PSTATE_DIT_BIT;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    /* FEAT_SSBS: MSR SSBS, #imm (op1=3,CRn=4,CRm=imm,op2=1: 0xD503403F | imm<<8),
       MRS Xt, SSBS (0xD53B42C0 | Rt), MSR SSBS, Xt (0xD51B42C0 | Rt) */
    if (policy & SOSETTA_RT_FEAT_SSBS) {
        if ((word & 0xFFFFF0FFu) == 0xD503403Fu) {
            unsigned imm = (word >> 8) & 15u;
            if (imm & 1u) st->virt_pstate |= SOSETTA_RT_PSTATE_SSBS_BIT;
            else          st->virt_pstate &= ~SOSETTA_RT_PSTATE_SSBS_BIT;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFFFFFE0u) == 0xD53B42C0u) {
            sosetta_rt_set_x_zr(st, word & 31u, (uint64_t)(st->virt_pstate & SOSETTA_RT_PSTATE_SSBS_BIT));
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFFFFFE0u) == 0xD51B42C0u) {
            uint64_t v = sosetta_rt_get_x_zr(st, word & 31u);
            if (v & SOSETTA_RT_PSTATE_SSBS_BIT) st->virt_pstate |= SOSETTA_RT_PSTATE_SSBS_BIT;
            else                                st->virt_pstate &= ~SOSETTA_RT_PSTATE_SSBS_BIT;
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_CSSC: ABS, CNT, CTZ, SMAX/SMIN/UMAX/UMIN (reg & imm) ---------- */

static inline int sosetta_rt_emul_cssc(struct sosetta_rt_state *st, uint32_t word) {
    unsigned sf = word >> 31;
    unsigned rn = (word >> 5) & 31u;
    unsigned rd = word & 31u;

    /* 1-source: CTZ (0x5AC01800), CNT (0x5AC01C00), ABS (0x5AC02000) */
    if ((word & 0x7FFFFC00u) == 0x5AC01800u) {
        uint64_t v = sosetta_rt_get_x_zr(st, rn);
        uint64_t r;
        if (sf) {
            r = v ? (uint64_t)__builtin_ctzll(v) : 64ULL;
        } else {
            uint32_t v32 = (uint32_t)v;
            r = v32 ? (uint64_t)__builtin_ctz(v32) : 32ULL;
        }
        sosetta_rt_set_x_zr(st, rd, r);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0x7FFFFC00u) == 0x5AC01C00u) {
        uint64_t v = sosetta_rt_get_x_zr(st, rn);
        uint64_t r = sf ? (uint64_t)__builtin_popcountll(v) : (uint64_t)__builtin_popcount((uint32_t)v);
        sosetta_rt_set_x_zr(st, rd, r);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0x7FFFFC00u) == 0x5AC02000u) {
        uint64_t v = sosetta_rt_get_x_zr(st, rn);
        uint64_t r;
        if (sf) {
            int64_t s = (int64_t)v;
            r = s < 0 ? (uint64_t)(0ULL - v) : v;
        } else {
            uint32_t v32 = (uint32_t)v;
            int32_t s = (int32_t)v32;
            r = (uint64_t)(s < 0 ? (uint32_t)(0u - v32) : v32);
        }
        sosetta_rt_set_x_zr(st, rd, r);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* 2-source register: SMAX(0), UMAX(1), SMIN(2), UMIN(3) at 0x1AC06000 */
    if ((word & 0x7FE0F000u) == 0x1AC06000u) {
        unsigned op = (word >> 10) & 3u;
        unsigned rm = (word >> 16) & 31u;
        uint64_t a = sosetta_rt_get_x_zr(st, rn);
        uint64_t b = sosetta_rt_get_x_zr(st, rm);
        uint64_t r = 0;
        if (sf) {
            if (op == 0u)      r = ((int64_t)a > (int64_t)b) ? a : b;
            else if (op == 1u) r = (a > b) ? a : b;
            else if (op == 2u) r = ((int64_t)a < (int64_t)b) ? a : b;
            else               r = (a < b) ? a : b;
        } else {
            uint32_t a32 = (uint32_t)a, b32 = (uint32_t)b;
            if (op == 0u)      r = ((int32_t)a32 > (int32_t)b32) ? a32 : b32;
            else if (op == 1u) r = (a32 > b32) ? a32 : b32;
            else if (op == 2u) r = ((int32_t)a32 < (int32_t)b32) ? a32 : b32;
            else               r = (a32 < b32) ? a32 : b32;
        }
        sosetta_rt_set_x_zr(st, rd, r);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* Immediate: SMAX(0), UMAX(1), SMIN(2), UMIN(3) at 0x11C00000 | op<<18 */
    if ((word & 0x7FF00000u) == 0x11C00000u) {
        unsigned op = (word >> 18) & 3u;
        uint32_t imm8 = (word >> 10) & 0xFFu;
        uint64_t a = sosetta_rt_get_x_zr(st, rn);
        uint64_t r = 0;
        if (op == 0u || op == 2u) {
            int64_t simm = sosetta_rt_sext(imm8, 8u);
            if (sf) {
                int64_t sa = (int64_t)a;
                r = (op == 0u) ? (uint64_t)(sa > simm ? sa : simm)
                               : (uint64_t)(sa < simm ? sa : simm);
            } else {
                int32_t sa = (int32_t)(uint32_t)a;
                int32_t si = (int32_t)simm;
                r = (uint64_t)(uint32_t)((op == 0u) ? (sa > si ? sa : si)
                                                    : (sa < si ? sa : si));
            }
        } else {
            uint64_t uimm = (uint64_t)imm8;
            if (sf) {
                r = (op == 1u) ? (a > uimm ? a : uimm) : (a < uimm ? a : uimm);
            } else {
                uint32_t ua = (uint32_t)a;
                r = (uint64_t)((op == 1u) ? (ua > imm8 ? ua : imm8)
                                          : (ua < imm8 ? ua : imm8));
            }
        }
        sosetta_rt_set_x_zr(st, rd, r);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    return SOSETTA_RT_UNHANDLED;
}

/* --- FEAT_LSE2: Alignment-fault fallback (SIGBUS / DFSC_ALIGNMENT) ------ */

static inline int sosetta_rt_emulate_align(struct sosetta_rt_state *st, uint32_t word,
                                           const struct sosetta_rt_ops *ops, uint32_t policy) {
    if (!(policy & SOSETTA_RT_FEAT_LSE2)) {
        return SOSETTA_RT_UNHANDLED;
    }
    unsigned size = word >> 30;
    size_t nbytes = (size_t)1u << size;
    unsigned rn = (word >> 5) & 31u;
    unsigned rt = word & 31u;
    uint64_t addr = sosetta_rt_get_x_sp(st, rn);

    /* LDAR / LDARH / LDARB (0x08DFFC00) or LDAPR / LDAPRH / LDAPRB (0x38BFC000) */
    if ((word & 0x3FFFFC00u) == 0x08DFFC00u || (word & 0x3FFFFC00u) == 0x38BFC000u) {
        uint8_t buf[8] = {0};
        if (sosetta_rt_read_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        uint64_t val = 0;
        for (size_t i = 0; i < nbytes; i++) val |= ((uint64_t)buf[i]) << (i * 8u);
        sosetta_rt_set_x_zr(st, rt, val);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* STLR / STLRH / STLRB (0x089FFC00) */
    if ((word & 0x3FFFFC00u) == 0x089FFC00u) {
        uint64_t val = sosetta_rt_get_x_zr(st, rt);
        uint8_t buf[8];
        for (size_t i = 0; i < nbytes; i++) buf[i] = (uint8_t)(val >> (i * 8u));
        if (sosetta_rt_write_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    /* CAS / CASA / CASL / CASAL (size 0..3): 0x08A07C00 mask 0x3FA07C00 */
    if ((word & 0x3FA07C00u) == 0x08A07C00u) {
        unsigned rs = (word >> 16) & 31u;
        int acquire = (int)((word >> 22) & 1u);
        int release = (int)((word >> 15) & 1u);
        uint64_t expected = sosetta_rt_get_x_zr(st, rs);
        uint64_t desired = sosetta_rt_get_x_zr(st, rt);
        uint64_t mask = (size == 3u) ? ~0ULL : ((1ULL << (nbytes * 8u)) - 1ULL);
        uint8_t buf[8] = {0};

        if (ops && ops->lock) ops->lock(ops->ctx);
        int rc = sosetta_rt_read_mem(ops, addr, buf, nbytes, acquire);
        if (rc == 0) {
            uint64_t cur = 0;
            for (size_t i = 0; i < nbytes; i++) cur |= ((uint64_t)buf[i]) << (i * 8u);
            if ((cur & mask) == (expected & mask)) {
                uint8_t wbuf[8];
                for (size_t i = 0; i < nbytes; i++) wbuf[i] = (uint8_t)(desired >> (i * 8u));
                rc = sosetta_rt_write_mem(ops, addr, wbuf, nbytes, release);
            }
            if (rc == 0) {
                sosetta_rt_set_x_zr(st, rs, cur & mask);
            }
        }
        if (ops && ops->unlock) ops->unlock(ops->ctx);
        if (rc != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }

    return SOSETTA_RT_UNHANDLED;
}

/* --- Unified Tier 1 Undefined-Instruction Dispatcher --------------------- */

static inline int sosetta_rt_emulate(struct sosetta_rt_state *st, uint32_t word,
                                     const struct sosetta_rt_ops *ops, uint32_t policy) {
    int rc;

    if ((policy & SOSETTA_RT_FEAT_LRCPC2) && (rc = sosetta_rt_emul_lrcpc2(st, word, ops)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & SOSETTA_RT_FEAT_JSCVT) && (rc = sosetta_rt_emul_jscvt(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & (SOSETTA_RT_FEAT_FLAGM | SOSETTA_RT_FEAT_FLAGM2)) &&
        (rc = sosetta_rt_emul_flagm(st, word, policy)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & SOSETTA_RT_FEAT_SHA3) && (rc = sosetta_rt_emul_sha3(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & SOSETTA_RT_FEAT_SHA512) && (rc = sosetta_rt_emul_sha512(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & SOSETTA_RT_FEAT_FRINTTS) && (rc = sosetta_rt_emul_frintts(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
#if defined(__aarch64__) && !defined(SOSETTA_RT_NO_HW_FP)
    if ((policy & SOSETTA_RT_FEAT_FCMA) && (rc = sosetta_rt_emul_fcma(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
#endif
    if ((policy & (SOSETTA_RT_FEAT_SB | SOSETTA_RT_FEAT_ECV | SOSETTA_RT_FEAT_DIT | SOSETTA_RT_FEAT_SSBS)) &&
        (rc = sosetta_rt_emul_system(st, word, ops, policy)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    if ((policy & SOSETTA_RT_FEAT_CSSC) && (rc = sosetta_rt_emul_cssc(st, word)) != SOSETTA_RT_UNHANDLED) {
        return rc;
    }
    return SOSETTA_RT_UNHANDLED;
}


/* --- Integer-Only Zero-FP-Copy Fast Path (v0.6.0) ------------------------ */

static inline uint64_t sosetta_rt_int_get_x_zr(const struct sosetta_rt_int_state *st, unsigned reg) {
    return reg == 31u ? 0ULL : st->x[reg];
}

static inline uint64_t sosetta_rt_int_get_x_sp(const struct sosetta_rt_int_state *st, unsigned reg) {
    return reg == 31u ? st->sp : st->x[reg];
}

static inline void sosetta_rt_int_set_x_zr(struct sosetta_rt_int_state *st, unsigned reg, uint64_t val) {
    if (reg < 31u) {
        st->x[reg] = val;
    }
}

static inline void sosetta_rt_int_set_nzcv(struct sosetta_rt_int_state *st, uint32_t nzcv) {
    st->pstate = (st->pstate & 0x0FFFFFFFu) | (nzcv & 0xF0000000u);
}

static inline int sosetta_rt_word_needs_fp(uint32_t word, uint32_t policy) {
    if ((policy & SOSETTA_RT_FEAT_JSCVT) && (word & 0xFFFFFC00u) == 0x1E7E0000u) {
        return 1;
    }
    if ((policy & SOSETTA_RT_FEAT_SHA3) && (word & 0xFF000000u) == 0xCE000000u) {
        if ((word & 0xFFE08000u) == 0xCE000000u ||
            (word & 0xFFE08000u) == 0xCE200000u ||
            (word & 0xFFE0FC00u) == 0xCE608C00u ||
            (word & 0xFFE00000u) == 0xCE800000u) {
            return 1;
        }
    }
    if ((policy & SOSETTA_RT_FEAT_SHA512) &&
        ((word & 0xFFE0FC00u) == 0xCE608000u ||
         (word & 0xFFE0FC00u) == 0xCE608400u ||
         (word & 0xFFFFFC00u) == 0xCEC08000u ||
         (word & 0xFFE0FC00u) == 0xCE608800u)) {
        return 1;
    }
    if (policy & SOSETTA_RT_FEAT_FRINTTS) {
        if ((word & 0xFFBE7C00u) == 0x1E284000u) {
            return 1;
        }
        if ((word & 0x9FBFEC00u) == 0x0E21E800u) {
            unsigned q = (word >> 30) & 1u;
            unsigned is_double = (word >> 22) & 1u;
            if (!(is_double && !q)) {
                return 1;
            }
        }
    }
    if (policy & SOSETTA_RT_FEAT_FCMA) {
        if ((word & 0xBF20EC00u) == 0x2E00E400u || (word & 0xBF20E400u) == 0x2E00C400u) {
            unsigned q = (word >> 30) & 1u;
            unsigned sz = (word >> 22) & 3u;
            if (sz != 0u && !(sz == 3u && !q)) {
                return 1;
            }
        }
        if ((word & 0xBF009400u) == 0x2F001000u) {
            unsigned q = (word >> 30) & 1u;
            unsigned sz = (word >> 22) & 3u;
            unsigned lbit = (word >> 21) & 1u;
            unsigned mbit = (word >> 20) & 1u;
            unsigned hbit = (word >> 11) & 1u;
            if ((sz == 1u && mbit == 0u && (q || hbit == 0u)) ||
                (sz == 2u && q && lbit == 0u)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int sosetta_rt_emulate_align_int_only(struct sosetta_rt_int_state *st,
                                                    uint32_t word,
                                                    const struct sosetta_rt_ops *ops,
                                                    uint32_t policy) {
    if (!(policy & SOSETTA_RT_FEAT_LSE2)) {
        return SOSETTA_RT_UNHANDLED;
    }
    unsigned size = word >> 30;
    size_t nbytes = (size_t)1u << size;
    unsigned rn = (word >> 5) & 31u;
    unsigned rt = word & 31u;
    uint64_t addr = sosetta_rt_int_get_x_sp(st, rn);

    if ((word & 0x3FFFFC00u) == 0x08DFFC00u || (word & 0x3FFFFC00u) == 0x38BFC000u) {
        uint8_t buf[8] = {0};
        if (sosetta_rt_read_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        uint64_t val = 0;
        for (size_t i = 0; i < nbytes; i++) val |= ((uint64_t)buf[i]) << (i * 8u);
        sosetta_rt_int_set_x_zr(st, rt, val);
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0x3FFFFC00u) == 0x089FFC00u) {
        uint64_t val = sosetta_rt_int_get_x_zr(st, rt);
        uint8_t buf[8];
        for (size_t i = 0; i < nbytes; i++) buf[i] = (uint8_t)(val >> (i * 8u));
        if (sosetta_rt_write_mem(ops, addr, buf, nbytes, 1) != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    if ((word & 0x3FA07C00u) == 0x08A07C00u) {
        unsigned rs = (word >> 16) & 31u;
        int acquire = (int)((word >> 22) & 1u);
        int release = (int)((word >> 15) & 1u);
        uint64_t expected = sosetta_rt_int_get_x_zr(st, rs);
        uint64_t desired = sosetta_rt_int_get_x_zr(st, rt);
        uint64_t mask = (size == 3u) ? ~0ULL : ((1ULL << (nbytes * 8u)) - 1ULL);
        uint8_t buf[8] = {0};

        if (ops && ops->lock) ops->lock(ops->ctx);
        int rc = sosetta_rt_read_mem(ops, addr, buf, nbytes, acquire);
        if (rc == 0) {
            uint64_t cur = 0;
            for (size_t i = 0; i < nbytes; i++) cur |= ((uint64_t)buf[i]) << (i * 8u);
            if ((cur & mask) == (expected & mask)) {
                uint8_t wbuf[8];
                for (size_t i = 0; i < nbytes; i++) wbuf[i] = (uint8_t)(desired >> (i * 8u));
                rc = sosetta_rt_write_mem(ops, addr, wbuf, nbytes, release);
            }
            if (rc == 0) {
                sosetta_rt_int_set_x_zr(st, rs, cur & mask);
            }
        }
        if (ops && ops->unlock) ops->unlock(ops->ctx);
        if (rc != 0) {
            return SOSETTA_RT_MEM_FAULT;
        }
        st->pc += 4u;
        return SOSETTA_RT_HANDLED;
    }
    return SOSETTA_RT_UNHANDLED;
}

static inline int sosetta_rt_emulate_int_only(struct sosetta_rt_int_state *st,
                                              uint32_t word,
                                              const struct sosetta_rt_ops *ops,
                                              uint32_t policy) {
    /* 1. FEAT_LRCPC2 */
    if ((policy & SOSETTA_RT_FEAT_LRCPC2) && (word & 0x3F200C00u) == 0x19000000u) {
        unsigned size = word >> 30;
        unsigned opc = (word >> 22) & 3u;
        if (!((opc == 2u && size == 3u) || (opc == 3u && size >= 2u))) {
            int64_t imm9 = sosetta_rt_sext((word >> 12) & 0x1FFu, 9u);
            unsigned rn = (word >> 5) & 31u;
            unsigned rt = word & 31u;
            uint64_t addr = sosetta_rt_int_get_x_sp(st, rn) + (uint64_t)imm9;
            size_t nbytes = (size_t)1u << size;
            if (opc == 0u) {
                uint64_t val = sosetta_rt_int_get_x_zr(st, rt);
                uint8_t buf[8];
                for (size_t i = 0; i < nbytes; i++) buf[i] = (uint8_t)(val >> (i * 8u));
                if (sosetta_rt_write_mem(ops, addr, buf, nbytes, 1) != 0) {
                    return SOSETTA_RT_MEM_FAULT;
                }
            } else {
                uint8_t buf[8] = {0};
                if (sosetta_rt_read_mem(ops, addr, buf, nbytes, 1) != 0) {
                    return SOSETTA_RT_MEM_FAULT;
                }
                uint64_t raw = 0;
                for (size_t i = 0; i < nbytes; i++) raw |= ((uint64_t)buf[i]) << (i * 8u);
                if (opc == 2u) {
                    raw = (uint64_t)sosetta_rt_sext(raw, (unsigned)(nbytes * 8u));
                } else if (opc == 3u) {
                    raw = (uint64_t)(uint32_t)(int32_t)sosetta_rt_sext(raw, (unsigned)(nbytes * 8u));
                }
                sosetta_rt_int_set_x_zr(st, rt, raw);
            }
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    /* 2. FEAT_FlagM / FEAT_FlagM2 */
    if (policy & (SOSETTA_RT_FEAT_FLAGM | SOSETTA_RT_FEAT_FLAGM2)) {
        if (word == 0xD500401Fu && (policy & SOSETTA_RT_FEAT_FLAGM)) {
            st->pstate ^= (1u << 29);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (word == 0xD500403Fu && (policy & SOSETTA_RT_FEAT_FLAGM2)) {
            unsigned z = (st->pstate >> 30) & 1u;
            unsigned c = (st->pstate >> 29) & 1u;
            static const uint32_t map[4] = { 0x8u, 0x2u, 0x3u, 0x6u };
            sosetta_rt_int_set_nzcv(st, map[(z << 1) | c] << 28);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (word == 0xD500405Fu && (policy & SOSETTA_RT_FEAT_FLAGM2)) {
            unsigned z = (st->pstate >> 30) & 1u;
            unsigned c = (st->pstate >> 29) & 1u;
            unsigned v = (st->pstate >> 28) & 1u;
            unsigned nz = z | v;
            unsigned nc = c & (v ^ 1u);
            sosetta_rt_int_set_nzcv(st, (nz << 30) | (nc << 29));
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFE07C10u) == 0xBA000400u && (policy & SOSETTA_RT_FEAT_FLAGM)) {
            unsigned shift = (word >> 15) & 63u;
            unsigned rn = (word >> 5) & 31u;
            unsigned mask = word & 15u;
            uint64_t val = sosetta_rt_ror64(sosetta_rt_int_get_x_zr(st, rn), shift);
            unsigned flags = (st->pstate >> 28) & 15u;
            flags = (flags & ~mask) | (((unsigned)val & 15u) & mask);
            sosetta_rt_int_set_nzcv(st, flags << 28);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0xFFFFBC1Fu) == 0x3A00080Du && (policy & SOSETTA_RT_FEAT_FLAGM)) {
            unsigned wide = (word >> 14) & 1u;
            unsigned rn = (word >> 5) & 31u;
            uint32_t val = (uint32_t)sosetta_rt_int_get_x_zr(st, rn);
            unsigned msb = wide ? 15u : 7u;
            uint32_t low = val & ((1u << (msb + 1u)) - 1u);
            unsigned n = (val >> msb) & 1u;
            unsigned z = (low == 0u) ? 1u : 0u;
            unsigned v = ((val >> (msb + 1u)) ^ (val >> msb)) & 1u;
            unsigned c = (st->pstate >> 29) & 1u;
            sosetta_rt_int_set_nzcv(st, (n << 31) | (z << 30) | (c << 29) | (v << 28));
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    /* 3. System instructions: FEAT_SB, FEAT_ECV, FEAT_DIT, FEAT_SSBS */
    if (policy & (SOSETTA_RT_FEAT_SB | SOSETTA_RT_FEAT_ECV | SOSETTA_RT_FEAT_DIT | SOSETTA_RT_FEAT_SSBS)) {
        if (word == 0xD50330FFu && (policy & SOSETTA_RT_FEAT_SB)) {
#if defined(__aarch64__)
            __asm__ volatile("dsb sy\nisb" ::: "memory");
#endif
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (((word & 0xFFFFFFE0u) == 0xD53BE0C0u || (word & 0xFFFFFFE0u) == 0xD53BE040u) &&
            (policy & SOSETTA_RT_FEAT_ECV)) {
            uint64_t v = 0;
            if (ops && ops->read_cntvct) {
                v = ops->read_cntvct(ops->ctx);
            } else {
#if defined(__aarch64__)
                __asm__ volatile("isb\nmrs %0, cntvct_el0" : "=r"(v) :: "memory");
#endif
            }
            sosetta_rt_int_set_x_zr(st, word & 31u, v);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (((word & 0xFFFFFFE0u) == 0xD53BE0A0u || (word & 0xFFFFFFE0u) == 0xD53BE020u) &&
            (policy & SOSETTA_RT_FEAT_ECV)) {
            uint64_t v = 0;
            if (ops && ops->read_cntpct) {
                v = ops->read_cntpct(ops->ctx);
            } else {
#if defined(__aarch64__)
                __asm__ volatile("isb\nmrs %0, cntpct_el0" : "=r"(v) :: "memory");
#endif
            }
            sosetta_rt_int_set_x_zr(st, word & 31u, v);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if (policy & SOSETTA_RT_FEAT_DIT) {
            if ((word & 0xFFFFF0FFu) == 0xD503405Fu) {
                unsigned imm = (word >> 8) & 15u;
                if (imm & 1u) st->virt_pstate |= SOSETTA_RT_PSTATE_DIT_BIT;
                else          st->virt_pstate &= ~SOSETTA_RT_PSTATE_DIT_BIT;
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
            if ((word & 0xFFFFFFE0u) == 0xD53B42A0u) {
                sosetta_rt_int_set_x_zr(st, word & 31u, (uint64_t)(st->virt_pstate & SOSETTA_RT_PSTATE_DIT_BIT));
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
            if ((word & 0xFFFFFFE0u) == 0xD51B42A0u) {
                uint64_t v = sosetta_rt_int_get_x_zr(st, word & 31u);
                if (v & SOSETTA_RT_PSTATE_DIT_BIT) st->virt_pstate |= SOSETTA_RT_PSTATE_DIT_BIT;
                else                               st->virt_pstate &= ~SOSETTA_RT_PSTATE_DIT_BIT;
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
        }
        if (policy & SOSETTA_RT_FEAT_SSBS) {
            if ((word & 0xFFFFF0FFu) == 0xD503403Fu) {
                unsigned imm = (word >> 8) & 15u;
                if (imm & 1u) st->virt_pstate |= SOSETTA_RT_PSTATE_SSBS_BIT;
                else          st->virt_pstate &= ~SOSETTA_RT_PSTATE_SSBS_BIT;
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
            if ((word & 0xFFFFFFE0u) == 0xD53B42C0u) {
                sosetta_rt_int_set_x_zr(st, word & 31u, (uint64_t)(st->virt_pstate & SOSETTA_RT_PSTATE_SSBS_BIT));
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
            if ((word & 0xFFFFFFE0u) == 0xD51B42C0u) {
                uint64_t v = sosetta_rt_int_get_x_zr(st, word & 31u);
                if (v & SOSETTA_RT_PSTATE_SSBS_BIT) st->virt_pstate |= SOSETTA_RT_PSTATE_SSBS_BIT;
                else                                st->virt_pstate &= ~SOSETTA_RT_PSTATE_SSBS_BIT;
                st->pc += 4u;
                return SOSETTA_RT_HANDLED;
            }
        }
    }

    /* 4. FEAT_CSSC */
    if (policy & SOSETTA_RT_FEAT_CSSC) {
        unsigned sf = word >> 31;
        unsigned rn = (word >> 5) & 31u;
        unsigned rd = word & 31u;
        if ((word & 0x7FFFFC00u) == 0x5AC01800u) {
            uint64_t v = sosetta_rt_int_get_x_zr(st, rn);
            uint64_t r = sf ? (v ? (uint64_t)__builtin_ctzll(v) : 64ULL)
                            : (((uint32_t)v) ? (uint64_t)__builtin_ctz((uint32_t)v) : 32ULL);
            sosetta_rt_int_set_x_zr(st, rd, r);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0x7FFFFC00u) == 0x5AC01C00u) {
            uint64_t v = sosetta_rt_int_get_x_zr(st, rn);
            uint64_t r = sf ? (uint64_t)__builtin_popcountll(v)
                            : (uint64_t)__builtin_popcount((uint32_t)v);
            sosetta_rt_int_set_x_zr(st, rd, r);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0x7FFFFC00u) == 0x5AC02000u) {
            uint64_t v = sosetta_rt_int_get_x_zr(st, rn);
            uint64_t r;
            if (sf) {
                r = ((int64_t)v < 0) ? (uint64_t)(0ULL - v) : v;
            } else {
                uint32_t v32 = (uint32_t)v;
                r = (uint64_t)(((int32_t)v32 < 0) ? (uint32_t)(0u - v32) : v32);
            }
            sosetta_rt_int_set_x_zr(st, rd, r);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0x7FE0F000u) == 0x1AC06000u) {
            unsigned op = (word >> 10) & 3u;
            unsigned rm = (word >> 16) & 31u;
            uint64_t a = sosetta_rt_int_get_x_zr(st, rn);
            uint64_t b = sosetta_rt_int_get_x_zr(st, rm);
            uint64_t r = 0;
            if (sf) {
                if (op == 0u)      r = ((int64_t)a > (int64_t)b) ? a : b;
                else if (op == 1u) r = (a > b) ? a : b;
                else if (op == 2u) r = ((int64_t)a < (int64_t)b) ? a : b;
                else               r = (a < b) ? a : b;
            } else {
                uint32_t a32 = (uint32_t)a, b32 = (uint32_t)b;
                if (op == 0u)      r = ((int32_t)a32 > (int32_t)b32) ? a32 : b32;
                else if (op == 1u) r = (a32 > b32) ? a32 : b32;
                else if (op == 2u) r = ((int32_t)a32 < (int32_t)b32) ? a32 : b32;
                else               r = (a32 < b32) ? a32 : b32;
            }
            sosetta_rt_int_set_x_zr(st, rd, r);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
        if ((word & 0x7FF00000u) == 0x11C00000u) {
            unsigned op = (word >> 18) & 3u;
            uint32_t imm8 = (word >> 10) & 0xFFu;
            uint64_t a = sosetta_rt_int_get_x_zr(st, rn);
            uint64_t r = 0;
            if (op == 0u || op == 2u) {
                int64_t simm = sosetta_rt_sext(imm8, 8u);
                if (sf) {
                    int64_t sa = (int64_t)a;
                    r = (op == 0u) ? (uint64_t)(sa > simm ? sa : simm)
                                   : (uint64_t)(sa < simm ? sa : simm);
                } else {
                    int32_t sa = (int32_t)(uint32_t)a;
                    int32_t si = (int32_t)simm;
                    r = (uint64_t)(uint32_t)((op == 0u) ? (sa > si ? sa : si)
                                                        : (sa < si ? sa : si));
                }
            } else {
                uint64_t uimm = (uint64_t)imm8;
                if (sf) {
                    r = (op == 1u) ? (a > uimm ? a : uimm) : (a < uimm ? a : uimm);
                } else {
                    uint32_t ua = (uint32_t)a;
                    r = (uint64_t)((op == 1u) ? (ua > imm8 ? ua : imm8)
                                              : (ua < imm8 ? ua : imm8));
                }
            }
            sosetta_rt_int_set_x_zr(st, rd, r);
            st->pc += 4u;
            return SOSETTA_RT_HANDLED;
        }
    }

    if (sosetta_rt_word_needs_fp(word, policy)) {
        return SOSETTA_RT_NEEDS_FP;
    }
    return SOSETTA_RT_UNHANDLED;
}

#endif /* SOSETTA_RT_EMULATE_H */
