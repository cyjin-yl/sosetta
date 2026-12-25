// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// C-ABI FFI header for pure-Rust #![no_std] libsosetta_rt.a in XNU 12377 EL1
// (osfmk/arm64/sleh.c) and freestanding AArch64 runtimes.
//
// Matches sosetta/crates/sosetta-rt/src/{emulate,ffi,jit}.rs byte-for-byte
// (sizeof(struct sosetta_rt_state) == 800, align == 16, zero hardware FP in EL1).

#ifndef SOSETTA_RT_FFI_H
#define SOSETTA_RT_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOSETTA_RT_UNHANDLED   0
#define SOSETTA_RT_HANDLED     1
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

struct sosetta_rt_ops {
    void *ctx;
    int (*read_mem)(void *ctx, uint64_t addr, void *dst, size_t size, int acquire);
    int (*write_mem)(void *ctx, uint64_t addr, const void *src, size_t size, int release);
    uint64_t (*read_cntvct)(void *ctx);
    uint64_t (*read_cntpct)(void *ctx);
    void (*lock)(void *ctx);
    void (*unlock)(void *ctx);
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct sosetta_rt_state) == 800,
    "struct sosetta_rt_state must match Rust SosettaRtState (800 bytes)");
_Static_assert(_Alignof(struct sosetta_rt_state) == 16,
    "struct sosetta_rt_state must match Rust SosettaRtState (16-byte alignment)");
_Static_assert(__builtin_offsetof(struct sosetta_rt_state, v) == 288,
    "struct sosetta_rt_state.v offset must be 288 bytes");
_Static_assert(sizeof(struct sosetta_rt_ops) == 56,
    "struct sosetta_rt_ops must match Rust SosettaRtOps (56 bytes)");
#endif

int sosetta_rt_emulate_rs(
    struct sosetta_rt_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

int sosetta_rt_emulate_align_rs(
    struct sosetta_rt_state *st,
    uint32_t word,
    const struct sosetta_rt_ops *ops,
    uint32_t policy);

#ifdef __cplusplus
}
#endif

#endif /* SOSETTA_RT_FFI_H */
