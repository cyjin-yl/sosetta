// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Verify that `crates/sosetta-rt/include/sosetta_rt_{emulate,ffi,jit}.h` match
//! the exported `#[no_mangle] extern "C"` FFI signatures, struct layouts, and
//! constants in `sosetta-rt`.

use core::mem::{align_of, offset_of, size_of};
use sosetta_rt::emulate::{
    SosettaRtIntState, SosettaRtOps, SosettaRtState, FEAT_ALL, FEAT_CSSC, FEAT_DIT, FEAT_ECV, FEAT_FCMA, FEAT_FLAGM,
    FEAT_FLAGM2, FEAT_FRINTTS, FEAT_JSCVT, FEAT_LRCPC2, FEAT_LSE2, FEAT_SB, FEAT_SHA3, FEAT_SHA512,
    FEAT_SSBS, FPSR_IDC, FPSR_IOC, FPSR_IXC, PSTATE_DIT_BIT, PSTATE_SSBS_BIT, RT_HANDLED,
    RT_MEM_FAULT, RT_NEEDS_FP, RT_UNHANDLED,
};
use sosetta_rt::ffi::{
    sosetta_jit_handle_sigbus_rs, sosetta_jit_handle_sigill_rs, sosetta_jit_init_rs,
    sosetta_jit_prewarm_helpers_rs, sosetta_jit_warmup_page_policy_rs, sosetta_jit_warmup_page_rs,
    sosetta_rt_emulate_align_int_only_rs, sosetta_rt_emulate_align_rs,
    sosetta_rt_emulate_int_only_rs, sosetta_rt_emulate_rs,
};
use sosetta_rt::jit::{
    HelperEntry, SosettaJitPool, SosettaJitStats, SosettaJitWarmupStats, HELPER_SLOTS, JIT_EMULATED, JIT_MEM_FAULT,
    JIT_PATCHED, JIT_UNHANDLED,
};

const EMULATE_H: &str = include_str!("../include/sosetta_rt_emulate.h");
const FFI_H: &str = include_str!("../include/sosetta_rt_ffi.h");
const JIT_H: &str = include_str!("../include/sosetta_rt_jit.h");
const FFI_RS: &str = include_str!("../src/ffi.rs");

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_c_int_expr(raw: &str) -> i64 {
    let s = raw.split("/*").next().unwrap_or(raw).split("//").next().unwrap_or(raw).trim();
    let s = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(s).trim();
    if let Some((lhs, rhs)) = s.split_once("<<") {
        return parse_c_int_expr(lhs) << parse_c_int_expr(rhs);
    }
    let s = s.trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("bad hex {raw:?}: {e}"))
    } else {
        s.parse::<i64>().unwrap_or_else(|e| panic!("bad int {raw:?}: {e}"))
    }
}

fn find_macro_value(header: &str, name: &str) -> i64 {
    for line in header.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#define") {
            let mut parts = rest.split_whitespace();
            if parts.next() == Some(name) {
                let expr = rest.trim_start().strip_prefix(name).unwrap().trim();
                return parse_c_int_expr(expr);
            }
        }
    }
    panic!("macro {name} not found in header");
}

#[test]
fn headers_carry_bsd_patent_spdx() {
    for (name, content) in [
        ("sosetta_rt_emulate.h", EMULATE_H),
        ("sosetta_rt_ffi.h", FFI_H),
        ("sosetta_rt_jit.h", JIT_H),
    ] {
        let top: String = content.lines().take(3).collect::<Vec<_>>().join("\n");
        assert!(
            top.contains("SPDX-License-Identifier: BSD-2-Clause-Patent"),
            "{name} is missing BSD-2-Clause-Patent SPDX header"
        );
    }
}

#[test]
fn rust_ffi_struct_layouts_match_c_header_static_asserts() {
    assert_eq!(size_of::<SosettaRtState>(), 800);
    assert_eq!(align_of::<SosettaRtState>(), 16);
    assert_eq!(offset_of!(SosettaRtState, v), 288);
    assert_eq!(size_of::<SosettaRtIntState>(), 272);
    assert_eq!(align_of::<SosettaRtIntState>(), 8);
    assert_eq!(offset_of!(SosettaRtIntState, pstate), 264);
    assert_eq!(offset_of!(SosettaRtIntState, virt_pstate), 268);
    assert_eq!(size_of::<SosettaRtOps>(), 72);
    assert_eq!(size_of::<HelperEntry>(), 16);
    assert_eq!(size_of::<SosettaJitStats>(), 104);
    assert_eq!(size_of::<SosettaJitWarmupStats>(), 64);
    assert!(size_of::<SosettaJitPool>() >= size_of::<HelperEntry>() * HELPER_SLOTS + size_of::<SosettaJitStats>());

    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_rt_state) == 800"));
    assert!(FFI_H.contains("_Static_assert(_Alignof(struct sosetta_rt_state) == 16"));
    assert!(FFI_H.contains("_Static_assert(__builtin_offsetof(struct sosetta_rt_state, v) == 288"));
    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_rt_int_state) == 272"));
    assert!(FFI_H.contains("_Static_assert(_Alignof(struct sosetta_rt_int_state) == 8"));
    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_rt_ops) == 72"));
    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_jit_stats) == 104"));
    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_jit_warmup_stats) == 64"));
}

#[test]
fn exported_rust_ffi_signatures_match_c_headers() {
    // Compile-time signature checks against the exact C ABI types.
    type EmulateFn = unsafe extern "C" fn(*mut SosettaRtState, u32, *const SosettaRtOps, u32) -> i32;
    type EmulateIntFn = unsafe extern "C" fn(*mut SosettaRtIntState, u32, *const SosettaRtOps, u32) -> i32;
    type JitInitFn = unsafe extern "C" fn(*mut SosettaJitPool, *mut u8, usize, u64, u64, i32);
    type JitPrewarmFn = unsafe extern "C" fn(*mut SosettaJitPool, *const SosettaRtOps) -> usize;
    type JitWarmupFn = unsafe extern "C" fn(*mut SosettaJitPool, u64, usize, u64, *const SosettaRtOps, *mut SosettaJitWarmupStats) -> i32;
    type JitWarmupPolicyFn = unsafe extern "C" fn(*mut SosettaJitPool, u64, usize, u64, *const SosettaRtOps, u32, *mut SosettaJitWarmupStats) -> i32;
    type JitHandleFn =
        unsafe extern "C" fn(*mut SosettaJitPool, *mut SosettaRtState, *const SosettaRtOps, u32) -> i32;

    let _emulate: EmulateFn = sosetta_rt_emulate_rs;
    let _emulate_int: EmulateIntFn = sosetta_rt_emulate_int_only_rs;
    let _emulate_align: EmulateFn = sosetta_rt_emulate_align_rs;
    let _emulate_align_int: EmulateIntFn = sosetta_rt_emulate_align_int_only_rs;
    let _jit_init: JitInitFn = sosetta_jit_init_rs;
    let _jit_prewarm: JitPrewarmFn = sosetta_jit_prewarm_helpers_rs;
    let _jit_warmup: JitWarmupFn = sosetta_jit_warmup_page_rs;
    let _jit_warmup_pol: JitWarmupPolicyFn = sosetta_jit_warmup_page_policy_rs;
    let _jit_sigill: JitHandleFn = sosetta_jit_handle_sigill_rs;
    let _jit_sigbus: JitHandleFn = sosetta_jit_handle_sigbus_rs;

    let ffi_h_norm = normalize_ws(FFI_H).replace("( ", "(");
    let expected_c_decls = [
        "int sosetta_rt_emulate_rs(struct sosetta_rt_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
        "int sosetta_rt_emulate_int_only_rs(struct sosetta_rt_int_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
        "int sosetta_rt_emulate_align_rs(struct sosetta_rt_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
        "int sosetta_rt_emulate_align_int_only_rs(struct sosetta_rt_int_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
        "size_t sosetta_jit_prewarm_helpers_rs(struct sosetta_jit_pool *pool, const struct sosetta_rt_ops *ops);",
        "int sosetta_jit_warmup_page_rs(struct sosetta_jit_pool *pool, uint64_t page_base_va, size_t page_size, uint64_t fault_va, const struct sosetta_rt_ops *ops, struct sosetta_jit_warmup_stats *out_stats);",
    ];
    for needle in expected_c_decls {
        assert!(
            ffi_h_norm.contains(needle),
            "sosetta_rt_ffi.h missing expected C declaration: {needle}"
        );
    }

    // Verify every `#[no_mangle]` export in `src/ffi.rs` is accounted for.
    let mut exported = Vec::new();
    let lines: Vec<&str> = FFI_RS.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if line.trim() == "#[no_mangle]" {
            let sig = lines.get(idx + 1).copied().unwrap_or("");
            assert!(
                sig.starts_with("pub unsafe extern \"C\" fn "),
                "unexpected #[no_mangle] item: {sig}"
            );
            let name = sig
                .trim_start_matches("pub unsafe extern \"C\" fn ")
                .split('(')
                .next()
                .unwrap();
            exported.push(name);
        }
    }
    assert_eq!(
        exported,
        vec![
            "sosetta_rt_emulate_rs",
            "sosetta_rt_emulate_int_only_rs",
            "sosetta_rt_emulate_align_rs",
            "sosetta_rt_emulate_align_int_only_rs",
            "sosetta_jit_init_rs",
            "sosetta_jit_prewarm_helpers_rs",
            "sosetta_jit_warmup_page_rs",
            "sosetta_jit_warmup_page_policy_rs",
            "sosetta_jit_handle_sigill_rs",
            "sosetta_jit_handle_sigbus_rs",
        ]
    );
}

#[test]
fn header_constants_match_rust_definitions() {
    let rt_checks: &[(&str, i64)] = &[
        ("SOSETTA_RT_UNHANDLED", RT_UNHANDLED as i64),
        ("SOSETTA_RT_HANDLED", RT_HANDLED as i64),
        ("SOSETTA_RT_NEEDS_FP", RT_NEEDS_FP as i64),
        ("SOSETTA_RT_MEM_FAULT", RT_MEM_FAULT as i64),
        ("SOSETTA_RT_FEAT_LRCPC2", FEAT_LRCPC2 as i64),
        ("SOSETTA_RT_FEAT_JSCVT", FEAT_JSCVT as i64),
        ("SOSETTA_RT_FEAT_FLAGM", FEAT_FLAGM as i64),
        ("SOSETTA_RT_FEAT_FLAGM2", FEAT_FLAGM2 as i64),
        ("SOSETTA_RT_FEAT_SHA3", FEAT_SHA3 as i64),
        ("SOSETTA_RT_FEAT_SHA512", FEAT_SHA512 as i64),
        ("SOSETTA_RT_FEAT_FRINTTS", FEAT_FRINTTS as i64),
        ("SOSETTA_RT_FEAT_FCMA", FEAT_FCMA as i64),
        ("SOSETTA_RT_FEAT_SB", FEAT_SB as i64),
        ("SOSETTA_RT_FEAT_ECV", FEAT_ECV as i64),
        ("SOSETTA_RT_FEAT_DIT", FEAT_DIT as i64),
        ("SOSETTA_RT_FEAT_SSBS", FEAT_SSBS as i64),
        ("SOSETTA_RT_FEAT_CSSC", FEAT_CSSC as i64),
        ("SOSETTA_RT_FEAT_LSE2", FEAT_LSE2 as i64),
        ("SOSETTA_RT_FEAT_ALL", FEAT_ALL as i64),
        ("SOSETTA_RT_PSTATE_DIT_BIT", PSTATE_DIT_BIT as i64),
        ("SOSETTA_RT_PSTATE_SSBS_BIT", PSTATE_SSBS_BIT as i64),
        ("SOSETTA_RT_FPSR_IOC", FPSR_IOC as i64),
        ("SOSETTA_RT_FPSR_IXC", FPSR_IXC as i64),
        ("SOSETTA_RT_FPSR_IDC", FPSR_IDC as i64),
    ];
    for &(name, want) in rt_checks {
        assert_eq!(find_macro_value(FFI_H, name), want, "sosetta_rt_ffi.h {name}");
        assert_eq!(find_macro_value(EMULATE_H, name), want, "sosetta_rt_emulate.h {name}");
    }

    let jit_checks: &[(&str, i64)] = &[
        ("SOSETTA_JIT_UNHANDLED", JIT_UNHANDLED as i64),
        ("SOSETTA_JIT_PATCHED", JIT_PATCHED as i64),
        ("SOSETTA_JIT_EMULATED", JIT_EMULATED as i64),
        ("SOSETTA_JIT_MEM_FAULT", JIT_MEM_FAULT as i64),
        ("SOSETTA_JIT_HELPER_SLOTS", HELPER_SLOTS as i64),
    ];
    for &(name, want) in jit_checks {
        assert_eq!(find_macro_value(JIT_H, name), want, "sosetta_rt_jit.h {name}");
    }
    assert!(JIT_H.contains("#include \"sosetta_rt_emulate.h\""));
}

#[test]
fn c_jit_header_rejects_paired_exclusives_and_uses_read_mem_safely() {
    use std::path::PathBuf;
    use std::process::Command;

    let compiler = ["cc", "clang", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
        .expect("a C11 compiler (cc/clang/gcc) is required to run header C regression tests");

    let inc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let work = std::env::temp_dir().join(format!("sosetta-rt-c-jit-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("jit_regression.c");
    let bin = work.join("jit_regression");

    let c_code = r#"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sosetta_rt_jit.h"

#define LDXP_X0_X2_X1 0xC87F0820u
#define STXP_W3_X0_X2 0xC8230820u
#define NOP_WORD      0xD503201Fu
#define FJCVTZS_W0_D0 0x1E7E0000u

struct fake_mem {
    uint64_t base;
    const uint32_t *words;
    size_t count;
    int read_calls;
    int fault_neighbors;
    uint64_t allowed_pc;
    int allow_batches;
};

static int fake_read_mem(void *ctx, uint64_t addr, void *dst, size_t size, int acquire) {
    (void)acquire;
    struct fake_mem *m = (struct fake_mem *)ctx;
    m->read_calls++;
    assert((addr & 4095u) + size <= 4096u);
    if (!m->allow_batches && size != 4u) return -1;
    if (m->fault_neighbors && addr != m->allowed_pc) return -1;
    if (addr < m->base || addr + size > m->base + (uint64_t)m->count * 4u) return -1;
    if ((addr - m->base) & 3u) return -1;
    memcpy(dst, &m->words[(addr - m->base) / 4u], size);
    return 0;
}

int main(void) {
    /* 1. Direct predicate checks for single, paired, CLREX, and non-exclusive words. */
    assert(sosetta_jit_is_exclusive_word(LDXP_X0_X2_X1) == 1);
    assert(sosetta_jit_is_exclusive_word(STXP_W3_X0_X2) == 1);
    assert(sosetta_jit_is_exclusive_word(0xC85F7C20u) == 1); /* ldxr x0, [x1] */
    assert(sosetta_jit_is_exclusive_word(0xC8037C20u) == 1); /* stxr w3, x0, [x1] */
    assert(sosetta_jit_is_exclusive_word(0xD5033F5Fu) == 1); /* clrex */
    assert(sosetta_jit_is_exclusive_word(NOP_WORD) == 0);
    assert(sosetta_jit_is_exclusive_word(0xC8DFFC20u) == 0); /* ldar x0, [x1] */
    assert(sosetta_jit_is_exclusive_word(0xC89FFC20u) == 0); /* stlr x0, [x1] */

    /* 2. P1 regression: LDXP, NOP, FJCVTZS, NOP, STXP in real writable memory MUST NOT patch. */
    uint32_t paired_code[5] = {
        LDXP_X0_X2_X1, NOP_WORD, FJCVTZS_W0_D0, NOP_WORD, STXP_W3_X0_X2
    };
    uint8_t island_buf[4096];
    memset(island_buf, 0, sizeof island_buf);
    struct fake_mem fm_real = {
        .base = (uint64_t)(uintptr_t)paired_code,
        .words = paired_code,
        .count = 5u,
        .read_calls = 0,
        .fault_neighbors = 0,
        .allowed_pc = (uint64_t)(uintptr_t)&paired_code[2],
    };
    struct sosetta_rt_ops real_ops = {0};
    real_ops.ctx = &fm_real;
    real_ops.read_mem = fake_read_mem;

    struct sosetta_jit_pool pool;
    sosetta_jit_init(&pool, island_buf, sizeof island_buf,
                     (uint64_t)(uintptr_t)paired_code,
                     (uint64_t)(uintptr_t)(paired_code + 5), 1);
    struct sosetta_rt_state st;
    memset(&st, 0, sizeof st);
    st.pc = (uint64_t)(uintptr_t)&paired_code[2];
    int rc = sosetta_jit_handle_sigill(&pool, &st, &real_ops, SOSETTA_RT_FEAT_ALL);
    assert(rc == SOSETTA_JIT_EMULATED);
    assert(pool.stats.rejected_exclusive == 1u);
    assert(pool.stats.patched_inline == 0u);
    assert(pool.stats.patched_island == 0u);
    assert(pool.stats.patched_shared == 0u);
    assert(pool.used == 0u);
    assert(paired_code[2] == FJCVTZS_W0_D0);
    assert(st.pc == (uint64_t)(uintptr_t)&paired_code[3]);

    /* 2b. Positive control: identical layout without LDXP/STXP MUST patch cleanly. */
    uint32_t clean_code[5] = {
        NOP_WORD, NOP_WORD, FJCVTZS_W0_D0, NOP_WORD, NOP_WORD
    };
    struct fake_mem fm_clean = {
        .base = (uint64_t)(uintptr_t)clean_code,
        .words = clean_code,
        .count = 5u,
        .read_calls = 0,
        .fault_neighbors = 0,
        .allowed_pc = (uint64_t)(uintptr_t)&clean_code[2],
    };
    real_ops.ctx = &fm_clean;
    sosetta_jit_init(&pool, island_buf, sizeof island_buf,
                     (uint64_t)(uintptr_t)clean_code,
                     (uint64_t)(uintptr_t)(clean_code + 5), 1);
    memset(&st, 0, sizeof st);
    st.pc = (uint64_t)(uintptr_t)&clean_code[2];
    rc = sosetta_jit_handle_sigill(&pool, &st, &real_ops, SOSETTA_RT_FEAT_ALL);
    assert(rc == SOSETTA_JIT_PATCHED);
    assert(pool.stats.rejected_exclusive == 0u);
    assert(pool.used > 0u);
    assert(clean_code[2] != FJCVTZS_W0_D0);

    /* 3. P2 regression: ops->read_mem at an unmapped fake VA (would SIGSEGV on raw deref). */
    const uint64_t fake_va = 0x00007777DEAD0000ULL;
    struct fake_mem fm_paired = {
        .base = fake_va,
        .words = paired_code,
        .count = 5u,
        .read_calls = 0,
        .fault_neighbors = 0,
        .allowed_pc = fake_va + 8u,
    };
    struct sosetta_rt_ops ops = {0};
    ops.ctx = &fm_paired;
    ops.read_mem = fake_read_mem;

    sosetta_jit_init(&pool, island_buf, sizeof island_buf, fake_va, fake_va + 0x1000u, 1);
    memset(&st, 0, sizeof st);
    st.pc = fake_va + 8u;
    rc = sosetta_jit_handle_sigill(&pool, &st, &ops, SOSETTA_RT_FEAT_ALL);
    assert(rc == SOSETTA_JIT_EMULATED);
    assert(pool.stats.rejected_exclusive == 1u);
    assert(fm_paired.read_calls >= 5);

    /* 4. P2 boundary regression: ops->read_mem fails on all neighboring words (simulating PROT_NONE). */
    struct fake_mem fm_boundary = {
        .base = fake_va,
        .words = paired_code,
        .count = 5u,
        .read_calls = 0,
        .fault_neighbors = 1,
        .allowed_pc = fake_va + 8u,
    };
    ops.ctx = &fm_boundary;
    sosetta_jit_init(&pool, island_buf, 0u, fake_va, fake_va + 0x1000u, 0);
    memset(&st, 0, sizeof st);
    st.pc = fake_va + 8u;
    assert(sosetta_jit_near_exclusive(&pool, st.pc, &ops) == 0);
    assert(fm_boundary.read_calls >= 1);
    rc = sosetta_jit_handle_sigill(&pool, &st, &ops, SOSETTA_RT_FEAT_ALL);
    assert(rc == SOSETTA_JIT_EMULATED);
    assert(pool.stats.rejected_exclusive == 0u);
    assert(pool.stats.rejected_pool_full == 1u);

    /* 5. The guard requires a preceding exclusive to need a suffix read. */
    uint32_t wide[33] = {0};
    struct fake_mem fm_wide = {.base = fake_va, .words = wide, .count = 33u, .allow_batches = 1};
    ops.ctx = &fm_wide;
    sosetta_jit_init(&pool, island_buf, 0u, fake_va, fake_va + sizeof wide, 0);
    wide[32] = STXP_W3_X0_X2;
    assert(!sosetta_jit_near_exclusive(&pool, fake_va + 64u, &ops));
    assert(fm_wide.read_calls == 1);
    wide[0] = LDXP_X0_X2_X1;
    fm_wide.read_calls = 0;
    assert(sosetta_jit_near_exclusive(&pool, fake_va + 64u, &ops));
    assert(fm_wide.read_calls == 2);

    puts("C_JIT_REGRESSION_OK");
    return 0;
}
"#;

    std::fs::write(&src, c_code).unwrap();
    let compiled = Command::new(compiler)
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSOSETTA_RT_NO_HW_FP=1",
            "-I",
            inc_dir.to_str().unwrap(),
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "C regression compile failed:\n{}",
        String::from_utf8_lossy(&compiled.stderr)
    );

    let ran = Command::new(&bin).output().unwrap();
    assert!(
        ran.status.success(),
        "C regression binary failed:\n{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ran.stdout).trim(), "C_JIT_REGRESSION_OK");
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn c_jit_header_cssc_matches_rust_lowering_word_for_word_and_guards_exclusives() {
    use sosetta_core::rules::{lower_sm8250, shared_helper_slice, LoweringKind};
    use std::fmt::Write as _;
    use std::process::Command;

    let compiler = ["cc", "gcc", "clang"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false))
        .expect("no C compiler (cc/gcc/clang) found in PATH for C CSSC parity test");

    // Representative matrix covering CTZ, ABS, SMAX/UMAX/SMIN/UMIN (32/64, reg & imm,
    // ZR edge cases, aliasing rd==rn/rd==rm/rn==rm, scratch collisions, X30 unshared,
    // and negative/zero/positive immediates).
    let mut words: Vec<u32> = vec![
        // CTZ (32/64 + ZR)
        0x5AC0_1820, 0xDAC0_1820, 0xDAC0_183F,
        // ABS (32/64 + alias + ZR)
        0x5AC0_2020, 0xDAC0_2020, 0x5AC0_2000, 0xDAC0_23E0, 0xDAC0_203F,
        // Reg SMAX/UMAX/SMIN/UMIN
        0x1AC2_6020, 0x9AC2_6020,
        0x1AC2_6420, 0x9AC2_6420,
        0x1AC2_6820, 0x9AC2_6820,
        0x1AC2_6C20, 0x9AC2_6C20,
        // Reg edge cases: rd==rn, rd==rm, rn==rm, rd==31, rn==31, rm==31, scratch collision, X30
        0x9AC2_6000, 0x9AC0_6020, 0x9AC1_6020,
        0x9AC2_603F, 0x9AC2_63E0, 0x9ADF_6020,
        0x9AC2_67E0, 0x9ADF_6420, 0x9AC2_6FE0, 0x9ADF_6C20,
        0x9AD0_6231, 0x9AD1_61EF,
        0x9AC2_603E, 0x9AC2_63C0, 0x9ADE_6020,
    ];
    for sf in [0u32, 1u32] {
        for op in 0u32..4 {
            for imm8 in [0u32, 1, 127, 128, 255] {
                for &(rd, rn) in &[(0u32, 1u32), (0, 0), (31, 1), (0, 31), (16, 17), (30, 1), (0, 30)] {
                    words.push(0x11C0_0000 | (sf << 31) | (op << 18) | (imm8 << 10) | (rn << 5) | rd);
                }
            }
        }
    }

    // Every scalar CNT encoding, including scratch collisions and W/X aliases.
    for base in [0x5AC0_1C00, 0xDAC0_1C00] {
        words.extend((0..1024).map(|operands| base | operands));
    }

    // Generate C expectation table directly from Rust sosetta_core::rules::lower_sm8250!
    let mut table = String::new();
    for &w in &words {
        let l = lower_sm8250(w).unwrap().expect("CSSC word must lower in Rust");
        let body = l.words().unwrap();
        let kind = match l.kind {
            LoweringKind::Inline => 1u32,
            LoweringKind::Island => 2u32,
        };
        let (can_share, share_off, share_len) = match shared_helper_slice(w, &l).unwrap() {
            Some(sl) => {
                let off = body.iter().position(|&x| x == sl[0]).unwrap();
                assert_eq!(&body[off..off + sl.len()], sl);
                (1u32, off, sl.len())
            }
            None => (0u32, 0usize, 0usize),
        };
        let _ = write!(
            table,
            "    {{ 0x{w:08X}u, {kind}, {can_share}, {}, {share_off}u, {share_len}u, {{ ",
            body.len()
        );
        for (idx, &bw) in body.iter().enumerate() {
            if idx > 0 {
                table.push_str(", ");
            }
            let _ = write!(table, "0x{bw:08X}u");
        }
        table.push_str(" } },\n");
    }

    let inc_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let work = std::env::temp_dir().join(format!("sosetta-rt-cssc-c-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("test_cssc_jit.c");
    let bin = work.join("test_cssc_jit");

    let c_code = format!(
        r#"#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sosetta_rt_jit.h"

struct expected_plan {{
    uint32_t word;
    int kind;
    int can_share;
    unsigned body_len;
    unsigned share_off;
    unsigned share_len;
    uint32_t body[16];
}};

static const struct expected_plan CASES[] = {{
{table}}};

struct mem_window {{
    uint64_t base;
    const uint32_t *words;
    size_t count;
    int reads;
}};

static int mem_read(void *ctx, uint64_t addr, void *dst, size_t size, int acquire) {{
    (void)acquire;
    struct mem_window *m = (struct mem_window *)ctx;
    m->reads++;
    if (addr < m->base || size != 4u) return -1;
    uint64_t off = addr - m->base;
    if ((off & 3u) != 0u || (off / 4u) >= m->count) return -1;
    memcpy(dst, &m->words[off / 4u], 4u);
    return 0;
}}

int main(void) {{
    /* 1. Strict word-for-word parity between C sosetta_jit_build_plan and Rust rules::lower_sm8250 */
    size_t n_cases = sizeof(CASES) / sizeof(CASES[0]);
    for (size_t i = 0; i < n_cases; i++) {{
        struct sosetta_jit_plan p;
        int ok = sosetta_jit_build_plan(CASES[i].word, SOSETTA_RT_FEAT_CSSC, &p);
        assert(ok == 1);
        assert(p.kind == CASES[i].kind);
        assert(p.can_share == CASES[i].can_share);
        assert(p.body_len == CASES[i].body_len);
        assert(p.share_off == CASES[i].share_off);
        assert(p.share_len == CASES[i].share_len);
        for (unsigned j = 0; j < p.body_len; j++) {{
            assert(p.body[j] == CASES[i].body[j]);
        }}
        /* Policy gating: without SOSETTA_RT_FEAT_CSSC, build_plan must decline */
        struct sosetta_jit_plan p_off;
        assert(sosetta_jit_build_plan(CASES[i].word, 0u, &p_off) == 0);
    }}

    /* 2. Patching ABS (island), SMAX reg (shared helper dedup across 2 sites), and SMIN imm */
    uint8_t island_buf[4096] __attribute__((aligned(16)));
    uint32_t code[6] = {{
        0xDAC02020u, /* abs x0, x1 -> 3-word island */
        0x9AC26020u, /* smax x0, x1, x2 -> shared helper + tramp */
        0x9AC26020u, /* smax x0, x1, x2 -> reuses helper */
        0x91C80420u, /* smax x0, x1, #-128 -> shared helper + tramp */
        0x9AC2603Eu, /* smax x30, x1, x2 -> direct island (X30) */
        0xD503201Fu  /* nop */
    }};
    struct mem_window mw = {{
        .base = (uint64_t)(uintptr_t)code,
        .words = code,
        .count = 6u,
        .reads = 0,
    }};
    struct sosetta_rt_ops ops = {{0}};
    ops.ctx = &mw;
    ops.read_mem = mem_read;

    struct sosetta_jit_pool pool;
    sosetta_jit_init(&pool, island_buf, sizeof island_buf,
                     (uint64_t)(uintptr_t)code, (uint64_t)(uintptr_t)(code + 6), 1);

    struct sosetta_rt_state st;
    for (unsigned idx = 0; idx < 5u; idx++) {{
        memset(&st, 0, sizeof st);
        st.pc = (uint64_t)(uintptr_t)&code[idx];
        int rc = sosetta_jit_handle_sigill(&pool, &st, &ops, SOSETTA_RT_FEAT_ALL);
        assert(rc == SOSETTA_JIT_PATCHED);
        assert(st.pc == (uint64_t)(uintptr_t)&code[idx]);
    }}
    assert(pool.stats.patched_island == 2u);  /* abs + smax x30 */
    assert(pool.stats.patched_shared == 3u);  /* 2x smax reg + 1x smax imm */
    assert(pool.stats.helpers_emitted == 2u); /* deduplicated smax reg helper! */

    /* 3. Exclusive reservation guards (LDXR/STXR, LDXP/STXP, CLREX) reject patching & emulate */
    const uint32_t guards[3][2] = {{
        {{ 0xC85F7C20u, 0xC8027C20u }}, /* ldxr / stxr */
        {{ 0xC87F0C20u, 0xC8220C20u }}, /* ldxp / stxp */
        {{ 0xC85F7C20u, 0xD503305Fu }}  /* ldxr / clrex */
    }};
    for (unsigned g = 0; g < 3u; g++) {{
        uint32_t guarded[5] = {{
            0xD503201Fu, guards[g][0], 0x9AC26020u, guards[g][1], 0xD503201Fu
        }};
        struct mem_window gmw = {{
            .base = (uint64_t)(uintptr_t)guarded,
            .words = guarded,
            .count = 5u,
            .reads = 0,
        }};
        ops.ctx = &gmw;
        sosetta_jit_init(&pool, island_buf, sizeof island_buf,
                         (uint64_t)(uintptr_t)guarded, (uint64_t)(uintptr_t)(guarded + 5), 1);
        memset(&st, 0, sizeof st);
        st.x[1] = (uint64_t)-10LL;
        st.x[2] = 42u;
        st.pc = (uint64_t)(uintptr_t)&guarded[2];
        int rc = sosetta_jit_handle_sigill(&pool, &st, &ops, SOSETTA_RT_FEAT_ALL);
        assert(rc == SOSETTA_JIT_EMULATED);
        assert(pool.stats.rejected_exclusive == 1u);
        assert(pool.used == 0u);
        assert(guarded[2] == 0x9AC26020u);
        assert(st.x[0] == 42u);
        assert(st.pc == (uint64_t)(uintptr_t)&guarded[3]);
    }}

    puts("C_CSSC_PARITY_OK");
    return 0;
}}
"#
    );

    std::fs::write(&src, c_code).unwrap();
    let compiled = Command::new(compiler)
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSOSETTA_RT_NO_HW_FP=1",
            "-I",
            inc_dir.to_str().unwrap(),
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "C CSSC parity compile failed:\n{}",
        String::from_utf8_lossy(&compiled.stderr)
    );

    let ran = Command::new(&bin).output().unwrap();
    assert!(
        ran.status.success(),
        "C CSSC parity binary failed:\n{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ran.stdout).trim(), "C_CSSC_PARITY_OK");
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn c_emulate_header_ecv_plain_counter_encodings_match_rust() {
    use std::path::PathBuf;
    use std::process::Command;

    let compiler = ["cc", "clang", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
        .expect("a C11 compiler (cc/clang/gcc) is required to run header C regression tests");

    let inc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let work = std::env::temp_dir().join(format!("sosetta-rt-c-ecv-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("ecv_regression.c");
    let bin = work.join("ecv_regression");

    let c_code = r#"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sosetta_rt_emulate.h"

static uint64_t fake_cntvct(void *ctx) {
    (void)ctx;
    return 0x0123456789ABCDEFULL;
}

static uint64_t fake_cntpct(void *ctx) {
    (void)ctx;
    return 0xFEDCBA9876543210ULL;
}

int main(void) {
    struct sosetta_rt_ops ops;
    memset(&ops, 0, sizeof ops);
    ops.read_cntvct = fake_cntvct;
    ops.read_cntpct = fake_cntpct;

    /* P2 regression: plain MRS CNTVCT_EL0 (0xD53BE040|Rt) must emulate. */
    struct sosetta_rt_state st;
    memset(&st, 0, sizeof st);
    st.pc = 0x1000u;
    int rc = sosetta_rt_emul_system(&st, 0xD53BE047u, &ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(sosetta_rt_get_x_zr(&st, 7u) == 0x0123456789ABCDEFULL);
    assert(st.pc == 0x1004u);

    /* P2 regression: plain MRS CNTPCT_EL0 (0xD53BE020|Rt) must emulate. */
    memset(&st, 0, sizeof st);
    st.pc = 0x2000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE026u, &ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(sosetta_rt_get_x_zr(&st, 6u) == 0xFEDCBA9876543210ULL);
    assert(st.pc == 0x2004u);

    /* SS variants must keep emulating (parity guard). */
    memset(&st, 0, sizeof st);
    st.pc = 0x3000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE0C8u, &ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(sosetta_rt_get_x_zr(&st, 8u) == 0x0123456789ABCDEFULL);
    assert(st.pc == 0x3004u);

    memset(&st, 0, sizeof st);
    st.pc = 0x4000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE0A1u, &ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(sosetta_rt_get_x_zr(&st, 1u) == 0xFEDCBA9876543210ULL);
    assert(st.pc == 0x4004u);

    /* Without the ECV policy bit all four encodings stay unhandled. */
    const uint32_t words[4] = {0xD53BE047u, 0xD53BE026u, 0xD53BE0C8u, 0xD53BE0A1u};
    for (unsigned i = 0u; i < 4u; i++) {
        memset(&st, 0, sizeof st);
        st.pc = 0x5000u;
        rc = sosetta_rt_emul_system(&st, words[i], &ops, 0u);
        assert(rc == SOSETTA_RT_UNHANDLED);
        assert(st.pc == 0x5000u);
    }

    /* NULL counter callbacks: still HANDLED (Tier-1 semantics); the value is
       zero where the native counter instruction is unavailable. */
    struct sosetta_rt_ops no_ops;
    memset(&no_ops, 0, sizeof no_ops);
    memset(&st, 0, sizeof st);
    st.pc = 0x6000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE047u, &no_ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(st.pc == 0x6004u);
#if !defined(__aarch64__)
    assert(sosetta_rt_get_x_zr(&st, 7u) == 0u);
#endif

    memset(&st, 0, sizeof st);
    st.pc = 0x7000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE026u, &no_ops, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(st.pc == 0x7004u);
#if !defined(__aarch64__)
    assert(sosetta_rt_get_x_zr(&st, 6u) == 0u);
#endif

    /* ops == NULL behaves like NULL callbacks. */
    memset(&st, 0, sizeof st);
    st.pc = 0x8000u;
    rc = sosetta_rt_emul_system(&st, 0xD53BE047u, NULL, SOSETTA_RT_FEAT_ECV);
    assert(rc == SOSETTA_RT_HANDLED);
    assert(st.pc == 0x8004u);

    puts("C_ECV_PLAIN_COUNTER_OK");
    return 0;
}
"#;

    std::fs::write(&src, c_code).unwrap();
    let compiled = Command::new(compiler)
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSOSETTA_RT_NO_HW_FP=1",
            "-I",
            inc_dir.to_str().unwrap(),
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "C ECV regression compile failed:\n{}",
        String::from_utf8_lossy(&compiled.stderr)
    );

    let ran = Command::new(&bin).output().unwrap();
    assert!(
        ran.status.success(),
        "C ECV regression binary failed:\n{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&ran.stdout).trim(),
        "C_ECV_PLAIN_COUNTER_OK"
    );
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn c11_headers_v060_int_only_prewarm_and_proven_warmup_parity() {
    use std::path::PathBuf;
    use std::process::Command;

    let compiler = ["cc", "clang", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
        .expect("a C11 compiler (cc/clang/gcc) is required to run header C regression tests");

    let inc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let work = std::env::temp_dir().join(format!("sosetta-rt-v060-c-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("v060_parity.c");
    let bin = work.join("v060_parity");

    let c_code = r#"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sosetta_rt_jit.h"
#include "sosetta_rt_ffi.h"

struct sim_page {
    uint64_t base_va;
    uint32_t words[4096];
    size_t   word_count;
    int      read_calls;
    int      write_calls;
    int      flush_calls;
    uint64_t last_write_va;
    int      write_before_island_flush;
    uint64_t pool_lo;
    uint64_t pool_hi;
    int      island_flushed;
    uint64_t denied_va;
};

static int sim_read(void *ctx, uint64_t addr, void *dst, size_t size, int acq) {
    (void)acq;
    struct sim_page *p = (struct sim_page *)ctx;
    p->read_calls++;
    if (addr < p->base_va || size == 0u ||
        addr + size > p->base_va + p->word_count * 4u) {
        return -1;
    }
    size_t off = (size_t)(addr - p->base_va);
    memcpy(dst, ((const uint8_t *)p->words) + off, size);
    return 0;
}

static int sim_write(void *ctx, uint64_t addr, const void *src, size_t size, int rel) {
    (void)rel;
    struct sim_page *p = (struct sim_page *)ctx;
    if (p->pool_hi > p->pool_lo && !p->island_flushed) {
        p->write_before_island_flush = 1;
    }
    p->write_calls++;
    p->last_write_va = addr;
    if (addr < p->base_va || size == 0u ||
        addr + size > p->base_va + p->word_count * 4u) {
        return -1;
    }
    size_t off = (size_t)(addr - p->base_va);
    memcpy(((uint8_t *)p->words) + off, src, size);
    return 0;
}

static void sim_flush(void *ctx, uint64_t start, size_t len) {
    (void)len;
    struct sim_page *p = (struct sim_page *)ctx;
    if (start >= p->pool_lo && start < p->pool_hi) {
        p->island_flushed = 1;
    }
    p->flush_calls++;
}

static int sim_is_code_site(void *ctx, uint64_t addr) {
    struct sim_page *p = (struct sim_page *)ctx;
    return addr != p->denied_va;
}

static uint64_t sim_cntvct(void *ctx) { (void)ctx; return 0xCAFEBABE12345678ULL; }
static uint64_t sim_cntpct(void *ctx) { (void)ctx; return 0x1122334455667788ULL; }

int main(void) {
    /* 1. Verify int-only vs full emulate parity (including plain CNTVCT_EL0 / CNTPCT_EL0!) */
    struct sim_page mem;
    memset(&mem, 0, sizeof mem);
    mem.base_va = 0x10000000ULL;
    mem.word_count = 64u;
    struct sosetta_rt_ops ops = {0};
    ops.ctx = &mem;
    ops.read_mem = sim_read;
    ops.write_mem = sim_write;
    ops.read_cntvct = sim_cntvct;
    ops.read_cntpct = sim_cntpct;

    const uint32_t int_words[] = {
        0xD9000000u | (0x1FBu << 12) | (2u << 5) | 1u, /* stlur x1, [x2, #-5] */
        0xD9400000u | (0x1FBu << 12) | (2u << 5) | 3u, /* ldapur x3, [x2, #-5] */
        0xD500401Fu, /* cfinv */
        0xD500403Fu, /* xaflag */
        0xD500405Fu, /* axflag */
        0x3A00080Du | (4u << 5), /* setf8 w4 */
        0xD50330FFu, /* sb */
        0xD53BE0C5u, /* mrs x5, cntvctss_el0 */
        0xD53BE04Du, /* mrs x13, cntvct_el0 (plain v0.5.1 parity!) */
        0xD53BE0AEu, /* mrs x14, cntpctss_el0 */
        0xD53BE02Fu, /* mrs x15, cntpct_el0 (plain v0.5.1 parity!) */
        0xD503415Fu, /* msr dit, #1 */
        0xD53B42A6u, /* mrs x6, dit */
        0xD503413Fu, /* msr ssbs, #1 */
        0xD53B42C7u, /* mrs x7, ssbs */
        0xDAC01888u, /* ctz x8, x4 */
        0xDAC01C89u, /* cnt x9, x4 */
        0xDAC0208Au, /* abs x10, x4 */
        0x9AC1608Bu, /* smax x11, x4, x1 */
        0x91C8048Cu, /* smax x12, x4, #-128 */
    };
    struct sosetta_rt_state full_st;
    struct sosetta_rt_int_state int_st;
    memset(&full_st, 0, sizeof full_st);
    memset(&int_st, 0, sizeof int_st);
    full_st.x[1] = 0x1122334455667788ULL;
    full_st.x[2] = mem.base_va + 32u;
    full_st.x[4] = (uint64_t)-42LL;
    full_st.pc = 0x2000ULL;
    full_st.nzcv = 0x40000000u;
    memcpy(int_st.x, full_st.x, sizeof int_st.x);
    int_st.sp = full_st.sp;
    int_st.pc = full_st.pc;
    int_st.pstate = full_st.nzcv | 0x000003C0u;

    for (size_t i = 0; i < sizeof(int_words) / sizeof(int_words[0]); i++) {
        int r_full = sosetta_rt_emulate(&full_st, int_words[i], &ops, SOSETTA_RT_FEAT_ALL);
        int r_int  = sosetta_rt_emulate_int_only(&int_st, int_words[i], &ops, SOSETTA_RT_FEAT_ALL);
        assert(r_full == SOSETTA_RT_HANDLED);
        assert(r_int == SOSETTA_RT_HANDLED);
        assert(memcmp(full_st.x, int_st.x, sizeof int_st.x) == 0);
        assert(full_st.pc == int_st.pc);
        assert((int_st.pstate & 0xF0000000u) == (full_st.nzcv & 0xF0000000u));
        assert((int_st.pstate & 0x0FFFFFFFu) == 0x000003C0u);
        assert(full_st.virt_pstate == int_st.virt_pstate);
    }
    assert(int_st.x[13] == 0xCAFEBABE12345678ULL);
    assert(int_st.x[15] == 0x1122334455667788ULL);

    /* FP/SIMD words must return SOSETTA_RT_NEEDS_FP leaving int_st untouched */
    const uint32_t fp_words[] = {
        0x1E7E0000u, 0xCE020C20u, 0xCEC08020u, 0x1E684020u, 0x2E82E420u
    };
    for (size_t i = 0; i < sizeof(fp_words) / sizeof(fp_words[0]); i++) {
        struct sosetta_rt_int_state snap = int_st;
        int rc = sosetta_rt_emulate_int_only(&int_st, fp_words[i], &ops, SOSETTA_RT_FEAT_ALL);
        assert(rc == SOSETTA_RT_NEEDS_FP);
        assert(memcmp(&snap, &int_st, sizeof snap) == 0);
        assert(sosetta_rt_emulate_int_only(&int_st, fp_words[i], &ops, 0u) == SOSETTA_RT_UNHANDLED);
    }

    /* 2. Prewarm + forward-CFG 4 KiB warmup (without is_code_site) */
    static uint8_t pool_mem[32768] __attribute__((aligned(16)));
    static uint32_t page_buf[1024] __attribute__((aligned(4096)));
    for (size_t i = 0; i < 1024u; i++) page_buf[i] = 0xD503201Fu;
    /* Straight-line + branchable function starting at fault_va = word 1 */
    page_buf[1]  = 0x1E7E0000u; /* fjcvtzs w0, d0 (fault_va, pre-warmed!) */
    page_buf[2]  = 0xD500401Fu; /* cfinv */
    page_buf[3]  = 0xD500405Fu; /* axflag */
    page_buf[4]  = 0xDAC01800u; /* ctz x0, x0 */
    page_buf[5]  = 0xDAC02020u; /* abs x0, x1 */
    page_buf[6]  = 0xD9400000u; /* ldapur x0, [x0, #0] */
    page_buf[7]  = 0x9AC16000u; /* smax x0, x0, x1 */
    page_buf[20] = 0xC85F7C20u; /* ldxr x0, [x1] */
    page_buf[21] = 0x1E7E0000u; /* guarded fjcvtzs -> MUST SKIP */
    page_buf[22] = 0xC8027C20u; /* stxr w2, x0, [x1] */
    page_buf[40] = 0xD53BE0C0u; /* mrs x0, cntvctss_el0 */
    page_buf[41] = 0xD65F03C0u; /* ret */
    page_buf[42] = 0xD9400000u; /* embedded literal AFTER ret -> MUST NOT PATCH! */

    struct sim_page pg;
    memset(&pg, 0, sizeof pg);
    pg.base_va = (uint64_t)(uintptr_t)page_buf;
    memcpy(pg.words, page_buf, sizeof page_buf);
    pg.word_count = 1024u;
    pg.pool_lo = (uint64_t)(uintptr_t)pool_mem;
    pg.pool_hi = pg.pool_lo + sizeof pool_mem;

    struct sosetta_rt_ops jops = {0};
    jops.ctx = &pg;
    jops.read_mem = sim_read;
    jops.write_mem = sim_write;
    jops.flush_icache = sim_flush;

    struct sosetta_jit_pool pool;
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);

    /* Fill every slot. A full miss must not emit a helper that cannot be found. */
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t key = 0x9ac06000u | ((i % 16u + 14u) << 16) | ((i / 16u % 8u) << 5) | (i / 128u);
        sosetta_jit_store_helper(&pool, key, pg.pool_lo + 4u * i);
    }
    for (size_t i = 0; i < 256u; ++i) {
        assert(pool.helpers[i].helper_va);
        assert(sosetta_jit_find_helper(&pool, pool.helpers[i].word) == pool.helpers[i].helper_va);
    }
    assert(sosetta_jit_prewarm_helpers(&pool, &jops) == 0u);
    assert(pool.used == 0 && pg.flush_calls == 0);
    struct sosetta_jit_plan full_plan;
    struct sosetta_jit_staged_site full_site;
    assert(sosetta_jit_build_plan(0x1e7e0000u, SOSETTA_RT_FEAT_ALL, &full_plan));
    assert(full_plan.can_share);
    assert(sosetta_jit_stage_plan(&pool, pg.base_va, 0x1e7e0000u, &full_plan, &full_site, NULL) == 1);
    assert(full_site.kind == SOSETTA_JIT_PATCH_ISLAND);
    assert(pool.used == (full_plan.body_len + 1u) * 4u && pool.stats.helpers_emitted == 0);
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);

    size_t pre = sosetta_jit_prewarm_helpers(&pool, &jops);
    assert(pre == 27u);
    for (size_t i = 0; i < SOSETTA_JIT_HELPER_SLOTS; ++i) {
        if (pool.helpers[i].helper_va) printf("%zu %u\n", i, pool.helpers[i].word);
    }
    assert(pg.flush_calls == 1);
    assert(sosetta_jit_prewarm_helpers(&pool, &jops) == 0u);

    pg.flush_calls = 0;
    pg.island_flushed = 0;
    pg.write_before_island_flush = 0;

    uint64_t fault_va = pg.base_va + 1u * 4u;
    struct sosetta_jit_warmup_stats ws;
    int wrc = sosetta_jit_warmup_page(&pool, pg.base_va, 4096u, fault_va, &jops, &ws);
    assert(wrc == SOSETTA_JIT_PATCHED);
    assert(ws.sites_patched == 8u);
    assert(ws.sites_skipped_exclusive == 1u);
    assert(ws.fault_site_patched == 1u);
    assert(ws.helpers_emitted == 0u);
    assert(pg.write_before_island_flush == 0);
    assert(pg.last_write_va == fault_va);
    assert(pg.flush_calls == 2);
    assert(pg.words[21] == 0x1E7E0000u); /* exclusive-guarded untouched */
    assert(pg.words[42] == 0xD9400000u); /* literal after RET untouched! */
    assert(pool.stats.pages_warmed == 1u);
    assert(pool.stats.sites_batch_patched == 8u);
    assert(pool.stats.traps_avoided == 7u);

    /* 3. P1 regression: Codex exact reproducer (ldr w0, literal; cfinv; ret; .word 0xD9400000)
          + mid-function literal skipped by B + jump table after BR + data after noreturn BL */
    for (size_t i = 0; i < 1024u; i++) pg.words[i] = 0xD503201Fu;
    pg.words[0]  = 0x18000060u; /* ldr w0, +12 -> word 3 */
    pg.words[1]  = 0xD500401Fu; /* cfinv (fault_va) */
    pg.words[2]  = 0xD65F03C0u; /* ret */
    pg.words[3]  = 0xD9400000u; /* literal 0xD9400000 -> MUST REMAIN 0xD9400000! */
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);
    wrc = sosetta_jit_warmup_page(&pool, pg.base_va, 4096u, pg.base_va + 4u, &jops, &ws);
    assert(wrc == SOSETTA_JIT_PATCHED);
    assert(ws.sites_patched == 1u);
    assert(pg.words[1] != 0xD500401Fu);
    assert(pg.words[3] == 0xD9400000u);

    /* Mid-function literal skipped by B + jump table after BR + data after BL */
    for (size_t i = 0; i < 1024u; i++) pg.words[i] = 0xD503201Fu;
    pg.words[0] = 0xD500401Fu; /* cfinv (fault_va) */
    pg.words[1] = 0x18000040u; /* ldr w0, +8 -> word 3 (literal!) */
    pg.words[2] = 0x14000002u; /* b +8 -> word 4 */
    pg.words[3] = 0xD9400000u; /* literal -> MUST STAY UNTOUCHED */
    pg.words[4] = 0xD500405Fu; /* axflag -> REACHABLE, MUST PATCH */
    pg.words[5] = 0xD61F0000u; /* br x0 */
    pg.words[6] = 0xD9400000u; /* jump table entry after BR -> MUST STAY UNTOUCHED */
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);
    wrc = sosetta_jit_warmup_page(&pool, pg.base_va, 4096u, pg.base_va, &jops, &ws);
    assert(wrc == SOSETTA_JIT_PATCHED);
    assert(ws.sites_patched == 2u);
    assert(ws.sites_skipped_unproven >= 1u);
    assert(pg.words[0] != 0xD500401Fu);
    assert(pg.words[3] == 0xD9400000u);
    assert(pg.words[4] != 0xD500405Fu);
    assert(pg.words[6] == 0xD9400000u);

    /* Proactive fault_va == 0 without is_code_site refuses blind sweep */
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);
    wrc = sosetta_jit_warmup_page(&pool, pg.base_va, 4096u, 0ULL, &jops, &ws);
    assert(wrc == SOSETTA_JIT_UNHANDLED);
    assert(ws.sites_patched == 0u);

    /* With explicit is_code_site callback, approved sites patch while denied literal stays untouched */
    for (size_t i = 0; i < 1024u; i++) pg.words[i] = 0xD503201Fu;
    pg.words[1] = 0xD500401Fu; /* approved */
    pg.words[3] = 0xD9400000u; /* denied by is_code_site */
    pg.denied_va = pg.base_va + 3u * 4u;
    jops.is_code_site = sim_is_code_site;
    sosetta_jit_init(&pool, pool_mem, sizeof pool_mem, pg.base_va, pg.base_va + 4096u, 1);
    wrc = sosetta_jit_warmup_page(&pool, pg.base_va, 4096u, 0ULL, &jops, &ws);
    assert(wrc == SOSETTA_JIT_PATCHED);
    assert(ws.sites_patched == 1u);
    assert(ws.sites_skipped_unproven == 1u);
    assert(pg.words[1] != 0xD500401Fu);
    assert(pg.words[3] == 0xD9400000u);

    /* Validation checks: unaligned base / bad page_size must fail cleanly */
    assert(sosetta_jit_warmup_page(&pool, pg.base_va + 4u, 4096u, 0u, &jops, &ws) == SOSETTA_JIT_MEM_FAULT);
    assert(sosetta_jit_warmup_page(&pool, pg.base_va, 8192u, 0u, &jops, &ws) == SOSETTA_JIT_MEM_FAULT);

    puts("C_V060_PARITY_OK");
    return 0;
}
"#;

    std::fs::write(&src, c_code).unwrap();
    let compiled = Command::new(compiler)
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSOSETTA_RT_NO_HW_FP=1",
            "-I",
            inc_dir.to_str().unwrap(),
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "C v0.6.0 parity compile failed:\n{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let ran = Command::new(&bin).output().unwrap();
    assert!(
        ran.status.success(),
        "C v0.6.0 parity binary failed:\n{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    // A pool initialized by Rust must also be searchable by the inline C API.
    let mut storage = [0u32; 2048];
    let mut pool = SosettaJitPool {
        base: storage.as_mut_ptr().cast(), capacity: storage.len() * 4,
        used: 0, code_lo: 0, code_hi: 0, share_helpers: 1,
        helpers: [HelperEntry::default(); HELPER_SLOTS], stats: SosettaJitStats::default(),
    };
    assert_eq!(sosetta_rt::jit::prewarm_helpers(&mut pool, None), 27);
    let output = String::from_utf8(ran.stdout).unwrap();
    let mut lines = output.lines();
    for (i, entry) in pool.helpers.iter().enumerate() {
        if entry.helper_va != 0 {
            assert_eq!(lines.next().unwrap(), format!("{i} {}", entry.word));
        }
    }
    assert_eq!(lines.next(), Some("C_V060_PARITY_OK"));
    assert_eq!(lines.next(), None);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn c_and_rust_frintts_plans_match_for_every_encoding() {
    use sosetta_core::rules::lower_sm8250;
    use std::process::Command;

    let work = std::env::temp_dir().join(format!("sosetta-frintts-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("plans.c");
    let bin = work.join("plans");
    // Stream the bodies instead of compiling a table of 20,480 plans.
    std::fs::write(&src, r#"
#include <assert.h>
#include <stdio.h>
#include "sosetta_rt_jit.h"
static void emit(uint32_t word, int valid) {
    struct sosetta_jit_plan p;
    assert(!sosetta_jit_build_plan(word, SOSETTA_RT_FEAT_ALL & ~SOSETTA_RT_FEAT_FRINTTS, &p));
    assert(sosetta_jit_build_plan(word, SOSETTA_RT_FEAT_FRINTTS, &p) == valid);
    if (!valid) return;
    assert(p.kind == 2 && !p.can_share && p.body_len <= SOSETTA_JIT_MAX_BODY);
    printf("%08x", (unsigned)word);
    for (unsigned i = 0; i < p.body_len; ++i) printf(" %08x", (unsigned)p.body[i]);
    puts("");
}
int main(void) {
    for (unsigned i = 0; i < 8192; ++i) {
        unsigned d = (i >> 10) & 1u, wide = (i >> 11) & 1u, x = i >> 12;
        unsigned input = (d << 22) | (i & 1023u);
        emit(0x1e284000u | input | (x << 15) | (wide << 16), 1);
        for (unsigned q = 0; q <= 1; ++q)
            emit(0x0e21e800u | input | (x << 29) | (wide << 12) | (q << 30), q || !d);
    }
    return 0;
}
"#).unwrap();
    let cc = ["cc", "gcc", "clang"].into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok()).expect("need C compiler");
    let inc = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let built = Command::new(cc).args(["-std=c11", "-I"]).arg(inc).arg(src).arg("-o")
        .arg(&bin).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let ran = Command::new(bin).output().unwrap();
    std::fs::remove_dir_all(work).unwrap();
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
    let mut seen = std::collections::BTreeSet::new();
    for line in std::str::from_utf8(&ran.stdout).unwrap().lines() {
        let mut fields = line.split_ascii_whitespace().map(|x| u32::from_str_radix(x, 16).unwrap());
        let word = fields.next().unwrap();
        assert!(seen.insert(word));
        let l = lower_sm8250(word).unwrap().unwrap();
        assert_eq!(l.feature, "FEAT_FRINTTS");
        assert_eq!(fields.collect::<Vec<_>>(), l.words().unwrap(), "word {word:#010x}");
    }
    assert_eq!(seen.len(), 20480);
}

#[test]
fn c_and_rust_fcma_plans_match_for_every_encoding() {
    use sosetta_core::rules::{lower_sm8250, shared_helper_slice, LoweringKind};
    use std::io::{BufReader, Read};
    use std::process::{Command, Stdio};

    let work = std::env::temp_dir().join(format!("sosetta-fcma-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let src = work.join("plans.c");
    let bin = work.join("plans");
    // Stream native-endian words to keep memory bounded for 2,031,616 bodies.
    std::fs::write(&src, r#"
#include <assert.h>
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "sosetta_rt_jit.h"
static void emit(uint32_t word) {
    struct sosetta_jit_plan p;
    assert(!sosetta_jit_build_plan(word, SOSETTA_RT_FEAT_ALL & ~SOSETTA_RT_FEAT_FCMA, &p));
    if (!sosetta_jit_build_plan(word, SOSETTA_RT_FEAT_FCMA, &p)) return;
    assert(p.kind == 2 && !p.can_share && !p.share_off && !p.share_len);
    assert(p.body_len && p.body_len <= SOSETTA_JIT_MAX_BODY);
    uint32_t header[] = { word, p.body_len };
    assert(fwrite(header, sizeof(uint32_t), 2, stdout) == 2);
    assert(fwrite(p.body, sizeof(uint32_t), p.body_len, stdout) == p.body_len);
}
int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    /* All register triples, including V31/V30/V29, aliases and both values
     * of indexed M for every Q, size, H, L and rotation. */
    for (unsigned i = 0; i < (1u << 18); ++i) {
        uint32_t fields = (i & 1023u) | (((i >> 10) & 31u) << 16)
                        | (((i >> 15) & 3u) << 22) | ((i >> 17) << 30);
        for (unsigned r = 0; r < 2; ++r)
            emit(0x2E00E400u | fields | (r << 12));
        for (unsigned r = 0; r < 4; ++r) {
            emit(0x2E00C400u | fields | (r << 11));
            for (unsigned h = 0; h < 2; ++h)
                for (unsigned l = 0; l < 2; ++l)
                    emit(0x2F001000u | fields | (r << 13) | (h << 11) | (l << 21));
        }
    }
    return 0;
}
"#).unwrap();
    let cc = ["cc", "gcc", "clang"].into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok()).expect("need C compiler");
    let inc = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let built = Command::new(cc).args(["-std=c11", "-O2", "-DSOSETTA_RT_NO_HW_FP=1", "-I"])
        .arg(inc).arg(src).arg("-o").arg(&bin).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let mut child = Command::new(bin).stdout(Stdio::piped()).spawn().unwrap();
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut read = || {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes).unwrap();
        u32::from_ne_bytes(bytes)
    };
    // Five vector shapes with six rotations, six indexed H pairs and two indexed S pairs.
    let count = 5 * 6 * 32 * 32 * 32 + 8 * 32 * 4 * 32 * 32;
    let mut total_words = 0;
    let mut single_spills = 0;
    for _ in 0..count {
        let word = read();
        let l = lower_sm8250(word).unwrap().unwrap();
        assert_eq!(l.feature, "FEAT_FCMA");
        assert_eq!(l.kind, LoweringKind::Island);
        assert!(shared_helper_slice(word, &l).unwrap().is_none());
        let body = l.words().unwrap();
        assert!(body.len() <= 8);
        total_words += body.len();
        if body[0] & !31 == 0x3c96_0fe0 {
            assert_eq!(body[body.len() - 1], 0x3cca_07e0 | (body[0] & 31));
            single_spills += 1;
        }
        assert_eq!(read() as usize, body.len(), "word {word:#010x}");
        for &expected in body {
            assert_eq!(read(), expected, "word {word:#010x}");
        }
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    // Per register triple: 10 FCADD and 5 unindexed FCMLA #0 use one Q.
    assert_eq!(single_spills, 15 * 32 * 32 * 32);
    assert!(total_words <= 391 * 32 * 32 * 32);
    assert!(child.wait().unwrap().success());
    std::fs::remove_dir_all(work).unwrap();
}
