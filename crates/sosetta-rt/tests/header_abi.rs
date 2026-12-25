// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Verify that `crates/sosetta-rt/include/sosetta_rt_{emulate,ffi,jit}.h` match
//! the exported `#[no_mangle] extern "C"` FFI signatures, struct layouts, and
//! constants in `sosetta-rt`.

use core::mem::{align_of, offset_of, size_of};
use sosetta_rt::emulate::{
    SosettaRtOps, SosettaRtState, FEAT_ALL, FEAT_CSSC, FEAT_DIT, FEAT_ECV, FEAT_FCMA, FEAT_FLAGM,
    FEAT_FLAGM2, FEAT_FRINTTS, FEAT_JSCVT, FEAT_LRCPC2, FEAT_LSE2, FEAT_SB, FEAT_SHA3, FEAT_SHA512,
    FEAT_SSBS, FPSR_IDC, FPSR_IOC, FPSR_IXC, PSTATE_DIT_BIT, PSTATE_SSBS_BIT, RT_HANDLED,
    RT_MEM_FAULT, RT_UNHANDLED,
};
use sosetta_rt::ffi::{
    sosetta_jit_handle_sigbus_rs, sosetta_jit_handle_sigill_rs, sosetta_jit_init_rs,
    sosetta_rt_emulate_align_rs, sosetta_rt_emulate_rs,
};
use sosetta_rt::jit::{
    HelperEntry, SosettaJitPool, SosettaJitStats, HELPER_SLOTS, JIT_EMULATED, JIT_MEM_FAULT,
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
    assert_eq!(size_of::<SosettaRtOps>(), 56);
    assert_eq!(size_of::<HelperEntry>(), 16);
    assert_eq!(size_of::<SosettaJitStats>(), 80);
    assert!(size_of::<SosettaJitPool>() >= size_of::<HelperEntry>() * HELPER_SLOTS + size_of::<SosettaJitStats>());

    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_rt_state) == 800"));
    assert!(FFI_H.contains("_Static_assert(_Alignof(struct sosetta_rt_state) == 16"));
    assert!(FFI_H.contains("_Static_assert(__builtin_offsetof(struct sosetta_rt_state, v) == 288"));
    assert!(FFI_H.contains("_Static_assert(sizeof(struct sosetta_rt_ops) == 56"));
}

#[test]
fn exported_rust_ffi_signatures_match_c_headers() {
    // Compile-time signature checks against the exact C ABI types.
    type EmulateFn = unsafe extern "C" fn(*mut SosettaRtState, u32, *const SosettaRtOps, u32) -> i32;
    type JitInitFn = unsafe extern "C" fn(*mut SosettaJitPool, *mut u8, usize, u64, u64, i32);
    type JitHandleFn =
        unsafe extern "C" fn(*mut SosettaJitPool, *mut SosettaRtState, *const SosettaRtOps, u32) -> i32;

    let _emulate: EmulateFn = sosetta_rt_emulate_rs;
    let _emulate_align: EmulateFn = sosetta_rt_emulate_align_rs;
    let _jit_init: JitInitFn = sosetta_jit_init_rs;
    let _jit_sigill: JitHandleFn = sosetta_jit_handle_sigill_rs;
    let _jit_sigbus: JitHandleFn = sosetta_jit_handle_sigbus_rs;

    let ffi_h_norm = normalize_ws(FFI_H).replace("( ", "(");
    let expected_c_decls = [
        "int sosetta_rt_emulate_rs(struct sosetta_rt_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
        "int sosetta_rt_emulate_align_rs(struct sosetta_rt_state *st, uint32_t word, const struct sosetta_rt_ops *ops, uint32_t policy);",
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
            "sosetta_rt_emulate_align_rs",
            "sosetta_jit_init_rs",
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
