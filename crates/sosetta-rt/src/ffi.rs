// SPDX-License-Identifier: BSD-2-Clause-Patent
//! C-ABI FFI surface for linking `libsosetta_rt.a` into XNU EL1 (`sleh.c`) or
//! freestanding C runtimes.

use crate::emulate::{self, SosettaRtIntState, SosettaRtOps, SosettaRtState};
use crate::jit::{self, SosettaJitPool, SosettaJitWarmupStats};

#[no_mangle]
pub unsafe extern "C" fn sosetta_rt_emulate_rs(
    st: *mut SosettaRtState,
    word: u32,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return emulate::RT_UNHANDLED;
    }
    emulate::emulate(&mut *st, word, ops.as_ref(), policy)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_rt_emulate_int_only_rs(
    st: *mut SosettaRtIntState,
    word: u32,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return emulate::RT_UNHANDLED;
    }
    emulate::emulate_int_only(&mut *st, word, ops.as_ref(), policy)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_rt_emulate_align_rs(
    st: *mut SosettaRtState,
    word: u32,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return emulate::RT_UNHANDLED;
    }
    emulate::emulate_align(&mut *st, word, ops.as_ref(), policy)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_rt_emulate_align_int_only_rs(
    st: *mut SosettaRtIntState,
    word: u32,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return emulate::RT_UNHANDLED;
    }
    emulate::emulate_align_int_only(&mut *st, word, ops.as_ref(), policy)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_init_rs(
    pool: *mut SosettaJitPool,
    island_mem: *mut u8,
    capacity: usize,
    code_lo: u64,
    code_hi: u64,
    share_helpers: i32,
) {
    if let Some(p) = pool.as_mut() {
        p.init(island_mem, capacity, code_lo, code_hi, share_helpers != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_prewarm_helpers_rs(
    pool: *mut SosettaJitPool,
    ops: *const SosettaRtOps,
) -> usize {
    match pool.as_mut() {
        Some(p) => jit::prewarm_helpers(p, ops.as_ref()),
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_warmup_page_rs(
    pool: *mut SosettaJitPool,
    page_base_va: u64,
    page_size: usize,
    fault_va: u64,
    ops: *const SosettaRtOps,
    out_stats: *mut SosettaJitWarmupStats,
) -> i32 {
    let Some(p) = pool.as_mut() else {
        if let Some(out) = out_stats.as_mut() {
            *out = SosettaJitWarmupStats::default();
        }
        return jit::JIT_MEM_FAULT;
    };
    jit::warmup_page(p, page_base_va, page_size, fault_va, ops.as_ref(), out_stats.as_mut())
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_warmup_page_policy_rs(
    pool: *mut SosettaJitPool,
    page_base_va: u64,
    page_size: usize,
    fault_va: u64,
    ops: *const SosettaRtOps,
    policy: u32,
    out_stats: *mut SosettaJitWarmupStats,
) -> i32 {
    let Some(p) = pool.as_mut() else {
        if let Some(out) = out_stats.as_mut() {
            *out = SosettaJitWarmupStats::default();
        }
        return jit::JIT_MEM_FAULT;
    };
    jit::warmup_page_with_policy(
        p,
        page_base_va,
        page_size,
        fault_va,
        ops.as_ref(),
        policy,
        out_stats.as_mut(),
    )
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_handle_sigill_rs(
    pool: *mut SosettaJitPool,
    st: *mut SosettaRtState,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return jit::JIT_UNHANDLED;
    }
    jit::handle_sigill(pool.as_mut(), &mut *st, ops.as_ref(), policy)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_jit_handle_sigbus_rs(
    pool: *mut SosettaJitPool,
    st: *mut SosettaRtState,
    ops: *const SosettaRtOps,
    policy: u32,
) -> i32 {
    if st.is_null() {
        return jit::JIT_UNHANDLED;
    }
    jit::handle_sigbus(pool.as_mut(), &mut *st, ops.as_ref(), policy)
}
