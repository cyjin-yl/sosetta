// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Sosetta Tier 2 Real-Time Lazy Self-Patching JIT (`#![no_std]`, zero-alloc).
//!
//! Directly reuses `sosetta_core::rules::lower_sm8250` and
//! `sosetta_core::rules::shared_helper_slice` — zero duplicated lowering logic
//! between offline static translation and real-time JIT!

use sosetta_core::encode as e;
use sosetta_core::rules::{self, LoweringKind, FRAME};

use crate::emulate::{
    self, SosettaRtOps, SosettaRtState, FEAT_CSSC, FEAT_ECV, FEAT_FLAGM, FEAT_FLAGM2, FEAT_JSCVT,
    FEAT_LRCPC2, FEAT_SB, FEAT_SHA3, RT_HANDLED, RT_MEM_FAULT,
};

pub const HELPER_SLOTS: usize = 256;

pub const JIT_UNHANDLED: i32 = 0;
pub const JIT_PATCHED: i32 = 1;
pub const JIT_EMULATED: i32 = 2;
pub const JIT_MEM_FAULT: i32 = -1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HelperEntry {
    pub word: u32,
    pub pad: u32,
    pub helper_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SosettaJitStats {
    pub traps_total: u64,
    pub patched_inline: u64,
    pub patched_island: u64,
    pub patched_shared: u64,
    pub helpers_emitted: u64,
    pub emulated_fallback: u64,
    pub rejected_exclusive: u64,
    pub rejected_pool_full: u64,
    pub rejected_range: u64,
    pub align_emulated: u64,
}

#[repr(C)]
pub struct SosettaJitPool {
    pub base: *mut u8,
    pub capacity: usize,
    pub used: usize,
    pub code_lo: u64,
    pub code_hi: u64,
    pub share_helpers: i32,
    pub helpers: [HelperEntry; HELPER_SLOTS],
    pub stats: SosettaJitStats,
}

impl SosettaJitPool {
    pub fn init(
        &mut self,
        island_mem: *mut u8,
        capacity: usize,
        code_lo: u64,
        code_hi: u64,
        share_helpers: bool,
    ) {
        self.base = island_mem;
        self.capacity = capacity & !3usize;
        self.used = 0;
        self.code_lo = code_lo;
        self.code_hi = code_hi;
        self.share_helpers = i32::from(share_helpers);
        self.helpers = [HelperEntry::default(); HELPER_SLOTS];
        self.stats = SosettaJitStats::default();
    }

    fn find_helper(&self, word: u32) -> u64 {
        let h = (word.wrapping_mul(2654435761) as usize) & (HELPER_SLOTS - 1);
        for i in 0..HELPER_SLOTS {
            let idx = (h + i) & (HELPER_SLOTS - 1);
            if self.helpers[idx].helper_va == 0 {
                return 0;
            }
            if self.helpers[idx].word == word {
                return self.helpers[idx].helper_va;
            }
        }
        0
    }

    fn store_helper(&mut self, word: u32, va: u64) {
        let h = (word.wrapping_mul(2654435761) as usize) & (HELPER_SLOTS - 1);
        for i in 0..HELPER_SLOTS {
            let idx = (h + i) & (HELPER_SLOTS - 1);
            if self.helpers[idx].helper_va == 0 || self.helpers[idx].word == word {
                self.helpers[idx].word = word;
                self.helpers[idx].helper_va = va;
                return;
            }
        }
    }
}

#[inline]
pub fn flush_icache(start: u64, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack, preserves_flags));
        let dline = 4u64 << ((ctr >> 16) & 15);
        let iline = 4u64 << (ctr & 15);
        let end = start.wrapping_add(len as u64);
        let mut p = start & !(dline - 1);
        while p < end {
            core::arch::asm!("dc cvau, {}", in(reg) p, options(nostack, preserves_flags));
            p = p.wrapping_add(dline);
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        let mut p = start & !(iline - 1);
        while p < end {
            core::arch::asm!("ic ivau, {}", in(reg) p, options(nostack, preserves_flags));
            p = p.wrapping_add(iline);
        }
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (start, len);
    }
}

fn near_exclusive(pool: &SosettaJitPool, pc: u64, ops: Option<&SosettaRtOps>) -> bool {
    if pool.code_hi <= pool.code_lo || pc < pool.code_lo || pc + 4 > pool.code_hi {
        return false;
    }
    let lo = if pc >= pool.code_lo + 64 { pc - 64 } else { pool.code_lo };
    let hi = if pc + 68 <= pool.code_hi { pc + 68 } else { pool.code_hi };
    let mut saw_before = false;
    let mut saw_after = false;
    let mut buf = [0u8; 4];
    let mut a = lo;
    while a < pc {
        if emulate::read_mem(ops, a, &mut buf, false) == 0
            && sosetta_core::decode::is_exclusive_access_word(u32::from_le_bytes(buf))
        {
            saw_before = true;
        }
        a += 4;
    }
    let mut a = pc + 4;
    while a < hi {
        if emulate::read_mem(ops, a, &mut buf, false) == 0
            && sosetta_core::decode::is_exclusive_access_word(u32::from_le_bytes(buf))
        {
            saw_after = true;
        }
        a += 4;
    }
    saw_before && saw_after
}

#[inline]
fn feature_bit(feature: &str) -> u32 {
    match feature {
        "FEAT_LRCPC2" => FEAT_LRCPC2,
        "FEAT_JSCVT" => FEAT_JSCVT,
        "FEAT_FlagM" => FEAT_FLAGM,
        "FEAT_FlagM2" => FEAT_FLAGM2,
        "FEAT_SHA3" => FEAT_SHA3,
        "FEAT_SB" => FEAT_SB,
        "FEAT_ECV" => FEAT_ECV,
        "FEAT_CSSC" => FEAT_CSSC,
        _ => 0,
    }
}

// Validate all lowering metadata before the first pool or code mutation.
// Failure leaves Tier 1 as the existing fallback; no partial body is published.
fn try_patch_lowering(
    p: &mut SosettaJitPool,
    st: &SosettaRtState,
    word: u32,
    lowering: &rules::Lowering,
) -> Result<Option<i32>, rules::RejectReason> {
    let body = lowering.words()?;
    let helper = if p.share_helpers != 0 {
        rules::shared_helper_slice(word, lowering)?
    } else {
        None
    };
    match lowering.kind {
        LoweringKind::Inline => {
            if let Some(&insn0) = body.first() {
                unsafe {
                    core::ptr::write_volatile(st.pc as usize as *mut u32, insn0);
                }
                flush_icache(st.pc, 4);
                p.stats.patched_inline += 1;
                return Ok(Some(JIT_PATCHED));
            }
        }
        LoweringKind::Island => {
            if p.share_helpers != 0 {
                if let Some(slice) = helper {
                    let existing = p.find_helper(word);
                    let need_helper = if existing != 0 { 0 } else { (slice.len() + 1) * 4 };
                    let need_tramp = 16usize;
                    if p.used.checked_add(need_helper).and_then(|used| used.checked_add(need_tramp)).is_some_and(|end| end <= p.capacity) {
                        let cursor_va = unsafe { p.base.add(p.used) } as usize as u64;
                        let helper_va = if existing != 0 { existing } else { cursor_va };
                        let tramp_va = if existing != 0 { cursor_va } else { cursor_va + need_helper as u64 };
                        if let (Ok(site_b), Ok(bl_h), Ok(back_b), Ok(pro), Ok(epi)) = (
                            e::branch(st.pc, tramp_va),
                            e::branch_link(tramp_va + 4, helper_va),
                            e::branch(tramp_va + 12, st.pc + 4),
                            e::str_sp_pre(30, -(FRAME as i32)),
                            e::ldr_sp_post(30, FRAME as i32),
                        ) {
                            unsafe {
                                if existing == 0 {
                                    let hp = helper_va as usize as *mut u32;
                                    for (i, &insn) in slice.iter().enumerate() {
                                        core::ptr::write_volatile(hp.add(i), insn);
                                    }
                                    core::ptr::write_volatile(hp.add(slice.len()), e::RET);
                                    p.store_helper(word, helper_va);
                                    p.stats.helpers_emitted += 1;
                                }
                                let tp = tramp_va as usize as *mut u32;
                                core::ptr::write_volatile(tp.add(0), pro);
                                core::ptr::write_volatile(tp.add(1), bl_h);
                                core::ptr::write_volatile(tp.add(2), epi);
                                core::ptr::write_volatile(tp.add(3), back_b);
                                flush_icache(cursor_va, need_helper + need_tramp);
                                p.used += need_helper + need_tramp;
                                core::ptr::write_volatile(st.pc as usize as *mut u32, site_b);
                                flush_icache(st.pc, 4);
                            }
                            p.stats.patched_shared += 1;
                            return Ok(Some(JIT_PATCHED));
                        } else {
                            p.stats.rejected_range += 1;
                        }
                    } else {
                        p.stats.rejected_pool_full += 1;
                    }
                }
            }
            let need = (body.len() + 1) * 4;
            if p.used.checked_add(need).is_some_and(|end| end <= p.capacity) {
                let isl_va = unsafe { p.base.add(p.used) } as usize as u64;
                if let (Ok(site_b), Ok(back_b)) = (
                    e::branch(st.pc, isl_va),
                    e::branch(isl_va + (body.len() as u64) * 4, st.pc + 4),
                ) {
                    unsafe {
                        let ip = isl_va as usize as *mut u32;
                        for (i, &insn) in body.iter().enumerate() {
                            core::ptr::write_volatile(ip.add(i), insn);
                        }
                        core::ptr::write_volatile(ip.add(body.len()), back_b);
                        flush_icache(isl_va, need);
                        p.used += need;
                        core::ptr::write_volatile(st.pc as usize as *mut u32, site_b);
                        flush_icache(st.pc, 4);
                    }
                    p.stats.patched_island += 1;
                    return Ok(Some(JIT_PATCHED));
                } else {
                    p.stats.rejected_range += 1;
                }
            } else {
                p.stats.rejected_pool_full += 1;
            }
        }
    }
    Ok(None)
}

/// Main Tier 2 + Tier 1 `SIGILL` trap handler.
pub fn handle_sigill(
    mut pool: Option<&mut SosettaJitPool>,
    st: &mut SosettaRtState,
    ops: Option<&SosettaRtOps>,
    policy: u32,
) -> i32 {
    let mut wbuf = [0u8; 4];
    if emulate::read_mem(ops, st.pc, &mut wbuf, false) != 0 {
        return JIT_MEM_FAULT;
    }
    let word = u32::from_le_bytes(wbuf);
    if let Some(p) = pool.as_deref_mut() {
        p.stats.traps_total += 1;
    }

    if let Some(p) = pool.as_deref_mut() {
        let in_window = !p.base.is_null()
            && p.code_hi > p.code_lo
            && st.pc >= p.code_lo
            && st.pc + 4 <= p.code_hi;
        if in_window {
            if near_exclusive(p, st.pc, ops) {
                p.stats.rejected_exclusive += 1;
            } else if let Ok(Some(lowering)) = rules::lower_sm8250(word) {
                if (policy & feature_bit(lowering.feature)) != 0 {
                    if let Ok(Some(result)) = try_patch_lowering(p, st, word, &lowering) {
                        return result;
                    }
                }
            }
        }
    }

    let rc = emulate::emulate(st, word, ops, policy);
    if rc == RT_HANDLED {
        if let Some(p) = pool {
            p.stats.emulated_fallback += 1;
        }
        return JIT_EMULATED;
    }
    if rc == RT_MEM_FAULT {
        return JIT_MEM_FAULT;
    }
    JIT_UNHANDLED
}

/// Alignment-fault (`SIGBUS` / `DFSC_ALIGNMENT`) fallback handler.
pub fn handle_sigbus(
    pool: Option<&mut SosettaJitPool>,
    st: &mut SosettaRtState,
    ops: Option<&SosettaRtOps>,
    policy: u32,
) -> i32 {
    let mut wbuf = [0u8; 4];
    if emulate::read_mem(ops, st.pc, &mut wbuf, false) != 0 {
        return JIT_MEM_FAULT;
    }
    let word = u32::from_le_bytes(wbuf);
    let rc = emulate::emulate_align(st, word, ops, policy);
    if rc == RT_HANDLED {
        if let Some(p) = pool {
            p.stats.align_emulated += 1;
        }
        return JIT_EMULATED;
    }
    if rc == RT_MEM_FAULT {
        return JIT_MEM_FAULT;
    }
    JIT_UNHANDLED
}


#[cfg(test)]
mod lowering_contract_tests {
    use super::*;

    #[test]
    fn invalid_lowering_does_not_publish_code_or_consume_pool() {
        let mut code = [0xD503_30FFu32];
        let mut storage = [0xA5A5_A5A5u32; 64];
        let mut pool = SosettaJitPool {
            base: storage.as_mut_ptr().cast(), capacity: storage.len() * 4, used: 8,
            code_lo: code.as_mut_ptr() as usize as u64,
            code_hi: code.as_mut_ptr() as usize as u64 + 4,
            share_helpers: 1, helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        };
        let mut state = SosettaRtState::default();
        state.pc = pool.code_lo;
        for len in [0, 49, 255] {
            let mut lowering = rules::lower_sm8250(code[0]).unwrap().unwrap();
            lowering.len = len;
            assert_eq!(try_patch_lowering(&mut pool, &state, code[0], &lowering),
                Err(rules::RejectReason::InvalidBodyLength));
            assert_eq!(pool.used, 8);
            assert_eq!(code, [0xD503_30FF]);
            assert_eq!(storage, [0xA5A5_A5A5; 64]);
            assert!(pool.helpers.iter().all(|entry| entry.helper_va == 0));
            assert_eq!(pool.stats.patched_inline + pool.stats.patched_island +
                pool.stats.patched_shared + pool.stats.helpers_emitted, 0);
        }
        let mut lowering = rules::lower_sm8250(code[0]).unwrap().unwrap();
        lowering.kind = LoweringKind::Inline;
        assert_eq!(try_patch_lowering(&mut pool, &state, code[0], &lowering),
            Err(rules::RejectReason::InvalidBodyLength));
        assert_eq!(pool.used, 8);
        assert_eq!(code, [0xD503_30FF]);
        assert_eq!(storage, [0xA5A5_A5A5; 64]);
    }

    #[test]
    fn unsupported_word_preserves_code_and_pool() {
        let mut code = [u32::MAX];
        let mut storage = [0xA5A5_A5A5u32; 64];
        let mut pool = SosettaJitPool {
            base: storage.as_mut_ptr().cast(), capacity: storage.len() * 4, used: 0,
            code_lo: code.as_mut_ptr() as usize as u64,
            code_hi: code.as_mut_ptr() as usize as u64 + 4,
            share_helpers: 1, helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        };
        struct CodeWord {
            ptr: *const u32,
            reads: usize,
        }
        unsafe extern "C" fn read_code(
            ctx: *mut core::ffi::c_void, addr: u64, dst: *mut u8, size: usize, _: i32,
        ) -> i32 {
            let source = &mut *(ctx as *mut CodeWord);
            if addr != source.ptr as usize as u64 || size != core::mem::size_of::<u32>() {
                return -1;
            }
            core::ptr::copy_nonoverlapping(source.ptr.cast::<u8>(), dst, size);
            source.reads += 1;
            0
        }
        let mut source = CodeWord { ptr: code.as_ptr(), reads: 0 };
        let ops = SosettaRtOps {
            ctx: (&mut source as *mut CodeWord).cast(),
            read_mem: Some(read_code),
            ..SosettaRtOps::default()
        };
        let mut state = SosettaRtState::default();
        state.pc = pool.code_lo;
        assert_eq!(handle_sigill(Some(&mut pool), &mut state, Some(&ops), u32::MAX), JIT_UNHANDLED);
        assert_eq!(source.reads, 1);
        assert_eq!(pool.used, 0);
        assert_eq!(code, [u32::MAX]);
        assert_eq!(storage, [0xA5A5_A5A5; 64]);
        assert!(pool.helpers.iter().all(|entry| entry.helper_va == 0));
    }
}
