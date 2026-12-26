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

    // Minimal pure-integer A64 behavioral simulator for the native Armv8.0-A subset emitted by
    // CSSC lowerings + shared-helper trampolines (B, BL, RET, NOP, MOV/ORR, TBZ, NEG, SUBS,
    // CSEL, MOVZ, MOVN, MRS/MSR NZCV, ADD/SUB SP, STR/LDR/STP/LDP SP, RBIT, CLZ).
    fn sim_cond(nzcv: u32, cond: u32) -> bool {
        let n = ((nzcv >> 31) & 1) != 0;
        let z = ((nzcv >> 30) & 1) != 0;
        let c = ((nzcv >> 29) & 1) != 0;
        let v = ((nzcv >> 28) & 1) != 0;
        match cond & 15 {
            0 => z,                // EQ
            1 => !z,               // NE
            2 => c,                // CS/HS
            3 => !c,               // CC/LO
            8 => c && !z,          // HI
            10 => n == v,          // GE
            11 => n != v,          // LT
            12 => !z && (n == v),  // GT
            13 => z || (n != v),   // LE
            14 => true,            // AL
            other => panic!("unsupported cond {other}"),
        }
    }

    fn sim_exec_patched(
        st: &mut SosettaRtState,
        stack_mem: &mut [u8; 512],
        stack_base_va: u64,
        code_base: u64,
        code: &[u32],
        pool_base: u64,
        pool_words: &[u32],
        stop_pc: u64,
    ) {
        let fetch = |va: u64| -> u32 {
            if va >= code_base && va < code_base + (code.len() as u64) * 4 {
                return code[((va - code_base) / 4) as usize];
            }
            if va >= pool_base && va < pool_base + (pool_words.len() as u64) * 4 {
                return pool_words[((va - pool_base) / 4) as usize];
            }
            panic!("sim fetch out of bounds at {va:#x}");
        };
        let store_u64 = |mem: &mut [u8; 512], va: u64, val: u64| {
            let off = (va - stack_base_va) as usize;
            mem[off..off + 8].copy_from_slice(&val.to_le_bytes());
        };
        let load_u64 = |mem: &[u8; 512], va: u64| -> u64 {
            let off = (va - stack_base_va) as usize;
            u64::from_le_bytes(mem[off..off + 8].try_into().unwrap())
        };

        let mut steps = 0usize;
        while st.pc != stop_pc {
            assert!(steps < 64, "simulator exceeded step bound at pc={:#x}", st.pc);
            steps += 1;
            let w = fetch(st.pc);
            assert_eq!(
                sosetta_core::decode::classify_sm8250(w).status,
                sosetta_core::decode::VerdictKind::Native,
                "emitted non-native instruction {w:#010x}"
            );
            let next_pc = st.pc + 4;
            if w == e::NOP {
                st.pc = next_pc;
            } else if w == e::RET {
                st.pc = st.get_x_zr(30);
            } else if (w & 0xFC00_0000) == 0x1400_0000 {
                // B
                let mut off = (w & 0x03FF_FFFF) as i64;
                if (off & 0x0200_0000) != 0 { off -= 0x0400_0000; }
                st.pc = st.pc.wrapping_add((off * 4) as u64);
            } else if (w & 0xFC00_0000) == 0x9400_0000 {
                // BL
                let mut off = (w & 0x03FF_FFFF) as i64;
                if (off & 0x0200_0000) != 0 { off -= 0x0400_0000; }
                st.set_x_zr(30, next_pc);
                st.pc = st.pc.wrapping_add((off * 4) as u64);
            } else if (w & 0x7F00_0000) == 0x3600_0000 {
                // TBZ / TBNZ
                let bit = (((w >> 31) & 1) << 5) | ((w >> 19) & 31);
                let nz = ((w >> 24) & 1) != 0;
                let mut imm14 = ((w >> 5) & 0x3FFF) as i64;
                if (imm14 & 0x2000) != 0 { imm14 -= 0x4000; }
                let rt = (w & 31) as usize;
                let set = ((st.get_x_zr(rt) >> bit) & 1) != 0;
                st.pc = if set == nz { st.pc.wrapping_add((imm14 * 4) as u64) } else { next_pc };
            } else if (w & 0x7FE0_FFE0) == 0x2A00_03E0 {
                // MOV (ORR Rd, ZR, Rm)
                let sf = (w >> 31) != 0;
                let rm = ((w >> 16) & 31) as usize;
                let rd = (w & 31) as usize;
                let v = st.get_x_zr(rm);
                st.set_x_zr(rd, if sf { v } else { v as u32 as u64 });
                st.pc = next_pc;
            } else if (w & 0x7FE0_FFE0) == 0x4B00_03E0 {
                // NEG (SUB Rd, ZR, Rm)
                let sf = (w >> 31) != 0;
                let rm = ((w >> 16) & 31) as usize;
                let rd = (w & 31) as usize;
                let v = st.get_x_zr(rm);
                let r = if sf { 0u64.wrapping_sub(v) } else { 0u32.wrapping_sub(v as u32) as u64 };
                st.set_x_zr(rd, r);
                st.pc = next_pc;
            } else if (w & 0x7FE0_FC00) == 0x6B00_0000 {
                // SUBS (shifted register, shift=0)
                let sf = (w >> 31) != 0;
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let a = st.get_x_zr(rn);
                let b = st.get_x_zr(rm);
                if sf {
                    let res = a.wrapping_sub(b);
                    let n = (res >> 63) as u32;
                    let z = u32::from(res == 0);
                    let c = u32::from(a >= b);
                    let v = u32::from(((a ^ b) & (a ^ res)) >> 63 != 0);
                    st.nzcv = (n << 31) | (z << 30) | (c << 29) | (v << 28);
                    st.set_x_zr(rd, res);
                } else {
                    let (a32, b32) = (a as u32, b as u32);
                    let res = a32.wrapping_sub(b32);
                    let n = res >> 31;
                    let z = u32::from(res == 0);
                    let c = u32::from(a32 >= b32);
                    let v = u32::from(((a32 ^ b32) & (a32 ^ res)) >> 31 != 0);
                    st.nzcv = (n << 31) | (z << 30) | (c << 29) | (v << 28);
                    st.set_x_zr(rd, res as u64);
                }
                st.pc = next_pc;
            } else if (w & 0x7FE0_0C00) == 0x1A80_0000 {
                // CSEL
                let sf = (w >> 31) != 0;
                let rm = ((w >> 16) & 31) as usize;
                let cond = (w >> 12) & 15;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let pick = if sim_cond(st.nzcv, cond) { st.get_x_zr(rn) } else { st.get_x_zr(rm) };
                st.set_x_zr(rd, if sf { pick } else { pick as u32 as u64 });
                st.pc = next_pc;
            } else if (w & 0x7F80_0000) == 0x5280_0000 {
                // MOVZ
                let sf = (w >> 31) != 0;
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xFFFF) as u64;
                let rd = (w & 31) as usize;
                let v = imm16 << hw;
                st.set_x_zr(rd, if sf { v } else { v as u32 as u64 });
                st.pc = next_pc;
            } else if (w & 0x7F80_0000) == 0x1280_0000 {
                // MOVN
                let sf = (w >> 31) != 0;
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xFFFF) as u64;
                let rd = (w & 31) as usize;
                let v = !(imm16 << hw);
                st.set_x_zr(rd, if sf { v } else { v as u32 as u64 });
                st.pc = next_pc;
            } else if (w & 0xFFFF_FFE0) == 0xD53B_4200 {
                // MRS Xt, NZCV
                st.set_x_zr((w & 31) as usize, st.nzcv as u64);
                st.pc = next_pc;
            } else if (w & 0xFFFF_FFE0) == 0xD51B_4200 {
                // MSR NZCV, Xt
                st.nzcv = (st.get_x_zr((w & 31) as usize) as u32) & 0xF000_0000;
                st.pc = next_pc;
            } else if (w & 0xFFC0_03FF) == 0x9100_03FF || (w & 0xFFC0_03FF) == 0xD100_03FF {
                // ADD/SUB SP, SP, #imm12
                let imm = ((w >> 10) & 0xFFF) as u64;
                let sub = ((w >> 30) & 1) != 0;
                st.sp = if sub { st.sp.wrapping_sub(imm) } else { st.sp.wrapping_add(imm) };
                st.pc = next_pc;
            } else if (w & 0xFFC0_03E0) == 0xF900_03E0 {
                // STR Xt, [SP, #uimm]
                let off = (((w >> 10) & 0xFFF) as u64) * 8;
                store_u64(stack_mem, st.sp + off, st.get_x_zr((w & 31) as usize));
                st.pc = next_pc;
            } else if (w & 0xFFC0_03E0) == 0xF940_03E0 {
                // LDR Xt, [SP, #uimm]
                let off = (((w >> 10) & 0xFFF) as u64) * 8;
                let v = load_u64(stack_mem, st.sp + off);
                st.set_x_zr((w & 31) as usize, v);
                st.pc = next_pc;
            } else if (w & 0xFFE0_0FE0) == 0xF800_0FE0 {
                // STR Xt, [SP, #simm9]! (pre-index)
                let mut imm9 = ((w >> 12) & 0x1FF) as i64;
                if (imm9 & 0x100) != 0 { imm9 -= 0x200; }
                st.sp = st.sp.wrapping_add(imm9 as u64);
                store_u64(stack_mem, st.sp, st.get_x_zr((w & 31) as usize));
                st.pc = next_pc;
            } else if (w & 0xFFE0_0FE0) == 0xF840_07E0 {
                // LDR Xt, [SP], #simm9 (post-index)
                let mut imm9 = ((w >> 12) & 0x1FF) as i64;
                if (imm9 & 0x100) != 0 { imm9 -= 0x200; }
                let v = load_u64(stack_mem, st.sp);
                st.set_x_zr((w & 31) as usize, v);
                st.sp = st.sp.wrapping_add(imm9 as u64);
                st.pc = next_pc;
            } else if (w & 0xFFC0_03E0) == 0xA900_03E0 {
                // STP Xt, Xt2, [SP, #imm7]
                let mut imm7 = ((w >> 15) & 0x7F) as i64;
                if (imm7 & 0x40) != 0 { imm7 -= 0x80; }
                let rt = (w & 31) as usize;
                let rt2 = ((w >> 10) & 31) as usize;
                let base = st.sp.wrapping_add((imm7 * 8) as u64);
                store_u64(stack_mem, base, st.get_x_zr(rt));
                store_u64(stack_mem, base + 8, st.get_x_zr(rt2));
                st.pc = next_pc;
            } else if (w & 0xFFC0_03E0) == 0xA940_03E0 {
                // LDP Xt, Xt2, [SP, #imm7]
                let mut imm7 = ((w >> 15) & 0x7F) as i64;
                if (imm7 & 0x40) != 0 { imm7 -= 0x80; }
                let rt = (w & 31) as usize;
                let rt2 = ((w >> 10) & 31) as usize;
                let base = st.sp.wrapping_add((imm7 * 8) as u64);
                let v1 = load_u64(stack_mem, base);
                let v2 = load_u64(stack_mem, base + 8);
                st.set_x_zr(rt, v1);
                st.set_x_zr(rt2, v2);
                st.pc = next_pc;
            } else if (w & 0x7FFF_FC00) == 0x5AC0_0000 {
                // RBIT
                let sf = (w >> 31) != 0;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let v = st.get_x_zr(rn);
                let r = if sf { v.reverse_bits() } else { (v as u32).reverse_bits() as u64 };
                st.set_x_zr(rd, r);
                st.pc = next_pc;
            } else if (w & 0x7FFF_FC00) == 0x5AC0_1000 {
                // CLZ
                let sf = (w >> 31) != 0;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let v = st.get_x_zr(rn);
                let r = if sf { v.leading_zeros() as u64 } else { (v as u32).leading_zeros() as u64 };
                st.set_x_zr(rd, r);
                st.pc = next_pc;
            } else {
                panic!("unhandled native instruction in simulator: {w:#010x}");
            }
        }
    }

    #[test]
    fn cssc_tier2_jit_matches_tier1_emulation_across_edge_values() {
        let edge_vals: &[u64] = &[
            0,
            1,
            u64::MAX,                      // -1 (64) / -1 (32)
            0x0000_0000_7FFF_FFFF,         // i32::MAX
            0x0000_0000_8000_0000,         // i32::MIN
            0x0000_0000_FFFF_FFFF,         // u32::MAX / -1 (32)
            0x7FFF_FFFF_FFFF_FFFF,         // i64::MAX
            0x8000_0000_0000_0000,         // i64::MIN
            0xDEAD_BEEF_0000_0005,         // dirty upper 32 bits
            0xDEAD_BEEF_FFFF_FF80,         // dirty upper 32 bits + -128 (32)
            0xFFFF_FFFF_FFFF_FF80,         // -128 (64)
            0x0000_0000_0000_007F,         // +127
        ];

        let mut test_words = [0u32; 40];
        let mut n_words = 0usize;
        let mut push_w = |w: u32| {
            test_words[n_words] = w;
            n_words += 1;
        };
        // ABS (32/64, normal, alias, ZR)
        push_w(0x5AC0_2020); // abs w0, w1
        push_w(0xDAC0_2020); // abs x0, x1
        push_w(0x5AC0_2000); // abs w0, w0
        push_w(0xDAC0_23E0); // abs x0, xzr
        push_w(0xDAC0_203F); // abs xzr, x1
        // Reg SMAX/UMAX/SMIN/UMIN (32/64, normal, alias, ZR, scratch collision, X30)
        for sf in [0u32, 1u32] {
            for op in 0u32..4 {
                push_w(0x1AC0_6000 | (sf << 31) | (2 << 16) | (op << 10) | (1 << 5) | 0);
            }
        }
        push_w(0x9AC2_6000); // smax x0, x0, x2 (rd == rn)
        push_w(0x9AC0_6020); // smax x0, x1, x0 (rd == rm)
        push_w(0x9AC1_6020); // smax x0, x1, x1 (rn == rm)
        push_w(0x9AC2_63E0); // smax x0, xzr, x2
        push_w(0x9ADF_6820); // smin x0, x1, xzr
        push_w(0x9AC2_67E0); // umax x0, xzr, x2
        push_w(0x9ADF_6C20); // umin x0, x1, xzr
        push_w(0x9AC2_603F); // smax xzr, x1, x2
        push_w(0x9AD0_6231); // smax x17, x17, x16 (scratch collision)
        push_w(0x9AC2_603E); // smax x30, x1, x2 (X30 dest -> unshared)
        // Imm SMAX/UMAX/SMIN/UMIN (32/64, neg/zero/pos imm8, ZR, alias, X30)
        for sf in [0u32, 1u32] {
            for op in 0u32..4 {
                let imm8 = match op { 0 => 0x80u32, 1 => 0xFFu32, 2 => 0x7Fu32, _ => 0x00u32 };
                push_w(0x11C0_0000 | (sf << 31) | (op << 18) | (imm8 << 10) | (1 << 5) | 0);
            }
        }
        push_w(0x11C0_0000 | (1 << 31) | (2 << 18) | (0xFF << 10) | (31 << 5) | 0); // smin x0, xzr, #-1
        push_w(0x11C0_0000 | (0 << 31) | (2 << 18) | (0x80 << 10) | (31 << 5) | 0); // smin w0, wzr, #-128
        push_w(0x11C0_0000 | (1 << 31) | (0 << 18) | (0x7F << 10) | (31 << 5) | 0); // smax x0, xzr, #127
        push_w(0x11C0_0000 | (1 << 31) | (0 << 18) | (0x80 << 10) | (0 << 5) | 0);  // smax x0, x0, #-128
        push_w(0x11C0_0000 | (1 << 31) | (2 << 18) | (0xFF << 10) | (1 << 5) | 30); // smin x30, x1, #-1

        for share in [false, true] {
            for &word in &test_words[..n_words] {
                let mut code = [word, e::NOP];
                let mut storage = [0u32; 128];
                let code_lo = code.as_mut_ptr() as usize as u64;
                let code_hi = code_lo + 8;
                let pool_base = storage.as_mut_ptr() as usize as u64;
                let mut pool = SosettaJitPool {
                    base: storage.as_mut_ptr().cast(),
                    capacity: storage.len() * 4,
                    used: 0,
                    code_lo,
                    code_hi,
                    share_helpers: i32::from(share),
                    helpers: [HelperEntry::default(); HELPER_SLOTS],
                    stats: SosettaJitStats::default(),
                };
                unsafe extern "C" fn read_test_code(
                    ctx: *mut core::ffi::c_void, addr: u64, dst: *mut u8, size: usize, _: i32,
                ) -> i32 {
                    let base = ctx as usize as u64;
                    if addr < base || addr + size as u64 > base + 8 {
                        return -1;
                    }
                    core::ptr::copy_nonoverlapping(addr as usize as *const u8, dst, size);
                    0
                }
                let ops = SosettaRtOps {
                    ctx: code_lo as usize as *mut core::ffi::c_void,
                    read_mem: Some(read_test_code),
                    ..SosettaRtOps::default()
                };
                let mut patch_st = SosettaRtState::default();
                patch_st.pc = code_lo;
                let rc = handle_sigill(Some(&mut pool), &mut patch_st, Some(&ops), FEAT_CSSC);
                assert_eq!(rc, JIT_PATCHED, "word {word:#010x} (share={share}) failed to patch");
                assert_eq!(patch_st.pc, code_lo, "JIT_PATCHED must not advance PC");

                for &a in edge_vals {
                    for &b in &[0u64, 1, u64::MAX, 0x8000_0000, 0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF] {
                        for &init_nzcv in &[0x0000_0000u32, 0xA000_0000u32, 0x5000_0000u32] {
                            let stack_base_va = 0x1000_0000u64;
                            let init_sp = stack_base_va + 384; // 128-byte redzone is [256..384), frame at [224..256)
                            let mut stack_mem = [0xCCu8; 512];
                            let mut ref_st = SosettaRtState::default();
                            for r in 0..31 {
                                ref_st.x[r] = 0x1111_0000_0000_0000u64 | (r as u64);
                            }
                            ref_st.x[0] = a;
                            ref_st.x[1] = a;
                            ref_st.x[2] = b;
                            ref_st.x[16] = b;
                            ref_st.x[17] = a;
                            ref_st.x[30] = 0xCAFE_BABE_1234_5678;
                            ref_st.sp = init_sp;
                            ref_st.pc = code_lo;
                            ref_st.nzcv = init_nzcv;

                            let mut jit_st = ref_st;
                            assert_eq!(emulate::emulate(&mut ref_st, word, None, FEAT_CSSC), RT_HANDLED);
                            sim_exec_patched(
                                &mut jit_st,
                                &mut stack_mem,
                                stack_base_va,
                                code_lo,
                                &code,
                                pool_base,
                                &storage,
                                code_lo + 4,
                            );
                            assert_eq!(jit_st.x, ref_st.x, "GPR mismatch for word={word:#010x} a={a:#x} b={b:#x} share={share}");
                            assert_eq!(jit_st.sp, init_sp, "SP mismatch for word={word:#010x}");
                            assert_eq!(jit_st.nzcv, init_nzcv, "NZCV clobbered for word={word:#010x}");
                            // Verify the 128-byte red zone [init_sp - 128 .. init_sp) was untouched!
                            assert!(
                                stack_mem[256..384].iter().all(|&byte| byte == 0xCC),
                                "128-byte red zone clobbered by word={word:#010x}"
                            );
                        }
                    }
                }
            }
        }
    }
}
