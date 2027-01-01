// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Sosetta Tier 2 Real-Time Lazy Self-Patching JIT & Page-Batch Warmup Engine
//! (`#![no_std]`, zero-alloc).
//!
//! Directly reuses `sosetta_core::rules::lower_sm8250`,
//! `sosetta_core::rules::shared_helper_slice`, and
//! `sosetta_core::decode::decode_flow` — zero duplicated lowering or
//! control-flow logic between offline static translation and real-time JIT!

use sosetta_core::decode::{self, Flow};
use sosetta_core::encode as e;
use sosetta_core::rules::{self, LoweringKind, FRAME};

use crate::emulate::{
    self, SosettaRtOps, SosettaRtState, FEAT_ALL, FEAT_CSSC, FEAT_ECV, FEAT_FLAGM, FEAT_FLAGM2,
    FEAT_FCMA, FEAT_FRINTTS, FEAT_JSCVT, FEAT_LRCPC2, FEAT_SB, FEAT_SHA3, RT_HANDLED, RT_MEM_FAULT,
};

pub const HELPER_SLOTS: usize = 256;

pub const JIT_UNHANDLED: i32 = 0;
pub const JIT_PATCHED: i32 = 1;
pub const JIT_EMULATED: i32 = 2;
pub const JIT_MEM_FAULT: i32 = -1;

/// Deterministic list of the hottest shared-helper-eligible foreign A64 words
/// pre-emitted up front by `prewarm_helpers` (`FlagM`, `FlagM2`, `JSCVT`, and
/// `CSSC` `SMAX`/`SMIN`/`UMAX`/`UMIN` on common ABI registers).
pub const PREWARM_HELPER_WORDS: &[u32] = &[
    // FEAT_FlagM / FEAT_FlagM2 (operand-independent + hot ABI regs)
    0xD500_401F, // cfinv
    0xD500_405F, // axflag
    0xD500_403F, // xaflag
    0x3A00_080D, // setf8  w0
    0x3A00_480D, // setf16 w0
    0x3A00_090D, // setf8  w8
    0x3A00_490D, // setf16 w8
    // FEAT_JSCVT (hot ABI regs)
    0x1E7E_0000, // fjcvtzs w0, d0
    0x1E7E_0001, // fjcvtzs w1, d0
    0x1E7E_0008, // fjcvtzs w8, d0
    0x1E7E_0009, // fjcvtzs w9, d0
    0x1E7E_0020, // fjcvtzs w0, d1
    0x1E7E_0108, // fjcvtzs w8, d8
    // FEAT_CSSC SMAX/SMIN/UMAX/UMIN (reg & imm on hot ABI regs)
    0x9AC1_6000, // smax x0, x0, x1
    0x9AC1_6800, // smin x0, x0, x1
    0x9AC1_6400, // umax x0, x0, x1
    0x9AC1_6C00, // umin x0, x0, x1
    0x1AC1_6000, // smax w0, w0, w1
    0x1AC1_6800, // smin w0, w0, w1
    0x1AC1_6400, // umax w0, w0, w1
    0x1AC1_6C00, // umin w0, w0, w1
    0x9AC2_6020, // smax x0, x1, x2
    0x9AC2_6820, // smin x0, x1, x2
    0x9AC2_6420, // umax x0, x1, x2
    0x9AC2_6C20, // umin x0, x1, x2
    0x91C0_0000, // smax x0, x0, #0
    0x91C8_0000, // smin x0, x0, #0
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HelperEntry {
    pub word: u32,
    pub pad: u32,
    pub helper_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    /* v0.6.0 page-batch warmup counters (appended to preserve ABI order) */
    pub pages_warmed: u64,
    pub sites_batch_patched: u64,
    pub traps_avoided: u64,
}

/// Per-call diagnostics and batched cache-maintenance ranges returned by
/// `warmup_page` / `sosetta_jit_warmup_page` (64 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SosettaJitWarmupStats {
    pub words_scanned: u32,
    pub sites_patched: u32,
    pub sites_skipped_exclusive: u32,
    pub sites_skipped_pool_full: u32,
    pub sites_skipped_range: u32,
    pub fault_site_patched: u32,
    pub helpers_emitted: u32,
    pub sites_skipped_unproven: u32,
    pub island_flush_start: u64,
    pub island_flush_len: usize,
    pub code_flush_start: u64,
    pub code_flush_len: usize,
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

    // Some A64 register and immediate families share the entire low byte.
    // Select the high bits of the product, just like the C11 implementation.
    // Return either the matching slot or the first vacancy. Never evict a
    // helper that published trampolines may still reference.
    fn helper_slot(&self, word: u32) -> Option<usize> {
        const SHIFT: u32 = 32 - HELPER_SLOTS.trailing_zeros();
        let h = (word.wrapping_mul(2654435761) >> SHIFT) as usize;
        for i in 0..HELPER_SLOTS {
            let idx = (h + i) & (HELPER_SLOTS - 1);
            let entry = &self.helpers[idx];
            if entry.helper_va == 0 || entry.word == word {
                return Some(idx);
            }
        }
        None
    }

    pub fn find_helper(&self, word: u32) -> u64 {
        self.helper_slot(word).map_or(0, |idx| self.helpers[idx].helper_va)
    }
}

#[inline]
pub fn flush_icache(start: u64, len: usize) {
    if len == 0 {
        return;
    }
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

#[inline]
fn flush_icache_with_ops(ops: Option<&SosettaRtOps>, start: u64, len: usize) {
    if len == 0 {
        return;
    }
    if let Some(o) = ops {
        if let Some(f) = o.flush_icache {
            unsafe {
                f(o.ctx, start, len);
            }
            return;
        }
    }
    flush_icache(start, len);
}

#[inline]
fn write_code_word(ops: Option<&SosettaRtOps>, addr: u64, word: u32) -> i32 {
    if let Some(o) = ops {
        if let Some(f) = o.write_mem {
            let bytes = word.to_le_bytes();
            return unsafe { f(o.ctx, addr, bytes.as_ptr(), bytes.len(), 1) };
        }
    }
    #[cfg(not(feature = "require-mem-ops"))]
    unsafe {
        core::ptr::write_volatile(addr as usize as *mut u32, word);
        0
    }
    #[cfg(feature = "require-mem-ops")]
    {
        let _ = (addr, word);
        -1
    }
}

// Batch each side of the fault separately. Never issue a bulk read across
// a 4 KiB boundary. Word-only providers retain the scalar fallback.
fn has_exclusive(ops: Option<&SosettaRtOps>, start: u64, len: usize) -> bool {
    if len > 4 && (start & 4095) + len as u64 <= 4096 && ops.is_some_and(|o| o.read_mem.is_some()) {
        let mut buf = [0u8; WARMUP_EXCL_HALO * 4];
        if let Some(bytes) = buf.get_mut(..len) {
            if emulate::read_mem(ops, start, bytes, false) == 0 {
                return bytes.chunks_exact(4).any(|b| {
                    decode::is_exclusive_access_word(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                });
            }
        }
    }
    let mut buf = [0u8; 4];
    (0..len).step_by(4).any(|off| {
        emulate::read_mem(ops, start + off as u64, &mut buf, false) == 0
            && decode::is_exclusive_access_word(u32::from_le_bytes(buf))
    })
}

fn near_exclusive(pool: &SosettaJitPool, pc: u64, ops: Option<&SosettaRtOps>) -> bool {
    let limit = (WARMUP_EXCL_HALO * 4) as u64;
    let before = pc.saturating_sub(pool.code_lo).min(limit) & !3;
    let after = pool.code_hi.saturating_sub(pc).saturating_sub(4).min(limit) & !3;
    before != 0 && after != 0
        && has_exclusive(ops, pc - before, before as usize)
        && has_exclusive(ops, pc + 4, after as usize)
}

#[inline(always)]
fn word_feature_bit(word: u32) -> u32 {
    match (word >> 24) as u8 {
        0x19 | 0x59 | 0x99 | 0xD9 if (word & 0x3F20_0C00) == 0x1900_0000 => FEAT_LRCPC2,
        0x0E | 0x2E | 0x4E | 0x6E
            if word & 0x9FBF_EC00 == 0x0E21_E800 && word & 0x4040_0000 != 0x0040_0000 => FEAT_FRINTTS,
        0x2E | 0x6E | 0x2F | 0x6F if sosetta_core::decode::fcma_mnemonic(word).is_some() => FEAT_FCMA,
        0x1E if (word & 0xFFBE_7C00) == 0x1E28_4000 => FEAT_FRINTTS,
        0x1E if (word & 0xFFFF_FC00) == 0x1E7E_0000 => FEAT_JSCVT,
        0xD5 => {
            if word == 0xD500_401F {
                FEAT_FLAGM
            } else if word == 0xD500_403F || word == 0xD500_405F {
                FEAT_FLAGM2
            } else if word == 0xD503_30FF {
                FEAT_SB
            } else if (word & 0xFFFF_FFE0) == 0xD53B_E0C0 {
                FEAT_ECV
            } else {
                0
            }
        }
        0xBA if (word & 0xFFE0_7C10) == 0xBA00_0400 => FEAT_FLAGM,
        0x3A if (word & 0xFFFF_BC1F) == 0x3A00_080D => FEAT_FLAGM,
        0xCE => FEAT_SHA3,
        0x5A | 0xDA
            if matches!(word & 0x7FFF_FC00, 0x5AC0_1800 | 0x5AC0_1C00 | 0x5AC0_2000) =>
        {
            FEAT_CSSC
        }
        0x1A | 0x9A if (word & 0x7FE0_F000) == 0x1AC0_6000 => FEAT_CSSC,
        0x11 | 0x91 if (word & 0x7FF0_0000) == 0x11C0_0000 => FEAT_CSSC,
        _ => 0,
    }
}

#[inline]
fn feature_bit(feature: &str) -> u32 {
    match feature {
        "FEAT_LRCPC2" => FEAT_LRCPC2,
        "FEAT_JSCVT" => FEAT_JSCVT,
        "FEAT_FRINTTS" => FEAT_FRINTTS,
        "FEAT_FCMA" => FEAT_FCMA,
        "FEAT_FlagM" => FEAT_FLAGM,
        "FEAT_FlagM2" => FEAT_FLAGM2,
        "FEAT_SHA3" => FEAT_SHA3,
        "FEAT_SB" => FEAT_SB,
        "FEAT_ECV" => FEAT_ECV,
        "FEAT_CSSC" => FEAT_CSSC,
        _ => 0,
    }
}

const PATCH_KIND_INLINE: u8 = 1;
const PATCH_KIND_ISLAND: u8 = 2;
const PATCH_KIND_SHARED: u8 = 3;

#[derive(Clone, Copy)]
struct StagedSite {
    va: u64,
    word: u32,
    kind: u8,
}

enum StageOutcome {
    Staged(StagedSite),
    PoolFull,
    OutOfRange,
    None,
}

#[inline]
fn stage_cached_helper(p: &mut SosettaJitPool, site_va: u64, helper_va: u64) -> StageOutcome {
    let need_tramp = 16usize;
    if p.used.checked_add(need_tramp).is_none_or(|end| end > p.capacity) {
        return StageOutcome::PoolFull;
    }
    let tramp_va = unsafe { p.base.add(p.used) } as usize as u64;
    if let (Ok(site_b), Ok(bl_h), Ok(back_b), Ok(pro), Ok(epi)) = (
        e::branch(site_va, tramp_va),
        e::branch_link(tramp_va + 4, helper_va),
        e::branch(tramp_va + 12, site_va + 4),
        e::str_sp_pre(30, -(FRAME as i32)),
        e::ldr_sp_post(30, FRAME as i32),
    ) {
        unsafe {
            let tp = tramp_va as usize as *mut u32;
            core::ptr::write_volatile(tp.add(0), pro);
            core::ptr::write_volatile(tp.add(1), bl_h);
            core::ptr::write_volatile(tp.add(2), epi);
            core::ptr::write_volatile(tp.add(3), back_b);
        }
        p.used += need_tramp;
        StageOutcome::Staged(StagedSite {
            va: site_va,
            word: site_b,
            kind: PATCH_KIND_SHARED,
        })
    } else {
        StageOutcome::OutOfRange
    }
}

// Validate lowering metadata and emit any required helper/trampoline/island
// bytes into `p.base` WITHOUT flushing caches or mutating `site_va` yet.
fn stage_lowering(
    p: &mut SosettaJitPool,
    site_va: u64,
    word: u32,
    lowering: &rules::Lowering,
    helpers_emitted_out: &mut u32,
) -> Result<StageOutcome, rules::RejectReason> {
    let body = lowering.words()?;
    let helper = if p.share_helpers != 0 {
        rules::shared_helper_slice(word, lowering)?
            .and_then(|slice| p.helper_slot(word).map(|idx| (slice, idx)))
    } else {
        None
    };
    match lowering.kind {
        LoweringKind::Inline => {
            if let Some(&insn0) = body.first() {
                return Ok(StageOutcome::Staged(StagedSite {
                    va: site_va,
                    word: insn0,
                    kind: PATCH_KIND_INLINE,
                }));
            }
            Ok(StageOutcome::None)
        }
        LoweringKind::Island => {
            if p.share_helpers != 0 {
                if let Some((slice, slot)) = helper {
                    let existing = p.helpers[slot].helper_va;
                    let need_helper = if existing != 0 { 0 } else { (slice.len() + 1) * 4 };
                    let need_tramp = 16usize;
                    if p.used
                        .checked_add(need_helper)
                        .and_then(|used| used.checked_add(need_tramp))
                        .is_some_and(|end| end <= p.capacity)
                    {
                        let cursor_va = unsafe { p.base.add(p.used) } as usize as u64;
                        let helper_va = if existing != 0 { existing } else { cursor_va };
                        let tramp_va = if existing != 0 {
                            cursor_va
                        } else {
                            cursor_va + need_helper as u64
                        };
                        if let (Ok(site_b), Ok(bl_h), Ok(back_b), Ok(pro), Ok(epi)) = (
                            e::branch(site_va, tramp_va),
                            e::branch_link(tramp_va + 4, helper_va),
                            e::branch(tramp_va + 12, site_va + 4),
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
                                    p.helpers[slot] = HelperEntry { word, pad: 0, helper_va };
                                    p.stats.helpers_emitted += 1;
                                    *helpers_emitted_out += 1;
                                }
                                let tp = tramp_va as usize as *mut u32;
                                core::ptr::write_volatile(tp.add(0), pro);
                                core::ptr::write_volatile(tp.add(1), bl_h);
                                core::ptr::write_volatile(tp.add(2), epi);
                                core::ptr::write_volatile(tp.add(3), back_b);
                            }
                            p.used += need_helper + need_tramp;
                            return Ok(StageOutcome::Staged(StagedSite {
                                va: site_va,
                                word: site_b,
                                kind: PATCH_KIND_SHARED,
                            }));
                        } else {
                            return Ok(StageOutcome::OutOfRange);
                        }
                    } else {
                        return Ok(StageOutcome::PoolFull);
                    }
                }
            }
            let need = (body.len() + 1) * 4;
            if p.used.checked_add(need).is_some_and(|end| end <= p.capacity) {
                let isl_va = unsafe { p.base.add(p.used) } as usize as u64;
                if let (Ok(site_b), Ok(back_b)) = (
                    e::branch(site_va, isl_va),
                    e::branch(isl_va + (body.len() as u64) * 4, site_va + 4),
                ) {
                    unsafe {
                        let ip = isl_va as usize as *mut u32;
                        for (i, &insn) in body.iter().enumerate() {
                            core::ptr::write_volatile(ip.add(i), insn);
                        }
                        core::ptr::write_volatile(ip.add(body.len()), back_b);
                    }
                    p.used += need;
                    return Ok(StageOutcome::Staged(StagedSite {
                        va: site_va,
                        word: site_b,
                        kind: PATCH_KIND_ISLAND,
                    }));
                } else {
                    return Ok(StageOutcome::OutOfRange);
                }
            } else {
                return Ok(StageOutcome::PoolFull);
            }
        }
    }
}

// Validate all lowering metadata before the first pool or code mutation.
// Failure leaves Tier 1 as the existing fallback; no partial body is published.
fn try_patch_lowering(
    p: &mut SosettaJitPool,
    st: &SosettaRtState,
    word: u32,
    ops: Option<&SosettaRtOps>,
    lowering: &rules::Lowering,
) -> Result<Option<i32>, rules::RejectReason> {
    let start_used = p.used;
    let mut ignored_helpers = 0u32;
    match stage_lowering(p, st.pc, word, lowering, &mut ignored_helpers)? {
        StageOutcome::Staged(site) => {
            if p.used > start_used {
                let start_va = unsafe { p.base.add(start_used) } as usize as u64;
                flush_icache_with_ops(ops, start_va, p.used - start_used);
            }
            if write_code_word(ops, site.va, site.word) != 0 {
                return Ok(Some(JIT_MEM_FAULT));
            }
            flush_icache_with_ops(ops, site.va, 4);
            match site.kind {
                PATCH_KIND_INLINE => p.stats.patched_inline += 1,
                PATCH_KIND_SHARED => p.stats.patched_shared += 1,
                _ => p.stats.patched_island += 1,
            }
            Ok(Some(JIT_PATCHED))
        }
        StageOutcome::PoolFull => {
            p.stats.rejected_pool_full += 1;
            Ok(None)
        }
        StageOutcome::OutOfRange => {
            p.stats.rejected_range += 1;
            Ok(None)
        }
        StageOutcome::None => Ok(None),
    }
}

/// Pre-emit the hottest shared-helper stubs (`FlagM`, `FlagM2`, `JSCVT`, `CSSC`
/// `MIN`/`MAX`) up front into `pool` with deterministic layout and a single
/// batched cache flush so first-trap/page-warmup patching incurs zero helper
/// allocation latency.
///
/// Idempotent: already-present helpers are skipped. Stops gracefully if the
/// pool fills up. Returns the number of newly emitted helpers.
pub fn prewarm_helpers(pool: &mut SosettaJitPool, ops: Option<&SosettaRtOps>) -> usize {
    if pool.base.is_null() || pool.share_helpers == 0 || pool.capacity < 4 {
        return 0;
    }
    let start_used = pool.used;
    let mut emitted = 0usize;
    for &word in PREWARM_HELPER_WORDS {
        let Some(slot) = pool.helper_slot(word) else { break };
        if pool.helpers[slot].helper_va != 0 {
            continue;
        }
        let Ok(Some(lowering)) = rules::lower_sm8250(word) else {
            continue;
        };
        let Ok(Some(slice)) = rules::shared_helper_slice(word, &lowering) else {
            continue;
        };
        let need = (slice.len() + 1) * 4;
        if pool.used.checked_add(need).is_none_or(|end| end > pool.capacity) {
            break;
        }
        let helper_va = unsafe { pool.base.add(pool.used) } as usize as u64;
        unsafe {
            let hp = helper_va as usize as *mut u32;
            for (i, &insn) in slice.iter().enumerate() {
                core::ptr::write_volatile(hp.add(i), insn);
            }
            core::ptr::write_volatile(hp.add(slice.len()), e::RET);
        }
        pool.helpers[slot] = HelperEntry { word, pad: 0, helper_va };
        pool.used += need;
        pool.stats.helpers_emitted += 1;
        emitted += 1;
    }
    if pool.used > start_used {
        let start_va = unsafe { pool.base.add(start_used) } as usize as u64;
        flush_icache_with_ops(ops, start_va, pool.used - start_used);
    }
    emitted
}

const WARMUP_CHUNK_WORDS: usize = 64;
const WARMUP_EXCL_HALO: usize = 16; // 64 bytes
const WARMUP_BATCH_CAP: usize = 128;
const WARMUP_BITSET_U64S: usize = 64; // 4096 bits = max words in a 16 KiB page

#[inline(always)]
fn bit_set(bits: &mut [u64; WARMUP_BITSET_U64S], idx: usize) {
    if let Some(slot) = bits.get_mut(idx >> 6) {
        *slot |= 1u64 << (idx & 63);
    }
}

/// Ordered worklist for a 16 KiB page. One summary bit per group keeps
/// extraction independent of the fault's position in the page.
struct Frontier {
    words: [u64; WARMUP_BITSET_U64S],
    groups: u64,
}

impl Frontier {
    fn insert(&mut self, idx: usize) {
        let group = idx >> 6;
        if let Some(slot) = self.words.get_mut(group) {
            *slot |= 1 << (idx & 63);
            self.groups |= 1 << group;
        }
    }

    fn pop(&mut self) -> Option<usize> {
        let group = self.groups.trailing_zeros() as usize;
        let slot = self.words.get_mut(group)?;
        let bit = slot.trailing_zeros() as usize;
        *slot &= *slot - 1;
        if *slot == 0 {
            self.groups &= self.groups - 1;
        }
        Some((group << 6) | bit)
    }
}

#[inline(always)]
fn bit_get(bits: &[u64; WARMUP_BITSET_U64S], idx: usize) -> bool {
    bits.get(idx >> 6)
        .is_some_and(|&w| ((w >> (idx & 63)) & 1) != 0)
}

/// Self-proving intra-page forward CFG reachability + literal-pool exclusion
/// starting strictly from `fault_va` (used when `ops.is_code_site` is `None`).
///
/// Guarantees embedded literals (`LDR (literal)` / `PRFM (literal)`), jump
/// tables after `BR`/`RET`/`B`, and data after `BL`/`BLR`/`SVC`/`BRK`/`HLT`/`UDF`
/// are never treated as instructions and never overwritten.
fn compute_reachable_code_bits(
    scan_lo: u64,
    scan_hi: u64,
    fault_va: u64,
    ops: Option<&SosettaRtOps>,
    visited: &mut [u64; WARMUP_BITSET_U64S],
    literal_data: &mut [u64; WARMUP_BITSET_U64S],
) -> Result<(), i32> {
    let total_words = ((scan_hi - scan_lo) / 4) as usize;
    if total_words == 0 || fault_va < scan_lo || fault_va + 4 > scan_hi {
        return Ok(());
    }
    let mut frontier = Frontier { words: [0; WARMUP_BITSET_U64S], groups: 0 };
    let fault_idx = ((fault_va - scan_lo) / 4) as usize;
    frontier.insert(fault_idx);

    let mut cache_chunk: usize = usize::MAX;
    let mut cache_bytes = [0u8; WARMUP_CHUNK_WORDS * 4];

    let enqueue_va = |va: u64,
                      visited: &[u64; WARMUP_BITSET_U64S],
                      literal_data: &[u64; WARMUP_BITSET_U64S],
                      frontier: &mut Frontier| {
        if (va & 3) == 0 && va >= scan_lo && va < scan_hi {
            let tidx = ((va - scan_lo) / 4) as usize;
            if tidx < total_words && !bit_get(visited, tidx) && !bit_get(literal_data, tidx) {
                frontier.insert(tidx);
            }
        }
    };

    // A literal can become known after enqueueing. Discard it here,
    // before marking it visited, reading its chunk or following any edges.
    let mut linear = None;
    while let Some(idx) = linear.take().or_else(|| frontier.pop()) {
        if idx >= total_words || bit_get(visited, idx) || bit_get(literal_data, idx) {
            continue;
        }
        bit_set(visited, idx);

        let chunk_id = idx / WARMUP_CHUNK_WORDS;
        if chunk_id != cache_chunk {
            let chunk_start_word = chunk_id * WARMUP_CHUNK_WORDS;
            let count = (total_words - chunk_start_word).min(WARMUP_CHUNK_WORDS);
            let byte_len = count * 4;
            let Some(dst) = cache_bytes.get_mut(..byte_len) else {
                return Err(JIT_MEM_FAULT);
            };
            let chunk_va = scan_lo + (chunk_start_word as u64) * 4;
            if emulate::read_mem(ops, chunk_va, dst, false) != 0 {
                return Err(JIT_MEM_FAULT);
            }
            cache_chunk = chunk_id;
        }
        let in_chunk_off = (idx % WARMUP_CHUNK_WORDS) * 4;
        let Some(wb) = cache_bytes.get(in_chunk_off..in_chunk_off + 4) else {
            return Err(JIT_MEM_FAULT);
        };
        let word = u32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
        let va = scan_lo + (idx as u64) * 4;

        // Mark any intra-page PC-relative literal load target as DATA so it can
        // never be patched (LDR Wt/Xt/LDRSW/PRFM/St/Dt/Qt literal).
        if (word & 0x3B00_0000) == 0x1800_0000 {
            let opc = (word >> 30) & 3;
            let v_bit = (word >> 26) & 1;
            if !(v_bit == 1 && opc == 3) {
                let mut imm19 = ((word >> 5) & 0x7FFFF) as i64;
                if (imm19 & 0x40000) != 0 {
                    imm19 -= 0x80000;
                }
                let lit_va = va.wrapping_add((imm19.wrapping_mul(4)) as u64);
                let lit_words: u64 = match (v_bit, opc) {
                    (0, 1) | (1, 1) => 2, // 64-bit Xt / Dt
                    (1, 2) => 4,          // 128-bit Qt
                    _ => 1,               // 32-bit Wt / LDRSW / St / PRFM
                };
                for k in 0..lit_words {
                    let target = lit_va.wrapping_add(k * 4);
                    if target >= scan_lo && target < scan_hi {
                        let lit_idx = ((target - scan_lo) / 4) as usize;
                        bit_set(literal_data, lit_idx);
                    }
                }
            }
        }

        // Conservative: SVC could terminate the thread/process; do not fall through.
        if (word & 0xFFE0_001F) == 0xD400_0001 {
            continue;
        }

        match decode::decode_flow(word, va) {
            Flow::DirectBranch(target) => {
                enqueue_va(target, visited, literal_data, &mut frontier);
            }
            Flow::CondBranch(target) => {
                enqueue_va(target, visited, literal_data, &mut frontier);
                enqueue_va(va.wrapping_add(4), visited, literal_data, &mut frontier);
            }
            Flow::DirectCall(target) => {
                // Direct call target is code, but do NOT fall through `va + 4`
                // because noreturn calls (e.g. `_abort`, `__stack_chk_fail`)
                // may be followed immediately by inline literals or jump tables.
                enqueue_va(target, visited, literal_data, &mut frontier);
            }
            Flow::ReturnOrStop | Flow::IndirectBranch | Flow::IndirectCall => {}
            Flow::Fallthrough => {
                // The successor of the lowest pending address is still
                // first in address order. No queue round trip is needed.
                // A previously queued duplicate is filtered by visited.
                linear = Some(idx + 1);
            }
        }
    }

    // Subtract any literal-pool words discovered after they were visited.
    for (v, &d) in visited.iter_mut().zip(literal_data.iter()) {
        *v &= !d;
    }
    Ok(())
}

fn record_flush_span(start: &mut u64, len: &mut usize, seg_start: u64, seg_len: usize) {
    if seg_len == 0 {
        return;
    }
    let seg_end = seg_start.wrapping_add(seg_len as u64);
    if *len == 0 {
        *start = seg_start;
        *len = seg_len;
    } else {
        let cur_end = (*start).wrapping_add(*len as u64);
        let new_start = if seg_start < *start { seg_start } else { *start };
        let new_end = if seg_end > cur_end { seg_end } else { cur_end };
        *start = new_start;
        *len = (new_end - new_start) as usize;
    }
}

fn commit_warmup_batch(
    pool: &mut SosettaJitPool,
    ops: Option<&SosettaRtOps>,
    batch_island_start_used: &mut usize,
    pending: &[StagedSite],
    fault_site: Option<StagedSite>,
    stats: &mut SosettaJitWarmupStats,
) -> Result<(), i32> {
    if pool.used > *batch_island_start_used {
        let isl_va = unsafe { pool.base.add(*batch_island_start_used) } as usize as u64;
        let isl_len = pool.used - *batch_island_start_used;
        flush_icache_with_ops(ops, isl_va, isl_len);
        record_flush_span(
            &mut stats.island_flush_start,
            &mut stats.island_flush_len,
            isl_va,
            isl_len,
        );
        *batch_island_start_used = pool.used;
    }

    let mut code_min = u64::MAX;
    let mut code_max = 0u64;

    for site in pending {
        if write_code_word(ops, site.va, site.word) != 0 {
            if code_max > code_min {
                let len = (code_max - code_min) as usize;
                flush_icache_with_ops(ops, code_min, len);
                record_flush_span(&mut stats.code_flush_start, &mut stats.code_flush_len, code_min, len);
            }
            return Err(JIT_MEM_FAULT);
        }
        if site.va < code_min { code_min = site.va; }
        if site.va + 4 > code_max { code_max = site.va + 4; }
        stats.sites_patched += 1;
        match site.kind {
            PATCH_KIND_INLINE => pool.stats.patched_inline += 1,
            PATCH_KIND_SHARED => pool.stats.patched_shared += 1,
            _ => pool.stats.patched_island += 1,
        }
    }

    if let Some(fs) = fault_site {
        if write_code_word(ops, fs.va, fs.word) != 0 {
            if code_max > code_min {
                let len = (code_max - code_min) as usize;
                flush_icache_with_ops(ops, code_min, len);
                record_flush_span(&mut stats.code_flush_start, &mut stats.code_flush_len, code_min, len);
            }
            return Err(JIT_MEM_FAULT);
        }
        if fs.va < code_min { code_min = fs.va; }
        if fs.va + 4 > code_max { code_max = fs.va + 4; }
        stats.sites_patched += 1;
        stats.fault_site_patched = 1;
        match fs.kind {
            PATCH_KIND_INLINE => pool.stats.patched_inline += 1,
            PATCH_KIND_SHARED => pool.stats.patched_shared += 1,
            _ => pool.stats.patched_island += 1,
        }
    }

    if code_max > code_min {
        let len = (code_max - code_min) as usize;
        flush_icache_with_ops(ops, code_min, len);
        record_flush_span(&mut stats.code_flush_start, &mut stats.code_flush_len, code_min, len);
    }

    Ok(())
}

/// Batch-warm proven instruction sites on a 4 KiB or 16 KiB code page on the
/// first `SIGILL` trap (or proactively when `ops.is_code_site` is supplied).
///
/// Embedded literals and jump tables are never overwritten:
/// - If `ops.is_code_site` is provided, only addresses where
///   `is_code_site(ctx, va) != 0` are eligible.
/// - Otherwise, requires a valid `fault_va` inside the code window and runs
///   bounded intra-page forward CFG reachability + `LDR (literal)` exclusion
///   from `fault_va` before patching any neighboring word.
pub fn warmup_page_with_policy(
    pool: &mut SosettaJitPool,
    page_base_va: u64,
    page_size: usize,
    fault_va: u64,
    ops: Option<&SosettaRtOps>,
    policy: u32,
    mut out_stats: Option<&mut SosettaJitWarmupStats>,
) -> i32 {
    let mut stats = SosettaJitWarmupStats::default();

    let valid_size = page_size == 4096 || page_size == 16384;
    let aligned_base = valid_size && (page_base_va & ((page_size as u64) - 1)) == 0;
    let page_end = match page_base_va.checked_add(page_size as u64) {
        Some(end) if valid_size && aligned_base && !pool.base.is_null() => end,
        _ => {
            if let Some(out) = out_stats { *out = stats; }
            return JIT_MEM_FAULT;
        }
    };
    if fault_va != 0 && ((fault_va & 3) != 0 || fault_va < page_base_va || fault_va >= page_end) {
        if let Some(out) = out_stats { *out = stats; }
        return JIT_MEM_FAULT;
    }
    if pool.code_hi <= pool.code_lo {
        if let Some(out) = out_stats { *out = stats; }
        return JIT_UNHANDLED;
    }

    let raw_lo = if page_base_va > pool.code_lo { page_base_va } else { pool.code_lo };
    let scan_lo = (raw_lo.saturating_add(3)) & !3u64;
    let scan_hi = (if page_end < pool.code_hi { page_end } else { pool.code_hi }) & !3u64;
    if scan_lo >= scan_hi {
        if let Some(out) = out_stats { *out = stats; }
        return JIT_UNHANDLED;
    }

    let has_fault_in_window = fault_va != 0 && fault_va >= scan_lo && fault_va + 4 <= scan_hi;
    let site_checker = ops.and_then(|o| o.is_code_site.map(|f| (o.ctx, f)));

    // Without a caller-supplied code-site predicate, refuse blind linear sweeps
    // when no trapping `fault_va` roots the intra-page CFG proof.
    let mut proven_bits = [0u64; WARMUP_BITSET_U64S];
    let mut literal_bits = [0u64; WARMUP_BITSET_U64S];
    if site_checker.is_none() {
        if !has_fault_in_window {
            if let Some(out) = out_stats { *out = stats; }
            return JIT_UNHANDLED;
        }
        if let Err(rc) = compute_reachable_code_bits(
            scan_lo,
            scan_hi,
            fault_va,
            ops,
            &mut proven_bits,
            &mut literal_bits,
        ) {
            if let Some(out) = out_stats { *out = stats; }
            return rc;
        }
        for &w in &literal_bits {
            stats.sites_skipped_unproven = stats.sites_skipped_unproven.wrapping_add(w.count_ones());
        }
    }

    let mut batch_island_start_used = pool.used;
    let mut pending = [StagedSite { va: 0, word: 0, kind: 0 }; WARMUP_BATCH_CAP];
    let mut pending_len = 0usize;
    let mut fault_staged: Option<StagedSite> = None;
    let mut pool_full = false;

    if has_fault_in_window {
        let fault_idx = ((fault_va - scan_lo) / 4) as usize;
        let fault_allowed = match site_checker {
            Some((ctx, f)) => unsafe { f(ctx, fault_va) != 0 },
            None => bit_get(&proven_bits, fault_idx),
        };
        if !fault_allowed {
            stats.sites_skipped_unproven += 1;
        } else {
            let mut wbuf = [0u8; 4];
            if emulate::read_mem(ops, fault_va, &mut wbuf, false) != 0 {
                if let Some(out) = out_stats { *out = stats; }
                return JIT_MEM_FAULT;
            }
            stats.words_scanned += 1;
            let word = u32::from_le_bytes(wbuf);
            if (policy & word_feature_bit(word)) != 0 {
                let cached_helper = if pool.share_helpers != 0 { pool.find_helper(word) } else { 0 };
                if cached_helper != 0 {
                    if near_exclusive(pool, fault_va, ops) {
                        stats.sites_skipped_exclusive += 1;
                        pool.stats.rejected_exclusive += 1;
                    } else {
                        match stage_cached_helper(pool, fault_va, cached_helper) {
                            StageOutcome::Staged(s) => fault_staged = Some(s),
                            StageOutcome::PoolFull => {
                                stats.sites_skipped_pool_full += 1;
                                pool.stats.rejected_pool_full += 1;
                                pool_full = true;
                            }
                            StageOutcome::OutOfRange => {
                                stats.sites_skipped_range += 1;
                                pool.stats.rejected_range += 1;
                            }
                            StageOutcome::None => {}
                        }
                    }
                } else if let Ok(Some(lowering)) = rules::lower_sm8250(word) {
                    if (policy & feature_bit(lowering.feature)) != 0 {
                        if near_exclusive(pool, fault_va, ops) {
                            stats.sites_skipped_exclusive += 1;
                            pool.stats.rejected_exclusive += 1;
                        } else if let Ok(outcome) = stage_lowering(
                            pool,
                            fault_va,
                            word,
                            &lowering,
                            &mut stats.helpers_emitted,
                        ) {
                            match outcome {
                                StageOutcome::Staged(s) => fault_staged = Some(s),
                                StageOutcome::PoolFull => {
                                    stats.sites_skipped_pool_full += 1;
                                    pool.stats.rejected_pool_full += 1;
                                    pool_full = true;
                                }
                                StageOutcome::OutOfRange => {
                                    stats.sites_skipped_range += 1;
                                    pool.stats.rejected_range += 1;
                                }
                                StageOutcome::None => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let mut chunk_bytes = [0u8; WARMUP_CHUNK_WORDS * 4];
    let mut excl_flags = [false; WARMUP_CHUNK_WORDS + 2 * WARMUP_EXCL_HALO];
    let mut chunk_lo = scan_lo;
    let mut chunk_idx = 0usize;

    while !pool_full && chunk_lo < scan_hi {
        let rem_words = ((scan_hi - chunk_lo) / 4) as usize;
        let chunk_words = rem_words.min(WARMUP_CHUNK_WORDS);
        let chunk_len = chunk_words * 4;

        // In self-proving CFG mode, skip reading any 64-word chunk containing
        // zero proven-reachable words!
        let chunk_proven_mask = if site_checker.is_none() {
            let m = proven_bits.get(chunk_idx).copied().unwrap_or(0);
            if m == 0 {
                chunk_lo += chunk_len as u64;
                chunk_idx += 1;
                continue;
            }
            m
        } else {
            u64::MAX
        };

        let Some(chunk_slice) = chunk_bytes.get_mut(..chunk_len) else {
            break;
        };
        if emulate::read_mem(ops, chunk_lo, chunk_slice, false) != 0 {
            if pool.used > batch_island_start_used {
                let isl_va = unsafe { pool.base.add(batch_island_start_used) } as usize as u64;
                flush_icache_with_ops(ops, isl_va, pool.used - batch_island_start_used);
            }
            if let Some(out) = out_stats { *out = stats; }
            return JIT_MEM_FAULT;
        }

        let mut excl_ready = false;
        let mut prefix_words = 0usize;
        let mut suffix_words = 0usize;

        for idx in 0..chunk_words {
            if site_checker.is_none() && ((chunk_proven_mask >> idx) & 1) == 0 {
                continue;
            }
            let site_va = chunk_lo + (idx as u64) * 4;
            if has_fault_in_window && site_va == fault_va {
                continue;
            }
            stats.words_scanned += 1;
            let off = idx * 4;
            let Some(wb) = chunk_bytes.get(off..off + 4) else {
                continue;
            };
            let word = u32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
            let feat = word_feature_bit(word);
            if (policy & feat) == 0 {
                continue;
            }
            if let Some((ctx, f)) = site_checker {
                if unsafe { f(ctx, site_va) == 0 } {
                    stats.sites_skipped_unproven += 1;
                    continue;
                }
            }
            let cached_helper = if pool.share_helpers != 0 { pool.find_helper(word) } else { 0 };
            let mut lowering_opt = None;
            if cached_helper == 0 {
                let Ok(Some(lowering)) = rules::lower_sm8250(word) else {
                    continue;
                };
                if (policy & feature_bit(lowering.feature)) == 0 {
                    continue;
                }
                lowering_opt = Some(lowering);
            }

            if !excl_ready {
                let ext_lo = if chunk_lo >= pool.code_lo + 64 { chunk_lo - 64 } else { pool.code_lo };
                let chunk_hi = chunk_lo + chunk_len as u64;
                let ext_hi = if chunk_hi + 64 <= pool.code_hi { chunk_hi + 64 } else { pool.code_hi };
                prefix_words = (((chunk_lo - ext_lo) / 4) as usize).min(WARMUP_EXCL_HALO);
                suffix_words = (((ext_hi - chunk_hi) / 4) as usize).min(WARMUP_EXCL_HALO);

                let mut halo_bytes = [0u8; WARMUP_EXCL_HALO * 4];
                if prefix_words > 0 {
                    let plen = prefix_words * 4;
                    let batched_ok = ext_lo >= page_base_va
                        && halo_bytes
                            .get_mut(..plen)
                            .is_some_and(|dst| emulate::read_mem(ops, ext_lo, dst, false) == 0);
                    if batched_ok {
                        for p in 0..prefix_words {
                            if let (Some(slot), Some(b)) =
                                (excl_flags.get_mut(p), halo_bytes.get(p * 4..p * 4 + 4))
                            {
                                *slot = decode::is_exclusive_access_word(
                                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                                );
                            }
                        }
                    } else {
                        let mut wbuf = [0u8; 4];
                        for p in 0..prefix_words {
                            if let Some(slot) = excl_flags.get_mut(p) {
                                let a = ext_lo + (p as u64) * 4;
                                *slot = emulate::read_mem(ops, a, &mut wbuf, false) == 0
                                    && decode::is_exclusive_access_word(u32::from_le_bytes(wbuf));
                            }
                        }
                    }
                }
                for c in 0..chunk_words {
                    if let (Some(slot), Some(b)) = (
                        excl_flags.get_mut(prefix_words + c),
                        chunk_bytes.get(c * 4..c * 4 + 4),
                    ) {
                        *slot = decode::is_exclusive_access_word(
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        );
                    }
                }
                if suffix_words > 0 {
                    let slen = suffix_words * 4;
                    let batched_ok = ext_hi <= page_end
                        && halo_bytes
                            .get_mut(..slen)
                            .is_some_and(|dst| emulate::read_mem(ops, chunk_hi, dst, false) == 0);
                    if batched_ok {
                        for s in 0..suffix_words {
                            if let (Some(slot), Some(b)) = (
                                excl_flags.get_mut(prefix_words + chunk_words + s),
                                halo_bytes.get(s * 4..s * 4 + 4),
                            ) {
                                *slot = decode::is_exclusive_access_word(
                                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                                );
                            }
                        }
                    } else {
                        let mut wbuf = [0u8; 4];
                        for s in 0..suffix_words {
                            if let Some(slot) = excl_flags.get_mut(prefix_words + chunk_words + s) {
                                let a = chunk_hi + (s as u64) * 4;
                                *slot = emulate::read_mem(ops, a, &mut wbuf, false) == 0
                                    && decode::is_exclusive_access_word(u32::from_le_bytes(wbuf));
                            }
                        }
                    }
                }
                excl_ready = true;
            }

            let center = prefix_words + idx;
            let lo_idx = center.saturating_sub(WARMUP_EXCL_HALO);
            let total = (prefix_words + chunk_words + suffix_words).min(excl_flags.len());
            let hi_idx = (center + 1 + WARMUP_EXCL_HALO).min(total);
            let mut saw_before = false;
            if let Some(before_slice) = excl_flags.get(lo_idx..center) {
                for &flag in before_slice {
                    if flag { saw_before = true; break; }
                }
            }
            let mut saw_after = false;
            if saw_before {
                if let Some(after_slice) = excl_flags.get(center + 1..hi_idx) {
                    for &flag in after_slice {
                        if flag { saw_after = true; break; }
                    }
                }
            }
            if saw_before && saw_after {
                stats.sites_skipped_exclusive += 1;
                pool.stats.rejected_exclusive += 1;
                continue;
            }

            let outcome_res = if cached_helper != 0 {
                Ok(stage_cached_helper(pool, site_va, cached_helper))
            } else if let Some(ref lowering) = lowering_opt {
                stage_lowering(pool, site_va, word, lowering, &mut stats.helpers_emitted)
            } else {
                Ok(StageOutcome::None)
            };
            if let Ok(outcome) = outcome_res {
                match outcome {
                    StageOutcome::Staged(s) => {
                        if let Some(slot) = pending.get_mut(pending_len) {
                            *slot = s;
                            pending_len += 1;
                        }
                        if pending_len == WARMUP_BATCH_CAP {
                            if let Err(rc) = commit_warmup_batch(
                                pool,
                                ops,
                                &mut batch_island_start_used,
                                &pending,
                                None,
                                &mut stats,
                            ) {
                                if let Some(out) = out_stats { *out = stats; }
                                return rc;
                            }
                            pending_len = 0;
                        }
                    }
                    StageOutcome::PoolFull => {
                        stats.sites_skipped_pool_full += 1;
                        pool.stats.rejected_pool_full += 1;
                        pool_full = true;
                        break;
                    }
                    StageOutcome::OutOfRange => {
                        stats.sites_skipped_range += 1;
                        pool.stats.rejected_range += 1;
                    }
                    StageOutcome::None => {}
                }
            }
        }

        chunk_lo += chunk_len as u64;
        chunk_idx += 1;
    }

    if pending_len > 0 || fault_staged.is_some() {
        let slice = pending.get(..pending_len).unwrap_or(&[]);
        if let Err(rc) = commit_warmup_batch(
            pool,
            ops,
            &mut batch_island_start_used,
            slice,
            fault_staged.take(),
            &mut stats,
        ) {
            if let Some(out) = out_stats { *out = stats; }
            return rc;
        }
    }

    if stats.sites_patched > 0 {
        pool.stats.pages_warmed += 1;
        pool.stats.sites_batch_patched += stats.sites_patched as u64;
        let avoided = stats.sites_patched.saturating_sub(stats.fault_site_patched) as u64;
        pool.stats.traps_avoided += avoided;
    }

    let rc = if stats.sites_patched > 0 { JIT_PATCHED } else { JIT_UNHANDLED };
    if let Some(out) = out_stats.as_deref_mut() {
        *out = stats;
    }
    rc
}

/// Batch-warm proven instruction sites on a 4 KiB or 16 KiB code page using the
/// default `FEAT_ALL` policy.
pub fn warmup_page(
    pool: &mut SosettaJitPool,
    page_base_va: u64,
    page_size: usize,
    fault_va: u64,
    ops: Option<&SosettaRtOps>,
    out_stats: Option<&mut SosettaJitWarmupStats>,
) -> i32 {
    warmup_page_with_policy(pool, page_base_va, page_size, fault_va, ops, FEAT_ALL, out_stats)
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
            && p.code_hi.saturating_sub(st.pc) >= 4;
        if in_window {
            if near_exclusive(p, st.pc, ops) {
                p.stats.rejected_exclusive += 1;
            } else if let Ok(Some(lowering)) = rules::lower_sm8250(word) {
                if (policy & feature_bit(lowering.feature)) != 0 {
                    if let Ok(Some(result)) = try_patch_lowering(p, st, word, ops, &lowering) {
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
    fn fault_guard_batches_each_side_and_respects_page_and_window_bounds() {
        struct Window {
            base: u64,
            words: [u32; 35],
            scalar_only: bool,
            calls: usize,
        }
        unsafe extern "C" fn read(
            ctx: *mut core::ffi::c_void, addr: u64, dst: *mut u8, len: usize, _: i32,
        ) -> i32 {
            let w = &mut *ctx.cast::<Window>();
            w.calls += 1;
            assert!((addr & 4095) + len as u64 <= 4096);
            assert!(addr >= w.base + 4 && addr + len as u64 <= w.base + 136);
            if w.scalar_only && len != 4 {
                return -1;
            }
            let offset = (addr - w.base) as usize;
            core::ptr::copy_nonoverlapping(w.words.as_ptr().cast::<u8>().add(offset), dst, len);
            0
        }
        for base in [0x1000, 0x1fe0, 0x1fa0, u64::MAX - 143] {
            let mut w = Window { base, words: [e::NOP; 35], scalar_only: false, calls: 0 };
            let ops = SosettaRtOps {
                ctx: (&mut w as *mut Window).cast(), read_mem: Some(read),
                ..SosettaRtOps::default()
            };
            let mut pool = SosettaJitPool {
                base: core::ptr::null_mut(), capacity: 0, used: 0,
                code_lo: base, code_hi: base + 140, share_helpers: 0,
                helpers: [HelperEntry::default(); HELPER_SLOTS], stats: SosettaJitStats::default(),
            };
            let pc = base + 68;
            for scalar_only in [false, true] {
                w.scalar_only = scalar_only;
                for left in 0..17 {
                    for right in 18..35 {
                        w.words[left] = 0xC87F_0820; // LDXP
                        w.words[right] = 0xC823_0820; // STXP
                        w.calls = 0;
                        assert_eq!(near_exclusive(&pool, pc, Some(&ops)), left >= 1 && right <= 33);
                        if base == 0x1000 && !scalar_only {
                            assert_eq!(w.calls, if left == 0 { 1 } else { 2 });
                        }
                        w.words[left] = e::NOP;
                        w.words[right] = e::NOP;
                    }
                }
            }
            pool.code_lo = pc;
            w.calls = 0;
            assert!(!near_exclusive(&pool, pc, Some(&ops)));
            assert_eq!(w.calls, 0);
        }
    }

    #[test]
    fn frontier_keeps_lowest_address_first_across_all_chunks() {
        let mut queue = Frontier { words: [0; WARMUP_BITSET_U64S], groups: 0 };
        for i in 0..4096 {
            queue.insert((i * 739) & 4095);
            queue.insert(i);
        }
        for i in 0..4096 {
            assert_eq!(queue.pop(), Some(i));
            if i == 4032 {
                queue.insert(0);
                assert_eq!(queue.pop(), Some(0));
            }
        }
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn saturated_helpers_keep_hits_and_emit_direct_islands_on_misses() {
        let mut storage = [0u32; 8192];
        let base = storage.as_mut_ptr().cast::<u8>();
        let pc = base as usize as u64 - 4;
        let mut pool = SosettaJitPool {
            base, capacity: storage.len() * 4, used: 0, code_lo: pc, code_hi: pc + 4,
            share_helpers: 1, helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        };
        let mut emitted = 0;
        // SMAX Xd, Xn, Xm. Keep Rn in x0..x7 and Rm in x14..x29.
        let key = |i: u32| 0x9ac0_6000 | (i % 16 + 14) << 16 | (i / 16 % 8) << 5 | (i / 128);
        for i in 0..HELPER_SLOTS as u32 {
            let word = key(i);
            let lowering = rules::lower_sm8250(word).unwrap().unwrap();
            let result = stage_lowering(&mut pool, pc, word, &lowering, &mut emitted).unwrap();
            assert!(matches!(result, StageOutcome::Staged(s) if s.kind == PATCH_KIND_SHARED));
        }
        assert_eq!(emitted as usize, HELPER_SLOTS);
        let entries = pool.helpers;
        for entry in &entries {
            assert_ne!(entry.helper_va, 0);
            assert_eq!(pool.find_helper(entry.word), entry.helper_va);
        }
        let used = pool.used;
        assert_eq!(prewarm_helpers(&mut pool, None), 0);
        assert_eq!(pool.used, used);
        let word = 0x1e7e_0000; // FJCVTZS w0, d0
        let lowering = rules::lower_sm8250(word).unwrap().unwrap();
        let result = stage_lowering(&mut pool, pc, word, &lowering, &mut emitted).unwrap();
        assert!(matches!(result, StageOutcome::Staged(s) if s.kind == PATCH_KIND_ISLAND));
        assert_eq!(pool.used - used, (lowering.words().unwrap().len() + 1) * 4);
        assert_eq!(emitted as usize, HELPER_SLOTS);
        assert_eq!(pool.helpers, entries);
        assert_eq!(pool.find_helper(word), 0);
        let hit = key(17);
        let lowering = rules::lower_sm8250(hit).unwrap().unwrap();
        let result = stage_lowering(&mut pool, pc, hit, &lowering, &mut emitted).unwrap();
        assert!(matches!(result, StageOutcome::Staged(s) if s.kind == PATCH_KIND_SHARED));
        assert_eq!(pool.helpers, entries);
    }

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
            assert_eq!(try_patch_lowering(&mut pool, &state, code[0], None, &lowering),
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
        assert_eq!(try_patch_lowering(&mut pool, &state, code[0], None, &lowering),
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
    // CSEL, MOVZ, MOVN, MRS/MSR NZCV, ADD/SUB SP, STR/LDR/STP/LDP SP, RBIT, CLZ, AND, ADD/SUB LSR).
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
            } else if (w & 0x7F80_0000) == 0x1200_0000 {
                // AND (logical immediate). Decode the repeated bit pattern
                // independently of the encoder, including the W-form width.
                let width = if w >> 31 != 0 { 64 } else { 32 };
                let imms = (w >> 10) & 63;
                let immr = (w >> 16) & 63;
                let n = (w >> 22) & 1;
                let size = 1 << (31 - ((n << 6) | (!imms & 63)).leading_zeros());
                assert!(size >= 2 && size <= width && (imms % size) != size - 1);
                let mut mask = 0u64;
                for bit in 0..width {
                    if (bit + immr) % size <= imms % size { mask |= 1u64 << bit; }
                }
                st.set_x_zr((w & 31) as usize, st.get_x_zr(((w >> 5) & 31) as usize) & mask);
                st.pc = next_pc;
            } else if (w & 0x3FE0_0000) == 0x0B40_0000 {
                let mask = if w >> 31 != 0 { u64::MAX } else { u32::MAX as u64 };
                let a = st.get_x_zr(((w >> 5) & 31) as usize);
                let b = (st.get_x_zr(((w >> 16) & 31) as usize) & mask) >> ((w >> 10) & 63);
                let r = if (w >> 30) & 1 == 1 { a.wrapping_sub(b) } else { a.wrapping_add(b) };
                st.set_x_zr((w & 31) as usize, r & mask);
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

        let mut test_words = [0u32; 48];
        let mut n_words = 0usize;
        let mut push_w = |w: u32| {
            test_words[n_words] = w;
            n_words += 1;
        };
        // CNT (W/X, alias, ZR, scratch and link registers)
        for sf in [0, 1u32 << 31] {
            for (rd, rn) in [(0, 1), (0, 0), (0, 31), (31, 1), (17, 16), (30, 0)] {
                push_w(sf | 0x5AC0_1C00 | (rn << 5) | rd);
            }
        }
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
