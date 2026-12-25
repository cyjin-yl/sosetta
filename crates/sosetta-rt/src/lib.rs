// SPDX-License-Identifier: BSD-2-Clause-Patent
//! `#![no_std]` Rust real-time Sosetta instruction emulator (Tier 1) and lazy
//! self-patching JIT translator (Tier 2).

#![cfg_attr(not(test), no_std)]

#[cfg(all(not(test), feature = "c-staticlib"))]
#[panic_handler]
fn sosetta_panic(_info: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

pub mod emulate;
pub mod ffi;
pub mod jit;

#[cfg(test)]
mod tests {
    use super::emulate::*;
    use super::jit::*;
    use core::ffi::c_void;

    struct MemCtx {
        buf: [u8; 256],
        base: u64,
    }

    unsafe extern "C" fn test_read(ctx: *mut c_void, addr: u64, dst: *mut u8, size: usize, _acq: i32) -> i32 {
        let m = &*(ctx as *const MemCtx);
        if addr < m.base || (addr - m.base) as usize + size > m.buf.len() {
            return -1;
        }
        let off = (addr - m.base) as usize;
        core::ptr::copy_nonoverlapping(m.buf.as_ptr().add(off), dst, size);
        0
    }

    unsafe extern "C" fn test_write(ctx: *mut c_void, addr: u64, src: *const u8, size: usize, _rel: i32) -> i32 {
        let m = &mut *(ctx as *mut MemCtx);
        if addr < m.base || (addr - m.base) as usize + size > m.buf.len() {
            return -1;
        }
        let off = (addr - m.base) as usize;
        core::ptr::copy_nonoverlapping(src, m.buf.as_mut_ptr().add(off), size);
        0
    }

    unsafe extern "C" fn test_cntvct(_ctx: *mut c_void) -> u64 {
        0x0123_4567_89AB_CDEF
    }

    #[test]
    fn abi_layout_matches_c_header() {
        assert_eq!(core::mem::size_of::<SosettaRtState>(), 800);
        assert_eq!(core::mem::align_of::<SosettaRtState>(), 16);
    }

    #[test]
    fn tier1_emulates_all_integer_and_fp_families() {
        let mut mem = MemCtx { buf: [0u8; 256], base: 0x1000 };
        let ops = SosettaRtOps {
            ctx: &mut mem as *mut MemCtx as *mut c_void,
            read_mem: Some(test_read),
            write_mem: Some(test_write),
            read_cntvct: Some(test_cntvct),
            read_cntpct: Some(test_cntvct),
            lock: None,
            unlock: None,
        };

        // 1. LRCPC2: STLUR X1, [X2, #-5] + LDAPUR X3, [X2, #-5] (unaligned!)
        let mut st = SosettaRtState::default();
        st.x[1] = 0x1122_3344_5566_7788;
        st.x[2] = 0x1020;
        let stlur = 0xD900_0000u32 | ((0x1FBu32) << 12) | (2 << 5) | 1;
        let ldapur = 0xD940_0000u32 | ((0x1FBu32) << 12) | (2 << 5) | 3;
        assert_eq!(emulate(&mut st, stlur, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(emulate(&mut st, ldapur, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[3], 0x1122_3344_5566_7788);

        // 2. JSCVT: FJCVTZS W0, D0 with exact 42.0, -0.0, 2^32 + 7, NaN
        st.vset64(0, 0, 42.0f64.to_bits());
        assert_eq!(emulate(&mut st, 0x1E7E_0000, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[0], 42);
        assert_eq!(st.nzcv, 1 << 30);

        st.fpsr = 0;
        st.vset64(0, 0, (-0.0f64).to_bits());
        assert_eq!(emulate(&mut st, 0x1E7E_0000, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[0], 0);
        assert_eq!(st.nzcv, 0);

        st.fpsr = 0;
        st.vset64(0, 0, ((1u64 << 32) as f64 + 7.0).to_bits());
        assert_eq!(emulate(&mut st, 0x1E7E_0000, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[0], 7);
        assert_eq!(st.nzcv, 0);
        assert_ne!(st.fpsr & FPSR_IOC, 0);

        // 3. FlagM + FlagM2
        st.nzcv = 0x4000_0000; // Z=1
        assert_eq!(emulate(&mut st, 0xD500_401F, None, FEAT_ALL), RT_HANDLED); // CFINV
        assert_eq!(st.nzcv, 0x6000_0000); // Z=1, C=1
        assert_eq!(emulate(&mut st, 0xD500_403F, None, FEAT_ALL), RT_HANDLED); // XAFLAG -> 0x6<<28
        assert_eq!(st.nzcv, 0x6000_0000);
        assert_eq!(emulate(&mut st, 0xD500_405F, None, FEAT_ALL), RT_HANDLED); // AXFLAG -> Z=1,C=1
        assert_eq!(st.nzcv, 0x6000_0000);

        // 4. SHA3: EOR3 / BCAX / RAX1 / XAR
        st.vset64(1, 0, 0xAAAA_BBBB_CCCC_DDDD);
        st.vset64(2, 0, 0x1234_5678_9ABC_DEF0);
        st.vset64(3, 0, 0x0F0F_0F0F_F0F0_F0F0);
        let eor3 = 0xCE00_0000 | (2 << 16) | (3 << 10) | (1 << 5) | 0;
        assert_eq!(emulate(&mut st, eor3, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.vget64(0, 0), 0xAAAA_BBBB_CCCC_DDDD ^ 0x1234_5678_9ABC_DEF0 ^ 0x0F0F_0F0F_F0F0_F0F0);

        // 5. SHA512SU0 & SHA512H smoke
        st.vset64(4, 0, 0x0123_4567_89AB_CDEF);
        st.vset64(4, 1, 0xFEDC_BA98_7654_3210);
        st.vset64(5, 0, 0x1111_2222_3333_4444);
        assert_eq!(emulate(&mut st, 0xCEC0_8000 | (5 << 5) | 4, None, FEAT_ALL), RT_HANDLED);
        let s0 = |x: u64| x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
        assert_eq!(st.vget64(4, 0), 0x0123_4567_89AB_CDEFu64.wrapping_add(s0(0xFEDC_BA98_7654_3210)));

        // 6. FRINTTS: FRINT32Z D0, D1 (0x1E684020) on -3.75 -> -3.0 + IXC
        st.fpsr = 0;
        st.vset64(1, 0, (-3.75f64).to_bits());
        assert_eq!(emulate(&mut st, 0x1E68_4020, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(f64::from_bits(st.vget64(0, 0)), -3.0);
        assert_ne!(st.fpsr & FPSR_IXC, 0);

        // 7. SB, ECV, DIT, SSBS
        assert_eq!(emulate(&mut st, 0xD503_30FF, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(emulate(&mut st, 0xD53B_E0C0 | 6, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[6], 0x0123_4567_89AB_CDEF);
        st.x[6] = 0;
        assert_eq!(emulate(&mut st, 0xD53B_E020 | 6, Some(&ops), FEAT_ALL), RT_HANDLED); // trapped MRS CNTPCT_EL0 (EC=0x18)
        assert_eq!(st.x[6], 0x0123_4567_89AB_CDEF);
        assert_eq!(emulate(&mut st, 0xD503_415F, None, FEAT_ALL), RT_HANDLED); // MSR DIT, #1
        assert_eq!(emulate(&mut st, 0xD53B_42A0 | 7, None, FEAT_ALL), RT_HANDLED); // MRS X7, DIT
        assert_eq!(st.x[7], PSTATE_DIT_BIT as u64);
        assert_eq!(emulate(&mut st, 0xD503_413F, None, FEAT_ALL), RT_HANDLED); // MSR SSBS, #1
        assert_eq!(emulate(&mut st, 0xD53B_42C0 | 8, None, FEAT_ALL), RT_HANDLED); // MRS X8, SSBS
        assert_eq!(st.x[8], PSTATE_SSBS_BIT as u64);

        // 8. CSSC: CTZ X9, X10 + CNT X11, X10 + ABS X12, X13
        st.x[10] = 0x0080_0000;
        assert_eq!(emulate(&mut st, 0xDAC0_1800 | (10 << 5) | 9, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[9], 23);
        assert_eq!(emulate(&mut st, 0xDAC0_1C00 | (10 << 5) | 11, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[11], 1);
        st.x[13] = (-42i64) as u64;
        assert_eq!(emulate(&mut st, 0xDAC0_2000 | (13 << 5) | 12, None, FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[12], 42);

        // 9. LSE2 alignment fallback: unaligned STLR + LDAR + CASAL
        st.x[14] = 0x1043; // unaligned!
        st.x[15] = 0xCAFE_BABE_DEAD_BEEF;
        assert_eq!(emulate_align(&mut st, 0xC89F_FC00 | (14 << 5) | 15, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(emulate_align(&mut st, 0xC8DF_FC00 | (14 << 5) | 16, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[16], 0xCAFE_BABE_DEAD_BEEF);
        st.x[17] = 0xCAFE_BABE_DEAD_BEEF; // expected
        st.x[18] = 0x0102_0304_0506_0708; // desired
        let casal = 0xC8E0_FC00 | (17 << 16) | (14 << 5) | 18;
        assert_eq!(emulate_align(&mut st, casal, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[17], 0xCAFE_BABE_DEAD_BEEF);
        assert_eq!(emulate_align(&mut st, 0xC8DF_FC00 | (14 << 5) | 19, Some(&ops), FEAT_ALL), RT_HANDLED);
        assert_eq!(st.x[19], 0x0102_0304_0506_0708);
    }

    #[test]
    fn cssc_abs_jit_policy_and_fallback() {
        use sosetta_core::encode::{branch_target, NOP};
        for (policy, capacity, locked, expected) in [
            (FEAT_ALL & !FEAT_CSSC, 16, false, JIT_UNHANDLED),
            (FEAT_CSSC, 12, false, JIT_EMULATED),
            (FEAT_CSSC, 16, true, JIT_EMULATED),
            (FEAT_CSSC, 16, false, JIT_PATCHED),
        ] {
            let mut buf = [NOP, 0x5AC0_2000, NOP, 0, 0, 0, 0];
            if locked { buf[0] = 0xC85F_7C20; buf[2] = 0xC802_7C20; }
            let initial = buf;
            let base = buf.as_mut_ptr() as usize as u64;
            let mut mem = MemCtx { base, buf: [0; 256] };
            for (slot, word) in mem.buf.chunks_exact_mut(4).zip(initial) {
                slot.copy_from_slice(&word.to_le_bytes());
            }
            let ops = SosettaRtOps {
                ctx: (&mut mem as *mut MemCtx).cast(), read_mem: Some(test_read),
                ..SosettaRtOps::default()
            };
            let mut pool = SosettaJitPool {
                base: buf.as_mut_ptr().wrapping_add(3).cast(), capacity, used: 0,
                code_lo: base, code_hi: base + 12, share_helpers: 1,
                helpers: [HelperEntry::default(); HELPER_SLOTS], stats: SosettaJitStats::default(),
            };
            let mut st = SosettaRtState { pc: base + 4, nzcv: 0xA000_0000, ..Default::default() };
            st.x[0] = 0xABCD_EF01_FFFF_FFD6;
            let mut want = st;
            assert_eq!(handle_sigill(Some(&mut pool), &mut st, Some(&ops), policy), expected);
            if expected == JIT_PATCHED {
                assert_eq!((pool.used, pool.stats.patched_island), (16, 1));
                assert_eq!(branch_target(buf[1], base + 4), Some(base + 12));
                assert_eq!(&buf[3..6], &[0x2A00_03E0, 0x36F8_0040, 0x4B00_03E0]);
                assert_eq!(branch_target(buf[6], base + 24), Some(base + 8));
            } else {
                assert_eq!(buf, initial);
                assert_eq!(pool.used, 0);
                if expected == JIT_EMULATED {
                    want.x[0] = 42;
                    want.pc += 4;
                    assert_eq!(pool.stats.emulated_fallback, 1);
                    assert_eq!(pool.stats.rejected_exclusive, u64::from(locked));
                    assert_eq!(pool.stats.rejected_pool_full, u64::from(!locked));
                }
            }
            assert_eq!(st, want);
        }
    }

    #[test]
    fn tier2_jit_patches_shared_and_rejects_exclusive() {
        let mut code = [0u32; 16];
        let mut pool_buf = [0u8; 4096];
        // Site 0: FJCVTZS W0, D0; Site 1: FJCVTZS W0, D0 (shares helper!)
        code[0] = 0x1E7E_0000;
        code[1] = 0x1E7E_0000;
        // Exclusive sequence around site 6: LDXR X0, [X1] ... FJCVTZS ... STXR W2, X0, [X1]
        code[5] = 0xC85F_7C20; // ldxr x0, [x1]
        code[6] = 0x1E7E_0000; // fjcvtzs w0, d0
        code[7] = 0xC802_7C20; // stxr w2, x0, [x1]

        let code_lo = code.as_ptr() as usize as u64;
        let code_hi = code_lo + (code.len() * 4) as u64;

        struct CodeMem {
            ptr: *const u8,
            base: u64,
            len: usize,
        }
        unsafe extern "C" fn read_code(ctx: *mut c_void, addr: u64, dst: *mut u8, size: usize, _: i32) -> i32 {
            let m = &*(ctx as *const CodeMem);
            if addr < m.base || (addr - m.base) as usize + size > m.len { return -1; }
            core::ptr::copy_nonoverlapping(m.ptr.add((addr - m.base) as usize), dst, size);
            0
        }
        let mut cm = CodeMem { ptr: code.as_ptr() as *const u8, base: code_lo, len: code.len() * 4 };
        let ops = SosettaRtOps {
            ctx: &mut cm as *mut CodeMem as *mut c_void,
            read_mem: Some(read_code),
            ..SosettaRtOps::default()
        };

        let mut pool = SosettaJitPool {
            base: core::ptr::null_mut(),
            capacity: 0,
            used: 0,
            code_lo: 0,
            code_hi: 0,
            share_helpers: 0,
            helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        };
        pool.init(pool_buf.as_mut_ptr(), pool_buf.len(), code_lo, code_hi, true);

        let mut st = SosettaRtState::default();
        st.pc = code_lo;
        assert_eq!(handle_sigill(Some(&mut pool), &mut st, Some(&ops), FEAT_ALL), JIT_PATCHED);
        assert_eq!(pool.stats.helpers_emitted, 1);
        assert_eq!(pool.stats.patched_shared, 1);

        st.pc = code_lo + 4;
        assert_eq!(handle_sigill(Some(&mut pool), &mut st, Some(&ops), FEAT_ALL), JIT_PATCHED);
        assert_eq!(pool.stats.helpers_emitted, 1); // reused!
        assert_eq!(pool.stats.patched_shared, 2);

        // Exclusive-guarded site must NOT be patched; falls back to Tier 1!
        st.pc = code_lo + 24;
        st.vset64(0, 0, 9.0f64.to_bits());
        assert_eq!(handle_sigill(Some(&mut pool), &mut st, Some(&ops), FEAT_ALL), JIT_EMULATED);
        assert_eq!(pool.stats.rejected_exclusive, 1);
        assert_eq!(pool.stats.emulated_fallback, 1);
        assert_eq!(code[6], 0x1E7E_0000); // untouched!
        assert_eq!(st.x[0], 9);
    }

    #[test]
    fn tier2_jit_near_exclusive_handles_ldxp_stxp_via_ops_without_raw_deref() {
        let fake_lo: u64 = 0xDEAD_0000_1000;
        let words: [u32; 5] = [
            0xC87F_0820, // ldxp x0, x2, [x1]
            0xD503_201F, // nop
            0x1E7E_0000, // fjcvtzs w0, d0
            0xD503_201F, // nop
            0xC823_0820, // stxp w3, x0, x2, [x1]
        ];
        struct FakeWindow([u32; 5], u64);
        unsafe extern "C" fn read_fake(ctx: *mut c_void, addr: u64, dst: *mut u8, size: usize, _: i32) -> i32 {
            let fw = &*(ctx as *const FakeWindow);
            let bytes = core::slice::from_raw_parts(fw.0.as_ptr() as *const u8, fw.0.len() * 4);
            if addr < fw.1 || (addr - fw.1) as usize + size > bytes.len() {
                return -1;
            }
            core::ptr::copy_nonoverlapping(bytes.as_ptr().add((addr - fw.1) as usize), dst, size);
            0
        }
        let mut fw = FakeWindow(words, fake_lo);
        let ops = SosettaRtOps {
            ctx: &mut fw as *mut FakeWindow as *mut c_void,
            read_mem: Some(read_fake),
            ..SosettaRtOps::default()
        };
        let mut pool_buf = [0u8; 512];
        let mut pool = SosettaJitPool {
            base: core::ptr::null_mut(),
            capacity: 0,
            used: 0,
            code_lo: 0,
            code_hi: 0,
            share_helpers: 0,
            helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        };
        pool.init(pool_buf.as_mut_ptr(), pool_buf.len(), fake_lo, fake_lo + 20, true);
        let mut st = SosettaRtState::default();
        st.pc = fake_lo + 8;
        st.vset64(0, 0, 17.0f64.to_bits());
        assert_eq!(handle_sigill(Some(&mut pool), &mut st, Some(&ops), FEAT_ALL), JIT_EMULATED);
        assert_eq!(pool.stats.rejected_exclusive, 1);
        assert_eq!(st.x[0], 17);
    }

    #[test]
    fn runtime_tier_classifier_matches_zero_fp_el1_emulator_contract() {
        use sosetta_core::runtime_tier::{classify_retained, is_el1_tier1_emulatable, RuntimeTier};
        let mut mem = MemCtx { buf: [0u8; 256], base: 0x1000 };
        let ops = SosettaRtOps {
            ctx: &mut mem as *mut MemCtx as *mut c_void,
            read_mem: Some(test_read),
            write_mem: Some(test_write),
            read_cntvct: Some(test_cntvct),
            read_cntpct: Some(test_cntvct),
            lock: None,
            unlock: None,
        };
        let el1_policy = FEAT_ALL & !FEAT_FCMA;

        // Every word classified as Tier2JitEligible, Tier1EmulateOnly, or ExclusiveBlocked
        // must be handled by the zero-FP EL1 emulator when valid registers/addresses are supplied:
        let handled_cases: &[(u32, &str, RuntimeTier)] = &[
            (0xDAC0_2020, "island_pool_exhausted", RuntimeTier::Tier2JitEligible),
            (0x5AC0_2000, "inside_exclusive_sequence", RuntimeTier::ExclusiveBlocked),
            (0x1E7E_0000, "island_pool_exhausted", RuntimeTier::Tier2JitEligible),
            (0xCE00_0000, "island_pool_exhausted", RuntimeTier::Tier2JitEligible),
            (0xD503_30FF, "no_island_pool", RuntimeTier::Tier2JitEligible),
            (0x1E7E_0000, "inside_exclusive_sequence", RuntimeTier::ExclusiveBlocked),
            (0xD503_30FF, "unresolved_exclusive_state_escape", RuntimeTier::ExclusiveBlocked),
            (0xCEC0_8004, "no_lowering_rule", RuntimeTier::Tier1EmulateOnly),
            (0x1E68_4020, "no_lowering_rule", RuntimeTier::Tier1EmulateOnly),
            (0xD503_415F, "no_lowering_rule", RuntimeTier::Tier1EmulateOnly),
            (0xD503_413F, "no_lowering_rule", RuntimeTier::Tier1EmulateOnly),
            (0xDAC0_1C20, "no_lowering_rule", RuntimeTier::Tier1EmulateOnly),
            (0xD900_8041, "sp_relative_access_below_red_zone", RuntimeTier::Tier1EmulateOnly),
        ];
        for &(word, reason, expected_tier) in handled_cases {
            assert_eq!(classify_retained(word, reason), expected_tier, "{word:#010x} ({reason})");
            assert!(is_el1_tier1_emulatable(word), "{word:#010x} must be EL1 emulatable");
            let mut st = SosettaRtState::default();
            st.x[2] = 0x1040;
            st.sp = 0x1080;
            assert_eq!(emulate(&mut st, word, Some(&ops), el1_policy), RT_HANDLED, "{word:#010x}");
        }

        // ArchitecturalUnlowerable words must return RT_UNHANDLED under zero-FP EL1 policy:
        for &(word, reason) in &[
            (0x9AC0_1020u32, "no_lowering_rule"), // FEAT_MTE IRG
            (0xD590_0040u32, "no_lowering_rule"), // FEAT_S1POE2 TCHANGEF
            (0xD51E_F1A0u32, "no_lowering_rule"), // Apple sysreg
            (0x6E82_C420u32, "no_lowering_rule"), // FEAT_FCMA (excluded from zero-FP EL1)
            (0xD400_0002u32, "privileged"),       // HVC #0
            (0xFFFF_FFFFu32, "unknown"),
        ] {
            assert_eq!(classify_retained(word, reason), RuntimeTier::ArchitecturalUnlowerable, "{word:#010x}");
            assert!(!is_el1_tier1_emulatable(word), "{word:#010x}");
            let mut st = SosettaRtState::default();
            assert_eq!(emulate(&mut st, word, Some(&ops), el1_policy), RT_UNHANDLED, "{word:#010x}");
        }
    }

    #[test]
    fn frintts_rounds_before_range_check_and_preserves_state() {
        // Authored IEEE-754 bit patterns, not results from this implementation.
        // Fixed QEMU 39d9bd999c5f126e6cd4b30dad0ec7a556c32c69
        // target/arm/tcg/vfp_helper.c: frint_d rounds first, then checks the
        // signed range; overflow adds IOC without adding this operation's IXC.
        const MIN: u64 = 0xc1e0_0000_0000_0000; // -2^31
        const MAX: u64 = 0x41df_ffff_ffc0_0000; // 2^31 - 1
        const I: u32 = FPSR_IOC;
        const X: u32 = FPSR_IXC;
        // Expected columns: nearest-even, +infinity, -infinity, toward zero.
        let cases: &[(u64, [u64; 4], [u32; 4])] = &[
            (MIN, [MIN; 4], [0; 4]),
            (0xc1e0_0000_0008_0000, [MIN; 4], [X, X, I, X]), // MIN - .25
            (0xc1e0_0000_0010_0000, [MIN; 4], [X, X, I, X]), // MIN - .5
            (0xc1e0_0000_0018_0000, [MIN; 4], [I, X, I, X]), // MIN - .75
            (0xc1e0_0000_0020_0000, [MIN; 4], [I; 4]),       // MIN - 1
            (MAX, [MAX; 4], [0; 4]),
            (0x41df_ffff_ffd0_0000, [MAX, MIN, MAX, MAX], [X, I, X, X]),
            (0x41df_ffff_ffe0_0000, [MIN, MIN, MAX, MAX], [I, I, X, X]),
            (0x41df_ffff_fff0_0000, [MIN, MIN, MAX, MAX], [I, I, X, X]),
            (0x41e0_0000_0000_0000, [MIN; 4], [I; 4]),       // +2^31
        ];

        fn initial(bits: u64, rmode: u32, sticky: u32) -> SosettaRtState {
            let mut st = SosettaRtState::default();
            st.x[7] = 0x1234_5678_9abc_def0;
            st.sp = 0x8000;
            st.pc = 0x1000;
            st.nzcv = 0xa000_0000;
            st.fpcr = (rmode << 22) | (1 << 24);
            st.fpsr = sticky;
            st.virt_pstate = PSTATE_DIT_BIT | PSTATE_SSBS_BIT;
            st.v.0 = [[0xa5; 16]; 32];
            st.vset64(1, 0, bits);
            st
        }
        fn call(st: &mut SosettaRtState, word: u32, policy: u32) -> i32 {
            unsafe { super::ffi::sosetta_rt_emulate_rs(st, word, core::ptr::null(), policy) }
        }

        for &(bits, outputs, flags) in cases {
            for rmode in 0..4u32 {
                for is_x in [false, true] {
                    let col = if is_x { rmode as usize } else { 3 };
                    for rd in [0usize, 1] { // distinct and aliased destination
                        for sticky in [0, FPSR_IDC | FPSR_IXC | FPSR_IOC | (1 << 3)] {
                            let mut scalar = initial(bits, rmode, sticky);
                            let mut want = scalar;
                            want.vzero(rd);
                            want.vset64(rd, 0, outputs[col]);
                            want.fpsr |= flags[col];
                            want.pc += 4;
                            let word = 0x1e68_4020 | ((is_x as u32) << 15) | rd as u32;
                            assert_eq!(call(&mut scalar, word, FEAT_ALL & !FEAT_FCMA), RT_HANDLED);
                            assert_eq!(scalar, want, "scalar {bits:016x} mode={rmode} X={is_x}");

                            let mut vector = initial(bits, rmode, sticky);
                            vector.vset64(1, 1, 0x401c_0000_0000_0000); // exact +7
                            let mut want = vector;
                            want.vset64(rd, 0, outputs[col]);
                            want.vset64(rd, 1, 0x401c_0000_0000_0000);
                            want.fpsr |= flags[col];
                            want.pc += 4;
                            let word = 0x4e61_e820 | ((is_x as u32) << 29) | rd as u32;
                            assert_eq!(call(&mut vector, word, FEAT_ALL & !FEAT_FCMA), RT_HANDLED);
                            assert_eq!(vector, want, "vector {bits:016x} mode={rmode} X={is_x}");
                        }
                    }
                }
            }
        }

        // An invalid lane must not erase inexact contributed by another lane.
        let mut mixed = initial(0x41e0_0000_0000_0000, 0, FPSR_IDC);
        mixed.vset64(1, 1, 0xc00a_0000_0000_0000); // -3.25
        let mut want = mixed;
        want.vset64(0, 0, MIN);
        want.vset64(0, 1, 0xc008_0000_0000_0000); // -3
        want.fpsr |= FPSR_IOC | FPSR_IXC;
        want.pc += 4;
        assert_eq!(call(&mut mixed, 0x4e61_e820, FEAT_ALL & !FEAT_FCMA), RT_HANDLED);
        assert_eq!(mixed, want);

        // At these other precision/width boundaries the adjacent value is
        // already an integer. It must remain invalid, without a new IXC.
        for &(word, bits, output, flags) in &[
            (0x1e28_4020, 0x0000_0000_cf00_0000, 0x0000_0000_cf00_0000, 0),
            (0x1e28_4020, 0x0000_0000_cf00_0001, 0x0000_0000_cf00_0000, FPSR_IOC),
            (0x1e28_4020, 0x0000_0000_4f00_0000, 0x0000_0000_cf00_0000, FPSR_IOC),
            (0x1e69_4020, 0xc3e0_0000_0000_0000, 0xc3e0_0000_0000_0000, 0),
            (0x1e69_4020, 0xc3e0_0000_0000_0001, 0xc3e0_0000_0000_0000, FPSR_IOC),
            (0x1e69_4020, 0x43e0_0000_0000_0000, 0xc3e0_0000_0000_0000, FPSR_IOC),
        ] {
            let mut st = initial(bits, 0, FPSR_IDC);
            let mut want = st;
            want.vzero(0);
            want.vset64(0, 0, output);
            want.fpsr |= flags;
            want.pc += 4;
            assert_eq!(call(&mut st, word, FEAT_ALL & !FEAT_FCMA), RT_HANDLED);
            assert_eq!(st, want, "width guard {word:08x} {bits:016x}");
        }
        for word in [0x1e68_4020, 0x4e61_e820] {
            let mut st = initial(0xc1e0_0000_0008_0000, 0, FPSR_IXC);
            let before = st;
            assert_eq!(call(&mut st, word, FEAT_ALL & !FEAT_FRINTTS), RT_UNHANDLED);
            assert_eq!(st, before);
        }
    }
}
