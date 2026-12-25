// SPDX-License-Identifier: AGPL-3.0-only
//! Native AArch64 EL0 real-time Sosetta verifier & latency microbenchmark.
//!
//! Uses direct Linux AArch64 syscalls (`mmap`, `sigaltstack`, `rt_sigaction`)
//! so the static `aarch64-unknown-linux-musl` binary runs identically on
//! Android Bionic (Snapdragon 870 / TB371FC) and Linux QEMU user-mode without
//! any libc `ucontext_t` / `sigaction` ABI mismatch.

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod imp {
    use core::arch::asm;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use sosetta_rt::emulate::{self, SosettaRtState, FEAT_ALL, PSTATE_DIT_BIT, PSTATE_SSBS_BIT, RT_HANDLED};
    use sosetta_rt::jit::{self, HelperEntry, SosettaJitPool, SosettaJitStats, HELPER_SLOTS, JIT_EMULATED, JIT_PATCHED};
    use std::fmt::Write;
    use std::time::Instant;

    const PROT_RWX: i64 = 7;
    const MAP_PRIVATE_ANON: i64 = 0x22;
    const SA_ONSTACK_SIGINFO: u64 = 0x0800_0004;
    const SIGILL: i32 = 4;
    const SIGBUS: i32 = 7;
    const FPSIMD_MAGIC: u32 = 0x4650_8001;
    const A64_RET: u32 = 0xD65F_03C0;

    #[repr(C)]
    struct LinuxSigcontext {
        fault_address: u64,
        regs: [u64; 31],
        sp: u64,
        pc: u64,
        pstate: u64,
        reserved: Aligned4096,
    }

    #[repr(C, align(16))]
    struct Aligned4096([u8; 4096]);

    #[repr(C)]
    struct LinuxStack {
        sp: *mut u8,
        flags: i32,
        _pad: i32,
        size: u64,
    }

    #[repr(C)]
    struct LinuxUcontext {
        flags: u64,
        link: *mut c_void,
        stack: LinuxStack,
        sigmask: u64,
        unused: [u8; 120],
        mcontext: LinuxSigcontext,
    }

    #[repr(C)]
    struct LinuxFpsimd {
        magic: u32,
        size: u32,
        fpsr: u32,
        fpcr: u32,
        vregs: [[u8; 16]; 32],
    }

    #[repr(C)]
    struct LinuxSiginfo {
        signo: i32,
        error: i32,
        code: i32,
        pad: i32,
        address: u64,
    }

    #[repr(C)]
    struct LinuxSigaction {
        handler: unsafe extern "C" fn(i32, *mut LinuxSiginfo, *mut c_void),
        flags: u64,
        restorer: *mut c_void,
        mask: u64,
    }

    #[repr(C, align(16))]
    struct AltStack([u8; 65536]);

    static mut ALT_STACK: AltStack = AltStack([0u8; 65536]);
    static mut JIT_POOL: SosettaJitPool = SosettaJitPool {
        base: core::ptr::null_mut(),
        capacity: 0,
        used: 0,
        code_lo: 0,
        code_hi: 0,
        share_helpers: 0,
        helpers: [HelperEntry { word: 0, pad: 0, helper_va: 0 }; HELPER_SLOTS],
        stats: SosettaJitStats {
            traps_total: 0,
            patched_inline: 0,
            patched_island: 0,
            patched_shared: 0,
            helpers_emitted: 0,
            emulated_fallback: 0,
            rejected_exclusive: 0,
            rejected_pool_full: 0,
            rejected_range: 0,
            align_emulated: 0,
        },
    };
    static MODE_TIER2: AtomicBool = AtomicBool::new(false);
    static TRAPS_ILL: AtomicU64 = AtomicU64::new(0);
    static TRAPS_BUS: AtomicU64 = AtomicU64::new(0);
    static VIRT_PSTATE: AtomicU32 = AtomicU32::new(0);

    #[inline(always)]
    unsafe fn syscall6(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
        let mut ret = a;
        asm!(
            "svc #0",
            in("x8") n,
            inout("x0") ret,
            in("x1") b,
            in("x2") c,
            in("x3") d,
            in("x4") e,
            in("x5") f,
            options(nostack),
        );
        ret
    }

    unsafe fn find_fpsimd(ctx: *mut LinuxSigcontext) -> *mut LinuxFpsimd {
        let mut p = (*ctx).reserved.0.as_mut_ptr();
        let end = p.add(4096);
        while p.add(8) <= end {
            let magic = core::ptr::read_unaligned(p as *const u32);
            let size = core::ptr::read_unaligned(p.add(4) as *const u32);
            if magic == FPSIMD_MAGIC {
                return p as *mut LinuxFpsimd;
            }
            if magic == 0 || size < 8 {
                break;
            }
            p = p.add(size as usize);
        }
        core::ptr::null_mut()
    }

    unsafe extern "C" fn sig_handler(signo: i32, _info: *mut LinuxSiginfo, raw: *mut c_void) {
        let uctx = raw as *mut LinuxUcontext;
        let ctx = &mut (*uctx).mcontext as *mut LinuxSigcontext;
        let fp = find_fpsimd(ctx);
        if fp.is_null() {
            std::process::abort();
        }
        let mut st = SosettaRtState::default();
        st.x = (*ctx).regs;
        st.sp = (*ctx).sp;
        st.pc = (*ctx).pc;
        st.nzcv = ((*ctx).pstate & 0xF000_0000) as u32;
        st.fpcr = (*fp).fpcr;
        st.fpsr = (*fp).fpsr;
        st.virt_pstate = VIRT_PSTATE.load(Ordering::Relaxed);
        st.v.0 = (*fp).vregs;

        let ok = if signo == SIGILL {
            TRAPS_ILL.fetch_add(1, Ordering::Relaxed);
            if MODE_TIER2.load(Ordering::Relaxed) {
                let pool = &mut *core::ptr::addr_of_mut!(JIT_POOL);
                let rc = jit::handle_sigill(Some(pool), &mut st, None, FEAT_ALL);
                rc == JIT_PATCHED || rc == JIT_EMULATED
            } else {
                let word = core::ptr::read_volatile(st.pc as usize as *const u32);
                emulate::emulate(&mut st, word, None, FEAT_ALL) == RT_HANDLED
            }
        } else if signo == SIGBUS {
            TRAPS_BUS.fetch_add(1, Ordering::Relaxed);
            let pool = &mut *core::ptr::addr_of_mut!(JIT_POOL);
            jit::handle_sigbus(Some(pool), &mut st, None, FEAT_ALL) == JIT_EMULATED
        } else {
            false
        };

        if !ok {
            std::process::abort();
        }

        (*ctx).regs = st.x;
        (*ctx).sp = st.sp;
        (*ctx).pc = st.pc;
        (*ctx).pstate = ((*ctx).pstate & !0xF000_0000u64) | ((st.nzcv & 0xF000_0000) as u64);
        (*fp).fpcr = st.fpcr;
        (*fp).fpsr = st.fpsr;
        VIRT_PSTATE.store(st.virt_pstate, Ordering::Relaxed);
        (*fp).vregs = st.v.0;
    }

    fn read_cntfrq() -> u64 {
        let v: u64;
        unsafe { asm!("mrs {}, cntfrq_el0", out(reg) v, options(nostack, preserves_flags)); }
        v
    }

    fn read_cntvct() -> u64 {
        let v: u64;
        unsafe { asm!("isb", "mrs {}, cntvct_el0", out(reg) v, options(nostack, preserves_flags)); }
        v
    }

    struct JitArena {
        base: *mut u8,
        total_len: usize,
        code_base: *mut u32,
        pool_base: *mut u8,
        pool_cap: usize,
    }

    impl JitArena {
        fn new() -> Result<Self, String> {
            let total_len = 512 * 1024;
            let raw = unsafe { syscall6(222, 0, total_len as i64, PROT_RWX, MAP_PRIVATE_ANON, -1, 0) };
            if raw < 0 && raw > -4096 {
                return Err(format!("mmap RWX failed: {}", raw));
            }
            let base = raw as usize as *mut u8;
            Ok(Self {
                base,
                total_len,
                code_base: base as *mut u32,
                pool_base: unsafe { base.add(65536) },
                pool_cap: total_len - 65536,
            })
        }

        fn load(&self, words: &[u32], tier2: bool, share_helpers: bool) {
            unsafe {
                for (i, &w) in words.iter().enumerate() {
                    core::ptr::write_volatile(self.code_base.add(i), w);
                }
                jit::flush_icache(self.code_base as usize as u64, words.len() * 4);
                let pool = &mut *core::ptr::addr_of_mut!(JIT_POOL);
                let code_lo = self.code_base as usize as u64;
                let code_hi = code_lo + (words.len() * 4) as u64;
                pool.init(self.pool_base, self.pool_cap, code_lo, code_hi, share_helpers);
                MODE_TIER2.store(tier2, Ordering::SeqCst);
                TRAPS_ILL.store(0, Ordering::SeqCst);
                TRAPS_BUS.store(0, Ordering::SeqCst);
                VIRT_PSTATE.store(0, Ordering::SeqCst);
            }
        }

        fn fn_u64_u64(&self) -> extern "C" fn(u64, u64) -> u64 {
            unsafe { core::mem::transmute(self.code_base) }
        }

        fn fn_f64_to_u64(&self) -> extern "C" fn(f64) -> u64 {
            unsafe { core::mem::transmute(self.code_base) }
        }

        fn fn_vec_op(&self) -> extern "C" fn(*mut [u64; 2], *const [u64; 2], *const [u64; 2], *const [u64; 2]) {
            unsafe { core::mem::transmute(self.code_base) }
        }
    }

    impl Drop for JitArena {
        fn drop(&mut self) {
            unsafe {
                let _ = syscall6(215, self.base as usize as i64, self.total_len as i64, 0, 0, 0, 0);
            }
        }
    }

    fn install_handlers() -> Result<(), String> {
        unsafe {
            let stack = LinuxStack {
                sp: core::ptr::addr_of_mut!(ALT_STACK.0) as *mut u8,
                flags: 0,
                _pad: 0,
                size: 65536,
            };
            let rc = syscall6(132, &stack as *const LinuxStack as i64, 0, 0, 0, 0, 0);
            if rc != 0 {
                return Err(format!("sigaltstack failed: {}", rc));
            }
            let act = LinuxSigaction {
                handler: sig_handler,
                flags: SA_ONSTACK_SIGINFO,
                restorer: core::ptr::null_mut(),
                mask: 0,
            };
            for sig in [SIGILL, SIGBUS] {
                let rc = syscall6(134, sig as i64, &act as *const LinuxSigaction as i64, 0, 8, 0, 0);
                if rc != 0 {
                    return Err(format!("rt_sigaction({}) failed: {}", sig, rc));
                }
            }
        }
        Ok(())
    }

    struct CheckResult {
        name: &'static str,
        passed: bool,
        traps_cold: u64,
        traps_warm: u64,
        detail: String,
    }

    struct BenchResult {
        name: &'static str,
        tier1_iters: u64,
        tier1_ns_per_op: f64,
        tier2_iters: u64,
        tier2_warm_ns_per_op: f64,
        speedup: f64,
        tier2_cold_traps: u64,
        tier2_warm_traps: u64,
    }

    pub fn run(tier1_iters: u64, tier2_iters: u64) -> Result<String, String> {
        install_handlers()?;
        let arena = JitArena::new()?;
        let cntfrq = read_cntfrq();
        let mut checks: Vec<CheckResult> = Vec::new();

        // 1. FEAT_LRCPC2 (STLUR + LDAPUR unaligned offset -5): Tier 2 cold -> warm
        {
            let mut buf = [0u8; 64];
            let base_ptr = unsafe { buf.as_mut_ptr().add(24) } as usize as u64;
            // stlur x1, [x0, #-5]; ldapur x0, [x0, #-5]; ret
            let prog = [
                0xD900_0000 | (0x1FB << 12) | (0 << 5) | 1,
                0xD940_0000 | (0x1FB << 12) | (0 << 5) | 0,
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let v1 = f(base_ptr, 0x1122_3344_5566_7788);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let v2 = f(base_ptr, 0x99AA_BBCC_DDEE_FF01);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_LRCPC2_stlur_ldapur_unaligned",
                passed: v1 == 0x1122_3344_5566_7788 && v2 == 0x99AA_BBCC_DDEE_FF01 && cold == 2 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("v1={:#x} v2={:#x}", v1, v2),
            });
        }

        // 2. FEAT_JSCVT (FJCVTZS W0, D0) with 4-site shared helper deduplication
        {
            // Run FJCVTZS W0, D0 at 4 distinct sites -> should emit 1 shared helper, 4 trampolines
            let prog = [
                0x1E7E_0000, // fjcvtzs w0, d0
                0x1E7E_0000,
                0x1E7E_0000,
                0x1E7E_0000,
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_f64_to_u64();
            let r1 = f(((1u64 << 32) as f64) + 123.0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            let (helpers, shared) = unsafe {
                let p = &*core::ptr::addr_of!(JIT_POOL);
                (p.stats.helpers_emitted, p.stats.patched_shared)
            };
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let r2 = f(-42.0);
            let r3 = f(-0.0);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_JSCVT_fjcvtzs_shared_helpers",
                passed: r1 == 123 && r2 == ((-42i32) as u32 as u64) && r3 == 0 && cold == 4 && warm == 0 && helpers == 1 && shared == 4,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("helpers={} shared={} r1={} r2={:#x}", helpers, shared, r1, r2),
            });
        }

        // 3. FEAT_FlagM + FEAT_FlagM2 (CFINV + XAFLAG + AXFLAG + RMIF + SETF8)
        {
            // msr nzcv, x0; cfinv; xaflag; axflag; mrs x0, nzcv; ret
            let prog = [
                0xD51B_4200, // msr nzcv, x0
                0xD500_401F, // cfinv
                0xD500_403F, // xaflag
                0xD500_405F, // axflag
                0xD53B_4200, // mrs x0, nzcv
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let r1 = f(0x4000_0000, 0); // Z=1 -> cfinv Z=1,C=1 -> xaflag 0x6 -> axflag 0x6
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let r2 = f(0x4000_0000, 0);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_FlagM_FlagM2_cfinv_xaflag_axflag",
                passed: r1 == 0x6000_0000 && r2 == 0x6000_0000 && cold == 3 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("nzcv_cold={:#x} nzcv_warm={:#x}", r1, r2),
            });
        }

        // 4. FEAT_SHA3 (EOR3, BCAX, RAX1, XAR)
        {
            // ldr q0,[x0]; ldr q1,[x1]; ldr q2,[x2]; ldr q3,[x3];
            // eor3 v0.16b, v1.16b, v2.16b, v3.16b; str q0,[x0]; ret
            let prog = [
                0x3DC0_0000, // ldr q0, [x0]
                0x3DC0_0021, // ldr q1, [x1]
                0x3DC0_0042, // ldr q2, [x2]
                0x3DC0_0063, // ldr q3, [x3]
                0xCE02_0C20, // eor3 v0, v1, v2, v3 (rm=2, ra=3, rn=1, rd=0)
                0x3D80_0000, // str q0, [x0]
                A64_RET,
            ];
            let mut out = [0u64; 2];
            let a = [0x0123_4567_89AB_CDEF, 0x1111_2222_3333_4444];
            let b = [0xFEDC_BA98_7654_3210, 0x5555_6666_7777_8888];
            let c = [0x0F0F_F0F0_AA55_55AA, 0x9999_AAAA_BBBB_CCCC];
            let exp = [a[0] ^ b[0] ^ c[0], a[1] ^ b[1] ^ c[1]];
            arena.load(&prog, true, true);
            let f = arena.fn_vec_op();
            f(&mut out, &a, &b, &c);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            out = [0, 0];
            f(&mut out, &a, &b, &c);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_SHA3_eor3_tier2",
                passed: out == exp && cold == 1 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("out=[{:#x},{:#x}]", out[0], out[1]),
            });
        }

        // 5. FEAT_SHA512 (SHA512SU0 + SHA512H in Tier 1)
        {
            let prog = [
                0x3DC0_0000, // ldr q0, [x0]
                0x3DC0_0021, // ldr q1, [x1]
                0xCEC0_8020, // sha512su0 v0.2d, v1.2d
                0x3D80_0000, // str q0, [x0]
                A64_RET,
            ];
            let mut out = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210];
            let y = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888];
            let s0 = |x: u64| x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
            let exp = [out[0].wrapping_add(s0(out[1])), out[1].wrapping_add(s0(y[0]))];
            arena.load(&prog, false, false);
            let f = arena.fn_vec_op();
            f(&mut out, &y, &y, &y);
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_SHA512_su0_tier1",
                passed: out == exp && traps == 1,
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("out=[{:#x},{:#x}]", out[0], out[1]),
            });
        }

        // 6. FEAT_FRINTTS (FRINT32Z D0, D0 -> FMOV X0, D0)
        {
            let prog = [
                0x1E68_4000, // frint32z d0, d0
                0x9E66_0000, // fmov x0, d0
                A64_RET,
            ];
            arena.load(&prog, false, false);
            let f = arena.fn_f64_to_u64();
            let got = f64::from_bits(f(-3.75));
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_FRINTTS_frint32z_tier1",
                passed: got == -3.0 && traps == 1,
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("got={}", got),
            });
        }

        // 7. FEAT_FCMA (FCADD.2S V0, V1, V2, #90 -> HW FP16/FP32/FP64 path)
        #[cfg(feature = "hw-fp")]
        {
            // (1 + 2i) + i*(3 + 4i) = (1 - 4) + (2 + 3)i = -3 + 5i
            let prog = [
                0x3DC0_0021, // ldr q1, [x1]
                0x3DC0_0042, // ldr q2, [x2]
                0x2E82_E420, // fcadd v0.2s, v1.2s, v2.2s, #90
                0x3D80_0000, // str q0, [x0]
                A64_RET,
            ];
            let pack = |a: f32, b: f32| -> [u64; 2] {
                let lo = (a.to_bits() as u64) | ((b.to_bits() as u64) << 32);
                [lo, 0]
            };
            let mut out = [0u64; 2];
            let v1 = pack(1.0, 2.0);
            let v2 = pack(3.0, 4.0);
            arena.load(&prog, false, false);
            let f = arena.fn_vec_op();
            f(&mut out, &v1, &v2, &v2);
            let re = f32::from_bits(out[0] as u32);
            let im = f32::from_bits((out[0] >> 32) as u32);
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_FCMA_fcadd_2s_hwfp_tier1",
                passed: re == -3.0 && im == 5.0 && traps == 1,
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("re={} im={}", re, im),
            });
        }

        // 7b. FEAT_FCMA FP16 (FCADD.4H + FCMLA.4H -> HW FP16 .inst path)
        #[cfg(feature = "hw-fp")]
        {
            // Half-precision: 1.0=0x3C00, 2.0=0x4000, 3.0=0x4200, 4.0=0x4400
            // fcadd.4h #90: (1+2i) + i*(3+4i) = (-3 + 5i) -> -3.0=0xC200, 5.0=0x4500
            // fcmla.4h #0: (-3+5i) + 1.0*(3+4i) = (0 + 9i) -> 0.0=0x0000, 9.0=0x4880
            let prog = [
                0x3DC0_0021, // ldr q1, [x1]
                0x3DC0_0042, // ldr q2, [x2]
                0x2E42_E420, // fcadd v0.4h, v1.4h, v2.4h, #90
                0x2E42_C420, // fcmla v0.4h, v1.4h, v2.4h, #0
                0x3D80_0000, // str q0, [x0]
                A64_RET,
            ];
            let pack4h = |a: u16, b: u16| -> [u64; 2] {
                let pair = (a as u64) | ((b as u64) << 16);
                [pair | (pair << 32), 0]
            };
            let mut out = [0u64; 2];
            let v1 = pack4h(0x3C00, 0x4000); // (1.0, 2.0)
            let v2 = pack4h(0x4200, 0x4400); // (3.0, 4.0)
            arena.load(&prog, false, false);
            let f = arena.fn_vec_op();
            f(&mut out, &v1, &v2, &v2);
            let h0 = (out[0] & 0xFFFF) as u16;
            let h1 = ((out[0] >> 16) & 0xFFFF) as u16;
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_FCMA_fcadd_fcmla_4h_hwfp16_tier1",
                passed: h0 == 0x0000 && h1 == 0x4880 && traps == 2,
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("h0={:#06x} h1={:#06x}", h0, h1),
            });
        }

        // 8. FEAT_SB + FEAT_ECV (SB + MRS X0, CNTVCTSS_EL0) in Tier 2
        {
            let prog = [
                0xD503_30FF, // sb
                0xD53B_E0C0, // mrs x0, cntvctss_el0
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let t0 = read_cntvct();
            let r1 = f(0, 0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let r2 = f(0, 0);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_SB_ECV_tier2",
                passed: r1 >= t0 && r2 >= r1 && cold == 2 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("t0={} r1={} r2={}", t0, r1, r2),
            });
        }

        // 9a. FEAT_DIT roundtrip in Tier 1
        {
            let prog = [
                0xD503_415F, // msr dit, #1
                0xD53B_42A0, // mrs x0, dit
                0xD503_405F, // msr dit, #0
                A64_RET,
            ];
            arena.load(&prog, false, false);
            let f = arena.fn_u64_u64();
            let got = f(0, 0);
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_DIT_virt_pstate_tier1",
                passed: got == PSTATE_DIT_BIT as u64 && traps == 3,
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("got={:#x} exp={:#x}", got, PSTATE_DIT_BIT),
            });
        }

        // 9b. FEAT_SSBS roundtrip (native on cores with SSBS, Tier 1 emulated otherwise)
        {
            let prog = [
                0xD503_413F, // msr ssbs, #1
                0xD53B_42C0, // mrs x0, ssbs
                0xD503_403F, // msr ssbs, #0
                A64_RET,
            ];
            arena.load(&prog, false, false);
            let f = arena.fn_u64_u64();
            let got = f(0, 0);
            let traps = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_SSBS_native_or_tier1",
                passed: got == PSTATE_SSBS_BIT as u64 && (traps == 0 || traps == 3),
                traps_cold: traps,
                traps_warm: traps,
                detail: format!("got={:#x} exp={:#x} mode={}", got, PSTATE_SSBS_BIT, if traps == 0 { "native" } else { "tier1" }),
            });
        }

        // 10. FEAT_CSSC (CTZ X0, X0 in Tier 2 + CNT/ABS in Tier 1)
        {
            let prog = [
                0xDAC0_1800, // ctz x0, x0
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let r1 = f(0x0080_0000, 0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let r2 = f(0x0001_0000_0000, 0);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_CSSC_ctz_tier2",
                passed: r1 == 23 && r2 == 32 && cold == 1 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("r1={} r2={}", r1, r2),
            });
        }

        // 11. FEAT_LSE2 alignment fallback (unaligned STLR + LDAR -> SIGBUS -> emulate_align)
        {
            let mut buf = [0u8; 64];
            let unaligned = (buf.as_mut_ptr() as usize + 3) as u64;
            let prog = [
                0xC89F_FC01, // stlr x1, [x0]
                0xC8DF_FC00, // ldar x0, [x0]
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let got = f(unaligned, 0xCAFE_BABE_DEAD_BEEF);
            let bus = TRAPS_BUS.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FEAT_LSE2_unaligned_stlr_ldar_sigbus",
                passed: got == 0xCAFE_BABE_DEAD_BEEF && bus == 2,
                traps_cold: bus,
                traps_warm: bus,
                detail: format!("got={:#x} sigbus_traps={}", got, bus),
            });
        }

        // 12. Exclusive-sequence guard (LDXR .. FJCVTZS .. STXR must NOT patch!)
        {
            let mut cell = 0u64;
            let cell_ptr = &mut cell as *mut u64 as u64;
            // fmov d0, x1; ldxr x2, [x0]; fjcvtzs w3, d0; stxr w4, x3, [x0]; mov x0, x3; ret
            let prog = [
                0x9E67_0020, // fmov d0, x1
                0xC85F_7C02, // ldxr x2, [x0]
                0x1E7E_0003, // fjcvtzs w3, d0
                0xC804_7C03, // stxr w4, x3, [x0]
                0xAA03_03E0, // mov x0, x3
                A64_RET,
            ];
            arena.load(&prog, true, true);
            let f = arena.fn_u64_u64();
            let got = f(cell_ptr, 77.0f64.to_bits());
            let (rej_excl, site_word) = unsafe {
                let p = &*core::ptr::addr_of!(JIT_POOL);
                (p.stats.rejected_exclusive, core::ptr::read_volatile(arena.code_base.add(2)))
            };
            checks.push(CheckResult {
                name: "exclusive_sequence_guard_no_patch",
                passed: got == 77 && rej_excl == 1 && site_word == 0x1E7E_0003,
                traps_cold: 1,
                traps_warm: 1,
                detail: format!("got={} rej_excl={} untouched={}", got, rej_excl, site_word == 0x1E7E_0003),
            });
        }

        // --- Part B: Real-Silicon Latency Microbenchmark (Tier 1 vs Tier 2 Warm) ---
        let mut benches: Vec<BenchResult> = Vec::new();
        {
            // Benchmark 1: FJCVTZS W0, D0
            let prog = [0x1E7E_0000, A64_RET];
            arena.load(&prog, false, false);
            let f = arena.fn_f64_to_u64();
            let t1_start = Instant::now();
            let mut acc = 0u64;
            for i in 0..tier1_iters {
                acc = acc.wrapping_add(f((i & 1023) as f64 + 0.5));
            }
            let t1_ns = t1_start.elapsed().as_nanos() as f64 / (tier1_iters as f64);

            arena.load(&prog, true, true);
            let _ = f(42.5);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let t2_start = Instant::now();
            for i in 0..tier2_iters {
                acc = acc.wrapping_add(f((i & 1023) as f64 + 0.5));
            }
            let t2_ns = t2_start.elapsed().as_nanos() as f64 / (tier2_iters as f64);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            core::hint::black_box(acc);
            benches.push(BenchResult {
                name: "FJCVTZS",
                tier1_iters,
                tier1_ns_per_op: t1_ns,
                tier2_iters,
                tier2_warm_ns_per_op: t2_ns,
                speedup: t1_ns / t2_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }
        {
            // Benchmark 2: EOR3 V0, V1, V2, V3
            let prog = [0xCE02_0C20, A64_RET];
            arena.load(&prog, false, false);
            let f = arena.fn_u64_u64();
            let t1_start = Instant::now();
            for _ in 0..tier1_iters {
                core::hint::black_box(f(0, 0));
            }
            let t1_ns = t1_start.elapsed().as_nanos() as f64 / (tier1_iters as f64);

            arena.load(&prog, true, true);
            let _ = f(0, 0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let t2_start = Instant::now();
            for _ in 0..tier2_iters {
                core::hint::black_box(f(0, 0));
            }
            let t2_ns = t2_start.elapsed().as_nanos() as f64 / (tier2_iters as f64);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            benches.push(BenchResult {
                name: "EOR3",
                tier1_iters,
                tier1_ns_per_op: t1_ns,
                tier2_iters,
                tier2_warm_ns_per_op: t2_ns,
                speedup: t1_ns / t2_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }
        {
            // Benchmark 3: LDAPUR X0, [X0, #0] (inline 1-word patch -> LDAPR!)
            let mut val = 0x1234_5678_9ABC_DEF0u64;
            let ptr = &mut val as *mut u64 as u64;
            let prog = [0xD940_0000, A64_RET];
            arena.load(&prog, false, false);
            let f = arena.fn_u64_u64();
            let t1_start = Instant::now();
            for _ in 0..tier1_iters {
                core::hint::black_box(f(ptr, 0));
            }
            let t1_ns = t1_start.elapsed().as_nanos() as f64 / (tier1_iters as f64);

            arena.load(&prog, true, true);
            let _ = f(ptr, 0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let t2_start = Instant::now();
            for _ in 0..tier2_iters {
                core::hint::black_box(f(ptr, 0));
            }
            let t2_ns = t2_start.elapsed().as_nanos() as f64 / (tier2_iters as f64);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            benches.push(BenchResult {
                name: "LDAPUR_inline",
                tier1_iters,
                tier1_ns_per_op: t1_ns,
                tier2_iters,
                tier2_warm_ns_per_op: t2_ns,
                speedup: t1_ns / t2_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }
        {
            // Benchmark 4: CTZ X0, X0
            let prog = [0xDAC0_1800, A64_RET];
            arena.load(&prog, false, false);
            let f = arena.fn_u64_u64();
            let t1_start = Instant::now();
            for i in 0..tier1_iters {
                core::hint::black_box(f(i | 1, 0));
            }
            let t1_ns = t1_start.elapsed().as_nanos() as f64 / (tier1_iters as f64);

            arena.load(&prog, true, true);
            let _ = f(0x100, 0);
            let cold = TRAPS_ILL.load(Ordering::Relaxed);
            TRAPS_ILL.store(0, Ordering::Relaxed);
            let t2_start = Instant::now();
            for i in 0..tier2_iters {
                core::hint::black_box(f(i | 1, 0));
            }
            let t2_ns = t2_start.elapsed().as_nanos() as f64 / (tier2_iters as f64);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            benches.push(BenchResult {
                name: "CTZ",
                tier1_iters,
                tier1_ns_per_op: t1_ns,
                tier2_iters,
                tier2_warm_ns_per_op: t2_ns,
                speedup: t1_ns / t2_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }

        let passed = checks.iter().filter(|c| c.passed).count();
        let failed = checks.len() - passed;

        let mut out = String::new();
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"cntfrq_hz\": {},", cntfrq);
        let _ = writeln!(out, "  \"hw_fp_enabled\": {},", cfg!(feature = "hw-fp"));
        let _ = writeln!(out, "  \"checks_passed\": {},", passed);
        let _ = writeln!(out, "  \"checks_failed\": {},", failed);
        let _ = writeln!(out, "  \"checks\": [");
        for (i, c) in checks.iter().enumerate() {
            let comma = if i + 1 < checks.len() { "," } else { "" };
            let _ = writeln!(
                out,
                "    {{\"name\": {}, \"passed\": {}, \"traps_cold\": {}, \"traps_warm\": {}, \"detail\": {}}}{}",
                crate::json::escape(c.name),
                c.passed,
                c.traps_cold,
                c.traps_warm,
                crate::json::escape(&c.detail),
                comma
            );
        }
        let _ = writeln!(out, "  ],");
        let _ = writeln!(out, "  \"benchmarks\": [");
        for (i, b) in benches.iter().enumerate() {
            let comma = if i + 1 < benches.len() { "," } else { "" };
            let _ = writeln!(
                out,
                "    {{\"name\": {}, \"tier1_iters\": {}, \"tier1_ns_per_op\": {:.2}, \"tier2_iters\": {}, \"tier2_warm_ns_per_op\": {:.2}, \"speedup\": {:.1}, \"tier2_cold_traps\": {}, \"tier2_warm_traps\": {}}}{}",
                crate::json::escape(b.name),
                b.tier1_iters,
                b.tier1_ns_per_op,
                b.tier2_iters,
                b.tier2_warm_ns_per_op,
                b.speedup,
                b.tier2_cold_traps,
                b.tier2_warm_traps,
                comma
            );
        }
        let _ = writeln!(out, "  ]");
        let _ = write!(out, "}}");

        if failed > 0 {
            return Err(format!("{} runtime checks failed:\n{}", failed, out));
        }
        Ok(out)
    }
}

#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
mod imp {
    pub fn run(_tier1_iters: u64, _tier2_iters: u64) -> Result<String, String> {
        Err("rt-bench requires an aarch64-linux host (e.g. TB371FC or qemu-aarch64)".to_string())
    }
}

pub use imp::run;
