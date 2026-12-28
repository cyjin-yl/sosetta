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
            pages_warmed: 0,
            sites_batch_patched: 0,
            traps_avoided: 0,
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

    /// Scan a coordinate buffer in one guest call. Bitwise equality checks
    /// signed zero too. Only the guest loop is timed, excluding verification.
    fn round_scan(
        arena: &JitArena, tier2_iters: u64, name: &'static str, vector: bool,
        input: &[u64], expected: &[u64],
    ) -> (CheckResult, BenchResult) {
        // Derive loop bounds and memory width together. Each iteration
        // post-increments both pointers by one D or Q register.
        let (op, stride) = if vector {
            ([0x3CC1_0400, 0x4E21_E800, 0x3C81_0420], 2)
        } else {
            ([0xFC40_8400, 0x1E68_4000, 0xFC00_8420], 1)
        };
        assert!(!input.is_empty() && input.len() % stride == 0);
        let count = (input.len() / stride) as u64;
        let prog = [
            op[0], op[1], op[2], // post-index load, round, post-index store
            0xF100_0442,         // subs x2, x2, #1
            0x54FF_FF81,         // b.ne back to ldr
            A64_RET,
        ];
        let scan: extern "C" fn(*const u64, *mut u64, u64) =
            unsafe { core::mem::transmute(arena.code_base) };
        let mut out = vec![0u64; input.len()];
        let mut run = || {
            out.fill(u64::MAX);
            let start = Instant::now();
            scan(input.as_ptr(), out.as_mut_ptr(), count);
            let ns = start.elapsed().as_nanos();
            (ns, out == expected)
        };
        arena.load(&prog, false, false);
        let (slow, slow_ok) = run();
        let traps = TRAPS_ILL.load(Ordering::Relaxed);
        arena.load(&prog, true, true);
        let (first, first_ok) = run();
        let cold = TRAPS_ILL.swap(0, Ordering::Relaxed);
        let scans = tier2_iters.div_ceil(count).max(1);
        let mut elapsed = 0u128;
        let mut correct = slow_ok && first_ok;
        for _ in 0..scans {
            let (ns, ok) = run();
            elapsed += ns;
            correct &= ok;
        }
        let warm = TRAPS_ILL.load(Ordering::Relaxed);
        let t1 = slow as f64 / count as f64;
        let t2 = elapsed as f64 / count as f64 / scans as f64;
        (CheckResult {
            name, passed: correct && traps == count && cold == 1 && warm == 0,
            traps_cold: cold, traps_warm: warm,
            detail: format!("exact={correct} emulated_traps={traps} cold_scan_ns={first}"),
        }, BenchResult {
            name, tier1_iters: count, tier1_ns_per_op: t1,
            tier2_iters: scans.saturating_mul(count), tier2_warm_ns_per_op: t2,
            speedup: t1 / t2.max(0.01), tier2_cold_traps: cold, tier2_warm_traps: warm,
        })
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

        // M is Rm[4] for indexed FP16 too. Lane 3 of V16 is (3,4).
        // Multiplying its -90 degree rotation by Im(1+2i) gives (8,-6).
        #[cfg(feature = "hw-fp")]
        {
            let prog = [
                0x4F00_0400, // movi v0.4s,#0
                0x3DC0_0021, // ldr q1,[x1]
                0x3DC0_0050, // ldr q16,[x2]
                0x6F70_7820, // fcmla v0.8h,v1.8h,v16.h[3],#270
                0x3D80_0000, // str q0,[x0]
                A64_RET,
            ];
            let mut out = [0; 2];
            let x = [0x4000_3c00_4000_3c00; 2];
            let y = [0, 0x4400_4200_0000_0000];
            let expected = [0xc600_4800_c600_4800; 2];
            arena.load(&prog, false, false);
            let f = arena.fn_vec_op();
            f(&mut out, &x, &y, &x);
            let emulated = out == expected && TRAPS_ILL.load(Ordering::Relaxed) == 1;
            arena.load(&prog, true, false);
            out.fill(0);
            f(&mut out, &x, &y, &x);
            let cold = TRAPS_ILL.swap(0, Ordering::Relaxed);
            let patched = out == expected;
            out.fill(0);
            f(&mut out, &x, &y, &x);
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "FCMLA_indexed_high_fp16",
                passed: emulated && patched && out == expected && cold == 1 && warm == 0,
                traps_cold: cold, traps_warm: warm,
                detail: format!("emulated={emulated} patched={patched} output={out:x?}"),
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

        // 10. FEAT_CSSC (CTZ X0, X0 in Tier 2)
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

        // Scalar CNT: check the cold retry and warm island against a native
        // reference. A dirty upper half distinguishes W and X sources.
        for (name, op, mask) in [
            ("FEAT_CSSC_cnt_x", 0xDAC0_1C00, u64::MAX),
            ("FEAT_CSSC_cnt_w", 0x5AC0_1C00, u32::MAX as u64),
        ] {
            arena.load(&[op, A64_RET], true, true);
            let f = arena.fn_u64_u64();
            let first = f(u64::MAX, 0);
            let cold = TRAPS_ILL.swap(0, Ordering::Relaxed);
            let mut correct = first == mask.count_ones() as u64;
            for i in 0..1024u64 {
                let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                correct &= f(x, 0) == (x & mask).count_ones() as u64;
            }
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name,
                passed: correct && cold == 1 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("first={first} correct={correct}"),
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
        for (name, op) in [("CTZ", 0xDAC0_1800), ("CNT", 0xDAC0_1C00)] {
            let prog = [op, A64_RET];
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
                name,
                tier1_iters,
                tier1_ns_per_op: t1_ns,
                tier2_iters,
                tier2_warm_ns_per_op: t2_ns,
                speedup: t1_ns / t2_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }

        // A complete bitmap cardinality loop. One guest call scans 32 KiB,
        // keeping per-word host dispatch out of both measurements. Include the
        // first JIT trap in a separate cold scan and verify every result.
        {
            let prog = [
                0xAA1F_03E2, // mov x2, xzr
                0xF840_8403, // ldr x3, [x0], #8
                0xDAC0_1C63, // cnt x3, x3
                0x8B03_0042, // add x2, x2, x3
                0xF100_0421, // subs x1, x1, #1
                0x54FF_FF81, // b.ne back to ldr
                0xAA02_03E0, // mov x0, x2
                A64_RET,
            ];
            let bitmap: Vec<u64> = (0..4096u64)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 32))
                .collect();
            let expected: u64 = bitmap.iter().map(|w| w.count_ones() as u64).sum();
            let count = bitmap.len() as u64;
            let f = arena.fn_u64_u64();
            let scan = || f(bitmap.as_ptr() as u64, count);
            arena.load(&prog, false, false);
            let start = Instant::now();
            let slow = scan();
            let t1_ns = start.elapsed().as_nanos() as f64 / count as f64;
            let emulated = TRAPS_ILL.load(Ordering::Relaxed);
            arena.load(&prog, true, true);
            let start = Instant::now();
            let first = scan();
            let cold_ns = start.elapsed().as_nanos();
            let cold = TRAPS_ILL.swap(0, Ordering::Relaxed);
            let scans = tier2_iters.div_ceil(count).max(1);
            let start = Instant::now();
            let mut correct = true;
            for _ in 0..scans {
                correct &= scan() == expected;
            }
            let warm_ns = start.elapsed().as_nanos() as f64 / scans as f64 / count as f64;
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            checks.push(CheckResult {
                name: "bitmap_popcount_32KiB",
                passed: correct && slow == expected && first == expected
                    && emulated == count && cold == 1 && warm == 0,
                traps_cold: cold,
                traps_warm: warm,
                detail: format!("expected={expected} tier1={slow} cold={first} warm_ok={correct} cold_scan_ns={cold_ns}"),
            });
            benches.push(BenchResult {
                name: "bitmap_popcount_per_u64",
                tier1_iters: count,
                tier1_ns_per_op: t1_ns,
                tier2_iters: scans.saturating_mul(count),
                tier2_warm_ns_per_op: warm_ns,
                speedup: t1_ns / warm_ns.max(0.01),
                tier2_cold_traps: cold,
                tier2_warm_traps: warm,
            });
        }

        // Multiply 4,096 interleaved complex f32 samples by (2 - i).
        // Both FCMLA sites must patch, including when the binary has no
        // optional hardware-FP Tier 1 implementation.
        {
            let prog = [
                0x3DC0_0062, // ldr q2,[x3]
                0x3CC1_0401, // ldr q1,[x0],#16
                0x4F00_0400, // movi v0.4s,#0
                0x6E82_C420, // fcmla v0.4s,v1.4s,v2.4s,#0
                0x6E82_CC20, // fcmla v0.4s,v1.4s,v2.4s,#90
                0x3C81_0420, // str q0,[x1],#16
                0xF100_0442, // subs x2,x2,#1
                0x54FF_FF41, // b.ne back to input load
                A64_RET,
            ];
            let gain = [2.0f32, -1.0, 2.0, -1.0];
            let input: Vec<_> = (0..8192).map(|i| (i - 4096) as f32 / 16.0).collect();
            let expected: Vec<_> = input.chunks_exact(2)
                .flat_map(|x| [x[0] * 2.0 + x[1], x[1] * 2.0 - x[0]])
                .map(f32::to_bits).collect();
            let mut out = vec![0u32; input.len()];
            let f: extern "C" fn(*const f32, *mut u32, u64, *const f32) =
                unsafe { core::mem::transmute(arena.code_base) };
            let count = (input.len() / 4) as u64;
            let mut run = || {
                out.fill(u32::MAX);
                let start = Instant::now();
                f(input.as_ptr(), out.as_mut_ptr(), count, gain.as_ptr());
                (start.elapsed().as_nanos(), out == expected)
            };
            let name = "FCMLA_complex_gain_4S";
            #[cfg(feature = "hw-fp")]
            let slow = {
                arena.load(&prog, false, false);
                let (ns, ok) = run();
                (ns, ok && TRAPS_ILL.load(Ordering::Relaxed) == count * 2)
            };
            arena.load(&prog, true, false);
            let (first, mut exact) = run();
            let cold = TRAPS_ILL.swap(0, Ordering::Relaxed);
            let scans = tier2_iters.div_ceil(2 * count).max(1).min(u64::MAX / (2 * count));
            let mut time = 0u128;
            for _ in 0..scans {
                let (ns, ok) = run();
                exact &= ok;
                time += ns;
            }
            let warm = TRAPS_ILL.load(Ordering::Relaxed);
            let fast_ns = time as f64 / (2 * count * scans) as f64;
            #[cfg(feature = "hw-fp")]
            {
                exact &= slow.1;
                let t1 = slow.0 as f64 / (2 * count) as f64;
                benches.push(BenchResult {
                    name, tier1_iters: 2 * count, tier1_ns_per_op: t1,
                    tier2_iters: 2 * count * scans, tier2_warm_ns_per_op: fast_ns,
                    speedup: t1 / fast_ns.max(0.01), tier2_cold_traps: cold, tier2_warm_traps: warm,
                });
            }
            checks.push(CheckResult {
                name, passed: exact && cold == 2 && warm == 0,
                traps_cold: cold, traps_warm: warm,
                detail: format!("exact={exact} cold_scan_ns={first} warm_ns_per_sample={fast_ns:.2}"),
            });
        }

        // 32 KiB of signed, fractional coordinates. Include negative zero.
        let coords: Vec<_> = (0..4096).map(|i| ((i - 2048) as f64 / 8.0).to_bits()).collect();
        let rounded: Vec<_> = coords.iter().map(|&x| f64::from_bits(x).trunc().to_bits()).collect();
        let (check, bench) = round_scan(&arena, tier2_iters, "FRINT32Z_D",
            false, &coords, &rounded);
        checks.push(check);
        benches.push(bench);

        // Packed f32 coordinates use the same 32 KiB span, four per vector.
        let packed = |round: bool| -> Vec<u64> {
            let lane = |i: i32| {
                let x = (i - 4096) as f32 / 8.0;
                u64::from(if round { x.trunc() } else { x }.to_bits())
            };
            (0..4096).map(|i| lane(i * 2) | lane(i * 2 + 1) << 32).collect()
        };
        let (check, bench) = round_scan(&arena, tier2_iters, "FRINT32Z_4S",
            true, &packed(false), &packed(true));
        checks.push(check);
        benches.push(bench);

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
        let _ = writeln!(out, "  ],");
        let _ = write!(out, "  \"v060_benchmarks\": ");
        let _ = writeln!(out, "{}", super::v060_bench::run_json(tier1_iters, tier2_iters)?);
        let _ = write!(out, "}}");

        if failed > 0 {
            return Err(format!("{} runtime checks failed:\n{}", failed, out));
        }
        Ok(out)
    }
}

#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
mod imp {
    pub fn run(tier1_iters: u64, tier2_iters: u64) -> Result<String, String> {
        let bench = super::v060_bench::run_json(tier1_iters, tier2_iters)?;
        Ok(format!(
            "{{\n  \"mode\": \"portable_host\",\n  \"arch\": \"{}\",\n  \"v060_benchmarks\": {}\n}}",
            std::env::consts::ARCH,
            bench
        ))
    }
}

pub use imp::run;

/// Portable v0.6.0 runtime microbenchmarks (runs identically on x86_64 and AArch64):
///   1. Cold-start 4 KiB page-warmup benchmark: 1-by-1 lazy JIT vs `jit::warmup_page`
///   2. Tier-1 trap dispatch microbenchmark: 800B full `emulate` vs 272B `emulate_int_only`
///   3. Pre-warmed shared helper table vs unprimed pool cold-start page warmup
mod v060_bench {
    use core::ffi::c_void;
    use core::hint::black_box;
    use sosetta_rt::emulate::{
        self, SosettaRtIntState, SosettaRtOps, SosettaRtState, FEAT_ALL, RT_HANDLED,
    };
    use sosetta_rt::jit::{
        self, HelperEntry, SosettaJitPool, SosettaJitStats, SosettaJitWarmupStats, HELPER_SLOTS,
        JIT_PATCHED,
    };
    use std::fmt::Write as _;
    use std::time::Instant;

    #[repr(align(4096))]
    struct AlignedPage([u32; 1024]);

    #[repr(align(16))]
    struct PoolBuf([u8; 65536]);

    struct BenchPageCtx {
        base_va: u64,
        words: AlignedPage,
        flushes: u64,
    }

    unsafe extern "C" fn page_read(
        ctx: *mut c_void,
        addr: u64,
        dst: *mut u8,
        size: usize,
        _: i32,
    ) -> i32 {
        let p = &*(ctx as *const BenchPageCtx);
        if addr < p.base_va || (addr - p.base_va) as usize + size > 4096 {
            return -1;
        }
        let src = (p.words.0.as_ptr() as *const u8).add((addr - p.base_va) as usize);
        core::ptr::copy_nonoverlapping(src, dst, size);
        0
    }

    unsafe extern "C" fn page_write(
        ctx: *mut c_void,
        addr: u64,
        src: *const u8,
        size: usize,
        _: i32,
    ) -> i32 {
        let p = &mut *(ctx as *mut BenchPageCtx);
        if addr < p.base_va || (addr - p.base_va) as usize + size > 4096 {
            return -1;
        }
        let dst = (p.words.0.as_mut_ptr() as *mut u8).add((addr - p.base_va) as usize);
        core::ptr::copy_nonoverlapping(src, dst, size);
        0
    }

    unsafe extern "C" fn page_flush(ctx: *mut c_void, _start: u64, _len: usize) {
        let p = &mut *(ctx as *mut BenchPageCtx);
        p.flushes += 1;
    }

    struct MemCtx {
        buf: [u8; 256],
        base: u64,
    }

    unsafe extern "C" fn mem_read(
        ctx: *mut c_void,
        addr: u64,
        dst: *mut u8,
        size: usize,
        _: i32,
    ) -> i32 {
        let m = &*(ctx as *const MemCtx);
        if addr < m.base || (addr - m.base) as usize + size > m.buf.len() {
            return -1;
        }
        core::ptr::copy_nonoverlapping(m.buf.as_ptr().add((addr - m.base) as usize), dst, size);
        0
    }

    unsafe extern "C" fn mem_write(
        ctx: *mut c_void,
        addr: u64,
        src: *const u8,
        size: usize,
        _: i32,
    ) -> i32 {
        let m = &mut *(ctx as *mut MemCtx);
        if addr < m.base || (addr - m.base) as usize + size > m.buf.len() {
            return -1;
        }
        core::ptr::copy_nonoverlapping(src, m.buf.as_mut_ptr().add((addr - m.base) as usize), size);
        0
    }

    unsafe extern "C" fn mock_cntvct(_ctx: *mut c_void) -> u64 {
        0x0123_4567_89AB_CDEF
    }

    fn empty_pool() -> SosettaJitPool {
        SosettaJitPool {
            base: core::ptr::null_mut(),
            capacity: 0,
            used: 0,
            code_lo: 0,
            code_hi: 0,
            share_helpers: 0,
            helpers: [HelperEntry::default(); HELPER_SLOTS],
            stats: SosettaJitStats::default(),
        }
    }

    fn build_mixed_4k_page() -> ([u32; 1024], [usize; 32]) {
        const FOREIGN_MIX: [u32; 12] = [
            0x1E7E_0000, // fjcvtzs w0, d0 (shared)
            0xD500_401F, // cfinv (shared)
            0xD500_405F, // axflag (shared)
            0xD500_403F, // xaflag (shared)
            0xDAC0_1800, // ctz x0, x0 (island)
            0xDAC0_2020, // abs x0, x1 (island)
            0x9AC1_6000, // smax x0, x0, x1 (shared)
            0x9AC1_6800, // smin x0, x0, x1 (shared)
            0xD940_0000, // ldapur x0, [x0, #0] (inline)
            0xD53B_E0C0, // mrs x0, cntvctss_el0 (island)
            0xD503_30FF, // sb (island)
            0xCE02_0C20, // eor3 v0, v1, v2, v3 (island)
        ];
        let mut page = [0xD503_201Fu32; 1024]; // NOP
        let mut offsets = [0usize; 32];
        for i in 0..32 {
            let slot = 8 + i * 28;
            page[slot] = FOREIGN_MIX[i % FOREIGN_MIX.len()];
            offsets[i] = slot;
        }
        // Plant 2 exclusive-guarded sites (must be skipped by both paths)
        page[940] = 0xC85F_7C20; // ldxr x0, [x1]
        page[941] = 0x1E7E_0000; // guarded fjcvtzs
        page[942] = 0xC802_7C20; // stxr w2, x0, [x1]
        page[980] = 0xC87F_0820; // ldxp x0, x2, [x1]
        page[981] = 0x9AC1_6000; // guarded smax
        page[982] = 0xC823_0820; // stxp w3, x0, x2, [x1]
        page[1023] = 0xD65F_03C0; // ret
        (page, offsets)
    }

    fn build_shared_heavy_4k_page() -> [u32; 1024] {
        const SHARED_WORDS: [u32; 12] = [
            0x1E7E_0000, // fjcvtzs w0, d0
            0x1E7E_0001, // fjcvtzs w1, d0
            0x1E7E_0008, // fjcvtzs w8, d0
            0xD500_401F, // cfinv
            0xD500_405F, // axflag
            0xD500_403F, // xaflag
            0x3A00_080D, // setf8 w0
            0x3A00_480D, // setf16 w0
            0x9AC1_6000, // smax x0, x0, x1
            0x9AC1_6800, // smin x0, x0, x1
            0x9AC1_6400, // umax x0, x0, x1
            0x9AC1_6C00, // umin x0, x0, x1
        ];
        let mut page = [0xD503_201Fu32; 1024];
        for i in 0..24 {
            page[16 + i * 40] = SHARED_WORDS[i % SHARED_WORDS.len()];
        }
        page[1023] = 0xD65F_03C0; // ret
        page
    }

    #[repr(C, align(16))]
    struct ThreadSaveArea {
        x: [u64; 31],
        sp: u64,
        pc: u64,
        pstate: u32,
        fpcr: u32,
        fpsr: u32,
        virt_pstate: u32,
        v: [[u8; 16]; 32],
    }

    pub fn run_json(tier1_iters: u64, tier2_iters: u64) -> Result<String, String> {
        let page_iters = (tier1_iters / 4).clamp(100, 1000);
        let dispatch_iters = tier2_iters.clamp(50_000, 500_000);

        // --- Benchmark 1: 1-by-1 Lazy JIT vs Page-Batch Warmup JIT ---
        let (template, site_offsets) = build_mixed_4k_page();
        let mut pool_buf = Box::new(PoolBuf([0u8; 65536]));
        let pool_ptr = pool_buf.0.as_mut_ptr();
        let sim_base = ((pool_ptr as usize as u64).wrapping_add(0x4_0000)) & !0xFFF;

        let mut ctx = Box::new(BenchPageCtx {
            base_va: sim_base,
            words: AlignedPage(template),
            flushes: 0,
        });
        let ops = SosettaRtOps {
            ctx: ctx.as_mut() as *mut BenchPageCtx as *mut c_void,
            read_mem: Some(page_read),
            write_mem: Some(page_write),
            flush_icache: Some(page_flush),
            ..SosettaRtOps::default()
        };
        let mut pool = empty_pool();

        let mut lazy_traps = 0u64;
        let mut lazy_flushes = 0u64;
        let t_lazy = Instant::now();
        for _ in 0..page_iters {
            ctx.words.0 = template;
            ctx.flushes = 0;
            pool.init(pool_ptr, pool_buf.0.len(), sim_base, sim_base + 4096, true);
            for &slot in &site_offsets {
                let mut st = SosettaRtState::default();
                st.pc = sim_base + (slot as u64) * 4;
                let rc = jit::handle_sigill(Some(&mut pool), &mut st, Some(&ops), FEAT_ALL);
                if rc != JIT_PATCHED {
                    return Err(format!("lazy 1-by-1 failed at slot {slot}: rc={rc}"));
                }
            }
            lazy_traps = pool.stats.traps_total;
            lazy_flushes = ctx.flushes;
        }
        let lazy_ns_per_page = t_lazy.elapsed().as_nanos() as f64 / (page_iters as f64);

        let mut batch_flushes = 0u64;
        let mut batch_ws = SosettaJitWarmupStats::default();
        let mut batch_traps_avoided = 0u64;
        let fault_va = sim_base + (site_offsets[0] as u64) * 4;
        let t_batch = Instant::now();
        for _ in 0..page_iters {
            ctx.words.0 = template;
            ctx.flushes = 0;
            pool.init(pool_ptr, pool_buf.0.len(), sim_base, sim_base + 4096, true);
            let mut ws = SosettaJitWarmupStats::default();
            let rc = jit::warmup_page(&mut pool, sim_base, 4096, fault_va, Some(&ops), Some(&mut ws));
            if rc != JIT_PATCHED || ws.sites_patched != 32 || ws.sites_skipped_exclusive != 2 {
                return Err(format!(
                    "warmup_page mismatch: rc={rc} patched={} skipped_excl={}",
                    ws.sites_patched, ws.sites_skipped_exclusive
                ));
            }
            batch_flushes = ctx.flushes;
            batch_ws = ws;
            batch_traps_avoided = pool.stats.traps_avoided;
        }
        let batch_ns_per_page = t_batch.elapsed().as_nanos() as f64 / (page_iters as f64);
        let trap_reduction = lazy_traps as f64 / 1.0;
        let flush_reduction = lazy_flushes as f64 / (batch_flushes.max(1) as f64);

        // --- Benchmark 2: Tier-1 Trap Dispatch (800B full `emulate` vs 272B `emulate_int_only`) ---
        const INT_WORKLOAD: [u32; 8] = [
            0xD940_0000 | (0x1FB << 12) | (2 << 5) | 3, // ldapur x3, [x2, #-5]
            0xD500_401F,                                // cfinv
            0xD500_405F,                                // axflag
            0xD503_30FF,                                // sb
            0xD53B_E0C6,                                // mrs x6, cntvctss_el0
            0xDAC0_1888,                                // ctz x8, x4
            0xDAC0_208A,                                // abs x10, x4
            0x9AC1_608B,                                // smax x11, x4, x1
        ];
        let mut mem = MemCtx { buf: [0x5Au8; 256], base: 0x1000 };
        let mem_ops = SosettaRtOps {
            ctx: &mut mem as *mut MemCtx as *mut c_void,
            read_mem: Some(mem_read),
            write_mem: Some(mem_write),
            read_cntvct: Some(mock_cntvct),
            read_cntpct: Some(mock_cntvct),
            ..SosettaRtOps::default()
        };

        let mut thread_full = Box::new(ThreadSaveArea {
            x: [0u64; 31],
            sp: 0x1080,
            pc: 0x4000,
            pstate: 0x4000_0000,
            fpcr: 0,
            fpsr: 0,
            virt_pstate: 0,
            v: [[0xA5u8; 16]; 32],
        });
        thread_full.x[1] = 0x1122_3344_5566_7788;
        thread_full.x[2] = 0x1040;
        thread_full.x[4] = (-42i64) as u64;
        let mut thread_int = Box::new(ThreadSaveArea {
            x: thread_full.x,
            sp: thread_full.sp,
            pc: thread_full.pc,
            pstate: thread_full.pstate,
            fpcr: thread_full.fpcr,
            fpsr: thread_full.fpsr,
            virt_pstate: thread_full.virt_pstate,
            v: thread_full.v,
        });

        for &w in &INT_WORKLOAD {
            let mut st = SosettaRtState {
                x: thread_full.x,
                sp: thread_full.sp,
                pc: thread_full.pc,
                nzcv: thread_full.pstate & 0xF000_0000,
                fpcr: thread_full.fpcr,
                fpsr: thread_full.fpsr,
                virt_pstate: thread_full.virt_pstate,
                v: emulate::AlignedVRegs(thread_full.v),
            };
            let mut ist = SosettaRtIntState {
                x: thread_int.x,
                sp: thread_int.sp,
                pc: thread_int.pc,
                pstate: thread_int.pstate,
                virt_pstate: thread_int.virt_pstate,
            };
            if emulate::emulate(&mut st, w, Some(&mem_ops), FEAT_ALL) != RT_HANDLED
                || emulate::emulate_int_only(&mut ist, w, Some(&mem_ops), FEAT_ALL) != RT_HANDLED
                || st.x != ist.x
                || st.pc != ist.pc
                || (st.nzcv & 0xF000_0000) != (ist.pstate & 0xF000_0000)
                || st.virt_pstate != ist.virt_pstate
            {
                return Err(format!("emulate_int_only parity check failed for {w:#010x}"));
            }
            thread_full.x = st.x;
            thread_full.pc = st.pc;
            thread_full.pstate = st.nzcv;
            thread_full.virt_pstate = st.virt_pstate;
            thread_int.x = ist.x;
            thread_int.pc = ist.pc;
            thread_int.pstate = ist.pstate;
            thread_int.virt_pstate = ist.virt_pstate;
        }

        let t_full = Instant::now();
        for i in 0..dispatch_iters {
            let w = INT_WORKLOAD[(i as usize) & 7];
            let tf = black_box(thread_full.as_mut());
            let mut st = SosettaRtState {
                x: tf.x,
                sp: tf.sp,
                pc: tf.pc,
                nzcv: tf.pstate & 0xF000_0000,
                fpcr: tf.fpcr,
                fpsr: tf.fpsr,
                virt_pstate: tf.virt_pstate,
                v: emulate::AlignedVRegs(tf.v),
            };
            let rc = emulate::emulate(black_box(&mut st), w, Some(&mem_ops), FEAT_ALL);
            black_box(rc);
            tf.x = st.x;
            tf.sp = st.sp;
            tf.pc = st.pc;
            tf.pstate = (tf.pstate & 0x0FFF_FFFF) | (st.nzcv & 0xF000_0000);
            tf.fpcr = st.fpcr;
            tf.fpsr = st.fpsr;
            tf.virt_pstate = st.virt_pstate;
            tf.v = st.v.0;
        }
        let full_ns_per_op = t_full.elapsed().as_nanos() as f64 / (dispatch_iters as f64);

        let t_int = Instant::now();
        for i in 0..dispatch_iters {
            let w = INT_WORKLOAD[(i as usize) & 7];
            let ti = black_box(thread_int.as_mut());
            let mut ist = SosettaRtIntState {
                x: ti.x,
                sp: ti.sp,
                pc: ti.pc,
                pstate: ti.pstate,
                virt_pstate: ti.virt_pstate,
            };
            let rc = emulate::emulate_int_only(black_box(&mut ist), w, Some(&mem_ops), FEAT_ALL);
            black_box(rc);
            ti.x = ist.x;
            ti.sp = ist.sp;
            ti.pc = ist.pc;
            ti.pstate = ist.pstate;
            ti.virt_pstate = ist.virt_pstate;
        }
        let int_ns_per_op = t_int.elapsed().as_nanos() as f64 / (dispatch_iters as f64);
        let full_mops = 1000.0 / full_ns_per_op.max(0.01);
        let int_mops = 1000.0 / int_ns_per_op.max(0.01);
        let int_speedup = full_ns_per_op / int_ns_per_op.max(0.01);

        // --- Benchmark 3: Pre-Warmed Shared Helpers vs Unprimed Pool Cold Start ---
        let shared_template = build_shared_heavy_4k_page();
        let shared_fault_va = sim_base + 16 * 4;

        let mut unprimed_helpers = 0u32;
        let mut unprimed_pool_bytes = 0usize;
        let t_unprimed = Instant::now();
        for _ in 0..page_iters {
            ctx.words.0 = shared_template;
            ctx.flushes = 0;
            pool.init(pool_ptr, pool_buf.0.len(), sim_base, sim_base + 4096, true);
            let mut ws = SosettaJitWarmupStats::default();
            let rc = jit::warmup_page(&mut pool, sim_base, 4096, shared_fault_va, Some(&ops), Some(&mut ws));
            if rc != JIT_PATCHED || ws.sites_patched != 24 {
                return Err(format!("unprimed warmup failed: rc={rc} patched={}", ws.sites_patched));
            }
            unprimed_helpers = ws.helpers_emitted;
            unprimed_pool_bytes = pool.used;
        }
        let unprimed_ns = t_unprimed.elapsed().as_nanos() as f64 / (page_iters as f64);

        pool.init(pool_ptr, pool_buf.0.len(), sim_base, sim_base + 4096, true);
        let prewarm_count = jit::prewarm_helpers(&mut pool, Some(&ops));
        let prewarm_base_used = pool.used;
        let primed_helpers = pool.helpers;

        let mut prewarmed_helpers = 0u32;
        let mut prewarmed_pool_bytes = 0usize;
        let t_prewarmed = Instant::now();
        for _ in 0..page_iters {
            ctx.words.0 = shared_template;
            ctx.flushes = 0;
            pool.used = prewarm_base_used;
            pool.helpers = primed_helpers;
            pool.stats = SosettaJitStats::default();
            let mut ws = SosettaJitWarmupStats::default();
            let rc = jit::warmup_page(&mut pool, sim_base, 4096, shared_fault_va, Some(&ops), Some(&mut ws));
            if rc != JIT_PATCHED || ws.sites_patched != 24 {
                return Err(format!("prewarmed warmup failed: rc={rc} patched={}", ws.sites_patched));
            }
            prewarmed_helpers = ws.helpers_emitted;
            prewarmed_pool_bytes = pool.used - prewarm_base_used;
        }
        let prewarmed_ns = t_prewarmed.elapsed().as_nanos() as f64 / (page_iters as f64);
        let prewarm_speedup = unprimed_ns / prewarmed_ns.max(0.01);
        let pool_bytes_saved = unprimed_pool_bytes.saturating_sub(prewarmed_pool_bytes);

        let mut out = String::new();
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "    \"page_warmup\": {{");
        let _ = writeln!(out, "      \"page_size_bytes\": 4096,");
        let _ = writeln!(out, "      \"foreign_sites\": {},", batch_ws.sites_patched);
        let _ = writeln!(out, "      \"exclusive_guarded_sites\": {},", batch_ws.sites_skipped_exclusive);
        let _ = writeln!(out, "      \"iters\": {},", page_iters);
        let _ = writeln!(out, "      \"lazy_1by1_traps\": {},", lazy_traps);
        let _ = writeln!(out, "      \"lazy_1by1_icache_flushes\": {},", lazy_flushes);
        let _ = writeln!(out, "      \"lazy_1by1_ns_per_page\": {:.1},", lazy_ns_per_page);
        let _ = writeln!(out, "      \"batch_warmup_traps\": 1,");
        let _ = writeln!(out, "      \"batch_warmup_icache_flushes\": {},", batch_flushes);
        let _ = writeln!(out, "      \"batch_warmup_ns_per_page\": {:.1},", batch_ns_per_page);
        let _ = writeln!(out, "      \"traps_avoided\": {},", batch_traps_avoided);
        let _ = writeln!(out, "      \"trap_reduction_ratio\": {:.1},", trap_reduction);
        let _ = writeln!(out, "      \"icache_flush_reduction_ratio\": {:.1},", flush_reduction);
        let _ = writeln!(out, "      \"latency_ratio\": {:.2}", lazy_ns_per_page / batch_ns_per_page.max(0.01));
        let _ = writeln!(out, "    }},");
        let _ = writeln!(out, "    \"tier1_int_fast_path\": {{");
        let _ = writeln!(out, "      \"iters\": {},", dispatch_iters);
        let _ = writeln!(out, "      \"full_state_bytes\": {},", core::mem::size_of::<SosettaRtState>());
        let _ = writeln!(out, "      \"int_state_bytes\": {},", core::mem::size_of::<SosettaRtIntState>());
        let _ = writeln!(out, "      \"full_emulate_ns_per_op\": {:.2},", full_ns_per_op);
        let _ = writeln!(out, "      \"int_only_ns_per_op\": {:.2},", int_ns_per_op);
        let _ = writeln!(out, "      \"full_mops_per_sec\": {:.2},", full_mops);
        let _ = writeln!(out, "      \"int_only_mops_per_sec\": {:.2},", int_mops);
        let _ = writeln!(out, "      \"throughput_speedup\": {:.2},", int_speedup);
        let _ = writeln!(out, "      \"bit_exact_verified\": true");
        let _ = writeln!(out, "    }},");
        let _ = writeln!(out, "    \"prewarm_helpers_cold_start\": {{");
        let _ = writeln!(out, "      \"iters\": {},", page_iters);
        let _ = writeln!(out, "      \"shared_sites_per_page\": 24,");
        let _ = writeln!(out, "      \"prewarm_helpers_emitted\": {},", prewarm_count);
        let _ = writeln!(out, "      \"prewarm_table_bytes\": {},", prewarm_base_used);
        let _ = writeln!(out, "      \"unprimed_ns_per_page\": {:.1},", unprimed_ns);
        let _ = writeln!(out, "      \"unprimed_helpers_emitted_per_page\": {},", unprimed_helpers);
        let _ = writeln!(out, "      \"unprimed_pool_bytes_per_page\": {},", unprimed_pool_bytes);
        let _ = writeln!(out, "      \"prewarmed_ns_per_page\": {:.1},", prewarmed_ns);
        let _ = writeln!(out, "      \"prewarmed_helpers_emitted_per_page\": {},", prewarmed_helpers);
        let _ = writeln!(out, "      \"prewarmed_pool_bytes_per_page\": {},", prewarmed_pool_bytes);
        let _ = writeln!(out, "      \"cold_start_speedup\": {:.2},", prewarm_speedup);
        let _ = writeln!(out, "      \"pool_bytes_saved_per_page\": {}", pool_bytes_saved);
        let _ = writeln!(out, "    }}");
        let _ = write!(out, "  }}");
        Ok(out)
    }
}
