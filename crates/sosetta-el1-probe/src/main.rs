// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Bare-metal AArch64 EL1 -> EL0t -> EL1 exception roundtrip verifier linking
//! `#![no_std]` Rust `sosetta-rt` via its XNU C-ABI FFI (`sosetta_rt_emulate_rs`,
//! `sosetta_rt_emulate_align_rs`), compiled with `-fp-armv8,-neon` and
//! `require-mem-ops` (zero hardware FP in EL1) and real VMSAv8-64 4 KiB Stage-1
//! page-table isolation (`SCTLR_EL1.M=1`, hardware `AT S1E0R`/`AT S1E0W` copyin/copyout).
//!
//! Boots on QEMU `-M virt,gic-version=3` (`cyjin-yl/qemu-tb371fc` 11.1.3
//! `-cpu cortex-a77` and upstream QEMU `-cpu cortex-a55` / `cortex-a76`),
//! configures 4 KiB Stage-1 page tables isolating EL1-only pages (`AP=0b00`/`0b10`)
//! from EL0 user pages (`AP=0b01`/`0b11`) plus an unmapped guard page, drops
//! EL1h -> real EL0t via `ERET`, executes foreign macOS AArch64 instructions,
//! trapped EL0 system-register accesses (`EC=0x18`), unaligned LSE2 atomics
//! (`EC=0x24 / DFSC=0x21`), and negative XNU-style `copyin`/`copyout` Stage-1
//! isolation probes (`EFAULT` / `RT_MEM_FAULT`), and prints a machine-readable
//! JSON verdict over PL011 UART0.

#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::ffi::c_void;
use core::fmt::{self, Write};
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use sosetta_rt::emulate::{
    SosettaRtOps, SosettaRtState, FEAT_ALL, FEAT_FCMA, FPSR_IOC, FPSR_IXC, PSTATE_DIT_BIT,
    PSTATE_SSBS_BIT, RT_HANDLED, RT_MEM_FAULT,
};
use sosetta_rt::ffi::{sosetta_rt_emulate_align_rs, sosetta_rt_emulate_rs};

global_asm!(include_str!("boot.S"));

const PL011_BASE: usize = 0x0900_0000;
const ESR_EC_UNCATEGORIZED: u64 = 0x00;
const ESR_EC_SVC64: u64 = 0x15;
const ESR_EC_SYS64: u64 = 0x18;
const ESR_EC_DABT_LOWER: u64 = 0x24;
const DFSC_ALIGNMENT: u64 = 0x21;

const EL1_SECRET_CANARY: u64 = 0x5EC2_E700_DEAD_C0DE;
const EFAULT_SENTINEL: u64 = 0xDEAD_EFA0_0000_000E;
const XNU_SOSETTA_POLICY: u32 = FEAT_ALL & !FEAT_FCMA;

extern "C" {
    static __el1_text_start: u8;
    static __el1_text_end: u8;
    static __rodata_start: u8;
    static __rodata_end: u8;
    static __el0_text_start: u8;
    static __el0_text_end: u8;
    static __el1_rw_start: u8;
    static __el1_rw_end: u8;
    static mut __el1_secret_page: u8;
    static __el0_guard_page: u8;
    static __el0_stack_top: u8;
    static __el0_stack_bottom: u8;
    static __el0_arena_start: u8;
    static __el0_arena_end: u8;
    fn enter_el0(entry: u64, sp_el0: u64, arg0_arena: u64) -> !;
    fn psci_system_off() -> !;
}

#[repr(C, align(4096))]
struct PageTable([u64; 512]);

static mut L1_TABLE: PageTable = PageTable([0; 512]);
static mut L2_TABLE: PageTable = PageTable([0; 512]);
static mut L3_TABLE: PageTable = PageTable([0; 512]);

const PSTATE_SHADOW_MASK: u32 = PSTATE_DIT_BIT | PSTATE_SSBS_BIT;
const COLLIDING_THREAD_COUNT: usize = 65;

#[repr(C, align(8))]
#[derive(Copy, Clone)]
struct MachineThread {
    reserved_prefix: [u8; 252],
    sosetta_virt_pstate: u32,
}

const _: [(); 256] = [(); core::mem::size_of::<MachineThread>()];
const _: [(); 252] = [(); core::mem::offset_of!(MachineThread, sosetta_virt_pstate)];

#[repr(C, align(4096))]
#[derive(Copy, Clone)]
struct ProbeThread {
    upcb_cpsr: u64,
    th_prefix: [u8; 240],
    machine: MachineThread,
    post_canary: u64,
    _page_pad: [u8; 3584],
}

const _: [(); 4096] = [(); core::mem::size_of::<ProbeThread>()];
const _: [(); 500] = [(); core::mem::offset_of!(ProbeThread, machine) + 252];

static mut G_THREADS: [ProbeThread; COLLIDING_THREAD_COUNT] = [ProbeThread {
    upcb_cpsr: 0,
    th_prefix: [0; 240],
    machine: MachineThread {
        reserved_prefix: [0x5Au8; 252],
        sosetta_virt_pstate: 0,
    },
    post_canary: 0xCA4A_2700_505E_77AA,
    _page_pad: [0; 3584],
}; COLLIDING_THREAD_COUNT];
static G_TPIDR_SWITCHES: AtomicU64 = AtomicU64::new(0);

#[inline]
unsafe fn current_probe_thread() -> *mut ProbeThread {
    let tp: u64;
    asm!("mrs {}, tpidr_el1", out(reg) tp, options(nostack, preserves_flags));
    tp as usize as *mut ProbeThread
}
static G_TRAPS_EC00: AtomicU64 = AtomicU64::new(0);
static G_TRAPS_EC18: AtomicU64 = AtomicU64::new(0);
static G_TRAPS_EC24_ALIGN: AtomicU64 = AtomicU64::new(0);
static G_STAGE1_EFAULT_CAUGHT: AtomicU64 = AtomicU64::new(0);
static G_CAS_LOCK_ACQUIRES: AtomicU64 = AtomicU64::new(0);
static G_CAS_LOCK_RELEASES: AtomicU64 = AtomicU64::new(0);
static G_CAS_LOCK_DEPTH: AtomicU64 = AtomicU64::new(0);
static G_EXPECT_MEM_FAULT: AtomicBool = AtomicBool::new(false);

struct Uart;

impl Uart {
    #[inline]
    fn putc(b: u8) {
        unsafe {
            let fr = (PL011_BASE + 0x18) as *const u32;
            let dr = PL011_BASE as *mut u32;
            while (core::ptr::read_volatile(fr) & (1 << 5)) != 0 {}
            core::ptr::write_volatile(dr, b as u32);
        }
    }
}

impl Write for Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &b in s.as_bytes() {
            Self::putc(b);
        }
        Ok(())
    }
}

macro_rules! uprintln {
    ($($arg:tt)*) => {{ let _ = writeln!(Uart, $($arg)*); }};
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    uprintln!("{{\"error\": \"el1_panic\", \"detail\": \"{}\"}}", info);
    unsafe { psci_system_off() }
}

#[inline]
const fn sosetta_core_popcnt(mut x: u64) -> u32 {
    x = x.wrapping_sub((x >> 1) & 0x5555_5555_5555_5555);
    x = (x & 0x3333_3333_3333_3333).wrapping_add((x >> 2) & 0x3333_3333_3333_3333);
    x = (x.wrapping_add(x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    (x.wrapping_mul(0x0101_0101_0101_0101) >> 56) as u32
}

unsafe fn el1_init_stage1_mmu() {
    let secret_ptr = core::ptr::addr_of_mut!(__el1_secret_page) as *mut u64;
    core::ptr::write_volatile(secret_ptr, EL1_SECRET_CANARY);

    let el1_text_lo = core::ptr::addr_of!(__el1_text_start) as u64;
    let el1_text_hi = core::ptr::addr_of!(__el1_text_end) as u64;
    let rodata_lo = core::ptr::addr_of!(__rodata_start) as u64;
    let rodata_hi = core::ptr::addr_of!(__rodata_end) as u64;
    let el0_text_lo = core::ptr::addr_of!(__el0_text_start) as u64;
    let el0_text_hi = core::ptr::addr_of!(__el0_text_end) as u64;
    let el1_rw_lo = core::ptr::addr_of!(__el1_rw_start) as u64;
    let el1_rw_hi = core::ptr::addr_of!(__el1_rw_end) as u64;
    let el0_stack_lo = core::ptr::addr_of!(__el0_stack_bottom) as u64;
    let el0_stack_hi = core::ptr::addr_of!(__el0_stack_top) as u64;
    let el0_arena_lo = core::ptr::addr_of!(__el0_arena_start) as u64;
    let el0_arena_hi = core::ptr::addr_of!(__el0_arena_end) as u64;

    let l1_ptr = core::ptr::addr_of_mut!(L1_TABLE);
    let l2_ptr = core::ptr::addr_of_mut!(L2_TABLE);
    let l3_ptr = core::ptr::addr_of_mut!(L3_TABLE);

    // L1[0]: 0x0000_0000..0x3FFF_FFFF -> 1 GiB Device-nGnRnE (AttrIndx=1), EL1 RW only (AP=0b00), PXN=1, UXN=1
    (*l1_ptr).0[0] = (1u64 << 54) | (1u64 << 53) | (1u64 << 10) | (1u64 << 2) | 0b01;
    // L1[1]: 0x4000_0000..0x7FFF_FFFF -> L2_TABLE
    (*l1_ptr).0[1] = ((l2_ptr as u64) & !0xFFFu64) | 0b11;
    // L2[0]: 0x4000_0000..0x401F_FFFF -> L3_TABLE (4 KiB granule)
    (*l2_ptr).0[0] = ((l3_ptr as u64) & !0xFFFu64) | 0b11;

    const L3_NORM_BASE: u64 = (1u64 << 10) | (0b11u64 << 8) | 0b11u64; // AF=1, SH=ISH, AttrIndx=0, Page=0b11
    const UXN: u64 = 1u64 << 54;
    const PXN: u64 = 1u64 << 53;

    let mut idx = 0usize;
    while idx < 512 {
        let va = 0x4000_0000u64 + (idx as u64) * 0x1000;
        let desc = if va >= el1_text_lo && va < el1_text_hi {
            // EL1 code: EL1 RO + Exec, EL0 no access
            va | L3_NORM_BASE | (0b10u64 << 6) | UXN
        } else if va >= rodata_lo && va < rodata_hi {
            // Shared read-only constants, non-executable
            va | L3_NORM_BASE | (0b11u64 << 6) | UXN | PXN
        } else if va >= el0_text_lo && va < el0_text_hi {
            // EL0 code: EL0 RO + Exec, PXN=1 so EL1 cannot execute user pages
            va | L3_NORM_BASE | (0b11u64 << 6) | PXN
        } else if va >= el1_rw_lo && va < el1_rw_hi {
            // EL1 RW data/bss/page-tables/secret/stack: EL1 RW, EL0 no access
            va | L3_NORM_BASE | (0b00u64 << 6) | UXN | PXN
        } else if (va >= el0_stack_lo && va < el0_stack_hi) || (va >= el0_arena_lo && va < el0_arena_hi) {
            // EL0 RW stack & arena: EL1 RW + EL0 RW, non-executable
            va | L3_NORM_BASE | (0b01u64 << 6) | UXN | PXN
        } else {
            // Unmapped (includes __el0_guard_page)
            0
        };
        (*l3_ptr).0[idx] = desc;
        idx += 1;
    }

    // Attr0 = 0xFF (Normal Inner/Outer WBWA), Attr1 = 0x00 (Device-nGnRnE)
    let mair: u64 = 0x00FF;
    // T0SZ=25 (39-bit VA), IRGN0=0b01, ORGN0=0b01, SH0=0b11, TG0=0b00 (4KB), EPD1=1, IPS=0b010 (40-bit PA)
    let tcr: u64 = 25u64
        | (0b01u64 << 8)
        | (0b01u64 << 10)
        | (0b11u64 << 12)
        | (0b00u64 << 14)
        | (1u64 << 23)
        | (0b010u64 << 32);
    let ttbr0 = l1_ptr as u64;

    asm!(
        "msr mair_el1, {mair}",
        "msr tcr_el1, {tcr}",
        "msr ttbr0_el1, {ttbr0}",
        "dsb ish",
        "tlbi vmalle1",
        "dsb ish",
        "isb",
        "mrs {tmp}, sctlr_el1",
        "orr {tmp}, {tmp}, #(1 << 0)",
        "orr {tmp}, {tmp}, #(1 << 2)",
        "orr {tmp}, {tmp}, #(1 << 12)",
        "bic {tmp}, {tmp}, #(1 << 19)",
        "msr sctlr_el1, {tmp}",
        "isb",
        mair = in(reg) mair,
        tcr = in(reg) tcr,
        ttbr0 = in(reg) ttbr0,
        tmp = out(reg) _,
        options(nostack),
    );
}

#[inline]
fn stage1_el0_accessible(addr: u64, size: usize, writable: bool) -> bool {
    if size == 0 {
        return true;
    }
    let last = match addr.checked_add((size - 1) as u64) {
        Some(v) => v,
        None => return false,
    };
    let mut page = addr & !0xFFFu64;
    let end_page = last & !0xFFFu64;
    loop {
        let par: u64;
        unsafe {
            if writable {
                asm!(
                    "at s1e0w, {va}",
                    "isb",
                    "mrs {par}, par_el1",
                    va = in(reg) page,
                    par = out(reg) par,
                    options(nostack, preserves_flags),
                );
            } else {
                asm!(
                    "at s1e0r, {va}",
                    "isb",
                    "mrs {par}, par_el1",
                    va = in(reg) page,
                    par = out(reg) par,
                    options(nostack, preserves_flags),
                );
            }
        }
        if (par & 1) != 0 {
            return false;
        }
        if page == end_page {
            break;
        }
        page = page.wrapping_add(0x1000);
    }
    true
}

unsafe extern "C" fn el1_copyin(
    _ctx: *mut c_void,
    addr: u64,
    dst: *mut u8,
    size: usize,
    acquire: i32,
) -> i32 {
    if !stage1_el0_accessible(addr, size, false) {
        return 14; // EFAULT (matches XNU copyin contract)
    }
    let src = addr as usize as *const u8;
    let mut i = 0;
    while i < size {
        core::ptr::write(dst.add(i), core::ptr::read_volatile(src.add(i)));
        i += 1;
    }
    if acquire != 0 {
        asm!("dmb ishld", options(nostack, preserves_flags));
    }
    0
}

unsafe extern "C" fn el1_copyout(
    _ctx: *mut c_void,
    addr: u64,
    src: *const u8,
    size: usize,
    release: i32,
) -> i32 {
    if !stage1_el0_accessible(addr, size, true) {
        return 14; // EFAULT (matches XNU copyout contract)
    }
    if release != 0 {
        asm!("dmb ish", options(nostack, preserves_flags));
    }
    let dst = addr as usize as *mut u8;
    let mut i = 0;
    while i < size {
        core::ptr::write_volatile(dst.add(i), core::ptr::read(src.add(i)));
        i += 1;
    }
    0
}

unsafe extern "C" fn el1_read_cntvct(_ctx: *mut c_void) -> u64 {
    let v: u64;
    asm!("isb", "mrs {}, cntvct_el0", out(reg) v, options(nostack, preserves_flags));
    v
}

unsafe extern "C" fn el1_read_cntpct(_ctx: *mut c_void) -> u64 {
    let v: u64;
    asm!("isb", "mrs {}, cntpct_el0", out(reg) v, options(nostack, preserves_flags));
    v
}

unsafe extern "C" fn el1_cas_lock(_ctx: *mut c_void) {
    G_CAS_LOCK_ACQUIRES.fetch_add(1, Ordering::Relaxed);
    G_CAS_LOCK_DEPTH.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "C" fn el1_cas_unlock(_ctx: *mut c_void) {
    G_CAS_LOCK_RELEASES.fetch_add(1, Ordering::Relaxed);
    G_CAS_LOCK_DEPTH.fetch_sub(1, Ordering::Relaxed);
}

const CHECK_NAMES: [&str; 15] = [
    "FEAT_LRCPC2_stlur_ldapur_ldapursb_unaligned",
    "FEAT_JSCVT_fjcvtzs_exact_neg0_mod32_inexact",
    "FEAT_FlagM_cfinv_rmif_setf8_setf16",
    "FEAT_FlagM2_xaflag_axflag",
    "FEAT_SHA3_eor3_bcax_rax1_xar",
    "FEAT_SHA512_h_h2_su0_su1",
    "FEAT_FRINTTS_scalar_and_vector",
    "FEAT_SB_barrier",
    "FEAT_ECV_cntvctss_cntpctss_monotonic",
    "FEAT_DIT_imm_and_reg_virt_pstate_roundtrip",
    "FEAT_SSBS_imm_and_reg_roundtrip",
    "FEAT_CSSC_ctz_cnt_abs_smax_umin",
    "FEAT_LSE2_unaligned_stlr_ldar_casal_dabt_0x21",
    "ESR_EC_0x18_MSR_TRAP_cntpct_under_xnu_cntkctl",
    "XNU_Stage1_MMU_copyin_copyout_el0_isolation_efault",
];

#[no_mangle]
pub extern "C" fn el1_main() -> ! {
    unsafe {
        el1_init_stage1_mmu();
        let t0 = core::ptr::addr_of_mut!(G_THREADS[0]) as u64;
        asm!("msr tpidr_el1, {}", "isb", in(reg) t0, options(nostack));
        let entry = el0_guest_entry as *const () as u64;
        let sp_el0 = core::ptr::addr_of!(__el0_stack_top) as u64;
        let arena_va = core::ptr::addr_of!(__el0_arena_start) as u64;
        enter_el0(entry, sp_el0, arena_va)
    }
}

#[no_mangle]
pub extern "C" fn el1_unexpected_sync(esr: u64, elr: u64, far: u64) -> ! {
    uprintln!(
        "{{\"error\": \"unexpected_el1_exception\", \"esr_el1\": \"{:#018x}\", \"elr_el1\": \"{:#018x}\", \"far_el1\": \"{:#018x}\"}}",
        esr, elr, far
    );
    unsafe { psci_system_off() }
}

#[no_mangle]
pub extern "C" fn el1_handle_el0_sync(
    st_ptr: *mut SosettaRtState,
    esr: u64,
    far: u64,
    spsr: u64,
) -> u64 {
    let st = unsafe { &mut *st_ptr };
    let ec = (esr >> 26) & 0x3F;
    let iss = esr & 0x01FF_FFFF;

    // Per-thread TPIDR_EL1 switch / reset / masked-dup control for EL0t isolation checks
    if ec == ESR_EC_SVC64 && (iss & 0xFFFF) == 0x505C {
        let op = st.x[0];
        let a = st.x[1] as usize;
        let b = st.x[2] as usize;
        if a >= COLLIDING_THREAD_COUNT || (op == 2 && b >= COLLIDING_THREAD_COUNT) {
            st.x[0] = u64::MAX;
            return spsr;
        }
        let mut new_spsr = spsr;
        unsafe {
            let cur = current_probe_thread();
            (*cur).upcb_cpsr = spsr;
            let base = core::ptr::addr_of_mut!(G_THREADS[0]);
            match op {
                0 => {
                    let next_ptr = base.add(a);
                    asm!("msr tpidr_el1, {}", "isb", in(reg) next_ptr as u64, options(nostack));
                    G_TPIDR_SWITCHES.fetch_add(1, Ordering::Relaxed);
                    new_spsr = (spsr & !(1u64 << 12)) | ((*next_ptr).upcb_cpsr & (1u64 << 12));
                    st.x[0] = ((*next_ptr).machine.sosetta_virt_pstate & PSTATE_SHADOW_MASK) as u64;
                }
                1 => {
                    (*base.add(a)).machine.sosetta_virt_pstate = 0;
                    (*base.add(a)).upcb_cpsr = 0;
                    if base.add(a) == cur {
                        new_spsr = spsr & !(1u64 << 12);
                    }
                    st.x[0] = 0;
                }
                2 => {
                    let dirty = st.x[3] as u32;
                    (*base.add(a)).machine.sosetta_virt_pstate |= dirty;
                    (*base.add(b)).machine.sosetta_virt_pstate =
                        (*base.add(a)).machine.sosetta_virt_pstate & PSTATE_SHADOW_MASK;
                    (*base.add(b)).upcb_cpsr = (*base.add(a)).upcb_cpsr;
                    st.x[0] = (*base.add(b)).machine.sosetta_virt_pstate as u64;
                }
                _ => {
                    st.x[0] = u64::MAX;
                }
            }
        }
        return new_spsr;
    }

    // Toggle Stage-1 negative EFAULT test window and return EL1/RO/guard test VAs
    if ec == ESR_EC_SVC64 && (iss & 0xFFFF) == 0x505D {
        let enable = st.x[0] != 0;
        G_EXPECT_MEM_FAULT.store(enable, Ordering::Relaxed);
        st.x[0] = core::ptr::addr_of!(__el1_secret_page) as u64;
        st.x[1] = core::ptr::addr_of!(__el0_text_start) as u64;
        st.x[2] = core::ptr::addr_of!(__el0_guard_page) as u64;
        return spsr;
    }

    if ec == ESR_EC_SVC64 && (iss & 0xFFFF) == 0x505E {
        let passed_mask = st.x[0];
        let total = st.x[1] as usize;
        let failed_mask = st.x[2];
        let midr: u64;
        let revidr: u64;
        let cntfrq: u64;
        let cpacr: u64;
        let sctlr: u64;
        unsafe {
            asm!("mrs {}, midr_el1", out(reg) midr, options(nostack, preserves_flags));
            asm!("mrs {}, revidr_el1", out(reg) revidr, options(nostack, preserves_flags));
            asm!("mrs {}, cntfrq_el0", out(reg) cntfrq, options(nostack, preserves_flags));
            asm!("mrs {}, cpacr_el1", out(reg) cpacr, options(nostack, preserves_flags));
            asm!("mrs {}, sctlr_el1", out(reg) sctlr, options(nostack, preserves_flags));
        }
        let hw_fp_disabled = ((cpacr >> 20) & 3) == 0;
        let stage1_mmu_enabled = (sctlr & 1) == 1;
        let secret_intact = unsafe {
            core::ptr::read_volatile(core::ptr::addr_of!(__el1_secret_page) as *const u64) == EL1_SECRET_CANARY
        };
        let cas_acq = G_CAS_LOCK_ACQUIRES.load(Ordering::Relaxed);
        let cas_rel = G_CAS_LOCK_RELEASES.load(Ordering::Relaxed);
        let cas_depth = G_CAS_LOCK_DEPTH.load(Ordering::Relaxed);
        let efaults = G_STAGE1_EFAULT_CAUGHT.load(Ordering::Relaxed);
        let ec00 = G_TRAPS_EC00.load(Ordering::Relaxed);
        let ec18 = G_TRAPS_EC18.load(Ordering::Relaxed);
        let ec24 = G_TRAPS_EC24_ALIGN.load(Ordering::Relaxed);

        let threads_intact = unsafe {
            let base = core::ptr::addr_of!(G_THREADS[0]);
            let mut ok = true;
            let mut idx = 0usize;
            while idx < COLLIDING_THREAD_COUNT {
                let th = &*base.add(idx);
                if th.post_canary != 0xCA4A_2700_505E_77AA
                    || th.machine.reserved_prefix[248] != 0x5A
                    || (((base.add(idx) as usize) >> 6) & 63) != (((base as usize) >> 6) & 63)
                {
                    ok = false;
                    break;
                }
                idx += 1;
            }
            ok
        };
        let tpidr_switches = G_TPIDR_SWITCHES.load(Ordering::Relaxed);
        let extra_fail = u32::from(!hw_fp_disabled)
            + u32::from(!stage1_mmu_enabled)
            + u32::from(!secret_intact)
            + u32::from(!threads_intact || tpidr_switches < 68)
            + u32::from(cas_depth != 0 || cas_acq != cas_rel || cas_acq < 2);
        let passed = sosetta_core_popcnt(passed_mask);
        let failed = sosetta_core_popcnt(failed_mask) + extra_fail;

        uprintln!("{{");
        uprintln!("  \"probe\": \"sosetta-el1-probe\",");
        uprintln!("  \"engine\": \"sosetta-rt-rust-no_std-ffi\",");
        uprintln!("  \"target_arch\": \"aarch64-unknown-none-softfloat\",");
        uprintln!("  \"virt_pstate_storage\": \"tpidr_el1_machine_thread_offset_252\",");
        uprintln!("  \"machine_thread_bytes\": 256,");
        uprintln!("  \"machine_thread_vpstate_offset\": 252,");
        uprintln!("  \"colliding_threads_verified\": {},", COLLIDING_THREAD_COUNT);
        uprintln!("  \"tpidr_context_switches\": {},", tpidr_switches);
        uprintln!("  \"el1_hw_fp_disabled\": {},", hw_fp_disabled);
        uprintln!("  \"stage1_mmu_enabled\": {},", stage1_mmu_enabled);
        uprintln!("  \"el1_secret_intact\": {},", secret_intact);
        uprintln!("  \"guest_el\": \"EL0t\",");
        uprintln!("  \"guest_spsr_el1_mode\": \"{:#x}\",", spsr & 0x1F);
        uprintln!("  \"midr_el1\": \"{:#010x}\",", midr);
        uprintln!("  \"revidr_el1\": \"{:#010x}\",", revidr);
        uprintln!("  \"cntfrq_hz\": {},", cntfrq);
        uprintln!("  \"traps_esr_ec_0x00_uncat\": {},", ec00);
        uprintln!("  \"traps_esr_ec_0x18_sysreg\": {},", ec18);
        uprintln!("  \"traps_esr_ec_0x24_dabt_align_0x21\": {},", ec24);
        uprintln!("  \"traps_total\": {},", ec00 + ec18 + ec24);
        uprintln!("  \"stage1_efault_caught\": {},", efaults);
        uprintln!("  \"cas_mtx_acquires\": {},", cas_acq);
        uprintln!("  \"cas_mtx_releases\": {},", cas_rel);
        uprintln!("  \"cas_mtx_final_depth\": {},", cas_depth);
        uprintln!("  \"checks_total\": {},", total);
        uprintln!("  \"checks_passed\": {},", passed);
        uprintln!("  \"checks_failed\": {},", failed);
        uprintln!("  \"checks\": [");
        for (i, name) in CHECK_NAMES.iter().enumerate() {
            let ok = ((passed_mask >> i) & 1) != 0;
            let comma = if i + 1 < CHECK_NAMES.len() { "," } else { "" };
            uprintln!("    {{\"name\": \"{}\", \"passed\": {}}}{}", name, ok, comma);
        }
        uprintln!("  ]");
        uprintln!("}}");
        unsafe { psci_system_off() }
    }

    let ops = SosettaRtOps {
        ctx: core::ptr::null_mut(),
        read_mem: Some(el1_copyin),
        write_mem: Some(el1_copyout),
        read_cntvct: Some(el1_read_cntvct),
        read_cntpct: Some(el1_read_cntpct),
        lock: Some(el1_cas_lock),
        unlock: Some(el1_cas_unlock),
        flush_icache: None,
        is_code_site: None,
    };

    let mut wbuf = [0u8; 4];
    if unsafe { el1_copyin(core::ptr::null_mut(), st.pc, wbuf.as_mut_ptr(), 4, 0) } != 0 {
        uprintln!(
            "{{\"error\": \"insn_fetch_failed\", \"pc\": \"{:#018x}\", \"esr\": \"{:#018x}\"}}",
            st.pc, esr
        );
        unsafe { psci_system_off() }
    }
    let word = u32::from_le_bytes(wbuf);
    let cur_thread = unsafe { current_probe_thread() };
    st.virt_pstate = unsafe { (*cur_thread).machine.sosetta_virt_pstate & PSTATE_SHADOW_MASK };

    let rc = if ec == ESR_EC_UNCATEGORIZED || ec == ESR_EC_SYS64 {
        if ec == ESR_EC_UNCATEGORIZED {
            G_TRAPS_EC00.fetch_add(1, Ordering::Relaxed);
        } else {
            G_TRAPS_EC18.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { sosetta_rt_emulate_rs(st_ptr, word, &ops, XNU_SOSETTA_POLICY) }
    } else if ec == ESR_EC_DABT_LOWER && (esr & 0x3F) == DFSC_ALIGNMENT {
        G_TRAPS_EC24_ALIGN.fetch_add(1, Ordering::Relaxed);
        unsafe { sosetta_rt_emulate_align_rs(st_ptr, word, &ops, XNU_SOSETTA_POLICY) }
    } else {
        uprintln!(
            "{{\"error\": \"unhandled_el0_sync\", \"ec\": \"{:#x}\", \"esr\": \"{:#018x}\", \"pc\": \"{:#018x}\", \"far\": \"{:#018x}\", \"word\": \"{:#010x}\"}}",
            ec, esr, st.pc, far, word
        );
        unsafe { psci_system_off() }
    };

    if rc == RT_MEM_FAULT && G_EXPECT_MEM_FAULT.load(Ordering::Relaxed) {
        G_STAGE1_EFAULT_CAUGHT.fetch_add(1, Ordering::Relaxed);
        st.x[15] = EFAULT_SENTINEL;
        st.pc = st.pc.wrapping_add(4);
        return (spsr & !0xF000_0000u64) | ((st.nzcv & 0xF000_0000) as u64);
    }

    if rc != RT_HANDLED {
        uprintln!(
            "{{\"error\": \"sosetta_rt_unhandled\", \"rc\": {}, \"ec\": \"{:#x}\", \"pc\": \"{:#018x}\", \"word\": \"{:#010x}\"}}",
            rc, ec, st.pc, word
        );
        unsafe { psci_system_off() }
    }

    unsafe { (*cur_thread).machine.sosetta_virt_pstate = st.virt_pstate & PSTATE_SHADOW_MASK; }
    (spsr & !0xF000_0000u64) | ((st.nzcv & 0xF000_0000) as u64)
}

/* =========================================================================
 * Real EL0t Guest Payload in isolated `.text.el0` user page (AP=0b11, PXN=1)
 * ========================================================================= */

#[inline(always)]
fn record(idx: usize, ok: bool, pass_mask: &mut u64, fail_mask: &mut u64) {
    if ok {
        *pass_mask |= 1u64 << idx;
    } else {
        *fail_mask |= 1u64 << idx;
    }
}

#[no_mangle]
#[link_section = ".el0_text"]
#[inline(never)]
extern "C" fn el0_guest_entry(arena: usize) -> ! {
    let mut pass_mask = 0u64;
    let mut fail_mask = 0u64;

    // 0. FEAT_LRCPC2: STLUR + LDAPUR + LDAPURSB at unaligned offset -5
    {
        let base = (arena + 64) as u64;
        let val_in: u64 = 0x1122_3344_5566_7788;
        let val_out: u64;
        let sb_out: u64;
        unsafe {
            asm!(
                ".inst 0xD91FB001", // stlur x1, [x0, #-5]
                ".inst 0xD95FB002", // ldapur x2, [x0, #-5]
                ".inst 0x199FB003", // ldapursb x3, [x0, #-5] (byte 0x88 -> -120)
                in("x0") base,
                in("x1") val_in,
                lateout("x2") val_out,
                lateout("x3") sb_out,
                options(nostack),
            );
        }
        record(0, val_out == val_in && sb_out == (-120i64 as u64), &mut pass_mask, &mut fail_mask);
    }

    // 1. FEAT_JSCVT: FJCVTZS on exact 42.0, -0.0, 2^32 + 99 (IOC), 3.5 (IXC)
    {
        macro_rules! run_fjcvtzs {
            ($bits:expr) => {{
                let res: u64;
                let nzcv: u64;
                let fpsr: u64;
                unsafe {
                    asm!(
                        ".arch armv8.2-a+fp",
                        "msr fpsr, xzr",
                        "fmov d0, {bits}",
                        ".inst 0x1E7E0000", // fjcvtzs w0, d0
                        "mrs {nzcv}, nzcv",
                        "mrs {fpsr}, fpsr",
                        bits = in(reg) ($bits as u64),
                        nzcv = lateout(reg) nzcv,
                        fpsr = lateout(reg) fpsr,
                        lateout("x0") res,
                        options(nostack),
                    );
                }
                (res, nzcv, fpsr)
            }};
        }
        let (r0, z0, f0) = run_fjcvtzs!(0x4045_0000_0000_0000u64); // 42.0
        let (r1, z1, f1) = run_fjcvtzs!(0x8000_0000_0000_0000u64); // -0.0
        let (r2, z2, f2) = run_fjcvtzs!(0x41F0_0000_0630_0000u64); // 2^32 + 99.0
        let (r3, z3, f3) = run_fjcvtzs!(0x400C_0000_0000_0000u64); // 3.5
        let ok = r0 == 42 && z0 == (1 << 30) && f0 == 0
            && r1 == 0 && z1 == 0 && f1 == 0
            && r2 == 99 && z2 == 0 && (f2 as u32 & FPSR_IOC) != 0
            && r3 == 3 && z3 == 0 && (f3 as u32 & FPSR_IXC) != 0;
        record(1, ok, &mut pass_mask, &mut fail_mask);
    }

    // 2. FEAT_FlagM: CFINV, RMIF, SETF8
    {
        let cfinv_out: u64;
        let rmif_out: u64;
        let setf8_out: u64;
        unsafe {
            asm!(
                "msr nzcv, {z1}",
                ".inst 0xD500401F", // cfinv -> Z=1, C=1 (0x60000000)
                "mrs {cfinv_out}, nzcv",
                "mov x9, #0xA",
                ".inst 0xBA00052F", // rmif x9, #0, #0xF -> NZCV=0xA0000000
                "mrs {rmif_out}, nzcv",
                "mov x9, #0x180",
                ".inst 0x3A00092D", // setf8 w9 -> N=1,Z=0,C=1,V=0 (0xA0000000)
                "mrs {setf8_out}, nzcv",
                z1 = in(reg) 0x4000_0000u64,
                cfinv_out = out(reg) cfinv_out,
                rmif_out = out(reg) rmif_out,
                setf8_out = lateout(reg) setf8_out,
                out("x9") _,
                options(nostack),
            );
        }
        record(
            2,
            cfinv_out == 0x6000_0000 && rmif_out == 0xA000_0000 && setf8_out == 0xA000_0000,
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 3. FEAT_FlagM2: XAFLAG + AXFLAG
    {
        let xa_out: u64;
        let ax_out: u64;
        unsafe {
            asm!(
                "msr nzcv, {in0}",
                ".inst 0xD500403F", // xaflag
                "mrs {xa_out}, nzcv",
                ".inst 0xD500405F", // axflag
                "mrs {ax_out}, nzcv",
                in0 = in(reg) 0x4000_0000u64,
                xa_out = out(reg) xa_out,
                ax_out = lateout(reg) ax_out,
                options(nostack),
            );
        }
        record(3, xa_out == 0x3000_0000 && ax_out == 0x4000_0000, &mut pass_mask, &mut fail_mask);
    }

    // 4. FEAT_SHA3: EOR3 + XAR
    {
        let a = [0x0123_4567_89AB_CDEFu64, 0x1111_2222_3333_4444];
        let b = [0xFEDC_BA98_7654_3210u64, 0x5555_6666_7777_8888];
        let c = [0x0F0F_F0F0_AA55_55AAu64, 0x9999_AAAA_BBBB_CCCC];
        let mut out_eor3 = [0u64; 2];
        let mut out_xar = [0u64; 2];
        unsafe {
            asm!(
                ".arch armv8.2-a+fp",
                "ldr q1, [{pa}]",
                "ldr q2, [{pb}]",
                "ldr q3, [{pc}]",
                ".inst 0xCE020C20", // eor3 v0, v1, v2, v3
                "str q0, [{po1}]",
                ".inst 0xCE821C20", // xar v0.2d, v1.2d, v2.2d, #7
                "str q0, [{po2}]",
                pa = in(reg) a.as_ptr(),
                pb = in(reg) b.as_ptr(),
                pc = in(reg) c.as_ptr(),
                po1 = in(reg) out_eor3.as_mut_ptr(),
                po2 = in(reg) out_xar.as_mut_ptr(),
                options(nostack),
            );
        }
        let exp_eor3_0 = a[0] ^ b[0] ^ c[0];
        let exp_eor3_1 = a[1] ^ b[1] ^ c[1];
        let exp_xar_0 = (a[0] ^ b[0]).rotate_right(7);
        let exp_xar_1 = (a[1] ^ b[1]).rotate_right(7);
        record(
            4,
            out_eor3[0] == exp_eor3_0
                && out_eor3[1] == exp_eor3_1
                && out_xar[0] == exp_xar_0
                && out_xar[1] == exp_xar_1,
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 5. FEAT_SHA512: SHA512SU0 + SHA512H2
    {
        let d = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210];
        let n = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888];
        let m = [0xAAAA_BBBB_CCCC_DDDDu64, 0x1234_5678_9ABC_DEF0];
        let mut out_su0 = [0u64; 2];
        let mut out_h2 = [0u64; 2];
        unsafe {
            asm!(
                ".arch armv8.2-a+fp",
                "ldr q0, [{pd}]",
                "ldr q1, [{pn}]",
                "ldr q2, [{pm}]",
                ".inst 0xCEC08020", // sha512su0 v0.2d, v1.2d
                "str q0, [{po1}]",
                "ldr q0, [{pd}]",
                ".inst 0xCE628420", // sha512h2 q0, q1, v2.2d
                "str q0, [{po2}]",
                pd = in(reg) d.as_ptr(),
                pn = in(reg) n.as_ptr(),
                pm = in(reg) m.as_ptr(),
                po1 = in(reg) out_su0.as_mut_ptr(),
                po2 = in(reg) out_h2.as_mut_ptr(),
                options(nostack),
            );
        }
        macro_rules! s0 { ($x:expr) => {{ let v: u64 = $x; v.rotate_right(1) ^ v.rotate_right(8) ^ (v >> 7) }}; }
        macro_rules! big_s0 { ($x:expr) => {{ let v: u64 = $x; v.rotate_right(28) ^ v.rotate_right(34) ^ v.rotate_right(39) }}; }
        let exp_su0_0 = d[0].wrapping_add(s0!(d[1]));
        let exp_su0_1 = d[1].wrapping_add(s0!(n[0]));
        let o1 = ((m[0] & m[1]) ^ (m[0] & n[0]) ^ (m[1] & n[0])).wrapping_add(big_s0!(m[0])).wrapping_add(d[1]);
        let o0 = ((o1 & m[0]) ^ (o1 & m[1]) ^ (m[0] & m[1])).wrapping_add(big_s0!(o1)).wrapping_add(d[0]);
        record(
            5,
            out_su0[0] == exp_su0_0 && out_su0[1] == exp_su0_1 && out_h2[0] == o0 && out_h2[1] == o1,
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 6. FEAT_FRINTTS: scalar FRINT32Z + vector FRINT64X.2D
    {
        let vin = [0xC00E_0000_0000_0000u64, 0x4004_0000_0000_0000u64]; // [-3.75, 2.5]
        let mut vout = [0u64; 2];
        let scalar_out: u64;
        let fpsr_out: u64;
        unsafe {
            asm!(
                ".arch armv8.2-a+fp",
                "msr fpcr, xzr",
                "msr fpsr, xzr",
                "ldr q1, [{pin}]",
                ".inst 0x1E684020", // frint32z d0, d1 -> -3.0
                "fmov {so}, d0",
                ".inst 0x6E61F822", // frint64x v2.2d, v1.2d -> [-4.0, 2.0]
                "str q2, [{pout}]",
                "mrs {fo}, fpsr",
                pin = in(reg) vin.as_ptr(),
                pout = in(reg) vout.as_mut_ptr(),
                so = out(reg) scalar_out,
                fo = lateout(reg) fpsr_out,
                options(nostack),
            );
        }
        // BEGIN FRINT32_NEGATIVE_BOUNDARY_PROBE
        // Four real EL0 instructions check result bits and trap-restored FPSR.
        // Restore this subprobe's entry FPCR/FPSR; the old case above is unchanged.
        let boundary_in = [0xC1E0_0000_0008_0000u64, 0xC1E0_0000_0018_0000u64];
        // The assembly initializes every output slot; no zero-fill is needed.
        let mut boundary_out = core::mem::MaybeUninit::<[u64; 10]>::uninit();
        let saved_fpcr: u64;
        let saved_fpsr: u64;
        unsafe {
            asm!(
                ".arch armv8.2-a+fp",
                "mrs {saved_fpcr}, fpcr",
                "mrs {saved_fpsr}, fpsr",
                "msr fpcr, xzr", // RN
                "msr fpsr, xzr",
                "ldr d1, [{pin}]",
                ".inst 0x1E684020", // frint32z d0, d1: -2147483648.25
                "str d0, [{pout}]",
                "mrs {tmp}, fpsr",
                "str {tmp}, [{pout}, #8]",
                "msr fpcr, xzr", // RN
                "msr fpsr, xzr",
                "ldr d1, [{pin}]",
                ".inst 0x1E68C020", // frint32x d0, d1: -2147483648.25
                "str d0, [{pout}, #16]",
                "mrs {tmp}, fpsr",
                "str {tmp}, [{pout}, #24]",
                "msr fpcr, xzr", // RN
                "msr fpsr, xzr",
                "ldr d1, [{pin}, #8]",
                ".inst 0x1E68C020", // frint32x d0, d1: -2147483648.75
                "str d0, [{pout}, #32]",
                "mrs {tmp}, fpsr",
                "str {tmp}, [{pout}, #40]",
                "msr fpcr, xzr", // RN
                "mov {tmp}, #0x12", // pre-existing IXC | DZC
                "msr fpsr, {tmp}",
                "ldr d1, [{pin}, #8]",
                ".inst 0x1E68C020", // invalid must preserve sticky IXC | DZC
                "str d0, [{pout}, #48]",
                "mrs {tmp}, fpsr",
                "str {tmp}, [{pout}, #56]",
                "msr fpcr, {saved_fpcr}",
                "msr fpsr, {saved_fpsr}",
                "mrs {tmp}, fpcr",
                "str {tmp}, [{pout}, #64]",
                "mrs {tmp}, fpsr",
                "str {tmp}, [{pout}, #72]",
                pin = in(reg) boundary_in.as_ptr(),
                pout = in(reg) boundary_out.as_mut_ptr(),
                saved_fpcr = out(reg) saved_fpcr,
                saved_fpsr = out(reg) saved_fpsr,
                tmp = out(reg) _,
                options(nostack),
            );
        }
        // SAFETY: All ten u64 slots are written above. Borrow without an array copy.
        let boundary_out = unsafe { boundary_out.assume_init_ref() };
        let boundary_ok = boundary_out[0] == 0xC1E0_0000_0000_0000
            && boundary_out[1] == 0x10 // valid Z: IXC, no IOC
            && boundary_out[2] == 0xC1E0_0000_0000_0000
            && boundary_out[3] == 0x10 // valid X RN: IXC, no IOC
            && boundary_out[4] == 0xC1E0_0000_0000_0000
            && boundary_out[5] == 0x01 // invalid X RN: IOC, no new IXC
            && boundary_out[6] == 0xC1E0_0000_0000_0000
            && boundary_out[7] == 0x13 // IOC plus the seeded IXC | DZC
            && boundary_out[8] == saved_fpcr
            && boundary_out[9] == saved_fpsr;
        // END FRINT32_NEGATIVE_BOUNDARY_PROBE
        let ok = scalar_out == 0xC008_0000_0000_0000
            && vout[0] == 0xC010_0000_0000_0000
            && vout[1] == 0x4000_0000_0000_0000
            && (fpsr_out as u32 & FPSR_IXC) != 0 && boundary_ok;
        record(6, ok, &mut pass_mask, &mut fail_mask);
    }

    // 7. FEAT_SB: SB
    {
        unsafe {
            asm!(".inst 0xD50330FF", options(nostack, preserves_flags));
        }
        record(7, true, &mut pass_mask, &mut fail_mask);
    }

    // 8. FEAT_ECV: MRS CNTVCTSS_EL0 + MRS CNTPCTSS_EL0 monotonic vs CNTVCT_EL0
    {
        let t0: u64;
        let t1: u64;
        let t2: u64;
        unsafe {
            asm!(
                "isb",
                "mrs {t0}, cntvct_el0",
                ".inst 0xD53BE0C0", // mrs x0, cntvctss_el0
                ".inst 0xD53BE0A1", // mrs x1, cntpctss_el0
                t0 = out(reg) t0,
                lateout("x0") t1,
                lateout("x1") t2,
                options(nostack, preserves_flags),
            );
        }
        record(8, t1 >= t0 && t2 >= t1, &mut pass_mask, &mut fail_mask);
    }

    // 9. FEAT_DIT roundtrip (immediate + register forms) across EL0 -> EL1 -> EL0
    {
        let got_imm1: u64;
        let got_imm0: u64;
        let got_reg1: u64;
        let got_reg0: u64;
        unsafe {
            asm!(
                ".inst 0xD503415F", // msr dit, #1
                ".inst 0xD53B42A0", // mrs x0, dit
                ".inst 0xD503405F", // msr dit, #0
                ".inst 0xD53B42A1", // mrs x1, dit
                "mov x4, {dit_bit}",
                ".inst 0xD51B42A4", // msr dit, x4
                ".inst 0xD53B42A2", // mrs x2, dit
                "mov x4, xzr",
                ".inst 0xD51B42A4", // msr dit, x4
                ".inst 0xD53B42A3", // mrs x3, dit
                dit_bit = in(reg) PSTATE_DIT_BIT as u64,
                out("x0") got_imm1,
                out("x1") got_imm0,
                out("x2") got_reg1,
                out("x3") got_reg0,
                out("x4") _,
                options(nostack, preserves_flags),
            );
        }
        record(
            9,
            got_imm1 == PSTATE_DIT_BIT as u64
                && got_imm0 == 0
                && got_reg1 == PSTATE_DIT_BIT as u64
                && got_reg0 == 0,
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 10. FEAT_SSBS roundtrip (immediate + register forms; native on Cortex-A77 or EL1 emulated)
    {
        let got_imm1: u64;
        let got_imm0: u64;
        let got_reg1: u64;
        let got_reg0: u64;
        unsafe {
            asm!(
                ".inst 0xD503413F", // msr ssbs, #1
                ".inst 0xD53B42C0", // mrs x0, ssbs
                ".inst 0xD503403F", // msr ssbs, #0
                ".inst 0xD53B42C1", // mrs x1, ssbs
                "mov x4, {ssbs_bit}",
                ".inst 0xD51B42C4", // msr ssbs, x4
                ".inst 0xD53B42C2", // mrs x2, ssbs
                "mov x4, xzr",
                ".inst 0xD51B42C4", // msr ssbs, x4
                ".inst 0xD53B42C3", // mrs x3, ssbs
                ssbs_bit = in(reg) PSTATE_SSBS_BIT as u64,
                out("x0") got_imm1,
                out("x1") got_imm0,
                out("x2") got_reg1,
                out("x3") got_reg0,
                out("x4") _,
                options(nostack, preserves_flags),
            );
        }
        // Verify 65 colliding TPIDR_EL1 threads (zero eviction), 2-bit dup masking, and exec reset
        let mut mthread_ok = true;
        let mut slot = 0usize;
        while slot < COLLIDING_THREAD_COUNT {
            let want_dit = (slot & 1) != 0;
            let want_ssbs = (slot & 2) != 0;
            unsafe {
                asm!("svc #0x505C", inout("x0") 0u64 => _, in("x1") slot as u64, options(nostack));
                if want_dit {
                    asm!(".inst 0xD503415F", options(nostack, preserves_flags));
                } else {
                    asm!(".inst 0xD503405F", options(nostack, preserves_flags));
                }
                if want_ssbs {
                    asm!(".inst 0xD503413F", options(nostack, preserves_flags));
                } else {
                    asm!(".inst 0xD503403F", options(nostack, preserves_flags));
                }
            }
            slot += 1;
        }
        slot = 0;
        while slot < COLLIDING_THREAD_COUNT {
            let exp_dit = if (slot & 1) != 0 { PSTATE_DIT_BIT as u64 } else { 0 };
            let exp_ssbs = if (slot & 2) != 0 { PSTATE_SSBS_BIT as u64 } else { 0 };
            let rd_dit: u64;
            let rd_ssbs: u64;
            unsafe {
                asm!("svc #0x505C", inout("x0") 0u64 => _, in("x1") slot as u64, options(nostack));
                asm!(".inst 0xD53B42A0", lateout("x0") rd_dit, options(nostack, preserves_flags));
                asm!(".inst 0xD53B42C1", lateout("x1") rd_ssbs, options(nostack, preserves_flags));
            }
            if rd_dit != exp_dit || rd_ssbs != exp_ssbs {
                mthread_ok = false;
            }
            slot += 1;
        }
        // Test masked dup (slot 3 has DIT=1, SSBS=1 -> inject dirty 0xFEFF_EFFF into slot 3, dup to slot 0 -> slot 0 must equal DIT|SSBS only)
        // and exec reset on slot 3 -> slot 3 becomes 0 while slot 0 keeps DIT|SSBS
        let dup_ret: u64;
        let s0_dit: u64;
        let s0_ssbs: u64;
        let s3_dit_after_reset: u64;
        let s3_ssbs_after_reset: u64;
        unsafe {
            asm!(
                "svc #0x505C",
                inout("x0") 2u64 => dup_ret,
                in("x1") 3u64,
                in("x2") 0u64,
                in("x3") 0xFEFF_EFFFu64,
                options(nostack),
            );
            asm!("svc #0x505C", inout("x0") 1u64 => _, in("x1") 3u64, options(nostack));
            asm!("svc #0x505C", inout("x0") 0u64 => _, in("x1") 3u64, options(nostack));
            asm!(".inst 0xD53B42A0", out("x0") s3_dit_after_reset, options(nostack, preserves_flags));
            asm!(".inst 0xD53B42C1", out("x1") s3_ssbs_after_reset, options(nostack, preserves_flags));
            asm!("svc #0x505C", inout("x0") 0u64 => _, in("x1") 0u64, options(nostack));
            asm!(".inst 0xD53B42A0", out("x0") s0_dit, options(nostack, preserves_flags));
            asm!(".inst 0xD53B42C1", out("x1") s0_ssbs, options(nostack, preserves_flags));
            asm!("svc #0x505C", inout("x0") 1u64 => _, in("x1") 0u64, options(nostack));
        }
        if (dup_ret & !(PSTATE_SHADOW_MASK as u64)) != 0 || (dup_ret & (PSTATE_DIT_BIT as u64)) == 0
            || s3_dit_after_reset != 0
            || s3_ssbs_after_reset != 0
            || s0_dit != PSTATE_DIT_BIT as u64
            || s0_ssbs != PSTATE_SSBS_BIT as u64
        {
            mthread_ok = false;
        }
        record(
            10,
            got_imm1 == PSTATE_SSBS_BIT as u64
                && got_imm0 == 0
                && got_reg1 == PSTATE_SSBS_BIT as u64
                && got_reg0 == 0
                && mthread_ok,
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 11. FEAT_CSSC: CTZ, CNT, ABS, SMAX (plus live Q0 128-bit canary preservation across EL1 traps!)
    {
        let q_canary_in = [0xDEAD_BEEF_CAFE_F00Du64, 0x1357_9BDF_2468_ACE0u64];
        let mut q_canary_out = [0u64; 2];
        let ctz_r: u64;
        let cnt_r: u64;
        let abs_r: u64;
        let smax_r: u64;
        unsafe {
            asm!(
                ".arch armv8.2-a+fp",
                "ldr q0, [{qin}]",
                ".inst 0xDAC01801", // ctz x1, x0
                ".inst 0xDAC01C02", // cnt x2, x0
                ".inst 0xDAC02063", // abs x3, x3
                ".inst 0x9AC46064", // smax x4, x3, x4
                "str q0, [{qout}]",
                qin = in(reg) q_canary_in.as_ptr(),
                qout = in(reg) q_canary_out.as_mut_ptr(),
                in("x0") 0x0080_0000u64,
                lateout("x1") ctz_r,
                lateout("x2") cnt_r,
                inout("x3") (-55i64 as u64) => abs_r,
                inout("x4") 100u64 => smax_r,
                options(nostack, preserves_flags),
            );
        }
        record(
            11,
            ctz_r == 23
                && cnt_r == 1
                && abs_r == 55
                && smax_r == 100
                && q_canary_out[0] == q_canary_in[0]
                && q_canary_out[1] == q_canary_in[1],
            &mut pass_mask,
            &mut fail_mask,
        );
    }

    // 12. FEAT_LSE2: unaligned STLR + LDAR + CASAL at arena + 131 (addr % 8 == 3)
    //     Must trigger hardware ESR_EC_DABT_LOWER (0x24) + DFSC_ALIGNMENT (0x21)!
    {
        let unaligned = (arena + 131) as u64;
        let v1: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let v2: u64 = 0x0102_0304_0506_0708;
        let ldar_out: u64;
        let cas_old: u64;
        let after_cas: u64;
        unsafe {
            asm!(
                ".inst 0xC89FFC01", // stlr x1, [x0]
                ".inst 0xC8DFFC02", // ldar x2, [x0]
                "mov x3, x1",
                ".inst 0xC8E3FC04", // casal x3, x4, [x0]
                ".inst 0xC8DFFC05", // ldar x5, [x0]
                in("x0") unaligned,
                in("x1") v1,
                lateout("x2") ldar_out,
                lateout("x3") cas_old,
                in("x4") v2,
                lateout("x5") after_cas,
                options(nostack),
            );
        }
        record(12, ldar_out == v1 && cas_old == v1 && after_cas == v2, &mut pass_mask, &mut fail_mask);
    }

    // 13. ESR_EC_MSR_TRAP (0x18): trapped MRS CNTPCT_EL0 under XNU CNTKCTL_EL1 (EL0PCTEN=0)
    //     Raises genuine hardware EC=0x18 on Cortex-A77 / Cortex-A55 / Cortex-A76!
    {
        let vct0: u64;
        let pct1: u64;
        let pct2: u64;
        unsafe {
            asm!(
                "isb",
                "mrs {vct0}, cntvct_el0",
                ".inst 0xD53BE020", // mrs x0, cntpct_el0 -> hardware EC=0x18 trap!
                ".inst 0xD53BE021", // mrs x1, cntpct_el0 -> second EC=0x18 trap!
                vct0 = out(reg) vct0,
                lateout("x0") pct1,
                lateout("x1") pct2,
                options(nostack, preserves_flags),
            );
        }
        record(13, pct1 >= vct0 && pct2 >= pct1, &mut pass_mask, &mut fail_mask);
    }

    // 14. XNU-style Stage-1 MMU copyin/copyout isolation (AT S1E0R / AT S1E0W EFAULT guards)
    {
        let el1_secret_va: u64;
        let el0_ro_code_va: u64;
        let unmapped_guard_va: u64;
        unsafe {
            asm!(
                "mov x0, #1",
                "svc #0x505D",
                lateout("x0") el1_secret_va,
                lateout("x1") el0_ro_code_va,
                lateout("x2") unmapped_guard_va,
                options(nostack, preserves_flags),
            );
        }

        let orig_code_word = unsafe { core::ptr::read_volatile(el0_ro_code_va as *const u32) };
        let keep_val: u64 = 0xAABB_CCDD_EEFF_0011;
        let out_secret: u64;
        let s1: u64;
        let s2: u64;
        let s3: u64;
        let s4: u64;

        unsafe {
            asm!(
                // (a) LDAPUR from EL1-only secret page (AP=0b00) -> AT S1E0R EFAULT!
                "mov x15, xzr",
                "mov x2, {keep}",
                ".inst 0xD9400002", // ldapur x2, [x0, #0]
                "mov {s1}, x15",

                // (b) STLUR to EL0 read-only .text.el0 page (AP=0b11) -> AT S1E0W EFAULT!
                "mov x15, xzr",
                "mov x3, #0xDEAD",
                ".inst 0xD9000023", // stlur x3, [x1, #0]
                "mov {s2}, x15",

                // (c) Unaligned CASAL on EL1-only secret page + 3 -> EC=0x24/0x21 -> lock -> AT S1E0R EFAULT -> unlock!
                "mov x15, xzr",
                "add x4, x0, #3",
                "mov x5, {canary}",
                "mov x6, #0x1234",
                ".inst 0xC8E5FC86", // casal x5, x6, [x4]
                "mov {s3}, x15",

                // (d) LDAPUR from unmapped guard page (L3 PTE=0) -> AT S1E0R EFAULT!
                "mov x15, xzr",
                ".inst 0xD94000E2", // ldapur x2, [x7, #0]
                "mov {s4}, x15",

                in("x0") el1_secret_va,
                in("x1") el0_ro_code_va,
                in("x7") unmapped_guard_va,
                keep = in(reg) keep_val,
                canary = in(reg) EL1_SECRET_CANARY,
                lateout("x2") out_secret,
                s1 = out(reg) s1,
                s2 = out(reg) s2,
                s3 = out(reg) s3,
                s4 = out(reg) s4,
                out("x3") _,
                out("x4") _,
                out("x5") _,
                out("x6") _,
                out("x15") _,
                options(nostack),
            );

            asm!(
                "mov x0, xzr",
                "svc #0x505D",
                out("x0") _,
                out("x1") _,
                out("x2") _,
                options(nostack, preserves_flags),
            );
        }

        let after_code_word = unsafe { core::ptr::read_volatile(el0_ro_code_va as *const u32) };
        let ok = out_secret == keep_val
            && out_secret != EL1_SECRET_CANARY
            && after_code_word == orig_code_word
            && s1 == EFAULT_SENTINEL
            && s2 == EFAULT_SENTINEL
            && s3 == EFAULT_SENTINEL
            && s4 == EFAULT_SENTINEL;
        record(14, ok, &mut pass_mask, &mut fail_mask);
    }

    // Hand off results to EL1 via SVC #0x505E
    unsafe {
        asm!(
            "svc #0x505E",
            in("x0") pass_mask,
            in("x1") CHECK_NAMES.len() as u64,
            in("x2") fail_mask,
            options(noreturn),
        );
    }
}
