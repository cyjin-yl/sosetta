// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Sosetta Tier 1 Real-Time A64 Instruction Emulator (`#![no_std]`, zero-alloc).
//!
//! Covers all 14 macOS / iPadOS arm64e EL0 instruction families absent on
//! Snapdragon 870 (`sm8250-kryo585`):
//!   * `FEAT_LRCPC2`  : `LDAPUR*` / `STLUR*` (all 15 forms, arbitrary alignment)
//!   * `FEAT_JSCVT`   : `FJCVTZS` (pure-integer IEEE-754, exact FPSR/NZCV/FZ)
//!   * `FEAT_FlagM`   : `CFINV`, `RMIF`, `SETF8`, `SETF16`
//!   * `FEAT_FlagM2`  : `AXFLAG`, `XAFLAG`
//!   * `FEAT_SHA3`    : `EOR3`, `BCAX`, `RAX1`, `XAR`
//!   * `FEAT_SHA512`  : `SHA512H`, `SHA512H2`, `SHA512SU0`, `SHA512SU1`
//!   * `FEAT_FRINTTS` : `FRINT32Z/X`, `FRINT64Z/X` (scalar S/D & vector 2S/4S/2D)
//!   * `FEAT_FCMA`    : `FCADD`, `FCMLA` (vector & indexed, FP16/FP32/FP64 under `hw-fp`)
//!   * `FEAT_SB`      : `SB` (`DSB SY; ISB`)
//!   * `FEAT_ECV`     : `MRS Xt, CNTVCTSS_EL0 / CNTPCTSS_EL0`
//!   * `FEAT_DIT`     : `MSR DIT, #imm` / `MRS Xt, DIT` / `MSR DIT, Xt`
//!   * `FEAT_SSBS`    : `MSR SSBS, #imm` / `MRS Xt, SSBS` / `MSR SSBS, Xt`
//!   * `FEAT_CSSC`    : `ABS`, `CNT`, `CTZ`, `SMAX/SMIN/UMAX/UMIN` (32/64 reg & imm)
//!   * `FEAT_LSE2`    : Alignment-fault fallback for unaligned `LDAR`/`STLR`/`LDAPR`/`CAS`
//!
//! Pure-integer paths touch no hardware FP/NEON registers and compile cleanly
//! for `aarch64-unknown-none` (EL1 kernels / XNU `sleh.c`).

use core::ffi::c_void;

pub const RT_UNHANDLED: i32 = 0;
pub const RT_HANDLED: i32 = 1;
pub const RT_NEEDS_FP: i32 = 2;
pub const RT_MEM_FAULT: i32 = -1;

pub const FEAT_LRCPC2: u32 = 1 << 0;
pub const FEAT_JSCVT: u32 = 1 << 1;
pub const FEAT_FLAGM: u32 = 1 << 2;
pub const FEAT_FLAGM2: u32 = 1 << 3;
pub const FEAT_SHA3: u32 = 1 << 4;
pub const FEAT_SHA512: u32 = 1 << 5;
pub const FEAT_FRINTTS: u32 = 1 << 6;
pub const FEAT_FCMA: u32 = 1 << 7;
pub const FEAT_SB: u32 = 1 << 8;
pub const FEAT_ECV: u32 = 1 << 9;
pub const FEAT_DIT: u32 = 1 << 10;
pub const FEAT_SSBS: u32 = 1 << 11;
pub const FEAT_CSSC: u32 = 1 << 12;
pub const FEAT_LSE2: u32 = 1 << 13;
pub const FEAT_ALL: u32 = 0x3FFF;

pub const PSTATE_DIT_BIT: u32 = 1 << 24;
pub const PSTATE_SSBS_BIT: u32 = 1 << 12;

pub const FPSR_IOC: u32 = 1 << 0;
pub const FPSR_IXC: u32 = 1 << 4;
pub const FPSR_IDC: u32 = 1 << 7;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedVRegs(pub [[u8; 16]; 32]);

impl Default for AlignedVRegs {
    fn default() -> Self {
        Self([[0u8; 16]; 32])
    }
}

/// Architectural guest register state, ABI-identical to C `struct sosetta_rt_state`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SosettaRtState {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub nzcv: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub virt_pstate: u32,
    pub v: AlignedVRegs,
}

impl SosettaRtState {
    #[inline]
    pub fn get_x_zr(&self, reg: usize) -> u64 {
        if reg == 31 { 0 } else { self.x[reg] }
    }

    #[inline]
    pub fn get_x_sp(&self, reg: usize) -> u64 {
        if reg == 31 { self.sp } else { self.x[reg] }
    }

    #[inline]
    pub fn set_x_zr(&mut self, reg: usize, val: u64) {
        if reg < 31 {
            self.x[reg] = val;
        }
    }

    #[inline]
    pub fn vget64(&self, reg: usize, lane: usize) -> u64 {
        let off = lane * 8;
        let b = &self.v.0[reg][off..off + 8];
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    #[inline]
    pub fn vset64(&mut self, reg: usize, lane: usize, val: u64) {
        let off = lane * 8;
        self.v.0[reg][off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn vget32(&self, reg: usize, lane: usize) -> u32 {
        let off = lane * 4;
        let b = &self.v.0[reg][off..off + 4];
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    pub fn vset32(&mut self, reg: usize, lane: usize, val: u32) {
        let off = lane * 4;
        self.v.0[reg][off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn vget16(&self, reg: usize, lane: usize) -> u16 {
        let off = lane * 2;
        u16::from_le_bytes([self.v.0[reg][off], self.v.0[reg][off + 1]])
    }

    #[inline]
    pub fn vset16(&mut self, reg: usize, lane: usize, val: u16) {
        let off = lane * 2;
        self.v.0[reg][off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn vzero(&mut self, reg: usize) {
        self.v.0[reg] = [0u8; 16];
    }
}

/// Lean integer/system guest register state (zero FP/NEON copy),
/// ABI-identical to C `struct sosetta_rt_int_state` (272 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SosettaRtIntState {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub pstate: u32,
    pub virt_pstate: u32,
}

impl SosettaRtIntState {
    #[inline]
    pub fn get_x_zr(&self, reg: usize) -> u64 {
        if reg == 31 { 0 } else { self.x[reg] }
    }

    #[inline]
    pub fn get_x_sp(&self, reg: usize) -> u64 {
        if reg == 31 { self.sp } else { self.x[reg] }
    }

    #[inline]
    pub fn set_x_zr(&mut self, reg: usize, val: u64) {
        if reg < 31 {
            self.x[reg] = val;
        }
    }
}

trait IntRegState {
    fn get_x_zr(&self, reg: usize) -> u64;
    fn get_x_sp(&self, reg: usize) -> u64;
    fn set_x_zr(&mut self, reg: usize, val: u64);
    fn pc(&self) -> u64;
    fn set_pc(&mut self, pc: u64);
    fn nzcv(&self) -> u32;
    fn set_nzcv(&mut self, nzcv: u32);
    fn xor_c_flag(&mut self);
    fn virt_pstate(&self) -> u32;
    fn set_virt_pstate(&mut self, vp: u32);
}

impl IntRegState for SosettaRtState {
    #[inline] fn get_x_zr(&self, reg: usize) -> u64 { SosettaRtState::get_x_zr(self, reg) }
    #[inline] fn get_x_sp(&self, reg: usize) -> u64 { SosettaRtState::get_x_sp(self, reg) }
    #[inline] fn set_x_zr(&mut self, reg: usize, val: u64) { SosettaRtState::set_x_zr(self, reg, val) }
    #[inline] fn pc(&self) -> u64 { self.pc }
    #[inline] fn set_pc(&mut self, pc: u64) { self.pc = pc; }
    #[inline] fn nzcv(&self) -> u32 { self.nzcv }
    #[inline] fn set_nzcv(&mut self, nzcv: u32) { self.nzcv = nzcv; }
    #[inline] fn xor_c_flag(&mut self) { self.nzcv ^= 1 << 29; }
    #[inline] fn virt_pstate(&self) -> u32 { self.virt_pstate }
    #[inline] fn set_virt_pstate(&mut self, vp: u32) { self.virt_pstate = vp; }
}

impl IntRegState for SosettaRtIntState {
    #[inline] fn get_x_zr(&self, reg: usize) -> u64 { SosettaRtIntState::get_x_zr(self, reg) }
    #[inline] fn get_x_sp(&self, reg: usize) -> u64 { SosettaRtIntState::get_x_sp(self, reg) }
    #[inline] fn set_x_zr(&mut self, reg: usize, val: u64) { SosettaRtIntState::set_x_zr(self, reg, val) }
    #[inline] fn pc(&self) -> u64 { self.pc }
    #[inline] fn set_pc(&mut self, pc: u64) { self.pc = pc; }
    #[inline] fn nzcv(&self) -> u32 { self.pstate & 0xF000_0000 }
    #[inline] fn set_nzcv(&mut self, nzcv: u32) { self.pstate = (self.pstate & 0x0FFF_FFFF) | (nzcv & 0xF000_0000); }
    #[inline] fn xor_c_flag(&mut self) { self.pstate ^= 1 << 29; }
    #[inline] fn virt_pstate(&self) -> u32 { self.virt_pstate }
    #[inline] fn set_virt_pstate(&mut self, vp: u32) { self.virt_pstate = vp; }
}

/// Host memory, timer, lock, and optional batched icache-flush callbacks,
/// ABI-identical to C `struct sosetta_rt_ops` (72 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SosettaRtOps {
    pub ctx: *mut c_void,
    pub read_mem: Option<unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize, i32) -> i32>,
    pub write_mem: Option<unsafe extern "C" fn(*mut c_void, u64, *const u8, usize, i32) -> i32>,
    pub read_cntvct: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    pub read_cntpct: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    pub lock: Option<unsafe extern "C" fn(*mut c_void)>,
    pub unlock: Option<unsafe extern "C" fn(*mut c_void)>,
    pub flush_icache: Option<unsafe extern "C" fn(*mut c_void, u64, usize)>,
    pub is_code_site: Option<unsafe extern "C" fn(*mut c_void, u64) -> i32>,
}

impl Default for SosettaRtOps {
    fn default() -> Self {
        Self {
            ctx: core::ptr::null_mut(),
            read_mem: None,
            write_mem: None,
            read_cntvct: None,
            read_cntpct: None,
            lock: None,
            unlock: None,
            flush_icache: None,
            is_code_site: None,
        }
    }
}

#[inline]
fn sext(v: u64, bits: u32) -> i64 {
    let sign = 1u64 << (bits - 1);
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    ((v & mask) ^ sign).wrapping_sub(sign) as i64
}

#[inline]
pub(crate) fn read_mem(ops: Option<&SosettaRtOps>, addr: u64, dst: &mut [u8], acquire: bool) -> i32 {
    if let Some(o) = ops {
        if let Some(f) = o.read_mem {
            return unsafe { f(o.ctx, addr, dst.as_mut_ptr(), dst.len(), acquire as i32) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "require-mem-ops")))]
    unsafe {
        let src = addr as usize as *const u8;
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = core::ptr::read_volatile(src.add(i));
        }
        if acquire {
            core::arch::asm!("dmb ishld", options(nostack, preserves_flags));
        }
        0
    }
    #[cfg(not(all(target_arch = "aarch64", not(feature = "require-mem-ops"))))]
    {
        let _ = (addr, dst, acquire);
        -1
    }
}

#[inline]
pub(crate) fn write_mem(ops: Option<&SosettaRtOps>, addr: u64, src: &[u8], release: bool) -> i32 {
    if let Some(o) = ops {
        if let Some(f) = o.write_mem {
            return unsafe { f(o.ctx, addr, src.as_ptr(), src.len(), release as i32) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "require-mem-ops")))]
    unsafe {
        if release {
            core::arch::asm!("dmb ish", options(nostack, preserves_flags));
        }
        let dst = addr as usize as *mut u8;
        for (i, &b) in src.iter().enumerate() {
            core::ptr::write_volatile(dst.add(i), b);
        }
        0
    }
    #[cfg(not(all(target_arch = "aarch64", not(feature = "require-mem-ops"))))]
    {
        let _ = (addr, src, release);
        -1
    }
}

/* --- FEAT_LRCPC2: LDAPUR* / STLUR* -------------------------------------- */

fn emul_lrcpc2<S: IntRegState>(st: &mut S, word: u32, ops: Option<&SosettaRtOps>) -> i32 {
    if (word & 0x3F20_0C00) != 0x1900_0000 {
        return RT_UNHANDLED;
    }
    let size = word >> 30;
    let opc = (word >> 22) & 3;
    if (opc == 2 && size == 3) || (opc == 3 && size >= 2) {
        return RT_UNHANDLED;
    }
    let imm9 = sext(((word >> 12) & 0x1FF) as u64, 9);
    let rn = ((word >> 5) & 31) as usize;
    let rt = (word & 31) as usize;
    let addr = st.get_x_sp(rn).wrapping_add(imm9 as u64);
    let nbytes = 1usize << size;

    if opc == 0 {
        let val = st.get_x_zr(rt).to_le_bytes();
        if write_mem(ops, addr, &val[..nbytes], true) != 0 {
            return RT_MEM_FAULT;
        }
    } else {
        let mut buf = [0u8; 8];
        if read_mem(ops, addr, &mut buf[..nbytes], true) != 0 {
            return RT_MEM_FAULT;
        }
        let mut raw = u64::from_le_bytes(buf);
        if opc == 2 {
            raw = sext(raw, (nbytes * 8) as u32) as u64;
        } else if opc == 3 {
            raw = (sext(raw, (nbytes * 8) as u32) as i32 as u32) as u64;
        }
        st.set_x_zr(rt, raw);
    }
    st.set_pc(st.pc().wrapping_add(4));
    RT_HANDLED
}

/* --- FEAT_JSCVT: FJCVTZS (pure integer, exact IEEE-754) ------------------ */

fn emul_jscvt(st: &mut SosettaRtState, word: u32) -> i32 {
    if (word & 0xFFFF_FC00) != 0x1E7E_0000 {
        return RT_UNHANDLED;
    }
    let rn = ((word >> 5) & 31) as usize;
    let rd = (word & 31) as usize;
    let bits = st.vget64(rn, 0);
    let sign = bits >> 63;
    let exp = (bits >> 52) & 0x7FF;
    let frac = bits & ((1u64 << 52) - 1);
    let res32: u32;
    let z_flag: bool;

    if exp == 0 {
        if frac == 0 {
            res32 = 0;
            z_flag = sign == 0;
        } else if ((st.fpcr >> 24) & 1) != 0 {
            st.fpsr |= FPSR_IDC;
            res32 = 0;
            z_flag = false;
        } else {
            st.fpsr |= FPSR_IXC;
            res32 = 0;
            z_flag = false;
        }
    } else if exp == 0x7FF {
        st.fpsr |= FPSR_IOC;
        res32 = 0;
        z_flag = false;
    } else if exp < 1023 {
        st.fpsr |= FPSR_IXC;
        res32 = 0;
        z_flag = false;
    } else if exp < 1054 {
        let rshift = (1075 - exp) as u32;
        let sig = (1u64 << 52) | frac;
        let mag = sig >> rshift;
        let rem = sig & ((1u64 << rshift) - 1);
        res32 = if sign != 0 { 0u32.wrapping_sub(mag as u32) } else { mag as u32 };
        if rem != 0 {
            st.fpsr |= FPSR_IXC;
            z_flag = false;
        } else {
            z_flag = true;
        }
    } else if exp == 1054 {
        let sig = (1u64 << 52) | frac;
        let mag = sig >> 21;
        let rem = sig & ((1u64 << 21) - 1);
        res32 = if sign != 0 { 0u32.wrapping_sub(mag as u32) } else { mag as u32 };
        if sign != 0 && mag == 0x8000_0000 {
            if rem != 0 {
                st.fpsr |= FPSR_IXC;
                z_flag = false;
            } else {
                z_flag = true;
            }
        } else {
            st.fpsr |= FPSR_IOC;
            z_flag = false;
        }
    } else {
        st.fpsr |= FPSR_IOC;
        z_flag = false;
        let shift = exp as i32 - 1075;
        if shift > 31 {
            res32 = 0;
        } else {
            let sig = (1u64 << 52) | frac;
            let mag32 = if shift >= 0 {
                (sig << (shift as u32)) as u32
            } else {
                (sig >> ((-shift) as u32)) as u32
            };
            res32 = if sign != 0 { 0u32.wrapping_sub(mag32) } else { mag32 };
        }
    }

    st.nzcv = if z_flag { 1 << 30 } else { 0 };
    st.set_x_zr(rd, res32 as u64);
    st.pc = st.pc.wrapping_add(4);
    RT_HANDLED
}

/* --- FEAT_FlagM & FEAT_FlagM2 ------------------------------------------- */

fn emul_flagm<S: IntRegState>(st: &mut S, word: u32, policy: u32) -> i32 {
    if word == 0xD500_401F && (policy & FEAT_FLAGM) != 0 {
        st.xor_c_flag();
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if word == 0xD500_403F && (policy & FEAT_FLAGM2) != 0 {
        let z = (st.nzcv() >> 30) & 1;
        let c = (st.nzcv() >> 29) & 1;
        const MAP: [u32; 4] = [0x8, 0x2, 0x3, 0x6];
        st.set_nzcv(MAP[((z << 1) | c) as usize] << 28);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if word == 0xD500_405F && (policy & FEAT_FLAGM2) != 0 {
        let z = (st.nzcv() >> 30) & 1;
        let c = (st.nzcv() >> 29) & 1;
        let v = (st.nzcv() >> 28) & 1;
        let nz = z | v;
        let nc = c & (v ^ 1);
        st.set_nzcv((nz << 30) | (nc << 29));
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if (word & 0xFFE0_7C10) == 0xBA00_0400 && (policy & FEAT_FLAGM) != 0 {
        let shift = (word >> 15) & 63;
        let rn = ((word >> 5) & 31) as usize;
        let mask = word & 15;
        let val = st.get_x_zr(rn).rotate_right(shift);
        let mut flags = (st.nzcv() >> 28) & 15;
        flags = (flags & !mask) | ((val as u32 & 15) & mask);
        st.set_nzcv(flags << 28);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if (word & 0xFFFF_BC1F) == 0x3A00_080D && (policy & FEAT_FLAGM) != 0 {
        let wide = ((word >> 14) & 1) != 0;
        let rn = ((word >> 5) & 31) as usize;
        let val = st.get_x_zr(rn) as u32;
        let msb = if wide { 15u32 } else { 7u32 };
        let low = val & ((1u32 << (msb + 1)) - 1);
        let n = (val >> msb) & 1;
        let z = u32::from(low == 0);
        let v = ((val >> (msb + 1)) ^ (val >> msb)) & 1;
        let c = (st.nzcv() >> 29) & 1;
        st.set_nzcv((n << 31) | (z << 30) | (c << 29) | (v << 28));
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    RT_UNHANDLED
}

/* --- FEAT_SHA3: EOR3 / BCAX / RAX1 / XAR -------------------------------- */

fn emul_sha3(st: &mut SosettaRtState, word: u32) -> i32 {
    if (word & 0xFF00_0000) != 0xCE00_0000 {
        return RT_UNHANDLED;
    }
    let rm = ((word >> 16) & 31) as usize;
    let rn = ((word >> 5) & 31) as usize;
    let rd = (word & 31) as usize;

    if (word & 0xFFE0_8000) == 0xCE00_0000 {
        let ra = ((word >> 10) & 31) as usize;
        let lo = st.vget64(rn, 0) ^ st.vget64(rm, 0) ^ st.vget64(ra, 0);
        let hi = st.vget64(rn, 1) ^ st.vget64(rm, 1) ^ st.vget64(ra, 1);
        st.vset64(rd, 0, lo);
        st.vset64(rd, 1, hi);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFE0_8000) == 0xCE20_0000 {
        let ra = ((word >> 10) & 31) as usize;
        let lo = st.vget64(rn, 0) ^ (st.vget64(rm, 0) & !st.vget64(ra, 0));
        let hi = st.vget64(rn, 1) ^ (st.vget64(rm, 1) & !st.vget64(ra, 1));
        st.vset64(rd, 0, lo);
        st.vset64(rd, 1, hi);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFE0_FC00) == 0xCE60_8C00 {
        let lo = st.vget64(rn, 0) ^ st.vget64(rm, 0).rotate_left(1);
        let hi = st.vget64(rn, 1) ^ st.vget64(rm, 1).rotate_left(1);
        st.vset64(rd, 0, lo);
        st.vset64(rd, 1, hi);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFE0_0000) == 0xCE80_0000 {
        let imm6 = (word >> 10) & 63;
        let lo = (st.vget64(rn, 0) ^ st.vget64(rm, 0)).rotate_right(imm6);
        let hi = (st.vget64(rn, 1) ^ st.vget64(rm, 1)).rotate_right(imm6);
        st.vset64(rd, 0, lo);
        st.vset64(rd, 1, hi);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    RT_UNHANDLED
}

/* --- FEAT_SHA512: SHA512H / SHA512H2 / SHA512SU0 / SHA512SU1 ------------ */

#[inline]
fn sha512_big_s0(x: u64) -> u64 {
    x.rotate_right(28) ^ x.rotate_right(34) ^ x.rotate_right(39)
}
#[inline]
fn sha512_big_s1(x: u64) -> u64 {
    x.rotate_right(14) ^ x.rotate_right(18) ^ x.rotate_right(41)
}
#[inline]
fn sha512_small_s0(x: u64) -> u64 {
    x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7)
}
#[inline]
fn sha512_small_s1(x: u64) -> u64 {
    x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6)
}

fn emul_sha512(st: &mut SosettaRtState, word: u32) -> i32 {
    let rm = ((word >> 16) & 31) as usize;
    let rn = ((word >> 5) & 31) as usize;
    let rd = (word & 31) as usize;

    if (word & 0xFFE0_FC00) == 0xCE60_8000 {
        let (x0, x1) = (st.vget64(rd, 0), st.vget64(rd, 1));
        let (y0, y1) = (st.vget64(rn, 0), st.vget64(rn, 1));
        let (w0, w1) = (st.vget64(rm, 0), st.vget64(rm, 1));
        let vtmp1 = ((w1 & y0) ^ (!w1 & y1)).wrapping_add(sha512_big_s1(w1)).wrapping_add(x1);
        let vtmp0 = vtmp1.wrapping_add(w0);
        let msig1 = sha512_big_s1(vtmp0);
        let out0 = ((vtmp0 & w1) ^ (!vtmp0 & y0)).wrapping_add(msig1).wrapping_add(x0);
        st.vset64(rd, 0, out0);
        st.vset64(rd, 1, vtmp1);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFE0_FC00) == 0xCE60_8400 {
        let (x0, x1) = (st.vget64(rd, 0), st.vget64(rd, 1));
        let y0 = st.vget64(rn, 0);
        let (w0, w1) = (st.vget64(rm, 0), st.vget64(rm, 1));
        let out1 = ((w0 & w1) ^ (w0 & y0) ^ (w1 & y0)).wrapping_add(sha512_big_s0(w0)).wrapping_add(x1);
        let out0 = ((out1 & w0) ^ (out1 & w1) ^ (w0 & w1)).wrapping_add(sha512_big_s0(out1)).wrapping_add(x0);
        st.vset64(rd, 0, out0);
        st.vset64(rd, 1, out1);
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFFF_FC00) == 0xCEC0_8000 {
        let (x0, x1) = (st.vget64(rd, 0), st.vget64(rd, 1));
        let y0 = st.vget64(rn, 0);
        st.vset64(rd, 0, x0.wrapping_add(sha512_small_s0(x1)));
        st.vset64(rd, 1, x1.wrapping_add(sha512_small_s0(y0)));
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    if (word & 0xFFE0_FC00) == 0xCE60_8800 {
        let (x0, x1) = (st.vget64(rd, 0), st.vget64(rd, 1));
        let (y0, y1) = (st.vget64(rn, 0), st.vget64(rn, 1));
        let (w0, w1) = (st.vget64(rm, 0), st.vget64(rm, 1));
        st.vset64(rd, 0, x0.wrapping_add(w0).wrapping_add(sha512_small_s1(y0)));
        st.vset64(rd, 1, x1.wrapping_add(w1).wrapping_add(sha512_small_s1(y1)));
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }
    RT_UNHANDLED
}

/* --- FEAT_FRINTTS: FRINT32Z/X, FRINT64Z/X (pure integer IEEE-754) ------- */

fn frint_lane(bits: u64, is_double: bool, int_bits: i32, use_fpcr_rmode: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let (ebits, fbits, bias) = if is_double { (11u32, 52u32, 1023i32) } else { (8u32, 23u32, 127i32) };
    let exp_max = (1u64 << ebits) - 1;
    let frac_mask = (1u64 << fbits) - 1;
    let sign_shift = ebits + fbits;
    let sign = (bits >> sign_shift) & 1;
    let exp = (bits >> fbits) & exp_max;
    let mut frac = bits & frac_mask;
    let rmode = if use_fpcr_rmode { (fpcr >> 22) & 3 } else { 3 };
    let limit_exp = int_bits - 1;
    let neg_min_fp = (1u64 << sign_shift) | (((bias + limit_exp) as u64) << fbits);

    if exp == 0 && frac != 0 && ((fpcr >> 24) & 1) != 0 {
        *fpsr |= FPSR_IDC;
        frac = 0;
    }
    if exp == 0 && frac == 0 {
        return sign << sign_shift;
    }
    if exp == exp_max {
        *fpsr |= FPSR_IOC;
        return neg_min_fp;
    }

    let (uexp, sig) = if exp == 0 {
        (1 - bias, frac)
    } else {
        (exp as i32 - bias, (1u64 << fbits) | frac)
    };

    let full_mask = if is_double { u64::MAX } else { 0xFFFF_FFFFu64 };
    if uexp >= limit_exp {
        if sign != 0 && uexp == limit_exp && frac == 0 {
            return bits & full_mask;
        }
        // A negative fractional value just below INT_MIN can round back into
        // range. Keep it for the rounded-magnitude check below; larger exact
        // values and the positive boundary cannot become representable.
        if sign == 0 || uexp > limit_exp || uexp >= fbits as i32 {
            *fpsr |= FPSR_IOC;
            return neg_min_fp;
        }
    }

    let fshift = fbits as i32 - uexp;
    if fshift <= 0 {
        return bits & full_mask;
    }

    let ipart: u64;
    let nonzero_frac: bool;
    let eq_half: bool;
    let gt_half: bool;

    if (fshift as u32) > fbits + 1 {
        ipart = 0;
        nonzero_frac = sig != 0;
        eq_half = false;
        gt_half = false;
    } else if (fshift as u32) == fbits + 1 {
        let half = 1u64 << fbits;
        ipart = 0;
        nonzero_frac = sig != 0;
        eq_half = sig == half;
        gt_half = sig > half;
    } else {
        let s = fshift as u32;
        let half = 1u64 << (s - 1);
        let rem = sig & ((1u64 << s) - 1);
        ipart = sig >> s;
        nonzero_frac = rem != 0;
        eq_half = rem == half;
        gt_half = rem > half;
    }

    let inc: u64 = match rmode {
        0 => u64::from(gt_half || (eq_half && (ipart & 1) != 0)),
        1 => u64::from(sign == 0 && nonzero_frac),
        2 => u64::from(sign != 0 && nonzero_frac),
        _ => 0,
    };

    let mag = ipart + inc;
    let limit_mag = 1u64 << (limit_exp as u32);
    if (sign == 0 && mag >= limit_mag) || (sign != 0 && mag > limit_mag) {
        *fpsr |= FPSR_IOC;
        return neg_min_fp;
    }
    if nonzero_frac {
        *fpsr |= FPSR_IXC;
    }
    if mag == 0 {
        return sign << sign_shift;
    }

    let msb = 63 - mag.leading_zeros();
    let out_exp = (bias + msb as i32) as u64;
    let out_frac = if msb <= fbits {
        (mag << (fbits - msb)) & frac_mask
    } else {
        (mag >> (msb - fbits)) & frac_mask
    };
    (sign << sign_shift) | (out_exp << fbits) | out_frac
}

fn emul_frintts(st: &mut SosettaRtState, word: u32) -> i32 {
    let rn = ((word >> 5) & 31) as usize;
    let rd = (word & 31) as usize;

    if (word & 0xFFBE_7C00) == 0x1E28_4000 {
        let is_double = ((word >> 22) & 1) != 0;
        let int_bits = if ((word >> 16) & 1) != 0 { 64 } else { 32 };
        let is_x = ((word >> 15) & 1) != 0;
        let mut fpsr = st.fpsr;
        if is_double {
            let out = frint_lane(st.vget64(rn, 0), true, int_bits, is_x, st.fpcr, &mut fpsr);
            st.vzero(rd);
            st.vset64(rd, 0, out);
        } else {
            let out = frint_lane(st.vget32(rn, 0) as u64, false, int_bits, is_x, st.fpcr, &mut fpsr);
            st.vzero(rd);
            st.vset32(rd, 0, out as u32);
        }
        st.fpsr = fpsr;
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }

    if (word & 0x9FBF_EC00) == 0x0E21_E800 {
        let q = ((word >> 30) & 1) != 0;
        let is_x = ((word >> 29) & 1) != 0;
        let is_double = ((word >> 22) & 1) != 0;
        let int_bits = if ((word >> 12) & 1) != 0 { 64 } else { 32 };
        if is_double && !q {
            return RT_UNHANDLED;
        }
        let mut fpsr = st.fpsr;
        if is_double {
            let o0 = frint_lane(st.vget64(rn, 0), true, int_bits, is_x, st.fpcr, &mut fpsr);
            let o1 = frint_lane(st.vget64(rn, 1), true, int_bits, is_x, st.fpcr, &mut fpsr);
            st.vset64(rd, 0, o0);
            st.vset64(rd, 1, o1);
        } else {
            let lanes = if q { 4 } else { 2 };
            let mut out = [0u32; 4];
            for (i, slot) in out.iter_mut().enumerate().take(lanes) {
                *slot = frint_lane(st.vget32(rn, i) as u64, false, int_bits, is_x, st.fpcr, &mut fpsr) as u32;
            }
            st.vzero(rd);
            for (i, &val) in out.iter().enumerate().take(lanes) {
                st.vset32(rd, i, val);
            }
        }
        st.fpsr = fpsr;
        st.pc = st.pc.wrapping_add(4);
        return RT_HANDLED;
    }

    RT_UNHANDLED
}

/* --- FEAT_FCMA: FCADD / FCMLA (EL0 hardware FP16/FP32/FP64 helper) ------ */

#[cfg(all(target_arch = "aarch64", feature = "hw-fp"))]
mod fcma_hw {
    use super::*;

    #[repr(C, align(16))]
    struct SaveQ([u8; 48]);

    #[inline(never)]
    fn hw_fadd_f32(a: u32, b: u32, fpcr: u32, fpsr: &mut u32) -> u32 {
        let mut out = 0u32;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr s0, [{pa}]",
                "ldr s1, [{pb}]",
                "fadd s0, s0, s1",
                "str s0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pa = in(reg) &a as *const u32,
                pb = in(reg) &b as *const u32,
                po = in(reg) &mut out as *mut u32,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    #[inline(never)]
    fn hw_fmadd_f32(acc: u32, op1: u32, op2: u32, fpcr: u32, fpsr: &mut u32) -> u32 {
        let mut out = 0u32;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "str q2, [{sv}, #32]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr s0, [{pacc}]",
                "ldr s1, [{p1}]",
                "ldr s2, [{p2}]",
                "fmadd s0, s1, s2, s0",
                "str s0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "ldr q2, [{sv}, #32]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pacc = in(reg) &acc as *const u32,
                p1 = in(reg) &op1 as *const u32,
                p2 = in(reg) &op2 as *const u32,
                po = in(reg) &mut out as *mut u32,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    #[inline(never)]
    fn hw_fadd_f64(a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
        let mut out = 0u64;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr d0, [{pa}]",
                "ldr d1, [{pb}]",
                "fadd d0, d0, d1",
                "str d0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pa = in(reg) &a as *const u64,
                pb = in(reg) &b as *const u64,
                po = in(reg) &mut out as *mut u64,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    #[inline(never)]
    fn hw_fmadd_f64(acc: u64, op1: u64, op2: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
        let mut out = 0u64;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "str q2, [{sv}, #32]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr d0, [{pacc}]",
                "ldr d1, [{p1}]",
                "ldr d2, [{p2}]",
                "fmadd d0, d1, d2, d0",
                "str d0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "ldr q2, [{sv}, #32]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pacc = in(reg) &acc as *const u64,
                p1 = in(reg) &op1 as *const u64,
                p2 = in(reg) &op2 as *const u64,
                po = in(reg) &mut out as *mut u64,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    #[inline(never)]
    fn hw_fadd_f16(a: u16, b: u16, fpcr: u32, fpsr: &mut u32) -> u16 {
        let mut out = 0u16;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr h0, [{pa}]",
                "ldr h1, [{pb}]",
                ".inst 0x1EE12800", // fadd h0, h0, h1 (FEAT_FP16)
                "str h0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pa = in(reg) &a as *const u16,
                pb = in(reg) &b as *const u16,
                po = in(reg) &mut out as *mut u16,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    #[inline(never)]
    fn hw_fmadd_f16(acc: u16, op1: u16, op2: u16, fpcr: u32, fpsr: &mut u32) -> u16 {
        let mut out = 0u16;
        let mut new_fpsr: u64;
        let mut save = SaveQ([0u8; 48]);
        let gfpcr = fpcr as u64;
        unsafe {
            core::arch::asm!(
                "mrs {sfpcr}, fpcr",
                "mrs {sfpsr}, fpsr",
                "stp q0, q1, [{sv}]",
                "str q2, [{sv}, #32]",
                "msr fpcr, {gfpcr}",
                "msr fpsr, xzr",
                "ldr h0, [{pacc}]",
                "ldr h1, [{p1}]",
                "ldr h2, [{p2}]",
                ".inst 0x1FC20020", // fmadd h0, h1, h2, h0 (FEAT_FP16)
                "str h0, [{po}]",
                "mrs {nfpsr}, fpsr",
                "ldp q0, q1, [{sv}]",
                "ldr q2, [{sv}, #32]",
                "msr fpcr, {sfpcr}",
                "msr fpsr, {sfpsr}",
                sfpcr = out(reg) _,
                sfpsr = out(reg) _,
                nfpsr = out(reg) new_fpsr,
                sv = in(reg) save.0.as_mut_ptr(),
                gfpcr = in(reg) gfpcr,
                pacc = in(reg) &acc as *const u16,
                p1 = in(reg) &op1 as *const u16,
                p2 = in(reg) &op2 as *const u16,
                po = in(reg) &mut out as *mut u16,
                options(nostack),
            );
        }
        *fpsr |= new_fpsr as u32;
        out
    }

    pub fn emul_fcma(st: &mut SosettaRtState, word: u32) -> i32 {
        let rn = ((word >> 5) & 31) as usize;
        let rd = (word & 31) as usize;

        if (word & 0xBF20_EC00) == 0x2E00_E400 {
            let q = ((word >> 30) & 1) != 0;
            let sz = (word >> 22) & 3;
            let rm = ((word >> 16) & 31) as usize;
            let rot = ((word >> 12) & 1) != 0;
            if sz == 0 || (sz == 3 && !q) {
                return RT_UNHANDLED;
            }
            let mut fpsr = st.fpsr;
            match sz {
                1 => {
                    let pairs = if q { 4 } else { 2 };
                    let mut out = [0u16; 8];
                    for e in 0..pairs {
                        let (n_re, n_im) = (st.vget16(rn, 2 * e), st.vget16(rn, 2 * e + 1));
                        let (m_re, m_im) = (st.vget16(rm, 2 * e), st.vget16(rm, 2 * e + 1));
                        let e1 = if rot { m_im } else { m_im ^ 0x8000 };
                        let e2 = if rot { m_re ^ 0x8000 } else { m_re };
                        out[2 * e] = hw_fadd_f16(n_re, e1, st.fpcr, &mut fpsr);
                        out[2 * e + 1] = hw_fadd_f16(n_im, e2, st.fpcr, &mut fpsr);
                    }
                    st.vzero(rd);
                    for (i, &val) in out.iter().enumerate().take(2 * pairs) {
                        st.vset16(rd, i, val);
                    }
                }
                2 => {
                    let pairs = if q { 2 } else { 1 };
                    let mut out = [0u32; 4];
                    for e in 0..pairs {
                        let (n_re, n_im) = (st.vget32(rn, 2 * e), st.vget32(rn, 2 * e + 1));
                        let (m_re, m_im) = (st.vget32(rm, 2 * e), st.vget32(rm, 2 * e + 1));
                        let e1 = if rot { m_im } else { m_im ^ 0x8000_0000 };
                        let e2 = if rot { m_re ^ 0x8000_0000 } else { m_re };
                        out[2 * e] = hw_fadd_f32(n_re, e1, st.fpcr, &mut fpsr);
                        out[2 * e + 1] = hw_fadd_f32(n_im, e2, st.fpcr, &mut fpsr);
                    }
                    st.vzero(rd);
                    for (i, &val) in out.iter().enumerate().take(2 * pairs) {
                        st.vset32(rd, i, val);
                    }
                }
                _ => {
                    let (n_re, n_im) = (st.vget64(rn, 0), st.vget64(rn, 1));
                    let (m_re, m_im) = (st.vget64(rm, 0), st.vget64(rm, 1));
                    let e1 = if rot { m_im } else { m_im ^ (1u64 << 63) };
                    let e2 = if rot { m_re ^ (1u64 << 63) } else { m_re };
                    let o_re = hw_fadd_f64(n_re, e1, st.fpcr, &mut fpsr);
                    let o_im = hw_fadd_f64(n_im, e2, st.fpcr, &mut fpsr);
                    st.vset64(rd, 0, o_re);
                    st.vset64(rd, 1, o_im);
                }
            }
            st.fpsr = fpsr;
            st.pc = st.pc.wrapping_add(4);
            return RT_HANDLED;
        }

        if (word & 0xBF20_E400) == 0x2E00_C400 {
            let q = ((word >> 30) & 1) != 0;
            let sz = (word >> 22) & 3;
            let rm = ((word >> 16) & 31) as usize;
            let rot = (word >> 11) & 3;
            if sz == 0 || (sz == 3 && !q) {
                return RT_UNHANDLED;
            }
            let mut fpsr = st.fpsr;
            match sz {
                1 => {
                    let pairs = if q { 4 } else { 2 };
                    let mut out = [0u16; 8];
                    for e in 0..pairs {
                        let (d_re, d_im) = (st.vget16(rd, 2 * e), st.vget16(rd, 2 * e + 1));
                        let (n_re, n_im) = (st.vget16(rn, 2 * e), st.vget16(rn, 2 * e + 1));
                        let (m_re, m_im) = (st.vget16(rm, 2 * e), st.vget16(rm, 2 * e + 1));
                        let a_re = if (rot & 1) != 0 { n_im } else { n_re };
                        let (b_re, b_im) = match rot {
                            0 => (m_re, m_im),
                            1 => (m_im ^ 0x8000, m_re),
                            2 => (m_re ^ 0x8000, m_im ^ 0x8000),
                            _ => (m_im, m_re ^ 0x8000),
                        };
                        out[2 * e] = hw_fmadd_f16(d_re, a_re, b_re, st.fpcr, &mut fpsr);
                        out[2 * e + 1] = hw_fmadd_f16(d_im, a_re, b_im, st.fpcr, &mut fpsr);
                    }
                    st.vzero(rd);
                    for (i, &val) in out.iter().enumerate().take(2 * pairs) {
                        st.vset16(rd, i, val);
                    }
                }
                2 => {
                    let pairs = if q { 2 } else { 1 };
                    let mut out = [0u32; 4];
                    for e in 0..pairs {
                        let (d_re, d_im) = (st.vget32(rd, 2 * e), st.vget32(rd, 2 * e + 1));
                        let (n_re, n_im) = (st.vget32(rn, 2 * e), st.vget32(rn, 2 * e + 1));
                        let (m_re, m_im) = (st.vget32(rm, 2 * e), st.vget32(rm, 2 * e + 1));
                        let a_re = if (rot & 1) != 0 { n_im } else { n_re };
                        let (b_re, b_im) = match rot {
                            0 => (m_re, m_im),
                            1 => (m_im ^ 0x8000_0000, m_re),
                            2 => (m_re ^ 0x8000_0000, m_im ^ 0x8000_0000),
                            _ => (m_im, m_re ^ 0x8000_0000),
                        };
                        out[2 * e] = hw_fmadd_f32(d_re, a_re, b_re, st.fpcr, &mut fpsr);
                        out[2 * e + 1] = hw_fmadd_f32(d_im, a_re, b_im, st.fpcr, &mut fpsr);
                    }
                    st.vzero(rd);
                    for (i, &val) in out.iter().enumerate().take(2 * pairs) {
                        st.vset32(rd, i, val);
                    }
                }
                _ => {
                    let (d_re, d_im) = (st.vget64(rd, 0), st.vget64(rd, 1));
                    let (n_re, n_im) = (st.vget64(rn, 0), st.vget64(rn, 1));
                    let (m_re, m_im) = (st.vget64(rm, 0), st.vget64(rm, 1));
                    let a_re = if (rot & 1) != 0 { n_im } else { n_re };
                    let (b_re, b_im) = match rot {
                        0 => (m_re, m_im),
                        1 => (m_im ^ (1u64 << 63), m_re),
                        2 => (m_re ^ (1u64 << 63), m_im ^ (1u64 << 63)),
                        _ => (m_im, m_re ^ (1u64 << 63)),
                    };
                    let o_re = hw_fmadd_f64(d_re, a_re, b_re, st.fpcr, &mut fpsr);
                    let o_im = hw_fmadd_f64(d_im, a_re, b_im, st.fpcr, &mut fpsr);
                    st.vset64(rd, 0, o_re);
                    st.vset64(rd, 1, o_im);
                }
            }
            st.fpsr = fpsr;
            st.pc = st.pc.wrapping_add(4);
            return RT_HANDLED;
        }

        if (word & 0xBF00_9400) == 0x2F00_1000 {
            let q = ((word >> 30) & 1) != 0;
            let sz = (word >> 22) & 3;
            let lbit = (word >> 21) & 1;
            // M extends Rm for both precisions. H:L selects the FP16 pair.
            let rm = ((word >> 16) & 31) as usize;
            let rot = (word >> 13) & 3;
            let hbit = (word >> 11) & 1;
            let mut fpsr = st.fpsr;
            if sz == 1 {
                if !q && hbit != 0 {
                    return RT_UNHANDLED;
                }
                let idx = ((hbit << 1) | lbit) as usize;
                let pairs = if q { 4 } else { 2 };
                let (m_re, m_im) = (st.vget16(rm, 2 * idx), st.vget16(rm, 2 * idx + 1));
                let mut out = [0u16; 8];
                for e in 0..pairs {
                    let (d_re, d_im) = (st.vget16(rd, 2 * e), st.vget16(rd, 2 * e + 1));
                    let (n_re, n_im) = (st.vget16(rn, 2 * e), st.vget16(rn, 2 * e + 1));
                    let a_re = if (rot & 1) != 0 { n_im } else { n_re };
                    let (b_re, b_im) = match rot {
                        0 => (m_re, m_im),
                        1 => (m_im ^ 0x8000, m_re),
                        2 => (m_re ^ 0x8000, m_im ^ 0x8000),
                        _ => (m_im, m_re ^ 0x8000),
                    };
                    out[2 * e] = hw_fmadd_f16(d_re, a_re, b_re, st.fpcr, &mut fpsr);
                    out[2 * e + 1] = hw_fmadd_f16(d_im, a_re, b_im, st.fpcr, &mut fpsr);
                }
                st.vzero(rd);
                for (i, &val) in out.iter().enumerate().take(2 * pairs) {
                    st.vset16(rd, i, val);
                }
                st.fpsr = fpsr;
                st.pc = st.pc.wrapping_add(4);
                return RT_HANDLED;
            }
            if sz == 2 && q && lbit == 0 {
                let idx = hbit as usize;
                let (m_re, m_im) = (st.vget32(rm, 2 * idx), st.vget32(rm, 2 * idx + 1));
                let mut out = [0u32; 4];
                for e in 0..2 {
                    let (d_re, d_im) = (st.vget32(rd, 2 * e), st.vget32(rd, 2 * e + 1));
                    let (n_re, n_im) = (st.vget32(rn, 2 * e), st.vget32(rn, 2 * e + 1));
                    let a_re = if (rot & 1) != 0 { n_im } else { n_re };
                    let (b_re, b_im) = match rot {
                        0 => (m_re, m_im),
                        1 => (m_im ^ 0x8000_0000, m_re),
                        2 => (m_re ^ 0x8000_0000, m_im ^ 0x8000_0000),
                        _ => (m_im, m_re ^ 0x8000_0000),
                    };
                    out[2 * e] = hw_fmadd_f32(d_re, a_re, b_re, st.fpcr, &mut fpsr);
                    out[2 * e + 1] = hw_fmadd_f32(d_im, a_re, b_im, st.fpcr, &mut fpsr);
                }
                for (i, &val) in out.iter().enumerate() {
                    st.vset32(rd, i, val);
                }
                st.fpsr = fpsr;
                st.pc = st.pc.wrapping_add(4);
                return RT_HANDLED;
            }
        }

        RT_UNHANDLED
    }
}

/* --- System instructions: FEAT_SB, FEAT_ECV, FEAT_DIT, FEAT_SSBS -------- */

fn emul_system<S: IntRegState>(st: &mut S, word: u32, ops: Option<&SosettaRtOps>, policy: u32) -> i32 {
    if word == 0xD503_30FF && (policy & FEAT_SB) != 0 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("dsb sy", "isb", options(nostack, preserves_flags));
        }
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if ((word & 0xFFFF_FFE0) == 0xD53B_E0C0 || (word & 0xFFFF_FFE0) == 0xD53B_E040)
        && (policy & FEAT_ECV) != 0
    {
        let mut v = 0u64;
        if let Some((ctx, f)) = ops.and_then(|o| o.read_cntvct.map(|f| (o.ctx, f))) {
            v = unsafe { f(ctx) };
        } else {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!("isb", "mrs {}, cntvct_el0", out(reg) v, options(nostack, preserves_flags));
            }
        }
        st.set_x_zr((word & 31) as usize, v);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if ((word & 0xFFFF_FFE0) == 0xD53B_E0A0 || (word & 0xFFFF_FFE0) == 0xD53B_E020)
        && (policy & FEAT_ECV) != 0
    {
        let mut v = 0u64;
        if let Some((ctx, f)) = ops.and_then(|o| o.read_cntpct.map(|f| (o.ctx, f))) {
            v = unsafe { f(ctx) };
        } else {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!("isb", "mrs {}, cntpct_el0", out(reg) v, options(nostack, preserves_flags));
            }
        }
        st.set_x_zr((word & 31) as usize, v);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if (policy & FEAT_DIT) != 0 {
        if (word & 0xFFFF_F0FF) == 0xD503_405F {
            let imm = (word >> 8) & 15;
            if (imm & 1) != 0 {
                st.set_virt_pstate(st.virt_pstate() | PSTATE_DIT_BIT);
            } else {
                st.set_virt_pstate(st.virt_pstate() & !PSTATE_DIT_BIT);
            }
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
        if (word & 0xFFFF_FFE0) == 0xD53B_42A0 {
            st.set_x_zr((word & 31) as usize, (st.virt_pstate() & PSTATE_DIT_BIT) as u64);
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
        if (word & 0xFFFF_FFE0) == 0xD51B_42A0 {
            let v = st.get_x_zr((word & 31) as usize);
            if (v & PSTATE_DIT_BIT as u64) != 0 {
                st.set_virt_pstate(st.virt_pstate() | PSTATE_DIT_BIT);
            } else {
                st.set_virt_pstate(st.virt_pstate() & !PSTATE_DIT_BIT);
            }
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
    }

    if (policy & FEAT_SSBS) != 0 {
        if (word & 0xFFFF_F0FF) == 0xD503_403F {
            let imm = (word >> 8) & 15;
            if (imm & 1) != 0 {
                st.set_virt_pstate(st.virt_pstate() | PSTATE_SSBS_BIT);
            } else {
                st.set_virt_pstate(st.virt_pstate() & !PSTATE_SSBS_BIT);
            }
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
        if (word & 0xFFFF_FFE0) == 0xD53B_42C0 {
            st.set_x_zr((word & 31) as usize, (st.virt_pstate() & PSTATE_SSBS_BIT) as u64);
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
        if (word & 0xFFFF_FFE0) == 0xD51B_42C0 {
            let v = st.get_x_zr((word & 31) as usize);
            if (v & PSTATE_SSBS_BIT as u64) != 0 {
                st.set_virt_pstate(st.virt_pstate() | PSTATE_SSBS_BIT);
            } else {
                st.set_virt_pstate(st.virt_pstate() & !PSTATE_SSBS_BIT);
            }
            st.set_pc(st.pc().wrapping_add(4));
            return RT_HANDLED;
        }
    }

    RT_UNHANDLED
}

/* --- FEAT_CSSC: ABS, CNT, CTZ, SMAX/SMIN/UMAX/UMIN (reg & imm) ---------- */

fn emul_cssc<S: IntRegState>(st: &mut S, word: u32) -> i32 {
    let sf = (word >> 31) != 0;
    let rn = ((word >> 5) & 31) as usize;
    let rd = (word & 31) as usize;

    if (word & 0x7FFF_FC00) == 0x5AC0_1800 {
        let v = st.get_x_zr(rn);
        let r = if sf { v.trailing_zeros() as u64 } else { (v as u32).trailing_zeros() as u64 };
        st.set_x_zr(rd, r);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if (word & 0x7FFF_FC00) == 0x5AC0_1C00 {
        let v = st.get_x_zr(rn);
        let r = if sf { sosetta_core::encode::popcnt64(v) as u64 } else { sosetta_core::encode::popcnt64(v & 0xFFFF_FFFF) as u64 };
        st.set_x_zr(rd, r);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }
    if (word & 0x7FFF_FC00) == 0x5AC0_2000 {
        let v = st.get_x_zr(rn);
        let r = if sf {
            (v as i64).wrapping_abs() as u64
        } else {
            ((v as u32) as i32).wrapping_abs() as u32 as u64
        };
        st.set_x_zr(rd, r);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if (word & 0x7FE0_F000) == 0x1AC0_6000 {
        let op = (word >> 10) & 3;
        let rm = ((word >> 16) & 31) as usize;
        let a = st.get_x_zr(rn);
        let b = st.get_x_zr(rm);
        let r = if sf {
            match op {
                0 => (a as i64).max(b as i64) as u64,
                1 => a.max(b),
                2 => (a as i64).min(b as i64) as u64,
                _ => a.min(b),
            }
        } else {
            let (a32, b32) = (a as u32, b as u32);
            match op {
                0 => (a32 as i32).max(b32 as i32) as u32 as u64,
                1 => a32.max(b32) as u64,
                2 => (a32 as i32).min(b32 as i32) as u32 as u64,
                _ => a32.min(b32) as u64,
            }
        };
        st.set_x_zr(rd, r);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if (word & 0x7FF0_0000) == 0x11C0_0000 {
        let op = (word >> 18) & 3;
        let imm8 = (word >> 10) & 0xFF;
        let a = st.get_x_zr(rn);
        let r = if op == 0 || op == 2 {
            let simm = sext(imm8 as u64, 8);
            if sf {
                let sa = a as i64;
                if op == 0 { sa.max(simm) as u64 } else { sa.min(simm) as u64 }
            } else {
                let sa = (a as u32) as i32;
                let si = simm as i32;
                if op == 0 { sa.max(si) as u32 as u64 } else { sa.min(si) as u32 as u64 }
            }
        } else {
            let uimm = imm8 as u64;
            if sf {
                if op == 1 { a.max(uimm) } else { a.min(uimm) }
            } else {
                let ua = a as u32;
                if op == 1 { ua.max(imm8) as u64 } else { ua.min(imm8) as u64 }
            }
        };
        st.set_x_zr(rd, r);
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    RT_UNHANDLED
}

/* --- FEAT_LSE2: Alignment-fault fallback (SIGBUS / DFSC_ALIGNMENT) ------ */

fn emulate_align_impl<S: IntRegState>(st: &mut S, word: u32, ops: Option<&SosettaRtOps>, policy: u32) -> i32 {
    if (policy & FEAT_LSE2) == 0 {
        return RT_UNHANDLED;
    }
    let size = word >> 30;
    let nbytes = 1usize << size;
    let rn = ((word >> 5) & 31) as usize;
    let rt = (word & 31) as usize;
    let addr = st.get_x_sp(rn);

    if (word & 0x3FFF_FC00) == 0x08DF_FC00 || (word & 0x3FFF_FC00) == 0x38BF_C000 {
        let mut buf = [0u8; 8];
        if read_mem(ops, addr, &mut buf[..nbytes], true) != 0 {
            return RT_MEM_FAULT;
        }
        st.set_x_zr(rt, u64::from_le_bytes(buf));
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if (word & 0x3FFF_FC00) == 0x089F_FC00 {
        let buf = st.get_x_zr(rt).to_le_bytes();
        if write_mem(ops, addr, &buf[..nbytes], true) != 0 {
            return RT_MEM_FAULT;
        }
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    if (word & 0x3FA0_7C00) == 0x08A0_7C00 {
        let rs = ((word >> 16) & 31) as usize;
        let acquire = ((word >> 22) & 1) != 0;
        let release = ((word >> 15) & 1) != 0;
        let expected = st.get_x_zr(rs);
        let desired = st.get_x_zr(rt);
        let mask = if size == 3 { u64::MAX } else { (1u64 << (nbytes * 8)) - 1 };

        if let Some(o) = ops {
            if let Some(lock) = o.lock {
                unsafe { lock(o.ctx); }
            }
        }
        let mut buf = [0u8; 8];
        let mut rc = read_mem(ops, addr, &mut buf[..nbytes], acquire);
        if rc == 0 {
            let cur = u64::from_le_bytes(buf);
            if (cur & mask) == (expected & mask) {
                let wbuf = desired.to_le_bytes();
                rc = write_mem(ops, addr, &wbuf[..nbytes], release);
            }
            if rc == 0 {
                st.set_x_zr(rs, cur & mask);
            }
        }
        if let Some(o) = ops {
            if let Some(unlock) = o.unlock {
                unsafe { unlock(o.ctx); }
            }
        }
        if rc != 0 {
            return RT_MEM_FAULT;
        }
        st.set_pc(st.pc().wrapping_add(4));
        return RT_HANDLED;
    }

    RT_UNHANDLED
}

pub fn emulate_align(st: &mut SosettaRtState, word: u32, ops: Option<&SosettaRtOps>, policy: u32) -> i32 {
    emulate_align_impl(st, word, ops, policy)
}

pub fn emulate_align_int_only(st: &mut SosettaRtIntState, word: u32, ops: Option<&SosettaRtOps>, policy: u32) -> i32 {
    emulate_align_impl(st, word, ops, policy)
}

/* --- FP/SIMD requirement detector for zero-FP-copy fast path ------------ */

#[inline]
pub fn word_needs_fp(word: u32, policy: u32) -> bool {
    if (policy & FEAT_JSCVT) != 0 && (word & 0xFFFF_FC00) == 0x1E7E_0000 {
        return true;
    }
    if (policy & FEAT_SHA3) != 0 && (word & 0xFF00_0000) == 0xCE00_0000 {
        if (word & 0xFFE0_8000) == 0xCE00_0000
            || (word & 0xFFE0_8000) == 0xCE20_0000
            || (word & 0xFFE0_FC00) == 0xCE60_8C00
            || (word & 0xFFE0_0000) == 0xCE80_0000
        {
            return true;
        }
    }
    if (policy & FEAT_SHA512) != 0
        && ((word & 0xFFE0_FC00) == 0xCE60_8000
            || (word & 0xFFE0_FC00) == 0xCE60_8400
            || (word & 0xFFFF_FC00) == 0xCEC0_8000
            || (word & 0xFFE0_FC00) == 0xCE60_8800)
    {
        return true;
    }
    if (policy & FEAT_FRINTTS) != 0 {
        if (word & 0xFFBE_7C00) == 0x1E28_4000 {
            return true;
        }
        if (word & 0x9FBF_EC00) == 0x0E21_E800 {
            let q = ((word >> 30) & 1) != 0;
            let is_double = ((word >> 22) & 1) != 0;
            if !(is_double && !q) {
                return true;
            }
        }
    }
    (policy & FEAT_FCMA) != 0 && sosetta_core::decode::fcma_mnemonic(word).is_some()
}

/* --- Integer-Only Zero-FP-Copy Fast Path Dispatcher ---------------------- */

// A64 bits [28:25] select the major instruction class. Only x111 is
// FP/Advanced SIMD. Keep the exact encoding and policy checks in the
// original handlers, sharing this routing across both state layouts.
#[inline]
fn fp_class(word: u32) -> bool {
    word & 0x0E00_0000 == 0x0E00_0000
}

#[inline]
fn emulate_integer<S: IntRegState>(
    st: &mut S, word: u32, ops: Option<&SosettaRtOps>, policy: u32,
) -> i32 {
    match (word >> 25) & 15 {
        0b1100 if policy & FEAT_LRCPC2 != 0 => emul_lrcpc2(st, word, ops),
        // RMIF and SETF occupy the flag-setting register class.
        0b1101 if word & (1 << 29) != 0 => emul_flagm(st, word, policy),
        0b1000 | 0b1101 if policy & FEAT_CSSC != 0 => emul_cssc(st, word),
        // CFINV, XAFLAG and AXFLAG occupy the D500 system group.
        0b1010 if word >> 16 == 0xD500 => emul_flagm(st, word, policy),
        0b1010 => emul_system(st, word, ops, policy),
        _ => RT_UNHANDLED,
    }
}

/// Emulate an integer/atomic/system foreign instruction without copying the
/// 512-byte NEON/FP register file.
///
/// Returns `RT_NEEDS_FP` (leaving `st` completely untouched) whenever `word`
/// belongs to an enabled FP/SIMD family (`JSCVT`, `SHA3`, `SHA512`, `FRINTTS`,
/// `FCMA`), `RT_HANDLED` on success, `RT_MEM_FAULT` on memory access failure,
/// or `RT_UNHANDLED` otherwise.
pub fn emulate_int_only(
    st: &mut SosettaRtIntState,
    word: u32,
    ops: Option<&SosettaRtOps>,
    policy: u32,
) -> i32 {
    if !fp_class(word) {
        return emulate_integer(st, word, ops, policy);
    }
    if word_needs_fp(word, policy) {
        return RT_NEEDS_FP;
    }
    RT_UNHANDLED
}

/* --- Unified Tier 1 Undefined-Instruction Dispatcher --------------------- */

pub fn emulate(st: &mut SosettaRtState, word: u32, ops: Option<&SosettaRtOps>, policy: u32) -> i32 {
    if !fp_class(word) {
        return emulate_integer(st, word, ops, policy);
    }
    if (policy & FEAT_JSCVT) != 0 {
        let rc = emul_jscvt(st, word);
        if rc != RT_UNHANDLED { return rc; }
    }
    if (policy & FEAT_SHA3) != 0 {
        let rc = emul_sha3(st, word);
        if rc != RT_UNHANDLED { return rc; }
    }
    if (policy & FEAT_SHA512) != 0 {
        let rc = emul_sha512(st, word);
        if rc != RT_UNHANDLED { return rc; }
    }
    if (policy & FEAT_FRINTTS) != 0 {
        let rc = emul_frintts(st, word);
        if rc != RT_UNHANDLED { return rc; }
    }
    #[cfg(all(target_arch = "aarch64", feature = "hw-fp"))]
    if (policy & FEAT_FCMA) != 0 {
        let rc = fcma_hw::emul_fcma(st, word);
        if rc != RT_UNHANDLED { return rc; }
    }
    RT_UNHANDLED
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;

    // Compare routing with an independent walk over all integer handlers.
    // Reject guest memory so that even bogus prefixes can safely run on EL0.
    #[test]
    fn every_opcode_prefix_preserves_policy_fault_and_state() {
        unsafe extern "C" fn rd(_: *mut c_void, _: u64, _: *mut u8, _: usize, _: i32) -> i32 { -1 }
        unsafe extern "C" fn wr(_: *mut c_void, _: u64, _: *const u8, _: usize, _: i32) -> i32 { -1 }
        unsafe extern "C" fn ticks(_: *mut c_void) -> u64 { 0x1234 }
        let ops = SosettaRtOps {
            read_mem: Some(rd), write_mem: Some(wr), read_cntvct: Some(ticks), read_cntpct: Some(ticks),
            ..SosettaRtOps::default()
        };
        for suffix in [
            0x000000, 0x400001, 0x00401F, 0x00403F, 0x00405F, 0x00040F, 0x00080D, 0x00480D,
            0x0330FF, 0x3BE0C1, 0x3BE0A1, 0x03415F, 0x03413F, 0xC01800, 0xC01C00, 0xC02000,
            0xC16000, 0xC80080, 0x7E0000, 0x020C20, 0x628020, 0x684020, 0x61E820, 0x707800,
        ] {
            for high in 0..=255u32 {
                let word = (high << 24) | suffix;
                for policy in [0, 0x1555, 0x2aaa, FEAT_ALL] {
                    let mut expected = SosettaRtIntState {
                        x: [u64::MAX; 31], pc: u64::MAX - 3, pstate: 0x4000_03C0,
                        ..SosettaRtIntState::default()
                    };
                    let mut actual = expected;
                    let mut rc = RT_UNHANDLED;
                    if policy & FEAT_LRCPC2 != 0 {
                        rc = emul_lrcpc2(&mut expected, word, Some(&ops));
                    }
                    if rc == RT_UNHANDLED { rc = emul_flagm(&mut expected, word, policy); }
                    if rc == RT_UNHANDLED { rc = emul_system(&mut expected, word, Some(&ops), policy); }
                    if rc == RT_UNHANDLED && policy & FEAT_CSSC != 0 {
                        rc = emul_cssc(&mut expected, word);
                    }
                    if rc == RT_UNHANDLED && word_needs_fp(word, policy) { rc = RT_NEEDS_FP; }
                    let got = emulate_int_only(&mut actual, word, Some(&ops), policy);
                    assert_eq!(got, rc, "word={word:#010x} policy={policy:#x}");
                    assert_eq!(actual, expected, "word={word:#010x} policy={policy:#x}");
                }
            }
        }
    }
}
