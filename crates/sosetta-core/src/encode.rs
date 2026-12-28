// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Range-checked, `#![no_std]` A64 instruction encoder for Sosetta islands and JIT.
//!
//! Port of the retired Python `scripts/sosetta/encode.py`: each function ports the Python function
//! of the same name, with the same range checks in the same order, so it fails
//! exactly where Python raises `EncodeError`. Keyword `sf` and flag arguments
//! are positional here; Python leaves `sf` unchecked except in `rbit`/`clz`,
//! and only 0 and 1 give it a 32-bit word, so other `sf` values are masked.

pub const NOP: u32 = 0xD503_201F;
pub const RET: u32 = 0xD65F_03C0;
pub const DSB_SY: u32 = 0xD503_3F9F;
pub const ISB: u32 = 0xD503_3FDF;

pub const CC_EQ: u8 = 0;
pub const CC_NE: u8 = 1;
pub const CC_CS: u8 = 2;
pub const CC_CC: u8 = 3;
pub const CC_MI: u8 = 4;
pub const CC_PL: u8 = 5;
pub const CC_VS: u8 = 6;
pub const CC_VC: u8 = 7;
pub const CC_HI: u8 = 8;
pub const CC_LS: u8 = 9;
pub const CC_GE: u8 = 10;
pub const CC_LT: u8 = 11;
pub const CC_GT: u8 = 12;
pub const CC_LE: u8 = 13;
pub const CC_AL: u8 = 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeError {
    RegisterOutOfRange,
    FieldOutOfRange,
    BranchOutOfRange,
    NotLogicalImmediate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysReg {
    Nzcv,
    Fpcr,
    Fpsr,
    Cntvct,
    Cntpct,
}

impl SysReg {
    const fn encoded(self) -> u32 {
        let (op1, crn, crm, op2) = match self {
            SysReg::Nzcv => (3u32, 4, 2, 0),
            SysReg::Fpcr => (3, 4, 4, 0),
            SysReg::Fpsr => (3, 4, 4, 1),
            SysReg::Cntpct => (3, 14, 0, 1),
            SysReg::Cntvct => (3, 14, 0, 2),
        };
        (1 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5)
    }
}

#[inline]
const fn reg(r: u8) -> Result<u32, EncodeError> {
    if r <= 31 { Ok(r as u32) } else { Err(EncodeError::RegisterOutOfRange) }
}

#[inline]
const fn field(v: u32, bits: u32) -> Result<u32, EncodeError> {
    if v < (1u32 << bits) { Ok(v) } else { Err(EncodeError::FieldOutOfRange) }
}

/// B from `source` to `target`. The difference is exact, as in Python; a
/// wrapping u64 difference put addresses nearly 2^64 apart in range.
pub fn branch(source: u64, target: u64) -> Result<u32, EncodeError> {
    let delta = target as i128 - source as i128;
    if (delta & 3) != 0 || delta < -(1i128 << 27) || delta >= (1i128 << 27) {
        return Err(EncodeError::BranchOutOfRange);
    }
    Ok(0x1400_0000 | (((delta >> 2) as u32) & 0x03FF_FFFF))
}

/// BL from `source` to `target`, with the same exact difference as `branch`.
pub fn branch_link(source: u64, target: u64) -> Result<u32, EncodeError> {
    let delta = target as i128 - source as i128;
    if (delta & 3) != 0 || delta < -(1i128 << 27) || delta >= (1i128 << 27) {
        return Err(EncodeError::BranchOutOfRange);
    }
    Ok(0x9400_0000 | (((delta >> 2) as u32) & 0x03FF_FFFF))
}

pub fn branch_target(word: u32, source: u64) -> Option<u64> {
    if (word & 0xFC00_0000) != 0x1400_0000 {
        return None;
    }
    let mut off = (word & 0x03FF_FFFF) as i64;
    if (off & 0x0200_0000) != 0 {
        off -= 0x0400_0000;
    }
    Some(source.wrapping_add((off * 4) as u64))
}

pub fn b_cond(cond: u8, words: i32) -> Result<u32, EncodeError> {
    if words < -(1 << 18) || words >= (1 << 18) {
        return Err(EncodeError::BranchOutOfRange);
    }
    Ok(0x5400_0000 | (((words as u32) & 0x7FFFF) << 5) | field(cond as u32, 4)?)
}

pub fn b_rel(words: i32) -> Result<u32, EncodeError> {
    if words < -(1 << 25) || words >= (1 << 25) {
        return Err(EncodeError::BranchOutOfRange);
    }
    Ok(0x1400_0000 | ((words as u32) & 0x03FF_FFFF))
}

pub fn cbz(sf: u8, rt: u8, words: i32, nonzero: bool) -> Result<u32, EncodeError> {
    if words < -(1 << 18) || words >= (1 << 18) {
        return Err(EncodeError::BranchOutOfRange);
    }
    Ok(0x3400_0000
        | ((sf as u32 & 1) << 31)
        | ((nonzero as u32) << 24)
        | (((words as u32) & 0x7FFFF) << 5)
        | reg(rt)?)
}

pub fn tbz(rt: u8, bit: u8, words: i32, nonzero: bool) -> Result<u32, EncodeError> {
    if words < -(1 << 13) || words >= (1 << 13) {
        return Err(EncodeError::BranchOutOfRange);
    }
    let b = field(bit as u32, 6)?;
    Ok(0x3600_0000
        | ((b >> 5) << 31)
        | ((nonzero as u32) << 24)
        | ((b & 31) << 19)
        | (((words as u32) & 0x3FFF) << 5)
        | reg(rt)?)
}

pub fn add_imm(rd: u8, rn: u8, value: i32, sf: u8) -> Result<u32, EncodeError> {
    if !(-0xFFF..=0xFFF).contains(&value) {
        return Err(EncodeError::FieldOutOfRange);
    }
    let op = if value >= 0 { 0x1100_0000 } else { 0x5100_0000 };
    Ok(op | ((sf as u32 & 1) << 31) | ((value.unsigned_abs()) << 10) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn ldapr(size: u8, rt: u8, rn: u8) -> Result<u32, EncodeError> {
    Ok(0x38BF_C000 | (field(size as u32, 2)? << 30) | (reg(rn)? << 5) | reg(rt)?)
}

pub fn stlr(size: u8, rt: u8, rn: u8) -> Result<u32, EncodeError> {
    Ok(0x089F_FC00 | (field(size as u32, 2)? << 30) | (reg(rn)? << 5) | reg(rt)?)
}

pub fn sbfm(sf: u8, rd: u8, rn: u8, immr: u8, imms: u8) -> Result<u32, EncodeError> {
    let s = sf as u32 & 1;
    Ok(0x1300_0000
        | (s << 31)
        | (s << 22)
        | (field(immr as u32, 6)? << 16)
        | (field(imms as u32, 6)? << 10)
        | (reg(rn)? << 5)
        | reg(rd)?)
}

pub fn ubfm(sf: u8, rd: u8, rn: u8, immr: u8, imms: u8) -> Result<u32, EncodeError> {
    Ok(sbfm(sf, rd, rn, immr, imms)? | 0x4000_0000)
}

pub fn bfm(sf: u8, rd: u8, rn: u8, immr: u8, imms: u8) -> Result<u32, EncodeError> {
    Ok(sbfm(sf, rd, rn, immr, imms)? | 0x2000_0000)
}

pub fn sign_extend(rd: u8, rn: u8, bits: u8, to64: bool) -> Result<u32, EncodeError> {
    if !matches!(bits, 8 | 16 | 32) || (!to64 && bits == 32) {
        return Err(EncodeError::FieldOutOfRange);
    }
    sbfm(to64 as u8, rd, rn, 0, bits - 1)
}

#[inline]
pub const fn popcnt64(mut x: u64) -> u32 {
    x = x.wrapping_sub((x >> 1) & 0x5555_5555_5555_5555);
    x = (x & 0x3333_3333_3333_3333).wrapping_add((x >> 2) & 0x3333_3333_3333_3333);
    x = (x.wrapping_add(x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    (x.wrapping_mul(0x0101_0101_0101_0101) >> 56) as u32
}


// ubfx and bfi add in u32: Python's `lsb + width` cannot wrap, and a wrapped u8
// sum let an out-of-range bitfield through.
pub fn ubfx(rd: u8, rn: u8, lsb: u8, width: u8, sf: u8) -> Result<u32, EncodeError> {
    let size = if sf != 0 { 64 } else { 32 };
    if width < 1 || lsb as u32 + width as u32 > size {
        return Err(EncodeError::FieldOutOfRange);
    }
    ubfm(sf, rd, rn, lsb, lsb + width - 1)
}

pub fn bfi(rd: u8, rn: u8, lsb: u8, width: u8, sf: u8) -> Result<u32, EncodeError> {
    let size = if sf != 0 { 64 } else { 32 };
    if width < 1 || lsb as u32 + width as u32 > size {
        return Err(EncodeError::FieldOutOfRange);
    }
    bfm(sf, rd, rn, ((size - lsb as u32) % size) as u8, width - 1)
}

pub fn lsl_imm(rd: u8, rn: u8, shift: u8, sf: u8) -> Result<u32, EncodeError> {
    let size = if sf != 0 { 64 } else { 32 };
    if shift >= size {
        return Err(EncodeError::FieldOutOfRange);
    }
    ubfm(sf, rd, rn, (size - shift) % size, size - 1 - shift)
}

pub fn extr(rd: u8, rn: u8, rm: u8, lsb: u8, sf: u8) -> Result<u32, EncodeError> {
    let size = if sf != 0 { 64 } else { 32 };
    if lsb >= size {
        return Err(EncodeError::FieldOutOfRange);
    }
    let s = sf as u32 & 1;
    Ok(0x1380_0000 | (s << 31) | (s << 22) | (reg(rm)? << 16) | ((lsb as u32) << 10) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn logical_immediate(value: u64, sf: u8) -> Result<u32, EncodeError> {
    let size: u32 = if sf != 0 { 64 } else { 32 };
    let all_ones = if size == 64 { u64::MAX } else { 0xFFFF_FFFF };
    if value == 0 || value >= all_ones {
        return Err(EncodeError::NotLogicalImmediate);
    }
    for &element in &[2u32, 4, 8, 16, 32, 64] {
        if element > size {
            break;
        }
        let mask = if element == 64 { u64::MAX } else { (1u64 << element) - 1 };
        let pattern = value & mask;
        let mut uniform = true;
        let mut at = 0;
        while at < size {
            if ((value >> at) & mask) != pattern {
                uniform = false;
                break;
            }
            at += element;
        }
        if !uniform {
            continue;
        }
        let ones = popcnt64(pattern);
        if ones == 0 || ones == element {
            continue;
        }
        let target = (1u64 << ones) - 1;
        for rot in 0..element {
            let rotated = if rot == 0 {
                pattern
            } else {
                ((pattern >> rot) | (pattern << (element - rot))) & mask
            };
            if rotated == target {
                let immr = (element - rot) % element;
                let imms = ((!(2 * element - 1)) & 0x3F) | (ones - 1);
                let n = if element == 64 { 1u32 } else { 0u32 };
                return Ok((n << 22) | (immr << 16) | (imms << 10));
            }
        }
    }
    Err(EncodeError::NotLogicalImmediate)
}

pub fn and_imm(rd: u8, rn: u8, value: u64, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x1200_0000 | ((sf as u32 & 1) << 31) | logical_immediate(value, sf)? | (reg(rn)? << 5) | reg(rd)?)
}

pub fn orr_imm(rd: u8, rn: u8, value: u64, sf: u8) -> Result<u32, EncodeError> {
    Ok(and_imm(rd, rn, value, sf)? | 0x2000_0000)
}

pub fn eor_imm(rd: u8, rn: u8, value: u64, sf: u8) -> Result<u32, EncodeError> {
    Ok(and_imm(rd, rn, value, sf)? | 0x4000_0000)
}

pub fn orr_reg(rd: u8, rn: u8, rm: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x2A00_0000 | ((sf as u32 & 1) << 31) | (reg(rm)? << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn mov_reg(rd: u8, rm: u8, sf: u8) -> Result<u32, EncodeError> {
    orr_reg(rd, 31, rm, sf)
}

/// ADD/SUB (shifted register), LSR, without modifying NZCV.
pub(crate) fn add_sub_lsr(rd: u8, rn: u8, rm: u8, shift: u8, sf: u8, sub: bool) -> Result<u32, EncodeError> {
    let size = field(sf as u32, 1)?;
    Ok(0x0B40_0000 | (size << 31) | (u32::from(sub) << 30) | (reg(rm)? << 16)
        | (field(shift as u32, 5 + size)? << 10) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn adds_reg(rd: u8, rn: u8, rm: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x2B00_0000 | ((sf as u32 & 1) << 31) | (reg(rm)? << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn subs_reg(rd: u8, rn: u8, rm: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x6B00_0000 | ((sf as u32 & 1) << 31) | (reg(rm)? << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn neg(rd: u8, rm: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x4B00_03E0 | ((sf as u32 & 1) << 31) | (reg(rm)? << 16) | reg(rd)?)
}

pub fn cmp_imm(rn: u8, value: u32, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x7100_001F | ((sf as u32 & 1) << 31) | (field(value, 12)? << 10) | (reg(rn)? << 5))
}

pub fn ccmp_reg(rn: u8, rm: u8, nzcv: u8, cond: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x7A40_0000
        | ((sf as u32 & 1) << 31)
        | (reg(rm)? << 16)
        | (field(cond as u32, 4)? << 12)
        | (reg(rn)? << 5)
        | field(nzcv as u32, 4)?)
}

pub fn csel(rd: u8, rn: u8, rm: u8, cond: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x1A80_0000
        | ((sf as u32 & 1) << 31)
        | (reg(rm)? << 16)
        | (field(cond as u32, 4)? << 12)
        | (reg(rn)? << 5)
        | reg(rd)?)
}

pub fn csneg(rd: u8, rn: u8, rm: u8, cond: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x5A80_0400
        | ((sf as u32 & 1) << 31)
        | (reg(rm)? << 16)
        | (field(cond as u32, 4)? << 12)
        | (reg(rn)? << 5)
        | reg(rd)?)
}

pub fn movz(rd: u8, imm16: u16, hw: u8, sf: u8) -> Result<u32, EncodeError> {
    let max_hw = if (sf & 1) != 0 { 3 } else { 1 };
    if hw > max_hw {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0x5280_0000
        | ((sf as u32 & 1) << 31)
        | ((hw as u32) << 21)
        | ((imm16 as u32) << 5)
        | reg(rd)?)
}

pub fn movn(rd: u8, imm16: u16, hw: u8, sf: u8) -> Result<u32, EncodeError> {
    let max_hw = if (sf & 1) != 0 { 3 } else { 1 };
    if hw > max_hw {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0x1280_0000
        | ((sf as u32 & 1) << 31)
        | ((hw as u32) << 21)
        | ((imm16 as u32) << 5)
        | reg(rd)?)
}

pub fn shift_variable(rd: u8, rn: u8, rm: u8, right: bool, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x1AC0_2000
        | ((sf as u32 & 1) << 31)
        | ((right as u32) << 10)
        | (reg(rm)? << 16)
        | (reg(rn)? << 5)
        | reg(rd)?)
}

pub fn mrs(rt: u8, sr: SysReg) -> Result<u32, EncodeError> {
    Ok(0xD530_0000 | sr.encoded() | reg(rt)?)
}

pub fn msr(sr: SysReg, rt: u8) -> Result<u32, EncodeError> {
    Ok(0xD510_0000 | sr.encoded() | reg(rt)?)
}

// Python range-checks sf here (and only here), before the registers.
pub fn rbit(rd: u8, rn: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x5AC0_0000 | (field(sf as u32, 1)? << 31) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn clz(rd: u8, rn: u8, sf: u8) -> Result<u32, EncodeError> {
    Ok(0x5AC0_1000 | (field(sf as u32, 1)? << 31) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn str_sp(rt: u8, offset: u32) -> Result<u32, EncodeError> {
    if (offset & 7) != 0 || offset > 32760 {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0xF900_03E0 | ((offset / 8) << 10) | reg(rt)?)
}

pub fn ldr_sp(rt: u8, offset: u32) -> Result<u32, EncodeError> {
    Ok(str_sp(rt, offset)? | 0x0040_0000)
}

pub fn str_sp_pre(rt: u8, offset: i32) -> Result<u32, EncodeError> {
    if !(-256..=255).contains(&offset) {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0xF800_0FE0 | (((offset as u32) & 0x1FF) << 12) | reg(rt)?)
}

pub fn ldr_sp_post(rt: u8, offset: i32) -> Result<u32, EncodeError> {
    if !(-256..=255).contains(&offset) {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0xF840_07E0 | (((offset as u32) & 0x1FF) << 12) | reg(rt)?)
}

pub fn stp_sp(rt: u8, rt2: u8, offset: u32) -> Result<u32, EncodeError> {
    if (offset & 7) != 0 || offset > 504 {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0xA900_03E0 | ((offset / 8) << 15) | (reg(rt2)? << 10) | reg(rt)?)
}

pub fn ldp_sp(rt: u8, rt2: u8, offset: u32) -> Result<u32, EncodeError> {
    Ok(stp_sp(rt, rt2, offset)? | 0x0040_0000)
}

pub fn str_q_sp(rt: u8, offset: u32) -> Result<u32, EncodeError> {
    if (offset & 15) != 0 || offset > 65520 {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0x3D80_03E0 | ((offset / 16) << 10) | reg(rt)?)
}

pub fn ldr_q_sp(rt: u8, offset: u32) -> Result<u32, EncodeError> {
    Ok(str_q_sp(rt, offset)? | 0x0040_0000)
}

pub fn fcvtzs_w_d(rd: u8, rn: u8) -> Result<u32, EncodeError> {
    Ok(0x1E78_0000 | (reg(rn)? << 5) | reg(rd)?)
}

pub fn fmov_x_d(rd: u8, rn: u8) -> Result<u32, EncodeError> {
    Ok(0x9E66_0000 | (reg(rn)? << 5) | reg(rd)?)
}

pub fn eor_v(rd: u8, rn: u8, rm: u8) -> Result<u32, EncodeError> {
    Ok(0x6E20_1C00 | (reg(rm)? << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn bic_v(rd: u8, rn: u8, rm: u8) -> Result<u32, EncodeError> {
    Ok(0x4E60_1C00 | (reg(rm)? << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn shl_2d(rd: u8, rn: u8, shift: u8) -> Result<u32, EncodeError> {
    if shift > 63 {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0x4F00_5400 | ((64 + shift as u32) << 16) | (reg(rn)? << 5) | reg(rd)?)
}

pub fn sri_2d(rd: u8, rn: u8, shift: u8) -> Result<u32, EncodeError> {
    if shift == 0 || shift > 64 {
        return Err(EncodeError::FieldOutOfRange);
    }
    Ok(0x6F00_4400 | ((128 - shift as u32) << 16) | (reg(rn)? << 5) | reg(rd)?)
}
