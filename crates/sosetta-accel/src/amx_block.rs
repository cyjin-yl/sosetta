// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Closed, straight-line AMX tile subset. The caller supplies one flat,
//! pinned, little-endian guest RAM mapping and the GPRs at block entry.
use crate::{hgemm, Shape};
use core::slice;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Set,
    Clr,
    Ldx,
    Ldy,
    Stx,
    Sty,
    Ldz,
    Stz,
    Fma32,
    Fma64,
    Fma16,
    Mac16,
    VecInt,
    VecFp,
    MatInt,
    MatFp,
    Unknown,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FallbackToTier1;
type Result<T> = core::result::Result<T, FallbackToTier1>;

pub fn decode(word: u32) -> Option<Op> {
    use Op::*;
    if !(0x201000..=0x201fff).contains(&word) {
        return None;
    }
    Some(match ((word - 0x201000) >> 5, word & 31) {
        (17, 0) => Set,
        (17, 1) => Clr,
        (0, _) => Ldx,
        (1, _) => Ldy,
        (2, _) => Stx,
        (3, _) => Sty,
        (4, _) => Ldz,
        (5, _) => Stz,
        (10, _) => Fma64,
        (12, _) => Fma32,
        (14, _) => Mac16,
        (15, _) => Fma16,
        (18, _) => VecInt,
        (19, _) => VecFp,
        (20, _) => MatInt,
        (21, _) => MatFp,
        _ => Unknown,
    })
}

pub struct AmxBlockRecognizer;
/// Private fields and exclusive borrows bind validation to execution.
pub struct AmxTilePlan<'a> {
    op: Op,
    k: usize,
    x: usize,
    y: usize,
    z: usize,
    memory: &'a mut [u32],
    gprs: &'a mut [u64; 31],
    after: [u64; 31],
}
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(FallbackToTier1)
    }
}
fn operand(word: u32, op: Op, gprs: &[u64; 31]) -> Result<u64> {
    require(decode(word) == Some(op))?;
    gprs.get((word & 31) as usize)
        .copied()
        .ok_or(FallbackToTier1)
}
impl AmxBlockRecognizer {
    /// Only enter with AMX disabled, no interior entries or stepping, normal
    /// FP mode and no observable guest FP exception state. No faults or MMIO.
    pub fn recognize<'a>(
        words: &[u32],
        base: u64,
        memory: &'a mut [u32],
        gprs: &'a mut [u64; 31],
    ) -> Result<AmxTilePlan<'a>> {
        use Op::*;
        require(cfg!(target_endian = "little") && base % 64 == 0 && base < 1 << 56)?;
        let [set, body @ .., clr] = words else {
            return Err(FallbackToTier1);
        };
        require(decode(*set) == Some(Set) && decode(*clr) == Some(Clr))?;
        let op = body
            .get(2)
            .copied()
            .and_then(decode)
            .ok_or(FallbackToTier1)?;
        let lanes = match op {
            Fma32 => 16,
            Fma16 | Mac16 => 32,
            _ => return Err(FallbackToTier1),
        };
        let address = |v: u64, tag: usize| -> Result<usize> {
            require(v >> 56 == tag as u64 && v % 64 == 0)?;
            let offset = (v & 0x00ff_ffff_ffff_ffff)
                .checked_sub(base)
                .ok_or(FallbackToTier1)?;
            let pos = usize::try_from(offset / 4).map_err(|_| FallbackToTier1)?;
            require(pos <= memory.len().saturating_sub(16) && memory.len() >= 16)?;
            Ok(pos)
        };
        let x = address(operand(body[0], Ldx, gprs)?, 0)?;
        let y = address(operand(body[1], Ldy, gprs)?, 0)?;
        let mut k = 0;
        let mut stream = body;
        while let [wx, wy, mac, rest @ ..] = stream {
            if decode(*wx) != Some(Ldx) {
                break;
            }
            require(
                address(operand(*wx, Ldx, gprs)?, 0)? == x + k * 16
                    && address(operand(*wy, Ldy, gprs)?, 0)? == y + k * 16,
            )?;
            // Exact zero excludes masks, vector modes, offsets and all skips.
            require(operand(*mac, op, gprs)? == 0)?;
            k += 1;
            stream = rest;
        }
        let mut after = *gprs;
        let z = address(
            operand(*stream.first().ok_or(FallbackToTier1)?, Stz, gprs)?,
            0,
        )?;
        for r in 0..lanes {
            let (store, rest) = stream.split_first().ok_or(FallbackToTier1)?;
            require(address(operand(*store, Stz, &after)?, r * (64 / lanes))? == z + 16 * r)?;
            stream = rest;
            // Optional ADD Xd, Xd, Xm (unshifted, no flags) advances the
            // tagged store pointer. Check the next actual store independently.
            if r + 1 < lanes {
                if let Some((&add, rest)) = stream.split_first() {
                    if add & 0xffe0_fc00 == 0x8b00_0000 {
                        let rd = (store & 31) as usize;
                        let rm = ((add >> 16) & 31) as usize;
                        require(
                            (add & 31) as usize == rd
                                && ((add >> 5) & 31) as usize == rd
                                && rm < 31
                                && rest.first() == Some(store),
                        )?;
                        after[rd] = after[rd].wrapping_add(after[rm]);
                        stream = rest;
                    }
                }
            }
        }
        require(stream.is_empty())?;
        for start in [x, y] {
            require(start + k * 16 <= z || z + lanes * 16 <= start)?
        }
        Ok(AmxTilePlan {
            op,
            k,
            x,
            y,
            z,
            memory,
            gprs,
            after,
        })
    }
}

/// One dispatch for the whole tile. Consuming the plan prevents replay
/// with stale register or address proofs.
pub fn execute_amx_tile_plan(plan: AmxTilePlan<'_>) -> Result<()> {
    let AmxTilePlan {
        op,
        k,
        x,
        y,
        z,
        memory,
        gprs,
        after,
    } = plan;
    let n = if op == Op::Fma32 { 16 } else { 32 };
    let s = Shape {
        ta: true,
        lda: n,
        ..Shape::dense(n, n, k)
    };
    // Validated contiguous 64-byte rows, aligned u32 backing, disjoint Z.
    // All bit patterns are valid for f32 and u16. X and Y may share reads.
    unsafe {
        let ptr = memory.as_mut_ptr();
        if op == Op::Fma32 {
            let a = slice::from_raw_parts(ptr.add(y).cast(), k * n);
            let b = slice::from_raw_parts(ptr.add(x).cast(), k * n);
            let c = slice::from_raw_parts_mut(ptr.add(z).cast(), n * n);
            #[cfg(target_arch = "aarch64")]
            crate::neon::outer32(k, a, b, c);
            #[cfg(not(target_arch = "aarch64"))]
            crate::sgemm(s, a, b, c, 1.0, 0.0, false).map_err(|_| FallbackToTier1)?;
        } else {
            let a = slice::from_raw_parts(ptr.add(y).cast(), k * n);
            let b = slice::from_raw_parts(ptr.add(x).cast(), k * n);
            let c = slice::from_raw_parts_mut(ptr.add(z).cast(), n * n);
            if op == Op::Fma16 {
                hgemm(s, a, b, c, 1.0, 0.0, false, false).map_err(|_| FallbackToTier1)?
            } else {
                mac16(k, a, b, c)
            }
        }
    }
    *gprs = after;
    Ok(())
}
fn mac16(k: usize, a: &[u16], b: &[u16], c: &mut [u16]) {
    for r in 0..32 {
        for j in (0..32).step_by(8) {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let mut acc = vdupq_n_u16(0);
                for p in 0..k {
                    acc = vmlaq_n_u16(acc, vld1q_u16(b.as_ptr().add(32 * p + j)), a[32 * p + r])
                }
                vst1q_u16(c.as_mut_ptr().add(32 * r + j), acc);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for l in j..j + 8 {
                c[32 * r + l] = (0..k).fold(0u16, |v, p| {
                    v.wrapping_add(a[32 * p + r].wrapping_mul(b[32 * p + l]))
                })
            }
        }
    }
}
