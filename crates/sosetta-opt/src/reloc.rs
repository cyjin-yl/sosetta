// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{Error, Error::*, Image, Region};
use alloc::{vec, vec::Vec};

pub const NOP: u32 = 0xd503201f;
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Plain,
    Ret,
    Branch {
        target: usize,
        bits: u32,
        link: bool,
    },
    Adr(usize),
    Literal(usize),
    Page {
        target: usize,
        scale: u32,
    },
    Low,
}
impl Op {
    pub fn falls(self) -> bool {
        !matches!(
            self,
            Self::Ret
                | Self::Branch {
                    bits: 26,
                    link: false,
                    ..
                }
        )
    }
}
fn signed(x: u32, bits: u32) -> i128 {
    ((x << (32 - bits)) as i32 >> (32 - bits)) as i128
}
fn field(delta: i128, bits: u32) -> Result<u32, Error> {
    let half = 1i128 << (bits - 1);
    if !(-half..half).contains(&delta) {
        return Err(OutOfRange);
    }
    Ok(delta as u32 & ((1 << bits) - 1))
}
fn branch(w: u32) -> Option<u32> {
    match w {
        _ if w & 0x7c000000 == 0x14000000 => Some(26),
        _ if w & 0xff000010 == 0x54000000 || w & 0x7e000000 == 0x34000000 => Some(19),
        _ if w & 0x7e000000 == 0x36000000 => Some(14),
        _ => None,
    }
}
pub fn decode(r: Region) -> Result<Vec<Op>, Error> {
    let n = r.code.len();
    let end = (n + r.pool.len()) as i128 * 4;
    if n == 0 || r.base & 3 != 0 || r.base as i128 + end > u64::MAX as i128 {
        return Err(InvalidRegion);
    }
    let address = |offset: i128, width: i128| {
        if offset < 0 || offset + width > end || (width > 1 && offset < n as i128 * 4) {
            Err(External)
        } else {
            Ok(offset as usize)
        }
    };
    let mut ops = Vec::with_capacity(n);
    for (i, &w) in r.code.iter().enumerate() {
        if ops.len() > i {
            continue;
        }
        let pc = i as i128 * 4;
        let op = if let Some(bits) = branch(w) {
            let target = i as i128 + signed(if bits == 26 { w } else { w >> 5 }, bits);
            if !(0..n as i128).contains(&target) {
                return Err(External);
            }
            Op::Branch {
                target: target as usize,
                bits,
                link: bits == 26 && w >> 31 != 0,
            }
        } else if w & 0x1f000000 == 0x10000000 {
            let imm = signed(((w >> 5 & 0x7ffff) << 2) | (w >> 29 & 3), 21);
            if w >> 31 == 0 {
                Op::Adr(address(pc + imm, 1)?)
            } else {
                // Consume the page exactly once. Both instructions write Rd,
                // so the old page cannot remain live after the pair.
                let low = *r.code.get(i + 1).ok_or(SplitPair)?;
                let rd = w & 31;
                if rd == 31 || low & 31 != rd || low >> 5 & 31 != rd {
                    return Err(SplitPair);
                }
                let (scale, width) = match low & 0xffc00000 {
                    0x91000000 => (0, 1),
                    0xb9400000 => (2, 4),
                    0xf9400000 => (3, 8),
                    _ => return Err(SplitPair),
                };
                let base = r.base as i128;
                let off =
                    ((base + pc) & !4095) + (imm << 12) + (((low >> 10 & 4095) as i128) << scale)
                        - base;
                ops.push(Op::Page {
                    target: address(off, width)?,
                    scale,
                });
                Op::Low
            }
        } else if w & 0x3b000000 == 0x18000000 {
            let width = match (w >> 26 & 1, w >> 30) {
                (_, 0) | (0, 2) => 4,
                (_, 1) => 8,
                (1, 2) => 16,
                _ => return Err(Unsupported),
            };
            Op::Literal(address(pc + 4 * signed(w >> 5, 19), width)?)
        } else if w == 0xd65f03c0 {
            Op::Ret
        } else if w & 0xfe000000 == 0xd6000000 {
            return Err(Indirect);
        } else if w & 0xfffff01f == 0xd503201f
            || matches!((w >> 25) & 15, 4 | 5 | 6 | 7 | 8 | 9 | 12 | 13 | 14 | 15)
        {
            Op::Plain
        } else {
            return Err(Unsupported);
        };
        ops.push(op);
    }
    if ops[n - 1].falls() {
        return Err(External);
    }
    for &op in &ops {
        if let Op::Branch { target, .. } = op {
            if matches!(ops[target], Op::Low) {
                return Err(SplitPair);
            }
        }
    }
    Ok(ops)
}

/// First determine the full placement, then relocate once, including forward edges.
pub struct Plan<'a> {
    r: Region<'a>,
    pub ops: Vec<Op>,
    pub words: Vec<u32>,
    pub map: Vec<usize>,
    pub bridges: Vec<(usize, usize)>,
}
impl<'a> Plan<'a> {
    pub fn new(r: Region<'a>) -> Result<Self, Error> {
        Ok(Self {
            r,
            ops: decode(r)?,
            words: Vec::with_capacity(r.code.len()),
            map: vec![0; r.code.len()],
            bridges: Vec::new(),
        })
    }
    pub fn finish(self) -> Result<Image, Error> {
        let Self {
            r,
            ops,
            mut words,
            map,
            bridges,
        } = self;
        let code_words = words.len();
        let n = r.code.len();
        // Preserve the pool's alignment modulo 16, including SIMD literals.
        let pool_start = if r.pool.is_empty() {
            code_words
        } else {
            code_words + (n.wrapping_sub(code_words) & 3)
        };
        let base = r.base as i128;
        if base + 4 * (pool_start + r.pool.len()) as i128 > u64::MAX as i128 {
            return Err(OutOfRange);
        }
        let addr = |t: usize| -> i128 {
            let j = if t / 4 < n {
                map[t / 4]
            } else {
                pool_start + (t / 4 - n)
            };
            base + (4 * j + t % 4) as i128
        };
        let mut relocated_branches = 0;
        for (i, op) in ops.into_iter().enumerate() {
            let j = map[i];
            let pc = base + 4 * j as i128;
            match op {
                Op::Branch { target, bits, .. } => {
                    let shift = if bits == 26 { 0 } else { 5 };
                    let imm = field(map[target] as i128 - j as i128, bits)? << shift;
                    let mask = ((1 << bits) - 1) << shift;
                    if r.code[i] & mask != imm {
                        relocated_branches += 1
                    }
                    words[j] = words[j] & !mask | imm;
                }
                Op::Adr(t) => patch_adr(&mut words[j], addr(t) - pc)?,
                Op::Literal(t) => {
                    words[j] = words[j] & !0xffffe0 | field((addr(t) - pc) / 4, 19)? << 5
                }
                Op::Page { target, scale } => {
                    if map[i + 1] != j + 1 {
                        return Err(SplitPair);
                    }
                    let to = addr(target);
                    patch_adr(&mut words[j], (to >> 12) - (pc >> 12))?;
                    if to & ((1 << scale) - 1) != 0 {
                        return Err(OutOfRange);
                    }
                    words[j + 1] = words[j + 1] & !0x3ffc00 | (((to as u32 & 4095) >> scale) << 10);
                }
                _ => (),
            }
        }
        for (j, target) in bridges {
            words[j] = 0x14000000 | field(map[target] as i128 - j as i128, 26)?;
        }
        words.resize(pool_start, 0);
        words.extend_from_slice(r.pool);
        Ok(Image {
            words,
            code_words,
            pool_start,
            map,
            relocated_branches,
        })
    }
}
fn patch_adr(w: &mut u32, delta: i128) -> Result<(), Error> {
    let v = field(delta, 21)?;
    *w = (*w & 0x9f00001f) | ((v & 3) << 29) | ((v >> 2) << 5);
    Ok(())
}
