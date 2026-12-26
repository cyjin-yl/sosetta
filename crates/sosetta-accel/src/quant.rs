// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{gemm::output, Error, Shape};
use core::mem::MaybeUninit;

#[derive(Clone, Copy, Default)]
pub struct Quant<'a> {
    pub za: i32,
    pub zb: i32,
    pub bias: Option<&'a [i32]>,
    /// Multiply, arithmetic right shift, then clamp (all optional).
    pub requant: Option<(i32, u32, i32, i32)>,
}
impl Quant<'_> {
    fn finish(self, j: usize, sum: i32) -> i32 {
        let sum = sum.wrapping_add(self.bias.map_or(0, |v| v[j]));
        if let Some((mul, shift, min, max)) = self.requant {
            ((sum as i64 * mul as i64) >> shift).clamp(min as i64, max as i64) as i32
        } else {
            sum
        }
    }
}
mod sealed {
    pub trait Byte {}
    impl Byte for u8 {}
    impl Byte for i8 {}
}
pub trait Byte: sealed::Byte + Copy + Into<i32> {
    const SIGNED: bool;
}
impl Byte for i8 {
    const SIGNED: bool = true;
}
impl Byte for u8 {
    const SIGNED: bool = false;
}

pub fn igemm<T: Byte>(
    s: Shape,
    a: &[T],
    b: &[T],
    c: &mut [i32],
    q: Quant,
    scalar: bool,
) -> Result<(), Error> {
    run(s, a, b, output(c), q, scalar)
}

pub(crate) fn run<T: Byte>(
    s: Shape,
    a: &[T],
    b: &[T],
    c: &mut [MaybeUninit<i32>],
    q: Quant,
    scalar: bool,
) -> Result<(), Error> {
    s.check(true, [a.len(), b.len(), c.len()])?;
    if s.m == 0 || s.n == 0 {
        return Ok(());
    }
    let range = if T::SIGNED { -128..=127 } else { 0..=255 };
    if !range.contains(&q.za)
        || !range.contains(&q.zb)
        || q.requant
            .is_some_and(|(_, shift, min, max)| shift >= 64 || min > max)
    {
        return Err(Error::InvalidMode);
    }
    if q.bias.is_some_and(|b| b.len() < s.n) {
        return Err(Error::ShortBuffer);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    let (mut rows, mut cols) = (0, 0);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    let (rows, cols) = (0, 0);
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if !scalar && !s.ta && s.k >= 4 {
        rows = s.m / 4 * 4;
        cols = s.n / 4 * 4;
        for i in (0..rows).step_by(32) {
            let count = (rows - i).min(32);
            let mut row_fix = [0i32; 32];
            if q.zb != 0 {
                for r in 0..count {
                    let start = s.a(i + r, 0);
                    row_fix[r] = a[start..start + s.k]
                        .iter()
                        .fold(0i32, |v, &x| v.wrapping_add(x.into() - q.za))
                        .wrapping_mul(q.zb);
                }
            }
            for j in (0..cols).step_by(4) {
                let mut sums = [[[0i32; 4]; 4]; 8];
                let mut col_fix = [0i32; 4];
                for base in (0..s.k / 4 * 4).step_by(128) {
                    let mut pack = [[0u8; 16]; 32];
                    let groups = ((s.k - base) / 4).min(32);
                    for g in 0..groups {
                        for l in 0..4 {
                            for t in 0..4 {
                                let x = b[s.b(base + 4 * g + t, j + l)].into();
                                pack[g][4 * l + t] = x as u8;
                                if q.za != 0 {
                                    col_fix[l] = col_fix[l].wrapping_add(x)
                                }
                            }
                        }
                    }
                    for r in (0..count).step_by(4) {
                        let ptrs =
                            core::array::from_fn(|d| a[s.a(i + r + d, base)..].as_ptr().cast());
                        // Each group reads four checked bytes in each of four rows.
                        unsafe {
                            if T::SIGNED {
                                crate::neon::dots::<true>(ptrs, &pack[..groups], &mut sums[r / 4])
                            } else {
                                crate::neon::dots::<false>(ptrs, &pack[..groups], &mut sums[r / 4])
                            }
                        }
                    }
                }
                for l in 0..4 {
                    for p in s.k / 4 * 4..s.k {
                        col_fix[l] = col_fix[l].wrapping_add(b[s.b(p, j + l)].into())
                    }
                    for r in 0..count {
                        let mut v = sums[r / 4][r % 4][l]
                            .wrapping_sub(row_fix[r])
                            .wrapping_sub(q.za.wrapping_mul(col_fix[l]));
                        for p in s.k / 4 * 4..s.k {
                            v = v.wrapping_add(a[s.a(i + r, p)].into() * b[s.b(p, j + l)].into())
                        }
                        c[(i + r) * s.ldc + j + l].write(q.finish(j + l, v));
                    }
                }
            }
        }
    }
    let _ = scalar;
    for i in 0..s.m {
        for j in (if i < rows { cols } else { 0 })..s.n {
            let mut v = 0i32;
            for p in 0..s.k {
                v = v.wrapping_add((a[s.a(i, p)].into() - q.za) * (b[s.b(p, j)].into() - q.zb))
            }
            c[i * s.ldc + j].write(q.finish(j, v));
        }
    }
    Ok(())
}
